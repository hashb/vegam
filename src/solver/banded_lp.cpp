#include "solver/banded_lp.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

// Rows are grouped by start column in SoA layout for SIMD vectorization (see docs/design.md).
namespace vegam {
namespace solver {

namespace {
constexpr int W = BandedLP::kWidth;
constexpr int B = BandedLP::kCostWidth;
static_assert(W <= B, "the kernels pad the problem to kCostWidth columns");

#if defined(__GNUC__) || defined(__clang__)
#define VEGAM_RESTRICT __restrict__
#elif defined(_MSC_VER)
#define VEGAM_RESTRICT __restrict
#else
#define VEGAM_RESTRICT
#endif
// Unconditional division keeps loops vectorizable (compilers will not speculate conditional divs).
inline value_type stepBound(value_type v, value_type dv) {
  constexpr value_type tiny = std::numeric_limits<value_type>::min();
  const value_type den = dv < -tiny ? dv : -tiny;
  return -v / den;
}

// 4-lane striped accumulators so Clang vectorizes FP min/max reductions without -ffinite-math-only.
constexpr int kLanes = 4;

struct Lanes {
  value_type v[kLanes];
  explicit Lanes(value_type init) {
    for (int l = 0; l < kLanes; ++l) v[l] = init;
  }
  value_type& operator[](int l) { return v[l]; }
  value_type min() const {
    value_type r = v[0];
    for (int l = 1; l < kLanes; ++l) r = std::min(r, v[l]);
    return r;
  }
  value_type max() const {
    value_type r = v[0];
    for (int l = 1; l < kLanes; ++l) r = std::max(r, v[l]);
    return r;
  }
  value_type sum() const {
    value_type r = v[0];
    for (int l = 1; l < kLanes; ++l) r += v[l];
    return r;
  }
};

// Free helper functions keep __restrict__ on function parameters (LLVM's noalias attribute),
// avoiding alias reloads and scalarization that happen with captured lambda locals.
inline void preparePredictorLoop(Eigen::Index m, const value_type* VEGAM_RESTRICT Axd,
                                 const value_type* VEGAM_RESTRICT sd,
                                 const value_type* VEGAM_RESTRICT yd,
                                 const value_type* VEGAM_RESTRICT bd,
                                 value_type* VEGAM_RESTRICT rpd, value_type* VEGAM_RESTRICT Dd,
                                 value_type* VEGAM_RESTRICT tmpd, value_type& gap, value_type& rp) {
  Lanes gap_l(0), rp_l(0);
  Eigen::Index i = 0;
  for (; i + kLanes <= m; i += kLanes) {
#pragma omp simd
    for (int l = 0; l < kLanes; ++l) {
      const Eigen::Index k = i + l;
      const value_type r = Axd[k] + sd[k] - bd[k];
      rpd[k] = r;
      rp_l[l] = std::max(rp_l[l], std::abs(r));
      gap_l[l] += sd[k] * yd[k];
      const value_type d = yd[k] / sd[k];
      Dd[k] = d;
      tmpd[k] = d * r;
    }
  }
  for (; i < m; ++i) {
    const value_type r = Axd[i] + sd[i] - bd[i];
    rpd[i] = r;
    rp_l[0] = std::max(rp_l[0], std::abs(r));
    gap_l[0] += sd[i] * yd[i];
    const value_type d = yd[i] / sd[i];
    Dd[i] = d;
    tmpd[i] = d * r;
  }
  gap = gap_l.sum();
  rp = rp_l.max();
}

inline void affineStepLoop(Eigen::Index m, const value_type* VEGAM_RESTRICT Adxd,
                           const value_type* VEGAM_RESTRICT rpd,
                           const value_type* VEGAM_RESTRICT sd, const value_type* VEGAM_RESTRICT yd,
                           value_type* VEGAM_RESTRICT dyd, value_type* VEGAM_RESTRICT dsd,
                           value_type& ap_aff, value_type& ad_aff, value_type& S1, value_type& S2,
                           value_type& S3) {
  // Single division q = (Adx + rp) / s gives ds = -axr, dy = y * (q - 1),
  // ap_aff = min(1, 1 / max(1, max q)), ad_aff = min(1, 1 / (1 - min(0, min q))).
  Lanes qmax_l(1.0), qmin_l(0.0), S1_l(0), S2_l(0), S3_l(0);
  Eigen::Index i = 0;
  for (; i + kLanes <= m; i += kLanes) {
#pragma omp simd
    for (int l = 0; l < kLanes; ++l) {
      const Eigen::Index k = i + l;
      const value_type axr = Adxd[k] + rpd[k];
      const value_type si = sd[k], yi = yd[k];
      const value_type q = axr / si;
      const value_type dy = yi * (q - 1.0);
      const value_type ds = -axr;
      dyd[k] = dy;
      dsd[k] = ds;
      qmax_l[l] = std::max(qmax_l[l], q);
      qmin_l[l] = std::min(qmin_l[l], q);
      S1_l[l] += ds * yi;
      S2_l[l] += si * dy;
      S3_l[l] += ds * dy;
    }
  }
  for (; i < m; ++i) {
    const value_type axr = Adxd[i] + rpd[i];
    const value_type si = sd[i], yi = yd[i];
    const value_type q = axr / si;
    const value_type dy = yi * (q - 1.0);
    const value_type ds = -axr;
    dyd[i] = dy;
    dsd[i] = ds;
    qmax_l[0] = std::max(qmax_l[0], q);
    qmin_l[0] = std::min(qmin_l[0], q);
    S1_l[0] += ds * yi;
    S2_l[0] += si * dy;
    S3_l[0] += ds * dy;
  }
  const value_type qmax = qmax_l.max();
  const value_type qmin = qmin_l.min();
  ap_aff = qmax > 1.0 ? 1.0 / qmax : 1.0;
  ad_aff = qmin < 0.0 ? 1.0 / (1.0 - qmin) : 1.0;
  S1 = S1_l.sum();
  S2 = S2_l.sum();
  S3 = S3_l.sum();
}

inline void correctorStepLoop(Eigen::Index m, const value_type* VEGAM_RESTRICT Adxd,
                              const value_type* VEGAM_RESTRICT rpd,
                              const value_type* VEGAM_RESTRICT Dd,
                              const value_type* VEGAM_RESTRICT sd,
                              const value_type* VEGAM_RESTRICT yd,
                              const value_type* VEGAM_RESTRICT zd, value_type* VEGAM_RESTRICT dyd,
                              value_type* VEGAM_RESTRICT dsd, value_type& ap, value_type& ad) {
  Lanes ap_l(infty), ad_l(infty);
  Eigen::Index i = 0;
  for (; i + kLanes <= m; i += kLanes) {
#pragma omp simd
    for (int l = 0; l < kLanes; ++l) {
      const Eigen::Index k = i + l;
      const value_type axr = Adxd[k] + rpd[k];
      const value_type dy = Dd[k] * axr - zd[k];
      const value_type ds = -axr;
      dyd[k] = dy;
      dsd[k] = ds;
      ap_l[l] = std::min(ap_l[l], stepBound(sd[k], ds));
      ad_l[l] = std::min(ad_l[l], stepBound(yd[k], dy));
    }
  }
  for (; i < m; ++i) {
    const value_type axr = Adxd[i] + rpd[i];
    const value_type dy = Dd[i] * axr - zd[i];
    const value_type ds = -axr;
    dyd[i] = dy;
    dsd[i] = ds;
    ap_l[0] = std::min(ap_l[0], stepBound(sd[i], ds));
    ad_l[0] = std::min(ad_l[0], stepBound(yd[i], dy));
  }
  ap = std::min(1.0, 0.995 * ap_l.min());
  ad = std::min(1.0, 0.995 * ad_l.min());
}

inline void fusedCorrectorRhsGroup(
    const value_type* VEGAM_RESTRICT a0, const value_type* VEGAM_RESTRICT a1,
    const value_type* VEGAM_RESTRICT a2, const value_type* VEGAM_RESTRICT a3,
    const value_type* VEGAM_RESTRICT dsd, const value_type* VEGAM_RESTRICT dyd,
    const value_type* VEGAM_RESTRICT sd, const value_type* VEGAM_RESTRICT yd,
    const value_type* VEGAM_RESTRICT tmpd, value_type* VEGAM_RESTRICT zd,
    value_type* VEGAM_RESTRICT o, value_type smu, Eigen::Index s, Eigen::Index r0,
    Eigen::Index r1) {
  value_type t0 = 0, t1 = 0, t2 = 0, t3 = 0;
#pragma omp simd reduction(+ : t0, t1, t2, t3)
  for (Eigen::Index r = r0; r < r1; ++r) {
    const value_type c = (dsd[r] * dyd[r] - smu) / sd[r];
    zd[r] = yd[r] + c;
    const value_type tm = tmpd[r] - c;
    t0 += a0[r] * tm;
    t1 += a1[r] * tm;
    t2 += a2[r] * tm;
    t3 += a3[r] * tm;
  }
  o[s] += t0;
  o[s + 1] += t1;
  o[s + 2] += t2;
  o[s + 3] += t3;
}

inline value_type centralityTargetLoop(Eigen::Index m, const value_type* VEGAM_RESTRICT sd,
                                       const value_type* VEGAM_RESTRICT yd,
                                       const value_type* VEGAM_RESTRICT dsd,
                                       const value_type* VEGAM_RESTRICT dyd,
                                       value_type* VEGAM_RESTRICT tmpd, value_type ap_t,
                                       value_type ad_t, value_type lo_t, value_type hi_t) {
  Lanes tmax_l(0);
  Eigen::Index i = 0;
  for (; i + kLanes <= m; i += kLanes) {
#pragma omp simd
    for (int l = 0; l < kLanes; ++l) {
      const Eigen::Index k = i + l;
      const value_type st = sd[k] + ap_t * dsd[k];
      const value_type yt = yd[k] + ad_t * dyd[k];
      const value_type vt = (st < 0 && yt < 0) ? -(st * yt) : (st * yt);
      value_type t = 0;
      if (vt < lo_t)
        t = lo_t - vt;
      else if (vt > hi_t)
        t = std::max(hi_t - vt, -hi_t);
      tmpd[k] = t / sd[k];
      tmax_l[l] = std::max(tmax_l[l], std::abs(t));
    }
  }
  for (; i < m; ++i) {
    const value_type st = sd[i] + ap_t * dsd[i];
    const value_type yt = yd[i] + ad_t * dyd[i];
    const value_type vt = (st < 0 && yt < 0) ? -(st * yt) : (st * yt);
    value_type t = 0;
    if (vt < lo_t)
      t = lo_t - vt;
    else if (vt > hi_t)
      t = std::max(hi_t - vt, -hi_t);
    tmpd[i] = t / sd[i];
    tmax_l[0] = std::max(tmax_l[0], std::abs(t));
  }
  return tmax_l.max();
}

inline void centralityStepLoop(
    Eigen::Index m, const value_type* VEGAM_RESTRICT Addxd, const value_type* VEGAM_RESTRICT sd,
    const value_type* VEGAM_RESTRICT yd, const value_type* VEGAM_RESTRICT dsd,
    const value_type* VEGAM_RESTRICT dyd, const value_type* VEGAM_RESTRICT Dd,
    const value_type* VEGAM_RESTRICT tmpd, value_type& ap_try, value_type& ad_try) {
  Lanes ap_l(infty), ad_l(infty);
  Eigen::Index i = 0;
  for (; i + kLanes <= m; i += kLanes) {
#pragma omp simd
    for (int l = 0; l < kLanes; ++l) {
      const Eigen::Index k = i + l;
      const value_type a = Addxd[k];
      const value_type ds_try = dsd[k] - a;
      const value_type dy_try = dyd[k] + Dd[k] * a + tmpd[k];
      ap_l[l] = std::min(ap_l[l], stepBound(sd[k], ds_try));
      ad_l[l] = std::min(ad_l[l], stepBound(yd[k], dy_try));
    }
  }
  for (; i < m; ++i) {
    const value_type a = Addxd[i];
    const value_type ds_try = dsd[i] - a;
    const value_type dy_try = dyd[i] + Dd[i] * a + tmpd[i];
    ap_l[0] = std::min(ap_l[0], stepBound(sd[i], ds_try));
    ad_l[0] = std::min(ad_l[0], stepBound(yd[i], dy_try));
  }
  ap_try = std::min(1.0, 0.995 * ap_l.min());
  ad_try = std::min(1.0, 0.995 * ad_l.min());
}
}  // namespace

void BandedLP::reset(Eigen::Index n) {
  m_n = n;
  m_rows.clear();
  m_absCosts.clear();
  m_hasBounds = false;
  m_hasWideAbsCost = false;
}

void BandedLP::setVariableBounds(const Vector& lb, const Vector& ub) {
  if (lb.size() != m_n || ub.size() != m_n || !lb.allFinite() || !ub.allFinite() ||
      !(lb.array() <= ub.array()).all())
    throw std::invalid_argument("BandedLP: invalid variable bounds.");
  m_lb = lb;
  m_ub = ub;
  m_hasBounds = m_n > 0;
}

void BandedLP::addAbsoluteCost(Eigen::Index start, const value_type* coefs, value_type target,
                               value_type weight, int width) {
  if (start < 0 || start >= m_n || width < 1 || width > B || !std::isfinite(weight) || weight < 0 ||
      !std::isfinite(target))
    throw std::invalid_argument("BandedLP: invalid absolute-value cost.");
  if (weight == 0) return;
  const Eigen::Index nn = nbInternalVars();
  const int maxW = (width <= W) ? W : B;
  const Eigen::Index s = std::min(start, nn - maxW);
  const Eigen::Index offset = start - s;
  AbsoluteCost cost{s, {}, target, weight, B};
  for (int w = 0; w < B; ++w) {
    const Eigen::Index src = w - offset;
    const value_type c = (src >= 0 && src < width) ? coefs[src] : 0.0;
    if (!std::isfinite(c))
      throw std::invalid_argument("BandedLP: non-finite absolute-value cost coefficient.");
    cost.coef[w] = c;
  }
  cost.width = (cost.coef[4] == 0 && cost.coef[5] == 0) ? W : B;
  if (cost.width > W) m_hasWideAbsCost = true;
  m_absCosts.push_back(cost);
}

void BandedLP::addRow(Eigen::Index start, const value_type* coefs, value_type rhs) {
  const Eigen::Index nn = nbInternalVars();
  if (start >= 0 && start <= nn - W) {
    m_rows.push_back({start, {coefs[0], coefs[1], coefs[2], coefs[3]}, rhs});
    return;
  }
  const Eigen::Index s = std::min(std::max<Eigen::Index>(start, 0), nn - W);
  const Eigen::Index offset = start - s;
  Row row{s, {}, rhs};
  for (int w = 0; w < W; ++w) {
    const Eigen::Index src = w - offset;
    row.coef[w] = (src >= 0 && src < W) ? coefs[src] : 0.0;
  }
  m_rows.push_back(row);
}

inline void multiplyGroups(const value_type* VEGAM_RESTRICT a0, const value_type* VEGAM_RESTRICT a1,
                           const value_type* VEGAM_RESTRICT a2, const value_type* VEGAM_RESTRICT a3,
                           const value_type* VEGAM_RESTRICT x, value_type* VEGAM_RESTRICT o,
                           Eigen::Index s, Eigen::Index r0, Eigen::Index r1) {
  const value_type x0 = x[s], x1 = x[s + 1], x2 = x[s + 2], x3 = x[s + 3];
#pragma omp simd
  for (Eigen::Index r = r0; r < r1; ++r) o[r] = a0[r] * x0 + a1[r] * x1 + a2[r] * x2 + a3[r] * x3;
}

inline void multiplyTransposedGroup(const value_type* VEGAM_RESTRICT a0,
                                    const value_type* VEGAM_RESTRICT a1,
                                    const value_type* VEGAM_RESTRICT a2,
                                    const value_type* VEGAM_RESTRICT a3,
                                    const value_type* VEGAM_RESTRICT yd,
                                    value_type* VEGAM_RESTRICT o, Eigen::Index s, Eigen::Index r0,
                                    Eigen::Index r1) {
  value_type t0 = 0, t1 = 0, t2 = 0, t3 = 0;
#pragma omp simd reduction(+ : t0, t1, t2, t3)
  for (Eigen::Index r = r0; r < r1; ++r) {
    const value_type yr = yd[r];
    t0 += a0[r] * yr;
    t1 += a1[r] * yr;
    t2 += a2[r] * yr;
    t3 += a3[r] * yr;
  }
  o[s] += t0;
  o[s + 1] += t1;
  o[s + 2] += t2;
  o[s + 3] += t3;
}

template <int Band>
inline void accumulateGroup(const value_type* VEGAM_RESTRICT a0,
                            const value_type* VEGAM_RESTRICT a1,
                            const value_type* VEGAM_RESTRICT a2,
                            const value_type* VEGAM_RESTRICT a3,
                            const value_type* VEGAM_RESTRICT dd,
                            const value_type* VEGAM_RESTRICT tmpd, value_type* VEGAM_RESTRICT L,
                            value_type* VEGAM_RESTRICT rhss, Eigen::Index r0, Eigen::Index r1) {
  value_type c00 = 0, c10 = 0, c11 = 0, c20 = 0, c21 = 0, c22 = 0, c30 = 0, c31 = 0, c32 = 0,
             c33 = 0;
  value_type t0 = 0, t1 = 0, t2 = 0, t3 = 0;
#pragma omp simd reduction(+ : c00, c10, c11, c20, c21, c22, c30, c31, c32, c33, t0, t1, t2, t3)
  for (Eigen::Index r = r0; r < r1; ++r) {
    const value_type dr = dd[r];
    const value_type tr = tmpd[r];
    const value_type r0v = a0[r], r1v = a1[r], r2v = a2[r], r3v = a3[r];
    const value_type w0 = dr * r0v, w1 = dr * r1v, w2 = dr * r2v, w3 = dr * r3v;
    c00 += w0 * r0v;
    c10 += w1 * r0v;
    c11 += w1 * r1v;
    c20 += w2 * r0v;
    c21 += w2 * r1v;
    c22 += w2 * r2v;
    c30 += w3 * r0v;
    c31 += w3 * r1v;
    c32 += w3 * r2v;
    c33 += w3 * r3v;
    t0 += r0v * tr;
    t1 += r1v * tr;
    t2 += r2v * tr;
    t3 += r3v * tr;
  }
  L[0] += c00;
  L[Band + 1] += c10;
  L[Band] += c11;
  L[2 * Band + 2] += c20;
  L[2 * Band + 1] += c21;
  L[2 * Band] += c22;
  L[3 * Band + 3] += c30;
  L[3 * Band + 2] += c31;
  L[3 * Band + 1] += c32;
  L[3 * Band] += c33;
  rhss[0] += t0;
  rhss[1] += t1;
  rhss[2] += t2;
  rhss[3] += t3;
}

void BandedLP::groupRows() {
  // Counting sort of the rows by start column (stable, O(rows + n)).
  const Eigen::Index nn = nbInternalVars();
  const Eigen::Index m = nbRows();
  const Eigen::Index K = nbAbsoluteCosts();
  const Eigen::Index mBase = m + 2 * K;
  const Eigen::Index mTotal = mBase + (m_hasBounds ? 2 * m_n : 0);
  const Eigen::Index groups = nn - W + 1;
  m_groupBegin.assign(groups + 1, 0);
  for (const Row& row : m_rows) ++m_groupBegin[row.start + 1];
  for (Eigen::Index g = 0; g < groups; ++g) m_groupBegin[g + 1] += m_groupBegin[g];
  m_next.assign(m_groupBegin.begin(), m_groupBegin.end() - 1);
  for (int w = 0; w < W; ++w) m_a[w].resize(m);
  m_b.resize(mTotal);
  for (const Row& row : m_rows) {
    const Eigen::Index dst = m_next[row.start]++;
    for (int w = 0; w < W; ++w) m_a[w][dst] = row.coef[w];
    m_b[dst] = row.rhs;
  }
  // Rows c^T x - t <= d and -c^T x - t <= -d of each absolute-value cost.
  for (Eigen::Index k = 0; k < K; ++k) {
    m_b[m + 2 * k] = m_absCosts[k].target;
    m_b[m + 2 * k + 1] = -m_absCosts[k].target;
  }
  if (m_hasBounds) {
    value_type* bd = m_b.data() + mBase;
    const value_type* lbd = m_lb.data();
    const value_type* ubd = m_ub.data();
#pragma omp simd
    for (Eigen::Index j = 0; j < m_n; ++j) {
      bd[j] = ubd[j];
      bd[m_n + j] = -lbd[j];
    }
  }
}

void BandedLP::multiply(const Vector& x, Vector& out) const {
  const Eigen::Index m = nbRows();
  const Eigen::Index K = nbAbsoluteCosts();
  const Eigen::Index mBase = m + 2 * K;
  const Eigen::Index nn = nbInternalVars();
  out.resize(mBase + (m_hasBounds ? 2 * m_n : 0));
  const value_type *a0 = m_a[0].data(), *a1 = m_a[1].data(), *a2 = m_a[2].data(),
                   *a3 = m_a[3].data();
  const value_type* xd = x.data();
  value_type* o = out.data();
  const Eigen::Index groups = static_cast<Eigen::Index>(m_groupBegin.size()) - 1;
  for (Eigen::Index s = 0; s < groups; ++s) {
    const Eigen::Index r0 = m_groupBegin[s], r1 = m_groupBegin[s + 1];
    if (r0 != r1) multiplyGroups(a0, a1, a2, a3, xd, o, s, r0, r1);
  }
  for (Eigen::Index k = 0; k < K; ++k) {
    const AbsoluteCost& ac = m_absCosts[k];
    const value_type* c = ac.coef.data();
    const value_type* xs = xd + ac.start;
    value_type v = 0;
    if (ac.width == W)
      v = c[0] * xs[0] + c[1] * xs[1] + c[2] * xs[2] + c[3] * xs[3];
    else
      v = (c[0] * xs[0] + c[1] * xs[1] + c[2] * xs[2]) +
          (c[3] * xs[3] + c[4] * xs[4] + c[5] * xs[5]);
    const value_type t = xd[nn + k];
    o[m + 2 * k] = v - t;
    o[m + 2 * k + 1] = -v - t;
  }
  if (m_hasBounds) {
    value_type* ob = o + mBase;
#pragma omp simd
    for (Eigen::Index j = 0; j < m_n; ++j) {
      ob[j] = xd[j];
      ob[m_n + j] = -xd[j];
    }
  }
}

void BandedLP::multiplyTransposed(const Vector& y, Vector& out) const {
  const Eigen::Index nn = nbInternalVars();
  const Eigen::Index m = nbRows();
  const Eigen::Index K = nbAbsoluteCosts();
  const Eigen::Index mBase = m + 2 * K;
  out.setZero(nn + K);
  const value_type *a0 = m_a[0].data(), *a1 = m_a[1].data(), *a2 = m_a[2].data(),
                   *a3 = m_a[3].data();
  const value_type* yd = y.data();
  value_type* o = out.data();
  const Eigen::Index groups = static_cast<Eigen::Index>(m_groupBegin.size()) - 1;
  for (Eigen::Index s = 0; s < groups; ++s) {
    const Eigen::Index r0 = m_groupBegin[s], r1 = m_groupBegin[s + 1];
    if (r0 != r1) multiplyTransposedGroup(a0, a1, a2, a3, yd, o, s, r0, r1);
  }
  for (Eigen::Index k = 0; k < K; ++k) {
    const AbsoluteCost& ac = m_absCosts[k];
    const value_type* c = ac.coef.data();
    value_type* os = o + ac.start;
    const value_type y1 = yd[m + 2 * k], y2 = yd[m + 2 * k + 1];
    const value_type diff = y1 - y2;
    if (ac.width == W) {
      for (int w = 0; w < W; ++w) os[w] += c[w] * diff;
    } else {
      for (int w = 0; w < B; ++w) os[w] += c[w] * diff;
    }
    o[nn + k] = -(y1 + y2);
  }
  if (m_hasBounds) {
    const value_type* yb = yd + mBase;
#pragma omp simd
    for (Eigen::Index j = 0; j < m_n; ++j) o[j] += yb[j] - yb[m_n + j];
  }
}

template <int Band>
bool BandedLP::factorNormalMatrixT(const Vector& d, const Vector& tmp, Vector& rhs) {
  const Eigen::Index nn = nbInternalVars();
  const Eigen::Index K = nbAbsoluteCosts();
  m_L.assign(nn * Band, 0.0);
  rhs.setZero(nn + K);
  // Accumulate A^T D A and predictor A^T tmp in one pass over the grouped rows.
  const value_type *a0 = m_a[0].data(), *a1 = m_a[1].data(), *a2 = m_a[2].data(),
                   *a3 = m_a[3].data();
  const value_type* dd = d.data();
  const value_type* tmpd = tmp.data();
  value_type* Ld = m_L.data();
  value_type* rhss = rhs.data();
  const Eigen::Index groups = static_cast<Eigen::Index>(m_groupBegin.size()) - 1;
  for (Eigen::Index s = 0; s < groups; ++s) {
    const Eigen::Index r0 = m_groupBegin[s], r1 = m_groupBegin[s + 1];
    if (r0 != r1) accumulateGroup<Band>(a0, a1, a2, a3, dd, tmpd, Ld + s * Band, rhss + s, r0, r1);
  }
  if (K > 0) {
    // Schur complement eliminating auxiliary variable t adds 4 d1 d2 / (d1 + d2) c c^T.
    const Eigen::Index m = nbRows();
    m_absInvDiag.resize(K);
    m_absOff.resize(K);
    m_absRatio.resize(K);
    for (Eigen::Index k = 0; k < K; ++k) {
      const value_type d1 = dd[m + 2 * k], d2 = dd[m + 2 * k + 1];
      const value_type sum = d1 + d2;
      if (!(sum > 0) || !std::isfinite(sum)) return false;
      const value_type invSum = 1.0 / sum;
      const value_type off = d2 - d1;
      m_absInvDiag[k] = invSum;
      m_absOff[k] = off;
      m_absRatio[k] = off * invSum;
      const value_type weight = 4 * d1 * (d2 * invSum);
      const AbsoluteCost& ac = m_absCosts[k];
      const value_type* c = ac.coef.data();
      const Eigen::Index st = ac.start;
      value_type* L = m_L.data() + st * Band;
      const value_type t1 = tmpd[m + 2 * k], t2 = tmpd[m + 2 * k + 1];
      const value_type diff = t1 - t2;
      value_type* rk = rhss + st;
      if (ac.width == W) {
        for (int i = 0; i < W; ++i) {
          rk[i] += c[i] * diff;
          if (c[i] == 0) continue;
          const value_type wi = weight * c[i];
          for (int j = 0; j <= i; ++j) L[i * Band + (i - j)] += wi * c[j];
        }
      } else {
        if constexpr (Band == B) {
          for (int i = 0; i < B; ++i) {
            rk[i] += c[i] * diff;
            if (c[i] == 0) continue;
            const value_type wi = weight * c[i];
            for (int j = 0; j <= i; ++j) L[i * B + (i - j)] += wi * c[j];
          }
        }
      }
      rhss[nn + k] = -(t1 + t2);
    }
  }
  if (m_hasBounds) {
    const Eigen::Index mBase = nbRows() + 2 * nbAbsoluteCosts();
    const value_type* db = dd + mBase;
    const value_type* tb = tmpd + mBase;
#pragma omp simd
    for (Eigen::Index j = 0; j < m_n; ++j) {
      Ld[j * Band] += db[j] + db[m_n + j];
      rhss[j] += tb[j] - tb[m_n + j];
    }
  }
  value_type max_diag = 0;
  for (Eigen::Index i = 0; i < nn; ++i) max_diag = std::max(max_diag, m_L[i * Band]);
  if (!(max_diag > 0) || !std::isfinite(max_diag)) return false;
  const value_type reg = 1e-13 * max_diag;
  // In-place unit-diagonal banded LDL^T (L_ii = 1, D_i stored as 1 / D_i in m_invD).
  // Eliminates sqrt from factorization and diagonal multiplies from triangular recurrences.
  // Prologue handles rows j < Band - 1; the interior is unrolled with balanced trees.
  constexpr int Sub = Band - 1;
  m_invD.resize(nn);
  value_type* invD = m_invD.data();
  value_type v[Sub];
  for (Eigen::Index j = 0; j < Sub; ++j) {
    for (Eigen::Index i = 0; i < j; ++i) {
      value_type s = Ld[j * Band + (j - i)];
      for (Eigen::Index k = 0; k < i; ++k) s -= v[k] * Ld[i * Band + (i - k)];
      v[i] = s;
      Ld[j * Band + (j - i)] = s * invD[i];
    }
    value_type diag = Ld[j * Band];
    for (Eigen::Index k = 0; k < j; ++k) diag -= Ld[j * Band + (j - k)] * v[k];
    invD[j] = 1.0 / (std::max(diag, reg) + reg);
  }
  if constexpr (Band == B) {
    for (Eigen::Index j = 5; j < nn; ++j) {
      value_type* Lj = Ld + j * 6;
      const value_type* Lm1 = Lj - 6;
      const value_type* Lm2 = Lj - 12;
      const value_type* Lm3 = Lj - 18;
      const value_type* Lm4 = Lj - 24;
      const value_type v5 = Lj[5];
      const value_type l5 = v5 * invD[j - 5];
      const value_type v4 = Lj[4] - v5 * Lm4[1];
      const value_type l4 = v4 * invD[j - 4];
      const value_type v3 = Lj[3] - (v5 * Lm3[2] + v4 * Lm3[1]);
      const value_type l3 = v3 * invD[j - 3];
      const value_type v2 = Lj[2] - (v5 * Lm2[3] + v4 * Lm2[2]) - v3 * Lm2[1];
      const value_type l2 = v2 * invD[j - 2];
      const value_type v1 = Lj[1] - (v5 * Lm1[4] + v4 * Lm1[3]) - (v3 * Lm1[2] + v2 * Lm1[1]);
      const value_type l1 = v1 * invD[j - 1];
      const value_type sum = Lj[0] - ((l5 * v5 + l4 * v4) + (l3 * v3 + l2 * v2) + l1 * v1);
      Lj[5] = l5;
      Lj[4] = l4;
      Lj[3] = l3;
      Lj[2] = l2;
      Lj[1] = l1;
      invD[j] = 1.0 / (std::max(sum, reg) + reg);
    }
  } else {
    for (Eigen::Index j = 3; j < nn; ++j) {
      value_type* Lj = Ld + j * 4;
      const value_type* Lm1 = Lj - 4;
      const value_type* Lm2 = Lj - 8;
      const value_type v3 = Lj[3];
      const value_type l3 = v3 * invD[j - 3];
      const value_type v2 = Lj[2] - v3 * Lm2[1];
      const value_type l2 = v2 * invD[j - 2];
      const value_type v1 = Lj[1] - (v3 * Lm1[2] + v2 * Lm1[1]);
      const value_type l1 = v1 * invD[j - 1];
      const value_type sum = Lj[0] - (l3 * v3 + l2 * v2 + l1 * v1);
      Lj[3] = l3;
      Lj[2] = l2;
      Lj[1] = l1;
      invD[j] = 1.0 / (std::max(sum, reg) + reg);
    }
  }
  // Transposed off-diagonal upper band for contiguous backward substitution.
  m_U.resize(static_cast<std::size_t>(nn) * Sub);
  value_type* Ud = m_U.data();
  const Eigen::Index full = nn - Sub;
  for (Eigen::Index i = 0; i < full; ++i) {
    value_type* Ui = Ud + i * Sub;
    for (int off = 1; off < Band; ++off) Ui[off - 1] = Ld[(i + off) * Band + off];
  }
  for (Eigen::Index i = full; i < nn; ++i) {
    value_type* Ui = Ud + i * Sub;
    for (int off = 1; off < Band; ++off)
      Ui[off - 1] = (i + off < nn) ? Ld[(i + off) * Band + off] : 0.0;
  }
  return true;
}

bool BandedLP::factorNormalMatrix(const Vector& d, const Vector& tmp, Vector& rhs) {
  return m_hasWideAbsCost ? factorNormalMatrixT<B>(d, tmp, rhs)
                          : factorNormalMatrixT<W>(d, tmp, rhs);
}

template <int Band>
void BandedLP::solveNormalT(Vector& rhs) {
  const Eigen::Index nn = nbInternalVars();
  const Eigen::Index K = nbAbsoluteCosts();
  value_type* r = rhs.data();
  if (K > 0) {
    // Block elimination of the auxiliary variables of the absolute-value
    // costs (see factorNormalMatrix).
    for (Eigen::Index k = 0; k < K; ++k) {
      const AbsoluteCost& ac = m_absCosts[k];
      const value_type* c = ac.coef.data();
      value_type* rk = r + ac.start;
      const value_type g = m_absRatio[k] * r[nn + k];
      if (ac.width == W) {
        for (int w = 0; w < W; ++w) rk[w] -= g * c[w];
      } else {
        if constexpr (Band == B) {
          for (int w = 0; w < B; ++w) rk[w] -= g * c[w];
        }
      }
    }
  }
  constexpr int Sub = Band - 1;
  const value_type* L = m_L.data();
  const value_type* U = m_U.data();
  const value_type* invD = m_invD.data();
  // Unit-diagonal forward substitution with sliding registers and tree reduction
  // so only (old - L1 * r1) lies on the serial loop-carried dependency chain.
  for (Eigen::Index i = 0; i < Sub; ++i) {
    value_type v = r[i];
    const value_type* Li = L + i * Band;
    for (Eigen::Index k = 0; k < i; ++k) v -= Li[i - k] * r[k];
    r[i] = v;
  }
  if constexpr (Band == B) {
    value_type r1 = r[4], r2 = r[3], r3 = r[2], r4 = r[1], r5 = r[0];
    for (Eigen::Index i = 5; i < nn; ++i) {
      const value_type* Li = L + i * 6;
      const value_type old = (r[i] - (Li[2] * r2 + Li[3] * r3)) - (Li[4] * r4 + Li[5] * r5);
      const value_type r0 = old - Li[1] * r1;
      r[i] = r0;
      r5 = r4;
      r4 = r3;
      r3 = r2;
      r2 = r1;
      r1 = r0;
    }
  } else {
    value_type r1 = r[2], r2 = r[1], r3 = r[0];
    for (Eigen::Index i = 3; i < nn; ++i) {
      const value_type* Li = L + i * 4;
      const value_type old = r[i] - (Li[2] * r2 + Li[3] * r3);
      const value_type r0 = old - Li[1] * r1;
      r[i] = r0;
      r3 = r2;
      r2 = r1;
      r1 = r0;
    }
  }
#pragma omp simd
  for (Eigen::Index i = 0; i < nn; ++i) r[i] *= invD[i];
  // Unit-diagonal backward substitution over contiguous transposed upper band m_U.
  for (Eigen::Index i = nn - 1; i > nn - Band; --i) {
    value_type v = r[i];
    const value_type* Ui = U + i * Sub;
    for (Eigen::Index off = 0; i + 1 + off < nn; ++off) v -= Ui[off] * r[i + 1 + off];
    r[i] = v;
  }
  if constexpr (Band == B) {
    value_type r1 = r[nn - 5], r2 = r[nn - 4], r3 = r[nn - 3], r4 = r[nn - 2], r5 = r[nn - 1];
    for (Eigen::Index i = nn - 6; i >= 0; --i) {
      const value_type* Ui = U + i * 5;
      const value_type old = (r[i] - (Ui[1] * r2 + Ui[2] * r3)) - (Ui[3] * r4 + Ui[4] * r5);
      const value_type r0 = old - Ui[0] * r1;
      r[i] = r0;
      r5 = r4;
      r4 = r3;
      r3 = r2;
      r2 = r1;
      r1 = r0;
    }
  } else {
    value_type r1 = r[nn - 3], r2 = r[nn - 2], r3 = r[nn - 1];
    for (Eigen::Index i = nn - 4; i >= 0; --i) {
      const value_type* Ui = U + i * 3;
      const value_type old = r[i] - (Ui[1] * r2 + Ui[2] * r3);
      const value_type r0 = old - Ui[0] * r1;
      r[i] = r0;
      r3 = r2;
      r2 = r1;
      r1 = r0;
    }
  }
  if (K > 0) {
    for (Eigen::Index k = 0; k < K; ++k) {
      const AbsoluteCost& ac = m_absCosts[k];
      const value_type* c = ac.coef.data();
      const value_type* xs = r + ac.start;
      value_type v = 0;
      if (ac.width == W)
        v = c[0] * xs[0] + c[1] * xs[1] + c[2] * xs[2] + c[3] * xs[3];
      else if constexpr (Band == B)
        v = (c[0] * xs[0] + c[1] * xs[1] + c[2] * xs[2]) +
            (c[3] * xs[3] + c[4] * xs[4] + c[5] * xs[5]);
      r[nn + k] = (r[nn + k] - m_absOff[k] * v) * m_absInvDiag[k];
    }
  }
}

void BandedLP::solveNormal(Vector& rhs) {
  if (m_hasWideAbsCost)
    solveNormalT<B>(rhs);
  else
    solveNormalT<W>(rhs);
}

void BandedLP::fusedCorrectorRhsMultiplyTransposed(value_type smu, Vector& out) {
  const Eigen::Index nn = nbInternalVars();
  const Eigen::Index m = nbRows();
  const Eigen::Index K = nbAbsoluteCosts();
  out.setZero(nn + K);
  const value_type *a0 = m_a[0].data(), *a1 = m_a[1].data(), *a2 = m_a[2].data(),
                   *a3 = m_a[3].data();
  const value_type* dsd = m_ds.data();
  const value_type* dyd = m_dy.data();
  const value_type* sd = m_s.data();
  const value_type* yd = m_y.data();
  const value_type* tmpd = m_tmp.data();
  value_type* zd = m_z.data();
  value_type* o = out.data();
  const Eigen::Index groups = static_cast<Eigen::Index>(m_groupBegin.size()) - 1;
  for (Eigen::Index s = 0; s < groups; ++s) {
    const Eigen::Index r0 = m_groupBegin[s], r1 = m_groupBegin[s + 1];
    if (r0 != r1)
      fusedCorrectorRhsGroup(a0, a1, a2, a3, dsd, dyd, sd, yd, tmpd, zd, o, smu, s, r0, r1);
  }
  for (Eigen::Index k = 0; k < K; ++k) {
    const AbsoluteCost& ac = m_absCosts[k];
    const value_type* c = ac.coef.data();
    value_type* os = o + ac.start;
    const Eigen::Index i1 = m + 2 * k, i2 = i1 + 1;
    const value_type c1 = (dsd[i1] * dyd[i1] - smu) / sd[i1];
    const value_type c2 = (dsd[i2] * dyd[i2] - smu) / sd[i2];
    zd[i1] = yd[i1] + c1;
    zd[i2] = yd[i2] + c2;
    const value_type tm1 = tmpd[i1] - c1, tm2 = tmpd[i2] - c2;
    const value_type diff = tm1 - tm2;
    if (ac.width == W) {
      for (int w = 0; w < W; ++w) os[w] += c[w] * diff;
    } else {
      for (int w = 0; w < B; ++w) os[w] += c[w] * diff;
    }
    o[nn + k] = -(tm1 + tm2);
  }
  if (m_hasBounds) {
    const Eigen::Index mBase = m + 2 * K;
#pragma omp simd
    for (Eigen::Index j = 0; j < m_n; ++j) {
      const Eigen::Index iu = mBase + j, il = iu + m_n;
      const value_type cu = (dsd[iu] * dyd[iu] - smu) / sd[iu];
      const value_type cl = (dsd[il] * dyd[il] - smu) / sd[il];
      zd[iu] = yd[iu] + cu;
      zd[il] = yd[il] + cl;
      o[j] += (tmpd[iu] - cu) - (tmpd[il] - cl);
    }
  }
}

// Gondzio multiple centrality correctors reusing the factored band m_L.
void BandedLP::improveCentrality(value_type mu, value_type sigma, value_type& ap, value_type& ad) {
  const Eigen::Index m = m_s.size();
  const value_type* sd = m_s.data();
  const value_type* yd = m_y.data();
  const value_type* Dd = m_scaling.data();
  value_type* dsd = m_ds.data();
  value_type* dyd = m_dy.data();
  value_type* Adxd = m_Adx.data();
  value_type* tmpd = m_tmp.data();
  constexpr value_type kBetaMin = 0.1;
  constexpr value_type kBetaMax = 10.0;
  const value_type lo_t = kBetaMin * std::max(sigma, 1e-4) * mu;
  for (int corr = 0; corr < m_options.max_correctors; ++corr) {
    const value_type ap_t = std::min(1.0, 1.15 * ap + 0.15);
    const value_type ad_t = std::min(1.0, 1.15 * ad + 0.15);
    const value_type mu_hi = std::max(sigma, 1.0 - 0.5 * (ap_t + ad_t)) * mu;
    const value_type hi_t = kBetaMax * mu_hi;
    const value_type tmax = centralityTargetLoop(m, sd, yd, dsd, dyd, tmpd, ap_t, ad_t, lo_t, hi_t);
    if (!(tmax > 0) || !std::isfinite(tmax)) break;
    multiplyTransposed(m_tmp, m_ddx);
    m_ddx = -m_ddx;
    solveNormal(m_ddx);
    if (!m_ddx.allFinite()) break;
    multiply(m_ddx, m_Addx);
    const value_type* Addxd = m_Addx.data();
    value_type ap_try, ad_try;
    centralityStepLoop(m, Addxd, sd, yd, dsd, dyd, Dd, tmpd, ap_try, ad_try);
    if (!std::isfinite(ap_try) || !std::isfinite(ad_try)) break;
    const value_type min_cur = std::min(ap, ad);
    const value_type min_new = std::min(ap_try, ad_try);
    if (!(min_new >= std::max(1.05 * min_cur, min_cur + 0.02) && ap_try >= 0.95 * ap &&
          ad_try >= 0.95 * ad))
      break;
    m_dx += m_ddx;
#pragma omp simd
    for (Eigen::Index i = 0; i < m; ++i) {
      const value_type a = Addxd[i];
      Adxd[i] += a;
      dsd[i] -= a;
      dyd[i] += Dd[i] * a + tmpd[i];
    }
    ap = ap_try;
    ad = ad_try;
    if (std::min(ap, ad) >= 0.80) break;
  }
}

BandedLP::Status BandedLP::solve(const Vector& f_in, Vector& x_out, WarmStart* warm) {
  const Eigen::Index K = nbAbsoluteCosts();
  const Eigen::Index m = nbRows() + 2 * K + (m_hasBounds ? 2 * m_n : 0);
  m_iterations = 0;
  if (m_n == 0) return Status::Optimal;
  if (m == 0) return Status::NumericalFailure;
  groupRows();
  const Eigen::Index nn = nbInternalVars();
  const Vector& b = m_b;
  m_f.setZero(nn + K);
  m_x.setZero(nn + K);
  Vector& f = m_f;
  Vector& x = m_x;
  f.head(m_n) = f_in;
  const bool useWarm =
      warm != nullptr && warm->valid() && warm->x.size() == m_n && warm->s.size() == m;
  if (useWarm)
    x.head(m_n) = warm->x;
  else if (x_out.size() == m_n)
    x.head(m_n) = x_out;
  if (b.hasNaN() || f.hasNaN() || x.hasNaN()) return Status::NumericalFailure;
  for (Eigen::Index k = 0; k < K; ++k) {
    const value_type* c = m_absCosts[k].coef.data();
    value_type v = -m_absCosts[k].target;
    for (int w = 0; w < m_absCosts[k].width; ++w) v += c[w] * x[m_absCosts[k].start + w];
    const value_type w = m_absCosts[k].weight;
    x[nn + k] = std::abs(v) + std::min(1.0, std::max(1e-4, 2e-2 / w));
    f[nn + k] = w;
  }

  multiply(x, m_Ax);
  if (useWarm) {
    // Shifted primal-dual warm start (HALO-LP / ODYN-style): preserve active-set
    // scaling while shifting s, y away from zero by the initial residual magnitude
    // so the normal equations stay well-conditioned.
    value_type rp0 = 0;
    for (Eigen::Index i = 0; i < m; ++i) rp0 = std::max(rp0, m_Ax[i] - b[i]);
    m_y.resize(m);
    for (Eigen::Index i = 0; i < m; ++i) m_y[i] = std::max(warm->y[i], 0.0);
    multiplyTransposed(m_y, m_rd);
    m_rd += f;
    const value_type rd0 = m_rd.cwiseAbs().maxCoeff();
    const value_type tau = std::min<value_type>(1.0, std::max<value_type>({1e-4, rp0, rd0}));
    m_s.resize(m);
    for (Eigen::Index i = 0; i < m; ++i) {
      value_type si = std::max(b[i] - m_Ax[i], tau);
      value_type yi = std::max(warm->y[i], tau);
      // Bound initial D_i = y_i / s_i to keep the first LDL^T well-conditioned.
      if (yi > 1e6 * si) si = yi * 1e-6;
      if (si > 1e6 * yi) yi = si * 1e-6;
      m_s[i] = si;
      m_y[i] = yi;
    }
    for (Eigen::Index k = 0; k < K; ++k) {
      const value_type w = m_absCosts[k].weight;
      const Eigen::Index i1 = nbRows() + 2 * k, i2 = i1 + 1;
      const value_type y1 = std::min(std::max(warm->y[i1], 0.05 * w), 0.95 * w);
      m_y[i1] = y1;
      m_y[i2] = w - y1;
    }
  } else {
    m_s = (b - m_Ax).cwiseMax(1e-2);
    m_y.resize(m);
    const Eigen::Index mRows = nbRows();
    const Eigen::Index mBase = mRows + 2 * K;
    for (Eigen::Index i = 0; i < mRows; ++i)
      m_y[i] = std::min<value_type>(1.0, std::max<value_type>(1e-3, 0.1 / m_s[i]));
    for (Eigen::Index i = mBase; i < m; ++i)
      m_y[i] = std::min<value_type>(1.0, std::max<value_type>(1e-3, 0.1 / m_s[i]));
    // Start with y1 = y2 = w / 2 so y1 + y2 = w holds from iteration 0.
    for (Eigen::Index k = 0; k < K; ++k)
      m_y[mRows + 2 * k] = m_y[mRows + 2 * k + 1] = 0.5 * m_absCosts[k].weight;
  }
  const value_type bnorm = b.cwiseAbs().maxCoeff();
  const value_type fnorm = f.cwiseAbs().maxCoeff();
  const bool feasibilityOnly = (fnorm == 0 && K == 0);
  const value_type tol = m_options.tolerance;
  Vector& D = m_scaling;

  Status status = Status::MaxIterations;
  value_type rp_best = infty;
  value_type bestGap = infty;
  int rp_stalled = 0;
  bool rowsUnconverged = false;
  m_rp.resize(m);
  m_tmp.resize(m);
  m_dy.resize(m);
  m_ds.resize(m);
  m_z.resize(m);
  m_Adx.resize(m);
  D.resize(m);
  value_type *rpd = m_rp.data(), *sd = m_s.data(), *yd = m_y.data(), *Dd = D.data(),
             *tmpd = m_tmp.data(), *dyd = m_dy.data(), *dsd = m_ds.data(), *Axd = m_Ax.data();
  const value_type* bd = b.data();
  // Predictor RHS simplifies: rd + A^T (D rp - y) = f + A^T D rp.
  for (; m_iterations < m_options.max_iterations; ++m_iterations) {
    value_type gap, rp;
    preparePredictorLoop(m, Axd, sd, yd, bd, rpd, Dd, tmpd, gap, rp);
    const value_type mu = gap / m;
    const value_type fx = f.dot(x);
    if (!std::isfinite(gap) || !std::isfinite(rp) || !std::isfinite(fx)) {
      status = Status::NumericalFailure;
      break;
    }
    if (m_options.abort_on_divergence && m_iterations >= 6 &&
        ((rp > 10 * tol * (1 + bnorm) && rp >= 0.9 * rp_best && gap > 2 * bestGap) ||
         (m_iterations >= 12 && gap > 1e2 * bestGap && gap > 10 * tol * (1 + std::abs(fx))))) {
      status = Status::NumericalFailure;
      break;
    }
    bestGap = std::min(bestGap, gap);
    if (rp < 0.9 * rp_best) {
      rp_best = rp;
      rp_stalled = 0;
    } else if ((rp > tol * (1 + bnorm) || rowsUnconverged) && ++rp_stalled >= 8) {
      status = Status::NumericalFailure;
      break;
    }
    if (feasibilityOnly && rp <= tol * (1 + bnorm)) {
      multiply(x, m_Ax);
      bool feasOk = true;
      for (Eigen::Index i = 0; i < m; ++i) {
        const value_type ax = Axd[i];
        // The predictor's max reduction can skip NaN residuals.
        const value_type residual = ax - bd[i];
        if (!std::isfinite(residual)) {
          status = Status::NumericalFailure;
          break;
        }
        if (residual > tol * (1 + std::abs(bd[i]) + std::abs(ax))) {
          feasOk = false;
          break;
        }
      }
      if (status == Status::NumericalFailure) break;
      if (feasOk) {
        status = Status::Optimal;
        break;
      }
      for (Eigen::Index i = 0; i < m; ++i) {
        const value_type r = Axd[i] + sd[i] - bd[i];
        rpd[i] = r;
        tmpd[i] = Dd[i] * r;
      }
    }
    if (rp <= tol * (1 + bnorm) && gap <= tol * (1 + std::abs(fx))) {
      multiplyTransposed(m_y, m_rd);
      m_rd += f;
      const value_type rd = m_rd.cwiseAbs().maxCoeff();
      const bool dualConverged =
          rd <= tol * (1 + fnorm) ||
          (rd <= 1e-2 * (1 + fnorm) && gap <= 1e-3 * tol * (1 + std::abs(fx)));
      // Verify per-row primal residuals (global bnorm can mask small rows) and
      // recompute A*x directly to catch incremental drift before accepting.
      if (dualConverged) {
        rowsUnconverged = false;
        for (Eigen::Index i = 0; i < m; ++i)
          if (std::abs(rpd[i]) > tol * (1 + std::abs(bd[i]) + std::abs(Axd[i]))) {
            rowsUnconverged = true;
            break;
          }
        if (!rowsUnconverged) {
          multiply(x, m_Ax);
          const value_type rpTol = tol * (1 + bnorm);
          for (Eigen::Index i = 0; i < m; ++i) {
            const value_type ax = Axd[i];
            const value_type ar = std::abs(ax + sd[i] - bd[i]);
            if (!std::isfinite(ar) || ar > rpTol ||
                ar > tol * (1 + std::abs(bd[i]) + std::abs(ax))) {
              rowsUnconverged = true;
              break;
            }
          }
          if (!rowsUnconverged) {
            status = Status::Optimal;
            break;
          }
          // Refresh residuals and predictor RHS only when drift was detected.
          for (Eigen::Index i = 0; i < m; ++i) {
            const value_type r = Axd[i] + sd[i] - bd[i];
            rpd[i] = r;
            tmpd[i] = Dd[i] * r;
          }
        }
      }
    }

    if (!factorNormalMatrix(D, m_tmp, m_dx)) {
      status = Status::NumericalFailure;
      break;
    }

    // Predictor (affine scaling) direction: A^T (D rp) was fused into factorNormalMatrix.
    m_dx = -m_f - m_dx;
    solveNormal(m_dx);
    if (!m_dx.allFinite()) {
      status = Status::NumericalFailure;
      break;
    }
    multiply(m_dx, m_Adx);
    value_type ap_aff, ad_aff, S1, S2, S3;
    affineStepLoop(m, m_Adx.data(), rpd, sd, yd, dyd, dsd, ap_aff, ad_aff, S1, S2, S3);
    const value_type mu_aff = (gap + ap_aff * S1 + ad_aff * S2 + ap_aff * ad_aff * S3) / m;
    const value_type mu_ratio = mu > 0 ? std::min(1.0, std::max(0.0, mu_aff / mu)) : 0.0;
    const value_type sigma = mu_ratio * mu_ratio * mu_ratio;

    // Corrector: S^-1 r_c = z = y + c with c = (ds_aff * dy_aff - sigma mu) / s,
    // and the right-hand side is rd + A^T (D rp - z) = f + A^T (D rp - c).
    fusedCorrectorRhsMultiplyTransposed(sigma * mu, m_dx);
    m_dx = -m_f - m_dx;
    solveNormal(m_dx);
    if (!m_dx.allFinite()) {
      status = Status::NumericalFailure;
      break;
    }
    multiply(m_dx, m_Adx);
    value_type ap, ad;
    correctorStepLoop(m, m_Adx.data(), rpd, Dd, sd, yd, m_z.data(), dyd, dsd, ap, ad);
    if (!std::isfinite(ap) || !std::isfinite(ad)) {
      status = Status::NumericalFailure;
      break;
    }

    if (m_options.max_correctors > 0 && std::min(ap, ad) < 0.65 && mu > 0)
      improveCentrality(mu, sigma, ap, ad);
    x += ap * m_dx;
    const value_type* Adxd = m_Adx.data();
#pragma omp simd
    for (Eigen::Index i = 0; i < m; ++i) {
      Axd[i] += ap * Adxd[i];
      sd[i] = std::max(sd[i] + ap * dsd[i], 1e-300);
      yd[i] = std::max(yd[i] + ad * dyd[i], 1e-300);
    }
    if (!x.allFinite()) {
      status = Status::NumericalFailure;
      break;
    }
  }
  x_out = x.head(m_n);
  if (warm != nullptr && status == Status::Optimal) {
    warm->x = x_out;
    warm->s = m_s;
    warm->y = m_y;
  }
  return status;
}

}  // namespace solver
}  // namespace vegam
