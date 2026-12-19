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

template <class Body>
inline void forEachRowInLanes(Eigen::Index m, Body&& body) {
  Eigen::Index i = 0;
  for (; i + kLanes <= m; i += kLanes) {
#pragma omp simd
    for (int l = 0; l < kLanes; ++l) body(i + l, l);
  }
  for (; i < m; ++i) body(i, 0);
}
}  // namespace

void BandedLP::reset(Eigen::Index n) {
  m_n = n;
  m_rows.clear();
  m_absCosts.clear();
}

void BandedLP::addAbsoluteCost(Eigen::Index start, const value_type* coefs, value_type target,
                               value_type weight, int width) {
  if (start < 0 || start >= m_n || width < 1 || width > B || !std::isfinite(weight) || weight < 0 ||
      !std::isfinite(target))
    throw std::invalid_argument("BandedLP: invalid absolute-value cost.");
  if (weight == 0) return;
  const Eigen::Index nn = nbInternalVars();
  const Eigen::Index s = std::min(start, nn - B);
  const Eigen::Index offset = start - s;
  AbsoluteCost cost{s, {}, target, weight};
  for (int w = 0; w < B; ++w) {
    const Eigen::Index src = w - offset;
    const value_type c = (src >= 0 && src < width) ? coefs[src] : 0.0;
    if (!std::isfinite(c))
      throw std::invalid_argument("BandedLP: non-finite absolute-value cost coefficient.");
    cost.coef[w] = c;
  }
  m_absCosts.push_back(cost);
}

void BandedLP::addRow(Eigen::Index start, const value_type* coefs, value_type rhs) {
  const Eigen::Index nn = nbInternalVars();
  const Eigen::Index s = std::min(std::max<Eigen::Index>(start, 0), nn - W);
  const Eigen::Index offset = start - s;
  Row row{s, {}, rhs};
  for (int w = 0; w < W; ++w) {
    const Eigen::Index src = w - offset;
    row.coef[w] = (src >= 0 && src < W) ? coefs[src] : 0.0;
  }
  m_rows.push_back(row);
}

void BandedLP::groupRows() {
  // Counting sort of the rows by start column (stable, O(rows + n)).
  const Eigen::Index nn = nbInternalVars();
  const Eigen::Index m = nbRows();
  const Eigen::Index K = nbAbsoluteCosts();
  const Eigen::Index groups = nn - W + 1;
  m_groupBegin.assign(groups + 1, 0);
  for (const Row& row : m_rows) ++m_groupBegin[row.start + 1];
  for (Eigen::Index g = 0; g < groups; ++g) m_groupBegin[g + 1] += m_groupBegin[g];
  m_next.assign(m_groupBegin.begin(), m_groupBegin.end() - 1);
  for (int w = 0; w < W; ++w) m_a[w].resize(m);
  m_b.resize(m + 2 * K);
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
}

void BandedLP::multiply(const Vector& x, Vector& out) const {
  const Eigen::Index m = nbRows();
  const Eigen::Index K = nbAbsoluteCosts();
  const Eigen::Index nn = nbInternalVars();
  out.resize(m + 2 * K);
  const value_type *a0 = m_a[0].data(), *a1 = m_a[1].data(), *a2 = m_a[2].data(),
                   *a3 = m_a[3].data();
  value_type* o = out.data();
  const Eigen::Index groups = static_cast<Eigen::Index>(m_groupBegin.size()) - 1;
  for (Eigen::Index s = 0; s < groups; ++s) {
    const value_type x0 = x[s], x1 = x[s + 1], x2 = x[s + 2], x3 = x[s + 3];
    const Eigen::Index r0 = m_groupBegin[s], r1 = m_groupBegin[s + 1];
#pragma omp simd
    for (Eigen::Index r = r0; r < r1; ++r) o[r] = a0[r] * x0 + a1[r] * x1 + a2[r] * x2 + a3[r] * x3;
  }
  for (Eigen::Index k = 0; k < K; ++k) {
    const value_type* c = m_absCosts[k].coef.data();
    const value_type* xs = x.data() + m_absCosts[k].start;
    value_type v = 0;
    for (int w = 0; w < B; ++w) v += c[w] * xs[w];
    const value_type t = x[nn + k];
    o[m + 2 * k] = v - t;
    o[m + 2 * k + 1] = -v - t;
  }
}

void BandedLP::multiplyTransposed(const Vector& y, Vector& out) const {
  const Eigen::Index nn = nbInternalVars();
  const Eigen::Index m = nbRows();
  const Eigen::Index K = nbAbsoluteCosts();
  out.setZero(nn + K);
  const value_type *a0 = m_a[0].data(), *a1 = m_a[1].data(), *a2 = m_a[2].data(),
                   *a3 = m_a[3].data();
  const value_type* yd = y.data();
  value_type* o = out.data();
  const Eigen::Index groups = static_cast<Eigen::Index>(m_groupBegin.size()) - 1;
  for (Eigen::Index s = 0; s < groups; ++s) {
    const Eigen::Index r0 = m_groupBegin[s], r1 = m_groupBegin[s + 1];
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
  for (Eigen::Index k = 0; k < K; ++k) {
    const value_type* c = m_absCosts[k].coef.data();
    value_type* os = o + m_absCosts[k].start;
    const value_type y1 = yd[m + 2 * k], y2 = yd[m + 2 * k + 1];
    const value_type diff = y1 - y2;
    for (int w = 0; w < B; ++w) os[w] += c[w] * diff;
    o[nn + k] = -(y1 + y2);
  }
}

template <int Band>
bool BandedLP::factorNormalMatrixT(const Vector& d) {
  const Eigen::Index nn = nbInternalVars();
  m_L.assign(nn * Band, 0.0);
  // Accumulate A^T D A: entry (i, i - k) at m_L[i * Band + k].
  // The rows of group s only touch the 4x4 block at (s, s).
  const value_type *a0 = m_a[0].data(), *a1 = m_a[1].data(), *a2 = m_a[2].data(),
                   *a3 = m_a[3].data();
  const value_type* dd = d.data();
  const Eigen::Index groups = static_cast<Eigen::Index>(m_groupBegin.size()) - 1;
  for (Eigen::Index s = 0; s < groups; ++s) {
    const Eigen::Index r0 = m_groupBegin[s], r1 = m_groupBegin[s + 1];
    if (r0 == r1) continue;
    value_type c00 = 0, c10 = 0, c11 = 0, c20 = 0, c21 = 0, c22 = 0, c30 = 0, c31 = 0, c32 = 0,
               c33 = 0;
#pragma omp simd reduction(+ : c00, c10, c11, c20, c21, c22, c30, c31, c32, c33)
    for (Eigen::Index r = r0; r < r1; ++r) {
      const value_type w0 = dd[r] * a0[r], w1 = dd[r] * a1[r], w2 = dd[r] * a2[r],
                       w3 = dd[r] * a3[r];
      c00 += w0 * a0[r];
      c10 += w1 * a0[r];
      c11 += w1 * a1[r];
      c20 += w2 * a0[r];
      c21 += w2 * a1[r];
      c22 += w2 * a2[r];
      c30 += w3 * a0[r];
      c31 += w3 * a1[r];
      c32 += w3 * a2[r];
      c33 += w3 * a3[r];
    }
    value_type* L = m_L.data() + s * Band;  // row s of the band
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
  }
  if constexpr (Band == B) {
    // Schur complement eliminating auxiliary variable t adds 4 d1 d2 / (d1 + d2) c c^T.
    const Eigen::Index m = nbRows();
    const Eigen::Index K = nbAbsoluteCosts();
    m_absDiag.resize(K);
    m_absOff.resize(K);
    for (Eigen::Index k = 0; k < K; ++k) {
      const value_type d1 = dd[m + 2 * k], d2 = dd[m + 2 * k + 1];
      const value_type sum = d1 + d2;
      if (!(sum > 0) || !std::isfinite(sum)) return false;
      m_absDiag[k] = sum;
      m_absOff[k] = d2 - d1;
      const value_type weight = 4 * d1 * (d2 / sum);
      const value_type* c = m_absCosts[k].coef.data();
      value_type* L = m_L.data() + m_absCosts[k].start * B;
      for (int i = 0; i < B; ++i) {
        if (c[i] == 0) continue;
        const value_type wi = weight * c[i];
        for (int j = 0; j <= i; ++j) L[i * B + (i - j)] += wi * c[j];
      }
    }
  }
  value_type max_diag = 0;
  for (Eigen::Index i = 0; i < nn; ++i) max_diag = std::max(max_diag, m_L[i * Band]);
  if (!(max_diag > 0) || !std::isfinite(max_diag)) return false;
  const value_type reg = 1e-13 * max_diag;
  // In-place banded Cholesky.
  for (Eigen::Index j = 0; j < nn; ++j) {
    const Eigen::Index i0 = std::max<Eigen::Index>(0, j - (Band - 1));
    for (Eigen::Index i = i0; i <= j; ++i) {
      value_type sum = m_L[j * Band + (j - i)];
      for (Eigen::Index k = std::max(i0, i - (Band - 1)); k < i; ++k)
        sum -= m_L[j * Band + (j - k)] * m_L[i * Band + (i - k)];
      if (i == j)
        m_L[j * Band] = std::sqrt(std::max(sum, reg) + reg);
      else
        m_L[j * Band + (j - i)] = sum / m_L[i * Band];
    }
  }
  return true;
}

bool BandedLP::factorNormalMatrix(const Vector& d) {
  return m_absCosts.empty() ? factorNormalMatrixT<W>(d) : factorNormalMatrixT<B>(d);
}

template <int Band>
void BandedLP::solveNormalT(Vector& rhs) {
  const Eigen::Index nn = nbInternalVars();
  if constexpr (Band == B) {
    const Eigen::Index K = nbAbsoluteCosts();
    // Block elimination of the auxiliary variables of the absolute-value
    // costs (see factorNormalMatrix).
    for (Eigen::Index k = 0; k < K; ++k) {
      const value_type* c = m_absCosts[k].coef.data();
      value_type* r = rhs.data() + m_absCosts[k].start;
      const value_type g = m_absOff[k] / m_absDiag[k] * rhs[nn + k];
      for (int w = 0; w < B; ++w) r[w] -= g * c[w];
    }
  }
  for (Eigen::Index i = 0; i < nn; ++i) {
    value_type v = rhs[i];
    for (Eigen::Index k = std::max<Eigen::Index>(0, i - (Band - 1)); k < i; ++k)
      v -= m_L[i * Band + (i - k)] * rhs[k];
    rhs[i] = v / m_L[i * Band];
  }
  for (Eigen::Index i = nn - 1; i >= 0; --i) {
    value_type v = rhs[i];
    for (Eigen::Index k = i + 1; k < std::min(nn, i + Band); ++k)
      v -= m_L[k * Band + (k - i)] * rhs[k];
    rhs[i] = v / m_L[i * Band];
  }
  if constexpr (Band == B) {
    const Eigen::Index K = nbAbsoluteCosts();
    for (Eigen::Index k = 0; k < K; ++k) {
      const value_type* c = m_absCosts[k].coef.data();
      const value_type* xs = rhs.data() + m_absCosts[k].start;
      value_type v = 0;
      for (int w = 0; w < B; ++w) v += c[w] * xs[w];
      rhs[nn + k] = (rhs[nn + k] - m_absOff[k] * v) / m_absDiag[k];
    }
  }
}

void BandedLP::solveNormal(Vector& rhs) {
  if (m_absCosts.empty())
    solveNormalT<W>(rhs);
  else
    solveNormalT<B>(rhs);
}

void BandedLP::solveDirection() {
  multiplyTransposed(m_tmp, m_dx);
  m_dx = -m_f - m_dx;
  solveNormal(m_dx);
  multiply(m_dx, m_Adx);
}

// Gondzio multiple centrality correctors reusing the factored band m_L.
void BandedLP::improveCentrality(value_type mu, value_type sigma, value_type& ap, value_type& ad) {
  const Eigen::Index m = m_s.size();
  const value_type *sd = m_s.data(), *yd = m_y.data(), *Dd = m_scaling.data();
  value_type *dsd = m_ds.data(), *dyd = m_dy.data(), *Adxd = m_Adx.data(), *tmpd = m_tmp.data();
  constexpr value_type kBetaMin = 0.1;
  constexpr value_type kBetaMax = 10.0;
  const value_type lo_t = kBetaMin * std::max(sigma, 1e-4) * mu;
  for (int corr = 0; corr < m_options.max_correctors; ++corr) {
    const value_type ap_t = std::min(1.0, 1.15 * ap + 0.15);
    const value_type ad_t = std::min(1.0, 1.15 * ad + 0.15);
    const value_type mu_hi = std::max(sigma, 1.0 - 0.5 * (ap_t + ad_t)) * mu;
    const value_type hi_t = kBetaMax * mu_hi;
    Lanes tmax_l(0);
    forEachRowInLanes(m, [&](Eigen::Index i, int l) {
      const value_type st = sd[i] + ap_t * dsd[i];
      const value_type yt = yd[i] + ad_t * dyd[i];
      const value_type vt = (st < 0 && yt < 0) ? -(st * yt) : (st * yt);
      value_type t = 0;
      if (vt < lo_t)
        t = lo_t - vt;
      else if (vt > hi_t)
        t = std::max(hi_t - vt, -hi_t);
      tmpd[i] = t / sd[i];
      tmax_l[l] = std::max(tmax_l[l], std::abs(t));
    });
    const value_type tmax = tmax_l.max();
    if (!(tmax > 0) || !std::isfinite(tmax)) break;
    multiplyTransposed(m_tmp, m_ddx);
    m_ddx = -m_ddx;
    solveNormal(m_ddx);
    multiply(m_ddx, m_Addx);
    const value_type* Addxd = m_Addx.data();
    Lanes ap_try_l(infty), ad_try_l(infty);
    forEachRowInLanes(m, [&](Eigen::Index i, int l) {
      const value_type ds_try = dsd[i] - Addxd[i];
      const value_type dy_try = dyd[i] + Dd[i] * Addxd[i] + tmpd[i];
      ap_try_l[l] = std::min(ap_try_l[l], stepBound(sd[i], ds_try));
      ad_try_l[l] = std::min(ad_try_l[l], stepBound(yd[i], dy_try));
    });
    const value_type ap_try = std::min(1.0, 0.995 * ap_try_l.min());
    const value_type ad_try = std::min(1.0, 0.995 * ad_try_l.min());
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
  const Eigen::Index m = nbRows() + 2 * K;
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
  for (Eigen::Index k = 0; k < K; ++k) {
    const value_type* c = m_absCosts[k].coef.data();
    value_type v = -m_absCosts[k].target;
    for (int w = 0; w < B; ++w) v += c[w] * x[m_absCosts[k].start + w];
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
      // Bound initial D_i = y_i / s_i to keep the first Cholesky well-conditioned.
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
    m_y.setOnes(m);
    // Start with y1 = y2 = w / 2 so y1 + y2 = w holds from iteration 0.
    for (Eigen::Index k = 0; k < K; ++k)
      m_y[nbRows() + 2 * k] = m_y[nbRows() + 2 * k + 1] = 0.5 * m_absCosts[k].weight;
  }
  const value_type bnorm = b.cwiseAbs().maxCoeff();
  const value_type fnorm = f.cwiseAbs().maxCoeff();
  const bool feasibilityOnly = (fnorm == 0 && K == 0);
  const value_type tol = m_options.tolerance;
  Vector& D = m_scaling;

  Status status = Status::MaxIterations;
  value_type rp_best = infty;
  int rp_stalled = 0;
  bool rowsUnconverged = false;
  m_rp.resize(m);
  m_tmp.resize(m);
  m_dy.resize(m);
  m_ds.resize(m);
  m_z.resize(m);
  D.resize(m);
  value_type *rpd = m_rp.data(), *sd = m_s.data(), *yd = m_y.data(), *Dd = D.data(),
             *tmpd = m_tmp.data(), *dyd = m_dy.data(), *dsd = m_ds.data(), *zd = m_z.data(),
             *Axd = m_Ax.data();
  const value_type* bd = b.data();
  for (; m_iterations < m_options.max_iterations; ++m_iterations) {
    // Predictor RHS simplifies: rd + A^T (D rp - y) = f + A^T D rp.
    Lanes gap_l(0), rp_l(0);
    forEachRowInLanes(m, [&](Eigen::Index i, int l) {
      const value_type r = Axd[i] + sd[i] - bd[i];
      rpd[i] = r;
      rp_l[l] = std::max(rp_l[l], std::abs(r));
      gap_l[l] += sd[i] * yd[i];
      const value_type d = yd[i] / sd[i];
      Dd[i] = d;
      tmpd[i] = d * r;
    });
    const value_type gap = gap_l.sum(), rp = rp_l.max();
    const value_type mu = gap / m;
    const value_type fx = f.dot(x);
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
        if (ax - bd[i] > tol * (1 + std::abs(bd[i]) + std::abs(ax))) {
          feasOk = false;
          break;
        }
      }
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
            if (ar > rpTol || ar > tol * (1 + std::abs(bd[i]) + std::abs(ax))) {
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

    if (!factorNormalMatrix(D)) {
      status = Status::NumericalFailure;
      break;
    }

    // Predictor (affine scaling) direction (m_tmp = D rp was computed above).
    solveDirection();
    value_type* Adxd = m_Adx.data();
    // dy, ds, the largest steps keeping s, y >= 0 and the partial sums of
    // the affine duality gap (s + ap ds) . (y + ad dy) = gap + ap S1 + ad S2
    // + ap ad S3, which depends on the steps only through those sums.
    Lanes ap_aff_l(infty), ad_aff_l(infty), S1_l(0), S2_l(0), S3_l(0);
    forEachRowInLanes(m, [&](Eigen::Index i, int l) {
      const value_type dy = Dd[i] * (Adxd[i] + rpd[i]) - yd[i];
      // A dx + ds = -rp in both Newton systems. Using this equation
      // directly avoids division by y and cancellation in -s - (s/y) dy.
      const value_type ds = -Adxd[i] - rpd[i];
      dyd[i] = dy;
      dsd[i] = ds;
      ap_aff_l[l] = std::min(ap_aff_l[l], stepBound(sd[i], ds));
      ad_aff_l[l] = std::min(ad_aff_l[l], stepBound(yd[i], dy));
      S1_l[l] += ds * yd[i];
      S2_l[l] += sd[i] * dy;
      S3_l[l] += ds * dy;
    });
    const value_type ap_aff = std::min(1.0, ap_aff_l.min());
    const value_type ad_aff = std::min(1.0, ad_aff_l.min());
    const value_type S1 = S1_l.sum(), S2 = S2_l.sum(), S3 = S3_l.sum();
    const value_type mu_aff = (gap + ap_aff * S1 + ad_aff * S2 + ap_aff * ad_aff * S3) / m;
    const value_type mu_ratio = mu > 0 ? std::min(1.0, std::max(0.0, mu_aff / mu)) : 0.0;
    const value_type sigma = mu_ratio * mu_ratio * mu_ratio;

    // Corrector: S^-1 r_c = z = y + c with c = (ds_aff * dy_aff - sigma mu) / s,
    // and the right-hand side is rd + A^T (D rp - z) = f + A^T (D rp - c).
    const value_type smu = sigma * mu;
#pragma omp simd
    for (Eigen::Index i = 0; i < m; ++i) {
      const value_type c = (dsd[i] * dyd[i] - smu) / sd[i];
      zd[i] = yd[i] + c;
      tmpd[i] = Dd[i] * rpd[i] - c;
    }
    solveDirection();
    Adxd = m_Adx.data();
    Lanes ap_l(infty), ad_l(infty);
    forEachRowInLanes(m, [&](Eigen::Index i, int l) {
      const value_type dy = Dd[i] * (Adxd[i] + rpd[i]) - zd[i];
      const value_type ds = -Adxd[i] - rpd[i];
      dyd[i] = dy;
      dsd[i] = ds;
      ap_l[l] = std::min(ap_l[l], stepBound(sd[i], ds));
      ad_l[l] = std::min(ad_l[l], stepBound(yd[i], dy));
    });
    value_type ap = std::min(1.0, 0.995 * ap_l.min());
    value_type ad = std::min(1.0, 0.995 * ad_l.min());
    if (!std::isfinite(ap) || !std::isfinite(ad)) {
      status = Status::NumericalFailure;
      break;
    }

    if (m_options.max_correctors > 0 && std::min(ap, ad) < 0.65 && mu > 0)
      improveCentrality(mu, sigma, ap, ad);
    x += ap * m_dx;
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
