#include "solver/banded_lp.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>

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

template <int Band = B>
inline value_type dotCost(int width, const value_type* c, const value_type* x) {
  value_type s = c[0] * x[0] + c[1] * x[1] + c[2] * x[2] + c[3] * x[3];
  if constexpr (Band == B)
    if (width > W) s += c[4] * x[4] + c[5] * x[5];
  return s;
}

template <int Band = B>
inline void axpyCost(int width, value_type alpha, const value_type* c, value_type* y) {
  const int n = (Band == B && width > W) ? B : W;
  for (int w = 0; w < n; ++w) y[w] += alpha * c[w];
}

template <int Band>
inline void accumRankOne(int width, value_type weight, value_type linCoef, const value_type* c,
                         value_type* L, value_type* rhs) {
  auto accum = [&](auto widthTag) {
    constexpr int K = decltype(widthTag)::value;
    for (int i = 0; i < K; ++i) {
      if (c[i] == 0) continue;
      rhs[i] += linCoef * c[i];
      const value_type wi = weight * c[i];
      for (int j = 0; j <= i; ++j) L[i * Band + (i - j)] += wi * c[j];
    }
  };
  if (Band == B && width > W)
    accum(std::integral_constant<int, B>{});
  else
    accum(std::integral_constant<int, W>{});
}

inline value_type stepBound(value_type v, value_type dv) {
  constexpr value_type tiny = std::numeric_limits<value_type>::min();
  return -v / (dv < -tiny ? dv : -tiny);
}

// 4-lane striped accumulators so GCC/Clang emit SIMD for FP min/max reductions without -ffast-math.
constexpr int kLanes = 4;
struct Lanes {
  value_type v[kLanes];
  explicit Lanes(value_type init) { std::fill_n(v, kLanes, init); }
  value_type& operator[](int l) { return v[l]; }
  value_type min() const { return std::min({v[0], v[1], v[2], v[3]}); }
  value_type max() const { return std::max({v[0], v[1], v[2], v[3]}); }
  value_type sum() const { return (v[0] + v[1]) + (v[2] + v[3]); }
};

template <class Body>
inline void forEachLane(Eigen::Index m, Body&& body) {
  Eigen::Index i = 0;
  for (; i + kLanes <= m; i += kLanes) {
#pragma omp simd
    for (int l = 0; l < kLanes; ++l) body(i + l, l);
  }
  for (; i < m; ++i) body(i, 0);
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
             c33 = 0, t0 = 0, t1 = 0, t2 = 0, t3 = 0;
#pragma omp simd reduction(+ : c00, c10, c11, c20, c21, c22, c30, c31, c32, c33, t0, t1, t2, t3)
  for (Eigen::Index r = r0; r < r1; ++r) {
    const value_type dr = dd[r], tr = tmpd[r];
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

}  // namespace

void BandedLP::reset(Eigen::Index n) {
  m_n = n;
  m_rows.clear();
  m_absCosts.clear();
  m_quadCosts.clear();
  m_hasBounds = m_hasWideAbsCost = m_hasWideQuadCost = false;
}

void BandedLP::setVariableBounds(const Vector& lb, const Vector& ub) {
  if (lb.size() != m_n || ub.size() != m_n || !lb.allFinite() || !ub.allFinite() ||
      !(lb.array() <= ub.array()).all())
    throw std::invalid_argument("BandedLP: invalid variable bounds.");
  m_lb = lb;
  m_ub = ub;
  m_hasBounds = m_n > 0;
}

void BandedLP::pushCostTerm(std::vector<CostTerm>& dst, bool& hasWide, Eigen::Index start,
                            const value_type* coefs, value_type target, value_type weight,
                            int width, const char* what) {
  if (start < 0 || start >= m_n || width < 1 || width > B || !std::isfinite(weight) || weight < 0 ||
      !std::isfinite(target))
    throw std::invalid_argument(std::string("BandedLP: invalid ") + what + ".");
  if (weight == 0) return;
  const Eigen::Index s = std::min(start, nbInternalVars() - (width <= W ? W : B));
  const Eigen::Index offset = start - s;
  CostTerm cost{s, {}, target, weight, B};
  for (int w = 0; w < B; ++w) {
    const Eigen::Index src = w - offset;
    const value_type c = (src >= 0 && src < width) ? coefs[src] : 0.0;
    if (!std::isfinite(c))
      throw std::invalid_argument(std::string("BandedLP: non-finite ") + what + " coefficient.");
    cost.coef[w] = c;
  }
  cost.width = (cost.coef[4] == 0 && cost.coef[5] == 0) ? W : B;
  if (cost.width > W) hasWide = true;
  dst.push_back(cost);
}

void BandedLP::addAbsoluteCost(Eigen::Index start, const value_type* coefs, value_type target,
                               value_type weight, int width) {
  pushCostTerm(m_absCosts, m_hasWideAbsCost, start, coefs, target, weight, width,
               "absolute-value cost");
}

void BandedLP::addQuadraticCost(Eigen::Index start, const value_type* coefs, value_type target,
                                value_type weight, int width) {
  pushCostTerm(m_quadCosts, m_hasWideQuadCost, start, coefs, target, weight, width,
               "quadratic cost");
}

template <int Band>
void BandedLP::buildQuadraticMatrixT() {
  m_Q.assign(static_cast<std::size_t>(nbInternalVars()) * Band, 0.0);
  m_quadConst = 0;
  for (const CostTerm& qc : m_quadCosts) {
    m_quadConst += 0.5 * qc.weight * qc.target * qc.target;
    accumRankOne<Band>(qc.width, qc.weight, -qc.weight * qc.target, qc.coef.data(),
                       m_Q.data() + qc.start * Band, m_f.data() + qc.start);
  }
}

template <int Band>
void BandedLP::computeGradientT(const Vector& x, Vector& grad) const {
  const Eigen::Index nn = nbInternalVars();
  grad = m_f;
  const value_type *Q = m_Q.data(), *xd = x.data();
  value_type* gd = grad.data();
  constexpr int Sub = Band - 1;
  for (Eigen::Index i = 0; i < nn; ++i) {
    const value_type *Qi = Q + i * Band, xi = xd[i];
    value_type acc = Qi[0] * xi;
    const int dmax = i < Sub ? static_cast<int>(i) : Sub;
    for (int d = 1; d <= dmax; ++d) {
      acc += Qi[d] * xd[i - d];
      gd[i - d] += Qi[d] * xi;
    }
    gd[i] += acc;
  }
}

void BandedLP::computeGradient(const Vector& x, Vector& grad) const {
  useWideBand() ? computeGradientT<B>(x, grad) : computeGradientT<W>(x, grad);
}

void BandedLP::addRow(Eigen::Index start, const value_type* coefs, value_type rhs) {
  const Eigen::Index nn = nbInternalVars();
  if (start >= 0 && start <= nn - W) {
    m_rows.push_back({start, {coefs[0], coefs[1], coefs[2], coefs[3]}, rhs});
    return;
  }
  const Eigen::Index s = std::clamp<Eigen::Index>(start, 0, nn - W), offset = start - s;
  Row row{s, {}, rhs};
  for (int w = 0; w < W; ++w) {
    const Eigen::Index src = w - offset;
    row.coef[w] = (src >= 0 && src < W) ? coefs[src] : 0.0;
  }
  m_rows.push_back(row);
}

void BandedLP::groupRows() {
  const Eigen::Index nn = nbInternalVars(), m = nbRows(), K = nbAbsoluteCosts();
  const Eigen::Index mBase = m + 2 * K, groups = nn - W + 1;
  m_groupBegin.assign(groups + 1, 0);
  for (const Row& row : m_rows) ++m_groupBegin[row.start + 1];
  for (Eigen::Index g = 0; g < groups; ++g) m_groupBegin[g + 1] += m_groupBegin[g];
  m_next.assign(m_groupBegin.begin(), m_groupBegin.end() - 1);
  for (int w = 0; w < W; ++w) m_a[w].resize(m);
  m_b.resize(mBase + (m_hasBounds ? 2 * m_n : 0));
  for (const Row& row : m_rows) {
    const Eigen::Index dst = m_next[row.start]++;
    for (int w = 0; w < W; ++w) m_a[w][dst] = row.coef[w];
    m_b[dst] = row.rhs;
  }
  for (Eigen::Index k = 0; k < K; ++k) {
    m_b[m + 2 * k] = m_absCosts[k].target;
    m_b[m + 2 * k + 1] = -m_absCosts[k].target;
  }
  if (m_hasBounds) {
    value_type* bd = m_b.data() + mBase;
    const value_type *lbd = m_lb.data(), *ubd = m_ub.data();
#pragma omp simd
    for (Eigen::Index j = 0; j < m_n; ++j) {
      bd[j] = ubd[j];
      bd[m_n + j] = -lbd[j];
    }
  }
}

void BandedLP::multiply(const Vector& x, Vector& out) const {
  const Eigen::Index m = nbRows(), K = nbAbsoluteCosts(), mBase = m + 2 * K, nn = nbInternalVars();
  out.resize(mBase + (m_hasBounds ? 2 * m_n : 0));
  const value_type *VEGAM_RESTRICT a0 = m_a[0].data(), *VEGAM_RESTRICT a1 = m_a[1].data(),
                                   *VEGAM_RESTRICT a2 = m_a[2].data(),
                                   *VEGAM_RESTRICT a3 = m_a[3].data(),
                                   *VEGAM_RESTRICT xd = x.data();
  value_type* VEGAM_RESTRICT o = out.data();
  const Eigen::Index groups = static_cast<Eigen::Index>(m_groupBegin.size()) - 1;
  for (Eigen::Index s = 0; s < groups; ++s) {
    const Eigen::Index r0 = m_groupBegin[s], r1 = m_groupBegin[s + 1];
    if (r0 == r1) continue;
    const value_type x0 = xd[s], x1 = xd[s + 1], x2 = xd[s + 2], x3 = xd[s + 3];
#pragma omp simd
    for (Eigen::Index r = r0; r < r1; ++r) o[r] = a0[r] * x0 + a1[r] * x1 + a2[r] * x2 + a3[r] * x3;
  }
  for (Eigen::Index k = 0; k < K; ++k) {
    const CostTerm& ac = m_absCosts[k];
    const value_type v = dotCost(ac.width, ac.coef.data(), xd + ac.start), t = xd[nn + k];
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

// Computes A^T y (Corrector=false) or fuses Mehrotra corrector RHS update with A^T (tmp - c).
template <bool Corrector>
void BandedLP::transposePass(const value_type* VEGAM_RESTRICT yd, value_type smu, Vector& out) {
  const Eigen::Index nn = nbInternalVars(), m = nbRows(), K = nbAbsoluteCosts(), mBase = m + 2 * K;
  out.setZero(nn + K);
  const value_type *VEGAM_RESTRICT a0 = m_a[0].data(), *VEGAM_RESTRICT a1 = m_a[1].data(),
                                   *VEGAM_RESTRICT a2 = m_a[2].data(),
                                   *VEGAM_RESTRICT a3 = m_a[3].data();
  const value_type *VEGAM_RESTRICT dsd = m_ds.data(), *VEGAM_RESTRICT dyd = m_dy.data(),
                                   *VEGAM_RESTRICT invSd = m_invS.data(),
                                   *VEGAM_RESTRICT tmpd = m_tmp.data();
  value_type *VEGAM_RESTRICT zd = m_z.data(), *VEGAM_RESTRICT o = out.data();
  auto weightAt = [&](Eigen::Index i) -> value_type {
    if constexpr (Corrector) {
      const value_type c = (dsd[i] * dyd[i] - smu) * invSd[i];
      zd[i] = yd[i] + c;
      return tmpd[i] - c;
    } else {
      return yd[i];
    }
  };
  const Eigen::Index groups = static_cast<Eigen::Index>(m_groupBegin.size()) - 1;
  for (Eigen::Index s = 0; s < groups; ++s) {
    const Eigen::Index r0 = m_groupBegin[s], r1 = m_groupBegin[s + 1];
    if (r0 == r1) continue;
    value_type t0 = 0, t1 = 0, t2 = 0, t3 = 0;
#pragma omp simd reduction(+ : t0, t1, t2, t3)
    for (Eigen::Index r = r0; r < r1; ++r) {
      value_type w;
      if constexpr (Corrector) {
        const value_type c = (dsd[r] * dyd[r] - smu) * invSd[r];
        zd[r] = yd[r] + c;
        w = tmpd[r] - c;
      } else {
        w = yd[r];
      }
      t0 += a0[r] * w;
      t1 += a1[r] * w;
      t2 += a2[r] * w;
      t3 += a3[r] * w;
    }
    o[s] += t0;
    o[s + 1] += t1;
    o[s + 2] += t2;
    o[s + 3] += t3;
  }
  for (Eigen::Index k = 0; k < K; ++k) {
    const CostTerm& ac = m_absCosts[k];
    const value_type w1 = weightAt(m + 2 * k), w2 = weightAt(m + 2 * k + 1);
    axpyCost(ac.width, w1 - w2, ac.coef.data(), o + ac.start);
    o[nn + k] = -(w1 + w2);
  }
  if (m_hasBounds) {
#pragma omp simd
    for (Eigen::Index j = 0; j < m_n; ++j) {
      const Eigen::Index iu = mBase + j, il = iu + m_n;
      if constexpr (Corrector) {
        const value_type cu = (dsd[iu] * dyd[iu] - smu) * invSd[iu];
        const value_type cl = (dsd[il] * dyd[il] - smu) * invSd[il];
        zd[iu] = yd[iu] + cu;
        zd[il] = yd[il] + cl;
        o[j] += (tmpd[iu] - cu) - (tmpd[il] - cl);
      } else {
        o[j] += yd[iu] - yd[il];
      }
    }
  }
}

template <int Band>
bool BandedLP::factorNormalMatrixT(const Vector& d, const Vector& tmp, Vector& rhs) {
  const Eigen::Index nn = nbInternalVars(), K = nbAbsoluteCosts();
  if (!m_quadCosts.empty())
    m_L = m_Q;
  else
    m_L.assign(nn * Band, 0.0);
  rhs.setZero(nn + K);
  const value_type *a0 = m_a[0].data(), *a1 = m_a[1].data(), *a2 = m_a[2].data(),
                   *a3 = m_a[3].data(), *dd = d.data(), *tmpd = tmp.data();
  value_type *Ld = m_L.data(), *rhss = rhs.data();
  const Eigen::Index groups = static_cast<Eigen::Index>(m_groupBegin.size()) - 1;
  for (Eigen::Index s = 0; s < groups; ++s) {
    const Eigen::Index r0 = m_groupBegin[s], r1 = m_groupBegin[s + 1];
    if (r0 != r1) accumulateGroup<Band>(a0, a1, a2, a3, dd, tmpd, Ld + s * Band, rhss + s, r0, r1);
  }
  if (K > 0) {
    const Eigen::Index m = nbRows();
    m_absInvDiag.resize(K);
    m_absOff.resize(K);
    m_absRatio.resize(K);
    for (Eigen::Index k = 0; k < K; ++k) {
      const value_type d1 = dd[m + 2 * k], d2 = dd[m + 2 * k + 1], sum = d1 + d2;
      if (!(sum > 0) || !std::isfinite(sum)) return false;
      const value_type invSum = 1.0 / sum, off = d2 - d1;
      m_absInvDiag[k] = invSum;
      m_absOff[k] = off;
      m_absRatio[k] = off * invSum;
      const CostTerm& ac = m_absCosts[k];
      const value_type t1 = tmpd[m + 2 * k], t2 = tmpd[m + 2 * k + 1];
      accumRankOne<Band>(ac.width, 4 * d1 * (d2 * invSum), t1 - t2, ac.coef.data(),
                         Ld + ac.start * Band, rhss + ac.start);
      rhss[nn + k] = -(t1 + t2);
    }
  }
  if (m_hasBounds) {
    const Eigen::Index mBase = nbRows() + 2 * K;
    const value_type *db = dd + mBase, *tb = tmpd + mBase;
#pragma omp simd
    for (Eigen::Index j = 0; j < m_n; ++j) {
      Ld[j * Band] += db[j] + db[m_n + j];
      rhss[j] += tb[j] - tb[m_n + j];
    }
  }
  value_type max_diag = 0;
  for (Eigen::Index i = 0; i < nn; ++i) max_diag = std::max(max_diag, Ld[i * Band]);
  if (!(max_diag > 0) || !std::isfinite(max_diag)) return false;
  const value_type reg = 1e-13 * max_diag;
  constexpr int Sub = Band - 1;
  m_invD.resize(nn);
  value_type* invD = m_invD.data();
  value_type v[Band];
  auto factorRow = [&](Eigen::Index j, auto dmaxVal) {
    const int dmax = dmaxVal;
    value_type *Lj = Ld + j * Band, sum = Lj[0];
    for (int off = dmax; off >= 1; --off) {
      value_type s = Lj[off];
      const value_type* Lprev = Lj - off * Band;
      for (int p = dmax; p > off; --p) s -= v[p] * Lprev[p - off];
      v[off] = s;
      const value_type l = s * invD[j - off];
      Lj[off] = l;
      sum -= l * s;
    }
    invD[j] = 1.0 / (std::max(sum, reg) + reg);
  };
  for (Eigen::Index j = 0; j < Sub; ++j) factorRow(j, static_cast<int>(j));
  for (Eigen::Index j = Sub; j < nn; ++j) factorRow(j, std::integral_constant<int, Sub>{});
  m_U.resize(static_cast<std::size_t>(nn) * Sub);
  value_type* Ud = m_U.data();
  for (Eigen::Index i = 0; i < nn; ++i) {
    value_type* Ui = Ud + i * Sub;
    for (int off = 1; off < Band; ++off)
      Ui[off - 1] = (i + off < nn) ? Ld[(i + off) * Band + off] : 0.0;
  }
  return true;
}

bool BandedLP::factorNormalMatrix(const Vector& d, const Vector& tmp, Vector& rhs) {
  return useWideBand() ? factorNormalMatrixT<B>(d, tmp, rhs) : factorNormalMatrixT<W>(d, tmp, rhs);
}

template <int Band>
void BandedLP::solveNormalT(Vector& rhs) {
  const Eigen::Index nn = nbInternalVars(), K = nbAbsoluteCosts();
  value_type* r = rhs.data();
  for (Eigen::Index k = 0; k < K; ++k) {
    const CostTerm& ac = m_absCosts[k];
    axpyCost<Band>(ac.width, -m_absRatio[k] * r[nn + k], ac.coef.data(), r + ac.start);
  }
  constexpr int Sub = Band - 1;
  const value_type *L = m_L.data(), *U = m_U.data(), *invD = m_invD.data();
  for (Eigen::Index i = 0; i < Sub; ++i)
    for (Eigen::Index k = 0; k < i; ++k) r[i] -= L[i * Band + (i - k)] * r[k];
  for (Eigen::Index i = Sub; i < nn; ++i) {
    const value_type* Li = L + i * Band;
    value_type acc = r[i];
    for (int d = Sub; d >= 2; --d) acc -= Li[d] * r[i - d];
    r[i] = acc - Li[1] * r[i - 1];
  }
#pragma omp simd
  for (Eigen::Index i = 0; i < nn; ++i) r[i] *= invD[i];
  for (Eigen::Index i = nn - 1; i > nn - Band; --i)
    for (Eigen::Index off = 0; i + 1 + off < nn; ++off) r[i] -= U[i * Sub + off] * r[i + 1 + off];
  for (Eigen::Index i = nn - Band; i >= 0; --i) {
    const value_type* Ui = U + i * Sub;
    value_type acc = r[i];
    for (int off = Sub - 1; off >= 1; --off) acc -= Ui[off] * r[i + 1 + off];
    r[i] = acc - Ui[0] * r[i + 1];
  }
  for (Eigen::Index k = 0; k < K; ++k) {
    const CostTerm& ac = m_absCosts[k];
    r[nn + k] = (r[nn + k] - m_absOff[k] * dotCost<Band>(ac.width, ac.coef.data(), r + ac.start)) *
                m_absInvDiag[k];
  }
}

void BandedLP::solveNormal(Vector& rhs) {
  useWideBand() ? solveNormalT<B>(rhs) : solveNormalT<W>(rhs);
}

void BandedLP::improveCentrality(value_type mu, value_type sigma, value_type& ap, value_type& ad) {
  const Eigen::Index m = m_s.size();
  const value_type *VEGAM_RESTRICT sd = m_s.data(), *VEGAM_RESTRICT invSd = m_invS.data(),
                                   *VEGAM_RESTRICT yd = m_y.data(),
                                   *VEGAM_RESTRICT Dd = m_scaling.data();
  value_type *VEGAM_RESTRICT dsd = m_ds.data(), *VEGAM_RESTRICT dyd = m_dy.data(),
                             *VEGAM_RESTRICT Adxd = m_Adx.data(),
                             *VEGAM_RESTRICT tmpd = m_tmp.data();
  const value_type lo_t = 0.1 * std::max(sigma, 1e-4) * mu;
  for (int corr = 0; corr < m_options.max_correctors; ++corr) {
    const value_type ap_t = std::min(1.0, 1.15 * ap + 0.15), ad_t = std::min(1.0, 1.15 * ad + 0.15);
    const value_type hi_t = 10.0 * std::max(sigma, 1.0 - 0.5 * (ap_t + ad_t)) * mu;
    Lanes tmax_l(0);
    forEachLane(m, [&](Eigen::Index i, int l) {
      const value_type st = sd[i] + ap_t * dsd[i], yt = yd[i] + ad_t * dyd[i];
      const value_type vt = (st < 0 && yt < 0) ? -(st * yt) : (st * yt);
      const value_type t = vt < lo_t ? lo_t - vt : (vt > hi_t ? std::max(hi_t - vt, -hi_t) : 0.0);
      tmpd[i] = t * invSd[i];
      tmax_l[l] = std::max(tmax_l[l], std::abs(t));
    });
    if (!(tmax_l.max() > 0) || !std::isfinite(tmax_l.max())) break;
    transposePass<false>(m_tmp.data(), 0, m_ddx);
    m_ddx = -m_ddx;
    solveNormal(m_ddx);
    if (!m_ddx.allFinite()) break;
    multiply(m_ddx, m_Addx);
    const value_type* VEGAM_RESTRICT Addxd = m_Addx.data();
    Lanes ap_l(infty), ad_l(infty);
    forEachLane(m, [&](Eigen::Index i, int l) {
      const value_type a = Addxd[i];
      ap_l[l] = std::min(ap_l[l], stepBound(sd[i], dsd[i] - a));
      ad_l[l] = std::min(ad_l[l], stepBound(yd[i], dyd[i] + Dd[i] * a + tmpd[i]));
    });
    const value_type ap_try = std::min(1.0, 0.995 * ap_l.min()),
                     ad_try = std::min(1.0, 0.995 * ad_l.min());
    const value_type min_cur = std::min(ap, ad), min_new = std::min(ap_try, ad_try);
    if (!std::isfinite(ap_try) || !std::isfinite(ad_try) ||
        !(min_new >= std::max(1.05 * min_cur, min_cur + 0.02) && ap_try >= 0.95 * ap &&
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
  const Eigen::Index K = nbAbsoluteCosts(), mRows = nbRows(), mBase = mRows + 2 * K;
  const Eigen::Index m = mBase + (m_hasBounds ? 2 * m_n : 0);
  m_iterations = 0;
  if (m_n == 0) return Status::Optimal;
  if (m == 0) return Status::NumericalFailure;
  groupRows();
  const Eigen::Index nn = nbInternalVars();
  const Vector& b = m_b;
  m_f.setZero(nn + K);
  m_x.setZero(nn + K);
  Vector &f = m_f, &x = m_x;
  f.head(m_n) = f_in;
  const bool useWarm =
      warm != nullptr && warm->valid() && warm->x.size() == m_n && warm->s.size() == m;
  if (useWarm)
    x.head(m_n) = warm->x;
  else if (x_out.size() == m_n)
    x.head(m_n) = x_out;
  if (b.hasNaN() || f.hasNaN() || x.hasNaN()) return Status::NumericalFailure;
  for (Eigen::Index k = 0; k < K; ++k) {
    const CostTerm& ac = m_absCosts[k];
    x[nn + k] = std::abs(dotCost(ac.width, ac.coef.data(), x.data() + ac.start) - ac.target) +
                std::clamp(2e-2 / ac.weight, 1e-4, 1.0);
    f[nn + k] = ac.weight;
  }
  const bool hasQuad = !m_quadCosts.empty();
  if (hasQuad) useWideBand() ? buildQuadraticMatrixT<B>() : buildQuadraticMatrixT<W>();
  multiply(x, m_Ax);
  m_s.resize(m);
  m_y.resize(m);
  if (useWarm) {
    value_type rp0 = 0;
    for (Eigen::Index i = 0; i < m; ++i) {
      rp0 = std::max(rp0, m_Ax[i] - b[i]);
      m_y[i] = std::max(warm->y[i], 0.0);
    }
    transposePass<false>(m_y.data(), 0, m_rd);
    if (hasQuad) {
      computeGradient(x, m_grad);
      m_rd += m_grad;
    } else {
      m_rd += f;
    }
    const value_type tau =
        std::min<value_type>(1.0, std::max<value_type>({1e-4, rp0, m_rd.cwiseAbs().maxCoeff()}));
    for (Eigen::Index i = 0; i < m; ++i) {
      value_type si = std::max(b[i] - m_Ax[i], tau), yi = std::max(warm->y[i], tau);
      if (yi > 1e6 * si) si = yi * 1e-6;
      if (si > 1e6 * yi) yi = si * 1e-6;
      m_s[i] = si;
      m_y[i] = yi;
    }
    for (Eigen::Index k = 0; k < K; ++k) {
      const value_type w = m_absCosts[k].weight,
                       y1 = std::clamp(warm->y[mRows + 2 * k], 0.05 * w, 0.95 * w);
      m_y[mRows + 2 * k] = y1;
      m_y[mRows + 2 * k + 1] = w - y1;
    }
  } else {
    m_s = (b - m_Ax).cwiseMax(1e-2);
    for (Eigen::Index i = 0; i < m; ++i) m_y[i] = std::clamp(0.1 / m_s[i], 1e-3, 1.0);
    for (Eigen::Index k = 0; k < K; ++k)
      m_y[mRows + 2 * k] = m_y[mRows + 2 * k + 1] = 0.5 * m_absCosts[k].weight;
  }

  const value_type bnorm = b.cwiseAbs().maxCoeff(), fnormBase = f.cwiseAbs().maxCoeff();
  const bool feasibilityOnly = (fnormBase == 0 && K == 0 && !hasQuad);
  const value_type tol = m_options.tolerance, rpTol = tol * (1 + bnorm);
  Status status = Status::MaxIterations;
  value_type rp_best = infty, bestGap = infty;
  int rp_stalled = 0;
  bool rowsUnconverged = false;
  for (Vector* v : {&m_invS, &m_rp, &m_tmp, &m_dy, &m_ds, &m_z, &m_Adx, &m_scaling}) v->resize(m);
  value_type *VEGAM_RESTRICT rpd = m_rp.data(), *VEGAM_RESTRICT sd = m_s.data(),
                             *VEGAM_RESTRICT invSd = m_invS.data(), *VEGAM_RESTRICT yd = m_y.data(),
                             *VEGAM_RESTRICT Dd = m_scaling.data(),
                             *VEGAM_RESTRICT tmpd = m_tmp.data(), *VEGAM_RESTRICT dyd = m_dy.data(),
                             *VEGAM_RESTRICT dsd = m_ds.data(), *VEGAM_RESTRICT Axd = m_Ax.data();
  const value_type *VEGAM_RESTRICT bd = b.data(), *VEGAM_RESTRICT zd = m_z.data(),
                                   *VEGAM_RESTRICT Adxd = m_Adx.data();
  auto refreshResiduals = [&] {
    for (Eigen::Index i = 0; i < m; ++i) tmpd[i] = Dd[i] * (rpd[i] = Axd[i] + sd[i] - bd[i]);
  };
  auto fail = [&] {
    status = Status::NumericalFailure;
    return true;
  };
  value_type gap = 0, rp = 0;
  auto evalState = [&](auto advance, value_type ap, value_type ad) {
    Lanes gap_l(0), rp_l(0);
    forEachLane(m, [&](Eigen::Index k, int l) {
      value_type ax = Axd[k], si = sd[k], yi = yd[k];
      if constexpr (decltype(advance)::value) {
        Axd[k] = ax += ap * Adxd[k];
        sd[k] = si = std::max(si + ap * dsd[k], 1e-300);
        yd[k] = yi = std::max(yi + ad * dyd[k], 1e-300);
      }
      const value_type r = ax + si - bd[k], invS = 1.0 / si, d = yi * invS;
      rpd[k] = r;
      invSd[k] = invS;
      rp_l[l] = std::max(rp_l[l], std::abs(r));
      gap_l[l] += si * yi;
      Dd[k] = d;
      tmpd[k] = d * r;
    });
    gap = gap_l.sum();
    rp = rp_l.max();
  };
  evalState(std::false_type{}, 0, 0);

  for (; m_iterations < m_options.max_iterations; ++m_iterations) {
    const value_type mu = gap / m;
    if (hasQuad) computeGradient(x, m_grad);
    const Vector& grad = hasQuad ? m_grad : f;
    const value_type fx = hasQuad ? 0.5 * (f + m_grad).dot(x) + m_quadConst : f.dot(x);
    if (!std::isfinite(gap) || !std::isfinite(rp) || !std::isfinite(fx)) {
      fail();
      break;
    }
    if (m_options.abort_on_divergence && m_iterations >= 6 &&
        ((rp > 10 * rpTol && rp >= 0.9 * rp_best && gap > 2 * bestGap) ||
         (m_n >= 64 && m_iterations >= 12 && rp > std::min<value_type>(tol, 1e-3) * (1 + bnorm) &&
          gap > 1e2 * bestGap && gap > 10 * tol * (1 + std::abs(fx))))) {
      fail();
      break;
    }
    bestGap = std::min(bestGap, gap);
    if (rp < 0.9 * rp_best) {
      rp_best = rp;
      rp_stalled = 0;
    } else if ((rp > rpTol || rowsUnconverged) && ++rp_stalled >= 8) {
      fail();
      break;
    }
    if (feasibilityOnly && rp <= rpTol) {
      multiply(x, m_Ax);
      bool feasOk = true;
      for (Eigen::Index i = 0; i < m; ++i) {
        const value_type res = Axd[i] - bd[i];
        if (!std::isfinite(res) && fail()) break;
        if (res > tol * (1 + std::abs(bd[i]) + std::abs(Axd[i]))) {
          feasOk = false;
          break;
        }
      }
      if (status == Status::NumericalFailure) break;
      if (feasOk) {
        status = Status::Optimal;
        break;
      }
      refreshResiduals();
    }
    if (rp <= rpTol && gap <= tol * (1 + std::abs(fx))) {
      transposePass<false>(m_y.data(), 0, m_rd);
      m_rd += grad;
      const value_type rd = m_rd.cwiseAbs().maxCoeff(),
                       fnorm = hasQuad ? grad.cwiseAbs().maxCoeff() : fnormBase;
      if (rd <= tol * (1 + fnorm) ||
          (rd <= 1e-2 * (1 + fnorm) && gap <= 1e-3 * tol * (1 + std::abs(fx)))) {
        rowsUnconverged = false;
        for (Eigen::Index i = 0; i < m && !rowsUnconverged; ++i)
          rowsUnconverged = std::abs(rpd[i]) > tol * (1 + std::abs(bd[i]) + std::abs(Axd[i]));
        if (!rowsUnconverged) {
          multiply(x, m_Ax);
          for (Eigen::Index i = 0; i < m && !rowsUnconverged; ++i) {
            const value_type ar = std::abs(Axd[i] + sd[i] - bd[i]);
            rowsUnconverged = !std::isfinite(ar) || ar > rpTol ||
                              ar > tol * (1 + std::abs(bd[i]) + std::abs(Axd[i]));
          }
          if (!rowsUnconverged) {
            status = Status::Optimal;
            break;
          }
          refreshResiduals();
        }
      }
    }

    if (!factorNormalMatrix(m_scaling, m_tmp, m_dx) && fail()) break;
    m_dx = -grad - m_dx;
    solveNormal(m_dx);
    if (!m_dx.allFinite() && fail()) break;
    multiply(m_dx, m_Adx);
    Lanes qmax_l(1.0), qmin_l(0.0), s1_l(0), s2_l(0), s3_l(0);
    forEachLane(m, [&](Eigen::Index k, int l) {
      const value_type axr = Adxd[k] + rpd[k], si = sd[k], yi = yd[k], q = axr * invSd[k];
      const value_type dy = yi * (q - 1.0), ds = -axr;
      dyd[k] = dy;
      dsd[k] = ds;
      qmax_l[l] = std::max(qmax_l[l], q);
      qmin_l[l] = std::min(qmin_l[l], q);
      s1_l[l] += ds * yi;
      s2_l[l] += si * dy;
      s3_l[l] += ds * dy;
    });
    const value_type qmax = qmax_l.max(), qmin = qmin_l.min();
    const value_type ap_aff = qmax > 1.0 ? 1.0 / qmax : 1.0,
                     ad_aff = qmin < 0.0 ? 1.0 / (1.0 - qmin) : 1.0;
    const value_type mu_aff =
        (gap + ap_aff * s1_l.sum() + ad_aff * s2_l.sum() + ap_aff * ad_aff * s3_l.sum()) / m;
    const value_type mu_ratio = mu > 0 ? std::clamp(mu_aff / mu, 0.0, 1.0) : 0.0;
    const value_type sigma = mu_ratio * mu_ratio * mu_ratio;

    transposePass<true>(m_y.data(), sigma * mu, m_dx);
    m_dx = -grad - m_dx;
    solveNormal(m_dx);
    if (!m_dx.allFinite() && fail()) break;
    multiply(m_dx, m_Adx);
    Lanes invAp_l(0.995), invAd_l(0.995);
    bool stepNaN = false;
    forEachLane(m, [&](Eigen::Index k, int l) {
      const value_type axr = Adxd[k] + rpd[k], dy = Dd[k] * axr - zd[k], ds = -axr;
      dyd[k] = dy;
      dsd[k] = ds;
      const value_type qp = axr * invSd[k];
      stepNaN = stepNaN || std::isnan(qp) || std::isnan(dy);
      if (qp > invAp_l[l]) invAp_l[l] = qp;
      if (-dy > invAd_l[l] * yd[k]) invAd_l[l] = -dy / yd[k];
    });
    const value_type invAp = invAp_l.max(), invAd = invAd_l.max();
    value_type ap = invAp > 0.995 ? 0.995 / invAp : 1.0;
    value_type ad = invAd > 0.995 ? 0.995 / invAd : 1.0;
    if ((stepNaN || !std::isfinite(ap) || !std::isfinite(ad)) && fail()) break;
    if (m_options.max_correctors > 0 && std::min(ap, ad) < 0.65 && mu > 0)
      improveCentrality(mu, sigma, ap, ad);
    x += ap * m_dx;
    evalState(std::true_type{}, ap, ad);
    if (!x.allFinite() && fail()) break;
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
