// Included multiple times across translation units compiled with different ISA
// flags. Must stay strictly Eigen-free.
#ifndef VEGAM_BLP_ISA_NS
#error "VEGAM_BLP_ISA_NS must be defined before including banded_lp_kernels_impl.hpp"
#endif
#ifndef VEGAM_BLP_LANES
#error "VEGAM_BLP_LANES must be defined before including banded_lp_kernels_impl.hpp"
#endif
#ifndef VEGAM_BLP_MAKE_OPS
#error "VEGAM_BLP_MAKE_OPS must be defined before including banded_lp_kernels_impl.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include "solver/banded_lp_kernels.hpp"

namespace vegam {
namespace solver {
namespace detail {
namespace VEGAM_BLP_ISA_NS {

constexpr int W = kKernelWidth;
constexpr int B = kKernelCostWidth;
constexpr int kLanes = VEGAM_BLP_LANES;
constexpr double kInf = std::numeric_limits<double>::infinity();

// Unconditional division keeps loops vectorizable (compilers will not speculate conditional divs).
inline double stepBound(double v, double dv) {
  constexpr double tiny = std::numeric_limits<double>::min();
  const double den = dv < -tiny ? dv : -tiny;
  return -v / den;
}

// Striped accumulators so compilers vectorize FP min/max reductions without -ffinite-math-only.
struct Lanes {
  double v[kLanes];
  explicit Lanes(double init) {
    for (int l = 0; l < kLanes; ++l) v[l] = init;
  }
  double& operator[](int l) { return v[l]; }
  double min() const {
    double r = v[0];
    for (int l = 1; l < kLanes; ++l) r = std::min(r, v[l]);
    return r;
  }
  double max() const {
    double r = v[0];
    for (int l = 1; l < kLanes; ++l) r = std::max(r, v[l]);
    return r;
  }
  double sum() const {
    double r = v[0];
    for (int l = 1; l < kLanes; ++l) r += v[l];
    return r;
  }
};

void preparePredictorLoop(std::ptrdiff_t m, const double* VEGAM_RESTRICT Axd,
                          const double* VEGAM_RESTRICT sd, const double* VEGAM_RESTRICT yd,
                          const double* VEGAM_RESTRICT bd, double* VEGAM_RESTRICT rpd,
                          double* VEGAM_RESTRICT Dd, double* VEGAM_RESTRICT tmpd, double& gap,
                          double& rp) {
  Lanes gap_l(0), rp_l(0);
  std::ptrdiff_t i = 0;
  for (; i + kLanes <= m; i += kLanes) {
#pragma omp simd
    for (int l = 0; l < kLanes; ++l) {
      const std::ptrdiff_t k = i + l;
      const double r = Axd[k] + sd[k] - bd[k];
      rpd[k] = r;
      rp_l[l] = std::max(rp_l[l], std::abs(r));
      gap_l[l] += sd[k] * yd[k];
      const double d = yd[k] / sd[k];
      Dd[k] = d;
      tmpd[k] = d * r;
    }
  }
  for (; i < m; ++i) {
    const double r = Axd[i] + sd[i] - bd[i];
    rpd[i] = r;
    rp_l[0] = std::max(rp_l[0], std::abs(r));
    gap_l[0] += sd[i] * yd[i];
    const double d = yd[i] / sd[i];
    Dd[i] = d;
    tmpd[i] = d * r;
  }
  gap = gap_l.sum();
  rp = rp_l.max();
}

void affineStepLoop(std::ptrdiff_t m, const double* VEGAM_RESTRICT Adxd,
                    const double* VEGAM_RESTRICT rpd, const double* VEGAM_RESTRICT sd,
                    const double* VEGAM_RESTRICT yd, double* VEGAM_RESTRICT dyd,
                    double* VEGAM_RESTRICT dsd, double& ap_aff, double& ad_aff, double& S1,
                    double& S2, double& S3) {
  // Single division q = (Adx + rp) / s gives ds = -axr, dy = y * (q - 1),
  // ap_aff = min(1, 1 / max(1, max q)), ad_aff = min(1, 1 / (1 - min(0, min q))).
  Lanes qmax_l(1.0), qmin_l(0.0), S1_l(0), S2_l(0), S3_l(0);
  std::ptrdiff_t i = 0;
  for (; i + kLanes <= m; i += kLanes) {
#pragma omp simd
    for (int l = 0; l < kLanes; ++l) {
      const std::ptrdiff_t k = i + l;
      const double axr = Adxd[k] + rpd[k];
      const double si = sd[k], yi = yd[k];
      const double q = axr / si;
      const double dy = yi * (q - 1.0);
      const double ds = -axr;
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
    const double axr = Adxd[i] + rpd[i];
    const double si = sd[i], yi = yd[i];
    const double q = axr / si;
    const double dy = yi * (q - 1.0);
    const double ds = -axr;
    dyd[i] = dy;
    dsd[i] = ds;
    qmax_l[0] = std::max(qmax_l[0], q);
    qmin_l[0] = std::min(qmin_l[0], q);
    S1_l[0] += ds * yi;
    S2_l[0] += si * dy;
    S3_l[0] += ds * dy;
  }
  const double qmax = qmax_l.max();
  const double qmin = qmin_l.min();
  ap_aff = qmax > 1.0 ? 1.0 / qmax : 1.0;
  ad_aff = qmin < 0.0 ? 1.0 / (1.0 - qmin) : 1.0;
  S1 = S1_l.sum();
  S2 = S2_l.sum();
  S3 = S3_l.sum();
}

void correctorStepLoop(std::ptrdiff_t m, const double* VEGAM_RESTRICT Adxd,
                       const double* VEGAM_RESTRICT rpd, const double* VEGAM_RESTRICT Dd,
                       const double* VEGAM_RESTRICT sd, const double* VEGAM_RESTRICT yd,
                       const double* VEGAM_RESTRICT zd, double* VEGAM_RESTRICT dyd,
                       double* VEGAM_RESTRICT dsd, double& ap, double& ad) {
  Lanes ap_l(kInf), ad_l(kInf);
  std::ptrdiff_t i = 0;
  for (; i + kLanes <= m; i += kLanes) {
#pragma omp simd
    for (int l = 0; l < kLanes; ++l) {
      const std::ptrdiff_t k = i + l;
      const double axr = Adxd[k] + rpd[k];
      const double dy = Dd[k] * axr - zd[k];
      const double ds = -axr;
      dyd[k] = dy;
      dsd[k] = ds;
      ap_l[l] = std::min(ap_l[l], stepBound(sd[k], ds));
      ad_l[l] = std::min(ad_l[l], stepBound(yd[k], dy));
    }
  }
  for (; i < m; ++i) {
    const double axr = Adxd[i] + rpd[i];
    const double dy = Dd[i] * axr - zd[i];
    const double ds = -axr;
    dyd[i] = dy;
    dsd[i] = ds;
    ap_l[0] = std::min(ap_l[0], stepBound(sd[i], ds));
    ad_l[0] = std::min(ad_l[0], stepBound(yd[i], dy));
  }
  ap = std::min(1.0, 0.995 * ap_l.min());
  ad = std::min(1.0, 0.995 * ad_l.min());
}

inline void fusedCorrectorRhsGroup(const double* VEGAM_RESTRICT a0, const double* VEGAM_RESTRICT a1,
                                   const double* VEGAM_RESTRICT a2, const double* VEGAM_RESTRICT a3,
                                   const double* VEGAM_RESTRICT dsd,
                                   const double* VEGAM_RESTRICT dyd,
                                   const double* VEGAM_RESTRICT sd, const double* VEGAM_RESTRICT yd,
                                   const double* VEGAM_RESTRICT tmpd, double* VEGAM_RESTRICT zd,
                                   double* VEGAM_RESTRICT o, double smu, std::ptrdiff_t s,
                                   std::ptrdiff_t r0, std::ptrdiff_t r1) {
  double t0 = 0, t1 = 0, t2 = 0, t3 = 0;
#pragma omp simd reduction(+ : t0, t1, t2, t3)
  for (std::ptrdiff_t r = r0; r < r1; ++r) {
    const double c = (dsd[r] * dyd[r] - smu) / sd[r];
    zd[r] = yd[r] + c;
    const double tm = tmpd[r] - c;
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

double centralityTargetLoop(std::ptrdiff_t m, const double* VEGAM_RESTRICT sd,
                            const double* VEGAM_RESTRICT yd, const double* VEGAM_RESTRICT dsd,
                            const double* VEGAM_RESTRICT dyd, double* VEGAM_RESTRICT tmpd,
                            double ap_t, double ad_t, double lo_t, double hi_t) {
  Lanes tmax_l(0);
  std::ptrdiff_t i = 0;
  for (; i + kLanes <= m; i += kLanes) {
#pragma omp simd
    for (int l = 0; l < kLanes; ++l) {
      const std::ptrdiff_t k = i + l;
      const double st = sd[k] + ap_t * dsd[k];
      const double yt = yd[k] + ad_t * dyd[k];
      const double vt = (st < 0 && yt < 0) ? -(st * yt) : (st * yt);
      double t = 0;
      if (vt < lo_t)
        t = lo_t - vt;
      else if (vt > hi_t)
        t = std::max(hi_t - vt, -hi_t);
      tmpd[k] = t / sd[k];
      tmax_l[l] = std::max(tmax_l[l], std::abs(t));
    }
  }
  for (; i < m; ++i) {
    const double st = sd[i] + ap_t * dsd[i];
    const double yt = yd[i] + ad_t * dyd[i];
    const double vt = (st < 0 && yt < 0) ? -(st * yt) : (st * yt);
    double t = 0;
    if (vt < lo_t)
      t = lo_t - vt;
    else if (vt > hi_t)
      t = std::max(hi_t - vt, -hi_t);
    tmpd[i] = t / sd[i];
    tmax_l[0] = std::max(tmax_l[0], std::abs(t));
  }
  return tmax_l.max();
}

void centralityStepLoop(std::ptrdiff_t m, const double* VEGAM_RESTRICT Addxd,
                        const double* VEGAM_RESTRICT sd, const double* VEGAM_RESTRICT yd,
                        const double* VEGAM_RESTRICT dsd, const double* VEGAM_RESTRICT dyd,
                        const double* VEGAM_RESTRICT Dd, const double* VEGAM_RESTRICT tmpd,
                        double& ap_try, double& ad_try) {
  Lanes ap_l(kInf), ad_l(kInf);
  std::ptrdiff_t i = 0;
  for (; i + kLanes <= m; i += kLanes) {
#pragma omp simd
    for (int l = 0; l < kLanes; ++l) {
      const std::ptrdiff_t k = i + l;
      const double a = Addxd[k];
      const double ds_try = dsd[k] - a;
      const double dy_try = dyd[k] + Dd[k] * a + tmpd[k];
      ap_l[l] = std::min(ap_l[l], stepBound(sd[k], ds_try));
      ad_l[l] = std::min(ad_l[l], stepBound(yd[k], dy_try));
    }
  }
  for (; i < m; ++i) {
    const double a = Addxd[i];
    const double ds_try = dsd[i] - a;
    const double dy_try = dyd[i] + Dd[i] * a + tmpd[i];
    ap_l[0] = std::min(ap_l[0], stepBound(sd[i], ds_try));
    ad_l[0] = std::min(ad_l[0], stepBound(yd[i], dy_try));
  }
  ap_try = std::min(1.0, 0.995 * ap_l.min());
  ad_try = std::min(1.0, 0.995 * ad_l.min());
}

inline void multiplyGroups(const double* VEGAM_RESTRICT a0, const double* VEGAM_RESTRICT a1,
                           const double* VEGAM_RESTRICT a2, const double* VEGAM_RESTRICT a3,
                           const double* VEGAM_RESTRICT x, double* VEGAM_RESTRICT o,
                           std::ptrdiff_t s, std::ptrdiff_t r0, std::ptrdiff_t r1) {
  const double x0 = x[s], x1 = x[s + 1], x2 = x[s + 2], x3 = x[s + 3];
#pragma omp simd
  for (std::ptrdiff_t r = r0; r < r1; ++r) o[r] = a0[r] * x0 + a1[r] * x1 + a2[r] * x2 + a3[r] * x3;
}

inline void multiplyTransposedGroup(const double* VEGAM_RESTRICT a0,
                                    const double* VEGAM_RESTRICT a1,
                                    const double* VEGAM_RESTRICT a2,
                                    const double* VEGAM_RESTRICT a3,
                                    const double* VEGAM_RESTRICT yd, double* VEGAM_RESTRICT o,
                                    std::ptrdiff_t s, std::ptrdiff_t r0, std::ptrdiff_t r1) {
  double t0 = 0, t1 = 0, t2 = 0, t3 = 0;
#pragma omp simd reduction(+ : t0, t1, t2, t3)
  for (std::ptrdiff_t r = r0; r < r1; ++r) {
    const double yr = yd[r];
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
inline void accumulateGroup(const double* VEGAM_RESTRICT a0, const double* VEGAM_RESTRICT a1,
                            const double* VEGAM_RESTRICT a2, const double* VEGAM_RESTRICT a3,
                            const double* VEGAM_RESTRICT dd, const double* VEGAM_RESTRICT tmpd,
                            double* VEGAM_RESTRICT L, double* VEGAM_RESTRICT rhss,
                            std::ptrdiff_t r0, std::ptrdiff_t r1) {
  double c00 = 0, c10 = 0, c11 = 0, c20 = 0, c21 = 0, c22 = 0, c30 = 0, c31 = 0, c32 = 0, c33 = 0;
  double t0 = 0, t1 = 0, t2 = 0, t3 = 0;
#pragma omp simd reduction(+ : c00, c10, c11, c20, c21, c22, c30, c31, c32, c33, t0, t1, t2, t3)
  for (std::ptrdiff_t r = r0; r < r1; ++r) {
    const double dr = dd[r];
    const double tr = tmpd[r];
    const double r0v = a0[r], r1v = a1[r], r2v = a2[r], r3v = a3[r];
    const double w0 = dr * r0v, w1 = dr * r1v, w2 = dr * r2v, w3 = dr * r3v;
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

void multiplyKernel(std::ptrdiff_t nn, std::ptrdiff_t m, std::ptrdiff_t K, std::ptrdiff_t n,
                    bool hasBounds, std::ptrdiff_t groups, const std::ptrdiff_t* groupBegin,
                    const double* a0, const double* a1, const double* a2, const double* a3,
                    const AbsCost* absCosts, const double* xd, double* o) {
  const std::ptrdiff_t mBase = m + 2 * K;
  for (std::ptrdiff_t s = 0; s < groups; ++s) {
    const std::ptrdiff_t r0 = groupBegin[s], r1 = groupBegin[s + 1];
    if (r0 != r1) multiplyGroups(a0, a1, a2, a3, xd, o, s, r0, r1);
  }
  for (std::ptrdiff_t k = 0; k < K; ++k) {
    const AbsCost& ac = absCosts[k];
    const double* c = ac.coef.data();
    const double* xs = xd + ac.start;
    double v = 0;
    if (ac.width == W)
      v = c[0] * xs[0] + c[1] * xs[1] + c[2] * xs[2] + c[3] * xs[3];
    else
      v = (c[0] * xs[0] + c[1] * xs[1] + c[2] * xs[2]) +
          (c[3] * xs[3] + c[4] * xs[4] + c[5] * xs[5]);
    const double t = xd[nn + k];
    o[m + 2 * k] = v - t;
    o[m + 2 * k + 1] = -v - t;
  }
  if (hasBounds) {
    double* ob = o + mBase;
#pragma omp simd
    for (std::ptrdiff_t j = 0; j < n; ++j) {
      ob[j] = xd[j];
      ob[n + j] = -xd[j];
    }
  }
}

void multiplyTransposedKernel(std::ptrdiff_t nn, std::ptrdiff_t m, std::ptrdiff_t K,
                              std::ptrdiff_t n, bool hasBounds, std::ptrdiff_t groups,
                              const std::ptrdiff_t* groupBegin, const double* a0, const double* a1,
                              const double* a2, const double* a3, const AbsCost* absCosts,
                              const double* yd, double* o) {
  const std::ptrdiff_t mBase = m + 2 * K;
  for (std::ptrdiff_t s = 0; s < groups; ++s) {
    const std::ptrdiff_t r0 = groupBegin[s], r1 = groupBegin[s + 1];
    if (r0 != r1) multiplyTransposedGroup(a0, a1, a2, a3, yd, o, s, r0, r1);
  }
  for (std::ptrdiff_t k = 0; k < K; ++k) {
    const AbsCost& ac = absCosts[k];
    const double* c = ac.coef.data();
    double* os = o + ac.start;
    const double y1 = yd[m + 2 * k], y2 = yd[m + 2 * k + 1];
    const double diff = y1 - y2;
    if (ac.width == W) {
      for (int w = 0; w < W; ++w) os[w] += c[w] * diff;
    } else {
      for (int w = 0; w < B; ++w) os[w] += c[w] * diff;
    }
    o[nn + k] = -(y1 + y2);
  }
  if (hasBounds) {
    const double* yb = yd + mBase;
#pragma omp simd
    for (std::ptrdiff_t j = 0; j < n; ++j) o[j] += yb[j] - yb[n + j];
  }
}

template <int Band>
bool factorNormalKernelT(std::ptrdiff_t nn, std::ptrdiff_t m, std::ptrdiff_t K, std::ptrdiff_t n,
                         bool hasBounds, std::ptrdiff_t groups, const std::ptrdiff_t* groupBegin,
                         const double* a0, const double* a1, const double* a2, const double* a3,
                         const AbsCost* absCosts, const double* dd, const double* tmpd, double* Ld,
                         double* invD, double* Ud, double* absInvDiag, double* absOff,
                         double* absRatio, double* rhss) {
  // Accumulate A^T D A and predictor A^T tmp in one pass over the grouped rows.
  for (std::ptrdiff_t s = 0; s < groups; ++s) {
    const std::ptrdiff_t r0 = groupBegin[s], r1 = groupBegin[s + 1];
    if (r0 != r1) accumulateGroup<Band>(a0, a1, a2, a3, dd, tmpd, Ld + s * Band, rhss + s, r0, r1);
  }
  if constexpr (Band == B) {
    // Schur complement eliminating auxiliary variable t adds 4 d1 d2 / (d1 + d2) c c^T.
    for (std::ptrdiff_t k = 0; k < K; ++k) {
      const double d1 = dd[m + 2 * k], d2 = dd[m + 2 * k + 1];
      const double sum = d1 + d2;
      if (!(sum > 0) || !std::isfinite(sum)) return false;
      const double invSum = 1.0 / sum;
      const double off = d2 - d1;
      absInvDiag[k] = invSum;
      absOff[k] = off;
      absRatio[k] = off * invSum;
      const double weight = 4 * d1 * (d2 * invSum);
      const AbsCost& ac = absCosts[k];
      const double* c = ac.coef.data();
      const std::ptrdiff_t st = ac.start;
      double* L = Ld + st * B;
      const double t1 = tmpd[m + 2 * k], t2 = tmpd[m + 2 * k + 1];
      const double diff = t1 - t2;
      double* rk = rhss + st;
      if (ac.width == W) {
        for (int i = 0; i < W; ++i) {
          rk[i] += c[i] * diff;
          if (c[i] == 0) continue;
          const double wi = weight * c[i];
          for (int j = 0; j <= i; ++j) L[i * B + (i - j)] += wi * c[j];
        }
      } else {
        for (int i = 0; i < B; ++i) {
          rk[i] += c[i] * diff;
          if (c[i] == 0) continue;
          const double wi = weight * c[i];
          for (int j = 0; j <= i; ++j) L[i * B + (i - j)] += wi * c[j];
        }
      }
      rhss[nn + k] = -(t1 + t2);
    }
  }
  if (hasBounds) {
    const std::ptrdiff_t mBase = m + 2 * K;
    const double* db = dd + mBase;
    const double* tb = tmpd + mBase;
#pragma omp simd
    for (std::ptrdiff_t j = 0; j < n; ++j) {
      Ld[j * Band] += db[j] + db[n + j];
      rhss[j] += tb[j] - tb[n + j];
    }
  }
  double max_diag = 0;
  for (std::ptrdiff_t i = 0; i < nn; ++i) max_diag = std::max(max_diag, Ld[i * Band]);
  if (!(max_diag > 0) || !std::isfinite(max_diag)) return false;
  const double reg = 1e-13 * max_diag;
  // In-place unit-diagonal banded LDL^T (L_ii = 1, D_i stored as 1 / D_i in invD).
  // Prologue handles rows j < Band - 1; the interior is unrolled with balanced trees.
  constexpr int Sub = Band - 1;
  double v[Sub];
  for (std::ptrdiff_t j = 0; j < Sub; ++j) {
    for (std::ptrdiff_t i = 0; i < j; ++i) {
      double s = Ld[j * Band + (j - i)];
      for (std::ptrdiff_t k = 0; k < i; ++k) s -= v[k] * Ld[i * Band + (i - k)];
      v[i] = s;
      Ld[j * Band + (j - i)] = s * invD[i];
    }
    double diag = Ld[j * Band];
    for (std::ptrdiff_t k = 0; k < j; ++k) diag -= Ld[j * Band + (j - k)] * v[k];
    invD[j] = 1.0 / (std::max(diag, reg) + reg);
  }
  if constexpr (Band == B) {
    for (std::ptrdiff_t j = 5; j < nn; ++j) {
      double* Lj = Ld + j * 6;
      const double* Lm1 = Lj - 6;
      const double* Lm2 = Lj - 12;
      const double* Lm3 = Lj - 18;
      const double* Lm4 = Lj - 24;
      const double v5 = Lj[5];
      const double l5 = v5 * invD[j - 5];
      const double v4 = Lj[4] - v5 * Lm4[1];
      const double l4 = v4 * invD[j - 4];
      const double v3 = Lj[3] - (v5 * Lm3[2] + v4 * Lm3[1]);
      const double l3 = v3 * invD[j - 3];
      const double v2 = Lj[2] - (v5 * Lm2[3] + v4 * Lm2[2]) - v3 * Lm2[1];
      const double l2 = v2 * invD[j - 2];
      const double v1 = Lj[1] - (v5 * Lm1[4] + v4 * Lm1[3]) - (v3 * Lm1[2] + v2 * Lm1[1]);
      const double l1 = v1 * invD[j - 1];
      const double sum = Lj[0] - ((l5 * v5 + l4 * v4) + (l3 * v3 + l2 * v2) + l1 * v1);
      Lj[5] = l5;
      Lj[4] = l4;
      Lj[3] = l3;
      Lj[2] = l2;
      Lj[1] = l1;
      invD[j] = 1.0 / (std::max(sum, reg) + reg);
    }
  } else {
    for (std::ptrdiff_t j = 3; j < nn; ++j) {
      double* Lj = Ld + j * 4;
      const double* Lm1 = Lj - 4;
      const double* Lm2 = Lj - 8;
      const double v3 = Lj[3];
      const double l3 = v3 * invD[j - 3];
      const double v2 = Lj[2] - v3 * Lm2[1];
      const double l2 = v2 * invD[j - 2];
      const double v1 = Lj[1] - (v3 * Lm1[2] + v2 * Lm1[1]);
      const double l1 = v1 * invD[j - 1];
      const double sum = Lj[0] - (l3 * v3 + l2 * v2 + l1 * v1);
      Lj[3] = l3;
      Lj[2] = l2;
      Lj[1] = l1;
      invD[j] = 1.0 / (std::max(sum, reg) + reg);
    }
  }
  // Transposed off-diagonal upper band for contiguous backward substitution.
  const std::ptrdiff_t full = nn - Sub;
  for (std::ptrdiff_t i = 0; i < full; ++i) {
    double* Ui = Ud + i * Sub;
    for (int off = 1; off < Band; ++off) Ui[off - 1] = Ld[(i + off) * Band + off];
  }
  for (std::ptrdiff_t i = full; i < nn; ++i) {
    double* Ui = Ud + i * Sub;
    for (int off = 1; off < Band; ++off)
      Ui[off - 1] = (i + off < nn) ? Ld[(i + off) * Band + off] : 0.0;
  }
  return true;
}

template <int Band>
void solveNormalKernelT(std::ptrdiff_t nn, std::ptrdiff_t K, const AbsCost* absCosts,
                        const double* absInvDiag, const double* absOff, const double* absRatio,
                        const double* L, const double* U, const double* invD, double* r) {
  if constexpr (Band == B) {
    // Block elimination of the auxiliary variables of the absolute-value costs.
    for (std::ptrdiff_t k = 0; k < K; ++k) {
      const AbsCost& ac = absCosts[k];
      const double* c = ac.coef.data();
      double* rk = r + ac.start;
      const double g = absRatio[k] * r[nn + k];
      if (ac.width == W) {
        for (int w = 0; w < W; ++w) rk[w] -= g * c[w];
      } else {
        for (int w = 0; w < B; ++w) rk[w] -= g * c[w];
      }
    }
  }
  constexpr int Sub = Band - 1;
  // Unit-diagonal forward substitution with sliding registers and tree reduction.
  for (std::ptrdiff_t i = 0; i < Sub; ++i) {
    double v = r[i];
    const double* Li = L + i * Band;
    for (std::ptrdiff_t k = 0; k < i; ++k) v -= Li[i - k] * r[k];
    r[i] = v;
  }
  if constexpr (Band == B) {
    double r1 = r[4], r2 = r[3], r3 = r[2], r4 = r[1], r5 = r[0];
    for (std::ptrdiff_t i = 5; i < nn; ++i) {
      const double* Li = L + i * 6;
      const double old = (r[i] - (Li[2] * r2 + Li[3] * r3)) - (Li[4] * r4 + Li[5] * r5);
      const double r0 = old - Li[1] * r1;
      r[i] = r0;
      r5 = r4;
      r4 = r3;
      r3 = r2;
      r2 = r1;
      r1 = r0;
    }
  } else {
    double r1 = r[2], r2 = r[1], r3 = r[0];
    for (std::ptrdiff_t i = 3; i < nn; ++i) {
      const double* Li = L + i * 4;
      const double old = r[i] - (Li[2] * r2 + Li[3] * r3);
      const double r0 = old - Li[1] * r1;
      r[i] = r0;
      r3 = r2;
      r2 = r1;
      r1 = r0;
    }
  }
#pragma omp simd
  for (std::ptrdiff_t i = 0; i < nn; ++i) r[i] *= invD[i];
  // Unit-diagonal backward substitution over contiguous transposed upper band U.
  for (std::ptrdiff_t i = nn - 1; i > nn - Band; --i) {
    double v = r[i];
    const double* Ui = U + i * Sub;
    for (std::ptrdiff_t off = 0; i + 1 + off < nn; ++off) v -= Ui[off] * r[i + 1 + off];
    r[i] = v;
  }
  if constexpr (Band == B) {
    double r1 = r[nn - 5], r2 = r[nn - 4], r3 = r[nn - 3], r4 = r[nn - 2], r5 = r[nn - 1];
    for (std::ptrdiff_t i = nn - 6; i >= 0; --i) {
      const double* Ui = U + i * 5;
      const double old = (r[i] - (Ui[1] * r2 + Ui[2] * r3)) - (Ui[3] * r4 + Ui[4] * r5);
      const double r0 = old - Ui[0] * r1;
      r[i] = r0;
      r5 = r4;
      r4 = r3;
      r3 = r2;
      r2 = r1;
      r1 = r0;
    }
  } else {
    double r1 = r[nn - 3], r2 = r[nn - 2], r3 = r[nn - 1];
    for (std::ptrdiff_t i = nn - 4; i >= 0; --i) {
      const double* Ui = U + i * 3;
      const double old = r[i] - (Ui[1] * r2 + Ui[2] * r3);
      const double r0 = old - Ui[0] * r1;
      r[i] = r0;
      r3 = r2;
      r2 = r1;
      r1 = r0;
    }
  }
  if constexpr (Band == B) {
    for (std::ptrdiff_t k = 0; k < K; ++k) {
      const AbsCost& ac = absCosts[k];
      const double* c = ac.coef.data();
      const double* xs = r + ac.start;
      double v = 0;
      if (ac.width == W)
        v = c[0] * xs[0] + c[1] * xs[1] + c[2] * xs[2] + c[3] * xs[3];
      else
        v = (c[0] * xs[0] + c[1] * xs[1] + c[2] * xs[2]) +
            (c[3] * xs[3] + c[4] * xs[4] + c[5] * xs[5]);
      r[nn + k] = (r[nn + k] - absOff[k] * v) * absInvDiag[k];
    }
  }
}

void fusedCorrectorRhsKernel(std::ptrdiff_t nn, std::ptrdiff_t m, std::ptrdiff_t K,
                             std::ptrdiff_t n, bool hasBounds, std::ptrdiff_t groups,
                             const std::ptrdiff_t* groupBegin, const double* a0, const double* a1,
                             const double* a2, const double* a3, const AbsCost* absCosts,
                             const double* dsd, const double* dyd, const double* sd,
                             const double* yd, const double* tmpd, double* zd, double* o,
                             double smu) {
  for (std::ptrdiff_t s = 0; s < groups; ++s) {
    const std::ptrdiff_t r0 = groupBegin[s], r1 = groupBegin[s + 1];
    if (r0 != r1)
      fusedCorrectorRhsGroup(a0, a1, a2, a3, dsd, dyd, sd, yd, tmpd, zd, o, smu, s, r0, r1);
  }
  for (std::ptrdiff_t k = 0; k < K; ++k) {
    const AbsCost& ac = absCosts[k];
    const double* c = ac.coef.data();
    double* os = o + ac.start;
    const std::ptrdiff_t i1 = m + 2 * k, i2 = i1 + 1;
    const double c1 = (dsd[i1] * dyd[i1] - smu) / sd[i1];
    const double c2 = (dsd[i2] * dyd[i2] - smu) / sd[i2];
    zd[i1] = yd[i1] + c1;
    zd[i2] = yd[i2] + c2;
    const double tm1 = tmpd[i1] - c1, tm2 = tmpd[i2] - c2;
    const double diff = tm1 - tm2;
    if (ac.width == W) {
      for (int w = 0; w < W; ++w) os[w] += c[w] * diff;
    } else {
      for (int w = 0; w < B; ++w) os[w] += c[w] * diff;
    }
    o[nn + k] = -(tm1 + tm2);
  }
  if (hasBounds) {
    const std::ptrdiff_t mBase = m + 2 * K;
#pragma omp simd
    for (std::ptrdiff_t j = 0; j < n; ++j) {
      const std::ptrdiff_t iu = mBase + j, il = iu + n;
      const double cu = (dsd[iu] * dyd[iu] - smu) / sd[iu];
      const double cl = (dsd[il] * dyd[il] - smu) / sd[il];
      zd[iu] = yd[iu] + cu;
      zd[il] = yd[il] + cl;
      o[j] += (tmpd[iu] - cu) - (tmpd[il] - cl);
    }
  }
}

void updateStepKernel(std::ptrdiff_t m, const double* VEGAM_RESTRICT Adxd,
                      const double* VEGAM_RESTRICT dsd, const double* VEGAM_RESTRICT dyd, double ap,
                      double ad, double* VEGAM_RESTRICT Axd, double* VEGAM_RESTRICT sd,
                      double* VEGAM_RESTRICT yd) {
#pragma omp simd
  for (std::ptrdiff_t i = 0; i < m; ++i) {
    Axd[i] += ap * Adxd[i];
    sd[i] = std::max(sd[i] + ap * dsd[i], 1e-300);
    yd[i] = std::max(yd[i] + ad * dyd[i], 1e-300);
  }
}

}  // namespace VEGAM_BLP_ISA_NS

BandedLPKernelOps VEGAM_BLP_MAKE_OPS() {
  using namespace VEGAM_BLP_ISA_NS;
  return BandedLPKernelOps{
      &preparePredictorLoop,     &affineStepLoop,         &correctorStepLoop,
      &centralityTargetLoop,     &centralityStepLoop,     &multiplyKernel,
      &multiplyTransposedKernel, &factorNormalKernelT<W>, &factorNormalKernelT<B>,
      &solveNormalKernelT<W>,    &solveNormalKernelT<B>,  &fusedCorrectorRhsKernel,
      &updateStepKernel,
  };
}

}  // namespace detail
}  // namespace solver
}  // namespace vegam
