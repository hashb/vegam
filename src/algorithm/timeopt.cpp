// TimeOpt fixed-path timing optimizer (Sundaralingam et al., "cuRoboV2-Fast",
// arXiv:2611.06913, Section III-C).
//
// Represents squared path speed x_r(s) = sd^2 as a clamped cubic B-spline
//   x_r(s) = sum_{l=0}^{L-1} B_l(s) r_l
// and solves the minimum-duration timing problem under sampled velocity,
// acceleration, torque, jerk, torque-rate, tool, and custom constraints using a
// banded primal-dual predictor-corrector interior-point method.

#include "algorithm/timeopt_core.hpp"

#include "algorithm/limit_steps.hpp"
#include "algorithm/tool_curve.hpp"
#include "algorithm/toppra3_core.hpp"
#include "algorithm/torque_curve.hpp"
#include "constraint/bounds_helpers.hpp"
#include "constraint/raw_params.hpp"
#include "exact_type.hpp"
#include "log_internal.hpp"
#include "parameterizer/quintic_helpers.hpp"
#include "tolerances.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vegam/constraint/joint_acceleration.hpp>
#include <vegam/constraint/joint_jerk.hpp>
#include <vegam/constraint/joint_torque.hpp>
#include <vegam/constraint/joint_torque_rate.hpp>
#include <vegam/constraint/joint_velocity.hpp>
#include <vegam/geometric_path/piecewise_poly_path.hpp>
#include <vegam/parameterizer/const_accel.hpp>
#include <vegam/parameterizer/quintic_spline.hpp>

namespace vegam {
namespace algorithm {

namespace {

constexpr value_type kUBoundInactive = 1e11;
constexpr value_type kSampleSpacing = 0.01;
constexpr value_type kEndGammaMax =
    2.0 / 3.0;  // Exact S-curve monotonicity/jerk ratio a1 <= 2/3 x1/D
constexpr value_type kModelMargin = 2e-3;
constexpr value_type kFastVelMargin = 1.5e-3;
constexpr value_type kFastAccMargin = 2.2e-2;
constexpr value_type kFastJerkMargin = 1.4e-2;
constexpr value_type kFast2ndAccMargin = 6.0e-3;
constexpr int kEndpointRefinement = 6;
constexpr int kFastEndpointRefinement = 5;

// Interpolate squared velocity upper bound xHi = v_max^2 by linearly interpolating 1 / sqrt(xHi)
// (= ||dq/ds|| / v_lim). Exact for linear speed gain, conservative (HM <= AM) for linear limit
// ramps, and remains finite even when one endpoint has an infinite bound.
inline value_type interpXHi(value_type xHi0, value_type xHi1, value_type w0, value_type w1) {
  const bool f0 = std::isfinite(xHi0), f1 = std::isfinite(xHi1);
  if (!f0 && !f1) return infty;
  if (f0 && !(xHi0 > 0.0)) return xHi0;
  if (f1 && !(xHi1 > 0.0)) return xHi1;
  const value_type inv0 = f0 ? (1.0 / std::sqrt(xHi0)) : 0.0;
  const value_type inv1 = f1 ? (1.0 / std::sqrt(xHi1)) : 0.0;
  const value_type inv = w0 * inv0 + w1 * inv1;
  return inv > 0.0 ? (1.0 / (inv * inv)) : infty;
}

// O(h^3) concave-corrected harmonic interpolation of xHi = v_max^2 on [g_k, g_{k+1}].
// When f(s) = 1 / sqrt(xHi(s)) = ||J q'|| / v_lim is concave (local tool-speed peak inside the
// interval), adds the exact quadratic sagitta 0.5 * lam * (1 - lam) * h^2 * max(0, -f'').
template <typename InvVAt, typename StepsAt>
inline value_type interpXHiCurved(Eigen::Index k, Eigen::Index N, value_type lam,
                                  const Vector& deltas, InvVAt&& invVAt, StepsAt&& stepsAt) {
  bool ok0 = false, ok1 = false;
  value_type f0 = 0.0, f1 = 0.0;
  const value_type raw0 = invVAt(k, ok0, f0);
  if (!ok0) return raw0;
  const value_type raw1 = invVAt(k + 1, ok1, f1);
  if (!ok1) return raw1;
  const value_type w0 = 1.0 - lam, w1 = lam;
  const value_type fLin = w0 * f0 + w1 * f1;
  if (!(fLin > 0.0)) return infty;
  const value_type h = deltas[k];
  bool haveL = false, haveR = false;
  value_type d2L = 0.0, d2R = 0.0;
  if (k > 0 && !stepsAt(k)) {
    bool okM = false;
    value_type fM = 0.0;
    invVAt(k - 1, okM, fM);
    if (okM) {
      const value_type hL = deltas[k - 1];
      d2L = 2.0 * ((f1 - f0) / h - (f0 - fM) / hL) / (hL + h);
      haveL = std::isfinite(d2L);
    }
  }
  if (k + 1 < N && !stepsAt(k + 1)) {
    bool okP = false;
    value_type fP = 0.0;
    invVAt(k + 2, okP, fP);
    if (okP) {
      const value_type hR = deltas[k + 1];
      d2R = 2.0 * ((fP - f1) / hR - (f1 - f0) / h) / (h + hR);
      haveR = std::isfinite(d2R);
    }
  }
  const value_type d2 = (haveL && haveR) ? (w0 * d2L + w1 * d2R) : haveL ? d2L : haveR ? d2R : 0.0;
  const value_type sagitta =
      d2 < 0.0 ? std::min<value_type>(0.5 * lam * (1.0 - lam) * h * h * (-d2), 0.25 * fLin) : 0.0;
  const value_type fCorr = fLin + sagitta;
  return 1.0 / (fCorr * fCorr);
}

#if defined(__GNUC__) || defined(__clang__)
#define VEGAM_TO_RESTRICT __restrict__
#elif defined(_MSC_VER)
#define VEGAM_TO_RESTRICT __restrict
#else
#define VEGAM_TO_RESTRICT
#endif

// 64-row L1-resident SIMD block size and 4-lane horizontal min/max helpers (avoiding OpenMP FP
// min/max reduction pragmas that trigger Clang -Wpass-failed under -Werror while emitting full
// SSE2/AVX2 vector instructions on both GCC and Clang).
constexpr Eigen::Index kSimdBlock = 64;

inline value_type minBlock(const value_type* VEGAM_TO_RESTRICT buf, Eigen::Index len,
                           value_type cur) {
  alignas(32) value_type lane[4] = {cur, cur, cur, cur};
  Eigen::Index i = 0;
  for (; i + 4 <= len; i += 4) {
    for (int k = 0; k < 4; ++k) lane[k] = lane[k] < buf[i + k] ? lane[k] : buf[i + k];
  }
  for (; i < len; ++i) lane[0] = lane[0] < buf[i] ? lane[0] : buf[i];
  const value_type r0 = lane[0] < lane[1] ? lane[0] : lane[1];
  const value_type r1 = lane[2] < lane[3] ? lane[2] : lane[3];
  return r0 < r1 ? r0 : r1;
}

inline value_type maxBlock(const value_type* VEGAM_TO_RESTRICT buf, Eigen::Index len,
                           value_type cur) {
  alignas(32) value_type lane[4] = {cur, cur, cur, cur};
  Eigen::Index i = 0;
  for (; i + 4 <= len; i += 4) {
    for (int k = 0; k < 4; ++k) lane[k] = lane[k] > buf[i + k] ? lane[k] : buf[i + k];
  }
  for (; i < len; ++i) lane[0] = lane[0] > buf[i] ? lane[0] : buf[i];
  const value_type r0 = lane[0] > lane[1] ? lane[0] : lane[1];
  const value_type r1 = lane[2] > lane[3] ? lane[2] : lane[3];
  return r0 > r1 ? r0 : r1;
}

// Add symmetric rank-1 outer product w * g * g^T into lower-triangular banded H (stride 4)
// starting at column `col`.
inline void addSymRank1(value_type* H, Eigen::Index col, value_type w, const value_type g[4]) {
  value_type* h0 = H + col * 4;
  const value_type g0 = g[0], g1 = g[1], g2 = g[2], g3 = g[3];
  const value_type w0 = w * g0, w1 = w * g1, w2 = w * g2, w3 = w * g3;
  h0[0] += w0 * g0;
  h0[4 + 1] += w1 * g0;
  h0[4 + 0] += w1 * g1;
  h0[8 + 2] += w2 * g0;
  h0[8 + 1] += w2 * g1;
  h0[8 + 0] += w2 * g2;
  h0[12 + 3] += w3 * g0;
  h0[12 + 2] += w3 * g1;
  h0[12 + 1] += w3 * g2;
  h0[12 + 0] += w3 * g3;
}

// Flat SIMD accumulation of Gauss-Newton Hessian H += G^T diag(wH) G and dual residual
// rDual += G^T wDual over an entire row array (paired or one-sided) sorted by colStart.
// Processes 64-row L1-resident blocks with pure contiguous SIMD followed by monotonic run-flush.
inline void accumulateHgnAndDualFlat(
    const value_type* VEGAM_TO_RESTRICT g0, const value_type* VEGAM_TO_RESTRICT g1,
    const value_type* VEGAM_TO_RESTRICT g2, const value_type* VEGAM_TO_RESTRICT g3,
    const value_type* VEGAM_TO_RESTRICT wDual, const value_type* VEGAM_TO_RESTRICT wH,
    const int32_t* VEGAM_TO_RESTRICT col, Eigen::Index count, value_type* VEGAM_TO_RESTRICT Hgn,
    value_type* VEGAM_TO_RESTRICT rDual) {
  alignas(32) value_type b00[kSimdBlock], b10[kSimdBlock], b11[kSimdBlock], b20[kSimdBlock],
      b21[kSimdBlock], b22[kSimdBlock], b30[kSimdBlock], b31[kSimdBlock], b32[kSimdBlock],
      b33[kSimdBlock];
  alignas(32) value_type bd0[kSimdBlock], bd1[kSimdBlock], bd2[kSimdBlock], bd3[kSimdBlock];
  for (Eigen::Index base = 0; base < count; base += kSimdBlock) {
    const Eigen::Index len = std::min(kSimdBlock, count - base);
#pragma omp simd
    for (Eigen::Index i = 0; i < len; ++i) {
      const Eigen::Index r = base + i;
      const value_type v0 = g0[r], v1 = g1[r], v2 = g2[r], v3 = g3[r];
      const value_type wdv = wDual[r], whv = wH[r];
      bd0[i] = wdv * v0;
      bd1[i] = wdv * v1;
      bd2[i] = wdv * v2;
      bd3[i] = wdv * v3;
      const value_type u0 = whv * v0, u1 = whv * v1, u2 = whv * v2, u3 = whv * v3;
      b00[i] = u0 * v0;
      b10[i] = u1 * v0;
      b11[i] = u1 * v1;
      b20[i] = u2 * v0;
      b21[i] = u2 * v1;
      b22[i] = u2 * v2;
      b30[i] = u3 * v0;
      b31[i] = u3 * v1;
      b32[i] = u3 * v2;
      b33[i] = u3 * v3;
    }
    Eigen::Index i = 0;
    while (i < len) {
      const int32_t c = col[base + i];
      value_type c00 = b00[i], c10 = b10[i], c11 = b11[i], c20 = b20[i], c21 = b21[i], c22 = b22[i],
                 c30 = b30[i], c31 = b31[i], c32 = b32[i], c33 = b33[i];
      value_type d0 = bd0[i], d1 = bd1[i], d2 = bd2[i], d3 = bd3[i];
      ++i;
      while (i < len && col[base + i] == c) {
        c00 += b00[i];
        c10 += b10[i];
        c11 += b11[i];
        c20 += b20[i];
        c21 += b21[i];
        c22 += b22[i];
        c30 += b30[i];
        c31 += b31[i];
        c32 += b32[i];
        c33 += b33[i];
        d0 += bd0[i];
        d1 += bd1[i];
        d2 += bd2[i];
        d3 += bd3[i];
        ++i;
      }
      value_type* H = Hgn + static_cast<Eigen::Index>(c) * 4;
      H[0] += c00;
      H[4 + 1] += c10;
      H[4 + 0] += c11;
      H[8 + 2] += c20;
      H[8 + 1] += c21;
      H[8 + 0] += c22;
      H[12 + 3] += c30;
      H[12 + 2] += c31;
      H[12 + 1] += c32;
      H[12 + 0] += c33;
      value_type* rd = rDual + c;
      rd[0] += d0;
      rd[1] += d1;
      rd[2] += d2;
      rd[3] += d3;
    }
  }
}

// Flat SIMD accumulation of corrector RHS += G^T w over an entire paired or one-sided row array.
inline void accumulateRhsFlat(const value_type* VEGAM_TO_RESTRICT g0,
                              const value_type* VEGAM_TO_RESTRICT g1,
                              const value_type* VEGAM_TO_RESTRICT g2,
                              const value_type* VEGAM_TO_RESTRICT g3,
                              const value_type* VEGAM_TO_RESTRICT w,
                              const int32_t* VEGAM_TO_RESTRICT col, Eigen::Index count,
                              value_type* VEGAM_TO_RESTRICT rhs) {
  alignas(32) value_type t0[kSimdBlock], t1[kSimdBlock], t2[kSimdBlock], t3[kSimdBlock];
  for (Eigen::Index base = 0; base < count; base += kSimdBlock) {
    const Eigen::Index len = std::min(kSimdBlock, count - base);
#pragma omp simd
    for (Eigen::Index i = 0; i < len; ++i) {
      const Eigen::Index r = base + i;
      const value_type wr = w[r];
      t0[i] = wr * g0[r];
      t1[i] = wr * g1[r];
      t2[i] = wr * g2[r];
      t3[i] = wr * g3[r];
    }
    Eigen::Index i = 0;
    while (i < len) {
      const int32_t c = col[base + i];
      value_type a0 = t0[i], a1 = t1[i], a2 = t2[i], a3 = t3[i];
      ++i;
      while (i < len && col[base + i] == c) {
        a0 += t0[i];
        a1 += t1[i];
        a2 += t2[i];
        a3 += t3[i];
        ++i;
      }
      value_type* dst = rhs + c;
      dst[0] += a0;
      dst[1] += a1;
      dst[2] += a2;
      dst[3] += a3;
    }
  }
}

// Flat SIMD affine-scaling statistics & cross-term computation over all paired rows.
inline void affinePairedFlat(
    const value_type* VEGAM_TO_RESTRICT g0, const value_type* VEGAM_TO_RESTRICT g1,
    const value_type* VEGAM_TO_RESTRICT g2, const value_type* VEGAM_TO_RESTRICT g3,
    const int32_t* VEGAM_TO_RESTRICT col, const value_type* VEGAM_TO_RESTRICT drAff,
    const value_type* VEGAM_TO_RESTRICT invMHi, const value_type* VEGAM_TO_RESTRICT invMLo,
    const value_type* VEGAM_TO_RESTRICT lamHi, const value_type* VEGAM_TO_RESTRICT lamLo,
    value_type* VEGAM_TO_RESTRICT crossHi, value_type* VEGAM_TO_RESTRICT crossLo,
    Eigen::Index count, value_type& qmax, value_type& qmin, value_type& s1, value_type& s3) {
  alignas(32) value_type qHiB[kSimdBlock], qLoB[kSimdBlock];
  value_type qmx = qmax, qmn = qmin, s1a = s1, s3a = s3;
  for (Eigen::Index base = 0; base < count; base += kSimdBlock) {
    const Eigen::Index len = std::min(kSimdBlock, count - base);
#pragma omp simd reduction(+ : s1a, s3a)
    for (Eigen::Index i = 0; i < len; ++i) {
      const Eigen::Index r = base + i;
      const int32_t c = col[r];
      const value_type gdr =
          g0[r] * drAff[c] + g1[r] * drAff[c + 1] + g2[r] * drAff[c + 2] + g3[r] * drAff[c + 3];
      const value_type qh = gdr * invMHi[r];
      const value_type ql = -gdr * invMLo[r];
      const value_type lh = lamHi[r], ll = lamLo[r];
      const value_type ch = (-gdr) * (lh * (qh - 1.0));
      const value_type cl = gdr * (ll * (ql - 1.0));
      crossHi[r] = ch;
      crossLo[r] = cl;
      qHiB[i] = qh > ql ? qh : ql;
      qLoB[i] = qh < ql ? qh : ql;
      s1a += gdr * (ll - lh);
      s3a += ch + cl;
    }
    qmx = maxBlock(qHiB, len, qmx);
    qmn = minBlock(qLoB, len, qmn);
  }
  qmax = qmx;
  qmin = qmn;
  s1 = s1a;
  s3 = s3a;
}

// Flat SIMD affine-scaling statistics & cross-term computation over all one-sided rows.
inline void affineOneFlat(
    const value_type* VEGAM_TO_RESTRICT g0, const value_type* VEGAM_TO_RESTRICT g1,
    const value_type* VEGAM_TO_RESTRICT g2, const value_type* VEGAM_TO_RESTRICT g3,
    const int32_t* VEGAM_TO_RESTRICT col, const value_type* VEGAM_TO_RESTRICT drAff,
    const value_type* VEGAM_TO_RESTRICT invM, const value_type* VEGAM_TO_RESTRICT lam,
    value_type* VEGAM_TO_RESTRICT cross, Eigen::Index count, value_type& qmax, value_type& qmin,
    value_type& s1, value_type& s3) {
  alignas(32) value_type qB[kSimdBlock];
  value_type qmx = qmax, qmn = qmin, s1a = s1, s3a = s3;
  for (Eigen::Index base = 0; base < count; base += kSimdBlock) {
    const Eigen::Index len = std::min(kSimdBlock, count - base);
#pragma omp simd reduction(+ : s1a, s3a)
    for (Eigen::Index i = 0; i < len; ++i) {
      const Eigen::Index r = base + i;
      const int32_t c = col[r];
      const value_type gdr =
          g0[r] * drAff[c] + g1[r] * drAff[c + 1] + g2[r] * drAff[c + 2] + g3[r] * drAff[c + 3];
      const value_type q = gdr * invM[r];
      const value_type lr = lam[r];
      const value_type cr = (-gdr) * (lr * (q - 1.0));
      cross[r] = cr;
      qB[i] = q;
      s1a -= gdr * lr;
      s3a += cr;
    }
    qmx = maxBlock(qB, len, qmx);
    qmn = minBlock(qB, len, qmn);
  }
  qmax = qmx;
  qmin = qmn;
  s1 = s1a;
  s3 = s3a;
}

// Flat SIMD corrector dual recovery & zero-division step-bound check over all paired rows.
inline void recoverPairedFlat(
    const value_type* VEGAM_TO_RESTRICT g0, const value_type* VEGAM_TO_RESTRICT g1,
    const value_type* VEGAM_TO_RESTRICT g2, const value_type* VEGAM_TO_RESTRICT g3,
    const int32_t* VEGAM_TO_RESTRICT col, const value_type* VEGAM_TO_RESTRICT dr,
    const value_type* VEGAM_TO_RESTRICT invMHi, const value_type* VEGAM_TO_RESTRICT invMLo,
    const value_type* VEGAM_TO_RESTRICT lamHi, const value_type* VEGAM_TO_RESTRICT lamLo,
    const value_type* VEGAM_TO_RESTRICT crossHi, const value_type* VEGAM_TO_RESTRICT crossLo,
    value_type* VEGAM_TO_RESTRICT dlamHi, value_type* VEGAM_TO_RESTRICT dlamLo,
    value_type* VEGAM_TO_RESTRICT gdrOut, value_type sigmaMu, value_type crossWeight,
    Eigen::Index count, value_type& invAp, value_type& invAd) {
  alignas(32) value_type apB[kSimdBlock], sdB[kSimdBlock];
  const value_type curInvAd = invAd;
  value_type maxAp = invAp;
  value_type minSlackD = 0.0;
  for (Eigen::Index base = 0; base < count; base += kSimdBlock) {
    const Eigen::Index len = std::min(kSimdBlock, count - base);
#pragma omp simd
    for (Eigen::Index i = 0; i < len; ++i) {
      const Eigen::Index r = base + i;
      const int32_t c = col[r];
      const value_type gdr =
          g0[r] * dr[c] + g1[r] * dr[c + 1] + g2[r] * dr[c + 2] + g3[r] * dr[c + 3];
      gdrOut[r] = gdr;
      const value_type imh = invMHi[r], iml = invMLo[r];
      const value_type lh = lamHi[r], ll = lamLo[r];
      const value_type dlh = -lh + (sigmaMu - crossWeight * crossHi[r] + lh * gdr) * imh;
      const value_type dll = -ll + (sigmaMu - crossWeight * crossLo[r] - ll * gdr) * iml;
      dlamHi[r] = dlh;
      dlamLo[r] = dll;
      const value_type apH = gdr * imh, apL = -gdr * iml;
      apB[i] = apH > apL ? apH : apL;
      const value_type sdH = dlh + curInvAd * lh, sdL = dll + curInvAd * ll;
      sdB[i] = sdH < sdL ? sdH : sdL;
    }
    maxAp = maxBlock(apB, len, maxAp);
    minSlackD = minBlock(sdB, len, minSlackD);
  }
  invAp = maxAp;
  if (minSlackD < 0.0) {
    for (Eigen::Index r = 0; r < count; ++r) {
      if (-dlamHi[r] > invAd * lamHi[r]) invAd = -dlamHi[r] / lamHi[r];
      if (-dlamLo[r] > invAd * lamLo[r]) invAd = -dlamLo[r] / lamLo[r];
    }
  }
}

// Flat SIMD corrector dual recovery & zero-division step-bound check over all one-sided rows.
inline void recoverOneFlat(
    const value_type* VEGAM_TO_RESTRICT g0, const value_type* VEGAM_TO_RESTRICT g1,
    const value_type* VEGAM_TO_RESTRICT g2, const value_type* VEGAM_TO_RESTRICT g3,
    const int32_t* VEGAM_TO_RESTRICT col, const value_type* VEGAM_TO_RESTRICT dr,
    const value_type* VEGAM_TO_RESTRICT invM, const value_type* VEGAM_TO_RESTRICT lam,
    const value_type* VEGAM_TO_RESTRICT cross, value_type* VEGAM_TO_RESTRICT dlam,
    value_type* VEGAM_TO_RESTRICT gdrOut, value_type sigmaMu, value_type crossWeight,
    Eigen::Index count, value_type& invAp, value_type& invAd) {
  alignas(32) value_type apB[kSimdBlock], sdB[kSimdBlock];
  const value_type curInvAd = invAd;
  value_type maxAp = invAp;
  value_type minSlackD = 0.0;
  for (Eigen::Index base = 0; base < count; base += kSimdBlock) {
    const Eigen::Index len = std::min(kSimdBlock, count - base);
#pragma omp simd
    for (Eigen::Index i = 0; i < len; ++i) {
      const Eigen::Index r = base + i;
      const int32_t c = col[r];
      const value_type gdr =
          g0[r] * dr[c] + g1[r] * dr[c + 1] + g2[r] * dr[c + 2] + g3[r] * dr[c + 3];
      gdrOut[r] = gdr;
      const value_type im = invM[r], lr = lam[r];
      const value_type dl = -lr + (sigmaMu - crossWeight * cross[r] + lr * gdr) * im;
      dlam[r] = dl;
      apB[i] = gdr * im;
      sdB[i] = dl + curInvAd * lr;
    }
    maxAp = maxBlock(apB, len, maxAp);
    minSlackD = minBlock(sdB, len, minSlackD);
  }
  invAp = maxAp;
  if (minSlackD < 0.0) {
    for (Eigen::Index r = 0; r < count; ++r) {
      if (-dlam[r] > invAd * lam[r]) invAd = -dlam[r] / lam[r];
    }
  }
}

inline value_type dot4(const value_type a[4], const value_type* x) {
  return a[0] * x[0] + a[1] * x[1] + a[2] * x[2] + a[3] * x[3];
}

// Evaluate QuinticSpline kinematics (sd, sdd_signed, sddd) and their partial derivatives
// with respect to (x_end, a_signed) on an endpoint interval of length D with rest-end
// v0 = 0, a0 = (zeroA0 ? 0 : x / (2 D)) and interior end (v1 = sqrt(x), a1 = a_signed).
struct EndpointKinematics {
  value_type sd = 0, sdd = 0, sddd = 0;
  value_type dsd_dx = 0, dsd_da = 0;
  value_type dsdd_dx = 0, dsdd_da = 0;
  value_type dsddd_dx = 0, dsddd_da = 0;
  bool valid = false;
};

EndpointKinematics evalEndpointQuintic(value_type D, value_type theta, value_type x, value_type a,
                                       bool zeroA0 = true) {
  EndpointKinematics out;
  if (!(x > 0.0) || !(D > 0.0)) return out;
  const value_type a0 = zeroA0 ? 0.0 : (0.5 * x / D);
  const value_type da0_dx = zeroA0 ? 0.0 : (0.5 / D);
  const value_type disc = (zeroA0 ? 0.25 : (5.0 / 12.0)) * x - (a * D) / 3.0;
  if (!(disc > 1e-18 * x)) return out;
  const value_type ddisc_dx = zeroA0 ? 0.25 : (5.0 / 12.0);
  const value_type v = std::sqrt(x);
  const value_type q = std::sqrt(disc);
  const value_type denom = 0.5 * v + q;
  if (!(denom > 0.0)) return out;
  const value_type T = (2.0 * D) / denom;
  const value_type T2 = T * T;
  const value_type invT = 1.0 / T;
  const value_type invT2 = invT * invT;
  const value_type invT3 = invT2 * invT;

  const value_type dv_dx = 0.5 / v;
  const value_type ddenom_dx = 0.25 / v + 0.5 * ddisc_dx / q;
  const value_type ddenom_da = -D / (6.0 * q);
  const value_type dT_dx = -(T / denom) * ddenom_dx;
  const value_type dT_da = -(T / denom) * ddenom_da;

  const value_type vT = v * T;
  const value_type a0T2 = a0 * T2;
  const value_type a1T2 = a * T2;
  const value_type dvT_dx = dv_dx * T + v * dT_dx;
  const value_type dvT_da = v * dT_da;
  const value_type da0T2_dx = da0_dx * T2 + 2.0 * a0 * T * dT_dx;
  const value_type da0T2_da = 2.0 * a0 * T * dT_da;
  const value_type da1T2_dx = 2.0 * a * T * dT_dx;
  const value_type da1T2_da = T2 + 2.0 * a * T * dT_da;

  // P2 = 0.5 a0 T^2
  // P3 = 10 D - 4 vT - 1.5 a0 T^2 + 0.5 a1 T^2
  // P4 = -15 D + 7 vT + 1.5 a0 T^2 - a1 T^2
  // P5 = 6 D - 3 vT - 0.5 a0 T^2 + 0.5 a1 T^2 (vanishes identically when T solves intervalDuration)
  const value_type th = theta, th2 = th * th, th3 = th2 * th, th4 = th3 * th;
  const value_type P2 = 0.5 * a0T2;
  const value_type P3 = 10.0 * D - 4.0 * vT - 1.5 * a0T2 + 0.5 * a1T2;
  const value_type P4 = -15.0 * D + 7.0 * vT + 1.5 * a0T2 - a1T2;
  const value_type P5 = 6.0 * D - 3.0 * vT - 0.5 * a0T2 + 0.5 * a1T2;

  const value_type dP2_dx = 0.5 * da0T2_dx;
  const value_type dP2_da = 0.5 * da0T2_da;
  const value_type dP3_dx = -4.0 * dvT_dx - 1.5 * da0T2_dx + 0.5 * da1T2_dx;
  const value_type dP3_da = -4.0 * dvT_da - 1.5 * da0T2_da + 0.5 * da1T2_da;
  const value_type dP4_dx = 7.0 * dvT_dx + 1.5 * da0T2_dx - da1T2_dx;
  const value_type dP4_da = 7.0 * dvT_da + 1.5 * da0T2_da - da1T2_da;
  const value_type dP5_dx = -3.0 * dvT_dx - 0.5 * da0T2_dx + 0.5 * da1T2_dx;
  const value_type dP5_da = -3.0 * dvT_da - 0.5 * da0T2_da + 0.5 * da1T2_da;

  const value_type Nv = 2.0 * P2 * th + 3.0 * P3 * th2 + 4.0 * P4 * th3 + 5.0 * P5 * th4;
  const value_type dNv_dx =
      2.0 * dP2_dx * th + 3.0 * dP3_dx * th2 + 4.0 * dP4_dx * th3 + 5.0 * dP5_dx * th4;
  const value_type dNv_da =
      2.0 * dP2_da * th + 3.0 * dP3_da * th2 + 4.0 * dP4_da * th3 + 5.0 * dP5_da * th4;

  const value_type Na = 2.0 * P2 + 6.0 * P3 * th + 12.0 * P4 * th2 + 20.0 * P5 * th3;
  const value_type dNa_dx =
      2.0 * dP2_dx + 6.0 * dP3_dx * th + 12.0 * dP4_dx * th2 + 20.0 * dP5_dx * th3;
  const value_type dNa_da =
      2.0 * dP2_da + 6.0 * dP3_da * th + 12.0 * dP4_da * th2 + 20.0 * dP5_da * th3;

  const value_type Nj = 6.0 * P3 + 24.0 * P4 * th + 60.0 * P5 * th2;
  const value_type dNj_dx = 6.0 * dP3_dx + 24.0 * dP4_dx * th + 60.0 * dP5_dx * th2;
  const value_type dNj_da = 6.0 * dP3_da + 24.0 * dP4_da * th + 60.0 * dP5_da * th2;

  out.sd = Nv * invT;
  out.dsd_dx = (dNv_dx - out.sd * dT_dx) * invT;
  out.dsd_da = (dNv_da - out.sd * dT_da) * invT;

  out.sdd = Na * invT2;
  out.dsdd_dx = (dNa_dx - 2.0 * out.sdd * T * dT_dx) * invT2;
  out.dsdd_da = (dNa_da - 2.0 * out.sdd * T * dT_da) * invT2;

  out.sddd = Nj * invT3;
  out.dsddd_dx = (dNj_dx - 3.0 * out.sddd * T2 * dT_dx) * invT3;
  out.dsddd_da = (dNj_da - 3.0 * out.sddd * T2 * dT_da) * invT3;
  out.valid = std::isfinite(out.sd) && std::isfinite(out.sdd) && std::isfinite(out.sddd);
  return out;
}

// Compute maximum fraction-to-boundary step alpha in (0, 1] keeping v + alpha * dv >= (1 - tau) * v.
inline value_type maxStepPositive(value_type v, value_type dv, value_type tau) {
  if (dv >= 0.0) return 1.0;
  const value_type a = (-tau * v) / dv;
  return a < 1.0 ? a : 1.0;
}

// Certified bounds on X_0 = x^{3/2} and |X_1| = |3 sqrt(x) u| from the exact 2D (x, u) feasible
// polygon at a single sample point s.
struct Bounds2D {
  value_type xMaxFeas = infty;
  value_type M0 = infty;
  value_type M1 = infty;
};

// Exact 2D convex-envelope pruner for linear second-order constraints fa * u + fb * x <= rhs on
// x in [xLo, xHi]. Eliminates all provably redundant half-planes while preserving antipodal pairs
// when both sides remain active, and computes tight (xMaxFeas, M0, M1) bounds for third-order
// dominated-joint pruning.
struct Pruner2D {
  struct OrigPair {
    value_type fa, fb, rhsHi, rhsLo;
  };
  struct OrigOne {
    value_type fa, fb, rhs;
  };
  struct Line2D {
    value_type m, c;
    int idx;
    int8_t side;  // 0 = pair hi, 1 = pair lo, -1 = standalone
  };

  value_type xLo = 0.0;
  value_type xHi = infty;
  bool hasXLo = false;
  bool hasXHi = false;

  std::vector<OrigPair> pairs;
  std::vector<OrigOne> ones;
  std::vector<Line2D> upperLines;  // u <= m * x + c
  std::vector<Line2D> lowerLines;  // -u <= m * x + c
  std::vector<uint8_t> pairKeep;
  std::vector<uint8_t> oneKeep;
  std::vector<Line2D> envU, envV;
  std::vector<value_type> envUX, envVX;

  void reset(value_type initXLo, value_type initXHi) {
    xLo = initXLo;
    xHi = initXHi;
    hasXLo = false;
    hasXHi = false;
    pairs.clear();
    ones.clear();
    upperLines.clear();
    lowerLines.clear();
    clearBypass();
  }

  void tightenX(value_type lo, bool useLo, value_type hi, bool useHi) {
    if (useLo && lo > 0.0) {
      xLo = std::max(xLo, lo);
      hasXLo = true;
    }
    if (useHi && std::isfinite(hi)) {
      xHi = std::min(xHi, hi);
      hasXHi = true;
    }
  }

  bool pushLine(value_type fa, value_type fb, value_type rhs, int idx, int8_t side) {
    if (fa > 0.0) {
      const value_type m = -fb / fa;
      const value_type c = rhs / fa;
      if (std::isfinite(m) && std::isfinite(c)) {
        upperLines.push_back({m, c, idx, side});
        return true;
      }
      return false;
    }
    const value_type aPos = -fa;
    const value_type m = fb / fa;
    const value_type c = rhs / aPos;
    if (std::isfinite(m) && std::isfinite(c)) {
      lowerLines.push_back({m, c, idx, side});
      return true;
    }
    return false;
  }

  bool addOne(value_type fa, value_type fb, value_type rhs) {
    if (!std::isfinite(rhs)) return rhs > 0.0;
    if (fa == 0.0) {
      if (fb > 0.0) {
        xHi = std::min(xHi, rhs / fb);
        hasXHi = true;
      } else if (fb < 0.0) {
        xLo = std::max(xLo, rhs / fb);
        hasXLo = true;
      } else if (rhs < -detail::kRelativeZero * std::max<value_type>(1.0, std::abs(rhs))) {
        return false;
      }
      return true;
    }
    const int idx = static_cast<int>(ones.size());
    ones.push_back({fa, fb, rhs});
    if (!pushLine(fa, fb, rhs, idx, -1)) bypassOnes.push_back(idx);
    return true;
  }

  bool addPair(value_type fa, value_type fb, value_type rhsHi, bool hasHi, value_type rhsLo,
               bool hasLo) {
    if (hasHi && !std::isfinite(rhsHi)) {
      if (rhsHi < 0.0) return false;
      hasHi = false;
    }
    if (hasLo && !std::isfinite(rhsLo)) {
      if (rhsLo < 0.0) return false;
      hasLo = false;
    }
    if (!hasHi && !hasLo) return true;
    if (fa == 0.0) {
      if (hasHi && !addOne(0.0, fb, rhsHi)) return false;
      if (hasLo && !addOne(0.0, -fb, rhsLo)) return false;
      return true;
    }
    if (hasHi && hasLo) {
      const int idx = static_cast<int>(pairs.size());
      pairs.push_back({fa, fb, rhsHi, rhsLo});
      if (!pushLine(fa, fb, rhsHi, idx, 0)) bypassPairs.push_back({idx, 0});
      if (!pushLine(-fa, -fb, rhsLo, idx, 1)) bypassPairs.push_back({idx, 1});
      return true;
    }
    if (hasHi) return addOne(fa, fb, rhsHi);
    return addOne(-fa, -fb, rhsLo);
  }

  std::vector<int> bypassOnes;
  std::vector<std::pair<int, int8_t>> bypassPairs;

  static void buildLowerEnvelope(std::vector<Line2D>& lines, value_type lo, value_type hi,
                                 std::vector<Line2D>& env, std::vector<value_type>& envX) {
    env.clear();
    envX.clear();
    if (lines.empty()) return;
    if (hi <= lo) {
      std::size_t best = 0;
      value_type bestVal = lines[0].m * lo + lines[0].c;
      for (std::size_t i = 1; i < lines.size(); ++i) {
        const value_type v = lines[i].m * lo + lines[i].c;
        if (v < bestVal) {
          bestVal = v;
          best = i;
        }
      }
      env.push_back(lines[best]);
      envX.push_back(-infty);
      return;
    }
    std::sort(lines.begin(), lines.end(), [](const Line2D& a, const Line2D& b) {
      if (a.m != b.m) return a.m > b.m;
      return a.c < b.c;
    });
    const value_type xMid = 0.5 * (lo + hi);
    for (const Line2D& ln : lines) {
      bool handled = false;
      while (!env.empty()) {
        const Line2D& top = env.back();
        const value_type dm = top.m - ln.m;
        if (dm == 0.0) {
          handled = true;
          break;
        }
        const value_type xInt = (ln.c - top.c) / dm;
        if (!std::isfinite(xInt)) {
          if (ln.m * xMid + ln.c < top.m * xMid + top.c) {
            env.pop_back();
            envX.pop_back();
            continue;
          }
          handled = true;
          break;
        }
        if (env.size() >= 2 && xInt <= envX.back()) {
          env.pop_back();
          envX.pop_back();
          continue;
        }
        env.push_back(ln);
        envX.push_back(xInt);
        handled = true;
        break;
      }
      if (!handled) {
        env.push_back(ln);
        envX.push_back(-infty);
      }
    }
  }

  static value_type maxAbsLinSqrt(value_type m, value_type c, value_type a, value_type b) {
    auto eval = [&](value_type x) {
      return std::abs(m * x + c) * std::sqrt(std::max<value_type>(x, 0.0));
    };
    value_type best = std::max(eval(a), eval(b));
    if (m != 0.0) {
      const value_type xStar = -c / (3.0 * m);
      if (xStar > a && xStar < b) best = std::max(best, eval(xStar));
    }
    return best;
  }

  void clearBypass() {
    bypassOnes.clear();
    bypassPairs.clear();
  }

  template <class EmitPairFn, class EmitOneFn>
  bool pruneAndEmit(Eigen::Index cs, const std::array<value_type, 4>& b,
                    const std::array<value_type, 4>& db, value_type xRef, value_type pos,
                    bool emitX, bool fixedZeroX, EmitPairFn&& emitPair, EmitOneFn&& emitOne,
                    Bounds2D& bounds) {
    const value_type domLo = fixedZeroX ? 0.0 : std::max<value_type>(xLo, 0.0);
    const value_type domHi = fixedZeroX ? 0.0 : xHi;
    buildLowerEnvelope(upperLines, domLo, domHi, envU, envUX);
    buildLowerEnvelope(lowerLines, domLo, domHi, envV, envVX);

    value_type clipLo = domLo;
    value_type clipHi = domHi;
    const value_type padBase =
        1e-9 * std::max<value_type>(1.0, std::max<value_type>(domHi - domLo, 0.0));
    clipLo -= padBase;
    clipHi += padBase;

    bounds.xMaxFeas = std::max<value_type>(domHi, 0.0);
    bounds.M0 =
        std::isfinite(bounds.xMaxFeas) ? bounds.xMaxFeas * std::sqrt(bounds.xMaxFeas) : infty;
    bounds.M1 = infty;

    if (!fixedZeroX && std::isfinite(domHi) && domHi > domLo && !envU.empty() && !envV.empty()) {
      std::size_t iu = 0, iv = 0;
      while (iu + 1 < envU.size() && envUX[iu + 1] <= domLo) ++iu;
      while (iv + 1 < envV.size() && envVX[iv + 1] <= domLo) ++iv;
      value_type xCur = domLo;
      bool hasFeas = false;
      value_type xMinF = domHi, xMaxF = domLo, maxUSqrtX = 0.0;
      while (xCur < domHi) {
        const value_type xNU = (iu + 1 < envU.size()) ? envUX[iu + 1] : domHi;
        const value_type xNV = (iv + 1 < envV.size()) ? envVX[iv + 1] : domHi;
        const value_type xNext = std::min({domHi, xNU, xNV});
        if (xNext > xCur) {
          const Line2D& lu = envU[iu];
          const Line2D& lv = envV[iv];
          const value_type u0 = lu.m * xCur + lu.c, u1 = lu.m * xNext + lu.c;
          const value_type v0 = lv.m * xCur + lv.c, v1 = lv.m * xNext + lv.c;
          const value_type g0 = u0 + v0, g1 = u1 + v1;
          const value_type gScale =
              std::max({std::abs(u0), std::abs(u1), std::abs(v0), std::abs(v1), value_type(1.0)});
          const value_type gTol = 1e-9 * gScale;
          value_type fa = 1.0, fb = 0.0;
          if (g0 >= -gTol && g1 >= -gTol) {
            fa = xCur;
            fb = xNext;
          } else if (g0 >= -gTol || g1 >= -gTol) {
            const value_type denom = g0 - g1;
            const value_type xCross =
                (denom != 0.0)
                    ? std::clamp(xCur + (xNext - xCur) * (g0 + gTol) / denom, xCur, xNext)
                    : 0.5 * (xCur + xNext);
            if (g0 >= -gTol) {
              fa = xCur;
              fb = xCross;
            } else {
              fa = xCross;
              fb = xNext;
            }
          }
          if (fb >= fa) {
            hasFeas = true;
            xMinF = std::min(xMinF, fa);
            xMaxF = std::max(xMaxF, fb);
            maxUSqrtX = std::max(maxUSqrtX, maxAbsLinSqrt(lu.m, lu.c, fa, fb));
            maxUSqrtX = std::max(maxUSqrtX, maxAbsLinSqrt(lv.m, lv.c, fa, fb));
          }
        }
        if (xNext >= domHi) break;
        const bool advU = (iu + 1 < envU.size() && xNU <= xNext);
        const bool advV = (iv + 1 < envV.size() && xNV <= xNext);
        if (advU) ++iu;
        if (advV) ++iv;
        if (xNext > xCur)
          xCur = xNext;
        else if (!advU && !advV)
          break;
      }
      if (hasFeas) {
        const value_type padFeas = 1e-6 * std::max<value_type>(1.0, domHi - domLo);
        clipLo = std::max(domLo, xMinF - padFeas);
        clipHi = std::min(domHi, xMaxF + padFeas);
        bounds.xMaxFeas = std::max<value_type>(xMaxF, 0.0);
        bounds.M0 = bounds.xMaxFeas * std::sqrt(bounds.xMaxFeas);
        bounds.M1 = 3.0 * maxUSqrtX;
      }
    }

    pairKeep.assign(pairs.size(), 0);
    oneKeep.assign(ones.size(), 0);
    auto markEnv = [&](const std::vector<Line2D>& env, const std::vector<value_type>& envX) {
      const std::size_t k = env.size();
      for (std::size_t t = 0; t < k; ++t) {
        const value_type segLo = envX[t];
        const value_type segHi = (t + 1 < k) ? envX[t + 1] : infty;
        if (segHi >= clipLo && segLo <= clipHi) {
          const Line2D& ln = env[t];
          if (ln.side < 0)
            oneKeep[static_cast<std::size_t>(ln.idx)] = 1;
          else
            pairKeep[static_cast<std::size_t>(ln.idx)] |= static_cast<uint8_t>(1u << ln.side);
        }
      }
    };
    markEnv(envU, envUX);
    markEnv(envV, envVX);
    for (int idx : bypassOnes) oneKeep[static_cast<std::size_t>(idx)] = 1;
    for (const auto& [idx, side] : bypassPairs)
      pairKeep[static_cast<std::size_t>(idx)] |= static_cast<uint8_t>(1u << side);
    clearBypass();

    for (std::size_t i = 0; i < pairs.size(); ++i) {
      const uint8_t mask = pairKeep[i];
      if (!mask) continue;
      const OrigPair& pr = pairs[i];
      std::array<value_type, 4> a;
      const value_type cA = 0.5 * pr.fa * xRef;
      const value_type cB = pr.fb * xRef;
      for (int d = 0; d < 4; ++d)
        a[static_cast<std::size_t>(d)] =
            cA * db[static_cast<std::size_t>(d)] + cB * b[static_cast<std::size_t>(d)];
      if (!emitPair(cs, a, pr.rhsHi, (mask & 1u) != 0, pr.rhsLo, (mask & 2u) != 0, pos))
        return false;
    }
    for (std::size_t i = 0; i < ones.size(); ++i) {
      if (!oneKeep[i]) continue;
      const OrigOne& o = ones[i];
      std::array<value_type, 4> a;
      const value_type cA = 0.5 * o.fa * xRef;
      const value_type cB = o.fb * xRef;
      for (int d = 0; d < 4; ++d)
        a[static_cast<std::size_t>(d)] =
            cA * db[static_cast<std::size_t>(d)] + cB * b[static_cast<std::size_t>(d)];
      if (!emitOne(cs, a, o.rhs, pos)) return false;
    }
    if (emitX && (hasXHi || hasXLo)) {
      std::array<value_type, 4> a;
      for (int d = 0; d < 4; ++d)
        a[static_cast<std::size_t>(d)] = b[static_cast<std::size_t>(d)] * xRef;
      if (!emitPair(cs, a, xHi, hasXHi && std::isfinite(xHi), -xLo, hasXLo && xLo > 0.0, pos))
        return false;
    }
    return true;
  }
};

}  // namespace

struct TimeOptCore::RetryCache {
  struct Slice {
    std::size_t begin = 0;
    std::size_t end = 0;
  };

  struct MidSample {
    Eigen::Index k = 0;
    value_type s = 0.0;
    Eigen::Index cs = 0;
    std::array<value_type, 4> b{}, db{}, ddb{};
    bool isExtra = false;
  };

  struct CachedMidSample {
    MidSample ms;
    value_type frac = 0.0;
    bool recordSampled = false;
    bool isNew = false;
    Bounds2D bounds;
    Slice linP, lin1;
    bool hasNl = false;
    Slice nlP, nl1;
  };

  struct CachedLeftKnot {
    MidSample ms;
    Slice linP, lin1;
  };

  enum class BuiltInKind { kVel, kAcc, kTorque, kToolVel, kToolAcc, kGeneralParam };
  struct BuiltInEntry {
    BuiltInKind kind;
    std::size_t cid;
    const constraint::JointVelocity* vel = nullptr;
    const constraint::JointAcceleration* acc = nullptr;
    const detail::ToolCurve* tool = nullptr;
    bool toolBox = false;
    const ConstraintParams* param = nullptr;
    bool splitPaired = false;
    bool adjPaired = false;
  };

  bool valid = false;
  Eigen::Index gridSize = 0;
  std::vector<Vector> prevLimitScale;
  bool hasGeneralXBounds = false;

  // Cached spline, objective, and gridpoint basis.
  value_type s0 = 0.0, S = 1.0, invS = 1.0, invS2 = 1.0;
  value_type xRef = 1.0, modelTight = 1.0, absXTol = 0.0;
  bool thirdOrder = false, useQuintic = false, epQuintic0 = false, epQuinticN = false;
  bool zeroEndA0 = false, zeroEndAN = false;
  int subSamples = 2;
  Eigen::Index nFree = 0;
  detail::ClampedCubicBSpline spline;
  std::vector<ObjSample> obj;
  Vector rUpper;
  std::vector<Eigen::Index> gridCol;
  std::vector<std::array<value_type, 4>> gridB, gridDb, gridDdb;

  // Per-retry dirty masks (0 = clean, 1 = dirty): 2nd-order changes also mark 3rd-order dirty
  // because 3D jerk pruning depends on the 2D (x, u) envelope bounds.
  std::vector<uint8_t> nodeDirty2nd;
  std::vector<uint8_t> nodeDirty3rd;
  std::vector<uint8_t> intervalDirty2nd;
  std::vector<uint8_t> intervalDirty3rd;
  std::vector<uint8_t> extraAdded;

  // Flat row arenas (cleared on new grid; dirty buckets append to tail on retries).
  std::vector<LinearPairRow> linPairArena;
  std::vector<LinearRow> linOneArena;
  std::vector<StagedNlPair> nlPairArena;
  std::vector<StagedNlOne> nlOneArena;
  std::size_t lastLinPairs = 0, lastLinOnes = 0;
  std::size_t lastNlSamples = 0, lastNlPairs = 0, lastNlOnes = 0;

  // Bucket 1: Gridpoint 2nd-order rows, bounds, and local speed envelope.
  std::vector<Slice> gridLP, gridL1;
  std::vector<Bounds2D> gridBounds;
  Vector gridEnv2nd;
  Vector gridEnvJerk;

  // Bucket 2: Quarter-point velocity geometry & rows.
  bool hasQuarterVel = false;
  bool quarterHasJointVel = false;
  Vector sVel;
  Vectors dqsVel;
  std::vector<Eigen::Index> qCol;
  std::vector<std::array<value_type, 4>> qB;
  std::vector<Slice> quarterLP, quarterL1;

  // Bucket 3 & 4: Interior midSamples & left-knot samples with cached path derivatives.
  std::vector<CachedMidSample> midSamples;
  Vectors midDq, midDdq, midDddq;
  std::vector<CachedLeftKnot> leftKnots;
  Vectors leftDq, leftDdq;
  std::vector<BuiltInEntry> builtInMidEntries;
  std::vector<BuiltInEntry> builtInLeftEntries;

  // Bucket 5: Endpoint monotonicity linear rows.
  Slice epMonoL1;

  // Bucket 6: Gridpoint 3rd-order samples (g_k+ and optional g_{k+1}-).
  std::vector<uint8_t> needLeftSide;
  std::vector<uint8_t> gridRightHasNl, gridLeftHasNl;
  std::vector<Slice> gridRightNlP, gridRightNl1, gridLeftNlP, gridLeftNl1;

  // Bucket 7: Endpoint QuinticSpline samples & rows (start and end separately).
  std::vector<EndpointSample> epStartSamples, epEndSamples;
  std::vector<EndpointRow> epStartRows, epEndRows;
  std::vector<value_type> epStartSampledFracs, epEndSampledFracs;

  void clearArenasAndBuckets() {
    linPairArena.clear();
    linOneArena.clear();
    nlPairArena.clear();
    nlOneArena.clear();
    gridLP.clear();
    gridL1.clear();
    gridBounds.clear();
    quarterLP.clear();
    quarterL1.clear();
    midSamples.clear();
    midDq.clear();
    midDdq.clear();
    midDddq.clear();
    leftKnots.clear();
    leftDq.clear();
    leftDdq.clear();
    builtInMidEntries.clear();
    builtInLeftEntries.clear();
    epMonoL1 = {};
    needLeftSide.clear();
    gridRightHasNl.clear();
    gridLeftHasNl.clear();
    gridRightNlP.clear();
    gridRightNl1.clear();
    gridLeftNlP.clear();
    gridLeftNl1.clear();
    epStartSamples.clear();
    epEndSamples.clear();
    epStartRows.clear();
    epEndRows.clear();
    epStartSampledFracs.clear();
    epEndSampledFracs.clear();
  }

  template <class T>
  static Slice recordSlice(std::vector<T>& arena, const std::vector<T>& src, std::size_t srcBegin) {
    const std::size_t a0 = arena.size();
    if (srcBegin < src.size())
      arena.insert(arena.end(), src.begin() + static_cast<std::ptrdiff_t>(srcBegin), src.end());
    return {a0, arena.size()};
  }

  template <class T>
  static void emitSlice(const std::vector<T>& arena, Slice sl, std::vector<T>& dst) {
    if (sl.begin < sl.end)
      dst.insert(dst.end(), arena.begin() + static_cast<std::ptrdiff_t>(sl.begin),
                 arena.begin() + static_cast<std::ptrdiff_t>(sl.end));
  }
};

TimeOptCore::TimeOptCore(const GeometricPathPtr& path, LinearConstraintPtrs constraints)
    : AlgorithmCore(path, std::move(constraints)) {
  if (!m_inputError.empty()) return;
  try {
    const bool isPoly = dynamic_cast<const PiecewisePolyPath*>(m_path.get()) != nullptr;
    for (std::size_t c = 0; c < m_constraints.size(); ++c) {
      const LinearConstraint& lc = *m_constraints[c];
      if (isPoly &&
          (vegam::detail::isToolConstraint(lc) ||
           detail::isAnyExactType<constraint::JointTorque, constraint::JointTorqueRate>(lc)))
        m_hasCurveConstraints = true;
      if (lc.order() < 3) continue;
      if (lc.order() > 3)
        throw std::invalid_argument("TimeOpt only supports second- and third-order constraints.");
      if (const auto* jerk = detail::exactCast<constraint::JointJerk>(lc)) {
        constraint::checkDof(jerk->dof(), m_path->dof(), "JointJerk");
        m_jointJerkConstraints.push_back(c);
      } else {
        m_generalThirdOrderConstraints.push_back(c);
      }
    }
  } catch (const std::invalid_argument& e) {
    m_inputError = e.what();
  }
}

TimeOptCore::~TimeOptCore() = default;

void TimeOptCore::configureAlgorithm(const PlanOptions& options) {
  setTimeOptOptions(options.timeopt);
}

void TimeOptCore::setTimeOptOptions(const TimeOptOptions& options) {
  if (options.max_iterations < 1)
    throw std::invalid_argument("TimeOpt: max_iterations must be at least 1.");
  if (!std::isfinite(options.tolerance) || options.tolerance < 0)
    throw std::invalid_argument("TimeOpt: tolerance must be finite and nonnegative.");
  if (options.num_control_points != 0 && options.num_control_points < 4)
    throw std::invalid_argument("TimeOpt: num_control_points must be 0 (auto) or at least 4.");
  if (options.samples_per_span < 0)
    throw std::invalid_argument("TimeOpt: samples_per_span must be nonnegative.");
  if (options != m_options) {
    m_options = options;
    m_initialized = false;
    if (m_retryCache) m_retryCache->valid = false;
    invalidateResult();
  }
}

void TimeOptCore::initLimitScale(std::size_t cid, Vector& scale) const {
  const Eigen::Index N1 = m_data.gridpoints.size();
  value_type margin = 0.0;
  if (fastMode() && limitsEnforced() && N1 > 1) {
    if (isPureXBound(cid))
      margin = kFastVelMargin;
    else if (m_constraints[cid]->order() == 3)
      margin = kFastJerkMargin;
    else if (hasThirdOrderConstraints())
      margin = kFastAccMargin;
    else
      margin = kFast2ndAccMargin;
  }
  scale.setConstant(N1, 1.0 - margin);
}

Vector TimeOptCore::defaultGridpoints() const {
  const int perSegment = m_options.coarse_grid ? 5 : (fastMode() ? 10 : 14);
  const int minIntervals =
      m_limitSteps->anyContinuous()
          ? kContinuousLimitIntervals
          : (m_options.coarse_grid ? 20 : (hasThirdOrderConstraints() ? 40 : 50));
  return Toppra3Core::proposeGridpoints(*m_path, perSegment, minIntervals);
}

Vector TimeOptCore::refineGridpoints(const Vector& input) const {
  const bool filterSmooth = hasThirdOrderConstraints() && m_generalThirdOrderConstraints.empty();
  const int ep =
      hasThirdOrderConstraints() ? (fastMode() ? kFastEndpointRefinement : kEndpointRefinement) : 0;
  return refinePathGridpoints(*m_path, input, m_baseGrid, m_limitSteps.get(), filterSmooth, ep, ep);
}

bool TimeOptCore::zeroDerivativeEnd(Eigen::Index e) const {
  const Vector& g = m_data.gridpoints;
  return m_dq[static_cast<std::size_t>(e)].cwiseAbs().maxCoeff() <=
         1e-6 * (g[m_N] - g[0]) * m_ddq[static_cast<std::size_t>(e)].cwiseAbs().maxCoeff();
}

bool TimeOptCore::onToolCurve(std::size_t cid) const {
  return m_toolCurves && hasThirdOrderConstraints() && m_toolCurves->find(cid);
}

bool TimeOptCore::onTorqueRate(std::size_t cid) const {
  return m_torqueCurve && m_torqueCurve->ready() && m_torqueCurve->hasRate() &&
         m_torqueCurve->rateId() == cid;
}

void TimeOptCore::evaluateThirdOrderConstraints(
    const vegam::detail::PathDerivativeCache& pathData) {
  m_thirdOrderParams.clear();
  if (!hasThirdOrderConstraints()) return;
  const Eigen::Index N = m_N, dof = m_path->dof();
  const Vector& g = m_data.gridpoints;
  Vector sStart(N), sEnd(N);
  for (Eigen::Index k = 0; k < N; ++k) {
    sStart[k] = g[k] + vegam::detail::kOneSidedOffset * m_deltas[k];
    sEnd[k] = g[k + 1] - vegam::detail::kOneSidedOffset * m_deltas[k];
  }
  m_dddqStart = m_path->eval(sStart, 3);
  m_dddqEnd = m_path->eval(sEnd, 3);
  for (Eigen::Index k = 0; k < N; ++k) {
    const std::size_t uk = static_cast<std::size_t>(k);
    if (m_dddqStart[uk].size() != dof || !m_dddqStart[uk].allFinite() ||
        m_dddqEnd[uk].size() != dof || !m_dddqEnd[uk].allFinite())
      throw std::invalid_argument(
          "The third derivative of the path is not finite or has the wrong size.");
  }
  if (m_generalThirdOrderConstraints.empty()) return;
  const Vectors& q = pathData.eval(0);
  for (const Vector& qi : q)
    if (qi.size() != m_path->configSize() || !qi.allFinite())
      throw std::invalid_argument("The path configuration is not finite or has the wrong size.");
  const std::size_t n2 = static_cast<std::size_t>(2 * N);
  for (std::size_t c : m_generalThirdOrderConstraints) {
    if (onToolCurve(c) || onTorqueRate(c)) continue;
    const LinearConstraint& lc = *m_constraints[c];
    ThirdOrderParams p;
    p.cid = c;
    lc.computeThirdOrderIntervalParams(*m_path, m_limitSteps->tighterSides(c), q, m_dq, m_ddq,
                                       m_dddqStart, m_dddqEnd, p.Fa, p.Fb, p.Fc, p.Fe, p.Fd, p.G);
    const auto mixed = m_limitSteps->mixedGridSteps(c);
    if (!mixed.empty()) {
      if (const auto* box = dynamic_cast<const constraint::ComponentwiseConstraint*>(&lc)) {
        const Eigen::Index m = box->count();
        Vector lo(m), hi(m), gAfter(2 * m);
        for (const Eigen::Index i : mixed) {
          box->limitsInto(m_limitSteps->after(i), lo, hi);
          gAfter << hi, -lo;
          for (const std::size_t end :
               {static_cast<std::size_t>(2 * i - 1), static_cast<std::size_t>(2 * i)})
            if (end < p.G.size() && p.G[end].size() == gAfter.size())
              p.G[end] = p.G[end].cwiseMin(gAfter);
        }
      }
    }
    const std::string name = "Constraint " + std::to_string(c);
    if (p.Fa.size() != n2 || p.Fb.size() != n2 || p.Fc.size() != n2 || p.Fe.size() != n2 ||
        p.Fd.size() != n2 || p.G.size() != n2)
      throw std::invalid_argument(name + ": wrong number of third-order interval parameters.");
    for (std::size_t i = 0; i < n2; ++i) {
      const Eigen::Index nrows = p.G[i].size();
      if (p.Fa[i].size() != nrows || p.Fb[i].size() != nrows || p.Fc[i].size() != nrows ||
          p.Fe[i].size() != nrows || p.Fd[i].size() != nrows)
        throw std::invalid_argument(name + ": mismatched third-order row sizes.");
      if (!p.Fa[i].allFinite() || !p.Fb[i].allFinite() || !p.Fc[i].allFinite() ||
          !p.Fe[i].allFinite() || !p.Fd[i].allFinite() || p.G[i].hasNaN())
        throw std::invalid_argument(name + ": third-order coefficients are not finite.");
      if (i % 2 == 1 && p.G[i].size() != p.G[i - 1].size())
        throw std::invalid_argument(name +
                                    ": third-order row count differs between interval ends.");
      if ((p.Fd[i].array() != 0).any()) m_hasStaticPart[c] = 1;
    }
    m_thirdOrderParams.push_back(std::move(p));
  }
}

value_type TimeOptCore::stationaryRowRatio(std::size_t cid, Eigen::Index i) const {
  if (m_constraints[cid]->order() == 2) return AlgorithmCore::stationaryRowRatio(cid, i);
  for (const auto& p : m_thirdOrderParams) {
    if (p.cid != cid) continue;
    value_type worst = 0;
    for (Eigen::Index side = std::max<Eigen::Index>(0, 2 * i - 1);
         side <= std::min<Eigen::Index>(2 * i, 2 * m_N - 1); ++side) {
      const value_type r =
          staticRowRatio(p.Fd[static_cast<std::size_t>(side)], p.G[static_cast<std::size_t>(side)]);
      if (std::isnan(r)) return r;
      worst = std::max(worst, r);
    }
    return worst;
  }
  return -1;
}

void TimeOptCore::checkModelRows(const Parameterizer& trajectory, std::size_t cid,
                                 value_type& worst) {
  if (m_constraints[cid]->order() == 2) {
    AlgorithmCore::checkModelRows(trajectory, cid, worst);
    return;
  }
  const auto* spline = dynamic_cast<const parameterizer::QuinticSpline*>(&trajectory);
  if (!spline) return;
  const Vector& times = spline->times();
  for (const ThirdOrderParams& p : m_thirdOrderParams) {
    if (p.cid != cid) continue;
    for (Eigen::Index k = 0; k < m_N; ++k) {
      for (int end = 0; end < 2; ++end) {
        const value_type t = end == 0 ? times[k] : times[k + 1];
        const value_type eps = 1e-9 * (times[k + 1] - times[k]);
        const value_type tq = end == 0 ? t + eps : t - eps;
        value_type s = 0, sd = 0, sdd = 0, sddd = 0;
        spline->evalPathPositionSingle(tq, s, sd, sdd, sddd);
        const std::size_t side = static_cast<std::size_t>(2 * k + end);
        const Eigen::Index nr = p.G[side].size();
        value_type rMax = 0;
        for (Eigen::Index j = 0; j < nr; ++j) {
          const value_type lhs = p.Fa[side][j] * sddd + p.Fb[side][j] * sd * sdd +
                                 p.Fc[side][j] * sd * sd * sd + p.Fe[side][j] * sd + p.Fd[side][j];
          const value_type rhs = p.G[side][j];
          value_type r = 0;
          if (!std::isfinite(lhs))
            r = infty;
          else if (rhs < 0)
            r = lhs < 0 ? rhs / lhs : infty;
          else if (lhs > 0)
            r = rhs > 0 ? lhs / rhs : infty;
          rMax = std::max(rMax, r);
        }
        noteLimitRatio(cid, m_data.gridpoints[k + end], rMax, worst);
      }
    }
  }
}

bool TimeOptCore::handleViolation(std::size_t c, Eigen::Index k, value_type theta, value_type r) {
  if (theta <= 0.0 || theta >= 1.0) return false;
  if (static_cast<Eigen::Index>(m_sampledFractions.size()) != m_N) return false;

  // Endpoint intervals [g_0, g_1] and [g_{N-1}, g_N] with QuinticSpline use time fraction directly;
  // interior intervals sample in path position s, so convert time fraction theta to exact sFrac.
  value_type frac = theta;
  const bool isEndpointQuintic =
      !constantAccelerationOutput() && m_N >= 2 && (k == 0 || k == m_N - 1);
  if (!isEndpointQuintic && !constantAccelerationOutput() &&
      m_data.path_velocities_squared.size() == m_N + 1 &&
      m_data.path_accelerations.size() == m_N + 1) {
    const value_type D = m_deltas[k];
    const value_type v0 = std::sqrt(std::max<value_type>(m_data.path_velocities_squared[k], 0.0));
    const value_type v1 =
        std::sqrt(std::max<value_type>(m_data.path_velocities_squared[k + 1], 0.0));
    const value_type a0 = m_data.path_accelerations[k];
    const value_type a1 = m_data.path_accelerations[k + 1];
    const value_type T = vegam::detail::intervalDuration(D, v0, v1, a0, a1);
    if (std::isfinite(T) && T > 0.0 && D > 0.0) {
      const value_type T2 = T * T;
      const value_type p1 = v0 * T;
      const value_type p2 = 0.5 * a0 * T2;
      const value_type p3 = 10.0 * D - (4.0 * v1 + 6.0 * v0) * T - 0.5 * (3.0 * a0 - a1) * T2;
      const value_type p4 =
          -15.0 * D + (7.0 * v1 + 8.0 * v0) * T + 0.5 * (3.0 * a0 - 2.0 * a1) * T2;
      const value_type p5 = 6.0 * D - 3.0 * (v1 + v0) * T + 0.5 * (a1 - a0) * T2;
      const value_type ds =
          (((((p5 * theta + p4) * theta + p3) * theta + p2) * theta + p1) * theta);
      if (std::isfinite(ds)) frac = std::clamp(ds / D, value_type(0.0), value_type(1.0));
    }
  }

  if (frac <= kSampleSpacing || frac >= 1.0 - kSampleSpacing) return false;
  const std::size_t uk = static_cast<std::size_t>(k);
  for (value_type ex : m_sampledFractions[uk])
    if (std::abs(ex - frac) < kSampleSpacing) return false;
  if (static_cast<Eigen::Index>(m_pendingFractions.size()) != m_N)
    m_pendingFractions.assign(static_cast<std::size_t>(m_N), {{{0.0, 0.0}, {0.0, 0.0}}});
  auto& slot = m_pendingFractions[uk][frac >= 0.5 ? 1 : 0];
  if (r > slot.second) slot = {frac, r};
  // Suppress global limit-scale tightening when adding a new sample for a large unsampled
  // interior violation on early passes (prevents permanent over-tightening across neighbors).
  return m_solveIndex < 2 && !isPureXBound(c) && r > 1.03;
}

ParameterizerPtr TimeOptCore::makeParameterizer() const {
  if (m_data.stationary) return makeStationaryParameterizer();
  const Vector vs = m_data.pathVelocities();
  if (m_outputType == OutputType::ConstAccel)
    return std::make_shared<parameterizer::ConstAccel>(m_path, m_data.gridpoints, vs);
  if (m_data.path_accelerations.size() == m_data.gridpoints.size())
    return std::make_shared<parameterizer::QuinticSpline>(m_path, m_data.gridpoints, vs,
                                                          m_data.path_accelerations);
  return std::make_shared<parameterizer::QuinticSpline>(m_path, m_data.gridpoints, vs,
                                                        m_options.zero_end_acceleration);
}

value_type TimeOptCore::currentDuration() const {
  if (m_data.stationary) return m_stationaryDuration;
  const Vector& g = m_data.gridpoints;
  const Vector& x = m_data.path_velocities_squared;
  if (m_outputType == OutputType::ConstAccel) {
    value_type total = 0;
    value_type v0 = std::sqrt(std::max(x[0], value_type(0)));
    for (Eigen::Index i = 0; i + 1 < g.size(); ++i) {
      const value_type v1 = std::sqrt(std::max(x[i + 1], value_type(0)));
      total += 2 * (g[i + 1] - g[i]) / (v0 + v1);
      v0 = v1;
    }
    return total;
  }
  if (m_data.path_accelerations.size() == g.size()) {
    const Vector& a = m_data.path_accelerations;
    value_type total = 0;
    for (Eigen::Index k = 0; k < m_N; ++k) {
      const value_type v0 = std::sqrt(std::max(x[k], value_type(0)));
      const value_type v1 = std::sqrt(std::max(x[k + 1], value_type(0)));
      total += vegam::detail::intervalDuration(g[k + 1] - g[k], v0, v1, a[k], a[k + 1]);
    }
    return total;
  }
  return makeParameterizer()->duration();
}

void TimeOptCore::mapToFreeControls(Eigen::Index span, Eigen::Index nFree,
                                    const std::array<value_type, 4>& full, Eigen::Index& colStart,
                                    std::array<value_type, 4>& mapped) {
  colStart = std::clamp<Eigen::Index>(span - 1, 0, nFree - 4);
  mapped = {0.0, 0.0, 0.0, 0.0};
  for (int j = 0; j < 4; ++j) {
    const Eigen::Index ctrl = span + j;
    if (ctrl <= 0 || ctrl >= nFree + 1) continue;  // fixed rest endpoints r_0 = r_{L-1} = 0
    const Eigen::Index freeIdx = ctrl - 1;
    mapped[static_cast<std::size_t>(freeIdx - colStart)] = full[static_cast<std::size_t>(j)];
  }
}

struct TimeOptCore::BuildContext {
  using MidSample = RetryCache::MidSample;

  Problem& prob;
  bool& staticInfeasible;
  value_type& failPos;
  RetryCache* cache = nullptr;
  bool reuseCache = false;
  std::vector<std::pair<Eigen::Index, value_type>> newExtraFractions;

  BuildContext(Problem& p, bool& si, value_type& fp, RetryCache* c = nullptr, bool reuse = false)
      : prob(p), staticInfeasible(si), failPos(fp), cache(c), reuseCache(reuse) {}

  value_type s0 = 0.0;
  value_type S = 1.0;
  value_type invS = 1.0;
  value_type invS2 = 1.0;
  Eigen::Index nFree = 0;
  bool thirdOrder = false;
  bool useQuintic = false;
  bool epQuintic0 = false;
  bool epQuinticN = false;
  value_type modelTight = 1.0;
  value_type absXTol = 0.0;
  int subSamples = 2;

  std::vector<Eigen::Index> gridCol;
  std::vector<std::array<value_type, 4>> gridB;
  std::vector<std::array<value_type, 4>> gridDb;
  std::vector<std::array<value_type, 4>> gridDdb;

  std::vector<LinearPairRow> linPairs;
  std::vector<LinearRow> linOnes;
  Pruner2D pruner;
  std::vector<Bounds2D> gridBounds;
  Vector gridEnv;
  struct EnvLine {
    value_type m, c;
  };
  std::vector<std::size_t> envUBegin, envVBegin;
  std::vector<EnvLine> envULines, envVLines;

  std::vector<MidSample> midSamples;
  std::vector<MidSample> leftKnotSamples;
  std::vector<Bounds2D> midBounds;

  value_type xRef32 = 1.0;
  value_type xRef12 = 1.0;
  std::vector<StagedNlSample> stagedSamples;
  std::vector<StagedNlPair> stagedPairs;
  std::vector<StagedNlOne> stagedOnes;
  Vector jLo, jHi, jtLo, jtHi;
  std::vector<Eigen::Index> jerkOrder;
  std::vector<Eigen::Index> jerkCerts;
  std::vector<value_type> jerkScore;

  void evalBasis(value_type sPhys, Eigen::Index& colStart, std::array<value_type, 4>& b,
                 std::array<value_type, 4>& dbPhys, std::array<value_type, 4>& ddbPhys) const {
    const value_type u = std::clamp((sPhys - s0) * invS, value_type(0.0), value_type(1.0));
    const detail::CubicBSplineSample smp = prob.spline.eval(u);
    mapToFreeControls(smp.span, nFree, smp.b, colStart, b);
    Eigen::Index cs1 = 0, cs2 = 0;
    mapToFreeControls(smp.span, nFree, smp.db, cs1, dbPhys);
    mapToFreeControls(smp.span, nFree, smp.ddb, cs2, ddbPhys);
    for (int d = 0; d < 4; ++d) {
      dbPhys[static_cast<std::size_t>(d)] *= invS;
      ddbPhys[static_cast<std::size_t>(d)] *= invS2;
    }
  }

  bool pushLinearRow(Eigen::Index colStart, const std::array<value_type, 4>& a, value_type rhs,
                     value_type pos) {
    if (!std::isfinite(rhs)) {
      if (rhs < 0.0) {
        staticInfeasible = true;
        failPos = pos;
        return false;
      }
      return true;  // +infty bound is inactive
    }
    const value_type aNorm =
        std::max({std::abs(a[0]), std::abs(a[1]), std::abs(a[2]), std::abs(a[3])});
    if (!(aNorm > 0.0)) {
      if (rhs < -detail::kRelativeZero * std::max<value_type>(1.0, std::abs(rhs))) {
        staticInfeasible = true;
        failPos = pos;
        return false;
      }
      return true;
    }
    const value_type scale = std::max({aNorm, std::abs(rhs), value_type(1e-300)});
    const value_type invScale = 1.0 / scale;
    linOnes.push_back({colStart,
                       {a[0] * invScale, a[1] * invScale, a[2] * invScale, a[3] * invScale},
                       rhs * invScale});
    return true;
  }

  bool pushLinearPair(Eigen::Index colStart, const std::array<value_type, 4>& a, value_type rhsHi,
                      bool hasHi, value_type rhsLo, bool hasLo, value_type pos) {
    if (hasHi && !std::isfinite(rhsHi)) {
      if (rhsHi < 0.0) {
        staticInfeasible = true;
        failPos = pos;
        return false;
      }
      hasHi = false;
    }
    if (hasLo && !std::isfinite(rhsLo)) {
      if (rhsLo < 0.0) {
        staticInfeasible = true;
        failPos = pos;
        return false;
      }
      hasLo = false;
    }
    if (!hasHi && !hasLo) return true;
    const value_type aNorm =
        std::max({std::abs(a[0]), std::abs(a[1]), std::abs(a[2]), std::abs(a[3])});
    if (!(aNorm > 0.0)) {
      if ((hasHi && rhsHi < -detail::kRelativeZero * std::max<value_type>(1.0, std::abs(rhsHi))) ||
          (hasLo && rhsLo < -detail::kRelativeZero * std::max<value_type>(1.0, std::abs(rhsLo)))) {
        staticInfeasible = true;
        failPos = pos;
        return false;
      }
      return true;
    }
    if (hasHi && hasLo) {
      const value_type rMin = std::min(std::abs(rhsHi), std::abs(rhsLo));
      const value_type rMax = std::max(std::abs(rhsHi), std::abs(rhsLo));
      if (rMax <= 1e4 * std::max({aNorm, rMin, value_type(1e-300)})) {
        const value_type scale = std::max({aNorm, rMax, value_type(1e-300)});
        const value_type invScale = 1.0 / scale;
        linPairs.push_back({colStart,
                            {a[0] * invScale, a[1] * invScale, a[2] * invScale, a[3] * invScale},
                            rhsHi * invScale,
                            rhsLo * invScale});
        return true;
      }
    }
    if (hasHi && !pushLinearRow(colStart, a, rhsHi, pos)) return false;
    if (hasLo) {
      const std::array<value_type, 4> aNeg = {-a[0], -a[1], -a[2], -a[3]};
      if (!pushLinearRow(colStart, aNeg, rhsLo, pos)) return false;
    }
    return true;
  }

  bool pushNlPair(const std::array<value_type, 4>& pRaw, value_type eRaw, value_type rhsHiRaw,
                  bool hasHi, value_type rhsLoRaw, bool hasLo, value_type pos) {
    if (hasHi && !std::isfinite(rhsHiRaw)) {
      if (rhsHiRaw < 0.0) {
        staticInfeasible = true;
        failPos = pos;
        return false;
      }
      hasHi = false;
    }
    if (hasLo && !std::isfinite(rhsLoRaw)) {
      if (rhsLoRaw < 0.0) {
        staticInfeasible = true;
        failPos = pos;
        return false;
      }
      hasLo = false;
    }
    if (!hasHi && !hasLo) return true;
    const value_type pNorm =
        std::max({std::abs(pRaw[0]), std::abs(pRaw[1]), std::abs(pRaw[2]), std::abs(pRaw[3])});
    if (!(pNorm > 0.0) && eRaw == 0.0) {
      if ((hasHi && rhsHiRaw < -detail::kRelativeZero) ||
          (hasLo && rhsLoRaw < -detail::kRelativeZero)) {
        staticInfeasible = true;
        failPos = pos;
        return false;
      }
      return true;
    }
    if (hasHi && hasLo) {
      const value_type rMin = std::min(std::abs(rhsHiRaw), std::abs(rhsLoRaw));
      const value_type rMax = std::max(std::abs(rhsHiRaw), std::abs(rhsLoRaw));
      if (rMax <= 1e4 * std::max({pNorm, std::abs(eRaw), rMin, value_type(1e-300)})) {
        const value_type scale = std::max({pNorm, std::abs(eRaw), rMax, value_type(1e-300)});
        const value_type invScale = 1.0 / scale;
        StagedNlPair pair;
        for (int d = 0; d < 4; ++d)
          pair.p[static_cast<std::size_t>(d)] = pRaw[static_cast<std::size_t>(d)] * invScale;
        pair.e = eRaw * invScale;
        pair.rhsHi = rhsHiRaw * invScale;
        pair.rhsLo = rhsLoRaw * invScale;
        stagedPairs.push_back(pair);
        return true;
      }
    }
    auto pushOne = [&](value_type sign, value_type rhsRaw) {
      const value_type scale =
          std::max({pNorm, std::abs(eRaw), std::abs(rhsRaw), value_type(1e-300)});
      const value_type invScale = 1.0 / scale;
      StagedNlOne one;
      for (int d = 0; d < 4; ++d)
        one.p[static_cast<std::size_t>(d)] = pRaw[static_cast<std::size_t>(d)] * invScale;
      one.e = eRaw * invScale;
      one.rhs = rhsRaw * invScale;
      one.sign = sign;
      stagedOnes.push_back(one);
    };
    if (hasHi) pushOne(1.0, rhsHiRaw);
    if (hasLo) pushOne(-1.0, rhsLoRaw);
    return true;
  }
};

ReturnCode TimeOptCore::initSplineAndObjective(BuildContext& ctx) {
  Problem& prob = ctx.prob;
  const Vector& g = m_data.gridpoints;
  const Eigen::Index N = m_N;
  const Eigen::Index N1 = N + 1;

  // Merge any pending extra sample fractions from previous enforcement pass.
  ctx.newExtraFractions.clear();
  if (m_solveIndex == 0 || m_cachedGridSize != N1) {
    m_extraFractions.assign(static_cast<std::size_t>(N), {});
    m_pendingFractions.clear();
    m_cachedGridSize = N1;
    m_prevR.resize(0);
    m_prevNFree = 0;
  } else if (static_cast<Eigen::Index>(m_pendingFractions.size()) == N) {
    for (Eigen::Index k = 0; k < N; ++k) {
      const std::size_t uk = static_cast<std::size_t>(k);
      for (const auto& [frac, ratio] : m_pendingFractions[uk]) {
        if (ratio > 0.0 && frac > kSampleSpacing && frac < 1.0 - kSampleSpacing) {
          m_extraFractions[uk].push_back(frac);
          ctx.newExtraFractions.emplace_back(k, frac);
          if (ctx.cache && ctx.reuseCache) ctx.cache->extraAdded[uk] = 1;
        }
      }
    }
    m_pendingFractions.clear();
  }
  m_sampledFractions.assign(static_cast<std::size_t>(N), {});

  if (ctx.reuseCache && ctx.cache) {
    const RetryCache& cache = *ctx.cache;
    ctx.s0 = cache.s0;
    ctx.S = cache.S;
    ctx.invS = cache.invS;
    ctx.invS2 = cache.invS2;
    prob.xRef = cache.xRef;
    prob.sSpan = cache.S;
    ctx.thirdOrder = cache.thirdOrder;
    ctx.useQuintic = cache.useQuintic;
    ctx.epQuintic0 = cache.epQuintic0;
    ctx.epQuinticN = cache.epQuinticN;
    ctx.modelTight = cache.modelTight;
    ctx.absXTol = cache.absXTol;
    prob.zeroEndA0 = cache.zeroEndA0;
    prob.zeroEndAN = cache.zeroEndAN;
    ctx.nFree = cache.nFree;
    prob.nFree = cache.nFree;
    prob.spline = cache.spline;
    prob.obj = cache.obj;
    prob.rUpper = cache.rUpper;
    ctx.gridCol = cache.gridCol;
    ctx.gridB = cache.gridB;
    ctx.gridDb = cache.gridDb;
    ctx.gridDdb = cache.gridDdb;
    if (cache.nodeDirty2nd[0] || cache.nodeDirty2nd[static_cast<std::size_t>(N)]) {
      for (const ConstraintParams& p : m_params) {
        if (!p.hasXbounds) continue;
        const value_type kN = limitScale(p.cid, N);
        const value_type loN = kN * kN * p.xbound[static_cast<std::size_t>(N)][0];
        const value_type hiN = kN * kN * p.xbound[static_cast<std::size_t>(N)][1];
        if (loN > ctx.absXTol || hiN < -ctx.absXTol) {
          ctx.staticInfeasible = true;
          ctx.failPos = g[N];
          m_messages << "Zero end velocity violates the velocity bounds at the end of the path.\n";
          return ReturnCode::ERR_FAIL_CONTROLLABLE;
        }
        const value_type k0 = limitScale(p.cid, 0);
        const value_type lo0 = k0 * k0 * p.xbound[0][0];
        const value_type hi0 = k0 * k0 * p.xbound[0][1];
        if (lo0 > ctx.absXTol || hi0 < -ctx.absXTol) {
          ctx.staticInfeasible = true;
          ctx.failPos = g[0];
          m_messages
              << "Zero start velocity violates the velocity bounds at the start of the path.\n";
          return ReturnCode::ERR_FAIL_FORWARD_PASS;
        }
      }
    }
    ctx.linPairs.reserve(cache.lastLinPairs + 16);
    ctx.linOnes.reserve(cache.lastLinOnes + 16);
    return ReturnCode::OK;
  }

  ctx.s0 = g[0];
  ctx.S = g[N] - ctx.s0;
  if (!(ctx.S > 0.0)) return ReturnCode::ERR_INVALID_INPUT;
  ctx.invS = 1.0 / ctx.S;
  ctx.invS2 = ctx.invS * ctx.invS;

  prob.xRef = (std::isfinite(m_xScale) && m_xScale > 0.0) ? m_xScale : 1.0;
  prob.sSpan = ctx.S;
  ctx.thirdOrder = hasThirdOrderConstraints();
  ctx.useQuintic = !constantAccelerationOutput();
  ctx.epQuintic0 = ctx.useQuintic && N >= 2;
  ctx.epQuinticN = ctx.useQuintic && N >= 2;
  ctx.modelTight = limitsEnforced() ? (1.0 - kModelMargin) : 1.0;
  ctx.absXTol = detail::kAbsTol * prob.xRef;
  prob.zeroEndA0 =
      ctx.thirdOrder && ctx.useQuintic && m_options.zero_end_acceleration && !zeroDerivativeEnd(0);
  prob.zeroEndAN =
      ctx.thirdOrder && ctx.useQuintic && m_options.zero_end_acceleration && !zeroDerivativeEnd(N);

  // Build normalized timing knot vector in [0, 1]. Ensure at least 3 spans (nFree >= 4).
  // When num_control_points is specified, resample the geometry-adapted grid `g` uniformly in
  // gridpoint index so endpoint grading and corner knot clustering are preserved.
  Vector normBreaks;
  if (m_options.num_control_points > 0) {
    const Eigen::Index M = std::max<Eigen::Index>(3, m_options.num_control_points - 3);
    if (N >= 3) {
      normBreaks.resize(M + 1);
      normBreaks[0] = 0.0;
      for (Eigen::Index m = 1; m < M; ++m) {
        const value_type idx =
            static_cast<value_type>(m) * static_cast<value_type>(N) / static_cast<value_type>(M);
        const Eigen::Index lo = std::clamp<Eigen::Index>(static_cast<Eigen::Index>(idx), 0, N - 1);
        const value_type t = idx - static_cast<value_type>(lo);
        value_type u = ((1.0 - t) * (g[lo] - ctx.s0) + t * (g[lo + 1] - ctx.s0)) * ctx.invS;
        if (!(u > normBreaks[m - 1])) u = std::nextafter(normBreaks[m - 1], value_type(1.0));
        normBreaks[m] = std::min(u, value_type(1.0));
      }
      normBreaks[M] = 1.0;
    } else {
      normBreaks = Vector::LinSpaced(M + 1, 0.0, 1.0);
    }
  } else if (N >= 3) {
    normBreaks.resize(N1);
    for (Eigen::Index i = 0; i < N1; ++i) normBreaks[i] = (g[i] - ctx.s0) * ctx.invS;
    normBreaks[0] = 0.0;
    normBreaks[N] = 1.0;
  } else {
    normBreaks = Vector::LinSpaced(4, 0.0, 1.0);
  }
  prob.spline.init(normBreaks);
  ctx.nFree = prob.spline.numControls() - 2;  // r_1 .. r_{L-2}
  prob.nFree = ctx.nFree;
  prob.rUpper.setConstant(ctx.nFree, m_xCap / prob.xRef);

  // Pre-check rest-to-rest feasibility at endpoints (x_0 = 0, x_N = 0).
  for (const ConstraintParams& p : m_params) {
    if (!p.hasXbounds) continue;
    const value_type kN = limitScale(p.cid, N);
    const value_type loN = kN * kN * p.xbound[static_cast<std::size_t>(N)][0];
    const value_type hiN = kN * kN * p.xbound[static_cast<std::size_t>(N)][1];
    if (loN > ctx.absXTol || hiN < -ctx.absXTol) {
      ctx.staticInfeasible = true;
      ctx.failPos = g[N];
      m_messages << "Zero end velocity violates the velocity bounds at the end of the path.\n";
      return ReturnCode::ERR_FAIL_CONTROLLABLE;
    }
    const value_type k0 = limitScale(p.cid, 0);
    const value_type lo0 = k0 * k0 * p.xbound[0][0];
    const value_type hi0 = k0 * k0 * p.xbound[0][1];
    if (lo0 > ctx.absXTol || hi0 < -ctx.absXTol) {
      ctx.staticInfeasible = true;
      ctx.failPos = g[0];
      m_messages << "Zero start velocity violates the velocity bounds at the start of the path.\n";
      return ReturnCode::ERR_FAIL_FORWARD_PASS;
    }
  }

  // Objective quadrature samples: f(r) = sum w_q / sqrt(x(s_q)).
  static constexpr value_type kGL2[2] = {0.21132486540518713, 0.7886751345948129};
  prob.obj.clear();
  prob.obj.reserve(static_cast<std::size_t>(2 * N));
  for (Eigen::Index k = 0; k < N; ++k) {
    const value_type h = m_deltas[k];
    if (k == 0) {
      if (prob.zeroEndA0) {
        Eigen::Index cs = 0;
        std::array<value_type, 4> b, db, ddb;
        ctx.evalBasis(g[1], cs, b, db, ddb);
        prob.obj.push_back({cs, b, 3.0 * h * ctx.invS});
      } else {
        for (int q = 0; q < 2; ++q) {
          const value_type eta = kGL2[q];
          Eigen::Index cs = 0;
          std::array<value_type, 4> b, db, ddb;
          ctx.evalBasis(g[0] + h * eta * eta, cs, b, db, ddb);
          prob.obj.push_back({cs, b, h * eta * ctx.invS});
        }
      }
    } else if (k == N - 1) {
      if (prob.zeroEndAN) {
        Eigen::Index cs = 0;
        std::array<value_type, 4> b, db, ddb;
        ctx.evalBasis(g[N - 1], cs, b, db, ddb);
        prob.obj.push_back({cs, b, 3.0 * h * ctx.invS});
      } else {
        for (int q = 0; q < 2; ++q) {
          const value_type eta = kGL2[q];
          Eigen::Index cs = 0;
          std::array<value_type, 4> b, db, ddb;
          ctx.evalBasis(g[N] - h * eta * eta, cs, b, db, ddb);
          prob.obj.push_back({cs, b, h * eta * ctx.invS});
        }
      }
    } else {
      for (int q = 0; q < 2; ++q) {
        Eigen::Index cs = 0;
        std::array<value_type, 4> b, db, ddb;
        ctx.evalBasis(g[k] + h * kGL2[q], cs, b, db, ddb);
        prob.obj.push_back({cs, b, 0.5 * h * ctx.invS});
      }
    }
  }

  // Pre-evaluate B-spline basis at all gridpoints g[0..N] and reserve linear staging buffers.
  ctx.gridCol.resize(static_cast<std::size_t>(N1));
  ctx.gridB.resize(static_cast<std::size_t>(N1));
  ctx.gridDb.resize(static_cast<std::size_t>(N1));
  ctx.gridDdb.resize(static_cast<std::size_t>(N1));
  for (Eigen::Index i = 0; i < N1; ++i) {
    const std::size_t ui = static_cast<std::size_t>(i);
    ctx.evalBasis(g[i], ctx.gridCol[ui], ctx.gridB[ui], ctx.gridDb[ui], ctx.gridDdb[ui]);
  }
  ctx.linPairs.reserve(static_cast<std::size_t>(N1) * 4);
  ctx.linOnes.reserve(static_cast<std::size_t>(N1) * 4);

  if (ctx.cache) {
    RetryCache& cache = *ctx.cache;
    cache.s0 = ctx.s0;
    cache.S = ctx.S;
    cache.invS = ctx.invS;
    cache.invS2 = ctx.invS2;
    cache.xRef = prob.xRef;
    cache.modelTight = ctx.modelTight;
    cache.absXTol = ctx.absXTol;
    cache.thirdOrder = ctx.thirdOrder;
    cache.useQuintic = ctx.useQuintic;
    cache.epQuintic0 = ctx.epQuintic0;
    cache.epQuinticN = ctx.epQuinticN;
    cache.zeroEndA0 = prob.zeroEndA0;
    cache.zeroEndAN = prob.zeroEndAN;
    cache.nFree = ctx.nFree;
    cache.spline = prob.spline;
    cache.obj = prob.obj;
    cache.rUpper = prob.rUpper;
    cache.gridCol = ctx.gridCol;
    cache.gridB = ctx.gridB;
    cache.gridDb = ctx.gridDb;
    cache.gridDdb = ctx.gridDdb;
    cache.hasGeneralXBounds = false;
    for (const ConstraintParams& p : m_params) {
      if (!p.hasXbounds) continue;
      if (detail::exactCast<constraint::JointVelocity>(*m_constraints[p.cid])) continue;
      if (m_toolCurves && m_toolCurves->find(p.cid)) continue;
      cache.hasGeneralXBounds = true;
      break;
    }
  }
  return ReturnCode::OK;
}

ReturnCode TimeOptCore::addGridSecondOrderConstraints(BuildContext& ctx) {
  Problem& prob = ctx.prob;
  const Vector& g = m_data.gridpoints;
  const Eigen::Index N = m_N;
  const Eigen::Index N1 = N + 1;
  const value_type modelTight = ctx.modelTight;
  const value_type absXTol = ctx.absXTol;
  bool& staticInfeasible = ctx.staticInfeasible;
  value_type& failPos = ctx.failPos;
  RetryCache* cache = ctx.cache;
  const bool reuseCache = ctx.reuseCache && cache != nullptr;
  const bool buildSweepEnv = (m_solveIndex == 0);
  auto pushLinearPair = [&](Eigen::Index cs, const std::array<value_type, 4>& a, value_type rhsHi,
                            bool hasHi, value_type rhsLo, bool hasLo, value_type pos) {
    return ctx.pushLinearPair(cs, a, rhsHi, hasHi, rhsLo, hasLo, pos);
  };
  auto pushLinearRow = [&](Eigen::Index cs, const std::array<value_type, 4>& a, value_type rhs,
                           value_type pos) { return ctx.pushLinearRow(cs, a, rhs, pos); };

  // Gridpoint 2nd-order constraints (velocity, acceleration, torque, tool, custom) with exact 2D
  // (x, u) convex-envelope pruning, plus local static velocity/curvature envelope `gridEnv`
  // (scaled by prob.xRef) and certified (M0, M1) bounds for third-order dominated-joint pruning.
  ctx.gridEnv = Vector::Constant(N1, m_xCap / prob.xRef);
  ctx.gridBounds.assign(static_cast<std::size_t>(N1), Bounds2D{});
  if (cache && !reuseCache) {
    cache->gridLP.assign(static_cast<std::size_t>(N1), {});
    cache->gridL1.assign(static_cast<std::size_t>(N1), {});
    cache->gridBounds.assign(static_cast<std::size_t>(N1), Bounds2D{});
    cache->gridEnv2nd = Vector::Constant(N1, m_xCap / prob.xRef);
  }
  ctx.envUBegin.clear();
  ctx.envVBegin.clear();
  ctx.envULines.clear();
  ctx.envVLines.clear();
  if (buildSweepEnv) {
    ctx.envUBegin.reserve(static_cast<std::size_t>(N1 + 1));
    ctx.envVBegin.reserve(static_cast<std::size_t>(N1 + 1));
    ctx.envULines.reserve(static_cast<std::size_t>(N1) * 3);
    ctx.envVLines.reserve(static_cast<std::size_t>(N1) * 3);
    ctx.envUBegin.push_back(0);
    ctx.envVBegin.push_back(0);
  }
  Pruner2D& pruner = ctx.pruner;
  for (Eigen::Index i = 0; i < N1; ++i) {
    const std::size_t ui = static_cast<std::size_t>(i);
    if (reuseCache && !cache->nodeDirty2nd[ui]) {
      RetryCache::emitSlice(cache->linPairArena, cache->gridLP[ui], ctx.linPairs);
      RetryCache::emitSlice(cache->linOneArena, cache->gridL1[ui], ctx.linOnes);
      ctx.gridBounds[ui] = cache->gridBounds[ui];
      ctx.gridEnv[i] = cache->gridEnv2nd[i];
      continue;
    }
    const std::size_t lp0 = ctx.linPairs.size();
    const std::size_t l10 = ctx.linOnes.size();
    const Eigen::Index cs = ctx.gridCol[ui];
    const auto& b = ctx.gridB[ui];
    const auto& db = ctx.gridDb[ui];
    const bool isEnd = (i == 0 || i == N);
    const bool skipEndpointU = (i == 0 && ctx.epQuintic0) || (i == N && ctx.epQuinticN);

    pruner.reset(0.0, m_xCap);
    value_type xLo = 0.0, xHi = m_xCap;
    value_type uLo = -infty, uHi = infty;
    value_type xCurv = m_xCap;
    value_type endUMax = infty, endVMax = infty;
    for (const ConstraintParams& p : m_params) {
      const value_type kappa = limitScale(p.cid, i);
      if (p.hasXbounds) {
        xLo = std::max(xLo, kappa * kappa * p.xbound[ui][0]);
        xHi = std::min(xHi, kappa * kappa * p.xbound[ui][1]);
      }
      if (p.hasUbounds) {
        uLo = std::max(uLo, kappa * p.ubound[ui][0]);
        uHi = std::min(uHi, kappa * p.ubound[ui][1]);
      }
      if (p.hasLinear()) {
        // At rest endpoints when QuinticSpline endpoint rows handle [g_0, g_1] / [g_{N-1}, g_N],
        // skip linear 2nd-order rows using the B-spline slope 0.5 x'(g_0) because QuinticSpline
        // uses a_0 = 0 (zeroEndA) or a_0 = x_1 / (2 d_0); still check static feasibility (Fc <= G).
        const Eigen::Index nr = p.G.rows();
        const value_type* fa = p.Fa.col(i).data();
        const value_type* fb = p.Fb.col(i).data();
        const value_type* fc = p.hasStaticFc() ? p.Fc.col(i).data() : nullptr;
        const value_type* gv = p.G.col(i).data();
        if (skipEndpointU) {
          for (Eigen::Index r = 0; r < nr; ++r) {
            const value_type fcv = fc ? fc[r] : 0.0;
            const value_type rhs = scaledHeadroom(kappa * modelTight, gv[r], fcv);
            if (fb[r] > 0.0 && rhs > 0.0 && std::isfinite(rhs))
              xCurv = std::min(xCurv, rhs / fb[r]);
            if (std::isfinite(rhs)) {
              if (fa[r] > 0.0)
                endUMax = std::min(endUMax, rhs / fa[r]);
              else if (fa[r] < 0.0)
                endVMax = std::min(endVMax, rhs / (-fa[r]));
            }
            if (rhs < -detail::kRelativeZero *
                          std::max<value_type>({1.0, std::abs(gv[r]), std::abs(fcv)})) {
              staticInfeasible = true;
              failPos = g[i];
              m_messages << "Static constraint exceeds limit at path endpoint s = " << g[i]
                         << ".\n";
              return ReturnCode::ERR_FAIL_CONTROLLABLE;
            }
          }
          continue;
        }
        // Detect antipodal two-sided pairs (split-half for box/torque, adjacent for tool polygons).
        const Eigen::Index half = nr / 2;
        bool splitPaired = (nr >= 2 && (nr % 2 == 0));
        if (splitPaired) {
          for (Eigen::Index r = 0; r < half; ++r)
            if (fa[r] != -fa[r + half] || fb[r] != -fb[r + half]) {
              splitPaired = false;
              break;
            }
        }
        bool adjPaired = (!splitPaired && nr >= 2 && (nr % 2 == 0));
        if (adjPaired) {
          for (Eigen::Index r = 0; r < nr; r += 2)
            if (fa[r] != -fa[r + 1] || fb[r] != -fb[r + 1]) {
              adjPaired = false;
              break;
            }
        }
        if (splitPaired || adjPaired) {
          const Eigen::Index count = half;
          for (Eigen::Index k = 0; k < count; ++k) {
            const Eigen::Index r1 = splitPaired ? k : (2 * k);
            const Eigen::Index r2 = splitPaired ? (k + half) : (2 * k + 1);
            const value_type rhsHi = scaledHeadroom(kappa * modelTight, gv[r1], fc ? fc[r1] : 0.0);
            const value_type rhsLo = scaledHeadroom(kappa * modelTight, gv[r2], fc ? fc[r2] : 0.0);
            if (fb[r1] > 0.0 && rhsHi > 0.0 && std::isfinite(rhsHi))
              xCurv = std::min(xCurv, rhsHi / fb[r1]);
            if (fb[r2] > 0.0 && rhsLo > 0.0 && std::isfinite(rhsLo))
              xCurv = std::min(xCurv, rhsLo / fb[r2]);
            if (!pruner.addPair(fa[r1], fb[r1], rhsHi, true, rhsLo, true)) {
              staticInfeasible = true;
              failPos = g[i];
              m_messages << "Infeasible second-order constraint at s = " << g[i] << ".\n";
              return ReturnCode::ERR_FAIL_CONTROLLABLE;
            }
          }
        } else {
          for (Eigen::Index r = 0; r < nr; ++r) {
            const value_type fcv = fc ? fc[r] : 0.0;
            const value_type rhs = scaledHeadroom(kappa * modelTight, gv[r], fcv);
            if (fb[r] > 0.0 && rhs > 0.0 && std::isfinite(rhs))
              xCurv = std::min(xCurv, rhs / fb[r]);
            if (!pruner.addOne(fa[r], fb[r], rhs)) {
              staticInfeasible = true;
              failPos = g[i];
              m_messages << "Infeasible second-order constraint at s = " << g[i] << ".\n";
              return ReturnCode::ERR_FAIL_CONTROLLABLE;
            }
          }
        }
      }
    }
    if (xLo > xHi * (1.0 + detail::kRelTol) + absXTol) {
      staticInfeasible = true;
      failPos = g[i];
      m_messages << "Empty velocity bounds at gridpoint " << i << ".\n";
      return ReturnCode::ERR_FAIL_CONTROLLABLE;
    }
    pruner.tightenX(xLo, xLo > 0.0, xHi, std::isfinite(xHi));
    if (isEnd) {
      if (pruner.xLo > absXTol || pruner.xHi < -absXTol) {
        staticInfeasible = true;
        failPos = g[i];
        m_messages << "Infeasible second-order constraint at s = " << g[i] << ".\n";
        return ReturnCode::ERR_FAIL_CONTROLLABLE;
      }
    } else {
      if (pruner.xLo > pruner.xHi * (1.0 + detail::kRelTol) + absXTol) {
        staticInfeasible = true;
        failPos = g[i];
        m_messages << "Empty velocity bounds at gridpoint " << i << ".\n";
        return ReturnCode::ERR_FAIL_CONTROLLABLE;
      }
      if (pruner.xHi <= 0.0) {
        staticInfeasible = true;
        failPos = g[i];
        m_messages << "The constraints leave no positive path velocity at gridpoint " << i
                   << " (s = " << g[i]
                   << "). Check for a zero limit on a quantity that must change there.\n";
        return ReturnCode::ERR_FAIL_CONTROLLABLE;
      }
    }
    if (uLo > uHi + detail::kAbsTol * std::max<value_type>(1.0, std::abs(uHi))) {
      staticInfeasible = true;
      failPos = g[i];
      m_messages << "Empty path acceleration bounds at gridpoint " << i << ".\n";
      return ReturnCode::ERR_FAIL_CONTROLLABLE;
    }
    if (!skipEndpointU) {
      const bool hasUHi = uHi < kUBoundInactive;
      const bool hasULo = uLo > -kUBoundInactive;
      if (hasUHi || hasULo) {
        if (!pruner.addPair(1.0, 0.0, uHi * modelTight, hasUHi, -uLo * modelTight, hasULo)) {
          staticInfeasible = true;
          failPos = g[i];
          m_messages << "Infeasible path acceleration bounds at gridpoint " << i << ".\n";
          return ReturnCode::ERR_FAIL_CONTROLLABLE;
        }
      }
      if (!pruner.pruneAndEmit(cs, b, db, prob.xRef, g[i], /*emitX=*/!isEnd,
                               /*fixedZeroX=*/isEnd, pushLinearPair, pushLinearRow,
                               ctx.gridBounds[ui])) {
        m_messages << "Infeasible second-order constraint at s = " << g[i] << ".\n";
        return ReturnCode::ERR_FAIL_CONTROLLABLE;
      }
      if (buildSweepEnv) {
        const value_type domHi = isEnd ? 0.0 : pruner.xHi;
        for (std::size_t t = 0; t < pruner.envU.size(); ++t) {
          const value_type segLo = pruner.envUX[t];
          const value_type segHi = (t + 1 < pruner.envU.size()) ? pruner.envUX[t + 1] : infty;
          if (segHi >= 0.0 && segLo <= domHi)
            ctx.envULines.push_back({pruner.envU[t].m, pruner.envU[t].c});
        }
        for (std::size_t t = 0; t < pruner.envV.size(); ++t) {
          const value_type segLo = pruner.envVX[t];
          const value_type segHi = (t + 1 < pruner.envV.size()) ? pruner.envVX[t + 1] : infty;
          if (segHi >= 0.0 && segLo <= domHi)
            ctx.envVLines.push_back({pruner.envV[t].m, pruner.envV[t].c});
        }
      }
    } else if (buildSweepEnv) {
      if (uHi < kUBoundInactive) endUMax = std::min(endUMax, uHi * modelTight);
      if (uLo > -kUBoundInactive) endVMax = std::min(endVMax, -uLo * modelTight);
      if (std::isfinite(endUMax)) ctx.envULines.push_back({0.0, endUMax});
      if (std::isfinite(endVMax)) ctx.envVLines.push_back({0.0, endVMax});
    }
    if (buildSweepEnv) {
      ctx.envUBegin.push_back(ctx.envULines.size());
      ctx.envVBegin.push_back(ctx.envVLines.size());
    }
    if (!isEnd) {
      ctx.gridEnv[i] = std::min({pruner.xHi, xCurv, ctx.gridBounds[ui].xMaxFeas}) / prob.xRef;
    }
    if (cache) {
      cache->gridLP[ui] = RetryCache::recordSlice(cache->linPairArena, ctx.linPairs, lp0);
      cache->gridL1[ui] = RetryCache::recordSlice(cache->linOneArena, ctx.linOnes, l10);
      cache->gridBounds[ui] = ctx.gridBounds[ui];
      cache->gridEnv2nd[i] = ctx.gridEnv[i];
    }
  }
  return ReturnCode::OK;
}

void TimeOptCore::buildLocalSpeedEnvelope(BuildContext& ctx) const {
  Problem& prob = ctx.prob;
  const Vector& g = m_data.gridpoints;
  const Eigen::Index N = m_N;
  RetryCache* cache = ctx.cache;
  const bool reuseCache = ctx.reuseCache && cache != nullptr;

  // Cap gridEnv by static third-order JointJerk limits (|q'''| x^{3/2} <= j_lim) so sharp
  // blend corners do not crush the initial seed across the entire trajectory.
  if (ctx.thirdOrder && !m_jointJerkConstraints.empty() && N >= 2) {
    const Eigen::Index dof = m_path->dof();
    if (cache && !reuseCache) cache->gridEnvJerk = Vector::Constant(N + 1, m_xCap / prob.xRef);
    Vector jLo(dof), jHi(dof);
    for (Eigen::Index i = 1; i < N; ++i) {
      const std::size_t ui = static_cast<std::size_t>(i);
      if (reuseCache && !cache->nodeDirty3rd[ui]) {
        ctx.gridEnv[i] = std::min(ctx.gridEnv[i], cache->gridEnvJerk[i]);
        continue;
      }
      value_type xJerk = m_xCap;
      const Vector& dStart = m_dddqStart[ui];
      const Vector& dEnd = m_dddqEnd[ui - 1];
      for (std::size_t c : m_jointJerkConstraints) {
        const auto& jc = static_cast<const constraint::JointJerk&>(*m_constraints[c]);
        const value_type kappa = limitScale(c, i);
        jc.limitsInto(g[i], jLo, jHi);
        for (Eigen::Index j = 0; j < dof; ++j) {
          for (const value_type ddd : {dStart[j], dEnd[j]}) {
            if (ddd > 0.0 && std::isfinite(jHi[j]) && jHi[j] > 0.0) {
              const value_type r = (kappa * jHi[j]) / ddd;
              xJerk = std::min(xJerk, std::cbrt(r * r));
            } else if (ddd < 0.0 && std::isfinite(jLo[j]) && jLo[j] < 0.0) {
              const value_type r = (kappa * (-jLo[j])) / (-ddd);
              xJerk = std::min(xJerk, std::cbrt(r * r));
            }
          }
        }
      }
      const value_type xjScaled = xJerk / prob.xRef;
      if (cache) cache->gridEnvJerk[i] = xjScaled;
      ctx.gridEnv[i] = std::min(ctx.gridEnv[i], xjScaled);
    }
  }

  // Quick 2-pass forward-backward kinematic sweep using exact 2D velocity/acceleration envelopes
  // to build a warm first-solve starting profile `prob.rSweep` in O(N) time.
  prob.rSweep.resize(0);
  if (N >= 2 && m_solveIndex == 0 && ctx.envUBegin.size() == static_cast<std::size_t>(N + 2)) {
    auto evalEnv = [](const std::vector<BuildContext::EnvLine>& lines, std::size_t beg,
                      std::size_t end, value_type x) -> value_type {
      value_type best = infty;
      for (std::size_t idx = beg; idx < end; ++idx)
        best = std::min(best, lines[idx].m * x + lines[idx].c);
      return best;
    };
    Vector xSweep(N + 1);
    xSweep[0] = 0.0;
    for (Eigen::Index k = 0; k < N; ++k) {
      const std::size_t uk = static_cast<std::size_t>(k);
      const value_type xk = xSweep[k];
      const value_type twoD = 2.0 * m_deltas[k];
      value_type xNext = (k + 1 < N) ? (ctx.gridEnv[k + 1] * prob.xRef) : 0.0;
      const value_type uMaxK = evalEnv(ctx.envULines, ctx.envUBegin[uk], ctx.envUBegin[uk + 1], xk);
      if (std::isfinite(uMaxK)) xNext = std::min(xNext, xk + twoD * uMaxK);
      for (std::size_t idx = ctx.envUBegin[uk + 1]; idx < ctx.envUBegin[uk + 2]; ++idx) {
        const auto& ln = ctx.envULines[idx];
        const value_type denom = 1.0 - twoD * ln.m;
        if (denom > 1e-12) xNext = std::min(xNext, (xk + twoD * ln.c) / denom);
      }
      xSweep[k + 1] = std::max<value_type>(0.0, xNext);
    }
    xSweep[N] = 0.0;
    for (Eigen::Index k = N - 1; k >= 0; --k) {
      const std::size_t uk = static_cast<std::size_t>(k);
      const value_type xk1 = xSweep[k + 1];
      const value_type twoD = 2.0 * m_deltas[k];
      value_type xPrev = xSweep[k];
      const value_type vMaxK1 =
          evalEnv(ctx.envVLines, ctx.envVBegin[uk + 1], ctx.envVBegin[uk + 2], xk1);
      if (std::isfinite(vMaxK1)) xPrev = std::min(xPrev, xk1 + twoD * vMaxK1);
      for (std::size_t idx = ctx.envVBegin[uk]; idx < ctx.envVBegin[uk + 1]; ++idx) {
        const auto& ln = ctx.envVLines[idx];
        const value_type denom = 1.0 - twoD * ln.m;
        if (denom > 1e-12) xPrev = std::min(xPrev, (xk1 + twoD * ln.c) / denom);
      }
      xSweep[k] = std::max<value_type>(0.0, xPrev);
    }
    value_type minInt = infty, maxInt = 0.0;
    for (Eigen::Index i = 1; i < N; ++i) {
      minInt = std::min(minInt, xSweep[i]);
      maxInt = std::max(maxInt, xSweep[i]);
    }
    if (std::isfinite(maxInt) && maxInt > 0.0 && minInt > 1e-12 * maxInt) {
      const value_type invXRef = 1.0 / prob.xRef;
      Vector rSw(ctx.nFree);
      for (Eigen::Index j = 0; j < ctx.nFree; ++j) {
        const value_type u =
            std::clamp(prob.spline.greville(j + 1), value_type(0.0), value_type(1.0));
        const value_type sPhys = ctx.s0 + u * ctx.S;
        const auto it = std::upper_bound(g.data() + 1, g.data() + N, sPhys);
        const Eigen::Index k = std::clamp<Eigen::Index>(it - g.data() - 1, 0, N - 1);
        const value_type t =
            m_deltas[k] > 0.0 ? std::clamp((sPhys - g[k]) / m_deltas[k], 0.0, 1.0) : 0.0;
        const value_type val = ((1.0 - t) * xSweep[k] + t * xSweep[k + 1]) * invXRef;
        rSw[j] = std::clamp(val, 1e-12 * maxInt * invXRef, prob.rUpper[j] * 0.99);
      }
      // Keep endpoint QuinticSpline slope ratios strictly inside their feasible domain.
      if (ctx.epQuintic0) {
        const Eigen::Index cs = ctx.gridCol[1];
        const auto& b1 = ctx.gridB[1];
        const auto& db1 = ctx.gridDb[1];
        const value_type d0 = m_deltas[0];
        const value_type x1 = dot4(b1.data(), rSw.data() + cs);
        const value_type a1 = 0.5 * dot4(db1.data(), rSw.data() + cs);
        const value_type gam = (x1 > 0.0) ? (a1 * d0 / x1) : 0.0;
        const value_type gamLo = prob.zeroEndA0 ? value_type(0.15) : -infty;
        const value_type gamHi = prob.zeroEndA0 ? value_type(0.55) : value_type(0.80);
        if (!(gam > gamLo && gam < gamHi)) {
          const value_type gTgt =
              std::clamp(gam, prob.zeroEndA0 ? value_type(0.20) : value_type(-0.5),
                         prob.zeroEndA0 ? value_type(0.50) : value_type(0.75));
          value_type sb = 0.0, sdb = 0.0;
          for (int d = 1; d < 4; ++d) {
            sb += b1[static_cast<std::size_t>(d)] * rSw[cs + d];
            sdb += db1[static_cast<std::size_t>(d)] * rSw[cs + d];
          }
          const value_type denom = 0.5 * d0 * db1[0] - gTgt * b1[0];
          if (std::abs(denom) > 1e-15) {
            const value_type r0New = (gTgt * sb - 0.5 * d0 * sdb) / denom;
            if (std::isfinite(r0New) && r0New > 0.0 && r0New < prob.rUpper[cs]) rSw[cs] = r0New;
          }
        }
      }
      if (ctx.epQuinticN) {
        const std::size_t idx = static_cast<std::size_t>(N - 1);
        const Eigen::Index cs = ctx.gridCol[idx];
        const auto& bE = ctx.gridB[idx];
        const auto& dbE = ctx.gridDb[idx];
        const value_type dL = m_deltas[N - 1];
        const value_type xE = dot4(bE.data(), rSw.data() + cs);
        const value_type aE = -0.5 * dot4(dbE.data(), rSw.data() + cs);
        const value_type gam = (xE > 0.0) ? (aE * dL / xE) : 0.0;
        const value_type gamLo = prob.zeroEndAN ? value_type(0.15) : -infty;
        const value_type gamHi = prob.zeroEndAN ? value_type(0.55) : value_type(0.80);
        if (!(gam > gamLo && gam < gamHi)) {
          const value_type gTgt =
              std::clamp(gam, prob.zeroEndAN ? value_type(0.20) : value_type(-0.5),
                         prob.zeroEndAN ? value_type(0.50) : value_type(0.75));
          value_type sb = 0.0, sdb = 0.0;
          for (int d = 0; d < 3; ++d) {
            sb += bE[static_cast<std::size_t>(d)] * rSw[cs + d];
            sdb += dbE[static_cast<std::size_t>(d)] * rSw[cs + d];
          }
          const value_type denom = -0.5 * dL * dbE[3] - gTgt * bE[3];
          if (std::abs(denom) > 1e-15) {
            const value_type r3New = (gTgt * sb + 0.5 * dL * sdb) / denom;
            if (std::isfinite(r3New) && r3New > 0.0 && r3New < prob.rUpper[cs + 3])
              rSw[cs + 3] = r3New;
          }
        }
      }
      prob.rSweep = std::move(rSw);
    }
  }

  // Sample `gridEnv` onto free-control Greville abscissae for local envelope initialization.
  prob.rEnv.resize(ctx.nFree);
  if (N >= 2) {
    ctx.gridEnv[0] = ctx.gridEnv[1];
    ctx.gridEnv[N] = ctx.gridEnv[N - 1];
    // Propagate tight curvature caps to neighbors via a light min-pass so B-spline support
    // anticipates sharp blend corners without collapsing the entire trajectory.
    Vector envWork = ctx.gridEnv;
    for (int pass = 0; pass < 2; ++pass) {
      Vector next = envWork;
      for (Eigen::Index i = 1; i < N; ++i)
        next[i] = std::min(envWork[i], std::min(envWork[i - 1], envWork[i + 1]) * 1.5);
      envWork = std::move(next);
    }
    for (Eigen::Index j = 0; j < ctx.nFree; ++j) {
      const value_type u =
          std::clamp(prob.spline.greville(j + 1), value_type(0.0), value_type(1.0));
      const value_type sPhys = ctx.s0 + u * ctx.S;
      const auto it = std::upper_bound(g.data() + 1, g.data() + N, sPhys);
      const Eigen::Index k = std::clamp<Eigen::Index>(it - g.data() - 1, 0, N - 1);
      const value_type t =
          m_deltas[k] > 0.0 ? std::clamp((sPhys - g[k]) / m_deltas[k], 0.0, 1.0) : 0.0;
      const value_type val = (1.0 - t) * envWork[k] + t * envWork[k + 1];
      prob.rEnv[j] = (std::isfinite(val) && val > 0.0) ? std::min(val, prob.rUpper[j]) : 1.0;
    }
  } else {
    prob.rEnv.setOnes();
  }
}

void TimeOptCore::collectInteriorSamples(BuildContext& ctx) {
  const Vector& g = m_data.gridpoints;
  const Eigen::Index N = m_N;
  RetryCache* cache = ctx.cache;
  const bool reuseCache = ctx.reuseCache && cache != nullptr;

  if (reuseCache) {
    ctx.subSamples = cache->subSamples;
    if (!ctx.newExtraFractions.empty()) {
      const Eigen::Index K = static_cast<Eigen::Index>(ctx.newExtraFractions.size());
      Vector sNew(K);
      for (Eigen::Index i = 0; i < K; ++i) {
        const auto [k, frac] = ctx.newExtraFractions[static_cast<std::size_t>(i)];
        RetryCache::CachedMidSample cms;
        cms.ms.k = k;
        cms.ms.s = g[k] + frac * m_deltas[k];
        cms.ms.isExtra = true;
        ctx.evalBasis(cms.ms.s, cms.ms.cs, cms.ms.b, cms.ms.db, cms.ms.ddb);
        cms.frac = frac;
        cms.recordSampled = !((k == 0 && ctx.epQuintic0) || (k == N - 1 && ctx.epQuinticN));
        cms.isNew = true;
        sNew[i] = cms.ms.s;
        cache->midSamples.push_back(cms);
      }
      Vectors dqNew = m_path->eval(sNew, 1);
      Vectors ddqNew = m_path->eval(sNew, 2);
      for (Eigen::Index i = 0; i < K; ++i) {
        cache->midDq.push_back(std::move(dqNew[static_cast<std::size_t>(i)]));
        cache->midDdq.push_back(std::move(ddqNew[static_cast<std::size_t>(i)]));
      }
      if (ctx.thirdOrder) {
        Vectors dddqNew = m_path->eval(sNew, 3);
        for (Eigen::Index i = 0; i < K; ++i)
          cache->midDddq.push_back(std::move(dddqNew[static_cast<std::size_t>(i)]));
      }
    }
    for (const auto& cms : cache->midSamples) {
      if (cms.recordSampled)
        m_sampledFractions[static_cast<std::size_t>(cms.ms.k)].push_back(cms.frac);
    }
    return;
  }

  bool anyPosDep = false;
  for (const LinearConstraintPtr& lc : m_constraints)
    if (lc && lc->isPositionDependent()) {
      anyPosDep = true;
      break;
    }
  ctx.subSamples =
      m_options.samples_per_span > 0 ? m_options.samples_per_span : (anyPosDep ? 4 : 2);
  if (cache) cache->subSamples = ctx.subSamples;

  ctx.midSamples.clear();
  auto pushMid = [&](const BuildContext::MidSample& ms, value_type frac, bool recordSampled) {
    if (cache) {
      RetryCache::CachedMidSample cms;
      cms.ms = ms;
      cms.frac = frac;
      cms.recordSampled = recordSampled;
      cache->midSamples.push_back(cms);
    } else {
      ctx.midSamples.push_back(ms);
    }
    if (recordSampled) m_sampledFractions[static_cast<std::size_t>(ms.k)].push_back(frac);
  };

  const std::size_t estMid = static_cast<std::size_t>(N) * static_cast<std::size_t>(ctx.subSamples);
  if (cache)
    cache->midSamples.reserve(estMid);
  else
    ctx.midSamples.reserve(estMid);

  for (Eigen::Index k = 0; k < N; ++k) {
    const std::size_t uk = static_cast<std::size_t>(k);
    const value_type sA = g[k], h = m_deltas[k];
    const bool recordEnd = !((k == 0 && ctx.epQuintic0) || (k == N - 1 && ctx.epQuinticN));
    // Add interior uniform sub-samples in (0, 1).
    for (int m = 1; m < ctx.subSamples; ++m) {
      const value_type frac = value_type(m) / ctx.subSamples;
      BuildContext::MidSample ms;
      ms.k = k;
      ms.s = sA + frac * h;
      ctx.evalBasis(ms.s, ms.cs, ms.b, ms.db, ms.ddb);
      pushMid(ms, frac, recordEnd);
    }
    // Intervals immediately adjacent to rest endpoints (k = 1 and k = N - 2) undergo rapid
    // ramp-up/down with a consistent QuinticSpline jerk peak near the outer quarter.
    if (ctx.thirdOrder && ctx.useQuintic && N >= 4 && m_options.samples_per_span == 0 &&
        ctx.subSamples == 2 && (k == 1 || k == N - 2)) {
      const value_type frac = (k == 1) ? 0.75 : 0.25;
      BuildContext::MidSample ms;
      ms.k = k;
      ms.s = sA + frac * h;
      ms.isExtra = true;
      ctx.evalBasis(ms.s, ms.cs, ms.b, ms.db, ms.ddb);
      pushMid(ms, frac, true);
    }
    // Add any extra violation fractions discovered by limit enforcement.
    for (value_type frac : m_extraFractions[uk]) {
      BuildContext::MidSample ms;
      ms.k = k;
      ms.s = sA + frac * h;
      ms.isExtra = true;
      ctx.evalBasis(ms.s, ms.cs, ms.b, ms.db, ms.ddb);
      pushMid(ms, frac, recordEnd);
    }
  }

  // When smooth/close PiecewisePolyPath breakpoints sit strictly inside a grid interval
  // (g[k], g[k+1]), sample sub-segments where q''' spikes above or jumps from interval endpoints
  // without adding extra B-spline knots/controls.
  if (ctx.thirdOrder) {
    if (const auto* pp = dynamic_cast<const PiecewisePolyPath*>(m_path.get())) {
      const auto& breaks = pp->breakpoints();
      struct Cand {
        Eigen::Index k;
        value_type s;
        value_type frac;
        int role;  // 0 = before first break, 1 = after last break, 2 = interior sub-segment
      };
      std::vector<Cand> cands;
      std::size_t b = 0;
      for (Eigen::Index k = 0; k < N; ++k) {
        if ((k == 0 && ctx.epQuintic0) || (k == N - 1 && ctx.epQuinticN)) continue;
        const value_type sA = g[k], sB = g[k + 1], h = m_deltas[k];
        const value_type margin = 1e-8 * h;
        while (b < breaks.size() && breaks[b] <= sA + margin) ++b;
        std::size_t bEnd = b;
        while (bEnd < breaks.size() && breaks[bEnd] < sB - margin) ++bEnd;
        if (bEnd == b) continue;
        const value_type bFirst = breaks[b];
        const value_type sLeft = bFirst - 1e-5 * (bFirst - sA);
        cands.push_back({k, sLeft, (sLeft - sA) / h, 0});
        for (std::size_t r = b; r + 1 < bEnd; ++r) {
          const value_type sm = 0.5 * (breaks[r] + breaks[r + 1]);
          cands.push_back({k, sm, (sm - sA) / h, 2});
        }
        const value_type bLast = breaks[bEnd - 1];
        const value_type sRight = bLast + 1e-5 * (sB - bLast);
        cands.push_back({k, sRight, (sRight - sA) / h, 1});
        b = bEnd;
      }
      if (!cands.empty()) {
        const Eigen::Index M = static_cast<Eigen::Index>(cands.size());
        Vector sCand(M);
        for (Eigen::Index i = 0; i < M; ++i) sCand[i] = cands[static_cast<std::size_t>(i)].s;
        const Vectors dddCand = m_path->eval(sCand, 3);
        for (Eigen::Index i = 0; i < M; ++i) {
          const Cand& cd = cands[static_cast<std::size_t>(i)];
          const std::size_t uk = static_cast<std::size_t>(cd.k);
          const Vector& dStart = m_dddqStart[uk];
          const Vector& dEnd = m_dddqEnd[uk];
          const Vector& dc = dddCand[static_cast<std::size_t>(i)];
          bool keep = false;
          if (cd.role == 0) {
            const value_type ref =
                std::max({dc.cwiseAbs().maxCoeff(), dEnd.cwiseAbs().maxCoeff(), value_type(1e-30)});
            keep = (dc - dEnd).cwiseAbs().maxCoeff() > 0.05 * ref;
          } else if (cd.role == 1) {
            const value_type ref = std::max(
                {dc.cwiseAbs().maxCoeff(), dStart.cwiseAbs().maxCoeff(), value_type(1e-30)});
            keep = (dc - dStart).cwiseAbs().maxCoeff() > 0.05 * ref;
          } else {
            for (Eigen::Index j = 0; j < dc.size(); ++j) {
              const value_type endPk = std::max(std::abs(dStart[j]), std::abs(dEnd[j]));
              if (std::abs(dc[j]) > 1.02 * endPk + 1e-9) {
                keep = true;
                break;
              }
            }
          }
          if (!keep) continue;
          bool dup = false;
          for (value_type ex : m_sampledFractions[uk])
            if (std::abs(ex - cd.frac) < 0.005) {
              dup = true;
              break;
            }
          if (dup) continue;
          BuildContext::MidSample ms;
          ms.k = cd.k;
          ms.s = cd.s;
          ctx.evalBasis(ms.s, ms.cs, ms.b, ms.db, ms.ddb);
          pushMid(ms, cd.frac, true);
        }
      }
    }
  }

  // Batch-evaluate path derivatives once for all cached midSamples (reused by both 2nd- and
  // 3rd-order builders and across all enforcement retries).
  if (cache && !cache->midSamples.empty()) {
    const Eigen::Index M = static_cast<Eigen::Index>(cache->midSamples.size());
    Vector sVec(M);
    for (Eigen::Index m = 0; m < M; ++m)
      sVec[m] = cache->midSamples[static_cast<std::size_t>(m)].ms.s;
    cache->midDq = m_path->eval(sVec, 1);
    cache->midDdq = m_path->eval(sVec, 2);
    if (ctx.thirdOrder) cache->midDddq = m_path->eval(sVec, 3);
  }

  // Check if path may have C1 q'' jumps at breakpoints (only possible when !thirdOrder).
  ctx.leftKnotSamples.clear();
  if (!ctx.thirdOrder) {
    if (const auto* pp = dynamic_cast<const PiecewisePolyPath*>(m_path.get())) {
      value_type maxDdq = 0.0;
      for (const Vector& d : m_ddq) maxDdq = std::max(maxDdq, d.cwiseAbs().maxCoeff());
      if (pp->numSegments() > 1 &&
          pp->derivativeJump(2) > 1e-6 * std::max(maxDdq, value_type(1e-300))) {
        for (Eigen::Index k = 0; k + 1 < N; ++k) {
          BuildContext::MidSample ms;
          ms.k = k;
          ms.s = g[k + 1] - detail::kOneSidedOffset * m_deltas[k];
          ctx.evalBasis(ms.s, ms.cs, ms.b, ms.db, ms.ddb);
          if (cache)
            cache->leftKnots.push_back({ms, {}, {}});
          else
            ctx.leftKnotSamples.push_back(ms);
        }
      }
    }
  }
  if (cache && !cache->leftKnots.empty()) {
    const Eigen::Index ML = static_cast<Eigen::Index>(cache->leftKnots.size());
    Vector sLeft(ML);
    for (Eigen::Index m = 0; m < ML; ++m)
      sLeft[m] = cache->leftKnots[static_cast<std::size_t>(m)].ms.s;
    cache->leftDq = m_path->eval(sLeft, 1);
    cache->leftDdq = m_path->eval(sLeft, 2);
  }
}

ReturnCode TimeOptCore::addQuarterPointVelocityRows(BuildContext& ctx) {
  // Cheap quarter-point {0.25, 0.75} samples for velocity bounds (at most 1 scalar row per
  // sample) in auto mode so velocity limits never overshoot between gridpoints and midpoints.
  if (!(m_options.samples_per_span == 0 && ctx.subSamples == 2)) return ReturnCode::OK;
  RetryCache* cache = ctx.cache;
  const bool reuseCache = ctx.reuseCache && cache != nullptr;
  const Vector& g = m_data.gridpoints;
  const Eigen::Index N = m_N;

  bool hasJointVel = false, hasOtherVel = false;
  if (reuseCache) {
    if (!cache->hasQuarterVel) return ReturnCode::OK;
    hasJointVel = cache->quarterHasJointVel;
  } else {
    for (std::size_t c = 0; c < m_constraints.size(); ++c) {
      const LinearConstraint* lc = m_constraints[c].get();
      if (!lc || lc->order() != 2) continue;
      if (detail::exactCast<constraint::JointVelocity>(*lc))
        hasJointVel = true;
      else if (m_toolCurves && m_toolCurves->find(c) &&
               m_toolCurves->quantity(c) == detail::ToolCurve::kVelocity)
        hasOtherVel = true;
    }
    for (const ConstraintParams& p : m_params) {
      if (!p.hasXbounds) continue;
      if (detail::exactCast<constraint::JointVelocity>(*m_constraints[p.cid])) continue;
      if (m_toolCurves && m_toolCurves->find(p.cid)) continue;
      hasOtherVel = true;
      break;
    }
    if (cache) {
      cache->hasQuarterVel = hasJointVel || hasOtherVel;
      cache->quarterHasJointVel = hasJointVel;
    }
    if (!hasJointVel && !hasOtherVel) return ReturnCode::OK;
  }

  Vector sVelLocal;
  Vectors dqsVelLocal;
  if (!reuseCache) {
    Vector& sVelRef = cache ? cache->sVel : sVelLocal;
    sVelRef.resize(2 * N);
    for (Eigen::Index k = 0; k < N; ++k) {
      sVelRef[2 * k] = g[k] + 0.25 * m_deltas[k];
      sVelRef[2 * k + 1] = g[k] + 0.75 * m_deltas[k];
    }
    if (cache) {
      cache->dqsVel = hasJointVel ? m_path->eval(sVelRef, 1) : Vectors();
      cache->qCol.resize(static_cast<std::size_t>(2 * N));
      cache->qB.resize(static_cast<std::size_t>(2 * N));
      for (Eigen::Index q = 0; q < 2 * N; ++q) {
        const std::size_t uq = static_cast<std::size_t>(q);
        const value_type u =
            std::clamp((sVelRef[q] - ctx.s0) * ctx.invS, value_type(0.0), value_type(1.0));
        const detail::CubicBSplineSample smp = ctx.prob.spline.eval(u);
        mapToFreeControls(smp.span, ctx.nFree, smp.b, cache->qCol[uq], cache->qB[uq]);
        for (int d = 0; d < 4; ++d) cache->qB[uq][static_cast<std::size_t>(d)] *= ctx.prob.xRef;
      }
      cache->quarterLP.assign(static_cast<std::size_t>(N), {});
      cache->quarterL1.assign(static_cast<std::size_t>(N), {});
    } else if (hasJointVel) {
      dqsVelLocal = m_path->eval(sVelRef, 1);
    }
  }
  const Vector& sVel = cache ? cache->sVel : sVelLocal;
  const Vectors& dqsVel = cache ? cache->dqsVel : dqsVelLocal;

  const Eigen::Index dof = m_path->dof();
  Vector lo(dof), hi(dof);
  for (Eigen::Index k = 0; k < N; ++k) {
    const std::size_t uk = static_cast<std::size_t>(k), uk1 = uk + 1;
    if (reuseCache && !cache->intervalDirty2nd[uk]) {
      RetryCache::emitSlice(cache->linPairArena, cache->quarterLP[uk], ctx.linPairs);
      RetryCache::emitSlice(cache->linOneArena, cache->quarterL1[uk], ctx.linOnes);
      continue;
    }
    const std::size_t lp0 = ctx.linPairs.size();
    const std::size_t l10 = ctx.linOnes.size();
    for (int sub = 0; sub < 2; ++sub) {
      const Eigen::Index q = 2 * k + sub;
      const std::size_t uq = static_cast<std::size_t>(q);
      const value_type sp = sVel[q];
      const value_type lam = (sub == 0) ? value_type(0.25) : value_type(0.75);
      const value_type w0 = 1.0 - lam, w1 = lam;
      value_type xLo = 0.0, xHi = infty;
      for (std::size_t c = 0; c < m_constraints.size(); ++c) {
        const LinearConstraint& lc = *m_constraints[c];
        if (lc.order() != 2) continue;
        if (const auto* vel = detail::exactCast<constraint::JointVelocity>(lc)) {
          const value_type kappa = std::min(limitScale(c, k), limitScale(c, k + 1));
          vel->limitsInto(sp, lo, hi);
          const Bound xb = detail::ConstraintAccess::velocityBound(dqsVel[uq], lo, hi);
          xLo = std::max(xLo, kappa * kappa * xb[0]);
          if (std::isfinite(xb[1])) xHi = std::min(xHi, kappa * kappa * xb[1]);
        } else if (m_toolCurves && m_toolCurves->find(c) &&
                   m_toolCurves->quantity(c) == detail::ToolCurve::kVelocity) {
          const value_type kappa = std::min(limitScale(c, k), limitScale(c, k + 1));
          const detail::ToolCurve& curve = *m_toolCurves->find(c);
          detail::ToolCurve::Point pt;
          curve.eval(k, sp - g[k], pt);
          if (m_toolCurves->isBox(c)) {
            const auto* box = curve.box(detail::ToolCurve::kVelocity);
            Eigen::Vector3d lo3, hi3;
            const Eigen::Index mc = box->count();
            box->limitsInto(sp, lo3.head(mc), hi3.head(mc));
            for (Eigen::Index j = 0; j < mc; ++j) {
              const value_type v = pt.d1[j];
              if (v > 0.0 && std::isfinite(hi3[j])) {
                const value_type lim = hi3[j] > 0.0 ? kappa * hi3[j] : hi3[j];
                if (lim <= 0.0) {
                  ctx.staticInfeasible = true;
                  ctx.failPos = sp;
                  m_messages << "Infeasible velocity constraint inside interval.\n";
                  return ReturnCode::ERR_FAIL_CONTROLLABLE;
                }
                const value_type ratio = lim / v;
                xHi = std::min(xHi, ratio * ratio);
              } else if (v < 0.0 && std::isfinite(lo3[j])) {
                const value_type lim = lo3[j] < 0.0 ? kappa * (-lo3[j]) : -lo3[j];
                if (lim <= 0.0) {
                  ctx.staticInfeasible = true;
                  ctx.failPos = sp;
                  m_messages << "Infeasible velocity constraint inside interval.\n";
                  return ReturnCode::ERR_FAIL_CONTROLLABLE;
                }
                const value_type ratio = lim / (-v);
                xHi = std::min(xHi, ratio * ratio);
              }
            }
          } else if (curve.velocity()) {
            const value_type lim = kappa * curve.velocity()->limitAt(sp);
            const value_type nrm2 = pt.d1.squaredNorm();
            if (std::isfinite(lim) && nrm2 > 0.0) xHi = std::min(xHi, (lim * lim) / nrm2);
          }
        }
      }
      for (const ConstraintParams& p : m_params) {
        if (!p.hasXbounds) continue;
        if (detail::exactCast<constraint::JointVelocity>(*m_constraints[p.cid])) continue;
        if (m_toolCurves && m_toolCurves->find(p.cid)) continue;
        const value_type ks0 = limitScale(p.cid, k), ks1 = limitScale(p.cid, k + 1);
        const value_type xLoP =
            w0 * ks0 * ks0 * p.xbound[uk][0] + w1 * ks1 * ks1 * p.xbound[uk1][0];
        xLo = std::max(xLo, xLoP);
        const value_type xHiP = interpXHiCurved(
            k, N, lam, m_deltas,
            [&](Eigen::Index idx, bool& ok, value_type& invV) -> value_type {
              const value_type raw = p.xbound[static_cast<std::size_t>(idx)][1];
              if (!std::isfinite(raw)) {
                ok = true;
                invV = 0.0;
                return infty;
              }
              const value_type ks = limitScale(p.cid, idx);
              const value_type xh = ks * ks * raw;
              if (!(xh > 0.0)) {
                ok = false;
                return xh;
              }
              ok = true;
              invV = 1.0 / std::sqrt(xh);
              return xh;
            },
            [&](Eigen::Index idx) { return m_limitSteps->stepsAt(idx); });
        if (std::isfinite(xHiP)) xHi = std::min(xHi, xHiP);
      }
      if (std::isfinite(xHi) || xLo > 0.0) {
        Eigen::Index cs = 0;
        std::array<value_type, 4> b;
        if (cache) {
          cs = cache->qCol[uq];
          b = cache->qB[uq];
        } else {
          const value_type u =
              std::clamp((sp - ctx.s0) * ctx.invS, value_type(0.0), value_type(1.0));
          const detail::CubicBSplineSample smp = ctx.prob.spline.eval(u);
          mapToFreeControls(smp.span, ctx.nFree, smp.b, cs, b);
          for (int d = 0; d < 4; ++d) b[static_cast<std::size_t>(d)] *= ctx.prob.xRef;
        }
        if (!ctx.pushLinearPair(cs, b, xHi, std::isfinite(xHi), -xLo, xLo > 0.0, sp)) {
          m_messages << "Infeasible velocity constraint inside interval.\n";
          return ReturnCode::ERR_FAIL_CONTROLLABLE;
        }
      }
    }
    if (cache) {
      cache->quarterLP[uk] = RetryCache::recordSlice(cache->linPairArena, ctx.linPairs, lp0);
      cache->quarterL1[uk] = RetryCache::recordSlice(cache->linOneArena, ctx.linOnes, l10);
    }
  }
  return ReturnCode::OK;
}

bool TimeOptCore::addBuiltInSecondOrderRows(BuildContext& ctx, bool useLeftKnots) {
  RetryCache* cache = ctx.cache;
  const bool reuseCache = ctx.reuseCache && cache != nullptr;
  const Eigen::Index M = static_cast<Eigen::Index>(
      cache ? (useLeftKnots ? cache->leftKnots.size() : cache->midSamples.size())
            : (useLeftKnots ? ctx.leftKnotSamples.size() : ctx.midSamples.size()));
  std::vector<Bounds2D>* boundsOut = useLeftKnots ? nullptr : &ctx.midBounds;
  if (boundsOut) boundsOut->assign(static_cast<std::size_t>(M), Bounds2D{});
  if (M == 0) return true;

  Problem& prob = ctx.prob;
  const Vector& g = m_data.gridpoints;
  const Eigen::Index N = m_N;
  const bool epQuintic0 = ctx.epQuintic0;
  const bool epQuinticN = ctx.epQuinticN;
  const value_type modelTight = ctx.modelTight;
  bool& staticInfeasible = ctx.staticInfeasible;
  value_type& failPos = ctx.failPos;
  Pruner2D& pruner = ctx.pruner;
  auto pushLinearPair = [&](Eigen::Index cs, const std::array<value_type, 4>& a, value_type rhsHi,
                            bool hasHi, value_type rhsLo, bool hasLo, value_type pos) {
    return ctx.pushLinearPair(cs, a, rhsHi, hasHi, rhsLo, hasLo, pos);
  };
  auto pushLinearRow = [&](Eigen::Index cs, const std::array<value_type, 4>& a, value_type rhs,
                           value_type pos) { return ctx.pushLinearRow(cs, a, rhs, pos); };

  Vectors dqsLocal, ddqsLocal;
  if (!cache) {
    const auto& list = useLeftKnots ? ctx.leftKnotSamples : ctx.midSamples;
    Vector sVec(M);
    for (Eigen::Index m = 0; m < M; ++m) sVec[m] = list[static_cast<std::size_t>(m)].s;
    dqsLocal = m_path->eval(sVec, 1);
    ddqsLocal = m_path->eval(sVec, 2);
  }
  const Vectors& dqs = cache ? (useLeftKnots ? cache->leftDq : cache->midDq) : dqsLocal;
  const Vectors& ddqs = cache ? (useLeftKnots ? cache->leftDdq : cache->midDdq) : ddqsLocal;
  const Eigen::Index dof = m_path->dof();
  Vector lo(dof), hi(dof);

  // Pre-classify 2nd-order constraints once: exact built-in/curve evaluators plus
  // linear-interpolation fallback for non-curve m_params (strict-mode tool/torque/custom).
  using BuiltInKind = RetryCache::BuiltInKind;
  using BuiltInEntry = RetryCache::BuiltInEntry;
  std::vector<BuiltInEntry> entriesLocal;
  std::vector<BuiltInEntry>& entries =
      cache ? (useLeftKnots ? cache->builtInLeftEntries : cache->builtInMidEntries) : entriesLocal;
  if (!reuseCache) {
    entries.clear();
    entries.reserve(m_constraints.size());
    for (std::size_t c = 0; c < m_constraints.size(); ++c) {
      const LinearConstraint& lc = *m_constraints[c];
      if (lc.order() != 2) continue;
      if (const auto* vel = detail::exactCast<constraint::JointVelocity>(lc)) {
        entries.push_back(
            {BuiltInKind::kVel, c, vel, nullptr, nullptr, false, nullptr, false, false});
      } else if (const auto* acc = detail::exactCast<constraint::JointAcceleration>(lc)) {
        entries.push_back(
            {BuiltInKind::kAcc, c, nullptr, acc, nullptr, false, nullptr, false, false});
      } else if (m_torqueCurve && m_torqueCurve->ready() && m_torqueCurve->constraintId() == c) {
        entries.push_back(
            {BuiltInKind::kTorque, c, nullptr, nullptr, nullptr, false, nullptr, false, false});
      } else if (m_toolCurves && m_toolCurves->find(c)) {
        const auto qty = m_toolCurves->quantity(c);
        if (qty == detail::ToolCurve::kVelocity)
          entries.push_back({BuiltInKind::kToolVel, c, nullptr, nullptr, m_toolCurves->find(c),
                             m_toolCurves->isBox(c), nullptr, false, false});
        else if (qty == detail::ToolCurve::kAcceleration)
          entries.push_back({BuiltInKind::kToolAcc, c, nullptr, nullptr, m_toolCurves->find(c),
                             m_toolCurves->isBox(c), nullptr, false, false});
      } else if (!useLeftKnots) {
        for (const ConstraintParams& p : m_params) {
          if (p.cid != c) continue;
          bool splitPaired = false, adjPaired = false;
          if (p.hasLinear()) {
            const Eigen::Index nr = p.G.rows(), half = nr / 2;
            if (nr >= 2 && (nr % 2 == 0)) {
              splitPaired = true;
              for (Eigen::Index col = 0; col <= N && splitPaired; ++col) {
                const value_type* fa = p.Fa.col(col).data();
                const value_type* fb = p.Fb.col(col).data();
                for (Eigen::Index r = 0; r < half; ++r)
                  if (fa[r] != -fa[r + half] || fb[r] != -fb[r + half]) {
                    splitPaired = false;
                    break;
                  }
              }
              if (!splitPaired) {
                adjPaired = true;
                for (Eigen::Index col = 0; col <= N && adjPaired; ++col) {
                  const value_type* fa = p.Fa.col(col).data();
                  const value_type* fb = p.Fb.col(col).data();
                  for (Eigen::Index r = 0; r < nr; r += 2)
                    if (fa[r] != -fa[r + 1] || fb[r] != -fb[r + 1]) {
                      adjPaired = false;
                      break;
                    }
                }
              }
            }
          }
          entries.push_back({BuiltInKind::kGeneralParam, c, nullptr, nullptr, nullptr, false, &p,
                             splitPaired, adjPaired});
        }
      }
    }
  }
  if (entries.empty()) return true;

  for (Eigen::Index m = 0; m < M; ++m) {
    const std::size_t um = static_cast<std::size_t>(m);
    const BuildContext::MidSample& ms =
        cache ? (useLeftKnots ? cache->leftKnots[um].ms : cache->midSamples[um].ms)
              : (useLeftKnots ? ctx.leftKnotSamples[um] : ctx.midSamples[um]);
    if (reuseCache) {
      const bool sampleDirty = useLeftKnots
                                   ? (cache->intervalDirty2nd[static_cast<std::size_t>(ms.k)] != 0)
                                   : (cache->midSamples[um].isNew ||
                                      cache->intervalDirty2nd[static_cast<std::size_t>(ms.k)] != 0);
      if (!sampleDirty) {
        if (useLeftKnots) {
          RetryCache::emitSlice(cache->linPairArena, cache->leftKnots[um].linP, ctx.linPairs);
          RetryCache::emitSlice(cache->linOneArena, cache->leftKnots[um].lin1, ctx.linOnes);
        } else {
          RetryCache::emitSlice(cache->linPairArena, cache->midSamples[um].linP, ctx.linPairs);
          RetryCache::emitSlice(cache->linOneArena, cache->midSamples[um].lin1, ctx.linOnes);
          (*boundsOut)[um] = cache->midSamples[um].bounds;
        }
        continue;
      }
    }
    const std::size_t lp0 = ctx.linPairs.size();
    const std::size_t l10 = ctx.linOnes.size();
    const bool skipU = (ms.k == 0 && epQuintic0) || (ms.k == N - 1 && epQuinticN);
    pruner.reset(0.0, m_xCap);

    for (const BuiltInEntry& e : entries) {
      const value_type kappa = std::min(limitScale(e.cid, ms.k), limitScale(e.cid, ms.k + 1));
      if (e.kind == BuiltInKind::kVel) {
        e.vel->limitsInto(ms.s, lo, hi);
        const Bound xb = detail::ConstraintAccess::velocityBound(dqs[um], lo, hi);
        pruner.tightenX(kappa * kappa * xb[0], xb[0] > 0.0, kappa * kappa * xb[1],
                        std::isfinite(xb[1]));
      } else if (e.kind == BuiltInKind::kAcc) {
        if (skipU) continue;
        const value_type kAcc = kappa * modelTight;
        e.acc->limitsInto(ms.s, lo, hi);
        const Vector& dq = dqs[um];
        const Vector& ddq = ddqs[um];
        for (Eigen::Index j = 0; j < dof; ++j) {
          if (!pruner.addPair(dq[j], ddq[j], hi[j] > 0 ? kAcc * hi[j] : hi[j], std::isfinite(hi[j]),
                              lo[j] < 0 ? kAcc * (-lo[j]) : -lo[j], std::isfinite(lo[j]))) {
            staticInfeasible = true;
            failPos = ms.s;
            return false;
          }
        }
      } else if (e.kind == BuiltInKind::kTorque) {
        if (skipU) continue;
        const value_type kAcc = kappa * modelTight;
        const detail::TorqueCurve& tc = *m_torqueCurve;
        const auto loc = tc.locate(ms.k, ms.s - g[ms.k]);
        for (std::size_t blk = 0; blk < tc.numBlocks(); ++blk) {
          detail::TorqueCurve::Coefficients coef;
          tc.evalBlock(loc, blk, &coef, nullptr);
          const auto& lim = tc.limits(ms.k, blk);
          const Eigen::Index nb = tc.blockCount(blk);
          for (Eigen::Index j = 0; j < nb; ++j) {
            const bool hasHi = (lim.hiMask & (1u << j)) != 0;
            const bool hasLo = (lim.loMask & (1u << j)) != 0;
            if (!hasHi && !hasLo) continue;
            const value_type rhsHi = hasHi ? scaledHeadroom(kAcc, lim.upper[j], coef.c[j]) : infty;
            const value_type rhsLo =
                hasLo ? scaledHeadroom(kAcc, -lim.lower[j], -coef.c[j]) : infty;
            if (!pruner.addPair(coef.a[j], coef.b[j], rhsHi, hasHi, rhsLo, hasLo)) {
              staticInfeasible = true;
              failPos = ms.s;
              return false;
            }
          }
        }
      } else if (e.kind == BuiltInKind::kToolVel) {
        const detail::ToolCurve& curve = *e.tool;
        detail::ToolCurve::Point pt;
        curve.eval(ms.k, ms.s - g[ms.k], pt);
        value_type xHi = infty;
        if (e.toolBox) {
          const auto* box = curve.box(detail::ToolCurve::kVelocity);
          Eigen::Vector3d lo3, hi3;
          const Eigen::Index mc = box->count();
          box->limitsInto(ms.s, lo3.head(mc), hi3.head(mc));
          for (Eigen::Index j = 0; j < mc; ++j) {
            const value_type v = pt.d1[j];
            if (v > 0.0 && std::isfinite(hi3[j])) {
              const value_type lim = hi3[j] > 0.0 ? kappa * hi3[j] : hi3[j];
              if (lim <= 0.0) {
                staticInfeasible = true;
                failPos = ms.s;
                return false;
              }
              const value_type ratio = lim / v;
              xHi = std::min(xHi, ratio * ratio);
            } else if (v < 0.0 && std::isfinite(lo3[j])) {
              const value_type lim = lo3[j] < 0.0 ? kappa * (-lo3[j]) : -lo3[j];
              if (lim <= 0.0) {
                staticInfeasible = true;
                failPos = ms.s;
                return false;
              }
              const value_type ratio = lim / (-v);
              xHi = std::min(xHi, ratio * ratio);
            }
          }
        } else if (curve.velocity()) {
          const value_type lim = kappa * curve.velocity()->limitAt(ms.s);
          const value_type nrm2 = pt.d1.squaredNorm();
          if (std::isfinite(lim) && nrm2 > 0.0) xHi = (lim * lim) / nrm2;
        }
        if (std::isfinite(xHi)) pruner.tightenX(0.0, false, xHi, true);
      } else if (e.kind == BuiltInKind::kToolAcc) {
        if (skipU) continue;
        const detail::ToolCurve& curve = *e.tool;
        detail::ToolCurve::Point pt;
        curve.eval(ms.k, ms.s - g[ms.k], pt);
        const value_type kAcc = kappa * modelTight;
        if (e.toolBox) {
          const auto* box = curve.box(detail::ToolCurve::kAcceleration);
          Eigen::Vector3d lo3, hi3;
          const Eigen::Index mc = box->count();
          box->limitsInto(ms.s, lo3.head(mc), hi3.head(mc));
          for (Eigen::Index j = 0; j < mc; ++j) {
            if (!pruner.addPair(pt.d1[j], pt.d2[j], hi3[j] > 0.0 ? kAcc * hi3[j] : hi3[j],
                                std::isfinite(hi3[j]), lo3[j] < 0.0 ? kAcc * (-lo3[j]) : -lo3[j],
                                std::isfinite(lo3[j]))) {
              staticInfeasible = true;
              failPos = ms.s;
              return false;
            }
          }
        } else if (curve.acceleration()) {
          const value_type lim = kAcc * curve.acceleration()->limitAt(ms.s);
          if (std::isfinite(lim)) {
            const value_type n1 = pt.d1.norm(), n2 = pt.d2.norm();
            const value_type nMax = std::max(n1, n2);
            if (nMax > 0.0) {
              const Eigen::Vector3d e1 = (n1 >= n2 ? pt.d1 : pt.d2) / nMax;
              Eigen::Vector3d perp = (n1 >= n2 ? pt.d2 : pt.d1);
              perp -= perp.dot(e1) * e1;
              const value_type nPerp = perp.norm();
              if (nPerp <= 1e-14 * nMax) {
                const value_type fa = e1.dot(pt.d1), fb = e1.dot(pt.d2);
                if (!pruner.addPair(fa, fb, lim, true, lim, true)) {
                  staticInfeasible = true;
                  failPos = ms.s;
                  return false;
                }
              } else {
                const Eigen::Vector3d e2 = perp / nPerp;
                const auto& poly = detail::ToolCurve::unitPolygon2D();
                const value_type rhs = lim * poly.radius;
                const value_type d1e1 = e1.dot(pt.d1), d1e2 = e2.dot(pt.d1);
                const value_type d2e1 = e1.dot(pt.d2), d2e2 = e2.dot(pt.d2);
                for (Eigen::Index f = 0; f < poly.normals.rows(); ++f) {
                  const value_type nx = poly.normals(f, 0), ny = poly.normals(f, 1);
                  const value_type fa = nx * d1e1 + ny * d1e2;
                  const value_type fb = nx * d2e1 + ny * d2e2;
                  if (!pruner.addPair(fa, fb, rhs, true, rhs, true)) {
                    staticInfeasible = true;
                    failPos = ms.s;
                    return false;
                  }
                }
              }
            }
          }
        }
      } else {
        const ConstraintParams& p = *e.param;
        const Eigen::Index k = ms.k;
        const std::size_t uk = static_cast<std::size_t>(k), uk1 = uk + 1;
        const value_type lam =
            std::clamp((ms.s - g[k]) / m_deltas[k], value_type(0.0), value_type(1.0));
        const value_type w0 = 1.0 - lam, w1 = lam;
        const value_type ks0 = limitScale(e.cid, k), ks1 = limitScale(e.cid, k + 1);
        if (p.hasXbounds) {
          const value_type xLo0 = ks0 * ks0 * p.xbound[uk][0];
          const value_type xLo1 = ks1 * ks1 * p.xbound[uk1][0];
          const value_type xLo = w0 * xLo0 + w1 * xLo1;
          const value_type xHi = interpXHiCurved(
              k, N, lam, m_deltas,
              [&](Eigen::Index idx, bool& ok, value_type& invV) -> value_type {
                const value_type raw = p.xbound[static_cast<std::size_t>(idx)][1];
                if (!std::isfinite(raw)) {
                  ok = true;
                  invV = 0.0;
                  return infty;
                }
                const value_type ks = limitScale(e.cid, idx);
                const value_type xh = ks * ks * raw;
                if (!(xh > 0.0)) {
                  ok = false;
                  return xh;
                }
                ok = true;
                invV = 1.0 / std::sqrt(xh);
                return xh;
              },
              [&](Eigen::Index idx) { return m_limitSteps->stepsAt(idx); });
          pruner.tightenX(xLo, xLo > 0.0, xHi, std::isfinite(xHi));
        }
        if (skipU) continue;
        const value_type k0 = ks0 * modelTight, k1 = ks1 * modelTight;
        if (p.hasUbounds) {
          const value_type uHi0 = k0 * p.ubound[uk][1], uHi1 = k1 * p.ubound[uk1][1];
          const value_type uLo0 = k0 * p.ubound[uk][0], uLo1 = k1 * p.ubound[uk1][0];
          const bool hasUHi = uHi0 < kUBoundInactive && uHi1 < kUBoundInactive;
          const bool hasULo = uLo0 > -kUBoundInactive && uLo1 > -kUBoundInactive;
          if (hasUHi || hasULo) {
            const value_type uHi = hasUHi ? (w0 * uHi0 + w1 * uHi1) : infty;
            const value_type uLo = hasULo ? (w0 * uLo0 + w1 * uLo1) : -infty;
            if (!pruner.addPair(1.0, 0.0, uHi, hasUHi, -uLo, hasULo)) {
              staticInfeasible = true;
              failPos = ms.s;
              return false;
            }
          }
        }
        if (p.hasLinear()) {
          const Eigen::Index nr = p.G.rows();
          const value_type *fa0 = p.Fa.col(k).data(), *fa1 = p.Fa.col(k + 1).data();
          const value_type *fb0 = p.Fb.col(k).data(), *fb1 = p.Fb.col(k + 1).data();
          const value_type* fc0 = p.hasStaticFc() ? p.Fc.col(k).data() : nullptr;
          const value_type* fc1 = p.hasStaticFc() ? p.Fc.col(k + 1).data() : nullptr;
          const value_type *g0 = p.G.col(k).data(), *g1 = p.G.col(k + 1).data();
          auto interpRhs = [&](Eigen::Index r, bool& finiteOut, value_type& rhsOut) -> bool {
            if (!std::isfinite(g0[r]) || !std::isfinite(g1[r])) {
              if (g0[r] < 0.0 || g1[r] < 0.0) {
                staticInfeasible = true;
                failPos = ms.s;
                return false;
              }
              finiteOut = false;
              rhsOut = infty;
              return true;
            }
            const value_type r0 = scaledHeadroom(k0, g0[r], fc0 ? fc0[r] : 0.0);
            const value_type r1 = scaledHeadroom(k1, g1[r], fc1 ? fc1[r] : 0.0);
            finiteOut = true;
            rhsOut = w0 * r0 + w1 * r1;
            return true;
          };
          if (e.splitPaired || e.adjPaired) {
            const Eigen::Index half = nr / 2;
            for (Eigen::Index j = 0; j < half; ++j) {
              const Eigen::Index r1 = e.splitPaired ? j : (2 * j);
              const Eigen::Index r2 = e.splitPaired ? (j + half) : (2 * j + 1);
              bool hasHi = false, hasLo = false;
              value_type rhsHi = infty, rhsLo = infty;
              if (!interpRhs(r1, hasHi, rhsHi) || !interpRhs(r2, hasLo, rhsLo)) return false;
              if (!hasHi && !hasLo) continue;
              const value_type fa = w0 * fa0[r1] + w1 * fa1[r1];
              const value_type fb = w0 * fb0[r1] + w1 * fb1[r1];
              if (!pruner.addPair(fa, fb, rhsHi, hasHi, rhsLo, hasLo)) {
                staticInfeasible = true;
                failPos = ms.s;
                return false;
              }
            }
          } else {
            for (Eigen::Index r = 0; r < nr; ++r) {
              bool hasHi = false;
              value_type rhs = infty;
              if (!interpRhs(r, hasHi, rhs)) return false;
              if (!hasHi) continue;
              const value_type fa = w0 * fa0[r] + w1 * fa1[r];
              const value_type fb = w0 * fb0[r] + w1 * fb1[r];
              if (!pruner.addOne(fa, fb, rhs)) {
                staticInfeasible = true;
                failPos = ms.s;
                return false;
              }
            }
          }
        }
      }
    }

    Bounds2D b2;
    if (!pruner.pruneAndEmit(ms.cs, ms.b, ms.db, prob.xRef, ms.s, /*emitX=*/true,
                             /*fixedZeroX=*/false, pushLinearPair, pushLinearRow, b2))
      return false;
    if (boundsOut) (*boundsOut)[um] = b2;
    if (cache) {
      if (useLeftKnots) {
        cache->leftKnots[um].linP = RetryCache::recordSlice(cache->linPairArena, ctx.linPairs, lp0);
        cache->leftKnots[um].lin1 = RetryCache::recordSlice(cache->linOneArena, ctx.linOnes, l10);
      } else {
        cache->midSamples[um].linP =
            RetryCache::recordSlice(cache->linPairArena, ctx.linPairs, lp0);
        cache->midSamples[um].lin1 = RetryCache::recordSlice(cache->linOneArena, ctx.linOnes, l10);
        cache->midSamples[um].bounds = b2;
      }
    }
  }
  return true;
}

void TimeOptCore::addEndpointMonotonicityRows(BuildContext& ctx) {
  // Endpoint QuinticSpline monotonicity/domain rows on [g_0, g_1] and [g_{N-1}, g_N]:
  //   zeroEndA0:  0 <= a_1 <= (2/3) x_1 / d_0
  //  !zeroEndA0:  a_1 <= x_1 / d_0   (ensures QuinticSpline discriminant 5/12 x - a_1 d_0/3 > 0)
  // and symmetrically at g_{N-1}.
  RetryCache* cache = ctx.cache;
  if (ctx.reuseCache && cache) {
    RetryCache::emitSlice(cache->linOneArena, cache->epMonoL1, ctx.linOnes);
    return;
  }
  const std::size_t l10 = ctx.linOnes.size();
  const Problem& prob = ctx.prob;
  const Vector& g = m_data.gridpoints;
  const Eigen::Index N = m_N;
  if (ctx.epQuintic0) {
    const value_type d0 = m_deltas[0];
    const Eigen::Index cs = ctx.gridCol[1];
    const auto& b1 = ctx.gridB[1];
    const auto& db1 = ctx.gridDb[1];
    const value_type gammaMax = prob.zeroEndA0 ? kEndGammaMax : value_type(1.0);
    std::array<value_type, 4> aHi, aLo;
    for (int d = 0; d < 4; ++d) {
      const std::size_t ud = static_cast<std::size_t>(d);
      aHi[ud] = (0.5 * db1[ud] - (gammaMax / d0) * b1[ud]) * prob.xRef;
      aLo[ud] = -0.5 * db1[ud] * prob.xRef;
    }
    ctx.pushLinearRow(cs, aHi, 0.0, g[1]);
    if (prob.zeroEndA0) ctx.pushLinearRow(cs, aLo, 0.0, g[1]);
  }
  if (ctx.epQuinticN) {
    const value_type dLast = m_deltas[N - 1];
    const std::size_t idx = static_cast<std::size_t>(N - 1);
    const Eigen::Index cs = ctx.gridCol[idx];
    const auto& bE = ctx.gridB[idx];
    const auto& dbE = ctx.gridDb[idx];
    const value_type gammaMax = prob.zeroEndAN ? kEndGammaMax : value_type(1.0);
    std::array<value_type, 4> aHi, aLo;
    for (int d = 0; d < 4; ++d) {
      const std::size_t ud = static_cast<std::size_t>(d);
      aHi[ud] = (-0.5 * dbE[ud] - (gammaMax / dLast) * bE[ud]) * prob.xRef;
      aLo[ud] = 0.5 * dbE[ud] * prob.xRef;
    }
    ctx.pushLinearRow(cs, aHi, 0.0, g[N - 1]);
    if (prob.zeroEndAN) ctx.pushLinearRow(cs, aLo, 0.0, g[N - 1]);
  }
  if (cache) cache->epMonoL1 = RetryCache::recordSlice(cache->linOneArena, ctx.linOnes, l10);
}

void TimeOptCore::packLinearRows(BuildContext& ctx) {
  // Group paired and one-sided linear rows by colStart into contiguous SoA arrays.
  Problem& prob = ctx.prob;
  const Eigen::Index numGroups = ctx.nFree - 3;
  prob.nLinP = static_cast<Eigen::Index>(ctx.linPairs.size());
  prob.linPGroupBegin.assign(static_cast<std::size_t>(numGroups + 1), 0);
  for (const LinearPairRow& row : ctx.linPairs)
    ++prob.linPGroupBegin[static_cast<std::size_t>(row.colStart + 1)];
  for (Eigen::Index grp = 0; grp < numGroups; ++grp)
    prob.linPGroupBegin[static_cast<std::size_t>(grp + 1)] +=
        prob.linPGroupBegin[static_cast<std::size_t>(grp)];
  {
    std::vector<Eigen::Index> cursor(prob.linPGroupBegin.begin(), prob.linPGroupBegin.end() - 1);
    prob.linPCol.resize(static_cast<std::size_t>(prob.nLinP));
    for (int d = 0; d < 4; ++d) prob.linPA[d].resize(static_cast<std::size_t>(prob.nLinP));
    prob.linPRhsHi.resize(static_cast<std::size_t>(prob.nLinP));
    prob.linPRhsLo.resize(static_cast<std::size_t>(prob.nLinP));
    for (const LinearPairRow& row : ctx.linPairs) {
      const std::size_t dst =
          static_cast<std::size_t>(cursor[static_cast<std::size_t>(row.colStart)]++);
      prob.linPCol[dst] = static_cast<int32_t>(row.colStart);
      for (int d = 0; d < 4; ++d) prob.linPA[d][dst] = row.a[static_cast<std::size_t>(d)];
      prob.linPRhsHi[dst] = row.rhsHi;
      prob.linPRhsLo[dst] = row.rhsLo;
    }
  }

  prob.nLin1 = static_cast<Eigen::Index>(ctx.linOnes.size());
  prob.lin1GroupBegin.assign(static_cast<std::size_t>(numGroups + 1), 0);
  for (const LinearRow& row : ctx.linOnes)
    ++prob.lin1GroupBegin[static_cast<std::size_t>(row.colStart + 1)];
  for (Eigen::Index grp = 0; grp < numGroups; ++grp)
    prob.lin1GroupBegin[static_cast<std::size_t>(grp + 1)] +=
        prob.lin1GroupBegin[static_cast<std::size_t>(grp)];
  {
    std::vector<Eigen::Index> cursor(prob.lin1GroupBegin.begin(), prob.lin1GroupBegin.end() - 1);
    prob.lin1Col.resize(static_cast<std::size_t>(prob.nLin1));
    for (int d = 0; d < 4; ++d) prob.lin1A[d].resize(static_cast<std::size_t>(prob.nLin1));
    prob.lin1Rhs.resize(static_cast<std::size_t>(prob.nLin1));
    for (const LinearRow& row : ctx.linOnes) {
      const std::size_t dst =
          static_cast<std::size_t>(cursor[static_cast<std::size_t>(row.colStart)]++);
      prob.lin1Col[dst] = static_cast<int32_t>(row.colStart);
      for (int d = 0; d < 4; ++d) prob.lin1A[d][dst] = row.a[static_cast<std::size_t>(d)];
      prob.lin1Rhs[dst] = row.rhs;
    }
  }
}

bool TimeOptCore::addThirdOrderAtPoint(BuildContext& ctx, Eigen::Index k, value_type s,
                                       Eigen::Index cs, const std::array<value_type, 4>& b,
                                       const std::array<value_type, 4>& db,
                                       const std::array<value_type, 4>& ddb, const Vector& dq,
                                       const Vector& ddq, const Vector& dddq, std::size_t boundsIdx,
                                       bool fromMidBounds, int sideFlag) {
  const Vector& g = m_data.gridpoints;
  const Eigen::Index dof = m_path->dof();
  const value_type xRef32 = ctx.xRef32;
  const value_type xRef12 = ctx.xRef12;
  const value_type modelTight = ctx.modelTight;
  bool& staticInfeasible = ctx.staticInfeasible;
  value_type& failPos = ctx.failPos;
  auto& stagedSamples = ctx.stagedSamples;
  auto& stagedPairs = ctx.stagedPairs;
  auto& stagedOnes = ctx.stagedOnes;
  Vector& jLo = ctx.jLo;
  Vector& jHi = ctx.jHi;
  Vector& jtLo = ctx.jtLo;
  Vector& jtHi = ctx.jtHi;
  auto& jerkOrder = ctx.jerkOrder;
  auto& jerkCerts = ctx.jerkCerts;
  auto& jerkScore = ctx.jerkScore;
  const auto& boundsVec = fromMidBounds ? ctx.midBounds : ctx.gridBounds;
  const Bounds2D b2 = boundsIdx < boundsVec.size() ? boundsVec[boundsIdx] : Bounds2D{};
  auto addNlPair = [&](const std::array<value_type, 4>& pRaw, value_type eRaw, value_type rhsHiRaw,
                       bool hasHi, value_type rhsLoRaw, bool hasLo, value_type pos) {
    return ctx.pushNlPair(pRaw, eRaw, rhsHiRaw, hasHi, rhsLoRaw, hasLo, pos);
  };

  const std::size_t pairBegin = stagedPairs.size();
  const std::size_t oneBegin = stagedOnes.size();

  // 1. JointJerk constraints (combined tightly across all JointJerk constraints) with exact
  //    3D dominated-joint pruning certified against already-kept dominant joints and 2D
  //    (M0, M1) bounds.
  if (!m_jointJerkConstraints.empty()) {
    jLo.setConstant(-infty);
    jHi.setConstant(infty);
    for (std::size_t c : m_jointJerkConstraints) {
      const auto& jc = static_cast<const constraint::JointJerk&>(*m_constraints[c]);
      const value_type kappa =
          (sideFlag == 0   ? limitScale(c, k)
           : sideFlag == 1 ? limitScale(c, k + 1)
                           : std::min(limitScale(c, k), limitScale(c, k + 1))) *
          modelTight;
      jc.limitsInto(s, jtLo, jtHi);
      for (Eigen::Index j = 0; j < dof; ++j) {
        jLo[j] = std::max(jLo[j], jtLo[j] < 0 ? kappa * jtLo[j] : jtLo[j]);
        jHi[j] = std::min(jHi[j], jtHi[j] > 0 ? kappa * jtHi[j] : jtHi[j]);
      }
    }

    const bool canPrune3D = std::isfinite(b2.M0) && std::isfinite(b2.M1);
    jerkOrder.clear();
    jerkCerts.clear();
    for (Eigen::Index j = 0; j < dof; ++j) {
      const bool straddling =
          std::isfinite(jLo[j]) && std::isfinite(jHi[j]) && jLo[j] < 0.0 && jHi[j] > 0.0;
      if (!canPrune3D || !straddling) {
        const value_type cA = 0.5 * dq[j] * xRef32;
        const value_type cB = 1.5 * ddq[j] * xRef32;
        const value_type cC = dddq[j] * xRef32;
        std::array<value_type, 4> p;
        for (int d = 0; d < 4; ++d) {
          const std::size_t ud = static_cast<std::size_t>(d);
          p[ud] = cA * ddb[ud] + cB * db[ud] + cC * b[ud];
        }
        if (!addNlPair(p, 0.0, jHi[j], std::isfinite(jHi[j]), -jLo[j], std::isfinite(jLo[j]), s))
          return false;
      } else {
        jerkScore[static_cast<std::size_t>(j)] = std::abs(dq[j]) / std::min(jHi[j], -jLo[j]);
        jerkOrder.push_back(j);
      }
    }
    if (!jerkOrder.empty()) {
      std::sort(jerkOrder.begin(), jerkOrder.end(), [&](Eigen::Index a, Eigen::Index bIdx) {
        return jerkScore[static_cast<std::size_t>(a)] > jerkScore[static_cast<std::size_t>(bIdx)];
      });
      constexpr value_type kCertMargin = 0.98;
      for (Eigen::Index j : jerkOrder) {
        bool needHi = true, needLo = true;
        const value_type q1 = dq[j], q2 = ddq[j], q3 = dddq[j];
        if (q1 == 0.0) {
          const value_type hiBnd = std::abs(q2) * b2.M1 + std::max<value_type>(q3, 0.0) * b2.M0;
          const value_type loBnd = -std::abs(q2) * b2.M1 + std::min<value_type>(q3, 0.0) * b2.M0;
          if (hiBnd <= kCertMargin * jHi[j]) needHi = false;
          if (loBnd >= kCertMargin * jLo[j]) needLo = false;
        } else {
          for (Eigen::Index ci : jerkCerts) {
            const value_type lam = q1 / dq[ci];
            const value_type dbC = q2 - lam * ddq[ci];
            const value_type dcC = q3 - lam * dddq[ci];
            const value_type tHiC = lam >= 0.0 ? (lam * jHi[ci]) : (lam * jLo[ci]);
            const value_type tLoC = lam >= 0.0 ? (lam * jLo[ci]) : (lam * jHi[ci]);
            const value_type m1Term = std::abs(dbC) * b2.M1;
            const value_type hiBnd = tHiC + m1Term + std::max<value_type>(dcC, 0.0) * b2.M0;
            const value_type loBnd = tLoC - m1Term + std::min<value_type>(dcC, 0.0) * b2.M0;
            if (needHi && hiBnd <= kCertMargin * jHi[j]) needHi = false;
            if (needLo && loBnd >= kCertMargin * jLo[j]) needLo = false;
            if (!needHi && !needLo) break;
          }
        }
        if (needHi || needLo) {
          const value_type cA = 0.5 * q1 * xRef32;
          const value_type cB = 1.5 * q2 * xRef32;
          const value_type cC = q3 * xRef32;
          std::array<value_type, 4> p;
          for (int d = 0; d < 4; ++d) {
            const std::size_t ud = static_cast<std::size_t>(d);
            p[ud] = cA * ddb[ud] + cB * db[ud] + cC * b[ud];
          }
          if (!addNlPair(p, 0.0, jHi[j], needHi, -jLo[j], needLo, s)) return false;
        }
        if (needHi && needLo && q1 != 0.0) jerkCerts.push_back(j);
      }
    }
  }

  // 2. Surrogate-backed general third-order constraints (TorqueCurve rate, ToolCurve jerk).
  for (std::size_t c : m_generalThirdOrderConstraints) {
    const value_type kappa = (sideFlag == 0   ? limitScale(c, k)
                              : sideFlag == 1 ? limitScale(c, k + 1)
                                              : std::min(limitScale(c, k), limitScale(c, k + 1))) *
                             modelTight;
    if (onTorqueRate(c)) {
      const detail::TorqueCurve& tc = *m_torqueCurve;
      const auto loc = tc.locate(k, s - g[k]);
      for (std::size_t blk = 0; blk < tc.numBlocks(); ++blk) {
        detail::TorqueCurve::RateCoefficients rc;
        tc.evalBlock(loc, blk, nullptr, nullptr, &rc, nullptr);
        const auto& lim = tc.rateLimits(k, blk);
        const Eigen::Index nb = tc.blockCount(blk);
        for (Eigen::Index j = 0; j < nb; ++j) {
          const value_type cA = 0.5 * rc.a[j] * xRef32;
          const value_type cB = 0.5 * rc.p[j] * xRef32;
          const value_type cC = rc.q[j] * xRef32;
          std::array<value_type, 4> p;
          for (int d = 0; d < 4; ++d) {
            const std::size_t ud = static_cast<std::size_t>(d);
            p[ud] = cA * ddb[ud] + cB * db[ud] + cC * b[ud];
          }
          const bool hasHi = (lim.hiMask & (1u << j)) != 0;
          const bool hasLo = (lim.loMask & (1u << j)) != 0;
          if (!addNlPair(p, rc.r[j] * xRef12, hasHi ? kappa * lim.upper[j] : infty, hasHi,
                         hasLo ? kappa * (-lim.lower[j]) : infty, hasLo, s))
            return false;
        }
      }
    } else if (onToolCurve(c)) {
      const detail::ToolCurve& curve = *m_toolCurves->find(c);
      detail::ToolCurve::Point pt;
      curve.eval(k, s - g[k], pt);
      if (m_toolCurves->isBox(c)) {
        const auto* box = curve.box(detail::ToolCurve::kJerk);
        Eigen::Vector3d lo3, hi3;
        const Eigen::Index m = box->count();
        box->limitsInto(s, lo3.head(m), hi3.head(m));
        for (Eigen::Index j = 0; j < m; ++j) {
          const value_type cA = 0.5 * pt.d1[j] * xRef32;
          const value_type cB = 1.5 * pt.d2[j] * xRef32;
          const value_type cC = pt.d3[j] * xRef32;
          std::array<value_type, 4> p;
          for (int d = 0; d < 4; ++d) {
            const std::size_t ud = static_cast<std::size_t>(d);
            p[ud] = cA * ddb[ud] + cB * db[ud] + cC * b[ud];
          }
          if (!addNlPair(p, 0.0, hi3[j] > 0 ? kappa * hi3[j] : hi3[j], std::isfinite(hi3[j]),
                         lo3[j] < 0 ? kappa * (-lo3[j]) : -lo3[j], std::isfinite(lo3[j]), s))
            return false;
        }
      } else if (curve.jerk()) {
        const value_type lim = kappa * curve.jerk()->limitAt(s);
        if (std::isfinite(lim)) {
          const auto& poly = detail::ToolCurve::unitPolyhedron3D();
          const value_type rhs = lim * poly.radius;
          for (Eigen::Index f = 0; f < poly.normals.rows(); ++f) {
            const Eigen::Vector3d nrm = poly.normals.row(f).transpose();
            const value_type fa = nrm.dot(pt.d1), fb = 3.0 * nrm.dot(pt.d2), fc = nrm.dot(pt.d3);
            const value_type cA = 0.5 * fa * xRef32;
            const value_type cB = 0.5 * fb * xRef32;
            const value_type cC = fc * xRef32;
            std::array<value_type, 4> p;
            for (int d = 0; d < 4; ++d) {
              const std::size_t ud = static_cast<std::size_t>(d);
              p[ud] = cA * ddb[ud] + cB * db[ud] + cC * b[ud];
            }
            // unitPolyhedron3D() stores one normal per antipodal pair -> enforce both +/- sides.
            if (!addNlPair(p, 0.0, rhs, true, rhs, true, s)) return false;
          }
        }
      }
    }
  }

  // 3. Non-curve general third-order constraints (exact at interval ends, linearly interpolated
  // between 2*k and 2*k+1 at extra/near-end interior samples, skipping default midpoints).
  if (!m_thirdOrderParams.empty() && sideFlag >= -1) {
    const bool atEnd = (sideFlag == 0 || sideFlag == 1);
    const std::size_t i0 = static_cast<std::size_t>(2 * k), i1 = i0 + 1;
    const value_type lam =
        atEnd ? static_cast<value_type>(sideFlag)
              : std::clamp((s - g[k]) / m_deltas[k], value_type(0.0), value_type(1.0));
    const value_type w0 = 1.0 - lam, w1 = lam;
    for (const ThirdOrderParams& tp : m_thirdOrderParams) {
      const value_type k0 = limitScale(tp.cid, k) * modelTight;
      const value_type k1 = limitScale(tp.cid, k + 1) * modelTight;
      const Vector &Fa0 = tp.Fa[i0], &Fb0 = tp.Fb[i0], &Fc0 = tp.Fc[i0], &Fe0 = tp.Fe[i0],
                   &Fd0 = tp.Fd[i0], &G0 = tp.G[i0];
      const Vector &Fa1 = tp.Fa[i1], &Fb1 = tp.Fb[i1], &Fc1 = tp.Fc[i1], &Fe1 = tp.Fe[i1],
                   &Fd1 = tp.Fd[i1], &G1 = tp.G[i1];
      const Eigen::Index nr = G0.size();
      const Eigen::Index half = nr / 2;
      bool splitPaired = (nr >= 2 && (nr % 2 == 0));
      if (splitPaired) {
        auto checkHalf = [&](const Vector& Fa, const Vector& Fb, const Vector& Fc,
                             const Vector& Fe) {
          for (Eigen::Index r = 0; r < half; ++r)
            if (Fa[r] != -Fa[r + half] || Fb[r] != -Fb[r + half] || Fc[r] != -Fc[r + half] ||
                Fe[r] != -Fe[r + half])
              return false;
          return true;
        };
        if (atEnd) {
          const std::size_t idx = sideFlag == 0 ? i0 : i1;
          splitPaired = checkHalf(tp.Fa[idx], tp.Fb[idx], tp.Fc[idx], tp.Fe[idx]);
        } else {
          splitPaired = checkHalf(Fa0, Fb0, Fc0, Fe0) && checkHalf(Fa1, Fb1, Fc1, Fe1);
        }
      }
      auto evalRow = [&](Eigen::Index r, value_type& fa, value_type& fb, value_type& fc,
                         value_type& fe, value_type& rhs, bool& finiteOut) -> bool {
        if (atEnd) {
          const std::size_t idx = sideFlag == 0 ? i0 : i1;
          const value_type gv = tp.G[idx][r];
          if (!std::isfinite(gv)) {
            if (gv < 0.0) {
              staticInfeasible = true;
              failPos = s;
              return false;
            }
            finiteOut = false;
            rhs = infty;
            return true;
          }
          fa = tp.Fa[idx][r];
          fb = tp.Fb[idx][r];
          fc = tp.Fc[idx][r];
          fe = tp.Fe[idx][r];
          rhs = scaledHeadroom(sideFlag == 0 ? k0 : k1, gv, tp.Fd[idx][r]);
          finiteOut = true;
          return true;
        }
        if (!std::isfinite(G0[r]) || !std::isfinite(G1[r])) {
          if (G0[r] < 0.0 || G1[r] < 0.0) {
            staticInfeasible = true;
            failPos = s;
            return false;
          }
          finiteOut = false;
          rhs = infty;
          return true;
        }
        fa = w0 * Fa0[r] + w1 * Fa1[r];
        fb = w0 * Fb0[r] + w1 * Fb1[r];
        fc = w0 * Fc0[r] + w1 * Fc1[r];
        fe = w0 * Fe0[r] + w1 * Fe1[r];
        rhs = w0 * scaledHeadroom(k0, G0[r], Fd0[r]) + w1 * scaledHeadroom(k1, G1[r], Fd1[r]);
        finiteOut = true;
        return true;
      };
      if (splitPaired) {
        for (Eigen::Index r = 0; r < half; ++r) {
          value_type fa = 0, fb = 0, fc = 0, fe = 0, rhsHi = infty, rhsLo = infty;
          value_type faDummy = 0, fbDummy = 0, fcDummy = 0, feDummy = 0;
          bool hasHi = false, hasLo = false;
          if (!evalRow(r, fa, fb, fc, fe, rhsHi, hasHi) ||
              !evalRow(r + half, faDummy, fbDummy, fcDummy, feDummy, rhsLo, hasLo))
            return false;
          if (!hasHi && !hasLo) continue;
          if (!hasHi) {
            fa = -faDummy;
            fb = -fbDummy;
            fc = -fcDummy;
            fe = -feDummy;
          }
          const value_type cA = 0.5 * fa * xRef32;
          const value_type cB = 0.5 * fb * xRef32;
          const value_type cC = fc * xRef32;
          std::array<value_type, 4> p;
          for (int d = 0; d < 4; ++d) {
            const std::size_t ud = static_cast<std::size_t>(d);
            p[ud] = cA * ddb[ud] + cB * db[ud] + cC * b[ud];
          }
          if (!addNlPair(p, fe * xRef12, rhsHi, hasHi, rhsLo, hasLo, s)) return false;
        }
      } else {
        for (Eigen::Index r = 0; r < nr; ++r) {
          value_type fa = 0, fb = 0, fc = 0, fe = 0, rhs = infty;
          bool hasHi = false;
          if (!evalRow(r, fa, fb, fc, fe, rhs, hasHi)) return false;
          if (!hasHi) continue;
          const value_type cA = 0.5 * fa * xRef32;
          const value_type cB = 0.5 * fb * xRef32;
          const value_type cC = fc * xRef32;
          std::array<value_type, 4> p;
          for (int d = 0; d < 4; ++d) {
            const std::size_t ud = static_cast<std::size_t>(d);
            p[ud] = cA * ddb[ud] + cB * db[ud] + cC * b[ud];
          }
          if (!addNlPair(p, fe * xRef12, rhs, true, infty, false, s)) return false;
        }
      }
    }
  }

  if (stagedPairs.size() > pairBegin || stagedOnes.size() > oneBegin)
    stagedSamples.push_back({cs, b, pairBegin, stagedPairs.size(), oneBegin, stagedOnes.size()});
  return true;
}

void TimeOptCore::packNonlinearRows(BuildContext& ctx) {
  Problem& prob = ctx.prob;
  const Eigen::Index numGroups = ctx.nFree - 3;
  const auto& stagedSamples = ctx.stagedSamples;
  const auto& stagedPairs = ctx.stagedPairs;
  const auto& stagedOnes = ctx.stagedOnes;

  prob.nNlSmp = static_cast<Eigen::Index>(stagedSamples.size());
  prob.nNlP = static_cast<Eigen::Index>(stagedPairs.size());
  prob.nNl1 = static_cast<Eigen::Index>(stagedOnes.size());
  for (const StagedNlSample& st : stagedSamples) {
    const std::size_t gIdx = static_cast<std::size_t>(st.colStart + 1);
    ++prob.nlSmpGroupBegin[gIdx];
    prob.nlPGroupBegin[gIdx] += static_cast<Eigen::Index>(st.pairEnd - st.pairBegin);
    prob.nl1GroupBegin[gIdx] += static_cast<Eigen::Index>(st.oneEnd - st.oneBegin);
  }
  for (Eigen::Index grp = 0; grp < numGroups; ++grp) {
    const std::size_t u = static_cast<std::size_t>(grp);
    prob.nlSmpGroupBegin[u + 1] += prob.nlSmpGroupBegin[u];
    prob.nlPGroupBegin[u + 1] += prob.nlPGroupBegin[u];
    prob.nl1GroupBegin[u + 1] += prob.nl1GroupBegin[u];
  }
  prob.nlSmpCol.resize(static_cast<std::size_t>(prob.nNlSmp));
  prob.nlPCol.resize(static_cast<std::size_t>(prob.nNlP));
  prob.nlPSmp.resize(static_cast<std::size_t>(prob.nNlP));
  prob.nl1Col.resize(static_cast<std::size_t>(prob.nNl1));
  prob.nl1Smp.resize(static_cast<std::size_t>(prob.nNl1));
  for (int d = 0; d < 4; ++d) {
    prob.nlSmpB[d].resize(static_cast<std::size_t>(prob.nNlSmp));
    prob.nlPB[d].resize(static_cast<std::size_t>(prob.nNlP));
    prob.nlPP[d].resize(static_cast<std::size_t>(prob.nNlP));
    prob.nl1B[d].resize(static_cast<std::size_t>(prob.nNl1));
    prob.nl1P[d].resize(static_cast<std::size_t>(prob.nNl1));
  }
  prob.nlSmpPBegin.resize(static_cast<std::size_t>(prob.nNlSmp));
  prob.nlSmpPEnd.resize(static_cast<std::size_t>(prob.nNlSmp));
  prob.nlSmp1Begin.resize(static_cast<std::size_t>(prob.nNlSmp));
  prob.nlSmp1End.resize(static_cast<std::size_t>(prob.nNlSmp));
  prob.nlPE.resize(static_cast<std::size_t>(prob.nNlP));
  prob.nlPRhsHi.resize(static_cast<std::size_t>(prob.nNlP));
  prob.nlPRhsLo.resize(static_cast<std::size_t>(prob.nNlP));
  prob.nl1E.resize(static_cast<std::size_t>(prob.nNl1));
  prob.nl1Rhs.resize(static_cast<std::size_t>(prob.nNl1));
  prob.nl1Sign.resize(static_cast<std::size_t>(prob.nNl1));

  std::vector<Eigen::Index> smpCur(prob.nlSmpGroupBegin.begin(), prob.nlSmpGroupBegin.end() - 1);
  std::vector<Eigen::Index> pCur(prob.nlPGroupBegin.begin(), prob.nlPGroupBegin.end() - 1);
  std::vector<Eigen::Index> oCur(prob.nl1GroupBegin.begin(), prob.nl1GroupBegin.end() - 1);
  for (const StagedNlSample& st : stagedSamples) {
    const std::size_t gIdx = static_cast<std::size_t>(st.colStart);
    const int32_t col32 = static_cast<int32_t>(st.colStart);
    const std::size_t sDst = static_cast<std::size_t>(smpCur[gIdx]++);
    const int32_t smp32 = static_cast<int32_t>(sDst);
    prob.nlSmpCol[sDst] = col32;
    for (int d = 0; d < 4; ++d) prob.nlSmpB[d][sDst] = st.b[static_cast<std::size_t>(d)];
    const Eigen::Index pDst0 = pCur[gIdx];
    for (std::size_t idx = st.pairBegin; idx < st.pairEnd; ++idx) {
      const std::size_t pDst = static_cast<std::size_t>(pCur[gIdx]++);
      const StagedNlPair& pr = stagedPairs[idx];
      prob.nlPCol[pDst] = col32;
      prob.nlPSmp[pDst] = smp32;
      for (int d = 0; d < 4; ++d) {
        prob.nlPB[d][pDst] = st.b[static_cast<std::size_t>(d)];
        prob.nlPP[d][pDst] = pr.p[static_cast<std::size_t>(d)];
      }
      prob.nlPE[pDst] = pr.e;
      prob.nlPRhsHi[pDst] = pr.rhsHi;
      prob.nlPRhsLo[pDst] = pr.rhsLo;
    }
    prob.nlSmpPBegin[sDst] = pDst0;
    prob.nlSmpPEnd[sDst] = pCur[gIdx];
    const Eigen::Index oDst0 = oCur[gIdx];
    for (std::size_t idx = st.oneBegin; idx < st.oneEnd; ++idx) {
      const std::size_t oDst = static_cast<std::size_t>(oCur[gIdx]++);
      const StagedNlOne& one = stagedOnes[idx];
      prob.nl1Col[oDst] = col32;
      prob.nl1Smp[oDst] = smp32;
      for (int d = 0; d < 4; ++d) {
        prob.nl1B[d][oDst] = st.b[static_cast<std::size_t>(d)];
        prob.nl1P[d][oDst] = one.p[static_cast<std::size_t>(d)];
      }
      prob.nl1E[oDst] = one.e;
      prob.nl1Rhs[oDst] = one.rhs;
      prob.nl1Sign[oDst] = one.sign;
    }
    prob.nlSmp1Begin[sDst] = oDst0;
    prob.nlSmp1End[sDst] = oCur[gIdx];
  }
}

bool TimeOptCore::addEndpointQuinticConstraints(BuildContext& ctx, bool isStart) {
  Problem& prob = ctx.prob;
  const Vector& g = m_data.gridpoints;
  const Eigen::Index N = m_N;
  const Eigen::Index dof = m_path->dof();
  const value_type xRef32 = ctx.xRef32;
  const value_type xRef12 = ctx.xRef12;
  const value_type modelTight = ctx.modelTight;
  bool& staticInfeasible = ctx.staticInfeasible;
  value_type& failPos = ctx.failPos;
  Vector& jLo = ctx.jLo;
  Vector& jHi = ctx.jHi;

  const Eigen::Index k = isStart ? 0 : (N - 1);
  const Eigen::Index knotIdx = isStart ? 1 : (N - 1);
  const std::size_t uKnot = static_cast<std::size_t>(knotIdx);
  const bool zeroA0 = isStart ? prob.zeroEndA0 : prob.zeroEndAN;
  const value_type D = m_deltas[k];
  const Eigen::Index cs = ctx.gridCol[uKnot];
  std::array<value_type, 4> bx, ba;
  const value_type aSign = isStart ? 0.5 : -0.5;
  for (int d = 0; d < 4; ++d) {
    const std::size_t ud = static_cast<std::size_t>(d);
    bx[ud] = ctx.gridB[uKnot][ud] * prob.xRef;
    ba[ud] = aSign * ctx.gridDb[uKnot][ud] * prob.xRef;
  }

  // Time fractions theta from the rest end (0 = rest end, 1 = interior knot), plus any
  // violation fractions reported by limit enforcement on interval k.
  std::vector<value_type> thetas = ctx.thirdOrder
                                       ? std::vector<value_type>{0.0, 0.35, 0.5, 0.675, 1.0}
                                       : std::vector<value_type>{0.0, 0.5};
  const std::size_t uk = static_cast<std::size_t>(k);
  for (value_type frac : m_extraFractions[uk]) {
    const value_type th = isStart ? frac : (1.0 - frac);
    if (th > kSampleSpacing && th < 1.0 - kSampleSpacing) thetas.push_back(th);
  }
  for (value_type th : thetas)
    if (th > 0.0 && th < 1.0) m_sampledFractions[uk].push_back(isStart ? th : (1.0 - th));
  const std::size_t nTh = thetas.size();
  Vector sV(static_cast<Eigen::Index>(nTh));
  for (std::size_t ti = 0; ti < nTh; ++ti) {
    const value_type th = thetas[ti];
    if (th <= 0.0) {
      sV[static_cast<Eigen::Index>(ti)] =
          isStart ? (g[0] + detail::kOneSidedOffset * D) : (g[N] - detail::kOneSidedOffset * D);
    } else if (th >= 1.0) {
      sV[static_cast<Eigen::Index>(ti)] =
          isStart ? (g[1] - detail::kOneSidedOffset * D) : (g[N - 1] + detail::kOneSidedOffset * D);
    } else {
      const value_type th2 = th * th;
      const value_type sFrac = zeroA0 ? (th2 * th * (1.5 - 0.5 * th)) : th2;
      sV[static_cast<Eigen::Index>(ti)] = isStart ? (g[0] + sFrac * D) : (g[N] - sFrac * D);
    }
  }
  const Vectors dqs = m_path->eval(sV, 1);
  const Vectors ddqs = m_path->eval(sV, 2);
  const Vectors dddqs = ctx.thirdOrder ? m_path->eval(sV, 3) : Vectors();
  const value_type sddSign = isStart ? 1.0 : -1.0;

  auto pushEp2nd = [&](value_type Fa, value_type Fb, value_type rhs, value_type pos) -> bool {
    if (!std::isfinite(rhs)) {
      if (rhs < 0.0) {
        staticInfeasible = true;
        failPos = pos;
        return false;
      }
      return true;
    }
    const value_type mag = std::abs(Fa) * (prob.xRef / D) + std::abs(Fb) * prob.xRef;
    if (!(mag > 0.0)) {
      if (rhs < -detail::kRelativeZero * std::max<value_type>(1.0, std::abs(rhs))) {
        staticInfeasible = true;
        failPos = pos;
        return false;
      }
      return true;
    }
    const value_type scale = std::max({std::abs(rhs), mag, value_type(1e-300)});
    const value_type invScale = 1.0 / scale;
    prob.epRows.push_back({true, sddSign * Fa * invScale, Fb * invScale, 0.0, 0.0, rhs * invScale});
    ++prob.nEp;
    return true;
  };

  auto pushEp3rd = [&](value_type Fa, value_type Fb, value_type Fc, value_type Fe, value_type rhs,
                       value_type pos) -> bool {
    if (!std::isfinite(rhs)) {
      if (rhs < 0.0) {
        staticInfeasible = true;
        failPos = pos;
        return false;
      }
      return true;
    }
    const value_type mag = std::abs(Fa) * (xRef32 / (D * D)) + std::abs(Fb) * (xRef32 / D) +
                           std::abs(Fc) * xRef32 + std::abs(Fe) * xRef12;
    if (!(mag > 0.0)) {
      if (rhs < -detail::kRelativeZero * std::max<value_type>(1.0, std::abs(rhs))) {
        staticInfeasible = true;
        failPos = pos;
        return false;
      }
      return true;
    }
    const value_type scale = std::max({std::abs(rhs), mag, value_type(1e-300)});
    const value_type invScale = 1.0 / scale;
    prob.epRows.push_back({false, Fa * invScale, sddSign * Fb * invScale, Fc * invScale,
                           Fe * invScale, rhs * invScale});
    ++prob.nEp;
    return true;
  };

  Vector tLo(dof), tHi(dof);
  for (std::size_t ti = 0; ti < nTh; ++ti) {
    const value_type th = thetas[ti];
    const value_type sp = sV[static_cast<Eigen::Index>(ti)];
    const std::size_t rowBegin = prob.epRows.size();

    const value_type lam = std::clamp((sp - g[k]) / D, value_type(0.0), value_type(1.0));
    const value_type w0 = 1.0 - lam, w1 = lam;

    // 2nd-order QuinticSpline constraints at interior time fractions (and at th == 0 when
    // !zeroA0 so a_0 = x/(2D) respects acceleration/torque/tool limits at the rest end).
    if ((th > 0.0 && th < 1.0) || (!zeroA0 && th == 0.0)) {
      value_type epXHi = infty;
      for (std::size_t c = 0; c < m_constraints.size(); ++c) {
        const LinearConstraint& lc = *m_constraints[c];
        if (lc.order() != 2) continue;
        const value_type ks0 = limitScale(c, k), ks1 = limitScale(c, k + 1);
        const value_type kappa = std::min(ks0, ks1) * modelTight;
        if (const auto* vel = detail::exactCast<constraint::JointVelocity>(lc)) {
          if (th > 0.0 && th < 1.0) {
            vel->limitsInto(sp, tLo, tHi);
            const Bound xb = detail::ConstraintAccess::velocityBound(dqs[ti], tLo, tHi);
            if (std::isfinite(xb[1])) {
              const value_type ks = std::min(ks0, ks1);
              epXHi = std::min(epXHi, ks * ks * xb[1]);
            }
          }
        } else if (const auto* acc = detail::exactCast<constraint::JointAcceleration>(lc)) {
          acc->limitsInto(sp, tLo, tHi);
          for (Eigen::Index j = 0; j < dof; ++j) {
            const value_type fa = dqs[ti][j], fb = ddqs[ti][j];
            if (std::isfinite(tHi[j]))
              if (!pushEp2nd(fa, fb, tHi[j] > 0.0 ? kappa * tHi[j] : tHi[j], sp)) return false;
            if (std::isfinite(tLo[j]))
              if (!pushEp2nd(-fa, -fb, tLo[j] < 0.0 ? kappa * (-tLo[j]) : -tLo[j], sp))
                return false;
          }
        } else if (m_torqueCurve && m_torqueCurve->ready() && m_torqueCurve->constraintId() == c) {
          const detail::TorqueCurve& tc = *m_torqueCurve;
          const auto loc = tc.locate(k, sp - g[k]);
          for (std::size_t blk = 0; blk < tc.numBlocks(); ++blk) {
            detail::TorqueCurve::Coefficients coef;
            tc.evalBlock(loc, blk, &coef, nullptr);
            const auto& lim = tc.limits(k, blk);
            const Eigen::Index nb = tc.blockCount(blk);
            for (Eigen::Index j = 0; j < nb; ++j) {
              if (lim.hiMask & (1u << j)) {
                const value_type rhs = scaledHeadroom(kappa, lim.upper[j], coef.c[j]);
                if (!pushEp2nd(coef.a[j], coef.b[j], rhs, sp)) return false;
              }
              if (lim.loMask & (1u << j)) {
                const value_type rhs = scaledHeadroom(kappa, -lim.lower[j], -coef.c[j]);
                if (!pushEp2nd(-coef.a[j], -coef.b[j], rhs, sp)) return false;
              }
            }
          }
        } else if (m_toolCurves && m_toolCurves->find(c) &&
                   m_toolCurves->quantity(c) == detail::ToolCurve::kVelocity) {
          if (th > 0.0 && th < 1.0) {
            const detail::ToolCurve& curve = *m_toolCurves->find(c);
            detail::ToolCurve::Point pt;
            curve.eval(k, sp - g[k], pt);
            const value_type ks = std::min(ks0, ks1);
            if (m_toolCurves->isBox(c)) {
              const auto* box = curve.box(detail::ToolCurve::kVelocity);
              Eigen::Vector3d lo3, hi3;
              const Eigen::Index mc = box->count();
              box->limitsInto(sp, lo3.head(mc), hi3.head(mc));
              for (Eigen::Index j = 0; j < mc; ++j) {
                const value_type v = pt.d1[j];
                if (v > 0.0 && std::isfinite(hi3[j])) {
                  const value_type lim = hi3[j] > 0.0 ? ks * hi3[j] : hi3[j];
                  if (lim <= 0.0) {
                    staticInfeasible = true;
                    failPos = sp;
                    return false;
                  }
                  const value_type ratio = lim / v;
                  epXHi = std::min(epXHi, ratio * ratio);
                } else if (v < 0.0 && std::isfinite(lo3[j])) {
                  const value_type lim = lo3[j] < 0.0 ? ks * (-lo3[j]) : -lo3[j];
                  if (lim <= 0.0) {
                    staticInfeasible = true;
                    failPos = sp;
                    return false;
                  }
                  const value_type ratio = lim / (-v);
                  epXHi = std::min(epXHi, ratio * ratio);
                }
              }
            } else if (curve.velocity()) {
              const value_type lim = ks * curve.velocity()->limitAt(sp);
              const value_type nrm2 = pt.d1.squaredNorm();
              if (std::isfinite(lim) && nrm2 > 0.0) epXHi = std::min(epXHi, (lim * lim) / nrm2);
            }
          }
        } else if (m_toolCurves && m_toolCurves->find(c) &&
                   m_toolCurves->quantity(c) == detail::ToolCurve::kAcceleration) {
          const detail::ToolCurve& curve = *m_toolCurves->find(c);
          detail::ToolCurve::Point pt;
          curve.eval(k, sp - g[k], pt);
          if (m_toolCurves->isBox(c)) {
            const auto* box = curve.box(detail::ToolCurve::kAcceleration);
            Eigen::Vector3d lo3, hi3;
            const Eigen::Index mc = box->count();
            box->limitsInto(sp, lo3.head(mc), hi3.head(mc));
            for (Eigen::Index j = 0; j < mc; ++j) {
              if (std::isfinite(hi3[j]))
                if (!pushEp2nd(pt.d1[j], pt.d2[j], hi3[j] > 0.0 ? kappa * hi3[j] : hi3[j], sp))
                  return false;
              if (std::isfinite(lo3[j]))
                if (!pushEp2nd(-pt.d1[j], -pt.d2[j], lo3[j] < 0.0 ? kappa * (-lo3[j]) : -lo3[j],
                               sp))
                  return false;
            }
          } else if (curve.acceleration()) {
            const value_type lim = kappa * curve.acceleration()->limitAt(sp);
            if (std::isfinite(lim)) {
              const value_type n1 = pt.d1.norm(), n2 = pt.d2.norm();
              const value_type nMax = std::max(n1, n2);
              if (nMax > 0.0) {
                const Eigen::Vector3d e1 = (n1 >= n2 ? pt.d1 : pt.d2) / nMax;
                Eigen::Vector3d perp = (n1 >= n2 ? pt.d2 : pt.d1);
                perp -= perp.dot(e1) * e1;
                const value_type nPerp = perp.norm();
                if (nPerp <= 1e-14 * nMax) {
                  const value_type fa = e1.dot(pt.d1), fb = e1.dot(pt.d2);
                  if (!pushEp2nd(fa, fb, lim, sp)) return false;
                  if (!pushEp2nd(-fa, -fb, lim, sp)) return false;
                } else {
                  const Eigen::Vector3d e2 = perp / nPerp;
                  const auto& poly = detail::ToolCurve::unitPolygon2D();
                  const value_type rhs = lim * poly.radius;
                  const value_type d1e1 = e1.dot(pt.d1), d1e2 = e2.dot(pt.d1);
                  const value_type d2e1 = e1.dot(pt.d2), d2e2 = e2.dot(pt.d2);
                  for (Eigen::Index f = 0; f < poly.normals.rows(); ++f) {
                    const value_type nx = poly.normals(f, 0), ny = poly.normals(f, 1);
                    const value_type fa = nx * d1e1 + ny * d1e2;
                    const value_type fb = nx * d2e1 + ny * d2e2;
                    if (!pushEp2nd(fa, fb, rhs, sp)) return false;
                    if (!pushEp2nd(-fa, -fb, rhs, sp)) return false;
                  }
                }
              }
            }
          }
        } else {
          // Linearly interpolated fallback for general/custom 2nd-order constraints (and
          // non-curve torque/tool constraints in strict mode).
          const std::size_t uk0 = static_cast<std::size_t>(k), uk1 = uk0 + 1;
          const value_type k0 = ks0 * modelTight, k1 = ks1 * modelTight;
          for (const ConstraintParams& p : m_params) {
            if (p.cid != c) continue;
            if (p.hasXbounds && th > 0.0 && th < 1.0) {
              const value_type xHi0 =
                  std::isfinite(p.xbound[uk0][1]) ? (ks0 * ks0 * p.xbound[uk0][1]) : infty;
              const value_type xHi1 =
                  std::isfinite(p.xbound[uk1][1]) ? (ks1 * ks1 * p.xbound[uk1][1]) : infty;
              const value_type xHi = interpXHi(xHi0, xHi1, w0, w1);
              if (std::isfinite(xHi)) epXHi = std::min(epXHi, xHi);
            }
            if (p.hasUbounds) {
              const value_type uHi0 = k0 * p.ubound[uk0][1], uHi1 = k1 * p.ubound[uk1][1];
              const value_type uLo0 = k0 * p.ubound[uk0][0], uLo1 = k1 * p.ubound[uk1][0];
              if (uHi0 < kUBoundInactive && uHi1 < kUBoundInactive)
                if (!pushEp2nd(1.0, 0.0, w0 * uHi0 + w1 * uHi1, sp)) return false;
              if (uLo0 > -kUBoundInactive && uLo1 > -kUBoundInactive)
                if (!pushEp2nd(-1.0, 0.0, -(w0 * uLo0 + w1 * uLo1), sp)) return false;
            }
            if (!p.hasLinear()) continue;
            const Eigen::Index nr = p.G.rows();
            const value_type *fa0 = p.Fa.col(k).data(), *fa1 = p.Fa.col(k + 1).data();
            const value_type *fb0 = p.Fb.col(k).data(), *fb1 = p.Fb.col(k + 1).data();
            const value_type* fc0 = p.hasStaticFc() ? p.Fc.col(k).data() : nullptr;
            const value_type* fc1 = p.hasStaticFc() ? p.Fc.col(k + 1).data() : nullptr;
            const value_type *g0 = p.G.col(k).data(), *g1 = p.G.col(k + 1).data();
            for (Eigen::Index r = 0; r < nr; ++r) {
              if (!std::isfinite(g0[r]) || !std::isfinite(g1[r])) {
                if (g0[r] < 0.0 || g1[r] < 0.0) {
                  staticInfeasible = true;
                  failPos = sp;
                  return false;
                }
                if (th == 0.0) {
                  const Eigen::Index endNode = isStart ? 0 : N;
                  const value_type ge = p.G(r, endNode);
                  if (std::isfinite(ge)) {
                    const value_type ke = limitScale(c, endNode) * modelTight;
                    const value_type rhs =
                        scaledHeadroom(ke, ge, p.hasStaticFc() ? p.Fc(r, endNode) : 0.0);
                    if (!pushEp2nd(p.Fa(r, endNode), p.Fb(r, endNode), rhs, sp)) return false;
                  }
                }
                continue;
              }
              const value_type rhs0 = scaledHeadroom(k0, g0[r], fc0 ? fc0[r] : 0.0);
              const value_type rhs1 = scaledHeadroom(k1, g1[r], fc1 ? fc1[r] : 0.0);
              if (!pushEp2nd(w0 * fa0[r] + w1 * fa1[r], w0 * fb0[r] + w1 * fb1[r],
                             w0 * rhs0 + w1 * rhs1, sp))
                return false;
            }
          }
        }
      }
      if (th > 0.0 && th < 1.0 && std::isfinite(epXHi)) {
        if (!pushEp2nd(0.0, 1.0, epXHi, sp)) return false;
      }
    }

    // 3rd-order QuinticSpline constraints at all endpoint fractions (captures the quadratic
    // jerk peak near theta ~ 0.675 from rest).
    if (!m_jointJerkConstraints.empty()) {
      jLo.setConstant(-infty);
      jHi.setConstant(infty);
      for (std::size_t c : m_jointJerkConstraints) {
        const auto& jc = static_cast<const constraint::JointJerk&>(*m_constraints[c]);
        const value_type kappa = std::min(limitScale(c, k), limitScale(c, k + 1)) * modelTight;
        jc.limitsInto(sp, tLo, tHi);
        for (Eigen::Index j = 0; j < dof; ++j) {
          jLo[j] = std::max(jLo[j], tLo[j] < 0 ? kappa * tLo[j] : tLo[j]);
          jHi[j] = std::min(jHi[j], tHi[j] > 0 ? kappa * tHi[j] : tHi[j]);
        }
      }
      for (Eigen::Index j = 0; j < dof; ++j) {
        const value_type fa = dqs[ti][j], fb = 3.0 * ddqs[ti][j], fc = dddqs[ti][j];
        if (std::isfinite(jHi[j]))
          if (!pushEp3rd(fa, fb, fc, 0.0, jHi[j], sp)) return false;
        if (std::isfinite(jLo[j]))
          if (!pushEp3rd(-fa, -fb, -fc, 0.0, -jLo[j], sp)) return false;
      }
    }
    // Surrogate-backed general 3rd-order constraints (TorqueCurve rate, ToolCurve jerk).
    for (std::size_t c : m_generalThirdOrderConstraints) {
      const value_type kappa = std::min(limitScale(c, k), limitScale(c, k + 1)) * modelTight;
      if (onTorqueRate(c)) {
        const detail::TorqueCurve& tc = *m_torqueCurve;
        const auto loc = tc.locate(k, sp - g[k]);
        for (std::size_t blk = 0; blk < tc.numBlocks(); ++blk) {
          detail::TorqueCurve::RateCoefficients rc;
          tc.evalBlock(loc, blk, nullptr, nullptr, &rc, nullptr);
          const auto& lim = tc.rateLimits(k, blk);
          const Eigen::Index nb = tc.blockCount(blk);
          for (Eigen::Index j = 0; j < nb; ++j) {
            if (lim.hiMask & (1u << j))
              if (!pushEp3rd(rc.a[j], rc.p[j], rc.q[j], rc.r[j], kappa * lim.upper[j], sp))
                return false;
            if (lim.loMask & (1u << j))
              if (!pushEp3rd(-rc.a[j], -rc.p[j], -rc.q[j], -rc.r[j], kappa * (-lim.lower[j]), sp))
                return false;
          }
        }
      } else if (onToolCurve(c)) {
        const detail::ToolCurve& curve = *m_toolCurves->find(c);
        detail::ToolCurve::Point pt;
        curve.eval(k, sp - g[k], pt);
        if (m_toolCurves->isBox(c)) {
          const auto* box = curve.box(detail::ToolCurve::kJerk);
          Eigen::Vector3d lo3, hi3;
          const Eigen::Index m = box->count();
          box->limitsInto(sp, lo3.head(m), hi3.head(m));
          for (Eigen::Index j = 0; j < m; ++j) {
            if (std::isfinite(hi3[j]))
              if (!pushEp3rd(pt.d1[j], 3.0 * pt.d2[j], pt.d3[j], 0.0,
                             hi3[j] > 0.0 ? kappa * hi3[j] : hi3[j], sp))
                return false;
            if (std::isfinite(lo3[j]))
              if (!pushEp3rd(-pt.d1[j], -3.0 * pt.d2[j], -pt.d3[j], 0.0,
                             lo3[j] < 0.0 ? kappa * (-lo3[j]) : -lo3[j], sp))
                return false;
          }
        } else if (curve.jerk()) {
          const value_type lim = kappa * curve.jerk()->limitAt(sp);
          if (std::isfinite(lim)) {
            const auto& poly = detail::ToolCurve::unitPolyhedron3D();
            const value_type rhs = lim * poly.radius;
            for (Eigen::Index f = 0; f < poly.normals.rows(); ++f) {
              const Eigen::Vector3d nrm = poly.normals.row(f).transpose();
              const value_type fa = nrm.dot(pt.d1), fb = 3.0 * nrm.dot(pt.d2), fc = nrm.dot(pt.d3);
              if (!pushEp3rd(fa, fb, fc, 0.0, rhs, sp)) return false;
              if (!pushEp3rd(-fa, -fb, -fc, 0.0, rhs, sp)) return false;
            }
          }
        }
      }
    }
    // Non-curve general 3rd-order constraints (exact at interval ends, linearly interpolated
    // between 2*k and 2*k+1 at every interior endpoint fraction, capturing the jerk peak near
    // theta ~ 0.675 from rest in strict mode).
    if (!m_thirdOrderParams.empty()) {
      const std::size_t i0 = static_cast<std::size_t>(2 * k), i1 = i0 + 1;
      for (const ThirdOrderParams& tp : m_thirdOrderParams) {
        const value_type k0 = limitScale(tp.cid, k) * modelTight;
        const value_type k1 = limitScale(tp.cid, k + 1) * modelTight;
        const Vector &Fa0 = tp.Fa[i0], &Fb0 = tp.Fb[i0], &Fc0 = tp.Fc[i0], &Fe0 = tp.Fe[i0],
                     &Fd0 = tp.Fd[i0], &G0 = tp.G[i0];
        const Vector &Fa1 = tp.Fa[i1], &Fb1 = tp.Fb[i1], &Fc1 = tp.Fc[i1], &Fe1 = tp.Fe[i1],
                     &Fd1 = tp.Fd[i1], &G1 = tp.G[i1];
        for (Eigen::Index r = 0; r < G0.size(); ++r) {
          if (!std::isfinite(G0[r]) || !std::isfinite(G1[r])) {
            if (G0[r] < 0.0 || G1[r] < 0.0) {
              staticInfeasible = true;
              failPos = sp;
              return false;
            }
            if (th == 0.0 || th == 1.0) {
              const int side = (isStart ? (th == 0.0 ? 0 : 1) : (th == 0.0 ? 1 : 0));
              const std::size_t idx = side == 0 ? i0 : i1;
              if (std::isfinite(tp.G[idx][r])) {
                const value_type rhs =
                    scaledHeadroom(side == 0 ? k0 : k1, tp.G[idx][r], tp.Fd[idx][r]);
                if (!pushEp3rd(tp.Fa[idx][r], tp.Fb[idx][r], tp.Fc[idx][r], tp.Fe[idx][r], rhs, sp))
                  return false;
              }
            }
            continue;
          }
          const value_type rhs0 = scaledHeadroom(k0, G0[r], Fd0[r]);
          const value_type rhs1 = scaledHeadroom(k1, G1[r], Fd1[r]);
          if (!pushEp3rd(w0 * Fa0[r] + w1 * Fa1[r], w0 * Fb0[r] + w1 * Fb1[r],
                         w0 * Fc0[r] + w1 * Fc1[r], w0 * Fe0[r] + w1 * Fe1[r],
                         w0 * rhs0 + w1 * rhs1, sp))
            return false;
        }
      }
    }
    if (prob.epRows.size() > rowBegin)
      prob.epSamples.push_back({isStart, zeroA0, cs, bx, ba, D, th, rowBegin, prob.epRows.size()});
  }
  return true;
}

ReturnCode TimeOptCore::addThirdOrderConstraints(BuildContext& ctx) {
  Problem& prob = ctx.prob;
  const Vector& g = m_data.gridpoints;
  const Eigen::Index N = m_N;
  const Eigen::Index numGroups = ctx.nFree - 3;
  RetryCache* cache = ctx.cache;
  const bool reuseCache = ctx.reuseCache && cache != nullptr;

  prob.nlSmpGroupBegin.assign(static_cast<std::size_t>(numGroups + 1), 0);
  prob.nlPGroupBegin.assign(static_cast<std::size_t>(numGroups + 1), 0);
  prob.nl1GroupBegin.assign(static_cast<std::size_t>(numGroups + 1), 0);
  prob.nNlSmp = 0;
  prob.nNlP = 0;
  prob.nNl1 = 0;
  prob.epSamples.clear();
  prob.epRows.clear();
  prob.nEp = 0;

  ctx.xRef32 = prob.xRef * std::sqrt(prob.xRef);
  ctx.xRef12 = std::sqrt(prob.xRef);

  if (ctx.thirdOrder) {
    const Eigen::Index dof = m_path->dof();

    // Check JointJerk static feasibility once per grid (independent of limitScale).
    if (!reuseCache && !m_jointJerkConstraints.empty()) {
      Vector lo(dof), hi(dof);
      for (std::size_t c : m_jointJerkConstraints) {
        const auto& jc = static_cast<const constraint::JointJerk&>(*m_constraints[c]);
        for (Eigen::Index k = 0; k < N; ++k) {
          jc.limitsInto(g[k] + 0.5 * m_deltas[k], lo, hi);
          if ((lo.array() > hi.array()).any()) {
            ctx.staticInfeasible = true;
            ctx.failPos = g[k];
            m_messages << "TimeOpt: infeasible joint jerk limits.\n";
            return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
          }
          for (Eigen::Index j = 0; j < dof; ++j)
            if (lo[j] == 0.0 && hi[j] == 0.0 &&
                (m_dq[static_cast<std::size_t>(k)][j] != 0.0 ||
                 m_dq[static_cast<std::size_t>(k + 1)][j] != 0.0)) {
              ctx.staticInfeasible = true;
              ctx.failPos = g[k];
              m_messages << "Joint " << j << " moves but its jerk limit is zero.\n";
              return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
            }
        }
      }
    }

    if (reuseCache) {
      ctx.stagedSamples.reserve(cache->lastNlSamples + 16);
      ctx.stagedPairs.reserve(cache->lastNlPairs + 32);
      ctx.stagedOnes.reserve(cache->lastNlOnes + 32);
    } else {
      ctx.stagedSamples.reserve(static_cast<std::size_t>(N) * 3);
      ctx.stagedPairs.reserve(static_cast<std::size_t>(N) * static_cast<std::size_t>(dof) * 2);
    }
    ctx.jLo.resize(dof);
    ctx.jHi.resize(dof);
    ctx.jtLo.resize(dof);
    ctx.jtHi.resize(dof);
    ctx.jerkOrder.reserve(static_cast<std::size_t>(dof));
    ctx.jerkCerts.reserve(static_cast<std::size_t>(dof));
    ctx.jerkScore.assign(static_cast<std::size_t>(dof), 0.0);

    if (cache && !reuseCache) {
      const std::size_t uN = static_cast<std::size_t>(N);
      cache->needLeftSide.assign(uN, 0);
      cache->gridRightHasNl.assign(uN, 0);
      cache->gridLeftHasNl.assign(uN, 0);
      cache->gridRightNlP.assign(uN, {});
      cache->gridRightNl1.assign(uN, {});
      cache->gridLeftNlP.assign(uN, {});
      cache->gridLeftNl1.assign(uN, {});
    }

    auto emitCachedNl = [&](Eigen::Index cs, const std::array<value_type, 4>& b,
                            RetryCache::Slice slP, RetryCache::Slice sl1) {
      const std::size_t p0 = ctx.stagedPairs.size();
      const std::size_t o0 = ctx.stagedOnes.size();
      RetryCache::emitSlice(cache->nlPairArena, slP, ctx.stagedPairs);
      RetryCache::emitSlice(cache->nlOneArena, sl1, ctx.stagedOnes);
      if (ctx.stagedPairs.size() > p0 || ctx.stagedOnes.size() > o0)
        ctx.stagedSamples.push_back({cs, b, p0, ctx.stagedPairs.size(), o0, ctx.stagedOnes.size()});
    };

    // Add third-order constraints at gridpoints. Always emit g_k+ (k > 0); only also emit
    // g_{k+1}- when q''' jumps across g_{k+1}, a limit step occurs there, or non-curve
    // third-order interval params are present (avoids duplicating identical interior rows).
    const bool hasNonCurve3rd = !m_thirdOrderParams.empty();
    for (Eigen::Index k = 0; k < N; ++k) {
      const std::size_t uk = static_cast<std::size_t>(k);
      if (k > 0) {
        if (reuseCache && !cache->nodeDirty3rd[uk]) {
          if (cache->gridRightHasNl[uk])
            emitCachedNl(ctx.gridCol[uk], ctx.gridB[uk], cache->gridRightNlP[uk],
                         cache->gridRightNl1[uk]);
        } else {
          const std::size_t p0 = ctx.stagedPairs.size(), o0 = ctx.stagedOnes.size();
          if (!addThirdOrderAtPoint(ctx, k, g[k] + detail::kOneSidedOffset * m_deltas[k],
                                    ctx.gridCol[uk], ctx.gridB[uk], ctx.gridDb[uk], ctx.gridDdb[uk],
                                    m_dq[uk], m_ddq[uk], m_dddqStart[uk], uk, false, 0)) {
            m_messages << "TimeOpt: infeasible third-order constraint at s = " << g[k] << ".\n";
            return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
          }
          if (cache) {
            cache->gridRightHasNl[uk] =
                (ctx.stagedPairs.size() > p0 || ctx.stagedOnes.size() > o0) ? 1 : 0;
            cache->gridRightNlP[uk] =
                RetryCache::recordSlice(cache->nlPairArena, ctx.stagedPairs, p0);
            cache->gridRightNl1[uk] =
                RetryCache::recordSlice(cache->nlOneArena, ctx.stagedOnes, o0);
          }
        }
      }
      if (k + 1 < N && !(k == 0 && ctx.epQuintic0)) {
        const std::size_t uk1 = static_cast<std::size_t>(k + 1);
        bool needLeftSide = false;
        if (reuseCache) {
          needLeftSide = (cache->needLeftSide[uk] != 0);
        } else {
          const value_type dddRef =
              std::max({m_dddqEnd[uk].cwiseAbs().maxCoeff(), m_dddqStart[uk1].cwiseAbs().maxCoeff(),
                        value_type(1e-300)});
          const bool dddJumps =
              (m_dddqEnd[uk] - m_dddqStart[uk1]).cwiseAbs().maxCoeff() > 1e-10 * dddRef;
          bool nonCurveDiffers = false;
          if (hasNonCurve3rd && !dddJumps && !m_limitSteps->stepsAt(k + 1)) {
            const std::size_t iL = static_cast<std::size_t>(2 * k + 1);
            const std::size_t iR = iL + 1;
            auto vecDiffers = [](const Vector& a, const Vector& b) {
              if (a.size() != b.size()) return true;
              for (Eigen::Index r = 0; r < a.size(); ++r) {
                if (a[r] == b[r]) continue;
                if (!std::isfinite(a[r]) || !std::isfinite(b[r])) return true;
                const value_type scale =
                    std::max({std::abs(a[r]), std::abs(b[r]), value_type(1.0)});
                if (std::abs(a[r] - b[r]) > 1e-10 * scale) return true;
              }
              return false;
            };
            for (const ThirdOrderParams& tp : m_thirdOrderParams) {
              if (vecDiffers(tp.G[iL], tp.G[iR]) || vecDiffers(tp.Fa[iL], tp.Fa[iR]) ||
                  vecDiffers(tp.Fb[iL], tp.Fb[iR]) || vecDiffers(tp.Fc[iL], tp.Fc[iR]) ||
                  vecDiffers(tp.Fe[iL], tp.Fe[iR]) || vecDiffers(tp.Fd[iL], tp.Fd[iR])) {
                nonCurveDiffers = true;
                break;
              }
            }
          }
          needLeftSide = nonCurveDiffers || dddJumps || m_limitSteps->stepsAt(k + 1);
          if (cache) cache->needLeftSide[uk] = needLeftSide ? 1 : 0;
        }
        if (needLeftSide) {
          if (reuseCache && !cache->nodeDirty3rd[uk1]) {
            if (cache->gridLeftHasNl[uk])
              emitCachedNl(ctx.gridCol[uk1], ctx.gridB[uk1], cache->gridLeftNlP[uk],
                           cache->gridLeftNl1[uk]);
          } else {
            const std::size_t p0 = ctx.stagedPairs.size(), o0 = ctx.stagedOnes.size();
            if (!addThirdOrderAtPoint(ctx, k, g[k + 1] - detail::kOneSidedOffset * m_deltas[k],
                                      ctx.gridCol[uk1], ctx.gridB[uk1], ctx.gridDb[uk1],
                                      ctx.gridDdb[uk1], m_dq[uk1], m_ddq[uk1], m_dddqEnd[uk], uk1,
                                      false, 1)) {
              m_messages << "TimeOpt: infeasible third-order constraint at s = " << g[k + 1]
                         << ".\n";
              return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
            }
            if (cache) {
              cache->gridLeftHasNl[uk] =
                  (ctx.stagedPairs.size() > p0 || ctx.stagedOnes.size() > o0) ? 1 : 0;
              cache->gridLeftNlP[uk] =
                  RetryCache::recordSlice(cache->nlPairArena, ctx.stagedPairs, p0);
              cache->gridLeftNl1[uk] =
                  RetryCache::recordSlice(cache->nlOneArena, ctx.stagedOnes, o0);
            }
          }
        }
      }
    }

    // Add interior midSamples for third-order constraints (skip end intervals handled by epQuintic).
    if (cache) {
      for (std::size_t midIdx = 0; midIdx < cache->midSamples.size(); ++midIdx) {
        RetryCache::CachedMidSample& cms = cache->midSamples[midIdx];
        const Eigen::Index k = cms.ms.k;
        if ((k == 0 && ctx.epQuintic0) || (k == N - 1 && ctx.epQuinticN)) continue;
        if (reuseCache && !cms.isNew && !cache->intervalDirty3rd[static_cast<std::size_t>(k)]) {
          if (cms.hasNl) emitCachedNl(cms.ms.cs, cms.ms.b, cms.nlP, cms.nl1);
          continue;
        }
        const std::size_t p0 = ctx.stagedPairs.size(), o0 = ctx.stagedOnes.size();
        if (!addThirdOrderAtPoint(ctx, cms.ms.k, cms.ms.s, cms.ms.cs, cms.ms.b, cms.ms.db,
                                  cms.ms.ddb, cache->midDq[midIdx], cache->midDdq[midIdx],
                                  cache->midDddq[midIdx], midIdx, true, cms.ms.isExtra ? -1 : -2)) {
          m_messages << "TimeOpt: infeasible third-order constraint inside interval " << cms.ms.k
                     << ".\n";
          return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
        }
        cms.hasNl = (ctx.stagedPairs.size() > p0 || ctx.stagedOnes.size() > o0);
        cms.nlP = RetryCache::recordSlice(cache->nlPairArena, ctx.stagedPairs, p0);
        cms.nl1 = RetryCache::recordSlice(cache->nlOneArena, ctx.stagedOnes, o0);
      }
    } else if (!ctx.midSamples.empty()) {
      std::vector<std::size_t> activeIdx;
      activeIdx.reserve(ctx.midSamples.size());
      for (std::size_t m = 0; m < ctx.midSamples.size(); ++m) {
        const Eigen::Index k = ctx.midSamples[m].k;
        if ((k == 0 && ctx.epQuintic0) || (k == N - 1 && ctx.epQuinticN)) continue;
        activeIdx.push_back(m);
      }
      if (!activeIdx.empty()) {
        const Eigen::Index M = static_cast<Eigen::Index>(activeIdx.size());
        Vector sVec(M);
        for (Eigen::Index i = 0; i < M; ++i)
          sVec[i] = ctx.midSamples[activeIdx[static_cast<std::size_t>(i)]].s;
        const Vectors dqs = m_path->eval(sVec, 1);
        const Vectors ddqs = m_path->eval(sVec, 2);
        const Vectors dddqs = m_path->eval(sVec, 3);
        for (Eigen::Index i = 0; i < M; ++i) {
          const std::size_t midIdx = activeIdx[static_cast<std::size_t>(i)];
          const BuildContext::MidSample& ms = ctx.midSamples[midIdx];
          const std::size_t ui = static_cast<std::size_t>(i);
          if (!addThirdOrderAtPoint(ctx, ms.k, ms.s, ms.cs, ms.b, ms.db, ms.ddb, dqs[ui], ddqs[ui],
                                    dddqs[ui], midIdx, true, ms.isExtra ? -1 : -2)) {
            m_messages << "TimeOpt: infeasible third-order constraint inside interval " << ms.k
                       << ".\n";
            return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
          }
        }
      }
    }

    packNonlinearRows(ctx);
  }

  const ReturnCode epFail =
      ctx.thirdOrder ? ReturnCode::ERR_FAIL_JERK_REFINEMENT : ReturnCode::ERR_FAIL_CONTROLLABLE;
  auto buildOrReuseEndpoint = [&](bool isStart) -> bool {
    if (!cache) return addEndpointQuinticConstraints(ctx, isStart);
    const Eigen::Index k = isStart ? 0 : (N - 1);
    const std::size_t uk = static_cast<std::size_t>(k);
    auto& cSamples = isStart ? cache->epStartSamples : cache->epEndSamples;
    auto& cRows = isStart ? cache->epStartRows : cache->epEndRows;
    auto& cFracs = isStart ? cache->epStartSampledFracs : cache->epEndSampledFracs;
    const bool dirty = !reuseCache || cache->nodeDirty3rd[uk] || cache->nodeDirty3rd[uk + 1] ||
                       cache->extraAdded[uk];
    if (!dirty) {
      m_sampledFractions[uk].insert(m_sampledFractions[uk].end(), cFracs.begin(), cFracs.end());
      const std::size_t rowOff = prob.epRows.size();
      prob.epRows.insert(prob.epRows.end(), cRows.begin(), cRows.end());
      prob.nEp += static_cast<Eigen::Index>(cRows.size());
      for (EndpointSample es : cSamples) {
        es.rowBegin += rowOff;
        es.rowEnd += rowOff;
        prob.epSamples.push_back(es);
      }
      return true;
    }
    const std::size_t sf0 = m_sampledFractions[uk].size();
    const std::size_t es0 = prob.epSamples.size();
    const std::size_t er0 = prob.epRows.size();
    if (!addEndpointQuinticConstraints(ctx, isStart)) return false;
    cFracs.assign(m_sampledFractions[uk].begin() + static_cast<std::ptrdiff_t>(sf0),
                  m_sampledFractions[uk].end());
    cRows.assign(prob.epRows.begin() + static_cast<std::ptrdiff_t>(er0), prob.epRows.end());
    cSamples.clear();
    cSamples.reserve(prob.epSamples.size() - es0);
    for (std::size_t i = es0; i < prob.epSamples.size(); ++i) {
      EndpointSample es = prob.epSamples[i];
      es.rowBegin -= er0;
      es.rowEnd -= er0;
      cSamples.push_back(es);
    }
    return true;
  };
  if (ctx.epQuintic0 && !buildOrReuseEndpoint(true)) {
    m_messages << "TimeOpt: infeasible endpoint constraint at start interval.\n";
    return epFail;
  }
  if (ctx.epQuinticN && !buildOrReuseEndpoint(false)) {
    m_messages << "TimeOpt: infeasible endpoint constraint at end interval.\n";
    return epFail;
  }
  return ReturnCode::OK;
}

ReturnCode TimeOptCore::buildProblem(Problem& prob, bool& staticInfeasible, value_type& failPos) {
  staticInfeasible = false;
  failPos = m_data.gridpoints[0];

  if (!m_retryCache) m_retryCache = std::make_unique<RetryCache>();
  RetryCache& cache = *m_retryCache;
  const Eigen::Index N = m_N, N1 = N + 1;
  bool reuseCache = (m_solveIndex > 0 && cache.valid && cache.gridSize == N1 &&
                     cache.prevLimitScale.size() == m_limitScale.size());
  if (reuseCache) {
    for (std::size_t c = 0; c < m_limitScale.size(); ++c) {
      if (m_limitScale[c].size() != N1 || cache.prevLimitScale[c].size() != N1) {
        reuseCache = false;
        break;
      }
    }
  }
  cache.valid = false;
  if (!reuseCache) {
    cache.clearArenasAndBuckets();
  } else {
    cache.nodeDirty2nd.assign(static_cast<std::size_t>(N1), 0);
    cache.nodeDirty3rd.assign(static_cast<std::size_t>(N1), 0);
    for (std::size_t c = 0; c < m_limitScale.size(); ++c) {
      const bool isThird = m_constraints[c]->order() >= 3;
      const Vector& cur = m_limitScale[c];
      const Vector& prev = cache.prevLimitScale[c];
      for (Eigen::Index i = 0; i < N1; ++i) {
        if (cur[i] != prev[i]) {
          const std::size_t ui = static_cast<std::size_t>(i);
          cache.nodeDirty3rd[ui] = 1;
          if (!isThird) cache.nodeDirty2nd[ui] = 1;
        }
      }
    }
    cache.intervalDirty2nd.assign(static_cast<std::size_t>(N), 0);
    cache.intervalDirty3rd.assign(static_cast<std::size_t>(N), 0);
    for (Eigen::Index k = 0; k < N; ++k) {
      const std::size_t uk = static_cast<std::size_t>(k);
      uint8_t d2 = cache.nodeDirty2nd[uk] | cache.nodeDirty2nd[uk + 1];
      if (!d2 && cache.hasGeneralXBounds) {
        if (k > 0) d2 |= cache.nodeDirty2nd[uk - 1];
        if (k + 2 <= N) d2 |= cache.nodeDirty2nd[uk + 2];
      }
      cache.intervalDirty2nd[uk] = d2;
      cache.intervalDirty3rd[uk] = d2 | cache.nodeDirty3rd[uk] | cache.nodeDirty3rd[uk + 1];
    }
    cache.extraAdded.assign(static_cast<std::size_t>(N), 0);
  }

  BuildContext ctx{prob, staticInfeasible, failPos, &cache, reuseCache};
  if (ReturnCode rc = initSplineAndObjective(ctx); rc != ReturnCode::OK) return rc;
  if (ReturnCode rc = addGridSecondOrderConstraints(ctx); rc != ReturnCode::OK) return rc;
  buildLocalSpeedEnvelope(ctx);
  collectInteriorSamples(ctx);
  if (ReturnCode rc = addQuarterPointVelocityRows(ctx); rc != ReturnCode::OK) return rc;
  if (!addBuiltInSecondOrderRows(ctx, /*useLeftKnots=*/false) ||
      !addBuiltInSecondOrderRows(ctx, /*useLeftKnots=*/true)) {
    m_messages << "Infeasible second-order constraint inside interval.\n";
    return ReturnCode::ERR_FAIL_CONTROLLABLE;
  }
  addEndpointMonotonicityRows(ctx);
  packLinearRows(ctx);
  if (ReturnCode rc = addThirdOrderConstraints(ctx); rc != ReturnCode::OK) return rc;

  for (auto& cms : cache.midSamples) cms.isNew = false;
  cache.lastLinPairs = ctx.linPairs.size();
  cache.lastLinOnes = ctx.linOnes.size();
  cache.lastNlSamples = ctx.stagedSamples.size();
  cache.lastNlPairs = ctx.stagedPairs.size();
  cache.lastNlOnes = ctx.stagedOnes.size();
  cache.prevLimitScale = m_limitScale;
  cache.gridSize = N1;
  cache.valid = true;
  return ReturnCode::OK;
}

bool TimeOptCore::findInitialFeasible(const Problem& prob, Vector& r, bool& infeasible,
                                      value_type& failPos, bool& closeStart, bool allowCoarse) {
  infeasible = false;
  closeStart = false;
  failPos = m_data.gridpoints[0];
  const Eigen::Index nFree = prob.nFree;
  const Eigen::Index numGroups = nFree - 3;

  // Check if all linear & nonlinear RHS values are strictly positive (rest-feasible fast path).
  // Note: endpoint monotonicity rows have rhs == 0, which are homogeneous in r and satisfied
  // whenever the seed profile has 0 < a_1 < (2/3) x_1 / d_0 and 0 < -a_{N-1} < (2/3) x_{N-1} / d_{N-1}.
  bool hasNonPosRhs = false;
  for (Eigen::Index i = 0; i < prob.nLinP; ++i) {
    const std::size_t ui = static_cast<std::size_t>(i);
    if (prob.linPRhsHi[ui] < 0.0 || prob.linPRhsLo[ui] < 0.0) {
      hasNonPosRhs = true;
      break;
    }
  }
  if (!hasNonPosRhs) {
    for (Eigen::Index i = 0; i < prob.nLin1; ++i) {
      if (prob.lin1Rhs[static_cast<std::size_t>(i)] < 0.0) {
        hasNonPosRhs = true;
        break;
      }
    }
  }
  if (!hasNonPosRhs) {
    for (Eigen::Index i = 0; i < prob.nNlP; ++i) {
      const std::size_t ui = static_cast<std::size_t>(i);
      if (prob.nlPRhsHi[ui] <= 0.0 || prob.nlPRhsLo[ui] <= 0.0) {
        hasNonPosRhs = true;
        break;
      }
    }
  }
  if (!hasNonPosRhs) {
    for (Eigen::Index i = 0; i < prob.nNl1; ++i) {
      if (prob.nl1Rhs[static_cast<std::size_t>(i)] <= 0.0) {
        hasNonPosRhs = true;
        break;
      }
    }
  }
  if (!hasNonPosRhs) {
    for (const EndpointRow& ep : prob.epRows) {
      if (ep.rhs <= 0.0) {
        hasNonPosRhs = true;
        break;
      }
    }
  }

  // Construct a smooth positive seed profile rSeed using Greville abscissae:
  // g(u) = (4 u (1 - u))^p with p = 1.15 gives x(0)=x(1)=0 and strictly interior
  // endpoint slope a_1 / (x_1 / d_0) ~ 0.575 in (0, 2/3) for any grid grading!
  Vector rSeed(nFree);
  for (Eigen::Index j = 0; j < nFree; ++j) {
    const value_type u =
        std::clamp(prob.spline.greville(j + 1), value_type(1e-15), value_type(1.0 - 1e-15));
    const value_type arch = 4.0 * u * (1.0 - u);
    rSeed[j] = std::pow(std::max(arch, value_type(1e-300)), 1.15);
  }

  // Try warm-starting from previous enforcement solve if on the same grid and strictly feasible
  // after scaling.
  auto maxFeasibleScale = [&](const Vector& seed) -> value_type {
    value_type alphaMax = infty;
    for (Eigen::Index j = 0; j < nFree; ++j)
      if (seed[j] > 0.0 && std::isfinite(prob.rUpper[j]))
        alphaMax = std::min(alphaMax, prob.rUpper[j] / seed[j]);
    if (prob.nLinP > 0) {
      for (Eigen::Index grp = 0; grp < numGroups; ++grp) {
        const Eigen::Index r0 = prob.linPGroupBegin[static_cast<std::size_t>(grp)];
        const Eigen::Index r1 = prob.linPGroupBegin[static_cast<std::size_t>(grp + 1)];
        const value_type* rs = seed.data() + grp;
        const value_type s0v = rs[0], s1v = rs[1], s2v = rs[2], s3v = rs[3];
        for (Eigen::Index row = r0; row < r1; ++row) {
          const std::size_t ur = static_cast<std::size_t>(row);
          const value_type a0 = prob.linPA[0][ur], a1 = prob.linPA[1][ur], a2 = prob.linPA[2][ur],
                           a3 = prob.linPA[3][ur];
          const value_type val = a0 * s0v + a1 * s1v + a2 * s2v + a3 * s3v;
          const value_type rhsHi = prob.linPRhsHi[ur], rhsLo = prob.linPRhsLo[ur];
          if (rhsHi <= 0.0 || rhsLo <= 0.0) {
            const value_type absDot =
                std::abs(a0 * s0v) + std::abs(a1 * s1v) + std::abs(a2 * s2v) + std::abs(a3 * s3v);
            const value_type tol = 1e-12 * absDot;
            if (rhsHi <= 0.0 && !(val < -tol)) return 0.0;
            if (rhsLo <= 0.0 && !(-val < -tol)) return 0.0;
          }
          if (rhsHi > 0.0 && val > 0.0) alphaMax = std::min(alphaMax, rhsHi / val);
          if (rhsLo > 0.0 && val < 0.0) alphaMax = std::min(alphaMax, rhsLo / (-val));
        }
      }
    }
    if (prob.nLin1 > 0) {
      for (Eigen::Index grp = 0; grp < numGroups; ++grp) {
        const Eigen::Index r0 = prob.lin1GroupBegin[static_cast<std::size_t>(grp)];
        const Eigen::Index r1 = prob.lin1GroupBegin[static_cast<std::size_t>(grp + 1)];
        const value_type* rs = seed.data() + grp;
        const value_type s0v = rs[0], s1v = rs[1], s2v = rs[2], s3v = rs[3];
        for (Eigen::Index row = r0; row < r1; ++row) {
          const std::size_t ur = static_cast<std::size_t>(row);
          const value_type a0 = prob.lin1A[0][ur], a1 = prob.lin1A[1][ur], a2 = prob.lin1A[2][ur],
                           a3 = prob.lin1A[3][ur];
          const value_type val = a0 * s0v + a1 * s1v + a2 * s2v + a3 * s3v;
          const value_type rhs = prob.lin1Rhs[ur];
          if (rhs <= 0.0) {
            const value_type absDot =
                std::abs(a0 * s0v) + std::abs(a1 * s1v) + std::abs(a2 * s2v) + std::abs(a3 * s3v);
            if (!(val < -1e-12 * absDot)) return 0.0;
          } else if (val > 0.0) {
            alphaMax = std::min(alphaMax, rhs / val);
          }
        }
      }
    }
    value_type alpha32Max = infty;
    auto boundCubicAlpha = [&](value_type c3, value_type c1, value_type rhs) {
      if (!(rhs > 0.0)) {
        alphaMax = 0.0;
        return;
      }
      if (c3 > 0.0 && c1 > 0.0) {
        alpha32Max = std::min(alpha32Max, (0.5 * rhs) / c3);
        const value_type t = (0.5 * rhs) / c1;
        alphaMax = std::min(alphaMax, t * t);
      } else if (c3 > 0.0) {
        alpha32Max = std::min(alpha32Max, rhs / c3);
      } else if (c1 > 0.0) {
        const value_type t = rhs / c1;
        alphaMax = std::min(alphaMax, t * t);
      }
    };
    if (prob.nNlSmp > 0) {
      for (Eigen::Index grp = 0; grp < numGroups; ++grp) {
        const Eigen::Index s0 = prob.nlSmpGroupBegin[static_cast<std::size_t>(grp)];
        const Eigen::Index s1 = prob.nlSmpGroupBegin[static_cast<std::size_t>(grp + 1)];
        const value_type* rs = seed.data() + grp;
        const value_type s0v = rs[0], s1v = rs[1], s2v = rs[2], s3v = rs[3];
        for (Eigen::Index s = s0; s < s1; ++s) {
          const std::size_t us = static_cast<std::size_t>(s);
          const value_type xi = prob.nlSmpB[0][us] * s0v + prob.nlSmpB[1][us] * s1v +
                                prob.nlSmpB[2][us] * s2v + prob.nlSmpB[3][us] * s3v;
          if (!(xi > 0.0)) return 0.0;
          const value_type si = std::sqrt(xi);
          for (Eigen::Index row = prob.nlSmpPBegin[us]; row < prob.nlSmpPEnd[us]; ++row) {
            const std::size_t ur = static_cast<std::size_t>(row);
            const value_type pDot = prob.nlPP[0][ur] * s0v + prob.nlPP[1][ur] * s1v +
                                    prob.nlPP[2][ur] * s2v + prob.nlPP[3][ur] * s3v;
            const value_type c3 = pDot * si, c1 = prob.nlPE[ur] * si;
            boundCubicAlpha(c3, c1, prob.nlPRhsHi[ur]);
            boundCubicAlpha(-c3, -c1, prob.nlPRhsLo[ur]);
          }
          for (Eigen::Index row = prob.nlSmp1Begin[us]; row < prob.nlSmp1End[us]; ++row) {
            const std::size_t ur = static_cast<std::size_t>(row);
            const value_type pDot = prob.nl1P[0][ur] * s0v + prob.nl1P[1][ur] * s1v +
                                    prob.nl1P[2][ur] * s2v + prob.nl1P[3][ur] * s3v;
            const value_type sgn = prob.nl1Sign[ur];
            boundCubicAlpha(sgn * pDot * si, sgn * prob.nl1E[ur] * si, prob.nl1Rhs[ur]);
          }
        }
      }
    }
    for (const EndpointSample& es : prob.epSamples) {
      const value_type* rs = seed.data() + es.colStart;
      const value_type x = dot4(es.bx.data(), rs);
      const value_type a = dot4(es.ba.data(), rs);
      const EndpointKinematics ek = evalEndpointQuintic(es.D, es.theta, x, a, es.zeroA0);
      if (!ek.valid) return 0.0;
      for (std::size_t idx = es.rowBegin; idx < es.rowEnd; ++idx) {
        const EndpointRow& ep = prob.epRows[idx];
        if (!(ep.rhs > 0.0)) return 0.0;
        if (ep.isSecondOrder) {
          // Homogeneous scaling: sdd ~ alpha, sd^2 ~ alpha.
          const value_type val = ep.Fa * ek.sdd + ep.Fb * ek.sd * ek.sd;
          if (val > 0.0) alphaMax = std::min(alphaMax, ep.rhs / val);
        } else {
          // Homogeneous scaling: sd ~ alpha^0.5, sdd ~ alpha, sddd ~ alpha^1.5.
          const value_type c3 =
              ep.Fa * ek.sddd + ep.Fb * ek.sd * ek.sdd + ep.Fc * ek.sd * ek.sd * ek.sd;
          const value_type c1 = ep.Fe * ek.sd;
          boundCubicAlpha(c3, c1, ep.rhs);
        }
      }
    }
    if (std::isfinite(alpha32Max))
      alphaMax = std::min(alphaMax, std::cbrt(alpha32Max * alpha32Max));
    return alphaMax;
  };

  auto quickObj = [&](const Vector& rc) -> value_type {
    value_type f = 0.0;
    for (const ObjSample& os : prob.obj) {
      const value_type x = dot4(os.b.data(), rc.data() + os.span);
      if (!(x > 0.0)) return infty;
      f += os.w / std::sqrt(x);
    }
    return f;
  };

  if (!hasNonPosRhs) {
    // Prefer warm start from previous solve if available and feasible when scaled.
    if (m_solveIndex > 0 && m_prevNFree == nFree && m_prevR.size() == nFree) {
      Vector warm = m_prevR * (m_prevXRef / prob.xRef);
      const value_type aWarm = maxFeasibleScale(warm);
      if (std::isfinite(aWarm) && aWarm > 0.0) {
        r = warm * std::min<value_type>(0.85 * aWarm, 0.99);
        closeStart = true;
        return true;
      }
    }
    auto smoothLogProfile = [&](Vector& lv, int passes) {
      const value_type l0 = lv.head(4).minCoeff();
      const value_type l1 = lv.tail(4).minCoeff();
      for (Eigen::Index j = 0; j < 4; ++j) lv[j] = l0;
      for (Eigen::Index j = nFree - 4; j < nFree; ++j) lv[j] = l1;
      for (int pass = 0; pass < passes; ++pass) {
        Vector sm = lv;
        for (Eigen::Index j = 4; j + 4 < nFree; ++j)
          sm[j] = 0.25 * lv[j - 1] + 0.5 * lv[j] + 0.25 * lv[j + 1];
        lv = std::move(sm);
      }
    };
    auto applyLocalCapping = [&](Vector& prof, int maxPasses, int smoothPasses) {
      for (int lc = 0; lc < maxPasses; ++lc) {
        Vector cap = Vector::Ones(nFree);
        bool anyCap = false;
        for (Eigen::Index j = 0; j < nFree; ++j) {
          if (std::isfinite(prob.rUpper[j]) && prof[j] > 0.98 * prob.rUpper[j]) {
            cap[j] = std::min(cap[j], std::max<value_type>(1e-6, 0.95 * prob.rUpper[j] / prof[j]));
            anyCap = true;
          }
        }
        if (prob.nLinP > 0) {
          for (Eigen::Index grp = 0; grp < numGroups; ++grp) {
            const Eigen::Index r0 = prob.linPGroupBegin[static_cast<std::size_t>(grp)];
            const Eigen::Index r1 = prob.linPGroupBegin[static_cast<std::size_t>(grp + 1)];
            const value_type* rs = prof.data() + grp;
            const value_type s0v = rs[0], s1v = rs[1], s2v = rs[2], s3v = rs[3];
            for (Eigen::Index row = r0; row < r1; ++row) {
              const std::size_t ur = static_cast<std::size_t>(row);
              const value_type val = prob.linPA[0][ur] * s0v + prob.linPA[1][ur] * s1v +
                                     prob.linPA[2][ur] * s2v + prob.linPA[3][ur] * s3v;
              const value_type rhsHi = prob.linPRhsHi[ur], rhsLo = prob.linPRhsLo[ur];
              if (rhsHi > 0.0 && val > rhsHi) {
                const value_type f = std::max<value_type>(1e-6, 0.85 * rhsHi / val);
                for (int d = 0; d < 4; ++d) cap[grp + d] = std::min(cap[grp + d], f);
                anyCap = true;
              } else if (rhsLo > 0.0 && -val > rhsLo) {
                const value_type f = std::max<value_type>(1e-6, 0.85 * rhsLo / (-val));
                for (int d = 0; d < 4; ++d) cap[grp + d] = std::min(cap[grp + d], f);
                anyCap = true;
              }
            }
          }
        }
        if (prob.nLin1 > 0) {
          for (Eigen::Index grp = 0; grp < numGroups; ++grp) {
            const Eigen::Index r0 = prob.lin1GroupBegin[static_cast<std::size_t>(grp)];
            const Eigen::Index r1 = prob.lin1GroupBegin[static_cast<std::size_t>(grp + 1)];
            const value_type* rs = prof.data() + grp;
            const value_type s0v = rs[0], s1v = rs[1], s2v = rs[2], s3v = rs[3];
            for (Eigen::Index row = r0; row < r1; ++row) {
              const std::size_t ur = static_cast<std::size_t>(row);
              const value_type rhs = prob.lin1Rhs[ur];
              if (!(rhs > 0.0)) continue;
              const value_type val = prob.lin1A[0][ur] * s0v + prob.lin1A[1][ur] * s1v +
                                     prob.lin1A[2][ur] * s2v + prob.lin1A[3][ur] * s3v;
              if (val > rhs) {
                const value_type f = std::max<value_type>(1e-6, 0.85 * rhs / val);
                for (int d = 0; d < 4; ++d) cap[grp + d] = std::min(cap[grp + d], f);
                anyCap = true;
              }
            }
          }
        }
        if (prob.nNlSmp > 0) {
          for (Eigen::Index grp = 0; grp < numGroups; ++grp) {
            const Eigen::Index s0 = prob.nlSmpGroupBegin[static_cast<std::size_t>(grp)];
            const Eigen::Index s1 = prob.nlSmpGroupBegin[static_cast<std::size_t>(grp + 1)];
            const value_type* rs = prof.data() + grp;
            const value_type s0v = rs[0], s1v = rs[1], s2v = rs[2], s3v = rs[3];
            for (Eigen::Index s = s0; s < s1; ++s) {
              const std::size_t us = static_cast<std::size_t>(s);
              const value_type xi = prob.nlSmpB[0][us] * s0v + prob.nlSmpB[1][us] * s1v +
                                    prob.nlSmpB[2][us] * s2v + prob.nlSmpB[3][us] * s3v;
              if (!(xi > 0.0)) continue;
              const value_type si = std::sqrt(xi);
              auto capSide = [&](value_type c3, value_type c1, value_type rhs) {
                if (rhs > 0.0 && c3 + c1 > rhs) {
                  value_type f = 1.0;
                  if (c3 > 0.0) {
                    const value_type numer = (c1 > 0.0 ? 0.5 : 1.0) * 0.8 * rhs;
                    f = std::min(f, std::pow(numer / c3, 2.0 / 3.0));
                  }
                  if (c1 > 0.0) {
                    const value_type t = 0.5 * 0.8 * rhs / c1;
                    f = std::min(f, t * t);
                  }
                  f = std::max<value_type>(1e-6, f);
                  for (int d = 0; d < 4; ++d) cap[grp + d] = std::min(cap[grp + d], f);
                  anyCap = true;
                }
              };
              for (Eigen::Index row = prob.nlSmpPBegin[us]; row < prob.nlSmpPEnd[us]; ++row) {
                const std::size_t ur = static_cast<std::size_t>(row);
                const value_type pDot = prob.nlPP[0][ur] * s0v + prob.nlPP[1][ur] * s1v +
                                        prob.nlPP[2][ur] * s2v + prob.nlPP[3][ur] * s3v;
                const value_type eVal = prob.nlPE[ur] * si;
                capSide(pDot * si, eVal, prob.nlPRhsHi[ur]);
                capSide(-pDot * si, -eVal, prob.nlPRhsLo[ur]);
              }
              for (Eigen::Index row = prob.nlSmp1Begin[us]; row < prob.nlSmp1End[us]; ++row) {
                const std::size_t ur = static_cast<std::size_t>(row);
                const value_type pDot = prob.nl1P[0][ur] * s0v + prob.nl1P[1][ur] * s1v +
                                        prob.nl1P[2][ur] * s2v + prob.nl1P[3][ur] * s3v;
                const value_type sgn = prob.nl1Sign[ur];
                capSide(sgn * pDot * si, sgn * prob.nl1E[ur] * si, prob.nl1Rhs[ur]);
              }
            }
          }
        }
        for (const EndpointSample& es : prob.epSamples) {
          const value_type* rs = prof.data() + es.colStart;
          const value_type x = dot4(es.bx.data(), rs);
          const value_type a = dot4(es.ba.data(), rs);
          const EndpointKinematics ek = evalEndpointQuintic(es.D, es.theta, x, a, es.zeroA0);
          if (!ek.valid) continue;
          for (std::size_t idx = es.rowBegin; idx < es.rowEnd; ++idx) {
            const EndpointRow& ep = prob.epRows[idx];
            if (!(ep.rhs > 0.0)) continue;
            if (ep.isSecondOrder) {
              const value_type val = ep.Fa * ek.sdd + ep.Fb * ek.sd * ek.sd;
              if (val > ep.rhs) {
                const value_type f = std::max<value_type>(1e-6, 0.85 * ep.rhs / val);
                for (int d = 0; d < 4; ++d)
                  cap[es.colStart + d] = std::min(cap[es.colStart + d], f);
                anyCap = true;
              }
            } else {
              const value_type c3 =
                  ep.Fa * ek.sddd + ep.Fb * ek.sd * ek.sdd + ep.Fc * ek.sd * ek.sd * ek.sd;
              const value_type c1 = ep.Fe * ek.sd;
              if (c3 + c1 > ep.rhs) {
                value_type f = 1.0;
                if (c3 > 0.0) {
                  const value_type numer = (c1 > 0.0 ? 0.5 : 1.0) * 0.8 * ep.rhs;
                  f = std::min(f, std::pow(numer / c3, 2.0 / 3.0));
                }
                if (c1 > 0.0) {
                  const value_type t = 0.5 * 0.8 * ep.rhs / c1;
                  f = std::min(f, t * t);
                }
                f = std::max<value_type>(1e-6, f);
                for (int d = 0; d < 4; ++d)
                  cap[es.colStart + d] = std::min(cap[es.colStart + d], f);
                anyCap = true;
              }
            }
          }
        }
        if (!anyCap) break;
        Vector logCap(nFree);
        for (Eigen::Index j = 0; j < nFree; ++j) logCap[j] = std::log(cap[j]);
        smoothLogProfile(logCap, smoothPasses);
        for (Eigen::Index j = 0; j < nFree; ++j) prof[j] *= std::exp(logCap[j]);
      }
    };

    Vector bestInit;
    value_type bestInitF = infty;
    bool bestIsClose = false;
    value_type fSweepRaw = infty;

    // 1. Try 2nd-order forward-backward sweep profile (with local capping for 3rd-order / midpoints).
    if (prob.rSweep.size() == nFree && nFree >= 4) {
      fSweepRaw = quickObj(prob.rSweep);
      Vector sw = prob.rSweep;
      if (nFree >= 8) applyLocalCapping(sw, 3, 2);
      const value_type aSw = maxFeasibleScale(sw);
      if (std::isfinite(aSw) && aSw > 0.0) {
        const value_type scale = std::min<value_type>(0.85 * aSw, 0.96);
        bestInit = sw * scale;
        bestInitF = quickObj(bestInit);
        bestIsClose = (aSw >= 0.35);
      }
    }

    // 2. If 3rd-order constraints heavily capped the 2nd-order sweep, solve a cheap coarse-control
    // subproblem (with Boehm knot refinement into the fine B-spline space) for a 3rd-order start.
    if (allowCoarse && m_solveIndex == 0 && hasThirdOrderConstraints() &&
        m_options.num_control_points == 0 && m_N >= 32) {
      const bool needCoarse =
          !bestIsClose || (std::isfinite(fSweepRaw) && bestInitF > 1.65 * fSweepRaw);
      if (needCoarse) {
        Vector rRefined;
        if (tryCoarseWarmStart(prob, rRefined)) {
          const value_type aFine = maxFeasibleScale(rRefined);
          if (std::isfinite(aFine) && aFine > 0.0) {
            Vector cand = rRefined * std::min<value_type>(0.92 * aFine, 0.99);
            const value_type candF = quickObj(cand);
            if (candF < bestInitF) {
              bestInit = std::move(cand);
              bestInitF = candF;
              bestIsClose = (aFine >= 0.30);
            }
          }
        }
      }
    }

    if (!bestIsClose) {
      const value_type aSeed = maxFeasibleScale(rSeed);
      if (std::isfinite(aSeed) && aSeed > 0.0) {
        Vector cand = rSeed * (0.5 * aSeed);
        const value_type candF = quickObj(cand);
        if (candF < bestInitF) {
          bestInit = std::move(cand);
          bestInitF = candF;
          bestIsClose = false;
        }
      }
    }
    // Also try a locally shaped seed following `prob.rEnv` (essential on long blended paths
    // where a single sharp corner would otherwise crush a uniform arch seed by 10^4x).
    if (!bestIsClose && prob.rEnv.size() == nFree && nFree >= 8) {
      Vector logEnv(nFree);
      const value_type envFloor = 1e-12 * std::max<value_type>(1e-300, prob.rEnv.maxCoeff());
      for (Eigen::Index j = 0; j < nFree; ++j)
        logEnv[j] = std::log(std::max(prob.rEnv[j], envFloor));
      smoothLogProfile(logEnv, 4);
      Vector rEnvSeed(nFree);
      for (Eigen::Index j = 0; j < nFree; ++j) rEnvSeed[j] = rSeed[j] * std::exp(logEnv[j]);
      applyLocalCapping(rEnvSeed, 2, 3);
      const value_type aEnv = maxFeasibleScale(rEnvSeed);
      if (std::isfinite(aEnv) && aEnv > 0.0) {
        Vector cand = rEnvSeed * (0.5 * aEnv);
        const value_type candF = quickObj(cand);
        if (candF < 0.85 * bestInitF) {
          bestInit = std::move(cand);
          bestInitF = candF;
          bestIsClose = false;
        }
      }
    }
    if (bestInit.size() == nFree) {
      r = std::move(bestInit);
      closeStart = bestIsClose;
      return true;
    }
  }

  // General Phase-I feasibility solver (handles constraints that exclude rest at interior points,
  // e.g., x_min(s) > 0, asymmetric acceleration bounds, or gravity exceeding torque without motion).
  // Minimize smooth squared-hinge violation:
  //   Phi(r) = 0.5 * sum_j max(0, c_j(r) + eps)^2
  // via damped banded Gauss-Newton (reusing BandedCholesky4!).
  r = rSeed;
  const value_type epsTarget = 1e-4;
  std::vector<value_type> Hbuf(static_cast<std::size_t>(nFree) * 4, 0.0);
  Vector grad(nFree), dr(nFree);
  m_chol.resize(nFree);

  auto evalViol = [&](const Vector& rc, value_type& maxC, value_type& worstS, value_type& phi,
                      Vector* outGrad, std::vector<value_type>* outH) {
    maxC = -infty;
    worstS = m_data.gridpoints[0];
    phi = 0.0;
    if (outGrad) outGrad->setZero();
    if (outH) std::fill(outH->begin(), outH->end(), 0.0);

    for (Eigen::Index j = 0; j < nFree; ++j) {
      if (!(rc[j] > 0.0)) {
        maxC = infty;
        phi = infty;
        return;
      }
      const value_type cUb = rc[j] - prob.rUpper[j];
      if (cUb > maxC) maxC = cUb;
      if (cUb + epsTarget > 0.0) {
        const value_type v = cUb + epsTarget;
        phi += 0.5 * v * v;
        if (outGrad) (*outGrad)[j] += v;
        if (outH) (*outH)[static_cast<std::size_t>(j) * 4] += 1.0;
      }
    }

    auto accumLinearViol = [&](Eigen::Index grp, value_type c, const value_type a[4],
                               value_type sign) {
      if (c > maxC) {
        maxC = c;
        worstS = m_data.gridpoints[std::min<Eigen::Index>(grp + 1, m_N)];
      }
      const value_type v = c + epsTarget;
      if (v > 0.0) {
        phi += 0.5 * v * v;
        if (outGrad)
          for (int d = 0; d < 4; ++d) (*outGrad)[grp + d] += (v * sign) * a[d];
        if (outH) addSymRank1(outH->data(), grp, 1.0, a);
      }
    };

    if (prob.nLinP > 0) {
      for (Eigen::Index grp = 0; grp < numGroups; ++grp) {
        const Eigen::Index r0 = prob.linPGroupBegin[static_cast<std::size_t>(grp)];
        const Eigen::Index r1 = prob.linPGroupBegin[static_cast<std::size_t>(grp + 1)];
        const value_type* rs = rc.data() + grp;
        for (Eigen::Index row = r0; row < r1; ++row) {
          const std::size_t ur = static_cast<std::size_t>(row);
          const value_type a[4] = {prob.linPA[0][ur], prob.linPA[1][ur], prob.linPA[2][ur],
                                   prob.linPA[3][ur]};
          const value_type val = dot4(a, rs);
          accumLinearViol(grp, val - prob.linPRhsHi[ur], a, 1.0);
          accumLinearViol(grp, -val - prob.linPRhsLo[ur], a, -1.0);
        }
      }
    }
    if (prob.nLin1 > 0) {
      for (Eigen::Index grp = 0; grp < numGroups; ++grp) {
        const Eigen::Index r0 = prob.lin1GroupBegin[static_cast<std::size_t>(grp)];
        const Eigen::Index r1 = prob.lin1GroupBegin[static_cast<std::size_t>(grp + 1)];
        const value_type* rs = rc.data() + grp;
        for (Eigen::Index row = r0; row < r1; ++row) {
          const std::size_t ur = static_cast<std::size_t>(row);
          const value_type a[4] = {prob.lin1A[0][ur], prob.lin1A[1][ur], prob.lin1A[2][ur],
                                   prob.lin1A[3][ur]};
          accumLinearViol(grp, dot4(a, rs) - prob.lin1Rhs[ur], a, 1.0);
        }
      }
    }

    if (prob.nNlSmp > 0) {
      for (Eigen::Index grp = 0; grp < numGroups; ++grp) {
        const Eigen::Index s0 = prob.nlSmpGroupBegin[static_cast<std::size_t>(grp)];
        const Eigen::Index s1 = prob.nlSmpGroupBegin[static_cast<std::size_t>(grp + 1)];
        const value_type* rs = rc.data() + grp;
        for (Eigen::Index s = s0; s < s1; ++s) {
          const std::size_t us = static_cast<std::size_t>(s);
          const value_type b[4] = {prob.nlSmpB[0][us], prob.nlSmpB[1][us], prob.nlSmpB[2][us],
                                   prob.nlSmpB[3][us]};
          const value_type xi = dot4(b, rs);
          if (!(xi > 0.0)) {
            maxC = infty;
            phi = infty;
            return;
          }
          const value_type si = std::sqrt(xi);
          const value_type inv2s = 0.5 / si;
          auto handleSide = [&](value_type sign, const value_type p[4], value_type psi,
                                value_type rhs) {
            const value_type c = sign * si * psi - rhs;
            if (c > maxC) {
              maxC = c;
              worstS = m_data.gridpoints[std::min<Eigen::Index>(grp + 1, m_N)];
            }
            const value_type v = c + epsTarget;
            if (v > 0.0) {
              phi += 0.5 * v * v;
              if (outGrad || outH) {
                value_type g4[4];
                const value_type wB = sign * psi * inv2s;
                const value_type wP = sign * si;
                for (int d = 0; d < 4; ++d) g4[d] = wP * p[d] + wB * b[d];
                if (outGrad)
                  for (int d = 0; d < 4; ++d) (*outGrad)[grp + d] += v * g4[d];
                if (outH) addSymRank1(outH->data(), grp, 1.0, g4);
              }
            }
          };
          for (Eigen::Index row = prob.nlSmpPBegin[us]; row < prob.nlSmpPEnd[us]; ++row) {
            const std::size_t ur = static_cast<std::size_t>(row);
            const value_type p[4] = {prob.nlPP[0][ur], prob.nlPP[1][ur], prob.nlPP[2][ur],
                                     prob.nlPP[3][ur]};
            const value_type psi = dot4(p, rs) + prob.nlPE[ur];
            handleSide(1.0, p, psi, prob.nlPRhsHi[ur]);
            handleSide(-1.0, p, psi, prob.nlPRhsLo[ur]);
          }
          for (Eigen::Index row = prob.nlSmp1Begin[us]; row < prob.nlSmp1End[us]; ++row) {
            const std::size_t ur = static_cast<std::size_t>(row);
            const value_type p[4] = {prob.nl1P[0][ur], prob.nl1P[1][ur], prob.nl1P[2][ur],
                                     prob.nl1P[3][ur]};
            const value_type psi = dot4(p, rs) + prob.nl1E[ur];
            handleSide(prob.nl1Sign[ur], p, psi, prob.nl1Rhs[ur]);
          }
        }
      }
    }

    for (const EndpointSample& es : prob.epSamples) {
      const value_type* rs = rc.data() + es.colStart;
      const value_type x = dot4(es.bx.data(), rs);
      const value_type a = dot4(es.ba.data(), rs);
      const EndpointKinematics ek = evalEndpointQuintic(es.D, es.theta, x, a, es.zeroA0);
      if (!ek.valid) {
        maxC = infty;
        phi = infty;
        return;
      }
      const value_type epPos = es.isStart ? m_data.gridpoints[0] : m_data.gridpoints[m_N];
      for (std::size_t idx = es.rowBegin; idx < es.rowEnd; ++idx) {
        const EndpointRow& ep = prob.epRows[idx];
        const value_type val = ep.isSecondOrder ? (ep.Fa * ek.sdd + ep.Fb * ek.sd * ek.sd)
                                                : (ep.Fa * ek.sddd + ep.Fb * ek.sd * ek.sdd +
                                                   ep.Fc * ek.sd * ek.sd * ek.sd + ep.Fe * ek.sd);
        const value_type c = val - ep.rhs;
        if (c > maxC) {
          maxC = c;
          worstS = epPos;
        }
        const value_type v = c + epsTarget;
        if (v > 0.0) {
          phi += 0.5 * v * v;
          if (outGrad || outH) {
            value_type dcdx = 0.0, dcda = 0.0;
            if (ep.isSecondOrder) {
              dcdx = ep.Fa * ek.dsdd_dx + 2.0 * ep.Fb * ek.sd * ek.dsd_dx;
              dcda = ep.Fa * ek.dsdd_da + 2.0 * ep.Fb * ek.sd * ek.dsd_da;
            } else {
              const value_type dcdsd = ep.Fb * ek.sdd + 3.0 * ep.Fc * ek.sd * ek.sd + ep.Fe;
              const value_type dcdsdd = ep.Fb * ek.sd;
              dcdx = ep.Fa * ek.dsddd_dx + dcdsd * ek.dsd_dx + dcdsdd * ek.dsdd_dx;
              dcda = ep.Fa * ek.dsddd_da + dcdsd * ek.dsd_da + dcdsdd * ek.dsdd_da;
            }
            value_type g4[4];
            for (int d = 0; d < 4; ++d)
              g4[d] = dcdx * es.bx[static_cast<std::size_t>(d)] +
                      dcda * es.ba[static_cast<std::size_t>(d)];
            if (outGrad)
              for (int d = 0; d < 4; ++d) (*outGrad)[es.colStart + d] += v * g4[d];
            if (outH) addSymRank1(outH->data(), es.colStart, 1.0, g4);
          }
        }
      }
    }
  };

  for (int it = 0; it < 40; ++it) {
    value_type maxC = 0, worstS = 0, phi = 0;
    evalViol(r, maxC, worstS, phi, &grad, &Hbuf);
    failPos = worstS;
    if (maxC < -1e-9) return true;  // strictly interior feasible point found!

    value_type reg = 1e-6;
    bool factored = false;
    for (int tries = 0; tries < 8; ++tries) {
      m_chol.loadFrom(Hbuf, reg);
      if (m_chol.factorize(1e-16)) {
        factored = true;
        break;
      }
      reg *= 10.0;
    }
    if (!factored) break;
    dr = -grad;
    m_chol.solveInPlace(dr);

    value_type alpha = 1.0;
    for (Eigen::Index j = 0; j < nFree; ++j)
      alpha = std::min(alpha, maxStepPositive(r[j], dr[j], 0.95));
    bool accepted = false;
    for (int ls = 0; ls < 16; ++ls) {
      Vector rTrial = r + alpha * dr;
      value_type maxCT = 0, worstST = 0, phiT = 0;
      evalViol(rTrial, maxCT, worstST, phiT, nullptr, nullptr);
      if (phiT < phi) {
        r = std::move(rTrial);
        accepted = true;
        break;
      }
      alpha *= 0.5;
    }
    if (!accepted) break;
  }

  value_type maxC = 0, worstS = 0, phi = 0;
  evalViol(r, maxC, worstS, phi, nullptr, nullptr);
  failPos = worstS;
  if (maxC < -1e-12) return true;
  infeasible = true;
  return false;
}

bool TimeOptCore::tryCoarseWarmStart(const Problem& fineProb, Vector& rRefined) {
  const Vector& g = m_data.gridpoints;
  const Eigen::Index N = m_N;
  if (N < 32 || fineProb.spline.breakpoints().size() != N + 1) return false;

  const Eigen::Index stride = (N >= 140) ? 4 : 3;

  // Select coarse grid indices (always keeping 0, 1, N-1, N so endpoint QuinticSpline spans match
  // identically) and collect dropped fine breakpoints for exact Boehm knot refinement.
  std::vector<Eigen::Index> keptIdx;
  keptIdx.reserve(static_cast<std::size_t>(N / stride + 6));
  keptIdx.push_back(0);
  keptIdx.push_back(1);
  const Eigen::Index minTailGap = std::max<Eigen::Index>(2, stride / 2);
  for (Eigen::Index i = 1 + stride; i < N - 1; i += stride) {
    if (N - 1 - i >= minTailGap) keptIdx.push_back(i);
  }
  keptIdx.push_back(N - 1);
  keptIdx.push_back(N);
  const Eigen::Index Nc = static_cast<Eigen::Index>(keptIdx.size()) - 1;
  if (Nc < 5 || Nc >= N - 4) return false;

  const Vector& fineBreaks = fineProb.spline.breakpoints();
  Vector coarseBreaks(Nc + 1);
  std::vector<value_type> droppedKnots;
  droppedKnots.reserve(static_cast<std::size_t>(N - Nc));
  {
    std::size_t c = 0;
    for (Eigen::Index i = 0; i <= N; ++i) {
      if (c < keptIdx.size() && keptIdx[c] == i) {
        coarseBreaks[static_cast<Eigen::Index>(c)] = fineBreaks[i];
        ++c;
      } else {
        droppedKnots.push_back(fineBreaks[i]);
      }
    }
  }

  Problem cprob;
  bool staticInfeasible = false;
  value_type failPos = g[0];
  BuildContext cctx{cprob, staticInfeasible, failPos};
  cctx.s0 = g[0];
  cctx.S = fineProb.sSpan;
  cctx.invS = 1.0 / cctx.S;
  cctx.invS2 = cctx.invS * cctx.invS;
  cprob.xRef = fineProb.xRef;
  cprob.sSpan = fineProb.sSpan;
  cprob.zeroEndA0 = fineProb.zeroEndA0;
  cprob.zeroEndAN = fineProb.zeroEndAN;
  cprob.spline.init(coarseBreaks);
  cctx.nFree = cprob.spline.numControls() - 2;
  cprob.nFree = cctx.nFree;
  cprob.rUpper.setConstant(cctx.nFree, m_xCap / cprob.xRef);
  cctx.thirdOrder = true;
  cctx.useQuintic = !constantAccelerationOutput();
  cctx.epQuintic0 = cctx.useQuintic && N >= 2;
  cctx.epQuinticN = cctx.useQuintic && N >= 2;
  cctx.modelTight = limitsEnforced() ? (1.0 - kModelMargin) : 1.0;
  cctx.absXTol = detail::kAbsTol * cprob.xRef;
  cctx.xRef32 = cprob.xRef * std::sqrt(cprob.xRef);
  cctx.xRef12 = std::sqrt(cprob.xRef);

  // Pre-evaluate coarse basis at all fine gridpoints g[0..N].
  const std::size_t uN1 = static_cast<std::size_t>(N + 1);
  cctx.gridCol.resize(uN1);
  cctx.gridB.resize(uN1);
  cctx.gridDb.resize(uN1);
  cctx.gridDdb.resize(uN1);
  for (Eigen::Index i = 0; i <= N; ++i) {
    const std::size_t ui = static_cast<std::size_t>(i);
    cctx.evalBasis(g[i], cctx.gridCol[ui], cctx.gridB[ui], cctx.gridDb[ui], cctx.gridDdb[ui]);
  }

  // Objective quadrature on coarse spans.
  static constexpr value_type kGL2[2] = {0.21132486540518713, 0.7886751345948129};
  cprob.obj.reserve(static_cast<std::size_t>(2 * Nc));
  for (Eigen::Index c = 0; c < Nc; ++c) {
    const value_type sA = g[keptIdx[static_cast<std::size_t>(c)]];
    const value_type sB = g[keptIdx[static_cast<std::size_t>(c + 1)]];
    const value_type h = sB - sA;
    if (c == 0 && cprob.zeroEndA0) {
      cprob.obj.push_back({cctx.gridCol[1], cctx.gridB[1], 3.0 * h * cctx.invS});
    } else if (c == 0) {
      for (int q = 0; q < 2; ++q) {
        const value_type eta = kGL2[q];
        Eigen::Index cs = 0;
        std::array<value_type, 4> b, db, ddb;
        cctx.evalBasis(sA + h * eta * eta, cs, b, db, ddb);
        cprob.obj.push_back({cs, b, h * eta * cctx.invS});
      }
    } else if (c == Nc - 1 && cprob.zeroEndAN) {
      const std::size_t uLast = static_cast<std::size_t>(N - 1);
      cprob.obj.push_back({cctx.gridCol[uLast], cctx.gridB[uLast], 3.0 * h * cctx.invS});
    } else if (c == Nc - 1) {
      for (int q = 0; q < 2; ++q) {
        const value_type eta = kGL2[q];
        Eigen::Index cs = 0;
        std::array<value_type, 4> b, db, ddb;
        cctx.evalBasis(sB - h * eta * eta, cs, b, db, ddb);
        cprob.obj.push_back({cs, b, h * eta * cctx.invS});
      }
    } else {
      for (int q = 0; q < 2; ++q) {
        Eigen::Index cs = 0;
        std::array<value_type, 4> b, db, ddb;
        cctx.evalBasis(sA + h * kGL2[q], cs, b, db, ddb);
        cprob.obj.push_back({cs, b, 0.5 * h * cctx.invS});
      }
    }
  }

  // Pick gridpoints to enforce in coarse problem: every 2nd gridpoint plus all endpoints,
  // limit steps, and sharp q''' jumps/peaks (keeps ~50-60% of grid rows while preserving corners).
  std::vector<uint8_t> keepRow(uN1, 0);
  keepRow[0] = keepRow[1] = keepRow[static_cast<std::size_t>(N - 1)] =
      keepRow[static_cast<std::size_t>(N)] = 1;
  for (Eigen::Index i = 2; i <= N - 2; ++i) {
    const std::size_t ui = static_cast<std::size_t>(i);
    if ((i & 1) == 0 || m_limitSteps->stepsAt(i)) {
      keepRow[ui] = 1;
      continue;
    }
    const value_type nm = m_dddqStart[ui].cwiseAbs().maxCoeff();
    const value_type nmPrev = m_dddqEnd[ui - 1].cwiseAbs().maxCoeff();
    const value_type ref = std::max({nm, nmPrev, value_type(1e-30)});
    if ((m_dddqStart[ui] - m_dddqEnd[ui - 1]).cwiseAbs().maxCoeff() > 0.05 * ref) {
      keepRow[ui] = 1;
      continue;
    }
    const value_type nbMax = std::max(m_dddqStart[ui - 1].cwiseAbs().maxCoeff(),
                                      m_dddqStart[ui + 1].cwiseAbs().maxCoeff());
    if (nm > 1.15 * nbMax) keepRow[ui] = 1;
  }

  // 2nd-order constraints at selected gridpoints (zero m_path->eval calls; reuses m_params).
  cctx.linPairs.reserve(uN1 * 3);
  cctx.linOnes.reserve(uN1 * 3);
  cctx.gridBounds.assign(uN1, Bounds2D{});
  auto pushLinearPair = [&](Eigen::Index cs, const std::array<value_type, 4>& a, value_type rhsHi,
                            bool hasHi, value_type rhsLo, bool hasLo, value_type pos) {
    return cctx.pushLinearPair(cs, a, rhsHi, hasHi, rhsLo, hasLo, pos);
  };
  auto pushLinearRow = [&](Eigen::Index cs, const std::array<value_type, 4>& a, value_type rhs,
                           value_type pos) { return cctx.pushLinearRow(cs, a, rhs, pos); };
  Pruner2D& pruner = cctx.pruner;
  for (Eigen::Index i = 0; i <= N; ++i) {
    const std::size_t ui = static_cast<std::size_t>(i);
    if (!keepRow[ui]) continue;
    const bool isEnd = (i == 0 || i == N);
    const bool skipEndpointU = (i == 0 && cctx.epQuintic0) || (i == N && cctx.epQuinticN);
    if (skipEndpointU) continue;
    pruner.reset(0.0, m_xCap);
    value_type xLo = 0.0, xHi = m_xCap;
    value_type uLo = -infty, uHi = infty;
    for (const ConstraintParams& p : m_params) {
      const value_type kappa = limitScale(p.cid, i);
      if (p.hasXbounds) {
        xLo = std::max(xLo, kappa * kappa * p.xbound[ui][0]);
        xHi = std::min(xHi, kappa * kappa * p.xbound[ui][1]);
      }
      if (p.hasUbounds) {
        uLo = std::max(uLo, kappa * p.ubound[ui][0]);
        uHi = std::min(uHi, kappa * p.ubound[ui][1]);
      }
      if (p.hasLinear()) {
        const Eigen::Index nr = p.G.rows();
        const value_type* fa = p.Fa.col(i).data();
        const value_type* fb = p.Fb.col(i).data();
        const value_type* fc = p.hasStaticFc() ? p.Fc.col(i).data() : nullptr;
        const value_type* gv = p.G.col(i).data();
        const Eigen::Index half = nr / 2;
        bool splitPaired = (nr >= 2 && (nr % 2 == 0));
        if (splitPaired) {
          for (Eigen::Index r = 0; r < half; ++r)
            if (fa[r] != -fa[r + half] || fb[r] != -fb[r + half]) {
              splitPaired = false;
              break;
            }
        }
        if (splitPaired) {
          for (Eigen::Index k = 0; k < half; ++k) {
            const value_type rhsHi =
                scaledHeadroom(kappa * cctx.modelTight, gv[k], fc ? fc[k] : 0.0);
            const value_type rhsLo =
                scaledHeadroom(kappa * cctx.modelTight, gv[k + half], fc ? fc[k + half] : 0.0);
            if (!pruner.addPair(fa[k], fb[k], rhsHi, true, rhsLo, true)) return false;
          }
        } else {
          for (Eigen::Index r = 0; r < nr; ++r) {
            const value_type rhs = scaledHeadroom(kappa * cctx.modelTight, gv[r], fc ? fc[r] : 0.0);
            if (!pruner.addOne(fa[r], fb[r], rhs)) return false;
          }
        }
      }
    }
    pruner.tightenX(xLo, xLo > 0.0, xHi, std::isfinite(xHi));
    const bool hasUHi = uHi<kUBoundInactive, hasULo = uLo> - kUBoundInactive;
    if (hasUHi || hasULo) {
      if (!pruner.addPair(1.0, 0.0, uHi * cctx.modelTight, hasUHi, -uLo * cctx.modelTight, hasULo))
        return false;
    }
    if (!pruner.pruneAndEmit(cctx.gridCol[ui], cctx.gridB[ui], cctx.gridDb[ui], cprob.xRef, g[i],
                             /*emitX=*/!isEnd, /*fixedZeroX=*/isEnd, pushLinearPair, pushLinearRow,
                             cctx.gridBounds[ui]))
      return false;
  }

  // Endpoint monotonicity rows at g[1] and g[N-1].
  addEndpointMonotonicityRows(cctx);
  packLinearRows(cctx);

  // 3rd-order constraints at selected gridpoints (no midSamples; zero m_path->eval calls).
  const Eigen::Index numGroupsC = cctx.nFree - 3;
  cprob.nlSmpGroupBegin.assign(static_cast<std::size_t>(numGroupsC + 1), 0);
  cprob.nlPGroupBegin.assign(static_cast<std::size_t>(numGroupsC + 1), 0);
  cprob.nl1GroupBegin.assign(static_cast<std::size_t>(numGroupsC + 1), 0);
  const Eigen::Index dof = m_path->dof();
  cctx.jLo.resize(dof);
  cctx.jHi.resize(dof);
  cctx.jtLo.resize(dof);
  cctx.jtHi.resize(dof);
  cctx.jerkOrder.reserve(static_cast<std::size_t>(dof));
  cctx.jerkCerts.reserve(static_cast<std::size_t>(dof));
  cctx.jerkScore.resize(static_cast<std::size_t>(dof));
  for (Eigen::Index k = 0; k < N; ++k) {
    const std::size_t uk = static_cast<std::size_t>(k);
    if (k > 0 && keepRow[uk]) {
      if (!addThirdOrderAtPoint(cctx, k, g[k], cctx.gridCol[uk], cctx.gridB[uk], cctx.gridDb[uk],
                                cctx.gridDdb[uk], m_dq[uk], m_ddq[uk], m_dddqStart[uk], uk, false,
                                0))
        return false;
    }
    if (k + 1 < N && keepRow[uk + 1]) {
      const std::size_t uk1 = uk + 1;
      const value_type dddRef =
          std::max({m_dddqEnd[uk].cwiseAbs().maxCoeff(), m_dddqStart[uk1].cwiseAbs().maxCoeff(),
                    value_type(1e-30)});
      if ((m_dddqEnd[uk] - m_dddqStart[uk1]).cwiseAbs().maxCoeff() > 1e-4 * dddRef ||
          m_limitSteps->stepsAt(k + 1)) {
        if (!addThirdOrderAtPoint(cctx, k, g[k + 1] - detail::kOneSidedOffset * m_deltas[k],
                                  cctx.gridCol[uk1], cctx.gridB[uk1], cctx.gridDb[uk1],
                                  cctx.gridDdb[uk1], m_dq[uk1], m_ddq[uk1], m_dddqEnd[uk], uk1,
                                  false, 1))
          return false;
      }
    }
  }
  packNonlinearRows(cctx);

  // Reuse fineProb's already-evaluated EndpointQuintic rows, remapping only bx/ba to coarse spline.
  cprob.epRows = fineProb.epRows;
  cprob.nEp = fineProb.nEp;
  cprob.epSamples = fineProb.epSamples;
  for (EndpointSample& es : cprob.epSamples) {
    const std::size_t uKnot = es.isStart ? 1 : static_cast<std::size_t>(N - 1);
    const value_type aSign = es.isStart ? 0.5 : -0.5;
    es.colStart = cctx.gridCol[uKnot];
    for (int d = 0; d < 4; ++d) {
      const std::size_t ud = static_cast<std::size_t>(d);
      es.bx[ud] = cctx.gridB[uKnot][ud] * cprob.xRef;
      es.ba[ud] = aSign * cctx.gridDb[uKnot][ud] * cprob.xRef;
    }
  }

  // Subsample fineProb.rSweep and rEnv onto coarse Greville abscissae.
  auto subsampleFromFine = [&](const Vector& fineVec, Vector& outVec) {
    if (fineVec.size() != fineProb.nFree) return;
    outVec.resize(cctx.nFree);
    for (Eigen::Index j = 0; j < cctx.nFree; ++j) {
      const value_type u =
          std::clamp(cprob.spline.greville(j + 1), value_type(1e-12), value_type(1.0 - 1e-12));
      const detail::CubicBSplineSample smp = fineProb.spline.eval(u);
      Eigen::Index cs = 0;
      std::array<value_type, 4> b;
      mapToFreeControls(smp.span, fineProb.nFree, smp.b, cs, b);
      const value_type val = dot4(b.data(), fineVec.data() + cs);
      outVec[j] = std::clamp(val, value_type(1e-12), cprob.rUpper[j] * 0.99);
    }
  };
  subsampleFromFine(fineProb.rSweep, cprob.rSweep);
  subsampleFromFine(fineProb.rEnv, cprob.rEnv);

  Vector rCoarse;
  bool cInfeas = false, cClose = false;
  value_type cFail = g[0];
  if (!findInitialFeasible(cprob, rCoarse, cInfeas, cFail, cClose, /*allowCoarse=*/false))
    return false;
  const int savedIters = m_lastIterations;
  const ReturnCode rc =
      solveIPM(cprob, rCoarse, cClose, /*tolOverride=*/5e-2, /*maxIterOverride=*/16);
  m_lastIterations = savedIters;
  if (rc != ReturnCode::OK) return false;

  // Exact Boehm knot refinement maps rCoarse identically into fineProb's B-spline space.
  Vector fullCoarse(cprob.nFree + 2);
  fullCoarse[0] = 0.0;
  fullCoarse.segment(1, cprob.nFree) = rCoarse;
  fullCoarse[cprob.nFree + 1] = 0.0;
  const Vector fullFine = cprob.spline.refineControls(fullCoarse, droppedKnots);
  if (fullFine.size() != fineProb.nFree + 2) return false;
  rRefined = fullFine.segment(1, fineProb.nFree);
  return rRefined.allFinite() && (rRefined.array() > 0.0).all();
}

ReturnCode TimeOptCore::solveIPM(const Problem& prob, Vector& r, bool closeStart,
                                 value_type tolOverride, int maxIterOverride) {
  const Eigen::Index n = prob.nFree;
  const Eigen::Index nLinP = prob.nLinP;
  const Eigen::Index nLin1 = prob.nLin1;
  const Eigen::Index nNlP = prob.nNlP;
  const Eigen::Index nNl1 = prob.nNl1;
  const Eigen::Index nEp = prob.nEp;
  const Eigen::Index nNlSmp = prob.nNlSmp;
  const Eigen::Index nP = nLinP + nNlP;
  const Eigen::Index n1 = nLin1 + nNl1 + nEp;
  const Eigen::Index mTotal = 2 * nP + n1;
  const Eigen::Index nComp = mTotal + 2 * n;  // mTotal inequalities + n lower + n upper bounds

  // Unified flat colStart indices and Jacobians:
  //   Paired [0..nP):    [0, nLinP) linear paired,     [nLinP, nP) nonlinear paired.
  //   One-sided [0..n1): [0, nLin1) linear one-sided,  [nLin1, nLin1+nNl1) nonlinear one-sided,
  //                      [nLin1+nNl1, n1) endpoint QuinticSpline rows.
  std::vector<int32_t> colP(static_cast<std::size_t>(nP));
  if (nLinP > 0) std::copy_n(prob.linPCol.data(), nLinP, colP.data());
  if (nNlP > 0) std::copy_n(prob.nlPCol.data(), nNlP, colP.data() + nLinP);

  std::vector<int32_t> col1(static_cast<std::size_t>(n1));
  if (nLin1 > 0) std::copy_n(prob.lin1Col.data(), nLin1, col1.data());
  if (nNl1 > 0) std::copy_n(prob.nl1Col.data(), nNl1, col1.data() + nLin1);
  if (nEp > 0) {
    Eigen::Index epOff = nLin1 + nNl1;
    for (const EndpointSample& es : prob.epSamples) {
      const int32_t c32 = static_cast<int32_t>(es.colStart);
      for (std::size_t idx = es.rowBegin; idx < es.rowEnd; ++idx)
        col1[static_cast<std::size_t>(epOff++)] = c32;
    }
  }

  std::vector<value_type> PG[4];
  std::vector<value_type> OG[4];
  for (int d = 0; d < 4; ++d) {
    PG[d].resize(static_cast<std::size_t>(nP));
    if (nLinP > 0) std::copy_n(prob.linPA[d].data(), nLinP, PG[d].data());
    OG[d].resize(static_cast<std::size_t>(n1));
    if (nLin1 > 0) std::copy_n(prob.lin1A[d].data(), nLin1, OG[d].data());
  }

  // Unified flat margins, cached inverse margins, dual multipliers, and per-iteration scratch.
  Vector mPHi(nP), mPLo(nP), invMPHi(nP), invMPLo(nP), lamPHi(nP), lamPLo(nP);
  Vector crossPHi(nP), crossPLo(nP), dlamPHi(nP), dlamPLo(nP);
  Vector gdrP(nP), wDualP(nP), wHP(nP), wRhsP(nP);

  Vector m1(n1), invM1(n1), lam1(n1), cross1(n1), dlam1(n1);
  Vector gdr1(n1), wDual1(n1), wH1(n1), wRhs1(n1);

  Vector zLo(n), zHi(n), invR(n), invVHi(n);
  Vector gradF(n), rDual(n), rhs(n), drAff(n), dr(n);
  Vector crossZLo(n), crossZHi(n), dzLo(n), dzHi(n);
  std::vector<value_type> Hgn(static_cast<std::size_t>(n) * 4);

  // Cached nonlinear sample sqrt(x), 0.5/sqrt(x), row psi = p^T r + e, and endpoint kinematics
  // (swapped on accept so Step 1B never recomputes sqrt or evalEndpointQuintic).
  Vector smpSi(nNlSmp), smpInv2s(nNlSmp), smpSiT(nNlSmp), smpInv2sT(nNlSmp);
  Vector psiP(nNlP), psiPT(nNlP), psi1(nNl1), psi1T(nNl1);
  std::vector<EndpointKinematics> epKin(prob.epSamples.size()), epKinT(prob.epSamples.size());

  // SoA view of objective quadrature samples for flat SIMD sqrt/division.
  const Eigen::Index nObj = static_cast<Eigen::Index>(prob.obj.size());
  std::vector<int32_t> objSpan(static_cast<std::size_t>(nObj));
  std::vector<value_type> objW(static_cast<std::size_t>(nObj));
  std::vector<value_type> objB[4];
  for (int d = 0; d < 4; ++d) objB[d].resize(static_cast<std::size_t>(nObj));
  for (Eigen::Index i = 0; i < nObj; ++i) {
    const std::size_t ui = static_cast<std::size_t>(i);
    const ObjSample& os = prob.obj[ui];
    objSpan[ui] = static_cast<int32_t>(os.span);
    objW[ui] = os.w;
    for (int d = 0; d < 4; ++d) objB[d][ui] = os.b[static_cast<std::size_t>(d)];
  }

  m_chol.resize(n);

  // Evaluate objective f(r) and optionally gradient/Hessian; returns false if any x_q <= 0.
  auto evalObjective = [&](const Vector& rc, value_type& fOut, Vector* gOut,
                           std::vector<value_type>* Hout) -> bool {
    const value_type* VEGAM_TO_RESTRICT rv = rc.data();
    const value_type *VEGAM_TO_RESTRICT ob0 = objB[0].data(),
                                        *VEGAM_TO_RESTRICT ob1 = objB[1].data(),
                                        *VEGAM_TO_RESTRICT ob2 = objB[2].data(),
                                        *VEGAM_TO_RESTRICT ob3 = objB[3].data();
    const value_type* VEGAM_TO_RESTRICT ow = objW.data();
    const int32_t* VEGAM_TO_RESTRICT spans = objSpan.data();
    value_type fAcc = 0.0;
    if (gOut) gOut->setZero();
    alignas(32) value_type xB[kSimdBlock], gsB[kSimdBlock], hsB[kSimdBlock];
    for (Eigen::Index base = 0; base < nObj; base += kSimdBlock) {
      const Eigen::Index len = std::min(kSimdBlock, nObj - base);
      if (!gOut) {
#pragma omp simd reduction(+ : fAcc)
        for (Eigen::Index i = 0; i < len; ++i) {
          const Eigen::Index q = base + i;
          const int32_t c = spans[q];
          const value_type x =
              ob0[q] * rv[c] + ob1[q] * rv[c + 1] + ob2[q] * rv[c + 2] + ob3[q] * rv[c + 3];
          xB[i] = x;
          fAcc += ow[q] / std::sqrt(std::fabs(x) + 1e-300);
        }
        if (!(minBlock(xB, len, infty) > 0.0)) return false;
      } else {
#pragma omp simd reduction(+ : fAcc)
        for (Eigen::Index i = 0; i < len; ++i) {
          const Eigen::Index q = base + i;
          const int32_t c = spans[q];
          const value_type x =
              ob0[q] * rv[c] + ob1[q] * rv[c + 1] + ob2[q] * rv[c + 2] + ob3[q] * rv[c + 3];
          xB[i] = x;
          const value_type safeX = std::fabs(x) + 1e-300;
          const value_type invSqrt = 1.0 / std::sqrt(safeX);
          const value_type fTerm = ow[q] * invSqrt;
          fAcc += fTerm;
          const value_type invX = 1.0 / safeX;
          gsB[i] = -0.5 * fTerm * invX;
          hsB[i] = 0.75 * fTerm * invX * invX;
        }
        if (!(minBlock(xB, len, infty) > 0.0)) return false;
        value_type* gData = gOut->data();
        value_type* hData = Hout ? Hout->data() : nullptr;
        for (Eigen::Index i = 0; i < len; ++i) {
          const Eigen::Index q = base + i;
          const int32_t c = spans[q];
          const value_type gs = gsB[i];
          const value_type b0 = ob0[q], b1 = ob1[q], b2 = ob2[q], b3 = ob3[q];
          value_type* gDst = gData + c;
          gDst[0] += gs * b0;
          gDst[1] += gs * b1;
          gDst[2] += gs * b2;
          gDst[3] += gs * b3;
          if (hData) {
            const value_type bArr[4] = {b0, b1, b2, b3};
            addSymRank1(hData, c, hsB[i], bArr);
          }
        }
      }
    }
    fOut = fAcc;
    return std::isfinite(fOut);
  };

  // Flat 64-row SIMD linear margin evaluation; returns false if any margin <= minMargin.
  auto evalLinearMargins = [&](const Vector& rc, Vector& mPHiOut, Vector& mPLoOut, Vector& m1Out,
                               value_type minMargin) -> bool {
    if (!rc.allFinite()) return false;
    const value_type* VEGAM_TO_RESTRICT rv = rc.data();
    alignas(32) value_type minB[kSimdBlock];
    if (nLinP > 0) {
      const value_type *VEGAM_TO_RESTRICT a0 = prob.linPA[0].data(),
                                          *VEGAM_TO_RESTRICT a1 = prob.linPA[1].data(),
                                          *VEGAM_TO_RESTRICT a2 = prob.linPA[2].data(),
                                          *VEGAM_TO_RESTRICT a3 = prob.linPA[3].data();
      const value_type *VEGAM_TO_RESTRICT rHi = prob.linPRhsHi.data(),
                                          *VEGAM_TO_RESTRICT rLo = prob.linPRhsLo.data();
      const int32_t* VEGAM_TO_RESTRICT cols = prob.linPCol.data();
      value_type *VEGAM_TO_RESTRICT outHi = mPHiOut.data(),
                                    *VEGAM_TO_RESTRICT outLo = mPLoOut.data();
      for (Eigen::Index base = 0; base < nLinP; base += kSimdBlock) {
        const Eigen::Index len = std::min(kSimdBlock, nLinP - base);
#pragma omp simd
        for (Eigen::Index i = 0; i < len; ++i) {
          const Eigen::Index row = base + i;
          const int32_t c = cols[row];
          const value_type val =
              a0[row] * rv[c] + a1[row] * rv[c + 1] + a2[row] * rv[c + 2] + a3[row] * rv[c + 3];
          const value_type mh = rHi[row] - val;
          const value_type ml = rLo[row] + val;
          outHi[row] = mh;
          outLo[row] = ml;
          minB[i] = mh < ml ? mh : ml;
        }
        if (!(minBlock(minB, len, infty) > minMargin)) return false;
      }
    }
    if (nLin1 > 0) {
      const value_type *VEGAM_TO_RESTRICT a0 = prob.lin1A[0].data(),
                                          *VEGAM_TO_RESTRICT a1 = prob.lin1A[1].data(),
                                          *VEGAM_TO_RESTRICT a2 = prob.lin1A[2].data(),
                                          *VEGAM_TO_RESTRICT a3 = prob.lin1A[3].data();
      const value_type* VEGAM_TO_RESTRICT rhsV = prob.lin1Rhs.data();
      const int32_t* VEGAM_TO_RESTRICT cols = prob.lin1Col.data();
      value_type* VEGAM_TO_RESTRICT out = m1Out.data();
      for (Eigen::Index base = 0; base < nLin1; base += kSimdBlock) {
        const Eigen::Index len = std::min(kSimdBlock, nLin1 - base);
#pragma omp simd
        for (Eigen::Index i = 0; i < len; ++i) {
          const Eigen::Index row = base + i;
          const int32_t c = cols[row];
          const value_type m = rhsV[row] - (a0[row] * rv[c] + a1[row] * rv[c + 1] +
                                            a2[row] * rv[c + 2] + a3[row] * rv[c + 3]);
          out[row] = m;
          minB[i] = m;
        }
        if (!(minBlock(minB, len, infty) > minMargin)) return false;
      }
    }
    return true;
  };

  // Flat 64-row SIMD nonlinear (interior 3rd-order + endpoint QuinticSpline) margin eval, also
  // caching sample sqrt(x), 0.5/sqrt(x), row psi = p^T r + e, and endpoint kinematics for
  // zero-recompute Step 1B Jacobians.
  auto evalNonlinearMargins = [&](const Vector& rc, Vector& mPHiOut, Vector& mPLoOut, Vector& m1Out,
                                  Vector& siOut, Vector& inv2sOut, Vector& psiPOut, Vector& psi1Out,
                                  std::vector<EndpointKinematics>& epKinOut,
                                  value_type minMargin) -> bool {
    if (!rc.allFinite()) return false;
    const value_type* VEGAM_TO_RESTRICT rv = rc.data();
    alignas(32) value_type minB[kSimdBlock];
    if (nNlSmp > 0) {
      const value_type *VEGAM_TO_RESTRICT sb0 = prob.nlSmpB[0].data(),
                                          *VEGAM_TO_RESTRICT sb1 = prob.nlSmpB[1].data(),
                                          *VEGAM_TO_RESTRICT sb2 = prob.nlSmpB[2].data(),
                                          *VEGAM_TO_RESTRICT sb3 = prob.nlSmpB[3].data();
      const int32_t* VEGAM_TO_RESTRICT sCols = prob.nlSmpCol.data();
      value_type *VEGAM_TO_RESTRICT ssi = siOut.data(), *VEGAM_TO_RESTRICT si2 = inv2sOut.data();
      for (Eigen::Index base = 0; base < nNlSmp; base += kSimdBlock) {
        const Eigen::Index len = std::min(kSimdBlock, nNlSmp - base);
#pragma omp simd
        for (Eigen::Index i = 0; i < len; ++i) {
          const Eigen::Index s = base + i;
          const int32_t c = sCols[s];
          const value_type xi =
              sb0[s] * rv[c] + sb1[s] * rv[c + 1] + sb2[s] * rv[c + 2] + sb3[s] * rv[c + 3];
          minB[i] = xi;
          const value_type si = std::sqrt(std::fabs(xi) + 1e-300);
          ssi[s] = si;
          si2[s] = 0.5 / si;
        }
        if (!(minBlock(minB, len, infty) > 0.0)) return false;
      }

      if (nNlP > 0) {
        const value_type *VEGAM_TO_RESTRICT pp0 = prob.nlPP[0].data(),
                                            *VEGAM_TO_RESTRICT pp1 = prob.nlPP[1].data(),
                                            *VEGAM_TO_RESTRICT pp2 = prob.nlPP[2].data(),
                                            *VEGAM_TO_RESTRICT pp3 = prob.nlPP[3].data();
        const value_type *VEGAM_TO_RESTRICT pe = prob.nlPE.data(),
                                            *VEGAM_TO_RESTRICT rHi = prob.nlPRhsHi.data(),
                                            *VEGAM_TO_RESTRICT rLo = prob.nlPRhsLo.data();
        const int32_t *VEGAM_TO_RESTRICT cols = prob.nlPCol.data(),
                                         *VEGAM_TO_RESTRICT smps = prob.nlPSmp.data();
        value_type *VEGAM_TO_RESTRICT outHi = mPHiOut.data() + nLinP,
                                      *VEGAM_TO_RESTRICT outLo = mPLoOut.data() + nLinP,
                                      *VEGAM_TO_RESTRICT pOut = psiPOut.data();
        for (Eigen::Index base = 0; base < nNlP; base += kSimdBlock) {
          const Eigen::Index len = std::min(kSimdBlock, nNlP - base);
#pragma omp simd
          for (Eigen::Index i = 0; i < len; ++i) {
            const Eigen::Index row = base + i;
            const int32_t c = cols[row];
            const value_type ps = pp0[row] * rv[c] + pp1[row] * rv[c + 1] + pp2[row] * rv[c + 2] +
                                  pp3[row] * rv[c + 3] + pe[row];
            pOut[row] = ps;
            const value_type val = ssi[smps[row]] * ps;
            const value_type mh = rHi[row] - val;
            const value_type ml = rLo[row] + val;
            outHi[row] = mh;
            outLo[row] = ml;
            minB[i] = mh < ml ? mh : ml;
          }
          if (!(minBlock(minB, len, infty) > minMargin)) return false;
        }
      }

      if (nNl1 > 0) {
        const value_type *VEGAM_TO_RESTRICT o1p0 = prob.nl1P[0].data(),
                                            *VEGAM_TO_RESTRICT o1p1 = prob.nl1P[1].data(),
                                            *VEGAM_TO_RESTRICT o1p2 = prob.nl1P[2].data(),
                                            *VEGAM_TO_RESTRICT o1p3 = prob.nl1P[3].data();
        const value_type *VEGAM_TO_RESTRICT o1e = prob.nl1E.data(),
                                            *VEGAM_TO_RESTRICT o1Rhs = prob.nl1Rhs.data(),
                                            *VEGAM_TO_RESTRICT o1Sign = prob.nl1Sign.data();
        const int32_t *VEGAM_TO_RESTRICT cols = prob.nl1Col.data(),
                                         *VEGAM_TO_RESTRICT smps = prob.nl1Smp.data();
        value_type *VEGAM_TO_RESTRICT out = m1Out.data() + nLin1,
                                      *VEGAM_TO_RESTRICT pOut = psi1Out.data();
        for (Eigen::Index base = 0; base < nNl1; base += kSimdBlock) {
          const Eigen::Index len = std::min(kSimdBlock, nNl1 - base);
#pragma omp simd
          for (Eigen::Index i = 0; i < len; ++i) {
            const Eigen::Index row = base + i;
            const int32_t c = cols[row];
            const value_type ps = o1p0[row] * rv[c] + o1p1[row] * rv[c + 1] +
                                  o1p2[row] * rv[c + 2] + o1p3[row] * rv[c + 3] + o1e[row];
            pOut[row] = ps;
            const value_type val = o1Sign[row] * ssi[smps[row]] * ps;
            const value_type m = o1Rhs[row] - val;
            out[row] = m;
            minB[i] = m;
          }
          if (!(minBlock(minB, len, infty) > minMargin)) return false;
        }
      }
    }
    Eigen::Index epOff = nLin1 + nNl1;
    for (std::size_t esIdx = 0; esIdx < prob.epSamples.size(); ++esIdx) {
      const EndpointSample& es = prob.epSamples[esIdx];
      const value_type* rs = rc.data() + es.colStart;
      const value_type x = dot4(es.bx.data(), rs);
      const value_type a = dot4(es.ba.data(), rs);
      const EndpointKinematics ek = evalEndpointQuintic(es.D, es.theta, x, a, es.zeroA0);
      if (!ek.valid) return false;
      epKinOut[esIdx] = ek;
      for (std::size_t idx = es.rowBegin; idx < es.rowEnd; ++idx) {
        const EndpointRow& ep = prob.epRows[idx];
        const value_type val = ep.isSecondOrder ? (ep.Fa * ek.sdd + ep.Fb * ek.sd * ek.sd)
                                                : (ep.Fa * ek.sddd + ep.Fb * ek.sd * ek.sdd +
                                                   ep.Fc * ek.sd * ek.sd * ek.sd + ep.Fe * ek.sd);
        const value_type m = ep.rhs - val;
        if (!(m > minMargin)) return false;
        m1Out[epOff++] = m;
      }
    }
    return true;
  };

  auto checkVarBounds = [&](const Vector& rc, value_type minMargin) -> bool {
    for (Eigen::Index j = 0; j < n; ++j)
      if (!(rc[j] > minMargin) || !(prob.rUpper[j] - rc[j] > minMargin)) return false;
    return true;
  };

  // Initialize margins & perfectly centered dual multipliers (scale-invariant in fCur).
  value_type fCur = 0.0;
  if (!evalObjective(r, fCur, &gradF, nullptr) || !checkVarBounds(r, 0.0) ||
      !evalLinearMargins(r, mPHi, mPLo, m1, 0.0) ||
      !evalNonlinearMargins(r, mPHi, mPLo, m1, smpSi, smpInv2s, psiP, psi1, epKin, 0.0)) {
    m_messages << "TimeOpt: initial point is not strictly feasible.\n";
    return hasThirdOrderConstraints() ? ReturnCode::ERR_FAIL_JERK_REFINEMENT
                                      : ReturnCode::ERR_FAIL_CONTROLLABLE;
  }
  // Scale-invariant initial barrier parameter mu0: per free variable (independent of total row
  // count nComp). Cold starts use a high per-variable mu0 so the iterate moves cleanly along
  // the central path and active multipliers balance -gradF before complementarity shrinks.
  // Warm starts and close first-solve starts use a smaller mu0 to stay near the optimal face.
  const bool isWarm = (m_solveIndex > 0 && m_prevNFree == n);
  const value_type muScale = isWarm ? 0.2 : (closeStart ? 1.0 : 300.0);
  const value_type mu0 = std::max<value_type>(
      1e-300, muScale * fCur / static_cast<value_type>(std::max<Eigen::Index>(n, 1)));
  // Clamp the denominator so a near-zero homogeneous/endpoint margin on a warm start never
  // creates a 1e6 dual spike that destroys stationarity.
  constexpr value_type kInitMarginFloor = 1e-2;
  for (Eigen::Index i = 0; i < nP; ++i) {
    lamPHi[i] = mu0 / std::max(mPHi[i], kInitMarginFloor);
    lamPLo[i] = mu0 / std::max(mPLo[i], kInitMarginFloor);
  }
  for (Eigen::Index i = 0; i < n1; ++i) lam1[i] = mu0 / std::max(m1[i], kInitMarginFloor);
  for (Eigen::Index j = 0; j < n; ++j) {
    zLo[j] = mu0 / std::max(r[j], kInitMarginFloor * std::max<value_type>(1.0, r[j]));
    const value_type vHi = prob.rUpper[j] - r[j];
    zHi[j] = std::isfinite(vHi) ? (mu0 / std::max(vHi, kInitMarginFloor)) : 0.0;
  }

  // Track the shortest strictly feasible iterate (per paper Sec. III-C).
  Vector bestR = r;
  value_type bestF = fCur;
  value_type prevF = infty;
  int smallGainCount = 0;

  const value_type tol =
      tolOverride > 0.0 ? tolOverride : std::max<value_type>(m_options.tolerance, 1e-10);
  const int maxIter = maxIterOverride > 0 ? maxIterOverride : m_options.max_iterations;
  const bool hasNonlinear = (nNlP + nNl1 + nEp) > 0;
  constexpr value_type kTau = 0.995;

  Vector rTrial(n);
  Vector mPHiT(nP), mPLoT(nP), m1T(n1);

  m_lastIterations = 0;
  for (int iter = 0; iter < maxIter; ++iter) {
    m_lastIterations = iter + 1;

    // 1. Objective gradient/Hessian + flat SIMD assembly of invM, Jacobians, Hgn, rDual, compSum.
    std::fill(Hgn.begin(), Hgn.end(), 0.0);
    if (!evalObjective(r, fCur, &gradF, &Hgn)) break;
    if (fCur < bestF) {
      bestF = fCur;
      bestR = r;
    }

    value_type compSum = 0.0;
    rDual = gradF;
    for (Eigen::Index j = 0; j < n; ++j) {
      const value_type rj = r[j];
      const value_type ir = 1.0 / rj;
      invR[j] = ir;
      compSum += rj * zLo[j];
      rDual[j] -= zLo[j];
      value_type diagAdd = zLo[j] * ir;
      const value_type vHi = prob.rUpper[j] - rj;
      if (std::isfinite(vHi)) {
        const value_type iv = 1.0 / vHi;
        invVHi[j] = iv;
        compSum += vHi * zHi[j];
        rDual[j] += zHi[j];
        diagAdd += zHi[j] * iv;
      } else {
        invVHi[j] = 0.0;
      }
      Hgn[static_cast<std::size_t>(j) * 4] += diagAdd;
    }

    // 1A. Flat SIMD invM, compSum, wDual, wH over all paired and one-sided rows.
    if (nP > 0) {
      const value_type *VEGAM_TO_RESTRICT lh = lamPHi.data(), *VEGAM_TO_RESTRICT ll = lamPLo.data();
      const value_type *VEGAM_TO_RESTRICT mh = mPHi.data(), *VEGAM_TO_RESTRICT ml = mPLo.data();
      value_type *VEGAM_TO_RESTRICT imh = invMPHi.data(), *VEGAM_TO_RESTRICT iml = invMPLo.data();
      value_type *VEGAM_TO_RESTRICT wd = wDualP.data(), *VEGAM_TO_RESTRICT wh = wHP.data();
      value_type compP = 0.0;
#pragma omp simd reduction(+ : compP)
      for (Eigen::Index i = 0; i < nP; ++i) {
        const value_type lhv = lh[i], llv = ll[i], mhv = mh[i], mlv = ml[i];
        const value_type ih = 1.0 / mhv, il = 1.0 / mlv;
        imh[i] = ih;
        iml[i] = il;
        compP += mhv * lhv + mlv * llv;
        wd[i] = lhv - llv;
        wh[i] = lhv * ih + llv * il;
      }
      compSum += compP;
    }
    if (n1 > 0) {
      const value_type *VEGAM_TO_RESTRICT lr = lam1.data(), *VEGAM_TO_RESTRICT mr = m1.data();
      value_type *VEGAM_TO_RESTRICT im = invM1.data(), *VEGAM_TO_RESTRICT wd = wDual1.data(),
                                    *VEGAM_TO_RESTRICT wh = wH1.data();
      value_type comp1 = 0.0;
#pragma omp simd reduction(+ : comp1)
      for (Eigen::Index i = 0; i < n1; ++i) {
        const value_type lv = lr[i], mv = mr[i];
        const value_type iv = 1.0 / mv;
        im[i] = iv;
        comp1 += mv * lv;
        wd[i] = lv;
        wh[i] = lv * iv;
      }
      compSum += comp1;
    }

    // 1B. Flat SIMD nonlinear Jacobian update (reusing cached smpSi, smpInv2s, psi, epKin).
    if (nNlP > 0) {
      const value_type *VEGAM_TO_RESTRICT pp0 = prob.nlPP[0].data(),
                                          *VEGAM_TO_RESTRICT pp1 = prob.nlPP[1].data(),
                                          *VEGAM_TO_RESTRICT pp2 = prob.nlPP[2].data(),
                                          *VEGAM_TO_RESTRICT pp3 = prob.nlPP[3].data();
      const value_type *VEGAM_TO_RESTRICT pb0 = prob.nlPB[0].data(),
                                          *VEGAM_TO_RESTRICT pb1 = prob.nlPB[1].data(),
                                          *VEGAM_TO_RESTRICT pb2 = prob.nlPB[2].data(),
                                          *VEGAM_TO_RESTRICT pb3 = prob.nlPB[3].data();
      const value_type *VEGAM_TO_RESTRICT ps = psiP.data(), *VEGAM_TO_RESTRICT ssi = smpSi.data(),
                                          *VEGAM_TO_RESTRICT si2 = smpInv2s.data();
      const int32_t* VEGAM_TO_RESTRICT smps = prob.nlPSmp.data();
      value_type *VEGAM_TO_RESTRICT g0 = PG[0].data() + nLinP,
                                    *VEGAM_TO_RESTRICT g1 = PG[1].data() + nLinP,
                                    *VEGAM_TO_RESTRICT g2 = PG[2].data() + nLinP,
                                    *VEGAM_TO_RESTRICT g3 = PG[3].data() + nLinP;
#pragma omp simd
      for (Eigen::Index i = 0; i < nNlP; ++i) {
        const int32_t s = smps[i];
        const value_type si = ssi[s];
        const value_type wB = ps[i] * si2[s];
        g0[i] = si * pp0[i] + wB * pb0[i];
        g1[i] = si * pp1[i] + wB * pb1[i];
        g2[i] = si * pp2[i] + wB * pb2[i];
        g3[i] = si * pp3[i] + wB * pb3[i];
      }
    }
    if (nNl1 > 0) {
      const value_type *VEGAM_TO_RESTRICT p0 = prob.nl1P[0].data(),
                                          *VEGAM_TO_RESTRICT p1 = prob.nl1P[1].data(),
                                          *VEGAM_TO_RESTRICT p2 = prob.nl1P[2].data(),
                                          *VEGAM_TO_RESTRICT p3 = prob.nl1P[3].data();
      const value_type *VEGAM_TO_RESTRICT b0 = prob.nl1B[0].data(),
                                          *VEGAM_TO_RESTRICT b1 = prob.nl1B[1].data(),
                                          *VEGAM_TO_RESTRICT b2 = prob.nl1B[2].data(),
                                          *VEGAM_TO_RESTRICT b3 = prob.nl1B[3].data();
      const value_type *VEGAM_TO_RESTRICT sgn = prob.nl1Sign.data(),
                                          *VEGAM_TO_RESTRICT ps = psi1.data(),
                                          *VEGAM_TO_RESTRICT ssi = smpSi.data(),
                                          *VEGAM_TO_RESTRICT si2 = smpInv2s.data();
      const int32_t* VEGAM_TO_RESTRICT smps = prob.nl1Smp.data();
      value_type *VEGAM_TO_RESTRICT g0 = OG[0].data() + nLin1,
                                    *VEGAM_TO_RESTRICT g1 = OG[1].data() + nLin1,
                                    *VEGAM_TO_RESTRICT g2 = OG[2].data() + nLin1,
                                    *VEGAM_TO_RESTRICT g3 = OG[3].data() + nLin1;
#pragma omp simd
      for (Eigen::Index i = 0; i < nNl1; ++i) {
        const int32_t s = smps[i];
        const value_type sg = sgn[i];
        const value_type wP = sg * ssi[s];
        const value_type wB = sg * ps[i] * si2[s];
        g0[i] = wP * p0[i] + wB * b0[i];
        g1[i] = wP * p1[i] + wB * b1[i];
        g2[i] = wP * p2[i] + wB * b2[i];
        g3[i] = wP * p3[i] + wB * b3[i];
      }
    }
    if (nEp > 0) {
      Eigen::Index epOff = nLin1 + nNl1;
      for (std::size_t esIdx = 0; esIdx < prob.epSamples.size(); ++esIdx) {
        const EndpointSample& es = prob.epSamples[esIdx];
        const EndpointKinematics& ek = epKin[esIdx];
        for (std::size_t idx = es.rowBegin; idx < es.rowEnd; ++idx) {
          const std::size_t dst = static_cast<std::size_t>(epOff++);
          const EndpointRow& ep = prob.epRows[idx];
          value_type dcdx = 0.0, dcda = 0.0;
          if (ep.isSecondOrder) {
            dcdx = ep.Fa * ek.dsdd_dx + 2.0 * ep.Fb * ek.sd * ek.dsd_dx;
            dcda = ep.Fa * ek.dsdd_da + 2.0 * ep.Fb * ek.sd * ek.dsd_da;
          } else {
            const value_type dcdsd = ep.Fb * ek.sdd + 3.0 * ep.Fc * ek.sd * ek.sd + ep.Fe;
            const value_type dcdsdd = ep.Fb * ek.sd;
            dcdx = ep.Fa * ek.dsddd_dx + dcdsd * ek.dsd_dx + dcdsdd * ek.dsdd_dx;
            dcda = ep.Fa * ek.dsddd_da + dcdsd * ek.dsd_da + dcdsdd * ek.dsdd_da;
          }
          for (int d = 0; d < 4; ++d) {
            const std::size_t ud = static_cast<std::size_t>(d);
            OG[d][dst] = dcdx * es.bx[ud] + dcda * es.ba[ud];
          }
        }
      }
    }

    // 1C. Flat 64-row SIMD Hgn and rDual accumulation across all paired and one-sided rows.
    if (nP > 0) {
      accumulateHgnAndDualFlat(PG[0].data(), PG[1].data(), PG[2].data(), PG[3].data(),
                               wDualP.data(), wHP.data(), colP.data(), nP, Hgn.data(),
                               rDual.data());
    }
    if (n1 > 0) {
      accumulateHgnAndDualFlat(OG[0].data(), OG[1].data(), OG[2].data(), OG[3].data(),
                               wDual1.data(), wH1.data(), col1.data(), n1, Hgn.data(),
                               rDual.data());
    }

    const value_type mu = compSum / static_cast<value_type>(nComp);

    // Check KKT convergence: require BOTH small complementarity gap AND Euler-weighted dual
    // stationarity (sum_j (-gradF_j) * r_j == 0.5 * f(r) identically).
    const value_type relGap = compSum / std::max<value_type>(1e-300, std::abs(fCur));
    value_type dualEnergy = 0.0;
    for (Eigen::Index j = 0; j < n; ++j) dualEnergy += std::abs(rDual[j]) * r[j];
    const value_type relDual = dualEnergy / std::max<value_type>(1e-300, 0.5 * std::abs(fCur));
    const value_type dualTol = std::max<value_type>(4.0 * tol, 1e-4);
    if (iter > 0) {
      const value_type relGain = (prevF - fCur) / std::max<value_type>(1e-300, std::abs(prevF));
      if ((relGap <= tol && relDual <= dualTol) || (relGap <= 1e-2 * tol && relDual <= 2e-2)) break;
      if (relGain >= 0.0 && relGain <= 0.05 * tol && relGap <= 5.0 * tol &&
          relDual <= std::max<value_type>(5.0 * dualTol, 2e-2)) {
        if (++smallGainCount >= 2) break;
      } else {
        smallGainCount = 0;
      }
    }
    prevF = fCur;

    // 2. Banded Cholesky factorization of SPD Gauss-Newton Hessian (reused for predictor +
    // corrector).
    value_type diagScale = 0.0;
    for (Eigen::Index j = 0; j < n; ++j)
      diagScale = std::max(diagScale, std::abs(Hgn[static_cast<std::size_t>(j) * 4]));
    diagScale = std::max<value_type>(diagScale, 1e-300);
    const value_type baseReg = 1e-12 * diagScale;
    bool factored = false;
    value_type reg = baseReg;
    for (int tries = 0; tries < 8; ++tries) {
      m_chol.loadFrom(Hgn, reg);
      if (m_chol.factorize(1e-18 * diagScale)) {
        factored = true;
        break;
      }
      reg = std::max(reg * 100.0, 1e-10 * diagScale);
    }
    if (!factored) break;

    // 3. Predictor (affine-scaling direction targeting m_j * lam_j = 0).
    // Exact algebraic cancellation for strictly feasible iterates gives H * drAff = -gradF.
    drAff = -gradF;
    m_chol.solveInPlace(drAff);
    if (!drAff.allFinite()) break;

    // Flat SIMD affine step bounds, cross terms, and Mehrotra compAff statistics (zero div).
    value_type qmax = 1.0, qmin = 0.0, s1 = 0.0, s3 = 0.0;
    for (Eigen::Index j = 0; j < n; ++j) {
      const value_type drj = drAff[j];
      const value_type qLo = -drj * invR[j];
      const value_type dzl = zLo[j] * (qLo - 1.0);
      const value_type cLo = drj * dzl;
      crossZLo[j] = cLo;
      qmax = std::max(qmax, qLo);
      qmin = std::min(qmin, qLo);
      s1 += drj * zLo[j];
      s3 += cLo;
      if (invVHi[j] > 0.0) {
        const value_type qHi = drj * invVHi[j];
        const value_type dzh = zHi[j] * (qHi - 1.0);
        const value_type cHi = (-drj) * dzh;
        crossZHi[j] = cHi;
        qmax = std::max(qmax, qHi);
        qmin = std::min(qmin, qHi);
        s1 -= drj * zHi[j];
        s3 += cHi;
      } else {
        crossZHi[j] = 0.0;
      }
    }
    if (nP > 0) {
      affinePairedFlat(PG[0].data(), PG[1].data(), PG[2].data(), PG[3].data(), colP.data(),
                       drAff.data(), invMPHi.data(), invMPLo.data(), lamPHi.data(), lamPLo.data(),
                       crossPHi.data(), crossPLo.data(), nP, qmax, qmin, s1, s3);
    }
    if (n1 > 0) {
      affineOneFlat(OG[0].data(), OG[1].data(), OG[2].data(), OG[3].data(), col1.data(),
                    drAff.data(), invM1.data(), lam1.data(), cross1.data(), n1, qmax, qmin, s1, s3);
    }

    const value_type apAff = qmax > 1.0 ? 1.0 / qmax : 1.0;
    const value_type adAff = qmin < 0.0 ? 1.0 / (1.0 - qmin) : 1.0;
    // Algebraic identity (m*dl + dm*lam = -m*lam) yields exact compAff in one pass:
    const value_type compAff =
        (1.0 - adAff) * compSum + (apAff - adAff) * s1 + (apAff * adAff) * s3;
    const value_type muAff = std::max<value_type>(0.0, compAff / static_cast<value_type>(nComp));
    const value_type ratio =
        mu > 0.0 ? std::clamp(muAff / mu, value_type(0.0), value_type(1.0)) : 0.0;
    value_type sigma = std::clamp(ratio * ratio * ratio, value_type(1e-4), value_type(0.95));
    if (relDual > 0.1 && relGap < 0.25 && relGap < 0.5 * relDual)
      sigma = std::max<value_type>(sigma, 0.5);
    const value_type sigmaMu = sigma * mu;

    // 4. Corrector + 5. Fraction-to-the-boundary + backtracking line search.
    const bool refreshLinExact = ((iter & 15) == 15);
    auto tryStep = [&](value_type crossWeight, value_type& apOut, value_type& adOut) -> bool {
      rhs = -gradF;
      for (Eigen::Index j = 0; j < n; ++j) {
        rhs[j] += (sigmaMu - crossWeight * crossZLo[j]) * invR[j];
        if (invVHi[j] > 0.0) rhs[j] -= (sigmaMu - crossWeight * crossZHi[j]) * invVHi[j];
      }
      if (nP > 0) {
        const value_type *VEGAM_TO_RESTRICT imh = invMPHi.data(),
                                            *VEGAM_TO_RESTRICT iml = invMPLo.data();
        const value_type *VEGAM_TO_RESTRICT ch = crossPHi.data(),
                                            *VEGAM_TO_RESTRICT cl = crossPLo.data();
        value_type* VEGAM_TO_RESTRICT wOut = wRhsP.data();
#pragma omp simd
        for (Eigen::Index i = 0; i < nP; ++i) {
          wOut[i] =
              (sigmaMu - crossWeight * cl[i]) * iml[i] - (sigmaMu - crossWeight * ch[i]) * imh[i];
        }
        accumulateRhsFlat(PG[0].data(), PG[1].data(), PG[2].data(), PG[3].data(), wRhsP.data(),
                          colP.data(), nP, rhs.data());
      }
      if (n1 > 0) {
        const value_type *VEGAM_TO_RESTRICT im = invM1.data(),
                                            *VEGAM_TO_RESTRICT cr = cross1.data();
        value_type* VEGAM_TO_RESTRICT wOut = wRhs1.data();
#pragma omp simd
        for (Eigen::Index i = 0; i < n1; ++i) wOut[i] = -(sigmaMu - crossWeight * cr[i]) * im[i];
        accumulateRhsFlat(OG[0].data(), OG[1].data(), OG[2].data(), OG[3].data(), wRhs1.data(),
                          col1.data(), n1, rhs.data());
      }

      dr = rhs;
      m_chol.solveInPlace(dr);
      if (!dr.allFinite()) return false;

      // Flat corrector dual recovery + fraction-to-boundary step bounds.
      value_type invAp = kTau;
      value_type invAd = kTau;
      for (Eigen::Index j = 0; j < n; ++j) {
        const value_type drj = dr[j];
        const value_type dzl =
            -zLo[j] + (sigmaMu - crossWeight * crossZLo[j] - zLo[j] * drj) * invR[j];
        dzLo[j] = dzl;
        invAp = std::max(invAp, -drj * invR[j]);
        if (-dzl > invAd * zLo[j]) invAd = -dzl / zLo[j];
        if (invVHi[j] > 0.0) {
          const value_type dzh =
              -zHi[j] + (sigmaMu - crossWeight * crossZHi[j] + zHi[j] * drj) * invVHi[j];
          dzHi[j] = dzh;
          invAp = std::max(invAp, drj * invVHi[j]);
          if (-dzh > invAd * zHi[j]) invAd = -dzh / zHi[j];
        } else {
          dzHi[j] = 0.0;
        }
      }
      if (nP > 0) {
        recoverPairedFlat(PG[0].data(), PG[1].data(), PG[2].data(), PG[3].data(), colP.data(),
                          dr.data(), invMPHi.data(), invMPLo.data(), lamPHi.data(), lamPLo.data(),
                          crossPHi.data(), crossPLo.data(), dlamPHi.data(), dlamPLo.data(),
                          gdrP.data(), sigmaMu, crossWeight, nP, invAp, invAd);
      }
      if (n1 > 0) {
        recoverOneFlat(OG[0].data(), OG[1].data(), OG[2].data(), OG[3].data(), col1.data(),
                       dr.data(), invM1.data(), lam1.data(), cross1.data(), dlam1.data(),
                       gdr1.data(), sigmaMu, crossWeight, n1, invAp, invAd);
      }

      const value_type apMax = invAp > kTau ? kTau / invAp : 1.0;
      const value_type adMax = invAd > kTau ? kTau / invAd : 1.0;
      if (!std::isfinite(apMax) || !std::isfinite(adMax)) return false;

      value_type ap = apMax;
      for (int bt = 0; bt < 24; ++bt) {
        rTrial = r + ap * dr;
        value_type fTrial = 0.0;
        if (checkVarBounds(rTrial, 0.0) &&
            evalNonlinearMargins(rTrial, mPHiT, mPLoT, m1T, smpSiT, smpInv2sT, psiPT, psi1T, epKinT,
                                 0.0) &&
            evalObjective(rTrial, fTrial, nullptr, nullptr)) {
          bool linOk = true;
          if (nLinP + nLin1 > 0) {
            if (refreshLinExact) {
              linOk = evalLinearMargins(rTrial, mPHiT, mPLoT, m1T, 0.0);
            } else {
              alignas(32) value_type minB[kSimdBlock];
              bool fastOk = true;
              const value_type *VEGAM_TO_RESTRICT gp = gdrP.data(),
                                                  *VEGAM_TO_RESTRICT mhSrc = mPHi.data(),
                                                  *VEGAM_TO_RESTRICT mlSrc = mPLo.data();
              value_type *VEGAM_TO_RESTRICT mhDst = mPHiT.data(),
                                            *VEGAM_TO_RESTRICT mlDst = mPLoT.data();
              for (Eigen::Index base = 0; base < nLinP && fastOk; base += kSimdBlock) {
                const Eigen::Index len = std::min(kSimdBlock, nLinP - base);
#pragma omp simd
                for (Eigen::Index i = 0; i < len; ++i) {
                  const Eigen::Index row = base + i;
                  const value_type g = ap * gp[row];
                  const value_type mh = mhSrc[row] - g;
                  const value_type ml = mlSrc[row] + g;
                  mhDst[row] = mh;
                  mlDst[row] = ml;
                  minB[i] = mh < ml ? mh : ml;
                }
                if (!(minBlock(minB, len, infty) > 0.0)) fastOk = false;
              }
              const value_type *VEGAM_TO_RESTRICT g1v = gdr1.data(),
                                                  *VEGAM_TO_RESTRICT m1Src = m1.data();
              value_type* VEGAM_TO_RESTRICT m1Dst = m1T.data();
              for (Eigen::Index base = 0; base < nLin1 && fastOk; base += kSimdBlock) {
                const Eigen::Index len = std::min(kSimdBlock, nLin1 - base);
#pragma omp simd
                for (Eigen::Index i = 0; i < len; ++i) {
                  const Eigen::Index row = base + i;
                  const value_type mv = m1Src[row] - ap * g1v[row];
                  m1Dst[row] = mv;
                  minB[i] = mv;
                }
                if (!(minBlock(minB, len, infty) > 0.0)) fastOk = false;
              }
              if (!fastOk) linOk = evalLinearMargins(rTrial, mPHiT, mPLoT, m1T, 0.0);
            }
          }
          if (linOk) {
            apOut = ap;
            adOut = (ap < apMax && apMax > 0.0) ? (adMax * (ap / apMax)) : adMax;
            return true;
          }
        }
        ap *= (bt == 0 ? 0.8 : 0.6);
      }
      return false;
    };

    value_type ap = 0.0, ad = 0.0;
    bool stepped = tryStep(1.0, ap, ad);
    if (!stepped || (hasNonlinear && std::min(ap, ad) < 0.05)) {
      // Fallback to pure centered direction (no cross term) reusing the exact same Cholesky factor.
      value_type ap2 = 0.0, ad2 = 0.0;
      if (tryStep(0.0, ap2, ad2) && (!stepped || std::min(ap2, ad2) > std::min(ap, ad))) {
        stepped = true;
        ap = ap2;
        ad = ad2;
      } else if (stepped) {
        // Re-solve with crossWeight=1 to restore dr, dz, dlam, rTrial, m*T.
        tryStep(1.0, ap, ad);
      }
    }
    if (!stepped) break;

    // 6. Update primal & dual iterates (O(1) pointer swaps for margins/cache + flat SIMD duals).
    const value_type stepNorm = ap * dr.cwiseAbs().maxCoeff();
    const value_type rNorm = std::max<value_type>(1e-300, r.cwiseAbs().maxCoeff());
    r.swap(rTrial);
    mPHi.swap(mPHiT);
    mPLo.swap(mPLoT);
    m1.swap(m1T);
    smpSi.swap(smpSiT);
    smpInv2s.swap(smpInv2sT);
    psiP.swap(psiPT);
    psi1.swap(psi1T);
    epKin.swap(epKinT);

    // Floor tiny multipliers gently (scale-invariant in mu) to avoid complementarity collapse.
    const value_type lamFloor = 1e-16 * mu;
    auto updateDual = [&](Vector& lam, const Vector& dlam) {
      const Eigen::Index sz = lam.size();
      value_type* VEGAM_TO_RESTRICT ld = lam.data();
      const value_type* VEGAM_TO_RESTRICT dd = dlam.data();
#pragma omp simd
      for (Eigen::Index i = 0; i < sz; ++i) ld[i] = std::max(ld[i] + ad * dd[i], lamFloor);
    };
    updateDual(lamPHi, dlamPHi);
    updateDual(lamPLo, dlamPLo);
    updateDual(lam1, dlam1);
    updateDual(zLo, dzLo);
    for (Eigen::Index j = 0; j < n; ++j)
      if (std::isfinite(prob.rUpper[j])) zHi[j] = std::max(zHi[j] + ad * dzHi[j], lamFloor);

    if (stepNorm <= 1e-12 * rNorm && relGap <= 10.0 * tol && relDual <= 5.0 * dualTol) break;
  }

  // Retain the shortest strictly feasible iterate.
  value_type fFinal = 0.0;
  if (evalObjective(r, fFinal, nullptr, nullptr) && fFinal < bestF) {
    bestF = fFinal;
    bestR = r;
  }
  r = bestR;
  return ReturnCode::OK;
}

bool TimeOptCore::extractGridProfile(const Problem& prob, const Vector& r) {
  const Vector& g = m_data.gridpoints;
  const Eigen::Index N = m_N;
  const Eigen::Index N1 = N + 1;
  const value_type s0 = g[0], S = prob.sSpan, invS = 1.0 / S;

  Vector& xOut = m_data.path_velocities_squared;
  Vector& aOut = m_data.path_accelerations;
  xOut.resize(N1);
  aOut.resize(N1);

  xOut[0] = 0.0;
  xOut[N] = 0.0;
  for (Eigen::Index k = 0; k < N1; ++k) {
    const value_type u = std::clamp((g[k] - s0) * invS, value_type(0.0), value_type(1.0));
    const detail::CubicBSplineSample smp = prob.spline.eval(u);
    Eigen::Index cs = 0, csDb = 0;
    std::array<value_type, 4> b, db;
    mapToFreeControls(smp.span, prob.nFree, smp.b, cs, b);
    mapToFreeControls(smp.span, prob.nFree, smp.db, csDb, db);
    const value_type* rs = r.data() + cs;
    if (k > 0 && k < N) xOut[k] = std::max<value_type>(0.0, prob.xRef * dot4(b.data(), rs));
    aOut[k] = 0.5 * prob.xRef * invS * dot4(db.data(), rs);
  }
  if (!constantAccelerationOutput() && N >= 2) {
    aOut[0] = prob.zeroEndA0 ? 0.0 : (xOut[1] / (2.0 * m_deltas[0]));
    aOut[N] = prob.zeroEndAN ? 0.0 : (-xOut[N - 1] / (2.0 * m_deltas[N - 1]));
  } else {
    if (prob.zeroEndA0) aOut[0] = 0.0;
    if (prob.zeroEndAN) aOut[N] = 0.0;
  }

  // Verify QuinticSpline monotonicity; polish interior knot accelerations within 2nd-order bounds
  // so QuinticSpline's quartic-in-t endpoint jerks match the B-spline's C^2 continuous jerk across
  // knots, then apply local acceleration limiting only if needed for monotonicity.
  if (!constantAccelerationOutput()) {
    if (fastMode() && hasThirdOrderConstraints() && N >= 4) polishQuinticAccelerations(xOut, aOut);
    vegam::detail::limitPathAccelerations(g, xOut, aOut);
    if (prob.zeroEndA0) aOut[0] = 0.0;
    if (prob.zeroEndAN) aOut[N] = 0.0;
    try {
      m_validatedTrajectory = makeParameterizer();
    } catch (const std::invalid_argument&) {
      // Fallback: recompute consistent path accelerations from xOut directly.
      aOut = vegam::detail::computePathAccelerations(g, xOut, prob.zeroEndA0 || prob.zeroEndAN);
      if (prob.zeroEndA0) aOut[0] = 0.0;
      if (prob.zeroEndAN) aOut[N] = 0.0;
      try {
        m_validatedTrajectory = makeParameterizer();
      } catch (const std::invalid_argument& err) {
        m_validatedTrajectory.reset();
        m_messages << "TimeOpt: " << err.what() << '\n';
        return false;
      }
    }
  }
  return true;
}

void TimeOptCore::polishQuinticAccelerations(const Vector& xOut, Vector& aOut) const {
  const Eigen::Index N = m_N;
  const Eigen::Index N1 = N + 1;
  const value_type modelTight = limitsEnforced() ? (1.0 - kModelMargin) : 1.0;
  Vector aLo = Vector::Constant(N1, -infty);
  Vector aHi = Vector::Constant(N1, infty);
  for (Eigen::Index k = 2; k <= N - 2; ++k) {
    const std::size_t uk = static_cast<std::size_t>(k);
    const value_type xk = xOut[k];
    value_type lo = -infty, hi = infty;
    for (const ConstraintParams& p : m_params) {
      const value_type kappa = limitScale(p.cid, k);
      if (p.hasUbounds) {
        lo = std::max(lo, kappa * modelTight * p.ubound[uk][0]);
        hi = std::min(hi, kappa * modelTight * p.ubound[uk][1]);
      }
      if (p.hasLinear()) {
        const Eigen::Index nr = p.G.rows();
        const value_type* fa = p.Fa.col(k).data();
        const value_type* fb = p.Fb.col(k).data();
        const value_type* fc = p.hasStaticFc() ? p.Fc.col(k).data() : nullptr;
        const value_type* gv = p.G.col(k).data();
        const value_type k2 = kappa * modelTight;
        for (Eigen::Index rIdx = 0; rIdx < nr; ++rIdx) {
          const value_type rhs = scaledHeadroom(k2, gv[rIdx], fc ? fc[rIdx] : 0.0) - fb[rIdx] * xk;
          if (!std::isfinite(rhs)) continue;
          if (fa[rIdx] > 0.0)
            hi = std::min(hi, rhs / fa[rIdx]);
          else if (fa[rIdx] < 0.0)
            lo = std::max(lo, rhs / fa[rIdx]);
        }
      }
    }
    // Always allow original B-spline acceleration so polish never worsens 2nd-order feasibility.
    aLo[k] = std::min(lo, aOut[k]);
    aHi[k] = std::max(hi, aOut[k]);
  }
  Vector vs(N1);
  for (Eigen::Index k = 0; k < N1; ++k) vs[k] = std::sqrt(std::max<value_type>(xOut[k], 0.0));
  auto sdddEnds = [&](Eigen::Index k, value_type a0, value_type a1, value_type& j0,
                      value_type& j1) -> bool {
    const value_type D = m_deltas[k];
    const value_type v0 = vs[k], v1 = vs[k + 1];
    const value_type beta = 0.5 * (v0 + v1);
    const value_type disc = beta * beta + (a0 - a1) * D / 3.0;
    if (!(disc >= 0.0) || !(beta > 0.0)) return false;
    const value_type T = 2.0 * D / (beta + std::sqrt(disc));
    if (!(T > 0.0) || !std::isfinite(T)) return false;
    if (v0 + a0 * T / 3.0 < 0.0 || v1 - a1 * T / 3.0 < 0.0) return false;
    const value_type T2 = T * T, T3 = T2 * T;
    const value_type c3 =
        (20.0 * D - (8.0 * v1 + 12.0 * v0) * T - (3.0 * a0 - a1) * T2) / (2.0 * T3);
    const value_type c4 =
        (-30.0 * D + (14.0 * v1 + 16.0 * v0) * T + (3.0 * a0 - 2.0 * a1) * T2) / (2.0 * T3 * T);
    const value_type c5 = (12.0 * D - 6.0 * (v1 + v0) * T + (a1 - a0) * T2) / (2.0 * T3 * T2);
    j0 = 6.0 * c3;
    j1 = 6.0 * c3 + 24.0 * c4 * T + 60.0 * c5 * T2;
    return std::isfinite(j0) && std::isfinite(j1);
  };
  for (int pass = 0; pass < 4; ++pass) {
    for (Eigen::Index k = 2; k <= N - 2; ++k) {
      if (!(aHi[k] > aLo[k])) continue;
      value_type jL0, jL1, jR0, jR1;
      if (!sdddEnds(k - 1, aOut[k - 1], aOut[k], jL0, jL1) ||
          !sdddEnds(k, aOut[k], aOut[k + 1], jR0, jR1))
        continue;
      const value_type res = jL1 - jR0;
      const value_type peakOld = std::max(std::abs(jL1), std::abs(jR0));
      if (std::abs(res) <= 0.01 * std::max<value_type>(peakOld, 1.0)) continue;
      const value_type eps = 1e-6 * std::max<value_type>(1.0, std::abs(aOut[k]));
      value_type jL0p, jL1p, jR0p, jR1p;
      if (!sdddEnds(k - 1, aOut[k - 1], aOut[k] + eps, jL0p, jL1p) ||
          !sdddEnds(k, aOut[k] + eps, aOut[k + 1], jR0p, jR1p))
        continue;
      const value_type deriv = ((jL1p - jR0p) - res) / eps;
      if (!(deriv > 1e-12)) continue;
      const value_type aCand = std::clamp(aOut[k] - res / deriv, aLo[k], aHi[k]);
      if (aCand == aOut[k]) continue;
      value_type nL0, nL1, nR0, nR1;
      if (sdddEnds(k - 1, aOut[k - 1], aCand, nL0, nL1) &&
          sdddEnds(k, aCand, aOut[k + 1], nR0, nR1) &&
          std::max(std::abs(nL1), std::abs(nR0)) < peakOld &&
          std::abs(nL0) <= std::max(std::abs(jL0), peakOld) &&
          std::abs(nR1) <= std::max(std::abs(jR1), peakOld)) {
        aOut[k] = aCand;
      }
    }
  }
}

ReturnCode TimeOptCore::solveDirect() {
  m_validatedTrajectory.reset();
  m_failedStage = -1;
  m_startVelocityInfeasible = false;

  Problem prob;
  bool staticInfeasible = false;
  value_type failPos = m_data.gridpoints[0];
  ReturnCode rc = buildProblem(prob, staticInfeasible, failPos);
  if (rc != ReturnCode::OK) {
    m_data.failure_position = failPos;
    if (rc == ReturnCode::ERR_FAIL_FORWARD_PASS) m_startVelocityInfeasible = true;
    return rc;
  }

  Vector r;
  bool infeasible = false;
  bool closeStart = false;
  if (!findInitialFeasible(prob, r, infeasible, failPos, closeStart)) {
    m_data.failure_position = failPos;
    m_messages << "TimeOpt: no feasible timing profile found (worst violation near s = " << failPos
               << ").\n";
    return hasThirdOrderConstraints() ? ReturnCode::ERR_FAIL_JERK_REFINEMENT
                                      : ReturnCode::ERR_FAIL_CONTROLLABLE;
  }

  rc = solveIPM(prob, r, closeStart);
  if (rc != ReturnCode::OK) return rc;

  // Save solution for warm-starting enforcement retries on the same grid.
  m_prevR = r;
  m_prevNFree = prob.nFree;
  m_prevXRef = prob.xRef;

  if (!extractGridProfile(prob, r)) return ReturnCode::ERR_FAIL_JERK_REFINEMENT;

  // Check for unbounded velocity (matching AlgorithmCore::solveSecondOrder check).
  const Vector& x = m_data.path_velocities_squared;
  const value_type cap = m_xCap * (1.0 - 1e-6);
  for (Eigen::Index i = 1; i < m_N; ++i) {
    if (x[i] < cap) continue;
    bool bounded = false;
    for (const ConstraintParams& p : m_params)
      bounded =
          bounded || (p.hasXbounds && std::isfinite(p.xbound[static_cast<std::size_t>(i)][1]));
    if (bounded) continue;
    if (!dynamic_cast<const PiecewisePolyPath*>(m_path.get()) &&
        std::all_of(m_dq.begin(), m_dq.end(), [](const Vector& dq) { return dq.isZero(0); }))
      throw std::invalid_argument(
          "The custom path has zero first derivative at every gridpoint. If it holds one "
          "configuration over the entire interval, set is_constant = True in Python or "
          "override isConstant() to return true in C++. Otherwise, check the path derivatives "
          "and refine the grid to capture the motion.");
    std::ostringstream oss;
    oss << "No constraint bounds the path velocity at s = " << m_data.gridpoints[i]
        << " (gridpoint " << i
        << "): the fastest motion there is infinitely fast. Add a velocity or an acceleration "
           "limit on a joint that moves there.";
    throw std::invalid_argument(oss.str());
  }

  // Check that every interval has positive speed.
  for (Eigen::Index i = 0; i < m_N; ++i) {
    const value_type both = x[i] + x[i + 1];
    if (both > 1e-14 * m_xScale && std::isfinite(both)) continue;
    m_messages << "The constraints leave no positive path velocity between gridpoints " << i
               << " and " << i + 1 << " (s = " << m_data.gridpoints[i] << " to "
               << m_data.gridpoints[i + 1] << ").\n";
    m_data.failure_position = m_data.gridpoints[i];
    return ReturnCode::ERR_FAIL_CONTROLLABLE;
  }

  return ReturnCode::OK;
}

}  // namespace algorithm
}  // namespace vegam
