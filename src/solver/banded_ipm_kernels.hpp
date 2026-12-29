// Flat 64-row L1-resident SIMD kernels for vegam::solver::BandedIPM.
#ifndef VEGAM_SOLVER_BANDED_IPM_KERNELS_HPP
#define VEGAM_SOLVER_BANDED_IPM_KERNELS_HPP

#include <algorithm>
#include <cstdint>
#include <vegam/vegam.hpp>

#if defined(__GNUC__) || defined(__clang__)
#define VEGAM_IPM_RESTRICT __restrict__
#elif defined(_MSC_VER)
#define VEGAM_IPM_RESTRICT __restrict
#else
#define VEGAM_IPM_RESTRICT
#endif

namespace vegam {
namespace solver {
namespace ipm_detail {

// 64-row L1-resident SIMD block size and 4-lane horizontal min/max helpers (avoiding OpenMP FP
// min/max reduction pragmas that trigger Clang -Wpass-failed under -Werror while emitting full
// SSE2/AVX2 vector instructions on both GCC and Clang).
constexpr Eigen::Index kSimdBlock = 64;

inline value_type dot4(const value_type a[4], const value_type* x) {
  return a[0] * x[0] + a[1] * x[1] + a[2] * x[2] + a[3] * x[3];
}

// Compute maximum fraction-to-boundary step alpha in (0, 1] keeping v + alpha * dv >= (1 - tau) * v.
inline value_type maxStepPositive(value_type v, value_type dv, value_type tau) {
  if (dv >= 0.0) return 1.0;
  const value_type a = (-tau * v) / dv;
  return a < 1.0 ? a : 1.0;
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

inline value_type minBlock(const value_type* VEGAM_IPM_RESTRICT buf, Eigen::Index len,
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

inline value_type maxBlock(const value_type* VEGAM_IPM_RESTRICT buf, Eigen::Index len,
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

// Flat SIMD accumulation of Gauss-Newton Hessian H += G^T diag(wH) G and dual residual
// rDual += G^T wDual over an entire row array (paired or one-sided) sorted by colStart.
inline void accumulateHgnAndDualFlat(
    const value_type* VEGAM_IPM_RESTRICT g0, const value_type* VEGAM_IPM_RESTRICT g1,
    const value_type* VEGAM_IPM_RESTRICT g2, const value_type* VEGAM_IPM_RESTRICT g3,
    const value_type* VEGAM_IPM_RESTRICT wDual, const value_type* VEGAM_IPM_RESTRICT wH,
    const int32_t* VEGAM_IPM_RESTRICT col, Eigen::Index count, value_type* VEGAM_IPM_RESTRICT Hgn,
    value_type* VEGAM_IPM_RESTRICT rDual) {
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
inline void accumulateRhsFlat(const value_type* VEGAM_IPM_RESTRICT g0,
                              const value_type* VEGAM_IPM_RESTRICT g1,
                              const value_type* VEGAM_IPM_RESTRICT g2,
                              const value_type* VEGAM_IPM_RESTRICT g3,
                              const value_type* VEGAM_IPM_RESTRICT w,
                              const int32_t* VEGAM_IPM_RESTRICT col, Eigen::Index count,
                              value_type* VEGAM_IPM_RESTRICT rhs) {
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
    const value_type* VEGAM_IPM_RESTRICT g0, const value_type* VEGAM_IPM_RESTRICT g1,
    const value_type* VEGAM_IPM_RESTRICT g2, const value_type* VEGAM_IPM_RESTRICT g3,
    const int32_t* VEGAM_IPM_RESTRICT col, const value_type* VEGAM_IPM_RESTRICT drAff,
    const value_type* VEGAM_IPM_RESTRICT invMHi, const value_type* VEGAM_IPM_RESTRICT invMLo,
    const value_type* VEGAM_IPM_RESTRICT lamHi, const value_type* VEGAM_IPM_RESTRICT lamLo,
    value_type* VEGAM_IPM_RESTRICT crossHi, value_type* VEGAM_IPM_RESTRICT crossLo,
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
    const value_type* VEGAM_IPM_RESTRICT g0, const value_type* VEGAM_IPM_RESTRICT g1,
    const value_type* VEGAM_IPM_RESTRICT g2, const value_type* VEGAM_IPM_RESTRICT g3,
    const int32_t* VEGAM_IPM_RESTRICT col, const value_type* VEGAM_IPM_RESTRICT drAff,
    const value_type* VEGAM_IPM_RESTRICT invM, const value_type* VEGAM_IPM_RESTRICT lam,
    value_type* VEGAM_IPM_RESTRICT cross, Eigen::Index count, value_type& qmax, value_type& qmin,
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
    const value_type* VEGAM_IPM_RESTRICT g0, const value_type* VEGAM_IPM_RESTRICT g1,
    const value_type* VEGAM_IPM_RESTRICT g2, const value_type* VEGAM_IPM_RESTRICT g3,
    const int32_t* VEGAM_IPM_RESTRICT col, const value_type* VEGAM_IPM_RESTRICT dr,
    const value_type* VEGAM_IPM_RESTRICT invMHi, const value_type* VEGAM_IPM_RESTRICT invMLo,
    const value_type* VEGAM_IPM_RESTRICT lamHi, const value_type* VEGAM_IPM_RESTRICT lamLo,
    const value_type* VEGAM_IPM_RESTRICT crossHi, const value_type* VEGAM_IPM_RESTRICT crossLo,
    value_type* VEGAM_IPM_RESTRICT dlamHi, value_type* VEGAM_IPM_RESTRICT dlamLo,
    value_type* VEGAM_IPM_RESTRICT gdrOut, value_type sigmaMu, value_type crossWeight,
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
    const value_type* VEGAM_IPM_RESTRICT g0, const value_type* VEGAM_IPM_RESTRICT g1,
    const value_type* VEGAM_IPM_RESTRICT g2, const value_type* VEGAM_IPM_RESTRICT g3,
    const int32_t* VEGAM_IPM_RESTRICT col, const value_type* VEGAM_IPM_RESTRICT dr,
    const value_type* VEGAM_IPM_RESTRICT invM, const value_type* VEGAM_IPM_RESTRICT lam,
    const value_type* VEGAM_IPM_RESTRICT cross, value_type* VEGAM_IPM_RESTRICT dlam,
    value_type* VEGAM_IPM_RESTRICT gdrOut, value_type sigmaMu, value_type crossWeight,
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

}  // namespace ipm_detail
}  // namespace solver
}  // namespace vegam

#endif  // VEGAM_SOLVER_BANDED_IPM_KERNELS_HPP
