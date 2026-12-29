// Primal-dual Mehrotra predictor-corrector interior-point solver and Phase-I feasibility solver
// for width-4 banded B-spline timing optimization problems.

#include "solver/banded_ipm.hpp"

#include "solver/banded_ipm_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace vegam {
namespace solver {
namespace {

using ipm_detail::accumulateHgnAndDualFlat;
using ipm_detail::accumulateRhsFlat;
using ipm_detail::addSymRank1;
using ipm_detail::affineOneFlat;
using ipm_detail::affinePairedFlat;
using ipm_detail::dot4;
using ipm_detail::kSimdBlock;
using ipm_detail::maxStepPositive;
using ipm_detail::minBlock;
using ipm_detail::recoverOneFlat;
using ipm_detail::recoverPairedFlat;

}  // namespace

// Unified flat SoA workspace and per-phase kernels for BandedIPM::solve.
struct BandedIPM::Workspace {
  static constexpr value_type kTau = 0.995;

  const Problem& prob;
  Eigen::Index n = 0;
  Eigen::Index nLinP = 0, nLin1 = 0, nNlP = 0, nNl1 = 0, nEp = 0, nNlSmp = 0;
  Eigen::Index nP = 0, n1 = 0, nComp = 0, nObj = 0;

  // Unified flat colStart indices and Jacobians:
  //   Paired [0..nP):    [0, nLinP) linear paired,     [nLinP, nP) nonlinear paired.
  //   One-sided [0..n1): [0, nLin1) linear one-sided,  [nLin1, nLin1+nNl1) nonlinear one-sided,
  //                      [nLin1+nNl1, n1) endpoint QuinticSpline rows.
  std::vector<int32_t> colP, col1;
  std::vector<value_type> PG[4], OG[4];

  // SoA view of objective quadrature samples for flat SIMD sqrt/division.
  std::vector<int32_t> objSpan;
  std::vector<value_type> objW;
  std::vector<value_type> objB[4];

  // Double-buffered primal evaluation state (margins + cached nonlinear/endpoint evaluations).
  // Flipping `curIdx` on step acceptance swaps current and trial buffers in O(1) without calling
  // Eigen::VectorXd::swap on adjacent struct members.
  struct EvalState {
    Vector mPHi, mPLo, m1;
    Vector smpSi, smpInv2s;
    Vector psiP, psi1;
    std::vector<EndpointKinematics> epKin;

    EvalState(Eigen::Index nP, Eigen::Index n1, Eigen::Index nNlSmp, Eigen::Index nNlP,
              Eigen::Index nNl1, std::size_t nEpSamples)
        : mPHi(nP),
          mPLo(nP),
          m1(n1),
          smpSi(nNlSmp),
          smpInv2s(nNlSmp),
          psiP(nNlP),
          psi1(nNl1),
          epKin(nEpSamples) {}
  };

  // Cached inverse margins, dual multipliers, and per-iteration scratch.
  Vector invMPHi, invMPLo, lamPHi, lamPLo;
  Vector crossPHi, crossPLo, dlamPHi, dlamPLo;
  Vector gdrP, wDualP, wHP, wRhsP;

  Vector invM1, lam1, cross1, dlam1;
  Vector gdr1, wDual1, wH1, wRhs1;

  Vector zLo, zHi, invR, invVHi;
  Vector gradF, rDual, rhs, drAff, dr, rTrial;
  Vector crossZLo, crossZHi, dzLo, dzHi;
  std::vector<value_type> Hgn;

  EvalState states[2];
  int curIdx = 0;

  EvalState& curState() { return states[curIdx]; }
  const EvalState& curState() const { return states[curIdx]; }
  EvalState& trialState() { return states[1 - curIdx]; }

  explicit Workspace(const Problem& p)
      : prob(p),
        n(p.nFree),
        nLinP(p.nLinP),
        nLin1(p.nLin1),
        nNlP(p.nNlP),
        nNl1(p.nNl1),
        nEp(p.nEp),
        nNlSmp(p.nNlSmp),
        nP(nLinP + nNlP),
        n1(nLin1 + nNl1 + nEp),
        nComp(2 * nP + n1 + 2 * n),
        nObj(static_cast<Eigen::Index>(p.obj.size())),
        colP(static_cast<std::size_t>(nP)),
        col1(static_cast<std::size_t>(n1)),
        objSpan(static_cast<std::size_t>(nObj)),
        objW(static_cast<std::size_t>(nObj)),
        invMPHi(nP),
        invMPLo(nP),
        lamPHi(nP),
        lamPLo(nP),
        crossPHi(nP),
        crossPLo(nP),
        dlamPHi(nP),
        dlamPLo(nP),
        gdrP(nP),
        wDualP(nP),
        wHP(nP),
        wRhsP(nP),
        invM1(n1),
        lam1(n1),
        cross1(n1),
        dlam1(n1),
        gdr1(n1),
        wDual1(n1),
        wH1(n1),
        wRhs1(n1),
        zLo(n),
        zHi(n),
        invR(n),
        invVHi(n),
        gradF(n),
        rDual(n),
        rhs(n),
        drAff(n),
        dr(n),
        rTrial(n),
        crossZLo(n),
        crossZHi(n),
        dzLo(n),
        dzHi(n),
        Hgn(static_cast<std::size_t>(n) * 4),
        states{{nP, n1, nNlSmp, nNlP, nNl1, p.epSamples.size()},
               {nP, n1, nNlSmp, nNlP, nNl1, p.epSamples.size()}} {
    if (nLinP > 0) std::copy_n(prob.linPCol.data(), nLinP, colP.data());
    if (nNlP > 0) std::copy_n(prob.nlPCol.data(), nNlP, colP.data() + nLinP);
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
    for (int d = 0; d < 4; ++d) {
      PG[d].resize(static_cast<std::size_t>(nP));
      if (nLinP > 0) std::copy_n(prob.linPA[d].data(), nLinP, PG[d].data());
      OG[d].resize(static_cast<std::size_t>(n1));
      if (nLin1 > 0) std::copy_n(prob.lin1A[d].data(), nLin1, OG[d].data());
      objB[d].resize(static_cast<std::size_t>(nObj));
    }
    for (Eigen::Index i = 0; i < nObj; ++i) {
      const std::size_t ui = static_cast<std::size_t>(i);
      const ObjSample& os = prob.obj[ui];
      objSpan[ui] = static_cast<int32_t>(os.span);
      objW[ui] = os.w;
      for (int d = 0; d < 4; ++d) objB[d][ui] = os.b[static_cast<std::size_t>(d)];
    }
  }

  // Evaluate objective f(r) and optionally gradient/Hessian; returns false if any x_q <= 0.
  bool evalObjective(const Vector& rc, value_type& fOut, bool withGradHess) {
    const value_type* VEGAM_IPM_RESTRICT rv = rc.data();
    const value_type *VEGAM_IPM_RESTRICT ob0 = objB[0].data(),
                                         *VEGAM_IPM_RESTRICT ob1 = objB[1].data(),
                                         *VEGAM_IPM_RESTRICT ob2 = objB[2].data(),
                                         *VEGAM_IPM_RESTRICT ob3 = objB[3].data();
    const value_type* VEGAM_IPM_RESTRICT ow = objW.data();
    const int32_t* VEGAM_IPM_RESTRICT spans = objSpan.data();
    value_type fAcc = 0.0;
    if (withGradHess) gradF.setZero();
    alignas(32) value_type xB[kSimdBlock], gsB[kSimdBlock], hsB[kSimdBlock];
    for (Eigen::Index base = 0; base < nObj; base += kSimdBlock) {
      const Eigen::Index len = std::min(kSimdBlock, nObj - base);
      if (!withGradHess) {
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
        value_type* gData = gradF.data();
        value_type* hData = Hgn.data();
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
          const value_type bArr[4] = {b0, b1, b2, b3};
          addSymRank1(hData, c, hsB[i], bArr);
        }
      }
    }
    fOut = fAcc;
    return std::isfinite(fOut);
  }

  // Flat 64-row SIMD linear margin evaluation; returns false if any margin <= minMargin.
  bool evalLinearMargins(const Vector& rc, EvalState& st, value_type minMargin) const {
    if (!rc.allFinite()) return false;
    const value_type* VEGAM_IPM_RESTRICT rv = rc.data();
    alignas(32) value_type minB[kSimdBlock];
    if (nLinP > 0) {
      const value_type *VEGAM_IPM_RESTRICT a0 = prob.linPA[0].data(),
                                           *VEGAM_IPM_RESTRICT a1 = prob.linPA[1].data(),
                                           *VEGAM_IPM_RESTRICT a2 = prob.linPA[2].data(),
                                           *VEGAM_IPM_RESTRICT a3 = prob.linPA[3].data();
      const value_type *VEGAM_IPM_RESTRICT rHi = prob.linPRhsHi.data(),
                                           *VEGAM_IPM_RESTRICT rLo = prob.linPRhsLo.data();
      const int32_t* VEGAM_IPM_RESTRICT cols = prob.linPCol.data();
      value_type *VEGAM_IPM_RESTRICT outHi = st.mPHi.data(),
                                     *VEGAM_IPM_RESTRICT outLo = st.mPLo.data();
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
      const value_type *VEGAM_IPM_RESTRICT a0 = prob.lin1A[0].data(),
                                           *VEGAM_IPM_RESTRICT a1 = prob.lin1A[1].data(),
                                           *VEGAM_IPM_RESTRICT a2 = prob.lin1A[2].data(),
                                           *VEGAM_IPM_RESTRICT a3 = prob.lin1A[3].data();
      const value_type* VEGAM_IPM_RESTRICT rhsV = prob.lin1Rhs.data();
      const int32_t* VEGAM_IPM_RESTRICT cols = prob.lin1Col.data();
      value_type* VEGAM_IPM_RESTRICT out = st.m1.data();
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
  }

  // Flat 64-row SIMD nonlinear (interior 3rd-order + endpoint QuinticSpline) margin eval, also
  // caching sample sqrt(x), 0.5/sqrt(x), row psi = p^T r + e, and endpoint kinematics.
  bool evalNonlinearMargins(const Vector& rc, EvalState& st, value_type minMargin) const {
    if (!rc.allFinite()) return false;
    const value_type* VEGAM_IPM_RESTRICT rv = rc.data();
    alignas(32) value_type minB[kSimdBlock];
    if (nNlSmp > 0) {
      const value_type *VEGAM_IPM_RESTRICT sb0 = prob.nlSmpB[0].data(),
                                           *VEGAM_IPM_RESTRICT sb1 = prob.nlSmpB[1].data(),
                                           *VEGAM_IPM_RESTRICT sb2 = prob.nlSmpB[2].data(),
                                           *VEGAM_IPM_RESTRICT sb3 = prob.nlSmpB[3].data();
      const int32_t* VEGAM_IPM_RESTRICT sCols = prob.nlSmpCol.data();
      value_type *VEGAM_IPM_RESTRICT ssi = st.smpSi.data(),
                                     *VEGAM_IPM_RESTRICT si2 = st.smpInv2s.data();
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
        const value_type *VEGAM_IPM_RESTRICT pp0 = prob.nlPP[0].data(),
                                             *VEGAM_IPM_RESTRICT pp1 = prob.nlPP[1].data(),
                                             *VEGAM_IPM_RESTRICT pp2 = prob.nlPP[2].data(),
                                             *VEGAM_IPM_RESTRICT pp3 = prob.nlPP[3].data();
        const value_type *VEGAM_IPM_RESTRICT pe = prob.nlPE.data(),
                                             *VEGAM_IPM_RESTRICT rHi = prob.nlPRhsHi.data(),
                                             *VEGAM_IPM_RESTRICT rLo = prob.nlPRhsLo.data();
        const int32_t *VEGAM_IPM_RESTRICT cols = prob.nlPCol.data(),
                                          *VEGAM_IPM_RESTRICT smps = prob.nlPSmp.data();
        value_type *VEGAM_IPM_RESTRICT outHi = st.mPHi.data() + nLinP,
                                       *VEGAM_IPM_RESTRICT outLo = st.mPLo.data() + nLinP,
                                       *VEGAM_IPM_RESTRICT pOut = st.psiP.data();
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
        const value_type *VEGAM_IPM_RESTRICT o1p0 = prob.nl1P[0].data(),
                                             *VEGAM_IPM_RESTRICT o1p1 = prob.nl1P[1].data(),
                                             *VEGAM_IPM_RESTRICT o1p2 = prob.nl1P[2].data(),
                                             *VEGAM_IPM_RESTRICT o1p3 = prob.nl1P[3].data();
        const value_type *VEGAM_IPM_RESTRICT o1e = prob.nl1E.data(),
                                             *VEGAM_IPM_RESTRICT o1Rhs = prob.nl1Rhs.data(),
                                             *VEGAM_IPM_RESTRICT o1Sign = prob.nl1Sign.data();
        const int32_t *VEGAM_IPM_RESTRICT cols = prob.nl1Col.data(),
                                          *VEGAM_IPM_RESTRICT smps = prob.nl1Smp.data();
        value_type *VEGAM_IPM_RESTRICT out = st.m1.data() + nLin1,
                                       *VEGAM_IPM_RESTRICT pOut = st.psi1.data();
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
      st.epKin[esIdx] = ek;
      for (std::size_t idx = es.rowBegin; idx < es.rowEnd; ++idx) {
        const EndpointRow& ep = prob.epRows[idx];
        const value_type m = ep.rhs - evalEndpointRowValue(ep, ek);
        if (!(m > minMargin)) return false;
        st.m1[epOff++] = m;
      }
    }
    return true;
  }

  bool checkVarBounds(const Vector& rc, value_type minMargin) const {
    for (Eigen::Index j = 0; j < n; ++j)
      if (!(rc[j] > minMargin) || !(prob.rUpper[j] - rc[j] > minMargin)) return false;
    return true;
  }

  void initDuals(const Vector& r, value_type mu0) {
    // Clamp the denominator so a near-zero homogeneous/endpoint margin on a warm start never
    // creates a dual spike that destroys stationarity.
    constexpr value_type kInitMarginFloor = 1e-2;
    const EvalState& st = curState();
    for (Eigen::Index i = 0; i < nP; ++i) {
      lamPHi[i] = mu0 / std::max(st.mPHi[i], kInitMarginFloor);
      lamPLo[i] = mu0 / std::max(st.mPLo[i], kInitMarginFloor);
    }
    for (Eigen::Index i = 0; i < n1; ++i) lam1[i] = mu0 / std::max(st.m1[i], kInitMarginFloor);
    for (Eigen::Index j = 0; j < n; ++j) {
      zLo[j] = mu0 / std::max(r[j], kInitMarginFloor * std::max<value_type>(1.0, r[j]));
      const value_type vHi = prob.rUpper[j] - r[j];
      zHi[j] = std::isfinite(vHi) ? (mu0 / std::max(vHi, kInitMarginFloor)) : 0.0;
    }
  }

  // Assemble Gauss-Newton Hessian Hgn, dual residual rDual, cached invM, and complementarity sum.
  void assembleSystem(const Vector& r, value_type& compSum) {
    const EvalState& st = curState();
    compSum = 0.0;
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
      const value_type *VEGAM_IPM_RESTRICT lh = lamPHi.data(),
                                           *VEGAM_IPM_RESTRICT ll = lamPLo.data();
      const value_type *VEGAM_IPM_RESTRICT mh = st.mPHi.data(),
                                           *VEGAM_IPM_RESTRICT ml = st.mPLo.data();
      value_type *VEGAM_IPM_RESTRICT imh = invMPHi.data(), *VEGAM_IPM_RESTRICT iml = invMPLo.data();
      value_type *VEGAM_IPM_RESTRICT wd = wDualP.data(), *VEGAM_IPM_RESTRICT wh = wHP.data();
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
      const value_type *VEGAM_IPM_RESTRICT lr = lam1.data(), *VEGAM_IPM_RESTRICT mr = st.m1.data();
      value_type *VEGAM_IPM_RESTRICT im = invM1.data(), *VEGAM_IPM_RESTRICT wd = wDual1.data(),
                                     *VEGAM_IPM_RESTRICT wh = wH1.data();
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
      const value_type *VEGAM_IPM_RESTRICT pp0 = prob.nlPP[0].data(),
                                           *VEGAM_IPM_RESTRICT pp1 = prob.nlPP[1].data(),
                                           *VEGAM_IPM_RESTRICT pp2 = prob.nlPP[2].data(),
                                           *VEGAM_IPM_RESTRICT pp3 = prob.nlPP[3].data();
      const value_type *VEGAM_IPM_RESTRICT pb0 = prob.nlPB[0].data(),
                                           *VEGAM_IPM_RESTRICT pb1 = prob.nlPB[1].data(),
                                           *VEGAM_IPM_RESTRICT pb2 = prob.nlPB[2].data(),
                                           *VEGAM_IPM_RESTRICT pb3 = prob.nlPB[3].data();
      const value_type *VEGAM_IPM_RESTRICT ps = st.psiP.data(),
                                           *VEGAM_IPM_RESTRICT ssi = st.smpSi.data(),
                                           *VEGAM_IPM_RESTRICT si2 = st.smpInv2s.data();
      const int32_t* VEGAM_IPM_RESTRICT smps = prob.nlPSmp.data();
      value_type *VEGAM_IPM_RESTRICT g0 = PG[0].data() + nLinP,
                                     *VEGAM_IPM_RESTRICT g1 = PG[1].data() + nLinP,
                                     *VEGAM_IPM_RESTRICT g2 = PG[2].data() + nLinP,
                                     *VEGAM_IPM_RESTRICT g3 = PG[3].data() + nLinP;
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
      const value_type *VEGAM_IPM_RESTRICT p0 = prob.nl1P[0].data(),
                                           *VEGAM_IPM_RESTRICT p1 = prob.nl1P[1].data(),
                                           *VEGAM_IPM_RESTRICT p2 = prob.nl1P[2].data(),
                                           *VEGAM_IPM_RESTRICT p3 = prob.nl1P[3].data();
      const value_type *VEGAM_IPM_RESTRICT b0 = prob.nl1B[0].data(),
                                           *VEGAM_IPM_RESTRICT b1 = prob.nl1B[1].data(),
                                           *VEGAM_IPM_RESTRICT b2 = prob.nl1B[2].data(),
                                           *VEGAM_IPM_RESTRICT b3 = prob.nl1B[3].data();
      const value_type *VEGAM_IPM_RESTRICT sgn = prob.nl1Sign.data(),
                                           *VEGAM_IPM_RESTRICT ps = st.psi1.data(),
                                           *VEGAM_IPM_RESTRICT ssi = st.smpSi.data(),
                                           *VEGAM_IPM_RESTRICT si2 = st.smpInv2s.data();
      const int32_t* VEGAM_IPM_RESTRICT smps = prob.nl1Smp.data();
      value_type *VEGAM_IPM_RESTRICT g0 = OG[0].data() + nLin1,
                                     *VEGAM_IPM_RESTRICT g1 = OG[1].data() + nLin1,
                                     *VEGAM_IPM_RESTRICT g2 = OG[2].data() + nLin1,
                                     *VEGAM_IPM_RESTRICT g3 = OG[3].data() + nLin1;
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
        const EndpointKinematics& ek = st.epKin[esIdx];
        for (std::size_t idx = es.rowBegin; idx < es.rowEnd; ++idx) {
          const std::size_t dst = static_cast<std::size_t>(epOff++);
          value_type dcdx = 0.0, dcda = 0.0;
          evalEndpointRowGrad(prob.epRows[idx], ek, dcdx, dcda);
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
  }

  // Compute affine-scaling step statistics and Mehrotra cross terms from drAff.
  void computePredictorStats(value_type& qmax, value_type& qmin, value_type& s1, value_type& s3) {
    qmax = 1.0;
    qmin = 0.0;
    s1 = 0.0;
    s3 = 0.0;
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
  }

  // Solve corrector direction, recover dual steps, and run fraction-to-boundary backtracking.
  bool tryCorrectorStep(BandedCholesky4& chol, const Vector& r, value_type sigmaMu,
                        value_type crossWeight, bool refreshLinExact, value_type& apOut,
                        value_type& adOut) {
    rhs = -gradF;
    for (Eigen::Index j = 0; j < n; ++j) {
      rhs[j] += (sigmaMu - crossWeight * crossZLo[j]) * invR[j];
      if (invVHi[j] > 0.0) rhs[j] -= (sigmaMu - crossWeight * crossZHi[j]) * invVHi[j];
    }
    if (nP > 0) {
      const value_type *VEGAM_IPM_RESTRICT imh = invMPHi.data(),
                                           *VEGAM_IPM_RESTRICT iml = invMPLo.data();
      const value_type *VEGAM_IPM_RESTRICT ch = crossPHi.data(),
                                           *VEGAM_IPM_RESTRICT cl = crossPLo.data();
      value_type* VEGAM_IPM_RESTRICT wOut = wRhsP.data();
#pragma omp simd
      for (Eigen::Index i = 0; i < nP; ++i) {
        wOut[i] =
            (sigmaMu - crossWeight * cl[i]) * iml[i] - (sigmaMu - crossWeight * ch[i]) * imh[i];
      }
      accumulateRhsFlat(PG[0].data(), PG[1].data(), PG[2].data(), PG[3].data(), wRhsP.data(),
                        colP.data(), nP, rhs.data());
    }
    if (n1 > 0) {
      const value_type *VEGAM_IPM_RESTRICT im = invM1.data(),
                                           *VEGAM_IPM_RESTRICT cr = cross1.data();
      value_type* VEGAM_IPM_RESTRICT wOut = wRhs1.data();
#pragma omp simd
      for (Eigen::Index i = 0; i < n1; ++i) wOut[i] = -(sigmaMu - crossWeight * cr[i]) * im[i];
      accumulateRhsFlat(OG[0].data(), OG[1].data(), OG[2].data(), OG[3].data(), wRhs1.data(),
                        col1.data(), n1, rhs.data());
    }

    dr = rhs;
    chol.solveScaledInPlace(dr);
    if (!dr.allFinite()) return false;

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
      recoverOneFlat(OG[0].data(), OG[1].data(), OG[2].data(), OG[3].data(), col1.data(), dr.data(),
                     invM1.data(), lam1.data(), cross1.data(), dlam1.data(), gdr1.data(), sigmaMu,
                     crossWeight, n1, invAp, invAd);
    }

    const value_type apMax = invAp > kTau ? kTau / invAp : 1.0;
    const value_type adMax = invAd > kTau ? kTau / invAd : 1.0;
    if (!std::isfinite(apMax) || !std::isfinite(adMax)) return false;

    EvalState& tri = trialState();
    value_type ap = apMax;
    for (int bt = 0; bt < 24; ++bt) {
      rTrial = r + ap * dr;
      value_type fTrial = 0.0;
      if (checkVarBounds(rTrial, 0.0) && evalNonlinearMargins(rTrial, tri, 0.0) &&
          evalObjective(rTrial, fTrial, false)) {
        if (updateTrialLinearMargins(ap, refreshLinExact)) {
          apOut = ap;
          adOut = (ap < apMax && apMax > 0.0) ? (adMax * (ap / apMax)) : adMax;
          return true;
        }
      }
      ap *= (bt == 0 ? 0.8 : 0.6);
    }
    return false;
  }

  bool updateTrialLinearMargins(value_type ap, bool refreshLinExact) {
    if (nLinP + nLin1 == 0) return true;
    EvalState& tri = trialState();
    if (refreshLinExact) return evalLinearMargins(rTrial, tri, 0.0);
    const EvalState& cur = curState();
    alignas(32) value_type minB[kSimdBlock];
    bool fastOk = true;
    const value_type *VEGAM_IPM_RESTRICT gp = gdrP.data(),
                                         *VEGAM_IPM_RESTRICT mhSrc = cur.mPHi.data(),
                                         *VEGAM_IPM_RESTRICT mlSrc = cur.mPLo.data();
    value_type *VEGAM_IPM_RESTRICT mhDst = tri.mPHi.data(),
                                   *VEGAM_IPM_RESTRICT mlDst = tri.mPLo.data();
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
    const value_type *VEGAM_IPM_RESTRICT g1v = gdr1.data(),
                                         *VEGAM_IPM_RESTRICT m1Src = cur.m1.data();
    value_type* VEGAM_IPM_RESTRICT m1Dst = tri.m1.data();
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
    return fastOk ? true : evalLinearMargins(rTrial, tri, 0.0);
  }

  void acceptStep(Vector& r, value_type ad, value_type lamFloor) {
    r = rTrial;
    curIdx ^= 1;

    auto updateDual = [&](Vector& lam, const Vector& dlam) {
      const Eigen::Index sz = lam.size();
      value_type* VEGAM_IPM_RESTRICT ld = lam.data();
      const value_type* VEGAM_IPM_RESTRICT dd = dlam.data();
#pragma omp simd
      for (Eigen::Index i = 0; i < sz; ++i) ld[i] = std::max(ld[i] + ad * dd[i], lamFloor);
    };
    updateDual(lamPHi, dlamPHi);
    updateDual(lamPLo, dlamPLo);
    updateDual(lam1, dlam1);
    updateDual(zLo, dzLo);
    for (Eigen::Index j = 0; j < n; ++j)
      if (std::isfinite(prob.rUpper[j])) zHi[j] = std::max(zHi[j] + ad * dzHi[j], lamFloor);
  }
};

BandedIPM::Status BandedIPM::solve(const Problem& prob, Vector& r, const Options& opts) {
  Workspace ws(prob);
  const Eigen::Index n = ws.n;
  m_chol.resize(n);
  m_iterations = 0;

  // Initialize margins & scale-invariant centered dual multipliers.
  value_type fCur = 0.0;
  Workspace::EvalState& initSt = ws.curState();
  if (!ws.evalObjective(r, fCur, false) || !ws.checkVarBounds(r, 0.0) ||
      !ws.evalLinearMargins(r, initSt, 0.0) || !ws.evalNonlinearMargins(r, initSt, 0.0)) {
    return Status::InitialInfeasible;
  }
  const value_type mu0 = std::max<value_type>(
      1e-300, opts.initial_mu_scale * fCur / static_cast<value_type>(std::max<Eigen::Index>(n, 1)));
  ws.initDuals(r, mu0);

  // Track the shortest strictly feasible iterate.
  Vector bestR = r;
  value_type bestF = fCur;
  value_type prevF = infty;
  int smallGainCount = 0;

  const value_type tol = std::max<value_type>(opts.tolerance, 1e-10);
  const int maxIter = std::max(opts.max_iterations, 1);
  const bool hasNonlinear = (ws.nNlP + ws.nNl1 + ws.nEp) > 0;

  Status status = Status::MaxIterations;
  for (int iter = 0; iter < maxIter; ++iter) {
    m_iterations = iter + 1;

    // 1. Objective gradient/Hessian + flat SIMD assembly of invM, Jacobians, Hgn, rDual, compSum.
    std::fill(ws.Hgn.begin(), ws.Hgn.end(), 0.0);
    if (!ws.evalObjective(r, fCur, true)) {
      status = Status::NumericalFailure;
      break;
    }
    if (fCur < bestF) {
      bestF = fCur;
      bestR = r;
    }
    value_type compSum = 0.0;
    ws.assembleSystem(r, compSum);
    const value_type mu = compSum / static_cast<value_type>(ws.nComp);

    // Check KKT convergence: require BOTH small complementarity gap AND Euler-weighted dual
    // stationarity (sum_j (-gradF_j) * r_j == 0.5 * f(r) identically).
    const value_type relGap = compSum / std::max<value_type>(1e-300, std::abs(fCur));
    value_type dualEnergy = 0.0;
    for (Eigen::Index j = 0; j < n; ++j) dualEnergy += std::abs(ws.rDual[j]) * r[j];
    const value_type relDual = dualEnergy / std::max<value_type>(1e-300, 0.5 * std::abs(fCur));
    const value_type dualTol = std::max<value_type>(4.0 * tol, 1e-4);
    if (iter > 0) {
      const value_type relGain = (prevF - fCur) / std::max<value_type>(1e-300, std::abs(prevF));
      if ((relGap <= tol && relDual <= dualTol) || (relGap <= 1e-2 * tol && relDual <= 2e-2)) {
        status = Status::Optimal;
        break;
      }
      if (relGain >= 0.0 && relGain <= 0.05 * tol && relGap <= 5.0 * tol &&
          relDual <= std::max<value_type>(5.0 * dualTol, 2e-2)) {
        if (++smallGainCount >= 2) {
          status = Status::Optimal;
          break;
        }
      } else {
        smallGainCount = 0;
      }
    }
    prevF = fCur;

    // 2. Equilibrated banded LDL^T factorization of SPD Gauss-Newton Hessian (reused for predictor
    // + corrector). Symmetric Jacobi scaling S * H * S makes every diagonal unit so regularization
    // and pivot checks are strictly relative to each variable's own curvature, preventing large
    // diagonals at tight jumps from stalling well-scaled controls elsewhere on the path.
    if (!m_chol.computeScaling(ws.Hgn)) {
      status = Status::NumericalFailure;
      break;
    }
    bool factored = false;
    value_type relReg = 0.0;
    for (int tries = 0; tries < 13; ++tries) {
      m_chol.loadScaled(ws.Hgn, relReg);
      if (m_chol.factorize(1e-14)) {
        factored = true;
        break;
      }
      relReg = (relReg == 0.0) ? value_type(1e-12) : (relReg * 10.0);
    }
    if (!factored) {
      status = Status::NumericalFailure;
      break;
    }

    // 3. Predictor (affine-scaling direction targeting m_j * lam_j = 0).
    // Exact algebraic cancellation for strictly feasible iterates gives H * drAff = -gradF.
    ws.drAff = -ws.gradF;
    m_chol.solveScaledInPlace(ws.drAff);
    if (!ws.drAff.allFinite()) {
      status = Status::NumericalFailure;
      break;
    }

    value_type qmax = 1.0, qmin = 0.0, s1 = 0.0, s3 = 0.0;
    ws.computePredictorStats(qmax, qmin, s1, s3);

    const value_type apAff = qmax > 1.0 ? 1.0 / qmax : 1.0;
    const value_type adAff = qmin < 0.0 ? 1.0 / (1.0 - qmin) : 1.0;
    // Algebraic identity (m*dl + dm*lam = -m*lam) yields exact compAff in one pass:
    const value_type compAff =
        (1.0 - adAff) * compSum + (apAff - adAff) * s1 + (apAff * adAff) * s3;
    const value_type muAff = std::max<value_type>(0.0, compAff / static_cast<value_type>(ws.nComp));
    const value_type ratio =
        mu > 0.0 ? std::clamp(muAff / mu, value_type(0.0), value_type(1.0)) : 0.0;
    value_type sigma = std::clamp(ratio * ratio * ratio, value_type(1e-4), value_type(0.95));
    if (relDual > 0.1 && relGap < 0.25 && relGap < 0.5 * relDual)
      sigma = std::max<value_type>(sigma, 0.5);
    const value_type sigmaMu = sigma * mu;

    // 4. Corrector + 5. Fraction-to-the-boundary + backtracking line search.
    const bool refreshLinExact = ((iter & 15) == 15);
    value_type ap = 0.0, ad = 0.0;
    bool stepped = ws.tryCorrectorStep(m_chol, r, sigmaMu, 1.0, refreshLinExact, ap, ad);
    if (!stepped || (hasNonlinear && std::min(ap, ad) < 0.05)) {
      value_type ap2 = 0.0, ad2 = 0.0;
      if (ws.tryCorrectorStep(m_chol, r, sigmaMu, 0.0, refreshLinExact, ap2, ad2) &&
          (!stepped || std::min(ap2, ad2) > std::min(ap, ad))) {
        stepped = true;
        ap = ap2;
        ad = ad2;
      } else if (stepped) {
        ws.tryCorrectorStep(m_chol, r, sigmaMu, 1.0, refreshLinExact, ap, ad);
      }
    }
    if (!stepped) {
      status = Status::NumericalFailure;
      break;
    }

    // 6. Update primal & dual iterates (O(1) pointer swaps + flat SIMD dual floor).
    const value_type stepNorm = ap * ws.dr.cwiseAbs().maxCoeff();
    const value_type rNorm = std::max<value_type>(1e-300, r.cwiseAbs().maxCoeff());
    ws.acceptStep(r, ad, 1e-16 * mu);

    if (stepNorm <= 1e-12 * rNorm && relGap <= 10.0 * tol && relDual <= 5.0 * dualTol) {
      status = Status::Optimal;
      break;
    }
  }

  // Retain the shortest strictly feasible iterate.
  value_type fFinal = 0.0;
  if (ws.evalObjective(r, fFinal, false) && fFinal < bestF) {
    bestF = fFinal;
    bestR = r;
  }
  r = bestR;
  return status;
}

bool BandedIPM::solvePhaseI(const Problem& prob, const Vector& rSeed, Vector& r, PhaseIInfo* info) {
  // General Phase-I feasibility solver (handles constraints that exclude rest at interior points,
  // e.g., x_min(s) > 0, asymmetric acceleration bounds, or gravity exceeding torque without motion).
  // Minimize smooth squared-hinge violation Phi(r) = 0.5 * sum_j max(0, c_j(r) + eps)^2 via damped
  // banded Gauss-Newton (reusing BandedCholesky4).
  const Eigen::Index nFree = prob.nFree;
  r = rSeed;
  const value_type epsTarget = 1e-4;
  std::vector<value_type> Hbuf(static_cast<std::size_t>(nFree) * 4, 0.0);
  Vector grad(nFree), dr(nFree);
  Vector smpSi(prob.nNlSmp), smpInv2s(prob.nNlSmp);
  m_chol.resize(nFree);

  auto evalViol = [&](const Vector& rc, value_type& maxC, Eigen::Index& worstGrp, value_type& phi,
                      Vector* outGrad, std::vector<value_type>* outH) {
    maxC = -infty;
    worstGrp = -1;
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
        worstGrp = grp;
      }
      const value_type v = c + epsTarget;
      if (v > 0.0) {
        phi += 0.5 * v * v;
        if (outGrad)
          for (int d = 0; d < 4; ++d) (*outGrad)[grp + d] += (v * sign) * a[d];
        if (outH) addSymRank1(outH->data(), grp, 1.0, a);
      }
    };

    for (Eigen::Index row = 0; row < prob.nLinP; ++row) {
      const std::size_t ur = static_cast<std::size_t>(row);
      const Eigen::Index grp = prob.linPCol[ur];
      const value_type a[4] = {prob.linPA[0][ur], prob.linPA[1][ur], prob.linPA[2][ur],
                               prob.linPA[3][ur]};
      const value_type val = dot4(a, rc.data() + grp);
      accumLinearViol(grp, val - prob.linPRhsHi[ur], a, 1.0);
      accumLinearViol(grp, -val - prob.linPRhsLo[ur], a, -1.0);
    }
    for (Eigen::Index row = 0; row < prob.nLin1; ++row) {
      const std::size_t ur = static_cast<std::size_t>(row);
      const Eigen::Index grp = prob.lin1Col[ur];
      const value_type a[4] = {prob.lin1A[0][ur], prob.lin1A[1][ur], prob.lin1A[2][ur],
                               prob.lin1A[3][ur]};
      accumLinearViol(grp, dot4(a, rc.data() + grp) - prob.lin1Rhs[ur], a, 1.0);
    }

    if (prob.nNlSmp > 0) {
      for (Eigen::Index s = 0; s < prob.nNlSmp; ++s) {
        const std::size_t us = static_cast<std::size_t>(s);
        const value_type b[4] = {prob.nlSmpB[0][us], prob.nlSmpB[1][us], prob.nlSmpB[2][us],
                                 prob.nlSmpB[3][us]};
        const value_type xi = dot4(b, rc.data() + prob.nlSmpCol[us]);
        if (!(xi > 0.0)) {
          maxC = infty;
          phi = infty;
          return;
        }
        const value_type si = std::sqrt(xi);
        smpSi[s] = si;
        smpInv2s[s] = 0.5 / si;
      }
      auto handleSide = [&](Eigen::Index grp, value_type si, value_type inv2s, value_type sign,
                            const value_type b[4], const value_type p[4], value_type psi,
                            value_type rhs) {
        const value_type c = sign * si * psi - rhs;
        if (c > maxC) {
          maxC = c;
          worstGrp = grp;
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
      for (Eigen::Index row = 0; row < prob.nNlP; ++row) {
        const std::size_t ur = static_cast<std::size_t>(row);
        const Eigen::Index grp = prob.nlPCol[ur];
        const Eigen::Index s = prob.nlPSmp[ur];
        const value_type b[4] = {prob.nlPB[0][ur], prob.nlPB[1][ur], prob.nlPB[2][ur],
                                 prob.nlPB[3][ur]};
        const value_type p[4] = {prob.nlPP[0][ur], prob.nlPP[1][ur], prob.nlPP[2][ur],
                                 prob.nlPP[3][ur]};
        const value_type psi = dot4(p, rc.data() + grp) + prob.nlPE[ur];
        handleSide(grp, smpSi[s], smpInv2s[s], 1.0, b, p, psi, prob.nlPRhsHi[ur]);
        handleSide(grp, smpSi[s], smpInv2s[s], -1.0, b, p, psi, prob.nlPRhsLo[ur]);
      }
      for (Eigen::Index row = 0; row < prob.nNl1; ++row) {
        const std::size_t ur = static_cast<std::size_t>(row);
        const Eigen::Index grp = prob.nl1Col[ur];
        const Eigen::Index s = prob.nl1Smp[ur];
        const value_type b[4] = {prob.nl1B[0][ur], prob.nl1B[1][ur], prob.nl1B[2][ur],
                                 prob.nl1B[3][ur]};
        const value_type p[4] = {prob.nl1P[0][ur], prob.nl1P[1][ur], prob.nl1P[2][ur],
                                 prob.nl1P[3][ur]};
        const value_type psi = dot4(p, rc.data() + grp) + prob.nl1E[ur];
        handleSide(grp, smpSi[s], smpInv2s[s], prob.nl1Sign[ur], b, p, psi, prob.nl1Rhs[ur]);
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
      const Eigen::Index epGrp = es.isStart ? -1 : -2;
      for (std::size_t idx = es.rowBegin; idx < es.rowEnd; ++idx) {
        const EndpointRow& ep = prob.epRows[idx];
        const value_type c = evalEndpointRowValue(ep, ek) - ep.rhs;
        if (c > maxC) {
          maxC = c;
          worstGrp = epGrp;
        }
        const value_type v = c + epsTarget;
        if (v > 0.0) {
          phi += 0.5 * v * v;
          if (outGrad || outH) {
            value_type dcdx = 0.0, dcda = 0.0;
            evalEndpointRowGrad(ep, ek, dcdx, dcda);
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
    value_type maxC = 0.0, phi = 0.0;
    Eigen::Index worstGrp = -1;
    evalViol(r, maxC, worstGrp, phi, &grad, &Hbuf);
    if (info) info->worstGroup = worstGrp;
    if (maxC < -1e-9) return true;

    if (!m_chol.computeScaling(Hbuf, /*allowZeroDiag=*/true)) break;
    value_type relReg = 1e-6;
    bool factored = false;
    for (int tries = 0; tries < 8; ++tries) {
      m_chol.loadScaled(Hbuf, relReg);
      if (m_chol.factorize(1e-14)) {
        factored = true;
        break;
      }
      relReg *= 10.0;
    }
    if (!factored) break;
    dr = -grad;
    m_chol.solveScaledInPlace(dr);
    if (!dr.allFinite()) break;

    value_type alpha = 1.0;
    for (Eigen::Index j = 0; j < nFree; ++j)
      alpha = std::min(alpha, maxStepPositive(r[j], dr[j], 0.95));
    bool accepted = false;
    for (int ls = 0; ls < 16; ++ls) {
      Vector rTrial = r + alpha * dr;
      value_type maxCT = 0.0, phiT = 0.0;
      Eigen::Index worstGrpT = -1;
      evalViol(rTrial, maxCT, worstGrpT, phiT, nullptr, nullptr);
      if (phiT < phi) {
        r = std::move(rTrial);
        accepted = true;
        break;
      }
      alpha *= 0.5;
    }
    if (!accepted) break;
  }

  value_type maxC = 0.0, phi = 0.0;
  Eigen::Index worstGrp = -1;
  evalViol(r, maxC, worstGrp, phi, nullptr, nullptr);
  if (info) info->worstGroup = worstGrp;
  return maxC < -1e-12;
}

}  // namespace solver
}  // namespace vegam
