// Direct pentadiagonal primal-dual barrier interior-point solver and O(Nm) global
// optimality certificate (Chen & Ding, arXiv:2612.21150).

#include "solver/pentadiagonal_ipm.hpp"

#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace vegam {
namespace solver {
namespace {

constexpr value_type kXi = 0.995;  // fraction-to-the-boundary parameter
constexpr value_type kArmijoC1 = 1e-4;
constexpr value_type kDualSafeguardLo = 1e-8;
constexpr value_type kDualSafeguardHi = 1e8;

inline void addSym2(value_type* H, Eigen::Index i0, Eigen::Index i1, value_type h00, value_type h10,
                    value_type h11) {
  H[static_cast<std::size_t>(i0) * 3] += h00;
  if (i1 == i0) {
    H[static_cast<std::size_t>(i0) * 3] += h11 + 2.0 * h10;
    return;
  }
  H[static_cast<std::size_t>(i1) * 3] += h11;
  if (i1 > i0) {
    H[static_cast<std::size_t>(i1) * 3 + static_cast<std::size_t>(i1 - i0)] += h10;
  } else {
    H[static_cast<std::size_t>(i0) * 3 + static_cast<std::size_t>(i0 - i1)] += h10;
  }
}

inline void addRank1_2(value_type* H, Eigen::Index i0, Eigen::Index i1, value_type w, value_type g0,
                       value_type g1) {
  addSym2(H, i0, i1, w * g0 * g0, w * g1 * g0, w * g1 * g1);
}

inline void addRank1_3(value_type* H, Eigen::Index idx, Eigen::Index n, value_type w, value_type gm,
                       value_type g0, value_type gp) {
  const value_type wg0 = w * g0;
  H[static_cast<std::size_t>(idx) * 3] += wg0 * g0;
  const bool hasM = (idx > 0);
  const bool hasP = (idx + 1 < n);
  if (hasM) {
    const value_type wgm = w * gm;
    H[static_cast<std::size_t>(idx - 1) * 3] += wgm * gm;
    H[static_cast<std::size_t>(idx) * 3 + 1] += wg0 * gm;
    if (hasP) {
      H[static_cast<std::size_t>(idx + 1) * 3 + 2] += wgm * gp;
    }
  }
  if (hasP) {
    const value_type wgp = w * gp;
    H[static_cast<std::size_t>(idx + 1) * 3] += wgp * gp;
    H[static_cast<std::size_t>(idx + 1) * 3 + 1] += wgp * g0;
  }
}

}  // namespace

struct PentadiagonalIPM::Workspace {
  const Problem& prob;
  Eigen::Index n = 0;
  Eigen::Index nBoxHi = 0, nBoxLo = 0;
  Eigen::Index nLinP = 0, nLin1 = 0, nLin3 = 0, nQuad2 = 0;
  Eigen::Index nNlP = 0, nNl1 = 0, nQuad3 = 0, nEp = 0;
  Eigen::Index K = 0;
  bool hasNonlinear = false;

  std::vector<int32_t> boxHiIdx, boxLoIdx;
  std::vector<value_type> boxHiInv, boxLoInv;

  struct EvalState {
    value_type T = 0.0;
    value_type sumLogS = 0.0;
    Vector sq, invSq, inv2Sq, inv4Sq3;
    Vector sBoxHi, sBoxLo;
    Vector sLinPHi, sLinPLo, sLin1, sLin3;
    Vector sQuad2, q2Val;
    Vector sNlPHi, sNlPLo, psiNlP;
    Vector sNl1, psiNl1;
    Vector sQuad3, q3Val, q3Gm, q3G0, q3Gp;
    Vector sEp;
    std::vector<EndpointKinematics> epKin;

    EvalState(Eigen::Index n, Eigen::Index nBoxHi, Eigen::Index nBoxLo, Eigen::Index nLinP,
              Eigen::Index nLin1, Eigen::Index nLin3, Eigen::Index nQuad2, Eigen::Index nNlP,
              Eigen::Index nNl1, Eigen::Index nQuad3, Eigen::Index nEp, std::size_t nEpSamples)
        : sq(n),
          invSq(n),
          inv2Sq(n),
          inv4Sq3(n),
          sBoxHi(nBoxHi),
          sBoxLo(nBoxLo),
          sLinPHi(nLinP),
          sLinPLo(nLinP),
          sLin1(nLin1),
          sLin3(nLin3),
          sQuad2(nQuad2),
          q2Val(nQuad2),
          sNlPHi(nNlP),
          sNlPLo(nNlP),
          psiNlP(nNlP),
          sNl1(nNl1),
          psiNl1(nNl1),
          sQuad3(nQuad3),
          q3Val(nQuad3),
          q3Gm(nQuad3),
          q3G0(nQuad3),
          q3Gp(nQuad3),
          sEp(nEp),
          epKin(nEpSamples) {}
  };

  // Dual multipliers z and steps dz.
  Vector zBoxHi, zBoxLo, dzBoxHi, dzBoxLo;
  Vector zLinPHi, zLinPLo, dzLinPHi, dzLinPLo;
  Vector zLin1, dzLin1;
  Vector zLin3, dzLin3;
  Vector zQuad2, dzQuad2;
  Vector zNlPHi, zNlPLo, dzNlPHi, dzNlPLo;
  Vector zNl1, dzNl1;
  Vector zQuad3, dzQuad3;
  Vector zEp, dzEp;

  // Per-iteration assembly buffers.
  Vector gradT, gBarrier, dx, xTrial;
  std::vector<value_type> H;

  EvalState states[2];
  int curIdx = 0;

  EvalState& cur() { return states[curIdx]; }
  const EvalState& cur() const { return states[curIdx]; }
  EvalState& trial() { return states[1 - curIdx]; }

  explicit Workspace(const Problem& p)
      : prob(p),
        n(p.n),
        nLinP(p.nLinP),
        nLin1(p.nLin1),
        nLin3(p.nLin3),
        nQuad2(p.nQuad2),
        nNlP(p.nNlP),
        nNl1(p.nNl1),
        nQuad3(p.nQuad3),
        nEp(p.nEp),
        hasNonlinear(nQuad2 > 0 || nNlP > 0 || nNl1 > 0 || nQuad3 > 0 || nEp > 0),
        gradT(n),
        gBarrier(n),
        dx(n),
        xTrial(n),
        H(static_cast<std::size_t>(n) * 3),
        states{
            {n, 0, 0, nLinP, nLin1, nLin3, nQuad2, nNlP, nNl1, nQuad3, nEp, p.epSamples.size()},
            {n, 0, 0, nLinP, nLin1, nLin3, nQuad2, nNlP, nNl1, nQuad3, nEp, p.epSamples.size()}} {
    boxHiIdx.reserve(static_cast<std::size_t>(n));
    boxHiInv.reserve(static_cast<std::size_t>(n));
    boxLoIdx.reserve(static_cast<std::size_t>(n));
    boxLoInv.reserve(static_cast<std::size_t>(n));
    for (Eigen::Index i = 0; i < n; ++i) {
      if (i < prob.xUpper.size() && std::isfinite(prob.xUpper[i]) && prob.xUpper[i] > 0.0) {
        boxHiIdx.push_back(static_cast<int32_t>(i));
        boxHiInv.push_back(1.0 / prob.xUpper[i]);
      }
      if (i < prob.xLower.size() && prob.xLower[i] > 0.0) {
        boxLoIdx.push_back(static_cast<int32_t>(i));
        const value_type scale = (i < prob.xUpper.size() && std::isfinite(prob.xUpper[i]) &&
                                  prob.xUpper[i] > prob.xLower[i])
                                     ? (prob.xUpper[i] - prob.xLower[i])
                                     : prob.xLower[i];
        boxLoInv.push_back(1.0 / std::max(scale, value_type(1e-30)));
      }
    }
    nBoxHi = static_cast<Eigen::Index>(boxHiIdx.size());
    nBoxLo = static_cast<Eigen::Index>(boxLoIdx.size());
    K = nBoxHi + nBoxLo + 2 * nLinP + nLin1 + nLin3 + nQuad2 + 2 * nNlP + nNl1 + nQuad3 + nEp;

    for (int s = 0; s < 2; ++s) {
      states[s].sBoxHi.resize(nBoxHi);
      states[s].sBoxLo.resize(nBoxLo);
    }
    zBoxHi.resize(nBoxHi);
    dzBoxHi.resize(nBoxHi);
    zBoxLo.resize(nBoxLo);
    dzBoxLo.resize(nBoxLo);
    zLinPHi.resize(nLinP);
    zLinPLo.resize(nLinP);
    dzLinPHi.resize(nLinP);
    dzLinPLo.resize(nLinP);
    zLin1.resize(nLin1);
    dzLin1.resize(nLin1);
    zLin3.resize(nLin3);
    dzLin3.resize(nLin3);
    zQuad2.resize(nQuad2);
    dzQuad2.resize(nQuad2);
    zNlPHi.resize(nNlP);
    zNlPLo.resize(nNlP);
    dzNlPHi.resize(nNlP);
    dzNlPLo.resize(nNlP);
    zNl1.resize(nNl1);
    dzNl1.resize(nNl1);
    zQuad3.resize(nQuad3);
    dzQuad3.resize(nQuad3);
    zEp.resize(nEp);
    dzEp.resize(nEp);
  }

  // Evaluate objective T(x), all true constraint slacks s(x) = -c(x), and sum_k log(s_k).
  // Returns false immediately if any x_i <= 0 or any s_k <= 0 or non-finite.
  bool evalState(const Vector& xv, EvalState& st) const {
    const value_type* x = xv.data();
    const value_type* w = prob.w.data();
    value_type* sq = st.sq.data();
    value_type* invSq = st.invSq.data();
    value_type* inv2Sq = st.inv2Sq.data();
    value_type* inv4Sq3 = st.inv4Sq3.data();

    value_type T = 0.0;
    for (Eigen::Index i = 0; i < n; ++i) {
      const value_type xi = x[i];
      if (!(xi > 0.0) || !std::isfinite(xi)) return false;
      const value_type s = std::sqrt(xi);
      const value_type is = 1.0 / s;
      sq[i] = s;
      invSq[i] = is;
      inv2Sq[i] = 0.5 * is;
      inv4Sq3[i] = 0.25 * is / xi;
      T += w[i] * is;
    }
    if (!std::isfinite(T)) return false;
    st.T = T;

    value_type sumLog = 0.0;
    // Multiply positive slacks in batches to cut std::log calls ~6-8x while avoiding underflow.
    value_type logProd = 1.0;
    auto pushLog = [&](value_type s) {
      logProd *= s;
      if (logProd < 1e-120) {
        sumLog += std::log(logProd);
        logProd = 1.0;
      }
    };

    // Box upper bounds.
    for (Eigen::Index r = 0; r < nBoxHi; ++r) {
      const std::size_t ur = static_cast<std::size_t>(r);
      const value_type s = 1.0 - x[boxHiIdx[ur]] * boxHiInv[ur];
      if (!(s > 0.0)) return false;
      st.sBoxHi[r] = s;
      pushLog(s);
    }
    // Box lower bounds.
    for (Eigen::Index r = 0; r < nBoxLo; ++r) {
      const std::size_t ur = static_cast<std::size_t>(r);
      const int32_t i = boxLoIdx[ur];
      const value_type s = (x[i] - prob.xLower[i]) * boxLoInv[ur];
      if (!(s > 0.0)) return false;
      st.sBoxLo[r] = s;
      pushLog(s);
    }

    // 2-sample paired linear.
    if (nLinP > 0) {
      const int32_t* idx = prob.linPIdx.data();
      const value_type* am = prob.linPAm.data();
      const value_type* ap = prob.linPAp.data();
      const value_type* rHi = prob.linPRhsHi.data();
      const value_type* rLo = prob.linPRhsLo.data();
      const value_type* iHi = prob.linPInvHi.data();
      const value_type* iLo = prob.linPInvLo.data();
      value_type* sHi = st.sLinPHi.data();
      value_type* sLo = st.sLinPLo.data();
      for (Eigen::Index r = 0; r < nLinP; ++r) {
        const int32_t i = idx[r];
        const value_type v = am[r] * x[i] + ap[r] * x[i + 1];
        const value_type sh = (rHi[r] - v) * iHi[r];
        const value_type sl = (rLo[r] + v) * iLo[r];
        if (!(sh > 0.0) || !(sl > 0.0)) return false;
        sHi[r] = sh;
        sLo[r] = sl;
        pushLog(sh * sl);
      }
    }

    // 2-sample one-sided linear.
    if (nLin1 > 0) {
      const int32_t* idx = prob.lin1Idx.data();
      const value_type* am = prob.lin1Am.data();
      const value_type* ap = prob.lin1Ap.data();
      const value_type* rhs = prob.lin1Rhs.data();
      const value_type* inv = prob.lin1Inv.data();
      value_type* sOut = st.sLin1.data();
      for (Eigen::Index r = 0; r < nLin1; ++r) {
        const int32_t i = idx[r];
        const value_type s = (rhs[r] - (am[r] * x[i] + ap[r] * x[i + 1])) * inv[r];
        if (!(s > 0.0)) return false;
        sOut[r] = s;
        pushLog(s);
      }
    }

    // 3-sample one-sided linear.
    if (nLin3 > 0) {
      const int32_t* idx = prob.lin3Idx.data();
      const value_type* am = prob.lin3Am.data();
      const value_type* a0 = prob.lin3A0.data();
      const value_type* ap = prob.lin3Ap.data();
      const value_type* rhs = prob.lin3Rhs.data();
      const value_type* inv = prob.lin3Inv.data();
      value_type* sOut = st.sLin3.data();
      for (Eigen::Index r = 0; r < nLin3; ++r) {
        const int32_t i = idx[r];
        const value_type xm = (i > 0) ? x[i - 1] : prob.fixedLeft;
        const value_type xp = (i + 1 < n) ? x[i + 1] : prob.fixedRight;
        const value_type s = (rhs[r] - (am[r] * xm + a0[r] * x[i] + ap[r] * xp)) * inv[r];
        if (!(s > 0.0)) return false;
        sOut[r] = s;
        pushLog(s);
      }
    }

    // 2-sample quadratic norm^2.
    if (nQuad2 > 0) {
      const int32_t* idx = prob.quad2Idx.data();
      const value_type* q0 = prob.quad2Q0.data();
      const value_type* q1 = prob.quad2Q1.data();
      const value_type* q2 = prob.quad2Q2.data();
      value_type* sOut = st.sQuad2.data();
      value_type* vOut = st.q2Val.data();
      for (Eigen::Index r = 0; r < nQuad2; ++r) {
        const int32_t i = idx[r];
        const value_type x0 = x[i], x1 = x[i + 1];
        const value_type val = q0[r] * x0 * x0 + 2.0 * q1[r] * x0 * x1 + q2[r] * x1 * x1;
        const value_type s = 1.0 - val;
        if (!(s > 0.0)) return false;
        vOut[r] = val;
        sOut[r] = s;
        pushLog(s);
      }
    }

    // 3-sample paired nonlinear.
    if (nNlP > 0) {
      const int32_t* idx = prob.nlPIdx.data();
      const value_type* cm = prob.nlPCm.data();
      const value_type* c0 = prob.nlPC0.data();
      const value_type* cp = prob.nlPCp.data();
      const value_type* e = prob.nlPE.data();
      const value_type* rHi = prob.nlPRhsHi.data();
      const value_type* rLo = prob.nlPRhsLo.data();
      const value_type* iHi = prob.nlPInvHi.data();
      const value_type* iLo = prob.nlPInvLo.data();
      value_type* sHi = st.sNlPHi.data();
      value_type* sLo = st.sNlPLo.data();
      value_type* psiOut = st.psiNlP.data();
      for (Eigen::Index r = 0; r < nNlP; ++r) {
        const int32_t i = idx[r];
        const value_type xm = (i > 0) ? x[i - 1] : prob.fixedLeft;
        const value_type xp = (i + 1 < n) ? x[i + 1] : prob.fixedRight;
        const value_type psi = cm[r] * xm + c0[r] * x[i] + cp[r] * xp + e[r];
        const value_type F = sq[i] * psi;
        const value_type sh = (rHi[r] - F) * iHi[r];
        const value_type sl = (rLo[r] + F) * iLo[r];
        if (!(sh > 0.0) || !(sl > 0.0)) return false;
        psiOut[r] = psi;
        sHi[r] = sh;
        sLo[r] = sl;
        pushLog(sh * sl);
      }
    }

    // 3-sample one-sided nonlinear.
    if (nNl1 > 0) {
      const int32_t* idx = prob.nl1Idx.data();
      const value_type* cm = prob.nl1Cm.data();
      const value_type* c0 = prob.nl1C0.data();
      const value_type* cp = prob.nl1Cp.data();
      const value_type* e = prob.nl1E.data();
      const value_type* rhs = prob.nl1Rhs.data();
      const value_type* inv = prob.nl1Inv.data();
      const value_type* sgn = prob.nl1Sign.data();
      value_type* sOut = st.sNl1.data();
      value_type* psiOut = st.psiNl1.data();
      for (Eigen::Index r = 0; r < nNl1; ++r) {
        const int32_t i = idx[r];
        const value_type xm = (i > 0) ? x[i - 1] : prob.fixedLeft;
        const value_type xp = (i + 1 < n) ? x[i + 1] : prob.fixedRight;
        const value_type psi = cm[r] * xm + c0[r] * x[i] + cp[r] * xp + e[r];
        const value_type F = sq[i] * psi;
        const value_type s = (rhs[r] - sgn[r] * F) * inv[r];
        if (!(s > 0.0)) return false;
        psiOut[r] = psi;
        sOut[r] = s;
        pushLog(s);
      }
    }

    // 3-sample quadratic norm^2.
    if (nQuad3 > 0) {
      const int32_t* idx = prob.quad3Idx.data();
      const value_type* qmm = prob.quad3Qmm.data();
      const value_type* q00 = prob.quad3Q00.data();
      const value_type* qpp = prob.quad3Qpp.data();
      const value_type* qm0 = prob.quad3Qm0.data();
      const value_type* qmp = prob.quad3Qmp.data();
      const value_type* q0p = prob.quad3Q0p.data();
      value_type* sOut = st.sQuad3.data();
      value_type* qOut = st.q3Val.data();
      value_type* gmOut = st.q3Gm.data();
      value_type* g0Out = st.q3G0.data();
      value_type* gpOut = st.q3Gp.data();
      for (Eigen::Index r = 0; r < nQuad3; ++r) {
        const int32_t i = idx[r];
        const value_type xm = (i > 0) ? x[i - 1] : prob.fixedLeft;
        const value_type x0 = x[i];
        const value_type xp = (i + 1 < n) ? x[i + 1] : prob.fixedRight;
        const value_type dQm = 2.0 * (qmm[r] * xm + qm0[r] * x0 + qmp[r] * xp);
        const value_type dQ0 = 2.0 * (qm0[r] * xm + q00[r] * x0 + q0p[r] * xp);
        const value_type dQp = 2.0 * (qmp[r] * xm + q0p[r] * x0 + qpp[r] * xp);
        const value_type Q = 0.5 * (dQm * xm + dQ0 * x0 + dQp * xp);
        const value_type s = 1.0 - x0 * Q;
        if (!(s > 0.0)) return false;
        qOut[r] = Q;
        gmOut[r] = dQm;
        g0Out[r] = dQ0;
        gpOut[r] = dQp;
        sOut[r] = s;
        pushLog(s);
      }
    }

    // Optional endpoint QuinticSpline constraints.
    if (nEp > 0) {
      Eigen::Index rowOff = 0;
      for (std::size_t si = 0; si < prob.epSamples.size(); ++si) {
        const EpSample& es = prob.epSamples[si];
        value_type xe = es.xCoeff0 * x[es.col0] + es.xCoeff1 * x[es.col1];
        value_type ae = es.aCoeff0 * x[es.col0] + es.aCoeff1 * x[es.col1];
        if (es.hasCol2) {
          xe += es.xCoeff2 * x[es.col2];
          ae += es.aCoeff2 * x[es.col2];
        }
        const EndpointKinematics ek =
            PentadiagonalIPM::evalEndpointQuintic(es.D, es.theta, xe, ae, es.zeroA0);
        if (!ek.valid) return false;
        st.epKin[si] = ek;
        for (std::size_t ri = es.rowBegin; ri < es.rowEnd; ++ri) {
          const EpRow& ep = prob.epRows[ri];
          const value_type s = ep.rhs - PentadiagonalIPM::evalEndpointRowValue(ep, ek);
          if (!(s > 0.0)) return false;
          st.sEp[rowOff++] = s;
          pushLog(s);
        }
      }
    }

    if (logProd != 1.0) sumLog += std::log(logProd);
    if (!std::isfinite(sumLog)) return false;
    st.sumLogS = sumLog;
    return true;
  }

  void initDuals(value_type mu) {
    const EvalState& st = cur();
    for (Eigen::Index r = 0; r < nBoxHi; ++r) zBoxHi[r] = mu / st.sBoxHi[r];
    for (Eigen::Index r = 0; r < nBoxLo; ++r) zBoxLo[r] = mu / st.sBoxLo[r];
    for (Eigen::Index r = 0; r < nLinP; ++r) {
      zLinPHi[r] = mu / st.sLinPHi[r];
      zLinPLo[r] = mu / st.sLinPLo[r];
    }
    for (Eigen::Index r = 0; r < nLin1; ++r) zLin1[r] = mu / st.sLin1[r];
    for (Eigen::Index r = 0; r < nLin3; ++r) zLin3[r] = mu / st.sLin3[r];
    for (Eigen::Index r = 0; r < nQuad2; ++r) zQuad2[r] = mu / st.sQuad2[r];
    for (Eigen::Index r = 0; r < nNlP; ++r) {
      zNlPHi[r] = mu / st.sNlPHi[r];
      zNlPLo[r] = mu / st.sNlPLo[r];
    }
    for (Eigen::Index r = 0; r < nNl1; ++r) zNl1[r] = mu / st.sNl1[r];
    for (Eigen::Index r = 0; r < nQuad3; ++r) zQuad3[r] = mu / st.sQuad3[r];
    for (Eigen::Index r = 0; r < nEp; ++r) zEp[r] = mu / st.sEp[r];
  }

  // Assemble exact reduced Newton matrix H (or pure SPD Gauss-Newton barrier Hessian if
  // `useExactHessian` is false), gradT = grad T(x), and gBarrier = sum_k (1/s_k) grad c_k(x).
  void assemble(const Vector& xv, bool useExactHessian) {
    const EvalState& st = cur();
    const value_type* x = xv.data();
    const value_type* w = prob.w.data();
    const value_type* sq = st.sq.data();
    const value_type* invSq = st.invSq.data();
    const value_type* inv2Sq = st.inv2Sq.data();
    const value_type* inv4Sq3 = st.inv4Sq3.data();
    value_type* hData = H.data();
    value_type* gT = gradT.data();
    value_type* gB = gBarrier.data();

    std::fill(H.begin(), H.end(), 0.0);
    gBarrier.setZero();

    // Diagonal objective gradient and Hessian.
    for (Eigen::Index i = 0; i < n; ++i) {
      const value_type invX = 1.0 / x[i];
      const value_type t = w[i] * invSq[i] * invX;
      gT[i] = -0.5 * t;
      hData[static_cast<std::size_t>(i) * 3] = 0.75 * t * invX;
    }

    // Box bounds.
    for (Eigen::Index r = 0; r < nBoxHi; ++r) {
      const std::size_t ur = static_cast<std::size_t>(r);
      const int32_t i = boxHiIdx[ur];
      const value_type inv = boxHiInv[ur];
      const value_type s = st.sBoxHi[r];
      gB[i] += inv / s;
      hData[static_cast<std::size_t>(i) * 3] += (zBoxHi[r] / s) * inv * inv;
    }
    for (Eigen::Index r = 0; r < nBoxLo; ++r) {
      const std::size_t ur = static_cast<std::size_t>(r);
      const int32_t i = boxLoIdx[ur];
      const value_type inv = boxLoInv[ur];
      const value_type s = st.sBoxLo[r];
      gB[i] -= inv / s;
      hData[static_cast<std::size_t>(i) * 3] += (zBoxLo[r] / s) * inv * inv;
    }

    // 2-sample paired linear.
    if (nLinP > 0) {
      const int32_t* idx = prob.linPIdx.data();
      const value_type* am = prob.linPAm.data();
      const value_type* ap = prob.linPAp.data();
      const value_type* iHi = prob.linPInvHi.data();
      const value_type* iLo = prob.linPInvLo.data();
      const value_type* sHi = st.sLinPHi.data();
      const value_type* sLo = st.sLinPLo.data();
      const value_type* zHi = zLinPHi.data();
      const value_type* zLo = zLinPLo.data();
      for (Eigen::Index r = 0; r < nLinP; ++r) {
        const int32_t i = idx[r];
        const value_type a0 = am[r], a1 = ap[r];
        const value_type ih = iHi[r], il = iLo[r];
        const value_type sh = sHi[r], sl = sLo[r];
        const value_type wG = ih / sh - il / sl;
        gB[i] += wG * a0;
        gB[i + 1] += wG * a1;
        const value_type wH = (zHi[r] * ih * ih) / sh + (zLo[r] * il * il) / sl;
        addRank1_2(hData, i, i + 1, wH, a0, a1);
      }
    }

    // 2-sample one-sided linear.
    if (nLin1 > 0) {
      const int32_t* idx = prob.lin1Idx.data();
      const value_type* am = prob.lin1Am.data();
      const value_type* ap = prob.lin1Ap.data();
      const value_type* inv = prob.lin1Inv.data();
      const value_type* sV = st.sLin1.data();
      const value_type* zV = zLin1.data();
      for (Eigen::Index r = 0; r < nLin1; ++r) {
        const int32_t i = idx[r];
        const value_type a0 = am[r], a1 = ap[r];
        const value_type iv = inv[r], s = sV[r];
        const value_type wG = iv / s;
        gB[i] += wG * a0;
        gB[i + 1] += wG * a1;
        addRank1_2(hData, i, i + 1, (zV[r] * iv * iv) / s, a0, a1);
      }
    }

    // 3-sample one-sided linear.
    if (nLin3 > 0) {
      const int32_t* idx = prob.lin3Idx.data();
      const value_type* am = prob.lin3Am.data();
      const value_type* a0 = prob.lin3A0.data();
      const value_type* ap = prob.lin3Ap.data();
      const value_type* inv = prob.lin3Inv.data();
      const value_type* sV = st.sLin3.data();
      const value_type* zV = zLin3.data();
      for (Eigen::Index r = 0; r < nLin3; ++r) {
        const int32_t i = idx[r];
        const value_type gm = am[r], g0 = a0[r], gp = ap[r];
        const value_type iv = inv[r], s = sV[r];
        const value_type wG = iv / s;
        if (i > 0) gB[i - 1] += wG * gm;
        gB[i] += wG * g0;
        if (i + 1 < n) gB[i + 1] += wG * gp;
        addRank1_3(hData, i, n, (zV[r] * iv * iv) / s, gm, g0, gp);
      }
    }

    // 2-sample quadratic norm^2 (convex quadratic: exact Hessian is always PSD!).
    if (nQuad2 > 0) {
      const int32_t* idx = prob.quad2Idx.data();
      const value_type* q0 = prob.quad2Q0.data();
      const value_type* q1 = prob.quad2Q1.data();
      const value_type* q2 = prob.quad2Q2.data();
      const value_type* sV = st.sQuad2.data();
      const value_type* zV = zQuad2.data();
      for (Eigen::Index r = 0; r < nQuad2; ++r) {
        const int32_t i = idx[r];
        const value_type x0 = x[i], x1 = x[i + 1];
        const value_type g0 = 2.0 * (q0[r] * x0 + q1[r] * x1);
        const value_type g1 = 2.0 * (q1[r] * x0 + q2[r] * x1);
        const value_type s = sV[r], z = zV[r];
        const value_type invS = 1.0 / s;
        gB[i] += invS * g0;
        gB[i + 1] += invS * g1;
        addRank1_2(hData, i, i + 1, z * invS, g0, g1);
        addSym2(hData, i, i + 1, 2.0 * z * q0[r], 2.0 * z * q1[r], 2.0 * z * q2[r]);
      }
    }

    // 3-sample paired nonlinear (exact jerk Hessian + rank-1 barrier).
    if (nNlP > 0) {
      const int32_t* idx = prob.nlPIdx.data();
      const value_type* cm = prob.nlPCm.data();
      const value_type* c0 = prob.nlPC0.data();
      const value_type* cp = prob.nlPCp.data();
      const value_type* iHi = prob.nlPInvHi.data();
      const value_type* iLo = prob.nlPInvLo.data();
      const value_type* sHi = st.sNlPHi.data();
      const value_type* sLo = st.sNlPLo.data();
      const value_type* psiV = st.psiNlP.data();
      const value_type* zHi = zNlPHi.data();
      const value_type* zLo = zNlPLo.data();
      for (Eigen::Index r = 0; r < nNlP; ++r) {
        const int32_t i = idx[r];
        const value_type sqi = sq[i];
        const value_type psi = psiV[r];
        const value_type gm = sqi * cm[r];
        const value_type g0 = psi * inv2Sq[i] + sqi * c0[r];
        const value_type gp = sqi * cp[r];
        const value_type ih = iHi[r], il = iLo[r];
        const value_type sh = sHi[r], sl = sLo[r];
        const value_type wG = ih / sh - il / sl;
        if (i > 0) gB[i - 1] += wG * gm;
        gB[i] += wG * g0;
        if (i + 1 < n) gB[i + 1] += wG * gp;
        const value_type wGN = (zHi[r] * ih * ih) / sh + (zLo[r] * il * il) / sl;
        addRank1_3(hData, i, n, wGN, gm, g0, gp);
        if (useExactHessian) {
          const value_type wH2 = zHi[r] * ih - zLo[r] * il;
          hData[static_cast<std::size_t>(i) * 3] += wH2 * (c0[r] * invSq[i] - psi * inv4Sq3[i]);
          if (i > 0) hData[static_cast<std::size_t>(i) * 3 + 1] += wH2 * (cm[r] * inv2Sq[i]);
          if (i + 1 < n)
            hData[static_cast<std::size_t>(i + 1) * 3 + 1] += wH2 * (cp[r] * inv2Sq[i]);
        }
      }
    }

    // 3-sample one-sided nonlinear.
    if (nNl1 > 0) {
      const int32_t* idx = prob.nl1Idx.data();
      const value_type* cm = prob.nl1Cm.data();
      const value_type* c0 = prob.nl1C0.data();
      const value_type* cp = prob.nl1Cp.data();
      const value_type* inv = prob.nl1Inv.data();
      const value_type* sgn = prob.nl1Sign.data();
      const value_type* sV = st.sNl1.data();
      const value_type* psiV = st.psiNl1.data();
      const value_type* zV = zNl1.data();
      for (Eigen::Index r = 0; r < nNl1; ++r) {
        const int32_t i = idx[r];
        const value_type sqi = sq[i];
        const value_type psi = psiV[r];
        const value_type gm = sqi * cm[r];
        const value_type g0 = psi * inv2Sq[i] + sqi * c0[r];
        const value_type gp = sqi * cp[r];
        const value_type iv = inv[r], sg = sgn[r], s = sV[r];
        const value_type wG = (sg * iv) / s;
        if (i > 0) gB[i - 1] += wG * gm;
        gB[i] += wG * g0;
        if (i + 1 < n) gB[i + 1] += wG * gp;
        addRank1_3(hData, i, n, (zV[r] * iv * iv) / s, gm, g0, gp);
        if (useExactHessian) {
          const value_type wH2 = zV[r] * sg * iv;
          hData[static_cast<std::size_t>(i) * 3] += wH2 * (c0[r] * invSq[i] - psi * inv4Sq3[i]);
          if (i > 0) hData[static_cast<std::size_t>(i) * 3 + 1] += wH2 * (cm[r] * inv2Sq[i]);
          if (i + 1 < n)
            hData[static_cast<std::size_t>(i + 1) * 3 + 1] += wH2 * (cp[r] * inv2Sq[i]);
        }
      }
    }

    // 3-sample quadratic norm^2: c = x_i * Q(x_{i-1}, x_i, x_{i+1}) - 1.
    if (nQuad3 > 0) {
      const int32_t* idx = prob.quad3Idx.data();
      const value_type* qmm = prob.quad3Qmm.data();
      const value_type* q00 = prob.quad3Q00.data();
      const value_type* qpp = prob.quad3Qpp.data();
      const value_type* qm0 = prob.quad3Qm0.data();
      const value_type* qmp = prob.quad3Qmp.data();
      const value_type* q0p = prob.quad3Q0p.data();
      const value_type* sV = st.sQuad3.data();
      const value_type* qV = st.q3Val.data();
      const value_type* dQmV = st.q3Gm.data();
      const value_type* dQ0V = st.q3G0.data();
      const value_type* dQpV = st.q3Gp.data();
      const value_type* zV = zQuad3.data();
      for (Eigen::Index r = 0; r < nQuad3; ++r) {
        const int32_t i = idx[r];
        const value_type x0 = x[i];
        const value_type dQm = dQmV[r], dQ0 = dQ0V[r], dQp = dQpV[r];
        const value_type gm = x0 * dQm;
        const value_type g0 = x0 * dQ0 + qV[r];
        const value_type gp = x0 * dQp;
        const value_type s = sV[r], z = zV[r];
        const value_type invS = 1.0 / s;
        if (i > 0) gB[i - 1] += invS * gm;
        gB[i] += invS * g0;
        if (i + 1 < n) gB[i + 1] += invS * gp;
        addRank1_3(hData, i, n, z * invS, gm, g0, gp);
        if (useExactHessian) {
          const value_type twoZX0 = 2.0 * z * x0;
          hData[static_cast<std::size_t>(i) * 3] += twoZX0 * q00[r] + 2.0 * z * dQ0;
          if (i > 0) {
            hData[static_cast<std::size_t>(i - 1) * 3] += twoZX0 * qmm[r];
            hData[static_cast<std::size_t>(i) * 3 + 1] += twoZX0 * qm0[r] + z * dQm;
            if (i + 1 < n) hData[static_cast<std::size_t>(i + 1) * 3 + 2] += twoZX0 * qmp[r];
          }
          if (i + 1 < n) {
            hData[static_cast<std::size_t>(i + 1) * 3] += twoZX0 * qpp[r];
            hData[static_cast<std::size_t>(i + 1) * 3 + 1] += twoZX0 * q0p[r] + z * dQp;
          }
        }
      }
    }

    // Optional endpoint QuinticSpline constraints (Gauss-Newton 2x2 or 3x3 block).
    if (nEp > 0) {
      Eigen::Index rowOff = 0;
      for (std::size_t si = 0; si < prob.epSamples.size(); ++si) {
        const EpSample& es = prob.epSamples[si];
        const EndpointKinematics& ek = st.epKin[si];
        for (std::size_t ri = es.rowBegin; ri < es.rowEnd; ++ri) {
          const EpRow& ep = prob.epRows[ri];
          value_type dcdx = 0.0, dcda = 0.0;
          PentadiagonalIPM::evalEndpointRowGrad(ep, ek, dcdx, dcda);
          const value_type g0 = dcdx * es.xCoeff0 + dcda * es.aCoeff0;
          const value_type g1 = dcdx * es.xCoeff1 + dcda * es.aCoeff1;
          const value_type s = st.sEp[rowOff], z = zEp[rowOff];
          const value_type invS = 1.0 / s;
          gB[es.col0] += invS * g0;
          if (es.col1 != es.col0) gB[es.col1] += invS * g1;
          if (es.hasCol2) {
            const value_type g2 = dcdx * es.xCoeff2 + dcda * es.aCoeff2;
            gB[es.col2] += invS * g2;
            const value_type gm = (es.col0 < es.col1) ? g0 : g2;
            const value_type gp = (es.col0 < es.col1) ? g2 : g0;
            addRank1_3(hData, es.col1, n, z * invS, gm, g1, gp);
          } else {
            addRank1_2(hData, es.col0, es.col1, z * invS, g0, g1);
          }
          ++rowOff;
        }
      }
    }
  }

  // Compute multiplier steps dz from Eq. (26) and fraction-to-the-boundary limits aMax, aZ.
  void computeDualStepAndBounds(const Vector& xv, value_type mu, value_type& aMax, value_type& aZ) {
    const EvalState& st = cur();
    const value_type* x = xv.data();
    const value_type* d = dx.data();
    const value_type* sq = st.sq.data();
    const value_type* inv2Sq = st.inv2Sq.data();

    aMax = 1.0;
    aZ = 1.0;

    // Keep x > 0.
    for (Eigen::Index i = 0; i < n; ++i) {
      if (d[i] < 0.0) aMax = std::min(aMax, -kXi * x[i] / d[i]);
    }

    auto stepConstraint = [&](value_type gdot, value_type s, value_type z, value_type& dzOut) {
      if (gdot > 0.0) aMax = std::min(aMax, (kXi * s) / gdot);
      const value_type dz = (mu - s * z + z * gdot) / s;
      dzOut = dz;
      if (dz < 0.0) aZ = std::min(aZ, (-kXi * z) / dz);
    };

    for (Eigen::Index r = 0; r < nBoxHi; ++r) {
      const std::size_t ur = static_cast<std::size_t>(r);
      stepConstraint(d[boxHiIdx[ur]] * boxHiInv[ur], st.sBoxHi[r], zBoxHi[r], dzBoxHi[r]);
    }
    for (Eigen::Index r = 0; r < nBoxLo; ++r) {
      const std::size_t ur = static_cast<std::size_t>(r);
      stepConstraint(-d[boxLoIdx[ur]] * boxLoInv[ur], st.sBoxLo[r], zBoxLo[r], dzBoxLo[r]);
    }

    if (nLinP > 0) {
      const int32_t* idx = prob.linPIdx.data();
      const value_type* am = prob.linPAm.data();
      const value_type* ap = prob.linPAp.data();
      const value_type* iHi = prob.linPInvHi.data();
      const value_type* iLo = prob.linPInvLo.data();
      for (Eigen::Index r = 0; r < nLinP; ++r) {
        const int32_t i = idx[r];
        const value_type vdot = am[r] * d[i] + ap[r] * d[i + 1];
        stepConstraint(vdot * iHi[r], st.sLinPHi[r], zLinPHi[r], dzLinPHi[r]);
        stepConstraint(-vdot * iLo[r], st.sLinPLo[r], zLinPLo[r], dzLinPLo[r]);
      }
    }
    if (nLin1 > 0) {
      const int32_t* idx = prob.lin1Idx.data();
      const value_type* am = prob.lin1Am.data();
      const value_type* ap = prob.lin1Ap.data();
      const value_type* inv = prob.lin1Inv.data();
      for (Eigen::Index r = 0; r < nLin1; ++r) {
        const int32_t i = idx[r];
        const value_type vdot = (am[r] * d[i] + ap[r] * d[i + 1]) * inv[r];
        stepConstraint(vdot, st.sLin1[r], zLin1[r], dzLin1[r]);
      }
    }
    if (nLin3 > 0) {
      const int32_t* idx = prob.lin3Idx.data();
      const value_type* am = prob.lin3Am.data();
      const value_type* a0 = prob.lin3A0.data();
      const value_type* ap = prob.lin3Ap.data();
      const value_type* inv = prob.lin3Inv.data();
      for (Eigen::Index r = 0; r < nLin3; ++r) {
        const int32_t i = idx[r];
        const value_type dm = (i > 0) ? d[i - 1] : 0.0;
        const value_type dp = (i + 1 < n) ? d[i + 1] : 0.0;
        const value_type vdot = (am[r] * dm + a0[r] * d[i] + ap[r] * dp) * inv[r];
        stepConstraint(vdot, st.sLin3[r], zLin3[r], dzLin3[r]);
      }
    }
    if (nQuad2 > 0) {
      const int32_t* idx = prob.quad2Idx.data();
      const value_type* q0 = prob.quad2Q0.data();
      const value_type* q1 = prob.quad2Q1.data();
      const value_type* q2 = prob.quad2Q2.data();
      for (Eigen::Index r = 0; r < nQuad2; ++r) {
        const int32_t i = idx[r];
        const value_type x0 = x[i], x1 = x[i + 1];
        const value_type g0 = 2.0 * (q0[r] * x0 + q1[r] * x1);
        const value_type g1 = 2.0 * (q1[r] * x0 + q2[r] * x1);
        stepConstraint(g0 * d[i] + g1 * d[i + 1], st.sQuad2[r], zQuad2[r], dzQuad2[r]);
      }
    }
    if (nNlP > 0) {
      const int32_t* idx = prob.nlPIdx.data();
      const value_type* cm = prob.nlPCm.data();
      const value_type* c0 = prob.nlPC0.data();
      const value_type* cp = prob.nlPCp.data();
      const value_type* iHi = prob.nlPInvHi.data();
      const value_type* iLo = prob.nlPInvLo.data();
      const value_type* psiV = st.psiNlP.data();
      for (Eigen::Index r = 0; r < nNlP; ++r) {
        const int32_t i = idx[r];
        const value_type sqi = sq[i];
        const value_type dm = (i > 0) ? d[i - 1] : 0.0;
        const value_type dp = (i + 1 < n) ? d[i + 1] : 0.0;
        const value_type gdot =
            sqi * (cm[r] * dm + c0[r] * d[i] + cp[r] * dp) + (psiV[r] * inv2Sq[i]) * d[i];
        stepConstraint(gdot * iHi[r], st.sNlPHi[r], zNlPHi[r], dzNlPHi[r]);
        stepConstraint(-gdot * iLo[r], st.sNlPLo[r], zNlPLo[r], dzNlPLo[r]);
      }
    }
    if (nNl1 > 0) {
      const int32_t* idx = prob.nl1Idx.data();
      const value_type* cm = prob.nl1Cm.data();
      const value_type* c0 = prob.nl1C0.data();
      const value_type* cp = prob.nl1Cp.data();
      const value_type* inv = prob.nl1Inv.data();
      const value_type* sgn = prob.nl1Sign.data();
      const value_type* psiV = st.psiNl1.data();
      for (Eigen::Index r = 0; r < nNl1; ++r) {
        const int32_t i = idx[r];
        const value_type sqi = sq[i];
        const value_type dm = (i > 0) ? d[i - 1] : 0.0;
        const value_type dp = (i + 1 < n) ? d[i + 1] : 0.0;
        const value_type gdot =
            sqi * (cm[r] * dm + c0[r] * d[i] + cp[r] * dp) + (psiV[r] * inv2Sq[i]) * d[i];
        stepConstraint(sgn[r] * inv[r] * gdot, st.sNl1[r], zNl1[r], dzNl1[r]);
      }
    }
    if (nQuad3 > 0) {
      const int32_t* idx = prob.quad3Idx.data();
      const value_type* qV = st.q3Val.data();
      const value_type* dQmV = st.q3Gm.data();
      const value_type* dQ0V = st.q3G0.data();
      const value_type* dQpV = st.q3Gp.data();
      for (Eigen::Index r = 0; r < nQuad3; ++r) {
        const int32_t i = idx[r];
        const value_type x0 = x[i];
        const value_type dm = (i > 0) ? d[i - 1] : 0.0;
        const value_type dp = (i + 1 < n) ? d[i + 1] : 0.0;
        const value_type gdot = x0 * (dQmV[r] * dm + dQ0V[r] * d[i] + dQpV[r] * dp) + qV[r] * d[i];
        stepConstraint(gdot, st.sQuad3[r], zQuad3[r], dzQuad3[r]);
      }
    }
    if (nEp > 0) {
      Eigen::Index rowOff = 0;
      for (std::size_t si = 0; si < prob.epSamples.size(); ++si) {
        const EpSample& es = prob.epSamples[si];
        const EndpointKinematics& ek = st.epKin[si];
        const value_type d0 = d[es.col0], d1 = d[es.col1];
        const value_type d2 = es.hasCol2 ? d[es.col2] : 0.0;
        for (std::size_t ri = es.rowBegin; ri < es.rowEnd; ++ri) {
          const EpRow& ep = prob.epRows[ri];
          value_type dcdx = 0.0, dcda = 0.0;
          PentadiagonalIPM::evalEndpointRowGrad(ep, ek, dcdx, dcda);
          const value_type g0 = dcdx * es.xCoeff0 + dcda * es.aCoeff0;
          const value_type g1 = dcdx * es.xCoeff1 + dcda * es.aCoeff1;
          value_type gdot = (es.col1 != es.col0) ? (g0 * d0 + g1 * d1) : (g0 * d0);
          if (es.hasCol2) gdot += (dcdx * es.xCoeff2 + dcda * es.aCoeff2) * d2;
          stepConstraint(gdot, st.sEp[rowOff], zEp[rowOff], dzEp[rowOff]);
          ++rowOff;
        }
      }
    }
  }

  void updateDuals(value_type aZ, value_type mu) {
    const EvalState& st = cur();
    auto upd = [&](Vector& z, const Vector& dz, const Vector& s) {
      const Eigen::Index m = z.size();
      for (Eigen::Index r = 0; r < m; ++r) {
        const value_type muOverS = mu / s[r];
        const value_type lo = kDualSafeguardLo * muOverS;
        const value_type hi = kDualSafeguardHi * muOverS;
        z[r] = std::clamp(z[r] + aZ * dz[r], lo, hi);
      }
    };
    upd(zBoxHi, dzBoxHi, st.sBoxHi);
    upd(zBoxLo, dzBoxLo, st.sBoxLo);
    upd(zLinPHi, dzLinPHi, st.sLinPHi);
    upd(zLinPLo, dzLinPLo, st.sLinPLo);
    upd(zLin1, dzLin1, st.sLin1);
    upd(zLin3, dzLin3, st.sLin3);
    upd(zQuad2, dzQuad2, st.sQuad2);
    upd(zNlPHi, dzNlPHi, st.sNlPHi);
    upd(zNlPLo, dzNlPLo, st.sNlPLo);
    upd(zNl1, dzNl1, st.sNl1);
    upd(zQuad3, dzQuad3, st.sQuad3);
    upd(zEp, dzEp, st.sEp);
  }

  // Evaluate Section VI O(Nm) closed-form global optimality certificate (Theorems 2 & 3).
  template <class StateT>
  static Certificate computeCertificateWith(const Problem& prob, const Vector& xv, const StateT& st,
                                            const Vector& zLinPHi, const Vector& zLinPLo,
                                            const Vector& zLin1, const Vector& zLin3,
                                            const Vector& zQuad2, const Vector& zNlPHi,
                                            const Vector& zNlPLo, const Vector& zNl1,
                                            const Vector& zQuad3) {
    Certificate cert;
    cert.primal_time = st.T;
    const Eigen::Index n = prob.n;
    const Eigen::Index nLinP = prob.nLinP;
    const Eigen::Index nLin1 = prob.nLin1;
    const Eigen::Index nLin3 = prob.nLin3;
    const Eigen::Index nQuad2 = prob.nQuad2;
    const Eigen::Index nNlP = prob.nNlP;
    const Eigen::Index nNl1 = prob.nNl1;
    const Eigen::Index nQuad3 = prob.nQuad3;
    const Eigen::Index nEp = prob.nEp;
    if (nEp > 0 || n <= 0 || prob.fixedLeft != 0.0 || prob.fixedRight != 0.0 || xv.size() != n ||
        prob.w.size() != n || !std::isfinite(st.T)) {
      cert.valid = false;
      return cert;
    }
    for (Eigen::Index i = 0; i < n; ++i) {
      if (!(prob.w[i] > 0.0) || !std::isfinite(prob.w[i]) || !(xv[i] > 0.0) ||
          !std::isfinite(xv[i])) {
        cert.valid = false;
        return cert;
      }
      const value_type ui = (i < prob.xUpper.size()) ? prob.xUpper[i] : infty;
      const value_type li = (i < prob.xLower.size()) ? prob.xLower[i] : 0.0;
      if (std::isnan(ui) || !(ui > 0.0) || !std::isfinite(li) || li < 0.0 || li > ui) {
        cert.valid = false;
        return cert;
      }
    }
    // Validate scaling factors, finite RHS, PSD quadratics, and non-negative 3rd-order RHS:
    // relaxing t_i >= 1 / sqrt(x_i) in the convex epigraph relaxation (R) yields a valid
    // lower bound only when every dual multiplier is non-negative and every 3rd-order RHS
    // multiplying t_i is non-negative and finite.
    for (Eigen::Index r = 0; r < nLinP; ++r) {
      const std::size_t ur = static_cast<std::size_t>(r);
      if (prob.linPIdx[ur] < 0 || prob.linPIdx[ur] + 1 >= n || !std::isfinite(prob.linPAm[ur]) ||
          !std::isfinite(prob.linPAp[ur]) || !std::isfinite(prob.linPRhsHi[ur]) ||
          !std::isfinite(prob.linPRhsLo[ur]) || !(prob.linPInvHi[ur] >= 0.0) ||
          !std::isfinite(prob.linPInvHi[ur]) || !(prob.linPInvLo[ur] >= 0.0) ||
          !std::isfinite(prob.linPInvLo[ur])) {
        cert.valid = false;
        return cert;
      }
    }
    for (Eigen::Index r = 0; r < nLin1; ++r) {
      const std::size_t ur = static_cast<std::size_t>(r);
      if (prob.lin1Idx[ur] < 0 || prob.lin1Idx[ur] + 1 >= n || !std::isfinite(prob.lin1Am[ur]) ||
          !std::isfinite(prob.lin1Ap[ur]) || !std::isfinite(prob.lin1Rhs[ur]) ||
          !(prob.lin1Inv[ur] >= 0.0) || !std::isfinite(prob.lin1Inv[ur])) {
        cert.valid = false;
        return cert;
      }
    }
    for (Eigen::Index r = 0; r < nLin3; ++r) {
      const std::size_t ur = static_cast<std::size_t>(r);
      if (prob.lin3Idx[ur] < 0 || prob.lin3Idx[ur] >= n || !std::isfinite(prob.lin3Am[ur]) ||
          !std::isfinite(prob.lin3A0[ur]) || !std::isfinite(prob.lin3Ap[ur]) ||
          !std::isfinite(prob.lin3Rhs[ur]) || !(prob.lin3Inv[ur] >= 0.0) ||
          !std::isfinite(prob.lin3Inv[ur])) {
        cert.valid = false;
        return cert;
      }
    }
    for (Eigen::Index r = 0; r < nQuad2; ++r) {
      const std::size_t ur = static_cast<std::size_t>(r);
      const value_type q0 = prob.quad2Q0[ur], q1 = prob.quad2Q1[ur], q2 = prob.quad2Q2[ur];
      if (prob.quad2Idx[ur] < 0 || prob.quad2Idx[ur] + 1 >= n || !std::isfinite(q0) ||
          !std::isfinite(q1) || !std::isfinite(q2) || q0 < 0.0 || q2 < 0.0 ||
          q1 * q1 > q0 * q2 * (1.0 + 1e-10) + 1e-30) {
        cert.valid = false;
        return cert;
      }
    }
    for (Eigen::Index r = 0; r < nNlP; ++r) {
      const std::size_t ur = static_cast<std::size_t>(r);
      if (prob.nlPIdx[ur] < 0 || prob.nlPIdx[ur] >= n || !std::isfinite(prob.nlPCm[ur]) ||
          !std::isfinite(prob.nlPC0[ur]) || !std::isfinite(prob.nlPCp[ur]) ||
          !std::isfinite(prob.nlPE[ur]) || !(prob.nlPRhsHi[ur] >= 0.0) ||
          !std::isfinite(prob.nlPRhsHi[ur]) || !(prob.nlPRhsLo[ur] >= 0.0) ||
          !std::isfinite(prob.nlPRhsLo[ur]) || !(prob.nlPInvHi[ur] >= 0.0) ||
          !std::isfinite(prob.nlPInvHi[ur]) || !(prob.nlPInvLo[ur] >= 0.0) ||
          !std::isfinite(prob.nlPInvLo[ur])) {
        cert.valid = false;
        return cert;
      }
    }
    for (Eigen::Index r = 0; r < nNl1; ++r) {
      const std::size_t ur = static_cast<std::size_t>(r);
      if (prob.nl1Idx[ur] < 0 || prob.nl1Idx[ur] >= n || !std::isfinite(prob.nl1Cm[ur]) ||
          !std::isfinite(prob.nl1C0[ur]) || !std::isfinite(prob.nl1Cp[ur]) ||
          !std::isfinite(prob.nl1E[ur]) || !std::isfinite(prob.nl1Sign[ur]) ||
          !(prob.nl1Rhs[ur] >= 0.0) || !std::isfinite(prob.nl1Rhs[ur]) ||
          !(prob.nl1Inv[ur] >= 0.0) || !std::isfinite(prob.nl1Inv[ur])) {
        cert.valid = false;
        return cert;
      }
    }
    for (Eigen::Index r = 0; r < nQuad3; ++r) {
      const std::size_t ur = static_cast<std::size_t>(r);
      const value_type qmm = prob.quad3Qmm[ur], q00 = prob.quad3Q00[ur], qpp = prob.quad3Qpp[ur];
      const value_type qm0 = prob.quad3Qm0[ur], qmp = prob.quad3Qmp[ur], q0p = prob.quad3Q0p[ur];
      if (prob.quad3Idx[ur] < 0 || prob.quad3Idx[ur] >= n || !std::isfinite(qmm) ||
          !std::isfinite(q00) || !std::isfinite(qpp) || !std::isfinite(qm0) ||
          !std::isfinite(qmp) || !std::isfinite(q0p) || qmm < 0.0 || q00 < 0.0 || qpp < 0.0 ||
          qm0 * qm0 > qmm * q00 * (1.0 + 1e-10) + 1e-30 ||
          qmp * qmp > qmm * qpp * (1.0 + 1e-10) + 1e-30 ||
          q0p * q0p > q00 * qpp * (1.0 + 1e-10) + 1e-30) {
        cert.valid = false;
        return cert;
      }
      const value_type det = qmm * (q00 * qpp - q0p * q0p) - qm0 * (qm0 * qpp - q0p * qmp) +
                             qmp * (qm0 * q0p - q00 * qmp);
      const value_type tr = qmm + q00 + qpp;
      if (det < -1e-9 * std::max<value_type>(tr * tr * tr, 1e-30)) {
        cert.valid = false;
        return cert;
      }
    }

    const value_type* x = xv.data();
    const value_type* w = prob.w.data();
    const value_type* sq = st.sq.data();

    // Unscaled mapped dual multipliers (Eq. 37): y for 3-sample jerk rows, lam for linear rows,
    // plus Cauchy-Schwarz multipliers for 2- and 3-sample norm^2 rows.
    Vector lLinPHi(nLinP), lLinPLo(nLinP), lLin1(nLin1), lLin3(nLin3);
    Vector yNlPHi(nNlP), yNlPLo(nNlP), yNl1(nNl1);
    Vector q2Mul(nQuad2), q3Mul(nQuad3);
    for (Eigen::Index r = 0; r < nLinP; ++r) {
      lLinPHi[r] = zLinPHi[r] * prob.linPInvHi[static_cast<std::size_t>(r)];
      lLinPLo[r] = zLinPLo[r] * prob.linPInvLo[static_cast<std::size_t>(r)];
    }
    for (Eigen::Index r = 0; r < nLin1; ++r)
      lLin1[r] = zLin1[r] * prob.lin1Inv[static_cast<std::size_t>(r)];
    for (Eigen::Index r = 0; r < nLin3; ++r)
      lLin3[r] = zLin3[r] * prob.lin3Inv[static_cast<std::size_t>(r)];
    for (Eigen::Index r = 0; r < nQuad2; ++r) q2Mul[r] = zQuad2[r];
    for (Eigen::Index r = 0; r < nNlP; ++r) {
      const int32_t i = prob.nlPIdx[static_cast<std::size_t>(r)];
      yNlPHi[r] = zNlPHi[r] * prob.nlPInvHi[static_cast<std::size_t>(r)] * sq[i];
      yNlPLo[r] = zNlPLo[r] * prob.nlPInvLo[static_cast<std::size_t>(r)] * sq[i];
    }
    for (Eigen::Index r = 0; r < nNl1; ++r) {
      const int32_t i = prob.nl1Idx[static_cast<std::size_t>(r)];
      yNl1[r] = zNl1[r] * prob.nl1Inv[static_cast<std::size_t>(r)] * sq[i];
    }
    for (Eigen::Index r = 0; r < nQuad3; ++r) {
      const int32_t i = prob.quad3Idx[static_cast<std::size_t>(r)];
      q3Mul[r] = 2.0 * zQuad3[r] * x[i];
    }

    // Helper: evaluate exact Theorem 2 closed-form dual bound q(y, lam) with validity scaling
    // if any node has nu_i < 0, ensuring a 100% rigorous lower bound <= T*.
    auto evalDualBound = [&](const Vector& lpHi, const Vector& lpLo, const Vector& l1,
                             const Vector& l3, const Vector& q2m, const Vector& ynHi,
                             const Vector& ynLo, const Vector& yn1, const Vector& q3m,
                             value_type& minNuOut, int& failOut, Vector& rawNuOut) -> value_type {
      Vector jerkSum = Vector::Zero(n);
      for (Eigen::Index r = 0; r < nNlP; ++r) {
        const std::size_t ur = static_cast<std::size_t>(r);
        const int32_t i = prob.nlPIdx[ur];
        jerkSum[i] += prob.nlPRhsHi[ur] * ynHi[r] + prob.nlPRhsLo[ur] * ynLo[r];
      }
      for (Eigen::Index r = 0; r < nNl1; ++r) {
        const std::size_t ur = static_cast<std::size_t>(r);
        jerkSum[prob.nl1Idx[ur]] += prob.nl1Rhs[ur] * yn1[r];
      }
      for (Eigen::Index r = 0; r < nQuad3; ++r) {
        const std::size_t ur = static_cast<std::size_t>(r);
        const int32_t i = prob.quad3Idx[ur];
        jerkSum[i] += q3m[r] * std::sqrt(std::max<value_type>(st.q3Val[r], 0.0));
      }

      Vector nodeScale = Vector::Ones(n);
      Vector nu(n);
      rawNuOut.resize(n);
      minNuOut = 1.0;
      failOut = 0;
      for (Eigen::Index i = 0; i < n; ++i) {
        const value_type rawNu = 1.0 - jerkSum[i] / w[i];
        rawNuOut[i] = rawNu;
        minNuOut = std::min(minNuOut, rawNu);
        if (rawNu < -1e-11) ++failOut;
        if (rawNu < 0.0) {
          nodeScale[i] = w[i] / jerkSum[i];
          nu[i] = 0.0;
        } else {
          nu[i] = rawNu;
        }
      }

      Vector eta = Vector::Zero(n);
      value_type constTerm = 0.0;
      for (Eigen::Index r = 0; r < nLinP; ++r) {
        const std::size_t ur = static_cast<std::size_t>(r);
        const int32_t i = prob.linPIdx[ur];
        const value_type diff = lpHi[r] - lpLo[r];
        eta[i] += diff * prob.linPAm[ur];
        eta[i + 1] += diff * prob.linPAp[ur];
        constTerm -= lpHi[r] * prob.linPRhsHi[ur] + lpLo[r] * prob.linPRhsLo[ur];
      }
      for (Eigen::Index r = 0; r < nLin1; ++r) {
        const std::size_t ur = static_cast<std::size_t>(r);
        const int32_t i = prob.lin1Idx[ur];
        eta[i] += l1[r] * prob.lin1Am[ur];
        eta[i + 1] += l1[r] * prob.lin1Ap[ur];
        constTerm -= l1[r] * prob.lin1Rhs[ur];
      }
      for (Eigen::Index r = 0; r < nLin3; ++r) {
        const std::size_t ur = static_cast<std::size_t>(r);
        const int32_t i = prob.lin3Idx[ur];
        if (i > 0) eta[i - 1] += l3[r] * prob.lin3Am[ur];
        eta[i] += l3[r] * prob.lin3A0[ur];
        if (i + 1 < n) eta[i + 1] += l3[r] * prob.lin3Ap[ur];
        constTerm -= l3[r] * prob.lin3Rhs[ur];
      }
      for (Eigen::Index r = 0; r < nQuad2; ++r) {
        const std::size_t ur = static_cast<std::size_t>(r);
        const int32_t i = prob.quad2Idx[ur];
        const value_type x0 = x[i], x1 = x[i + 1];
        const value_type z = q2m[r];
        eta[i] += 2.0 * z * (prob.quad2Q0[ur] * x0 + prob.quad2Q1[ur] * x1);
        eta[i + 1] += 2.0 * z * (prob.quad2Q1[ur] * x0 + prob.quad2Q2[ur] * x1);
        constTerm -= 2.0 * z * std::sqrt(std::max<value_type>(st.q2Val[r], 0.0));
      }
      for (Eigen::Index r = 0; r < nNlP; ++r) {
        const std::size_t ur = static_cast<std::size_t>(r);
        const int32_t i = prob.nlPIdx[ur];
        const value_type diff = nodeScale[i] * (ynHi[r] - ynLo[r]);
        if (i > 0) eta[i - 1] += diff * prob.nlPCm[ur];
        eta[i] += diff * prob.nlPC0[ur];
        if (i + 1 < n) eta[i + 1] += diff * prob.nlPCp[ur];
        constTerm += diff * prob.nlPE[ur];
      }
      for (Eigen::Index r = 0; r < nNl1; ++r) {
        const std::size_t ur = static_cast<std::size_t>(r);
        const int32_t i = prob.nl1Idx[ur];
        const value_type y = nodeScale[i] * yn1[r] * prob.nl1Sign[ur];
        if (i > 0) eta[i - 1] += y * prob.nl1Cm[ur];
        eta[i] += y * prob.nl1C0[ur];
        if (i + 1 < n) eta[i + 1] += y * prob.nl1Cp[ur];
        constTerm += y * prob.nl1E[ur];
      }
      for (Eigen::Index r = 0; r < nQuad3; ++r) {
        const std::size_t ur = static_cast<std::size_t>(r);
        const int32_t i = prob.quad3Idx[ur];
        const value_type halfM = 0.5 * nodeScale[i] * q3m[r];
        if (i > 0) eta[i - 1] += halfM * st.q3Gm[r];
        eta[i] += halfM * st.q3G0[r];
        if (i + 1 < n) eta[i + 1] += halfM * st.q3Gp[r];
      }

      value_type qVal = constTerm;
      for (Eigen::Index i = 0; i < n; ++i) {
        const value_type ui = (i < prob.xUpper.size()) ? prob.xUpper[i] : infty;
        const value_type li =
            (i < prob.xLower.size() && prob.xLower[i] > 0.0) ? prob.xLower[i] : 0.0;
        const value_type nui = nu[i];
        const value_type etai = eta[i];
        value_type phi = 0.0;
        if (nui == 0.0) {
          if (etai >= 0.0) {
            phi = etai * li;
          } else if (std::isfinite(ui)) {
            phi = etai * ui;
          } else {
            return -infty;
          }
        } else {
          if (etai > 0.0) {
            const value_type bStar = std::pow((nui * w[i]) / (2.0 * etai), 2.0 / 3.0);
            if (li > 0.0 && bStar <= li) {
              phi = nui * w[i] / std::sqrt(li) + etai * li;
            } else if (bStar < ui) {
              phi = 3.0 * etai * bStar;
            } else if (std::isfinite(ui)) {
              phi = nui * w[i] / std::sqrt(ui) + etai * ui;
            } else {
              phi = 3.0 * etai * bStar;
            }
          } else {
            if (!std::isfinite(ui)) return -infty;
            phi = nui * w[i] / std::sqrt(ui) + etai * ui;
          }
        }
        qVal += phi;
      }
      return qVal;
    };

    value_type rawMinNu = 1.0;
    int rawFailCount = 0;
    Vector rawNu;
    value_type qBest = evalDualBound(lLinPHi, lLinPLo, lLin1, lLin3, q2Mul, yNlPHi, yNlPLo, yNl1,
                                     q3Mul, rawMinNu, rawFailCount, rawNu);
    cert.min_nu = rawMinNu;
    cert.failing_nodes = rawFailCount;
    cert.exactness_test_passed = (rawFailCount == 0);

    // Section VI-C local-window multiplier repair: when the pointwise sign test (Eq. 38) fails at
    // isolated nodes (nu_i < 0), solve the small strictly convex conic relaxation (R_W) on a local
    // window around each failing cluster to obtain dual-optimal multipliers (y_W, lam_W), then
    // re-evaluate Theorem 2's closed-form lower bound rigorously.
    if (rawFailCount > 0 && rawFailCount <= 128) {
      constexpr Eigen::Index kWinRadius = 12;
      std::vector<std::pair<Eigen::Index, Eigen::Index>> windows;
      for (Eigen::Index i = 0; i < n; ++i) {
        if (rawNu[i] >= -1e-11) continue;
        Eigen::Index L = std::max<Eigen::Index>(0, i - kWinRadius);
        Eigen::Index U = std::min<Eigen::Index>(n - 1, i + kWinRadius);
        while (L > 0 && rawNu[L] < -1e-11) --L;
        while (U + 1 < n && rawNu[U] < -1e-11) ++U;
        if (!windows.empty() && L <= windows.back().second + 2) {
          windows.back().second = std::max(windows.back().second, U);
        } else {
          windows.emplace_back(L, U);
        }
      }

      Vector lpHiRep = lLinPHi, lpLoRep = lLinPLo, l1Rep = lLin1, l3Rep = lLin3;
      Vector ynHiRep = yNlPHi, ynLoRep = yNlPLo, yn1Rep = yNl1;
      Vector q2Rep = q2Mul, q3Rep = q3Mul;

      for (const auto& win : windows) {
        const Eigen::Index L = win.first;
        const Eigen::Index U = win.second;
        const Eigen::Index m = U - L + 1;
        if (m <= 0 || m > 120) continue;
        const Eigen::Index dim = 2 * m;  // [b_0..b_{m-1}, t_0..t_{m-1}]

        auto isFree2 = [&](Eigen::Index i) { return i >= L && i + 1 <= U; };
        auto isFree3 = [&](Eigen::Index i) {
          return i >= L && i <= U && (i == 0 || i - 1 >= L) && (i == n - 1 || i + 1 <= U);
        };

        // Accumulate external (fixed-multiplier) contributions to etaExt and nuExt on [L, U].
        Vector etaExt = Vector::Zero(m);
        Vector nuExt = Vector::Ones(m);
        for (Eigen::Index r = 0; r < nLinP; ++r) {
          const std::size_t ur = static_cast<std::size_t>(r);
          const int32_t i = prob.linPIdx[ur];
          if (isFree2(i)) continue;
          const value_type diff = lpHiRep[r] - lpLoRep[r];
          if (i >= L && i <= U) etaExt[i - L] += diff * prob.linPAm[ur];
          if (i + 1 >= L && i + 1 <= U) etaExt[i + 1 - L] += diff * prob.linPAp[ur];
        }
        for (Eigen::Index r = 0; r < nLin1; ++r) {
          const std::size_t ur = static_cast<std::size_t>(r);
          const int32_t i = prob.lin1Idx[ur];
          if (isFree2(i)) continue;
          if (i >= L && i <= U) etaExt[i - L] += l1Rep[r] * prob.lin1Am[ur];
          if (i + 1 >= L && i + 1 <= U) etaExt[i + 1 - L] += l1Rep[r] * prob.lin1Ap[ur];
        }
        for (Eigen::Index r = 0; r < nLin3; ++r) {
          const std::size_t ur = static_cast<std::size_t>(r);
          const int32_t i = prob.lin3Idx[ur];
          if (isFree3(i)) continue;
          if (i > 0 && i - 1 >= L && i - 1 <= U) etaExt[i - 1 - L] += l3Rep[r] * prob.lin3Am[ur];
          if (i >= L && i <= U) etaExt[i - L] += l3Rep[r] * prob.lin3A0[ur];
          if (i + 1 < n && i + 1 >= L && i + 1 <= U)
            etaExt[i + 1 - L] += l3Rep[r] * prob.lin3Ap[ur];
        }
        for (Eigen::Index r = 0; r < nQuad2; ++r) {
          const std::size_t ur = static_cast<std::size_t>(r);
          const int32_t i = prob.quad2Idx[ur];
          if (isFree2(i) && st.q2Val[r] > 1e-30) continue;
          const value_type x0 = x[i], x1 = x[i + 1];
          const value_type z = q2Rep[r];
          if (i >= L && i <= U)
            etaExt[i - L] += 2.0 * z * (prob.quad2Q0[ur] * x0 + prob.quad2Q1[ur] * x1);
          if (i + 1 >= L && i + 1 <= U)
            etaExt[i + 1 - L] += 2.0 * z * (prob.quad2Q1[ur] * x0 + prob.quad2Q2[ur] * x1);
        }
        for (Eigen::Index r = 0; r < nNlP; ++r) {
          const std::size_t ur = static_cast<std::size_t>(r);
          const int32_t i = prob.nlPIdx[ur];
          if (isFree3(i)) continue;
          const value_type diff = ynHiRep[r] - ynLoRep[r];
          if (i > 0 && i - 1 >= L && i - 1 <= U) etaExt[i - 1 - L] += diff * prob.nlPCm[ur];
          if (i >= L && i <= U) {
            etaExt[i - L] += diff * prob.nlPC0[ur];
            nuExt[i - L] -=
                (prob.nlPRhsHi[ur] * ynHiRep[r] + prob.nlPRhsLo[ur] * ynLoRep[r]) / w[i];
          }
          if (i + 1 < n && i + 1 >= L && i + 1 <= U) etaExt[i + 1 - L] += diff * prob.nlPCp[ur];
        }
        for (Eigen::Index r = 0; r < nNl1; ++r) {
          const std::size_t ur = static_cast<std::size_t>(r);
          const int32_t i = prob.nl1Idx[ur];
          if (isFree3(i)) continue;
          const value_type y = yn1Rep[r] * prob.nl1Sign[ur];
          if (i > 0 && i - 1 >= L && i - 1 <= U) etaExt[i - 1 - L] += y * prob.nl1Cm[ur];
          if (i >= L && i <= U) {
            etaExt[i - L] += y * prob.nl1C0[ur];
            nuExt[i - L] -= (prob.nl1Rhs[ur] * yn1Rep[r]) / w[i];
          }
          if (i + 1 < n && i + 1 >= L && i + 1 <= U) etaExt[i + 1 - L] += y * prob.nl1Cp[ur];
        }
        for (Eigen::Index r = 0; r < nQuad3; ++r) {
          const std::size_t ur = static_cast<std::size_t>(r);
          const int32_t i = prob.quad3Idx[ur];
          if (isFree3(i) && st.q3Val[r] > 1e-30) continue;
          const value_type halfM = 0.5 * q3Rep[r];
          if (i > 0 && i - 1 >= L && i - 1 <= U) etaExt[i - 1 - L] += halfM * st.q3Gm[r];
          if (i >= L && i <= U) {
            etaExt[i - L] += halfM * st.q3G0[r];
            nuExt[i - L] -= (q3Rep[r] * std::sqrt(std::max<value_type>(st.q3Val[r], 0.0))) / w[i];
          }
          if (i + 1 < n && i + 1 >= L && i + 1 <= U) etaExt[i + 1 - L] += halfM * st.q3Gp[r];
        }
        bool extOk = true;
        for (Eigen::Index a = 0; a < m; ++a) {
          if (nuExt[a] < -1e-9) {
            extOk = false;
            break;
          }
          if (nuExt[a] < 0.0) nuExt[a] = 0.0;
        }
        if (!extOk) continue;

        // Collect all free linear rows on v = (b[0..m-1], t[0..m-1]): sum_k val[k]*v[col[k]] <= rhs.
        struct LinRow {
          enum Kind : uint8_t {
            BoxHi,
            BoxLo,
            LinPHi,
            LinPLo,
            Lin1,
            Lin3,
            Quad2,
            NlPHi,
            NlPLo,
            Nl1,
            Quad3
          };
          Kind kind;
          Eigen::Index origIdx;
          uint8_t nnz;
          int32_t col[4];
          value_type val[4];
          value_type rhs;
          value_type inv;  // positive scaling factor
        };
        std::vector<LinRow> rows;
        rows.reserve(static_cast<std::size_t>(m * 16));

        for (Eigen::Index a = 0; a < m; ++a) {
          const Eigen::Index gi = L + a;
          if (gi < prob.xUpper.size() && std::isfinite(prob.xUpper[gi]) && prob.xUpper[gi] > 0.0) {
            rows.push_back({LinRow::BoxHi,
                            gi,
                            1,
                            {static_cast<int32_t>(a), 0, 0, 0},
                            {1.0, 0.0, 0.0, 0.0},
                            prob.xUpper[gi],
                            1.0 / prob.xUpper[gi]});
          }
          if (gi < prob.xLower.size() && prob.xLower[gi] > 0.0) {
            const value_type sc = (gi < prob.xUpper.size() && std::isfinite(prob.xUpper[gi]) &&
                                   prob.xUpper[gi] > prob.xLower[gi])
                                      ? (prob.xUpper[gi] - prob.xLower[gi])
                                      : prob.xLower[gi];
            rows.push_back({LinRow::BoxLo,
                            gi,
                            1,
                            {static_cast<int32_t>(a), 0, 0, 0},
                            {-1.0, 0.0, 0.0, 0.0},
                            -prob.xLower[gi],
                            1.0 / std::max<value_type>(sc, 1e-30)});
          }
        }
        for (Eigen::Index r = 0; r < nLinP; ++r) {
          const std::size_t ur = static_cast<std::size_t>(r);
          const int32_t i = prob.linPIdx[ur];
          if (!isFree2(i)) continue;
          const int32_t c0 = static_cast<int32_t>(i - L), c1 = c0 + 1;
          rows.push_back({LinRow::LinPHi,
                          r,
                          2,
                          {c0, c1, 0, 0},
                          {prob.linPAm[ur], prob.linPAp[ur], 0.0, 0.0},
                          prob.linPRhsHi[ur],
                          prob.linPInvHi[ur]});
          rows.push_back({LinRow::LinPLo,
                          r,
                          2,
                          {c0, c1, 0, 0},
                          {-prob.linPAm[ur], -prob.linPAp[ur], 0.0, 0.0},
                          prob.linPRhsLo[ur],
                          prob.linPInvLo[ur]});
        }
        for (Eigen::Index r = 0; r < nLin1; ++r) {
          const std::size_t ur = static_cast<std::size_t>(r);
          const int32_t i = prob.lin1Idx[ur];
          if (!isFree2(i)) continue;
          const int32_t c0 = static_cast<int32_t>(i - L), c1 = c0 + 1;
          rows.push_back({LinRow::Lin1,
                          r,
                          2,
                          {c0, c1, 0, 0},
                          {prob.lin1Am[ur], prob.lin1Ap[ur], 0.0, 0.0},
                          prob.lin1Rhs[ur],
                          prob.lin1Inv[ur]});
        }
        for (Eigen::Index r = 0; r < nLin3; ++r) {
          const std::size_t ur = static_cast<std::size_t>(r);
          const int32_t i = prob.lin3Idx[ur];
          if (!isFree3(i)) continue;
          LinRow lr{LinRow::Lin3,    r, 0, {0, 0, 0, 0}, {0, 0, 0, 0}, prob.lin3Rhs[ur],
                    prob.lin3Inv[ur]};
          if (i > 0) {
            lr.col[lr.nnz] = static_cast<int32_t>(i - 1 - L);
            lr.val[lr.nnz++] = prob.lin3Am[ur];
          }
          lr.col[lr.nnz] = static_cast<int32_t>(i - L);
          lr.val[lr.nnz++] = prob.lin3A0[ur];
          if (i + 1 < n) {
            lr.col[lr.nnz] = static_cast<int32_t>(i + 1 - L);
            lr.val[lr.nnz++] = prob.lin3Ap[ur];
          }
          rows.push_back(lr);
        }
        for (Eigen::Index r = 0; r < nQuad2; ++r) {
          const std::size_t ur = static_cast<std::size_t>(r);
          const int32_t i = prob.quad2Idx[ur];
          if (!isFree2(i) || !(st.q2Val[r] > 1e-30)) continue;
          const int32_t c0 = static_cast<int32_t>(i - L), c1 = c0 + 1;
          const value_type x0 = x[i], x1 = x[i + 1];
          const value_type sq2 = std::sqrt(st.q2Val[r]);
          const value_type g0 = 2.0 * (prob.quad2Q0[ur] * x0 + prob.quad2Q1[ur] * x1);
          const value_type g1 = 2.0 * (prob.quad2Q1[ur] * x0 + prob.quad2Q2[ur] * x1);
          rows.push_back(
              {LinRow::Quad2, r, 2, {c0, c1, 0, 0}, {g0, g1, 0.0, 0.0}, 2.0 * sq2, 0.5 / sq2});
        }
        for (Eigen::Index r = 0; r < nNlP; ++r) {
          const std::size_t ur = static_cast<std::size_t>(r);
          const int32_t i = prob.nlPIdx[ur];
          if (!isFree3(i)) continue;
          const int32_t tCol = static_cast<int32_t>(m + (i - L));
          LinRow hi{LinRow::NlPHi,
                    r,
                    0,
                    {0, 0, 0, 0},
                    {0, 0, 0, 0},
                    -prob.nlPE[ur],
                    prob.nlPInvHi[ur] * sq[i]};
          LinRow lo{LinRow::NlPLo,
                    r,
                    0,
                    {0, 0, 0, 0},
                    {0, 0, 0, 0},
                    prob.nlPE[ur],
                    prob.nlPInvLo[ur] * sq[i]};
          if (i > 0) {
            const int32_t cmCol = static_cast<int32_t>(i - 1 - L);
            hi.col[hi.nnz] = cmCol;
            hi.val[hi.nnz++] = prob.nlPCm[ur];
            lo.col[lo.nnz] = cmCol;
            lo.val[lo.nnz++] = -prob.nlPCm[ur];
          }
          hi.col[hi.nnz] = static_cast<int32_t>(i - L);
          hi.val[hi.nnz++] = prob.nlPC0[ur];
          lo.col[lo.nnz] = static_cast<int32_t>(i - L);
          lo.val[lo.nnz++] = -prob.nlPC0[ur];
          if (i + 1 < n) {
            const int32_t cpCol = static_cast<int32_t>(i + 1 - L);
            hi.col[hi.nnz] = cpCol;
            hi.val[hi.nnz++] = prob.nlPCp[ur];
            lo.col[lo.nnz] = cpCol;
            lo.val[lo.nnz++] = -prob.nlPCp[ur];
          }
          hi.col[hi.nnz] = tCol;
          hi.val[hi.nnz++] = -prob.nlPRhsHi[ur];
          lo.col[lo.nnz] = tCol;
          lo.val[lo.nnz++] = -prob.nlPRhsLo[ur];
          rows.push_back(hi);
          rows.push_back(lo);
        }
        for (Eigen::Index r = 0; r < nNl1; ++r) {
          const std::size_t ur = static_cast<std::size_t>(r);
          const int32_t i = prob.nl1Idx[ur];
          if (!isFree3(i)) continue;
          const value_type sg = prob.nl1Sign[ur];
          LinRow lr{LinRow::Nl1,
                    r,
                    0,
                    {0, 0, 0, 0},
                    {0, 0, 0, 0},
                    -sg * prob.nl1E[ur],
                    prob.nl1Inv[ur] * sq[i]};
          if (i > 0) {
            lr.col[lr.nnz] = static_cast<int32_t>(i - 1 - L);
            lr.val[lr.nnz++] = sg * prob.nl1Cm[ur];
          }
          lr.col[lr.nnz] = static_cast<int32_t>(i - L);
          lr.val[lr.nnz++] = sg * prob.nl1C0[ur];
          if (i + 1 < n) {
            lr.col[lr.nnz] = static_cast<int32_t>(i + 1 - L);
            lr.val[lr.nnz++] = sg * prob.nl1Cp[ur];
          }
          lr.col[lr.nnz] = static_cast<int32_t>(m + (i - L));
          lr.val[lr.nnz++] = -prob.nl1Rhs[ur];
          rows.push_back(lr);
        }
        for (Eigen::Index r = 0; r < nQuad3; ++r) {
          const std::size_t ur = static_cast<std::size_t>(r);
          const int32_t i = prob.quad3Idx[ur];
          if (!isFree3(i) || !(st.q3Val[r] > 1e-30)) continue;
          const value_type sq3 = std::sqrt(st.q3Val[r]);
          LinRow lr{LinRow::Quad3, r, 0, {0, 0, 0, 0}, {0, 0, 0, 0}, 0.0, sq[i] / sq3};
          if (i > 0) {
            lr.col[lr.nnz] = static_cast<int32_t>(i - 1 - L);
            lr.val[lr.nnz++] = 0.5 * st.q3Gm[r];
          }
          lr.col[lr.nnz] = static_cast<int32_t>(i - L);
          lr.val[lr.nnz++] = 0.5 * st.q3G0[r];
          if (i + 1 < n) {
            lr.col[lr.nnz] = static_cast<int32_t>(i + 1 - L);
            lr.val[lr.nnz++] = 0.5 * st.q3Gp[r];
          }
          lr.col[lr.nnz] = static_cast<int32_t>(m + (i - L));
          lr.val[lr.nnz++] = -sq3;
          rows.push_back(lr);
        }

        // Initialize strictly interior primal (b_a = x_{L+a}, t_a = 1.05 / sqrt(x_{L+a})) so
        // epigraph and 3-sample slacks start well away from the boundary.
        Vector v(dim);
        for (Eigen::Index a = 0; a < m; ++a) {
          v[a] = x[L + a];
          v[m + a] = 1.05 / sq[L + a];
        }
        const std::size_t nRows = rows.size();
        Vector sRow(static_cast<Eigen::Index>(nRows)), zRow(static_cast<Eigen::Index>(nRows));
        Vector sEpi(m), zEpi(m), sPos(m), zPos(m);

        auto evalLocal = [&](const Vector& vv, Vector& sr, Vector& se, Vector& sp, value_type& obj,
                             value_type& sumLog) -> bool {
          obj = 0.0;
          sumLog = 0.0;
          for (Eigen::Index a = 0; a < m; ++a) {
            const value_type ba = vv[a], ta = vv[m + a];
            if (!(ba > 0.0) || !(ta > 0.0) || !std::isfinite(ba) || !std::isfinite(ta))
              return false;
            const value_type invSb = 1.0 / std::sqrt(ba);
            const value_type ep = (ta - invSb) * sq[L + a];
            if (!(ep > 0.0)) return false;
            se[a] = ep;
            sp[a] = ba / x[L + a];
            sumLog += std::log(ep) + std::log(sp[a]);
            obj += nuExt[a] * w[L + a] * ta + etaExt[a] * ba;
          }
          for (std::size_t ri = 0; ri < nRows; ++ri) {
            const LinRow& lr = rows[ri];
            value_type dot = 0.0;
            for (uint8_t k = 0; k < lr.nnz; ++k) dot += lr.val[k] * vv[lr.col[k]];
            const value_type s = (lr.rhs - dot) * lr.inv;
            if (!(s > 0.0)) return false;
            sr[static_cast<Eigen::Index>(ri)] = s;
            sumLog += std::log(s);
          }
          return std::isfinite(obj) && std::isfinite(sumLog);
        };

        value_type objCur = 0.0, logCur = 0.0;
        if (!evalLocal(v, sRow, sEpi, sPos, objCur, logCur)) continue;

        const value_type nCon = static_cast<value_type>(nRows + 2 * m);
        value_type winScale = 0.0;
        for (Eigen::Index a = 0; a < m; ++a) winScale += w[L + a] / sq[L + a];
        winScale = std::max<value_type>(winScale, 1e-12);
        value_type mu = 1e-3 * winScale / nCon;
        auto recenterLocalDuals = [&](value_type muVal) {
          for (Eigen::Index a = 0; a < m; ++a) {
            zEpi[a] = muVal / sEpi[a];
            zPos[a] = muVal / sPos[a];
          }
          for (Eigen::Index ri = 0; ri < static_cast<Eigen::Index>(nRows); ++ri)
            zRow[ri] = muVal / sRow[ri];
        };
        recenterLocalDuals(mu);

        Matrix Hloc(dim, dim);
        Vector gObj(dim), gBar(dim), dv(dim), vTrial(dim);
        Vector srT(static_cast<Eigen::Index>(nRows)), seT(m), spT(m);
        Vector dzRow(static_cast<Eigen::Index>(nRows)), dzEpi(m), dzPos(m);
        for (Eigen::Index a = 0; a < m; ++a) {
          gObj[a] = etaExt[a];
          gObj[m + a] = nuExt[a] * w[L + a];
        }

        for (int it = 0; it < 180; ++it) {
          Hloc.setZero();
          gBar.setZero();
          for (Eigen::Index a = 0; a < m; ++a) {
            const value_type ba = v[a];
            const value_type sc = sq[L + a];
            const value_type invSb = 1.0 / std::sqrt(ba);
            const value_type gb = -0.5 * invSb / ba * sc;
            const value_type gt = -sc;
            const value_type se = sEpi[a], ze = zEpi[a];
            gBar[a] += gb / se - 1.0 / ba;
            gBar[m + a] += gt / se;
            const value_type we = ze / se;
            Hloc(a, a) += we * gb * gb + ze * (0.75 * invSb / (ba * ba) * sc) +
                          (zPos[a] / sPos[a]) / (x[L + a] * x[L + a]);
            Hloc(a, m + a) += we * gb * gt;
            Hloc(m + a, a) += we * gb * gt;
            Hloc(m + a, m + a) += we * gt * gt;
          }
          for (std::size_t ri = 0; ri < nRows; ++ri) {
            const LinRow& lr = rows[ri];
            const value_type s = sRow[static_cast<Eigen::Index>(ri)];
            const value_type z = zRow[static_cast<Eigen::Index>(ri)];
            const value_type wG = lr.inv / s;
            const value_type wH = (z * lr.inv * lr.inv) / s;
            for (uint8_t j = 0; j < lr.nnz; ++j) {
              const int32_t cj = lr.col[j];
              const value_type vj = lr.val[j];
              gBar[cj] += wG * vj;
              for (uint8_t k = 0; k < lr.nnz; ++k) Hloc(cj, lr.col[k]) += wH * vj * lr.val[k];
            }
          }
          for (Eigen::Index j = 0; j < dim; ++j)
            Hloc(j, j) += 1e-13 * std::max<value_type>(Hloc(j, j), 1.0);

          Eigen::LDLT<Matrix> ldlt(Hloc);
          if (ldlt.info() != Eigen::Success) break;

          bool done = false;
          value_type dec = 0.0;
          const value_type muFloor = 1e-12 * winScale / nCon;
          for (int mr = 0; mr < 10; ++mr) {
            Vector rhs = -(gObj + mu * gBar);
            dv = ldlt.solve(rhs);
            dec = rhs.dot(dv);
            if (!std::isfinite(dec)) break;
            if (nCon * mu <= 1e-10 * winScale && dec <= 1e-10 * winScale) {
              done = true;
              break;
            }
            if (dec <= 5e-2 * nCon * mu && nCon * mu > 1e-10 * winScale) {
              const value_type muHat = (nCon * mu) / winScale;
              const value_type nextHat =
                  std::min<value_type>(0.15 * muHat, muHat * std::sqrt(muHat));
              mu = std::max(muFloor, nextHat * winScale / nCon);
              continue;
            }
            break;
          }
          if (done || !(dec > 0.0)) break;

          value_type aMax = 1.0, aZ = 1.0;
          for (Eigen::Index a = 0; a < m; ++a) {
            if (dv[a] < 0.0) aMax = std::min(aMax, -kXi * v[a] / dv[a]);
            const value_type ba = v[a], sc = sq[L + a];
            const value_type invSb = 1.0 / std::sqrt(ba);
            const value_type gdot = (-0.5 * invSb / ba * dv[a] - dv[m + a]) * sc;
            if (gdot > 0.0) aMax = std::min(aMax, kXi * sEpi[a] / gdot);
            dzEpi[a] = (mu - sEpi[a] * zEpi[a] + zEpi[a] * gdot) / sEpi[a];
            if (dzEpi[a] < 0.0) aZ = std::min(aZ, -kXi * zEpi[a] / dzEpi[a]);
            const value_type gdotP = -dv[a] / x[L + a];
            dzPos[a] = (mu - sPos[a] * zPos[a] + zPos[a] * gdotP) / sPos[a];
            if (dzPos[a] < 0.0) aZ = std::min(aZ, -kXi * zPos[a] / dzPos[a]);
          }
          for (std::size_t ri = 0; ri < nRows; ++ri) {
            const LinRow& lr = rows[ri];
            value_type dot = 0.0;
            for (uint8_t k = 0; k < lr.nnz; ++k) dot += lr.val[k] * dv[lr.col[k]];
            const value_type gdot = dot * lr.inv;
            const Eigen::Index eri = static_cast<Eigen::Index>(ri);
            if (gdot > 0.0) aMax = std::min(aMax, kXi * sRow[eri] / gdot);
            dzRow[eri] = (mu - sRow[eri] * zRow[eri] + zRow[eri] * gdot) / sRow[eri];
            if (dzRow[eri] < 0.0) aZ = std::min(aZ, -kXi * zRow[eri] / dzRow[eri]);
          }

          const value_type fCur = objCur - mu * logCur;
          value_type alpha = 0.97 * aMax;
          bool ok = false;
          value_type objT = 0.0, logT = 0.0;
          for (int bt = 0; bt < 35 && alpha >= 1e-13; ++bt) {
            vTrial.noalias() = v + alpha * dv;
            if (evalLocal(vTrial, srT, seT, spT, objT, logT) &&
                objT - mu * logT <= fCur - kArmijoC1 * alpha * dec + 1e-14 * std::abs(fCur)) {
              ok = true;
              break;
            }
            alpha *= 0.5;
          }
          if (!ok) {
            if (mu > 2.0 * muFloor) {
              mu = std::max(muFloor, 0.2 * mu);
              recenterLocalDuals(mu);
              continue;
            }
            break;
          }
          v = vTrial;
          sRow.swap(srT);
          sEpi.swap(seT);
          sPos.swap(spT);
          objCur = objT;
          logCur = logT;
          for (Eigen::Index a = 0; a < m; ++a) {
            zEpi[a] = std::clamp(zEpi[a] + aZ * dzEpi[a], 1e-8 * mu / sEpi[a], 1e8 * mu / sEpi[a]);
            zPos[a] = std::clamp(zPos[a] + aZ * dzPos[a], 1e-8 * mu / sPos[a], 1e8 * mu / sPos[a]);
          }
          for (Eigen::Index ri = 0; ri < static_cast<Eigen::Index>(nRows); ++ri)
            zRow[ri] =
                std::clamp(zRow[ri] + aZ * dzRow[ri], 1e-8 * mu / sRow[ri], 1e8 * mu / sRow[ri]);
        }

        // Write repaired non-negative multipliers back into global multiplier arrays.
        for (std::size_t ri = 0; ri < nRows; ++ri) {
          const LinRow& lr = rows[ri];
          const value_type lam =
              std::max<value_type>(0.0, zRow[static_cast<Eigen::Index>(ri)] * lr.inv);
          switch (lr.kind) {
            case LinRow::LinPHi:
              lpHiRep[lr.origIdx] = lam;
              break;
            case LinRow::LinPLo:
              lpLoRep[lr.origIdx] = lam;
              break;
            case LinRow::Lin1:
              l1Rep[lr.origIdx] = lam;
              break;
            case LinRow::Lin3:
              l3Rep[lr.origIdx] = lam;
              break;
            case LinRow::Quad2:
              q2Rep[lr.origIdx] = lam;
              break;
            case LinRow::NlPHi:
              ynHiRep[lr.origIdx] = lam;
              break;
            case LinRow::NlPLo:
              ynLoRep[lr.origIdx] = lam;
              break;
            case LinRow::Nl1:
              yn1Rep[lr.origIdx] = lam;
              break;
            case LinRow::Quad3:
              q3Rep[lr.origIdx] = lam;
              break;
            default:
              break;
          }
        }
      }

      value_type repMinNu = 1.0;
      int repFail = 0;
      Vector repNu;
      const value_type qRep = evalDualBound(lpHiRep, lpLoRep, l1Rep, l3Rep, q2Rep, ynHiRep, ynLoRep,
                                            yn1Rep, q3Rep, repMinNu, repFail, repNu);
      if (std::isfinite(qRep) && qRep > qBest) qBest = qRep;
    }

    if (!std::isfinite(qBest)) {
      cert.valid = false;
      return cert;
    }
    cert.valid = true;
    cert.dual_lower_bound = qBest;
    cert.relative_gap = (st.T > 0.0) ? ((st.T - qBest) / st.T) : 0.0;
    return cert;
  }

  Certificate computeCertificate(const Vector& xv) const {
    return computeCertificateWith(prob, xv, cur(), zLinPHi, zLinPLo, zLin1, zLin3, zQuad2, zNlPHi,
                                  zNlPLo, zNl1, zQuad3);
  }
};

PentadiagonalIPM::Certificate PentadiagonalIPM::computeCertificate(const Problem& prob,
                                                                   const Vector& x,
                                                                   const DualState& duals) {
  Certificate cert;
  const Eigen::Index n = prob.n;
  if (prob.nEp > 0 || n <= 0 || prob.fixedLeft != 0.0 || prob.fixedRight != 0.0 || x.size() != n ||
      prob.w.size() != n) {
    return cert;
  }
  if (duals.zLinPHi.size() != prob.nLinP || duals.zLinPLo.size() != prob.nLinP ||
      duals.zLin1.size() != prob.nLin1 || duals.zLin3.size() != prob.nLin3 ||
      duals.zQuad2.size() != prob.nQuad2 || duals.zNlPHi.size() != prob.nNlP ||
      duals.zNlPLo.size() != prob.nNlP || duals.zNl1.size() != prob.nNl1 ||
      duals.zQuad3.size() != prob.nQuad3) {
    return cert;
  }
  auto szOk = [](std::size_t s, Eigen::Index count) {
    return count >= 0 && s >= static_cast<std::size_t>(count);
  };
  if (!szOk(prob.linPIdx.size(), prob.nLinP) || !szOk(prob.linPAm.size(), prob.nLinP) ||
      !szOk(prob.linPAp.size(), prob.nLinP) || !szOk(prob.linPRhsHi.size(), prob.nLinP) ||
      !szOk(prob.linPRhsLo.size(), prob.nLinP) || !szOk(prob.linPInvHi.size(), prob.nLinP) ||
      !szOk(prob.linPInvLo.size(), prob.nLinP) || !szOk(prob.lin1Idx.size(), prob.nLin1) ||
      !szOk(prob.lin1Am.size(), prob.nLin1) || !szOk(prob.lin1Ap.size(), prob.nLin1) ||
      !szOk(prob.lin1Rhs.size(), prob.nLin1) || !szOk(prob.lin1Inv.size(), prob.nLin1) ||
      !szOk(prob.lin3Idx.size(), prob.nLin3) || !szOk(prob.lin3Am.size(), prob.nLin3) ||
      !szOk(prob.lin3A0.size(), prob.nLin3) || !szOk(prob.lin3Ap.size(), prob.nLin3) ||
      !szOk(prob.lin3Rhs.size(), prob.nLin3) || !szOk(prob.lin3Inv.size(), prob.nLin3) ||
      !szOk(prob.quad2Idx.size(), prob.nQuad2) || !szOk(prob.quad2Q0.size(), prob.nQuad2) ||
      !szOk(prob.quad2Q1.size(), prob.nQuad2) || !szOk(prob.quad2Q2.size(), prob.nQuad2) ||
      !szOk(prob.nlPIdx.size(), prob.nNlP) || !szOk(prob.nlPCm.size(), prob.nNlP) ||
      !szOk(prob.nlPC0.size(), prob.nNlP) || !szOk(prob.nlPCp.size(), prob.nNlP) ||
      !szOk(prob.nlPE.size(), prob.nNlP) || !szOk(prob.nlPRhsHi.size(), prob.nNlP) ||
      !szOk(prob.nlPRhsLo.size(), prob.nNlP) || !szOk(prob.nlPInvHi.size(), prob.nNlP) ||
      !szOk(prob.nlPInvLo.size(), prob.nNlP) || !szOk(prob.nl1Idx.size(), prob.nNl1) ||
      !szOk(prob.nl1Cm.size(), prob.nNl1) || !szOk(prob.nl1C0.size(), prob.nNl1) ||
      !szOk(prob.nl1Cp.size(), prob.nNl1) || !szOk(prob.nl1E.size(), prob.nNl1) ||
      !szOk(prob.nl1Rhs.size(), prob.nNl1) || !szOk(prob.nl1Inv.size(), prob.nNl1) ||
      !szOk(prob.nl1Sign.size(), prob.nNl1) || !szOk(prob.quad3Idx.size(), prob.nQuad3) ||
      !szOk(prob.quad3Qmm.size(), prob.nQuad3) || !szOk(prob.quad3Q00.size(), prob.nQuad3) ||
      !szOk(prob.quad3Qpp.size(), prob.nQuad3) || !szOk(prob.quad3Qm0.size(), prob.nQuad3) ||
      !szOk(prob.quad3Qmp.size(), prob.nQuad3) || !szOk(prob.quad3Q0p.size(), prob.nQuad3)) {
    return cert;
  }
  auto validDual = [](const Vector& z) {
    for (Eigen::Index r = 0; r < z.size(); ++r)
      if (!(z[r] >= 0.0) || !std::isfinite(z[r])) return false;
    return true;
  };
  if (!validDual(duals.zLinPHi) || !validDual(duals.zLinPLo) || !validDual(duals.zLin1) ||
      !validDual(duals.zLin3) || !validDual(duals.zQuad2) || !validDual(duals.zNlPHi) ||
      !validDual(duals.zNlPLo) || !validDual(duals.zNl1) || !validDual(duals.zQuad3)) {
    return cert;
  }

  struct CertEvalState {
    value_type T = 0.0;
    Vector sq, q2Val, q3Val, q3Gm, q3G0, q3Gp;
  } st;
  st.sq.resize(n);
  value_type T = 0.0;
  for (Eigen::Index i = 0; i < n; ++i) {
    if (!(x[i] > 0.0) || !std::isfinite(x[i]) || !(prob.w[i] > 0.0) || !std::isfinite(prob.w[i])) {
      return cert;
    }
    st.sq[i] = std::sqrt(x[i]);
    T += prob.w[i] / st.sq[i];
  }
  if (!std::isfinite(T)) return cert;
  st.T = T;

  st.q2Val.resize(prob.nQuad2);
  for (Eigen::Index r = 0; r < prob.nQuad2; ++r) {
    const std::size_t ur = static_cast<std::size_t>(r);
    const int32_t i = prob.quad2Idx[ur];
    if (i < 0 || i + 1 >= n) return cert;
    const value_type x0 = x[i], x1 = x[i + 1];
    st.q2Val[r] =
        prob.quad2Q0[ur] * x0 * x0 + 2.0 * prob.quad2Q1[ur] * x0 * x1 + prob.quad2Q2[ur] * x1 * x1;
  }
  st.q3Val.resize(prob.nQuad3);
  st.q3Gm.resize(prob.nQuad3);
  st.q3G0.resize(prob.nQuad3);
  st.q3Gp.resize(prob.nQuad3);
  for (Eigen::Index r = 0; r < prob.nQuad3; ++r) {
    const std::size_t ur = static_cast<std::size_t>(r);
    const int32_t i = prob.quad3Idx[ur];
    if (i < 0 || i >= n) return cert;
    const value_type xm = (i > 0) ? x[i - 1] : 0.0;
    const value_type x0 = x[i];
    const value_type xp = (i + 1 < n) ? x[i + 1] : 0.0;
    const value_type dQm =
        2.0 * (prob.quad3Qmm[ur] * xm + prob.quad3Qm0[ur] * x0 + prob.quad3Qmp[ur] * xp);
    const value_type dQ0 =
        2.0 * (prob.quad3Qm0[ur] * xm + prob.quad3Q00[ur] * x0 + prob.quad3Q0p[ur] * xp);
    const value_type dQp =
        2.0 * (prob.quad3Qmp[ur] * xm + prob.quad3Q0p[ur] * x0 + prob.quad3Qpp[ur] * xp);
    st.q3Gm[r] = dQm;
    st.q3G0[r] = dQ0;
    st.q3Gp[r] = dQp;
    st.q3Val[r] = 0.5 * (dQm * xm + dQ0 * x0 + dQp * xp);
  }
  return Workspace::computeCertificateWith(prob, x, st, duals.zLinPHi, duals.zLinPLo, duals.zLin1,
                                           duals.zLin3, duals.zQuad2, duals.zNlPHi, duals.zNlPLo,
                                           duals.zNl1, duals.zQuad3);
}

PentadiagonalIPM::Status PentadiagonalIPM::solve(const Problem& prob, Vector& x,
                                                 const Options& opts, DualState* dualsOut) {
  m_iterations = 0;
  m_certificate = Certificate{};

  const Eigen::Index n = prob.n;
  if (n <= 0 || x.size() != n || prob.w.size() != n) return Status::InitialInfeasible;

  Workspace ws(prob);
  if (!ws.evalState(x, ws.cur())) return Status::InitialInfeasible;
  if (ws.K == 0) {
    if (dualsOut) *dualsOut = DualState{};
    return Status::Optimal;
  }

  m_chol.resize(n);

  const value_type eps = std::max<value_type>(opts.tolerance, 1e-13);
  const value_type invK = 1.0 / static_cast<value_type>(ws.K);
  value_type mu = std::max<value_type>(opts.initial_gamma0 * ws.cur().T * invK, 1e-12);
  ws.initDuals(mu);

  auto factorizeH = [&](const std::vector<value_type>& Hmat) -> bool {
    if (m_chol.computeScaling(Hmat)) {
      m_chol.loadScaled(Hmat, 0.0, true);
      if (m_chol.factorize(1e-14)) return true;
      for (value_type reg = 1e-8; reg <= 1e2; reg *= 10.0) {
        m_chol.loadScaled(Hmat, reg, true);
        if (m_chol.factorize(1e-14)) return true;
      }
    }
    if (!m_chol.computeGershgorinScaling(Hmat)) return false;
    for (value_type reg = 1e-8; reg <= 1e4; reg *= 10.0) {
      m_chol.loadScaled(Hmat, reg, false);
      if (m_chol.factorize(1e-14)) return true;
    }
    return false;
  };

  Status status = Status::MaxIterations;
  const int maxIters = std::max(opts.max_iterations, 1);

  for (int iter = 0; iter < maxIters; ++iter) {
    m_iterations = iter + 1;
    ws.assemble(x, /*useExactHessian=*/true);

    if (!factorizeH(ws.H)) {
      // Fallback: pure Gauss-Newton barrier Hessian (always PSD).
      ws.initDuals(mu);
      ws.assemble(x, /*useExactHessian=*/false);
      if (!factorizeH(ws.H)) {
        status = Status::NumericalFailure;
        break;
      }
    }

    // Solve (H + delta D) dx = -g, performing O(N) barrier reductions directly on the
    // cached factorization since H does not depend on mu (Algorithm 1 lines 5-8).
    bool converged = false;
    value_type dec = 0.0;
    for (int muRed = 0; muRed < 10; ++muRed) {
      const value_type* gT = ws.gradT.data();
      const value_type* gB = ws.gBarrier.data();
      value_type* d = ws.dx.data();
      for (Eigen::Index i = 0; i < n; ++i) d[i] = -(gT[i] + mu * gB[i]);
      m_chol.solveScaledInPlace(d);

      dec = 0.0;
      for (Eigen::Index i = 0; i < n; ++i) dec -= (gT[i] + mu * gB[i]) * d[i];

      const value_type T = ws.cur().T;
      const value_type kMu = static_cast<value_type>(ws.K) * mu;
      if (!std::isfinite(dec)) break;
      if (kMu <= eps * T && dec <= eps * T) {
        converged = true;
        break;
      }
      const value_type centerThresh = (eps >= 1e-4) ? 5e-2 : 1e-2;
      if (dec <= centerThresh * kMu && kMu > eps * T) {
        const value_type muHat = kMu / T;
        const value_type nextHat = std::min<value_type>(0.2 * muHat, muHat * std::sqrt(muHat));
        const value_type muMin = 0.1 * eps * T * invK;
        mu = std::max(muMin, nextHat * T * invK);
        continue;
      }
      break;
    }

    if (converged) {
      status = Status::Optimal;
      break;
    }
    if (!(dec > 0.0) || !std::isfinite(dec)) {
      // Re-center duals and try a pure Gauss-Newton barrier step.
      ws.initDuals(mu);
      ws.assemble(x, /*useExactHessian=*/false);
      if (!factorizeH(ws.H)) {
        status = Status::NumericalFailure;
        break;
      }
      const value_type* gT = ws.gradT.data();
      const value_type* gB = ws.gBarrier.data();
      value_type* d = ws.dx.data();
      for (Eigen::Index i = 0; i < n; ++i) d[i] = -(gT[i] + mu * gB[i]);
      m_chol.solveScaledInPlace(d);
      dec = 0.0;
      for (Eigen::Index i = 0; i < n; ++i) dec -= (gT[i] + mu * gB[i]) * d[i];
      if (!(dec > 0.0) || !std::isfinite(dec)) {
        status = Status::Optimal;
        break;
      }
    }

    value_type aMax = 1.0, aZ = 1.0;
    ws.computeDualStepAndBounds(x, mu, aMax, aZ);

    const value_type fMuCur = ws.cur().T - mu * ws.cur().sumLogS;
    value_type a = ws.hasNonlinear ? (0.97 * aMax) : aMax;
    bool accepted = false;
    for (int bt = 0; bt < 45 && a >= 1e-13; ++bt) {
      ws.xTrial.noalias() = x + a * ws.dx;
      if (ws.evalState(ws.xTrial, ws.trial())) {
        const value_type fMuTrial = ws.trial().T - mu * ws.trial().sumLogS;
        if (fMuTrial <= fMuCur - kArmijoC1 * a * dec + 1e-14 * std::abs(fMuCur)) {
          accepted = true;
          break;
        }
      }
      a *= 0.5;
    }

    if (!accepted) {
      // Fallback: re-center duals z = mu / s and take a pure SPD Gauss-Newton barrier step.
      ws.initDuals(mu);
      ws.assemble(x, /*useExactHessian=*/false);
      if (factorizeH(ws.H)) {
        const value_type* gT = ws.gradT.data();
        const value_type* gB = ws.gBarrier.data();
        value_type* d = ws.dx.data();
        for (Eigen::Index i = 0; i < n; ++i) d[i] = -(gT[i] + mu * gB[i]);
        m_chol.solveScaledInPlace(d);
        dec = 0.0;
        for (Eigen::Index i = 0; i < n; ++i) dec -= (gT[i] + mu * gB[i]) * d[i];
        if (dec > 0.0 && std::isfinite(dec)) {
          ws.computeDualStepAndBounds(x, mu, aMax, aZ);
          a = ws.hasNonlinear ? (0.97 * aMax) : aMax;
          for (int bt = 0; bt < 45 && a >= 1e-13; ++bt) {
            ws.xTrial.noalias() = x + a * ws.dx;
            if (ws.evalState(ws.xTrial, ws.trial())) {
              const value_type fMuTrial = ws.trial().T - mu * ws.trial().sumLogS;
              if (fMuTrial <= fMuCur - kArmijoC1 * a * dec + 1e-14 * std::abs(fMuCur)) {
                accepted = true;
                break;
              }
            }
            a *= 0.5;
          }
        }
      }
    }

    if (!accepted) {
      const value_type T = ws.cur().T;
      if (static_cast<value_type>(ws.K) * mu <= 10.0 * eps * T) {
        status = Status::Optimal;
      } else {
        // Reduce mu once if stalled at large barrier parameter, else stop with best feasible x.
        const value_type muMin = 0.1 * eps * T * invK;
        if (mu > 2.0 * muMin) {
          mu = std::max(muMin, 0.2 * mu);
          ws.initDuals(mu);
          continue;
        }
        status = Status::MaxIterations;
      }
      break;
    }

    x = ws.xTrial;
    ws.curIdx = 1 - ws.curIdx;
    ws.updateDuals(aZ, mu);
  }

  if (opts.compute_certificate) {
    m_certificate = ws.computeCertificate(x);
  }
  if (dualsOut) {
    dualsOut->zLinPHi = std::move(ws.zLinPHi);
    dualsOut->zLinPLo = std::move(ws.zLinPLo);
    dualsOut->zLin1 = std::move(ws.zLin1);
    dualsOut->zLin3 = std::move(ws.zLin3);
    dualsOut->zQuad2 = std::move(ws.zQuad2);
    dualsOut->zNlPHi = std::move(ws.zNlPHi);
    dualsOut->zNlPLo = std::move(ws.zNlPLo);
    dualsOut->zNl1 = std::move(ws.zNl1);
    dualsOut->zQuad3 = std::move(ws.zQuad3);
  }
  return status;
}

bool PentadiagonalIPM::extractWindowProblems(
    const Problem& full, const Vector& xFixed,
    const std::vector<std::pair<Eigen::Index, Eigen::Index>>& wins, std::vector<Problem>& subs) {
  const Eigen::Index n = full.n;
  const std::size_t nW = wins.size();
  if (n <= 0 || xFixed.size() != n || nW == 0) return false;

  std::vector<int32_t> winOf(static_cast<std::size_t>(n), -1);
  subs.clear();
  subs.resize(nW);
  for (std::size_t w = 0; w < nW; ++w) {
    const Eigen::Index L = wins[w].first;
    const Eigen::Index U = wins[w].second;
    if (L < 0 || U < L || U >= n) return false;
    if (w > 0 && L <= wins[w - 1].second + 3) return false;
    const Eigen::Index m = U - L + 1;
    Problem& sub = subs[w];
    sub.n = m;
    sub.fixedLeft = (L > 0) ? xFixed[L - 1] : 0.0;
    sub.fixedRight = (U + 1 < n) ? xFixed[U + 1] : 0.0;
    sub.w = full.w.segment(L, m);
    sub.xUpper =
        (full.xUpper.size() == n) ? Vector(full.xUpper.segment(L, m)) : Vector::Constant(m, infty);
    sub.xLower = (full.xLower.size() == n) ? Vector(full.xLower.segment(L, m)) : Vector::Zero(m);
    for (Eigen::Index i = L; i <= U; ++i)
      winOf[static_cast<std::size_t>(i)] = static_cast<int32_t>(w);
  }

  auto applyLin1D = [](Problem& sub, Eigen::Index a, value_type coeff, value_type rhs) -> bool {
    if (coeff > 0.0) {
      sub.xUpper[a] = std::min(sub.xUpper[a], rhs / coeff);
    } else if (coeff < 0.0) {
      if (rhs < 0.0) sub.xLower[a] = std::max(sub.xLower[a], rhs / coeff);
    } else if (rhs < -1e-12) {
      return false;
    }
    return true;
  };
  auto applyQuad1D = [&](Problem& sub, Eigen::Index a, value_type A, value_type B,
                         value_type C) -> bool {
    const value_type sc = std::max({std::abs(B), std::abs(C), value_type(1.0)});
    if (A <= 1e-30 * sc) return applyLin1D(sub, a, B, -C);
    const value_type disc = B * B - 4.0 * A * C;
    if (!(disc > 0.0)) return false;
    const value_type sqD = std::sqrt(disc);
    const value_type rLo = (-B - sqD) / (2.0 * A);
    const value_type rHi = (-B + sqD) / (2.0 * A);
    if (rLo > 0.0) sub.xLower[a] = std::max(sub.xLower[a], rLo);
    sub.xUpper[a] = std::min(sub.xUpper[a], rHi);
    return true;
  };

  for (Eigen::Index r = 0; r < full.nLinP; ++r) {
    const std::size_t ur = static_cast<std::size_t>(r);
    const int32_t i = full.linPIdx[ur];
    const int32_t w0 = winOf[static_cast<std::size_t>(i)];
    const int32_t w1 = winOf[static_cast<std::size_t>(i + 1)];
    if (w0 >= 0 && w1 == w0) {
      Problem& sub = subs[static_cast<std::size_t>(w0)];
      const Eigen::Index L = wins[static_cast<std::size_t>(w0)].first;
      sub.linPIdx.push_back(static_cast<int32_t>(i - L));
      sub.linPAm.push_back(full.linPAm[ur]);
      sub.linPAp.push_back(full.linPAp[ur]);
      sub.linPRhsHi.push_back(full.linPRhsHi[ur]);
      sub.linPRhsLo.push_back(full.linPRhsLo[ur]);
      sub.linPInvHi.push_back(full.linPInvHi[ur]);
      sub.linPInvLo.push_back(full.linPInvLo[ur]);
      ++sub.nLinP;
    } else if (w0 < 0 && w1 >= 0) {
      Problem& sub = subs[static_cast<std::size_t>(w1)];
      const value_type off = full.linPAm[ur] * xFixed[i];
      if (!applyLin1D(sub, 0, full.linPAp[ur], full.linPRhsHi[ur] - off) ||
          !applyLin1D(sub, 0, -full.linPAp[ur], full.linPRhsLo[ur] + off))
        return false;
    } else if (w0 >= 0 && w1 < 0) {
      Problem& sub = subs[static_cast<std::size_t>(w0)];
      const value_type off = full.linPAp[ur] * xFixed[i + 1];
      if (!applyLin1D(sub, sub.n - 1, full.linPAm[ur], full.linPRhsHi[ur] - off) ||
          !applyLin1D(sub, sub.n - 1, -full.linPAm[ur], full.linPRhsLo[ur] + off))
        return false;
    }
  }
  for (Eigen::Index r = 0; r < full.nLin1; ++r) {
    const std::size_t ur = static_cast<std::size_t>(r);
    const int32_t i = full.lin1Idx[ur];
    const int32_t w0 = winOf[static_cast<std::size_t>(i)];
    const int32_t w1 = winOf[static_cast<std::size_t>(i + 1)];
    if (w0 >= 0 && w1 == w0) {
      Problem& sub = subs[static_cast<std::size_t>(w0)];
      const Eigen::Index L = wins[static_cast<std::size_t>(w0)].first;
      sub.lin1Idx.push_back(static_cast<int32_t>(i - L));
      sub.lin1Am.push_back(full.lin1Am[ur]);
      sub.lin1Ap.push_back(full.lin1Ap[ur]);
      sub.lin1Rhs.push_back(full.lin1Rhs[ur]);
      sub.lin1Inv.push_back(full.lin1Inv[ur]);
      ++sub.nLin1;
    } else if (w0 < 0 && w1 >= 0) {
      Problem& sub = subs[static_cast<std::size_t>(w1)];
      if (!applyLin1D(sub, 0, full.lin1Ap[ur], full.lin1Rhs[ur] - full.lin1Am[ur] * xFixed[i]))
        return false;
    } else if (w0 >= 0 && w1 < 0) {
      Problem& sub = subs[static_cast<std::size_t>(w0)];
      if (!applyLin1D(sub, sub.n - 1, full.lin1Am[ur],
                      full.lin1Rhs[ur] - full.lin1Ap[ur] * xFixed[i + 1]))
        return false;
    }
  }
  for (Eigen::Index r = 0; r < full.nLin3; ++r) {
    const std::size_t ur = static_cast<std::size_t>(r);
    const int32_t i = full.lin3Idx[ur];
    const int32_t w = winOf[static_cast<std::size_t>(i)];
    if (w >= 0) {
      Problem& sub = subs[static_cast<std::size_t>(w)];
      const Eigen::Index L = wins[static_cast<std::size_t>(w)].first;
      sub.lin3Idx.push_back(static_cast<int32_t>(i - L));
      sub.lin3Am.push_back(full.lin3Am[ur]);
      sub.lin3A0.push_back(full.lin3A0[ur]);
      sub.lin3Ap.push_back(full.lin3Ap[ur]);
      sub.lin3Rhs.push_back(full.lin3Rhs[ur]);
      sub.lin3Inv.push_back(full.lin3Inv[ur]);
      ++sub.nLin3;
    } else if (i + 1 < n && winOf[static_cast<std::size_t>(i + 1)] >= 0) {
      Problem& sub = subs[static_cast<std::size_t>(winOf[static_cast<std::size_t>(i + 1)])];
      const value_type xM = (i > 0) ? xFixed[i - 1] : 0.0;
      const value_type off = full.lin3Am[ur] * xM + full.lin3A0[ur] * xFixed[i];
      if (!applyLin1D(sub, 0, full.lin3Ap[ur], full.lin3Rhs[ur] - off)) return false;
    } else if (i > 0 && winOf[static_cast<std::size_t>(i - 1)] >= 0) {
      Problem& sub = subs[static_cast<std::size_t>(winOf[static_cast<std::size_t>(i - 1)])];
      const value_type xP = (i + 1 < n) ? xFixed[i + 1] : 0.0;
      const value_type off = full.lin3A0[ur] * xFixed[i] + full.lin3Ap[ur] * xP;
      if (!applyLin1D(sub, sub.n - 1, full.lin3Am[ur], full.lin3Rhs[ur] - off)) return false;
    }
  }
  for (Eigen::Index r = 0; r < full.nQuad2; ++r) {
    const std::size_t ur = static_cast<std::size_t>(r);
    const int32_t i = full.quad2Idx[ur];
    const int32_t w0 = winOf[static_cast<std::size_t>(i)];
    const int32_t w1 = winOf[static_cast<std::size_t>(i + 1)];
    if (w0 >= 0 && w1 == w0) {
      Problem& sub = subs[static_cast<std::size_t>(w0)];
      const Eigen::Index L = wins[static_cast<std::size_t>(w0)].first;
      sub.quad2Idx.push_back(static_cast<int32_t>(i - L));
      sub.quad2Q0.push_back(full.quad2Q0[ur]);
      sub.quad2Q1.push_back(full.quad2Q1[ur]);
      sub.quad2Q2.push_back(full.quad2Q2[ur]);
      ++sub.nQuad2;
    } else if (w0 < 0 && w1 >= 0) {
      Problem& sub = subs[static_cast<std::size_t>(w1)];
      const value_type xL1 = xFixed[i];
      if (!applyQuad1D(sub, 0, full.quad2Q2[ur], 2.0 * full.quad2Q1[ur] * xL1,
                       full.quad2Q0[ur] * xL1 * xL1 - 1.0))
        return false;
    } else if (w0 >= 0 && w1 < 0) {
      Problem& sub = subs[static_cast<std::size_t>(w0)];
      const value_type xR1 = xFixed[i + 1];
      if (!applyQuad1D(sub, sub.n - 1, full.quad2Q0[ur], 2.0 * full.quad2Q1[ur] * xR1,
                       full.quad2Q2[ur] * xR1 * xR1 - 1.0))
        return false;
    }
  }
  for (Eigen::Index r = 0; r < full.nNlP; ++r) {
    const std::size_t ur = static_cast<std::size_t>(r);
    const int32_t i = full.nlPIdx[ur];
    const int32_t w = winOf[static_cast<std::size_t>(i)];
    if (w >= 0) {
      Problem& sub = subs[static_cast<std::size_t>(w)];
      const Eigen::Index L = wins[static_cast<std::size_t>(w)].first;
      sub.nlPIdx.push_back(static_cast<int32_t>(i - L));
      sub.nlPCm.push_back(full.nlPCm[ur]);
      sub.nlPC0.push_back(full.nlPC0[ur]);
      sub.nlPCp.push_back(full.nlPCp[ur]);
      sub.nlPE.push_back(full.nlPE[ur]);
      sub.nlPRhsHi.push_back(full.nlPRhsHi[ur]);
      sub.nlPRhsLo.push_back(full.nlPRhsLo[ur]);
      sub.nlPInvHi.push_back(full.nlPInvHi[ur]);
      sub.nlPInvLo.push_back(full.nlPInvLo[ur]);
      ++sub.nNlP;
    } else if (i + 1 < n && winOf[static_cast<std::size_t>(i + 1)] >= 0) {
      const value_type xL1 = xFixed[i];
      if (!(xL1 > 0.0)) return false;
      const value_type sqL1 = std::sqrt(xL1);
      const value_type xL2 = (i > 0) ? xFixed[i - 1] : 0.0;
      Problem& sub = subs[static_cast<std::size_t>(winOf[static_cast<std::size_t>(i + 1)])];
      const value_type off = full.nlPCm[ur] * xL2 + full.nlPC0[ur] * xL1 + full.nlPE[ur];
      if (!applyLin1D(sub, 0, full.nlPCp[ur], full.nlPRhsHi[ur] / sqL1 - off) ||
          !applyLin1D(sub, 0, -full.nlPCp[ur], full.nlPRhsLo[ur] / sqL1 + off))
        return false;
    } else if (i > 0 && winOf[static_cast<std::size_t>(i - 1)] >= 0) {
      const value_type xR1 = xFixed[i];
      if (!(xR1 > 0.0)) return false;
      const value_type sqR1 = std::sqrt(xR1);
      const value_type xR2 = (i + 1 < n) ? xFixed[i + 1] : 0.0;
      Problem& sub = subs[static_cast<std::size_t>(winOf[static_cast<std::size_t>(i - 1)])];
      const value_type off = full.nlPC0[ur] * xR1 + full.nlPCp[ur] * xR2 + full.nlPE[ur];
      if (!applyLin1D(sub, sub.n - 1, full.nlPCm[ur], full.nlPRhsHi[ur] / sqR1 - off) ||
          !applyLin1D(sub, sub.n - 1, -full.nlPCm[ur], full.nlPRhsLo[ur] / sqR1 + off))
        return false;
    }
  }
  for (Eigen::Index r = 0; r < full.nNl1; ++r) {
    const std::size_t ur = static_cast<std::size_t>(r);
    const int32_t i = full.nl1Idx[ur];
    const int32_t w = winOf[static_cast<std::size_t>(i)];
    if (w >= 0) {
      Problem& sub = subs[static_cast<std::size_t>(w)];
      const Eigen::Index L = wins[static_cast<std::size_t>(w)].first;
      sub.nl1Idx.push_back(static_cast<int32_t>(i - L));
      sub.nl1Cm.push_back(full.nl1Cm[ur]);
      sub.nl1C0.push_back(full.nl1C0[ur]);
      sub.nl1Cp.push_back(full.nl1Cp[ur]);
      sub.nl1E.push_back(full.nl1E[ur]);
      sub.nl1Rhs.push_back(full.nl1Rhs[ur]);
      sub.nl1Inv.push_back(full.nl1Inv[ur]);
      sub.nl1Sign.push_back(full.nl1Sign[ur]);
      ++sub.nNl1;
    } else if (i + 1 < n && winOf[static_cast<std::size_t>(i + 1)] >= 0) {
      const value_type xL1 = xFixed[i];
      if (!(xL1 > 0.0)) return false;
      const value_type sqL1 = std::sqrt(xL1);
      const value_type xL2 = (i > 0) ? xFixed[i - 1] : 0.0;
      const value_type sg = full.nl1Sign[ur];
      Problem& sub = subs[static_cast<std::size_t>(winOf[static_cast<std::size_t>(i + 1)])];
      const value_type off = sg * (full.nl1Cm[ur] * xL2 + full.nl1C0[ur] * xL1 + full.nl1E[ur]);
      if (!applyLin1D(sub, 0, sg * full.nl1Cp[ur], full.nl1Rhs[ur] / sqL1 - off)) return false;
    } else if (i > 0 && winOf[static_cast<std::size_t>(i - 1)] >= 0) {
      const value_type xR1 = xFixed[i];
      if (!(xR1 > 0.0)) return false;
      const value_type sqR1 = std::sqrt(xR1);
      const value_type xR2 = (i + 1 < n) ? xFixed[i + 1] : 0.0;
      const value_type sg = full.nl1Sign[ur];
      Problem& sub = subs[static_cast<std::size_t>(winOf[static_cast<std::size_t>(i - 1)])];
      const value_type off = sg * (full.nl1C0[ur] * xR1 + full.nl1Cp[ur] * xR2 + full.nl1E[ur]);
      if (!applyLin1D(sub, sub.n - 1, sg * full.nl1Cm[ur], full.nl1Rhs[ur] / sqR1 - off))
        return false;
    }
  }
  for (Eigen::Index r = 0; r < full.nQuad3; ++r) {
    const std::size_t ur = static_cast<std::size_t>(r);
    const int32_t i = full.quad3Idx[ur];
    const int32_t w = winOf[static_cast<std::size_t>(i)];
    if (w >= 0) {
      Problem& sub = subs[static_cast<std::size_t>(w)];
      const Eigen::Index L = wins[static_cast<std::size_t>(w)].first;
      sub.quad3Idx.push_back(static_cast<int32_t>(i - L));
      sub.quad3Qmm.push_back(full.quad3Qmm[ur]);
      sub.quad3Q00.push_back(full.quad3Q00[ur]);
      sub.quad3Qpp.push_back(full.quad3Qpp[ur]);
      sub.quad3Qm0.push_back(full.quad3Qm0[ur]);
      sub.quad3Qmp.push_back(full.quad3Qmp[ur]);
      sub.quad3Q0p.push_back(full.quad3Q0p[ur]);
      ++sub.nQuad3;
    } else if (i + 1 < n && winOf[static_cast<std::size_t>(i + 1)] >= 0) {
      const value_type xL1 = xFixed[i];
      if (!(xL1 > 0.0)) return false;
      const value_type xL2 = (i > 0) ? xFixed[i - 1] : 0.0;
      Problem& sub = subs[static_cast<std::size_t>(winOf[static_cast<std::size_t>(i + 1)])];
      const value_type A = full.quad3Qpp[ur];
      const value_type B = 2.0 * (full.quad3Qmp[ur] * xL2 + full.quad3Q0p[ur] * xL1);
      const value_type C = full.quad3Qmm[ur] * xL2 * xL2 + 2.0 * full.quad3Qm0[ur] * xL2 * xL1 +
                           full.quad3Q00[ur] * xL1 * xL1 - 1.0 / xL1;
      if (!applyQuad1D(sub, 0, A, B, C)) return false;
    } else if (i > 0 && winOf[static_cast<std::size_t>(i - 1)] >= 0) {
      const value_type xR1 = xFixed[i];
      if (!(xR1 > 0.0)) return false;
      const value_type xR2 = (i + 1 < n) ? xFixed[i + 1] : 0.0;
      Problem& sub = subs[static_cast<std::size_t>(winOf[static_cast<std::size_t>(i - 1)])];
      const value_type A = full.quad3Qmm[ur];
      const value_type B = 2.0 * (full.quad3Qm0[ur] * xR1 + full.quad3Qmp[ur] * xR2);
      const value_type C = full.quad3Q00[ur] * xR1 * xR1 + 2.0 * full.quad3Q0p[ur] * xR1 * xR2 +
                           full.quad3Qpp[ur] * xR2 * xR2 - 1.0 / xR1;
      if (!applyQuad1D(sub, sub.n - 1, A, B, C)) return false;
    }
  }
  for (const EpSample& es : full.epSamples) {
    const int32_t w0 = winOf[static_cast<std::size_t>(es.col0)];
    const int32_t w1 = winOf[static_cast<std::size_t>(es.col1)];
    const int32_t w2 = es.hasCol2 ? winOf[static_cast<std::size_t>(es.col2)] : w0;
    if (w0 != w1 || w0 != w2) return false;
    if (w0 < 0) continue;
    Problem& sub = subs[static_cast<std::size_t>(w0)];
    const Eigen::Index L = wins[static_cast<std::size_t>(w0)].first;
    EpSample loc = es;
    loc.col0 = static_cast<int32_t>(es.col0 - L);
    loc.col1 = static_cast<int32_t>(es.col1 - L);
    loc.col2 = static_cast<int32_t>(es.col2 - L);
    loc.rowBegin = sub.epRows.size();
    for (std::size_t ri = es.rowBegin; ri < es.rowEnd; ++ri) sub.epRows.push_back(full.epRows[ri]);
    loc.rowEnd = sub.epRows.size();
    sub.epSamples.push_back(loc);
    sub.nEp = static_cast<Eigen::Index>(sub.epRows.size());
  }

  for (std::size_t w = 0; w < nW; ++w) {
    const Problem& sub = subs[w];
    for (Eigen::Index a : {Eigen::Index(0), sub.n - 1}) {
      const value_type lo = std::max<value_type>(0.0, sub.xLower[a]);
      const value_type hi = sub.xUpper[a];
      if (!(hi > 0.0) || !(hi > lo + 1e-13 * std::max<value_type>(1.0, hi))) return false;
    }
  }
  return true;
}

bool PentadiagonalIPM::solvePhaseI(const Problem& prob, const Vector& xSeed, Vector& x,
                                   PhaseIInfo* info) {
  const Eigen::Index n = prob.n;
  if (n <= 0 || xSeed.size() != n) return false;

  const bool isWindow = (prob.fixedLeft > 0.0 || prob.fixedRight > 0.0);
  x = xSeed;
  if (!isWindow) {
    // Scale xSeed smoothly below xUpper so we never introduce single-node notches.
    value_type smoothScale = 1.0;
    for (Eigen::Index i = 0; i < n; ++i) {
      if (i < prob.xUpper.size() && std::isfinite(prob.xUpper[i]) && prob.xUpper[i] > 0.0 &&
          x[i] > 0.0) {
        smoothScale = std::min(smoothScale, 0.5 * prob.xUpper[i] / x[i]);
      }
    }
    x *= smoothScale;
  }
  for (Eigen::Index i = 0; i < n; ++i) {
    const value_type lo = (i < prob.xLower.size() && prob.xLower[i] > 0.0) ? prob.xLower[i] : 0.0;
    const value_type hi =
        (i < prob.xUpper.size() && std::isfinite(prob.xUpper[i])) ? prob.xUpper[i] : infty;
    if (!(x[i] > 0.0) || !std::isfinite(x[i])) x[i] = std::isfinite(hi) ? 0.5 * (lo + hi) : 1e-3;
    if (lo > 0.0 && x[i] <= lo) x[i] = std::isfinite(hi) ? (lo + 0.5 * (hi - lo)) : (1.5 * lo);
    if (std::isfinite(hi) && x[i] >= hi)
      x[i] = isWindow ? (lo + 0.95 * (hi - lo)) : (0.5 * (lo + hi));
    if (x[i] <= 0.0) x[i] = 1e-6;
  }
  // Smooth any sharp step transitions from xLower before Phase-I Gauss-Newton.
  if (!isWindow && n >= 3) {
    for (int sm = 0; sm < 4; ++sm) {
      Vector tmp = x;
      for (Eigen::Index i = 1; i + 1 < n; ++i) {
        const value_type lo =
            (i < prob.xLower.size() && prob.xLower[i] > 0.0) ? prob.xLower[i] : 0.0;
        const value_type hi =
            (i < prob.xUpper.size() && std::isfinite(prob.xUpper[i])) ? prob.xUpper[i] : infty;
        const value_type avg = 0.25 * x[i - 1] + 0.5 * x[i] + 0.25 * x[i + 1];
        tmp[i] = std::clamp(avg, lo > 0.0 ? (1.05 * lo) : value_type(1e-8),
                            std::isfinite(hi) ? (0.95 * hi) : infty);
      }
      x = std::move(tmp);
    }
  }
  // Ensure endpoint QuinticSpline samples start inside their valid discriminant domain.
  for (const EpSample& es : prob.epSamples) {
    const value_type gamLim = es.zeroA0 ? 0.60 : 0.90;
    if (es.hasCol2) {
      const value_type m0 = es.aCoeff0 - gamLim * es.xCoeff0 / es.D;
      const value_type m1 = es.aCoeff1 - gamLim * es.xCoeff1 / es.D;
      const value_type m2 = es.aCoeff2 - gamLim * es.xCoeff2 / es.D;
      const value_type excess = m0 * x[es.col0] + m1 * x[es.col1] + m2 * x[es.col2];
      if (excess > 0.0 && m2 > 0.0) {
        const value_type x2New = -(m0 * x[es.col0] + m1 * x[es.col1]) / m2;
        if (x2New > 0.0) x[es.col2] = std::min(x[es.col2], 0.95 * x2New);
      }
      continue;
    }
    if (es.col1 == es.col0 || !(es.aCoeff1 > 0.0)) continue;
    const value_type xe = es.xCoeff0 * x[es.col0] + es.xCoeff1 * x[es.col1];
    const value_type ae = es.aCoeff0 * x[es.col0] + es.aCoeff1 * x[es.col1];
    const value_type aMax = gamLim * xe / es.D;
    if (ae > aMax) {
      const value_type x1New = (aMax - es.aCoeff0 * x[es.col0]) / es.aCoeff1;
      if (x1New > 0.0) {
        x[es.col1] = std::min(x[es.col1], x1New);
      } else {
        const value_type hi0 = (es.col0 < prob.xUpper.size() && std::isfinite(prob.xUpper[es.col0]))
                                   ? prob.xUpper[es.col0]
                                   : infty;
        const value_type needX0 =
            (es.aCoeff1 * x[es.col1]) /
            std::max<value_type>(gamLim * es.xCoeff0 / es.D - es.aCoeff0, 1e-12);
        if (needX0 > x[es.col0] && needX0 < 0.95 * hi0) x[es.col0] = needX0;
      }
    }
  }

  m_chol.resize(n);
  std::vector<value_type> H(static_cast<std::size_t>(n) * 3, 0.0);
  Vector g(n), dx(n), xTrial(n), sq(n);

  constexpr value_type kMargin = 1e-4;
  constexpr int kMaxIter = 80;

  auto evalViol = [&](const Vector& xv, bool buildGH, value_type& phiOut, value_type& maxViol,
                      Eigen::Index& worstNode) -> bool {
    phiOut = 0.0;
    maxViol = 0.0;
    worstNode = 0;
    if (buildGH) {
      std::fill(H.begin(), H.end(), 0.0);
      g.setZero();
    }
    const value_type* xp = xv.data();
    for (Eigen::Index i = 0; i < n; ++i) {
      if (!(xp[i] > 0.0) || !std::isfinite(xp[i])) return false;
      sq[i] = std::sqrt(xp[i]);
    }
    auto note = [&](value_type viol, Eigen::Index node) {
      if (viol > maxViol) {
        maxViol = viol;
        worstNode = node;
      }
    };
    auto add1 = [&](Eigen::Index i, value_type cVal, value_type dcdx) {
      note(cVal, i);
      const value_type v = cVal + kMargin;
      if (v > 0.0) {
        phiOut += 0.5 * v * v;
        if (buildGH) {
          g[i] += v * dcdx;
          H[static_cast<std::size_t>(i) * 3] += dcdx * dcdx;
        }
      }
    };
    auto add2 = [&](Eigen::Index i0, Eigen::Index i1, value_type cVal, value_type g0, value_type g1,
                    Eigen::Index node) {
      note(cVal, node);
      const value_type v = cVal + kMargin;
      if (v > 0.0) {
        phiOut += 0.5 * v * v;
        if (buildGH) {
          g[i0] += v * g0;
          if (i1 != i0) g[i1] += v * g1;
          addRank1_2(H.data(), i0, i1, 1.0, g0, g1);
        }
      }
    };
    auto add3 = [&](Eigen::Index i, value_type cVal, value_type gm, value_type g0, value_type gp) {
      note(cVal, i);
      const value_type v = cVal + kMargin;
      if (v > 0.0) {
        phiOut += 0.5 * v * v;
        if (buildGH) {
          if (i > 0) g[i - 1] += v * gm;
          g[i] += v * g0;
          if (i + 1 < n) g[i + 1] += v * gp;
          addRank1_3(H.data(), i, n, 1.0, gm, g0, gp);
        }
      }
    };

    for (Eigen::Index i = 0; i < n; ++i) {
      if (i < prob.xUpper.size() && std::isfinite(prob.xUpper[i]) && prob.xUpper[i] > 0.0) {
        const value_type inv = 1.0 / prob.xUpper[i];
        add1(i, xp[i] * inv - 1.0, inv);
      }
      if (i < prob.xLower.size() && prob.xLower[i] > 0.0) {
        const value_type sc = (i < prob.xUpper.size() && std::isfinite(prob.xUpper[i]) &&
                               prob.xUpper[i] > prob.xLower[i])
                                  ? (prob.xUpper[i] - prob.xLower[i])
                                  : prob.xLower[i];
        const value_type inv = 1.0 / std::max(sc, value_type(1e-30));
        add1(i, (prob.xLower[i] - xp[i]) * inv, -inv);
      }
    }
    for (Eigen::Index r = 0; r < prob.nLinP; ++r) {
      const int32_t i = prob.linPIdx[static_cast<std::size_t>(r)];
      const value_type a0 = prob.linPAm[static_cast<std::size_t>(r)];
      const value_type a1 = prob.linPAp[static_cast<std::size_t>(r)];
      const value_type v = a0 * xp[i] + a1 * xp[i + 1];
      const value_type ih = prob.linPInvHi[static_cast<std::size_t>(r)];
      const value_type il = prob.linPInvLo[static_cast<std::size_t>(r)];
      add2(i, i + 1, (v - prob.linPRhsHi[static_cast<std::size_t>(r)]) * ih, a0 * ih, a1 * ih, i);
      add2(i, i + 1, (-v - prob.linPRhsLo[static_cast<std::size_t>(r)]) * il, -a0 * il, -a1 * il,
           i);
    }
    for (Eigen::Index r = 0; r < prob.nLin1; ++r) {
      const int32_t i = prob.lin1Idx[static_cast<std::size_t>(r)];
      const value_type a0 = prob.lin1Am[static_cast<std::size_t>(r)];
      const value_type a1 = prob.lin1Ap[static_cast<std::size_t>(r)];
      const value_type iv = prob.lin1Inv[static_cast<std::size_t>(r)];
      const value_type v = a0 * xp[i] + a1 * xp[i + 1];
      add2(i, i + 1, (v - prob.lin1Rhs[static_cast<std::size_t>(r)]) * iv, a0 * iv, a1 * iv, i);
    }
    for (Eigen::Index r = 0; r < prob.nLin3; ++r) {
      const std::size_t ur = static_cast<std::size_t>(r);
      const int32_t i = prob.lin3Idx[ur];
      const value_type am = prob.lin3Am[ur], a0 = prob.lin3A0[ur], ap = prob.lin3Ap[ur];
      const value_type iv = prob.lin3Inv[ur];
      const value_type xm = (i > 0) ? xp[i - 1] : prob.fixedLeft;
      const value_type xpp = (i + 1 < n) ? xp[i + 1] : prob.fixedRight;
      const value_type v = am * xm + a0 * xp[i] + ap * xpp;
      add3(i, (v - prob.lin3Rhs[ur]) * iv, am * iv, a0 * iv, ap * iv);
    }
    for (Eigen::Index r = 0; r < prob.nQuad2; ++r) {
      const int32_t i = prob.quad2Idx[static_cast<std::size_t>(r)];
      const value_type q0 = prob.quad2Q0[static_cast<std::size_t>(r)];
      const value_type q1 = prob.quad2Q1[static_cast<std::size_t>(r)];
      const value_type q2 = prob.quad2Q2[static_cast<std::size_t>(r)];
      const value_type x0 = xp[i], x1 = xp[i + 1];
      const value_type val = q0 * x0 * x0 + 2.0 * q1 * x0 * x1 + q2 * x1 * x1;
      add2(i, i + 1, val - 1.0, 2.0 * (q0 * x0 + q1 * x1), 2.0 * (q1 * x0 + q2 * x1), i);
    }
    for (Eigen::Index r = 0; r < prob.nNlP; ++r) {
      const int32_t i = prob.nlPIdx[static_cast<std::size_t>(r)];
      const value_type cm = prob.nlPCm[static_cast<std::size_t>(r)];
      const value_type c0 = prob.nlPC0[static_cast<std::size_t>(r)];
      const value_type cp = prob.nlPCp[static_cast<std::size_t>(r)];
      const value_type e = prob.nlPE[static_cast<std::size_t>(r)];
      const value_type xm = (i > 0) ? xp[i - 1] : prob.fixedLeft;
      const value_type xpp = (i + 1 < n) ? xp[i + 1] : prob.fixedRight;
      const value_type psi = cm * xm + c0 * xp[i] + cp * xpp + e;
      const value_type F = sq[i] * psi;
      const value_type gm = sq[i] * cm;
      const value_type g0 = 0.5 * psi / sq[i] + sq[i] * c0;
      const value_type gp = sq[i] * cp;
      const value_type ih = prob.nlPInvHi[static_cast<std::size_t>(r)];
      const value_type il = prob.nlPInvLo[static_cast<std::size_t>(r)];
      add3(i, (F - prob.nlPRhsHi[static_cast<std::size_t>(r)]) * ih, gm * ih, g0 * ih, gp * ih);
      add3(i, (-F - prob.nlPRhsLo[static_cast<std::size_t>(r)]) * il, -gm * il, -g0 * il, -gp * il);
    }
    for (Eigen::Index r = 0; r < prob.nNl1; ++r) {
      const int32_t i = prob.nl1Idx[static_cast<std::size_t>(r)];
      const value_type cm = prob.nl1Cm[static_cast<std::size_t>(r)];
      const value_type c0 = prob.nl1C0[static_cast<std::size_t>(r)];
      const value_type cp = prob.nl1Cp[static_cast<std::size_t>(r)];
      const value_type e = prob.nl1E[static_cast<std::size_t>(r)];
      const value_type xm = (i > 0) ? xp[i - 1] : prob.fixedLeft;
      const value_type xpp = (i + 1 < n) ? xp[i + 1] : prob.fixedRight;
      const value_type psi = cm * xm + c0 * xp[i] + cp * xpp + e;
      const value_type F = sq[i] * psi;
      const value_type gm = sq[i] * cm;
      const value_type g0 = 0.5 * psi / sq[i] + sq[i] * c0;
      const value_type gp = sq[i] * cp;
      const value_type w1 =
          prob.nl1Sign[static_cast<std::size_t>(r)] * prob.nl1Inv[static_cast<std::size_t>(r)];
      add3(i,
           (prob.nl1Sign[static_cast<std::size_t>(r)] * F -
            prob.nl1Rhs[static_cast<std::size_t>(r)]) *
               prob.nl1Inv[static_cast<std::size_t>(r)],
           w1 * gm, w1 * g0, w1 * gp);
    }
    for (Eigen::Index r = 0; r < prob.nQuad3; ++r) {
      const int32_t i = prob.quad3Idx[static_cast<std::size_t>(r)];
      const value_type qmm = prob.quad3Qmm[static_cast<std::size_t>(r)];
      const value_type q00 = prob.quad3Q00[static_cast<std::size_t>(r)];
      const value_type qpp = prob.quad3Qpp[static_cast<std::size_t>(r)];
      const value_type qm0 = prob.quad3Qm0[static_cast<std::size_t>(r)];
      const value_type qmp = prob.quad3Qmp[static_cast<std::size_t>(r)];
      const value_type q0p = prob.quad3Q0p[static_cast<std::size_t>(r)];
      const value_type xm = (i > 0) ? xp[i - 1] : prob.fixedLeft;
      const value_type x0 = xp[i];
      const value_type xpp = (i + 1 < n) ? xp[i + 1] : prob.fixedRight;
      const value_type dQm = 2.0 * (qmm * xm + qm0 * x0 + qmp * xpp);
      const value_type dQ0 = 2.0 * (qm0 * xm + q00 * x0 + q0p * xpp);
      const value_type dQp = 2.0 * (qmp * xm + q0p * x0 + qpp * xpp);
      const value_type Q = 0.5 * (dQm * xm + dQ0 * x0 + dQp * xpp);
      add3(i, x0 * Q - 1.0, x0 * dQm, x0 * dQ0 + Q, x0 * dQp);
    }
    for (const EpSample& es : prob.epSamples) {
      value_type xe = es.xCoeff0 * xp[es.col0] + es.xCoeff1 * xp[es.col1];
      value_type ae = es.aCoeff0 * xp[es.col0] + es.aCoeff1 * xp[es.col1];
      if (es.hasCol2) {
        xe += es.xCoeff2 * xp[es.col2];
        ae += es.aCoeff2 * xp[es.col2];
      }
      const value_type discCoeff = es.zeroA0 ? 0.25 : (5.0 / 12.0);
      const value_type disc = discCoeff * xe - (ae * es.D) / 3.0;
      if (!(disc > 1e-12 * xe)) {
        // Penalize invalid endpoint discriminant smoothly instead of aborting Phase-I.
        const value_type scale = 1.0 / std::max<value_type>(discCoeff * xe, 1e-12);
        const value_type cVal = ((ae * es.D) / 3.0 - 0.95 * discCoeff * xe) * scale;
        const value_type g0 = ((es.aCoeff0 * es.D) / 3.0 - 0.95 * discCoeff * es.xCoeff0) * scale;
        const value_type g1 = ((es.aCoeff1 * es.D) / 3.0 - 0.95 * discCoeff * es.xCoeff1) * scale;
        if (es.hasCol2) {
          const value_type g2 = ((es.aCoeff2 * es.D) / 3.0 - 0.95 * discCoeff * es.xCoeff2) * scale;
          const value_type gm = (es.col0 < es.col1) ? g0 : g2;
          const value_type gp = (es.col0 < es.col1) ? g2 : g0;
          add3(es.col1, cVal + 1.0, gm, g1, gp);
        } else {
          add2(es.col0, es.col1, cVal + 1.0, g0, g1, es.isStart ? -1 : -2);
        }
        continue;
      }
      const EndpointKinematics ek =
          PentadiagonalIPM::evalEndpointQuintic(es.D, es.theta, xe, ae, es.zeroA0);
      if (!ek.valid) return false;
      for (std::size_t ri = es.rowBegin; ri < es.rowEnd; ++ri) {
        const EpRow& ep = prob.epRows[ri];
        const value_type cVal = PentadiagonalIPM::evalEndpointRowValue(ep, ek) - ep.rhs;
        value_type dcdx = 0.0, dcda = 0.0;
        PentadiagonalIPM::evalEndpointRowGrad(ep, ek, dcdx, dcda);
        const value_type g0 = dcdx * es.xCoeff0 + dcda * es.aCoeff0;
        const value_type g1 = dcdx * es.xCoeff1 + dcda * es.aCoeff1;
        if (es.hasCol2) {
          const value_type g2 = dcdx * es.xCoeff2 + dcda * es.aCoeff2;
          const value_type gm = (es.col0 < es.col1) ? g0 : g2;
          const value_type gp = (es.col0 < es.col1) ? g2 : g0;
          add3(es.col1, cVal, gm, g1, gp);
        } else {
          add2(es.col0, es.col1, cVal, g0, g1, es.isStart ? -1 : -2);
        }
      }
    }
    return std::isfinite(phiOut);
  };

  value_type phi = 0.0, maxViol = infty;
  Eigen::Index worstNode = 0;
  for (int iter = 0; iter < kMaxIter; ++iter) {
    if (!evalViol(x, true, phi, maxViol, worstNode)) break;
    if (maxViol < -1e-9) {
      if (info) info->worstNode = worstNode;
      return true;
    }
    if (phi <= 0.0) {
      if (info) info->worstNode = worstNode;
      return maxViol < 0.0;
    }
    if (!m_chol.computeScaling(H, /*allowZeroDiag=*/true)) break;
    bool solved = false;
    for (value_type reg = 1e-6; reg <= 1e4; reg *= 10.0) {
      m_chol.loadScaled(H, reg, true);
      if (m_chol.factorize(1e-14)) {
        dx = -g;
        m_chol.solveScaledInPlace(dx);
        solved = true;
        break;
      }
    }
    if (!solved) break;
    const value_type gdot = g.dot(dx);
    if (!(gdot < 0.0) || !std::isfinite(gdot)) break;
    value_type a = 1.0;
    for (Eigen::Index i = 0; i < n; ++i)
      if (dx[i] < 0.0) a = std::min(a, -0.95 * x[i] / dx[i]);
    bool accepted = false;
    for (int bt = 0; bt < 35 && a >= 1e-12; ++bt) {
      xTrial.noalias() = x + a * dx;
      value_type phiT = 0.0, mvT = 0.0;
      Eigen::Index wnT = 0;
      if (evalViol(xTrial, false, phiT, mvT, wnT) && phiT <= phi + 1e-4 * a * gdot) {
        x = xTrial;
        accepted = true;
        break;
      }
      a *= 0.5;
    }
    if (!accepted) break;
  }

  Workspace ws(prob);
  const bool ok = ws.evalState(x, ws.cur());
  if (info) info->worstNode = worstNode;
  return ok;
}

}  // namespace solver
}  // namespace vegam
