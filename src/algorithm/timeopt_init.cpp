// Strictly feasible initialization, local speed capping, and Phase-I feasibility IPM for
// TimeOptCore.

#include "algorithm/timeopt_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace vegam {
namespace algorithm {
namespace {

using solver::BandedIPM;
using timeopt_detail::dot4;

void smoothLogProfile(Vector& lv, int passes) {
  const Eigen::Index nFree = lv.size();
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
}

void capCubicScale(value_type c3, value_type c1, value_type rhs, Eigen::Index colStart, Vector& cap,
                   bool& anyCap) {
  if (!(rhs > 0.0) || !(c3 + c1 > rhs)) return;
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
  for (int d = 0; d < 4; ++d) cap[colStart + d] = std::min(cap[colStart + d], f);
  anyCap = true;
}

}  // namespace

bool TimeOptCore::hasNonPositiveRhs(const Problem& prob) {
  for (Eigen::Index i = 0; i < prob.nLinP; ++i) {
    const std::size_t ui = static_cast<std::size_t>(i);
    if (prob.linPRhsHi[ui] < 0.0 || prob.linPRhsLo[ui] < 0.0) return true;
  }
  for (Eigen::Index i = 0; i < prob.nLin1; ++i)
    if (prob.lin1Rhs[static_cast<std::size_t>(i)] < 0.0) return true;
  for (Eigen::Index i = 0; i < prob.nNlP; ++i) {
    const std::size_t ui = static_cast<std::size_t>(i);
    if (prob.nlPRhsHi[ui] <= 0.0 || prob.nlPRhsLo[ui] <= 0.0) return true;
  }
  for (Eigen::Index i = 0; i < prob.nNl1; ++i)
    if (prob.nl1Rhs[static_cast<std::size_t>(i)] <= 0.0) return true;
  for (const EndpointRow& ep : prob.epRows)
    if (ep.rhs <= 0.0) return true;
  return false;
}

value_type TimeOptCore::quickObjective(const Problem& prob, const Vector& rc) {
  value_type f = 0.0;
  for (const ObjSample& os : prob.obj) {
    const value_type x = dot4(os.b.data(), rc.data() + os.span);
    if (!(x > 0.0)) return infty;
    f += os.w / std::sqrt(x);
  }
  return f;
}

value_type TimeOptCore::maxFeasibleScale(const Problem& prob, const Vector& seed) {
  const Eigen::Index nFree = prob.nFree;
  value_type alphaMax = infty;
  for (Eigen::Index j = 0; j < nFree; ++j)
    if (seed[j] > 0.0 && std::isfinite(prob.rUpper[j]))
      alphaMax = std::min(alphaMax, prob.rUpper[j] / seed[j]);

  for (Eigen::Index row = 0; row < prob.nLinP; ++row) {
    const std::size_t ur = static_cast<std::size_t>(row);
    const value_type* rs = seed.data() + prob.linPCol[ur];
    const value_type a0 = prob.linPA[0][ur], a1 = prob.linPA[1][ur], a2 = prob.linPA[2][ur],
                     a3 = prob.linPA[3][ur];
    const value_type val = a0 * rs[0] + a1 * rs[1] + a2 * rs[2] + a3 * rs[3];
    const value_type rhsHi = prob.linPRhsHi[ur], rhsLo = prob.linPRhsLo[ur];
    if (rhsHi <= 0.0 || rhsLo <= 0.0) {
      const value_type absDot =
          std::abs(a0 * rs[0]) + std::abs(a1 * rs[1]) + std::abs(a2 * rs[2]) + std::abs(a3 * rs[3]);
      const value_type tol = 1e-12 * absDot;
      if (rhsHi <= 0.0 && !(val < -tol)) return 0.0;
      if (rhsLo <= 0.0 && !(-val < -tol)) return 0.0;
    }
    if (rhsHi > 0.0 && val > 0.0) alphaMax = std::min(alphaMax, rhsHi / val);
    if (rhsLo > 0.0 && val < 0.0) alphaMax = std::min(alphaMax, rhsLo / (-val));
  }
  for (Eigen::Index row = 0; row < prob.nLin1; ++row) {
    const std::size_t ur = static_cast<std::size_t>(row);
    const value_type* rs = seed.data() + prob.lin1Col[ur];
    const value_type a0 = prob.lin1A[0][ur], a1 = prob.lin1A[1][ur], a2 = prob.lin1A[2][ur],
                     a3 = prob.lin1A[3][ur];
    const value_type val = a0 * rs[0] + a1 * rs[1] + a2 * rs[2] + a3 * rs[3];
    const value_type rhs = prob.lin1Rhs[ur];
    if (rhs <= 0.0) {
      const value_type absDot =
          std::abs(a0 * rs[0]) + std::abs(a1 * rs[1]) + std::abs(a2 * rs[2]) + std::abs(a3 * rs[3]);
      if (!(val < -1e-12 * absDot)) return 0.0;
    } else if (val > 0.0) {
      alphaMax = std::min(alphaMax, rhs / val);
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
    std::vector<value_type> smpSi(static_cast<std::size_t>(prob.nNlSmp));
    for (Eigen::Index s = 0; s < prob.nNlSmp; ++s) {
      const std::size_t us = static_cast<std::size_t>(s);
      const value_type* rs = seed.data() + prob.nlSmpCol[us];
      const value_type xi = prob.nlSmpB[0][us] * rs[0] + prob.nlSmpB[1][us] * rs[1] +
                            prob.nlSmpB[2][us] * rs[2] + prob.nlSmpB[3][us] * rs[3];
      if (!(xi > 0.0)) return 0.0;
      smpSi[us] = std::sqrt(xi);
    }
    for (Eigen::Index row = 0; row < prob.nNlP; ++row) {
      const std::size_t ur = static_cast<std::size_t>(row);
      const value_type* rs = seed.data() + prob.nlPCol[ur];
      const value_type pDot = prob.nlPP[0][ur] * rs[0] + prob.nlPP[1][ur] * rs[1] +
                              prob.nlPP[2][ur] * rs[2] + prob.nlPP[3][ur] * rs[3];
      const value_type si = smpSi[static_cast<std::size_t>(prob.nlPSmp[ur])];
      const value_type c3 = pDot * si, c1 = prob.nlPE[ur] * si;
      boundCubicAlpha(c3, c1, prob.nlPRhsHi[ur]);
      boundCubicAlpha(-c3, -c1, prob.nlPRhsLo[ur]);
    }
    for (Eigen::Index row = 0; row < prob.nNl1; ++row) {
      const std::size_t ur = static_cast<std::size_t>(row);
      const value_type* rs = seed.data() + prob.nl1Col[ur];
      const value_type pDot = prob.nl1P[0][ur] * rs[0] + prob.nl1P[1][ur] * rs[1] +
                              prob.nl1P[2][ur] * rs[2] + prob.nl1P[3][ur] * rs[3];
      const value_type si = smpSi[static_cast<std::size_t>(prob.nl1Smp[ur])];
      const value_type sgn = prob.nl1Sign[ur];
      boundCubicAlpha(sgn * pDot * si, sgn * prob.nl1E[ur] * si, prob.nl1Rhs[ur]);
    }
  }
  for (const EndpointSample& es : prob.epSamples) {
    const value_type* rs = seed.data() + es.colStart;
    const value_type x = dot4(es.bx.data(), rs);
    const value_type a = dot4(es.ba.data(), rs);
    const BandedIPM::EndpointKinematics ek =
        BandedIPM::evalEndpointQuintic(es.D, es.theta, x, a, es.zeroA0);
    if (!ek.valid) return 0.0;
    for (std::size_t idx = es.rowBegin; idx < es.rowEnd; ++idx) {
      const EndpointRow& ep = prob.epRows[idx];
      if (!(ep.rhs > 0.0)) return 0.0;
      if (ep.isSecondOrder) {
        const value_type val = ep.Fa * ek.sdd + ep.Fb * ek.sd * ek.sd;
        if (val > 0.0) alphaMax = std::min(alphaMax, ep.rhs / val);
      } else {
        const value_type c3 =
            ep.Fa * ek.sddd + ep.Fb * ek.sd * ek.sdd + ep.Fc * ek.sd * ek.sd * ek.sd;
        const value_type c1 = ep.Fe * ek.sd;
        boundCubicAlpha(c3, c1, ep.rhs);
      }
    }
  }
  if (std::isfinite(alpha32Max)) alphaMax = std::min(alphaMax, std::cbrt(alpha32Max * alpha32Max));
  return alphaMax;
}

void TimeOptCore::applyLocalCapping(const Problem& prob, Vector& prof, int maxPasses,
                                    int smoothPasses) {
  const Eigen::Index nFree = prob.nFree;
  std::vector<value_type> smpSi(static_cast<std::size_t>(prob.nNlSmp));
  for (int lc = 0; lc < maxPasses; ++lc) {
    Vector cap = Vector::Ones(nFree);
    bool anyCap = false;
    for (Eigen::Index j = 0; j < nFree; ++j) {
      if (std::isfinite(prob.rUpper[j]) && prof[j] > 0.98 * prob.rUpper[j]) {
        cap[j] = std::min(cap[j], std::max<value_type>(1e-6, 0.95 * prob.rUpper[j] / prof[j]));
        anyCap = true;
      }
    }
    for (Eigen::Index row = 0; row < prob.nLinP; ++row) {
      const std::size_t ur = static_cast<std::size_t>(row);
      const Eigen::Index c = prob.linPCol[ur];
      const value_type* rs = prof.data() + c;
      const value_type val = prob.linPA[0][ur] * rs[0] + prob.linPA[1][ur] * rs[1] +
                             prob.linPA[2][ur] * rs[2] + prob.linPA[3][ur] * rs[3];
      const value_type rhsHi = prob.linPRhsHi[ur], rhsLo = prob.linPRhsLo[ur];
      if (rhsHi > 0.0 && val > rhsHi) {
        const value_type f = std::max<value_type>(1e-6, 0.85 * rhsHi / val);
        for (int d = 0; d < 4; ++d) cap[c + d] = std::min(cap[c + d], f);
        anyCap = true;
      } else if (rhsLo > 0.0 && -val > rhsLo) {
        const value_type f = std::max<value_type>(1e-6, 0.85 * rhsLo / (-val));
        for (int d = 0; d < 4; ++d) cap[c + d] = std::min(cap[c + d], f);
        anyCap = true;
      }
    }
    for (Eigen::Index row = 0; row < prob.nLin1; ++row) {
      const std::size_t ur = static_cast<std::size_t>(row);
      const value_type rhs = prob.lin1Rhs[ur];
      if (!(rhs > 0.0)) continue;
      const Eigen::Index c = prob.lin1Col[ur];
      const value_type* rs = prof.data() + c;
      const value_type val = prob.lin1A[0][ur] * rs[0] + prob.lin1A[1][ur] * rs[1] +
                             prob.lin1A[2][ur] * rs[2] + prob.lin1A[3][ur] * rs[3];
      if (val > rhs) {
        const value_type f = std::max<value_type>(1e-6, 0.85 * rhs / val);
        for (int d = 0; d < 4; ++d) cap[c + d] = std::min(cap[c + d], f);
        anyCap = true;
      }
    }
    if (prob.nNlSmp > 0) {
      for (Eigen::Index s = 0; s < prob.nNlSmp; ++s) {
        const std::size_t us = static_cast<std::size_t>(s);
        const value_type* rs = prof.data() + prob.nlSmpCol[us];
        const value_type xi = prob.nlSmpB[0][us] * rs[0] + prob.nlSmpB[1][us] * rs[1] +
                              prob.nlSmpB[2][us] * rs[2] + prob.nlSmpB[3][us] * rs[3];
        smpSi[us] = xi > 0.0 ? std::sqrt(xi) : 0.0;
      }
      for (Eigen::Index row = 0; row < prob.nNlP; ++row) {
        const std::size_t ur = static_cast<std::size_t>(row);
        const value_type si = smpSi[static_cast<std::size_t>(prob.nlPSmp[ur])];
        if (!(si > 0.0)) continue;
        const Eigen::Index c = prob.nlPCol[ur];
        const value_type* rs = prof.data() + c;
        const value_type pDot = prob.nlPP[0][ur] * rs[0] + prob.nlPP[1][ur] * rs[1] +
                                prob.nlPP[2][ur] * rs[2] + prob.nlPP[3][ur] * rs[3];
        const value_type eVal = prob.nlPE[ur] * si;
        capCubicScale(pDot * si, eVal, prob.nlPRhsHi[ur], c, cap, anyCap);
        capCubicScale(-pDot * si, -eVal, prob.nlPRhsLo[ur], c, cap, anyCap);
      }
      for (Eigen::Index row = 0; row < prob.nNl1; ++row) {
        const std::size_t ur = static_cast<std::size_t>(row);
        const value_type si = smpSi[static_cast<std::size_t>(prob.nl1Smp[ur])];
        if (!(si > 0.0)) continue;
        const Eigen::Index c = prob.nl1Col[ur];
        const value_type* rs = prof.data() + c;
        const value_type pDot = prob.nl1P[0][ur] * rs[0] + prob.nl1P[1][ur] * rs[1] +
                                prob.nl1P[2][ur] * rs[2] + prob.nl1P[3][ur] * rs[3];
        const value_type sgn = prob.nl1Sign[ur];
        capCubicScale(sgn * pDot * si, sgn * prob.nl1E[ur] * si, prob.nl1Rhs[ur], c, cap, anyCap);
      }
    }
    for (const EndpointSample& es : prob.epSamples) {
      const value_type* rs = prof.data() + es.colStart;
      const value_type x = dot4(es.bx.data(), rs);
      const value_type a = dot4(es.ba.data(), rs);
      const BandedIPM::EndpointKinematics ek =
          BandedIPM::evalEndpointQuintic(es.D, es.theta, x, a, es.zeroA0);
      if (!ek.valid) continue;
      for (std::size_t idx = es.rowBegin; idx < es.rowEnd; ++idx) {
        const EndpointRow& ep = prob.epRows[idx];
        if (!(ep.rhs > 0.0)) continue;
        if (ep.isSecondOrder) {
          const value_type val = ep.Fa * ek.sdd + ep.Fb * ek.sd * ek.sd;
          if (val > ep.rhs) {
            const value_type f = std::max<value_type>(1e-6, 0.85 * ep.rhs / val);
            for (int d = 0; d < 4; ++d) cap[es.colStart + d] = std::min(cap[es.colStart + d], f);
            anyCap = true;
          }
        } else {
          const value_type c3 =
              ep.Fa * ek.sddd + ep.Fb * ek.sd * ek.sdd + ep.Fc * ek.sd * ek.sd * ek.sd;
          capCubicScale(c3, ep.Fe * ek.sd, ep.rhs, es.colStart, cap, anyCap);
        }
      }
    }
    if (!anyCap) break;
    Vector logCap(nFree);
    for (Eigen::Index j = 0; j < nFree; ++j) logCap[j] = std::log(cap[j]);
    smoothLogProfile(logCap, smoothPasses);
    for (Eigen::Index j = 0; j < nFree; ++j) prof[j] *= std::exp(logCap[j]);
  }
}

bool TimeOptCore::solvePhaseIFeasible(const Problem& prob, const Vector& rSeed, Vector& r,
                                      value_type& failPos) {
  BandedIPM::PhaseIInfo info;
  const bool ok = m_ipm.solvePhaseI(prob, rSeed, r, &info);
  if (info.worstGroup == -2)
    failPos = m_data.gridpoints[m_N];
  else if (info.worstGroup >= 0)
    failPos = m_data.gridpoints[std::min<Eigen::Index>(info.worstGroup + 1, m_N)];
  else
    failPos = m_data.gridpoints[0];
  return ok;
}

bool TimeOptCore::findInitialFeasible(const Problem& prob, Vector& r, value_type& failPos,
                                      bool& closeStart) {
  closeStart = false;
  failPos = m_data.gridpoints[0];
  const Eigen::Index nFree = prob.nFree;

  // Smooth positive seed profile using Greville abscissae: g(u) = (4 u (1 - u))^1.15 gives
  // x(0)=x(1)=0 and strictly interior endpoint slope a_1 / (x_1 / d_0) ~ 0.575 in (0, 2/3).
  Vector rSeed(nFree);
  for (Eigen::Index j = 0; j < nFree; ++j) {
    const value_type u =
        std::clamp(prob.spline.greville(j + 1), value_type(1e-15), value_type(1.0 - 1e-15));
    const value_type arch = 4.0 * u * (1.0 - u);
    rSeed[j] = std::pow(std::max(arch, value_type(1e-300)), 1.15);
  }

  if (!hasNonPositiveRhs(prob)) {
    // Prefer warm start from previous enforcement solve if on the same grid and feasible.
    if (m_solveIndex > 0 && m_prevNFree == nFree && m_prevR.size() == nFree) {
      Vector warm = m_prevR * (m_prevXRef / prob.xRef);
      const value_type aWarm = maxFeasibleScale(prob, warm);
      if (std::isfinite(aWarm) && aWarm > 0.0) {
        r = warm * std::min<value_type>(0.85 * aWarm, 0.99);
        closeStart = true;
        return true;
      }
    }

    Vector bestInit;
    value_type bestInitF = infty;
    bool bestIsClose = false;

    // 1. Try 2nd-order forward-backward sweep profile (with local capping for 3rd-order/midpoints).
    if (prob.rSweep.size() == nFree && nFree >= 4) {
      Vector sw = prob.rSweep;
      if (nFree >= 8) applyLocalCapping(prob, sw, 3, 2);
      const value_type aSw = maxFeasibleScale(prob, sw);
      if (std::isfinite(aSw) && aSw > 0.0) {
        bestInit = sw * std::min<value_type>(0.85 * aSw, 0.96);
        bestInitF = quickObjective(prob, bestInit);
        bestIsClose = (aSw >= 0.35);
      }
    }

    // 2. Fallback to scaled arch seed if sweep start is not close.
    if (!bestIsClose) {
      const value_type aSeed = maxFeasibleScale(prob, rSeed);
      if (std::isfinite(aSeed) && aSeed > 0.0) {
        Vector cand = rSeed * (0.5 * aSeed);
        const value_type candF = quickObjective(prob, cand);
        if (candF < bestInitF) {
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

  return solvePhaseIFeasible(prob, rSeed, r, failPos);
}

}  // namespace algorithm
}  // namespace vegam
