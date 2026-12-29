// Third-order nonlinear constraint construction, SoA packing, and endpoint QuinticSpline
// constraints for TimeOptCore.

#include "algorithm/timeopt_internal.hpp"

#include "algorithm/limit_steps.hpp"
#include "algorithm/tool_curve.hpp"
#include "algorithm/torque_curve.hpp"
#include "constraint/bounds_helpers.hpp"
#include "constraint/raw_params.hpp"
#include "exact_type.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
#include <vegam/constraint/joint_acceleration.hpp>
#include <vegam/constraint/joint_jerk.hpp>
#include <vegam/constraint/joint_velocity.hpp>

namespace vegam {
namespace algorithm {
namespace {

using timeopt_detail::Bounds2D;
using timeopt_detail::combineBasis3rd;
using timeopt_detail::forEachToolCurveAccPair;
using timeopt_detail::forEachToolCurveJerkPair;
using timeopt_detail::forEachTorqueCurvePair;
using timeopt_detail::forEachTorqueRatePair;
using timeopt_detail::interpXHi;
using timeopt_detail::kSampleSpacing;
using timeopt_detail::kUBoundInactive;
using timeopt_detail::tightenToolCurveVelocityBound;

template <class LimitScaleFn>
void clampJointJerkLimits(const LinearConstraintPtrs& constraints,
                          const std::vector<std::size_t>& jerkIds, Eigen::Index dof, value_type s,
                          value_type modelTight, LimitScaleFn&& limitScaleAt, Vector& jLo,
                          Vector& jHi, Vector& tmpLo, Vector& tmpHi) {
  jLo.setConstant(-infty);
  jHi.setConstant(infty);
  for (std::size_t c : jerkIds) {
    const auto& jc = static_cast<const constraint::JointJerk&>(*constraints[c]);
    const value_type kappa = limitScaleAt(c) * modelTight;
    jc.limitsInto(s, tmpLo, tmpHi);
    for (Eigen::Index j = 0; j < dof; ++j) {
      jLo[j] = std::max(jLo[j], tmpLo[j] < 0 ? kappa * tmpLo[j] : tmpLo[j]);
      jHi[j] = std::min(jHi[j], tmpHi[j] > 0 ? kappa * tmpHi[j] : tmpHi[j]);
    }
  }
}

bool thirdOrderVectorsDiffer(const Vector& a, const Vector& b) {
  if (a.size() != b.size()) return true;
  for (Eigen::Index r = 0; r < a.size(); ++r) {
    if (a[r] == b[r]) continue;
    if (!std::isfinite(a[r]) || !std::isfinite(b[r])) return true;
    const value_type scale = std::max({std::abs(a[r]), std::abs(b[r]), value_type(1.0)});
    if (std::abs(a[r] - b[r]) > 1e-10 * scale) return true;
  }
  return false;
}

}  // namespace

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
  value_type& failPos = ctx.failPos;
  auto& stagedSamples = ctx.stagedSamples;
  auto& stagedPairs = ctx.stagedPairs;
  auto& stagedOnes = ctx.stagedOnes;
  Vector& jLo = ctx.jLo;
  Vector& jHi = ctx.jHi;
  auto& jerkOrder = ctx.jerkOrder;
  auto& jerkCerts = ctx.jerkCerts;
  auto& jerkScore = ctx.jerkScore;
  const auto& boundsVec = fromMidBounds ? ctx.midBounds : ctx.gridBounds;
  const Bounds2D b2 = boundsIdx < boundsVec.size() ? boundsVec[boundsIdx] : Bounds2D{};
  auto sideLimitScale = [&](std::size_t c) {
    return sideFlag == 0   ? limitScale(c, k)
           : sideFlag == 1 ? limitScale(c, k + 1)
                           : std::min(limitScale(c, k), limitScale(c, k + 1));
  };

  const std::size_t pairBegin = stagedPairs.size();
  const std::size_t oneBegin = stagedOnes.size();

  // 1. JointJerk constraints with exact 3D dominated-joint pruning certified against dominant
  //    joints and 2D (M0, M1) bounds.
  if (!m_jointJerkConstraints.empty()) {
    clampJointJerkLimits(m_constraints, m_jointJerkConstraints, dof, s, modelTight, sideLimitScale,
                         jLo, jHi, ctx.jtLo, ctx.jtHi);

    const bool canPrune3D = std::isfinite(b2.M0) && std::isfinite(b2.M1);
    jerkOrder.clear();
    jerkCerts.clear();
    for (Eigen::Index j = 0; j < dof; ++j) {
      const bool straddling =
          std::isfinite(jLo[j]) && std::isfinite(jHi[j]) && jLo[j] < 0.0 && jHi[j] > 0.0;
      if (!canPrune3D || !straddling) {
        const auto p = combineBasis3rd(dq[j], 3.0 * ddq[j], dddq[j], xRef32, b, db, ddb);
        if (!ctx.pushNlPair(p, 0.0, jHi[j], std::isfinite(jHi[j]), -jLo[j], std::isfinite(jLo[j]),
                            s))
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
          const auto p = combineBasis3rd(q1, 3.0 * q2, q3, xRef32, b, db, ddb);
          if (!ctx.pushNlPair(p, 0.0, jHi[j], needHi, -jLo[j], needLo, s)) return false;
        }
        if (needHi && needLo && q1 != 0.0) jerkCerts.push_back(j);
      }
    }
  }

  // 2. Surrogate-backed general third-order constraints (TorqueCurve rate, ToolCurve jerk).
  for (std::size_t c : m_generalThirdOrderConstraints) {
    const value_type kappa = sideLimitScale(c) * modelTight;
    if (onTorqueRate(c)) {
      if (!forEachTorqueRatePair(*m_torqueCurve, k, s - g[k], kappa,
                                 [&](value_type fa, value_type fb, value_type fc, value_type fe,
                                     value_type rhsHi, bool hasHi, value_type rhsLo, bool hasLo) {
                                   const auto p = combineBasis3rd(fa, fb, fc, xRef32, b, db, ddb);
                                   return ctx.pushNlPair(p, fe * xRef12, rhsHi, hasHi, rhsLo, hasLo,
                                                         s);
                                 }))
        return false;
    } else if (onToolCurve(c)) {
      if (!forEachToolCurveJerkPair(
              *m_toolCurves->find(c), m_toolCurves->isBox(c), k, s, s - g[k], kappa,
              [&](value_type fa, value_type fb, value_type fc, value_type rhsHi, bool hasHi,
                  value_type rhsLo, bool hasLo) {
                const auto p = combineBasis3rd(fa, fb, fc, xRef32, b, db, ddb);
                return ctx.pushNlPair(p, 0.0, rhsHi, hasHi, rhsLo, hasLo, s);
              }))
        return false;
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
          const auto p = combineBasis3rd(fa, fb, fc, xRef32, b, db, ddb);
          if (!ctx.pushNlPair(p, fe * xRef12, rhsHi, hasHi, rhsLo, hasLo, s)) return false;
        }
      } else {
        for (Eigen::Index r = 0; r < nr; ++r) {
          value_type fa = 0, fb = 0, fc = 0, fe = 0, rhs = infty;
          bool hasHi = false;
          if (!evalRow(r, fa, fb, fc, fe, rhs, hasHi)) return false;
          if (!hasHi) continue;
          const auto p = combineBasis3rd(fa, fb, fc, xRef32, b, db, ddb);
          if (!ctx.pushNlPair(p, fe * xRef12, rhs, true, infty, false, s)) return false;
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
  const std::size_t numGroups = static_cast<std::size_t>(ctx.nFree - 3);
  const auto& stagedSamples = ctx.stagedSamples;
  const auto& stagedPairs = ctx.stagedPairs;
  const auto& stagedOnes = ctx.stagedOnes;

  prob.nNlSmp = static_cast<Eigen::Index>(stagedSamples.size());
  prob.nNlP = static_cast<Eigen::Index>(stagedPairs.size());
  prob.nNl1 = static_cast<Eigen::Index>(stagedOnes.size());

  std::vector<Eigen::Index> smpCur(numGroups, 0), pCur(numGroups, 0), oCur(numGroups, 0);
  for (const StagedNlSample& st : stagedSamples) {
    const std::size_t gIdx = static_cast<std::size_t>(st.colStart);
    ++smpCur[gIdx];
    pCur[gIdx] += static_cast<Eigen::Index>(st.pairEnd - st.pairBegin);
    oCur[gIdx] += static_cast<Eigen::Index>(st.oneEnd - st.oneBegin);
  }
  timeopt_detail::exclusiveScan(smpCur);
  timeopt_detail::exclusiveScan(pCur);
  timeopt_detail::exclusiveScan(oCur);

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
  prob.nlPE.resize(static_cast<std::size_t>(prob.nNlP));
  prob.nlPRhsHi.resize(static_cast<std::size_t>(prob.nNlP));
  prob.nlPRhsLo.resize(static_cast<std::size_t>(prob.nNlP));
  prob.nl1E.resize(static_cast<std::size_t>(prob.nNl1));
  prob.nl1Rhs.resize(static_cast<std::size_t>(prob.nNl1));
  prob.nl1Sign.resize(static_cast<std::size_t>(prob.nNl1));

  for (const StagedNlSample& st : stagedSamples) {
    const std::size_t gIdx = static_cast<std::size_t>(st.colStart);
    const int32_t col32 = static_cast<int32_t>(st.colStart);
    const std::size_t sDst = static_cast<std::size_t>(smpCur[gIdx]++);
    const int32_t smp32 = static_cast<int32_t>(sDst);
    prob.nlSmpCol[sDst] = col32;
    for (int d = 0; d < 4; ++d) prob.nlSmpB[d][sDst] = st.b[static_cast<std::size_t>(d)];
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
        failPos = pos;
        return false;
      }
      return true;
    }
    const value_type mag = std::abs(Fa) * (prob.xRef / D) + std::abs(Fb) * prob.xRef;
    if (!(mag > 0.0)) {
      if (rhs < -detail::kRelativeZero * std::max<value_type>(1.0, std::abs(rhs))) {
        failPos = pos;
        return false;
      }
      return true;
    }
    const value_type invScale = 1.0 / std::max({std::abs(rhs), mag, value_type(1e-300)});
    prob.epRows.push_back({true, sddSign * Fa * invScale, Fb * invScale, 0.0, 0.0, rhs * invScale});
    ++prob.nEp;
    return true;
  };

  auto pushEp3rd = [&](value_type Fa, value_type Fb, value_type Fc, value_type Fe, value_type rhs,
                       value_type pos) -> bool {
    if (!std::isfinite(rhs)) {
      if (rhs < 0.0) {
        failPos = pos;
        return false;
      }
      return true;
    }
    const value_type mag = std::abs(Fa) * (xRef32 / (D * D)) + std::abs(Fb) * (xRef32 / D) +
                           std::abs(Fc) * xRef32 + std::abs(Fe) * xRef12;
    if (!(mag > 0.0)) {
      if (rhs < -detail::kRelativeZero * std::max<value_type>(1.0, std::abs(rhs))) {
        failPos = pos;
        return false;
      }
      return true;
    }
    const value_type invScale = 1.0 / std::max({std::abs(rhs), mag, value_type(1e-300)});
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

    // 2nd-order QuinticSpline constraints at interior fractions (and th == 0 when !zeroA0).
    if ((th > 0.0 && th < 1.0) || (!zeroA0 && th == 0.0)) {
      value_type epXHi = infty;
      auto emitEp2ndPair = [&](value_type fa, value_type fb, value_type rhsHi, bool hasHi,
                               value_type rhsLo, bool hasLo) {
        if (hasHi && !pushEp2nd(fa, fb, rhsHi, sp)) return false;
        if (hasLo && !pushEp2nd(-fa, -fb, rhsLo, sp)) return false;
        return true;
      };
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
            if (std::isfinite(tHi[j]) &&
                !pushEp2nd(fa, fb, tHi[j] > 0.0 ? kappa * tHi[j] : tHi[j], sp))
              return false;
            if (std::isfinite(tLo[j]) &&
                !pushEp2nd(-fa, -fb, tLo[j] < 0.0 ? kappa * (-tLo[j]) : -tLo[j], sp))
              return false;
          }
        } else if (m_torqueCurve && m_torqueCurve->ready() && m_torqueCurve->constraintId() == c) {
          if (!forEachTorqueCurvePair(*m_torqueCurve, k, sp - g[k], kappa, scaledHeadroom,
                                      emitEp2ndPair))
            return false;
        } else if (m_toolCurves && m_toolCurves->find(c) &&
                   m_toolCurves->quantity(c) == detail::ToolCurve::kVelocity) {
          if (th > 0.0 && th < 1.0) {
            const value_type ks = std::min(ks0, ks1);
            if (!tightenToolCurveVelocityBound(*m_toolCurves->find(c), m_toolCurves->isBox(c), k,
                                               sp, sp - g[k], ks, epXHi, failPos))
              return false;
          }
        } else if (m_toolCurves && m_toolCurves->find(c) &&
                   m_toolCurves->quantity(c) == detail::ToolCurve::kAcceleration) {
          if (!forEachToolCurveAccPair(*m_toolCurves->find(c), m_toolCurves->isBox(c), k, sp,
                                       sp - g[k], kappa, emitEp2ndPair))
            return false;
        } else {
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
              if (uHi0 < kUBoundInactive && uHi1 < kUBoundInactive &&
                  !pushEp2nd(1.0, 0.0, w0 * uHi0 + w1 * uHi1, sp))
                return false;
              if (uLo0 > -kUBoundInactive && uLo1 > -kUBoundInactive &&
                  !pushEp2nd(-1.0, 0.0, -(w0 * uLo0 + w1 * uLo1), sp))
                return false;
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
      if (th > 0.0 && th < 1.0 && std::isfinite(epXHi) && !pushEp2nd(0.0, 1.0, epXHi, sp))
        return false;
    }

    // 3rd-order QuinticSpline constraints at all endpoint fractions.
    if (!m_jointJerkConstraints.empty()) {
      clampJointJerkLimits(
          m_constraints, m_jointJerkConstraints, dof, sp, modelTight,
          [&](std::size_t c) { return std::min(limitScale(c, k), limitScale(c, k + 1)); }, jLo, jHi,
          tLo, tHi);
      for (Eigen::Index j = 0; j < dof; ++j) {
        const value_type fa = dqs[ti][j], fb = 3.0 * ddqs[ti][j], fc = dddqs[ti][j];
        if (std::isfinite(jHi[j]) && !pushEp3rd(fa, fb, fc, 0.0, jHi[j], sp)) return false;
        if (std::isfinite(jLo[j]) && !pushEp3rd(-fa, -fb, -fc, 0.0, -jLo[j], sp)) return false;
      }
    }
    for (std::size_t c : m_generalThirdOrderConstraints) {
      const value_type kappa = std::min(limitScale(c, k), limitScale(c, k + 1)) * modelTight;
      if (onTorqueRate(c)) {
        if (!forEachTorqueRatePair(*m_torqueCurve, k, sp - g[k], kappa,
                                   [&](value_type fa, value_type fb, value_type fc, value_type fe,
                                       value_type rhsHi, bool hasHi, value_type rhsLo, bool hasLo) {
                                     if (hasHi && !pushEp3rd(fa, fb, fc, fe, rhsHi, sp))
                                       return false;
                                     if (hasLo && !pushEp3rd(-fa, -fb, -fc, -fe, rhsLo, sp))
                                       return false;
                                     return true;
                                   }))
          return false;
      } else if (onToolCurve(c)) {
        if (!forEachToolCurveJerkPair(
                *m_toolCurves->find(c), m_toolCurves->isBox(c), k, sp, sp - g[k], kappa,
                [&](value_type fa, value_type fb, value_type fc, value_type rhsHi, bool hasHi,
                    value_type rhsLo, bool hasLo) {
                  if (hasHi && !pushEp3rd(fa, fb, fc, 0.0, rhsHi, sp)) return false;
                  if (hasLo && !pushEp3rd(-fa, -fb, -fc, 0.0, rhsLo, sp)) return false;
                  return true;
                }))
          return false;
      }
    }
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
  RetryCache& cache = ctx.cache;
  const Vector& g = m_data.gridpoints;
  const Eigen::Index N = m_N;
  const Eigen::Index dof = m_path->dof();
  const bool reuseCache = ctx.reuseCache;

  prob.nNlSmp = 0;
  prob.nNlP = 0;
  prob.nNl1 = 0;
  prob.epSamples.clear();
  prob.epRows.clear();
  prob.nEp = 0;

  ctx.xRef32 = prob.xRef * std::sqrt(prob.xRef);
  ctx.xRef12 = std::sqrt(prob.xRef);

  if (ctx.thirdOrder) {
    if (!reuseCache && !m_jointJerkConstraints.empty()) {
      Vector lo(dof), hi(dof);
      for (std::size_t c : m_jointJerkConstraints) {
        const auto& jc = static_cast<const constraint::JointJerk&>(*m_constraints[c]);
        for (Eigen::Index k = 0; k < N; ++k) {
          jc.limitsInto(g[k] + 0.5 * m_deltas[k], lo, hi);
          if ((lo.array() > hi.array()).any()) {
            ctx.failPos = g[k];
            m_messages << "TimeOpt: infeasible joint jerk limits.\n";
            return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
          }
          for (Eigen::Index j = 0; j < dof; ++j)
            if (lo[j] == 0.0 && hi[j] == 0.0 &&
                (m_dq[static_cast<std::size_t>(k)][j] != 0.0 ||
                 m_dq[static_cast<std::size_t>(k + 1)][j] != 0.0)) {
              ctx.failPos = g[k];
              m_messages << "Joint " << j << " moves but its jerk limit is zero.\n";
              return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
            }
        }
      }
    }

    if (reuseCache) {
      ctx.stagedSamples.reserve(cache.lastNlSamples + 16);
      ctx.stagedPairs.reserve(cache.lastNlPairs + 32);
      ctx.stagedOnes.reserve(cache.lastNlOnes + 32);
    } else {
      ctx.stagedSamples.reserve(static_cast<std::size_t>(N) * 3);
      ctx.stagedPairs.reserve(static_cast<std::size_t>(N) * static_cast<std::size_t>(dof) * 2);
      const std::size_t uN = static_cast<std::size_t>(N);
      cache.needLeftSide.assign(uN, 0);
      cache.gridRightHasNl.assign(uN, 0);
      cache.gridLeftHasNl.assign(uN, 0);
      cache.gridRightNlP.assign(uN, {});
      cache.gridRightNl1.assign(uN, {});
      cache.gridLeftNlP.assign(uN, {});
      cache.gridLeftNl1.assign(uN, {});
    }
    ctx.jLo.resize(dof);
    ctx.jHi.resize(dof);
    ctx.jtLo.resize(dof);
    ctx.jtHi.resize(dof);
    ctx.jerkOrder.reserve(static_cast<std::size_t>(dof));
    ctx.jerkCerts.reserve(static_cast<std::size_t>(dof));
    ctx.jerkScore.assign(static_cast<std::size_t>(dof), 0.0);

    auto emitCachedNl = [&](Eigen::Index cs, const std::array<value_type, 4>& b,
                            RetryCache::Slice slP, RetryCache::Slice sl1) {
      const std::size_t p0 = ctx.stagedPairs.size();
      const std::size_t o0 = ctx.stagedOnes.size();
      RetryCache::emitSlice(cache.nlPairArena, slP, ctx.stagedPairs);
      RetryCache::emitSlice(cache.nlOneArena, sl1, ctx.stagedOnes);
      if (ctx.stagedPairs.size() > p0 || ctx.stagedOnes.size() > o0)
        ctx.stagedSamples.push_back({cs, b, p0, ctx.stagedPairs.size(), o0, ctx.stagedOnes.size()});
    };

    const bool hasNonCurve3rd = !m_thirdOrderParams.empty();
    for (Eigen::Index k = 0; k < N; ++k) {
      const std::size_t uk = static_cast<std::size_t>(k);
      if (k > 0) {
        if (reuseCache && !cache.nodeDirty3rd[uk]) {
          if (cache.gridRightHasNl[uk])
            emitCachedNl(ctx.gridCol[uk], ctx.gridB[uk], cache.gridRightNlP[uk],
                         cache.gridRightNl1[uk]);
        } else {
          const std::size_t p0 = ctx.stagedPairs.size(), o0 = ctx.stagedOnes.size();
          if (!addThirdOrderAtPoint(ctx, k, g[k] + detail::kOneSidedOffset * m_deltas[k],
                                    ctx.gridCol[uk], ctx.gridB[uk], ctx.gridDb[uk], ctx.gridDdb[uk],
                                    m_dq[uk], m_ddq[uk], m_dddqStart[uk], uk, false, 0)) {
            m_messages << "TimeOpt: infeasible third-order constraint at s = " << g[k] << ".\n";
            return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
          }
          cache.gridRightHasNl[uk] =
              (ctx.stagedPairs.size() > p0 || ctx.stagedOnes.size() > o0) ? 1 : 0;
          cache.gridRightNlP[uk] = RetryCache::recordSlice(cache.nlPairArena, ctx.stagedPairs, p0);
          cache.gridRightNl1[uk] = RetryCache::recordSlice(cache.nlOneArena, ctx.stagedOnes, o0);
        }
      }
      if (k + 1 < N && !(k == 0 && ctx.epQuintic0)) {
        const std::size_t uk1 = static_cast<std::size_t>(k + 1);
        bool needLeftSide = false;
        if (reuseCache) {
          needLeftSide = (cache.needLeftSide[uk] != 0);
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
            for (const ThirdOrderParams& tp : m_thirdOrderParams) {
              if (thirdOrderVectorsDiffer(tp.G[iL], tp.G[iR]) ||
                  thirdOrderVectorsDiffer(tp.Fa[iL], tp.Fa[iR]) ||
                  thirdOrderVectorsDiffer(tp.Fb[iL], tp.Fb[iR]) ||
                  thirdOrderVectorsDiffer(tp.Fc[iL], tp.Fc[iR]) ||
                  thirdOrderVectorsDiffer(tp.Fe[iL], tp.Fe[iR]) ||
                  thirdOrderVectorsDiffer(tp.Fd[iL], tp.Fd[iR])) {
                nonCurveDiffers = true;
                break;
              }
            }
          }
          needLeftSide = nonCurveDiffers || dddJumps || m_limitSteps->stepsAt(k + 1);
          cache.needLeftSide[uk] = needLeftSide ? 1 : 0;
        }
        if (needLeftSide) {
          if (reuseCache && !cache.nodeDirty3rd[uk1]) {
            if (cache.gridLeftHasNl[uk])
              emitCachedNl(ctx.gridCol[uk1], ctx.gridB[uk1], cache.gridLeftNlP[uk],
                           cache.gridLeftNl1[uk]);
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
            cache.gridLeftHasNl[uk] =
                (ctx.stagedPairs.size() > p0 || ctx.stagedOnes.size() > o0) ? 1 : 0;
            cache.gridLeftNlP[uk] = RetryCache::recordSlice(cache.nlPairArena, ctx.stagedPairs, p0);
            cache.gridLeftNl1[uk] = RetryCache::recordSlice(cache.nlOneArena, ctx.stagedOnes, o0);
          }
        }
      }
    }

    // Add interior midSamples for third-order constraints (skip end intervals handled by epQuintic).
    for (std::size_t midIdx = 0; midIdx < cache.midSamples.size(); ++midIdx) {
      RetryCache::CachedMidSample& cms = cache.midSamples[midIdx];
      const Eigen::Index k = cms.ms.k;
      if ((k == 0 && ctx.epQuintic0) || (k == N - 1 && ctx.epQuinticN)) continue;
      if (reuseCache && !cms.isNew && !cache.intervalDirty3rd[static_cast<std::size_t>(k)]) {
        if (cms.hasNl) emitCachedNl(cms.ms.cs, cms.ms.b, cms.nlP, cms.nl1);
        continue;
      }
      const std::size_t p0 = ctx.stagedPairs.size(), o0 = ctx.stagedOnes.size();
      if (!addThirdOrderAtPoint(ctx, cms.ms.k, cms.ms.s, cms.ms.cs, cms.ms.b, cms.ms.db, cms.ms.ddb,
                                cache.midDq[midIdx], cache.midDdq[midIdx], cache.midDddq[midIdx],
                                midIdx, true, cms.ms.isExtra ? -1 : -2)) {
        m_messages << "TimeOpt: infeasible third-order constraint inside interval " << cms.ms.k
                   << ".\n";
        return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
      }
      cms.hasNl = (ctx.stagedPairs.size() > p0 || ctx.stagedOnes.size() > o0);
      cms.nlP = RetryCache::recordSlice(cache.nlPairArena, ctx.stagedPairs, p0);
      cms.nl1 = RetryCache::recordSlice(cache.nlOneArena, ctx.stagedOnes, o0);
    }

    packNonlinearRows(ctx);
  }

  const ReturnCode epFail =
      ctx.thirdOrder ? ReturnCode::ERR_FAIL_JERK_REFINEMENT : ReturnCode::ERR_FAIL_CONTROLLABLE;
  auto buildOrReuseEndpoint = [&](bool isStart) -> bool {
    const Eigen::Index k = isStart ? 0 : (N - 1);
    const std::size_t uk = static_cast<std::size_t>(k);
    auto& cSamples = isStart ? cache.epStartSamples : cache.epEndSamples;
    auto& cRows = isStart ? cache.epStartRows : cache.epEndRows;
    auto& cFracs = isStart ? cache.epStartSampledFracs : cache.epEndSampledFracs;
    const bool dirty =
        !reuseCache || cache.nodeDirty3rd[uk] || cache.nodeDirty3rd[uk + 1] || cache.extraAdded[uk];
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

}  // namespace algorithm
}  // namespace vegam
