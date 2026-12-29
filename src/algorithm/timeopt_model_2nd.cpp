// Second-order linear constraint construction and linear SoA packing for TimeOptCore.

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
#include <utility>
#include <vector>
#include <vegam/constraint/joint_acceleration.hpp>
#include <vegam/constraint/joint_velocity.hpp>

namespace vegam {
namespace algorithm {
namespace {

using timeopt_detail::Bounds2D;
using timeopt_detail::detectPairedColumn;
using timeopt_detail::detectPairedConstraintRows;
using timeopt_detail::forEachToolCurveAccPair;
using timeopt_detail::forEachTorqueCurvePair;
using timeopt_detail::interpXHiCurved;
using timeopt_detail::kEndGammaMax;
using timeopt_detail::kUBoundInactive;
using timeopt_detail::Pruner2D;
using timeopt_detail::tightenToolCurveVelocityBound;

}  // namespace

value_type TimeOptCore::interpParamXHi(const ConstraintParams& p, Eigen::Index k,
                                       value_type lam) const {
  return interpXHiCurved(
      k, m_N, lam, m_deltas,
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
}

ReturnCode TimeOptCore::addGridSecondOrderConstraints(BuildContext& ctx) {
  Problem& prob = ctx.prob;
  RetryCache& cache = ctx.cache;
  const Vector& g = m_data.gridpoints;
  const Eigen::Index N = m_N;
  const Eigen::Index N1 = N + 1;
  const value_type modelTight = ctx.modelTight;
  const value_type absXTol = ctx.absXTol;
  value_type& failPos = ctx.failPos;
  const bool reuseCache = ctx.reuseCache;
  const bool buildSweepEnv = (m_solveIndex == 0);

  // Gridpoint 2nd-order constraints with exact 2D (x, u) convex-envelope pruning, plus local
  // static velocity/curvature envelope `gridEnv` and certified (M0, M1) bounds.
  ctx.gridEnv = Vector::Constant(N1, m_xCap / prob.xRef);
  ctx.gridBounds.assign(static_cast<std::size_t>(N1), Bounds2D{});
  if (!reuseCache) {
    cache.gridLP.assign(static_cast<std::size_t>(N1), {});
    cache.gridL1.assign(static_cast<std::size_t>(N1), {});
    cache.gridBounds.assign(static_cast<std::size_t>(N1), Bounds2D{});
    cache.gridEnv2nd = Vector::Constant(N1, m_xCap / prob.xRef);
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
    if (reuseCache && !cache.nodeDirty2nd[ui]) {
      RetryCache::emitSlice(cache.linPairArena, cache.gridLP[ui], ctx.linPairs);
      RetryCache::emitSlice(cache.linOneArena, cache.gridL1[ui], ctx.linOnes);
      ctx.gridBounds[ui] = cache.gridBounds[ui];
      ctx.gridEnv[i] = cache.gridEnv2nd[i];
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
      if (!p.hasLinear()) continue;
      const Eigen::Index nr = p.G.rows();
      const value_type* fa = p.Fa.col(i).data();
      const value_type* fb = p.Fb.col(i).data();
      const value_type* fc = p.hasStaticFc() ? p.Fc.col(i).data() : nullptr;
      const value_type* gv = p.G.col(i).data();
      if (skipEndpointU) {
        for (Eigen::Index r = 0; r < nr; ++r) {
          const value_type fcv = fc ? fc[r] : 0.0;
          const value_type rhs = scaledHeadroom(kappa * modelTight, gv[r], fcv);
          if (fb[r] > 0.0 && rhs > 0.0 && std::isfinite(rhs)) xCurv = std::min(xCurv, rhs / fb[r]);
          if (std::isfinite(rhs)) {
            if (fa[r] > 0.0)
              endUMax = std::min(endUMax, rhs / fa[r]);
            else if (fa[r] < 0.0)
              endVMax = std::min(endVMax, rhs / (-fa[r]));
          }
          if (rhs < -detail::kRelativeZero *
                        std::max<value_type>({1.0, std::abs(gv[r]), std::abs(fcv)})) {
            failPos = g[i];
            m_messages << "Static constraint exceeds limit at path endpoint s = " << g[i] << ".\n";
            return ReturnCode::ERR_FAIL_CONTROLLABLE;
          }
        }
        continue;
      }
      bool splitPaired = false, adjPaired = false;
      detectPairedColumn(fa, fb, nr, splitPaired, adjPaired);
      if (splitPaired || adjPaired) {
        const Eigen::Index half = nr / 2;
        for (Eigen::Index k = 0; k < half; ++k) {
          const Eigen::Index r1 = splitPaired ? k : (2 * k);
          const Eigen::Index r2 = splitPaired ? (k + half) : (2 * k + 1);
          const value_type rhsHi = scaledHeadroom(kappa * modelTight, gv[r1], fc ? fc[r1] : 0.0);
          const value_type rhsLo = scaledHeadroom(kappa * modelTight, gv[r2], fc ? fc[r2] : 0.0);
          if (fb[r1] > 0.0 && rhsHi > 0.0 && std::isfinite(rhsHi))
            xCurv = std::min(xCurv, rhsHi / fb[r1]);
          if (fb[r2] > 0.0 && rhsLo > 0.0 && std::isfinite(rhsLo))
            xCurv = std::min(xCurv, rhsLo / fb[r2]);
          if (!pruner.addPair(fa[r1], fb[r1], rhsHi, true, rhsLo, true)) {
            failPos = g[i];
            m_messages << "Infeasible second-order constraint at s = " << g[i] << ".\n";
            return ReturnCode::ERR_FAIL_CONTROLLABLE;
          }
        }
      } else {
        for (Eigen::Index r = 0; r < nr; ++r) {
          const value_type fcv = fc ? fc[r] : 0.0;
          const value_type rhs = scaledHeadroom(kappa * modelTight, gv[r], fcv);
          if (fb[r] > 0.0 && rhs > 0.0 && std::isfinite(rhs)) xCurv = std::min(xCurv, rhs / fb[r]);
          if (!pruner.addOne(fa[r], fb[r], rhs)) {
            failPos = g[i];
            m_messages << "Infeasible second-order constraint at s = " << g[i] << ".\n";
            return ReturnCode::ERR_FAIL_CONTROLLABLE;
          }
        }
      }
    }
    if (xLo > xHi * (1.0 + detail::kRelTol) + absXTol) {
      failPos = g[i];
      m_messages << "Empty velocity bounds at gridpoint " << i << ".\n";
      return ReturnCode::ERR_FAIL_CONTROLLABLE;
    }
    pruner.tightenX(xLo, xLo > 0.0, xHi, std::isfinite(xHi));
    if (isEnd) {
      if (pruner.xLo > absXTol || pruner.xHi < -absXTol) {
        failPos = g[i];
        m_messages << "Infeasible second-order constraint at s = " << g[i] << ".\n";
        return ReturnCode::ERR_FAIL_CONTROLLABLE;
      }
    } else {
      if (pruner.xLo > pruner.xHi * (1.0 + detail::kRelTol) + absXTol) {
        failPos = g[i];
        m_messages << "Empty velocity bounds at gridpoint " << i << ".\n";
        return ReturnCode::ERR_FAIL_CONTROLLABLE;
      }
      if (pruner.xHi <= 0.0) {
        failPos = g[i];
        m_messages << "The constraints leave no positive path velocity at gridpoint " << i
                   << " (s = " << g[i]
                   << "). Check for a zero limit on a quantity that must change there.\n";
        return ReturnCode::ERR_FAIL_CONTROLLABLE;
      }
    }
    if (uLo > uHi + detail::kAbsTol * std::max<value_type>(1.0, std::abs(uHi))) {
      failPos = g[i];
      m_messages << "Empty path acceleration bounds at gridpoint " << i << ".\n";
      return ReturnCode::ERR_FAIL_CONTROLLABLE;
    }
    if (!skipEndpointU) {
      const bool hasUHi = uHi < kUBoundInactive;
      const bool hasULo = uLo > -kUBoundInactive;
      if (hasUHi || hasULo) {
        if (!pruner.addPair(1.0, 0.0, uHi * modelTight, hasUHi, -uLo * modelTight, hasULo)) {
          failPos = g[i];
          m_messages << "Infeasible path acceleration bounds at gridpoint " << i << ".\n";
          return ReturnCode::ERR_FAIL_CONTROLLABLE;
        }
      }
      if (!pruner.pruneAndEmit(cs, b, db, prob.xRef, g[i], /*emitX=*/!isEnd,
                               /*fixedZeroX=*/isEnd, ctx, ctx.gridBounds[ui])) {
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
    if (!isEnd)
      ctx.gridEnv[i] = std::min({pruner.xHi, xCurv, ctx.gridBounds[ui].xMaxFeas}) / prob.xRef;
    cache.gridLP[ui] = RetryCache::recordSlice(cache.linPairArena, ctx.linPairs, lp0);
    cache.gridL1[ui] = RetryCache::recordSlice(cache.linOneArena, ctx.linOnes, l10);
    cache.gridBounds[ui] = ctx.gridBounds[ui];
    cache.gridEnv2nd[i] = ctx.gridEnv[i];
  }
  return ReturnCode::OK;
}

ReturnCode TimeOptCore::addQuarterPointVelocityRows(BuildContext& ctx) {
  if (!(m_options.samples_per_span == 0 && ctx.subSamples == 2)) return ReturnCode::OK;
  RetryCache& cache = ctx.cache;
  const bool reuseCache = ctx.reuseCache;
  const Vector& g = m_data.gridpoints;
  const Eigen::Index N = m_N;

  bool hasJointVel = false, hasOtherVel = false;
  if (reuseCache) {
    if (!cache.hasQuarterVel) return ReturnCode::OK;
    hasJointVel = cache.quarterHasJointVel;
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
    cache.hasQuarterVel = hasJointVel || hasOtherVel;
    cache.quarterHasJointVel = hasJointVel;
    if (!cache.hasQuarterVel) return ReturnCode::OK;
    cache.sVel.resize(2 * N);
    for (Eigen::Index k = 0; k < N; ++k) {
      cache.sVel[2 * k] = g[k] + 0.25 * m_deltas[k];
      cache.sVel[2 * k + 1] = g[k] + 0.75 * m_deltas[k];
    }
    cache.dqsVel = hasJointVel ? m_path->eval(cache.sVel, 1) : Vectors();
    cache.qCol.resize(static_cast<std::size_t>(2 * N));
    cache.qB.resize(static_cast<std::size_t>(2 * N));
    for (Eigen::Index q = 0; q < 2 * N; ++q) {
      const std::size_t uq = static_cast<std::size_t>(q);
      const value_type u =
          std::clamp((cache.sVel[q] - ctx.s0) * ctx.invS, value_type(0.0), value_type(1.0));
      const detail::CubicBSplineSample smp = ctx.prob.spline.eval(u);
      mapToFreeControls(smp.span, ctx.nFree, smp.b, cache.qCol[uq], cache.qB[uq]);
      for (int d = 0; d < 4; ++d) cache.qB[uq][static_cast<std::size_t>(d)] *= ctx.prob.xRef;
    }
    cache.quarterLP.assign(static_cast<std::size_t>(N), {});
    cache.quarterL1.assign(static_cast<std::size_t>(N), {});
  }

  const Eigen::Index dof = m_path->dof();
  Vector lo(dof), hi(dof);
  for (Eigen::Index k = 0; k < N; ++k) {
    const std::size_t uk = static_cast<std::size_t>(k), uk1 = uk + 1;
    if (reuseCache && !cache.intervalDirty2nd[uk]) {
      RetryCache::emitSlice(cache.linPairArena, cache.quarterLP[uk], ctx.linPairs);
      RetryCache::emitSlice(cache.linOneArena, cache.quarterL1[uk], ctx.linOnes);
      continue;
    }
    const std::size_t lp0 = ctx.linPairs.size();
    const std::size_t l10 = ctx.linOnes.size();
    for (int sub = 0; sub < 2; ++sub) {
      const Eigen::Index q = 2 * k + sub;
      const std::size_t uq = static_cast<std::size_t>(q);
      const value_type sp = cache.sVel[q];
      const value_type lam = (sub == 0) ? value_type(0.25) : value_type(0.75);
      const value_type w0 = 1.0 - lam, w1 = lam;
      value_type xLo = 0.0, xHi = infty;
      for (std::size_t c = 0; c < m_constraints.size(); ++c) {
        const LinearConstraint& lc = *m_constraints[c];
        if (lc.order() != 2) continue;
        if (const auto* vel = detail::exactCast<constraint::JointVelocity>(lc)) {
          const value_type kappa = std::min(limitScale(c, k), limitScale(c, k + 1));
          vel->limitsInto(sp, lo, hi);
          const Bound xb = detail::ConstraintAccess::velocityBound(cache.dqsVel[uq], lo, hi);
          xLo = std::max(xLo, kappa * kappa * xb[0]);
          if (std::isfinite(xb[1])) xHi = std::min(xHi, kappa * kappa * xb[1]);
        } else if (m_toolCurves && m_toolCurves->find(c) &&
                   m_toolCurves->quantity(c) == detail::ToolCurve::kVelocity) {
          const value_type kappa = std::min(limitScale(c, k), limitScale(c, k + 1));
          if (!tightenToolCurveVelocityBound(*m_toolCurves->find(c), m_toolCurves->isBox(c), k, sp,
                                             sp - g[k], kappa, xHi, ctx.failPos)) {
            m_messages << "Infeasible velocity constraint inside interval.\n";
            return ReturnCode::ERR_FAIL_CONTROLLABLE;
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
        const value_type xHiP = interpParamXHi(p, k, lam);
        if (std::isfinite(xHiP)) xHi = std::min(xHi, xHiP);
      }
      if (std::isfinite(xHi) || xLo > 0.0) {
        if (!ctx.pushLinearPair(cache.qCol[uq], cache.qB[uq], xHi, std::isfinite(xHi), -xLo,
                                xLo > 0.0, sp)) {
          m_messages << "Infeasible velocity constraint inside interval.\n";
          return ReturnCode::ERR_FAIL_CONTROLLABLE;
        }
      }
    }
    cache.quarterLP[uk] = RetryCache::recordSlice(cache.linPairArena, ctx.linPairs, lp0);
    cache.quarterL1[uk] = RetryCache::recordSlice(cache.linOneArena, ctx.linOnes, l10);
  }
  return ReturnCode::OK;
}

bool TimeOptCore::addBuiltInSecondOrderRows(BuildContext& ctx, bool useLeftKnots) {
  RetryCache& cache = ctx.cache;
  const bool reuseCache = ctx.reuseCache;
  const Eigen::Index M =
      static_cast<Eigen::Index>(useLeftKnots ? cache.leftKnots.size() : cache.midSamples.size());
  std::vector<Bounds2D>* boundsOut = useLeftKnots ? nullptr : &ctx.midBounds;
  if (boundsOut) boundsOut->assign(static_cast<std::size_t>(M), Bounds2D{});
  if (M == 0) return true;

  Problem& prob = ctx.prob;
  const Vector& g = m_data.gridpoints;
  const Eigen::Index N = m_N;
  const bool epQuintic0 = ctx.epQuintic0;
  const bool epQuinticN = ctx.epQuinticN;
  const value_type modelTight = ctx.modelTight;
  value_type& failPos = ctx.failPos;
  Pruner2D& pruner = ctx.pruner;

  const Vectors& dqs = useLeftKnots ? cache.leftDq : cache.midDq;
  const Vectors& ddqs = useLeftKnots ? cache.leftDdq : cache.midDdq;
  const Eigen::Index dof = m_path->dof();
  Vector lo(dof), hi(dof);

  using BuiltInKind = RetryCache::BuiltInKind;
  using BuiltInEntry = RetryCache::BuiltInEntry;
  std::vector<BuiltInEntry>& entries =
      useLeftKnots ? cache.builtInLeftEntries : cache.builtInMidEntries;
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
          detectPairedConstraintRows(p, N, splitPaired, adjPaired);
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
        useLeftKnots ? cache.leftKnots[um].ms : cache.midSamples[um].ms;
    if (reuseCache) {
      const bool sampleDirty = useLeftKnots
                                   ? (cache.intervalDirty2nd[static_cast<std::size_t>(ms.k)] != 0)
                                   : (cache.midSamples[um].isNew ||
                                      cache.intervalDirty2nd[static_cast<std::size_t>(ms.k)] != 0);
      if (!sampleDirty) {
        if (useLeftKnots) {
          RetryCache::emitSlice(cache.linPairArena, cache.leftKnots[um].linP, ctx.linPairs);
          RetryCache::emitSlice(cache.linOneArena, cache.leftKnots[um].lin1, ctx.linOnes);
        } else {
          RetryCache::emitSlice(cache.linPairArena, cache.midSamples[um].linP, ctx.linPairs);
          RetryCache::emitSlice(cache.linOneArena, cache.midSamples[um].lin1, ctx.linOnes);
          (*boundsOut)[um] = cache.midSamples[um].bounds;
        }
        continue;
      }
    }
    const std::size_t lp0 = ctx.linPairs.size();
    const std::size_t l10 = ctx.linOnes.size();
    const bool skipU = (ms.k == 0 && epQuintic0) || (ms.k == N - 1 && epQuinticN);
    pruner.reset(0.0, m_xCap);
    auto emitPrunerPair = [&](value_type fa, value_type fb, value_type rhsHi, bool hasHi,
                              value_type rhsLo, bool hasLo) {
      if (!pruner.addPair(fa, fb, rhsHi, hasHi, rhsLo, hasLo)) {
        failPos = ms.s;
        return false;
      }
      return true;
    };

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
            failPos = ms.s;
            return false;
          }
        }
      } else if (e.kind == BuiltInKind::kTorque) {
        if (skipU) continue;
        if (!forEachTorqueCurvePair(*m_torqueCurve, ms.k, ms.s - g[ms.k], kappa * modelTight,
                                    scaledHeadroom, emitPrunerPair))
          return false;
      } else if (e.kind == BuiltInKind::kToolVel) {
        value_type xHi = infty;
        if (!tightenToolCurveVelocityBound(*e.tool, e.toolBox, ms.k, ms.s, ms.s - g[ms.k], kappa,
                                           xHi, failPos))
          return false;
        if (std::isfinite(xHi)) pruner.tightenX(0.0, false, xHi, true);
      } else if (e.kind == BuiltInKind::kToolAcc) {
        if (skipU) continue;
        if (!forEachToolCurveAccPair(*e.tool, e.toolBox, ms.k, ms.s, ms.s - g[ms.k],
                                     kappa * modelTight, emitPrunerPair))
          return false;
      } else {
        const ConstraintParams& p = *e.param;
        const Eigen::Index k = ms.k;
        const std::size_t uk = static_cast<std::size_t>(k), uk1 = uk + 1;
        const value_type lam =
            std::clamp((ms.s - g[k]) / m_deltas[k], value_type(0.0), value_type(1.0));
        const value_type w0 = 1.0 - lam, w1 = lam;
        const value_type ks0 = limitScale(e.cid, k), ks1 = limitScale(e.cid, k + 1);
        if (p.hasXbounds) {
          const value_type xLo =
              w0 * ks0 * ks0 * p.xbound[uk][0] + w1 * ks1 * ks1 * p.xbound[uk1][0];
          const value_type xHi = interpParamXHi(p, k, lam);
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
                             /*fixedZeroX=*/false, ctx, b2))
      return false;
    if (boundsOut) (*boundsOut)[um] = b2;
    if (useLeftKnots) {
      cache.leftKnots[um].linP = RetryCache::recordSlice(cache.linPairArena, ctx.linPairs, lp0);
      cache.leftKnots[um].lin1 = RetryCache::recordSlice(cache.linOneArena, ctx.linOnes, l10);
    } else {
      cache.midSamples[um].linP = RetryCache::recordSlice(cache.linPairArena, ctx.linPairs, lp0);
      cache.midSamples[um].lin1 = RetryCache::recordSlice(cache.linOneArena, ctx.linOnes, l10);
      cache.midSamples[um].bounds = b2;
    }
  }
  return true;
}

void TimeOptCore::addEndpointMonotonicityRows(BuildContext& ctx) {
  RetryCache& cache = ctx.cache;
  if (ctx.reuseCache) {
    RetryCache::emitSlice(cache.linOneArena, cache.epMonoL1, ctx.linOnes);
    return;
  }
  const std::size_t l10 = ctx.linOnes.size();
  const Problem& prob = ctx.prob;
  const Vector& g = m_data.gridpoints;
  const Eigen::Index N = m_N;
  auto emitEnd = [&](Eigen::Index knotIdx, Eigen::Index deltaIdx, bool zeroEndA, value_type sign) {
    const value_type dLen = m_deltas[deltaIdx];
    const std::size_t idx = static_cast<std::size_t>(knotIdx);
    const Eigen::Index cs = ctx.gridCol[idx];
    const auto& b = ctx.gridB[idx];
    const auto& db = ctx.gridDb[idx];
    const value_type gammaMax = zeroEndA ? kEndGammaMax : value_type(1.0);
    std::array<value_type, 4> aHi, aLo;
    for (int d = 0; d < 4; ++d) {
      const std::size_t ud = static_cast<std::size_t>(d);
      aHi[ud] = (sign * 0.5 * db[ud] - (gammaMax / dLen) * b[ud]) * prob.xRef;
      aLo[ud] = -sign * 0.5 * db[ud] * prob.xRef;
    }
    ctx.pushLinearRow(cs, aHi, 0.0, g[knotIdx]);
    if (zeroEndA) ctx.pushLinearRow(cs, aLo, 0.0, g[knotIdx]);
  };
  if (ctx.epQuintic0) emitEnd(1, 0, prob.zeroEndA0, 1.0);
  if (ctx.epQuinticN) emitEnd(N - 1, N - 1, prob.zeroEndAN, -1.0);
  cache.epMonoL1 = RetryCache::recordSlice(cache.linOneArena, ctx.linOnes, l10);
}

void TimeOptCore::packLinearRows(BuildContext& ctx) {
  Problem& prob = ctx.prob;
  const std::size_t numGroups = static_cast<std::size_t>(ctx.nFree - 3);

  prob.nLinP = static_cast<Eigen::Index>(ctx.linPairs.size());
  std::vector<Eigen::Index> cursor(numGroups, 0);
  for (const LinearPairRow& row : ctx.linPairs) ++cursor[static_cast<std::size_t>(row.colStart)];
  timeopt_detail::exclusiveScan(cursor);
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

  prob.nLin1 = static_cast<Eigen::Index>(ctx.linOnes.size());
  cursor.assign(numGroups, 0);
  for (const LinearRow& row : ctx.linOnes) ++cursor[static_cast<std::size_t>(row.colStart)];
  timeopt_detail::exclusiveScan(cursor);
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

}  // namespace algorithm
}  // namespace vegam
