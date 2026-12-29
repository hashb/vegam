// Spline/objective setup, forward-backward kinematic sweep, and interior sample placement for
// TimeOptCore.

#include "algorithm/timeopt_internal.hpp"

#include "algorithm/tool_curve.hpp"
#include "exact_type.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>
#include <vector>
#include <vegam/constraint/joint_velocity.hpp>
#include <vegam/geometric_path/piecewise_poly_path.hpp>

namespace vegam {
namespace algorithm {
namespace {

using timeopt_detail::dot4;
using timeopt_detail::kModelMargin;
using timeopt_detail::kSampleSpacing;

}  // namespace

ReturnCode TimeOptCore::initSplineAndObjective(BuildContext& ctx) {
  Problem& prob = ctx.prob;
  RetryCache& cache = ctx.cache;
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
          if (ctx.reuseCache) cache.extraAdded[uk] = 1;
        }
      }
    }
    m_pendingFractions.clear();
  }
  m_sampledFractions.assign(static_cast<std::size_t>(N), {});

  auto checkRestEndpointBounds = [&]() -> ReturnCode {
    for (const ConstraintParams& p : m_params) {
      if (!p.hasXbounds) continue;
      const value_type kN = limitScale(p.cid, N);
      const value_type loN = kN * kN * p.xbound[static_cast<std::size_t>(N)][0];
      const value_type hiN = kN * kN * p.xbound[static_cast<std::size_t>(N)][1];
      if (loN > ctx.absXTol || hiN < -ctx.absXTol) {
        ctx.failPos = g[N];
        m_messages << "Zero end velocity violates the velocity bounds at the end of the path.\n";
        return ReturnCode::ERR_FAIL_CONTROLLABLE;
      }
      const value_type k0 = limitScale(p.cid, 0);
      const value_type lo0 = k0 * k0 * p.xbound[0][0];
      const value_type hi0 = k0 * k0 * p.xbound[0][1];
      if (lo0 > ctx.absXTol || hi0 < -ctx.absXTol) {
        ctx.failPos = g[0];
        m_messages
            << "Zero start velocity violates the velocity bounds at the start of the path.\n";
        return ReturnCode::ERR_FAIL_FORWARD_PASS;
      }
    }
    return ReturnCode::OK;
  };

  if (ctx.reuseCache) {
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
      if (ReturnCode rc = checkRestEndpointBounds(); rc != ReturnCode::OK) return rc;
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

  if (ReturnCode rc = checkRestEndpointBounds(); rc != ReturnCode::OK) return rc;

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
  return ReturnCode::OK;
}

void TimeOptCore::buildForwardBackwardSweep(BuildContext& ctx) const {
  Problem& prob = ctx.prob;
  const Vector& g = m_data.gridpoints;
  const Eigen::Index N = m_N;

  // Quick 2-pass forward-backward kinematic sweep using exact 2D velocity/acceleration envelopes
  // to build a warm first-solve starting profile `prob.rSweep` in O(N) time.
  prob.rSweep.resize(0);
  if (!(N >= 2 && m_solveIndex == 0 && ctx.envUBegin.size() == static_cast<std::size_t>(N + 2)))
    return;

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
  if (!(std::isfinite(maxInt) && maxInt > 0.0 && minInt > 1e-12 * maxInt)) return;

  const value_type invXRef = 1.0 / prob.xRef;
  Vector rSw(ctx.nFree);
  for (Eigen::Index j = 0; j < ctx.nFree; ++j) {
    const value_type u = std::clamp(prob.spline.greville(j + 1), value_type(0.0), value_type(1.0));
    const value_type sPhys = ctx.s0 + u * ctx.S;
    const auto it = std::upper_bound(g.data() + 1, g.data() + N, sPhys);
    const Eigen::Index k = std::clamp<Eigen::Index>(it - g.data() - 1, 0, N - 1);
    const value_type t =
        m_deltas[k] > 0.0 ? std::clamp((sPhys - g[k]) / m_deltas[k], 0.0, 1.0) : 0.0;
    const value_type val = ((1.0 - t) * xSweep[k] + t * xSweep[k + 1]) * invXRef;
    rSw[j] = std::clamp(val, 1e-12 * maxInt * invXRef, prob.rUpper[j] * 0.99);
  }
  // Keep endpoint QuinticSpline slope ratios strictly inside their feasible domain.
  auto clampEndSlope = [&](Eigen::Index knotIdx, Eigen::Index deltaIdx, bool zeroEndA,
                           value_type sign, int adjLane) {
    const std::size_t idx = static_cast<std::size_t>(knotIdx);
    const Eigen::Index cs = ctx.gridCol[idx];
    const auto& bE = ctx.gridB[idx];
    const auto& dbE = ctx.gridDb[idx];
    const value_type dLen = m_deltas[deltaIdx];
    const value_type xE = dot4(bE.data(), rSw.data() + cs);
    const value_type aE = sign * 0.5 * dot4(dbE.data(), rSw.data() + cs);
    const value_type gam = (xE > 0.0) ? (aE * dLen / xE) : 0.0;
    const value_type gamLo = zeroEndA ? value_type(0.15) : -infty;
    const value_type gamHi = zeroEndA ? value_type(0.55) : value_type(0.80);
    if (gam > gamLo && gam < gamHi) return;
    const value_type gTgt = std::clamp(gam, zeroEndA ? value_type(0.20) : value_type(-0.5),
                                       zeroEndA ? value_type(0.50) : value_type(0.75));
    value_type sb = 0.0, sdb = 0.0;
    for (int d = 0; d < 4; ++d) {
      if (d == adjLane) continue;
      sb += bE[static_cast<std::size_t>(d)] * rSw[cs + d];
      sdb += dbE[static_cast<std::size_t>(d)] * rSw[cs + d];
    }
    const std::size_t ul = static_cast<std::size_t>(adjLane);
    const value_type denom = sign * 0.5 * dLen * dbE[ul] - gTgt * bE[ul];
    if (std::abs(denom) > 1e-15) {
      const value_type rNew = (gTgt * sb - sign * 0.5 * dLen * sdb) / denom;
      if (std::isfinite(rNew) && rNew > 0.0 && rNew < prob.rUpper[cs + adjLane])
        rSw[cs + adjLane] = rNew;
    }
  };
  if (ctx.epQuintic0) clampEndSlope(1, 0, prob.zeroEndA0, 1.0, 0);
  if (ctx.epQuinticN) clampEndSlope(N - 1, N - 1, prob.zeroEndAN, -1.0, 3);
  prob.rSweep = std::move(rSw);
}

void TimeOptCore::collectInteriorSamples(BuildContext& ctx) {
  RetryCache& cache = ctx.cache;
  const Vector& g = m_data.gridpoints;
  const Eigen::Index N = m_N;

  if (ctx.reuseCache) {
    ctx.subSamples = cache.subSamples;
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
        cache.midSamples.push_back(cms);
      }
      Vectors dqNew = m_path->eval(sNew, 1);
      Vectors ddqNew = m_path->eval(sNew, 2);
      for (Eigen::Index i = 0; i < K; ++i) {
        cache.midDq.push_back(std::move(dqNew[static_cast<std::size_t>(i)]));
        cache.midDdq.push_back(std::move(ddqNew[static_cast<std::size_t>(i)]));
      }
      if (ctx.thirdOrder) {
        Vectors dddqNew = m_path->eval(sNew, 3);
        for (Eigen::Index i = 0; i < K; ++i)
          cache.midDddq.push_back(std::move(dddqNew[static_cast<std::size_t>(i)]));
      }
    }
    for (const auto& cms : cache.midSamples) {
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
  cache.subSamples = ctx.subSamples;

  auto pushMid = [&](const BuildContext::MidSample& ms, value_type frac, bool recordSampled) {
    RetryCache::CachedMidSample cms;
    cms.ms = ms;
    cms.frac = frac;
    cms.recordSampled = recordSampled;
    cache.midSamples.push_back(cms);
    if (recordSampled) m_sampledFractions[static_cast<std::size_t>(ms.k)].push_back(frac);
  };

  cache.midSamples.reserve(static_cast<std::size_t>(N) * static_cast<std::size_t>(ctx.subSamples));

  for (Eigen::Index k = 0; k < N; ++k) {
    const std::size_t uk = static_cast<std::size_t>(k);
    const value_type sA = g[k], h = m_deltas[k];
    const bool recordEnd = !((k == 0 && ctx.epQuintic0) || (k == N - 1 && ctx.epQuinticN));
    for (int m = 1; m < ctx.subSamples; ++m) {
      const value_type frac = value_type(m) / ctx.subSamples;
      BuildContext::MidSample ms;
      ms.k = k;
      ms.s = sA + frac * h;
      ctx.evalBasis(ms.s, ms.cs, ms.b, ms.db, ms.ddb);
      pushMid(ms, frac, recordEnd);
    }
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
    for (value_type frac : m_extraFractions[uk]) {
      BuildContext::MidSample ms;
      ms.k = k;
      ms.s = sA + frac * h;
      ms.isExtra = true;
      ctx.evalBasis(ms.s, ms.cs, ms.b, ms.db, ms.ddb);
      pushMid(ms, frac, recordEnd);
    }
  }

  // Sample interior PiecewisePolyPath breakpoints where q''' jumps or spikes.
  if (ctx.thirdOrder) {
    if (const auto* pp = dynamic_cast<const PiecewisePolyPath*>(m_path.get())) {
      const auto& breaks = pp->breakpoints();
      struct Cand {
        Eigen::Index k;
        value_type s;
        value_type frac;
        int role;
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

  // Batch-evaluate path derivatives once for all cached midSamples.
  if (!cache.midSamples.empty()) {
    const Eigen::Index M = static_cast<Eigen::Index>(cache.midSamples.size());
    Vector sVec(M);
    for (Eigen::Index m = 0; m < M; ++m)
      sVec[m] = cache.midSamples[static_cast<std::size_t>(m)].ms.s;
    cache.midDq = m_path->eval(sVec, 1);
    cache.midDdq = m_path->eval(sVec, 2);
    if (ctx.thirdOrder) cache.midDddq = m_path->eval(sVec, 3);
  }

  // Check if path may have C1 q'' jumps at breakpoints (only possible when !thirdOrder).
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
          cache.leftKnots.push_back({ms, {}, {}});
        }
      }
    }
  }
  if (!cache.leftKnots.empty()) {
    const Eigen::Index ML = static_cast<Eigen::Index>(cache.leftKnots.size());
    Vector sLeft(ML);
    for (Eigen::Index m = 0; m < ML; ++m)
      sLeft[m] = cache.leftKnots[static_cast<std::size_t>(m)].ms.s;
    cache.leftDq = m_path->eval(sLeft, 1);
    cache.leftDdq = m_path->eval(sLeft, 2);
  }
}

}  // namespace algorithm
}  // namespace vegam
