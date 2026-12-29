// TimeOpt fixed-path timing optimizer (Sundaralingam et al., "cuRoboV2-Fast",
// arXiv:2611.06913, Section III-C).
//
// Core driver, options, grid policy, third-order parameter caching, violation handling,
// problem orchestration, and grid-profile extraction. The implementation is split across:
//   - timeopt_pruner.hpp:      exact 2D (x, u) convex-envelope half-plane pruner
//   - timeopt_internal.hpp:    shared constants, RetryCache, BuildContext
//   - timeopt_grid.cpp:        B-spline/objective setup, forward-backward sweep, interior samples
//   - timeopt_model_2nd.cpp:   second-order linear constraint rows and linear SoA packing
//   - timeopt_model_3rd.cpp:   third-order nonlinear rows and endpoint QuinticSpline constraints
//   - timeopt_init.cpp:        warm starting, local capping, Phase-I feasibility fallback
//   - solver/banded_ipm.*:     banded primal-dual predictor-corrector IPM and Phase-I solver

#include "algorithm/timeopt_internal.hpp"

#include "algorithm/limit_steps.hpp"
#include "algorithm/tool_curve.hpp"
#include "algorithm/toppra3_core.hpp"
#include "algorithm/torque_curve.hpp"
#include "constraint/bounds_helpers.hpp"
#include "exact_type.hpp"
#include "parameterizer/quintic_helpers.hpp"
#include "tolerances.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vegam/constraint/joint_jerk.hpp>
#include <vegam/geometric_path/piecewise_poly_path.hpp>
#include <vegam/parameterizer/const_accel.hpp>
#include <vegam/parameterizer/quintic_spline.hpp>

namespace vegam {
namespace algorithm {
namespace {

using timeopt_detail::dot4;
using timeopt_detail::kEndpointRefinement;
using timeopt_detail::kFast2ndAccMargin;
using timeopt_detail::kFastAccMargin;
using timeopt_detail::kFastEndpointRefinement;
using timeopt_detail::kFastJerkMargin;
using timeopt_detail::kFastVelMargin;
using timeopt_detail::kSampleSpacing;

}  // namespace

TimeOptCore::TimeOptCore(const GeometricPathPtr& path, LinearConstraintPtrs constraints)
    : AlgorithmCore(path, std::move(constraints)) {
  if (!m_inputError.empty()) return;
  try {
    for (std::size_t c = 0; c < m_constraints.size(); ++c) {
      const LinearConstraint& lc = *m_constraints[c];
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
  if (options.intervals_per_segment < 0)
    throw std::invalid_argument("TimeOpt: intervals_per_segment must be nonnegative.");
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
  const int perSegment = m_options.intervals_per_segment > 0 ? m_options.intervals_per_segment
                                                             : (fastMode() ? 10 : 14);
  const int scaledMin =
      static_cast<int>(std::min<long long>(4LL * perSegment, std::numeric_limits<int>::max()));
  const int minIntervals =
      m_limitSteps->anyContinuous()
          ? kContinuousLimitIntervals
          : (m_options.intervals_per_segment > 0 ? scaledMin
                                                 : (hasThirdOrderConstraints() ? 40 : 50));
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

ReturnCode TimeOptCore::buildProblem(Problem& prob, value_type& failPos) {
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

  BuildContext ctx{prob, failPos, cache, reuseCache};
  if (ReturnCode rc = initSplineAndObjective(ctx); rc != ReturnCode::OK) return rc;
  if (ReturnCode rc = addGridSecondOrderConstraints(ctx); rc != ReturnCode::OK) return rc;
  buildForwardBackwardSweep(ctx);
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

  if (!constantAccelerationOutput()) {
    vegam::detail::limitPathAccelerations(g, xOut, aOut);
    if (prob.zeroEndA0) aOut[0] = 0.0;
    if (prob.zeroEndAN) aOut[N] = 0.0;
    try {
      m_validatedTrajectory = makeParameterizer();
    } catch (const std::invalid_argument&) {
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

ReturnCode TimeOptCore::solveIPM(const Problem& prob, Vector& r, bool closeStart) {
  solver::BandedIPM::Options opts;
  opts.tolerance = std::max<value_type>(m_options.tolerance, 1e-10);
  opts.max_iterations = m_options.max_iterations;
  const bool isWarm = (m_solveIndex > 0 && m_prevNFree == prob.nFree);
  opts.initial_mu_scale = isWarm ? 0.2 : (closeStart ? 1.0 : 300.0);

  const auto status = m_ipm.solve(prob, r, opts);
  if (status == solver::BandedIPM::Status::InitialInfeasible) {
    m_messages << "TimeOpt: initial point is not strictly feasible.\n";
    return hasThirdOrderConstraints() ? ReturnCode::ERR_FAIL_JERK_REFINEMENT
                                      : ReturnCode::ERR_FAIL_CONTROLLABLE;
  }
  return ReturnCode::OK;
}

ReturnCode TimeOptCore::solveDirect() {
  m_validatedTrajectory.reset();
  m_failedStage = -1;
  m_startVelocityInfeasible = false;

  Problem prob;
  value_type failPos = m_data.gridpoints[0];
  ReturnCode rc = buildProblem(prob, failPos);
  if (rc != ReturnCode::OK) {
    m_data.failure_position = failPos;
    if (rc == ReturnCode::ERR_FAIL_FORWARD_PASS) m_startVelocityInfeasible = true;
    return rc;
  }

  Vector r;
  bool closeStart = false;
  if (!findInitialFeasible(prob, r, failPos, closeStart)) {
    m_data.failure_position = failPos;
    m_messages << "TimeOpt: no feasible timing profile found (worst violation near s = " << failPos
               << ").\n";
    return hasThirdOrderConstraints() ? ReturnCode::ERR_FAIL_JERK_REFINEMENT
                                      : ReturnCode::ERR_FAIL_CONTROLLABLE;
  }

  rc = solveIPM(prob, r, closeStart);
  if (rc != ReturnCode::OK) return rc;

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
