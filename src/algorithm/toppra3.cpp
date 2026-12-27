// Ideas from intrinsic-core (https://github.com/intrinsic-ai/intrinsic-core):
// the iterative limit enforcement, which tightens the overshooting limits and solves again.
// No code from intrinsic-core is included.

#include "algorithm/toppra3_core.hpp"
#include "algorithm/tool_curve.hpp"
#include "algorithm/torque_curve.hpp"
#include "constraint/bounds_helpers.hpp"
#include "exact_type.hpp"
#include "log_internal.hpp"
#include "parameterizer/quintic_helpers.hpp"
#include "solver/banded_lp.hpp"
#include "tolerances.hpp"
#include "toppra3_types.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vegam/constraint/joint_acceleration.hpp>
#include <vegam/constraint/joint_jerk.hpp>
#include <vegam/parameterizer/quintic_spline.hpp>

namespace vegam {
namespace algorithm {

namespace {
constexpr value_type kUBoundInactive = 1e11;
constexpr value_type kSampleSpacing = 0.02;
constexpr value_type kVelocityDrop = 0.81;  // > 10% drop in path velocity sd
}  // namespace

Toppra3Core::ProfilePoint Toppra3Core::makePoint(value_type t) {
  const value_type t2 = t * t, t3 = t2 * t, t4 = t3 * t;
  return {t,
          2 * t3 - 3 * t2 + 1,
          -2 * t3 + 3 * t2,
          t3 - 2 * t2 + t,
          t3 - t2,
          6 * t * (1 - t),
          3 * t2 - 4 * t + 1,
          3 * t2 - 2 * t,
          6 - 12 * t,
          6 * t - 4,
          6 * t - 2,
          t4 / 2 - t3 + t,
          t3 - t4 / 2,
          t4 / 4 - 2 * t3 / 3 + t2 / 2,
          t4 / 4 - t3 / 3};
}

Toppra3Core::Toppra3Core(const GeometricPathPtr& path, LinearConstraintPtrs constraints)
    : ToppraCore(path, std::move(constraints), true),
      m_interiorCache(std::make_unique<InteriorCache>()),
      m_lp(std::make_unique<solver::BandedLP>()) {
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
        throw std::invalid_argument("TOPPRA3 only supports second- and third-order constraints.");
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

Toppra3Core::~Toppra3Core() = default;

void Toppra3Core::configureAlgorithm(const PlanOptions& options) {
  setTOPPRA3Options(options.toppra3);
}

void Toppra3Core::setTOPPRA3Options(const TOPPRA3Options& options) {
  if (options.max_iterations < 0)
    throw std::invalid_argument("TOPPRA3: max_iterations must be nonnegative.");
  if (!std::isfinite(options.tolerance) || options.tolerance < 0)
    throw std::invalid_argument("TOPPRA3: tolerance must be finite and nonnegative.");
  const bool oldFast = fastMode(), fast = options.tolerance >= 5e-4;
  const value_type targetJerk = m_customRegularization ? m_jerkRegularization : kJerkRegularization;
  const value_type targetAccel =
      m_customRegularization ? m_accelerationRegularization : kAccelerationRegularization;
  const int targetEndpoint = m_customEndpointRefinement
                                 ? m_endpointRefinement
                                 : (fast ? kFastEndpointRefinement : kEndpointRefinement);
  if (options != m_options || targetJerk != m_jerkRegularization ||
      targetAccel != m_accelerationRegularization || targetEndpoint != m_endpointRefinement) {
    m_options = options;
    m_jerkRegularization = targetJerk;
    m_accelerationRegularization = targetAccel;
    m_endpointRefinement = targetEndpoint;
    if (oldFast != fast)
      invalidateGrid();
    else {
      m_initialized = false;
      invalidateResult();
    }
  }
}

void Toppra3Core::evaluateThirdOrderConstraints(
    const vegam::detail::PathDerivativeCache& pathData) {
  m_thirdOrderParams.clear();
  m_hasLinearThirdOrder = false;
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
  for (Eigen::Index k = 0; k < N; ++k)
    if (m_dddqStart[k].size() != dof || !m_dddqStart[k].allFinite() || m_dddqEnd[k].size() != dof ||
        !m_dddqEnd[k].allFinite())
      throw std::invalid_argument(
          "The third derivative of the path is not finite or has the wrong size.");
  if (m_generalThirdOrderConstraints.empty()) return;
  const Vectors& q = pathData.eval(0);
  for (const Vector& qi : q)
    if (qi.size() != m_path->configSize() || !qi.allFinite())
      throw std::invalid_argument("The path configuration is not finite or has the wrong size.");
  const std::size_t n2 = static_cast<std::size_t>(2 * N);
  for (std::size_t c : m_generalThirdOrderConstraints) {
    const LinearConstraint& lc = *m_constraints[c];
    if (onToolCurve(c)) continue;
    if (onTorqueRate(c)) {
      const vegam::detail::TorqueCurve& tc = *torqueCurve();
      for (Eigen::Index k = 0; k < N && !m_hasLinearThirdOrder; ++k)
        for (std::size_t blk = 0; blk < tc.numBlocks() && !m_hasLinearThirdOrder; ++blk) {
          const Eigen::Index nb = tc.blockCount(blk);
          if ((tc.rateStart(k, blk).r.head(nb) != 0).any() ||
              (tc.rateEnd(k, blk).r.head(nb) != 0).any())
            m_hasLinearThirdOrder = true;
        }
      continue;
    }
    ThirdOrderConstraintParams p;
    p.cid = c;
    lc.computeThirdOrderIntervalParams(*m_path, m_limitSteps->tighterSides(c), q, m_dq, m_ddq,
                                       m_dddqStart, m_dddqEnd, p.Fa, p.Fb, p.Fc, p.Fe, p.Fd, p.G);
    const auto mixed = m_limitSteps->mixedGridSteps(c);
    if (!mixed.empty())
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
      if ((p.Fe[i].array() != 0).any()) m_hasLinearThirdOrder = true;
    }
    m_thirdOrderParams.push_back(std::move(p));
  }
}

value_type Toppra3Core::stationaryRowRatio(std::size_t cid, Eigen::Index i) const {
  if (m_constraints[cid]->order() == 2) return ToppraCore::stationaryRowRatio(cid, i);
  for (const auto& p : m_thirdOrderParams) {
    if (p.cid != cid) continue;
    value_type worst = 0;
    for (Eigen::Index side = std::max<Eigen::Index>(0, 2 * i - 1);
         side <= std::min<Eigen::Index>(2 * i, 2 * m_N - 1); ++side) {
      const value_type r = staticRowRatio(p.Fd[side], p.G[side]);
      if (std::isnan(r)) return r;
      worst = std::max(worst, r);
    }
    return worst;
  }
  return -1;
}

ParameterizerPtr Toppra3Core::makeParameterizer() const {
  if (m_data.stationary) return makeStationaryParameterizer();
  if (m_outputType == OutputType::ConstAccel) return ToppraCore::makeParameterizer();
  const Vector vs = m_data.pathVelocities();
  if (m_data.path_accelerations.size() == m_data.gridpoints.size())
    return std::make_shared<parameterizer::QuinticSpline>(m_path, m_data.gridpoints, vs,
                                                          m_data.path_accelerations);
  return std::make_shared<parameterizer::QuinticSpline>(m_path, m_data.gridpoints, vs,
                                                        m_options.zero_end_acceleration);
}

value_type Toppra3Core::currentDuration() const {
  if (m_data.stationary) return m_stationaryDuration;
  if (m_outputType == OutputType::ConstAccel) return ToppraCore::currentDuration();
  if (m_data.path_accelerations.size() == m_data.gridpoints.size())
    return duration(m_data.path_velocities_squared, m_data.path_accelerations);
  return makeParameterizer()->duration();
}

void Toppra3Core::buildSamplePoints() {
  const Eigen::Index N = m_N;
  m_points.clear();
  m_pointBegin.assign(N + 1, 0);
  m_interiorBegin.assign(N + 1, 0);
  m_interiorOfPoint.clear();
  m_interiorInterval.clear();
  std::vector<value_type> thetas;
  Eigen::Index nInterior = 0;
  const int endpointSamples = curveSolve()  ? kCurveEndpointJerkSamples
                              : fastSolve() ? kFastEndpointJerkSamples
                                            : kEndpointJerkSamples;
  for (Eigen::Index k = 0; k < N; ++k) {
    const Eigen::Index fromEnd = std::min(k, N - 1 - k);
    int n = kJerkSamples;
    if (fromEnd < 30) n = std::max(n, ((endpointSamples - 1) >> static_cast<int>(fromEnd)) + 1);
    thetas.clear();
    for (int p = 0; p < n; ++p) thetas.push_back(value_type(p) / (n - 1));
    thetas.insert(thetas.end(), m_extraSamples[k].begin(), m_extraSamples[k].end());
    std::sort(thetas.begin(), thetas.end());
    m_pointBegin[k] = static_cast<Eigen::Index>(m_points.size());
    m_interiorBegin[k] = nInterior;
    for (value_type th : thetas) {
      m_points.push_back(makePoint(th));
      if (th > 0 && th < 1) {
        m_interiorOfPoint.push_back(nInterior++);
        m_interiorInterval.push_back(k);
      } else {
        m_interiorOfPoint.push_back(-1);
      }
    }
  }
  m_pointBegin[N] = static_cast<Eigen::Index>(m_points.size());
  m_interiorBegin[N] = nInterior;
  m_interiorCache->valid = m_interiorCache->constraintsValid = m_samplesDirty = false;
}

bool Toppra3Core::handleViolation(std::size_t c, Eigen::Index k, value_type theta, value_type r) {
  if (!hasThirdOrderConstraints() || m_pointBegin.size() != static_cast<std::size_t>(m_N) + 1)
    return false;
  const LinearConstraint& lc = *m_constraints[c];
  if (lc.order() != 3) {
    bool interiorRows = lc.hasLinearInequalities();
    for (const ConstraintParams& p : m_params)
      if (p.cid == c) {
        interiorRows = p.hasLinear();
        break;
      }
    if (!interiorRows || theta <= 0 || theta >= 1 ||
        (!curveSolve() && r <= 1 + kFeasibilityTolerance))
      return false;
  }
  for (Eigen::Index p = m_pointBegin[k]; p < m_pointBegin[k + 1]; ++p)
    if (std::abs(m_points[p].theta - theta) < kSampleSpacing) return false;
  if (m_pendingSamples.size() != static_cast<std::size_t>(m_N))
    m_pendingSamples.assign(m_N, {{{0, 0}, {0, 0}}});
  const bool curves = curveSolve();
  auto& slot = m_pendingSamples[k][curves && theta >= 0.5 ? 1 : 0];
  if (r > slot.second) slot = {theta, r};
  return !(curves && r <= 1 + kFeasibilityTolerance &&
           (m_solveIndex >= 2 || (m_solveIndex >= 1 && lc.order() == 3)));
}

bool Toppra3Core::zeroDerivativeEnd(Eigen::Index e) const {
  const Vector& g = m_data.gridpoints;
  return m_dq[e].cwiseAbs().maxCoeff() <= 1e-6 * (g[m_N] - g[0]) * m_ddq[e].cwiseAbs().maxCoeff();
}

template <typename F>
void Toppra3Core::forEachThirdOrderBound(Eigen::Index k, Eigen::Index iv, bool startSide,
                                         bool intervalScale, F&& visit) const {
  const value_type tight = 1 - modelMargin(), s = m_data.gridpoints[k];
  auto scaleOf = [&](std::size_t cid) {
    return intervalScale ? std::min(limitScale(cid, iv), limitScale(cid, iv + 1))
                         : limitScale(cid, k);
  };
  if (intervalScale && !m_jointJerkConstraints.empty())
    for (Eigen::Index j = 0; j < m_dq[k].size(); ++j)
      visit(m_dq[k][j], 3 * m_ddq[k][j], m_jhi(iv, j), -m_jlo(iv, j));
  const std::size_t idx = static_cast<std::size_t>(2 * iv + (startSide ? 0 : 1));
  for (const ThirdOrderConstraintParams& prm : m_thirdOrderParams) {
    const value_type kappa = scaleOf(prm.cid);
    const Vector &Fa = prm.Fa[idx], &Fb = prm.Fb[idx], &Fd = prm.Fd[idx], &G = prm.G[idx];
    for (Eigen::Index r = 0; r < G.size(); ++r) {
      if (!std::isfinite(G[r])) continue;
      const value_type head = scaledHeadroom(kappa, G[r], Fd[r]) * tight;
      if (intervalScale ||
          head > vegam::detail::kRelativeZero * std::max<value_type>(1.0, std::abs(G[r])))
        visit(Fa[r], Fb[r], head, infty);
    }
  }
  if (const vegam::detail::TorqueCurve* tc = torqueCurve(); tc && tc->hasRate()) {
    const value_type kappa = scaleOf(tc->rateId()) * tight;
    for (std::size_t blk = 0; blk < tc->numBlocks(); ++blk) {
      const auto& rc = startSide ? tc->rateStart(iv, blk) : tc->rateEnd(iv, blk);
      const auto& lim = tc->rateLimits(iv, blk);
      for (Eigen::Index j = 0; j < tc->blockCount(blk); ++j)
        visit(rc.a[j], rc.p[j], (lim.hiMask & (1u << j)) ? kappa * lim.upper[j] : infty,
              (lim.loMask & (1u << j)) ? kappa * (-lim.lower[j]) : infty);
    }
  }
  for (const vegam::detail::ToolCurve* curve : toolCurves()) {
    if (curve->jerk()) {
      const value_type head = scaleOf(curve->constraintId(vegam::detail::ToolCurve::kJerk)) *
                              tight * curve->jerk()->limitAt(s);
      visit(curve->d1(k).norm(), 3 * curve->d2(k).norm(), head, head);
    }
    if (const auto* box = curve->box(vegam::detail::ToolCurve::kJerk)) {
      const value_type kappa =
          scaleOf(curve->boxConstraintId(vegam::detail::ToolCurve::kJerk)) * tight;
      Eigen::Vector3d lo, hi;
      const Eigen::Index m = box->count();
      box->limitsInto(s, lo.head(m), hi.head(m));
      for (Eigen::Index j = 0; j < m; ++j)
        visit(curve->d1(k)[j], 3 * curve->d2(k)[j], kappa * hi[j], kappa * (-lo[j]));
    }
  }
}

void Toppra3Core::initialPoint(Vector& x, Vector& a) const {
  const Eigen::Index N = m_N;
  const Vector& g = m_data.gridpoints;
  // At clamped ends (q' == 0), cap initial x by the S-curve sd^2 = 2.25 K^(2/3) |s - s_e|^(2/3).
  for (int end = 0; end < 2; ++end) {
    const Eigen::Index e = end == 0 ? 0 : N, k = end == 0 ? 0 : N - 1;
    if (!hasThirdOrderConstraints() || !zeroDerivativeEnd(e)) continue;
    value_type K = infty;
    const value_type sign = end == 0 ? 1.0 : -1.0;
    forEachThirdOrderBound(e, k, end == 0, true,
                           [&](value_type, value_type fb, value_type hi, value_type lo) {
                             if (sign * fb > 0 && hi > 0) K = std::min(K, hi / (sign * fb));
                             if (-sign * fb > 0 && lo > 0) K = std::min(K, lo / (-sign * fb));
                           });
    if (!std::isfinite(K)) continue;
    const value_type C = 2.25 * std::pow(K, 2.0 / 3.0);
    const Eigen::Index step = end == 0 ? 1 : -1;
    for (Eigen::Index i = e + step; i > 0 && i < N; i += step) {
      const value_type cap = C * std::pow(std::abs(g[i] - g[e]), 2.0 / 3.0);
      if (!(cap < x[i])) break;
      x[i] = cap;
    }
  }
  // Forward and backward jerk-limited S-curve sweeps out of rest-to-rest ends (and interior
  // drops when no second-order acceleration constraint bounds the profile).
  const bool hasHigherOrderCurve =
      torqueCurve() != nullptr ||
      std::any_of(toolCurves().begin(), toolCurves().end(), [](const vegam::detail::ToolCurve* c) {
        return c->hasAcceleration() || c->hasJerk();
      });
  if (curveSolve() && hasHigherOrderCurve && m_jerkWeight.size() == N + 1) {
    const bool interiorSweep =
        m_knotRows.empty() &&
        std::none_of(toolCurves().begin(), toolCurves().end(),
                     [](const vegam::detail::ToolCurve* c) { return c->hasAcceleration(); });
    for (const bool forward : {true, false}) {
      const bool startZeroA =
          m_options.zero_end_acceleration && !zeroDerivativeEnd(forward ? 0 : N);
      if (!startZeroA && !interiorSweep) continue;
      value_type acc = startZeroA ? value_type(0) : infty;
      for (Eigen::Index step = 0; step < N; ++step) {
        const Eigen::Index cur = forward ? step : N - step, nxt = forward ? step + 1 : N - 1 - step,
                           k = forward ? step : N - 1 - step;
        const value_type h = g[k + 1] - g[k], w = std::min(m_jerkWeight[cur], m_jerkWeight[nxt]);
        if (!(std::isfinite(acc) && w > 0 && h > 0)) {
          if (!interiorSweep) break;
          acc = h > 0 ? std::max<value_type>(0.0, (x[nxt] - x[cur]) / (2 * h)) : 0;
          continue;
        }
        const value_type K = 1 / w, v0 = std::sqrt(std::max(x[cur], 0.0));
        value_type t = std::min({std::cbrt(6 * h / K), v0 > 0 ? h / v0 : infty,
                                 acc > 0 ? std::sqrt(2 * h / acc) : infty});
        for (int it = 0; it < 5; ++it)
          if (const value_type df = (0.5 * K * t + acc) * t + v0; df > 0)
            t -= (((K / 6 * t + 0.5 * acc) * t + v0) * t - h) / df;
        const value_type vCap = v0 + (acc + 0.5 * K * t) * t, xCap = vCap * vCap;
        if (std::isfinite(xCap) && xCap < x[nxt]) {
          x[nxt] = xCap;
          acc += K * t;
        } else if (!interiorSweep) {
          break;
        } else {
          acc = std::min(acc + K * t, std::max<value_type>(0.0, (x[nxt] - x[cur]) / (2 * h)));
        }
      }
    }
    bool smooth = interiorSweep;
    const value_type L = g[N] - g[0], wMin = m_jerkWeight.minCoeff();
    if (m_options.zero_end_acceleration && x[0] == 0 && x[N] == 0 && !zeroDerivativeEnd(0) &&
        !zeroDerivativeEnd(N) && L > 0 && wMin > 0)
      if (const value_type xCap = std::pow(0.3 * L * L / wMin, 2.0 / 3.0); std::isfinite(xCap))
        for (Eigen::Index k = 1; k < N; ++k)
          if (xCap < x[k]) {
            x[k] = xCap;
            smooth = true;
          }
    for (int pass = 0; smooth && pass < 16; ++pass) {
      bool changed = false;
      for (Eigen::Index step = 1; step < N; ++step) {
        const Eigen::Index k = (pass & 1) == 0 ? step : N - step;
        const value_type w = m_jerkWeight[k], hL = g[k] - g[k - 1], hR = g[k + 1] - g[k];
        if (!(w > 0 && x[k] > 0)) continue;
        const value_type avg = (hR * x[k - 1] + hL * x[k + 1]) / (hL + hR);
        if (const value_type cap = avg + (2 / w) * hL * hR / std::sqrt(x[k]);
            avg < x[k] && cap < x[k]) {
          x[k] = cap;
          changed = true;
        }
      }
      if (!changed) break;
    }
  }
  a = vegam::detail::computePathAccelerations(g, x, m_options.zero_end_acceleration);
}

ReturnCode Toppra3Core::refine() {
  const Vector x = m_data.path_velocities_squared, a = m_data.path_accelerations;
  const vegam::detail::MessageLog messages = m_messages;
  auto refineChecked = [&](bool allowLocal) {
    const ReturnCode status = refineImpl(allowLocal);
    if (status != ReturnCode::OK) return status;
    if (!constantAccelerationOutput()) {
      try {
        m_validatedTrajectory = makeParameterizer();
      } catch (const std::invalid_argument& error) {
        m_validatedTrajectory.reset();
        m_messages << "TOPPRA3: " << error.what() << '\n';
        return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
      }
    }
    m_previousX = m_data.path_velocities_squared;
    m_previousA = m_data.path_accelerations;
    m_previousLimitScale = m_limitScale;
    return ReturnCode::OK;
  };
  auto restore = [&] {
    m_messages = messages;
    m_data.path_velocities_squared = x;
    m_data.path_accelerations = a;
  };
  ReturnCode rc = refineChecked(true);
  if (rc != ReturnCode::OK && m_localResolve) {
    restore();
    rc = refineChecked(false);
  }
  if (rc != ReturnCode::OK && fastMode() && !m_customRegularization) {
    restore();
    struct StrictGuard {
      Toppra3Core* self;
      ~StrictGuard() {
        self->m_strictFallback = false;
        self->m_samplesDirty = true;
      }
    } guard{this};
    m_strictFallback = m_samplesDirty = true;
    rc = refineChecked(false);
  }
  return rc;
}

ReturnCode Toppra3Core::prepareRefinementModel() {
  const Eigen::Index N = m_N, dof = m_path->dof();
  const bool freeA0 = !m_options.zero_end_acceleration || zeroDerivativeEnd(0);
  const bool freeAN = !m_options.zero_end_acceleration || zeroDerivativeEnd(N);
  m_colOf.assign(2 * (N + 1), -1);
  Eigen::Index ncols = 0;
  for (Eigen::Index g = 0; g < 2 * (N + 1); ++g) {
    const Eigen::Index k = g / 2;
    const bool is_x = (g % 2) == 0;
    if (!((k == 0 && (is_x || !freeA0)) || (k == N && (is_x || !freeAN)))) m_colOf[g] = ncols++;
  }

  const bool sameGrid = m_solveIndex > 0 && m_pointBegin.size() == static_cast<std::size_t>(N + 1);
  if (!sameGrid) {
    m_extraSamples.assign(N, {});
    m_pendingSamples.clear();
    m_samplesDirty = true;
  }
  m_newSampleIntervals.assign(N, 0);
  if (m_pendingSamples.size() == static_cast<std::size_t>(N)) {
    auto addSample = [&](Eigen::Index k, value_type th) {
      for (Eigen::Index p = m_pointBegin[k]; p < m_pointBegin[k + 1]; ++p)
        if (std::abs(m_points[p].theta - th) < kSampleSpacing) return;
      for (value_type ex : m_extraSamples[k])
        if (std::abs(ex - th) < kSampleSpacing) return;
      m_extraSamples[k].push_back(th);
      m_samplesDirty = true;
    };
    for (Eigen::Index k = 0; k < N; ++k) {
      const auto& pair = m_pendingSamples[k];
      if (!(pair[0].second > 0) && !(pair[1].second > 0)) continue;
      m_newSampleIntervals[k] = 1;
      if (pair[0].second > 0) addSample(k, pair[0].first);
      if (pair[1].second > 0) addSample(k, pair[1].first);
    }
    if (curveSolve()) {
      for (Eigen::Index k = 0; k < N; ++k) {
        const auto& pair = m_pendingSamples[k];
        if (pair[0].second > 1 + kFeasibilityTolerance && pair[0].first < 0.35 && k > 0)
          addSample(k - 1, 0.75);
        if (pair[1].second > 1 + kFeasibilityTolerance && pair[1].first > 0.65 && k + 1 < N)
          addSample(k + 1, 0.25);
      }
    }
    m_pendingSamples.clear();
  }
  const bool rebuiltSamples = m_samplesDirty;
  if (m_samplesDirty) buildSamplePoints();
  const bool hasPrevScale = sameGrid && m_previousLimitScale.size() == m_constraints.size();
  auto scaleChanged = [&](std::size_t c) {
    return !hasPrevScale || m_previousLimitScale[c].size() != N + 1 ||
           m_limitScale[c] != m_previousLimitScale[c];
  };
  bool anyScaleChanged = !hasPrevScale;
  for (std::size_t c = 0; !anyScaleChanged && c < m_constraints.size(); ++c)
    anyScaleChanged = scaleChanged(c);
  if (!sameGrid || rebuiltSamples)
    m_interiorCache->valid = m_interiorCache->constraintsValid = false;
  if (!anyScaleChanged) return ReturnCode::OK;

  if (!sameGrid) {
    m_interiorCache->directAccels.clear();
    m_interiorCache->evals.clear();
    for (std::size_t idx = 0; idx < m_params.size(); ++idx) {
      const ConstraintParams& prm = m_params[idx];
      if (!prm.hasLinear() || onToolCurve(prm.cid) || onTorqueCurve(prm.cid)) continue;
      const LinearConstraint& lc = *m_constraints[prm.cid];
      if (const auto* acc = detail::exactCast<constraint::JointAcceleration>(lc);
          acc && (prm.constantF || m_limitSteps->constantInIntervals(prm.cid))) {
        DirectAccelEval da{idx, prm.constantF, {}};
        if (!prm.constantF) {
          da.intervalG.resize(2 * dof, N);
          Vector lo(dof), hi(dof);
          for (Eigen::Index k = 0; k < N; ++k) {
            acc->limitsInto(m_data.gridpoints[k] + 0.5 * m_deltas[k], lo, hi);
            da.intervalG.col(k) << hi, -lo;
          }
        }
        m_interiorCache->directAccels.push_back(std::move(da));
        continue;
      }
      m_interiorCache->evals.push_back({idx, prm.constantF, {}, {}, {}, {}});
    }
  }
  const bool rebuildJerk = !sameGrid || std::any_of(m_jointJerkConstraints.begin(),
                                                    m_jointJerkConstraints.end(), scaleChanged);
  if (!m_jointJerkConstraints.empty() && rebuildJerk) {
    m_jlo.setConstant(N, dof, -infty);
    m_jhi.setConstant(N, dof, infty);
    Vector lo0(dof), hi0(dof), lom(dof), him(dof), lo1(dof), hi1(dof);
    for (std::size_t c : m_jointJerkConstraints) {
      const auto& jc = static_cast<const constraint::JointJerk&>(*m_constraints[c]);
      const bool fixed = !jc.isPositionDependent(),
                 constIn = fixed || m_limitSteps->constantInIntervals(c);
      if (fixed) jc.limitsInto(m_data.gridpoints[0], lo0, hi0);
      for (Eigen::Index k = 0; k < N; ++k) {
        const value_type kappa =
            (1 - modelMargin()) * std::min(limitScale(c, k), limitScale(c, k + 1));
        if (!fixed) {
          if (constIn) {
            jc.limitsInto(m_data.gridpoints[k] + 0.5 * m_deltas[k], lo0, hi0);
          } else {
            const value_type s0 = m_data.gridpoints[k], s1 = m_data.gridpoints[k + 1];
            jc.limitsInto(s0, lo0, hi0);
            jc.limitsInto(0.5 * (s0 + s1), lom, him);
            jc.limitsInto(s1, lo1, hi1);
            lo0 = lo0.cwiseMax(lom).cwiseMax(lo1);
            hi0 = hi0.cwiseMin(him).cwiseMin(hi1);
          }
        }
        for (Eigen::Index j = 0; j < dof; ++j) {
          m_jlo(k, j) = std::max(m_jlo(k, j), lo0[j] < 0 ? kappa * lo0[j] : lo0[j]);
          m_jhi(k, j) = std::min(m_jhi(k, j), hi0[j] > 0 ? kappa * hi0[j] : hi0[j]);
        }
      }
    }
    for (Eigen::Index k = 0; k < N; ++k)
      if ((m_jlo.row(k).array() > m_jhi.row(k).array()).any()) {
        m_messages << "TOPPRA3: infeasible joint jerk limits.\n";
        return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
      }
    for (Eigen::Index j = 0; j < dof; ++j)
      if (m_jlo.col(j).isZero(0) && m_jhi.col(j).isZero(0) &&
          std::any_of(m_dq.begin(), m_dq.end(), [j](const Vector& dq) { return dq[j] != 0; })) {
        m_messages << "Joint " << j << " moves but its jerk limit is zero.\n";
        return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
      }
  }
  if (!sameGrid)
    for (const ThirdOrderConstraintParams& prm : m_thirdOrderParams)
      for (std::size_t i = 0; i < prm.G.size(); ++i)
        for (Eigen::Index r = 0; r < prm.G[i].size(); ++r) {
          const value_type g = prm.G[i][r];
          if (std::isinf(g) && g < 0) {
            m_messages << "TOPPRA3: infeasible third-order constraint.\n";
            return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
          }
          if (prm.Fa[i][r] == 0 && prm.Fb[i][r] == 0 && prm.Fc[i][r] == 0 && prm.Fe[i][r] == 0) {
            const value_type fd = prm.Fd[i][r];
            if (g - fd < -vegam::detail::kRelativeZero *
                             std::max<value_type>({1.0, std::abs(g), std::abs(fd)})) {
              m_messages << "TOPPRA3: infeasible third-order constraint "
                            "(static offset exceeds limit).\n";
              return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
            }
          }
        }

  if (!sameGrid && (m_jerkRegularization > 0 || curveSolve())) {
    m_jerkWeight.setZero(N + 1);
    for (Eigen::Index k = 0; k <= N; ++k) {
      if (!m_jointJerkConstraints.empty()) {
        const Eigen::Index i = std::min(k, N - 1);
        for (Eigen::Index j = 0; j < dof; ++j)
          if (const value_type head = std::max(m_jhi(i, j), -m_jlo(i, j));
              head > 0 && std::isfinite(head))
            m_jerkWeight[k] = std::max(m_jerkWeight[k], std::abs(m_dq[k][j]) / head);
      }
      auto accum = [&](Eigen::Index iv, bool startSide) {
        forEachThirdOrderBound(k, iv, startSide, false,
                               [&](value_type fa, value_type, value_type hi, value_type lo) {
                                 const value_type afa = std::abs(fa);
                                 if (hi > 0 && std::isfinite(hi))
                                   m_jerkWeight[k] = std::max(m_jerkWeight[k], afa / hi);
                                 if (lo > 0 && std::isfinite(lo))
                                   m_jerkWeight[k] = std::max(m_jerkWeight[k], afa / lo);
                               });
      };
      if (k < N) accum(k, true);
      if (k > 0) accum(k - 1, false);
    }
  } else if (!sameGrid && m_accelerationRegularization > 0) {
    m_jerkWeight.setZero(N + 1);
  }

  const bool rebuildKnots =
      !sameGrid || std::any_of(m_params.begin(), m_params.end(), [&](const ConstraintParams& p) {
        return scaleChanged(p.cid) && ((p.hasLinear() && !onToolCurve(p.cid)) || p.hasUbounds);
      });
  if (rebuildKnots) {
    m_knotRows.clear();
    m_knotRowBegin.assign(static_cast<std::size_t>(N) + 2, 0);
    for (Eigen::Index k = 0; k <= N; ++k) {
      m_knotRowBegin[static_cast<std::size_t>(k)] = m_knotRows.size();
      for (const ConstraintParams& p : m_params) {
        if (!p.hasLinear() || onToolCurve(p.cid)) continue;
        const value_type kappa = limitScale(p.cid, k);
        const value_type *fa = p.Fa.col(k).data(), *fb = p.Fb.col(k).data(),
                         *fc = p.hasStaticFc() ? p.Fc.col(k).data() : nullptr,
                         *g = p.G.col(k).data();
        for (Eigen::Index r = 0; r < p.G.rows(); ++r)
          m_knotRows.push_back({fb[r], fa[r], scaledHeadroom(kappa, g[r], fc ? fc[r] : 0.0),
                                std::abs(kappa * g[r]), k});
      }
      if (m_uBounds[k][0] > -kUBoundInactive)
        m_knotRows.push_back({0, -1, -m_uBounds[k][0], std::abs(m_uBounds[k][0]), k});
      if (m_uBounds[k][1] < kUBoundInactive)
        m_knotRows.push_back({0, 1, m_uBounds[k][1], std::abs(m_uBounds[k][1]), k});
    }
    m_knotRowBegin[static_cast<std::size_t>(N) + 1] = m_knotRows.size();
  }

  if (!sameGrid && m_accelerationRegularization > 0) {
    m_accelWeight.setZero(N + 1);
    Vector lo = Vector::Constant(N + 1, -infty), hi = Vector::Constant(N + 1, infty);
    for (const KnotRow& row : m_knotRows) {
      if (row.ca > 0)
        hi[row.k] = std::min(hi[row.k], row.rhs / row.ca);
      else if (row.ca < 0)
        lo[row.k] = std::max(lo[row.k], row.rhs / row.ca);
    }
    for (Eigen::Index k = 0; k <= N; ++k)
      if (std::isfinite(hi[k] - lo[k]) && hi[k] > lo[k]) m_accelWeight[k] = 2 / (hi[k] - lo[k]);
  } else if (!sameGrid && m_jerkRegularization > 0) {
    m_accelWeight.setZero(N + 1);
  }
  if (!sameGrid || std::any_of(m_params.begin(), m_params.end(), [&](const ConstraintParams& p) {
        return p.hasXbounds && scaleChanged(p.cid);
      }))
    buildVelocityHulls();
  return ReturnCode::OK;
}

struct Toppra3Core::RefinementState {
  Vector xbest, abest, xfeas, afeas, xnew, anew;
  value_type Cbest = infty, Vbest = infty, Cfeas = infty, initThirdOrderViolation = -1, rho = 0.5;
  int it = 0;
  bool converged = false;
};

void Toppra3Core::initializeWarmStart(Vector& xbest, Vector& abest,
                                      std::vector<value_type>* initViolations,
                                      value_type* initThirdOrderViolation) {
  const Eigen::Index N = m_N;
  m_liftedStops.clear();
  if (initViolations) initViolations->clear();
  if (initThirdOrderViolation) *initThirdOrderViolation = -1;
  xbest = m_data.path_velocities_squared;
  if (m_solveIndex == 0 || m_previousX.size() != xbest.size()) {
    initialPoint(xbest, abest);
    if (m_colOf[1] < 0) abest[0] = 0;
    if (m_colOf[2 * N + 1] < 0) abest[N] = 0;
    return;
  }
  std::vector<char> dropped(N + 1, 0);
  auto prep = [&](const Vector& x, Vector& a) {
    bool any = false;
    for (Eigen::Index k = 0; k <= N; ++k) {
      dropped[k] = x[k] < kVelocityDrop * m_previousX[k];
      any = any || dropped[k];
    }
    vegam::detail::limitPathAccelerations(m_data.gridpoints, x, a, dropped);
    if (m_colOf[1] < 0) a[0] = 0;
    if (m_colOf[2 * N + 1] < 0) a[N] = 0;
    return any;
  };
  Vector xClamp = xbest.cwiseMin(m_previousX), aClamp = m_previousA;
  const bool anyDropped = prep(xClamp, aClamp);
  Vector xVel = m_previousX.cwiseMin(m_xUpperAtGridpoints);
  if ((xVel - xClamp).cwiseAbs().maxCoeff() == 0) {
    xbest = std::move(xClamp);
    abest = std::move(aClamp);
    return;
  }
  Vector aVel = m_previousA;
  prep(xVel, aVel);
  std::vector<value_type> velViol;
  value_type velV3 = -1;
  const value_type vVel = modelViolation(xVel, aVel, true, &velViol, &velV3);
  bool useVel = std::isfinite(vVel);
  if (useVel && (anyDropped || !(vVel <= 0.25))) {
    std::vector<value_type> clampViol;
    value_type clampV3 = -1;
    if (modelViolation(xClamp, aClamp, true, &clampViol, &clampV3) < vVel) {
      useVel = false;
      if (initViolations) *initViolations = std::move(clampViol);
      if (initThirdOrderViolation) *initThirdOrderViolation = clampV3;
    }
  }
  if (useVel) {
    if (anyDropped) {
      const value_type stop = ToppraCore::velocityDipThreshold();
      for (Eigen::Index k = 1; k < N; ++k)
        if (xClamp[k] <= stop * std::min(xClamp[k - 1], xClamp[k + 1]) && xVel[k] > xClamp[k])
          m_liftedStops.push_back(k);
    }
    xbest = std::move(xVel);
    abest = std::move(aVel);
    if (initViolations) *initViolations = std::move(velViol);
    if (initThirdOrderViolation) *initThirdOrderViolation = velV3;
  } else {
    xbest = std::move(xClamp);
    abest = std::move(aClamp);
  }
}

void Toppra3Core::setLocalRadii(const Vector& x, const Vector& a, const Vector& x0,
                                const Vector& a0) {
  Vector step(m_N + 1);
  for (Eigen::Index k = 0; k <= m_N; ++k) {
    const Eigen::Index cx = m_colOf[2 * k], ca = m_colOf[2 * k + 1];
    step[k] = std::max(cx < 0 ? 0 : std::abs(x[k] - x0[k]) / m_scale[cx],
                       ca < 0 ? 0 : std::abs(a[k] - a0[k]) / m_scale[ca]);
  }
  m_localRadius.resize(m_N + 1);
  for (Eigen::Index k = 0; k <= m_N; ++k) {
    value_type top = step[k];
    if (k > 0) top = std::max(top, step[k - 1]);
    if (k < m_N) top = std::max(top, step[k + 1]);
    m_localRadius[k] = std::max(kMinLocalRadius, kLocalRadiusFactor * top);
  }
}

bool Toppra3Core::solveSubproblemChecked(const Vector& xbar, const Vector& abar,
                                         const SubproblemParams& params, Vector& xnew,
                                         Vector& anew) {
  if (solveSubproblem(xbar, abar, params, xnew, anew)) return true;
  if (m_localRadius.size() == 0) return false;
  m_localRadius.resize(0);
  return solveSubproblem(xbar, abar, params, xnew, anew);
}

ReturnCode Toppra3Core::runContinuationPhase(RefinementState& st, value_type tolV,
                                             value_type tolT) {
  value_type lambda =
      1 + (st.initThirdOrderViolation >= 0 ? st.initThirdOrderViolation
                                           : modelViolation(st.xbest, st.abest, false));
  value_type hull = velocityHullViolation(st.xbest, st.abest);
  const bool fast = fastSolve(), curves = curveSolve();
  value_type kappa = curves ? kCurveContinuationFactor
                     : fast ? kFastContinuationFactor
                            : kContinuationFactor;
  while (lambda > 1 + tolV && st.it < m_options.max_iterations) {
    ++st.it;
    const value_type target = std::max(1.0, lambda / kappa);
    const value_type shrinkExp = m_hasLinearThirdOrder ? -2.0 : -2.0 / 3.0;
    const value_type radius = m_adaptedGrid.size() > 0 && m_enforcementSolves == 0 && target == 1
                                  ? std::min(st.rho, kTrustRegion * std::sqrt(lambda - 1))
                                  : st.rho;
    const bool shrinkFloor =
        curves || (m_gridRefinement > 0 && radius < 0.05 && lambda <= 1 + 2 * tolV);
    const value_type rho1 =
        std::max(radius, 1 - (shrinkFloor ? 1.0 : 0.9) * std::pow(lambda / target, shrinkExp));
    const value_type targetOneTol =
        limitsEnforced() ? value_type(5e-3) : std::min<value_type>(1e-3, 0.25 * tolV);
    const value_type lpTol =
        (curves && st.rho >= kTrustRegion)
            ? (target > 1.1 ? 1e-1 : (target > 1.0 ? 5e-2 : targetOneTol))
            : ((fast && st.rho >= kTrustRegion) ? (target > 1.0 ? 1e-2 : 1e-3)
                                                : (target > 1.0 ? 1e-5 : 1e-6));
    SubproblemParams params{
        rho1, target, 1.0, 1.0, false, lpTol, curves && target > 1.1 && st.rho >= kTrustRegion};
    bool solved = solveSubproblemChecked(st.xbest, st.abest, params, st.xnew, st.anew);
    if (!solved && m_localResolve) return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
    if (!solved) {
      params.elastic = true;
      params.skipInterior = false;
      params.lpTolerance = std::min<value_type>(params.lpTolerance, fast ? 1e-5 : 1e-6);
      solved = solveSubproblem(st.xbest, st.abest, params, st.xnew, st.anew);
    }
    const value_type hullNew = solved ? velocityHullViolation(st.xnew, st.anew) : infty;
    value_type v3New = infty, vFullNew = infty;
    if (solved && hullNew <= std::max(tolV, hull) + 0.02) {
      if (target == 1.0)
        vFullNew = modelViolation(st.xnew, st.anew, true, nullptr, &v3New);
      else
        v3New = modelViolation(st.xnew, st.anew, false);
    }
    const value_type R = std::isfinite(v3New) ? 1 + v3New : infty;
    VEGAM_LOG_DEBUG("SLP continuation it " << st.it << " lambda " << lambda << " target " << target
                                           << " R " << R << " lp its " << m_lp->iterations()
                                           << " rows " << m_lp->nbRows());
    if (R < lambda) {
      const value_type C = objective(st.xnew, st.anew);
      const bool stalled = target == 1 && lambda <= 1 + 10 * tolV && st.Cbest < infty &&
                           std::abs(st.Cbest - C) < tolT * st.Cbest;
      const Vector prevX = st.xbest, prevA = st.abest;
      st.xbest = st.xnew;
      st.abest = st.anew;
      st.Cbest = C;
      st.Vbest = R - 1;
      hull = hullNew;
      lambda = std::max(1.0, R);
      st.rho = std::min(1.5 * st.rho, kMaxTrustRegion);
      if (R <= 1 + tolV) {
        st.Vbest = target == 1.0 ? vFullNew : modelViolation(st.xnew, st.anew, true);
        if (curves && target == 1 && st.Vbest <= std::max(tolV, kFeasibilityTolerance))
          setLocalRadii(st.xnew, st.anew, prevX, prevA);
        if (st.Vbest <= tolV) {
          st.Cfeas = C;
          st.xfeas = st.xnew;
          st.afeas = st.anew;
          const bool shorten = params.elastic && curves;
          if (stalled || (m_solveIndex > 0 && !shorten) || m_options.stop_at_first_valid)
            st.converged = true;
        }
      }
    } else {
      kappa = std::max(1.0, std::sqrt(kappa));
      st.rho *= 0.5;
      if (st.rho < kMinTrustRegion) {
        m_messages << "TOPPRA3: could not find a jerk-feasible profile (violation ratio " << lambda
                   << ").\n";
        return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
      }
    }
  }
  return ReturnCode::OK;
}

ReturnCode Toppra3Core::runOptimizationPhase(RefinementState& st, value_type tolV,
                                             value_type tolT) {
  auto merit = [&](value_type C, value_type V) { return C * (1 + std::max(0.0, V - tolV)); };
  const Eigen::Index N = m_N;
  const bool fast = fastSolve(), curves = curveSolve();
  st.rho = std::clamp(st.rho, kTrustRegion, kMaxTrustRegion);
  const bool canTightenMore = limitsEnforced() && m_solveIndex + 1 < m_enforcement.max_iterations;
  const value_type fallbackCap = fast ? 1e-5 : 1e-7;
  bool first = st.Cbest == infty;
  value_type prevC = st.Cbest;
  for (; !st.converged && st.it < m_options.max_iterations; ++st.it) {
    const bool nearConv =
        !first && st.Vbest <= tolV && std::abs(prevC - st.Cbest) < 10 * tolT * st.Cbest;
    const value_type curveTol = canTightenMore
                                    ? value_type(5e-3)
                                    : std::min<value_type>(nearConv ? 5e-5 : 2e-4, 0.1 * tolV);
    const value_type lpTol =
        curves ? (st.rho >= kTrustRegion
                      ? curveTol
                      : (st.rho >= 0.05 ? std::min<value_type>(curveTol, 1e-4)
                                        : (canTightenMore ? 1e-6 : (nearConv ? 1e-8 : 1e-7))))
               : ((fast && st.rho >= kTrustRegion)
                      ? (canTightenMore ? 1e-4 : (nearConv ? 1e-8 : 1e-7))
                      : (canTightenMore ? 1e-6 : (nearConv ? 1e-8 : 1e-7)));
    bool solved = solveSubproblemChecked(st.xbest, st.abest, {st.rho, 1.0, 0.5, 1.0, false, lpTol},
                                         st.xnew, st.anew);
    if (!solved && m_localResolve) return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
    if (!solved)
      solved = solveSubproblem(st.xbest, st.abest,
                               {st.rho, 1 + tolV, 0.5, 0.5, false, std::min(lpTol, fallbackCap)},
                               st.xnew, st.anew);
    if (!solved)
      solved = solveSubproblem(st.xbest, st.abest,
                               {st.rho, 1.0, 0.5, 1.0, true, std::min(lpTol, fallbackCap)}, st.xnew,
                               st.anew);
    if (!solved) {
      st.rho *= 0.5;
      if (st.rho < kMinTrustRegion) break;
      continue;
    }
    value_type C = objective(st.xnew, st.anew), V = modelViolation(st.xnew, st.anew, true);
    bool backtracked = false;
    if (!first && st.Vbest <= tolV && V > tolV && C < st.Cbest &&
        (curves ? (merit(C, V) >= merit(st.Cbest, st.Vbest) || st.Cbest - C < tolT * st.Cbest)
                : (st.Cbest - C < tolT * st.Cbest && merit(C, V) >= merit(st.Cbest, st.Vbest)))) {
      const Vector dx = st.xnew - st.xbest, da = st.anew - st.abest;
      for (value_type alpha = 0.5; alpha >= 1.0 / 32; alpha *= 0.5) {
        Vector x = st.xbest + alpha * dx, a = st.abest + alpha * da;
        const value_type cost = objective(x, a);
        if (!(cost < st.Cbest)) continue;
        const value_type v = modelViolation(x, a, true);
        if (!(v <= tolV)) continue;
        st.xnew = std::move(x);
        st.anew = std::move(a);
        C = cost;
        V = v;
        st.rho *= alpha;
        backtracked = true;
        break;
      }
    }
    VEGAM_LOG_DEBUG("SLP it " << st.it << " rho " << st.rho << " cost " << C << " V " << V
                              << " lp its " << m_lp->iterations() << " rows " << m_lp->nbRows());
    if (V <= tolV && C < st.Cfeas) {
      st.Cfeas = C;
      st.xfeas = st.xnew;
      st.afeas = st.anew;
    }
    const bool better = first || (curves && V <= tolV && st.Vbest > tolV) ||
                        merit(C, V) < merit(st.Cbest, st.Vbest);
    st.converged = (!first && V <= tolV && std::abs(st.Cbest - C) < tolT * st.Cbest) ||
                   ((m_solveIndex > 0 || m_options.stop_at_first_valid) && V <= tolV);
    if (better) {
      prevC = st.Cbest;
      if (curves && V <= std::max(tolV, kFeasibilityTolerance))
        setLocalRadii(st.xnew, st.anew, st.xbest, st.abest);
      st.xbest = st.xnew;
      st.abest = st.anew;
      st.Cbest = C;
      st.Vbest = V;
      if (!backtracked && (V <= 0.25 * tolV || (curves && V <= tolV)))
        st.rho = std::min((V <= 0.25 * tolV ? 1.5 : 1.25) * st.rho, kMaxTrustRegion);
      first = false;
    } else {
      value_type step = 0;
      for (Eigen::Index g = 0; g < 2 * (N + 1); ++g)
        if (const Eigen::Index col = m_colOf[g]; col >= 0) {
          const auto& cur = (g % 2 == 0) ? st.xnew : st.anew;
          const auto& old = (g % 2 == 0) ? st.xbest : st.abest;
          step = std::max(step, std::abs(cur[g / 2] - old[g / 2]) / m_scale[col]);
        }
      st.rho = 0.5 * std::min(st.rho, step);
    }
    if (st.converged || st.rho < kMinTrustRegion) break;
  }
  return ReturnCode::OK;
}

ReturnCode Toppra3Core::refineImpl(bool allowLocal) {
  m_localResolve = false;
  if (!hasThirdOrderConstraints()) {
    m_data.path_accelerations = vegam::detail::computePathAccelerations(
        m_data.gridpoints, m_data.path_velocities_squared, m_options.zero_end_acceleration);
    return ReturnCode::OK;
  }
  if (const ReturnCode prepared = prepareRefinementModel(); prepared != ReturnCode::OK)
    return prepared;

  RefinementState st;
  st.rho = kTrustRegion;
  std::vector<value_type> initViolations;
  initializeWarmStart(st.xbest, st.abest, &initViolations, &st.initThirdOrderViolation);
  if (allowLocal && m_solveIndex > 0 && m_tuning.local_resolve_window > 0 &&
      m_previousX.size() == st.xbest.size())
    m_localResolve = restrictToChanges(
        st.xbest, st.abest, &st.initThirdOrderViolation,
        initViolations.size() == static_cast<std::size_t>(m_N) ? &initViolations : nullptr);
  m_localRadius.resize(0);
  m_regularizationTime = duration(st.xbest, st.abest);
  if (!std::isfinite(m_regularizationTime)) {
    m_messages << "TOPPRA3: initial profile has non-finite duration.\n";
    return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
  }

  const bool canTightenMore = limitsEnforced() && m_solveIndex + 1 < m_enforcement.max_iterations;
  const value_type tolV = limitsEnforced() ? kFeasibilityTolerance : modelMargin();
  const value_type tolT =
      canTightenMore ? std::max<value_type>(m_options.tolerance, curveSolve() ? 2e-3 : 3e-4)
                     : m_options.tolerance;

  ReturnCode rc = runContinuationPhase(st, tolV, tolT);
  if (rc == ReturnCode::OK) rc = runOptimizationPhase(st, tolV, tolT);
  if (rc != ReturnCode::OK) return rc;

  if (st.xfeas.size() > 0) {
    st.xbest = st.xfeas;
    st.abest = st.afeas;
  } else if (!limitsEnforced() || curveSolve()) {
    const value_type violation = modelViolation(st.xbest, st.abest, true);
    const value_type limit = limitsEnforced() ? value_type(0.05) : tolV;
    if (!(violation <= limit)) {
      m_messages << "TOPPRA3: the jerk refinement found no profile within the third-order limits "
                    "(programs solved: "
                 << st.it << ", relative violation " << violation
                 << "). Raise TOPPRA3Options::max_iterations or enable the limit enforcement.\n";
      return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
    }
  }
  m_data.path_velocities_squared = st.xbest;
  m_data.path_accelerations = st.abest;
  return ReturnCode::OK;
}

bool Toppra3Core::restrictToChanges(const Vector& x, const Vector& a,
                                    value_type* thirdOrderViolation,
                                    const std::vector<value_type>* precomputedViolations) {
  const Eigen::Index N = m_N;
  if (m_previousLimitScale.size() != m_constraints.size() ||
      m_newSampleIntervals.size() != static_cast<std::size_t>(N))
    return false;
  for (const Vector& scale : m_previousLimitScale)
    if (scale.size() != N + 1) return false;
  std::vector<char> changed(N + 1, 0);
  for (std::size_t c = 0; c < m_constraints.size(); ++c)
    for (Eigen::Index k = 0; k <= N; ++k)
      if (limitScale(c, k) != m_previousLimitScale[c][k]) changed[k] = 1;
  for (Eigen::Index k = 0; k <= N; ++k)
    if (x[k] != m_previousX[k] || a[k] != m_previousA[k]) changed[k] = 1;
  for (Eigen::Index k = 0; k < N; ++k)
    if (m_newSampleIntervals[k]) changed[k] = changed[k + 1] = 1;
  std::vector<value_type> violationsStorage;
  if (!precomputedViolations) {
    if (!std::isfinite(modelViolation(x, a, true, &violationsStorage, thirdOrderViolation)))
      return false;
    precomputedViolations = &violationsStorage;
  }
  for (Eigen::Index k = 0; k < N; ++k)
    if ((*precomputedViolations)[k] > 0) changed[k] = changed[k + 1] = 1;
  const Eigen::Index W =
      fastMode() ? std::max<Eigen::Index>(m_tuning.local_resolve_window, kFastLocalResolveWindow)
                 : m_tuning.local_resolve_window;
  std::vector<char> keep(N + 1, 0);
  Eigen::Index next = 0, nfree = 0;
  for (Eigen::Index k = 0; k <= N; ++k) {
    if (!changed[k]) continue;
    for (Eigen::Index j = std::max(next, k - W); j <= std::min(N, k + W); ++j) keep[j] = 1;
    next = std::max(next, std::min(N, k + W) + 1);
  }
  for (char f : keep) nfree += f;
  if (nfree == 0 || nfree == N + 1) return false;
  Eigen::Index ncols = 0;
  for (Eigen::Index g = 0; g < 2 * (N + 1); ++g)
    if (m_colOf[g] >= 0) m_colOf[g] = keep[g / 2] ? ncols++ : -1;
  return ncols > 0;
}

}  // namespace algorithm
}  // namespace vegam
