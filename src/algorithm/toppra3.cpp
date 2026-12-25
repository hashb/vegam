// Ideas from intrinsic-core (https://github.com/intrinsic-ai/intrinsic-core):
// the iterative limit enforcement, which tightens the overshooting limits and
// solves again.
// No code from intrinsic-core is included.

#include "algorithm/toppra3_core.hpp"
#include "algorithm/tool_curve.hpp"
#include "algorithm/torque_curve.hpp"
#include "constraint/bounds_helpers.hpp"

#include "log_internal.hpp"
#include "parameterizer/quintic_helpers.hpp"
#include "solver/banded_lp.hpp"

#include "toppra3_types.hpp"
#include "tolerances.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <vegam/constraint/joint_jerk.hpp>
#include <vegam/constraint/joint_acceleration.hpp>
#include <vegam/parameterizer/quintic_spline.hpp>

namespace vegam {
namespace algorithm {

namespace {
constexpr value_type kUBoundInactive = 1e11;
constexpr value_type kSampleSpacing = 0.02;
constexpr value_type kVelocityDrop = 0.81;  // > 10% drop in path velocity sd

// Exact JointAcceleration (not subclasses) can reuse cached path derivatives directly.
bool hasJointAccelerationForm(const LinearConstraint& lc) {
  return typeid(lc) == typeid(constraint::JointAcceleration);
}

}  // namespace

Toppra3Core::ProfilePoint Toppra3Core::makePoint(value_type t) {
  const value_type t2 = t * t, t3 = t2 * t, t4 = t3 * t;
  ProfilePoint p;
  p.theta = t;
  p.cv0 = 2 * t3 - 3 * t2 + 1;
  p.ca0 = t3 - 2 * t2 + t;
  p.cv1 = -2 * t3 + 3 * t2;
  p.ca1 = t3 - t2;
  p.cd = 6 * t * (1 - t);
  p.cb0 = 3 * t2 - 4 * t + 1;
  p.cb1 = 3 * t2 - 2 * t;
  p.ce = 6 - 12 * t;
  p.cf0 = 6 * t - 4;
  p.cf1 = 6 * t - 2;
  p.sv0 = t4 / 2 - t3 + t;
  p.sv1 = t3 - t4 / 2;
  p.sa0 = t4 / 4 - 2 * t3 / 3 + t2 / 2;
  p.sa1 = t4 / 4 - t3 / 3;
  return p;
}

Toppra3Core::Toppra3Core(const GeometricPathPtr& path, LinearConstraintPtrs constraints)
    : ToppraCore(path, std::move(constraints), true),
      m_interiorCache(std::make_unique<InteriorCache>()),
      m_lp(std::make_unique<solver::BandedLP>()) {
  if (!m_inputError.empty()) return;
  try {
    for (std::size_t c = 0; c < m_constraints.size(); ++c) {
      const LinearConstraint& lc = *m_constraints[c];
      const int ord = lc.order();
      if (ord < 3) continue;
      if (ord > 3)
        throw std::invalid_argument("TOPPRA3 only supports second- and third-order constraints.");
      // The specialized rows are equivalent only for the built-in constraint.
      if (typeid(lc) == typeid(constraint::JointJerk)) {
        constraint::checkDof(static_cast<const constraint::JointJerk&>(lc).dof(), m_path->dof(),
                             "JointJerk");
        m_jointJerkConstraints.push_back(c);
      } else {
        m_generalThirdOrderConstraints.push_back(c);
      }
    }
  } catch (const std::invalid_argument& e) {
    // Reported by the computations (see configureOrRecordError).
    m_inputError = e.what();
  }
}

Toppra3Core::~Toppra3Core() = default;

void Toppra3Core::configureAlgorithm(const PlanOptions& options) {
  setTOPPRA3Options(options.toppra3);
}

void Toppra3Core::initLimitScale(std::size_t cid, Vector& scale) const {
  const Eigen::Index N1 = m_data.gridpoints.size(), N = N1 - 1;
  scale.setOnes(N1);
  if (!fastMode() || !limitsEnforced() || !hasThirdOrderConstraints() || isPureXBound(cid) ||
      N <= 0)
    return;
  const LinearConstraint& lc = *m_constraints[cid];
  const value_type top = curveSolve() ? value_type(8.8e-3) : kLimitMargin;
  if (!curveSolve() || (lc.isPositionDependent() && !m_limitSteps->constantInIntervals(cid))) {
    scale.setConstant(1 - top);
    return;
  }
  const value_type cap = lc.order() == 3 ? value_type(7.5e-3) : top;
  const value_type floor =
      (onTorqueCurve(cid) && !torqueCurve()->hasRate()) ? value_type(5.8e-3) : value_type(4.2e-3);
  Vector turn(N);
  for (Eigen::Index k = 0; k < N; ++k) {
    const value_type dqMax = std::max(m_dq[k].norm(), m_dq[k + 1].norm());
    turn[k] = dqMax > 0 ? (m_dq[k + 1] - m_dq[k]).norm() / dqMax : 0.0;
  }
  for (Eigen::Index i = 0; i <= N; ++i) {
    bool nearStep = false;
    for (Eigen::Index j = std::max<Eigen::Index>(0, i - 2); j <= std::min(N, i + 2); ++j)
      nearStep = nearStep || m_limitSteps->stepsAt(j);
    value_type localTurn = 0;
    for (Eigen::Index k = std::max<Eigen::Index>(0, i - 2); k <= std::min(N - 1, i + 1); ++k)
      localTurn = std::max(localTurn, turn[k]);
    scale[i] = 1 - (nearStep ? cap : std::clamp(floor + 0.15 * localTurn, floor, cap));
  }
}

void Toppra3Core::setTOPPRA3Options(const TOPPRA3Options& options) {
  if (options.max_iterations < 0)
    throw std::invalid_argument("TOPPRA3: max_iterations must be nonnegative.");
  if (!std::isfinite(options.tolerance) || options.tolerance < 0)
    throw std::invalid_argument("TOPPRA3: tolerance must be finite and nonnegative.");
  const bool oldFast = fastMode();
  const bool fast = options.tolerance >= 5e-4;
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
    if (oldFast != fast) {
      invalidateGrid();
    } else {
      m_initialized = false;
      invalidateResult();
    }
  }
}

void Toppra3Core::evaluateThirdOrderConstraints(
    const vegam::detail::PathDerivativeCache& pathData) {
  m_thirdOrderParams.clear();
  m_hasLinearThirdOrder = false;
  if (hasThirdOrderConstraints()) {
    const Eigen::Index N = m_N;
    const Vector& g = m_data.gridpoints;
    Vector sStart(N), sEnd(N);
    for (Eigen::Index k = 0; k < N; ++k) {
      sStart[k] = g[k] + vegam::detail::kOneSidedOffset * m_deltas[k];
      sEnd[k] = g[k + 1] - vegam::detail::kOneSidedOffset * m_deltas[k];
    }
    m_dddqStart = m_path->eval(sStart, 3);
    m_dddqEnd = m_path->eval(sEnd, 3);
    const Eigen::Index dof = m_path->dof();
    for (Eigen::Index k = 0; k < N; ++k) {
      if (m_dddqStart[k].size() != dof || !m_dddqStart[k].allFinite() ||
          m_dddqEnd[k].size() != dof || !m_dddqEnd[k].allFinite())
        throw std::invalid_argument(
            "The third derivative of the path is not finite or has the wrong size.");
    }
    if (!m_generalThirdOrderConstraints.empty()) {
      const Vectors& q = pathData.eval(0);
      const Eigen::Index csize = m_path->configSize();
      for (std::size_t i = 0; i < q.size(); ++i) {
        if (q[i].size() != csize || !q[i].allFinite())
          throw std::invalid_argument(
              "The path configuration is not finite or has the wrong size.");
      }
      const std::size_t n2 = static_cast<std::size_t>(2 * N);
      for (std::size_t c : m_generalThirdOrderConstraints) {
        const LinearConstraint& lc = *m_constraints[c];
        if (onToolCurve(c)) continue;
        ThirdOrderConstraintParams p;
        p.cid = c;
        if (onTorqueRate(c)) {
          torqueRateParams(p);
        } else {
          lc.computeThirdOrderIntervalParams(*m_path, m_limitSteps->tighterSides(c), q, m_dq, m_ddq,
                                             m_dddqStart, m_dddqEnd, p.Fa, p.Fb, p.Fc, p.Fe, p.Fd,
                                             p.G);
          const std::vector<Eigen::Index> mixed = m_limitSteps->mixedGridSteps(c);
          if (!mixed.empty()) {
            if (const auto* box = dynamic_cast<const constraint::ComponentwiseConstraint*>(&lc)) {
              const Eigen::Index m = box->count();
              Vector lo(m), hi(m), gAfter(2 * m);
              for (const Eigen::Index i : mixed) {
                box->limitsInto(m_limitSteps->after(i), lo, hi);
                gAfter << hi, -lo;
                const std::size_t beforeEnd = static_cast<std::size_t>(2 * i - 1);
                const std::size_t afterStart = static_cast<std::size_t>(2 * i);
                if (beforeEnd < p.G.size() && p.G[beforeEnd].size() == gAfter.size())
                  p.G[beforeEnd] = p.G[beforeEnd].cwiseMin(gAfter);
                if (afterStart < p.G.size() && p.G[afterStart].size() == gAfter.size())
                  p.G[afterStart] = p.G[afterStart].cwiseMin(gAfter);
              }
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
          if ((p.Fe[i].array() != 0).any()) m_hasLinearThirdOrder = true;
        }
        m_thirdOrderParams.push_back(std::move(p));
      }
    }
  }
}

value_type Toppra3Core::stationaryRowRatio(std::size_t cid, Eigen::Index i) const {
  if (m_constraints[cid]->order() == 2) return ToppraCore::stationaryRowRatio(cid, i);
  for (const auto& p : m_thirdOrderParams) {
    if (p.cid != cid) continue;
    // At an interior gridpoint both one-sided models must admit Fd <= G.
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
    // The number of samples decays geometrically from the ends of the path.
    const Eigen::Index fromEnd = std::min(k, N - 1 - k);
    int n = kJerkSamples;
    if (fromEnd < 30) n = std::max(n, ((endpointSamples - 1) >> static_cast<int>(fromEnd)) + 1);
    thetas.clear();
    for (int p = 0; p < n; ++p) thetas.push_back(value_type(p) / (n - 1));
    for (value_type th : m_extraSamples[k]) thetas.push_back(th);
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
  m_interiorCache->valid = false;
  m_interiorCache->constraintsValid = false;
  m_samplesDirty = false;
}

bool Toppra3Core::handleViolation(std::size_t c, Eigen::Index k, value_type theta, value_type r) {
  if (!hasThirdOrderConstraints() || m_pointBegin.size() != static_cast<std::size_t>(m_N) + 1)
    return false;
  const LinearConstraint& lc = *m_constraints[c];
  if (lc.order() != 3) {
    // Only add interior samples for large second-order interior violations;
    // small violations are cheaper to fix via local limit tightening.
    bool interiorRows = lc.hasLinearInequalities();
    for (const ConstraintParams& p : m_params) {
      if (p.cid == c) {
        interiorRows = p.hasLinear();
        break;
      }
    }
    if (!interiorRows || theta <= 0 || theta >= 1 || r <= 1 + kFeasibilityTolerance) return false;
  }
  for (Eigen::Index p = m_pointBegin[k]; p < m_pointBegin[k + 1]; ++p)
    if (std::abs(m_points[p].theta - theta) < kSampleSpacing) return false;
  if (m_pendingSamples.size() != static_cast<std::size_t>(m_N))
    m_pendingSamples.assign(m_N, {0, 0});
  if (r > m_pendingSamples[k].second) m_pendingSamples[k] = {theta, r};
  return true;
}

bool Toppra3Core::zeroDerivativeEnd(Eigen::Index e) const {
  const Vector& g = m_data.gridpoints;
  const value_type length = g[m_N] - g[0];
  return m_dq[e].cwiseAbs().maxCoeff() <= 1e-6 * length * m_ddq[e].cwiseAbs().maxCoeff();
}

void Toppra3Core::initialPoint(Vector& x, Vector& a) const {
  const Eigen::Index N = m_N;
  const Vector& g = m_data.gridpoints;
  // At clamped ends (q' == 0), cap initial x by the joint-space S-curve
  // sd^2 = 2.25 * K^(2/3) * |s - s_e|^(2/3) where it lies below the second-order profile.
  for (int end = 0; end < 2; ++end) {
    const Eigen::Index e = end == 0 ? 0 : N;
    if (!hasThirdOrderConstraints() || !zeroDerivativeEnd(e)) continue;
    const Eigen::Index k = end == 0 ? 0 : N - 1;
    value_type K = infty;
    if (!m_jointJerkConstraints.empty()) {
      value_type jstar = infty;
      for (Eigen::Index j = 0; j < m_ddq[e].size(); ++j) {
        const value_type lim = std::min(m_jhi(k, j), -m_jlo(k, j));
        if (lim > 0)
          jstar = std::min(
              jstar, lim / std::max(std::abs(m_ddq[e][j]), std::numeric_limits<value_type>::min()));
      }
      if (std::isfinite(jstar)) K = std::min(K, jstar / 3);
    }
    if (!m_thirdOrderParams.empty()) {
      const std::size_t idx = static_cast<std::size_t>(end == 0 ? 0 : 2 * N - 1);
      const value_type tight = 1 - kFeasibilityTolerance;
      for (const ThirdOrderConstraintParams& prm : m_thirdOrderParams) {
        const value_type kappa = std::min(limitScale(prm.cid, k), limitScale(prm.cid, k + 1));
        const Vector &Fb = prm.Fb[idx], &Fd = prm.Fd[idx], &G = prm.G[idx];
        for (Eigen::Index r = 0; r < G.size(); ++r) {
          if (!std::isfinite(G[r])) continue;
          const value_type head = scaledHeadroom(kappa, G[r], Fd[r]) * tight;
          const value_type fb = end == 0 ? Fb[r] : -Fb[r];
          if (fb > 0 && head > 0) K = std::min(K, head / fb);
        }
      }
    }
    for (const vegam::detail::ToolCurve* curve : toolCurves()) {
      auto tighten = [&](value_type b, value_type head) {
        if (b > 0 && head > 0) K = std::min(K, head / b);
      };
      if (curve->jerk()) {
        const std::size_t c = curve->constraintId(vegam::detail::ToolCurve::kJerk);
        const value_type kappa = std::min(limitScale(c, k), limitScale(c, k + 1));
        tighten(3 * curve->d2(e).norm(),
                kappa * curve->jerk()->limitAt(g[e]) * (1 - kFeasibilityTolerance));
      }
      if (curve->jerkBox()) {
        const auto& box = *curve->jerkBox();
        const std::size_t c = curve->boxConstraintId(vegam::detail::ToolCurve::kJerk);
        const value_type kappa =
            std::min(limitScale(c, k), limitScale(c, k + 1)) * (1 - kFeasibilityTolerance);
        Eigen::Vector3d lo, hi;
        const Eigen::Index m = box.count();
        box.limitsInto(g[e], lo.head(m), hi.head(m));
        for (Eigen::Index j = 0; j < m; ++j) {
          const value_type fb = (end == 0 ? 3 : -3) * curve->d2(e)[j];
          tighten(fb, kappa * hi[j]);
          tighten(-fb, kappa * (-lo[j]));
        }
      }
    }
    if (!std::isfinite(K)) continue;
    const value_type C = 2.25 * std::pow(K, 2.0 / 3.0);
    const Eigen::Index step = end == 0 ? 1 : -1;
    for (Eigen::Index i = e + step; i > 0 && i < N; i += step) {
      const value_type cap = C * std::pow(std::abs(g[i] - g[e]), 2.0 / 3.0);
      if (!(cap < x[i])) break;
      x[i] = cap;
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
      // Constructing the spline checks the velocity polynomial throughout each
      // interval, including between the refinement model's collocation points.
      try {
        makeParameterizer();
      } catch (const std::invalid_argument& error) {
        m_messages << "TOPPRA3: " << error.what() << '\n';
        return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
      }
    }
    m_previousX = m_data.path_velocities_squared;
    m_previousA = m_data.path_accelerations;
    m_previousLimitScale = m_limitScale;
    return ReturnCode::OK;
  };
  ReturnCode rc = refineChecked(true);
  auto restore = [&] {
    m_messages = messages;
    m_data.path_velocities_squared = x;
    m_data.path_accelerations = a;
  };
  if (rc != ReturnCode::OK && m_localResolve) {
    VEGAM_LOG_DEBUG("local re-solve failed, solving the whole path");
    restore();
    rc = refineChecked(false);
  }
  if (rc != ReturnCode::OK && fastMode() && !m_customRegularization) {
    VEGAM_LOG_DEBUG("fast-mode refinement failed, retrying with strict SLP settings");
    restore();
    struct StrictGuard {
      Toppra3Core* self;
      ~StrictGuard() {
        self->m_strictFallback = false;
        self->m_samplesDirty = true;
      }
    } guard{this};
    m_strictFallback = true;
    m_samplesDirty = true;
    rc = refineChecked(false);
  }
  return rc;
}

ReturnCode Toppra3Core::prepareRefinementModel() {
  const Eigen::Index N = m_N;
  const Eigen::Index dof = m_path->dof();

  // Leave end acceleration free when q' == 0 (joint acceleration q' a + q'' x is 0 regardless).
  auto freeEndAcceleration = [&](Eigen::Index e) {
    return !m_options.zero_end_acceleration || zeroDerivativeEnd(e);
  };
  const bool freeA0 = freeEndAcceleration(0), freeAN = freeEndAcceleration(N);
  m_colOf.assign(2 * (N + 1), -1);
  Eigen::Index ncols = 0;
  for (Eigen::Index g = 0; g < 2 * (N + 1); ++g) {
    const Eigen::Index k = g / 2;
    const bool is_x = (g % 2) == 0;
    const bool fixed = (k == 0 && (is_x || !freeA0)) || (k == N && (is_x || !freeAN));
    if (!fixed) m_colOf[g] = ncols++;
  }

  const bool sameGrid = m_solveIndex > 0 && m_pointBegin.size() == static_cast<std::size_t>(N + 1);
  if (!sameGrid) {
    m_extraSamples.assign(N, {});
    m_pendingSamples.clear();
    m_samplesDirty = true;
  }
  m_newSampleIntervals.assign(N, 0);
  if (m_pendingSamples.size() == static_cast<std::size_t>(N)) {
    for (Eigen::Index k = 0; k < N; ++k) {
      if (m_pendingSamples[k].second > 0) m_newSampleIntervals[k] = 1;
      const value_type th = m_pendingSamples[k].first;
      if (m_pendingSamples[k].second <= 0) continue;
      bool close = false;
      for (Eigen::Index p = m_pointBegin[k]; p < m_pointBegin[k + 1]; ++p)
        close = close || std::abs(m_points[p].theta - th) < kSampleSpacing;
      if (!close) {
        m_extraSamples[k].push_back(th);
        m_samplesDirty = true;
      }
    }
    m_pendingSamples.clear();
  }
  const bool rebuiltSamples = m_samplesDirty;
  if (m_samplesDirty) buildSamplePoints();
  bool scalesUnchanged = sameGrid && m_previousLimitScale.size() == m_constraints.size();
  for (std::size_t c = 0; scalesUnchanged && c < m_constraints.size(); ++c)
    scalesUnchanged =
        m_previousLimitScale[c].size() == N + 1 && m_limitScale[c] == m_previousLimitScale[c];
  if (scalesUnchanged) {
    if (rebuiltSamples) {
      m_interiorCache->valid = false;
      m_interiorCache->constraintsValid = false;
    }
    return ReturnCode::OK;
  }

  m_interiorCache->valid = false;
  m_interiorCache->constraintsValid = false;
  m_interiorCache->evals.clear();
  m_interiorCache->hasNonDirect = false;
  for (std::size_t idx = 0; idx < m_params.size(); ++idx) {
    const ConstraintParams& prm = m_params[idx];
    if (!prm.hasLinear()) continue;
    if (onToolCurve(prm.cid) || onTorqueCurve(prm.cid)) continue;
    InteriorConstraintEval ev;
    ev.paramIdx = idx;
    const LinearConstraint& lc = *m_constraints[prm.cid];
    ev.directJointAccel = hasJointAccelerationForm(lc);
    ev.constantF = prm.constantF;
    if (!ev.directJointAccel || !ev.constantF) m_interiorCache->hasNonDirect = true;
    m_interiorCache->evals.push_back(std::move(ev));
  }
  if (!m_jointJerkConstraints.empty()) {
    m_jlo.setConstant(N, dof, -infty);
    m_jhi.setConstant(N, dof, infty);
    Vector lo0(dof), hi0(dof), lom(dof), him(dof), lo1(dof), hi1(dof);
    for (std::size_t c : m_jointJerkConstraints) {
      const auto& jc = static_cast<const constraint::JointJerk&>(*m_constraints[c]);
      const bool fixed = !jc.isPositionDependent();
      const bool constInIntervals = fixed || m_limitSteps->constantInIntervals(c);
      if (fixed) jc.limitsInto(m_data.gridpoints[0], lo0, hi0);
      for (Eigen::Index k = 0; k < N; ++k) {
        const value_type kappa =
            (1 - kFeasibilityTolerance) * std::min(limitScale(c, k), limitScale(c, k + 1));
        if (!fixed) {
          if (constInIntervals) {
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
          const value_type tHi = hi0[j] > 0 ? kappa * hi0[j] : hi0[j];
          const value_type tLo = lo0[j] < 0 ? kappa * lo0[j] : lo0[j];
          m_jlo(k, j) = std::max(m_jlo(k, j), tLo);
          m_jhi(k, j) = std::min(m_jhi(k, j), tHi);
        }
      }
    }
    for (Eigen::Index k = 0; k < N; ++k) {
      if ((m_jlo.row(k).array() > m_jhi.row(k).array()).any()) {
        m_messages << "TOPPRA3: infeasible joint jerk limits.\n";
        return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
      }
    }
    // Check the complete interval model so scaled and callable limits
    // work like fixed limits. With zero jerk everywhere, constant
    // acceleration cannot move a joint from rest back to rest.
    for (Eigen::Index j = 0; j < dof; ++j) {
      if (!m_jlo.col(j).isZero(0) || !m_jhi.col(j).isZero(0)) continue;
      if (std::any_of(m_dq.begin(), m_dq.end(), [j](const Vector& dq) { return dq[j] != 0; })) {
        m_messages << "Joint " << j << " moves but its jerk limit is zero.\n";
        return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
      }
    }
  }
  // Check for trivially infeasible general third-order rows (e.g. a static
  // offset that already exceeds the limit regardless of motion).
  for (const ThirdOrderConstraintParams& prm : m_thirdOrderParams) {
    for (std::size_t i = 0; i < prm.G.size(); ++i) {
      for (Eigen::Index r = 0; r < prm.G[i].size(); ++r) {
        const value_type g = prm.G[i][r];
        if (std::isinf(g) && g < 0) {
          m_messages << "TOPPRA3: infeasible third-order constraint.\n";
          return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
        }
        if (prm.Fa[i][r] == 0 && prm.Fb[i][r] == 0 && prm.Fc[i][r] == 0 && prm.Fe[i][r] == 0) {
          const value_type fd = prm.Fd[i][r];
          const value_type tol =
              vegam::detail::kRelativeZero * std::max<value_type>({1.0, std::abs(g), std::abs(fd)});
          if (g - fd < -tol) {
            m_messages << "TOPPRA3: infeasible third-order constraint "
                          "(static offset exceeds limit).\n";
            return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
          }
        }
      }
    }
  }

  // Weight path jerk jumps in units of third-order limit headroom.
  if (m_jerkRegularization > 0) {
    m_jerkWeight.setZero(N + 1);
    for (Eigen::Index k = 0; k <= N; ++k) {
      if (!m_jointJerkConstraints.empty()) {
        const Eigen::Index i = std::min(k, N - 1);
        for (Eigen::Index j = 0; j < dof; ++j) {
          const value_type limit = std::max(m_jhi(i, j), -m_jlo(i, j));
          if (limit > 0 && std::isfinite(limit))
            m_jerkWeight[k] = std::max(m_jerkWeight[k], std::abs(m_dq[k][j]) / limit);
        }
      }
      if (!m_thirdOrderParams.empty()) {
        const value_type tight = 1 - kFeasibilityTolerance;
        for (const ThirdOrderConstraintParams& prm : m_thirdOrderParams) {
          const value_type kappa = limitScale(prm.cid, k);
          auto accumAt = [&](std::size_t idx) {
            const Vector &Fa = prm.Fa[idx], &Fd = prm.Fd[idx], &G = prm.G[idx];
            for (Eigen::Index r = 0; r < G.size(); ++r) {
              if (!std::isfinite(G[r])) continue;
              const value_type head = scaledHeadroom(kappa, G[r], Fd[r]) * tight;
              const value_type floor =
                  vegam::detail::kRelativeZero * std::max<value_type>(1.0, std::abs(G[r]));
              if (head > floor) m_jerkWeight[k] = std::max(m_jerkWeight[k], std::abs(Fa[r]) / head);
            }
          };
          if (k < N) accumAt(static_cast<std::size_t>(2 * k));
          if (k > 0) accumAt(static_cast<std::size_t>(2 * k - 1));
        }
      }
      for (const vegam::detail::ToolCurve* curve : toolCurves()) {
        if (curve->jerk()) {
          const std::size_t c = curve->constraintId(vegam::detail::ToolCurve::kJerk);
          const value_type head = limitScale(c, k) * curve->jerk()->limitAt(m_data.gridpoints[k]) *
                                  (1 - kFeasibilityTolerance);
          if (head > 0) m_jerkWeight[k] = std::max(m_jerkWeight[k], curve->d1(k).norm() / head);
        }
        if (curve->jerkBox()) {
          const auto& box = *curve->jerkBox();
          const std::size_t c = curve->boxConstraintId(vegam::detail::ToolCurve::kJerk);
          Eigen::Vector3d lo, hi;
          const Eigen::Index m = box.count();
          box.limitsInto(m_data.gridpoints[k], lo.head(m), hi.head(m));
          const value_type kappa = limitScale(c, k) * (1 - kFeasibilityTolerance);
          for (Eigen::Index j = 0; j < m; ++j) {
            const value_type fa = std::abs(curve->d1(k)[j]);
            for (const value_type bound : {hi[j], -lo[j]})
              if (std::isfinite(bound) && kappa * bound > 0)
                m_jerkWeight[k] = std::max(m_jerkWeight[k], fa / (kappa * bound));
          }
        }
      }
    }
  } else if (m_accelerationRegularization > 0) {
    m_jerkWeight.setZero(N + 1);
  }

  // Gridpoint rows: Fa a_k + Fb x_k <= scale * (G - Fc).
  m_knotRows.clear();
  for (Eigen::Index k = 0; k <= N; ++k) {
    for (const ConstraintParams& p : m_params) {
      if (!p.hasLinear()) continue;
      if (onToolCurve(p.cid)) continue;
      const value_type kappa = limitScale(p.cid, k);
      const Eigen::Index kRows = p.G.rows();
      const value_type* faCol = p.Fa.col(k).data();
      const value_type* fbCol = p.Fb.col(k).data();
      const value_type* fcCol = p.hasStaticFc() ? p.Fc.col(k).data() : nullptr;
      const value_type* gCol = p.G.col(k).data();
      for (Eigen::Index r = 0; r < kRows; ++r)
        m_knotRows.push_back({fbCol[r], faCol[r],
                              scaledHeadroom(kappa, gCol[r], fcCol ? fcCol[r] : value_type(0)),
                              std::abs(kappa * gCol[r]), k});
    }
    if (m_uBounds[k][0] > -kUBoundInactive)
      m_knotRows.push_back({0, -1, -m_uBounds[k][0], std::abs(m_uBounds[k][0]), k});
    if (m_uBounds[k][1] < kUBoundInactive)
      m_knotRows.push_back({0, 1, m_uBounds[k][1], std::abs(m_uBounds[k][1]), k});
  }

  // Weight acceleration ripple in units of rest-admissible path acceleration range.
  if (m_accelerationRegularization > 0) {
    m_accelWeight.setZero(N + 1);
    Vector lo = Vector::Constant(N + 1, -infty), hi = Vector::Constant(N + 1, infty);
    for (const KnotRow& row : m_knotRows) {
      const Eigen::Index k = row.k;
      if (row.ca > 0)
        hi[k] = std::min(hi[k], row.rhs / row.ca);
      else if (row.ca < 0)
        lo[k] = std::max(lo[k], row.rhs / row.ca);
    }
    for (Eigen::Index k = 0; k <= N; ++k)
      if (std::isfinite(hi[k] - lo[k]) && hi[k] > lo[k]) m_accelWeight[k] = 2 / (hi[k] - lo[k]);
  } else if (m_jerkRegularization > 0) {
    m_accelWeight.setZero(N + 1);
  }
  buildVelocityHulls();
  return ReturnCode::OK;
}

struct Toppra3Core::RefinementState {
  Vector xbest, abest, xfeas, afeas;
  Vector xnew, anew;
  value_type Cbest = infty, Vbest = infty, Cfeas = infty;
  value_type initThirdOrderViolation = -1;
  value_type rho = 0.5;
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
  if (m_solveIndex > 0 && m_previousX.size() == xbest.size()) {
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
  } else {
    initialPoint(xbest, abest);
    if (m_colOf[1] < 0) abest[0] = 0;
    if (m_colOf[2 * N + 1] < 0) abest[N] = 0;
  }
}

// Limits the next step of each gridpoint by the step (x0, a0) -> (x, a) taken around it. Most of
// the profile settles early, and smaller boxes need fewer rows.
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

ReturnCode Toppra3Core::runContinuationPhase(RefinementState& st, value_type tolV,
                                             value_type tolT) {
  // Phase 1: geometrically reduce third-order violation relaxation until feasible.
  value_type lambda =
      1 + (st.initThirdOrderViolation >= 0 ? st.initThirdOrderViolation
                                           : modelViolation(st.xbest, st.abest, false));
  value_type hull = velocityHullViolation(st.xbest, st.abest);
  constexpr value_type kHullTol = 0.02;
  const bool fast = fastSolve();
  const bool curves = curveSolve();
  // Start with the coarse model when the first solve of the grid is far from its limits.
  bool coarse = curves && m_solveIndex == 0 && lambda > kCurveContinuationFactor;
  value_type kappa = curves ? kCurveContinuationFactor
                     : fast ? kFastContinuationFactor
                            : kContinuationFactor;
  while (lambda > 1 + tolV && st.it < m_options.max_iterations) {
    ++st.it;
    const value_type target = std::max(1.0, lambda / kappa);
    // Cubic jerk scales as sd^3 (x ~ ratio^(-2/3)); linear terms as sd (x ~ ratio^(-2)).
    const value_type shrinkExp = m_hasLinearThirdOrder ? -2.0 : -2.0 / 3.0;
    // On a grid split before the first jerk solve, large steps can repeatedly
    // overshoot at the newly resolved turns. Near feasibility, keep the
    // quadratic linearization error on the scale of the remaining violation.
    const value_type radius = m_adaptedGrid.size() > 0 && m_enforcementSolves == 0 && target == 1
                                  ? std::min(st.rho, kTrustRegion * std::sqrt(lambda - 1))
                                  : st.rho;
    const value_type rho1 = std::max(radius, 1 - 0.9 * std::pow(lambda / target, shrinkExp));
    const value_type lpTol = (fast && st.rho >= kTrustRegion)
                                 ? (target > 1.0 ? 1e-2 : 1e-3) * (curves ? 5 : 1)
                                 : (target > 1.0 ? value_type(1e-5) : value_type(1e-6));
    SubproblemParams params{rho1, target, /*aFloor=*/1.0, /*interiorKeep=*/1.0, /*elastic=*/false,
                            lpTol};
    params.coarse = coarse && lambda > kCoarseViolation;
    if (params.coarse) params.lpTolerance = kCoarseLpTolerance;
    bool solved = solveSubproblem(st.xbest, st.abest, params, st.xnew, st.anew);
    // On a local re-solve, fall back to full-path solve rather than elastic.
    if (!solved && m_localResolve) return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
    if (!solved) {
      params.elastic = true;
      params.lpTolerance =
          std::min<value_type>(params.lpTolerance, fast ? value_type(1e-5) : value_type(1e-6));
      solved = solveSubproblem(st.xbest, st.abest, params, st.xnew, st.anew);
    }
    const value_type hullNew = solved ? velocityHullViolation(st.xnew, st.anew) : infty;
    value_type v3New = infty, vFullNew = infty;
    if (solved && hullNew <= std::max(tolV, hull) + kHullTol) {
      if (target == 1.0)
        vFullNew = modelViolation(st.xnew, st.anew, true, nullptr, &v3New);
      else
        v3New = modelViolation(st.xnew, st.anew, false);
    }
    const value_type R = std::isfinite(v3New) ? 1 + v3New : infty;
    VEGAM_LOG_DEBUG("SLP continuation it "
                    << st.it << " lambda " << lambda << " target " << target << " R " << R << " T "
                    << (solved ? duration(st.xnew, st.anew) : -1) << " lp its "
                    << m_lp->iterations() << " rows " << m_lp->nbRows());
    if (R < lambda) {
      const value_type C = objective(st.xnew, st.anew);
      const bool stalled = target == 1 && lambda <= 1 + 10 * tolV && st.Cbest < infty &&
                           std::abs(st.Cbest - C) < tolT * st.Cbest;
      // While the limits are still violated, the next step can be larger than this one, and
      // radii based on this step can leave the program without a solution.
      if (curves && target == 1 && R <= 1 + tolV)
        setLocalRadii(st.xnew, st.anew, st.xbest, st.abest);
      st.xbest = st.xnew;
      st.abest = st.anew;
      st.Cbest = C;
      st.Vbest = R - 1;
      hull = hullNew;
      lambda = std::max(1.0, R);
      st.rho = std::min(1.5 * st.rho, kMaxTrustRegion);
      if (R <= 1 + tolV) {
        st.Vbest = target == 1.0 ? vFullNew : modelViolation(st.xnew, st.anew, true);
        if (st.Vbest <= tolV) {
          st.Cfeas = C;
          st.xfeas = st.xnew;
          st.afeas = st.anew;
          // An elastic program mostly reduces the violation, so its motion can be much too slow.
          const bool shorten = params.elastic && curves && torqueCurve();
          if (stalled || (m_solveIndex > 0 && !shorten) ||
              (m_options.stop_at_first_valid && !params.coarse))
            st.converged = true;
        }
      }
    } else if (params.coarse) {
      coarse = false;  // try again with the full model
    } else {
      kappa = std::max(1.0, std::sqrt(kappa));
      st.rho *= 0.5;
      if (st.rho < kMinTrustRegion) {
        m_messages << "TOPPRA3: could not find a jerk-feasible profile "
                      "(violation ratio "
                   << lambda << ").\n";
        return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
      }
    }
  }
  return ReturnCode::OK;
}

ReturnCode Toppra3Core::runOptimizationPhase(RefinementState& st, value_type tolV,
                                             value_type tolT) {
  // Phase 2: SLP with actual limits, accepting steps that reduce the exact merit.
  constexpr value_type kMu = 1;
  auto merit = [&](value_type C, value_type V) { return C * (1 + kMu * std::max(0.0, V - tolV)); };
  const Eigen::Index N = m_N;
  const bool fast = fastSolve(), curves = curveSolve(), onlyTorque = curves && toolCurves().empty();
  st.rho = std::min(std::max(st.rho, kTrustRegion), kMaxTrustRegion);
  const bool canTightenMore = limitsEnforced() && m_solveIndex + 1 < m_enforcement.max_iterations;
  const value_type fallbackCap = fast ? value_type(1e-5) : value_type(1e-7);
  bool first = st.Cbest == infty;
  value_type prevC = st.Cbest;
  for (; !st.converged && st.it < m_options.max_iterations; ++st.it) {
    const bool nearConv =
        !first && st.Vbest <= tolV && std::abs(prevC - st.Cbest) < 10 * tolT * st.Cbest;
    const value_type fastTol =
        canTightenMore
            ? (curves ? (onlyTorque ? value_type(4e-3) : value_type(5e-3)) : value_type(1e-4))
            : (nearConv ? value_type(1e-8) : value_type(1e-7));
    const value_type lpTol =
        (fast && st.rho >= kTrustRegion)
            ? fastTol
            : (canTightenMore ? value_type(1e-6)
                              : (nearConv ? value_type(1e-8) : value_type(1e-7)));
    const SubproblemParams params{st.rho,
                                  /*relax=*/1.0,
                                  /*aFloor=*/0.5,
                                  /*interiorKeep=*/1.0,
                                  /*elastic=*/false,
                                  lpTol};
    bool solved = solveSubproblem(st.xbest, st.abest, params, st.xnew, st.anew);
    if (!solved && m_localRadius.size() > 0) {
      // The local radii may leave no solution. The programs below cost much more than a retry.
      m_localRadius.resize(0);
      solved = solveSubproblem(st.xbest, st.abest, params, st.xnew, st.anew);
    }
    if (!solved && m_localResolve) return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
    if (!solved)
      solved = solveSubproblem(
          st.xbest, st.abest,
          SubproblemParams{st.rho, /*relax=*/1 + tolV, /*aFloor=*/0.5, /*interiorKeep=*/0.5,
                           /*elastic=*/false, std::min<value_type>(lpTol, fallbackCap)},
          st.xnew, st.anew);
    if (!solved)
      solved = solveSubproblem(
          st.xbest, st.abest,
          SubproblemParams{st.rho, /*relax=*/1.0, /*aFloor=*/0.5, /*interiorKeep=*/1.0,
                           /*elastic=*/true, std::min<value_type>(lpTol, fallbackCap)},
          st.xnew, st.anew);
    if (!solved) {
      st.rho *= 0.5;
      if (st.rho < kMinTrustRegion) break;
      continue;
    }
    value_type C = objective(st.xnew, st.anew);
    value_type V = modelViolation(st.xnew, st.anew, true);
    bool backtracked = false;
    // Near convergence, test shorter steps along an otherwise rejected improving
    // LP direction before paying for another solve at a smaller trust radius.
    if (!first && st.Vbest <= tolV && V > tolV && C < st.Cbest && st.Cbest - C < tolT * st.Cbest &&
        merit(C, V) >= merit(st.Cbest, st.Vbest)) {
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
                              << " Cbest " << st.Cbest << " Vbest " << st.Vbest << " lp its "
                              << m_lp->iterations() << " rows " << m_lp->nbRows());
    if (V <= tolV && C < st.Cfeas) {
      st.Cfeas = C;
      st.xfeas = st.xnew;
      st.afeas = st.anew;
    }
    // The merit can prefer a faster profile that violates the limits by a few percent. Steps from
    // there can fail, so the first profile within the limits always replaces it.
    const bool firstValid = curves && V <= tolV && st.Vbest > tolV;
    const bool better = first || firstValid || merit(C, V) < merit(st.Cbest, st.Vbest);
    st.converged = !first && V <= tolV && std::abs(st.Cbest - C) < tolT * st.Cbest;
    if ((m_solveIndex > 0 || m_options.stop_at_first_valid) && V <= tolV) st.converged = true;
    if (better) {
      prevC = st.Cbest;
      if (curves) setLocalRadii(st.xnew, st.anew, st.xbest, st.abest);
      st.xbest = st.xnew;
      st.abest = st.anew;
      st.Cbest = C;
      st.Vbest = V;
      if (!backtracked && V <= 0.25 * tolV) st.rho = std::min(1.5 * st.rho, kMaxTrustRegion);
      first = false;
    } else {
      // Shrink below actual step taken to avoid repeating the same iterate.
      value_type step = 0;
      for (Eigen::Index g = 0; g < 2 * (N + 1); ++g) {
        const Eigen::Index col = m_colOf[g];
        if (col < 0) continue;
        const value_type now = (g % 2 == 0) ? st.xnew[g / 2] : st.anew[g / 2];
        const value_type before = (g % 2 == 0) ? st.xbest[g / 2] : st.abest[g / 2];
        step = std::max(step, std::abs(now - before) / m_scale[col]);
      }
      st.rho = 0.5 * std::min(st.rho, step);
    }
    if (st.converged || st.rho < kMinTrustRegion) break;
  }
  return ReturnCode::OK;
}

ReturnCode Toppra3Core::refineImpl(bool allowLocal) {
  m_localResolve = false;
  const Eigen::Index N = m_N;
  if (!hasThirdOrderConstraints()) {
    m_data.path_accelerations = vegam::detail::computePathAccelerations(
        m_data.gridpoints, m_data.path_velocities_squared, m_options.zero_end_acceleration);
    return ReturnCode::OK;
  }
  const ReturnCode prepared = prepareRefinementModel();
  if (prepared != ReturnCode::OK) return prepared;

  RefinementState st;
  st.rho = kTrustRegion;
  std::vector<value_type> initViolations;
  initializeWarmStart(st.xbest, st.abest, &initViolations, &st.initThirdOrderViolation);
  if (allowLocal && m_solveIndex > 0 && m_tuning.local_resolve_window > 0 &&
      m_previousX.size() == st.xbest.size())
    m_localResolve = restrictToChanges(
        st.xbest, st.abest, &st.initThirdOrderViolation,
        initViolations.size() == static_cast<std::size_t>(N) ? &initViolations : nullptr);
  m_localRadius.resize(0);
  m_regularizationTime = duration(st.xbest, st.abest);
  if (!std::isfinite(m_regularizationTime)) {
    m_messages << "TOPPRA3: initial profile has non-finite duration.\n";
    return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
  }

  const bool canTightenMore = limitsEnforced() && m_solveIndex + 1 < m_enforcement.max_iterations;
  const bool onlyTorque = curveSolve() && toolCurves().empty();
  const bool looseRate =
      canTightenMore && curveSolve() && !onlyTorque && torqueCurve() && torqueCurve()->hasRate();
  const value_type interTol = onlyTorque ? value_type(6e-3) : value_type(3e-4);
  const value_type tolV = looseRate ? value_type(1e-2) : kFeasibilityTolerance;
  const value_type tolT =
      canTightenMore ? std::max(m_options.tolerance, interTol) : m_options.tolerance;

  ReturnCode rc = runContinuationPhase(st, tolV, tolT);
  if (rc != ReturnCode::OK) return rc;
  rc = runOptimizationPhase(st, tolV, tolT);
  if (rc != ReturnCode::OK) return rc;

  if (st.xfeas.size() > 0) {
    st.xbest = st.xfeas;
    st.abest = st.afeas;
  } else if (!limitsEnforced()) {
    // Unfinished refinement: with limit enforcement on, sampled verification decides;
    // without it, fail so an unverified jerk-violating profile is never reported as OK.
    const value_type violation = modelViolation(st.xbest, st.abest, true);
    if (!(violation <= tolV)) {
      m_messages << "TOPPRA3: the jerk refinement found no profile within the third-order "
                    "limits (programs solved: "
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
  // Also free any interval with nonzero model violation (even within tolV) so
  // frozen regions do not trap later solves.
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
  if (ncols == 0) return false;
  VEGAM_LOG_DEBUG("local re-solve: " << nfree << " of " << N + 1 << " gridpoints free (" << ncols
                                     << " variables)");
  return true;
}

}  // namespace algorithm
}  // namespace vegam
