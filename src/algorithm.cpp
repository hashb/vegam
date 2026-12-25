// Portions of this file (the structure of the algorithm: gridpoint checks,
// controllable and feasible sets) are derived from toppra
// (https://github.com/hungpham2511/toppra).
// Copyright (c) 2017 Hung Pham, MIT License; the license text is in the NOTICE
// file at the root of this repository.
// Modified for vegam.
//
// Ideas from intrinsic-core (https://github.com/intrinsic-ai/intrinsic-core):
// constraint coefficients compiled once into per-stage rows in pre-allocated
// buffers, the analytic forward step, and the iterative limit enforcement,
// which samples the output, tightens the overshooting limits and solves again.
// No code from intrinsic-core is included.

#include "algorithm/core.hpp"

#include "log_internal.hpp"

#include "tolerances.hpp"

#include "solver/lp2d.hpp"

#include "algorithm/limit_steps.hpp"
#include "algorithm/output_samples.hpp"
#include "algorithm/tool_curve.hpp"
#include "algorithm/torque_curve.hpp"
#include "constraint/path_derivative_cache.hpp"
#include "constraint/limit_ratios.hpp"
#include "constraint/raw_params.hpp"
#include "cycle_quantize.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <utility>
#include "algorithm/toppra3_core.hpp"
#include "constraint/bounds_helpers.hpp"
#include <vegam/constraint/joint_acceleration.hpp>
#include <vegam/constraint/joint_velocity.hpp>
#include <vegam/geometric_path/piecewise_poly_path.hpp>
#include <vegam/parameterizer.hpp>
#include <vegam/parameterizer/stationary.hpp>

namespace vegam {

namespace {
constexpr value_type kDefaultXCap = 1e6;
constexpr value_type kPathJumpTolerance = 1e-6;
constexpr value_type kHeadroomRefinement = 0.5;
constexpr value_type kSmallSlowdown = 1 + 1e-3;
constexpr int kSolvesBeforeSlowdown = 4;
constexpr value_type kTargetRefinementGap = 0.1;
constexpr value_type kAdaptiveGradingRatio = 2.2;  // 2:1 grading with slack for non-uniform grids
constexpr value_type kDurationTolerance = 1e-9;

bool targetShorterThan(value_type target, value_type duration) {
  return target > 0 && target < duration * (1 - kDurationTolerance);
}

bool keepFirstAttempt(const ParameterizationData& first, const ParameterizationData& retry) {
  if (retry.status == ReturnCode::OK || retry.status == ReturnCode::ERR_UNKNOWN ||
      retry.status == ReturnCode::ERR_INVALID_INPUT)
    return false;
  // A target miss still has a verified trajectory. Prefer it to an unchecked
  // or violating result, and keep the shorter trajectory if both miss.
  if (first.status == ReturnCode::ERR_TARGET_DURATION)
    return retry.status != ReturnCode::ERR_TARGET_DURATION ||
           first.minimum_duration <= retry.minimum_duration;
  if (first.status == ReturnCode::ERR_LIMITS_NOT_SATISFIED)
    return retry.status != ReturnCode::ERR_TARGET_DURATION &&
           (retry.status != ReturnCode::ERR_LIMITS_NOT_SATISFIED ||
            first.max_limit_ratio.value_or(infty) <= retry.max_limit_ratio.value_or(infty));
  return false;
}

void checkVectors(const Vectors& v, std::size_t n, Eigen::Index size, const std::string& what) {
  if (v.size() != n)
    throw std::invalid_argument(what + ": expected " + std::to_string(n) + " values, got " +
                                std::to_string(v.size()) + ".");
  for (std::size_t i = 0; i < n; ++i) {
    if (v[i].size() != size)
      throw std::invalid_argument(what + ": expected vectors of size " + std::to_string(size) +
                                  ", got " + std::to_string(v[i].size()) + " at gridpoint " +
                                  std::to_string(i) + ".");
    if (!v[i].allFinite())
      throw std::invalid_argument(what + " is not finite at gridpoint " + std::to_string(i) + ".");
  }
}

void fillBoxLimits(const constraint::ComponentwiseConstraint& box, std::size_t cid,
                   const Vector& positions, const detail::LimitSteps& steps, Matrix& G) {
  const Eigen::Index m = box.count(), N1 = positions.size();
  G.resize(2 * m, N1);
  Vector lo(m), hi(m), scales;
  const bool varies = box.isPositionDependent(), scaled = varies && box.isScaled();
  if (!varies)
    box.limitsInto(positions[0], lo, hi);
  else if (scaled)
    box.evalScales(positions, scales);
  for (Eigen::Index i = 0; i < N1; ++i) {
    if (scaled)
      box.writeScaledBounds(scales[i], lo, hi);
    else if (varies)
      box.limitsInto(positions[i], lo, hi);
    G.col(i) << hi, -lo;
  }
  if (!varies) return;
  for (const Eigen::Index i : steps.mixedGridSteps(cid)) {
    box.limitsInto(steps.after(i), lo, hi);
    G.col(i).head(m) = G.col(i).head(m).cwiseMin(hi);
    G.col(i).tail(m) = G.col(i).tail(m).cwiseMin(-lo);
  }
}

template <class TangentAt>
void fillVelocityBounds(const constraint::ComponentwiseConstraint& vel, std::size_t cid,
                        const Vector& positions, const detail::LimitSteps& steps,
                        TangentAt&& tangentAt, Bounds& xbound) {
  const Eigen::Index m = vel.count(), N1 = positions.size();
  xbound.resize(static_cast<std::size_t>(N1));
  Vector lo(m), hi(m), scales;
  const bool varies = vel.isPositionDependent(), scaled = varies && vel.isScaled();
  if (!varies)
    vel.limitsInto(positions[0], lo, hi);
  else if (scaled)
    vel.evalScales(positions, scales);
  for (Eigen::Index i = 0; i < N1; ++i) {
    if (scaled)
      vel.writeScaledBounds(scales[i], lo, hi);
    else if (varies)
      vel.limitsInto(positions[i], lo, hi);
    xbound[static_cast<std::size_t>(i)] =
        detail::ConstraintAccess::velocityBound(tangentAt(i), lo, hi);
  }
  if (!varies) return;
  for (const Eigen::Index i : steps.mixedGridSteps(cid)) {
    vel.limitsInto(steps.after(i), lo, hi);
    const Bound b = detail::ConstraintAccess::velocityBound(tangentAt(i), lo, hi);
    Bound& dst = xbound[static_cast<std::size_t>(i)];
    dst << std::max(dst[0], b[0]), std::min(dst[1], b[1]);
  }
}

}  // namespace

const char* toString(ReturnCode code) {
  switch (code) {
    case ReturnCode::OK:
      return "OK";
    case ReturnCode::ERR_UNKNOWN:
      return "ERR_UNKNOWN";
    case ReturnCode::ERR_FAIL_CONTROLLABLE:
      return "ERR_FAIL_CONTROLLABLE";
    case ReturnCode::ERR_FAIL_FORWARD_PASS:
      return "ERR_FAIL_FORWARD_PASS";
    case ReturnCode::ERR_UNINITIALIZED:
      return "ERR_UNINITIALIZED";
    case ReturnCode::ERR_FAIL_FEASIBLE:
      return "ERR_FAIL_FEASIBLE";
    case ReturnCode::ERR_FAIL_JERK_REFINEMENT:
      return "ERR_FAIL_JERK_REFINEMENT";
    case ReturnCode::ERR_LIMITS_NOT_SATISFIED:
      return "ERR_LIMITS_NOT_SATISFIED";
    case ReturnCode::ERR_TARGET_DURATION:
      return "ERR_TARGET_DURATION";
    case ReturnCode::ERR_INVALID_INPUT:
      return "ERR_INVALID_INPUT";
  }
  return "ERR_UNKNOWN";
}

detail::AlgorithmCore::AlgorithmCore(const GeometricPathPtr& path, LinearConstraintPtrs constraints)
    : m_constraints(std::move(constraints)),
      m_path(path),
      m_samples(std::make_unique<detail::OutputSamples>()),
      m_lp2d(std::make_unique<solver::LP2D>()),
      m_lp2dMin(std::make_unique<solver::LP2D>()) {
  // Invalid input is reported by the computations (see configureOrRecordError).
  if (!m_path) {
    m_inputError = "The path must not be null.";
    return;
  }
  for (const LinearConstraintPtr& c : m_constraints)
    if (!c) {
      m_inputError = "Constraints must not be null.";
      return;
    }
}

detail::AlgorithmCore::~AlgorithmCore() = default;

void detail::AlgorithmCore::setGridpoints(const Vector& gridpoints) {
  const Bound I = m_path->pathInterval();
  const Eigen::Index s = gridpoints.size();
  if (s < 2) throw std::invalid_argument("At least two gridpoints are needed.");
  if (!gridpoints.allFinite()) throw std::invalid_argument("gridpoints must be finite.");
  const value_type tol = detail::kNearlyZero * (I(1) - I(0));
  if (std::fabs(gridpoints[0] - I(0)) > tol || std::fabs(gridpoints[s - 1] - I(1)) > tol)
    throw std::invalid_argument("Path interval does not match first and last gridpoints.");
  if (((gridpoints.tail(s - 1) - gridpoints.head(s - 1)).array() <= 0).any())
    throw std::invalid_argument("gridpoints should be strictly increasing.");
  m_gridpointsInput = gridpoints;
  invalidateGrid();
}

void detail::AlgorithmCore::configureOrRecordError(const PlanOptions& options) {
  m_planOptions = options;
  if (!m_inputError.empty()) return;
  try {
    configure(options);
  } catch (const std::invalid_argument& e) {
    m_inputError = e.what();
  }
}

void detail::AlgorithmCore::configure(const PlanOptions& options) {
  if (!m_inputError.empty()) throw std::invalid_argument(m_inputError);
  configureAlgorithm(options);
  if (options.gridpoints.size() > 0 && options.intervals != 0)
    throw std::invalid_argument("Specify either gridpoints or intervals, not both.");
  if (options.gridpoints.size() > 0)
    setGridpoints(options.gridpoints);
  else
    setIntervals(options.intervals);
  setLimitEnforcement(options.enforcement);
  setTargetDuration(options.duration);
  setCycleTime(options.cycle_time);
  setOutputType(options.output);
  m_planOptions = options;
}

void detail::AlgorithmCore::setLimitEnforcement(const LimitEnforcementOptions& options) {
  if (options.max_iterations < 0)
    throw std::invalid_argument("LimitEnforcementOptions: max_iterations must be nonnegative.");
  if (!std::isfinite(options.tolerance) || options.tolerance < 0)
    throw std::invalid_argument(
        "LimitEnforcementOptions: tolerance must be finite and nonnegative.");
  if (options.grid_refinements < 0)
    throw std::invalid_argument("LimitEnforcementOptions: grid_refinements must be nonnegative.");
  if (options.samples_per_segment < 1)
    throw std::invalid_argument("LimitEnforcementOptions: samples_per_segment must be at least 1.");
  if (options != m_enforcement) {
    m_enforcement = options;
    invalidateResult();
  }
}

void detail::AlgorithmCore::preparePathAndGrid() {
  // Compute the initial grid once per grid configuration.
  if (!m_limitSteps) m_limitSteps = std::make_unique<LimitSteps>(m_constraints, *m_path);
  if (!m_initialGridReady) {
    const Bound I = m_path->pathInterval();
    if (m_gridpointsInput.size() > 0) {
      m_initialGrid = m_gridpointsInput;
    } else if (m_requestedN == 0) {
      m_initialGrid = m_limitSteps->addTo(defaultGridpoints());
    } else {
      m_initialGrid = Vector::LinSpaced(m_requestedN + 1, I(0), I(1));
    }
    m_initialGridReady = true;
  }
  m_baseGrid = m_adaptedGrid.size() > 0 ? m_adaptedGrid : m_initialGrid;
  if (const auto* pp = dynamic_cast<const PiecewisePolyPath*>(m_path.get())) {
    for (int order = 0; order <= requiredPathContinuity(); ++order) {
      value_type where = 0;
      if (pp->derivativeJump(order, &where) <= kPathJumpTolerance) continue;
      static const char* names[] = {"The path", "The first derivative of the path",
                                    "The second derivative of the path"};
      std::ostringstream oss;
      oss << names[order] << " is discontinuous at s = " << where
          << (order == 0   ? "."
              : order == 1 ? ": the joint velocities of the trajectory would jump there."
                           : ": the joint accelerations of the trajectory would jump "
                             "there, which the jerk limits forbid.")
          << (order == 0 ? ""
                         : " Round it with smoothPath before "
                           "parameterizing, or "
                           "parameterize each smooth piece separately.");
      throw std::invalid_argument(oss.str());
    }
  }
  m_activeGrid = refineGridpoints(m_baseGrid);
  // A rest-to-rest profile requires at least one interior gridpoint if none was added.
  if (m_activeGrid.size() == 2) {
    m_baseGrid = Vector::LinSpaced(3, m_activeGrid[0], m_activeGrid[1]);
    m_activeGrid = m_baseGrid;
  }
  m_data.gridpoints = m_activeGrid;
  m_N = static_cast<int>(m_data.gridpoints.size()) - 1;
  if (m_N < 1) throw std::invalid_argument("N must be at least 1.");
  if (!m_data.gridpoints.allFinite() ||
      ((m_data.gridpoints.tail(m_N) - m_data.gridpoints.head(m_N)).array() <= 0).any())
    throw std::invalid_argument("Refined gridpoints must be finite and strictly increasing.");

  m_limitSteps->setGrid(m_data.gridpoints);

  const Vector& grid = m_data.gridpoints;
  const std::size_t n1 = static_cast<std::size_t>(grid.size());
  m_deltas = grid.tail(m_N) - grid.head(m_N);
  m_dq = m_path->eval(grid, 1);
  m_ddq = m_path->eval(grid, 2);
  checkVectors(m_dq, n1, m_path->dof(), "The first derivative of the path");
  checkVectors(m_ddq, n1, m_path->dof(), "The second derivative of the path");
}

void detail::AlgorithmCore::prepareCurves() {
  if (!interpolatesConstraints()) {
    m_toolCurves.reset();
    m_torqueCurve.reset();
    return;
  }
  if (!m_toolCurves) m_toolCurves = ToolCurves::create(m_constraints, *m_path, m_limitSteps.get());
  if (m_toolCurves) m_toolCurves->setGrid(m_data.gridpoints);
  if (!m_torqueCurve)
    m_torqueCurve = TorqueCurve::create(m_constraints, *m_path, m_limitSteps.get());
  if (m_torqueCurve) m_torqueCurve->setGrid(m_data.gridpoints);
}

detail::AlgorithmCore::ConstraintParams detail::AlgorithmCore::toolCurveParams(
    std::size_t c, const ToolCurve& curve) const {
  const Vector at = m_limitSteps->tighterSides(c);
  const Eigen::Index N1 = at.size();
  const bool box = m_toolCurves->isBox(c);
  ConstraintParams p;
  p.cid = c;
  p.hasUbounds = false;
  p.hasXbounds = m_toolCurves->quantity(c) == ToolCurve::kVelocity;
  if (p.hasXbounds) {
    p.xbound.resize(static_cast<std::size_t>(N1));
    if (!box) {
      for (Eigen::Index i = 0; i < N1; ++i) {
        const value_type limit = curve.velocity()->limitAt(at[i]), w = curve.d1(i).norm();
        const value_type sdmax = w > 0 ? limit / w : infty;
        p.xbound[static_cast<std::size_t>(i)] << 0, sdmax * sdmax;
      }
      return p;
    }
    const auto& vel = *curve.velocityBox();
    const Eigen::Index m = vel.count();
    fillVelocityBounds(
        vel, c, at, *m_limitSteps, [&](Eigen::Index i) { return curve.d1(i).head(m); }, p.xbound);
    return p;
  }
  if (box) {
    const auto& acc = *curve.accelerationBox();
    const Eigen::Index m = acc.count();
    p.constantF = acc.constantF();
    p.Fa.resize(2 * m, N1);
    p.Fb.resize(2 * m, N1);
    for (Eigen::Index i = 0; i < N1; ++i) {
      p.Fa.col(i) << curve.d1(i).head(m), -curve.d1(i).head(m);
      p.Fb.col(i) << curve.d2(i).head(m), -curve.d2(i).head(m);
    }
    fillBoxLimits(acc, c, at, *m_limitSteps, p.G);
    return p;
  }
  using V3 = ToolCurve::V3;
  const NormFaces faces = ToolCurve::inscribedPolygon(curve.acceleration()->directions());
  const auto nx = faces.normals.col(0), ny = faces.normals.col(1);
  p.constantF = false;
  p.Fa.setZero(faces.normals.rows(), N1);
  p.Fb.setZero(faces.normals.rows(), N1);
  p.G.resize(faces.normals.rows(), N1);
  V3 e1 = V3::UnitX(), e2 = V3::Zero();
  for (Eigen::Index i = 0; i < N1; ++i) {
    const value_type limit = curve.acceleration()->limitAt(at[i]);
    p.G.col(i).setConstant(limit * faces.radius);
    if (!std::isfinite(limit)) continue;
    const V3 &A = curve.d1(i), &B = curve.d2(i);
    const value_type eps = 1e-9 * std::max(A.norm(), B.norm());
    const V3 previous = e1;
    if (A.norm() > eps)
      e1 = A.normalized();
    else if (B.norm() > eps)
      e1 = B.normalized();
    if (i > 0 && e1.dot(previous) < 0) e1 = -e1;
    const value_type b1 = e1.dot(B);
    const V3 normal = B - b1 * e1;
    value_type b2 = normal.norm();
    if (b2 > eps) {
      if (normal.dot(e2) < 0) b2 = -b2;
      e2 = normal / b2;
    } else {
      b2 = 0;
    }
    p.Fa.col(i) = e1.dot(A) * nx;
    p.Fb.col(i) = b1 * nx + b2 * ny;
  }
  return p;
}

detail::AlgorithmCore::ConstraintParams detail::AlgorithmCore::torqueCurveParams() const {
  // As in JointTorque: rows for the upper limits, then for the lower limits.
  const TorqueCurve& curve = *m_torqueCurve;
  const Eigen::Index N1 = m_data.gridpoints.size(), dof = curve.dof();
  ConstraintParams p;
  p.cid = curve.constraintId();
  p.hasUbounds = false;
  p.hasXbounds = false;
  for (Matrix* m : {&p.Fa, &p.Fb, &p.Fc}) m->resize(2 * dof, N1);
  for (Eigen::Index i = 0; i < N1; ++i) {
    p.Fa.col(i) << curve.a(i).head(dof).matrix(), -curve.a(i).head(dof).matrix();
    p.Fb.col(i) << curve.b(i).head(dof).matrix(), -curve.b(i).head(dof).matrix();
    p.Fc.col(i) << curve.c(i).head(dof).matrix(), -curve.c(i).head(dof).matrix();
  }
  fillBoxLimits(curve.constraint(), p.cid, m_limitSteps->tighterSides(p.cid), *m_limitSteps, p.G);
  if (p.Fc.isZero(0)) p.Fc.resize(0, 0);
  return p;
}

void detail::AlgorithmCore::evaluateSecondOrderConstraints() {
  const Vector& grid = m_data.gridpoints;
  const Eigen::Index N1 = grid.size();
  const std::size_t n1 = static_cast<std::size_t>(N1);

  prepareCurves();
  m_params.clear();
  m_hasStaticPart.assign(m_constraints.size(), 0);
  for (std::size_t c = 0; c < m_constraints.size(); ++c) {
    const LinearConstraint& lc = *m_constraints[c];
    if (lc.order() != 2) continue;
    // Where the limits are evaluated. The path derivatives are the same there.
    const Vector at = lc.isPositionDependent() ? m_limitSteps->tighterSides(c) : Vector();
    const Vector& positions = at.size() > 0 ? at : grid;
    if (const ToolCurve* curve = m_toolCurves ? m_toolCurves->find(c) : nullptr) {
      m_params.push_back(toolCurveParams(c, *curve));
      continue;
    }
    if (m_torqueCurve && m_torqueCurve->ready() && m_torqueCurve->constraintId() == c) {
      m_params.push_back(torqueCurveParams());
      m_hasStaticPart[c] = m_params.back().hasStaticFc();
      continue;
    }
    if (typeid(lc) == typeid(constraint::JointVelocity)) {
      const auto& vel = static_cast<const constraint::JointVelocity&>(lc);
      constraint::checkDof(vel.dof(), m_path->dof(), "JointVelocity");
      ConstraintParams p;
      p.cid = c;
      p.hasUbounds = false;
      p.hasXbounds = true;
      fillVelocityBounds(
          vel, c, positions, *m_limitSteps,
          [&](Eigen::Index i) -> const Vector& { return m_dq[static_cast<std::size_t>(i)]; },
          p.xbound);
      m_params.push_back(std::move(p));
      continue;
    }
    if (typeid(lc) == typeid(constraint::JointAcceleration)) {
      const auto& acc = static_cast<const constraint::JointAcceleration&>(lc);
      const Eigen::Index ndofs = acc.dof();
      constraint::checkDof(ndofs, m_path->dof(), "JointAcceleration");
      ConstraintParams p;
      p.cid = c;
      p.hasUbounds = false;
      p.hasXbounds = false;
      p.constantF = acc.constantF();
      p.Fa.resize(2 * ndofs, N1);
      p.Fb.resize(2 * ndofs, N1);
      for (Eigen::Index i = 0; i < N1; ++i) {
        p.Fa.col(i) << m_dq[i], -m_dq[i];
        p.Fb.col(i) << m_ddq[i], -m_ddq[i];
      }
      fillBoxLimits(acc, c, positions, *m_limitSteps, p.G);
      m_params.push_back(std::move(p));
      continue;
    }
    Vectors a, b, cc, g;
    Matrices F;
    ConstraintParams p;
    p.cid = c;
    detail::computeRawParams(lc, *m_path, positions, a, b, cc, F, g, p.ubound, p.xbound);
    p.hasUbounds = !p.ubound.empty() || lc.hasUbounds();
    p.hasXbounds = !p.xbound.empty() || lc.hasXbounds();
    if (lc.hasStaticPart(*m_path, grid)) m_hasStaticPart[c] = 1;
    const std::string name = "Constraint " + std::to_string(c);
    const bool hasLinear = !F.empty() || lc.hasLinearInequalities();
    const bool explicitLinear = lc.nbConstraints() > 0;
    const Eigen::Index k = explicitLinear ? lc.nbConstraints() : (!F.empty() ? F[0].rows() : 0);
    const Eigen::Index m = explicitLinear ? lc.nbVariables() : (!F.empty() ? F[0].cols() : 0);
    const bool constF = explicitLinear ? lc.constantF() : (F.size() == 1);
    p.constantF = constF;
    if (hasLinear) {
      if (k <= 0 || m <= 0)
        throw std::invalid_argument(name + ": linear inequalities need positive k and m.");
      checkVectors(a, n1, m, name + ": coefficient a");
      checkVectors(b, n1, m, name + ": coefficient b");
      checkVectors(cc, n1, m, name + ": coefficient c");
      const std::size_t nF = constF ? 1 : n1;
      if (F.size() != nF || g.size() != nF)
        throw std::invalid_argument(name + ": wrong number of F or g.");
      for (std::size_t i = 0; i < nF; ++i) {
        if (F[i].rows() != k || F[i].cols() != m || g[i].size() != k)
          throw std::invalid_argument(name + ": F or g has the wrong shape.");
        if (!F[i].allFinite() || g[i].hasNaN())
          throw std::invalid_argument(name + ": F or g is not a number.");
      }
    }
    for (const Bounds* bounds :
         {p.hasUbounds ? &p.ubound : nullptr, p.hasXbounds ? &p.xbound : nullptr}) {
      if (!bounds) continue;
      if (bounds->size() != n1) throw std::invalid_argument(name + ": wrong number of bounds.");
      for (const Bound& bound : *bounds)
        if (bound.hasNaN()) throw std::invalid_argument(name + ": a bound is not a number.");
    }
    if (hasLinear) {
      p.Fa.resize(k, N1);
      p.Fb.resize(k, N1);
      p.Fc.resize(k, N1);
      p.G.resize(k, N1);
      bool anyNonZeroFc = false;
      for (Eigen::Index i = 0; i < N1; ++i) {
        const std::size_t idxF = constF ? 0 : i;
        p.Fa.col(i).noalias() = F[idxF] * a[i];
        p.Fb.col(i).noalias() = F[idxF] * b[i];
        p.Fc.col(i).noalias() = F[idxF] * cc[i];
        if (!p.Fa.col(i).allFinite() || !p.Fb.col(i).allFinite() || !p.Fc.col(i).allFinite())
          throw std::invalid_argument(name + ": constraint coefficients are not finite.");
        p.G.col(i) = g[idxF];
        if ((p.Fc.col(i).array() != 0).any()) {
          anyNonZeroFc = true;
          m_hasStaticPart[c] = 1;
        }
      }
      if (!anyNonZeroFc) p.Fc.resize(0, 0);
    }
    if (lc.isPositionDependent()) {
      const std::vector<Eigen::Index> mixed = m_limitSteps->mixedGridSteps(c);
      if (!mixed.empty()) {
        Vector afterPos(static_cast<Eigen::Index>(mixed.size()));
        for (std::size_t idx = 0; idx < mixed.size(); ++idx)
          afterPos[static_cast<Eigen::Index>(idx)] = m_limitSteps->after(mixed[idx]);
        Vectors a2, b2, cc2, g2;
        Matrices F2;
        Bounds u2, x2;
        detail::computeRawParams(lc, *m_path, afterPos, a2, b2, cc2, F2, g2, u2, x2);
        for (std::size_t idx = 0; idx < mixed.size(); ++idx) {
          const Eigen::Index i = mixed[idx];
          const std::size_t iu = static_cast<std::size_t>(i);
          if (hasLinear && !g2.empty()) {
            const std::size_t idxG = g2.size() == 1 ? 0 : idx;
            if (g2[idxG].size() != k || g2[idxG].hasNaN())
              throw std::invalid_argument(name + ": F or g is not a number.");
            p.G.col(i) = p.G.col(i).cwiseMin(g2[idxG]);
          }
          if (p.hasUbounds && idx < u2.size()) {
            if (u2[idx].hasNaN()) throw std::invalid_argument(name + ": a bound is not a number.");
            p.ubound[iu][0] = std::max(p.ubound[iu][0], u2[idx][0]);
            p.ubound[iu][1] = std::min(p.ubound[iu][1], u2[idx][1]);
          }
          if (p.hasXbounds && idx < x2.size()) {
            if (x2[idx].hasNaN()) throw std::invalid_argument(name + ": a bound is not a number.");
            p.xbound[iu][0] = std::max(p.xbound[iu][0], x2[idx][0]);
            p.xbound[iu][1] = std::min(p.xbound[iu][1], x2[idx][1]);
          }
        }
      }
    }
    m_params.push_back(std::move(p));
  }
}

void detail::AlgorithmCore::estimateVelocityScale() {
  const Vector& grid = m_data.gridpoints;
  const Eigen::Index N1 = grid.size();
  // Arc-length weighted median of typical squared path velocity x so short
  // high-curvature blends do not collapse the scale.
  const value_type pathLength = grid[N1 - 1] - grid[0];
  std::vector<value_type> xGrid(static_cast<std::size_t>(N1), infty);
  std::vector<std::pair<value_type, value_type>> xs, us;
  xs.reserve(static_cast<std::size_t>(N1));
  us.reserve(static_cast<std::size_t>(N1));
  for (Eigen::Index i = 0; i < N1; ++i) {
    value_type x = infty, u = infty;
    for (const ConstraintParams& p : m_params) {
      if (p.hasXbounds) x = std::min(x, p.xbound[i][1]);
      if (p.hasUbounds)
        u = std::min(u, std::max(std::abs(p.ubound[i][0]), std::abs(p.ubound[i][1])));
      if (!p.hasLinear()) continue;
      const Eigen::Index k = p.G.rows();
      const value_type* faCol = p.Fa.col(i).data();
      const value_type* fbCol = p.Fb.col(i).data();
      const value_type* gCol = p.G.col(i).data();
      const value_type* fcCol = p.hasStaticFc() ? p.Fc.col(i).data() : nullptr;
      for (Eigen::Index r = 0; r < k; ++r) {
        const value_type gv = gCol[r];
        const value_type fcv = fcCol ? fcCol[r] : value_type(0);
        const value_type headroom = gv - fcv;
        if (!std::isfinite(headroom)) continue;
        const value_type mag = std::abs(gv) + std::abs(fcv);
        if (std::abs(headroom) <= detail::kRelativeZero * mag) continue;
        // A row Fb x <= headroom bounds x > 0 only when Fb and headroom have
        // the same sign (Fb < 0 with headroom > 0 holds for all x >= 0).
        const value_type fb = fbCol[r];
        if (fb != 0 && (headroom / fb) > 0) x = std::min(x, headroom / fb);
        const value_type fa = faCol[r];
        if (fa != 0) u = std::min(u, std::abs(headroom / fa));
      }
    }
    xGrid[static_cast<std::size_t>(i)] = x;
    const value_type w = 0.5 * ((i > 0 ? m_deltas[i - 1] : value_type(0)) +
                                (i + 1 < N1 ? m_deltas[i] : value_type(0)));
    if (std::isfinite(u) && u > 0) us.emplace_back(u, w);
  }
  value_type uScale = infty;
  value_type uCapScale = infty;
  if (!us.empty()) {
    std::sort(us.begin(), us.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    value_type totalU = 0;
    for (const auto& p : us) totalU += p.second;
    uScale = 2 * detail::weightedQuantileSorted(us, totalU, 0.5) * pathLength;
    uCapScale = 2 * detail::weightedQuantileSorted(us, totalU, 0.95) * pathLength;
  }
  for (Eigen::Index i = 0; i < N1; ++i) {
    const value_type xe = std::min(xGrid[static_cast<std::size_t>(i)], uScale);
    if (std::isfinite(xe) && xe > 0) {
      const value_type w = 0.5 * ((i > 0 ? m_deltas[i - 1] : value_type(0)) +
                                  (i + 1 < N1 ? m_deltas[i] : value_type(0)));
      xs.emplace_back(xe, w);
    }
  }
  m_xScale = xs.empty() ? value_type(1) : detail::weightedQuantile(xs, 0.5);
  if (!std::isfinite(m_xScale) || !(m_xScale > 0)) m_xScale = 1;
  const value_type capBase =
      (std::isfinite(uCapScale) && uCapScale > 0) ? std::max(m_xScale, uCapScale) : m_xScale;
  m_xCap = kDefaultXCap * capBase;
}

void detail::AlgorithmCore::ensureDataSized() {
  const Eigen::Index N1 = m_activeGrid.size();
  if (m_data.gridpoints.size() != N1) m_data.gridpoints = m_activeGrid;
  if (m_data.path_velocities_squared.size() != N1) m_data.path_velocities_squared.setZero(N1);
  if (m_data.controllable_sets.rows() != N1 || m_data.controllable_sets.cols() != 2)
    m_data.controllable_sets.setZero(N1, 2);
  if (m_data.feasible_sets.rows() != N1 || m_data.feasible_sets.cols() != 2)
    m_data.feasible_sets.setZero(N1, 2);
}

void detail::AlgorithmCore::initialize() {
  if (m_initialized) {
    ensureDataSized();
    return;
  }
  preparePathAndGrid();
  m_samples->pathChanged();
  m_stationary = pathIsStationary();
  ensureDataSized();
  const PathDerivativeCache pathData(*m_path, m_data.gridpoints, &m_dq, &m_ddq);
  const PathDerivativeCacheScope cacheScope(&pathData);
  evaluateSecondOrderConstraints();

  const Eigen::Index N1 = m_data.gridpoints.size();
  m_limitScale.resize(m_constraints.size());
  for (std::size_t c = 0; c < m_constraints.size(); ++c) initLimitScale(c, m_limitScale[c]);
  m_stageRowOffset.assign(N1, 0);
  m_stageNbRows.assign(N1, 0);
  m_stageCoeffInfeasible.assign(N1, 0);
  m_stageInfeasible.assign(N1, 0);
  m_stageRestFeasible.assign(N1, 0);
  m_stageDirty.assign(N1, 1);
  m_stagesCompiled = false;
  m_anyStageExcludesRest = false;
  m_xBounds.assign(N1, Bound(0, infty));
  m_xUpperAtGridpoints.setConstant(N1, infty);
  m_uBounds.assign(N1, Bound(-infty, infty));
  estimateVelocityScale();
  evaluateThirdOrderConstraints(pathData);
  // Only reuse a grid after all constraints have been evaluated successfully.
  m_initialized = true;
}

ReturnCode detail::AlgorithmCore::solveSecondOrder() {
  compileStages();
  m_failedStage = -1;
  m_startVelocityInfeasible = false;
  ReturnCode rc = computeControllableSets();
  if (rc == ReturnCode::OK) rc = computeForwardPass();
  if (rc != ReturnCode::OK) return rc;
  const Vector& x = m_data.path_velocities_squared;
  // Hitting m_xCap without a finite velocity bound indicates an unconstrained DOF.
  const value_type cap = m_xCap * (1 - 1e-9);
  for (Eigen::Index i = 1; i < m_N; ++i) {
    if (x[i] < cap) continue;
    bool bounded = false;
    for (const ConstraintParams& p : m_params)
      bounded = bounded || (p.hasXbounds && std::isfinite(p.xbound[i][1]));
    if (bounded) continue;
    // A custom path can move between samples even when every sampled tangent is zero.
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
        << "): the fastest motion there is infinitely "
           "fast. Add a velocity or an acceleration limit on a joint that "
           "moves there.";
    throw std::invalid_argument(oss.str());
  }
  for (Eigen::Index i = 0; i < m_N; ++i) {
    const value_type both = x[i] + x[i + 1];
    if (both > 1e-14 * m_xScale && std::isfinite(both)) continue;
    m_messages << "The constraints leave no positive path velocity between "
                  "gridpoints "
               << i << " and " << i + 1 << " (s = " << m_data.gridpoints[i] << " to "
               << m_data.gridpoints[i + 1]
               << "). Check for a zero limit on a quantity that must "
                  "change there.\n";
    m_data.failure_position = m_data.gridpoints[i];
    return ReturnCode::ERR_FAIL_CONTROLLABLE;
  }
  return ReturnCode::OK;
}

Vector detail::AlgorithmCore::proposeGridpoints(const GeometricPath& path, double maxErrThreshold,
                                                int minNbPoints) {
  if (const auto* pp = dynamic_cast<const PiecewisePolyPath*>(&path)) {
    Vector seed = algorithm::Toppra3Core::proposeGridpoints(path);
    const std::size_t nSeg = pp->numSegments();
    if (nSeg > 1 && seed.size() >= 2) {
      const auto& bp = pp->breakpoints();
      const std::vector<char> curved = algorithm::classifyCurvedSegments(*pp);
      std::vector<char> needSwitch(nSeg, 0);
      int straightLegs = 0;
      if (curved.size() == nSeg) {
        for (std::size_t i = 0; i < nSeg; ++i) {
          if (!curved[i] && bp[i + 1] > bp[i] &&
              ((i > 0 && curved[i - 1]) || (i + 1 < nSeg && curved[i + 1]))) {
            needSwitch[i] = 1;
            ++straightLegs;
          }
        }
      }
      if (straightLegs > 0) {
        const int perLeg = 15;
        std::vector<value_type> refined;
        refined.reserve(static_cast<std::size_t>(seed.size()) +
                        static_cast<std::size_t>(straightLegs) * perLeg);
        refined.push_back(seed[0]);
        for (Eigen::Index k = 1; k < seed.size(); ++k) {
          const value_type left = seed[k - 1];
          const value_type right = seed[k];
          const value_type mid = 0.5 * (left + right);
          const auto it = std::upper_bound(bp.begin() + 1, bp.end() - 1, mid);
          const std::size_t seg = std::min(static_cast<std::size_t>(it - bp.begin() - 1), nSeg - 1);
          if (needSwitch[seg]) {
            const value_type maxStep = (bp[seg + 1] - bp[seg]) / perLeg;
            if (maxStep > 0 && right - left > maxStep * (1 + 1e-9)) {
              const int parts = static_cast<int>(std::ceil((right - left) / maxStep));
              for (int p = 1; p < parts; ++p) {
                const value_type pt = left + (right - left) * p / parts;
                if (pt > refined.back() && pt < right) refined.push_back(pt);
              }
            }
          }
          refined.push_back(right);
        }
        seed = Eigen::Map<const Vector>(refined.data(), static_cast<Eigen::Index>(refined.size()));
      }
    }
    return path.proposeGridpoints(maxErrThreshold, 100, 0, minNbPoints, std::move(seed));
  }
  return path.proposeGridpoints(maxErrThreshold, 100, 0, minNbPoints);
}

Vector detail::AlgorithmCore::defaultGridpoints() const {
  return m_limitSteps->anyContinuous()
             ? proposeGridpoints(*m_path, 1e-4, kContinuousLimitIntervals + 1)
             : proposeGridpoints(*m_path);
}

void detail::AlgorithmCore::restoreSolution(ParameterizationData data) { m_data = std::move(data); }

ReturnCode detail::AlgorithmCore::enforceLimits(bool refineForward) {
  for (std::size_t c = 0; c < m_limitScale.size(); ++c) initLimitScale(c, m_limitScale[c]);
  m_stagesCompiled = false;
  const bool enforce = limitsEnforced();
  const int iterations = enforce ? m_enforcement.max_iterations : 1;
  m_data.max_limit_ratio.reset();
  m_data.limits_satisfied = false;
  m_solveIndex = 0;
  ReturnCode rc = solveSecondOrder();
  if (rc != ReturnCode::OK) return rc;
  if (refineForward && enforce && m_enforcement.grid_refinements > 0) {
    Vector grid = refineForwardGrid();
    if (grid.size() > 0) {
      ++m_gridRefinement;
      useAdaptedGrid(std::move(grid));
      m_messages << "The forward pass stopped inside a spline. Nearby intervals were bisected "
                    "before jerk refinement.\n";
      rc = solveSecondOrder();
      if (rc != ReturnCode::OK) return rc;
    }
  }
  Vector secondOrderX = m_data.path_velocities_squared;
  Vector secondOrderA = m_data.path_accelerations;
  std::optional<ParameterizationData> best;
  std::vector<char> best_violated(m_N, 0), significant_violated(m_N, 0);
  value_type best_ratio = infty;
  m_violatedIntervals.assign(m_N, 0);
  for (int it = 0; it < iterations; ++it) {
    m_solveIndex = it;
    if (it > 0) {
      const bool anyDirty =
          !m_stagesCompiled ||
          std::any_of(m_stageDirty.begin(), m_stageDirty.end(), [](char d) { return d != 0; });
      if (anyDirty) {
        rc = solveSecondOrder();
        if (rc == ReturnCode::OK) {
          secondOrderX = m_data.path_velocities_squared;
          secondOrderA = m_data.path_accelerations;
        }
      } else {
        m_data.path_velocities_squared = secondOrderX;
        m_data.path_accelerations = secondOrderA;
        rc = ReturnCode::OK;
      }
    }
    if (rc == ReturnCode::OK) rc = refine();
    if (rc != ReturnCode::OK) {
      if (!best) return rc;
      m_messages << "Solve " << it + 1
                 << " of the limit enforcement failed; keeping the best "
                    "parameterization found so far.\n";
      break;
    }
    ++m_enforcementSolves;
    if (!enforce) return ReturnCode::OK;
    const auto trajectory = sampleOutput(it > 0);
    const value_type ratio = checkAndTightenLimits(*trajectory, it + 1 < iterations);
    VEGAM_LOG_DEBUG("limit enforcement solve " << it + 1 << ": max ratio " << ratio);
    if (std::isnan(ratio)) {
      m_messages << "A constraint returned a limit ratio that is not a "
                    "number for the output trajectory.\n";
      return ReturnCode::ERR_UNKNOWN;
    }
    for (Eigen::Index k = 0; k < m_N; ++k)
      if (m_violatedIntervals[k] >= detail::kViolatedSignificantly) significant_violated[k] = 1;
    if (!best || ratio < best_ratio) {
      best_ratio = ratio;
      recordLimitingSample(ratio);
      best_violated = m_violatedIntervals;
      // Only save a copy if another solve can overwrite this result.
      if (ratio <= 1 + m_enforcement.tolerance || it + 1 == iterations) {
        best.reset();
        break;
      }
      best = m_data;
    }
    // If tightening did not make an infinite violation (e.g. a zero bound on a
    // moving quantity) finite, further tightening iterations cannot help.
    if (it > 0 && !std::isfinite(ratio) && !std::isfinite(best_ratio)) break;
    // Stop early when a tiny uniform slowdown already removes the residual overshoot.
    if (m_enforcement.uniform_slowdown && it + 1 >= kSolvesBeforeSlowdown && ratio <= best_ratio &&
        requiredStretch(*trajectory, kSmallSlowdown) <= kSmallSlowdown)
      break;
  }
  if (best) restoreSolution(std::move(*best));
  m_data.limits_satisfied = best_ratio <= 1 + m_enforcement.tolerance;
  m_violatedIntervals.assign(m_N, 0);
  for (Eigen::Index k = 0; k < m_N; ++k)
    if (best_violated[k] || significant_violated[k]) m_violatedIntervals[k] = detail::kViolated;
  return ReturnCode::OK;
}

Vector detail::AlgorithmCore::adaptBaseGrid(const std::vector<char>& markData, bool globalBisect,
                                            Eigen::Index* bisectedCount) const {
  const Eigen::Index M = m_baseGrid.size() - 1;
  std::vector<char> markBase(M, 0);
  if (globalBisect) {
    markBase.assign(M, 1);
  } else {
    const Vector& g = m_data.gridpoints;
    const value_type* bg = m_baseGrid.data();
    bool any = false;
    for (Eigen::Index k = 0; k < m_N && k < static_cast<Eigen::Index>(markData.size()); ++k) {
      if (!markData[k]) continue;
      const value_type s0 = g[k], s1 = g[k + 1];
      const value_type eps = 1e-12 * (s1 - s0);
      const auto it = std::upper_bound(bg + 1, bg + M + 1, s0 + eps);
      Eigen::Index j = static_cast<Eigen::Index>(it - bg) - 1;
      if (j < 0) j = 0;
      for (; j < M && bg[j] < s1 - eps; ++j) {
        markBase[j] = 1;
        any = true;
      }
    }
    if (!any) markBase.assign(M, 1);
  }
  return bisectGrid(m_baseGrid, std::move(markBase), bisectedCount);
}

Vector detail::AlgorithmCore::bisectGrid(const Eigen::Ref<const Vector>& grid,
                                         std::vector<char> marked, Eigen::Index* bisectedCount) {
  const Eigen::Index M = grid.size() - 1;
  // Propagate 2:1 grading outward from marked cells.
  std::vector<Eigen::Index> queue;
  queue.reserve(static_cast<std::size_t>(M));
  for (Eigen::Index j = 0; j < M; ++j)
    if (marked[j]) queue.push_back(j);
  for (std::size_t head = 0; head < queue.size(); ++head) {
    const Eigen::Index j = queue[head];
    const value_type hChild = 0.5 * (grid[j + 1] - grid[j]);
    if (j > 0 && !marked[j - 1] && (grid[j] - grid[j - 1]) > kAdaptiveGradingRatio * hChild) {
      marked[j - 1] = 1;
      queue.push_back(j - 1);
    }
    if (j + 1 < M && !marked[j + 1] &&
        (grid[j + 2] - grid[j + 1]) > kAdaptiveGradingRatio * hChild) {
      marked[j + 1] = 1;
      queue.push_back(j + 1);
    }
  }
  Eigen::Index count = 0;
  std::vector<value_type> out;
  out.reserve(static_cast<std::size_t>(M + 1) + queue.size());
  for (Eigen::Index j = 0; j < M; ++j) {
    out.push_back(grid[j]);
    if (marked[j]) {
      const value_type mid = 0.5 * (grid[j] + grid[j + 1]);
      if (mid > grid[j] && mid < grid[j + 1]) {
        out.push_back(mid);
        ++count;
      }
    }
  }
  out.push_back(grid[M]);
  if (bisectedCount) *bisectedCount = count;
  return Eigen::Map<const Vector>(out.data(), out.size());
}

void detail::AlgorithmCore::resetDiagnostics() {
  m_messages.clear();
  resetRefinement();
  m_data.stationary = false;
  m_data.max_limit_ratio.reset();
  m_data.minimum_duration.reset();
  m_data.limiting_constraint.reset();
  m_data.limiting_position.reset();
  m_data.failure_position.reset();
  m_data.warnings.clear();
  m_worstConstraint = -1;
  m_worstPosition = std::numeric_limits<value_type>::quiet_NaN();
}

template <class Compute>
ReturnCode detail::AlgorithmCore::reportStatus(Compute&& compute) {
  m_lastException = nullptr;
  ReturnCode rc = ReturnCode::ERR_UNKNOWN;
  auto fail = [&](ReturnCode code, const char* what) {
    m_lastException = std::current_exception();
    rc = m_data.status = code;
    m_data.limits_satisfied = false;
    m_messages << what << '\n';
    VEGAM_LOG_WARN("Parameterization failed: " << toString(rc) << ": " << what);
  };
  if (!m_inputError.empty()) {
    invalidateResult();
    rc = m_data.status = ReturnCode::ERR_INVALID_INPUT;
    m_messages << m_inputError << '\n';
    VEGAM_LOG_WARN("Parameterization failed: " << toString(rc) << ": " << m_inputError);
  } else {
    try {
      rc = compute();
    } catch (const std::invalid_argument& e) {
      // The diagnostics must still describe this request when a caller reuses the solver.
      fail(ReturnCode::ERR_INVALID_INPUT, e.what());
    } catch (const std::exception& e) {
      fail(ReturnCode::ERR_UNKNOWN, e.what());
    } catch (...) {
      fail(ReturnCode::ERR_UNKNOWN, "Unknown exception.");
    }
  }
  m_data.message = m_messages.str();
  if (rc != ReturnCode::OK && m_data.message.empty()) m_data.message = toString(rc);
  return rc;
}

ReturnCode detail::AlgorithmCore::computePathParameterization() {
  return reportStatus([this] { return computeUnchecked(); });
}

ReturnCode detail::AlgorithmCore::computeFeasibleSets() {
  return reportStatus([this] { return computeFeasibleSetsUnchecked(); });
}

ReturnCode detail::AlgorithmCore::computeUnchecked() {
  const auto start = std::chrono::steady_clock::now();
  // Adaptive bisections belong to the previous request. Keep the cached
  // input path and base grid, but start each solve with its full retry budget.
  if (m_adaptedGrid.size() > 0) {
    m_adaptedGrid.resize(0);
    m_initialized = false;
  }
  m_gridRefinement = 0;
  resetDiagnostics();
  m_samples->beginSolve(m_constraints.size());
  if (!m_initialized) {
    m_toolCurves.reset();
    m_torqueCurve.reset();
  }
  initialize();
  const ReturnCode rc = m_stationary ? computeStationary() : computeImpl();
  const bool hadDiagnosticMessage = !m_messages.str().empty();
  if (!m_stationary) reportOutputWarnings();
  if (rc == ReturnCode::OK) m_data.failure_position.reset();
  m_data.compute_time =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  if (rc != ReturnCode::OK) {
    VEGAM_LOG_WARN("Parameterization failed: " << toString(rc) << ": " << m_messages.str());
  } else if (hadDiagnosticMessage) {
    VEGAM_LOG_INFO("Parameterization: " << m_messages.str());
  }
  return rc;
}

void detail::AlgorithmCore::reportOutputWarnings() {
  auto warn = [&](const std::string& message) {
    if (std::find(m_data.warnings.begin(), m_data.warnings.end(), message) != m_data.warnings.end())
      return;
    m_data.warnings.push_back(message);
    m_messages << message << '\n';
    VEGAM_LOG_WARN(message);
  };
  if (m_outputType != OutputType::ConstAccel) return;
  for (const LinearConstraintPtr& constraint : m_constraints)
    if (constraint->order() == 3) {
      warn(
          "ConstAccel output has acceleration jumps at gridpoints. Sampled jerk and torque "
          "rate omit these jumps. Use the default TOPPRA3 QuinticSpline for continuous "
          "acceleration.");
      return;
    }
}

bool detail::AlgorithmCore::hasLostHeadroom() const {
  for (std::size_t c = 0; c < m_constraints.size(); ++c)
    if (m_hasStaticPart[c] && m_limitScale[c].minCoeff() < kHeadroomRefinement) return true;
  return false;
}

std::vector<Eigen::Index> detail::AlgorithmCore::findVelocityDips(value_type threshold) const {
  const Vector& x = m_data.path_velocities_squared;
  std::vector<Eigen::Index> dips;
  for (Eigen::Index i = 1; i + 1 < x.size(); ++i) {
    const value_type around = std::min(x[i - 1], x[i + 1]);
    if (around > 0 && x[i] <= threshold * around) dips.push_back(i);
  }
  return dips;
}

bool detail::AlgorithmCore::slowDownAndRecord(value_type largest) {
  const value_type excess = m_data.max_limit_ratio.value_or(infty);
  const value_type ratio = slowDownToLimits(largest);
  if (!(ratio <= 1 + m_enforcement.tolerance)) return false;
  m_data.limits_satisfied = true;
  recordLimitingSample(ratio);
  m_messages << "Limit enforcement: the output exceeded its limits by "
                "a factor "
             << excess << " after " << m_enforcementSolves
             << " solves; the trajectory was slowed down uniformly by " << m_data.time_scaling
             << " to satisfy them."
             << (m_data.time_scaling > kSmallSlowdown
                     ? " Use more gridpoints for a faster trajectory.\n"
                     : "\n");
  return true;
}

bool detail::AlgorithmCore::markIntervalsForRefinement(ReturnCode rc,
                                                       const std::vector<Eigen::Index>& dips,
                                                       bool forTarget,
                                                       std::vector<char>& markData) const {
  markData.assign(m_N, 0);
  if (rc == ReturnCode::ERR_FAIL_CONTROLLABLE || rc == ReturnCode::ERR_FAIL_JERK_REFINEMENT ||
      forTarget)
    return true;
  if (rc == ReturnCode::ERR_FAIL_FORWARD_PASS) {
    if (m_failedStage >= 0 && m_failedStage < m_N) {
      const Eigen::Index k0 = std::max<Eigen::Index>(0, m_failedStage - 1);
      const Eigen::Index k1 = std::min<Eigen::Index>(m_N - 1, m_failedStage + 1);
      for (Eigen::Index k = k0; k <= k1; ++k) markData[k] = 1;
      return false;
    }
    return true;
  }
  if (!m_data.limits_satisfied) {
    for (Eigen::Index k = 0; k < m_N && k < static_cast<Eigen::Index>(m_violatedIntervals.size());
         ++k)
      if (m_violatedIntervals[k]) markData[k] = 1;
  }
  for (std::size_t c = 0; c < m_constraints.size(); ++c) {
    if (!m_hasStaticPart[c]) continue;
    for (Eigen::Index i = 0; i <= m_N; ++i) {
      if (m_limitScale[c][i] < kHeadroomRefinement) {
        if (i > 0) markData[i - 1] = 1;
        if (i < m_N) markData[i] = 1;
      }
    }
  }
  for (Eigen::Index i : dips) markData[i - 1] = markData[i] = 1;
  return false;
}

ReturnCode detail::AlgorithmCore::computeImpl() {
  m_enforcementSolves = 0;
  m_data.time_scaling = 1;
  const ReturnCode initial = enforceLimits(true);
  const bool splitEarly = m_gridRefinement > 0;
  const ReturnCode rc = finishComputation(initial);
  const bool positionDependent =
      std::any_of(m_constraints.begin(), m_constraints.end(),
                  [](const LinearConstraintPtr& c) { return c->isPositionDependent(); });
  if (!splitEarly || positionDependent || rc == ReturnCode::OK || rc == ReturnCode::ERR_UNKNOWN ||
      rc == ReturnCode::ERR_INVALID_INPUT)
    return rc;

  // A predicted stop can disappear during jerk refinement. Retry the input
  // grid with the remaining bisection budget, retaining the best attempt.
  auto first = std::move(m_data);
  auto grid = std::move(m_adaptedGrid);
  auto messages = std::move(m_messages);
  m_data = {};
  resetDiagnostics();
  useAdaptedGrid({});
  finishComputation(enforceLimits());
  if (keepFirstAttempt(first, m_data))
    restoreGridSolution(std::move(first), std::move(grid), std::move(messages));
  return m_data.status;
}

struct detail::AlgorithmCore::CoarseSolution {
  ParameterizationData data;
  Vector adaptedGrid;
  Eigen::Index intervals;
  bool satisfied;
  value_type duration;
  std::vector<Eigen::Index> dips;
  bool liftedStops;
  detail::MessageLog messages;
};

bool detail::AlgorithmCore::targetMissed(value_type targetGain) const {
  if (!(m_targetDuration > 0)) return false;
  const value_type duration = currentDuration();
  if (!targetShorterThan(m_targetDuration, duration)) return false;
  const value_type gap = duration - m_targetDuration;
  return gap <= std::min(kTargetRefinementGap * duration, targetGain);
}

bool detail::AlgorithmCore::canRefineGrid(ReturnCode rc) const {
  if (rc == ReturnCode::OK) return limitsEnforced();
  return rc == ReturnCode::ERR_FAIL_CONTROLLABLE || rc == ReturnCode::ERR_FAIL_JERK_REFINEMENT ||
         (rc == ReturnCode::ERR_FAIL_FORWARD_PASS && !m_startVelocityInfeasible);
}

void detail::AlgorithmCore::useAdaptedGrid(Vector grid) {
  resetRefinement();
  m_adaptedGrid = std::move(grid);
  m_initialized = false;
  initialize();
}

void detail::AlgorithmCore::restoreGridSolution(ParameterizationData data, Vector grid,
                                                MessageLog messages) {
  m_messages = std::move(messages);
  useAdaptedGrid(std::move(grid));
  restoreSolution(std::move(data));
  compileStages();
}

bool detail::AlgorithmCore::bisectMarkedIntervals(const std::vector<char>& markData,
                                                  bool globalBisect, const CoarseSolution& coarse,
                                                  Eigen::Index& bisected) {
  Vector nextGrid = adaptBaseGrid(markData, globalBisect, &bisected);
  if (bisected == 0) return false;
  ++m_gridRefinement;
  useAdaptedGrid(std::move(nextGrid));
  // If every newly inserted midpoint snapped onto an existing path
  // breakpoint in refineGridpoints, bisect the marked sub-intervals once
  // more so the refined grid actually gains resolution where needed.
  const Eigen::Index coarseSize = coarse.data.gridpoints.size();
  if (m_data.gridpoints.size() <= coarseSize) {
    Eigen::Index extra = 0;
    nextGrid = adaptBaseGrid(markData, globalBisect, &extra);
    if (extra > 0) {
      bisected += extra;
      useAdaptedGrid(std::move(nextGrid));
    }
    if (m_data.gridpoints.size() <= coarseSize) {
      restoreGridSolution(coarse.data, coarse.adaptedGrid, coarse.messages);
      return false;
    }
  }
  return true;
}

bool detail::AlgorithmCore::refinementIsBetter(ReturnCode refined, value_type refinedDuration,
                                               const CoarseSolution& coarse) const {
  if (refined != ReturnCode::OK) return false;
  if (!coarse.satisfied) {
    if (m_data.limits_satisfied) return true;
    const value_type refinedRatio = m_data.max_limit_ratio.value_or(infty);
    const value_type coarseRatio = coarse.data.max_limit_ratio.value_or(infty);
    return std::isfinite(refinedRatio) && refinedRatio <= coarseRatio;
  }
  if (!m_data.limits_satisfied) return false;
  if (refinedDuration < coarse.duration) return true;
  // Removing a dip must not produce a slower trajectory that misses the target.
  if (targetShorterThan(m_targetDuration, refinedDuration)) return false;
  return !coarse.liftedStops && !coarse.dips.empty() &&
         findVelocityDips().size() < coarse.dips.size();
}

void detail::AlgorithmCore::explainRefinement(const CoarseSolution& coarse,
                                              value_type refinedDuration, Eigen::Index bisected,
                                              bool forTarget, value_type& targetGain) {
  const Eigen::Index intervals = coarse.intervals;
  const std::size_t coarseDips = coarse.dips.size();
  if (!coarse.satisfied) {
    m_messages << "Limit enforcement: the output exceeded its limits by "
                  "a factor "
               << coarse.data.max_limit_ratio.value_or(infty) << " on " << intervals
               << " gridpoint intervals; " << bisected << " intervals were bisected.\n";
  } else if (forTarget) {
    targetGain = coarse.duration - refinedDuration;
    m_messages << "The target duration (" << m_targetDuration
               << ") is shorter than the time-optimal duration on " << intervals
               << " gridpoint intervals (" << coarse.duration << "); they were bisected ("
               << bisected << " intervals).\n";
  } else if (coarse.liftedStops) {
    m_messages << "The path velocity remained near zero after warm starting. " << bisected
               << " nearby intervals were bisected.\n";
  } else if (coarseDips > 0) {
    m_messages << "The path velocity dropped to zero at " << coarseDips << " gridpoint"
               << (coarseDips > 1 ? "s" : "") << " on " << intervals
               << " gridpoint intervals, which are too "
                  "coarse for the path there; they were bisected ("
               << bisected << " intervals).\n";
  } else {
    m_messages << "Limit enforcement: the headroom left by the static "
                  "part of a limit was more than halved on "
               << intervals << " gridpoint intervals; " << bisected
               << " intervals were bisected.\n";
  }
}

bool detail::AlgorithmCore::refineGridOnce(ReturnCode& rc, value_type& targetGain) {
  if (!canRefineGrid(rc)) return false;
  bool slowed = false;
  detail::MessageLog messagesBeforeSlowdown;
  if (rc == ReturnCode::OK && !m_data.limits_satisfied && m_enforcement.uniform_slowdown) {
    messagesBeforeSlowdown = m_messages;
    slowed = slowDownAndRecord(kSmallSlowdown);
  }
  const bool satisfied = rc == ReturnCode::OK && m_data.limits_satisfied;
  auto dips = satisfied ? findVelocityDips() : std::vector<Eigen::Index>();
  const bool resolved = satisfied && dips.empty() && !hasLostHeadroom();
  const bool forTarget = resolved && targetMissed(targetGain);
  bool liftedStops = false;
  if (resolved && !forTarget) {
    // Only try a lifted stop after resolving deeper dips. Accept this
    // speculative split only if it produces a faster verified trajectory.
    dips = liftedVelocityStops();
    if (dips.empty()) return false;
    liftedStops = true;
  }
  const CoarseSolution coarse{m_data,
                              m_adaptedGrid,
                              m_data.gridpoints.size() - 1,
                              satisfied,
                              satisfied ? currentDuration() : 0,
                              std::move(dips),
                              liftedStops,
                              m_messages};
  std::vector<char> markData;
  const bool globalBisect = markIntervalsForRefinement(rc, coarse.dips, forTarget, markData);
  Eigen::Index bisected = 0;
  if (!bisectMarkedIntervals(markData, globalBisect, coarse, bisected)) return false;

  if (slowed) m_messages = messagesBeforeSlowdown;
  m_data.time_scaling = 1;
  const ReturnCode refined = enforceLimits();
  if (rc != ReturnCode::OK) {
    if (globalBisect)
      m_messages << "The computation failed on " << coarse.intervals
                 << " gridpoint intervals; they were bisected.\n";
    else
      m_messages << "The computation failed on " << coarse.intervals << " gridpoint intervals; "
                 << bisected << " intervals were bisected.\n";
    rc = refined;
    return true;
  }
  if (coarse.satisfied && refined == ReturnCode::OK && !m_data.limits_satisfied &&
      m_enforcement.uniform_slowdown)
    slowDownAndRecord(kSmallSlowdown);
  const value_type refinedDuration =
      coarse.satisfied && refined == ReturnCode::OK ? currentDuration() : infty;
  if (!refinementIsBetter(refined, refinedDuration, coarse)) {
    restoreGridSolution(coarse.data, coarse.adaptedGrid, coarse.messages);
    return false;
  }
  explainRefinement(coarse, refinedDuration, bisected, forTarget, targetGain);
  return true;
}

ReturnCode detail::AlgorithmCore::finishComputation(ReturnCode rc) {
  value_type targetGain = infty;
  while (m_gridRefinement < m_enforcement.grid_refinements)
    if (!refineGridOnce(rc, targetGain)) break;

  if (rc != ReturnCode::OK) {
    m_data.status = rc;
    return rc;
  }
  if (!limitsEnforced()) {
    m_data.status = applyTargetDuration();
    return m_data.status;
  }
  const value_type best_ratio = m_data.max_limit_ratio.value_or(0);
  if (!m_data.limits_satisfied && m_enforcement.uniform_slowdown) slowDownAndRecord(infty);
  if (!m_data.limits_satisfied) {
    m_messages << "Limit enforcement: the output trajectory exceeds its "
                  "limits by a factor "
               << best_ratio << ".\n";
    m_data.status = ReturnCode::ERR_LIMITS_NOT_SATISFIED;
    return m_data.status;
  }
  const std::vector<Eigen::Index> dips = findVelocityDips();
  if (!dips.empty())
    m_messages << "The path velocity drops to zero at " << dips.size() << " gridpoint"
               << (dips.size() > 1 ? "s" : "")
               << " inside the path (first at s = " << m_data.gridpoints[dips.front()]
               << "): the gridpoints are too coarse for the path there.\n";
  m_data.status = applyTargetDuration();
  return m_data.status;
}

ReturnCode detail::AlgorithmCore::applyTargetDuration() {
  const value_type optimal = currentDuration();
  m_data.minimum_duration = optimal;
  if (!(m_targetDuration > 0) && !(m_cycleTime > 0)) return ReturnCode::OK;
  if (targetShorterThan(m_targetDuration, optimal)) {
    m_messages << "The target duration (" << m_targetDuration
               << ") is shorter than the time-optimal duration on "
               << (m_data.gridpoints.size() - 1) << " gridpoint intervals (" << optimal << ").\n";
    return ReturnCode::ERR_TARGET_DURATION;
  }
  if (!(optimal > 0)) return ReturnCode::OK;

  const value_type target = requestedDuration(optimal);
  if (target <= optimal) return ReturnCode::OK;
  // Preserve enforcement time_scaling separately from user-requested duration stretch.
  const value_type scaling = m_data.time_scaling;
  stretchTime(target / optimal);
  m_data.time_scaling = scaling;
  if (!limitsEnforced()) return ReturnCode::OK;
  const value_type ratio = checkAndTightenLimits(*sampleOutput(), false);
  if (std::isnan(ratio)) {
    m_messages << "A constraint returned a limit ratio that is not a "
                  "number for the output trajectory.\n";
    return ReturnCode::ERR_UNKNOWN;
  }
  m_data.limits_satisfied = ratio <= 1 + m_enforcement.tolerance;
  recordLimitingSample(ratio);
  if (!m_data.limits_satisfied) {
    m_messages << "Slowed down to the target duration, the trajectory "
                  "exceeds its limits by a factor "
               << ratio << ": a limit excludes rest somewhere on the path.\n";
    return ReturnCode::ERR_LIMITS_NOT_SATISFIED;
  }
  return ReturnCode::OK;
}

value_type detail::AlgorithmCore::requestedDuration(value_type optimal) const {
  value_type target = m_targetDuration;
  if (m_cycleTime > 0) {
    const value_type base = m_targetDuration > 0 ? std::max(optimal, m_targetDuration) : optimal;
    const value_type steps = base / m_cycleTime;
    if (!std::isfinite(steps))
      throw std::invalid_argument("The cycle time is too small for the trajectory duration.");
    target = detail::quantizeCycleSteps(steps).steps * m_cycleTime;
  }
  return target;
}

bool detail::AlgorithmCore::pathIsStationary() const {
  const Bound I = m_path->pathInterval();
  const Vector q0 = m_path->evalSingle(I[0]);
  const value_type tol = 64 * std::numeric_limits<value_type>::epsilon() *
                         std::max<value_type>(1, q0.size() ? q0.cwiseAbs().maxCoeff() : 0);
  if (const auto* pp = dynamic_cast<const PiecewisePolyPath*>(m_path.get())) {
    const std::vector<value_type>& breaks = pp->breakpoints();
    for (std::size_t i = 0; i < pp->numSegments(); ++i) {
      const auto c = pp->segmentCoefficients(i);
      const value_type h = breaks[i + 1] - breaks[i];
      const Eigen::Index degree = c.rows() - 1;
      for (Eigen::Index r = 0; r < degree; ++r)
        if (c.row(r).cwiseAbs().maxCoeff() * std::pow(h, degree - r) > tol) return false;
      if ((c.row(degree).transpose() - q0.head(c.cols())).cwiseAbs().maxCoeff() > tol) return false;
    }
    return true;
  }
  return m_path->isConstant();
}

// A signed inequality L <= R at rest. For a negative upper bound the
// utilization is |R| / |L|, since a larger negative load is feasible.
value_type detail::AlgorithmCore::staticRowRatio(const Eigen::Ref<const Vector>& lhs,
                                                 const Eigen::Ref<const Vector>& rhs) {
  value_type worst = 0;
  for (Eigen::Index j = 0; j < rhs.size(); ++j) {
    if (!std::isfinite(lhs[j])) return std::numeric_limits<value_type>::quiet_NaN();
    if (rhs[j] < 0)
      worst = std::max(worst, lhs[j] < 0 ? rhs[j] / lhs[j] : infty);
    else if (lhs[j] > 0)
      worst = std::max(worst, rhs[j] > 0 ? lhs[j] / rhs[j] : infty);
  }
  return worst;
}

value_type detail::AlgorithmCore::stationaryRowRatio(std::size_t cid, Eigen::Index i) const {
  for (const ConstraintParams& p : m_params) {
    if (p.cid != cid) continue;
    if ((p.hasUbounds && (p.ubound[i][0] > 0 || p.ubound[i][1] < 0)) ||
        (p.hasXbounds && (p.xbound[i][0] > 0 || p.xbound[i][1] < 0)))
      return infty;
    // At rest (u = x = 0), Fa*u + Fb*x + Fc <= G reduces to Fc <= G.
    if (!p.hasLinear()) return 0;
    if (!p.hasStaticFc()) return (p.G.col(i).array() < 0).any() ? infty : value_type(0);
    return staticRowRatio(p.Fc.col(i), p.G.col(i));
  }
  return -1;
}

ReturnCode detail::AlgorithmCore::computeStationary() {
  const Vector& g = m_data.gridpoints;
  const Eigen::Index N1 = g.size();
  m_data.stationary = true;
  m_stationaryDuration = m_targetDuration > 0 ? requestedDuration(0) : 0;
  m_data.time_scaling = 1;
  m_data.minimum_duration.reset();
  m_enforcementSolves = 0;
  m_data.path_velocities_squared.setZero(N1);
  m_data.path_accelerations.setZero(N1);
  m_data.controllable_sets.setZero(N1, 2);
  m_data.feasible_sets.setZero(N1, 2);
  const Vector q = m_path->evalSingle(g[0]);
  const Vector zero = Vector::Zero(m_path->dof());
  value_type worst = 0;
  m_worstConstraint = -1;
  for (std::size_t c = 0; c < m_constraints.size(); ++c)
    for (Eigen::Index i = 0; i < N1; ++i) {
      value_type r =
          detail::maxLimitRatioAt(*m_constraints[c], g[i], q, zero, zero, zero, m_ratioScratch);
      m_samples->checkAvailability(c, !(r < 0));
      if (r < 0) r = stationaryRowRatio(c, i);
      if (std::isnan(r)) {
        m_messages << "A constraint returned a limit ratio that is not a "
                      "number at rest.\n";
        return m_data.status = ReturnCode::ERR_UNKNOWN;
      }
      if (r < 0) continue;
      noteLimitRatio(c, g[i], r, worst);
    }
  m_data.limits_satisfied = worst <= 1 + m_enforcement.tolerance;
  recordLimitingSample(worst);
  if (!m_data.limits_satisfied) {
    m_messages << "The path does not move, and rest exceeds a limit by a "
                  "factor "
               << worst << " (constraint " << m_worstConstraint << ", s = " << m_worstPosition
               << ").\n";
    m_data.failure_position = m_worstPosition;
    return m_data.status = ReturnCode::ERR_LIMITS_NOT_SATISFIED;
  }
  m_data.minimum_duration = 0;
  m_messages << "The path does not move: the trajectory holds its start at "
                "rest for "
             << m_stationaryDuration << ".\n";
  return m_data.status = ReturnCode::OK;
}

ParameterizerPtr detail::AlgorithmCore::makeStationaryParameterizer() const {
  return std::make_shared<parameterizer::Stationary>(m_path, m_stationaryDuration);
}

void detail::AlgorithmCore::stretchTime(value_type c) {
  const value_type f = 1 / (c * c);
  m_data.path_velocities_squared *= f;
  m_data.path_accelerations *= f;
  m_data.time_scaling *= c;
}

}  // namespace vegam
