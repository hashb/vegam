// Portions of this file (gridpoint checks, controllable and feasible sets) are derived from toppra
// (https://github.com/hungpham2511/toppra), Copyright (c) 2017 Hung Pham, MIT License (see NOTICE).
// Ideas from intrinsic-core (https://github.com/intrinsic-ai/intrinsic-core); no code included.

#include "algorithm/core.hpp"

#include "algorithm/limit_steps.hpp"
#include "algorithm/output_samples.hpp"
#include "algorithm/tool_curve.hpp"
#include "algorithm/toppra3_core.hpp"
#include "algorithm/torque_curve.hpp"
#include "constraint/bounds_helpers.hpp"
#include "constraint/limit_ratios.hpp"
#include "constraint/path_derivative_cache.hpp"
#include "constraint/raw_params.hpp"
#include "cycle_quantize.hpp"
#include "exact_type.hpp"
#include "log_internal.hpp"
#include "solver/lp2d.hpp"
#include "tolerances.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vegam/constraint/joint_acceleration.hpp>
#include <vegam/geometric_path/piecewise_poly_path.hpp>
#include <vegam/parameterizer.hpp>
#include <vegam/parameterizer/stationary.hpp>

namespace vegam {

namespace {
constexpr value_type kDefaultXCap = 1e6;
constexpr value_type kHeadroomRefinement = 0.5;
constexpr value_type kSmallSlowdown = 1 + 1e-3;
constexpr int kSolvesBeforeSlowdown = 4;
constexpr value_type kTargetRefinementGap = 0.1;
constexpr value_type kAdaptiveGradingRatio = 2.2;
constexpr value_type kDurationTolerance = 1e-9;

bool targetShorterThan(value_type target, value_type duration) {
  return target > 0 && target < duration * (1 - kDurationTolerance);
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

template <class Write, class Merge>
void evalBoxGrid(const constraint::ComponentwiseConstraint& box, std::size_t cid,
                 const Vector& positions, const detail::LimitSteps& steps, Write&& write,
                 Merge&& merge) {
  const Eigen::Index m = box.count(), N1 = positions.size();
  Vector lo(m), hi(m), scales;
  const bool varies = box.isPositionDependent(),
             scaled = varies && detail::ConstraintAccess::isScaled(box);
  if (!varies)
    box.limitsInto(positions[0], lo, hi);
  else if (scaled)
    detail::ConstraintAccess::evalScales(box, positions, scales);
  for (Eigen::Index i = 0; i < N1; ++i) {
    if (scaled)
      detail::ConstraintAccess::writeScaledBounds(box, scales[i], lo, hi);
    else if (varies)
      box.limitsInto(positions[i], lo, hi);
    write(i, lo, hi);
  }
  if (!varies) return;
  for (const Eigen::Index i : steps.mixedGridSteps(cid)) {
    box.limitsInto(steps.after(i), lo, hi);
    merge(i, lo, hi);
  }
}

template <class EvalA, class EvalB>
void fillSignedBoxParams(const constraint::ComponentwiseConstraint& box, std::size_t cid,
                         Eigen::Index m, const Vector& positions, const detail::LimitSteps& steps,
                         Matrix& Fa, Matrix& Fb, Matrix& G, EvalA&& evalA, EvalB&& evalB) {
  const Eigen::Index N1 = positions.size();
  Fa.resize(2 * m, N1);
  Fb.resize(2 * m, N1);
  G.resize(2 * m, N1);
  for (Eigen::Index i = 0; i < N1; ++i) {
    Fa.col(i) << evalA(i), -evalA(i);
    Fb.col(i) << evalB(i), -evalB(i);
  }
  evalBoxGrid(
      box, cid, positions, steps,
      [&](Eigen::Index i, const Vector& lo, const Vector& hi) { G.col(i) << hi, -lo; },
      [&](Eigen::Index i, const Vector& lo, const Vector& hi) {
        G.col(i).head(m) = G.col(i).head(m).cwiseMin(hi);
        G.col(i).tail(m) = G.col(i).tail(m).cwiseMin(-lo);
      });
}

}  // namespace

const char* toString(ReturnCode code) {
  static constexpr const char* kNames[] = {
      "OK",
      "ERR_UNKNOWN",
      "ERR_FAIL_CONTROLLABLE",
      "ERR_FAIL_FORWARD_PASS",
      "ERR_UNINITIALIZED",
      "ERR_FAIL_FEASIBLE",
      "ERR_FAIL_JERK_REFINEMENT",
      "ERR_LIMITS_NOT_SATISFIED",
      "ERR_TARGET_DURATION",
      "ERR_INVALID_INPUT",
  };
  const int idx = static_cast<int>(code);
  return (idx >= 0 && idx < static_cast<int>(std::size(kNames))) ? kNames[idx] : "ERR_UNKNOWN";
}

detail::AlgorithmCore::AlgorithmCore(const GeometricPathPtr& path, LinearConstraintPtrs constraints)
    : m_constraints(std::move(constraints)),
      m_path(path),
      m_samples(std::make_unique<detail::OutputSamples>()),
      m_lp2d(std::make_unique<solver::LP2D>()),
      m_lp2dMin(std::make_unique<solver::LP2D>()) {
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

void detail::AlgorithmCore::configureOrRecordError(const PathState& start, const PathState& end,
                                                   const PlanOptions& options) {
  m_planOptions = options;
  if (!m_inputError.empty() || !m_unknownError.empty()) return;
  try {
    setEndStates(start, end);
    configure(options);
  } catch (...) {
    recordInitException(std::current_exception());
  }
}

void detail::AlgorithmCore::configure(const PlanOptions& options) {
  if (!m_inputError.empty()) throw std::invalid_argument(m_inputError);
  if (!m_unknownError.empty()) {
    if (m_initException) std::rethrow_exception(m_initException);
    throw std::runtime_error(m_unknownError);
  }
  setFastMode(options.fast_mode);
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
  // The solver chooses the accelerations then.
  if (constantAccelerationOutput()) m_start.acceleration = m_end.acceleration = 0;
  if (hasMovingEnd() && (options.duration > 0 || options.cycle_time > 0))
    throw std::invalid_argument(
        "duration and cycle_time need a start and an end at rest: the motion is slowed down "
        "uniformly to take longer, which would change the given velocities.");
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
    invalidateGrid();  // The default grid depends on whether limits are enforced.
  }
}

void detail::AlgorithmCore::preparePathAndGrid() {
  if (!m_limitSteps) m_limitSteps = std::make_unique<LimitSteps>(m_constraints, *m_path);
  if (!m_initialGridReady) {
    const Bound I = m_path->pathInterval();
    m_initialGrid = m_gridpointsInput.size() > 0 ? m_gridpointsInput
                    : m_requestedN == 0          ? m_limitSteps->addTo(defaultGridpoints())
                                                 : Vector::LinSpaced(m_requestedN + 1, I(0), I(1));
    m_initialGridReady = true;
  }
  m_baseGrid = m_adaptedGrid.size() > 0 ? m_adaptedGrid : m_initialGrid;
  if (const auto* pp = dynamic_cast<const PiecewisePolyPath*>(m_path.get())) {
    static const char* names[] = {"The path", "The first derivative of the path",
                                  "The second derivative of the path"};
    for (int order = 0; order <= requiredPathContinuity(); ++order) {
      value_type where = 0;
      if (pp->derivativeJump(order, &where) <= detail::kPathJumpTolerance) continue;
      std::ostringstream oss;
      oss << names[order] << " is discontinuous at s = " << where
          << (order == 0   ? "."
              : order == 1 ? ": the joint velocities of the trajectory would jump there."
                           : ": the joint accelerations of the trajectory would jump "
                             "there, which the jerk limits forbid.")
          << (order == 0 ? ""
                         : " Round it with smoothPath before parameterizing, or "
                           "parameterize each smooth piece separately.");
      throw std::invalid_argument(oss.str());
    }
  }
  m_activeGrid = refineGridpoints(m_baseGrid);
  if (m_activeGrid.size() == 2)
    m_activeGrid = m_baseGrid = Vector::LinSpaced(3, m_activeGrid[0], m_activeGrid[1]);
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
  p.hasXbounds = m_toolCurves->quantity(c) == ToolCurve::kVelocity;
  if (p.hasXbounds) {
    p.xbound.resize(static_cast<std::size_t>(N1));
    if (!box) {
      for (Eigen::Index i = 0; i < N1; ++i) {
        const value_type w = curve.d1(i).norm(),
                         sdmax = w > 0 ? curve.velocity()->limitAt(at[i]) / w : infty;
        p.xbound[static_cast<std::size_t>(i)] << 0, sdmax * sdmax;
      }
      return p;
    }
    const auto& vel = *curve.box(ToolCurve::kVelocity);
    const Eigen::Index m = vel.count();
    evalBoxGrid(
        vel, c, at, *m_limitSteps,
        [&](Eigen::Index i, const Vector& lo, const Vector& hi) {
          p.xbound[static_cast<std::size_t>(i)] =
              detail::ConstraintAccess::velocityBound(curve.d1(i).head(m), lo, hi);
        },
        [&](Eigen::Index i, const Vector& lo, const Vector& hi) {
          const Bound b = detail::ConstraintAccess::velocityBound(curve.d1(i).head(m), lo, hi);
          Bound& dst = p.xbound[static_cast<std::size_t>(i)];
          dst << std::max(dst[0], b[0]), std::min(dst[1], b[1]);
        });
    return p;
  }
  if (box) {
    const auto& acc = *curve.box(ToolCurve::kAcceleration);
    p.constantF = acc.constantF();
    fillSignedBoxParams(
        acc, c, acc.count(), at, *m_limitSteps, p.Fa, p.Fb, p.G,
        [&](Eigen::Index i) { return curve.d1(i).head(acc.count()); },
        [&](Eigen::Index i) { return curve.d2(i).head(acc.count()); });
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
  const TorqueCurve& curve = *m_torqueCurve;
  const Eigen::Index N1 = m_data.gridpoints.size(), dof = curve.dof();
  Vector buf(dof);
  auto gather = [&](auto&& blockAt) -> const Vector& {
    for (std::size_t blk = 0; blk < curve.numBlocks(); ++blk) {
      const Eigen::Index j0 = static_cast<Eigen::Index>(blk) * TorqueCurve::kBlockSize,
                         nb = curve.blockCount(blk);
      buf.segment(j0, nb) = blockAt(blk).head(nb).matrix();
    }
    return buf;
  };
  ConstraintParams p;
  p.cid = curve.constraintId();
  fillSignedBoxParams(
      curve.constraint(), p.cid, dof, m_limitSteps->tighterSides(p.cid), *m_limitSteps, p.Fa, p.Fb,
      p.G,
      [&](Eigen::Index i) -> const Vector& {
        return gather([&](std::size_t blk) { return curve.a(i, blk); });
      },
      [&](Eigen::Index i) -> const Vector& {
        return gather([&](std::size_t blk) { return curve.b(i, blk); });
      });
  p.Fc.resize(2 * dof, N1);
  for (Eigen::Index i = 0; i < N1; ++i) {
    const Vector& ci = gather([&](std::size_t blk) { return curve.c(i, blk); });
    p.Fc.col(i) << ci, -ci;
  }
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
    if (!m_computingFeasibleSets && handlesSecondOrderDirectly(c)) {
      if (m_torqueCurve && m_torqueCurve->ready() && m_torqueCurve->constraintId() == c) {
        bool anyStatic = false;
        for (Eigen::Index i = 0; i < N1 && !anyStatic; ++i)
          for (std::size_t blk = 0; blk < m_torqueCurve->numBlocks() && !anyStatic; ++blk)
            if ((m_torqueCurve->c(i, blk).head(m_torqueCurve->blockCount(blk)) != 0).any())
              anyStatic = true;
        m_hasStaticPart[c] = anyStatic ? 1 : 0;
      }
      continue;
    }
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
    if (const auto* acc = detail::exactCast<constraint::JointAcceleration>(lc)) {
      constraint::checkDof(acc->dof(), m_path->dof(), "JointAcceleration");
      ConstraintParams p;
      p.cid = c;
      p.constantF = acc->constantF();
      fillSignedBoxParams(
          *acc, c, acc->dof(), positions, *m_limitSteps, p.Fa, p.Fb, p.G,
          [&](Eigen::Index i) -> const Vector& { return m_dq[static_cast<std::size_t>(i)]; },
          [&](Eigen::Index i) -> const Vector& { return m_ddq[static_cast<std::size_t>(i)]; });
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
    const bool hasLinear = !F.empty() || lc.hasLinearInequalities(),
               explicitLinear = lc.nbConstraints() > 0;
    const Eigen::Index k = explicitLinear ? lc.nbConstraints() : (!F.empty() ? F[0].rows() : 0);
    const Eigen::Index m = explicitLinear ? lc.nbVariables() : (!F.empty() ? F[0].cols() : 0);
    const bool constF = p.constantF = explicitLinear ? lc.constantF() : (F.size() == 1);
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
        const std::size_t idxF = constF ? 0 : static_cast<std::size_t>(i);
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
      if (const auto mixed = m_limitSteps->mixedGridSteps(c); !mixed.empty()) {
        Vector afterPos(static_cast<Eigen::Index>(mixed.size()));
        for (std::size_t idx = 0; idx < mixed.size(); ++idx)
          afterPos[static_cast<Eigen::Index>(idx)] = m_limitSteps->after(mixed[idx]);
        Vectors a2, b2, cc2, g2;
        Matrices F2;
        Bounds u2, x2;
        detail::computeRawParams(lc, *m_path, afterPos, a2, b2, cc2, F2, g2, u2, x2);
        auto mergeBound = [&](Bounds& dst, const Bounds& src, std::size_t idx, std::size_t iu) {
          if (idx >= src.size()) return;
          if (src[idx].hasNaN()) throw std::invalid_argument(name + ": a bound is not a number.");
          dst[iu] << std::max(dst[iu][0], src[idx][0]), std::min(dst[iu][1], src[idx][1]);
        };
        for (std::size_t idx = 0; idx < mixed.size(); ++idx) {
          const Eigen::Index i = mixed[idx];
          const std::size_t iu = static_cast<std::size_t>(i);
          if (hasLinear && !g2.empty()) {
            const Vector& gv = g2[g2.size() == 1 ? 0 : idx];
            if (gv.size() != k || gv.hasNaN())
              throw std::invalid_argument(name + ": F or g is not a number.");
            p.G.col(i) = p.G.col(i).cwiseMin(gv);
          }
          if (p.hasUbounds) mergeBound(p.ubound, u2, idx, iu);
          if (p.hasXbounds) mergeBound(p.xbound, x2, idx, iu);
        }
      }
    }
    m_params.push_back(std::move(p));
  }
}

void detail::AlgorithmCore::estimateVelocityScale() {
  const Vector& grid = m_data.gridpoints;
  const Eigen::Index N1 = grid.size();
  const value_type pathLength = grid[N1 - 1] - grid[0];
  std::vector<value_type> xGrid(static_cast<std::size_t>(N1), infty);
  std::vector<std::pair<value_type, value_type>> xs, us;
  xs.reserve(static_cast<std::size_t>(N1));
  us.reserve(static_cast<std::size_t>(N1));
  auto weightAt = [&](Eigen::Index i) {
    return 0.5 * ((i > 0 ? m_deltas[i - 1] : 0.0) + (i + 1 < N1 ? m_deltas[i] : 0.0));
  };
  for (Eigen::Index i = 0; i < N1; ++i) {
    value_type x = infty, u = infty;
    for (const ConstraintParams& p : m_params) {
      if (p.hasXbounds) x = std::min(x, p.xbound[i][1]);
      if (p.hasUbounds)
        u = std::min(u, std::max(std::abs(p.ubound[i][0]), std::abs(p.ubound[i][1])));
      if (!p.hasLinear()) continue;
      const value_type *fa = p.Fa.col(i).data(), *fb = p.Fb.col(i).data(), *g = p.G.col(i).data(),
                       *fc = p.hasStaticFc() ? p.Fc.col(i).data() : nullptr;
      for (Eigen::Index r = 0; r < p.G.rows(); ++r) {
        const value_type fcv = fc ? fc[r] : 0.0, headroom = g[r] - fcv;
        if (!std::isfinite(headroom) ||
            std::abs(headroom) <= detail::kRelativeZero * (std::abs(g[r]) + std::abs(fcv)))
          continue;
        if (fb[r] != 0 && (headroom / fb[r]) > 0) x = std::min(x, headroom / fb[r]);
        if (fa[r] != 0) u = std::min(u, std::abs(headroom / fa[r]));
      }
    }
    if (i == 0) m_endAccelerationScale[0] = u;
    if (i == N1 - 1) m_endAccelerationScale[1] = u;
    xGrid[static_cast<std::size_t>(i)] = x;
    if (std::isfinite(u) && u > 0) us.emplace_back(u, weightAt(i));
  }
  value_type uScale = infty, uCapScale = infty;
  if (!us.empty()) {
    std::sort(us.begin(), us.end());
    value_type totalU = 0;
    for (const auto& p : us) totalU += p.second;
    uScale = 2 * detail::weightedQuantileSorted(us, totalU, 0.5) * pathLength;
    uCapScale = 2 * detail::weightedQuantileSorted(us, totalU, 0.95) * pathLength;
  }
  for (Eigen::Index i = 0; i < N1; ++i)
    if (const value_type xe = std::min(xGrid[static_cast<std::size_t>(i)], uScale);
        std::isfinite(xe) && xe > 0)
      xs.emplace_back(xe, weightAt(i));
  m_xScale = xs.empty() ? 1.0 : detail::weightedQuantile(xs, 0.5);
  if (!std::isfinite(m_xScale) || !(m_xScale > 0)) m_xScale = 1;
  m_xCap = kDefaultXCap *
           ((std::isfinite(uCapScale) && uCapScale > 0) ? std::max(m_xScale, uCapScale) : m_xScale);
}

void detail::AlgorithmCore::ensureDataSized() {
  const Eigen::Index N1 = m_activeGrid.size();
  if (m_data.gridpoints.size() != N1) m_data.gridpoints = m_activeGrid;
  if (m_data.path_velocities_squared.size() != N1) m_data.path_velocities_squared.setZero(N1);
  if (usesReachability()) {
    if (m_data.controllable_sets.rows() != N1 || m_data.controllable_sets.cols() != 2)
      m_data.controllable_sets.setZero(N1, 2);
  } else {
    m_data.controllable_sets.resize(0, 0);
  }
  if (m_data.feasible_sets.rows() != N1 || m_data.feasible_sets.cols() != 2)
    m_data.feasible_sets.setZero(N1, 2);
}

void detail::AlgorithmCore::initialize() {
  if (m_initialized) {
    ensureDataSized();
    return;
  }
  preparePathAndGrid();
  prepareCurves();
  if (recheckCurveGrid()) preparePathAndGrid();
  m_samples->pathChanged();
  m_stationary = pathIsStationary();
  ensureDataSized();
  const PathDerivativeCache pathData(*m_path, m_data.gridpoints, &m_dq, &m_ddq);
  const PathDerivativeCacheScope cacheScope(&pathData);
  evaluateSecondOrderConstraints();

  const Eigen::Index N1 = m_data.gridpoints.size();
  m_limitScale.resize(m_constraints.size());
  for (std::size_t c = 0; c < m_constraints.size(); ++c) initLimitScale(c, m_limitScale[c]);
  m_stagesCompiled = m_anyStageExcludesRest = m_needSecondOrderResolve = false;
  if (usesReachability() || m_computingFeasibleSets) {
    m_stageRowOffset.assign(N1, 0);
    m_stageNbRows.assign(N1, 0);
    m_stageCoeffInfeasible.assign(N1, 0);
    m_stageInfeasible.assign(N1, 0);
    m_stageRestFeasible.assign(N1, 0);
    m_stageDirty.assign(N1, 1);
    m_xBounds.assign(N1, Bound(0, infty));
    m_uBounds.assign(N1, Bound(-infty, infty));
    estimateVelocityScale();
  }
  evaluateThirdOrderConstraints(pathData);
  m_initialized = true;
}

ReturnCode detail::AlgorithmCore::solveSecondOrder() {
  m_validatedTrajectory.reset();
  compileStages();
  m_failedStage = -1;
  m_startVelocityInfeasible = false;
  ReturnCode rc = computeControllableSets();
  if (rc == ReturnCode::OK) rc = computeForwardPass();
  if (rc != ReturnCode::OK) return rc;
  const Vector& x = m_data.path_velocities_squared;
  const value_type cap = m_xCap * (1 - 1e-9);
  for (Eigen::Index i = 1; i < m_N; ++i) {
    if (x[i] < cap) continue;
    bool bounded = false;
    for (const ConstraintParams& p : m_params)
      bounded = bounded || (p.hasXbounds && std::isfinite(p.xbound[i][1]));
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
  for (Eigen::Index i = 0; i < m_N; ++i) {
    const value_type both = x[i] + x[i + 1];
    if (both > 1e-14 * m_xScale && std::isfinite(both)) continue;
    m_messages << "The constraints leave no positive path velocity between gridpoints " << i
               << " and " << i + 1 << " (s = " << m_data.gridpoints[i] << " to "
               << m_data.gridpoints[i + 1]
               << "). Check for a zero limit on a quantity that must change there.\n";
    m_data.failure_position = m_data.gridpoints[i];
    return ReturnCode::ERR_FAIL_CONTROLLABLE;
  }
  return ReturnCode::OK;
}

Vector detail::AlgorithmCore::proposeGridpoints(const GeometricPath& path, int minNbPoints,
                                                double maxErrThreshold) {
  const auto* pp = dynamic_cast<const PiecewisePolyPath*>(&path);
  if (!pp) return path.proposeGridpoints(1e-4, 100, 0, minNbPoints);
  Vector seed = algorithm::Toppra3Core::proposeGridpoints(path);
  const std::size_t nSeg = pp->numSegments();
  if (nSeg > 1 && seed.size() >= 2) {
    const auto& bp = pp->breakpoints();
    const std::vector<char> curved = algorithm::classifyCurvedSegments(*pp);
    std::vector<char> needSwitch(nSeg, 0);
    bool anySwitch = false;
    for (std::size_t i = 0; curved.size() == nSeg && i < nSeg; ++i)
      if (!curved[i] && bp[i + 1] > bp[i] &&
          ((i > 0 && curved[i - 1]) || (i + 1 < nSeg && curved[i + 1])))
        needSwitch[i] = anySwitch = true;
    if (anySwitch) {
      constexpr int kPerLeg = 15;
      std::vector<value_type> refined{seed[0]};
      for (Eigen::Index k = 1; k < seed.size(); ++k) {
        const value_type left = seed[k - 1], right = seed[k];
        const auto it = std::upper_bound(bp.begin() + 1, bp.end() - 1, 0.5 * (left + right));
        const std::size_t seg = std::min(static_cast<std::size_t>(it - bp.begin() - 1), nSeg - 1);
        const value_type maxStep = needSwitch[seg] ? (bp[seg + 1] - bp[seg]) / kPerLeg : 0.0;
        if (maxStep > 0 && right - left > maxStep * (1 + 1e-9)) {
          const int parts = static_cast<int>(std::ceil((right - left) / maxStep));
          for (int p = 1; p < parts; ++p)
            if (const value_type pt = left + (right - left) * p / parts;
                pt > refined.back() && pt < right)
              refined.push_back(pt);
        }
        refined.push_back(right);
      }
      seed = Eigen::Map<const Vector>(refined.data(), static_cast<Eigen::Index>(refined.size()));
    }
  }
  return path.proposeGridpoints(maxErrThreshold, 100, 0, minNbPoints, std::move(seed));
}

Vector detail::AlgorithmCore::defaultGridpoints() const {
  // Without enforcement nothing corrects what a coarser grid overshoots between gridpoints.
  return proposeGridpoints(*m_path,
                           m_limitSteps->anyContinuous() ? kContinuousLimitIntervals + 1 : 100,
                           limitsEnforced() ? kMaxGridError : 1e-4);
}

// The path acceleration changes most at the ends of the path and at limit steps, so halve the
// intervals there repeatedly toward that point. Leaves a grid the caller chose alone.
Vector detail::AlgorithmCore::refineGridpoints(const Vector& gridpoints) const {
  if (m_gridpointsInput.size() > 0 || m_requestedN > 0) return gridpoints;
  const Eigen::Index n = gridpoints.size();
  auto refineAt = [&](Eigen::Index i) {
    return i == 0 || i + 1 == n || m_limitSteps->isStep(gridpoints[i]);
  };
  std::vector<value_type> out{gridpoints[0]};
  for (Eigen::Index i = 1; i < n; ++i) {
    const value_type left = gridpoints[i - 1], right = gridpoints[i];
    const bool atLeft = refineAt(i - 1), atRight = refineAt(i);
    const value_type length = (atLeft && atRight ? 0.5 : 1.0) * (right - left);
    auto add = [&](value_type s) {
      if (s > out.back() && s < right) out.push_back(s);
    };
    for (int l = kGridHalvings; atLeft && l > 0; --l) add(left + std::ldexp(length, -l));
    if (atLeft && atRight) add(left + length);
    for (int l = 1; atRight && l <= kGridHalvings; ++l) add(right - std::ldexp(length, -l));
    out.push_back(right);
  }
  return Eigen::Map<const Vector>(out.data(), static_cast<Eigen::Index>(out.size()));
}

void detail::AlgorithmCore::restoreSolution(ParameterizationData data) {
  m_validatedTrajectory.reset();
  m_pendingStretch = 0;
  m_data = std::move(data);
}

template <class Solve>
ReturnCode detail::AlgorithmCore::solveOrLoosen(Solve&& solve) {
  if (!hasMovingEnd()) return solve();
  // From a state near the edge of what the limits allow, only the untightened limits may leave a
  // motion: loosen tightened limits until they do.
  const detail::MessageLog messages = m_messages;
  ReturnCode status = solve();
  while (limitsEnforced() && ((excludesStart(status) && allowToleranceNear(0)) ||
                              (excludesEnd(status) && allowToleranceNear(1)))) {
    m_messages = messages;
    status = solve();
  }
  for (const value_type fraction : {0.5, 1.0}) {
    if (!tightenedTooMuch(status)) break;
    m_messages = messages;
    loosenLimitScales(fraction);
    status = solve();
  }
  return status;
}

ReturnCode detail::AlgorithmCore::enforceLimits() {
  m_pendingStretch = 0;
  initLimitScales();
  m_stagesCompiled = m_needSecondOrderResolve = false;
  const bool enforce = limitsEnforced();
  const int iterations = enforce ? m_enforcement.max_iterations : 1;
  m_data.max_limit_ratio.reset();
  m_data.limits_satisfied = false;
  m_solveIndex = 0;
  const bool reachability = usesReachability();
  ReturnCode rc = ReturnCode::OK;
  Vector secondOrderX, secondOrderA;
  if (reachability) {
    rc = solveOrLoosen([this] { return solveSecondOrder(); });
    if (rc != ReturnCode::OK) return rc;
    secondOrderX = m_data.path_velocities_squared;
    secondOrderA = m_data.path_accelerations;
  }
  std::optional<ParameterizationData> best;
  std::vector<char> best_violated(m_N, 0), significant_violated(m_N, 0);
  value_type best_ratio = infty;
  m_violatedIntervals.assign(m_N, 0);
  for (int it = 0; it < iterations; ++it) {
    m_solveIndex = it;
    if (!reachability) {
      rc = solveOrLoosen([this] { return solveDirect(); });
    } else {
      if (it > 0) {
        if (!m_stagesCompiled || m_needSecondOrderResolve) {
          m_needSecondOrderResolve = false;
          rc = solveOrLoosen([this] { return solveSecondOrder(); });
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
    }
    if (rc != ReturnCode::OK) {
      if (!best) return rc;
      m_messages << "Solve " << it + 1
                 << " of the limit enforcement failed; keeping the best parameterization found so "
                    "far.\n";
      break;
    }
    ++m_enforcementSolves;
    if (!enforce) return ReturnCode::OK;
    const auto trajectory = sampleOutput(it > 0);
    const value_type ratio = checkAndTightenLimits(*trajectory, it + 1 < iterations);
    if (std::isnan(ratio)) {
      m_messages << "A constraint returned a limit ratio that is not a number for the output "
                    "trajectory.\n";
      return ReturnCode::ERR_UNKNOWN;
    }
    for (Eigen::Index k = 0; k < m_N; ++k)
      if (m_violatedIntervals[k] >= detail::kViolatedSignificantly) significant_violated[k] = 1;
    if (!best || ratio < best_ratio) {
      best_ratio = ratio;
      recordLimitingSample(m_worstRatio);
      best_violated = m_violatedIntervals;
      const bool satisfied = ratio <= 1 + m_enforcement.tolerance &&
                             std::all_of(m_violatedIntervals.begin(), m_violatedIntervals.end(),
                                         [](char v) { return v == 0; });
      if (satisfied || it + 1 == iterations) {
        best.reset();
        break;
      }
      best = m_data;
    }
    if (it > 0 && !std::isfinite(ratio) && !std::isfinite(best_ratio)) break;
    if (canScaleTime() && it + 1 >= kSolvesBeforeSlowdown && ratio <= best_ratio &&
        ratio <= 1.004) {
      if (const value_type st = requiredStretch(*trajectory, kSmallSlowdown);
          st <= kSmallSlowdown) {
        best.reset();
        m_pendingStretch = st;
        break;
      }
    }
  }
  if (best) restoreSolution(std::move(*best));
  m_data.limits_satisfied =
      best_ratio <= 1 + m_enforcement.tolerance &&
      std::all_of(best_violated.begin(), best_violated.end(), [](char v) { return v == 0; });
  m_violatedIntervals.assign(m_N, 0);
  for (Eigen::Index k = 0; k < m_N; ++k)
    if (best_violated[k] || significant_violated[k]) m_violatedIntervals[k] = detail::kViolated;
  return ReturnCode::OK;
}

Vector detail::AlgorithmCore::adaptBaseGrid(const std::vector<char>& markData, bool globalBisect,
                                            Eigen::Index* bisectedCount) const {
  const Eigen::Index M = m_baseGrid.size() - 1;
  std::vector<char> markBase(M, globalBisect ? 1 : 0);
  if (!globalBisect) {
    const Vector& g = m_data.gridpoints;
    const value_type* bg = m_baseGrid.data();
    bool any = false;
    for (Eigen::Index k = 0; k < m_N && k < static_cast<Eigen::Index>(markData.size()); ++k) {
      if (!markData[k]) continue;
      const value_type s0 = g[k], s1 = g[k + 1], eps = 1e-12 * (s1 - s0);
      Eigen::Index j = std::max<Eigen::Index>(
          0, static_cast<Eigen::Index>(std::upper_bound(bg + 1, bg + M + 1, s0 + eps) - bg) - 1);
      for (; j < M && bg[j] < s1 - eps; ++j) markBase[j] = any = true;
    }
    if (!any) markBase.assign(M, 1);
  }
  return bisectGrid(m_baseGrid, std::move(markBase), bisectedCount);
}

Vector detail::AlgorithmCore::bisectGrid(const Eigen::Ref<const Vector>& grid,
                                         std::vector<char> marked, Eigen::Index* bisectedCount) {
  const Eigen::Index M = grid.size() - 1;
  std::vector<Eigen::Index> queue;
  queue.reserve(static_cast<std::size_t>(M));
  for (Eigen::Index j = 0; j < M; ++j)
    if (marked[j]) queue.push_back(j);
  for (std::size_t head = 0; head < queue.size(); ++head) {
    const Eigen::Index j = queue[head];
    const value_type lim = kAdaptiveGradingRatio * 0.5 * (grid[j + 1] - grid[j]);
    for (const Eigen::Index nb : {j - 1, j + 1})
      if (nb >= 0 && nb < M && !marked[nb] && grid[nb + 1] - grid[nb] > lim) {
        marked[nb] = 1;
        queue.push_back(nb);
      }
  }
  Eigen::Index count = 0;
  std::vector<value_type> out;
  out.reserve(static_cast<std::size_t>(M + 1) + queue.size());
  for (Eigen::Index j = 0; j < M; ++j) {
    out.push_back(grid[j]);
    if (marked[j])
      if (const value_type mid = 0.5 * (grid[j] + grid[j + 1]);
          mid > grid[j] && mid < grid[j + 1]) {
        out.push_back(mid);
        ++count;
      }
  }
  out.push_back(grid[M]);
  if (bisectedCount) *bisectedCount = count;
  return Eigen::Map<const Vector>(out.data(), out.size());
}

void detail::AlgorithmCore::resetDiagnostics() {
  m_messages.clear();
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
  } else if (!m_unknownError.empty()) {
    invalidateResult();
    m_lastException = m_initException;
    rc = m_data.status = ReturnCode::ERR_UNKNOWN;
    m_messages << m_unknownError << '\n';
    VEGAM_LOG_WARN("Parameterization failed: " << toString(rc) << ": " << m_unknownError);
  } else {
    try {
      rc = compute();
    } catch (const std::invalid_argument& e) {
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
  if (m_splineBetweenEnds) m_initialized = m_initialGridReady = m_splineBetweenEnds = false;
  auto solve = [this] {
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
    if (m_stationary && hasMovingEnd())
      throw std::invalid_argument(
          "The path does not move, so it cannot start or end with a path velocity or "
          "acceleration.");
    return m_stationary ? computeStationary() : computeImpl();
  };
  ReturnCode rc = solve();
  const bool failed = rc == ReturnCode::ERR_LIMITS_NOT_SATISFIED ||
                      rc == ReturnCode::ERR_FAIL_FORWARD_PASS ||
                      rc == ReturnCode::ERR_FAIL_CONTROLLABLE;
  if (failed && hasMovingEnd() && usesReachability() && canOptimizeSpline()) {
    // A spline through a second-order solution can leave the limits where the acceleration
    // switches, and between moving ends slowing down does not help.
    const ParameterizationData data = m_data;
    const Vector grid = m_adaptedGrid;
    const detail::MessageLog messages = m_messages;
    m_splineBetweenEnds = true;
    m_initialized = m_initialGridReady = false;
    if (const ReturnCode second = solve();
        second == ReturnCode::OK || rc != ReturnCode::ERR_LIMITS_NOT_SATISFIED) {
      rc = second;
    } else {
      // The first attempt at least has a motion.
      m_splineBetweenEnds = m_initialGridReady = false;
      restoreGridSolution(data, grid, messages);
    }
  }
  const bool hadMsg = !m_messages.str().empty();
  if (!m_stationary) reportOutputWarnings();
  if (rc == ReturnCode::OK) m_data.failure_position.reset();
  m_data.compute_time =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  if (rc != ReturnCode::OK)
    VEGAM_LOG_WARN("Parameterization failed: " << toString(rc) << ": " << m_messages.str());
  else if (hadMsg)
    VEGAM_LOG_INFO("Parameterization: " << m_messages.str());
  return rc;
}

void detail::AlgorithmCore::reportOutputWarnings() {
  if (m_outputType != OutputType::ConstAccel) return;
  for (const LinearConstraintPtr& constraint : m_constraints)
    if (constraint->order() == 3) {
      const std::string msg =
          "ConstAccel output has acceleration jumps at gridpoints. Sampled jerk and torque "
          "rate omit these jumps. Use the default TOPPRA3 QuinticSpline for continuous "
          "acceleration.";
      if (std::find(m_data.warnings.begin(), m_data.warnings.end(), msg) == m_data.warnings.end()) {
        m_data.warnings.push_back(msg);
        m_messages << msg << '\n';
        VEGAM_LOG_WARN(msg);
      }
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
  for (Eigen::Index i = 1; i + 1 < x.size(); ++i)
    if (const value_type around = std::min(x[i - 1], x[i + 1]);
        around > 0 && x[i] <= threshold * around)
      dips.push_back(i);
  return dips;
}

bool detail::AlgorithmCore::slowDownAndRecord(value_type largest) {
  if (!canScaleTime()) return false;
  const value_type excess = m_data.max_limit_ratio.value_or(infty),
                   ratio = slowDownToLimits(largest);
  if (!(ratio <= 1 + m_enforcement.tolerance)) return false;
  m_data.limits_satisfied = true;
  recordLimitingSample(ratio);
  m_messages << "Limit enforcement: the output exceeded its limits by a factor " << excess
             << " after " << m_enforcementSolves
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
  if (excludesStart(rc)) {
    // The controllable set is too small at the start because the grid is too coarse after it.
    const Vector& g = m_data.gridpoints;
    for (Eigen::Index k = 0; k < m_N && g[k] < g[0] + m_settleDistance[0]; ++k) markData[k] = 1;
    return false;
  }
  if (rc == ReturnCode::ERR_FAIL_FORWARD_PASS) {
    if (m_failedStage < 0 || m_failedStage >= m_N) return true;
    for (Eigen::Index k = std::max<Eigen::Index>(0, m_failedStage - 1);
         k <= std::min<Eigen::Index>(m_N - 1, m_failedStage + 1); ++k)
      markData[k] = 1;
    return false;
  }
  if (!m_data.limits_satisfied)
    for (Eigen::Index k = 0; k < m_N && k < static_cast<Eigen::Index>(m_violatedIntervals.size());
         ++k)
      if (m_violatedIntervals[k]) markData[k] = 1;
  for (std::size_t c = 0; c < m_constraints.size(); ++c)
    for (Eigen::Index i = 0; m_hasStaticPart[c] && i <= m_N; ++i)
      if (m_limitScale[c][i] < kHeadroomRefinement) {
        if (i > 0) markData[i - 1] = 1;
        if (i < m_N) markData[i] = 1;
      }
  for (Eigen::Index i : dips) markData[i - 1] = markData[i] = 1;
  return false;
}

ReturnCode detail::AlgorithmCore::computeImpl() {
  m_enforcementSolves = 0;
  m_data.time_scaling = 1;
  checkEndStates();
  return finishComputation(enforceLimits());
}

struct detail::AlgorithmCore::CoarseSolution {
  ParameterizationData data;
  Vector adaptedGrid;
  Eigen::Index intervals;
  bool satisfied;
  value_type duration;
  std::vector<Eigen::Index> dips;
  detail::MessageLog messages;
};

bool detail::AlgorithmCore::targetMissed(value_type targetGain) const {
  if (!(m_targetDuration > 0)) return false;
  const value_type duration = currentDuration();
  return targetShorterThan(m_targetDuration, duration) &&
         duration - m_targetDuration <= std::min(kTargetRefinementGap * duration, targetGain);
}

bool detail::AlgorithmCore::canRefineGrid(ReturnCode rc) const {
  return rc == ReturnCode::OK ? limitsEnforced()
                              : (rc == ReturnCode::ERR_FAIL_CONTROLLABLE ||
                                 rc == ReturnCode::ERR_FAIL_JERK_REFINEMENT ||
                                 (rc == ReturnCode::ERR_FAIL_FORWARD_PASS &&
                                  (!m_startVelocityInfeasible || excludesStart(rc))));
}

void detail::AlgorithmCore::useAdaptedGrid(Vector grid) {
  m_adaptedGrid = std::move(grid);
  m_initialized = false;
  initialize();
}

void detail::AlgorithmCore::restoreGridSolution(ParameterizationData data, Vector grid,
                                                MessageLog messages) {
  m_messages = std::move(messages);
  useAdaptedGrid(std::move(grid));
  restoreSolution(std::move(data));
  if (usesReachability()) compileStages();
}

bool detail::AlgorithmCore::bisectMarkedIntervals(const std::vector<char>& markData,
                                                  bool globalBisect, const CoarseSolution& coarse,
                                                  Eigen::Index& bisected) {
  Vector nextGrid = adaptBaseGrid(markData, globalBisect, &bisected);
  if (bisected == 0) return false;
  ++m_gridRefinement;
  useAdaptedGrid(std::move(nextGrid));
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
    const value_type r = m_data.max_limit_ratio.value_or(infty);
    return std::isfinite(r) && r <= coarse.data.max_limit_ratio.value_or(infty);
  }
  if (!m_data.limits_satisfied) return false;
  if (refinedDuration < coarse.duration) return true;
  if (targetShorterThan(m_targetDuration, refinedDuration)) return false;
  return !coarse.dips.empty() && findVelocityDips().size() < coarse.dips.size();
}

void detail::AlgorithmCore::explainRefinement(const CoarseSolution& coarse,
                                              value_type refinedDuration, Eigen::Index bisected,
                                              bool forTarget, value_type& targetGain) {
  const Eigen::Index intervals = coarse.intervals;
  const std::size_t coarseDips = coarse.dips.size();
  if (!coarse.satisfied)
    m_messages << "Limit enforcement: the output exceeded its limits by a factor "
               << coarse.data.max_limit_ratio.value_or(infty) << " on " << intervals
               << " gridpoint intervals; " << bisected << " intervals were bisected.\n";
  else if (forTarget) {
    targetGain = coarse.duration - refinedDuration;
    m_messages << "The target duration (" << m_targetDuration
               << ") is shorter than the time-optimal duration on " << intervals
               << " gridpoint intervals (" << coarse.duration << "); they were bisected ("
               << bisected << " intervals).\n";
  } else if (coarseDips > 0)
    m_messages << "The path velocity dropped to zero at " << coarseDips << " gridpoint"
               << (coarseDips > 1 ? "s" : "") << " on " << intervals
               << " gridpoint intervals, which are too coarse for the path there; they were "
                  "bisected ("
               << bisected << " intervals).\n";
  else
    m_messages << "Limit enforcement: the headroom left by the static part of a limit was more "
                  "than halved on "
               << intervals << " gridpoint intervals; " << bisected
               << " intervals were bisected.\n";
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
  const bool resolved = satisfied && dips.empty() && !hasLostHeadroom(),
             forTarget = resolved && targetMissed(targetGain);
  if (resolved && !forTarget) return false;
  const CoarseSolution coarse{m_data,
                              m_adaptedGrid,
                              m_data.gridpoints.size() - 1,
                              satisfied,
                              satisfied ? currentDuration() : 0,
                              std::move(dips),
                              m_messages};
  std::vector<char> markData;
  const bool globalBisect = markIntervalsForRefinement(rc, coarse.dips, forTarget, markData);
  Eigen::Index bisected = 0;
  if (!bisectMarkedIntervals(markData, globalBisect, coarse, bisected)) return false;

  if (slowed) m_messages = messagesBeforeSlowdown;
  m_data.time_scaling = 1;
  const ReturnCode refined = enforceLimits();
  if (rc != ReturnCode::OK) {
    m_messages << "The computation failed on " << coarse.intervals << " gridpoint intervals; "
               << (globalBisect ? "they" : std::to_string(bisected) + " intervals")
               << " were bisected.\n";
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
  value_type targetGain = infty, lastExcess = infty;
  int futile = 0;
  const auto mayRefine = [&] {
    // A narrow passage next to a given state only opens up on a fine grid.
    const bool excluded = limitsEnforced() && (excludesStart(rc) || excludesEnd(rc));
    return m_enforcement.grid_refinements > 0 &&
           m_gridRefinement < m_enforcement.grid_refinements + (excluded ? 2 : 0);
  };
  // Without a motion between the given states, a finer grid rarely helps if it does not get closer
  // to one. If there is none, the excess hardly depends on the grid.
  const auto isFutile = [&] {
    if (rc != ReturnCode::ERR_FAIL_JERK_REFINEMENT || !hasMovingEnd()) return false;
    const value_type left = m_startExcess / lastExcess;
    const bool same = left > 0.99 && left < 1.01;
    futile = left < 0.8 ? 0 : futile + (same || m_startExcess > 1 ? 2 : 1);
    lastExcess = m_startExcess;
    return futile >= 4;
  };
  while (mayRefine() && !isFutile() && refineGridOnce(rc, targetGain)) {
  }
  if (rc != ReturnCode::OK) return m_data.status = rc;
  if (!limitsEnforced()) return m_data.status = applyTargetDuration();
  const value_type best_ratio = m_data.max_limit_ratio.value_or(0);
  if (!m_data.limits_satisfied && m_enforcement.uniform_slowdown) slowDownAndRecord(infty);
  if (!m_data.limits_satisfied) acceptMovingEndTolerance();
  if (!m_data.limits_satisfied) {
    m_messages << "Limit enforcement: the output trajectory exceeds its limits by a factor "
               << best_ratio << ".\n";
    return m_data.status = ReturnCode::ERR_LIMITS_NOT_SATISFIED;
  }
  if (const auto dips = findVelocityDips(); !dips.empty())
    m_messages << "The path velocity drops to zero at " << dips.size() << " gridpoint"
               << (dips.size() > 1 ? "s" : "")
               << " inside the path (first at s = " << m_data.gridpoints[dips.front()]
               << "): the gridpoints are too coarse for the path there.\n";
  return m_data.status = applyTargetDuration();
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
  const value_type target = requestedDuration(optimal);
  if (!(optimal > 0) || target <= optimal) return ReturnCode::OK;
  const value_type scaling = m_data.time_scaling;
  stretchTime(target / optimal);
  m_data.time_scaling = scaling;
  if (!limitsEnforced()) return ReturnCode::OK;
  const value_type ratio = checkAndTightenLimits(*sampleOutput(), false);
  if (std::isnan(ratio)) {
    m_messages << "A constraint returned a limit ratio that is not a number for the output "
                  "trajectory.\n";
    return ReturnCode::ERR_UNKNOWN;
  }
  m_data.limits_satisfied = ratio <= 1 + m_enforcement.tolerance;
  recordLimitingSample(ratio);
  if (!m_data.limits_satisfied) {
    m_messages << "Slowed down to the target duration, the trajectory exceeds its limits by a "
                  "factor "
               << ratio << ": a limit excludes rest somewhere on the path.\n";
    return ReturnCode::ERR_LIMITS_NOT_SATISFIED;
  }
  return ReturnCode::OK;
}

value_type detail::AlgorithmCore::requestedDuration(value_type optimal) const {
  if (!(m_cycleTime > 0)) return m_targetDuration;
  const value_type base = m_targetDuration > 0 ? std::max(optimal, m_targetDuration) : optimal;
  const value_type steps = base / m_cycleTime;
  if (!std::isfinite(steps))
    throw std::invalid_argument("The cycle time is too small for the trajectory duration.");
  return detail::quantizeCycleSteps(steps).steps * m_cycleTime;
}

bool detail::AlgorithmCore::pathIsStationary() const {
  const Bound I = m_path->pathInterval();
  const Vector q0 = m_path->evalSingle(I[0]);
  const value_type tol = 64 * std::numeric_limits<value_type>::epsilon() *
                         std::max<value_type>(1, q0.size() ? q0.cwiseAbs().maxCoeff() : 0);
  if (const auto* pp = dynamic_cast<const PiecewisePolyPath*>(m_path.get())) {
    const auto& breaks = pp->breakpoints();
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
    if (!p.hasLinear()) return 0;
    return p.hasStaticFc() ? staticRowRatio(p.Fc.col(i), p.G.col(i))
                           : ((p.G.col(i).array() < 0).any() ? infty : 0.0);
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
  if (usesReachability())
    m_data.controllable_sets.setZero(N1, 2);
  else
    m_data.controllable_sets.resize(0, 0);
  m_data.feasible_sets.setZero(N1, 2);
  const Vector q = m_path->evalSingle(g[0]), zero = Vector::Zero(m_path->dof());
  value_type worst = 0;
  m_worstConstraint = -1;
  for (std::size_t c = 0; c < m_constraints.size(); ++c)
    for (Eigen::Index i = 0; i < N1; ++i) {
      value_type r =
          detail::maxLimitRatioAt(*m_constraints[c], g[i], q, zero, zero, zero, m_ratioScratch);
      m_samples->checkAvailability(c, !(r < 0));
      if (r < 0) r = stationaryRowRatio(c, i);
      if (std::isnan(r)) {
        m_messages << "A constraint returned a limit ratio that is not a number at rest.\n";
        return m_data.status = ReturnCode::ERR_UNKNOWN;
      }
      if (r >= 0) noteLimitRatio(c, g[i], r, worst);
    }
  m_data.limits_satisfied = worst <= 1 + m_enforcement.tolerance;
  recordLimitingSample(worst);
  if (!m_data.limits_satisfied) {
    m_messages << "The path does not move, and rest exceeds a limit by a factor " << worst
               << " (constraint " << m_worstConstraint << ", s = " << m_worstPosition << ").\n";
    m_data.failure_position = m_worstPosition;
    return m_data.status = ReturnCode::ERR_LIMITS_NOT_SATISFIED;
  }
  m_data.minimum_duration = 0;
  m_messages << "The path does not move: the trajectory holds its start at rest for "
             << m_stationaryDuration << ".\n";
  return m_data.status = ReturnCode::OK;
}

ParameterizerPtr detail::AlgorithmCore::makeStationaryParameterizer() const {
  return std::make_shared<parameterizer::Stationary>(m_path, m_stationaryDuration);
}

void detail::AlgorithmCore::stretchTime(value_type c) {
  m_validatedTrajectory.reset();
  m_pendingStretch = 0;
  const value_type f = 1 / (c * c);
  m_data.path_velocities_squared *= f;
  m_data.path_accelerations *= f;
  m_data.time_scaling *= c;
}

}  // namespace vegam
