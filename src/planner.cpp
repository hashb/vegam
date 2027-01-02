#include <vegam/planner.hpp>

#include "algorithm/zuegig_internal.hpp"
#include "exact_type.hpp"
#include "log_internal.hpp"
#include "planner_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vegam/algorithm/toppra.hpp>
#include <vegam/algorithm/toppra3.hpp>
#include <vegam/constraint/joint_acceleration.hpp>
#include <vegam/constraint/joint_jerk.hpp>
#include <vegam/constraint/joint_velocity.hpp>

namespace vegam {

namespace {

std::unique_ptr<PathParameterizationAlgorithm> makeSolver(
    const GeometricPathPtr& path, const LinearConstraintPtrs& constraints, const PathState& start,
    const PathState& end, const PlanOptions& options, bool useThirdOrder) {
  switch (options.algorithm) {
    case PlanOptions::Algorithm::Auto:
      if (useThirdOrder)
        return std::make_unique<algorithm::TOPPRA3>(path, constraints, start, end, options);
      return std::make_unique<algorithm::TOPPRA>(path, constraints, start, end, options);
    case PlanOptions::Algorithm::TOPPRA:
      return std::make_unique<algorithm::TOPPRA>(path, constraints, start, end, options);
    case PlanOptions::Algorithm::TOPPRA3:
      return std::make_unique<algorithm::TOPPRA3>(path, constraints, start, end, options);
  }
  return nullptr;
}

value_type lerpScale(value_type x, value_type s0, value_type s1, value_type v0, value_type v1) {
  if (s1 <= s0 || v0 == v1) return v1;
  const value_type ds = s1 - s0;
  const value_type w =
      std::isfinite(ds) ? (x - s0) / ds : (0.5 * x - 0.5 * s0) / (0.5 * s1 - 0.5 * s0);
  return (1 - w) * v0 + w * v1;
}

value_type piecewiseLinearRightLimit(const value_type* kp, const value_type* kv, Eigen::Index nk,
                                     value_type x, value_type tol) {
  if (x >= kp[nk - 1] - tol) return kv[nk - 1];
  const Eigen::Index hi = static_cast<Eigen::Index>(std::upper_bound(kp, kp + nk, x + tol) - kp);
  if (hi == 0) return kv[0];
  const Eigen::Index lo = hi - 1;
  if (std::abs(kp[lo] - x) <= tol) return kv[lo];
  return lerpScale(x, kp[lo], kp[hi], kv[lo], kv[hi]);
}

value_type piecewiseLinearLeftLimit(const value_type* kp, const value_type* kv, Eigen::Index nk,
                                    value_type x, value_type tol) {
  if (x <= kp[0] + tol) return kv[0];
  const Eigen::Index hi = static_cast<Eigen::Index>(std::lower_bound(kp, kp + nk, x - tol) - kp);
  if (hi == nk) return kv[nk - 1];
  if (std::abs(kp[hi] - x) <= tol) return kv[hi];
  return lerpScale(x, kp[hi - 1], kp[hi], kv[hi - 1], kv[hi]);
}

value_type minScaleOnSegment(const Vector& positions, const Vector& factors, value_type s_lo,
                             value_type s_hi) {
  const value_type* kp = positions.data();
  const value_type* kv = factors.data();
  const Eigen::Index nk = positions.size();
  const value_type tol = 1e-12 * std::max(value_type(1), s_hi - s_lo);
  value_type min_val = std::min(piecewiseLinearRightLimit(kp, kv, nk, s_lo, tol),
                                piecewiseLinearLeftLimit(kp, kv, nk, s_hi, tol));
  for (Eigen::Index i = 0; i < nk; ++i) {
    if (kp[i] > s_lo + tol && kp[i] < s_hi - tol) min_val = std::min(min_val, kv[i]);
  }
  return min_val;
}

// Rounding error between a waypoint and the position of a state that count as the same, relative to
// the position but at least to 1
constexpr value_type kSamePositionTolerance = 1e-9;

PlanResult solveWaypoints(const Vectors& waypoints, const LinearConstraintPtrs& constraints,
                          const JointState& start, const JointState& end,
                          const ZuegigOptions& options, std::exception_ptr& cause);

}  // namespace

PlanOptions fastPlanOptions() {
  PlanOptions options;
  options.fast_mode = true;
  options.enforcement.max_iterations = 5;
  options.enforcement.tolerance = 5e-4;
  options.enforcement.grid_refinements = 2;
  options.toppra3.max_iterations = 30;
  options.toppra3.tolerance = 5e-4;
  return options;
}

PlanOptions strictPlanOptions() {
  PlanOptions options;
  options.fast_mode = false;
  options.enforcement.max_iterations = 15;
  options.enforcement.tolerance = 1e-4;
  options.enforcement.grid_refinements = 5;
  options.enforcement.samples_per_segment = 32;
  options.toppra3.max_iterations = 80;
  options.toppra3.tolerance = 1e-4;
  return options;
}

PlanResult plan(const GeometricPathPtr& path, const LinearConstraintPtrs& constraints,
                const PlanOptions& options) {
  return plan(path, constraints, PathState{}, PathState{}, options);
}

PlanResult plan(const GeometricPathPtr& path, const LinearConstraintPtrs& constraints,
                const PathState& start, const PathState& end, const PlanOptions& options) {
  std::exception_ptr cause;
  return detail::planWithCause(path, constraints, start, end, options, cause);
}

PlanResult detail::planWithCause(const GeometricPathPtr& path,
                                 const LinearConstraintPtrs& constraints, const PathState& start,
                                 const PathState& end, const PlanOptions& options,
                                 std::exception_ptr& cause) {
  cause = nullptr;
  PlanResult result;
  auto fail = [&](ReturnCode status, const char* message) {
    cause = std::current_exception();
    result.trajectory = nullptr;
    result.data = ParameterizationData();
    result.data.status = status;
    result.data.message = message;
    VEGAM_LOG_WARN("plan: " << toString(status) << ": " << message);
  };
  try {
    bool thirdOrder = false;
    for (const LinearConstraintPtr& c : constraints) {
      if (!c) continue;
      thirdOrder = thirdOrder || (c->order() > 2);
    }

    std::unique_ptr<PathParameterizationAlgorithm> algo =
        makeSolver(path, constraints, start, end, options, thirdOrder);
    if (!algo) {
      fail(ReturnCode::ERR_INVALID_INPUT, "Unknown planning algorithm.");
      return result;
    }
    algo->computePathParameterization();
    cause = detail::lastException(*algo);
    result.data = algo->parameterizationData();
    result.trajectory = algo->makeParameterizer();
  } catch (const std::exception& e) {
    // Not expected: the solvers report errors as status codes.
    fail(ReturnCode::ERR_UNKNOWN, e.what());
  } catch (...) {
    fail(ReturnCode::ERR_UNKNOWN, "plan: unknown exception.");
  }
  return result;
}

PlanResult planWaypoints(const Vectors& waypoints, const LinearConstraintPtrs& constraints,
                         const ZuegigOptions& options) {
  return planWaypoints(waypoints, constraints, JointState{}, JointState{}, options);
}

PlanResult planWaypoints(const Vectors& waypoints, const LinearConstraintPtrs& constraints,
                         const JointState& start, const JointState& end,
                         const ZuegigOptions& options) {
  std::exception_ptr cause;
  return detail::planWaypointsWithCause(waypoints, constraints, start, end, options, cause);
}

PlanResult detail::planWaypointsWithCause(const Vectors& waypoints,
                                          const LinearConstraintPtrs& constraints,
                                          const JointState& start, const JointState& end,
                                          const ZuegigOptions& options, std::exception_ptr& cause) {
  if (start.position.size() == 0 && end.position.size() == 0)
    return solveWaypoints(waypoints, constraints, start, end, options, cause);
  // A waypoint at the position of a state is the same one. Rounding errors would otherwise
  // leave a very short segment, which a moving joint passes in almost no time.
  const auto same = [&](const Vector& q, const Vector& position) {
    if (q.size() != position.size()) return false;
    const value_type tol = std::min(options.duplicate_tolerance, options.max_path_deviation);
    return ((q - position).array().abs() <=
            (kSamePositionTolerance * position.array().abs().max(1)).max(tol))
        .all();
  };
  Vectors all = waypoints;
  if (start.position.size() > 0) {
    const bool replace = !all.empty() && same(all.front(), start.position);
    if (replace) all.front() = start.position;
    // Two equal positions remain two poses
    if (!replace || (all.size() == 1 && end.position.size() == 0))
      all.insert(all.begin(), start.position);
  }
  if (end.position.size() > 0) {
    const bool replace = !all.empty() && same(all.back(), end.position);
    if (replace && (all.size() > 1 || start.position.size() == 0)) all.back() = end.position;
    if (!replace || all.size() == 1) all.push_back(end.position);
  }
  return solveWaypoints(all, constraints, start, end, options, cause);
}

namespace {

PlanResult solveWaypoints(const Vectors& waypoints, const LinearConstraintPtrs& constraints,
                          const JointState& start, const JointState& end,
                          const ZuegigOptions& options, std::exception_ptr& cause) {
  cause = nullptr;
  const auto start_time = std::chrono::steady_clock::now();
  auto elapsed = [&]() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();
  };

  PlanResult result;
  auto fail = [&](ReturnCode status, const std::string& message) {
    result.trajectory = nullptr;
    result.data = ParameterizationData();
    result.data.status = status;
    result.data.message = message;
    result.data.compute_time = elapsed();
    VEGAM_LOG_WARN("planWaypoints: " << toString(status) << ": " << message);
  };

  if (waypoints.size() < 2 || waypoints.front().size() == 0) {
    fail(ReturnCode::ERR_INVALID_INPUT, "planWaypoints requires at least two nonempty poses.");
    return result;
  }
  // Before the sizes of the constraints, which would blame those
  const Vector& start_ref =
      (end.position.size() > 0 && waypoints.size() > 2) ? waypoints[1] : waypoints.back();
  const Vector& end_ref =
      (start.position.size() > 0 && waypoints.size() > 2) ? waypoints[1] : waypoints.front();
  for (const auto& [name, position, other] : {std::tuple("start", &start.position, &start_ref),
                                              std::tuple("end", &end.position, &end_ref)})
    if (position->size() > 0 && position->size() != other->size()) {
      fail(ReturnCode::ERR_INVALID_INPUT, "The position of the " + std::string(name) +
                                              " state has " + std::to_string(position->size()) +
                                              " values, but the waypoints have " +
                                              std::to_string(other->size()) + ".");
      return result;
    }
  const Eigen::Index dof = waypoints.front().size();
  const std::size_t S = waypoints.size() - 1;

  bool has_v = false, has_a = false, has_j = false;
  Vectors v_min(S), v_max(S), a_min(S), a_max(S), j_lo(S), j_hi(S);
  Vector seg_lo(dof), seg_hi(dof), tmp_lo(dof), tmp_hi(dof);
  constexpr value_type kSampleFractions[9] = {1e-9,  0.125, 0.25,  0.375,     0.5,
                                              0.625, 0.75,  0.875, 1.0 - 1e-9};

  auto merge = [&](bool seen, Vectors& lo, Vectors& hi, std::size_t k, const Vector& c_lo,
                   const Vector& c_hi) {
    if (!seen) {
      lo[k] = c_lo;
      hi[k] = c_hi;
    } else {
      lo[k] = lo[k].cwiseMax(c_lo);
      hi[k] = hi[k].cwiseMin(c_hi);
    }
  };

  auto intersect = [&](const constraint::ComponentwiseConstraint& cc, const char* name, bool& seen,
                       Vectors& lo, Vectors& hi) -> bool {
    if (cc.count() != dof) {
      fail(ReturnCode::ERR_INVALID_INPUT, std::string(name) +
                                              " constraint size does not match waypoint dof (" +
                                              std::to_string(dof) + ").");
      return false;
    }
    if (!cc.isPositionDependent()) {
      const auto c_lo = cc.lowerLimit();
      const auto c_hi = cc.upperLimit();
      if (!c_lo || !c_hi) {
        fail(ReturnCode::ERR_INVALID_INPUT,
             std::string("planWaypoints requires valid ") + name + " bounds.");
        return false;
      }
      for (std::size_t k = 0; k < S; ++k) merge(seen, lo, hi, k, *c_lo, *c_hi);
    } else if (cc.hasScalePoints()) {
      for (std::size_t k = 0; k < S; ++k) {
        const value_type s_lo = static_cast<value_type>(k) / static_cast<value_type>(S);
        const value_type s_hi = static_cast<value_type>(k + 1) / static_cast<value_type>(S);
        const value_type scale =
            minScaleOnSegment(cc.scalePositions(), cc.scaleFactors(), s_lo, s_hi);
        cc.writeScaledBounds(scale, seg_lo, seg_hi);
        merge(seen, lo, hi, k, seg_lo, seg_hi);
      }
    } else {
      for (std::size_t k = 0; k < S; ++k) {
        const value_type s_lo = static_cast<value_type>(k) / static_cast<value_type>(S);
        const value_type s_hi = static_cast<value_type>(k + 1) / static_cast<value_type>(S);
        for (int i = 0; i < 9; ++i) {
          const value_type s = s_lo + kSampleFractions[i] * (s_hi - s_lo);
          cc.limitsInto(s, tmp_lo, tmp_hi);
          if (i == 0) {
            seg_lo = tmp_lo;
            seg_hi = tmp_hi;
          } else {
            seg_lo = seg_lo.cwiseMax(tmp_lo);
            seg_hi = seg_hi.cwiseMin(tmp_hi);
          }
        }
        merge(seen, lo, hi, k, seg_lo, seg_hi);
      }
    }
    seen = true;
    return true;
  };

  try {
    for (const LinearConstraintPtr& c : constraints) {
      if (!c) {
        fail(ReturnCode::ERR_INVALID_INPUT, "planWaypoints received a null constraint.");
        return result;
      }
      // Exact types: a subclass could override its limits, which are read from the base here.
      if (const auto* vel = detail::exactCast<constraint::JointVelocity>(*c)) {
        if (!intersect(*vel, "JointVelocity", has_v, v_min, v_max)) return result;
      } else if (const auto* acc = detail::exactCast<constraint::JointAcceleration>(*c)) {
        if (!intersect(*acc, "JointAcceleration", has_a, a_min, a_max)) return result;
      } else if (const auto* jrk = detail::exactCast<constraint::JointJerk>(*c)) {
        if (!intersect(*jrk, "JointJerk", has_j, j_lo, j_hi)) return result;
      } else {
        fail(ReturnCode::ERR_INVALID_INPUT,
             "planWaypoints only supports JointVelocity, JointAcceleration, and JointJerk "
             "constraints, and no subclasses of them.");
        return result;
      }
    }
  } catch (const std::invalid_argument& e) {
    cause = std::current_exception();
    fail(ReturnCode::ERR_INVALID_INPUT, e.what());
    return result;
  } catch (const std::exception& e) {
    cause = std::current_exception();
    fail(ReturnCode::ERR_UNKNOWN, e.what());
    return result;
  } catch (...) {
    cause = std::current_exception();
    fail(ReturnCode::ERR_UNKNOWN, "planWaypoints: unknown exception.");
    return result;
  }

  if (!has_v) {
    fail(ReturnCode::ERR_INVALID_INPUT, "planWaypoints requires a JointVelocity constraint.");
    return result;
  }
  if (!has_a) {
    fail(ReturnCode::ERR_INVALID_INPUT, "planWaypoints requires a JointAcceleration constraint.");
    return result;
  }
  if (!has_j) {
    fail(ReturnCode::ERR_INVALID_INPUT, "planWaypoints requires a JointJerk constraint.");
    return result;
  }

  for (std::size_t k = 0; k < S; ++k) {
    if (!v_min[k].allFinite() || !v_max[k].allFinite() || v_min[k].maxCoeff() >= 0 ||
        v_max[k].minCoeff() <= 0) {
      fail(ReturnCode::ERR_INVALID_INPUT,
           "planWaypoints requires finite JointVelocity bounds with lower < 0 < upper.");
      return result;
    }
    if (!a_min[k].allFinite() || !a_max[k].allFinite() || a_min[k].maxCoeff() >= 0 ||
        a_max[k].minCoeff() <= 0) {
      fail(ReturnCode::ERR_INVALID_INPUT,
           "planWaypoints requires finite JointAcceleration bounds with lower < 0 < upper.");
      return result;
    }
    if (!j_lo[k].allFinite() || !j_hi[k].allFinite() || j_lo[k].maxCoeff() >= 0 ||
        j_hi[k].minCoeff() <= 0) {
      fail(ReturnCode::ERR_INVALID_INPUT,
           "planWaypoints requires finite JointJerk bounds with lower < 0 < upper.");
      return result;
    }
    for (Eigen::Index d = 0; d < dof; ++d) {
      if (std::abs(j_lo[k][d] + j_hi[k][d]) > 1e-12 * std::max(1.0, j_hi[k][d])) {
        fail(ReturnCode::ERR_INVALID_INPUT,
             "planWaypoints requires symmetric JointJerk bounds (lower == -upper).");
        return result;
      }
    }
  }

  try {
    result = detail::solveZuegig(waypoints, v_min, v_max, a_min, a_max, j_hi, start, end, options);
    result.data.compute_time = elapsed();
    if (!result.ok())
      VEGAM_LOG_WARN("planWaypoints: " << toString(result.status()) << ": " << result.data.message);
  } catch (const std::invalid_argument& e) {
    fail(ReturnCode::ERR_INVALID_INPUT, e.what());
  } catch (const std::runtime_error& e) {
    fail(ReturnCode::ERR_FAIL_FEASIBLE, e.what());
  } catch (const std::exception& e) {
    fail(ReturnCode::ERR_UNKNOWN, e.what());
  } catch (...) {
    fail(ReturnCode::ERR_UNKNOWN, "planWaypoints: unknown exception.");
  }
  return result;
}

}  // namespace

}  // namespace vegam
