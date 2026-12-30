#include <vegam/planner.hpp>

#include "algorithm/zuegig_internal.hpp"
#include "log_internal.hpp"
#include "planner_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vegam/algorithm/toppra.hpp>
#include <vegam/algorithm/toppra3.hpp>
#include <vegam/constraint/joint_acceleration.hpp>
#include <vegam/constraint/joint_jerk.hpp>
#include <vegam/constraint/joint_velocity.hpp>

namespace vegam {

namespace {

std::unique_ptr<PathParameterizationAlgorithm> makeSolver(const GeometricPathPtr& path,
                                                          const LinearConstraintPtrs& constraints,
                                                          const PlanOptions& options,
                                                          bool useThirdOrder) {
  switch (options.algorithm) {
    case PlanOptions::Algorithm::Auto:
      if (useThirdOrder) return std::make_unique<algorithm::TOPPRA3>(path, constraints, options);
      return std::make_unique<algorithm::TOPPRA>(path, constraints, options);
    case PlanOptions::Algorithm::TOPPRA:
      return std::make_unique<algorithm::TOPPRA>(path, constraints, options);
    case PlanOptions::Algorithm::TOPPRA3:
      return std::make_unique<algorithm::TOPPRA3>(path, constraints, options);
  }
  return nullptr;
}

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
  std::exception_ptr cause;
  return detail::planWithCause(path, constraints, options, cause);
}

PlanResult detail::planWithCause(const GeometricPathPtr& path,
                                 const LinearConstraintPtrs& constraints,
                                 const PlanOptions& options, std::exception_ptr& cause) {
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
      thirdOrder = thirdOrder || (c->order() == 3);
    }

    std::unique_ptr<PathParameterizationAlgorithm> algo =
        makeSolver(path, constraints, options, thirdOrder);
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
  const auto start = std::chrono::steady_clock::now();
  auto elapsed = [&]() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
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
  const Eigen::Index dof = waypoints.front().size();

  bool has_v = false, has_a = false, has_j = false;
  Vector v_min, v_max, a_min, a_max, j_lo, j_hi;

  auto intersect = [&](const constraint::ComponentwiseConstraint& cc, const char* name, bool& seen,
                       Vector& lo, Vector& hi) -> bool {
    if (cc.isPositionDependent()) {
      fail(ReturnCode::ERR_INVALID_INPUT,
           std::string("planWaypoints does not support position-dependent ") + name +
               " constraints.");
      return false;
    }
    const auto c_lo = cc.lowerLimit();
    const auto c_hi = cc.upperLimit();
    if (!c_lo || !c_hi) {
      fail(ReturnCode::ERR_INVALID_INPUT,
           std::string("planWaypoints requires constant ") + name + " bounds.");
      return false;
    }
    if (cc.count() != dof) {
      fail(ReturnCode::ERR_INVALID_INPUT, std::string(name) +
                                              " constraint size does not match waypoint dof (" +
                                              std::to_string(dof) + ").");
      return false;
    }
    if (!seen) {
      lo = *c_lo;
      hi = *c_hi;
      seen = true;
    } else {
      lo = lo.cwiseMax(*c_lo);
      hi = hi.cwiseMin(*c_hi);
    }
    return true;
  };

  for (const LinearConstraintPtr& c : constraints) {
    if (!c) {
      fail(ReturnCode::ERR_INVALID_INPUT, "planWaypoints received a null constraint.");
      return result;
    }
    if (const auto* vel = dynamic_cast<const constraint::JointVelocity*>(c.get())) {
      if (!intersect(*vel, "JointVelocity", has_v, v_min, v_max)) return result;
    } else if (const auto* acc = dynamic_cast<const constraint::JointAcceleration*>(c.get())) {
      if (!intersect(*acc, "JointAcceleration", has_a, a_min, a_max)) return result;
    } else if (const auto* jrk = dynamic_cast<const constraint::JointJerk*>(c.get())) {
      if (!intersect(*jrk, "JointJerk", has_j, j_lo, j_hi)) return result;
    } else {
      fail(ReturnCode::ERR_INVALID_INPUT,
           "planWaypoints only supports constant JointVelocity, JointAcceleration, and JointJerk "
           "constraints.");
      return result;
    }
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

  if (!v_min.allFinite() || !v_max.allFinite() || v_min.maxCoeff() >= 0 || v_max.minCoeff() <= 0) {
    fail(ReturnCode::ERR_INVALID_INPUT,
         "planWaypoints requires finite JointVelocity bounds with lower < 0 < upper.");
    return result;
  }
  if (!a_min.allFinite() || !a_max.allFinite() || a_min.maxCoeff() >= 0 || a_max.minCoeff() <= 0) {
    fail(ReturnCode::ERR_INVALID_INPUT,
         "planWaypoints requires finite JointAcceleration bounds with lower < 0 < upper.");
    return result;
  }
  if (!j_lo.allFinite() || !j_hi.allFinite() || j_lo.maxCoeff() >= 0 || j_hi.minCoeff() <= 0) {
    fail(ReturnCode::ERR_INVALID_INPUT,
         "planWaypoints requires finite JointJerk bounds with lower < 0 < upper.");
    return result;
  }
  for (Eigen::Index d = 0; d < dof; ++d) {
    if (std::abs(j_lo[d] + j_hi[d]) > 1e-12 * std::max(1.0, j_hi[d])) {
      fail(ReturnCode::ERR_INVALID_INPUT,
           "planWaypoints requires symmetric JointJerk bounds (lower == -upper).");
      return result;
    }
  }

  try {
    result = detail::solveZuegig(waypoints, v_min, v_max, a_min, a_max, j_hi, options);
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

}  // namespace vegam
