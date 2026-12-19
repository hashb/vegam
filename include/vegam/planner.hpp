#ifndef VEGAM_PLANNER_HPP
#define VEGAM_PLANNER_HPP

#include <vegam/algorithm.hpp>
#include <vegam/parameterizer.hpp>

namespace vegam {

/// Result of plan(): a trajectory, and the status and diagnostics in `data`.
struct PlanResult {
  /// The trajectory: the result when ok(), and the best attempt on
  /// ERR_LIMITS_NOT_SATISFIED (which exceeds a limit) or ERR_TARGET_DURATION (which misses
  /// the target duration). Null on any other status. Check ok() before executing it.
  ParameterizerPtr trajectory;
  ParameterizationData data;  ///< Status, message and diagnostics of the solve.

  /// Outcome of the planning (data.status).
  ReturnCode status() const { return data.status; }
  /// Whether the status is ReturnCode::OK.
  bool ok() const { return data.status == ReturnCode::OK; }
};

/// Plan a rest-to-rest trajectory without throwing (invalid inputs yield
/// ERR_INVALID_INPUT; callback exceptions yield ERR_UNKNOWN). The solver is TOPPRA or
/// TOPPRA3 as options.algorithm selects. Thread-safe if caller callbacks are thread-safe.
PlanResult plan(const GeometricPathPtr& path, const LinearConstraintPtrs& constraints,
                const PlanOptions& options = PlanOptions());

}  // namespace vegam

#endif  // VEGAM_PLANNER_HPP
