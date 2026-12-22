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

/// Return the plan()-specific default options (balanced leaning toward performance).
/// Struct defaults in PlanOptions, LimitEnforcementOptions, and algorithm::TOPPRA3Options
/// remain unchanged for direct TOPPRA and TOPPRA3 construction.
[[nodiscard]] PlanOptions defaultPlanOptions();

/// Return conservative planning options prioritizing strict continuous-output limit
/// adherence and solver convergence over solve speed.
[[nodiscard]] PlanOptions conservativePlanOptions();

/// Plan a rest-to-rest trajectory without throwing (invalid inputs yield
/// ERR_INVALID_INPUT; callback exceptions yield ERR_UNKNOWN). The solver is TOPPRA or
/// TOPPRA3 as options.algorithm selects. When both options.gridpoints and options.intervals
/// are unset and any constraint is position-dependent, plan() raises the automatic grid
/// proposal floor to a minimum-interval target of 100 (even if PlanOptions() is passed
/// explicitly). Thread-safe if caller callbacks are thread-safe.
PlanResult plan(const GeometricPathPtr& path, const LinearConstraintPtrs& constraints,
                const PlanOptions& options = defaultPlanOptions());

}  // namespace vegam

#endif  // VEGAM_PLANNER_HPP
