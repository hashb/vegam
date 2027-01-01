#ifndef VEGAM_PLANNER_HPP
#define VEGAM_PLANNER_HPP

#include <utility>
#include <vegam/algorithm.hpp>
#include <vegam/parameterizer.hpp>

namespace vegam {

/// Result of plan() and planWaypoints(): a trajectory, and the status and diagnostics in `data`.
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

/// Options for planWaypoints() (backed by zuegig).
struct ZuegigOptions {
  /// Maximum Euclidean deviation from the waypoint polyline (`infty` = unconstrained, >= 0).
  value_type max_path_deviation = infty;
  /// L-infinity threshold for collapsing consecutive near-duplicate waypoints (0 = exact only).
  value_type duplicate_tolerance = 0;
  Vector lower_bound{};       ///< Optional per-joint lower position bounds (empty or size dof).
  Vector upper_bound{};       ///< Optional per-joint upper position bounds (empty or size dof).
  value_type duration = 0;    ///< Target duration [s] (0 = minimum time).
  value_type cycle_time = 0;  ///< Controller period [s] to quantize duration up to (0 = none).
  int global_steps = 96;      ///< Global per-joint DP budget of the fallback search (>= 0).
  int local_steps = 16;       ///< Coupled local DP budget of the fallback search (>= 0).
  int smoothing_steps = 0;    ///< Zero-duration-cost slack-axis smoothing passes (>= 0).

  [[nodiscard]] ZuegigOptions withMaxPathDeviation(value_type value) const& {
    ZuegigOptions copy(*this);
    copy.max_path_deviation = value;
    return copy;
  }
  [[nodiscard]] ZuegigOptions withMaxPathDeviation(value_type value) && {
    max_path_deviation = value;
    return std::move(*this);
  }
  [[nodiscard]] ZuegigOptions withDuplicateTolerance(value_type value) const& {
    ZuegigOptions copy(*this);
    copy.duplicate_tolerance = value;
    return copy;
  }
  [[nodiscard]] ZuegigOptions withDuplicateTolerance(value_type value) && {
    duplicate_tolerance = value;
    return std::move(*this);
  }
  [[nodiscard]] ZuegigOptions withLowerBound(Vector value) const& {
    ZuegigOptions copy(*this);
    copy.lower_bound = std::move(value);
    return copy;
  }
  [[nodiscard]] ZuegigOptions withLowerBound(Vector value) && {
    lower_bound = std::move(value);
    return std::move(*this);
  }
  [[nodiscard]] ZuegigOptions withUpperBound(Vector value) const& {
    ZuegigOptions copy(*this);
    copy.upper_bound = std::move(value);
    return copy;
  }
  [[nodiscard]] ZuegigOptions withUpperBound(Vector value) && {
    upper_bound = std::move(value);
    return std::move(*this);
  }
  [[nodiscard]] ZuegigOptions withDuration(value_type value) const& {
    ZuegigOptions copy(*this);
    copy.duration = value;
    return copy;
  }
  [[nodiscard]] ZuegigOptions withDuration(value_type value) && {
    duration = value;
    return std::move(*this);
  }
  [[nodiscard]] ZuegigOptions withCycleTime(value_type value) const& {
    ZuegigOptions copy(*this);
    copy.cycle_time = value;
    return copy;
  }
  [[nodiscard]] ZuegigOptions withCycleTime(value_type value) && {
    cycle_time = value;
    return std::move(*this);
  }
  [[nodiscard]] ZuegigOptions withGlobalSteps(int value) const& {
    ZuegigOptions copy(*this);
    copy.global_steps = value;
    return copy;
  }
  [[nodiscard]] ZuegigOptions withGlobalSteps(int value) && {
    global_steps = value;
    return std::move(*this);
  }
  [[nodiscard]] ZuegigOptions withLocalSteps(int value) const& {
    ZuegigOptions copy(*this);
    copy.local_steps = value;
    return copy;
  }
  [[nodiscard]] ZuegigOptions withLocalSteps(int value) && {
    local_steps = value;
    return std::move(*this);
  }
  [[nodiscard]] ZuegigOptions withSmoothingSteps(int value) const& {
    ZuegigOptions copy(*this);
    copy.smoothing_steps = value;
    return copy;
  }
  [[nodiscard]] ZuegigOptions withSmoothingSteps(int value) && {
    smoothing_steps = value;
    return std::move(*this);
  }

  bool operator==(const ZuegigOptions& other) const {
    return max_path_deviation == other.max_path_deviation &&
           duplicate_tolerance == other.duplicate_tolerance &&
           lower_bound.size() == other.lower_bound.size() &&
           (lower_bound.size() == 0 || lower_bound == other.lower_bound) &&
           upper_bound.size() == other.upper_bound.size() &&
           (upper_bound.size() == 0 || upper_bound == other.upper_bound) &&
           duration == other.duration && cycle_time == other.cycle_time &&
           global_steps == other.global_steps && local_steps == other.local_steps &&
           smoothing_steps == other.smoothing_steps;
  }
  bool operator!=(const ZuegigOptions& other) const { return !(*this == other); }
};

/// Return the plan()-specific fast options (balanced leaning toward performance).
/// Struct defaults in PlanOptions, LimitEnforcementOptions, and algorithm::TOPPRA3Options
/// remain unchanged for direct TOPPRA and TOPPRA3 construction.
[[nodiscard]] PlanOptions fastPlanOptions();

/// Return strict planning options prioritizing tightest continuous-output limit
/// adherence and solver convergence over solve speed.
[[nodiscard]] PlanOptions strictPlanOptions();

/// Plan a rest-to-rest trajectory without throwing (invalid inputs yield
/// ERR_INVALID_INPUT; callback exceptions yield ERR_UNKNOWN). The solver is TOPPRA or
/// TOPPRA3 as options.algorithm selects. When both options.gridpoints and options.intervals
/// are unset, the automatic grid has a gridpoint at each path position where limits step, and at
/// least 100 intervals if limits change continuously along the path. Thread-safe if caller
/// callbacks are thread-safe.
PlanResult plan(const GeometricPathPtr& path, const LinearConstraintPtrs& constraints,
                const PlanOptions& options = fastPlanOptions());

/// Plan a rest-to-rest trajectory interpolating `waypoints` without throwing (backed by
/// zuegig's interior-point solver, with a Bellman search as a fallback). Unlike plan(),
/// which parameterizes a fixed geometric path, planWaypoints() jointly optimizes the
/// inter-waypoint motion and arrival times.
///
/// Accepts constant or position-dependent (stepped, scaled, or varying) JointVelocity and
/// JointAcceleration constraints (symmetric or asymmetric with `lower < 0 < upper`) and symmetric
/// JointJerk constraints (`lower == -upper`). Multiple constraints of the same type are
/// intersected.
///
/// Position-dependent limits are best effort. Segment `k = 0 .. S - 1` between two of the `S + 1`
/// waypoints covers the positions `[k / S, (k + 1) / S]` and gets the tightest limit found inside.
/// Limits with scale points are exact. Limit functions are read at 9 points per segment, so a slow
/// zone narrower than an eighth of a segment can be missed and its limit exceeded. The trajectory
/// is not checked afterwards: `data.limits_satisfied` is true for every trajectory returned, and
/// `data.max_limit_ratio` is unset.
///
/// Supports `duration` and `cycle_time` (exact uniform time-scaling; a `duration` shorter than
/// `minimum_duration` returns ReturnCode::ERR_TARGET_DURATION with the unscaled trajectory as the
/// best attempt). Per-waypoint arrival times are available via
/// `result.trajectory->waypointTimes()`. Unsupported, missing, null, or invalid constraints yield
/// ReturnCode::ERR_INVALID_INPUT; solver failures yield ReturnCode::ERR_FAIL_FEASIBLE.
PlanResult planWaypoints(const Vectors& waypoints, const LinearConstraintPtrs& constraints,
                         const ZuegigOptions& options = {});

}  // namespace vegam

#endif  // VEGAM_PLANNER_HPP
