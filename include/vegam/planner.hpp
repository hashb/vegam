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
  /// Steps of the second optimizer, which shortens the motion with its exact limits (>= 0). With 0,
  /// planning takes half the time or less. Motions between states at rest are then slightly
  /// longer, and motions between moving states can be much longer.
  int exact_steps = 30;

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
  [[nodiscard]] ZuegigOptions withExactSteps(int value) const& {
    ZuegigOptions copy(*this);
    copy.exact_steps = value;
    return copy;
  }
  [[nodiscard]] ZuegigOptions withExactSteps(int value) && {
    exact_steps = value;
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
           smoothing_steps == other.smoothing_steps && exact_steps == other.exact_steps;
  }
  bool operator!=(const ZuegigOptions& other) const { return !(*this == other); }
};

/// Return the plan()-specific fast options (balanced leaning toward performance).
/// Struct defaults in PlanOptions, LimitEnforcementOptions, and algorithm::TOPPRA3Options
/// remain unchanged for direct TOPPRA and TOPPRA3 construction.
[[nodiscard]] VEGAM_EXPORT PlanOptions fastPlanOptions();

/// Return strict planning options prioritizing tightest continuous-output limit
/// adherence and solver convergence over solve speed.
[[nodiscard]] VEGAM_EXPORT PlanOptions strictPlanOptions();

/// Plan a rest-to-rest trajectory without throwing (invalid inputs yield
/// ERR_INVALID_INPUT; callback exceptions yield ERR_UNKNOWN). The solver is TOPPRA or
/// TOPPRA3 as options.algorithm selects. When both options.gridpoints and options.intervals
/// are unset, the automatic grid has a gridpoint at each path position where limits step, and at
/// least 100 intervals if limits change continuously along the path. Thread-safe if caller
/// callbacks are thread-safe.
VEGAM_EXPORT PlanResult plan(const GeometricPathPtr& path, const LinearConstraintPtrs& constraints,
                             const PlanOptions& options = fastPlanOptions());

/// Like plan(), but the trajectory starts and ends with the given states along the path. A
/// default-constructed PathState is at rest at the start or end of the path. Use
/// `trajectory->pathState(t)` to continue an earlier trajectory on the same path.
///
/// States outside the path or the limits, and negative path velocities, yield
/// ReturnCode::ERR_INVALID_INPUT. A state may exceed a limit by a relative tolerance of 2e-3, since
/// states of an earlier trajectory can lie on a limit, give or take its tolerance. Near a moving
/// end, within about twice the distance to stop, the motion can exceed the limits by 1e-3, or by as
/// much as that state. A state within the limits from which no motion stays within them yields the
/// status of the solver that fails. Options `duration` and `cycle_time` require a motion that starts
/// and ends at rest, and uniform slowdown is never applied to a moving start or end.
///
/// The second-order TOPPRA with OutputType::ConstAccel chooses the acceleration at both ends
/// itself and ignores PathState::acceleration.
VEGAM_EXPORT PlanResult plan(const GeometricPathPtr& path, const LinearConstraintPtrs& constraints,
                             const PathState& start, const PathState& end,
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
/// Position-dependent limits are best effort, see
/// https://docs.vegam.fyi/guide/zuegig.html#position-dependent-limits
///
/// Supports `duration` and `cycle_time` (exact uniform time-scaling; a `duration` shorter than
/// `minimum_duration` returns ReturnCode::ERR_TARGET_DURATION with the unscaled trajectory as the
/// best attempt). Per-waypoint arrival times are available via
/// `result.trajectory->waypointTimes()`. Unsupported, missing, null, or invalid constraints yield
/// ReturnCode::ERR_INVALID_INPUT; solver failures yield ReturnCode::ERR_FAIL_FEASIBLE.
VEGAM_EXPORT PlanResult planWaypoints(const Vectors& waypoints,
                                      const LinearConstraintPtrs& constraints,
                                      const ZuegigOptions& options = {});

/// Like planWaypoints(), but the trajectory starts and ends with the given joint states. A
/// default-constructed JointState is at rest at the first or last waypoint. Use
/// `trajectory->jointState(t)` to continue an earlier trajectory.
///
/// A state with a position is added before the first or after the last waypoint, or replaces that
/// waypoint if it is at the same position. One waypoint is then enough. Position-dependent limits
/// and waypointTimes() refer to the waypoints including added ones.
///
/// States outside the velocity or acceleration limits, or inside them with an acceleration that
/// must carry the joint past a velocity limit, yield ReturnCode::ERR_INVALID_INPUT. A state may
/// exceed a limit by a relative tolerance of 1e-3, since states of an earlier trajectory can lie
/// on a limit. That limit is then extended to the state in the first or last segment.
/// ReturnCode::ERR_FAIL_FEASIBLE means that no motion was found, for example when a joint is too
/// fast to stop before a position bound. Options `duration` and `cycle_time` require a motion that
/// starts and ends at rest.
VEGAM_EXPORT PlanResult planWaypoints(const Vectors& waypoints,
                                      const LinearConstraintPtrs& constraints,
                                      const JointState& start, const JointState& end,
                                      const ZuegigOptions& options = {});

}  // namespace vegam

#endif  // VEGAM_PLANNER_HPP
