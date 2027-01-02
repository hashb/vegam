// Portions of this file (the PathParameterizationAlgorithm interface,
// ReturnCode and ParameterizationData) are derived from toppra
// (https://github.com/hungpham2511/toppra).
// Copyright (c) 2017 Hung Pham, MIT License; the license text is in the NOTICE
// file at the root of this repository.
// Modified for vegam.
//
// Ideas from intrinsic-core (https://github.com/intrinsic-ai/intrinsic-core):
// per-stage constraint rows in pre-allocated buffers and the iterative limit
// enforcement.
// No code from intrinsic-core is included.

#ifndef VEGAM_ALGORITHM_HPP
#define VEGAM_ALGORITHM_HPP

#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include <vegam/constraint.hpp>
#include <vegam/geometric_path.hpp>
#include <vegam/state.hpp>
#include <vegam/vegam.hpp>

namespace vegam {

class PathParameterizationAlgorithm;

namespace detail {
class AlgorithmCore;
/// The exception behind the last ERR_INVALID_INPUT or ERR_UNKNOWN of `algorithm`, if any
/// (for language bindings that re-raise their own exceptions; internal).
std::exception_ptr lastException(const PathParameterizationAlgorithm& algorithm);
}  // namespace detail

/// Outcome of a computation.
enum class ReturnCode {
  OK = 0,                     ///< Success.
  ERR_UNKNOWN = 1,            ///< Unexpected failure (for example an exception in a callback).
  ERR_FAIL_CONTROLLABLE = 2,  ///< The constraints are infeasible along the path (backward pass).
  ERR_FAIL_FORWARD_PASS = 3,  ///< The forward pass failed.
  ERR_UNINITIALIZED = 4,      ///< Nothing computed yet.
  ERR_FAIL_FEASIBLE = 5,      ///< No feasible sets, or planWaypoints() found no motion.
  /// The jerk refinement found no profile within the third-order limits.
  ERR_FAIL_JERK_REFINEMENT = 6,
  /// Output still exceeds limits after enforcement; best attempt is in best_attempt /
  /// makeBestAttempt().
  ERR_LIMITS_NOT_SATISFIED = 7,
  /// Requested duration is shorter than minimum_duration on the gridpoints used; best attempt is
  /// in best_attempt / makeBestAttempt().
  ERR_TARGET_DURATION = 8,
  /// Invalid input: a null or mismatched path or constraint, or invalid options.
  ERR_INVALID_INPUT = 9,
};

/// Name of a return code ("OK", "ERR_UNKNOWN", ...).
VEGAM_EXPORT const char* toString(ReturnCode code);

/// Results and diagnostics of the last computation of an algorithm, and of plan().
struct ParameterizationData {
  Vector gridpoints;               ///< Discretization gridpoints used (size N + 1).
  Vector path_velocities_squared;  ///< Squared path velocities x_k = sd_k^2 at each gridpoint.
  Vector path_accelerations;  ///< Gridpoint path accelerations sdd_k (when QuinticSpline is used).
  Matrix controllable_sets;   ///< (N + 1, 2): [lower, upper] controllable squared path velocities
                              ///< (TOPPRA and second-order TOPPRA3; empty for third-order TOPPRA3).
  Matrix feasible_sets;  ///< (N + 1, 2): feasible squared path velocities (computeFeasibleSets).
  ReturnCode status = ReturnCode::ERR_UNINITIALIZED;  ///< Outcome of the computation.
  std::optional<value_type>
      max_limit_ratio;            ///< Peak limit ratio; unset if unchecked or no checkable limits.
  bool limits_satisfied = false;  ///< True when verification ran and all checked limits held.
  value_type time_scaling = 1;    ///< Uniform slowdown factor applied by enforcement (>= 1).
  /// Minimum duration [s] on the active grid, before applying target duration or cycle quantization.
  std::optional<value_type> minimum_duration;
  bool stationary = false;                 ///< True when the path is stationary.
  std::optional<int> limiting_constraint;  ///< Index of the constraint attaining max_limit_ratio.
  /// Path position s where max_limit_ratio occurred (unset if none).
  std::optional<value_type> limiting_position;
  /// Path position s where infeasibility was detected (unset if not localized).
  std::optional<value_type> failure_position;
  double compute_time = 0;            ///< Wall-clock duration of computePathParameterization [s].
  std::vector<std::string> warnings;  ///< Warnings emitted during the computation.
  /// Error and diagnostic messages, including the remedies applied by limit enforcement.
  /// Set to the name of the status when a failure has no other message.
  std::string message;

  /// Path velocities sd_k = sqrt(max(x_k, 0)) at each gridpoint.
  Vector pathVelocities() const { return path_velocities_squared.cwiseMax(0).cwiseSqrt(); }
};

/// Output trajectory parameterization type.
enum class OutputType {
  Default,        ///< ConstAccel for TOPPRA, QuinticSpline for TOPPRA3.
  ConstAccel,     ///< Constant path acceleration per grid interval (may jump at gridpoints).
  QuinticSpline,  ///< C2 quintic time parameterization with continuous joint accelerations.
};

/// Options for sampled limit verification and iterative tightening on the output trajectory.
/// For path-varying limits, verification guarantees a path-position resolution of delta = 0.25%
/// of the path interval: any zone wider than 2*delta (0.5%) is always enforced, and step edges
/// may use the looser limit for up to delta inside the edge.
struct LimitEnforcementOptions {
  bool enabled = true;  ///< False disables output checking and enforcement.
  /// Maximum solves per grid: 0 disables checks; 1 checks each grid once without tightening retries
  /// (grid_refinements and uniform_slowdown still apply).
  int max_iterations = 5;
  value_type tolerance = 5e-4;   ///< Ratios <= 1 + tolerance are accepted.
  int grid_refinements = 2;      ///< Maximum adaptive local bisection passes on coarse grids.
  bool uniform_slowdown = true;  ///< Allow uniform time scaling as a fallback.
  /// Base verification samples per grid interval (>= 1). QuinticSpline output uses >= 10 for
  /// limits that are constant within grid intervals on cubic paths, and >= 16 for other limits,
  /// degree >= 4 or custom paths, and tolerances < 5e-4. Position-dependent limits subdivide to
  /// <= 2*delta.
  int samples_per_segment = 4;

  [[nodiscard]] LimitEnforcementOptions withEnabled(bool value) const& {
    LimitEnforcementOptions copy(*this);
    copy.enabled = value;
    return copy;
  }
  [[nodiscard]] LimitEnforcementOptions withEnabled(bool value) && {
    enabled = value;
    return std::move(*this);
  }
  [[nodiscard]] LimitEnforcementOptions withMaxIterations(int value) const& {
    LimitEnforcementOptions copy(*this);
    copy.max_iterations = value;
    return copy;
  }
  [[nodiscard]] LimitEnforcementOptions withMaxIterations(int value) && {
    max_iterations = value;
    return std::move(*this);
  }
  [[nodiscard]] LimitEnforcementOptions withTolerance(value_type value) const& {
    LimitEnforcementOptions copy(*this);
    copy.tolerance = value;
    return copy;
  }
  [[nodiscard]] LimitEnforcementOptions withTolerance(value_type value) && {
    tolerance = value;
    return std::move(*this);
  }
  [[nodiscard]] LimitEnforcementOptions withGridRefinements(int value) const& {
    LimitEnforcementOptions copy(*this);
    copy.grid_refinements = value;
    return copy;
  }
  [[nodiscard]] LimitEnforcementOptions withGridRefinements(int value) && {
    grid_refinements = value;
    return std::move(*this);
  }
  [[nodiscard]] LimitEnforcementOptions withUniformSlowdown(bool value) const& {
    LimitEnforcementOptions copy(*this);
    copy.uniform_slowdown = value;
    return copy;
  }
  [[nodiscard]] LimitEnforcementOptions withUniformSlowdown(bool value) && {
    uniform_slowdown = value;
    return std::move(*this);
  }
  [[nodiscard]] LimitEnforcementOptions withSamplesPerSegment(int value) const& {
    LimitEnforcementOptions copy(*this);
    copy.samples_per_segment = value;
    return copy;
  }
  [[nodiscard]] LimitEnforcementOptions withSamplesPerSegment(int value) && {
    samples_per_segment = value;
    return std::move(*this);
  }

  bool operator==(const LimitEnforcementOptions& other) const {
    return enabled == other.enabled && max_iterations == other.max_iterations &&
           tolerance == other.tolerance && grid_refinements == other.grid_refinements &&
           uniform_slowdown == other.uniform_slowdown &&
           samples_per_segment == other.samples_per_segment;
  }
  bool operator!=(const LimitEnforcementOptions& other) const { return !(*this == other); }
};

namespace algorithm {

/// Options for third-order direct QuinticSpline IPM optimization in TOPPRA3 (see docs/design.md).
struct TOPPRA3Options {
  /// Maximum number of interior-point iterations (passed verbatim to the solver). 0 skips the
  /// jerk refinement: the limit enforcement then slows the motion down, and without it the solve
  /// fails.
  int max_iterations = 50;
  value_type tolerance = 1e-3;  ///< Relative complementarity / objective convergence tolerance.
  /// Fix path acceleration a = 0 at rest endpoints (left free where ||q'|| ~ 0,
  /// since joint acceleration q' a + q'' x vanishes at rest regardless).
  bool zero_end_acceleration = true;
  /// Stop at a relative gap of 3e-2 instead of `tolerance`. Faster to compute, but the motion can
  /// take a few percent longer.
  bool stop_at_first_valid = false;

  [[nodiscard]] TOPPRA3Options withMaxIterations(int value) const& {
    TOPPRA3Options copy(*this);
    copy.max_iterations = value;
    return copy;
  }
  [[nodiscard]] TOPPRA3Options withMaxIterations(int value) && {
    max_iterations = value;
    return std::move(*this);
  }
  [[nodiscard]] TOPPRA3Options withTolerance(value_type value) const& {
    TOPPRA3Options copy(*this);
    copy.tolerance = value;
    return copy;
  }
  [[nodiscard]] TOPPRA3Options withTolerance(value_type value) && {
    tolerance = value;
    return std::move(*this);
  }
  [[nodiscard]] TOPPRA3Options withZeroEndAcceleration(bool value) const& {
    TOPPRA3Options copy(*this);
    copy.zero_end_acceleration = value;
    return copy;
  }
  [[nodiscard]] TOPPRA3Options withZeroEndAcceleration(bool value) && {
    zero_end_acceleration = value;
    return std::move(*this);
  }
  [[nodiscard]] TOPPRA3Options withStopAtFirstValid(bool value) const& {
    TOPPRA3Options copy(*this);
    copy.stop_at_first_valid = value;
    return copy;
  }
  [[nodiscard]] TOPPRA3Options withStopAtFirstValid(bool value) && {
    stop_at_first_valid = value;
    return std::move(*this);
  }

  bool operator==(const TOPPRA3Options& other) const {
    return max_iterations == other.max_iterations && tolerance == other.tolerance &&
           zero_end_acceleration == other.zero_end_acceleration &&
           stop_at_first_valid == other.stop_at_first_valid;
  }
  bool operator!=(const TOPPRA3Options& other) const { return !(*this == other); }
};

}  // namespace algorithm

/// Configuration of a solve: the options of plan() and of the TOPPRA and TOPPRA3
/// constructors. A solver keeps the options it was constructed with; construct a new solver to
/// change them.
struct PlanOptions {
  /// Solver selection by plan(). The TOPPRA and TOPPRA3 classes ignore it.
  enum class Algorithm {
    Auto,     ///< TOPPRA3 if any third-order constraint is present, TOPPRA otherwise.
    TOPPRA,   ///< algorithm::TOPPRA (second-order constraints only).
    TOPPRA3,  ///< algorithm::TOPPRA3 (second- and third-order constraints).
  };
  Algorithm algorithm = Algorithm::Auto;  ///< Solver selection policy of plan().
  Vector gridpoints{};  ///< Explicit gridpoints; empty uses `intervals` or auto-proposed grid.
  int intervals = 0;    ///< Uniform intervals when `gridpoints` is empty (0 = auto-proposed).
  LimitEnforcementOptions enforcement{};  ///< Limit enforcement on the continuous output.
  /// Third-order solver options (TOPPRA3; ignored by TOPPRA).
  algorithm::TOPPRA3Options toppra3{};
  value_type duration = 0;    ///< Target duration [s] (0 = minimum time).
  value_type cycle_time = 0;  ///< Controller period [s] to quantize duration up to (0 = none).
  OutputType output = OutputType::Default;  ///< Output parameterizer type.
  /// Enable fast-mode solver heuristics and torque/tool curve interpolation
  /// (true by default and in fastPlanOptions(), false in strictPlanOptions()).
  bool fast_mode = true;

  [[nodiscard]] PlanOptions withAlgorithm(Algorithm value) const& {
    PlanOptions copy(*this);
    copy.algorithm = value;
    return copy;
  }
  [[nodiscard]] PlanOptions withAlgorithm(Algorithm value) && {
    algorithm = value;
    return std::move(*this);
  }
  [[nodiscard]] PlanOptions withGridpoints(Vector value) const& {
    PlanOptions copy(*this);
    copy.gridpoints = std::move(value);
    return copy;
  }
  [[nodiscard]] PlanOptions withGridpoints(Vector value) && {
    gridpoints = std::move(value);
    return std::move(*this);
  }
  [[nodiscard]] PlanOptions withIntervals(int value) const& {
    PlanOptions copy(*this);
    copy.intervals = value;
    return copy;
  }
  [[nodiscard]] PlanOptions withIntervals(int value) && {
    intervals = value;
    return std::move(*this);
  }
  [[nodiscard]] PlanOptions withEnforcement(LimitEnforcementOptions value) const& {
    PlanOptions copy(*this);
    copy.enforcement = value;
    return copy;
  }
  [[nodiscard]] PlanOptions withEnforcement(LimitEnforcementOptions value) && {
    enforcement = value;
    return std::move(*this);
  }
  [[nodiscard]] PlanOptions withToppra3(algorithm::TOPPRA3Options value) const& {
    PlanOptions copy(*this);
    copy.toppra3 = value;
    return copy;
  }
  [[nodiscard]] PlanOptions withToppra3(algorithm::TOPPRA3Options value) && {
    toppra3 = value;
    return std::move(*this);
  }
  [[nodiscard]] PlanOptions withDuration(value_type value) const& {
    PlanOptions copy(*this);
    copy.duration = value;
    return copy;
  }
  [[nodiscard]] PlanOptions withDuration(value_type value) && {
    duration = value;
    return std::move(*this);
  }
  [[nodiscard]] PlanOptions withCycleTime(value_type value) const& {
    PlanOptions copy(*this);
    copy.cycle_time = value;
    return copy;
  }
  [[nodiscard]] PlanOptions withCycleTime(value_type value) && {
    cycle_time = value;
    return std::move(*this);
  }
  [[nodiscard]] PlanOptions withOutput(OutputType value) const& {
    PlanOptions copy(*this);
    copy.output = value;
    return copy;
  }
  [[nodiscard]] PlanOptions withOutput(OutputType value) && {
    output = value;
    return std::move(*this);
  }
  [[nodiscard]] PlanOptions withFastMode(bool value) const& {
    PlanOptions copy(*this);
    copy.fast_mode = value;
    return copy;
  }
  [[nodiscard]] PlanOptions withFastMode(bool value) && {
    fast_mode = value;
    return std::move(*this);
  }

  bool operator==(const PlanOptions& other) const {
    return algorithm == other.algorithm && gridpoints.size() == other.gridpoints.size() &&
           (gridpoints.size() == 0 || gridpoints == other.gridpoints) &&
           intervals == other.intervals && enforcement == other.enforcement &&
           toppra3 == other.toppra3 && duration == other.duration &&
           cycle_time == other.cycle_time && output == other.output && fast_mode == other.fast_mode;
  }
  bool operator!=(const PlanOptions& other) const { return !(*this == other); }
};

/// Base class for time parameterization algorithms (algorithm::TOPPRA and algorithm::TOPPRA3).
/// Configured once at construction with PlanOptions. Reuse the solver with the same path,
/// constraints and options. Limits can vary with path position. Create a new solver if the
/// options, constraints or callback data change.
///
/// Errors are reported as status codes, never as exceptions: construction always succeeds,
/// and invalid input makes the computations return ReturnCode::ERR_INVALID_INPUT, with the
/// reason in ParameterizationData::message. An exception thrown by a constraint or path
/// callback yields ReturnCode::ERR_UNKNOWN.
/// Movable, not copyable; implementation is pimpl-hidden.
class VEGAM_EXPORT PathParameterizationAlgorithm {
 public:
  /// Options the solver was constructed with.
  const PlanOptions& options() const;
  /// Gridpoints actually used (after solving, including adaptive refinement), or configured
  /// explicit gridpoints before solving (empty before solving when generated from `intervals` or
  /// auto-proposed).
  const Vector& gridpoints() const;
  /// Results and diagnostics of the last computation.
  const ParameterizationData& parameterizationData() const;

  /// Compute the time parameterization (rest-to-rest or between the configured start and end
  /// states).
  ReturnCode computePathParameterization();
  /// Compute the feasible sets of squared path velocities (ParameterizationData::feasible_sets).
  ReturnCode computeFeasibleSets();

  /// The trajectory of the last computation when status is OK; null after any other status.
  ParameterizerPtr makeParameterizer() const;
  /// Best-attempt trajectory after ERR_LIMITS_NOT_SATISFIED or ERR_TARGET_DURATION (which can
  /// violate limits or miss the target duration); null after OK or any other status.
  ParameterizerPtr makeBestAttempt() const;

  const LinearConstraintPtrs& constraints() const;  ///< Constraints of the problem.
  const GeometricPathPtr& path() const;             ///< Path passed to the constructor.

  PathParameterizationAlgorithm(const PathParameterizationAlgorithm&) = delete;
  PathParameterizationAlgorithm& operator=(const PathParameterizationAlgorithm&) = delete;
  PathParameterizationAlgorithm(PathParameterizationAlgorithm&&) noexcept;
  PathParameterizationAlgorithm& operator=(PathParameterizationAlgorithm&&) noexcept;
  virtual ~PathParameterizationAlgorithm();

 protected:
  explicit PathParameterizationAlgorithm(std::unique_ptr<detail::AlgorithmCore> core);
  const detail::AlgorithmCore* core() const { return m_core.get(); }

 private:
  friend std::exception_ptr detail::lastException(const PathParameterizationAlgorithm&);
  std::unique_ptr<detail::AlgorithmCore> m_core;
};

}  // namespace vegam

#endif  // VEGAM_ALGORITHM_HPP
