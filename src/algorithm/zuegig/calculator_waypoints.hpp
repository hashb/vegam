#pragma once

#include <cstddef>
#include <limits>
#include <optional>
#include <vector>

#include "profile.hpp"
#include "result.hpp"

namespace vegam::detail::zuegig {

struct WaypointsSectionLimits {
  double v_min, v_max;
  double a_min, a_max;
  double j_max;
  double p_min, p_max;
};

//! Velocity and acceleration per DoF, both empty at rest
struct WaypointsState {
  std::vector<double> v, a;

  bool operator==(const WaypointsState& other) const { return v == other.v && a == other.a; }
};

//! A state at the start or at the end may exceed a limit by this much relative to it, since states of an earlier
//! motion can lie on a limit. The limit is then extended to the state in the first or last section.
constexpr double kEndStateTolerance{1e-3};

struct EndStateViolation {
  enum class Kind {
    Velocity,
    Acceleration,
    VelocityPeak  //!< velocity at which the acceleration can be zero, given the jerk limit
  };

  bool at_end;
  size_t dof;
  Kind kind;
  double value, limit;
};

//! Motion through all waypoints. All limits have to be finite and to include zero, except for the
//! position limits, which are the same for all sections and include all waypoints.
struct WaypointsProblem {
  size_t num_dofs{0};
  std::vector<double> positions;  //!< waypoints x DoFs, including the first and last waypoint
  std::vector<WaypointsSectionLimits> limits;  //!< sections x DoFs
  WaypointsState start, end;
  bool has_pos_limits{false};
  double max_path_deviation{std::numeric_limits<double>::infinity()};
  double duplicate_tolerance{1e-8};
  size_t global_steps{96};
  size_t local_steps{16};
  size_t smoothing_steps{0};
  size_t exact_steps{30};
};

struct WaypointsSolution {
  Result status{Result::ErrorExecutionTimeCalculation};
  std::optional<EndStateViolation> violation;  //!< the reason for ErrorInvalidInput
  //! Sections with a motion. The others are between duplicate waypoints and have no duration.
  std::vector<size_t> sections;
  std::vector<Profile> profiles;         //!< moving sections x DoFs
  std::vector<double> cumulative_times;  //!< end time of each moving section
};

WaypointsSolution solve_waypoints(const WaypointsProblem& problem);

}  // namespace vegam::detail::zuegig
