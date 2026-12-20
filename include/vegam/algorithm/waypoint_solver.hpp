#ifndef VEGAM_ALGORITHM_WAYPOINT_SOLVER_HPP
#define VEGAM_ALGORITHM_WAYPOINT_SOLVER_HPP

#include <vegam/parameterizer.hpp>

namespace vegam {
namespace algorithm {

/// Options for the experimental WaypointSolver.
struct WaypointOptions {
  int spans_per_section = 12;         ///< Cubic spans between distinct waypoints (>= 4).
  value_type time_tolerance = 0.005;  ///< Relative stopping threshold for section timing search.
  /// Extra duration fraction allocated to the final jerk-smoothing solve (0 = fastest feasible).
  value_type smoothing = 0.005;
};

/// Result of the experimental WaypointSolver.
struct WaypointResult {
  ParameterizerPtr trajectory;  ///< Rest-to-rest C2 cubic trajectory with piecewise-constant jerk.
  Vector waypoint_times;        ///< Arrival time per input waypoint (coincident for duplicates).
};

/// Joint-space trajectory and arrival-time optimizer for exact waypoint interpolation.
///
/// @warning Experimental: interface, defaults, and results may change without notice.
/// Available in C++ and WebAssembly (no Python or Rust bindings).
///
/// Unlike `plan()`, which parameterizes a fixed geometric path, this solver jointly optimizes
/// the inter-waypoint geometry and section durations. Solutions start and end at rest,
/// interpolate every waypoint exactly, and satisfy all joint velocity, acceleration, and
/// jerk limits continuously (verified per polynomial piece to relative tolerance 1e-8).
///
/// Limitations:
/// - Positive, finite, symmetric joint velocity/acceleration/jerk limits only (no custom,
///   Cartesian, or torque constraints).
/// - Intermediate joint positions, path deviation, and collisions are unconstrained.
/// - Timing search is local and does not guarantee a global minimum.
/// - Solve time grows super-linearly with waypoint count (~tens of ms for 10 waypoints,
///   several seconds for 100 waypoints).
class WaypointSolver {
 public:
  explicit WaypointSolver(WaypointOptions options = {});
  /// One limit of each order per joint. Throws std::invalid_argument for bad input
  /// or std::runtime_error if no numerically verified trajectory can be produced.
  WaypointResult solve(const Vectors& waypoints, const Vector& velocity, const Vector& acceleration,
                       const Vector& jerk) const;

 private:
  WaypointOptions m_options;
};

}  // namespace algorithm
}  // namespace vegam

#endif
