#ifndef VEGAM_SRC_ALGORITHM_ZUEGIG_INTERNAL_HPP
#define VEGAM_SRC_ALGORITHM_ZUEGIG_INTERNAL_HPP

#include <vegam/planner.hpp>

namespace vegam {
namespace detail {

/// Solve waypoints using zuegig with per-segment, per-joint asymmetric velocity/acceleration
/// bounds (`v_min[k] < 0 < v_max[k]`, `a_min[k] < 0 < a_max[k]`) and symmetric positive jerk bounds
/// (`k = 0 .. waypoints.size() - 2`). `start` and `end` are the states at the first and last
/// waypoint, whose positions are not used. Handles `options.duration` and `options.cycle_time` by
/// exact uniform time-scaling.
PlanResult solveZuegig(const Vectors& waypoints, const Vectors& v_min, const Vectors& v_max,
                       const Vectors& a_min, const Vectors& a_max, const Vectors& jerk,
                       const JointState& start, const JointState& end,
                       const ZuegigOptions& options);

}  // namespace detail
}  // namespace vegam

#endif  // VEGAM_SRC_ALGORITHM_ZUEGIG_INTERNAL_HPP
