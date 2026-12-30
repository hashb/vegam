#ifndef VEGAM_SRC_ALGORITHM_ZUEGIG_INTERNAL_HPP
#define VEGAM_SRC_ALGORITHM_ZUEGIG_INTERNAL_HPP

#include <vegam/planner.hpp>

namespace vegam {
namespace detail {

/// Solve waypoints using zuegig with per-joint asymmetric velocity/acceleration bounds
/// (`v_min < 0 < v_max`, `a_min < 0 < a_max`) and symmetric positive jerk bounds.
/// Handles `options.duration` and `options.cycle_time` by exact uniform time-scaling.
PlanResult solveZuegig(const Vectors& waypoints, const Vector& v_min, const Vector& v_max,
                       const Vector& a_min, const Vector& a_max, const Vector& jerk,
                       const ZuegigOptions& options);

}  // namespace detail
}  // namespace vegam

#endif  // VEGAM_SRC_ALGORITHM_ZUEGIG_INTERNAL_HPP
