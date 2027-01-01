#ifndef VEGAM_SRC_PLANNER_INTERNAL_HPP
#define VEGAM_SRC_PLANNER_INTERNAL_HPP

#include <exception>
#include <vegam/planner.hpp>

namespace vegam {
namespace detail {

/// plan() that also retains the exception behind an ERR_INVALID_INPUT or ERR_UNKNOWN in
/// `cause` (null if none), for language bindings that re-raise their own exceptions.
PlanResult planWithCause(const GeometricPathPtr& path, const LinearConstraintPtrs& constraints,
                         const PathState& start, const PathState& end, const PlanOptions& options,
                         std::exception_ptr& cause);

/// planWaypoints() that also retains the exception that a limit function threw in `cause`
/// (null if none), like planWithCause().
PlanResult planWaypointsWithCause(const Vectors& waypoints, const LinearConstraintPtrs& constraints,
                                  const JointState& start, const JointState& end,
                                  const ZuegigOptions& options, std::exception_ptr& cause);

}  // namespace detail
}  // namespace vegam

#endif  // VEGAM_SRC_PLANNER_INTERNAL_HPP
