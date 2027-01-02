// A first profile for QuinticIPM between moving ends.
#ifndef VEGAM_SOLVER_PROFILE_REPAIR_HPP
#define VEGAM_SOLVER_PROFILE_REPAIR_HPP

#include "solver/quintic_ipm.hpp"

namespace vegam {
namespace solver {

// QuinticIPM needs a start within all limits. At rest, slowing down uniformly finds one. Between
// moving ends, linear programs do: they change a profile (x_k, a_k) = (sd^2, sdd) at the knots, but
// not its fixed values, to get the smallest relative excess over the limits of `problem`, which is
// negative for a profile inside the limits. All functions return the excess of the result.

/// The excess of a given profile, as QuinticIPM has the limits. Infinity if the profile is not a
/// forward motion.
value_type profileExcess(const QuinticProblem& problem, const Vector& x, const Vector& a);

/// For a profile that can be far outside the jerk limits. x(s) is a cubic in each interval, and with
/// the velocity of the last profile in the jerk, sddd = sd x''(s) / 2, all limits are linear.
/// Well above 0 there is no profile within the limits on this grid.
value_type approximateProfile(const QuinticProblem& problem, Vector& x, Vector& a);

/// For a profile that is almost inside the limits, with the limits as QuinticIPM has them. Stops at
/// the given room to the limits. Infinity if the given profile is not a forward motion.
value_type repairProfile(const QuinticProblem& problem, Vector& x, Vector& a, value_type room);

}  // namespace solver
}  // namespace vegam

#endif  // VEGAM_SOLVER_PROFILE_REPAIR_HPP
