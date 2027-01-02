// Solver-internal helpers for QuinticSpline time scaling (not part of the public API).
#ifndef VEGAM_SRC_PARAMETERIZER_QUINTIC_HELPERS_HPP
#define VEGAM_SRC_PARAMETERIZER_QUINTIC_HELPERS_HPP

#include <optional>
#include <vector>
#include <vegam/vegam.hpp>

namespace vegam {
namespace detail {

/// Path accelerations estimated from the squared path velocities, with the given values at the
/// first and last gridpoint (estimated where unset).
Vector computePathAccelerations(const Vector& gridpoints, const Vector& vsquared,
                                std::optional<value_type> first, std::optional<value_type> last);
Vector computePathAccelerations(const Vector& gridpoints, const Vector& vsquared,
                                bool zeroEndAcceleration);

/// Adjust inconsistent interior gridpoint accelerations so each interval's velocity profile
/// (cubic when T solves intervalDuration, zeroing the t^5 term) stays non-negative.
void limitPathAccelerations(const Vector& gridpoints, const Vector& vsquared, Vector& a,
                            std::vector<char> limited = {});

value_type intervalDuration(value_type ds, value_type v0, value_type v1, value_type a0,
                            value_type a1);

}  // namespace detail
}  // namespace vegam

#endif  // VEGAM_SRC_PARAMETERIZER_QUINTIC_HELPERS_HPP
