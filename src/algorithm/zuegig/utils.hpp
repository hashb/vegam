#pragma once

#include <tuple>

namespace vegam::detail::zuegig {

//! Integrate with constant jerk for duration t. Returns new position, velocity, and acceleration.
inline std::tuple<double, double, double> integrate(double t, double p0, double v0, double a0,
                                                    double j) {
  // clang-format off
  return std::make_tuple(
      p0 + t * (v0 + t * (a0 / 2 + t * j / 6)),
      v0 + t * (a0 + t * j / 2),
      a0 + t * j);
  // clang-format on
}

}  // namespace vegam::detail::zuegig
