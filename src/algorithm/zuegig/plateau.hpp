#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

#include "calculator_waypoints.hpp"

namespace vegam::detail::zuegig {

//! Fastest change from a state (v, a) to a constant velocity
struct Ramp {
  double jerk{0.0};           // of the first phase, and the negative one of the last phase
  std::array<double, 3> t{};  // durations of the phases
  double duration{0.0}, displacement{0.0};

  Ramp() = default;
  Ramp(double v, double a, double target, double a_max, double a_min, double j_max) {
    const double side = target > v + 0.5 * a * std::abs(a) / j_max ? 1.0 : -1.0;
    const double a_lim = side > 0.0 ? a_max : -a_min;
    const double sa = side * a, dv = side * (target - v);
    double peak = std::sqrt(std::max(0.0, j_max * dv + 0.5 * sa * sa)), hold = 0.0;
    if (peak > a_lim) {
      peak = a_lim;
      hold = (dv - (2.0 * peak * peak - sa * sa) / (2.0 * j_max)) / peak;
    }
    jerk = side * j_max;
    t = {std::max(0.0, (peak - sa) / j_max), hold, peak / j_max};
    duration = t[0] + t[1] + t[2];
    const std::array<double, 3> j{jerk, 0.0, -jerk};
    for (size_t i = 0; i < 3; ++i) {
      displacement += t[i] * (v + t[i] * (0.5 * a + t[i] * j[i] / 6.0));
      v += t[i] * (a + 0.5 * t[i] * j[i]);
      a += t[i] * j[i];
    }
  }
};

//! Motion of a DoF between two states that reaches a constant velocity as fast as possible, and
//! leaves it as late as possible. A DoF with time left then follows a straight line with the others
//! as long as possible.
struct Plateau {
  double velocity{0.0};
  double cruise{0.0};  // duration at the velocity, negative if the time is too short
  Ramp start, end;     // the end is backwards in time

  Plateau() = default;
  Plateau(double h, double v0, double a0, double v1, double a1, double v,
          const WaypointsSectionLimits& l)
      : velocity(v),
        start(v0, a0, v, l.a_max, l.a_min, l.j_max),
        end(v1, -a1, v, -l.a_min, -l.a_max, l.j_max) {
    cruise = h - start.duration - end.duration;
  }

  double displacement() const { return start.displacement + cruise * velocity + end.displacement; }
};

//! Find the velocity for a displacement. Returns whether there is one within the limits.
inline bool find_plateau(double h, double v0, double a0, double v1, double a1, double dp,
                         const WaypointsSectionLimits& l, Plateau& out) {
  // The velocities at which the accelerations at the ends can be zero
  const double v_start = v0 + 0.5 * a0 * std::abs(a0) / l.j_max;
  const double v_end = v1 - 0.5 * a1 * std::abs(a1) / l.j_max;
  const double range = l.v_max - l.v_min;
  const double tolerance = 1e-13 * std::max(std::abs(dp), 1e-3 * h * range);
  double lo = l.v_min, hi = l.v_max;
  double v = std::clamp(dp / h, lo, hi), last = 0.0, last_error = 0.0;
  for (int i = 0; i < 80; ++i) {
    out = Plateau(h, v0, a0, v1, a1, v, l);
    if (out.cruise < 0.0) {
      // Too far away from both states
      if (v > std::max(v_start, v_end)) {
        hi = v;
      } else if (v < std::min(v_start, v_end)) {
        lo = v;
      } else {
        return false;
      }
      if (hi - lo <= 1e-14 * range) {
        return false;
      }
      v = 0.5 * (lo + hi);
      last_error = 0.0;
      continue;
    }
    const double error = out.displacement() - dp;
    if (std::abs(error) <= tolerance) {
      return true;
    }
    (error > 0.0 ? hi : lo) = v;
    if (hi - lo <= 1e-15 * range) {
      return std::abs(error) <= 1e3 * tolerance;
    }
    // Secant method, with bisection as a safeguard
    double next = last_error != 0.0 && error != last_error
                      ? v - error * (v - last) / (error - last_error)
                      : v - error / h;
    if (!(next > lo && next < hi) || i % 8 == 7) {
      next = 0.5 * (lo + hi);
    }
    last = v;
    last_error = error;
    v = next;
  }
  return false;
}

}  // namespace vegam::detail::zuegig
