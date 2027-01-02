#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

// Reachable velocities and positions of a section with a given duration.
//
// The states (v0, a0) and (v1, a1) that a DoF can connect in a fixed duration t, with a
// displacement dp, form a convex set. Hence the displacements between two states fill a single
// interval, whose ends are concave and convex functions of the states. Both have a closed form. In
// contrast, the durations for a given displacement have gaps (see Block), at which the shortest
// duration jumps.
//
// The functions here give the upper ends. The lower ends follow by mirroring the DoF.

namespace vegam::detail::zuegig {

//! A quantity with its gradient by (t, v0, a0, v1, a1)
struct Reach {
  double value;
  double grad[5];
};

struct ReachLimits {
  double v_max, a_max, a_min, j_max;
};

//! Largest change of the velocity: raise the acceleration up to its limit, and lower it again.
//! Needs |a1 - a0| <= j_max * t.
inline Reach max_velocity_change(double t, double a0, double a1, const ReachLimits& l) {
  const double j = l.j_max;
  double peak = 0.5 * (j * t + a0 + a1);
  double hold = 0.0;
  if (peak > l.a_max) {
    peak = l.a_max;
    hold = t - (2.0 * l.a_max - a0 - a1) / j;
  }
  return {(2.0 * peak * peak - a0 * a0 - a1 * a1) / (2.0 * j) + peak * hold,
          {peak, 0.0, (peak - a0) / j, 0.0, (peak - a1) / j}};
}

//! Largest displacement: raise the acceleration, lower it, and raise it again, within the limits.
//! Needs that the change of the velocity is reachable.
/*!
 * If the acceleration has to be raised all the time, the gradient is not unique: the jerk could be
 * lowered at any time. It is then the gradient for the given part of the time.
 */
inline Reach max_displacement(double t, double v0, double a0, double v1, double a1,
                              const ReachLimits& l, double part = 0.5) {
  const double j = l.j_max, A = l.a_max, B = l.a_min;
  const auto positive = [](double x) { return x > 0.0 ? x : 0.0; };
  const double dv = v1 - v0;
  double p[7];  // durations with jerk +, 0, -, 0, -, 0, +
  const double down = positive(0.5 * (t - (a1 - a0) / j)), up = t - down;
  double first = part * up;
  if (down > 1e-12 * t) {
    const double low = a0 - j * down;  // without a first phase
    first = (dv - 0.5 * down * (a0 + low) - 0.5 * up * (low + a1)) / (2.0 * j * down);
    first = first < 0.0 ? 0.0 : first > up ? up : first;
  }

  // Lowest and highest acceleration, without and with the limits
  double top = a0 + j * first, bottom = top - j * down, hold_top = 0.0, hold_bottom = 0.0;

  if (top > A) {
    top = A;
    const double most =
        (2.0 * A * A - a0 * a0 + a1 * a1) / (2.0 * j) + A * (t - (2.0 * A - a0 + a1) / j);
    bottom = A - std::sqrt(positive(A * A + j * (most - dv)));
    hold_top = positive(t - (2.0 * A - a0 - 2.0 * bottom + a1) / j);
  }
  if (bottom < B) {
    bottom = B;
    const double least =
        (-a0 * a0 - 2.0 * B * B + a1 * a1) / (2.0 * j) + B * (t - (-a0 - 2.0 * B + a1) / j);
    top = B + std::sqrt(positive(B * B + j * (dv - least)));
    hold_top = 0.0;
    hold_bottom = positive(t - (2.0 * top - a0 - 2.0 * B + a1) / j);
    if (top > A) {
      top = A;
      const double rest = t - (2.0 * A - a0 - 2.0 * B + a1) / j;
      const double left = dv - (2.0 * A * A - a0 * a0 - 2.0 * B * B + a1 * a1) / (2.0 * j);
      hold_top = positive((left - B * rest) / (A - B));
      hold_bottom = positive(rest - hold_top);
    }
  }
  // Cruise at the largest velocity
  double cruise = 0.0;
  if (top > 0.0 && bottom < 0.0 &&
      (v0 + (2.0 * top * top - a0 * a0) / (2.0 * j) + top * hold_top) > l.v_max) {
    top = std::sqrt(positive(j * (l.v_max - v0) + 0.5 * a0 * a0));
    hold_top = hold_bottom = 0.0;
    if (top > A) {
      top = A;
      hold_top = (l.v_max - v0 - (2.0 * A * A - a0 * a0) / (2.0 * j)) / A;
    }
    bottom = -std::sqrt(positive(j * (l.v_max - v1) + 0.5 * a1 * a1));
    if (bottom < B) {
      bottom = B;
      hold_bottom = (l.v_max - v1 - (2.0 * B * B - a1 * a1) / (2.0 * j)) / -B;
    }
    p[2] = top / j;
    p[4] = -bottom / j;
    cruise = positive(t - (2.0 * top - a0 - 2.0 * bottom + a1) / j - hold_top - hold_bottom);
  } else {
    p[2] = 0.5 * (top - bottom) / j;
    p[4] = p[2];
  }
  p[0] = positive((top - a0) / j);
  p[1] = hold_top;
  p[3] = cruise;
  p[5] = hold_bottom;
  p[6] = positive((a1 - bottom) / j);

  // Both halves from their outer ends, with the jerk j, 0, -j. The second one runs backwards in
  // time.
  const auto half = [&](double v, double a, double ramp, double hold, double fall) {
    const double v_1 = v + ramp * (a + 0.5 * j * ramp), a_1 = a + j * ramp;
    const double v_2 = v_1 + hold * a_1;
    return ramp * (v + ramp * (0.5 * a + j / 6.0 * ramp)) + hold * (v_1 + 0.5 * hold * a_1) +
           fall * (v_2 + fall * (0.5 * a_1 - j / 6.0 * fall));
  };
  const double start = half(v0, a0, p[0], p[1], p[2]);
  const double end = half(v1, -a1, p[6], p[5], p[4]);
  const double displacement = start + cruise * l.v_max + end;

  // The gradient by the states is given by the adjoint variables at both ends, and the one by the
  // duration by the Hamiltonian at the end. For the position, the adjoint variable is 1. For the
  // velocity, it is lv = c - t. For the acceleration, la' = -lv, and la = 0 wherever the jerk
  // switches.
  const bool cruises = cruise > 0.0;
  const double lv0 = p[0] + p[1] + (cruises ? 0.5 * p[2] : 0.5 * (p[2] + p[4]));
  const double lv1 = -(p[6] + p[5] + (cruises ? 0.5 * p[4] : 0.5 * (p[2] + p[4])));
  const double la0 = p[0] * (lv0 - 0.5 * p[0]);
  const double la1 = -p[6] * (lv1 + 0.5 * p[6]);
  return {displacement, {v1 + lv1 * a1 + (p[6] > 0.0 ? j * la1 : 0.0), lv0, la0, -lv1, -la1}};
}

//! Smallest displacement before the velocity changes its sign, for a state (v, a) that moves
//! upwards, or is about to. Returns it with its gradient by (v, a), and -infinity without such a
//! motion.
inline std::array<double, 3> stopping_distance(double v, double a, double a_min, double j) {
  if (v <= 0.0 && (a <= 0.0 || v + 0.5 * a * a / j <= 0.0)) {
    return {-std::numeric_limits<double>::infinity(), 0.0, 0.0};
  }
  const double ramp = (a - a_min) / j, v_ramp = v + 0.5 * (a * a - a_min * a_min) / j;
  if (v_ramp <= 0.0 || ramp <= 0.0) {
    const double t = (a + std::sqrt(a * a + 2.0 * j * v)) / j;
    return {t * (v + t * (0.5 * a - j / 6.0 * t)), t, 0.5 * t * t};
  }
  const double hold = v_ramp / -a_min;
  return {ramp * (v + ramp * (0.5 * a - j / 6.0 * ramp)) + 0.5 * hold * v_ramp, ramp + hold,
          ramp * (0.5 * ramp + hold)};
}

//! The same if the velocity and the acceleration are brought to zero in the shortest time. This
//! needs more space than stopping_distance().
inline std::array<double, 3> resting_distance(double v, double a, double a_min, double j) {
  if (v + 0.5 * a * std::abs(a) / j <= 0.0) {
    if (v <= 0.0) {
      return {-std::numeric_limits<double>::infinity(), 0.0, 0.0};
    }
    // The velocity changes its sign although the deceleration is reduced
    const double t = 2.0 * v / (-a + std::sqrt(std::max(0.0, a * a - 2.0 * j * v)));
    return {t * (v + t * (0.5 * a + j / 6.0 * t)), t, 0.5 * t * t};
  }
  double peak = std::sqrt(j * v + 0.5 * a * a), hold = 0.0;
  if (peak > -a_min) {
    peak = -a_min;
    hold = (v - (2.0 * peak * peak - a * a) / (2.0 * j)) / peak;
  }
  const double first = (peak + a) / j, last = peak / j;
  const double v_1 = v + first * (a - 0.5 * j * first);
  const double distance = first * (v + first * (0.5 * a - j / 6.0 * first)) +
                          hold * (v_1 - 0.5 * hold * peak) + j / 6.0 * last * last * last;
  // Adjoint variables as in max_displacement(), for a free duration
  const double lv = first + hold + 0.5 * last;
  return {distance, lv, first * (lv - 0.5 * first)};
}

}  // namespace vegam::detail::zuegig
