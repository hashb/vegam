#include "waypoints_start.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>

#include "calculator_waypoints.hpp"
#include "utils.hpp"

namespace vegam::detail::zuegig {

namespace {

constexpr double kMinDuration{1e-9};

//! Motion along the path from a speed v and an acceleration a to a constant speed, which can also
//! be slower
struct SpeedRamp {
  double v, a, j;
  double t[3];
  double duration, length;

  SpeedRamp(double v0, double a0, double target, double a_max, double j_max) : v(v0) {
    a = std::max(a0, -0.9 * std::sqrt(2.0 * j_max * v0));  // does not reverse
    const double sign = (target >= v + a * std::abs(a) / (2.0 * j_max)) ? 1.0 : -1.0;
    j = sign * j_max;
    const double dv = sign * (target - v), as = sign * a;
    const double peak =
        std::min(std::max(a_max, as), std::sqrt(std::max(0.0, j_max * dv + 0.5 * as * as)));
    t[0] = std::max(0.0, (peak - as) / j_max);
    t[1] = (peak > 0.0) ? std::max(0.0, (dv - (2.0 * peak * peak - as * as) / (2.0 * j_max)) / peak)
                        : 0.0;
    t[2] = peak / j_max;
    duration = t[0] + t[1] + t[2];
    length = position(duration);
  }

  double position(double time) const {
    double pt = 0.0, vt = v, at = a;
    for (int i = 0; i < 3; ++i) {
      const double dt = std::min(time, t[i]);
      std::tie(pt, vt, at) = integrate(dt, pt, vt, at, (i == 0) ? j : (i == 1) ? 0.0 : -j);
      time -= dt;
    }
    return pt;
  }

  double time_at(double p) const {
    double lo = 0.0, hi = duration;
    for (int i = 0; i < 40; ++i) {
      const double mid = 0.5 * (lo + hi);
      (position(mid) < p ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi);
  }
};

}  // namespace

void WaypointsStart::set_problem(size_t sections, size_t dofs, const double* pos,
                                 const WaypointsSectionLimits* limits, const double* v,
                                 const double* a) {
  S = sections;
  D = dofs;
  pos_ = pos;
  limits_ = limits;
  v_ = v;
  a_ = a;
  length_.resize(S);
  slow_down_.resize(S);
  factor_.resize(3 * (S + 1));
  coupling_.resize(4 * (S + 1));

  constexpr double inf = std::numeric_limits<double>::infinity();
  total_ = 0.0;
  v_max_ = a_max_ = j_max_ = inf;
  for (size_t k = 0; k < S; ++k) {
    double slowest = 0.0, sum2 = 0.0;
    for (size_t u = k * D; u < (k + 1) * D; ++u) {
      const auto& l = limits_[u];
      const double dp = pos_[u + D] - pos_[u], t = dp >= 0.0 ? dp / l.v_max : dp / l.v_min,
                   vm = std::max(l.v_max, -l.v_min);
      slowest = std::max(slowest, t);
      sum2 += t * t;
      a_max_ = std::min(a_max_, std::min(l.a_max, -l.a_min) / vm);
      j_max_ = std::min(j_max_, l.j_max / vm);
    }
    length_[k] = std::max(std::sqrt(sum2), kMinDuration);
    total_ += length_[k];
    if (slowest > 0.0) v_max_ = std::min(v_max_, length_[k] / slowest);
  }
  if (!std::isfinite(v_max_)) v_max_ = 1.0;

  v0_ = std::max(0.0, component_along(0, v_));
  a0_ = component_along(0, a_);
  v1_ = std::max(0.0, component_along(S - 1, v_ + S * D));
  a1_ = -component_along(S - 1, a_ + S * D);
  const auto moves = [&](size_t row) {
    const auto not_zero = [](double x) { return x != 0.0; };
    return std::any_of(v_ + row, v_ + row + D, not_zero) ||
           std::any_of(a_ + row, a_ + row + D, not_zero);
  };
  start_moves_ = moves(0);
  end_moves_ = moves(S * D);
}

double WaypointsStart::component_along(size_t section, const double* x) const {
  double dot = 0.0, len2 = 0.0;
  for (size_t d = 0; d < D; ++d) {
    const double dp = pos_[(section + 1) * D + d] - pos_[section * D + d];
    dot += dp * x[d];
    len2 += dp * dp;
  }
  return (len2 > 0.0) ? dot / len2 * length_[section] : 0.0;
}

//! Durations of all sections for a common speed between the ramps at both ends
void WaypointsStart::ramp_durations(double speed, double a0, double a1, double* h) const {
  double a_max = a_max_, j_max = j_max_;
  const auto fits = [&](double x) {
    return SpeedRamp(v0_, a0, x, a_max, j_max).length +
               SpeedRamp(v1_, a1, x, a_max, j_max).length <=
           total_;
  };
  if (!fits(speed)) {
    // Use the closest speed that can be reached and left within the path, if necessary with faster
    // ramps
    double lo = std::max({v0_, v1_, 1e-3}), hi = speed;
    for (int i = 0; i < 20 && !fits(lo); ++i) {
      a_max *= 1.5;
      j_max *= 2.0;
    }
    for (int i = 0; i < 20; ++i) {
      const double mid = 0.5 * (lo + hi);
      (fits(mid) ? lo : hi) = mid;
    }
    speed = lo;
  }
  const SpeedRamp from(v0_, a0, speed, a_max, j_max), to(v1_, a1, speed, a_max, j_max);
  const double duration =
      from.duration + std::max(0.0, total_ - from.length - to.length) / speed + to.duration;
  double s = 0.0, t_last = 0.0;
  for (size_t k = 0; k < S; ++k) {
    s += length_[k];
    double t = from.duration + (s - from.length) / speed;
    if (k + 1 == S) {
      t = duration;
    } else if (s < from.length) {
      t = from.time_at(s);
    } else if (total_ - s < to.length) {
      t = duration - to.time_at(total_ - s);
    }
    h[k] = std::max(t - t_last, kMinDuration);
    t_last = t;
  }
}

//! States with the least integral of the squared jerk for the given durations (block tridiagonal
//! solve per DoF). The first and last rows of v and a are inputs.
void WaypointsStart::minimum_jerk_states(double* v, double* a, const double* h) {
  for (size_t d = 0; d < D; ++d) {
    for (size_t k = 1; k < S; ++k) {
      const size_t u = k * D + d;
      const double l = 1.0 / h[k - 1], r = 1.0 / h[k], l2 = l * l, r2 = r * r;
      const double dl = (pos_[u] - pos_[u - D]) * l, dr = (pos_[u + D] - pos_[u]) * r;
      double m00 = 192.0 * (l2 * l + r2 * r), m10 = 36.0 * (r2 - l2), m11 = 9.0 * (l + r);
      double b0 = 360.0 * (dl * l2 * l + dr * r2 * r), b1 = 60.0 * (dr * r2 - dl * l2);
      // Coupling of (v, a) at k with (v, a) at k - 1
      double c00 = 168.0 * l2 * l, c01 = 24.0 * l2, c10 = -24.0 * l2, c11 = -3.0 * l;
      if (k > 1) {
        const double* f = &factor_[3 * (k - 1)];
        c00 *= f[0];
        c01 = (c01 - c00 * f[1]) * f[2];
        c10 *= f[0];
        c11 = (c11 - c10 * f[1]) * f[2];
        m00 -= c00 * c00 + c01 * c01;
        m10 -= c10 * c00 + c11 * c01;
        m11 -= c10 * c10 + c11 * c11;
      }
      b0 -= c00 * v[u - D] + c01 * a[u - D];
      b1 -= c10 * v[u - D] + c11 * a[u - D];
      if (k + 1 == S) {
        b0 -= 168.0 * r2 * r * v[u + D] - 24.0 * r2 * a[u + D];
        b1 -= 24.0 * r2 * v[u + D] - 3.0 * r * a[u + D];
      }
      // Cholesky factor of the diagonal block, diagonal stored inverted
      double* f = &factor_[3 * k];
      f[0] = 1.0 / std::sqrt(m00);
      f[1] = m10 * f[0];
      f[2] = 1.0 / std::sqrt(std::max(m11 - f[1] * f[1], 1e-14 * m11));
      v[u] = b0 * f[0];
      a[u] = (b1 - f[1] * v[u]) * f[2];
      double* c = &coupling_[4 * k];
      c[0] = c00;
      c[1] = c01;
      c[2] = c10;
      c[3] = c11;
    }
    for (size_t k = S; k-- > 1;) {
      const size_t u = k * D + d;
      if (k + 1 < S) {
        const double* c = &coupling_[4 * (k + 1)];
        v[u] -= c[0] * v[u + D] + c[2] * a[u + D];
        a[u] -= c[1] * v[u + D] + c[3] * a[u + D];
      }
      const double* f = &factor_[3 * k];
      a[u] *= f[2];
      v[u] = (v[u] - f[1] * a[u]) * f[0];
    }
  }
}

//! Factor of the duration by which a section would fulfill its limits
double WaypointsStart::section_slow_down(size_t section, const double* v, const double* a,
                                         double h) const {
  double f = 0.0;
  for (size_t u = section * D; u < (section + 1) * D; ++u) {
    const auto& l = limits_[u];
    const double dp = pos_[u + D] - pos_[u] - h * (v[u] + 0.5 * h * a[u]);
    const double dv = h * (v[u + D] - v[u] - h * a[u]), da = h * h * (a[u + D] - a[u]);
    // Root mean square of the jerk
    const double j2 =
        720.0 * dp * (dp - dv) + 120.0 * dp * da + 192.0 * dv * dv - 72.0 * dv * da + 9.0 * da * da;
    const double jm = std::sqrt(std::max(0.0, j2)) / (h * h * h);
    const double vm = std::max(std::abs(v[u]), std::abs(v[u + D])),
                 am = std::max(std::abs(a[u]), std::abs(a[u + D]));
    f = std::max({f, vm / std::min(l.v_max, -l.v_min), std::sqrt(am / std::min(l.a_max, -l.a_min)),
                  std::cbrt(jm / l.j_max)});
  }
  return f;
}

void WaypointsStart::follow_path(double* v, double* a, double* h) {
  constexpr int kRounds{8};
  constexpr double kDamping{0.7}, kSmallViolation{1.1};
  const double change_time =
      2.0 / a_max_;  // the logarithm of the slow-down changes by at most one in this time

  std::copy_n(v_, D, v);
  std::copy_n(a_, D, a);
  std::copy_n(v_ + S * D, D, v + S * D);
  std::copy_n(a_ + S * D, D, a + S * D);
  ramp_durations(v_max_, a0_, a1_, h);
  double best = std::numeric_limits<double>::infinity();
  for (int round = 0;; ++round) {
    minimum_jerk_states(v, a, h);
    // The best start is short, but large violations are difficult for the optimizer
    double cost = 0.0, worst = 0.0;
    for (size_t k = 0; k < S; ++k) {
      const double f = section_slow_down(k, v, a, h[k]), f1 = std::max(1.0, f);
      cost += f1 * f1 * f1 * h[k];
      worst = std::max(worst, f);
      slow_down_[k] = kDamping * std::log(f1);
    }
    if (cost < best || round == 0) {
      best = cost;
      best_v_.assign(v, v + (S + 1) * D);
      best_a_.assign(a, a + (S + 1) * D);
      best_h_.assign(h, h + S);
    }
    if (round == kRounds || worst < kSmallViolation) {
      break;
    }
    // Slow down around the violations, but keep the speed at moving ends
    const auto sweep = [&](bool fixed, auto&& index) {
      double distance = 0.0;
      for (size_t i = 0; i < S; ++i) {
        const size_t k = index(i);
        const double dt = (h[k] + (i > 0 ? h[index(i - 1)] : 0.0)) / (2.0 * change_time);
        distance += dt;
        if (i > 0) slow_down_[k] = std::max(slow_down_[k], slow_down_[index(i - 1)] - dt);
        if (fixed) slow_down_[k] = std::min(slow_down_[k], distance);
      }
    };
    sweep(start_moves_, [](size_t i) { return i; });
    sweep(end_moves_, [this](size_t i) { return S - 1 - i; });
    for (size_t k = 0; k < S; ++k) {
      h[k] *= std::exp(slow_down_[k]);
    }
  }
  std::copy(best_v_.begin(), best_v_.end(), v);
  std::copy(best_a_.begin(), best_a_.end(), a);
  std::copy(best_h_.begin(), best_h_.end(), h);
}

void WaypointsStart::follow_path_at(double slow_down, double* v, double* a, double* h) {
  for (size_t d = 0; d < D; ++d) {
    const size_t u = S * D + d;
    v[d] = v0_ * (pos_[D + d] - pos_[d]) / length_[0];
    v[u] = v1_ * (pos_[u] - pos_[u - D]) / length_[S - 1];
    a[d] = a[u] = 0.0;
  }
  ramp_durations(v_max_ / slow_down, 0.0, 0.0, h);
  minimum_jerk_states(v, a, h);
}

}  // namespace vegam::detail::zuegig
