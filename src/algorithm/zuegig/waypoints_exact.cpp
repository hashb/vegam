#include "waypoints_exact.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>

#include "calculator_waypoints.hpp"
#include "plateau.hpp"
#include "reach.hpp"

namespace vegam::detail::zuegig {

namespace {

constexpr double kInf{std::numeric_limits<double>::infinity()};
// The values are heuristics, which were tuned for run time on random problems.
constexpr double kPenalty{10.0};       // for the violation, per time
constexpr double kFinePenalty{300.0};  // if the start only needs small changes
constexpr double kMorePenalty{30.0};   // factor if a violation remains
constexpr int kMaxRaised{3};           // number of times that the penalty is raised
constexpr int kMaxTrials{3};           // programs per step
constexpr double kRadius{0.3};         // first trust region
constexpr double kMaxRadius{10.0};     // largest trust region
constexpr double kLastRadius{0.04};    // largest trust region for the last digits
// From the motion through a part of the waypoints, larger steps and a third program are not worth it
constexpr double kMaxRadiusNear{1.0};
constexpr int kMaxTrialsNear{2};
constexpr double kNearConstraints{
    0.3};                      // trust region with constraints, the other ones follow as tangents
constexpr double kGood{0.75};  // part of the predicted improvement that is good enough
constexpr double kTolerance{1e-3};  // least improvement of a step, relative to the duration
// The constraints are tightened by a small margin, relative to the duration of the section.
// Otherwise, the exact duration of a section could jump to the next possible one for a violation of
// 1e-10.
constexpr double kTighten{1e-9};
constexpr double kSlower{2e-4};  // part of the duration that is worth less than another step
constexpr double kViolation{
    0.5 * kTighten};  // violation that is not worth another step, relative to the duration
constexpr double kMaxViolation{1e-5};  // largest violation of a solution, relative to the duration
constexpr size_t kLastSteps{10};       // additional steps to remove a violation
constexpr double kAdd{0.1};        // part of the largest violation above which tangents are added
constexpr double kDrop{1e-3};      // multiplier below which a tangent is dropped
constexpr double kGap{0.5};        // accuracy of a program, relative to its improvement
constexpr int kMaxIterations{40};  // of a program
constexpr int kMaxRestarted{9};    // if it continues from the last solution
constexpr double kInside{0.03};    // distance of the start of a program from the limits
// A program that continues from the last solution starts with a larger violation than necessary
constexpr double kRestartViolation{4.0};  // relative to the centered one
constexpr double kRestartPart{0.1};       // relative to the violation of the new rows
constexpr double kLongest{2.0 / 3};  // largest change h of a section in a program, see take_step()
constexpr double kShortest{0.9};     // least duration, relative to the one at the largest velocity
constexpr double kTurn{3.0};         // time in which a state loses its influence, per time to turn
constexpr double kMargin{1e-13};     // relative margin between the states and their limits

//! Constraints (value <= 0) for a section of a DoF, in units of time
/*!
 * In this order: change of the acceleration, of the velocity, and displacement, each with its upper
 * and lower limit. The limits of the velocity and of the displacement only exist if the previous
 * quantities are reachable. Otherwise, they are continued by their tangent at the nearest reachable
 * value.
 */
void section_constraints(const double* x, double dp, const WaypointsSectionLimits& l, double unit_v,
                         double unit_p, Reach* out) {
  const double t = x[0], v0 = x[1], a0 = x[2], v1 = x[3], a1 = x[4];
  const double j = l.j_max;
  out[0] = {(a1 - a0) / j - t, {-1.0, 0.0, -1.0 / j, 0.0, 1.0 / j}};
  out[1] = {(a0 - a1) / j - t, {-1.0, 0.0, 1.0 / j, 0.0, -1.0 / j}};
  const double a = std::abs(a1 - a0) <= j * t ? a1 : a0 + std::copysign(j, a1 - a0) * t;
  const double da = a1 - a;
  const ReachLimits upper{l.v_max, l.a_max, l.a_min, j}, lower{-l.v_min, -l.a_min, -l.a_max, j};
  const Reach up = max_velocity_change(t, a0, a, upper),
              down = max_velocity_change(t, -a0, -a, lower);
  const double v = std::max(v0 - down.value, std::min(v1, v0 + up.value)), dv = v1 - v;
  for (int side = 0; side < 2; ++side) {
    const double s = side == 0 ? 1.0 : -1.0;
    const Reach& q = side == 0 ? up : down;
    out[2 + side] = {(s * (v1 - v0) - q.value - q.grad[4] * s * da) / unit_v,
                     {-q.grad[0] / unit_v, -s / unit_v, -s * q.grad[2] / unit_v, s / unit_v,
                      -s * q.grad[4] / unit_v}};
    // If the gradient is not unique, take the one with the lower tangent
    const double part = s * (dv - 0.5 * t * da) < 0.0 ? 0.0 : 1.0;
    const Reach p =
        max_displacement(t, s * v0, s * a0, s * v, s * a, side == 0 ? upper : lower, part);
    out[4 + side].value = (s * dp - p.value - p.grad[3] * s * dv - p.grad[4] * s * da) / unit_p;
    out[4 + side].grad[0] = -p.grad[0] / unit_p;
    for (int i = 1; i < 5; ++i) out[4 + side].grad[i] = -s * p.grad[i] / unit_p;
  }
}

//! Constraints that keep the motion next to both waypoints of a section within the position limits
template <class Distance>
void position_constraints(const double* x, double p0, double p1, const WaypointsSectionLimits& l,
                          double unit_p, const Distance& distance, Reach* out) {
  const double v0 = x[1], a0 = x[2], v1 = x[3], a1 = x[4];
  for (int side = 0; side < 2; ++side) {
    const double s = side == 0 ? 1.0 : -1.0;
    const double limit = side == 0 ? l.p_max : -l.p_min, a_min = side == 0 ? l.a_min : -l.a_max;
    const auto [d0, v_0, a_0] = distance(s * v0, s * a0, a_min, l.j_max);
    const auto [d1, v_1, a_1] = distance(-s * v1, s * a1, a_min, l.j_max);  // backwards in time
    out[side] = {(s * p0 + d0 - limit) / unit_p,
                 {0.0, s * v_0 / unit_p, s * a_0 / unit_p, 0.0, 0.0}};
    out[2 + side] = {(s * p1 + d1 - limit) / unit_p,
                     {0.0, 0.0, 0.0, -s * v_1 / unit_p, s * a_1 / unit_p}};
  }
}

double pivot(double x, double reduced) {
  return 1.0 / std::sqrt(std::max({reduced, 1e-13 * x, 1e-300}));
}

//! In-place Cholesky factorization of the lower triangle (row-major), diagonal stored inverted
template <size_t N = 0>
inline void cholesky(double* m, size_t runtime_n) {
  const size_t n = N > 0 ? N : runtime_n;
  for (size_t j = 0; j < n; ++j) {
    double* col = m + j * n;  // the upper triangle stores the columns, for contiguous loops
    const double inv = pivot(std::abs(col[j]), col[j]);
    col[j] = inv;
    for (size_t i = j + 1; i < n; ++i) col[i] = m[i * n + j] *= inv;
    for (size_t i = j + 1; i < n; ++i) {
      const double t = col[i];
      double* row = m + i * n;
      for (size_t q = j + 1; q <= i; ++q) row[q] -= t * col[q];
    }
  }
}

template <size_t N = 0>
inline void forward(const double* L, size_t runtime_n, double* x) {
  const size_t n = N > 0 ? N : runtime_n;
  for (size_t i = 0; i < n; ++i) {
    double t = x[i];
    for (size_t e = 0; e < i; ++e) t -= L[i * n + e] * x[e];
    x[i] = t * L[i * n + i];
  }
}

template <size_t N = 0>
inline void backward(const double* L, size_t runtime_n, double* x) {
  const size_t n = N > 0 ? N : runtime_n;
  for (size_t i = n; i-- > 0;) {
    const double t = x[i] * L[i * n + i];
    x[i] = t;
    for (size_t e = 0; e < i; ++e) x[e] -= L[i * n + e] * t;
  }
}

}  // namespace

void WaypointsExact::set_problem(size_t sections, size_t dofs, const double* pos,
                                 const WaypointsSectionLimits* limits,
                                 const WaypointsStateBounds* bounds) {
  S = sections;
  D = dofs;
  X = 2 * dofs;
  pos_ = pos;
  limits_ = limits;
  bounds_ = bounds;
  const bool has_pos_limits =
      std::any_of(limits, limits + S * D, [](const WaypointsSectionLimits& l) {
        return std::isfinite(l.p_min) || std::isfinite(l.p_max);
      });
  R = has_pos_limits ? 10 : 6;
}

void WaypointsExact::set_scales() {
  scale_.assign((S + 1) * X, 0.0);
  for (size_t k = 1; k < S; ++k) {
    const double dt = std::min(cur_.h[k - 1], cur_.h[k]);
    for (size_t d = 0; d < D; ++d) {
      const auto &p = limits_[(k - 1) * D + d], &n = limits_[k * D + d];
      const double vm = 0.5 * std::min(p.v_max - p.v_min, n.v_max - n.v_min);
      const double am = 0.5 * std::min(p.a_max - p.a_min, n.a_max - n.a_min);
      const double j = std::min(p.j_max, n.j_max);
      // In short sections, the states can only change together with those of the adjacent sections
      const double sa = std::max(std::min(am, j * dt), std::abs(cur_.a[k * D + d]));
      const double sv =
          std::max(std::min(vm, std::min(am, j * dt) * dt), std::abs(cur_.v[k * D + d]));
      // A velocity without a choice does not take part in the linear program
      const auto& b = bounds_[k * D + d];
      scale_[k * X + 2 * d] = b.v_min < b.v_max ? sv : 0.0;
      scale_[k * X + 2 * d + 1] = b.a_min < b.a_max ? sa : 0.0;
    }
  }
}

namespace {

//! Typical velocity and acceleration of a section, which turn the constraints into time
std::pair<double, double> section_units(const WaypointsSectionLimits& l, double t) {
  const double a = std::min(0.5 * (l.a_max - l.a_min), l.j_max * t);
  return {a, std::min(0.5 * (l.v_max - l.v_min), a * t)};
}

}  // namespace

void WaypointsExact::evaluate_section(size_t k, size_t d, const double* x, Reach* out) const {
  const size_t u = k * D + d;
  const WaypointsSectionLimits& l = limits_[u];
  const double p0 = pos_[u], p1 = pos_[u + D];
  const auto [unit_v, unit_p] = section_units(l, units_[k]);
  section_constraints(x, p1 - p0, l, unit_v, unit_p, out);
  for (size_t i = 0; i < 6; ++i) out[i].value += kTighten * units_[k];
  if (R > 6) {
    position_constraints(x, p0, p1, l, unit_p,
                         turning_ == Turning::AtRest ? resting_distance : stopping_distance,
                         out + 6);
    // The states at the ends are given, and can exceed the position limits by rounding errors
    if (k == 0) {
      out[6].value = out[7].value = -kInf;
    }
    if (k + 1 == S) {
      out[8].value = out[9].value = -kInf;
    }
  }
}

//! Times in which the DoFs can turn into the direction of each section, from the states of cur_
void WaypointsExact::set_turn_times() {
  turn_.resize(S * 2 * D);
  for (size_t k = 0; k < S; ++k) {
    const double *p0 = &pos_[k * D], *p1 = p0 + D;
    double length2 = 0.0;
    for (size_t d = 0; d < D; ++d) length2 += (p1[d] - p0[d]) * (p1[d] - p0[d]);
    for (size_t end = 0; end < 2; ++end) {
      const double *v = &cur_.v[(k + end) * D], *a = &cur_.a[(k + end) * D];
      double speed = 0.0;
      for (size_t d = 0; d < D; ++d) speed += v[d] * (p1[d] - p0[d]);
      speed = length2 > 0.0 ? std::max(speed / length2, 0.0) : 0.0;
      for (size_t d = 0; d < D; ++d) {
        const auto& l = limits_[k * D + d];
        const double target = speed * (p1[d] - p0[d]);
        const Ramp r = end == 0 ? Ramp(v[d], a[d], target, l.a_max, l.a_min, l.j_max)
                                : Ramp(v[d], -a[d], target, -l.a_min, -l.a_max, l.j_max);
        turn_[(2 * k + end) * D + d] = std::clamp(kTurn * r.duration, 1e-3 * cur_.h[k], cur_.h[k]);
      }
    }
  }
}

//! Distance from the straight line between the waypoints, minus its limit and in units of time. It
//! is convex in the states. v and a are the states at both ends.
double WaypointsExact::evaluate_tube(size_t k, size_t half, double h, const double* v,
                                     const double* a, double* grad, bool distance) const {
  constexpr size_t kSamples{12};  // per half
  const double *p0 = &pos_[k * D], *p1 = p0 + D;
  double dp_stack[16], q_stack[16], p_stack[32];
  std::vector<double> heap;
  double *dp = dp_stack, *q_buf = q_stack, *parts = p_stack;
  if (D > 16) {
    heap.resize(4 * D);
    dp = heap.data();
    q_buf = dp + D;
    parts = q_buf + D;
  }
  double length2 = 0.0;
  for (size_t d = 0; d < D; ++d) {
    dp[d] = p1[d] - p0[d];
    length2 += dp[d] * dp[d];
    parts[2 * d] = std::min(turn_[(2 * k) * D + d] / units_[k], 1.0);
    parts[2 * d + 1] = std::min(turn_[(2 * k + 1) * D + d] / units_[k], 1.0);
  }
  const double inv_len2 = length2 > 0.0 ? 1.0 / length2 : 0.0;
  // Position after a part s of the section, and its derivatives by (h, v0, a0, v1, a1). Each state
  // has an influence that fades within the time to turn into the direction of the section.
  const auto weights = [&](size_t d, double s, double* w, bool with_dh) {
    std::fill_n(w, 5, 0.0);
    for (size_t end = 0; end < 2; ++end) {
      const double part = parts[2 * d + end];  // of the section
      const double x = (end == 0 ? s : 1.0 - s) / part;
      if (x >= 1.0) continue;
      const double x3 = x * x * x, time = part * h, sign = end == 0 ? 1.0 : -1.0;
      const double fv = x - x3 * (6.0 - x * (8.0 - 3.0 * x));
      const double fa = x * x * (0.5 - x * (1.5 - x * (1.5 - 0.5 * x)));
      w[1 + 2 * end] = sign * time * fv;
      w[2 + 2 * end] = time * time * fa;
      if (with_dh)
        w[0] += sign * part * fv * v[end * D + d] + 2.0 * time * part * fa * a[end * D + d];
    }
  };
  double w[5];
  double worst2 = -1.0, at = 0.0;
  for (size_t i = 0; i < kSamples; ++i) {
    // More samples next to the waypoint
    const double x = (static_cast<double>(i) + 1.0) / static_cast<double>(kSamples);
    const double s = half == 0 ? 0.5 * x * x : 1.0 - 0.5 * x * x;
    const double s_poly = s * s * s * (10.0 - s * (15.0 - 6.0 * s));
    double dot = 0.0;
    for (size_t d = 0; d < D; ++d) {
      weights(d, s, w, false);
      const double q =
          dp[d] * s_poly + w[1] * v[d] + w[2] * a[d] + w[3] * v[D + d] + w[4] * a[D + d];
      q_buf[d] = q;
      dot += q * dp[d];
    }
    const double part = length2 > 0.0 ? std::clamp(dot * inv_len2, 0.0, 1.0) : 0.0;
    double norm2 = 0.0;
    for (size_t d = 0; d < D; ++d) {
      const double r = q_buf[d] - part * dp[d];
      norm2 += r * r;
    }
    if (norm2 > worst2) {
      worst2 = norm2;
      at = s;
    }
  }
  const double at_poly = at * at * at * (10.0 - at * (15.0 - 6.0 * at));
  double dot = 0.0;
  for (size_t d = 0; d < D; ++d) {
    weights(d, at, w, false);
    q_buf[d] = dp[d] * at_poly + w[1] * v[d] + w[2] * a[d] + w[3] * v[D + d] + w[4] * a[D + d];
    dot += q_buf[d] * dp[d];
  }
  const double part = length2 > 0.0 ? std::clamp(dot * inv_len2, 0.0, 1.0) : 0.0;
  const double worst = std::sqrt(worst2), inv = worst > 0.0 ? 1.0 / worst : 0.0;
  double unit = 1e-12;
  grad[0] = 0.0;
  for (size_t d = 0; d < D; ++d) {
    weights(d, at, w, true);
    const double n = (q_buf[d] - part * dp[d]) * inv;
    unit += std::abs(n) * section_units(limits_[k * D + d], units_[k]).second;
    grad[0] += n * w[0];
    for (size_t i = 0; i < 2; ++i) {
      grad[1 + 2 * d + i] = n * w[1 + i];
      grad[1 + X + 2 * d + i] = n * w[3 + i];
    }
  }
  for (size_t i = 0; i < 1 + 2 * X; ++i) grad[i] /= unit;
  return distance ? worst : (worst - tube_[k]) / unit;
}

//! Largest distance from the line in each section for the states at both ends, as in the
//! constraints
void WaypointsExact::tube_distances(const double* v, const double* a, const double* h,
                                    double* distance) {
  cur_.v.assign(v, v + (S + 1) * D);
  cur_.a.assign(a, a + (S + 1) * D);
  cur_.h.assign(h, h + S);
  units_ = cur_.h;
  set_turn_times();
  std::vector<double> grad(1 + 2 * X);
  for (size_t k = 0; k < S; ++k) {
    distance[k] = 0.0;
    for (size_t half = 0; half < kTubeRows; ++half)
      distance[k] = std::max(distance[k],
                             evaluate_tube(k, half, h[k], v + k * D, a + k * D, grad.data(), true));
  }
}

void WaypointsExact::evaluate(Point& p) const {
  if (tube_) {
    p.tube.resize(S * kTubeRows);
    p.tube_grad.resize(S * kTubeRows * (1 + 2 * X));
  }
  p.c.resize(S * D * R);
  p.grad.resize(S * D * R * 5);
  p.duration = p.violation = 0.0;
  for (size_t k = 0; k < S; ++k) {
    double worst = 0.0;
    for (size_t d = 0; d < D; ++d) {
      const size_t u = k * D + d;
      const double x[5]{p.h[k], p.v[u], p.a[u], p.v[u + D], p.a[u + D]};
      Reach r[kMaxRows];
      evaluate_section(k, d, x, r);
      for (size_t i = 0; i < R; ++i) {
        p.c[u * R + i] = r[i].value;
        std::copy_n(r[i].grad, 5, &p.grad[(u * R + i) * 5]);
        worst = std::max(worst, r[i].value);
      }
    }
    for (size_t i = 0; tube_ && i < kTubeRows; ++i) {
      const size_t row = k * kTubeRows + i;
      p.tube[row] =
          evaluate_tube(k, i, p.h[k], &p.v[k * D], &p.a[k * D], &p.tube_grad[row * (1 + 2 * X)]);
      worst = std::max(worst, p.tube[row]);
    }
    p.duration += p.h[k];
    p.violation += worst;
  }
}

std::pair<double, double> acceleration_range(const WaypointsSectionLimits& prev,
                                             const WaypointsSectionLimits& next,
                                             const WaypointsStateBounds& bounds, double v) {
  const auto peak = [](double j, double dv) { return std::sqrt(2.0 * j * std::max(0.0, dv)); };
  return {
      std::max(
          {bounds.a_min, -peak(prev.j_max, prev.v_max - v), -peak(next.j_max, v - next.v_min)}),
      std::min({bounds.a_max, peak(next.j_max, next.v_max - v), peak(prev.j_max, v - prev.v_min)})};
}

void WaypointsExact::project(Point& p) const {
  constexpr double s = 1.0 - kMargin;
  for (size_t u = D; u < S * D; ++u) {
    p.v[u] = std::clamp(p.v[u], bounds_[u].v_min * s, bounds_[u].v_max * s);
    const auto [a_min, a_max] = acceleration_range(limits_[u - D], limits_[u], bounds_[u], p.v[u]);
    p.a[u] = std::clamp(p.a[u], a_min * s, a_max * s);
  }
}

void WaypointsExact::add_row(size_t k, size_t d, const double* grad, double c, double radius,
                             double* lambda) {
  Row r{};
  r.g[0] = grad[0];
  double reach = std::abs(r.g[0]) * cur_.h[k];
  for (size_t p = 0; p < 4; ++p) {
    r.g[1 + p] = grad[1 + p] * scale_[(k + p / 2) * X + 2 * d + p % 2];
    reach += std::abs(r.g[1 + p]);
  }
  r.b = -c;
  r.l = *lambda;
  r.lambda = lambda;
  *lambda = 0.0;
  if (r.b <= reach * std::min(radius, near_)) rows_.push_back(r);
}

void WaypointsExact::add_tube_row(size_t k, const double* grad, double c, double radius,
                                  double*& g) {
  g[0] = grad[0];
  double reach = std::abs(g[0]) * cur_.h[k];
  for (size_t q = 0; q < 2 * X; ++q) {
    g[1 + q] = grad[1 + q] * scale_[k * X + q];
    reach += std::abs(g[1 + q]);
  }
  TubeRow r{};
  if (-c > reach * radius) return;
  r.section = k;
  r.g = g;
  r.b = -c;
  tube_rows_.push_back(r);
  g += 1 + 2 * X;
}

//! Rows of the linear program. If only tangents were added since the last one, the rows of the states
//! stay.
void WaypointsExact::build_program(double radius, bool again) {
  rows_.clear();
  if (!again) {
    state_rows_.clear();
    lambda_.assign(S * D * R, 0.0);
  }
  first_row_.resize(S * D + 1);
  first_state_row_.resize(S * D + 1);
  sections_.resize(S);
  std::sort(cuts_.begin(), cuts_.end(), [](const Cut& x, const Cut& y) { return x.unit < y.unit; });
  Cut* cut = cuts_.data();
  for (size_t k = 0; k < S; ++k) {
    for (size_t d = 0; d < D; ++d) {
      const size_t u = k * D + d;
      first_row_[u] = rows_.size();
      for (size_t r = u * R; r < (u + 1) * R; ++r)
        add_row(k, d, &cur_.grad[r * 5], cur_.c[r], radius, &lambda_[r]);
      for (; cut != cuts_.data() + cuts_.size() && cut->unit == u; ++cut) {
        add_row(k, d, cut->grad, cut->c, radius, &cut->lambda);
      }
      if (again) continue;
      first_state_row_[u] = state_rows_.size();
      if (k == 0) continue;
      const auto &prev = limits_[u - D], &next = limits_[u];
      const double v = cur_.v[u], a = cur_.a[u], sv = scale_[k * X + 2 * d],
                   sa = scale_[k * X + 2 * d + 1];
      const auto& bounds = bounds_[u];
      const auto add = [&](double gv, double ga, double b) {
        StateRow r{};
        r.g[0] = gv;
        r.g[1] = ga;
        r.b = std::max(b, 0.0);
        state_rows_.push_back(r);
      };
      const auto add_bounds = [&](double gv, double ga, double lower, double upper) {
        add(gv, ga, std::min(radius, upper));
        add(-gv, -ga, std::min(radius, -lower));
      };
      if (sv == 0.0) {
        add_bounds(1.0, 0.0, -radius, radius);
        if (sa == 0.0) {
          add_bounds(0.0, 1.0, -radius, radius);
        } else {
          const auto [a_min, a_max] = acceleration_range(prev, next, bounds, v);
          add_bounds(0.0, 1.0, (a_min - a) / sa, (a_max - a) / sa);
        }
        continue;
      }
      add_bounds(1.0, 0.0, (bounds.v_min - v) / sv, (bounds.v_max - v) / sv);
      if (sa == 0.0) {
        add_bounds(0.0, 1.0, -radius, radius);
      } else {
        add_bounds(0.0, 1.0, (bounds.a_min - a) / sa, (bounds.a_max - a) / sa);
      }
      // The velocity where the acceleration is zero: v + a^2 / 2j <= v_max for a > 0, ...
      const auto add_peak = [&](double side, double part, double j, double room) {
        const double ga = part / j * sa / sv, b = (room - 0.5 * part * part / j) / sv;
        if (b <= radius * (1.0 + std::abs(ga))) add(side, ga, b);
      };
      const double up = std::max(a, 0.0), down = std::min(a, 0.0);
      add_peak(1.0, up, next.j_max, next.v_max - v);
      add_peak(-1.0, up, prev.j_max, v - prev.v_min);
      add_peak(1.0, down, prev.j_max, prev.v_max - v);
      add_peak(-1.0, down, next.j_max, v - next.v_min);
    }
    if (again) continue;
    auto& b = sections_[k].b;
    b[0] = 0.0;
    b[1] = std::min(radius, kLongest) * cur_.h[k];
    // Not shorter than at the largest velocity, where the units of the constraints vanish
    const double shortest = std::max(kShortest * shortest_[k], 1e-3 * cur_.h[k]);
    b[2] = std::min(radius, std::max(cur_.h[k] / shortest - 1.0, 1e-3)) * cur_.h[k];
  }
  tube_rows_.clear();
  tube_g_.resize(tube_ ? S * kTubeRows * (1 + 2 * X) : 0);
  first_tube_row_.assign(S + 1, 0);
  double* g = tube_g_.data();
  for (size_t k = 0; tube_ && k < S; ++k) {
    for (size_t i = k * kTubeRows; i < (k + 1) * kTubeRows; ++i)
      add_tube_row(k, &cur_.tube_grad[i * (1 + 2 * X)], cur_.tube[i] + tube_shift_[i], radius, g);
    first_tube_row_[k + 1] = tube_rows_.size();
  }
  first_row_[S * D] = rows_.size();
  first_state_row_[S * D] = state_rows_.size();
}

//! g * x for a change h of the duration, and x of both states
double WaypointsExact::times_step(const TubeRow& r, double h, const double* x) const {
  double sum = r.g[0] * h;
  for (size_t q = 0; q < 2 * X; ++q) sum += r.g[1 + q] * x[q];
  return sum;
}

//! Start in the interior: the states slightly towards rest, and a larger violation than necessary
void WaypointsExact::start_program(double radius) {
  y_.assign((S + 1) * X, 0.0);
  const double part = kInside * std::min(1.0, radius);
  for (size_t k = 1; k < S; ++k) {
    const double dt = std::min(cur_.h[k - 1], cur_.h[k]);
    for (size_t d = 0; d < D; ++d) {
      const size_t u = k * D + d;
      const double most = std::min(limits_[u].a_max - limits_[u].a_min, limits_[u].j_max * dt);
      const auto towards_rest = [&](double x, double limit, double scale) {
        return scale > 0.0 ? -std::copysign(part * std::min(std::abs(x), limit) / scale, x) : 0.0;
      };
      y_[k * X + 2 * d] = towards_rest(cur_.v[u], most * dt, scale_[k * X + 2 * d]);
      y_[k * X + 2 * d + 1] = towards_rest(cur_.a[u], most, scale_[k * X + 2 * d + 1]);
    }
  }
  double mu = 0.0;
  for (size_t k = 0; k < S; ++k) {
    Section& z = sections_[k];
    double worst = 0.0;
    for (size_t d = 0; d < D; ++d) {
      const double* x = &y_[k * X + 2 * d];
      for (size_t i = first_row_[k * D + d]; i < first_row_[k * D + d + 1]; ++i) {
        Row& r = rows_[i];
        r.s = r.g[1] * x[0] + r.g[2] * x[1] + r.g[3] * x[X] + r.g[4] * x[X + 1];
        worst = std::max(worst, r.s - r.b);
      }
    }
    for (size_t i = first_tube_row_[k]; i < first_tube_row_[k + 1]; ++i) {
      TubeRow& r = tube_rows_[i];
      r.s = times_step(r, 0.0, &y_[k * X]);
      worst = std::max(worst, r.s - r.b);
    }
    const double margin = 0.05 * radius * cur_.h[k];
    z.h = 0.0;
    z.e = worst + margin;
    mu += 2.0 * penalty_ * margin / static_cast<double>(S);
  }
  for (size_t k = 0; k < S; ++k) {
    Section& z = sections_[k];
    for (size_t i = first_row_[k * D]; i < first_row_[(k + 1) * D]; ++i) {
      Row& r = rows_[i];
      r.s = r.b - r.s + z.e;
      r.l = mu / r.s;
    }
    for (size_t i = first_tube_row_[k]; i < first_tube_row_[k + 1]; ++i) {
      TubeRow& r = tube_rows_[i];
      r.s = r.b - r.s + z.e;
      r.l = mu / r.s;
    }
    z.rows[0].s = z.e;
    z.rows[1].s = z.b[1] - z.h;
    z.rows[2].s = z.b[2] + z.h;
    for (Slack& r : z.rows) r.l = mu / r.s;
    for (size_t d = 0; d < D; ++d) {
      const double* x = &y_[k * X + 2 * d];
      for (size_t i = first_state_row_[k * D + d]; i < first_state_row_[k * D + d + 1]; ++i) {
        StateRow& r = state_rows_[i];
        r.s = std::max(r.b - r.g[0] * x[0] - r.g[1] * x[1], 1e-6 * radius);
        r.l = mu / r.s;
      }
    }
  }
}

//! Start from the solution of the last program, which did not have all rows yet. The sections with a
//! new or tightened row that it violates get a larger violation. Returns false if any slack or
//! multiplier is not strictly positive and finite.
bool WaypointsExact::restart_program() {
  double mu = 0.0;
  size_t count = 0;
  const auto add = [&](const Slack& r) {
    mu += r.s * r.l;
    ++count;
  };
  for (const StateRow& r : state_rows_) add(r);
  for (const Section& z : sections_)
    for (const Slack& r : z.rows) add(r);
  if (count == 0 || !std::isfinite(mu)) return false;
  mu = std::max(mu / static_cast<double>(count), 1e-15 * cur_.duration);
  for (size_t k = 0; k < S; ++k) {
    Section& z = sections_[k];
    double worst_new = 0.0;
    double worst_all = 0.0;
    bool has_new = false;
    for (size_t d = 0; d < D; ++d) {
      const double* x = &y_[k * X + 2 * d];
      for (size_t i = first_row_[k * D + d]; i < first_row_[k * D + d + 1]; ++i) {
        Row& r = rows_[i];
        r.s = r.g[0] * z.h + r.g[1] * x[0] + r.g[2] * x[1] + r.g[3] * x[X] + r.g[4] * x[X + 1];
        const double viol = r.s - r.b;
        worst_all = std::max(worst_all, viol);
        if (r.l <= 0.0 || !std::isfinite(r.l)) {
          has_new = true;
          worst_new = std::max(worst_new, viol);
        }
      }
    }
    for (size_t i = first_tube_row_[k]; i < first_tube_row_[k + 1]; ++i) {
      TubeRow& r = tube_rows_[i];
      r.s = times_step(r, z.h, &y_[k * X]);
      const double viol = r.s - r.b;
      worst_all = std::max(worst_all, viol);
      if (r.l <= 0.0 || !std::isfinite(r.l)) {
        has_new = true;
        worst_new = std::max(worst_new, viol);
      }
    }
    if (has_new) {
      const double least = worst_new + kRestartViolation * mu / penalty_ +
                           kRestartPart * std::max(0.0, worst_new - z.e);
      if (z.e < least) z.e = least;
    }
    if (z.e <= worst_all) z.e = worst_all + 1e-12 * cur_.h[k];
    z.e = std::max(z.e, 1e-12 * cur_.h[k]);
    z.rows[0].s = z.e;
    for (size_t i = first_row_[k * D]; i < first_row_[(k + 1) * D]; ++i) {
      Row& r = rows_[i];
      r.s = r.b - r.s + z.e;
      if (r.l <= 0.0 || !std::isfinite(r.l)) r.l = mu / r.s;
    }
    for (size_t i = first_tube_row_[k]; i < first_tube_row_[k + 1]; ++i) {
      TubeRow& r = tube_rows_[i];
      r.s = r.b - r.s + z.e;
      if (r.l <= 0.0 || !std::isfinite(r.l)) r.l = mu / r.s;
    }
  }
  bool valid = true;
  for_each_slack([&](Slack& r) {
    if (!(r.s > 0.0) || !std::isfinite(r.s) || !(r.l > 0.0) || !std::isfinite(r.l)) valid = false;
  });
  return valid;
}

//! Normal equations of every section, by the states at both ends and the variables (h, e)
void WaypointsExact::assemble() {
  for (size_t k = 0; k < S; ++k) {
    Section& z = sections_[k];
    double hh = z.rows[1].l * z.rows[1].inv + z.rows[2].l * z.rows[2].inv, he = 0.0,
           ee = z.rows[0].l * z.rows[0].inv;
    for (size_t u = k * D; u < (k + 1) * D; ++u) {
      double M[5][5]{}, E[5]{};
      for (size_t i = first_row_[u]; i < first_row_[u + 1]; ++i) {
        const Row& r = rows_[i];
        const double w = r.l * r.inv;
        for (size_t p = 0; p < 5; ++p) {
          const double t = w * r.g[p];
          for (size_t q = 0; q <= p; ++q) M[p][q] += t * r.g[q];
          E[p] -= t;
        }
        ee += w;
      }
      for (size_t i = first_state_row_[u]; i < first_state_row_[u + 1]; ++i) {
        const StateRow& r = state_rows_[i];
        const double w = r.l * r.inv;
        M[1][1] += w * r.g[0] * r.g[0];
        M[2][1] += w * r.g[0] * r.g[1];
        M[2][2] += w * r.g[1] * r.g[1];
      }
      hh += M[0][0];
      he += E[0];
      Normal& n = normals_[u];
      for (size_t p = 0, i = 0; p < 4; ++p) {
        for (size_t q = 0; q <= p; ++q, ++i) n.states[i] = M[1 + p][1 + q];
        n.section[p][0] = M[1 + p][0];
        n.section[p][1] = E[1 + p];
      }
    }
    for (size_t i = first_tube_row_[k]; i < first_tube_row_[k + 1]; ++i) {
      const TubeRow& r = tube_rows_[i];
      const double w = r.l * r.inv;
      hh += w * r.g[0] * r.g[0];
      he -= w * r.g[0];
      ee += w;
    }
    z.hh = hh;
    z.he = he;
    z.ee = ee;
  }
}

//! Eliminate the variables of the sections first. This leaves blocks of the states at each
//! waypoint, and between neighboring ones: O(S * D^3)
template <size_t N>
void WaypointsExact::factorize_blocks() {
  const size_t n = N > 0 ? N : X;
  std::fill(diag_.begin(), diag_.end(), 0.0);
  std::fill(off_.begin(), off_.end(), 0.0);
  for (size_t k = 0; k < S; ++k) {
    Section& z = sections_[k];
    double* L0 = &diag_[k * n * n];
    double* L1 = L0 + n * n;
    double* U = &off_[k * n * n];  // (this, next)
    double* Ch = &coupling_[k * 4 * n];
    double* Ce = Ch + 2 * n;
    for (size_t d = 0; d < n / 2; ++d) {
      const Normal& m = normals_[k * D + d];
      const size_t i = 2 * d;
      L0[i * n + i] += m.states[0];
      L0[(i + 1) * n + i] += m.states[1];
      L0[(i + 1) * n + i + 1] += m.states[2];
      U[i * n + i] += m.states[3];
      U[(i + 1) * n + i] += m.states[4];
      L1[i * n + i] += m.states[5];
      U[i * n + i + 1] += m.states[6];
      U[(i + 1) * n + i + 1] += m.states[7];
      L1[(i + 1) * n + i] += m.states[8];
      L1[(i + 1) * n + i + 1] += m.states[9];
      for (size_t p = 0; p < 4; ++p) {
        const size_t r = (p / 2) * n + i + p % 2;
        Ch[r] = m.section[p][0];
        Ce[r] = m.section[p][1];
      }
    }
    for (size_t i = first_tube_row_[k]; i < first_tube_row_[k + 1]; ++i) {
      const TubeRow& row = tube_rows_[i];
      const double w = row.l * row.inv;
      const double *g0 = row.g + 1, *g1 = g0 + n;
      for (size_t r = 0; r < n; ++r) {
        const double w0 = w * g0[r], w1 = w * g1[r];
        if (k > 0)
          for (size_t c = 0; c <= r; ++c) L0[r * n + c] += w0 * g0[c];
        if (k + 1 < S)
          for (size_t c = 0; c <= r; ++c) L1[r * n + c] += w1 * g1[c];
        if (k > 0 && k + 1 < S)
          for (size_t c = 0; c < n; ++c) U[r * n + c] += w0 * g1[c];
      }
      for (size_t r = 0; r < 2 * n; ++r) {
        Ch[r] += w * row.g[0] * g0[r];
        Ce[r] -= w * g0[r];
      }
    }
    z.z[0] = pivot(z.hh, z.hh);
    z.z[1] = z.he * z.z[0];
    z.z[2] = pivot(z.ee, z.ee - z.z[1] * z.z[1]);
    for (size_t r = 0; r < 2 * n; ++r) {
      Ch[r] *= z.z[0];
      Ce[r] = (Ce[r] - Ch[r] * z.z[1]) * z.z[2];
    }
    for (size_t r = 0; r < n; ++r) {
      const double h0 = Ch[r], e0 = Ce[r], h1 = Ch[n + r], e1 = Ce[n + r];
      double *l0 = L0 + r * n, *l1 = L1 + r * n, *ur = U + r * n;
      if (k > 0)
        for (size_t c = 0; c <= r; ++c) l0[c] -= h0 * Ch[c] + e0 * Ce[c];
      if (k + 1 < S)
        for (size_t c = 0; c <= r; ++c) l1[c] -= h1 * Ch[n + c] + e1 * Ce[n + c];
      if (k > 0 && k + 1 < S)
        for (size_t c = 0; c < n; ++c) ur[c] -= h0 * Ch[n + c] + e0 * Ce[n + c];
    }
  }
  for (size_t k = 1; k < S; ++k) {
    double* L = &diag_[k * n * n];
    for (size_t i = 0; i < n; ++i) L[i * n + i] += anchor_cost_;
    cholesky<N>(L, n);
    if (k + 1 == S) break;
    double* U = &off_[k * n * n];
    double* Ln = L + n * n;
    for (size_t e = 0; e < n; ++e) {
      double* ue = U + e * n;
      for (size_t q = 0; q < e; ++q) {
        const double t = L[e * n + q];
        const double* uq = U + q * n;
        for (size_t c = 0; c < n; ++c) ue[c] -= t * uq[c];
      }
      const double inv = L[e * n + e];
      for (size_t c = 0; c < n; ++c) ue[c] *= inv;
      for (size_t r = 0; r < n; ++r) {
        const double t = ue[r];
        double* lr = Ln + r * n;
        for (size_t c = 0; c <= r; ++c) lr[c] -= t * ue[c];
      }
    }
  }
}

template <size_t N>
void WaypointsExact::solve_blocks() {
  const size_t n = N > 0 ? N : X;
  for (size_t k = 0; k < S; ++k) {
    Section& z = sections_[k];
    z.r[0] *= z.z[0];
    z.r[1] = (z.r[1] - z.z[1] * z.r[0]) * z.z[2];
    const double* Ch = &coupling_[k * 4 * n];
    const double* Ce = Ch + 2 * n;
    double* out = &rhs_[k * n];
    for (size_t r = 0; r < 2 * n; ++r) out[r] -= Ch[r] * z.r[0] + Ce[r] * z.r[1];
  }
  for (size_t k = 1; k < S; ++k) {
    double* r = &rhs_[k * n];
    forward<N>(&diag_[k * n * n], n, r);
    if (k + 1 == S) break;
    const double* U = &off_[k * n * n];
    for (size_t e = 0; e < n; ++e)
      for (size_t c = 0; c < n; ++c) r[n + c] -= U[e * n + c] * r[e];
  }
  for (size_t k = S; k-- > 1;) {
    double* x = &dy_[k * n];
    std::copy_n(&rhs_[k * n], n, x);
    if (k + 1 < S) {
      const double* U = &off_[k * n * n];
      for (size_t e = 0; e < n; ++e) {
        double t = 0.0;
        for (size_t c = 0; c < n; ++c) t += U[e * n + c] * x[n + c];
        x[e] -= t;
      }
    }
    backward<N>(&diag_[k * n * n], n, x);
  }
  for (size_t k = 0; k < S; ++k) {
    Section& z = sections_[k];
    const double* Ch = &coupling_[k * 4 * n];
    const double* Ce = Ch + 2 * n;
    const double* x = &dy_[k * n];
    double h = z.r[0], e = z.r[1];
    for (size_t r = 0; r < 2 * n; ++r) {
      h -= Ch[r] * x[r];
      e -= Ce[r] * x[r];
    }
    z.de = e * z.z[2];
    z.dh = (h - z.z[1] * z.de) * z.z[0];
  }
}

//! The DoFs are only coupled by the variables of the sections. Eliminate the states first, which
//! are a chain of 2 x 2 blocks for every DoF: O(S^3 * D), which is faster for a few sections
void WaypointsExact::factorize_chains() {
  const size_t n = 2 * S;
  diag_.assign(n * n, 0.0);
  for (size_t k = 0; k < S; ++k) {
    const Section& z = sections_[k];
    diag_[2 * k * n + 2 * k] = z.hh;
    diag_[(2 * k + 1) * n + 2 * k] = z.he;
    diag_[(2 * k + 1) * n + 2 * k + 1] = z.ee;
  }
  for (size_t k = 1; k < S; ++k) {
    for (size_t d = 0; d < D; ++d) {
      const Normal &prev = normals_[(k - 1) * D + d], &next = normals_[k * D + d];
      Link& c = links_[k * D + d];
      double* row =
          &coupling_[(k * D + d) * 2 * n];  // both rows of the eliminated coupling to sections 0..k
      double a00 = prev.states[5] + next.states[0] + anchor_cost_,
             a10 = prev.states[8] + next.states[1],
             a11 = prev.states[9] + next.states[2] + anchor_cost_;
      for (size_t i = 0; i < 2; ++i) {
        double* r = row + i * n;
        r[2 * k] = next.section[i][0];
        r[2 * k + 1] = next.section[i][1];
        r[2 * k - 2] = prev.section[2 + i][0];
        r[2 * k - 1] = prev.section[2 + i][1];
      }
      if (k > 1) {
        // m = B * L^-T of the previous waypoint
        const Link& b = links_[(k - 1) * D + d];
        const double B[2][2]{{prev.states[3], prev.states[4]}, {prev.states[6], prev.states[7]}};
        for (size_t i = 0; i < 2; ++i) {
          c.m[i][0] = B[i][0] * b.l00;
          c.m[i][1] = (B[i][1] - c.m[i][0] * b.l10) * b.l11;
        }
        a00 -= c.m[0][0] * c.m[0][0] + c.m[0][1] * c.m[0][1];
        a10 -= c.m[1][0] * c.m[0][0] + c.m[1][1] * c.m[0][1];
        a11 -= c.m[1][0] * c.m[1][0] + c.m[1][1] * c.m[1][1];
        const double* p0 = row - D * 2 * n;
        const double* p1 = p0 + n;
        for (size_t i = 0; i < 2; ++i) {
          double* r = row + i * n;
          const double m0 = c.m[i][0], m1 = c.m[i][1];
          for (size_t q = 0; q < 2 * k - 2; ++q) r[q] = -m0 * p0[q] - m1 * p1[q];
          for (size_t q = 2 * k - 2; q < 2 * k; ++q) r[q] -= m0 * p0[q] + m1 * p1[q];
        }
      }
      c.l00 = pivot(a00, a00);
      c.l10 = a10 * c.l00;
      c.l11 = pivot(a11, a11 - c.l10 * c.l10);
      double *r0 = row, *r1 = row + n;
      for (size_t q = 0; q < 2 * k + 2; ++q) {
        r0[q] *= c.l00;
        r1[q] = (r1[q] - c.l10 * r0[q]) * c.l11;
      }
      for (size_t i = 0; i < 2 * k + 2; ++i) {
        double* z = &diag_[i * n];
        const double t0 = r0[i], t1 = r1[i];
        for (size_t q = 0; q <= i; ++q) z[q] -= t0 * r0[q] + t1 * r1[q];
      }
    }
  }
  cholesky(diag_.data(), n);
}

void WaypointsExact::solve_chains() {
  const size_t n = 2 * S;
  double* z = section_rhs_.data();
  for (size_t k = 0; k < S; ++k) {
    z[2 * k] = sections_[k].r[0];
    z[2 * k + 1] = sections_[k].r[1];
  }
  for (size_t k = 1; k < S; ++k) {
    for (size_t d = 0; d < D; ++d) {
      const Link& c = links_[k * D + d];
      double* r = &rhs_[k * X + 2 * d];
      if (k > 1) {
        const double* p = r - X;
        r[0] -= c.m[0][0] * p[0] + c.m[0][1] * p[1];
        r[1] -= c.m[1][0] * p[0] + c.m[1][1] * p[1];
      }
      r[0] *= c.l00;
      r[1] = (r[1] - c.l10 * r[0]) * c.l11;
      const double *r0 = &coupling_[(k * D + d) * 2 * n], *r1 = r0 + n;
      for (size_t q = 0; q < 2 * k + 2; ++q) z[q] -= r0[q] * r[0] + r1[q] * r[1];
    }
  }
  forward(diag_.data(), n, z);
  backward(diag_.data(), n, z);
  for (size_t k = S; k-- > 1;) {
    for (size_t d = 0; d < D; ++d) {
      const Link& c = links_[k * D + d];
      double x0 = rhs_[k * X + 2 * d], x1 = rhs_[k * X + 2 * d + 1];
      const double *r0 = &coupling_[(k * D + d) * 2 * n], *r1 = r0 + n;
      for (size_t q = 0; q < 2 * k + 2; ++q) {
        x0 -= r0[q] * z[q];
        x1 -= r1[q] * z[q];
      }
      double* x = &dy_[k * X + 2 * d];
      if (k + 1 < S) {
        const Link& b = links_[(k + 1) * D + d];
        x0 -= b.m[0][0] * x[X] + b.m[1][0] * x[X + 1];
        x1 -= b.m[0][1] * x[X] + b.m[1][1] * x[X + 1];
      }
      x[1] = x1 * c.l11;
      x[0] = (x0 - c.l10 * x[1]) * c.l00;
    }
  }
  for (size_t k = 0; k < S; ++k) {
    sections_[k].dh = z[2 * k];
    sections_[k].de = z[2 * k + 1];
  }
}

template <class F>
void WaypointsExact::for_each_slack(const F& f) {
  for (Row& r : rows_) f(r);
  for (StateRow& r : state_rows_) f(r);
  for (TubeRow& r : tube_rows_) f(r);
  for (Section& z : sections_)
    for (Slack& r : z.rows) f(r);
}

//! Newton step from a point with the given sum of s * l: towards zero in the predictor, and towards
//! the target for every s * l in the corrector, with the second-order term of the predictor
template <size_t N, bool kCorrector>
WaypointsExact::Step WaypointsExact::newton_step(double gap, double target) {
  std::fill(rhs_.begin(), rhs_.end(), 0.0);
  const auto center = [&](auto& r) {
    r.comp = target - r.ds * r.dl;
    return r.comp * r.inv;
  };
  for (size_t k = 0; k < S; ++k) {
    Section& z = sections_[k];
    z.r[0] = -1.0;
    z.r[1] = -penalty_;
    if constexpr (kCorrector) {
      z.r[1] += center(z.rows[0]);
      z.r[0] -= center(z.rows[1]);
      z.r[0] += center(z.rows[2]);
      for (size_t d = 0; d < D; ++d) {
        const size_t u = k * D + d;
        double g[5]{}, e = 0.0;
        for (size_t i = first_row_[u]; i < first_row_[u + 1]; ++i) {
          Row& r = rows_[i];
          const double t = center(r);
          for (int p = 0; p < 5; ++p) g[p] += t * r.g[p];
          e += t;
        }
        for (size_t i = first_state_row_[u]; i < first_state_row_[u + 1]; ++i) {
          StateRow& r = state_rows_[i];
          const double t = center(r);
          g[1] += t * r.g[0];
          g[2] += t * r.g[1];
        }
        z.r[0] -= g[0];
        z.r[1] += e;
        double* out = &rhs_[k * X + 2 * d];
        out[0] -= g[1];
        out[1] -= g[2];
        out[X] -= g[3];
        out[X + 1] -= g[4];
      }
    }
  }
  if constexpr (kCorrector) {
    for (TubeRow& r : tube_rows_) {
      const double t = center(r);
      sections_[r.section].r[0] -= t * r.g[0];
      sections_[r.section].r[1] += t;
      double* out = &rhs_[r.section * X];
      for (size_t q = 0; q < 2 * X; ++q) out[q] -= t * r.g[1 + q];
    }
  }
  for (size_t i = X; i < S * X; ++i) rhs_[i] -= anchor_cost_ * (y_[i] - anchor_[i]);
  if (use_chains()) {
    solve_chains();
  } else {
    solve_blocks<N>();
  }
  double most_s = 1.0, most_l = 1.0;  // largest relative reductions
  double by_s = 0.0, by_l = 0.0, by_both = 0.0;
  const auto finish = [&](auto& r, double ds) {
    const double part = ds * r.inv;
    r.ds = ds;
    most_s = std::max(most_s, -part);
    if constexpr (kCorrector) {
      r.dl = r.comp * r.inv - r.l * (1.0 + part);
      if (-r.dl > most_l * r.l) most_l = -r.dl / r.l;
    } else {
      r.dl = -r.l * (1.0 + part);
      most_l = std::max(most_l, 1.0 + part);
      by_s += r.l * ds;
      by_l += r.s * r.dl;
      by_both += ds * r.dl;
    }
  };
  for (size_t k = 0; k < S; ++k) {
    Section& z = sections_[k];
    finish(z.rows[0], z.de);
    finish(z.rows[1], -z.dh);
    finish(z.rows[2], z.dh);
    for (size_t d = 0; d < D; ++d) {
      const size_t u = k * D + d;
      const double* x = &dy_[k * X + 2 * d];
      const double dx[5]{z.dh, x[0], x[1], x[X], x[X + 1]};
      for (size_t i = first_row_[u]; i < first_row_[u + 1]; ++i) {
        Row& r = rows_[i];
        finish(r, z.de - (r.g[0] * dx[0] + r.g[1] * dx[1] + r.g[2] * dx[2] + r.g[3] * dx[3] +
                          r.g[4] * dx[4]));
      }
      for (size_t i = first_state_row_[u]; i < first_state_row_[u + 1]; ++i) {
        StateRow& r = state_rows_[i];
        finish(r, -(r.g[0] * dx[1] + r.g[1] * dx[2]));
      }
    }
  }
  for (TubeRow& r : tube_rows_) {
    const Section& z = sections_[r.section];
    finish(r, z.de - times_step(r, z.dh, &dy_[r.section * X]));
  }
  const double p = 1.0 / most_s, q = 1.0 / most_l;
  return {p, q, gap + p * by_s + q * by_l + p * q * by_both};
}

//! Primal-dual interior point method with a predictor and a corrector. All iterates are feasible.
template <size_t N>
bool WaypointsExact::solve_program(double radius, bool again) {
  build_program(radius, again);
  if (again) {
    if (!restart_program()) {
      again = false;
      start_program(radius);
    }
  } else {
    start_program(radius);
  }
  const double count =
      static_cast<double>(rows_.size() + state_rows_.size() + tube_rows_.size() + 3 * S);
  double gap = 0.0;
  for_each_slack([&](Slack& r) {
    r.inv = 1.0 / r.s;
    gap += r.s * r.l;
  });
  bool done = false;
  for (int it = 0; it < (again ? kMaxRestarted : kMaxIterations); ++it) {
    double gain = penalty_ * cur_.violation;
    for (const Section& z : sections_) gain -= z.h + penalty_ * z.e;
    if (it > 0 && gap < std::max(1e-9 * cur_.duration, kGap * gain)) {
      done = true;
      break;
    }
    assemble();
    if (use_chains()) {
      factorize_chains();
    } else {
      factorize_blocks<N>();
    }
    Step step = newton_step<N, false>(gap, 0.0);
    const double target = std::pow(std::clamp(step.gap / gap, 0.0, 1.0), 3) * gap / count;
    step = newton_step<N, true>(gap, target);
    double sum = step.primal + step.dual;  // not finite if one of its parts is not
    for (size_t i = X; i < S * X; ++i) sum += dy_[i];
    for (const Section& z : sections_) sum += z.dh + z.de;
    if (!std::isfinite(sum)) {
      done = gap < 1e-5 * cur_.duration * std::min(1.0, radius);
      break;
    }
    const double primal = std::min(1.0, 0.99 * step.primal), dual = std::min(1.0, 0.99 * step.dual);
    for (size_t i = X; i < S * X; ++i) y_[i] += primal * dy_[i];
    for (Section& z : sections_) {
      z.h += primal * z.dh;
      z.e += primal * z.de;
    }
    gap = 0.0;
    for_each_slack([&](Slack& r) {
      r.s += primal * r.ds;
      r.l += dual * r.dl;
      r.inv = 1.0 / r.s;
      gap += r.s * r.l;
    });
  }
  for (const Row& r : rows_)
    if (std::isfinite(r.l) && r.l >= 0.0) *r.lambda = r.l;
  // A start that is too close to the limits of the program can need many tiny steps
  return done || (again && solve_program<N>(radius, false));
}

bool WaypointsExact::run_program(double radius, bool again) {
  normals_.resize(S * D);
  rhs_.resize((S + 1) * X);
  dy_.assign((S + 1) * X, 0.0);
  if (use_chains()) {
    links_.resize(S * D);
    coupling_.resize(S * D * 4 * S);
    section_rhs_.resize(2 * S);
    return solve_program<0>(radius, again);
  }
  diag_.resize((S + 1) * X * X);
  off_.resize(S * X * X);
  coupling_.resize(S * 4 * X);
  switch (D) {
    case 1:
      return solve_program<2>(radius, again);
    case 2:
      return solve_program<4>(radius, again);
    case 3:
      return solve_program<6>(radius, again);
    case 4:
      return solve_program<8>(radius, again);
    case 5:
      return solve_program<10>(radius, again);
    case 6:
      return solve_program<12>(radius, again);
    case 7:
      return solve_program<14>(radius, again);
    case 8:
      return solve_program<16>(radius, again);
    default:
      return solve_program<0>(radius, again);
  }
}

//! Trial point of the last program
/*!
 * In short sections, a small change of the speed is large compared to what the jerk limit allows
 * within the section. A straight step does not keep v * h, so it would violate the constraints
 * unless it is tiny. So the step is curved: to first order, it is the one of the program. To second
 * order, it is a motion along the same path with a factor 1 + f on the speed, where f = -dh / h.
 * With v' = (1 + f) v, the acceleration is a' = (1 + f)^2 a + (1 + f) f_t v, where f_t is the
 * derivative of f by time. The program already has its linear part.
 */
void WaypointsExact::take_step() {
  trial_.v = cur_.v;
  trial_.a = cur_.a;
  trial_.h = cur_.h;
  const auto faster = [&](size_t k) { return -sections_[k].h / cur_.h[k]; };
  for (size_t k = 0; k < S; ++k) {
    trial_.h[k] /= 1.0 + faster(k);
  }
  for (size_t k = 1; k < S; ++k) {
    const double l = cur_.h[k - 1], r = cur_.h[k], before = faster(k - 1), after = faster(k);
    const double f = (before * r + after * l) / (l + r), f_t = 2.0 * (after - before) / (l + r);
    for (size_t d = 0; d < D; ++d) {
      const size_t u = k * D + d;
      trial_.v[u] += y_[k * X + 2 * d] * scale_[k * X + 2 * d];
      trial_.a[u] +=
          y_[k * X + 2 * d + 1] * scale_[k * X + 2 * d + 1] + f * (f * cur_.a[u] + f_t * cur_.v[u]);
    }
  }
  project(trial_);
  evaluate(trial_);
}

//! Value of a constraint at the solution of the last program, given its value at the current point
//! and its gradient by h and the states of the DoFs first..last-1 at both ends
double WaypointsExact::planned_value(size_t k, size_t first, size_t last, double value,
                                     const double* grad) const {
  value += grad[0] * sections_[k].h;
  ++grad;
  for (size_t end = k; end < k + 2; ++end) {
    for (size_t i = end * X + 2 * first; i < end * X + 2 * last; ++i) {
      value += *grad++ * y_[i] * scale_[i];
    }
  }
  return value;
}

void WaypointsExact::evaluate_cut(Cut& cut) const {
  const size_t u = cut.unit;
  const double h = cur_.h[u / D];
  const double x[5]{h, cut.x[0], cut.x[1], cut.x[2], cut.x[3]};
  Reach r[kMaxRows];
  evaluate_section(u / D, u % D, x, r);
  const Reach& c = r[cut.row];
  std::copy_n(c.grad, 5, cut.grad);
  cut.c = c.value + c.grad[1] * (cur_.v[u] - x[1]) + c.grad[2] * (cur_.a[u] - x[2]) +
          c.grad[3] * (cur_.v[u + D] - x[3]) + c.grad[4] * (cur_.a[u + D] - x[4]);
  cut.c = std::min(cut.c, cur_.c[u * R + cut.row]);
}

//! Change the states of a cut to those of the same motion in another duration
void WaypointsExact::stretch(Cut& cut, double factor) const {
  if (cut.row >= 6) return;
  constexpr double s = 1.0 - kMargin;
  const size_t k = cut.unit / D;
  const size_t d = cut.unit % D;
  const auto clamp_end = [&](size_t node, double& v, double& a) {
    v *= factor;
    a *= factor * factor;
    const size_t u = node * D + d;
    v = std::clamp(v, bounds_[u].v_min * s, bounds_[u].v_max * s);
    const auto [a_min, a_max] = acceleration_range(limits_[u - D], limits_[u], bounds_[u], v);
    a = std::clamp(a, a_min * s, a_max * s);
  };
  if (k > 0) clamp_end(k, cut.x[0], cut.x[1]);
  if (k + 1 < S) clamp_end(k + 1, cut.x[2], cut.x[3]);
}

//! Add the tangents of the constraints that the trial point violates more than planned
bool WaypointsExact::add_cuts() {
  bool added = false;
  for (size_t k = 0; k < S; ++k) {
    double worst = 0.0;
    for (size_t i = 0; i < D * R; ++i) worst = std::max(worst, trial_.c[k * D * R + i]);
    for (size_t i = 0; tube_ && i < kTubeRows; ++i)
      worst = std::max(worst, trial_.tube[k * kTubeRows + i]);
    const double planned = sections_[k].e;
    if (!(worst > planned + 1e-12 * cur_.duration)) continue;
    for (size_t i = k * kTubeRows; tube_ && i < (k + 1) * kTubeRows; ++i) {
      if (trial_.tube[i] < planned + kAdd * (worst - planned)) continue;
      const double* grad = &cur_.tube_grad[i * (1 + 2 * X)];
      tube_shift_[i] = std::max(0.0, trial_.tube[i] - planned_value(k, 0, D, cur_.tube[i], grad));
      added = true;
    }
    for (size_t u = k * D; u < (k + 1) * D; ++u) {
      for (size_t i = 2; i < R; ++i) {
        if (trial_.c[u * R + i] < planned + kAdd * (worst - planned)) continue;
        Cut cut{u, i, {trial_.v[u], trial_.a[u], trial_.v[u + D], trial_.a[u + D]}, 0.0, {}, 0.0};
        stretch(cut, trial_.h[k] / cur_.h[k]);
        evaluate_cut(cut);
        // Second-order correction: the tangent has the value of the constraint at the trial point
        cut.c += trial_.c[u * R + i] - planned_value(k, u - k * D, u - k * D + 1, cut.c, cut.grad);
        cuts_.push_back(cut);
        added = true;
      }
    }
  }
  return added;
}

//! Remove a small violation by a slower motion between states at rest. Returns whether this is
//! possible and hardly takes time.
bool WaypointsExact::slow_down() {
  if (tube_) return false;
  for (size_t d = 0; d < D; ++d)
    for (size_t u : {d, S * D + d})
      if (cur_.v[u] != 0.0 || cur_.a[u] != 0.0) return false;
  // Uniform time scaling preserves the geometric path, so it cannot fix position-limit violations.
  for (size_t k = 0; k < S; ++k)
    for (size_t d = 0; d < D; ++d)
      for (size_t i = 6; i < R; ++i)
        if (cur_.c[(k * D + d) * R + i] > kViolation * cur_.h[k]) return false;
  trial_ = cur_;
  double slower = 1.0;
  for (int it = 0; it < 4 && trial_.violation > kViolation * trial_.duration; ++it) {
    const double prev_violation = trial_.violation;
    double most = 0.0;
    for (size_t k = 0; k < S; ++k) {
      for (size_t i = k * D * R; i < (k + 1) * D * R; ++i)
        most = std::max(most, trial_.c[i] / trial_.h[k]);
    }
    slower += std::max(0.5 * most, 1e-7);
    if (slower > 1.0 + kSlower) return false;
    for (size_t k = 0; k < S; ++k) trial_.h[k] = slower * cur_.h[k];
    for (size_t u = D; u < S * D; ++u) {
      trial_.v[u] = cur_.v[u] / slower;
      trial_.a[u] = cur_.a[u] / (slower * slower);
    }
    evaluate(trial_);
    if (trial_.violation > kViolation * trial_.duration && trial_.violation >= prev_violation * 0.9)
      return false;
  }
  if (trial_.violation > kViolation * trial_.duration) return false;
  std::swap(cur_, trial_);
  return true;
}

double WaypointsExact::solve(size_t max_steps, double stay_close, double* v, double* a, double* h,
                             Start start, double rough) {
  cur_.v.assign(v, v + (S + 1) * D);
  cur_.a.assign(a, a + (S + 1) * D);
  cur_.h.assign(h, h + S);
  cuts_.clear();
  project(cur_);
  shortest_.assign(S, 0.0);
  for (size_t u = 0; u < S * D; ++u) {
    const double dp = pos_[u + D] - pos_[u];
    shortest_[u / D] =
        std::max(shortest_[u / D], dp / (dp > 0.0 ? limits_[u].v_max : limits_[u].v_min));
  }

  start_ = cur_;
  near_ = start == Start::Near ? kNearConstraints : kInf;
  penalty_ = start == Start::Solution ? kFinePenalty : kPenalty;
  converged_ = true;
  double radius = kRadius, largest = start == Start::Near ? kMaxRadiusNear : kMaxRadius;
  const int max_trials = start == Start::Near ? kMaxTrialsNear : kMaxTrials;
  int raised = 0;
  for (size_t step = 0; step < max_steps + kLastSteps; ++step) {
    if (step == max_steps) {
      if (cur_.violation <= kViolation * cur_.duration) break;
      converged_ = false;
      ++raised;
      penalty_ *= kMorePenalty;
    }
    set_scales();
    units_ = cur_.h;
    if (tube_ && step == 0) set_turn_times();
    evaluate(cur_);  // in the units of the new durations
    anchor_cost_ = stay_close * cur_.duration;
    anchor_.resize((S + 1) * X);
    for (size_t k = 1; k < S; ++k) {
      for (size_t d = 0; d < D; ++d) {
        const double sv = scale_[k * X + 2 * d];
        const double sa = scale_[k * X + 2 * d + 1];
        anchor_[k * X + 2 * d] = sv > 0.0 ? (start_.v[k * D + d] - cur_.v[k * D + d]) / sv : 0.0;
        anchor_[k * X + 2 * d + 1] =
            sa > 0.0 ? (start_.a[k * D + d] - cur_.a[k * D + d]) / sa : 0.0;
      }
    }
    cuts_.erase(
        std::remove_if(cuts_.begin(), cuts_.end(), [](const Cut& c) { return c.lambda < kDrop; }),
        cuts_.end());
    for (Cut& c : cuts_) evaluate_cut(c);
    tube_shift_.assign(tube_ ? S * kTubeRows : 0, 0.0);
    const double before = merit(cur_);
    double predicted = 0.0;
    bool solved = false;
    for (int trials = 0; trials < max_trials; ++trials) {
      if (!run_program(radius, trials > 0 && !tube_)) break;
      solved = true;
      take_step();
      if (trials == 0) {
        predicted = penalty_ * cur_.violation;
        for (const Section& z : sections_) predicted -= z.h + penalty_ * z.e;
      }
      const bool good = before - merit(trial_) > kGood * predicted;
      const bool more = !good && add_cuts();
      if (trials == 0 || merit(trial_) < merit(best_)) std::swap(best_, trial_);
      if (!more) break;
    }
    if (!solved) {  // no solution of the program
      cuts_.clear();
      radius *= 0.25;
      if (radius < 1e-9) break;
      continue;
    }
    const double ratio = (before - merit(best_)) / std::max(predicted, 1e-300);
    const bool improved = merit(best_) < before;
    if (improved) {
      std::swap(cur_, best_);
      for (Cut& c : cuts_) stretch(c, best_.h[c.unit / D] / cur_.h[c.unit / D]);
    }
    const double tolerance = (rough > 0.0 ? rough : kTolerance) * cur_.duration;
    if (raised > 0 && cur_.violation <= kViolation * cur_.duration) break;
    if (predicted < tolerance ||
        (before - merit(cur_) < tolerance && (ratio > 0.25 || radius < 1e-4))) {
      if (rough > 0.0 || slow_down()) break;
      if (cur_.violation <= kViolation * cur_.duration || ++raised > kMaxRaised) break;
      // Either the violation is worth its penalty, or only the last digits are missing
      penalty_ *= kMorePenalty;
      radius = std::clamp(radius, 0.01, kLastRadius);
      continue;
    }
    if (ratio < 0.25) {
      radius *= 0.25;
    } else if (ratio > 0.75) {
      radius = std::min(2.0 * radius, largest);
    }
  }
  std::copy_n(&cur_.v[D], (S - 1) * D, v + D);
  std::copy_n(&cur_.a[D], (S - 1) * D, a + D);
  std::copy_n(cur_.h.begin(), S, h);
  return cur_.violation < std::max(rough, kMaxViolation) * cur_.duration ? cur_.duration : kInf;
}

}  // namespace vegam::detail::zuegig
