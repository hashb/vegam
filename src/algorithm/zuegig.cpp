#include "algorithm/zuegig_internal.hpp"

#include <vegam/geometric_path/piecewise_poly_path.hpp>
#include <vegam/parameterizer/cubic_spline.hpp>
#include <vegam/parameterizer/stationary.hpp>

#include "algorithm/zuegig/calculator_waypoints.hpp"
#include "algorithm/zuegig/profile.hpp"
#include "algorithm/zuegig/utils.hpp"
#include "cycle_quantize.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vegam {
namespace detail {
namespace {

using Eigen::Index;

constexpr value_type kDurationTolerance = 1e-9;
// States at the ends below this fraction of the limits are rounding errors of a state at rest
constexpr value_type kRestTolerance = 1e-9;
// Allowed violation of the position bounds by the states at the ends, relative to the bounds but
// at least to 1. The solver accepts as much in between, so states of an earlier trajectory can
// have it.
constexpr value_type kBoundTolerance = 1e-7;

value_type quantizedDuration(value_type base, value_type cycle_time) {
  if (!(cycle_time > 0)) return base;
  const value_type steps = base / cycle_time;
  if (!std::isfinite(steps))
    throw std::invalid_argument("The cycle time is too small for the trajectory duration.");
  return quantizeCycleSteps(steps).steps * cycle_time;
}

void validateOptions(const ZuegigOptions& options) {
  if (options.smoothing_steps < 0)
    throw std::invalid_argument("Invalid zuegig options: smoothing_steps must be >= 0.");
  if (std::isnan(options.max_path_deviation) || options.max_path_deviation < 0)
    throw std::invalid_argument("Invalid zuegig options: max_path_deviation must be non-negative.");
  if (!std::isfinite(options.duplicate_tolerance) || options.duplicate_tolerance < 0)
    throw std::invalid_argument(
        "Invalid zuegig options: duplicate_tolerance must be finite and non-negative.");
  if (!std::isfinite(options.duration) || options.duration < 0)
    throw std::invalid_argument("The target duration must be finite and not negative.");
  if (!std::isfinite(options.cycle_time) || options.cycle_time < 0)
    throw std::invalid_argument("The cycle time must be finite and not negative.");
  if ((options.lower_bound.size() > 0 && options.lower_bound.hasNaN()) ||
      (options.upper_bound.size() > 0 && options.upper_bound.hasNaN()))
    throw std::invalid_argument("Invalid zuegig options: position bounds must not contain NaN.");
  if (options.lower_bound.size() > 0 && options.upper_bound.size() > 0) {
    if (options.lower_bound.size() != options.upper_bound.size())
      throw std::invalid_argument(
          "Invalid zuegig options: lower_bound and upper_bound sizes must match.");
    if ((options.lower_bound.array() > options.upper_bound.array()).any())
      throw std::invalid_argument(
          "Invalid zuegig options: lower_bound must not exceed upper_bound.");
  }
}

void validateInputs(const Vectors& waypoints, const Vectors& v_min, const Vectors& v_max,
                    const Vectors& a_min, const Vectors& a_max, const Vectors& jerk,
                    const JointState& start, const JointState& end, const ZuegigOptions& options) {
  if (waypoints.size() < 2) throw std::invalid_argument("Need at least two nonempty poses.");
  const std::size_t S = waypoints.size() - 1;
  if (v_min.size() != S || v_max.size() != S || a_min.size() != S || a_max.size() != S ||
      jerk.size() != S)
    throw std::invalid_argument("Expected one limit vector per waypoint segment.");
  const Index dof = v_max.front().size();
  if (dof == 0) throw std::invalid_argument("Need at least two nonempty poses.");
  for (std::size_t k = 0; k < S; ++k) {
    for (const auto* limit : {&v_min[k], &v_max[k], &a_min[k], &a_max[k], &jerk[k]})
      if (limit->size() != dof || !limit->allFinite())
        throw std::invalid_argument("Expected a finite limit per joint.");
    if (v_min[k].maxCoeff() >= 0 || v_max[k].minCoeff() <= 0 || a_min[k].maxCoeff() >= 0 ||
        a_max[k].minCoeff() <= 0 || jerk[k].minCoeff() <= 0)
      throw std::invalid_argument(
          "Expected v_min < 0 < v_max, a_min < 0 < a_max, and jerk > 0 per joint.");
  }
  for (const auto& q : waypoints)
    if (q.size() != dof || !q.allFinite()) throw std::invalid_argument("Invalid waypoint.");
  for (const auto* state : {&start, &end})
    for (const auto* x : {&state->velocity, &state->acceleration})
      if (x->size() > 0 && (x->size() != dof || !x->allFinite()))
        throw std::invalid_argument(std::string("The velocity and acceleration of the ") +
                                    (state == &start ? "start" : "end") +
                                    " state must be empty or have one finite value per joint.");
  if (options.lower_bound.size() > 0 && options.lower_bound.size() != dof)
    throw std::invalid_argument("lower_bound must be empty or have size dof.");
  if (options.upper_bound.size() > 0 && options.upper_bound.size() != dof)
    throw std::invalid_argument("upper_bound must be empty or have size dof.");
  if (options.lower_bound.size() > 0 || options.upper_bound.size() > 0) {
    value_type motion_extent = 0;
    for (Index d = 0; d < dof; ++d) {
      value_type lowest = waypoints[0][d], highest = waypoints[0][d];
      for (std::size_t i = 1; i <= S; ++i) {
        lowest = std::min(lowest, waypoints[i][d]);
        highest = std::max(highest, waypoints[i][d]);
      }
      motion_extent = std::max(motion_extent, highest - lowest);
    }
    const value_type length_unit =
        motion_extent > 0 && std::isfinite(motion_extent)
            ? std::ldexp(value_type(1), std::clamp(std::ilogb(motion_extent), -100, 100))
            : value_type(1);
    for (Index d = 0; d < dof; ++d) {
      const value_type lo = options.lower_bound.size() > 0 ? options.lower_bound[d] : -infty;
      const value_type hi = options.upper_bound.size() > 0 ? options.upper_bound[d] : infty;
      if (!(lo <= hi) || lo == infty || hi == -infty)
        throw std::invalid_argument("Position bounds must define a non-empty interval.");
      const value_type p0 = waypoints[0][d];
      const value_type dlo = std::isfinite(lo) ? std::abs(lo - p0) : value_type(0);
      const value_type dhi = std::isfinite(hi) ? std::abs(hi - p0) : value_type(0);
      const value_type scale = std::max({
          length_unit,
          std::isfinite(dlo) ? dlo : value_type(0),
          std::isfinite(dhi) ? dhi : value_type(0),
      });
      for (std::size_t i = 0; i <= S; ++i) {
        const bool given =
            (i == 0 && start.position.size() > 0) || (i == S && end.position.size() > 0);
        const value_type tol = given ? kBoundTolerance * scale : 0;
        if (waypoints[i][d] < lo - tol || waypoints[i][d] > hi + tol) {
          std::ostringstream msg;
          msg << (given ? (i == 0 ? "The start state" : "The end state")
                        : "Waypoint " + std::to_string(i))
              << " lies outside position bounds: joint " << d << " is at " << waypoints[i][d]
              << ", the bounds are " << lo << " and " << hi << ".";
          throw std::invalid_argument(msg.str());
        }
      }
    }
  }
}

// State for the solver, empty at rest. The limits are those of the adjacent section.
zuegig::WaypointsState solverState(const JointState& state, const Vector& v_min,
                                   const Vector& v_max, const Vector& a_min, const Vector& a_max) {
  zuegig::WaypointsState result;
  const Index dof = v_max.size();
  const Vector v = state.velocity.size() > 0 ? state.velocity : Vector(Vector::Zero(dof));
  const Vector a = state.acceleration.size() > 0 ? state.acceleration : Vector(Vector::Zero(dof));
  const auto at_rest = [](const Vector& x, const Vector& lo, const Vector& hi) {
    return (x.array() <= kRestTolerance * hi.array()).all() &&
           (x.array() >= kRestTolerance * lo.array()).all();
  };
  if (at_rest(v, v_min, v_max) && at_rest(a, a_min, a_max)) return result;
  result.v.assign(v.data(), v.data() + dof);
  result.a.assign(a.data(), a.data() + dof);
  return result;
}

std::string describe(const zuegig::EndStateViolation& violation, double length, double unit) {
  using Kind = zuegig::EndStateViolation::Kind;
  const bool is_acceleration = violation.kind == Kind::Acceleration;
  const double scale = length / (is_acceleration ? unit * unit : unit);
  std::ostringstream msg;
  msg << "The " << (violation.at_end ? "end" : "start") << " state is outside the limits: ";
  if (violation.kind == Kind::VelocityPeak) {
    msg << "the velocity of joint " << violation.dof
        << (violation.at_end ? " must have been " : " will reach ") << violation.value * scale
        << (violation.at_end ? " before its acceleration" : " until its acceleration is zero");
    if (violation.at_end) msg << " at the jerk limit";
  } else {
    msg << "the " << (is_acceleration ? "acceleration" : "velocity") << " of joint "
        << violation.dof << " is " << violation.value * scale;
  }
  msg << ", the limit is " << violation.limit * scale << ".";
  return msg.str();
}

PlanResult makeStationaryResult(const Vectors& waypoints, const ZuegigOptions& options) {
  auto path =
      PiecewisePolyPath::cubicSpline(waypoints, {}, {BoundaryCond::Clamped, BoundaryCond::Clamped});
  const value_type stationary_dur =
      options.duration > 0 ? quantizedDuration(options.duration, options.cycle_time) : 0.0;
  PlanResult result;
  result.trajectory = std::make_shared<parameterizer::Stationary>(path, stationary_dur);
  result.data.status = ReturnCode::OK;
  result.data.stationary = true;
  result.data.minimum_duration = 0.0;
  result.data.limits_satisfied = false;
  result.data.time_scaling = 1.0;
  return result;
}

// The solver compares positions, times, velocities and accelerations with fixed thresholds.
// Returns a length unit in which the motion has a length of the order of 1, so that the solution does
// not depend on the unit of the positions. It is a power of 2, which adds no rounding errors.
double characteristicLengthUnit(const zuegig::WaypointsProblem& problem) {
  const std::size_t D = problem.num_dofs;
  double extent = 0.0;
  const auto moving_extent = [](double v, double a, const zuegig::WaypointsSectionLimits& l,
                                bool at_start) {
    double brake = at_start ? (v > 0.0 ? -l.a_min : l.a_max) : (v > 0.0 ? l.a_max : -l.a_min);
    if (!(brake > 0.0)) brake = std::max(l.a_max, -l.a_min);
    double dist = brake > 0.0 ? 0.5 * v * v / brake : 0.0;
    if (l.j_max > 0.0 && std::isfinite(l.j_max)) {
      const double abs_a = std::abs(a);
      const double tj = abs_a / l.j_max;
      dist = std::max({dist, abs_a * tj * tj, std::abs(v) * tj});
    }
    return dist;
  };
  for (std::size_t d = 0; d < D; ++d) {
    double lowest = infty, highest = -infty;
    for (std::size_t i = d; i < problem.positions.size(); i += D) {
      lowest = std::min(lowest, problem.positions[i]);
      highest = std::max(highest, problem.positions[i]);
    }
    extent = std::max(extent, highest - lowest);
    // A moving state needs some way to stop
    if (!problem.start.v.empty()) {
      const double a = problem.start.a.empty() ? 0.0 : problem.start.a[d];
      extent = std::max(extent, moving_extent(problem.start.v[d], a, problem.limits[d], true));
    }
    if (!problem.end.v.empty()) {
      const double a = problem.end.a.empty() ? 0.0 : problem.end.a[d];
      extent = std::max(
          extent,
          moving_extent(problem.end.v[d], a, problem.limits[problem.limits.size() - D + d], false));
    }
  }
  if (extent > 0.0 && !std::isfinite(extent)) return std::ldexp(1.0, 100);
  const int exponent = extent > 0.0 && std::isfinite(extent) ? std::ilogb(extent) : 0;
  return std::ldexp(1.0, std::clamp(exponent, -100, 100));
}

// Returns a time unit, in seconds, in which the limits are of the order of 1.
double characteristicTimeUnit(const zuegig::WaypointsProblem& problem, double length) {
  const std::size_t D = problem.num_dofs, S = problem.limits.size() / D;
  const bool moving_ends = !problem.start.v.empty() || !problem.end.v.empty();
  double log_sum = 0.0, weight = 0.0;
  for (std::size_t d = 0; d < D; ++d) {
    bool moves = moving_ends;
    double v = 0.0, a = 0.0, j = 0.0;
    for (std::size_t k = 0; k < S; ++k) {
      const auto& lim = problem.limits[k * D + d];
      moves = moves || problem.positions[(k + 1) * D + d] != problem.positions[k * D + d];
      v = std::max({v, lim.v_max, -lim.v_min});
      a = std::max({a, lim.a_max, -lim.a_min});
      j = std::max(j, lim.j_max);
    }
    if (!moves) continue;
    // Time to move by 1 from rest to rest if only the tightest of the limits applied. Limits
    // that are too high to matter have no effect, and slow joints count for more.
    const double time = std::max({1.0 / v, 2.0 / std::sqrt(a), std::cbrt(32.0 / j)});
    if (std::isfinite(time) && time > 0.0) {
      log_sum += time * std::log(time);
      weight += time;
    }
  }
  const double kLogMin = std::log(std::numeric_limits<double>::min()) + 1.0;
  const double kLogMax = std::log(std::numeric_limits<double>::max()) - 1.0;
  // Keep unit^p, 1/unit^p, length/unit^p, and every scaled finite nonzero limit/state normal
  double log_lo = kLogMin / 3.0;
  double log_hi = kLogMax / 3.0;
  const auto constrain = [&](double x, double power) {
    const double ax = std::abs(x);
    if (ax > 0.0 && std::isfinite(ax)) {
      const double lx = std::log(ax);
      log_lo = std::max(log_lo, (kLogMin - lx) / power);
      log_hi = std::min(log_hi, (kLogMax - lx) / power);
    }
  };
  if (length > 0.0 && std::isfinite(length)) {
    const double ll = std::log(length);
    for (double power : {1.0, 2.0, 3.0}) {
      log_lo = std::max(log_lo, (ll - kLogMax) / power);
      log_hi = std::min(log_hi, (ll - kLogMin) / power);
    }
  }
  for (const auto& lim : problem.limits) {
    constrain(lim.v_min, 1.0);
    constrain(lim.v_max, 1.0);
    constrain(lim.a_min, 2.0);
    constrain(lim.a_max, 2.0);
    constrain(lim.j_max, 3.0);
  }
  for (const auto* state : {&problem.start, &problem.end}) {
    for (double v : state->v) constrain(v, 1.0);
    for (double a : state->a) constrain(a, 2.0);
  }
  double log_u = weight > 0.0 ? log_sum / weight : 0.0;
  log_u = log_lo <= log_hi ? std::clamp(log_u, log_lo, log_hi) : 0.0;
  const double unit = std::exp(log_u);
  // The jerk limits are scaled by its cube
  const double cube = unit * unit * unit;
  const double inv_cube = length / cube;
  return std::isnormal(cube) && std::isnormal(1.0 / cube) && std::isnormal(inv_cube) ? unit : 1.0;
}

// Expresses the problem in the given length unit, with the first waypoint as the origin. Far from the
// origin, rounding errors would be large compared to a short motion.
void scaleLengths(zuegig::WaypointsProblem& problem, double unit) {
  const std::size_t D = problem.num_dofs;
  const std::vector<double> origin(problem.positions.begin(),
                                   problem.positions.begin() + static_cast<std::ptrdiff_t>(D));
  for (std::size_t i = 0; i < problem.positions.size(); ++i)
    problem.positions[i] = (problem.positions[i] - origin[i % D]) / unit;
  for (auto* state : {&problem.start, &problem.end}) {
    for (double& v : state->v) v /= unit;
    for (double& a : state->a) a /= unit;
  }
  for (std::size_t i = 0; i < problem.limits.size(); ++i) {
    auto& lim = problem.limits[i];
    for (double* value : {&lim.v_min, &lim.v_max, &lim.a_min, &lim.a_max, &lim.j_max})
      *value /= unit;
    for (double* value : {&lim.p_min, &lim.p_max}) *value = (*value - origin[i % D]) / unit;
  }
  problem.max_path_deviation /= unit;
  problem.duplicate_tolerance /= unit;
}

// Expresses the limits and the states at the ends in a time unit of `unit` seconds
void scaleProblem(zuegig::WaypointsProblem& problem, double unit) {
  for (auto* state : {&problem.start, &problem.end}) {
    for (double& v : state->v) v *= unit;
    for (double& a : state->a) a *= unit * unit;
  }
  for (auto& lim : problem.limits) {
    lim.v_min *= unit;
    lim.v_max *= unit;
    lim.a_min *= unit * unit;
    lim.a_max *= unit * unit;
    lim.j_max *= unit * unit * unit;
  }
}

// Converts a solution of scaleLengths() and scaleProblem() back
void unscaleSolution(zuegig::WaypointsSolution& solution, const Vector& origin, double length,
                     double unit) {
  const std::size_t D = static_cast<std::size_t>(origin.size());
  const double v_scale = length / unit;
  const double a_scale = v_scale / unit;
  const double j_scale = a_scale / unit;
  for (double& t : solution.cumulative_times) t *= unit;
  for (std::size_t i = 0; i < solution.profiles.size(); ++i) {
    auto& prof = solution.profiles[i];
    const double p0 = origin[static_cast<Index>(i % D)];
    for (double& t : prof.t) t *= unit;
    for (double& t : prof.t_sum) t *= unit;
    for (double& p : prof.p) p = p0 + p * length;
    for (double& v : prof.v)
      if (v != 0.0) v *= v_scale;
    for (double& a : prof.a)
      if (a != 0.0) a *= a_scale;
    for (double& j : prof.j)
      if (j != 0.0) j *= j_scale;
    prof.pf = p0 + prof.pf * length;
    if (prof.vf != 0.0) prof.vf *= v_scale;
    if (prof.af != 0.0) prof.af *= a_scale;
  }
}

void evalActivePhaseAt(const zuegig::Profile& prof, double tau_mid, double& phase_start,
                       double& p_ph, double& v_ph, double& a_ph, double& j_ph) {
  if (tau_mid >= prof.t_sum.back()) {
    phase_start = prof.t_sum.back();
    p_ph = prof.p.back();
    v_ph = prof.v.back();
    a_ph = prof.a.back();
    j_ph = 0.0;
    return;
  }

  const auto it = std::upper_bound(prof.t_sum.begin(), prof.t_sum.end(), tau_mid);
  const std::size_t idx = static_cast<std::size_t>(it - prof.t_sum.begin());
  phase_start = idx > 0 ? prof.t_sum[idx - 1] : 0.0;
  p_ph = prof.p[idx];
  v_ph = prof.v[idx];
  a_ph = prof.a[idx];
  j_ph = prof.j[idx];
}

PlanResult convertTrajectory(const zuegig::WaypointsSolution& solution, const Vectors& waypoints,
                             Index dof, const ZuegigOptions& options) {
  const std::size_t num_sections = solution.sections.size();
  const std::size_t D = static_cast<std::size_t>(dof);

  std::vector<double> knots;
  knots.reserve(num_sections * 8 + 1);
  knots.push_back(0.0);

  Matrices coeffs;
  coeffs.reserve(num_sections * 8);

  // Duplicate waypoints share the knot of the last moving section before them
  std::vector<std::size_t> wp_knot_idx(waypoints.size(), 0);
  std::vector<double> local_switches;
  std::vector<double> local_clean;

  for (std::size_t k = 0; k < num_sections; ++k) {
    const double t_start = knots.back();
    const double t_end = solution.cumulative_times[k];
    const double sec_dur = t_end - t_start;
    if (!(sec_dur > 0.0)) continue;

    local_switches.clear();
    local_switches.push_back(0.0);
    local_switches.push_back(sec_dur);
    for (std::size_t d = 0; d < D; ++d) {
      for (const double ts : solution.profiles[k * D + d].t_sum) {
        if (ts > 0.0 && ts < sec_dur) local_switches.push_back(ts);
      }
    }
    std::sort(local_switches.begin(), local_switches.end());

    const double merge_tol = 1e-13 * t_end;
    local_clean.clear();
    local_clean.push_back(0.0);
    for (double ts : local_switches) {
      if (ts > local_clean.back() + merge_tol && ts < sec_dur - merge_tol)
        local_clean.push_back(ts);
    }
    local_clean.push_back(sec_dur);

    for (std::size_t m = 0; m + 1 < local_clean.size(); ++m) {
      const double t_next = (m + 2 == local_clean.size()) ? t_end : (t_start + local_clean[m + 1]);
      if (!(t_next > knots.back())) continue;
      const double tau0 = knots.back() - t_start;
      const double tau1 = t_next - t_start;
      const double tau_mid = 0.5 * (tau0 + tau1);

      Matrix seg(4, dof);
      for (std::size_t d = 0; d < D; ++d) {
        double phase_start = 0.0, p_ph = 0.0, v_ph = 0.0, a_ph = 0.0, j_ph = 0.0;
        evalActivePhaseAt(solution.profiles[k * D + d], tau_mid, phase_start, p_ph, v_ph, a_ph,
                          j_ph);
        const auto [p0, v0, a0] = zuegig::integrate(tau0 - phase_start, p_ph, v_ph, a_ph, j_ph);
        seg.col(static_cast<Index>(d)) << j_ph / 6.0, a0 / 2.0, v0, p0;
      }
      coeffs.push_back(std::move(seg));
      knots.push_back(t_next);
    }
    std::fill(wp_knot_idx.begin() + static_cast<std::ptrdiff_t>(solution.sections[k]) + 1,
              wp_knot_idx.end(), knots.size() - 1);
  }

  if (knots.size() < 2) return makeStationaryResult(waypoints, options);

  for (std::size_t i = 0; i < knots.size(); ++i) {
    if (!std::isfinite(knots[i]) || (i > 0 && !(knots[i] > knots[i - 1])))
      throw std::runtime_error("Waypoint times cannot be represented.");
  }

  const value_type optimal = knots.back();
  Vector wp_s(static_cast<Index>(waypoints.size()));
  for (std::size_t i = 0; i < waypoints.size(); ++i)
    wp_s[static_cast<Index>(i)] = knots[wp_knot_idx[i]];

  auto path = std::make_shared<PiecewisePolyPath>(coeffs, std::move(knots), wp_s);

  PlanResult result;
  result.data.stationary = false;
  result.data.minimum_duration = optimal;
  result.data.limits_satisfied = false;
  result.data.time_scaling = 1.0;

  if (options.duration > 0 && options.duration < optimal * (1 - kDurationTolerance)) {
    auto traj = std::make_shared<parameterizer::CubicSpline>(path);
    std::ostringstream msg;
    msg << "The target duration (" << options.duration
        << ") is shorter than the time-optimal duration (" << optimal << ").";
    result.trajectory = nullptr;
    result.best_attempt = traj;
    result.data.status = ReturnCode::ERR_TARGET_DURATION;
    result.data.gridpoints = traj->gridpoints();
    result.data.message = msg.str();
    return result;
  }

  const value_type base = options.duration > 0 ? std::max(optimal, options.duration) : optimal;
  const value_type target =
      options.cycle_time > 0 ? quantizedDuration(base, options.cycle_time) : base;
  auto traj = std::make_shared<parameterizer::CubicSpline>(path, target > optimal ? target : 0.0);
  result.trajectory = traj;
  result.data.status = ReturnCode::OK;
  result.data.gridpoints = traj->gridpoints();
  return result;
}

}  // namespace

PlanResult solveZuegig(const Vectors& waypoints, const Vectors& v_min, const Vectors& v_max,
                       const Vectors& a_min, const Vectors& a_max, const Vectors& jerk,
                       const JointState& start, const JointState& end,
                       const ZuegigOptions& options) {
  validateOptions(options);
  validateInputs(waypoints, v_min, v_max, a_min, a_max, jerk, start, end, options);

  const Index dof = v_max.front().size();
  const std::size_t D = static_cast<std::size_t>(dof);

  const bool has_lower = options.lower_bound.size() > 0;
  const bool has_upper = options.upper_bound.size() > 0;

  zuegig::WaypointsProblem problem;
  problem.num_dofs = D;
  problem.has_pos_limits = has_lower || has_upper;
  problem.max_path_deviation = options.max_path_deviation;
  problem.duplicate_tolerance = options.duplicate_tolerance;
  problem.smoothing_steps = static_cast<std::size_t>(options.smoothing_steps);
  problem.positions.reserve(waypoints.size() * D);
  for (const Vector& q : waypoints)
    problem.positions.insert(problem.positions.end(), q.data(), q.data() + dof);
  problem.limits.reserve((waypoints.size() - 1) * D);
  for (std::size_t k = 0; k + 1 < waypoints.size(); ++k) {
    for (Index j = 0; j < dof; ++j)
      problem.limits.push_back({v_min[k][j], v_max[k][j], a_min[k][j], a_max[k][j], jerk[k][j],
                                has_lower ? options.lower_bound[j] : -infty,
                                has_upper ? options.upper_bound[j] : infty});
  }

  problem.start = solverState(start, v_min.front(), v_max.front(), a_min.front(), a_max.front());
  problem.end = solverState(end, v_min.back(), v_max.back(), a_min.back(), a_max.back());
  const bool moving_ends = !problem.start.v.empty() || !problem.end.v.empty();
  if (moving_ends && (options.duration > 0 || options.cycle_time > 0))
    throw std::invalid_argument(
        "duration and cycle_time require a motion that starts and ends at rest.");

  const double length = characteristicLengthUnit(problem);
  scaleLengths(problem, length);
  const double unit = characteristicTimeUnit(problem, length);
  scaleProblem(problem, unit);
  zuegig::WaypointsSolution solution = zuegig::solve_waypoints(problem);
  if (solution.violation) throw std::invalid_argument(describe(*solution.violation, length, unit));
  if (moving_ends && solution.status == zuegig::Result::Working && solution.sections.empty())
    throw std::invalid_argument(
        "The start and end states are the same and moving, so there is no motion to plan.");
  if (solution.status != zuegig::Result::Working) {
    if (solution.status == zuegig::Result::ErrorPositionalLimits)
      throw std::runtime_error(
          "Zuegig solver failed to satisfy position or path deviation limits.");
    throw std::runtime_error("Zuegig solver failed with status " +
                             std::to_string(static_cast<int>(solution.status)) + ".");
  }
  unscaleSolution(solution, waypoints.front(), length, unit);
  return convertTrajectory(solution, waypoints, dof, options);
}

}  // namespace detail
}  // namespace vegam
