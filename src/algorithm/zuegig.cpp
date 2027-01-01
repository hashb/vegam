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

value_type quantizedDuration(value_type base, value_type cycle_time) {
  if (!(cycle_time > 0)) return base;
  const value_type steps = base / cycle_time;
  if (!std::isfinite(steps))
    throw std::invalid_argument("The cycle time is too small for the trajectory duration.");
  return quantizeCycleSteps(steps).steps * cycle_time;
}

void validateOptions(const ZuegigOptions& options) {
  if (options.global_steps < 0 || options.local_steps < 0 || options.smoothing_steps < 0)
    throw std::invalid_argument("Invalid zuegig options: step counts must be >= 0.");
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
                    const ZuegigOptions& options) {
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
  if (options.lower_bound.size() > 0 && options.lower_bound.size() != dof)
    throw std::invalid_argument("lower_bound must be empty or have size dof.");
  if (options.upper_bound.size() > 0 && options.upper_bound.size() != dof)
    throw std::invalid_argument("upper_bound must be empty or have size dof.");
  if (options.lower_bound.size() > 0 || options.upper_bound.size() > 0) {
    for (Index d = 0; d < dof; ++d) {
      const value_type lo = options.lower_bound.size() > 0 ? options.lower_bound[d] : -infty;
      const value_type hi = options.upper_bound.size() > 0 ? options.upper_bound[d] : infty;
      if (!(lo <= hi) || lo == infty || hi == -infty)
        throw std::invalid_argument("Position bounds must define a non-empty interval.");
      for (const auto& q : waypoints) {
        if (q[d] < lo || q[d] > hi)
          throw std::invalid_argument("Waypoint lies outside position bounds.");
      }
    }
  }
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
  result.data.limits_satisfied = true;
  result.data.time_scaling = 1.0;
  return result;
}

// The solver compares times, velocities and accelerations with fixed thresholds.
// Returns a time unit, in seconds, in which the limits are of the order of 1, so that
// the solution does not depend on their scale.
double characteristicTimeUnit(const zuegig::detail::WaypointsProblem& problem) {
  const std::size_t D = problem.num_dofs, S = problem.limits.size() / D;
  double log_sum = 0.0, weight = 0.0;
  for (std::size_t d = 0; d < D; ++d) {
    bool moves = false;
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
    log_sum += time * std::log(time);
    weight += time;
  }
  const double unit = weight > 0.0 ? std::exp(log_sum / weight) : 1.0;
  // The jerk limits are scaled by its cube
  const double cube = unit * unit * unit;
  return std::isnormal(cube) && std::isnormal(1.0 / cube) ? unit : 1.0;
}

// Expresses the limits in a time unit of `unit` seconds
void scaleLimits(zuegig::detail::WaypointsProblem& problem, double unit) {
  for (auto& lim : problem.limits) {
    lim.v_min *= unit;
    lim.v_max *= unit;
    lim.a_min *= unit * unit;
    lim.a_max *= unit * unit;
    lim.j_max *= unit * unit * unit;
  }
}

// Converts a solution in a time unit of `unit` seconds back to seconds
void unscaleSolution(zuegig::detail::WaypointsSolution& solution, double unit) {
  for (double& t : solution.cumulative_times) t *= unit;
  for (auto& prof : solution.profiles) {
    for (double& t : prof.t) t *= unit;
    for (double& t : prof.t_sum) t *= unit;
    for (double& v : prof.v) v /= unit;
    for (double& a : prof.a) a /= unit * unit;
    for (double& j : prof.j) j /= unit * unit * unit;
    prof.vf /= unit;
    prof.af /= unit * unit;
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

PlanResult convertTrajectory(const zuegig::detail::WaypointsSolution& solution,
                             const Vectors& waypoints, Index dof, const ZuegigOptions& options) {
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

    const double merge_tol = 1e-13 * std::max(1.0, t_end);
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
  result.data.limits_satisfied = true;
  result.data.time_scaling = 1.0;

  if (options.duration > 0 && options.duration < optimal * (1 - kDurationTolerance)) {
    auto traj = std::make_shared<parameterizer::CubicSpline>(path);
    std::ostringstream msg;
    msg << "The target duration (" << options.duration
        << ") is shorter than the time-optimal duration (" << optimal << ").";
    result.trajectory = traj;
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
                       const ZuegigOptions& options) {
  validateOptions(options);
  validateInputs(waypoints, v_min, v_max, a_min, a_max, jerk, options);

  const Index dof = v_max.front().size();
  const std::size_t D = static_cast<std::size_t>(dof);

  const bool has_lower = options.lower_bound.size() > 0;
  const bool has_upper = options.upper_bound.size() > 0;

  zuegig::detail::WaypointsProblem problem;
  problem.num_dofs = D;
  problem.has_pos_limits = has_lower || has_upper;
  problem.max_path_deviation = options.max_path_deviation;
  problem.duplicate_tolerance = options.duplicate_tolerance;
  problem.global_steps = static_cast<std::size_t>(options.global_steps);
  problem.local_steps = static_cast<std::size_t>(options.local_steps);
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

  const double unit = characteristicTimeUnit(problem);
  scaleLimits(problem, unit);
  zuegig::detail::WaypointsSolution solution = zuegig::detail::solve_waypoints(problem);
  if (solution.status != zuegig::Result::Working) {
    if (solution.status == zuegig::Result::ErrorPositionalLimits)
      throw std::runtime_error(
          "Zuegig solver failed to satisfy position or path deviation limits.");
    throw std::runtime_error("Zuegig solver failed with status " +
                             std::to_string(static_cast<int>(solution.status)) + ".");
  }
  unscaleSolution(solution, unit);
  return convertTrajectory(solution, waypoints, dof, options);
}

}  // namespace detail
}  // namespace vegam
