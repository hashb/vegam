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

struct SolverCoreGuard {
  zuegig::detail::WaypointsSolverCore* ptr = nullptr;
  SolverCoreGuard(std::size_t dofs, std::size_t max_wp)
      : ptr(zuegig::detail::create_waypoints_solver_core(dofs, max_wp)) {}
  ~SolverCoreGuard() { zuegig::detail::destroy_waypoints_solver_core(ptr); }
  SolverCoreGuard(const SolverCoreGuard&) = delete;
  SolverCoreGuard& operator=(const SolverCoreGuard&) = delete;
};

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

void evalActivePhaseAt(const zuegig::Profile& prof, double tau_mid, double& phase_start,
                       double& p_ph, double& v_ph, double& a_ph, double& j_ph) {
  const double b_dur = prof.brake.duration;
  if (b_dur > 0.0 && tau_mid < b_dur) {
    if (tau_mid < prof.brake.t[0]) {
      phase_start = 0.0;
      p_ph = prof.brake.p[0];
      v_ph = prof.brake.v[0];
      a_ph = prof.brake.a[0];
      j_ph = prof.brake.j[0];
    } else {
      phase_start = prof.brake.t[0];
      p_ph = prof.brake.p[1];
      v_ph = prof.brake.v[1];
      a_ph = prof.brake.a[1];
      j_ph = prof.brake.j[1];
    }
    return;
  }

  const double u_mid = tau_mid - b_dur;
  if (u_mid >= prof.t_sum.back()) {
    phase_start = b_dur + prof.t_sum.back();
    p_ph = prof.p.back();
    v_ph = prof.v.back();
    a_ph = prof.a.back();
    j_ph = 0.0;
    return;
  }

  const auto it = std::upper_bound(prof.t_sum.begin(), prof.t_sum.end(), u_mid);
  const std::size_t idx = static_cast<std::size_t>(it - prof.t_sum.begin());
  phase_start = b_dur + (idx > 0 ? prof.t_sum[idx - 1] : 0.0);
  p_ph = prof.p[idx];
  v_ph = prof.v[idx];
  a_ph = prof.a[idx];
  j_ph = prof.j[idx];
}

PlanResult convertTrajectory(const zuegig::Profile* profiles, const double* cum_times,
                             double duration, const Vectors& waypoints, Index dof,
                             const ZuegigOptions& options) {
  if (!(duration > 0.0)) return makeStationaryResult(waypoints, options);
  if (!profiles || !cum_times)
    throw std::runtime_error("Zuegig solver returned null trajectory buffers.");

  const std::size_t num_sections = waypoints.size() - 1;
  const std::size_t D = static_cast<std::size_t>(dof);

  std::vector<double> knots;
  knots.reserve(num_sections * 8 + 1);
  knots.push_back(0.0);

  Matrices coeffs;
  coeffs.reserve(num_sections * 8);

  std::vector<std::size_t> wp_knot_idx(waypoints.size(), 0);
  std::vector<double> local_switches;
  std::vector<double> local_clean;

  for (std::size_t k = 0; k < num_sections; ++k) {
    const double t_start = knots.back();
    const double t_end = cum_times[k];
    if (!std::isfinite(t_end))
      throw std::runtime_error("Zuegig solver produced non-finite arrival time.");
    const double sec_dur = t_end - t_start;
    if (!(sec_dur > 0.0)) {
      wp_knot_idx[k + 1] = knots.size() - 1;
      continue;
    }

    local_switches.clear();
    local_switches.push_back(0.0);
    local_switches.push_back(sec_dur);
    for (std::size_t d = 0; d < D; ++d) {
      const auto& prof = profiles[k * D + d];
      const double b_dur = prof.brake.duration;
      if (b_dur > 0.0) {
        if (prof.brake.t[0] > 0.0 && prof.brake.t[0] < sec_dur)
          local_switches.push_back(prof.brake.t[0]);
        if (b_dur < sec_dur) local_switches.push_back(b_dur);
      }
      for (std::size_t i = 0; i < 7; ++i) {
        const double ts = b_dur + prof.t_sum[i];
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
        evalActivePhaseAt(profiles[k * D + d], tau_mid, phase_start, p_ph, v_ph, a_ph, j_ph);
        const auto [p0, v0, a0] = zuegig::integrate(tau0 - phase_start, p_ph, v_ph, a_ph, j_ph);
        seg.col(static_cast<Index>(d)) << j_ph / 6.0, a0 / 2.0, v0, p0;
      }
      coeffs.push_back(std::move(seg));
      knots.push_back(t_next);
    }
    wp_knot_idx[k + 1] = knots.size() - 1;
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
  const std::size_t N = waypoints.size() - 2;
  const std::size_t S = N + 1;

  SolverCoreGuard core(D, N);
  const zuegig::detail::WaypointsCoreBuffers buf =
      zuegig::detail::prepare_waypoints_solver_core(core.ptr, D, N);

  const bool has_lower = options.lower_bound.size() > 0;
  const bool has_upper = options.upper_bound.size() > 0;
  const bool has_pos_limits = has_lower || has_upper;
  const bool has_path_dev_limit = std::isfinite(options.max_path_deviation);

  for (std::size_t d = 0; d < D; ++d) {
    const Index j = static_cast<Index>(d);
    buf.is_enabled[d] = 1U;
    buf.p0_orig[d] = waypoints.front()[j];
    buf.v0_orig[d] = 0.0;
    buf.a0_orig[d] = 0.0;
    buf.target_v[d] = 0.0;
    buf.target_a[d] = 0.0;
  }

  for (std::size_t k = 0; k <= S; ++k) {
    for (std::size_t d = 0; d < D; ++d) buf.pos[k * D + d] = waypoints[k][static_cast<Index>(d)];
  }

  for (std::size_t k = 0; k < S; ++k) {
    buf.min_dur[k] = 0.0;
    buf.dev_lim[k] = has_path_dev_limit ? options.max_path_deviation : infty;
    for (std::size_t d = 0; d < D; ++d) {
      const Index j = static_cast<Index>(d);
      const double p_min = has_lower ? options.lower_bound[j] : -infty;
      const double p_max = has_upper ? options.upper_bound[j] : infty;
      buf.lims[k * D + d] = {v_min[k][j], v_max[k][j], a_min[k][j], a_max[k][j],
                             jerk[k][j],  p_min,       p_max};
    }
  }

  zuegig::detail::WaypointsSolveOptions opt;
  opt.num_dofs = D;
  opt.num_waypoints = N;
  opt.synchronization = zuegig::Synchronization::Time;
  opt.has_pos_limits = has_pos_limits;
  opt.has_path_dev_limit = has_path_dev_limit;
  opt.duplicate_waypoint_threshold = options.duplicate_tolerance;
  opt.number_global_steps = static_cast<std::size_t>(options.global_steps);
  opt.number_local_steps = static_cast<std::size_t>(options.local_steps);
  opt.number_smoothing_steps = static_cast<std::size_t>(options.smoothing_steps);

  bool was_interrupted = false;
  const zuegig::detail::WaypointsSolveResult res =
      zuegig::detail::run_waypoints_solver_core(core.ptr, opt, was_interrupted);

  if (res.status != zuegig::Result::Working && res.status != zuegig::Result::Finished) {
    if (res.status == zuegig::Result::ErrorPositionalLimits)
      throw std::runtime_error(
          "Zuegig solver failed to satisfy position or path deviation limits.");
    throw std::runtime_error("Zuegig solver failed with status " +
                             std::to_string(static_cast<int>(res.status)) + ".");
  }

  return convertTrajectory(res.profiles, res.cumulative_times, res.duration, waypoints, dof,
                           options);
}

}  // namespace detail
}  // namespace vegam
