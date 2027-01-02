#include "vegam/bindings/rust/ffi.rs.h"

#include <cmath>
#include <stdexcept>

namespace vegam::bindings {
namespace {
Vector toEigen(Values v) { return Eigen::Map<const Vector>(v.data(), v.size()); }

Vectors waypoints(rust::Slice<const Row> rows) {
  Vectors out;
  out.reserve(rows.size());
  for (const auto& row : rows) out.push_back(toEigen(row.values));
  return out;
}

rust::Vec<double> convert(const Vector& v) {
  rust::Vec<double> out;
  out.reserve(v.size());
  for (double x : v) out.push_back(x);
  return out;
}

Vector convert(const rust::Vec<double>& v) { return toEigen({v.data(), v.size()}); }

Values view(const Vector& v) { return {v.data(), static_cast<std::size_t>(v.size())}; }

// Convert between the option structs of vegam and of the bridge by field name, in either
// direction (default_options() and its like mirror the C++ defaults).
template <typename To, typename From>
To optionsFrom(const From& from) {
  To to{};
  to.algorithm = from.algorithm;
  to.gridpoints = convert(from.gridpoints);
  to.intervals = from.intervals;
  to.duration = from.duration;
  to.cycle_time = from.cycle_time;
  to.output = from.output;
  to.fast_mode = from.fast_mode;

  to.enforcement.enabled = from.enforcement.enabled;
  to.enforcement.max_iterations = from.enforcement.max_iterations;
  to.enforcement.tolerance = from.enforcement.tolerance;
  to.enforcement.grid_refinements = from.enforcement.grid_refinements;
  to.enforcement.uniform_slowdown = from.enforcement.uniform_slowdown;
  to.enforcement.samples_per_segment = from.enforcement.samples_per_segment;

  to.toppra3.max_iterations = from.toppra3.max_iterations;
  to.toppra3.tolerance = from.toppra3.tolerance;
  to.toppra3.zero_end_acceleration = from.toppra3.zero_end_acceleration;
  to.toppra3.stop_at_first_valid = from.toppra3.stop_at_first_valid;
  return to;
}

template <typename To, typename From>
To smoothingFrom(const From& from) {
  To to{};
  to.samples = from.samples;
  to.max_iterations = from.max_iterations;
  to.tolerance = from.tolerance;
  to.lower_bound = convert(from.lower_bound);
  to.upper_bound = convert(from.upper_bound);
  return to;
}

template <typename To, typename From>
To zuegigOptionsFrom(const From& from) {
  To to{};
  to.max_path_deviation = from.max_path_deviation;
  to.duplicate_tolerance = from.duplicate_tolerance;
  to.lower_bound = convert(from.lower_bound);
  to.upper_bound = convert(from.upper_bound);
  to.duration = from.duration;
  to.cycle_time = from.cycle_time;
  to.smoothing_steps = from.smoothing_steps;
  return to;
}

OptionalValue optional(std::optional<double> value) {
  return {value.has_value(), value.value_or(0)};
}

vegam::PathState nativeState(const RawPathState& state) {
  vegam::PathState out;
  if (state.position.present) out.position = state.position.value;
  out.velocity = state.velocity;
  out.acceleration = state.acceleration;
  return out;
}

vegam::JointState nativeState(const JointState& state) {
  return {convert(state.position), convert(state.velocity), convert(state.acceleration)};
}

LinearConstraintPtrs nativeConstraints(rust::Slice<const Constraint> constraints) {
  LinearConstraintPtrs native;
  native.reserve(constraints.size());
  for (const auto& constraint : constraints) native.push_back(constraint.native());
  return native;
}

RawResult toRawResult(ReturnCode status, const ParameterizationData& d, ParameterizerPtr traj) {
  RawResult out;
  out.status = status;
  out.message = d.message;
  out.trajectory = std::move(traj);
  out.gridpoints = convert(d.gridpoints);
  out.path_velocities_squared = convert(d.path_velocities_squared);
  out.path_accelerations = convert(d.path_accelerations);
  out.max_limit_ratio = optional(d.max_limit_ratio);
  out.limits_satisfied = d.limits_satisfied;
  out.time_scaling = d.time_scaling;
  out.minimum_duration = optional(d.minimum_duration);
  out.stationary = d.stationary;
  out.limiting_constraint = d.limiting_constraint.value_or(-1);
  out.limiting_position = optional(d.limiting_position);
  out.failure_position = optional(d.failure_position);
  out.compute_time = d.compute_time;
  for (const auto& warning : d.warnings) out.warnings.emplace_back(warning);
  return out;
}
}  // namespace

GeometricPathPtr cubic_spline(rust::Slice<const Row> points, Values positions, BoundaryCond bc) {
  vegam::BoundaryCond::Type type;
  switch (bc) {
    case BoundaryCond::NotAKnot:
      type = vegam::BoundaryCond::NotAKnot;
      break;
    case BoundaryCond::Clamped:
      type = vegam::BoundaryCond::Clamped;
      break;
    case BoundaryCond::Natural:
      type = vegam::BoundaryCond::Natural;
      break;
    default:
      throw std::invalid_argument("Unknown spline boundary condition.");
  }
  return PiecewisePolyPath::cubicSpline(waypoints(points), toEigen(positions), {type, type});
}

GeometricPathPtr cubic_hermite(rust::Slice<const Row> points, rust::Slice<const Row> derivatives,
                               Values positions) {
  return PiecewisePolyPath::cubicHermiteSpline(waypoints(points), waypoints(derivatives),
                                               toEigen(positions));
}

GeometricPathPtr blended_waypoints(rust::Slice<const Row> points, Values tolerance) {
  return PiecewisePolyPath::blendedWaypoints(waypoints(points), toEigen(tolerance));
}

std::size_t path_dof(const GeometricPath& path) { return static_cast<std::size_t>(path.dof()); }

std::array<double, 2> interval(const GeometricPath& path) {
  const auto range = path.pathInterval();
  return {range[0], range[1]};
}

PathBounds path_bounds(const GeometricPath& path) {
  const auto* poly = dynamic_cast<const PiecewisePolyPath*>(&path);
  if (!poly) throw std::invalid_argument("Path::bounds requires a piecewise polynomial path.");
  const auto [lo, hi] = poly->bounds();
  return {convert(lo), convert(hi)};
}

rust::Vec<double> waypoint_positions(const GeometricPath& path) {
  const auto* poly = dynamic_cast<const PiecewisePolyPath*>(&path);
  return poly ? convert(poly->waypointPositions()) : rust::Vec<double>();
}

rust::Vec<double> path_eval(const GeometricPath& path, double s, int order) {
  if (!std::isfinite(s)) throw std::invalid_argument("Path position must be finite.");
  return convert(path.evalSingle(s, order));
}

static ConstraintPtr jointConstraint(Kind kind, const constraint::Limits& limits) {
  using namespace constraint;
  switch (kind) {
    case Kind::Velocity:
      return std::make_shared<JointVelocity>(limits);
    case Kind::Acceleration:
      return std::make_shared<JointAcceleration>(limits);
    case Kind::Jerk:
      return std::make_shared<JointJerk>(limits);
    default:
      throw std::invalid_argument("Expected a joint velocity, acceleration or jerk limit.");
  }
}

ConstraintPtr joint_limit(Kind kind, Values lower, Values upper) {
  return jointConstraint(kind, constraint::Limits(toEigen(lower), toEigen(upper)));
}

ConstraintPtr varying_joint_limit(Kind kind, int dof, rust::Box<LimitFn> callback) {
  auto limits = std::make_shared<rust::Box<LimitFn>>(std::move(callback));
  return jointConstraint(kind,
                         constraint::Limits(dof, constraint::symmetricLimits([limits](double s) {
                                              return convert((*limits)->limits_at(s));
                                            })));
}

ConstraintPtr model_limit(Kind kind, Values limits, rust::Box<Callback> callback) {
  using namespace constraint;
  // std::function must be copyable. Keep the Rust closure alive for the constraint's lifetime.
  auto model = std::make_shared<rust::Box<Callback>>(std::move(callback));
  auto velocity = [model](const Vector& q, const Vector& qd) {
    return convert((*model)->evaluate(view(q), view(qd), {}, {}));
  };
  auto acceleration = [model](const Vector& q, const Vector& qd, const Vector& qdd) {
    return convert((*model)->evaluate(view(q), view(qd), view(qdd), {}));
  };
  auto jerk = [model](const Vector& q, const Vector& qd, const Vector& qdd, const Vector& qddd) {
    return convert((*model)->evaluate(view(q), view(qd), view(qdd), view(qddd)));
  };
  if (limits.empty()) throw std::invalid_argument("Expected a non-empty limit.");
  switch (kind) {
    case Kind::Torque:
      return std::make_shared<JointTorque>(acceleration, toEigen(limits));
    case Kind::TorqueRate:
      return std::make_shared<JointTorqueRate>(jerk, toEigen(limits));
    case Kind::ToolVelocity:
      return std::make_shared<ToolVelocity>(velocity, toEigen(limits));
    case Kind::ToolAcceleration:
      return std::make_shared<ToolAcceleration>(acceleration, toEigen(limits));
    case Kind::ToolJerk:
      return std::make_shared<ToolJerk>(jerk, toEigen(limits));
    case Kind::ToolVelocityNorm:
      return std::make_shared<ToolVelocityNorm>(velocity, limits[0]);
    case Kind::ToolAccelerationNorm:
      return std::make_shared<ToolAccelerationNorm>(acceleration, limits[0]);
    case Kind::ToolJerkNorm:
      return std::make_shared<ToolJerkNorm>(jerk, limits[0]);
    default:
      throw std::invalid_argument("Expected a torque or tool limit.");
  }
}

int constraint_order(const LinearConstraint& constraint) { return constraint.order(); }

GeometricPathPtr smooth_path(const GeometricPathPtr& path, Values tolerance,
                             const PathSmoothingOptions& options) {
  return smoothPath(path, toEigen(tolerance), Vector(),
                    smoothingFrom<vegam::PathSmoothingOptions>(options));
}

PathSmoothingOptions default_smoothing() {
  return smoothingFrom<PathSmoothingOptions>(vegam::PathSmoothingOptions{});
}

RawPlanOptions default_options() { return optionsFrom<RawPlanOptions>(vegam::PlanOptions{}); }
RawPlanOptions fast_plan_options() { return optionsFrom<RawPlanOptions>(vegam::fastPlanOptions()); }
RawPlanOptions strict_plan_options() {
  return optionsFrom<RawPlanOptions>(vegam::strictPlanOptions());
}
ZuegigOptions default_zuegig_options() {
  return zuegigOptionsFrom<ZuegigOptions>(vegam::ZuegigOptions{});
}

RawResult solve(const GeometricPathPtr& path, rust::Slice<const Constraint> constraints,
                const RawPathState& start, const RawPathState& end, const RawPlanOptions& options) {
  const auto result = plan(path, nativeConstraints(constraints), nativeState(start),
                           nativeState(end), optionsFrom<vegam::PlanOptions>(options));
  return toRawResult(result.status(), result.data,
                     result.ok() ? result.trajectory : result.best_attempt);
}

RawResult plan_waypoints(rust::Slice<const Row> points, rust::Slice<const Constraint> constraints,
                         const JointState& start, const JointState& end,
                         const ZuegigOptions& options) {
  const auto result =
      planWaypoints(waypoints(points), nativeConstraints(constraints), nativeState(start),
                    nativeState(end), zuegigOptionsFrom<vegam::ZuegigOptions>(options));
  return toRawResult(result.status(), result.data,
                     result.ok() ? result.trajectory : result.best_attempt);
}

std::size_t traj_dof(const Parameterizer& traj) { return static_cast<std::size_t>(traj.dof()); }
double duration(const Parameterizer& traj) { return traj.duration(); }
GeometricPathPtr geometric_path(const Parameterizer& traj) { return traj.geometricPath(); }
rust::Vec<double> times(const Parameterizer& traj) { return convert(traj.times()); }
rust::Vec<double> waypoint_times(const Parameterizer& traj) {
  return convert(traj.waypointTimes());
}

rust::Vec<double> eval(const Parameterizer& traj, double time, int order) {
  if (!std::isfinite(time)) throw std::invalid_argument("Time must be finite.");
  return convert(traj.evalSingle(time, order));
}

void eval_into(const Parameterizer& traj, double time, int order, Buffer out) {
  if (!std::isfinite(time)) throw std::invalid_argument("Time must be finite.");
  Eigen::Map<Vector> map(out.data(), static_cast<Eigen::Index>(out.size()));
  traj.evalInto(time, order, map);
}

void eval_derivatives_into(const Parameterizer& traj, double time, Buffer q, Buffer qd, Buffer qdd,
                           Buffer qddd) {
  if (!std::isfinite(time)) throw std::invalid_argument("Time must be finite.");
  auto map = [](Buffer buffer) { return Eigen::Map<Vector>(buffer.data(), buffer.size()); };
  traj.evalDerivativesSingle(time, map(q), map(qd), map(qdd), map(qddd));
}

bool try_eval_into(const Parameterizer& traj, double time, int order, Buffer out,
                   std::ptrdiff_t& hint) noexcept {
  const bool has_hint = hint >= 0;
  Eigen::Index h = has_hint ? static_cast<Eigen::Index>(hint) : 0;
  Eigen::Map<Vector> map(out.data(), static_cast<Eigen::Index>(out.size()));
  const bool ok = traj.tryEvalInto(time, order, map, has_hint ? &h : nullptr);
  if (ok && has_hint) hint = static_cast<std::ptrdiff_t>(h);
  return ok;
}

bool try_eval_derivatives_into(const Parameterizer& traj, double time, Buffer q, Buffer qd,
                               Buffer qdd, Buffer qddd, std::ptrdiff_t& hint) noexcept {
  auto map = [](Buffer buffer) noexcept {
    return Eigen::Map<Vector>(buffer.data(), static_cast<Eigen::Index>(buffer.size()));
  };
  const bool has_hint = hint >= 0;
  Eigen::Index h = has_hint ? static_cast<Eigen::Index>(hint) : 0;
  const bool ok = traj.tryEvalDerivativesSingle(time, map(q), map(qd), map(qdd), map(qddd),
                                                has_hint ? &h : nullptr);
  if (ok && has_hint) hint = static_cast<std::ptrdiff_t>(h);
  return ok;
}

static rust::Vec<Sample> packSamples(const Vector& ts, const Matrix& Q, const Matrix& Qd,
                                     const Matrix& Qdd, const Matrix& Qddd, const Vector& s) {
  auto colVec = [](const Matrix& m, Eigen::Index i) {
    rust::Vec<double> v;
    v.reserve(m.rows());
    for (Eigen::Index r = 0; r < m.rows(); ++r) v.push_back(m(r, i));
    return v;
  };
  rust::Vec<Sample> out;
  out.reserve(ts.size());
  for (Eigen::Index i = 0; i < ts.size(); ++i)
    out.push_back({ts[i], s[i], colVec(Q, i), colVec(Qd, i), colVec(Qdd, i), colVec(Qddd, i)});
  return out;
}

rust::Vec<Sample> eval_derivatives(const Parameterizer& traj, Values times) {
  const Vector ts = toEigen(times);
  if (!ts.allFinite()) throw std::invalid_argument("Times must be finite.");
  const Eigen::Index n = ts.size();
  if (n == 0) return {};
  Matrix Q(traj.configSize(), n), Qd(traj.dof(), n), Qdd(traj.dof(), n), Qddd(traj.dof(), n);
  Vector s;
  traj.evalDerivatives(ts, Q, Qd, Qdd, Qddd, &s);
  return packSamples(ts, Q, Qd, Qdd, Qddd, s);
}

rust::Vec<Sample> sample_at_cycle(const Parameterizer& traj, double dt) {
  const Vector ts = traj.cycleTimes(dt);
  const Eigen::Index n = ts.size();
  if (n == 0) return {};
  Matrix Q(traj.configSize(), n), Qd(traj.dof(), n), Qdd(traj.dof(), n), Qddd(traj.dof(), n);
  Vector s;
  traj.evalDerivatives(ts, Q, Qd, Qdd, Qddd, &s);
  return packSamples(ts, Q, Qd, Qdd, Qddd, s);
}

JointState joint_state(const Parameterizer& traj, double time) {
  const vegam::JointState state = traj.jointState(time);
  return {convert(state.position), convert(state.velocity), convert(state.acceleration)};
}

RawPathState path_state(const Parameterizer& traj, double time) {
  const vegam::PathState state = traj.pathState(time);
  return {optional(state.position), state.velocity, state.acceleration};
}

double time_at_path_position(const Parameterizer& traj, double s) {
  return traj.timeAtPathPosition(s);
}
}  // namespace vegam::bindings
