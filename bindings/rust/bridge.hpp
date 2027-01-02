#pragma once

#include "rust/cxx.h"
#include <vegam/all.hpp>

namespace vegam::bindings {
enum class BoundaryCond : std::uint8_t;
using Algorithm = vegam::PlanOptions::Algorithm;
using Values = rust::Slice<const double>;
using ConstraintPtr = std::shared_ptr<LinearConstraint>;

struct Row;
struct PathBounds;
struct Constraint;
struct Callback;
struct LimitFn;
struct JointState;
struct RawPathState;
struct RawPlanOptions;
struct RawResult;
struct ZuegigOptions;
struct Sample;
enum class Kind : std::uint8_t;

GeometricPathPtr cubic_spline(rust::Slice<const Row> points, Values positions, BoundaryCond bc);
GeometricPathPtr cubic_hermite(rust::Slice<const Row> points, rust::Slice<const Row> derivatives,
                               Values positions);
GeometricPathPtr blended_waypoints(rust::Slice<const Row> points, Values tolerance);
std::size_t path_dof(const GeometricPath& path);
std::array<double, 2> interval(const GeometricPath& path);
PathBounds path_bounds(const GeometricPath& path);
rust::Vec<double> waypoint_positions(const GeometricPath& path);
rust::Vec<double> path_eval(const GeometricPath& path, double s, int order);
struct PathSmoothingOptions;
GeometricPathPtr smooth_path(const GeometricPathPtr& path, Values tolerance,
                             const PathSmoothingOptions& options);
PathSmoothingOptions default_smoothing();

ConstraintPtr joint_limit(Kind kind, Values lower, Values upper);
ConstraintPtr varying_joint_limit(Kind kind, int dof, rust::Box<LimitFn> callback);
ConstraintPtr model_limit(Kind kind, Values limits, rust::Box<Callback> callback);
int constraint_order(const LinearConstraint& constraint);
RawPlanOptions default_options();
RawPlanOptions fast_plan_options();
RawPlanOptions strict_plan_options();
ZuegigOptions default_zuegig_options();
RawResult solve(const GeometricPathPtr& path, rust::Slice<const Constraint> constraints,
                const RawPathState& start, const RawPathState& end, const RawPlanOptions& options);
RawResult plan_waypoints(rust::Slice<const Row> points, rust::Slice<const Constraint> constraints,
                         const JointState& start, const JointState& end,
                         const ZuegigOptions& options);

std::size_t traj_dof(const Parameterizer& traj);
double duration(const Parameterizer& traj);
GeometricPathPtr geometric_path(const Parameterizer& traj);
rust::Vec<double> times(const Parameterizer& traj);
rust::Vec<double> waypoint_times(const Parameterizer& traj);
rust::Vec<double> eval(const Parameterizer& traj, double time, int order);
using Buffer = rust::Slice<double>;
void eval_into(const Parameterizer& traj, double time, int order, Buffer out);
void eval_derivatives_into(const Parameterizer& traj, double time, Buffer q, Buffer qd, Buffer qdd,
                           Buffer qddd);
bool try_eval_into(const Parameterizer& traj, double time, int order, Buffer out, bool has_hint,
                   std::ptrdiff_t& hint) noexcept;
bool try_eval_derivatives_into(const Parameterizer& traj, double time, Buffer q, Buffer qd,
                               Buffer qdd, Buffer qddd, bool has_hint,
                               std::ptrdiff_t& hint) noexcept;
rust::Vec<Sample> eval_derivatives(const Parameterizer& traj, Values times);
rust::Vec<Sample> sample_at_cycle(const Parameterizer& traj, double dt);
JointState joint_state(const Parameterizer& traj, double time);
RawPathState path_state(const Parameterizer& traj, double time);
double time_at_path_position(const Parameterizer& traj, double s);
}  // namespace vegam::bindings
