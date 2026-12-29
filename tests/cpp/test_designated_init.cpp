// Built as C++20: the option structs are aggregates, so callers can configure a
// solve with designated initializers, naming only the fields they change.
#include <gtest/gtest.h>

#include <vegam/all.hpp>

// Every field has a default member initializer, so omitting fields must not warn.
#if defined(__GNUC__)
#pragma GCC diagnostic error "-Wmissing-field-initializers"
#endif

#include <type_traits>

using namespace vegam;

static_assert(std::is_aggregate_v<PlanOptions>);
static_assert(std::is_aggregate_v<LimitEnforcementOptions>);
static_assert(std::is_aggregate_v<algorithm::TOPPRA3Options>);
static_assert(std::is_aggregate_v<algorithm::TimeOptOptions>);
static_assert(std::is_aggregate_v<PathSmoothingOptions>);
static_assert(std::is_aggregate_v<BlendedWaypointsOptions>);

namespace {

GeometricPathPtr makePath() {
  Vectors w{Vector::Zero(2), (Vector(2) << 1, 0.5).finished(), (Vector(2) << 2, -0.5).finished()};
  return PiecewisePolyPath::cubicSpline(w, Vector::LinSpaced(3, 0, 1),
                                        {BoundaryCond::Clamped, BoundaryCond::Clamped});
}

LinearConstraintPtrs limits(bool jerk) {
  LinearConstraintPtrs c{std::make_shared<constraint::JointVelocity>(Vector::Constant(2, 1.0)),
                         std::make_shared<constraint::JointAcceleration>(Vector::Constant(2, 2.0))};
  if (jerk) c.push_back(std::make_shared<constraint::JointJerk>(Vector::Constant(2, 10.0)));
  return c;
}

}  // namespace

TEST(DesignatedInit, MatchesFieldAssignment) {
  const PlanOptions named{.algorithm = PlanOptions::Algorithm::TimeOpt,
                          .intervals = 80,
                          .enforcement = {.tolerance = 1e-3, .samples_per_segment = 32},
                          .toppra3 = {.max_iterations = 20},
                          .timeopt = {.max_iterations = 35, .num_control_points = 40},
                          .cycle_time = 0.004,
                          .fast_mode = true};
  PlanOptions assigned;
  assigned.algorithm = PlanOptions::Algorithm::TimeOpt;
  assigned.intervals = 80;
  assigned.enforcement.tolerance = 1e-3;
  assigned.enforcement.samples_per_segment = 32;
  assigned.toppra3.max_iterations = 20;
  assigned.timeopt.max_iterations = 35;
  assigned.timeopt.num_control_points = 40;
  assigned.cycle_time = 0.004;
  assigned.fast_mode = true;
  EXPECT_EQ(named, assigned);
  EXPECT_EQ(PlanOptions{}, PlanOptions());
}

TEST(DesignatedInit, ConfiguresSolversAndPlan) {
  const auto path = makePath();

  // No options: the defaults.
  algorithm::TOPPRA defaults(path, limits(false));
  EXPECT_EQ(defaults.options(), PlanOptions());
  EXPECT_EQ(defaults.computePathParameterization(), ReturnCode::OK);

  algorithm::TOPPRA3 solver(path, limits(true), {.intervals = 60, .cycle_time = 0.004});
  EXPECT_EQ(solver.options().intervals, 60);
  EXPECT_EQ(solver.computePathParameterization(), ReturnCode::OK);
  EXPECT_GE(solver.parameterizationData().gridpoints.size(), 61);  // plus refinements

  algorithm::TimeOpt toSolver(path, limits(true),
                              {.intervals = 40, .timeopt = {.max_iterations = 40}});
  EXPECT_EQ(toSolver.options().intervals, 40);
  EXPECT_EQ(toSolver.computePathParameterization(), ReturnCode::OK);

  const PlanResult result = plan(path, limits(false), {.output = OutputType::ConstAccel});
  ASSERT_EQ(result.status(), ReturnCode::OK);
  EXPECT_EQ(plan(path, limits(false)).status(), ReturnCode::OK);

  const auto smoothed = smoothPath(path, 0.01, Vector(), {.max_iterations = 50});
  EXPECT_EQ(smoothed->dof(), 2);
}
