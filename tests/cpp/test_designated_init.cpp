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
static_assert(std::is_aggregate_v<PathSmoothingOptions>);
static_assert(std::is_aggregate_v<BlendedWaypointsOptions>);
static_assert(std::is_aggregate_v<ZuegigOptions>);
static_assert(std::is_aggregate_v<JointState>);
static_assert(std::is_aggregate_v<PathState>);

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
  const PlanOptions named{.algorithm = PlanOptions::Algorithm::TOPPRA3,
                          .intervals = 80,
                          .enforcement = {.tolerance = 1e-3, .samples_per_segment = 32},
                          .toppra3 = {.max_iterations = 20},
                          .cycle_time = 0.004,
                          .fast_mode = true};
  PlanOptions assigned;
  assigned.algorithm = PlanOptions::Algorithm::TOPPRA3;
  assigned.intervals = 80;
  assigned.enforcement.tolerance = 1e-3;
  assigned.enforcement.samples_per_segment = 32;
  assigned.toppra3.max_iterations = 20;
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

  const PlanResult result = plan(path, limits(false), {.output = OutputType::ConstAccel});
  ASSERT_EQ(result.status(), ReturnCode::OK);
  EXPECT_EQ(plan(path, limits(false)).status(), ReturnCode::OK);

  const auto smoothed = smoothPath(path, 0.01, Vector(), {.max_iterations = 50});
  EXPECT_EQ(smoothed->dof(), 2);

  Vectors w{Vector::Zero(2), (Vector(2) << 1, 0).finished(), (Vector(2) << 1, 1).finished()};
  const ZuegigOptions wp_named{.max_path_deviation = 0.05, .cycle_time = 0.004};
  const ZuegigOptions wp_built = ZuegigOptions().withMaxPathDeviation(0.05).withCycleTime(0.004);
  EXPECT_EQ(wp_named, wp_built);
  EXPECT_TRUE(planWaypoints(w, limits(true), wp_named).ok());
}

TEST(DesignatedInit, StartAndEndStates) {
  const auto path = makePath();
  const PlanResult along = plan(path, limits(true), {.velocity = 0.1}, {.position = 0.8});
  ASSERT_TRUE(along.ok()) << along.data.message;
  EXPECT_NEAR(along.trajectory->pathState(0).velocity, 0.1, 1e-9);

  const PlanResult waypoints =
      planWaypoints({Vector::Zero(2), Vector::Ones(2)}, limits(true),
                    {.velocity = Vector::Constant(2, 0.1)}, {.position = Vector::Constant(2, 2)});
  ASSERT_TRUE(waypoints.ok()) << waypoints.data.message;
  EXPECT_NEAR(waypoints.trajectory->jointState(0).velocity[0], 0.1, 1e-9);
}
