// Motions that start or end moving: JointState for planWaypoints() and PathState for plan().
#include <gtest/gtest.h>

#include <vegam/all.hpp>

#include "limit_ratio_helpers.hpp"
#include "test_random.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace vegam;

namespace {

const value_type kNaN = std::numeric_limits<value_type>::quiet_NaN();

PiecewisePolyPathPtr spline(int dof, int nwp, unsigned seed) {
  return PiecewisePolyPath::cubicSpline(vegam_test::randomWaypoints(nwp, dof, seed),
                                        Vector::LinSpaced(nwp, 0, 1),
                                        {BoundaryCond::Natural, BoundaryCond::Natural});
}

PiecewisePolyPathPtr line(int dof, value_type length) {
  return PiecewisePolyPath::cubicSpline({Vector::Zero(dof), Vector::Constant(dof, length)},
                                        Vector::LinSpaced(2, 0, length),
                                        {BoundaryCond::Natural, BoundaryCond::Natural});
}

LinearConstraintPtrs jointLimits(int dof, bool jerk, value_type maxJerk = 40) {
  LinearConstraintPtrs c{std::make_shared<constraint::JointVelocity>(Vector::Constant(dof, 2)),
                         std::make_shared<constraint::JointAcceleration>(Vector::Constant(dof, 5))};
  if (jerk) c.push_back(std::make_shared<constraint::JointJerk>(Vector::Constant(dof, maxJerk)));
  return c;
}

PathState moving(value_type velocity, value_type acceleration = 0) {
  PathState state;
  state.velocity = velocity;
  state.acceleration = acceleration;
  return state;
}

JointState movingJoints(Vector velocity, Vector acceleration = {}) {
  JointState state;
  state.velocity = std::move(velocity);
  state.acceleration = std::move(acceleration);
  return state;
}

bool contains(const PlanResult& result, const std::string& text) {
  return result.data.message.find(text) != std::string::npos;
}

value_type worstRatio(const Parameterizer& trajectory, const LinearConstraintPtrs& constraints) {
  constexpr int n = 4000;
  const Vector ts = Vector::LinSpaced(n, 0, trajectory.duration());
  Vector s, sd, sdd, sddd;
  Vectors q, qd, qdd, qddd;
  trajectory.evalPathPosition(ts, s, sd, sdd, sddd);
  trajectory.evalDerivatives(ts, q, qd, qdd, qddd);
  value_type worst = 0;
  for (const auto& c : constraints)
    for (int i = 0; i < n; ++i) {
      const auto k = static_cast<std::size_t>(i);
      worst = std::max(worst, limitRatio(*c, s[i], q[k], qd[k], qdd[k], qddd[k]));
    }
  return worst;
}

void expectSameState(const JointState& a, const JointState& b, bool acceleration = true) {
  EXPECT_LT((a.position - b.position).norm(), 1e-8);
  EXPECT_LT((a.velocity - b.velocity).norm(), 1e-8);
  if (acceleration) {
    EXPECT_LT((a.acceleration - b.acceleration).norm(), 1e-6);
  }
}

// Plan from rest to rest, then again between the states at 30% and 80% of the duration. The new
// motion must take as long as that part of the first one did.
void replanInside(const PiecewisePolyPathPtr& path, const LinearConstraintPtrs& constraints,
                  const PlanOptions& options = fastPlanOptions()) {
  const PlanResult full = plan(path, constraints, options);
  ASSERT_TRUE(full.ok()) << full.data.message;
  const Parameterizer& first = *full.trajectory;
  const value_type T = first.duration(), t0 = 0.3 * T, t1 = 0.8 * T;
  const bool smooth = dynamic_cast<const parameterizer::QuinticSpline*>(&first);
  const PlanResult result =
      plan(path, constraints, first.pathState(t0), first.pathState(t1), options);
  ASSERT_TRUE(result.ok()) << toString(result.status()) << ' ' << result.data.message;
  const Parameterizer& second = *result.trajectory;
  EXPECT_TRUE(result.data.limits_satisfied);
  EXPECT_EQ(result.data.time_scaling, 1);
  EXPECT_LT(worstRatio(second, constraints), 1.002);
  EXPECT_NEAR(second.duration(), t1 - t0, 0.005 * T);
  expectSameState(second.jointState(0), first.jointState(t0), smooth);
  expectSameState(second.jointState(second.duration()), first.jointState(t1), smooth);
}

}  // namespace

TEST(PathStates, ConstantVelocityBetweenEqualEnds) {
  const auto path = line(3, 1.5);
  for (const bool jerk : {false, true}) {
    const PathState state = moving(2);  // the velocity limit
    const PlanResult result = plan(path, jointLimits(3, jerk), state, state);
    ASSERT_TRUE(result.ok()) << result.data.message;
    EXPECT_NEAR(result.trajectory->duration(), 0.75, 1e-3);
  }
}

TEST(PathStates, MatchesTheBangBangSolution) {
  // Accelerate at 5 from 0.5 and brake at 5 to 1, without reaching the velocity limit of 2.
  const PlanResult result =
      plan(line(1, 0.5), jointLimits(1, false), moving(0.5), moving(1), strictPlanOptions());
  ASSERT_TRUE(result.ok()) << result.data.message;
  const value_type peak = std::sqrt(0.5 * (0.25 + 1) + 5 * 0.5);
  EXPECT_NEAR(result.trajectory->duration(), (peak - 0.5) / 5 + (peak - 1) / 5, 2e-3);
  EXPECT_NEAR(result.trajectory->evalSingle(0, 1)[0], 0.5, 1e-9);
  EXPECT_NEAR(result.trajectory->evalSingle(result.trajectory->duration(), 1)[0], 1, 1e-9);
}

TEST(PathStates, ReplansInsideAMotionWithJointLimits) {
  for (unsigned seed = 1; seed <= 6; ++seed)
    for (const bool jerk : {false, true}) {
      SCOPED_TRACE(testing::Message() << "seed " << seed << " jerk " << jerk);
      replanInside(spline(6, 5, seed), jointLimits(6, jerk));
    }
}

TEST(PathStates, ReplansInsideAMotionWithOtherOptions) {
  PlanOptions quintic = fastPlanOptions();
  quintic.output = OutputType::QuinticSpline;
  PlanOptions third = fastPlanOptions();
  third.algorithm = PlanOptions::Algorithm::TOPPRA3;
  const auto path = spline(4, 4, 11);
  replanInside(path, jointLimits(4, false), strictPlanOptions());
  replanInside(path, jointLimits(4, true), strictPlanOptions());
  replanInside(path, jointLimits(4, false), quintic);
  replanInside(path, jointLimits(4, false), third);
}

TEST(PathStates, ReplansInsideAMotionWithToolAndTorqueLimits) {
  // A mass of 3 on each joint, and a tool at the sines of the joint positions.
  const auto dynamics = [](const Vector& q, const Vector&, const Vector& qdd) -> Vector {
    return 3 * qdd + Vector(4 * q.array().cos());
  };
  const auto speed = [](const Vector& q, const Vector& qd) -> Vector {
    return q.array().cos() * qd.array();
  };
  for (const bool jerk : {false, true}) {
    SCOPED_TRACE(jerk);
    LinearConstraintPtrs c = jointLimits(3, jerk);
    c.push_back(std::make_shared<constraint::JointTorque>(dynamics, Vector::Constant(3, 15)));
    c.push_back(std::make_shared<constraint::ToolVelocityNorm>(speed, 1.5));
    replanInside(spline(3, 4, 5), c);
  }
}

// States of an earlier motion lie on its limits. Each new motion adds its own rounding, so the
// states must not drift away from the limits.
TEST(PathStates, ReplansManyTimesInARow) {
  constexpr int kSteps = 20;
  for (unsigned seed = 1; seed <= 4; ++seed)
    for (const bool jerk : {false, true}) {
      SCOPED_TRACE(testing::Message() << "seed " << seed << " jerk " << jerk);
      const auto path = spline(4, 5, seed);
      const LinearConstraintPtrs limits = jointLimits(4, jerk);
      PlanResult result = plan(path, limits);
      ASSERT_TRUE(result.ok()) << result.data.message;
      const value_type T = result.trajectory->duration(), dt = T / kSteps;
      for (int k = 1; k < kSteps; ++k) {
        result = plan(path, limits, result.trajectory->pathState(dt), PathState{});
        ASSERT_TRUE(result.ok()) << "step " << k << ": " << result.data.message;
        EXPECT_NEAR(result.trajectory->duration(), T - k * dt, 0.01 * T) << "step " << k;
      }
    }
}

TEST(PathStates, OneMovingEnd) {
  const auto path = spline(3, 4, 21);
  for (const bool jerk : {false, true}) {
    const PlanResult rest = plan(path, jointLimits(3, jerk));
    for (const bool atStart : {false, true}) {
      const PathState state = moving(0.05);
      const PlanResult result = plan(path, jointLimits(3, jerk), atStart ? state : PathState{},
                                     atStart ? PathState{} : state);
      ASSERT_TRUE(result.ok()) << result.data.message;
      const Parameterizer& t = *result.trajectory;
      EXPECT_LT(t.duration(), rest.trajectory->duration());
      EXPECT_NEAR(t.pathState(0).velocity, atStart ? 0.05 : 0, 1e-9);
      EXPECT_NEAR(t.pathState(t.duration()).velocity, atStart ? 0 : 0.05, 1e-9);
    }
  }
}

TEST(PathStates, PositionsSelectAPartOfThePath) {
  const auto path = spline(3, 4, 2);
  PathState start, end;
  start.position = 0.25;
  end.position = 0.7;
  for (const bool jerk : {false, true}) {
    const PlanResult result = plan(path, jointLimits(3, jerk), start, end);
    ASSERT_TRUE(result.ok()) << result.data.message;
    const Parameterizer& t = *result.trajectory;
    EXPECT_NEAR(*t.pathState(0).position, 0.25, 1e-12);
    EXPECT_NEAR(*t.pathState(t.duration()).position, 0.7, 1e-12);
    EXPECT_LT((t.evalSingle(0) - path->evalSingle(0.25)).norm(), 1e-12);
    EXPECT_LT((t.evalSingle(t.duration()) - path->evalSingle(0.7)).norm(), 1e-9);
    // The result continues on the same path.
    const PathState next = t.pathState(t.duration());
    const PlanResult rest = plan(path, jointLimits(3, jerk), next, PathState{});
    EXPECT_TRUE(rest.ok()) << rest.data.message;
  }
  PlanOptions grid = fastPlanOptions();
  grid.gridpoints = Vector::LinSpaced(101, 0.25, 0.7);
  EXPECT_TRUE(plan(path, jointLimits(3, false), start, end, grid).ok());
  grid.gridpoints = Vector::LinSpaced(101, 0, 1);
  EXPECT_EQ(plan(path, jointLimits(3, false), start, end, grid).status(),
            ReturnCode::ERR_INVALID_INPUT);
}

TEST(PathStates, DefaultStatesAreAtRest) {
  const auto path = spline(5, 6, 8);
  for (const bool jerk : {false, true}) {
    const PlanResult a = plan(path, jointLimits(5, jerk));
    const PlanResult b = plan(path, jointLimits(5, jerk), PathState{}, PathState{});
    ASSERT_TRUE(a.ok() && b.ok());
    EXPECT_EQ(a.data.gridpoints, b.data.gridpoints);
    EXPECT_EQ(a.data.path_velocities_squared, b.data.path_velocities_squared);
  }
}

TEST(PathStates, SolversTakeTheStates) {
  const auto path = spline(3, 4, 21);
  algorithm::TOPPRA second(path, jointLimits(3, false), moving(0.1), PathState{});
  algorithm::TOPPRA3 third(path, jointLimits(3, true), moving(0.1), PathState{});
  for (PathParameterizationAlgorithm* solver :
       std::vector<PathParameterizationAlgorithm*>{&second, &third}) {
    // A second solve gives the same result.
    ASSERT_EQ(solver->computePathParameterization(), ReturnCode::OK);
    const Vector x = solver->parameterizationData().path_velocities_squared;
    EXPECT_NEAR(solver->makeParameterizer()->pathState(0).velocity, 0.1, 1e-9);
    ASSERT_EQ(solver->computePathParameterization(), ReturnCode::OK);
    EXPECT_EQ(solver->parameterizationData().path_velocities_squared, x);
  }
}

TEST(PathStates, ReportsStatesOutsideTheLimits) {
  const auto path = line(2, 1);
  for (const bool jerk : {false, true}) {
    const LinearConstraintPtrs limits = jointLimits(2, jerk);
    const PlanResult start = plan(path, limits, moving(2.5), PathState{});
    EXPECT_EQ(start.status(), ReturnCode::ERR_INVALID_INPUT);
    EXPECT_TRUE(contains(start, "start")) << start.data.message;
    const PlanResult end = plan(path, limits, PathState{}, moving(2.5));
    EXPECT_EQ(end.status(), ReturnCode::ERR_INVALID_INPUT);
    EXPECT_TRUE(contains(end, "end")) << end.data.message;
    // Within the velocity limit, but too fast to stop over the length of the path.
    const PlanResult noRoom = plan(line(2, 0.1), limits, moving(1.5), PathState{});
    EXPECT_FALSE(noRoom.ok());
    EXPECT_FALSE(noRoom.trajectory);
    EXPECT_FALSE(noRoom.data.message.empty());
  }
}

TEST(PathStates, TooFastEndRejectsWithZeroMaxIterationsAndZeroTolerance) {
  const auto shortLine = line(2, 0.1);
  for (const bool jerk : {false, true}) {
    const LinearConstraintPtrs limits = jointLimits(2, jerk);
    for (const value_type tol : {0.0, 1e-12}) {
      PlanOptions opts = fastPlanOptions();
      opts.enforcement.tolerance = tol;
      const PlanResult startRes = plan(shortLine, limits, moving(1.5), PathState{}, opts);
      EXPECT_FALSE(startRes.ok()) << "jerk=" << jerk << " tol=" << tol;
      EXPECT_FALSE(startRes.trajectory);
      const PlanResult endRes = plan(shortLine, limits, PathState{}, moving(1.5), opts);
      EXPECT_FALSE(endRes.ok()) << "jerk=" << jerk << " tol=" << tol;
      EXPECT_FALSE(endRes.trajectory);
    }
  }
  // With max_iterations = 0, a moving state that cannot be met must fail instead of falling back
  // to a rest-to-rest profile.
  const LinearConstraintPtrs jerkLimits = jointLimits(2, true);
  for (const bool enforce : {true, false}) {
    PlanOptions opts = fastPlanOptions();
    opts.toppra3.max_iterations = 0;
    opts.enforcement.enabled = enforce;
    const PlanResult startRes = plan(shortLine, jerkLimits, moving(1.5), PathState{}, opts);
    EXPECT_FALSE(startRes.ok()) << "enforce=" << enforce;
    EXPECT_FALSE(startRes.trajectory);
    const PlanResult endRes = plan(shortLine, jerkLimits, PathState{}, moving(1.5), opts);
    EXPECT_FALSE(endRes.ok()) << "enforce=" << enforce;
    EXPECT_FALSE(endRes.trajectory);
  }
  // When a moving start is feasible with max_iterations = 0, any OK result must preserve it.
  PlanOptions feasibleOpts = fastPlanOptions();
  feasibleOpts.toppra3.max_iterations = 0;
  const PlanResult feasible =
      plan(line(2, 1.0), jerkLimits, moving(0.5), PathState{}, feasibleOpts);
  if (feasible.ok()) {
    ASSERT_TRUE(feasible.trajectory);
    EXPECT_NEAR(feasible.trajectory->pathState(0).velocity, 0.5, 1e-6);
  }
}

TEST(PathStates, RejectsInvalidStates) {
  const auto path = line(2, 1);
  const auto status = [&](const PathState& start, PlanOptions options = fastPlanOptions()) {
    return plan(path, jointLimits(2, true), start, PathState{}, options).status();
  };
  EXPECT_EQ(status(moving(0.5, 0.1)), ReturnCode::OK);
  EXPECT_EQ(status(moving(-0.5)), ReturnCode::ERR_INVALID_INPUT);
  EXPECT_EQ(status(moving(kNaN)), ReturnCode::ERR_INVALID_INPUT);
  EXPECT_EQ(status(moving(0.5, kNaN)), ReturnCode::ERR_INVALID_INPUT);
  EXPECT_EQ(status(moving(0, 0.1)), ReturnCode::OK);
  EXPECT_EQ(status(moving(0, -0.1)), ReturnCode::OK);  // the stop of an earlier motion
  for (const value_type position : {-0.1, 1.1, kNaN}) {
    PathState state = moving(0.5);
    state.position = position;
    EXPECT_EQ(status(state), ReturnCode::ERR_INVALID_INPUT) << position;
  }
  // The end is before the start.
  PathState start, end;
  start.position = 0.6;
  end.position = 0.4;
  EXPECT_EQ(plan(path, jointLimits(2, true), start, end).status(), ReturnCode::ERR_INVALID_INPUT);
  // A uniform slowdown would change the given velocity.
  for (const bool cycle : {false, true}) {
    PlanOptions timed = fastPlanOptions();
    (cycle ? timed.cycle_time : timed.duration) = cycle ? 0.004 : 5;
    EXPECT_EQ(status(moving(0.5), timed), ReturnCode::ERR_INVALID_INPUT);
    EXPECT_EQ(status(PathState{}, timed), ReturnCode::OK);
    EXPECT_EQ(status(moving(0, -0.1), timed), ReturnCode::OK);
  }
  // A path that does not move cannot start moving.
  const auto still = PiecewisePolyPath::cubicSpline({Vector::Ones(2), Vector::Ones(2)});
  EXPECT_EQ(plan(still, jointLimits(2, false), PathState{}, moving(0.5)).status(),
            ReturnCode::ERR_INVALID_INPUT);
}

TEST(PathStates, ExceedsTheLimitsOnlyNextToMovingEnds) {
  // States on a limit need some of the tolerance, but the rest of the motion must not use it.
  PlanOptions options = strictPlanOptions();
  options.algorithm = PlanOptions::Algorithm::TOPPRA;
  options.output = OutputType::QuinticSpline;
  for (unsigned seed = 1; seed <= 30; ++seed) {
    SCOPED_TRACE(seed);
    const int dof = 1 + static_cast<int>(seed % 6);
    const auto path = spline(dof, 5, seed);
    const LinearConstraintPtrs limits = jointLimits(dof, false);
    const PlanResult full = plan(path, limits, options);
    ASSERT_TRUE(full.ok()) << full.data.message;
    const value_type T = full.trajectory->duration();
    const PathState ends[2]{full.trajectory->pathState(0.1 * T),
                            full.trajectory->pathState(0.9 * T)};
    const PlanResult result = plan(path, limits, ends[0], ends[1], options);
    ASSERT_TRUE(result.ok()) << result.data.message;
    const Parameterizer& t = *result.trajectory;
    const auto settle = [&](const PathState& state) {
      const value_type slope = path->evalSingle(*state.position, 1).cwiseAbs().maxCoeff();
      return state.velocity * state.velocity * slope / 5;  // twice the distance to stop
    };
    const value_type first = *ends[0].position + settle(ends[0]),
                     last = *ends[1].position - settle(ends[1]);
    value_type worst = 0;
    for (int i = 0; i <= 2000; ++i) {
      const value_type time = t.duration() * i / 2000, s = t.pathState(time).position.value();
      if (s <= first || s >= last) continue;
      worst = std::max({worst, t.evalSingle(time, 1).cwiseAbs().maxCoeff() / 2,
                        t.evalSingle(time, 2).cwiseAbs().maxCoeff() / 5});
    }
    EXPECT_LT(worst, 1 + 1.2 * options.enforcement.tolerance);
  }
}

TEST(PathStates, GivesUpSoonWithoutAMotion) {
  // The velocity is on the limit, give or take the tolerance, and the jerk limit leaves no way to
  // stay within it. A finer grid does not help.
  for (const bool strict : {false, true}) {
    const PlanOptions options = strict ? strictPlanOptions() : fastPlanOptions();
    const PlanResult result =
        plan(line(2, 2), jointLimits(2, true), moving(2 * 1.0019), PathState{}, options);
    EXPECT_FALSE(result.ok());
    EXPECT_FALSE(result.trajectory);
    EXPECT_LT(result.data.gridpoints.size(), 400);
  }
}

TEST(PathStates, SlowsDownHardFromTheStart) {
  // The path velocity falls to a fifth within the first few millimeters, and rises again.
  const auto path = line(2, 1);
  const LinearConstraintPtrs limits = jointLimits(2, true);
  for (const value_type v : {0.02, 0.05, 0.1, 0.2})
    for (const bool mirrored : {false, true}) {
      SCOPED_TRACE(v);
      const value_type a = 0.9 * std::sqrt(2 * 40 * v);
      const PlanResult result = mirrored ? plan(path, limits, PathState{}, moving(v, a))
                                         : plan(path, limits, moving(v, -a), PathState{});
      ASSERT_TRUE(result.ok()) << result.data.message;
      EXPECT_LT(worstRatio(*result.trajectory, limits), 1.0015);
    }
}

TEST(PathStates, SmallGridsKeepTheLimitsNextToMovingEnds) {
  for (unsigned seed = 1; seed <= 12; ++seed) {
    SCOPED_TRACE(seed);
    const int dof = 1 + static_cast<int>(seed % 4);
    const auto path = spline(dof, 4, seed);
    const LinearConstraintPtrs limits = jointLimits(dof, true);
    const PlanResult full = plan(path, limits);
    ASSERT_TRUE(full.ok());
    const value_type T = full.trajectory->duration();
    PlanOptions options = fastPlanOptions();
    options.intervals = 20;
    const PlanResult result =
        plan(path, limits, full.trajectory->pathState(0.3 * T), PathState{}, options);
    ASSERT_TRUE(result.ok()) << result.data.message;
    EXPECT_LT(worstRatio(*result.trajectory, limits), 1.0015);
    EXPECT_LT(result.trajectory->duration(), 0.7 * T * 1.05);
  }
}

TEST(PathStates, BreakpointJustPastMovingEndStaysInGrid) {
  // Regression test for nightly fuzz failure moving_path_states:1998900723.
  const Vectors wps{
      Vector::Constant(1, -1.420409086298985),  Vector::Constant(1, -1.4197479248969707),
      Vector::Constant(1, -0.5755935940614506), Vector::Constant(1, 0.5420132535889035),
      Vector::Constant(1, -1.149536129332275),
  };
  const auto path =
      PiecewisePolyPath::cubicSpline(wps, {}, {BoundaryCond::NotAKnot, BoundaryCond::NotAKnot});
  const LinearConstraintPtrs limits{
      std::make_shared<constraint::JointVelocity>(Vector::Constant(1, 2.853639673115592)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(1, 10.65645230494901)),
      std::make_shared<constraint::JointJerk>(Vector::Constant(1, 17.451089708601653)),
  };
  const value_type bp = path->breakpoints()[2];
  PathState start;
  start.position = 0.23056099971715407;
  start.velocity = 0.67723328820146378;
  start.acceleration = -0.17386602582744942;

  const PlanResult full = plan(path, limits, strictPlanOptions());
  ASSERT_TRUE(full.ok()) << full.data.message;
  const PathState end =
      full.trajectory->pathState(full.trajectory->timeAtPathPosition(bp + 6.4e-4));

  for (const bool strict : {true, false}) {
    const PlanOptions opts = strict ? strictPlanOptions() : fastPlanOptions();
    for (const bool movingStart : {true, false}) {
      SCOPED_TRACE(std::string(strict ? "strict " : "fast ") + (movingStart ? "start" : "end"));
      const PlanResult res = movingStart ? plan(path, limits, start, PathState{}, opts)
                                         : plan(path, limits, PathState{}, end, opts);
      ASSERT_TRUE(res.ok()) << res.data.message;
      EXPECT_TRUE(res.data.limits_satisfied);
      EXPECT_LE((res.data.gridpoints.array() - bp).abs().minCoeff(), 1e-12);
      EXPECT_LE(worstRatio(*res.trajectory, limits), 1.0 + 1.5e-3);
    }
  }
}

TEST(JointStates, ReplansInsideAMotion) {
  // The remaining part of the first motion is a valid solution. States on the limits leave almost no
  // choice, so that the second motion has to find it again.
  constexpr int kSeeds = 20;
  int asFast = 0;
  for (unsigned seed = 1; seed <= kSeeds; ++seed) {
    SCOPED_TRACE(seed);
    const int dof = 1 + static_cast<int>(seed % 7);
    const LinearConstraintPtrs limits = jointLimits(dof, true);
    const Vectors waypoints = vegam_test::randomWaypoints(4, dof, seed);
    const PlanResult full = planWaypoints(waypoints, limits);
    ASSERT_TRUE(full.ok()) << full.data.message;
    const Parameterizer& first = *full.trajectory;
    const value_type T = first.duration();
    const JointState start = first.jointState(0.35 * T), end = first.jointState(0.8 * T);
    // The waypoints between the two states.
    Vectors between;
    const Vector times = first.waypointTimes();
    for (Eigen::Index i = 0; i < times.size(); ++i)
      if (times[i] > 0.35 * T && times[i] < 0.8 * T)
        between.push_back(waypoints[static_cast<std::size_t>(i)]);
    const PlanResult result = planWaypoints(between, limits, start, end);
    ASSERT_TRUE(result.ok()) << result.data.message;
    const Parameterizer& second = *result.trajectory;
    expectSameState(second.jointState(0), start);
    expectSameState(second.jointState(second.duration()), end);
    EXPECT_LT(worstRatio(second, limits), 1.0015);
    asFast += second.duration() < 0.45 * T * 1.001;
    EXPECT_EQ(second.waypointTimes().size(), static_cast<Eigen::Index>(between.size()) + 2);
  }
  EXPECT_GE(asFast, kSeeds - 1);
}

TEST(JointStates, ReplansManyTimesInARow) {
  constexpr int kSteps = 20;
  for (unsigned seed = 1; seed <= 4; ++seed) {
    SCOPED_TRACE(seed);
    const LinearConstraintPtrs limits = jointLimits(4, true);
    PlanResult result = planWaypoints(vegam_test::randomWaypoints(4, 4, seed), limits);
    ASSERT_TRUE(result.ok()) << result.data.message;
    const value_type dt = result.trajectory->duration() / kSteps;
    for (int k = 1; k < kSteps && result.trajectory->duration() > dt; ++k) {
      const Parameterizer& last = *result.trajectory;
      const Vector times = last.waypointTimes();
      Vectors ahead;
      for (Eigen::Index i = 0; i < times.size(); ++i)
        if (times[i] > dt + 1e-9) ahead.push_back(last.evalSingle(times[i]));
      const JointState start = last.jointState(dt);
      result = planWaypoints(ahead, limits, start, JointState{});
      ASSERT_TRUE(result.ok()) << "step " << k << ": " << result.data.message;
      expectSameState(result.trajectory->jointState(0), start);
      EXPECT_LT(worstRatio(*result.trajectory, limits), 1.0015) << "step " << k;
    }
  }
}

TEST(JointStates, PositionsAddWaypoints) {
  const LinearConstraintPtrs limits = jointLimits(2, true);
  const Vectors waypoints{Vector::Zero(2), Vector::Ones(2)};
  JointState start, end;
  start.position = Vector::Constant(2, -0.5);
  end.position = Vector::Constant(2, 1.5);
  const PlanResult both = planWaypoints(waypoints, limits, start, end);
  ASSERT_TRUE(both.ok()) << both.data.message;
  EXPECT_EQ(both.trajectory->waypointTimes().size(), 4);
  EXPECT_LT((both.trajectory->evalSingle(0) - start.position).norm(), 1e-12);
  // The same position as a waypoint is that waypoint.
  start.position = waypoints.front();
  const PlanResult same = planWaypoints(waypoints, limits, start, JointState{});
  ASSERT_TRUE(same.ok());
  EXPECT_EQ(same.trajectory->waypointTimes().size(), 2);
  EXPECT_EQ(same.trajectory->duration(), planWaypoints(waypoints, limits).trajectory->duration());
  // Positions of both states need no waypoints.
  EXPECT_TRUE(planWaypoints({}, limits, start, end).ok());
  EXPECT_TRUE(planWaypoints({waypoints[1]}, limits, start, JointState{}).ok());
  EXPECT_EQ(planWaypoints({}, limits, start, JointState{}).status(), ReturnCode::ERR_INVALID_INPUT);
}

TEST(JointStates, DuplicateToleranceIsAbsolute) {
  // It once grew with the position, and dropped waypoints that are far from that of the state.
  const LinearConstraintPtrs limits = jointLimits(1, true);
  const auto at = [](value_type x) -> Vector { return Vector::Constant(1, x); };
  JointState state;
  state.position = at(100);
  ZuegigOptions options;
  options.duplicate_tolerance = 0.01;
  const auto count = [&](value_type near, const ZuegigOptions& o) {
    const PlanResult start = planWaypoints({at(near), at(102)}, limits, state, JointState{}, o);
    const PlanResult end = planWaypoints({at(98), at(near)}, limits, JointState{}, state, o);
    EXPECT_TRUE(start.ok() && end.ok()) << start.data.message << end.data.message;
    EXPECT_EQ(start.trajectory->waypointTimes().size(), end.trajectory->waypointTimes().size());
    return start.trajectory->waypointTimes().size();
  };
  EXPECT_EQ(count(100.5, options), 3);
  EXPECT_EQ(count(100.005, options), 2);
  EXPECT_EQ(count(100 + 1e-12, ZuegigOptions{}), 2);
  // Never further from a waypoint than the allowed deviation
  options.max_path_deviation = 1e-4;
  EXPECT_EQ(count(100.005, options), 3);
}

TEST(JointStates, AWaypointEqualToTheStateIsEnough) {
  const LinearConstraintPtrs limits = jointLimits(2, true);
  JointState state;
  state.position = Vector::Ones(2);
  for (const value_type offset : {0.0, 1e-12}) {
    const Vectors waypoint{Vector::Constant(2, 1 + offset)};
    for (const bool atStart : {true, false}) {
      const PlanResult rest = atStart ? planWaypoints(waypoint, limits, state, JointState{})
                                      : planWaypoints(waypoint, limits, JointState{}, state);
      ASSERT_TRUE(rest.ok()) << rest.data.message;
      EXPECT_EQ(rest.trajectory->duration(), 0);
    }
    // Stop, and move back
    JointState running = state;
    running.velocity = Vector::Constant(2, 0.5);
    const PlanResult stop = planWaypoints(waypoint, limits, running, JointState{});
    ASSERT_TRUE(stop.ok()) << stop.data.message;
    EXPECT_GT(stop.trajectory->duration(), 0.1);
  }
}

TEST(JointStates, MovesBackToTheSamePosition) {
  // Equal positions with different velocities need a motion away and back.
  const LinearConstraintPtrs limits = jointLimits(1, true);
  const Vectors waypoints{Vector::Zero(1), Vector::Zero(1)};
  const Vector v = Vector::Constant(1, 0.5);
  const PlanResult result = planWaypoints(waypoints, limits, movingJoints(v), movingJoints(-v));
  ASSERT_TRUE(result.ok()) << result.data.message;
  const Parameterizer& t = *result.trajectory;
  EXPECT_GT(t.duration(), 0.1);
  EXPECT_NEAR(t.evalSingle(0, 1)[0], 0.5, 1e-9);
  EXPECT_NEAR(t.evalSingle(t.duration(), 1)[0], -0.5, 1e-9);
  EXPECT_NEAR(t.evalSingle(t.duration())[0], 0, 1e-9);
  EXPECT_LT(worstRatio(t, limits), 1.0015);
}

TEST(JointStates, ReportsStatesOutsideTheLimits) {
  const LinearConstraintPtrs limits = jointLimits(2, true);
  const Vectors waypoints{Vector::Zero(2), Vector::Ones(2)};
  const Vector zero = Vector::Zero(2);
  const auto at = [](value_type a, value_type b) -> Vector {
    return (Vector(2) << a, b).finished();
  };
  const std::vector<JointState> invalid{
      movingJoints(at(0.5, 2.5)),             // too fast
      movingJoints(zero, at(0, -5.5)),        // too much acceleration
      movingJoints(at(0, 1.95), at(0, 4.9)),  // must exceed the velocity limit before it can stop
      movingJoints(Vector::Zero(3)), movingJoints(at(0, kNaN))};
  for (std::size_t i = 0; i < invalid.size(); ++i) {
    SCOPED_TRACE(i);
    const PlanResult start = planWaypoints(waypoints, limits, invalid[i], JointState{});
    EXPECT_EQ(start.status(), ReturnCode::ERR_INVALID_INPUT);
    EXPECT_FALSE(start.trajectory);
    EXPECT_TRUE(contains(start, "start")) << start.data.message;
    JointState mirrored = invalid[i];
    mirrored.acceleration = -mirrored.acceleration;
    const PlanResult end = planWaypoints(waypoints, limits, JointState{}, mirrored);
    EXPECT_EQ(end.status(), ReturnCode::ERR_INVALID_INPUT);
    EXPECT_TRUE(contains(end, "end")) << end.data.message;
  }
  // The message is about the state, not about the limits
  JointState wrongSize;
  wrongSize.position = Vector::Zero(3);
  const PlanResult start = planWaypoints(waypoints, limits, wrongSize, JointState{});
  EXPECT_TRUE(contains(start, "start state has 3 values, but the waypoints have 2"));
  const PlanResult end = planWaypoints(waypoints, limits, JointState{}, wrongSize);
  EXPECT_TRUE(contains(end, "end state has 3 values, but the waypoints have 2"));
  for (const bool cycle : {false, true}) {
    ZuegigOptions timed;
    (cycle ? timed.cycle_time : timed.duration) = cycle ? 0.004 : 5;
    const PlanResult result =
        planWaypoints(waypoints, limits, movingJoints(at(0.1, 0.1)), JointState{}, timed);
    EXPECT_EQ(result.status(), ReturnCode::ERR_INVALID_INPUT);
  }
  // No room to stop before the position bound.
  ZuegigOptions bounded;
  bounded.upper_bound = Vector::Constant(2, 1.01);
  JointState fast = movingJoints(at(1.9, 0));
  fast.position = at(0.98, 0);
  const PlanResult stuck = planWaypoints({Vector::Zero(2)}, limits, fast, JointState{}, bounded);
  EXPECT_EQ(stuck.status(), ReturnCode::ERR_FAIL_FEASIBLE);
  EXPECT_TRUE(planWaypoints({Vector::Zero(2)}, limits, fast, JointState{}).ok());
}

TEST(States, OfATrajectory) {
  const auto path = spline(3, 4, 9);
  const PlanResult result = plan(path, jointLimits(3, true));
  ASSERT_TRUE(result.ok());
  const Parameterizer& t = *result.trajectory;
  const value_type now = 0.4 * t.duration();
  const JointState joint = t.jointState(now);
  EXPECT_EQ(joint.position, t.evalSingle(now, 0));
  EXPECT_EQ(joint.velocity, t.evalSingle(now, 1));
  EXPECT_EQ(joint.acceleration, t.evalSingle(now, 2));
  const PathState along = t.pathState(now);
  ASSERT_TRUE(along.position.has_value());
  const Vector dq = path->evalSingle(*along.position, 1),
               ddq = path->evalSingle(*along.position, 2);
  EXPECT_LT((joint.velocity - dq * along.velocity).norm(), 1e-12);
  EXPECT_LT(
      (joint.acceleration - dq * along.acceleration - ddq * along.velocity * along.velocity).norm(),
      1e-10);
  for (const value_type time : {-1e-3, t.duration() + 1e-3, kNaN}) {
    EXPECT_THROW(t.jointState(time), std::invalid_argument) << time;
    EXPECT_THROW(t.pathState(time), std::invalid_argument) << time;
  }
}

TEST(States, CompareByValue) {
  JointState a = movingJoints(Vector::Ones(2));
  EXPECT_EQ(a, movingJoints(Vector::Ones(2)));
  EXPECT_NE(a, movingJoints(Vector::Ones(3)));
  EXPECT_NE(a, JointState{});
  PathState b = moving(0.5);
  EXPECT_EQ(b, moving(0.5));
  b.position = 0;
  EXPECT_NE(b, moving(0.5));
}

TEST(PathStates, MovingEndZeroVelNonzeroAccelGenericRefreshPreservesEndAccel) {
  struct PosDepGenericSecondOrder : LinearConstraint {
    PosDepGenericSecondOrder() : LinearConstraint(1, 1, false, false, false) {}
    bool isPositionDependent() const override { return true; }
    void computeParamsImpl(const GeometricPath& p, const Vector& g, Vectors& a, Vectors& b,
                           Vectors& c, Matrices& F, Vectors& gv, Bounds&, Bounds&) const override {
      const Eigen::Index n = g.size();
      a = p.eval(g, 1);
      b = p.eval(g, 2);
      c.assign(static_cast<std::size_t>(n), Vector::Zero(1));
      F.assign(static_cast<std::size_t>(n), Matrix::Ones(1, 1));
      gv.resize(static_cast<std::size_t>(n));
      for (Eigen::Index i = 0; i < n; ++i)
        gv[static_cast<std::size_t>(i)] =
            Vector::Constant(1, 3.0 + 2.0 * std::sin(3.14159265358979323846 * g[i]));
    }
  };

  const auto path = line(1, 1.0);
  const LinearConstraintPtrs limits{
      std::make_shared<constraint::JointVelocity>(Vector::Constant(1, 3.0)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(1, 6.0)),
      std::make_shared<constraint::JointJerk>(Vector::Constant(1, 30.0)),
      std::make_shared<PosDepGenericSecondOrder>(),
  };
  PlanOptions opts = strictPlanOptions();
  opts.algorithm = PlanOptions::Algorithm::TOPPRA3;
  opts.fast_mode = false;
  opts.enforcement.enabled = false;
  opts.intervals = 20;

  const PathState start = moving(0.0, 0.8);
  const PlanResult res = plan(path, limits, start, PathState{}, opts);
  ASSERT_TRUE(res.ok()) << res.data.message;
  EXPECT_NEAR(res.trajectory->pathState(0.0).acceleration, 0.8, 1e-6);
}

TEST(PathStates, EndIntervalSpeedFloorCappedOnDerivativeSpike) {
  // ||q'(0)|| = 0.2 lets start.velocity = 1.0 (joint speed 0.2 <= 2.0), while q'(s) spikes to
  // 25 inside interval 0 (s in [0, 0.1]), forcing vMax = 2.0 / 25 = 0.08 < 0.05 * 1.0?
  // Use ||q'(s)|| peaking at 60 inside interval 0 so vMax = 2.0 / 60 = 0.0333 < 0.05 * 1.0.
  struct SpikePath : GeometricPath {
    SpikePath() : GeometricPath(1) {}
    Bound pathInterval() const override { return Bound(0.0, 1.0); }
    Vector evalSingle(value_type s, int order = 0) const override {
      constexpr value_type kA = 60.0, kW = 0.02, kC = 0.05;
      // q'(s) = 0.2 + kA * exp(-((s - kC)/kW)^2)
      const value_type z = (s - kC) / kW;
      const value_type e = std::exp(-z * z);
      Vector out(1);
      if (order == 0) {
        out[0] = 0.2 * s + 0.5 * kA * kW * std::sqrt(3.14159265358979323846) *
                               (std::erf(z) - std::erf(-kC / kW));
      } else if (order == 1) {
        out[0] = 0.2 + kA * e;
      } else if (order == 2) {
        out[0] = kA * e * (-2.0 * z / kW);
      } else if (order == 3) {
        out[0] = kA * e * (4.0 * z * z - 2.0) / (kW * kW);
      } else {
        out[0] = 0.0;
      }
      return out;
    }
  };

  const auto path = std::make_shared<SpikePath>();
  const LinearConstraintPtrs limits{
      std::make_shared<constraint::JointVelocity>(Vector::Constant(1, 2.0)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(1, 500.0)),
      std::make_shared<constraint::JointJerk>(Vector::Constant(1, 100000.0)),
  };
  PlanOptions opts = strictPlanOptions();
  opts.algorithm = PlanOptions::Algorithm::TOPPRA3;
  opts.intervals = 10;
  opts.enforcement.grid_refinements = 0;

  // At s = 0, q'(0) = 0.2 + 60 * exp(-6.25) ~= 0.316; start.velocity = 1.0 gives qd(0) ~= 0.316.
  // Inside interval 0 at s = 0.05, q'(0.05) = 60.2, so vMax ~= 2.0 / 60.2 ~= 0.0332 < 0.05 * 1.0.
  const PlanResult res = plan(path, limits, moving(1.0, 0.0), PathState{}, opts);
  ASSERT_TRUE(res.ok()) << res.data.message;
  EXPECT_TRUE(res.data.limits_satisfied);
}

TEST(PathStates, MovingEndUnboundedJerkOnlyJointReturnsInvalidInput) {
  const double inf = std::numeric_limits<double>::infinity();
  auto path = std::make_shared<PiecewisePolyPath>(
      Matrices{(Matrix(2, 2) << 1.0, 0.0, 0.0, 0.0).finished()}, std::vector<double>{0.0, 1.0});
  Vector jMax(2);
  jMax << inf, 10.0;
  const LinearConstraintPtrs limits{std::make_shared<constraint::JointJerk>(jMax)};
  PlanOptions opts;
  opts.algorithm = PlanOptions::Algorithm::TOPPRA3;
  const PlanResult res = plan(path, limits, moving(0.5, 0.0), PathState{}, opts);
  EXPECT_EQ(res.status(), ReturnCode::ERR_INVALID_INPUT);
}
