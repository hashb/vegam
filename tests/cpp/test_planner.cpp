// vegam::plan, the entry point that does not throw, and the structured
// diagnostics of ParameterizationData.
#include <gtest/gtest.h>

#include <vegam/all.hpp>

#include "limit_ratio_helpers.hpp"

#include "test_options.hpp"

#include <random>
#include <stdexcept>

using namespace vegam;

namespace {

GeometricPathPtr spline(int dof, int nwp, unsigned seed) {
  std::minstd_rand g(seed);
  Vectors w;
  for (int i = 0; i < nwp; ++i) {
    Vector q(dof);
    for (int j = 0; j < dof; ++j)
      q[j] = 2.0 * (g() - g.min()) / static_cast<double>(g.max() - g.min()) - 1;
    w.push_back(q);
  }
  return PiecewisePolyPath::cubicSpline(w, Vector::LinSpaced(nwp, 0, 1),
                                        {BoundaryCond::Clamped, BoundaryCond::Clamped});
}

LinearConstraintPtrs jointLimits(int dof, bool jerk) {
  LinearConstraintPtrs c{std::make_shared<constraint::JointVelocity>(Vector::Constant(dof, 2)),
                         std::make_shared<constraint::JointAcceleration>(Vector::Constant(dof, 5))};
  if (jerk) c.push_back(std::make_shared<constraint::JointJerk>(Vector::Constant(dof, 30)));
  return c;
}

}  // namespace

TEST(Planner, SelectsAlgorithmAndReturnsTrajectoryWithDiagnostics) {
  const GeometricPathPtr path = spline(6, 5, 1);
  const PlanResult jerk = plan(path, jointLimits(6, true));
  ASSERT_TRUE(jerk.ok());
  EXPECT_NE(dynamic_cast<const parameterizer::QuinticSpline*>(jerk.trajectory.get()), nullptr);
  EXPECT_TRUE(jerk.data.limits_satisfied);
  EXPECT_GT(jerk.data.compute_time, 0);
  EXPECT_FALSE(jerk.data.stationary);
  EXPECT_FALSE(jerk.data.failure_position.has_value());
  ASSERT_TRUE(jerk.data.minimum_duration.has_value());
  EXPECT_NEAR(*jerk.data.minimum_duration, jerk.trajectory->duration(), 1e-12);
  // The limiting quantity: a constraint of the list, at a position on the path.
  EXPECT_TRUE(jerk.data.limiting_constraint.has_value() && *jerk.data.limiting_constraint >= 0 &&
              *jerk.data.limiting_constraint < 3);
  EXPECT_TRUE(jerk.data.limiting_position.has_value() && *jerk.data.limiting_position >= 0 &&
              *jerk.data.limiting_position <= 1);
  EXPECT_TRUE(jerk.data.max_limit_ratio.has_value() && *jerk.data.max_limit_ratio > 0.99 &&
              *jerk.data.max_limit_ratio <= 1 + 1e-4);

  const PlanResult second = plan(path, jointLimits(6, false));
  ASSERT_TRUE(second.ok());
  EXPECT_NE(dynamic_cast<const parameterizer::ConstAccel*>(second.trajectory.get()), nullptr);
  EXPECT_LT(second.trajectory->duration(), jerk.trajectory->duration());

  // The same as the algorithm, option by option.
  PlanOptions options;
  options.intervals = 60;
  options.cycle_time = 0.004;
  const PlanResult planned = plan(path, jointLimits(6, true), options);
  PlanOptions algoOptions;
  algoOptions.intervals = 60;
  algoOptions.cycle_time = 0.004;
  algorithm::TOPPRA3 algo(path, jointLimits(6, true), algoOptions);
  EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
  ASSERT_TRUE(planned.ok());
  EXPECT_EQ(planned.trajectory->duration(), algo.makeParameterizer()->duration());
  EXPECT_EQ(planned.data.gridpoints.size(), algo.parameterizationData().gridpoints.size());
}

TEST(Planner, ReportsInvalidInputsAndCallerExceptions) {
  const GeometricPathPtr path = spline(3, 4, 2);
  // A velocity limit for 4 joints on a path of 3.
  LinearConstraintPtrs wrongSize{std::make_shared<constraint::JointVelocity>(Vector::Ones(4)),
                                 std::make_shared<constraint::JointAcceleration>(Vector::Ones(3))};
  const PlanResult invalid = plan(path, wrongSize);
  EXPECT_EQ(invalid.status(), ReturnCode::ERR_INVALID_INPUT);
  EXPECT_FALSE(invalid.trajectory);
  EXPECT_NE(invalid.data.message.find("dof mismatch"), std::string::npos);
  EXPECT_EQ(std::string(toString(invalid.status())), "ERR_INVALID_INPUT");

  // Jerk limits with the second-order algorithm.
  PlanOptions toppra;
  toppra.algorithm = PlanOptions::Algorithm::TOPPRA;
  EXPECT_EQ(plan(path, jointLimits(3, true), toppra).status(), ReturnCode::ERR_INVALID_INPUT);
  EXPECT_EQ(plan(nullptr, jointLimits(3, true)).status(), ReturnCode::ERR_INVALID_INPUT);
  PlanOptions negative;
  negative.intervals = -1;
  EXPECT_EQ(plan(path, jointLimits(3, true), negative).status(), ReturnCode::ERR_INVALID_INPUT);

  // Inverse dynamics of the caller that fail.
  LinearConstraintPtrs throwing = jointLimits(3, false);
  throwing.push_back(std::make_shared<constraint::JointTorque>(
      [](const Vector&, const Vector&, const Vector&) -> Vector {
        throw std::runtime_error("dynamics model not loaded");
      },
      Vector::Constant(3, 10)));
  const PlanResult failed = plan(path, throwing);
  EXPECT_EQ(failed.status(), ReturnCode::ERR_UNKNOWN);
  EXPECT_EQ(failed.data.message, "dynamics model not loaded\n");

  // Reusing a direct algorithm instance after a successful solve must clear
  // stale status and limits_satisfied when a callback throws std::runtime_error.
  bool shouldThrow = false;
  LinearConstraintPtrs toggling = jointLimits(3, false);
  toggling.push_back(std::make_shared<constraint::JointTorque>(
      [&shouldThrow](const Vector&, const Vector&, const Vector& qdd) -> Vector {
        if (shouldThrow) throw std::runtime_error("sensor offline");
        return qdd;
      },
      Vector::Constant(3, 10)));
  algorithm::TOPPRA working(path, toggling);
  EXPECT_EQ(working.computePathParameterization(), ReturnCode::OK);
  EXPECT_TRUE(working.parameterizationData().limits_satisfied);
  shouldThrow = true;
  algorithm::TOPPRA failing(path, toggling, withIntervals(30));
  EXPECT_EQ(failing.computePathParameterization(), ReturnCode::ERR_UNKNOWN);
  EXPECT_EQ(failing.parameterizationData().status, ReturnCode::ERR_UNKNOWN);
  EXPECT_EQ(failing.makeParameterizer(), nullptr);
  EXPECT_FALSE(failing.parameterizationData().limits_satisfied);
  EXPECT_NE(failing.parameterizationData().message.find("sensor offline"), std::string::npos);
}

TEST(Planner, DiagnosticsLocateInfeasibility) {
  // A torque limit below gravity on part of the path: no motion can cross it.
  Vectors w{Vector::Constant(1, -1.0), Vector::Constant(1, 1.0)};
  auto path = PiecewisePolyPath::cubicSpline(w, Vector::LinSpaced(2, 0, 1),
                                             {BoundaryCond::Clamped, BoundaryCond::Clamped});
  LinearConstraintPtrs constraints = jointLimits(1, false);
  constraints.push_back(std::make_shared<constraint::JointTorque>(
      [](const Vector& q, const Vector&, const Vector& qdd) -> Vector {
        return (qdd + Vector::Constant(1, 2 * std::cos(q[0]))).eval();  // > 1 near q = 0
      },
      Vector::Constant(1, 1)));
  const PlanResult result = plan(path, constraints);
  EXPECT_TRUE(result.status() == ReturnCode::ERR_FAIL_CONTROLLABLE ||
              result.status() == ReturnCode::ERR_FAIL_FORWARD_PASS);
  EXPECT_FALSE(result.trajectory);
  EXPECT_FALSE(result.data.message.empty());
  ASSERT_TRUE(result.data.failure_position.has_value() &&
              std::isfinite(*result.data.failure_position));
  EXPECT_TRUE(*result.data.failure_position >= 0 && *result.data.failure_position <= 1);
  EXPECT_FALSE(result.data.minimum_duration.has_value());
}

TEST(Planner, DiagnosticsListRemediesAndPlannerKeepsBestAttempt) {
  // Coarse gridpoints and a single enforcement solve: the output exceeds its
  // limits until it is slowed down.
  const GeometricPathPtr path = spline(6, 6, 3);
  PlanOptions options;
  options.intervals = 6;
  options.enforcement.max_iterations = 2;
  options.enforcement.grid_refinements = 0;
  const PlanResult slowed = plan(path, jointLimits(6, true), options);
  EXPECT_TRUE(slowed.ok());
  EXPECT_GT(slowed.data.time_scaling, 1);
  EXPECT_NE(slowed.data.message.find("slowed down uniformly"), std::string::npos);

  // Without the slow-down nor the refinement, it is reported, with the best
  // attempt for the caller to decide.
  options.enforcement.uniform_slowdown = false;
  const PlanResult exceeded = plan(path, jointLimits(6, true), options);
  EXPECT_EQ(exceeded.status(), ReturnCode::ERR_LIMITS_NOT_SATISFIED);
  ASSERT_NE(exceeded.trajectory, nullptr);
  ASSERT_TRUE(exceeded.data.max_limit_ratio.has_value() && *exceeded.data.max_limit_ratio > 1);
  ASSERT_TRUE(exceeded.data.limiting_constraint.has_value() &&
              *exceeded.data.limiting_constraint >= 0);
  ASSERT_TRUE(exceeded.data.limiting_position.has_value() &&
              std::isfinite(*exceeded.data.limiting_position));
  // The limiting constraint at that position is indeed above its limit,
  // close to the reported ratio: find the time of that position.
  {
    const Parameterizer& traj = *exceeded.trajectory;
    const Vector ts = Vector::LinSpaced(200001, 0, traj.duration());
    Vector s, sd, sdd, sddd;
    traj.evalPathPosition(ts, s, sd, sdd, sddd);
    Eigen::Index i = 0;
    (s.array() - *exceeded.data.limiting_position).abs().minCoeff(&i);
    Vectors q, qd, qdd, qddd;
    traj.evalDerivatives(ts.segment(std::max<Eigen::Index>(0, i - 50), 101), q, qd, qdd, qddd);
    const LinearConstraintPtrs constraints = jointLimits(6, true);
    ASSERT_LT(*exceeded.data.limiting_constraint, static_cast<int>(constraints.size()));
    const LinearConstraint& c = *constraints[*exceeded.data.limiting_constraint];
    double near = 0;
    for (std::size_t k = 0; k < q.size(); ++k)
      near = std::max(near, limitRatio(c, 0, q[k], qd[k], qdd[k], qddd[k]));
    EXPECT_GT(near, 1);
    EXPECT_LE(std::abs(near - *exceeded.data.max_limit_ratio),
              0.05 * *exceeded.data.max_limit_ratio);
  }

  // Grid refinement, on the default gridpoints of a harder path.
  PlanOptions refine;
  refine.intervals = 8;
  const PlanResult refined = plan(spline(6, 10, 4), jointLimits(6, true), refine);
  EXPECT_TRUE(refined.ok());
  EXPECT_GT(refined.data.gridpoints.size(), 9);
  EXPECT_NE(refined.data.message.find("bisected"), std::string::npos);

  // A target duration below the optimum.
  PlanOptions tooFast;
  tooFast.duration = 0.01;
  const PlanResult fast = plan(path, jointLimits(6, true), tooFast);
  EXPECT_EQ(fast.status(), ReturnCode::ERR_TARGET_DURATION);
  EXPECT_NE(fast.trajectory, nullptr);
  EXPECT_TRUE(fast.data.minimum_duration.has_value() && *fast.data.minimum_duration > 0.01);
}

TEST(Planner, ReturnsStationaryTrajectoryForConstantPath) {
  auto still =
      PiecewisePolyPath::cubicSpline(Vectors(3, Vector::Ones(2)), Vector::LinSpaced(3, 0, 1),
                                     {BoundaryCond::Clamped, BoundaryCond::Clamped});
  const PlanResult result = plan(still, jointLimits(2, true));
  ASSERT_TRUE(result.ok());
  EXPECT_TRUE(result.data.stationary);
  EXPECT_EQ(result.trajectory->duration(), 0);
}

TEST(Planner, ReportsInfeasibilityWhenVelocityExcludesRest) {
  // The joints must keep moving forward at 0.5 or more, but the path starts
  // and ends at rest: the algorithms threw a std::runtime_error (neither an
  // invalid input nor a return code) when a joint was at rest at a
  // gridpoint.
  const GeometricPathPtr path = spline(2, 3, 5);
  LinearConstraintPtrs constraints{
      std::make_shared<constraint::JointVelocity>(
          constraint::Limits(Vector::Constant(2, 0.5), Vector::Constant(2, 1.0))),
      std::make_shared<constraint::JointAcceleration>(Vector::Ones(2))};
  algorithm::TOPPRA algo(path, constraints);
  ReturnCode rc = ReturnCode::OK;
  ASSERT_NO_THROW(rc = algo.computePathParameterization());
  EXPECT_TRUE(rc == ReturnCode::ERR_FAIL_CONTROLLABLE || rc == ReturnCode::ERR_FAIL_FORWARD_PASS);
  EXPECT_TRUE(algo.parameterizationData().failure_position.has_value() &&
              std::isfinite(*algo.parameterizationData().failure_position));
  EXPECT_EQ(plan(path, constraints).status(), rc);
}

TEST(Planner, RejectsConflictingNegativeAndUnsolvedCalls) {
  const GeometricPathPtr path = spline(3, 4, 7);
  const LinearConstraintPtrs second = jointLimits(3, false);

  // Conflicting gridpoints and intervals.
  {
    PlanOptions opts;
    opts.gridpoints = Vector::LinSpaced(11, 0, 1);
    opts.intervals = 20;
    EXPECT_EQ(plan(path, second, opts).status(), ReturnCode::ERR_INVALID_INPUT);
  }
  // toppra3 options are ignored whenever TOPPRA solves (reusable PlanOptions).
  {
    PlanOptions opts;
    opts.toppra3.max_iterations = 25;
    EXPECT_TRUE(plan(path, second, opts).ok());
    opts.algorithm = PlanOptions::Algorithm::TOPPRA;
    EXPECT_TRUE(plan(path, second, opts).ok());
  }
  // The algorithm classes report invalid options as a status, keep the options,
  // and ignore an algorithm that names the other class (E1).
  {
    PlanOptions negative;
    negative.intervals = -1;
    EXPECT_EQ(solve(algorithm::TOPPRA3(path, jointLimits(3, true), negative)),
              ReturnCode::ERR_INVALID_INPUT);
    PlanOptions both;
    both.gridpoints = Vector::LinSpaced(11, 0, 1);
    both.intervals = 20;
    algorithm::TOPPRA3 conflicting(path, jointLimits(3, true), both);
    EXPECT_EQ(conflicting.options(), both);
    EXPECT_EQ(conflicting.computePathParameterization(), ReturnCode::ERR_INVALID_INPUT);
    EXPECT_EQ(conflicting.computeFeasibleSets(), ReturnCode::ERR_INVALID_INPUT);
    EXPECT_NE(conflicting.parameterizationData().message.find("not both"), std::string::npos);
    EXPECT_EQ(conflicting.makeParameterizer(), nullptr);
    PlanOptions otherClass;
    otherClass.algorithm = PlanOptions::Algorithm::TOPPRA;
    EXPECT_EQ(solve(algorithm::TOPPRA3(path, jointLimits(3, true), otherClass)), ReturnCode::OK);
    otherClass.algorithm = PlanOptions::Algorithm::TOPPRA3;
    EXPECT_EQ(solve(algorithm::TOPPRA(path, second, otherClass)), ReturnCode::OK);
    PlanOptions jerkOptions;
    jerkOptions.algorithm = PlanOptions::Algorithm::TOPPRA;
    jerkOptions.toppra3.max_iterations = 25;
    EXPECT_EQ(solve(algorithm::TOPPRA(path, second, jerkOptions)), ReturnCode::OK);
    // Jerk limits still need TOPPRA3.
    algorithm::TOPPRA jerk(path, jointLimits(3, true));
    EXPECT_EQ(jerk.computePathParameterization(), ReturnCode::ERR_INVALID_INPUT);
    EXPECT_NE(jerk.parameterizationData().message.find("Use TOPPRA3"), std::string::npos);
    // A null path or constraint.
    EXPECT_EQ(solve(algorithm::TOPPRA(nullptr, second)), ReturnCode::ERR_INVALID_INPUT);
    EXPECT_EQ(solve(algorithm::TOPPRA3(path, {nullptr})), ReturnCode::ERR_INVALID_INPUT);

    PlanOptions options;
    options.intervals = 20;
    options.cycle_time = 0.004;
    options.toppra3.max_iterations = 25;
    algorithm::TOPPRA3 algo(path, jointLimits(3, true), options);
    EXPECT_EQ(algo.options(), options);
    EXPECT_EQ(algo.makeParameterizer(), nullptr);
    EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
    EXPECT_NE(algo.makeParameterizer(), nullptr);
  }
  // A failed solve has no trajectory either.
  {
    LinearConstraintPtrs infeasible{
        std::make_shared<constraint::JointVelocity>(
            constraint::Limits(Vector::Constant(3, 0.5), Vector::Constant(3, 1.0))),
        std::make_shared<constraint::JointAcceleration>(Vector::Ones(3))};
    algorithm::TOPPRA algo(path, infeasible);
    EXPECT_EQ(algo.computePathParameterization(), ReturnCode::ERR_FAIL_CONTROLLABLE);
    EXPECT_EQ(algo.makeParameterizer(), nullptr);
  }
}

TEST(Planner, OptionEqualityDetectsChangesToEveryField) {
  static_assert(std::is_same_v<Vectors, std::vector<Vector>>);
  static_assert(std::is_same_v<Matrices, std::vector<Matrix>>);
  static_assert(std::is_same_v<Bounds, std::vector<Bound>>);
  static_assert(!std::is_base_of_v<algorithm::TOPPRA, algorithm::TOPPRA3>);
  static_assert(std::is_base_of_v<PathParameterizationAlgorithm, algorithm::TOPPRA>);
  static_assert(std::is_base_of_v<PathParameterizationAlgorithm, algorithm::TOPPRA3>);
  static_assert(!std::is_base_of_v<GeometricPath, Parameterizer>);

  auto checkFields = [](const auto& base) {
    const auto unchanged = base;
    EXPECT_EQ(unchanged, base);
    EXPECT_FALSE(unchanged != base);
    return [base](auto mutate) {
      auto copy = base;
      mutate(copy);
      EXPECT_NE(copy, base);
      EXPECT_FALSE(copy == base);
    };
  };
  {
    auto checkField = checkFields(LimitEnforcementOptions{});
    checkField([](auto& o) { o.enabled = !o.enabled; });
    checkField([](auto& o) { o.max_iterations += 1; });
    checkField([](auto& o) { o.tolerance *= 2; });
    checkField([](auto& o) { o.grid_refinements += 1; });
    checkField([](auto& o) { o.uniform_slowdown = !o.uniform_slowdown; });
  }
  {
    auto checkField = checkFields(algorithm::TOPPRA3Options{});
    checkField([](auto& o) { o.max_iterations += 1; });
    checkField([](auto& o) { o.tolerance *= 2; });
    checkField([](auto& o) { o.zero_end_acceleration = !o.zero_end_acceleration; });
  }
  {
    auto checkField = checkFields(PathSmoothingOptions{});
    checkField([](auto& o) { o.samples = 50; });
    checkField([](auto& o) { o.max_iterations += 1; });
    checkField([](auto& o) { o.tolerance *= 2; });
    checkField([](auto& o) { o.lower_bound = Vector::Zero(2); });
    checkField([](auto& o) { o.upper_bound = Vector::Ones(2); });
  }
  {
    auto checkField = checkFields(PlanOptions{});
    checkField([](auto& o) { o.algorithm = PlanOptions::Algorithm::TOPPRA3; });
    checkField([](auto& o) { o.gridpoints = Vector::LinSpaced(5, 0, 1); });
    checkField([](auto& o) { o.intervals = 20; });
    checkField([](auto& o) { o.enforcement.enabled = false; });
    checkField([](auto& o) { o.toppra3.max_iterations = 25; });
    checkField([](auto& o) { o.duration = 2.0; });
    checkField([](auto& o) { o.cycle_time = 0.004; });
    checkField([](auto& o) { o.output = OutputType::QuinticSpline; });
  }
  {
    auto checkField = checkFields(BlendedWaypointsOptions{});
    checkField([](auto& o) { o.lower_bound = Vector::Zero(2); });
    checkField([](auto& o) { o.upper_bound = Vector::Ones(2); });
    checkField([](auto& o) { o.collinear_tolerance = 0.0; });
  }
}
