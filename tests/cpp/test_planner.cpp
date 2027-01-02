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
              *jerk.data.max_limit_ratio <= 1 + fastPlanOptions().enforcement.tolerance);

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
  EXPECT_NEAR(planned.trajectory->duration(), algo.makeParameterizer()->duration(), 1e-12);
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

  // Empty waypoints with a non-empty end state must not dereference all.back().
  const PlanResult emptyWithEnd =
      planWaypoints({}, jointLimits(3, true), JointState{}, JointState{Vector::Zero(3), {}, {}});
  EXPECT_EQ(emptyWithEnd.status(), ReturnCode::ERR_INVALID_INPUT);
  EXPECT_FALSE(emptyWithEnd.trajectory);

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

// A subclass can override its limits, which planWaypoints() would not see.
TEST(Planner, WaypointsRejectSubclassesOfJointLimits) {
  struct HalfVelocity : constraint::JointVelocity {
    using JointVelocity::JointVelocity;
    void limitRatios(const Eigen::Ref<const Vector>& s, const Eigen::Ref<const Matrix>& q,
                     const Eigen::Ref<const Matrix>& qd, const Eigen::Ref<const Matrix>& qdd,
                     const Eigen::Ref<const Matrix>& qddd, Matrix& ratios) const override {
      JointVelocity::limitRatios(s, q, qd, qdd, qddd, ratios);
      ratios *= 2;
    }
  };
  struct Acceleration : constraint::JointAcceleration {
    using JointAcceleration::JointAcceleration;
  };
  struct Jerk : constraint::JointJerk {
    using JointJerk::JointJerk;
  };
  const Vectors waypoints{Vector::Zero(2), Vector::Constant(2, 3)};
  const LinearConstraintPtrs limits = jointLimits(2, true);
  ASSERT_TRUE(planWaypoints(waypoints, limits).ok());
  const LinearConstraintPtrs subclasses{
      std::make_shared<HalfVelocity>(Vector::Constant(2, 2)),
      std::make_shared<Acceleration>(Vector::Constant(2, 5)),
      std::make_shared<Jerk>(Vector::Constant(2, 30)),
  };
  for (std::size_t i = 0; i < limits.size(); ++i) {
    SCOPED_TRACE(i);
    LinearConstraintPtrs constraints = limits;
    constraints[i] = subclasses[i];
    const PlanResult result = planWaypoints(waypoints, constraints);
    EXPECT_EQ(result.status(), ReturnCode::ERR_INVALID_INPUT);
    EXPECT_EQ(result.trajectory, nullptr);
    EXPECT_NE(result.data.message.find("subclass"), std::string::npos) << result.data.message;
  }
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
  EXPECT_EQ(exceeded.trajectory, nullptr);
  ASSERT_NE(exceeded.best_attempt, nullptr);
  ASSERT_TRUE(exceeded.data.max_limit_ratio.has_value() && *exceeded.data.max_limit_ratio > 1);
  ASSERT_TRUE(exceeded.data.limiting_constraint.has_value() &&
              *exceeded.data.limiting_constraint >= 0);
  ASSERT_TRUE(exceeded.data.limiting_position.has_value() &&
              std::isfinite(*exceeded.data.limiting_position));
  // The limiting constraint at that position is indeed above its limit,
  // close to the reported ratio: find the time of that position.
  {
    const Parameterizer& traj = *exceeded.best_attempt;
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

  // Grid refinement, on a coarse grid of a harder path.
  PlanOptions refine;
  refine.intervals = 4;
  refine.enforcement.max_iterations = 1;
  const PlanResult refined = plan(spline(6, 10, 4), jointLimits(6, true), refine);
  EXPECT_TRUE(refined.ok());
  EXPECT_GT(refined.data.gridpoints.size(), 5);
  EXPECT_NE(refined.data.message.find("bisected"), std::string::npos);

  // A target duration below the optimum.
  PlanOptions tooFast;
  tooFast.duration = 0.01;
  const PlanResult fast = plan(path, jointLimits(6, true), tooFast);
  EXPECT_EQ(fast.status(), ReturnCode::ERR_TARGET_DURATION);
  EXPECT_EQ(fast.trajectory, nullptr);
  EXPECT_NE(fast.best_attempt, nullptr);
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
    checkField([](auto& o) { o.samples_per_segment += 8; });
  }
  {
    auto checkField = checkFields(algorithm::TOPPRA3Options{});
    checkField([](auto& o) { o.max_iterations += 1; });
    checkField([](auto& o) { o.tolerance *= 2; });
    checkField([](auto& o) { o.zero_end_acceleration = !o.zero_end_acceleration; });
    checkField([](auto& o) { o.stop_at_first_valid = !o.stop_at_first_valid; });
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
    checkField([](auto& o) { o.fast_mode = false; });
  }
  {
    auto checkField = checkFields(BlendedWaypointsOptions{});
    checkField([](auto& o) { o.lower_bound = Vector::Zero(2); });
    checkField([](auto& o) { o.upper_bound = Vector::Ones(2); });
    checkField([](auto& o) { o.collinear_tolerance = 0.0; });
    checkField([](auto& o) { o.duplicate_tolerance = 0.0; });
  }
}

TEST(Planner, DefaultPlanOptionsAndPlanHardening) {
  // Struct defaults match fastPlanOptions() so PlanOptions{} and plan() behave identically.
  const PlanOptions raw;
  EXPECT_TRUE(raw.fast_mode);
  EXPECT_EQ(raw.enforcement.max_iterations, 5);
  EXPECT_DOUBLE_EQ(raw.enforcement.tolerance, 5e-4);
  EXPECT_EQ(raw.enforcement.grid_refinements, 2);
  EXPECT_TRUE(raw.enforcement.uniform_slowdown);
  EXPECT_EQ(raw.toppra3.max_iterations, 50);
  EXPECT_DOUBLE_EQ(raw.toppra3.tolerance, 1e-3);
  EXPECT_TRUE(raw.toppra3.zero_end_acceleration);

  // fastPlanOptions() returns the exact same default configuration.
  const PlanOptions def = fastPlanOptions();
  EXPECT_EQ(def, raw);

  // Fluent with* builders chain on rvalues and do not mutate lvalues.
  const PlanOptions chained = fastPlanOptions()
                                  .withCycleTime(0.004)
                                  .withDuration(2.0)
                                  .withIntervals(80)
                                  .withAlgorithm(PlanOptions::Algorithm::TOPPRA3)
                                  .withOutput(OutputType::QuinticSpline)
                                  .withFastMode(false);
  EXPECT_DOUBLE_EQ(chained.cycle_time, 0.004);
  EXPECT_DOUBLE_EQ(chained.duration, 2.0);
  EXPECT_EQ(chained.intervals, 80);
  EXPECT_EQ(chained.algorithm, PlanOptions::Algorithm::TOPPRA3);
  EXPECT_EQ(chained.output, OutputType::QuinticSpline);
  EXPECT_FALSE(chained.fast_mode);
  EXPECT_EQ(chained.enforcement.max_iterations, 5);
  EXPECT_EQ(chained.toppra3.max_iterations, 50);
  const PlanOptions copy = def.withCycleTime(0.004)
                               .withGridpoints(Vector::LinSpaced(5, 0.0, 1.0))
                               .withEnforcement(LimitEnforcementOptions{})
                               .withToppra3(algorithm::TOPPRA3Options{})
                               .withFastMode(false);
  EXPECT_DOUBLE_EQ(def.cycle_time, 0.0);
  EXPECT_TRUE(def.fast_mode);
  EXPECT_DOUBLE_EQ(copy.cycle_time, 0.004);
  EXPECT_FALSE(copy.fast_mode);
  EXPECT_EQ(copy.gridpoints.size(), 5);
  EXPECT_EQ(copy.enforcement, LimitEnforcementOptions{});
  EXPECT_EQ(copy.toppra3, algorithm::TOPPRA3Options{});

  const GeometricPathPtr cleanPath = spline(4, 5, 11);
  const algorithm::TOPPRA3 directAlgo(cleanPath, jointLimits(4, true));
  EXPECT_EQ(directAlgo.options(), PlanOptions());
  const PlanResult cleanRes = plan(cleanPath, jointLimits(4, true));
  ASSERT_TRUE(cleanRes.ok());
  EXPECT_TRUE(cleanRes.data.warnings.empty());

  // Exact 4-waypoint BlendedPath with a 4.43e-9 rad near-duplicate final segment.
  Vectors microWps{
      (Vector(2) << -2.30809143357843, -0.902173403561783).finished(),
      (Vector(2) << -1.80068080838772, 0.0661203687149378).finished(),
      (Vector(2) << -1.14145345862876, -0.818522665510496).finished(),
      (Vector(2) << -1.14145345537546, -0.818522662507036).finished(),
  };
  const LinearConstraintPtrs microLims{
      std::make_shared<constraint::JointVelocity>((Vector(2) << 1.810085, 1.346463).finished()),
      std::make_shared<constraint::JointAcceleration>((Vector(2) << 6.765948, 8.427436).finished()),
      std::make_shared<constraint::JointJerk>((Vector(2) << 59.35232, 99.38513).finished()),
  };
  // Default BlendedWaypoints collapses the 4.43e-9 rad near-duplicate cleanly at construction.
  const auto microPathClean = PiecewisePolyPath::blendedWaypoints(microWps, 0.02);
  const PlanResult cleanMicroRes = plan(microPathClean, microLims);
  ASSERT_TRUE(cleanMicroRes.ok()) << cleanMicroRes.data.message;
  EXPECT_TRUE(cleanMicroRes.data.warnings.empty());
  const Bound mi = microPathClean->pathInterval();
  const Vector q0 = cleanMicroRes.trajectory->evalSingle(0.0, 0);
  const Vector q1 = cleanMicroRes.trajectory->evalSingle(cleanMicroRes.trajectory->duration(), 0);
  EXPECT_LE((q0 - microPathClean->evalSingle(mi[0], 0)).cwiseAbs().maxCoeff(), 1e-7);
  EXPECT_LE((q1 - microPathClean->evalSingle(mi[1], 0)).cwiseAbs().maxCoeff(), 1e-7);
  const double tEnd = cleanMicroRes.trajectory->timeAtPathPosition(mi[1]);
  EXPECT_TRUE(std::isfinite(tEnd));
  EXPECT_NEAR(tEnd, cleanMicroRes.trajectory->duration(), 1e-6);

  // Sharp path-varying slowdown zone: denser auto-grid keeps dense ratios <= 1.005.
  auto scaleFn = [](value_type s) -> value_type {
    if (s <= 0.25) return 1.0;
    if (s < 0.30) return 1.0 + (0.17518 - 1.0) * (s - 0.25) / 0.05;
    if (s <= 0.70) return 0.17518;
    if (s < 0.75) return 0.17518 + (1.0 - 0.17518) * (s - 0.70) / 0.05;
    return 1.0;
  };
  const GeometricPathPtr varyPath = spline(5, 4, 17);
  const Vector vMax = Vector::Constant(5, 2.0);
  const Vector aMax = Vector::Constant(5, 6.0);
  const Vector jMax = Vector::Constant(5, 50.0);
  const LinearConstraintPtrs varyLims{
      std::make_shared<constraint::JointVelocity>(constraint::Limits(
          5,
          constraint::symmetricLimits([=](value_type s) { return (vMax * scaleFn(s)).eval(); }))),
      std::make_shared<constraint::JointAcceleration>(constraint::Limits(
          5,
          constraint::symmetricLimits([=](value_type s) { return (aMax * scaleFn(s)).eval(); }))),
      std::make_shared<constraint::JointJerk>(constraint::Limits(
          5,
          constraint::symmetricLimits([=](value_type s) { return (jMax * scaleFn(s)).eval(); }))),
  };
  const PlanResult varyRes = plan(varyPath, varyLims);
  ASSERT_TRUE(varyRes.ok()) << varyRes.data.message;
  const Vector ts = Vector::LinSpaced(2001, 0.0, varyRes.trajectory->duration());
  Matrix q(5, ts.size()), qd(5, ts.size()), qdd(5, ts.size()), qddd(5, ts.size());
  Vector sVals(ts.size());
  varyRes.trajectory->evalDerivatives(ts, q, qd, qdd, qddd, &sVals);
  double maxVr = 0.0, maxAr = 0.0;
  for (Eigen::Index k = 0; k < ts.size(); ++k) {
    const double sc = scaleFn(sVals[k]);
    maxVr = std::max(maxVr, qd.col(k).cwiseAbs().maxCoeff() / (2.0 * sc));
    maxAr = std::max(maxAr, qdd.col(k).cwiseAbs().maxCoeff() / (6.0 * sc));
  }
  EXPECT_LE(maxVr, 1.005);
  EXPECT_LE(maxAr, 1.005);

  // Second-order TOPPRA with position-dependent constraints gets at least 100 intervals (101 pts).
  const LinearConstraintPtrs varyLims2{varyLims[0], varyLims[1]};
  const PlanResult varyRes2 = plan(varyPath, varyLims2);
  ASSERT_TRUE(varyRes2.ok()) << varyRes2.data.message;
  EXPECT_GE(varyRes2.data.gridpoints.size(), 101);

  // Cycle quantization stays strictly within 1e-6 ticks even past 4500 cycles.
  // 4.514 + 3e-9 s = 4514 + 3e-6 ticks: old 1e-9 * ratio tolerance (4.514e-6) wrongly
  // snapped down to 4.514 s (< target); tightened tolerance rounds up to 4.515 s.
  PlanOptions cycOpts = fastPlanOptions();
  cycOpts.cycle_time = 0.001;
  cycOpts.duration = 4.514 + 3.0e-9;
  const PlanResult cycRes = plan(cleanPath, jointLimits(4, true), cycOpts);
  ASSERT_TRUE(cycRes.ok()) << cycRes.data.message;
  EXPECT_GE(cycRes.trajectory->duration(), cycOpts.duration);
  const double ticks = cycRes.trajectory->duration() / cycOpts.cycle_time;
  EXPECT_NEAR(ticks, 4515.0, 1e-6);

  // Within 1e-12 * ratio (~4.5e-9 ticks) is treated as already aligned.
  cycOpts.duration = 4.514 + 1.0e-12;
  const PlanResult alignedRes = plan(cleanPath, jointLimits(4, true), cycOpts);
  ASSERT_TRUE(alignedRes.ok()) << alignedRes.data.message;
  EXPECT_NEAR(alignedRes.trajectory->duration() / cycOpts.cycle_time, 4514.0, 1e-6);
}

TEST(Planner, StrictPlanOptionsAndNearBreakpointSnap) {
  // Struct defaults and fastPlanOptions() match identically.
  const PlanOptions raw;
  EXPECT_EQ(raw.enforcement.samples_per_segment, 4);
  const PlanOptions def = fastPlanOptions();
  EXPECT_EQ(def, raw);

  // strictPlanOptions() returns the higher-budget, denser-verification preset.
  const PlanOptions cons = strictPlanOptions();
  EXPECT_FALSE(cons.fast_mode);
  EXPECT_TRUE(cons.enforcement.enabled);
  EXPECT_EQ(cons.enforcement.max_iterations, 15);
  EXPECT_DOUBLE_EQ(cons.enforcement.tolerance, 1e-4);
  EXPECT_EQ(cons.enforcement.grid_refinements, 5);
  EXPECT_TRUE(cons.enforcement.uniform_slowdown);
  EXPECT_EQ(cons.enforcement.samples_per_segment, 32);
  EXPECT_EQ(cons.toppra3.max_iterations, 80);
  EXPECT_DOUBLE_EQ(cons.toppra3.tolerance, 1e-4);
  EXPECT_TRUE(cons.toppra3.zero_end_acceleration);

  // Fluent with* builders chain cleanly on strictPlanOptions().
  const PlanOptions chained =
      strictPlanOptions().withCycleTime(0.004).withAlgorithm(PlanOptions::Algorithm::TOPPRA3);
  EXPECT_DOUBLE_EQ(chained.cycle_time, 0.004);
  EXPECT_EQ(chained.algorithm, PlanOptions::Algorithm::TOPPRA3);
  EXPECT_FALSE(chained.fast_mode);
  EXPECT_EQ(chained.enforcement.samples_per_segment, 32);
  EXPECT_EQ(chained.toppra3.max_iterations, 80);

  // fast_mode controls fast solver heuristics independently of tolerance for TOPPRA3.
  const GeometricPathPtr modePath = spline(4, 6, 19);
  {
    const PlanOptions fastOpts =
        PlanOptions{}.withAlgorithm(PlanOptions::Algorithm::TOPPRA3).withFastMode(true);
    const PlanOptions strictOpts =
        fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::TOPPRA3).withFastMode(false);
    const PlanResult rFast = plan(modePath, jointLimits(4, true), fastOpts);
    const PlanResult rStrict = plan(modePath, jointLimits(4, true), strictOpts);
    ASSERT_TRUE(rFast.ok()) << rFast.data.message;
    ASSERT_TRUE(rStrict.ok()) << rStrict.data.message;
    EXPECT_LT(rFast.data.gridpoints.size(), rStrict.data.gridpoints.size());

    // Explicit toppra3.max_iterations and tolerance are passed verbatim (no silent override).
    algorithm::TOPPRA3Options lowT3;
    lowT3.max_iterations = 1;
    lowT3.tolerance = 1e-12;
    algorithm::TOPPRA3Options highT3;
    highT3.max_iterations = 30;
    highT3.tolerance = 1e-4;
    const PlanOptions lowIt =
        fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::TOPPRA3).withToppra3(lowT3);
    const PlanOptions highIt =
        fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::TOPPRA3).withToppra3(highT3);
    const PlanResult rLow = plan(modePath, jointLimits(4, true), lowIt);
    const PlanResult rHigh = plan(modePath, jointLimits(4, true), highIt);
    EXPECT_TRUE(rHigh.ok()) << rHigh.data.message;
    EXPECT_TRUE(!rLow.ok() || rLow.data.time_scaling >= rHigh.data.time_scaling ||
                rLow.trajectory->duration() >= rHigh.trajectory->duration());
  }

  // Sharp path-varying slowdown ramp: strictPlanOptions() catches the cusp
  // between gridpoints and stays tightly within limits on dense verification.
  auto scaleFn = [](value_type s) -> value_type {
    if (s <= 0.25) return 1.0;
    if (s < 0.30) return 1.0 + (0.12 - 1.0) * (s - 0.25) / 0.05;
    if (s <= 0.70) return 0.12;
    if (s < 0.75) return 0.12 + (1.0 - 0.12) * (s - 0.70) / 0.05;
    return 1.0;
  };
  const GeometricPathPtr varyPath = spline(5, 6, 42);
  const Vector vMax = Vector::Constant(5, 2.5);
  const Vector aMax = Vector::Constant(5, 8.0);
  const Vector jMax = Vector::Constant(5, 60.0);
  const LinearConstraintPtrs varyLims{
      std::make_shared<constraint::JointVelocity>(constraint::Limits(
          5,
          constraint::symmetricLimits([=](value_type s) { return (vMax * scaleFn(s)).eval(); }))),
      std::make_shared<constraint::JointAcceleration>(constraint::Limits(
          5,
          constraint::symmetricLimits([=](value_type s) { return (aMax * scaleFn(s)).eval(); }))),
      std::make_shared<constraint::JointJerk>(constraint::Limits(
          5,
          constraint::symmetricLimits([=](value_type s) { return (jMax * scaleFn(s)).eval(); }))),
  };
  const PlanResult varyRes = plan(varyPath, varyLims, strictPlanOptions());
  ASSERT_TRUE(varyRes.ok()) << varyRes.data.message;
  const Vector ts = Vector::LinSpaced(2001, 0.0, varyRes.trajectory->duration());
  Matrix q(5, ts.size()), qd(5, ts.size()), qdd(5, ts.size()), qddd(5, ts.size());
  Vector sVals(ts.size());
  varyRes.trajectory->evalDerivatives(ts, q, qd, qdd, qddd, &sVals);
  double maxVr = 0.0, maxAr = 0.0, maxJr = 0.0;
  for (Eigen::Index k = 0; k < ts.size(); ++k) {
    const double sc = scaleFn(sVals[k]);
    maxVr = std::max(maxVr, qd.col(k).cwiseAbs().maxCoeff() / (2.5 * sc));
    maxAr = std::max(maxAr, qdd.col(k).cwiseAbs().maxCoeff() / (8.0 * sc));
    maxJr = std::max(maxJr, qddd.col(k).cwiseAbs().maxCoeff() / (60.0 * sc));
  }
  EXPECT_LE(maxVr, 1.001);
  EXPECT_LE(maxAr, 1.001);
  EXPECT_LE(maxJr, 1.001);

  // Near-breakpoint gridpoint snap: a gridpoint placed 1 ULP before an interior
  // piecewise-polynomial breakpoint snaps onto the exact breakpoint so exact-knot
  // evaluation does not mix left q''' with right s'''.
  const auto pp = std::dynamic_pointer_cast<PiecewisePolyPath>(varyPath);
  ASSERT_TRUE(pp != nullptr);
  ASSERT_GE(pp->breakpoints().size(), 3u);
  const double bp = pp->breakpoints()[2];
  Vector nearBpGrid = Vector::LinSpaced(41, 0.0, 1.0);
  Eigen::Index nearest = 1;
  for (Eigen::Index i = 2; i + 1 < nearBpGrid.size(); ++i) {
    if (std::abs(nearBpGrid[i] - bp) < std::abs(nearBpGrid[nearest] - bp)) nearest = i;
  }
  nearBpGrid[nearest] = std::nextafter(bp, 0.0);
  const PlanResult snapRes =
      plan(varyPath, jointLimits(5, true), strictPlanOptions().withGridpoints(nearBpGrid));
  ASSERT_TRUE(snapRes.ok()) << snapRes.data.message;
  bool foundExactBp = false;
  for (Eigen::Index i = 0; i < snapRes.data.gridpoints.size(); ++i) {
    const double gp = snapRes.data.gridpoints[i];
    if (gp == bp) foundExactBp = true;
    EXPECT_FALSE(gp < bp && bp - gp < 1e-12);
  }
  EXPECT_TRUE(foundExactBp);
}

TEST(Planner, PlanWaypointsBlamesWrongEndStateDofsWhenBothMismatch) {
  Vectors wps{Vector::Zero(2), Vector::Ones(2)};
  JointState start, end;
  start.position = Vector::Zero(3);
  end.position = Vector::Ones(3);
  const LinearConstraintPtrs lims{
      std::make_shared<constraint::JointVelocity>(Vector::Ones(2)),
      std::make_shared<constraint::JointAcceleration>(Vector::Ones(2)),
      std::make_shared<constraint::JointJerk>(Vector::Ones(2)),
  };
  const PlanResult res = planWaypoints(wps, lims, start, end);
  EXPECT_EQ(res.status(), ReturnCode::ERR_INVALID_INPUT);
  EXPECT_NE(res.data.message.find("start state"), std::string::npos) << res.data.message;
}

TEST(Planner, ToppraMovingEndInvokesThrowingOrderOnce) {
  struct ThrowingOrderVelocity : constraint::JointVelocity {
    using JointVelocity::JointVelocity;
    mutable int order_calls = 0;
    int order() const override {
      ++order_calls;
      throw std::runtime_error("order failed");
    }
  };
  auto path = std::make_shared<PiecewisePolyPath>(
      Matrices{(Matrix(2, 2) << 1.0, 0.0, 0.0, 1.0).finished()}, std::vector<double>{0.0, 1.0});
  auto c = std::make_shared<ThrowingOrderVelocity>(Vector::Ones(2));
  PathState start;
  start.velocity = 0.2;
  PlanOptions opts;
  opts.algorithm = PlanOptions::Algorithm::TOPPRA;
  opts.output = OutputType::QuinticSpline;
  const PlanResult res = plan(path, {c}, start, PathState{}, opts);
  EXPECT_FALSE(res.ok());
  EXPECT_EQ(c->order_calls, 1);
  EXPECT_NE(res.data.message.find("order failed"), std::string::npos) << res.data.message;
}

TEST(Planner, AllHeaderIncludesVersionAndOptionBuildersWork) {
  EXPECT_NE(std::string(VEGAM_VERSION_STRING), "");

  const LimitEnforcementOptions enf = LimitEnforcementOptions{}
                                          .withEnabled(false)
                                          .withMaxIterations(3)
                                          .withTolerance(2e-4)
                                          .withGridRefinements(4)
                                          .withUniformSlowdown(false)
                                          .withSamplesPerSegment(12);
  EXPECT_FALSE(enf.enabled);
  EXPECT_EQ(enf.max_iterations, 3);
  EXPECT_DOUBLE_EQ(enf.tolerance, 2e-4);
  EXPECT_EQ(enf.grid_refinements, 4);
  EXPECT_FALSE(enf.uniform_slowdown);
  EXPECT_EQ(enf.samples_per_segment, 12);

  const algorithm::TOPPRA3Options t3 = algorithm::TOPPRA3Options{}
                                           .withMaxIterations(25)
                                           .withTolerance(1e-4)
                                           .withZeroEndAcceleration(false)
                                           .withStopAtFirstValid(true);
  EXPECT_EQ(t3.max_iterations, 25);
  EXPECT_DOUBLE_EQ(t3.tolerance, 1e-4);
  EXPECT_FALSE(t3.zero_end_acceleration);
  EXPECT_TRUE(t3.stop_at_first_valid);

  const BlendedWaypointsOptions blend = BlendedWaypointsOptions{}
                                            .withLowerBound(Vector::Constant(2, -1.0))
                                            .withUpperBound(Vector::Constant(2, 1.0))
                                            .withCollinearTolerance(1e-5)
                                            .withDuplicateTolerance(1e-4);
  EXPECT_EQ(blend.lower_bound.size(), 2);
  EXPECT_EQ(blend.upper_bound.size(), 2);
  EXPECT_DOUBLE_EQ(blend.collinear_tolerance, 1e-5);
  EXPECT_DOUBLE_EQ(blend.duplicate_tolerance, 1e-4);

  const PathSmoothingOptions smooth = PathSmoothingOptions{}
                                          .withSamples(20)
                                          .withMaxIterations(40)
                                          .withTolerance(1e-8)
                                          .withLowerBound(Vector::Constant(2, -2.0))
                                          .withUpperBound(Vector::Constant(2, 2.0));
  EXPECT_EQ(smooth.samples, 20);
  EXPECT_EQ(smooth.max_iterations, 40);
  EXPECT_DOUBLE_EQ(smooth.tolerance, 1e-8);
  EXPECT_EQ(smooth.lower_bound.size(), 2);
  EXPECT_EQ(smooth.upper_bound.size(), 2);
}

TEST(Planner, PlanWaypointsExplicitZeroStateDoesNotWidenTolerance) {
  const Vectors wps{Vector::Zero(2), Vector::Ones(2)};
  const LinearConstraintPtrs lims{
      std::make_shared<constraint::JointVelocity>(Vector::Constant(2, 2.0)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(2, 5.0)),
      std::make_shared<constraint::JointJerk>(Vector::Constant(2, 40.0)),
  };
  const PlanResult base = planWaypoints(wps, lims);
  ASSERT_TRUE(base.ok()) << base.data.message;
  const JointState rest0 = base.trajectory->jointState(0.0);
  const JointState rest1 = base.trajectory->jointState(base.trajectory->duration());
  const PlanResult replanned = planWaypoints(wps, lims, rest0, rest1);
  ASSERT_TRUE(replanned.ok()) << replanned.data.message;
  EXPECT_TRUE(replanned.data.limits_satisfied);
}

TEST(Planner, PlanWaypointsVerificationRuntimeErrorIsUnknown) {
  const Vectors wps{Vector::Zero(2), Vector::Ones(2)};
  // Return valid limits during zuegig solving (9 samples per segment) and throw during
  // post-solve verification (distinct sample points near the middle).
  int calls = 0;
  const auto throwingVel = std::make_shared<constraint::JointVelocity>(
      constraint::Limits(2, constraint::symmetricLimits([&calls](value_type s) -> Vector {
                           ++calls;
                           if (calls > 20 && s > 0.2 && s < 0.8)
                             throw std::runtime_error("verification callback boom");
                           return Vector::Constant(2, 2.0);
                         })));
  const LinearConstraintPtrs lims{
      throwingVel,
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(2, 5.0)),
      std::make_shared<constraint::JointJerk>(Vector::Constant(2, 40.0)),
  };
  const PlanResult res = planWaypoints(wps, lims);
  EXPECT_EQ(res.status(), ReturnCode::ERR_UNKNOWN) << res.data.message;
  EXPECT_NE(res.data.message.find("verification callback boom"), std::string::npos);
  EXPECT_EQ(res.trajectory, nullptr);
  EXPECT_EQ(res.best_attempt, nullptr);
}

TEST(Planner, PlanWaypointsMovingEndDoesNotWidenInteriorTolerance) {
  const Vectors wps{Vector::Zero(1), Vector::Constant(1, 2.0)};
  const auto baseVel = std::make_shared<constraint::JointVelocity>(Vector::Constant(1, 2.0));
  const auto baseAcc = std::make_shared<constraint::JointAcceleration>(Vector::Constant(1, 5.0));
  const auto baseJerk = std::make_shared<constraint::JointJerk>(Vector::Constant(1, 40.0));
  // Moving start slightly above nominal (1.0008x) is within moving-end tolerance; an interior dip
  // strictly between zuegig's 9 sample points (0.375..0.5) causing ratio ~1.001x must still fail
  // verification (interior samples keep the 5e-4 tolerance).
  JointState start;
  start.position = Vector::Zero(1);
  start.velocity = Vector::Constant(1, 2.0 * 1.0008);
  const PlanResult base = planWaypoints(wps, {baseVel, baseAcc, baseJerk}, start, JointState{});
  ASSERT_TRUE(base.ok()) << base.data.message;
  const double vAtDip = base.trajectory->evalSingle(0.465 * base.trajectory->duration(), 1)[0];
  const auto interiorVel = std::make_shared<constraint::JointVelocity>(constraint::Limits(
      1, constraint::symmetricLimits([vAtDip](value_type s) -> Vector {
        return Vector::Constant(1, (s > 0.45 && s < 0.48) ? (vAtDip / 1.001) : 2.0);
      })));
  const PlanResult res = planWaypoints(wps, {interiorVel, baseAcc, baseJerk}, start, JointState{});
  ASSERT_TRUE(res.ok()) << res.data.message;
  EXPECT_FALSE(res.data.limits_satisfied);
  ASSERT_TRUE(res.data.max_limit_ratio.has_value());
  EXPECT_GT(*res.data.max_limit_ratio, 1.0005);
}

TEST(Planner, PlanWaypointsDifferingSegmentLimitsNoFalseViolation) {
  std::mt19937 rng(0x5eed1234u);
  std::uniform_int_distribution<int> dofDist(2, 4);
  std::uniform_int_distribution<int> wpDist(3, 7);
  std::uniform_real_distribution<double> posDist(-2.0, 2.0);
  std::uniform_real_distribution<double> factorDist(0.1, 1.0);
  std::bernoulli_distribution useScalePoints(0.5);

  int okCount = 0;
  for (int trial = 0; trial < 200; ++trial) {
    const int dof = dofDist(rng);
    const int nwp = wpDist(rng);
    const int numSegs = nwp - 1;
    Vectors wps;
    wps.reserve(static_cast<std::size_t>(nwp));
    for (int i = 0; i < nwp; ++i) {
      Vector q(dof);
      for (int j = 0; j < dof; ++j) q[j] = posDist(rng);
      wps.push_back(q);
    }

    std::vector<double> segVel(static_cast<std::size_t>(numSegs));
    std::vector<double> segAcc(static_cast<std::size_t>(numSegs));
    std::vector<double> segJerk(static_cast<std::size_t>(numSegs));
    for (int k = 0; k < numSegs; ++k) {
      segVel[static_cast<std::size_t>(k)] = factorDist(rng);
      segAcc[static_cast<std::size_t>(k)] = factorDist(rng);
      segJerk[static_cast<std::size_t>(k)] = factorDist(rng);
    }

    const Vector vBase = Vector::Constant(dof, 2.0);
    const Vector aBase = Vector::Constant(dof, 6.0);
    const Vector jBase = Vector::Constant(dof, 40.0);
    LinearConstraintPtrs lims;
    if (useScalePoints(rng)) {
      Vector sPos(2 * numSegs), vFac(2 * numSegs), aFac(2 * numSegs), jFac(2 * numSegs);
      for (int k = 0; k < numSegs; ++k) {
        const double s0 = static_cast<double>(k) / static_cast<double>(numSegs);
        const double s1 = static_cast<double>(k + 1) / static_cast<double>(numSegs);
        sPos[2 * k] = s0;
        sPos[2 * k + 1] = s1;
        vFac[2 * k] = vFac[2 * k + 1] = segVel[static_cast<std::size_t>(k)];
        aFac[2 * k] = aFac[2 * k + 1] = segAcc[static_cast<std::size_t>(k)];
        jFac[2 * k] = jFac[2 * k + 1] = segJerk[static_cast<std::size_t>(k)];
      }
      lims = {
          std::make_shared<constraint::JointVelocity>(constraint::Limits(vBase).scaled(sPos, vFac)),
          std::make_shared<constraint::JointAcceleration>(
              constraint::Limits(aBase).scaled(sPos, aFac)),
          std::make_shared<constraint::JointJerk>(constraint::Limits(jBase).scaled(sPos, jFac)),
      };
    } else {
      auto makeStepFn = [numSegs](const std::vector<double>& vals) {
        return [numSegs, vals](value_type s) -> value_type {
          const int idx = std::clamp(static_cast<int>(std::floor(s * static_cast<double>(numSegs))),
                                     0, numSegs - 1);
          return vals[static_cast<std::size_t>(idx)];
        };
      };
      lims = {
          std::make_shared<constraint::JointVelocity>(
              constraint::Limits(vBase).scaled(makeStepFn(segVel))),
          std::make_shared<constraint::JointAcceleration>(
              constraint::Limits(aBase).scaled(makeStepFn(segAcc))),
          std::make_shared<constraint::JointJerk>(
              constraint::Limits(jBase).scaled(makeStepFn(segJerk))),
      };
    }

    const PlanResult res = planWaypoints(wps, lims);
    if (!res.ok()) continue;
    ++okCount;
    const double ratio = res.data.max_limit_ratio.value_or(-1.0);
    EXPECT_TRUE(res.data.limits_satisfied)
        << "trial=" << trial << " dof=" << dof << " nwp=" << nwp << " max_limit_ratio=" << ratio;
    EXPECT_TRUE(res.data.warnings.empty())
        << "trial=" << trial
        << " warning=" << (res.data.warnings.empty() ? "" : res.data.warnings[0]);
  }
  EXPECT_GT(okCount, 150);
}
