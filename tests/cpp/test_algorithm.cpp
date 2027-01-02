#include <gtest/gtest.h>

#include <Eigen/Geometry>
#include <iostream>
#include <limits>

#include <vegam/all.hpp>

#include "test_options.hpp"
#include "test_random.hpp"

#include "algorithm/toppra3_core.hpp"

using namespace vegam;

namespace {

GeometricPathPtr straightLine(const Vector& q0, const Vector& q1) {
  return PiecewisePolyPath::cubicSpline({q0, q1}, (Vector(2) << 0, 1).finished());
}

GeometricPathPtr wavyPath(int dof, int nwp, unsigned seed) {
  const Vectors w = vegam_test::randomWaypoints(nwp, dof, seed);
  return PiecewisePolyPath::cubicSpline(w, Vector::LinSpaced(nwp, 0, 1),
                                        {BoundaryCond::Clamped, BoundaryCond::Clamped});
}

// Time of a rest-to-rest second-order (bang-coast-bang) motion.
double bangCoastBang(double L, double v, double a) {
  if (L >= v * v / a) return L / v + v / a;
  return 2 * std::sqrt(L / a);
}

// Time of a rest-to-rest jerk-limited (S-curve) motion.
double sCurve(double L, double v, double a, double j) {
  auto accelTime = [&](double vp) {  // time to accelerate from 0 to vp
    return vp >= a * a / j ? vp / a + a / j : 2 * std::sqrt(vp / j);
  };
  if (L >= v * accelTime(v)) return accelTime(v) + L / v;
  double lo = 0, hi = v;  // peak velocity vp such that vp * accelTime(vp) = L
  for (int it = 0; it < 200; ++it) {
    const double mid = 0.5 * (lo + hi);
    (mid * accelTime(mid) > L ? hi : lo) = mid;
  }
  return 2 * accelTime(lo);
}

struct Maxima {
  double v = 0, a = 0, j = 0, path_error = 0;
};

// Dense sampling of a trajectory: maximum limit ratios and distance from
// the geometric path at the sampled path positions.
Maxima sample(const Parameterizer& traj, const Vector& vlim, const Vector& alim, const Vector& jlim,
              int n = 20001) {
  const Vector ts = Vector::LinSpaced(n, 0, traj.duration());
  const Vectors qd = traj.eval(ts, 1), qdd = traj.eval(ts, 2);
  const Vectors qddd = traj.eval(ts, 3);
  Maxima m;
  for (int i = 0; i < n; ++i) {
    m.v = std::max(m.v, qd[i].cwiseQuotient(vlim).cwiseAbs().maxCoeff());
    m.a = std::max(m.a, qdd[i].cwiseQuotient(alim).cwiseAbs().maxCoeff());
    if (jlim.size()) m.j = std::max(m.j, qddd[i].cwiseQuotient(jlim).cwiseAbs().maxCoeff());
  }
  return m;
}

}  // namespace

TEST(Algorithm, MatchesBangCoastBangTime) {
  const Vector q0 = Vector::Zero(2), q1 = (Vector(2) << 2, -1).finished();
  const Vector vlim = Vector::Constant(2, 1.0), alim = Vector::Constant(2, 2.0);
  const GeometricPathPtr path = straightLine(q0, q1);
  algorithm::TOPPRA algo(path,
                         {std::make_shared<constraint::JointVelocity>(vlim),
                          std::make_shared<constraint::JointAcceleration>(alim)},
                         withIntervals(400));
  EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
  const ParameterizerPtr traj = algo.makeParameterizer();
  // Along the path, joint 0 moves 2 per unit s: sd <= 0.5, sdd <= 1.
  const double T = bangCoastBang(1.0, 0.5, 1.0);
  EXPECT_NEAR(traj->duration(), T, 0.005 * T);
  const Maxima m = sample(*traj, vlim, alim, Vector());
  EXPECT_LE(m.v, 1 + 1e-6);
  EXPECT_LE(m.a, 1 + 1e-6);
  EXPECT_TRUE(traj->validate());
}

TEST(Algorithm, ComputesControllableAndFeasibleSets) {
  const GeometricPathPtr path = wavyPath(3, 5, 11);
  const Vector vlim = Vector::Constant(3, 1.0), alim = Vector::Constant(3, 3.0);
  algorithm::TOPPRA algo(path,
                         {std::make_shared<constraint::JointVelocity>(vlim),
                          std::make_shared<constraint::JointAcceleration>(alim)},
                         withIntervals(100));
  EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
  EXPECT_EQ(algo.computeFeasibleSets(), ReturnCode::OK);
  const ParameterizationData& d = algo.parameterizationData();
  for (Eigen::Index i = 0; i <= 100; ++i) {
    EXPECT_GE(d.path_velocities_squared[i], -1e-12);
    EXPECT_LE(d.path_velocities_squared[i], d.controllable_sets(i, 1) * (1 + 1e-9) + 1e-12);
    EXPECT_LE(d.controllable_sets(i, 1), d.feasible_sets(i, 1) * (1 + 1e-9) + 1e-12);
  }
  EXPECT_NEAR(d.path_velocities_squared[0], 0, 1e-12);
  EXPECT_NEAR(d.path_velocities_squared[100], 0, 1e-12);
}

TEST(Algorithm, RejectsRestToRestWhenVelocityExcludesZero) {
  const GeometricPathPtr path = straightLine(Vector::Zero(1), Vector::Ones(1));
  const Vector lower = Vector::Constant(1, 0.5), upper = Vector::Constant(1, 1.0),
               alim = Vector::Constant(1, 2.0);
  algorithm::TOPPRA algo(
      path, {std::make_shared<constraint::JointVelocity>(constraint::Limits(lower, upper)),
             std::make_shared<constraint::JointAcceleration>(alim)});
  EXPECT_EQ(algo.computePathParameterization(), ReturnCode::ERR_FAIL_CONTROLLABLE);
  // Lower bound excluding zero only at the start of the path (x_N = 0 allowed).
  struct StartLowerBound : LinearConstraint {
    StartLowerBound() : LinearConstraint(0, 0, true, false, true) {}
    void computeParamsImpl(const GeometricPath&, const Vector& grid, Vectors&, Vectors&, Vectors&,
                           Matrices&, Vectors&, Bounds&, Bounds& xbound) const override {
      xbound[0] = Bound(0.25, 1.0);
    }
  };
  algorithm::TOPPRA startBlocked(path, {std::make_shared<StartLowerBound>(),
                                        std::make_shared<constraint::JointAcceleration>(alim)});
  EXPECT_EQ(startBlocked.computePathParameterization(), ReturnCode::ERR_FAIL_FORWARD_PASS);

  // Interior lower bound on x at s = 0.5: backward pass must propagate K(i, 0).
  struct MidLowerBound : LinearConstraint {
    explicit MidLowerBound(double xMin) : LinearConstraint(0, 0, true, false, true), xMin(xMin) {}
    void computeParamsImpl(const GeometricPath&, const Vector& grid, Vectors&, Vectors&, Vectors&,
                           Matrices&, Vectors&, Bounds&, Bounds& xbound) const override {
      for (Eigen::Index i = 0; i < grid.size(); ++i)
        if (std::abs(grid[i] - 0.5) < 1e-12) xbound[i] = Bound(xMin, 10.0);
    }
    double xMin;
  };
  // With |u| <= 1 over [0, 1], max reachable x at s = 0.5 from rest is 1.0.
  // Requiring x(0.5) >= 0.8 is feasible, with K(i, 0) = max(0, 0.8 - 2*(0.5 - s)).
  {
    algorithm::TOPPRA feasible(
        path,
        {std::make_shared<MidLowerBound>(0.8),
         std::make_shared<constraint::JointAcceleration>(Vector::Constant(1, 1.0))},
        withIntervals(10));
    EXPECT_EQ(feasible.computePathParameterization(), ReturnCode::OK);
    const Matrix& K = feasible.parameterizationData().controllable_sets;
    EXPECT_NEAR(K(5, 0), 0.8, 1e-9);
    EXPECT_NEAR(K(4, 0), 0.6, 1e-9);
    EXPECT_NEAR(K(3, 0), 0.4, 1e-9);
    EXPECT_NEAR(K(0, 0), 0.0, 1e-9);
  }
  // Requiring x(0.5) >= 1.5 with |u| <= 1 is infeasible (needs x(0) >= 0.5 and
  // x(1) = 0 also cannot be reached since braking from 1.5 needs distance 0.75).
  // With |u| <= 1 and lower bound x(0.5) >= 1.2 (braking from s=0.5 to s=1 with
  // u_min = -4 allowed, u_max = 1 so acceleration from s=0 can only reach x=1.0):
  // K(0, 0) propagates to 0.2 > 0, failing immediately without grid refinements.
  {
    algorithm::TOPPRA unreachable(
        path,
        {std::make_shared<MidLowerBound>(1.2),
         std::make_shared<constraint::JointAcceleration>(
             constraint::Limits(Vector::Constant(1, -4.0), Vector::Constant(1, 1.0)))},
        withIntervals(10));
    EXPECT_EQ(unreachable.computePathParameterization(), ReturnCode::ERR_FAIL_FORWARD_PASS);
    const ParameterizationData& d = unreachable.parameterizationData();
    EXPECT_NEAR(d.controllable_sets(0, 0), 0.2, 1e-9);
    EXPECT_EQ(d.gridpoints.size(), 11);  // no wasted grid refinements
  }
}

TEST(Algorithm, ToppraRejectsJerkConstraints) {
  const GeometricPathPtr path = straightLine(Vector::Zero(1), Vector::Ones(1));
  EXPECT_EQ(
      solve(algorithm::TOPPRA(path, {std::make_shared<constraint::JointJerk>(Vector::Ones(1))})),
      ReturnCode::ERR_INVALID_INPUT);
}

TEST(Algorithm, ConstructorsRecordUnexpectedExceptionsWithoutThrowing) {
  struct ThrowingIntervalPath : GeometricPath {
    ThrowingIntervalPath() : GeometricPath(1) {}
    Vector evalSingle(value_type, int) const override { return Vector::Zero(1); }
    Bound pathInterval() const override { throw std::runtime_error("interval unavailable"); }
  };
  struct ThrowingOrderConstraint : LinearConstraint {
    ThrowingOrderConstraint() : LinearConstraint(0, 0, true, false, false) {}
    int order() const override { throw std::runtime_error("order unavailable"); }
    void computeParamsImpl(const GeometricPath&, const Vector&, Vectors&, Vectors&, Vectors&,
                           Matrices&, Vectors&, Bounds&, Bounds&) const override {}
  };

  const GeometricPathPtr badPath = std::make_shared<ThrowingIntervalPath>();
  const LinearConstraintPtrs vel{std::make_shared<constraint::JointVelocity>(Vector::Ones(1))};
  const PathState start{0.0, 0.0, 0.0};
  EXPECT_NO_THROW({
    algorithm::TOPPRA algo(badPath, vel, start, PathState{});
    EXPECT_EQ(algo.computePathParameterization(), ReturnCode::ERR_UNKNOWN);
    EXPECT_NE(algo.parameterizationData().message.find("interval unavailable"), std::string::npos);
  });
  EXPECT_NO_THROW({
    algorithm::TOPPRA3 algo(badPath, vel, start, PathState{});
    EXPECT_EQ(algo.computePathParameterization(), ReturnCode::ERR_UNKNOWN);
    EXPECT_NE(algo.parameterizationData().message.find("interval unavailable"), std::string::npos);
  });

  const GeometricPathPtr path = straightLine(Vector::Zero(1), Vector::Ones(1));
  const LinearConstraintPtrs badOrder{std::make_shared<ThrowingOrderConstraint>()};
  EXPECT_NO_THROW({
    algorithm::TOPPRA algo(path, badOrder);
    EXPECT_EQ(algo.computePathParameterization(), ReturnCode::ERR_UNKNOWN);
    EXPECT_NE(algo.parameterizationData().message.find("order unavailable"), std::string::npos);
    EXPECT_EQ(algo.computeFeasibleSets(), ReturnCode::ERR_UNKNOWN);
  });
  EXPECT_NO_THROW({
    PlanOptions splineOpts;
    splineOpts.output = OutputType::QuinticSpline;
    algorithm::TOPPRA algo(path, badOrder, PathState{std::nullopt, 0.1, 0.0}, PathState{},
                           splineOpts);
    EXPECT_EQ(algo.computePathParameterization(), ReturnCode::ERR_UNKNOWN);
    EXPECT_NE(algo.parameterizationData().message.find("order unavailable"), std::string::npos);
    EXPECT_EQ(algo.options().output, OutputType::QuinticSpline);
  });
  EXPECT_NO_THROW({
    algorithm::TOPPRA3 algo(path, badOrder);
    EXPECT_EQ(algo.computePathParameterization(), ReturnCode::ERR_UNKNOWN);
    EXPECT_NE(algo.parameterizationData().message.find("order unavailable"), std::string::npos);
  });
}

TEST(Algorithm, IdentityTorqueMatchesAcceleration) {
  const GeometricPathPtr path = wavyPath(2, 4, 3);
  const Vector lim = Vector::Constant(2, 2.0);
  auto invdyn = [](const Vector&, const Vector&, const Vector& qdd) { return Vector(qdd); };
  algorithm::TOPPRA a1(path, {std::make_shared<constraint::JointAcceleration>(lim)},
                       withIntervals(80));
  algorithm::TOPPRA a2(path, {std::make_shared<constraint::JointTorque>(invdyn, lim)},
                       withIntervals(80));
  EXPECT_EQ(a1.computePathParameterization(), ReturnCode::OK);
  EXPECT_EQ(a2.computePathParameterization(), ReturnCode::OK);
  EXPECT_LT((a1.parameterizationData().path_velocities_squared -
             a2.parameterizationData().path_velocities_squared)
                .cwiseAbs()
                .maxCoeff(),
            1e-9);
}

TEST(Algorithm, Toppra3ApproachesSCurveTime) {
  const Vector q0 = Vector::Zero(2), q1 = (Vector(2) << 1.5, 0.75).finished();
  const Vector vlim = Vector::Constant(2, 1.0), alim = Vector::Constant(2, 2.0),
               jlim = Vector::Constant(2, 8.0);
  const GeometricPathPtr path = straightLine(q0, q1);
  algorithm::TOPPRA3 algo(path,
                          {std::make_shared<constraint::JointVelocity>(vlim),
                           std::make_shared<constraint::JointAcceleration>(alim),
                           std::make_shared<constraint::JointJerk>(jlim)},
                          withIntervals(200));
  EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
  const ParameterizationData& d = algo.parameterizationData();
  EXPECT_TRUE(d.limits_satisfied);
  const ParameterizerPtr traj = algo.makeParameterizer();
  // Joint 0 moves 1.5 per unit s.
  const double Topt = sCurve(1.0, 1.0 / 1.5, 2.0 / 1.5, 8.0 / 1.5);
  std::cout << "    S-curve: optimal " << Topt << " s, TOPPRA3 " << traj->duration() << " s\n";
  EXPECT_GE(traj->duration(), Topt * (1 - 1e-3));
  EXPECT_LE(traj->duration(), Topt * 1.02);
  const Maxima m = sample(*traj, vlim, alim, jlim);
  EXPECT_LE(m.v, 1 + 1e-3);
  EXPECT_LE(m.a, 1 + 1e-3);
  EXPECT_LE(m.j, 1 + 1e-3);
  // Rest to rest with zero acceleration at both ends.
  for (double t : {0.0, traj->duration()}) {
    EXPECT_LT(traj->evalSingle(t, 1).cwiseAbs().maxCoeff(), 1e-9);
    EXPECT_LT(traj->evalSingle(t, 2).cwiseAbs().maxCoeff(), 1e-9);
  }
  EXPECT_LT((traj->evalSingle(traj->duration()) - q1).cwiseAbs().maxCoeff(), 1e-9);
}

TEST(Algorithm, Toppra3RespectsLimitsOnCurvedMultiDofPath) {
  for (unsigned seed : {1u, 2u, 3u}) {
    const int dof = 6;
    const GeometricPathPtr path = wavyPath(dof, 6, seed);
    const Vector vlim = Vector::Constant(dof, 1.5), alim = Vector::Constant(dof, 4.0),
                 jlim = Vector::Constant(dof, 20.0);
    LinearConstraintPtrs c{std::make_shared<constraint::JointVelocity>(vlim),
                           std::make_shared<constraint::JointAcceleration>(alim)};
    // The second-order optimum is a lower bound of the duration. It is
    // computed on a fine grid (and not checked between gridpoints): on the
    // 100 intervals used below, the discretization of the second-order
    // solution costs more than the jerk limits do.
    LimitEnforcementOptions unchecked;
    unchecked.max_iterations = 0;
    PlanOptions toppraOptions;
    toppraOptions.intervals = 2000;
    toppraOptions.enforcement = unchecked;
    algorithm::TOPPRA toppra(path, c, toppraOptions);
    EXPECT_EQ(toppra.computePathParameterization(), ReturnCode::OK);
    EXPECT_FALSE(toppra.parameterizationData().limits_satisfied);
    c.push_back(std::make_shared<constraint::JointJerk>(jlim));
    algorithm::TOPPRA3 algo(path, c, withIntervals(100));
    EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
    EXPECT_TRUE(algo.parameterizationData().limits_satisfied);
    const ParameterizerPtr traj = algo.makeParameterizer();
    EXPECT_TRUE(traj->validate());
    EXPECT_GE(traj->duration(), toppra.makeParameterizer()->duration());
    const Maxima m = sample(*traj, vlim, alim, jlim);
    EXPECT_LE(m.v, 1 + 2e-3);
    EXPECT_LE(m.a, 1 + 2e-3);
    EXPECT_LE(m.j, 1 + 2e-3);
    // The output follows the geometric path exactly.
    Vector s, sd, sdd, sddd;
    const Vector ts = Vector::LinSpaced(501, 0, traj->duration());
    traj->evalPathPosition(ts, s, sd, sdd, sddd);
    const Vectors q = traj->eval(ts, 0), qp = path->eval(s, 0);
    for (Eigen::Index i = 0; i < ts.size(); ++i) {
      EXPECT_LT((q[i] - qp[i]).cwiseAbs().maxCoeff(), 1e-12);
      EXPECT_GE(sd[i], -1e-9);
    }
  }
}

TEST(Algorithm, Toppra3OptionsWithoutLimitEnforcement) {
  const GeometricPathPtr path = wavyPath(3, 5, 4);
  const Vector lim = Vector::Constant(3, 1.0);
  LimitEnforcementOptions e;
  e.max_iterations = 0;
  algorithm::TOPPRA3Options o;
  o.max_iterations = 20;
  PlanOptions algoOptions;
  algoOptions.intervals = 60;
  algoOptions.enforcement = e;
  algoOptions.toppra3 = o;
  algoOptions.fast_mode = false;
  algorithm::TOPPRA3 algo(path,
                          {std::make_shared<constraint::JointVelocity>(lim),
                           std::make_shared<constraint::JointAcceleration>(3 * lim),
                           std::make_shared<constraint::JointJerk>(10 * lim)},
                          algoOptions);
  EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
  EXPECT_FALSE(algo.parameterizationData().max_limit_ratio.has_value());
  EXPECT_FALSE(algo.parameterizationData().limiting_constraint.has_value());
  EXPECT_FALSE(algo.parameterizationData().limiting_position.has_value());
  EXPECT_EQ(algo.parameterizationData().gridpoints.size(), 61 + 2 * 8);
}

TEST(Algorithm, Toppra3RestoresDiagnosticsAfterRejectingFinerGrid) {
  // Force a finer grid to report a worse peak limit ratio so refineGridOnce()
  // rejects it and must restore the original grid and velocity profile.
  struct RejectingToppra3 : algorithm::Toppra3Core {
    using Toppra3Core::Toppra3Core;
    ReturnCode refine() override {
      const ReturnCode rc = Toppra3Core::refine();
      if (rc == ReturnCode::OK && m_gridRefinement > 0) {
        m_data.path_velocities_squared *= 1.5;
        m_validatedTrajectory.reset();
      }
      return rc;
    }
  };
  const auto path = straightLine(Vector::Zero(1), Vector::Ones(1));
  const Vector unit = Vector::Ones(1);
  const LinearConstraintPtrs cs{std::make_shared<constraint::JointVelocity>(unit),
                                std::make_shared<constraint::JointAcceleration>(3 * unit),
                                std::make_shared<constraint::JointJerk>(80 * unit)};
  LimitEnforcementOptions options;
  options.max_iterations = 1;
  options.grid_refinements = 0;
  options.uniform_slowdown = false;
  PlanOptions algoOptions;
  algoOptions.intervals = 5;
  algoOptions.enforcement = options;
  RejectingToppra3 algo(path, cs);
  algo.configure(algoOptions);
  const ReturnCode baseRc = algo.computePathParameterization();
  ASSERT_TRUE(baseRc == ReturnCode::OK || baseRc == ReturnCode::ERR_LIMITS_NOT_SATISFIED);
  const Vector grid = algo.gridpoints();
  const Vector profile = algo.parameterizationData().path_velocities_squared;

  options.grid_refinements = 1;
  algoOptions.enforcement = options;
  RejectingToppra3 refined(path, cs);
  refined.configure(algoOptions);
  ASSERT_EQ(refined.computePathParameterization(), baseRc);
  EXPECT_EQ(refined.gridpoints(), grid);
  EXPECT_EQ(refined.makeParameterizer()->gridpoints(), grid);
  EXPECT_EQ(refined.parameterizationData().path_velocities_squared, profile);
}

TEST(Algorithm, Toppra3RestoresBestSolveOnSameGrid) {
  // A negative tightening margin makes the second solve exceed the limits
  // by more.
  const auto path = straightLine(Vector::Zero(1), Vector::Ones(1));
  const Vector unit = Vector::Ones(1);
  algorithm::Toppra3Core algo(path, {std::make_shared<constraint::JointVelocity>(unit),
                                     std::make_shared<constraint::JointAcceleration>(3 * unit)});
  algo.setIntervals(5);
  detail::EnforcementTuning tuning;
  tuning.margin = -0.5;
  algo.setEnforcementTuning(tuning);
  LimitEnforcementOptions options;
  options.max_iterations = 2;
  options.grid_refinements = 0;
  options.uniform_slowdown = false;
  algo.setLimitEnforcement(options);
  ASSERT_EQ(algo.computePathParameterization(), ReturnCode::ERR_LIMITS_NOT_SATISFIED);
  const auto& data = algo.parameterizationData();
  EXPECT_EQ(algo.enforcementSolves(), 2);
  EXPECT_LE(data.controllable_sets.col(1).maxCoeff(), 1.0 + 1e-12);
}

TEST(Algorithm, Toppra3FailsOnExhaustedJerkRefinementWithoutEnforcement) {
  // One program is not enough to bring the second-order solution within the
  // jerk limits: without the limit enforcement, which would check the
  // output, the refinement must fail instead of returning that profile.
  const int dof = 6;
  const GeometricPathPtr path = wavyPath(dof, 6, 1);
  const Vector vlim = Vector::Constant(dof, 1.5), alim = Vector::Constant(dof, 4.0),
               jlim = Vector::Constant(dof, 10.0);
  const LinearConstraintPtrs c{std::make_shared<constraint::JointVelocity>(vlim),
                               std::make_shared<constraint::JointAcceleration>(alim),
                               std::make_shared<constraint::JointJerk>(jlim)};
  algorithm::TOPPRA3Options o;
  o.max_iterations = 1;
  LimitEnforcementOptions e;
  e.max_iterations = 0;
  PlanOptions uncheckedOptions;
  uncheckedOptions.enforcement = e;
  uncheckedOptions.toppra3 = o;
  algorithm::TOPPRA3 unchecked(path, c, uncheckedOptions);
  EXPECT_EQ(unchecked.computePathParameterization(), ReturnCode::ERR_FAIL_JERK_REFINEMENT);
  EXPECT_NE(unchecked.parameterizationData().message.find("no profile within the third-order"),
            std::string::npos);
  // With the limit enforcement on, the sampled output decides as before.
  PlanOptions checkedOptions;
  checkedOptions.toppra3 = o;
  algorithm::TOPPRA3 checked(path, c, checkedOptions);
  EXPECT_EQ(checked.computePathParameterization(), ReturnCode::OK);
  EXPECT_TRUE(checked.parameterizationData().limits_satisfied);
}

TEST(Algorithm, Toppra3RefinesSingleIntervalWithoutDuplicates) {
  const auto path = straightLine(Vector::Zero(1), Vector::Ones(1));
  const Vector lim = Vector::Ones(1);
  PlanOptions algoOptions;
  algoOptions.gridpoints = (Vector(2) << 0, 1).finished();
  algoOptions.fast_mode = false;
  algorithm::TOPPRA3 algo(path,
                          {std::make_shared<constraint::JointVelocity>(lim),
                           std::make_shared<constraint::JointAcceleration>(2 * lim),
                           std::make_shared<constraint::JointJerk>(8 * lim)},
                          algoOptions);
  EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
  const auto& data = algo.parameterizationData();
  algorithm::TOPPRA second(path,
                           {std::make_shared<constraint::JointVelocity>(lim),
                            std::make_shared<constraint::JointAcceleration>(2 * lim)},
                           withIntervals(1));
  EXPECT_EQ(second.computePathParameterization(), ReturnCode::OK);
  EXPECT_EQ(second.parameterizationData().gridpoints.size(), 3);
  EXPECT_EQ(data.gridpoints.size(), 17);
  EXPECT_GT((data.gridpoints.tail(16) - data.gridpoints.head(16)).minCoeff(), 0);
  EXPECT_TRUE(data.limits_satisfied);
  const auto traj = algo.makeParameterizer();
  EXPECT_TRUE(traj->validate());
  const auto maxima = sample(*traj, lim, 2 * lim, 8 * lim);
  EXPECT_TRUE(maxima.v <= 1.001 && maxima.a <= 1.001 && maxima.j <= 1.001);
}

TEST(Algorithm, Toppra3MergesBreakpointsAndSkipsRoundedEndpointOffsets) {
  // The implementation of TOPPRA3, with its grid refinement exposed.
  struct InspectGrid : algorithm::Toppra3Core {
    using Toppra3Core::refineGridpoints;
    using Toppra3Core::Toppra3Core;
  };
  auto linearPieces = [](const std::vector<double>& breaks) {
    Matrices coefficients;
    for (std::size_t k = 0; k + 1 < breaks.size(); ++k) {
      Matrix c(2, 1);
      c << 1, breaks[k] - breaks.front();
      coefficients.push_back(c);
    }
    return std::make_shared<PiecewisePolyPath>(coefficients, breaks);
  };
  // Breakpoints become gridpoints, except next to a point that cannot move
  // (an end of the path, another breakpoint): an interval much shorter than
  // its neighbors would be worse than a breakpoint inside an interval.
  InspectGrid close(linearPieces({0, 0.0001, 0.3, 0.3001, 0.6, 0.9999, 1}), {});
  close.setEndpointRefinement(0);
  const Vector merged = close.refineGridpoints((Vector(2) << 0, 1).finished());
  EXPECT_EQ(merged.size(), 4);
  EXPECT_LT((merged - (Vector(4) << 0, 0.3, 0.6, 1).finished()).norm(), 1e-15);

  // An interior gridpoint next to a breakpoint moves onto it (from either
  // side), so that no interval straddles the breakpoint.
  InspectGrid near(linearPieces({0, 0.25, 0.75, 1}), {});
  near.setEndpointRefinement(0);
  const Vector moved =
      near.refineGridpoints((Vector(5) << 0, 0.25 + 1e-5, 0.5, 0.75 - 1e-5, 1).finished());
  EXPECT_EQ(moved.size(), 5);
  EXPECT_EQ((moved - (Vector(5) << 0, 0.25, 0.5, 0.75, 1).finished()).norm(), 0);

  const int n = 2000;
  std::vector<double> breaks;
  for (int i = 0; i <= n; ++i) breaks.push_back(double(i) / n);
  InspectGrid large(linearPieces(breaks), {});
  large.setEndpointRefinement(0);
  Vector input(n + 2);
  input[0] = 0;
  input[n + 1] = 1;
  for (int i = 0; i < n; ++i) input[i + 1] = (i + 0.5) / n;
  const Vector output = large.refineGridpoints(input);
  EXPECT_EQ(output.size(), 2 * n + 1);
  EXPECT_LT((output - Vector::LinSpaced(2 * n + 1, 0, 1)).cwiseAbs().maxCoeff(), 1e-15);

  InspectGrid rounded(linearPieces({1e12, 1e12 + 1}), {});
  rounded.setEndpointRefinement(64);
  const Vector refined = rounded.refineGridpoints((Vector(2) << 1e12, 1e12 + 1).finished());
  EXPECT_TRUE(refined.allFinite());
  EXPECT_GT((refined.tail(refined.size() - 1) - refined.head(refined.size() - 1)).minCoeff(), 0);
  EXPECT_NEAR(refined[0], 1e12, 0);
  EXPECT_NEAR(refined[refined.size() - 1], 1e12 + 1, 0);
}

TEST(Algorithm, ParameterizersInterpolateGridpointData) {
  const GeometricPathPtr path = wavyPath(2, 4, 9);
  const Vector grid = Vector::LinSpaced(11, 0, 1);
  Vector x(11);
  x << 0, 0.2, 0.5, 0.7, 0.8, 0.8, 0.75, 0.6, 0.4, 0.2, 0;
  const Vector v = x.cwiseSqrt();
  parameterizer::ConstAccel ca(path, grid, v);
  parameterizer::QuinticSpline qs(path, grid, v);
  parameterizer::ConstAccel caSq = parameterizer::ConstAccel::fromSquaredVelocities(path, grid, x);
  parameterizer::QuinticSpline qsSq =
      parameterizer::QuinticSpline::fromSquaredVelocities(path, grid, x);
  EXPECT_TRUE(ca.validate() && qs.validate() && caSq.validate() && qsSq.validate());
  EXPECT_NEAR(ca.duration(), caSq.duration(), 1e-12);
  EXPECT_NEAR(qs.duration(), qsSq.duration(), 1e-12);
  Vector s, sd, sdd, sddd;
  for (const Parameterizer* p :
       {static_cast<const Parameterizer*>(&ca), static_cast<const Parameterizer*>(&qs)}) {
    p->evalPathPosition(p->times(), s, sd, sdd, sddd);
    EXPECT_LT((s - grid).cwiseAbs().maxCoeff(), 1e-10);
    EXPECT_LT((sd - v).cwiseAbs().maxCoeff(), 1e-10);
  }
  // Negative or non-finite path velocities are rejected.
  Vector bad = v;
  bad[3] = -0.1;
  EXPECT_ANY_THROW(parameterizer::ConstAccel(path, grid, bad));
  EXPECT_ANY_THROW(parameterizer::QuinticSpline(path, grid, bad));
  // Quintic: path acceleration continuous at the knots and equal to the knot
  // accelerations.
  const Vector& t = qs.times();
  for (Eigen::Index k = 1; k < 10; ++k) {
    Vector tl(2);
    tl << t[k] - 1e-9, t[k] + 1e-9;
    qs.evalPathPosition(tl, s, sd, sdd, sddd);
    EXPECT_NEAR(sdd[0], sdd[1], 1e-6);
    EXPECT_NEAR(sdd[1], qs.pathAccelerations()[k], 1e-6);
  }
}

TEST(Algorithm, BatchedTrajectoryColumnsMatchCycleSamples) {
  const auto path = wavyPath(3, 5, 42);
  const Vector grid = Vector::LinSpaced(5, 0, 1);
  parameterizer::QuinticSpline trajectory(path, grid, Vector::Ones(5));
  const double dt = trajectory.duration() / 7.5;
  Vector times;
  Vectors q, qd, qdd, qddd;
  trajectory.sampleAtCycle(dt, times, q, qd, qdd, qddd);
  EXPECT_EQ(trajectory.cycleTimes(dt), times);
  EXPECT_EQ(times.size(), 9);
  EXPECT_EQ(times[8], trajectory.duration());
  Matrix out(3, times.size());
  int order = 0;
  for (const Vectors* samples : {&q, &qd, &qdd, &qddd}) {
    trajectory.evalColumns(times, order, out);
    for (Eigen::Index i = 0; i < times.size(); ++i) {
      EXPECT_TRUE(out.col(i).isApprox((*samples)[i], 1e-12));
      EXPECT_TRUE(trajectory.evalSingle(times[i], order).isApprox((*samples)[i], 1e-12));
    }
    ++order;
  }
  EXPECT_THROW(trajectory.evalColumns(times, 4, out), std::invalid_argument);
  EXPECT_THROW(trajectory.evalColumns(times, 0, out.topRows(2)), std::invalid_argument);

  // Degree-6 blended path with out-of-domain times checks general-degree fused evaluation.
  Vectors waypoints = {Vector::Zero(3), (Vector(3) << 1, 0, 0).finished(),
                       (Vector(3) << 1, 1, 0.5).finished(), (Vector(3) << 0, 1, 1).finished()};
  const auto blended = PiecewisePolyPath::blendedWaypoints(waypoints, 0.1);
  const Vector bGrid = Vector::LinSpaced(9, blended->pathInterval()[0], blended->pathInterval()[1]);
  parameterizer::ConstAccel bTraj(blended, bGrid, Vector::Ones(9));
  Vector probe(5);
  probe << -0.1, 0.0, 0.5 * bTraj.duration(), bTraj.duration(), bTraj.duration() + 0.1;
  Matrix mq(3, 5), mqd(3, 5), mqdd(3, 5), mqddd(3, 5), col(3, 5);
  bTraj.evalDerivatives(probe, mq, mqd, mqdd, mqddd);
  Vectors vq, vqd, vqdd, vqddd;
  bTraj.evalDerivatives(probe, vq, vqd, vqdd, vqddd);
  for (Eigen::Index i = 0; i < probe.size(); ++i) {
    EXPECT_TRUE(mq.col(i).isApprox(vq[i], 1e-12));
    EXPECT_TRUE(mqd.col(i).isApprox(vqd[i], 1e-12));
    EXPECT_TRUE(mqdd.col(i).isApprox(vqdd[i], 1e-12));
    EXPECT_TRUE(mqddd.col(i).isApprox(vqddd[i], 1e-12));
  }
  for (int o = 0; o < 4; ++o) {
    bTraj.evalColumns(probe, o, col);
    const Matrix& expected = o == 0 ? mq : (o == 1 ? mqd : (o == 2 ? mqdd : mqddd));
    EXPECT_TRUE(col.isApprox(expected, 1e-12));
  }

  // A custom Parameterizer supplies only s(t); every joint-space entry point derives from it.
  struct CustomParameterizer : Parameterizer {
    CustomParameterizer(GeometricPathPtr p, const Vector& g, const Vector& v)
        : Parameterizer(std::move(p), g, v) {
      m_ts = g;  // unit speed: t = s
    }
    void evalPathPositionImpl(const Vector& ts, Vector& s, Vector& sd, Vector& sdd,
                              Vector& sddd) const override {
      s = ts;
      sd = Vector::Ones(ts.size());
      sdd = sddd = Vector::Zero(ts.size());
    }
  };
  CustomParameterizer custom(path, grid, Vector::Ones(5));
  Matrix customOut(3, 3);
  Vector t3(3);
  t3 << 0.1, 0.4, 0.9;
  for (int o = 0; o < 4; ++o) {
    custom.evalColumns(t3, o, customOut);
    const Vectors viaEval = custom.eval(t3, o);
    for (Eigen::Index i = 0; i < 3; ++i) {
      const Vector expected = path->evalSingle(t3[i], o);
      EXPECT_TRUE(customOut.col(i).isApprox(expected, 1e-12));
      EXPECT_TRUE(viaEval[static_cast<std::size_t>(i)].isApprox(expected, 1e-12));
      EXPECT_TRUE(custom.evalSingle(t3[i], o).isApprox(expected, 1e-12));
    }
  }
  EXPECT_NEAR(custom.timeAtPathPosition(0.4), 0.4, 1e-12);
}

TEST(Algorithm, QuinticSplineRejectsDecreasingPathPosition) {
  const GeometricPathPtr path = wavyPath(2, 4, 9);
  Vector grid(2), v(2), a(2);
  grid << 0, 1;
  v << 1, 1;
  a << 0, 0;
  EXPECT_TRUE(parameterizer::QuinticSpline(path, grid, v, a).validate());
  // Decelerating hard from velocity 1 and accelerating back: the velocity goes negative.
  a << -50, 50;
  EXPECT_ANY_THROW(parameterizer::QuinticSpline(path, grid, v, a));
  // Rest to rest with consistent accelerations is accepted.
  v << 0, 0;
  a << 2, -2;
  parameterizer::QuinticSpline rest(path, grid, v, a);
  Vector s, sd, sdd, sddd;
  rest.evalPathPosition(Vector::LinSpaced(101, 0, rest.times()[1]), s, sd, sdd, sddd);
  EXPECT_GE(sd.minCoeff(), -1e-12);
}

TEST(Algorithm, Toppra3SpeedsUpWithAllowedPathDeviation) {
  const int dof = 6;
  const GeometricPathPtr path = wavyPath(dof, 6, 2);
  const Vector vlim = Vector::Constant(dof, 2.0), alim = Vector::Constant(dof, 5.0),
               jlim = Vector::Constant(dof, 30.0);
  LinearConstraintPtrs c{std::make_shared<constraint::JointVelocity>(vlim),
                         std::make_shared<constraint::JointAcceleration>(alim),
                         std::make_shared<constraint::JointJerk>(jlim)};
  double previous = infty;
  for (double tol : {0.0, 0.05, 0.2}) {
    // Smooth on the solver's grid.
    const GeometricPathPtr smooth = smoothPath(path, tol, Vector::LinSpaced(101, 0, 1));
    algorithm::TOPPRA3 algo(smooth, c, withIntervals(100));
    EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
    EXPECT_TRUE(algo.parameterizationData().limits_satisfied);
    const ParameterizerPtr traj = algo.makeParameterizer();
    const Maxima m = sample(*traj, vlim, alim, jlim);
    EXPECT_LE(m.v, 1 + 2e-3);
    EXPECT_LE(m.a, 1 + 2e-3);
    EXPECT_LE(m.j, 1 + 2e-3);
    EXPECT_LT(traj->duration(), previous);
    previous = traj->duration();
    EXPECT_EQ(algo.path(), smooth);
    EXPECT_EQ((smooth == path), (tol == 0.0));
    // The output stays within the tube around the input path.
    const Vector ts = Vector::LinSpaced(401, 0, traj->duration());
    Vector s, sd, sdd, sddd;
    traj->evalPathPosition(ts, s, sd, sdd, sddd);
    const Vectors q = traj->eval(ts, 0), qp = path->eval(s, 0);
    for (Eigen::Index i = 0; i < ts.size(); ++i)
      EXPECT_LE((q[i] - qp[i]).cwiseAbs().maxCoeff(), tol + 1e-6);
  }
}

TEST(Algorithm, TargetDurationSlowsTrajectoryUniformly) {
  const int dof = 3;
  const GeometricPathPtr path = wavyPath(dof, 6, 11);
  const Vector v = Vector::Constant(dof, 1.5), a = Vector::Constant(dof, 6.0),
               j = Vector::Constant(dof, 60.0);
  auto constraints = [&](bool jerk) {
    LinearConstraintPtrs c{std::make_shared<constraint::JointVelocity>(v),
                           std::make_shared<constraint::JointAcceleration>(a)};
    if (jerk) c.push_back(std::make_shared<constraint::JointJerk>(j));
    return c;
  };
  algorithm::TOPPRA3 optimal(path, constraints(true));
  EXPECT_EQ(optimal.options().duration, 0);
  EXPECT_EQ(optimal.computePathParameterization(), ReturnCode::OK);
  const ParameterizerPtr fast = optimal.makeParameterizer();
  const double T = fast->duration();
  ASSERT_TRUE(optimal.parameterizationData().minimum_duration.has_value());
  EXPECT_NEAR(*optimal.parameterizationData().minimum_duration, T, 1e-12);
  const Vector ts = Vector::LinSpaced(101, 0, T);

  for (double c : {1.0, 1.3, 4.0}) {
    PlanOptions algoOptions;
    algoOptions.duration = c * T;
    algorithm::TOPPRA3 algo(path, constraints(true), algoOptions);
    EXPECT_EQ(algo.options().duration, c * T);
    EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
    const ParameterizationData& d = algo.parameterizationData();
    EXPECT_TRUE(d.limits_satisfied);
    // Not the slow-down of the limit enforcement.
    EXPECT_EQ(d.time_scaling, 1);
    ASSERT_TRUE(d.minimum_duration.has_value());
    EXPECT_NEAR(*d.minimum_duration, T, 1e-9 * T);
    EXPECT_TRUE(d.max_limit_ratio.has_value() && *d.max_limit_ratio <= (1 + 1e-3) / c);
    const ParameterizerPtr slow = algo.makeParameterizer();
    EXPECT_NEAR(slow->duration(), c * T, 1e-9 * T);
    // The same motion in stretched time: q(t) = q_opt(t / c).
    const Vectors q0 = fast->eval(ts, 0), q1 = slow->eval(c * ts, 0);
    const Vectors qd0 = fast->eval(ts, 1), qd1 = slow->eval(c * ts, 1);
    double dq = 0, dqd = 0;
    for (std::size_t i = 0; i < q0.size(); ++i) {
      dq = std::max(dq, (q0[i] - q1[i]).cwiseAbs().maxCoeff());
      dqd = std::max(dqd, (qd0[i] - c * qd1[i]).cwiseAbs().maxCoeff());
    }
    EXPECT_LT(dq, 1e-8);
    EXPECT_LT(dqd, 1e-7);
    // Velocities divided by c, accelerations by c^2, jerks by c^3.
    const Maxima m = sample(*slow, v, a, j);
    EXPECT_LE(m.v, (1 + 1e-3) / c);
    EXPECT_LE(m.a, (1 + 1e-3) / (c * c));
    EXPECT_LE(m.j, (1 + 1e-3) / (c * c * c));
    EXPECT_LT(m.path_error, 1e-9);
  }

  // A target that the limits do not allow is an error that says what they
  // allow; the time-optimal parameterization stays available. (The target is
  // further away than the gap that finer gridpoints are tried for, 10% of
  // the duration: at exactly 0.9 T the rounding of T decides whether they
  // are, and they give another minimum duration.)
  PlanOptions hurriedOptions;
  hurriedOptions.duration = 0.8 * T;
  algorithm::TOPPRA3 hurried(path, constraints(true), hurriedOptions);
  EXPECT_EQ(hurried.computePathParameterization(), ReturnCode::ERR_TARGET_DURATION);
  EXPECT_EQ(hurried.parameterizationData().status, ReturnCode::ERR_TARGET_DURATION);
  ASSERT_TRUE(hurried.parameterizationData().minimum_duration.has_value());
  EXPECT_NEAR(*hurried.parameterizationData().minimum_duration, T, 1e-9 * T);
  EXPECT_NE(
      hurried.parameterizationData().message.find("shorter than the time-optimal duration on"),
      std::string::npos);
  EXPECT_EQ(hurried.makeParameterizer(), nullptr);
  ASSERT_NE(hurried.makeBestAttempt(), nullptr);
  EXPECT_NEAR(hurried.makeBestAttempt()->duration(), T, 1e-9 * T);
  // A duration of 0 asks for the time-optimal one.
  hurriedOptions.duration = 0;
  algorithm::TOPPRA3 untimed(path, constraints(true), hurriedOptions);
  EXPECT_EQ(untimed.computePathParameterization(), ReturnCode::OK);
  ASSERT_TRUE(untimed.parameterizationData().minimum_duration.has_value());
  EXPECT_NEAR(*untimed.parameterizationData().minimum_duration, T, 1e-9 * T);
  EXPECT_NEAR(untimed.makeParameterizer()->duration(), T, 1e-9 * T);

  // Invalid target durations are rejected.
  for (double invalid :
       {-1.0, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
    PlanOptions checkedOptions;
    checkedOptions.duration = invalid;
    EXPECT_EQ(solve(algorithm::TOPPRA3(path, constraints(true), checkedOptions)),
              ReturnCode::ERR_INVALID_INPUT);
  }

  // The second-order algorithm and every output trajectory, with and
  // without the limit enforcement.
  for (OutputType type : {OutputType::ConstAccel, OutputType::QuinticSpline}) {
    for (int iterations : {10, 0}) {
      LimitEnforcementOptions enforcement;
      enforcement.max_iterations = iterations;
      PlanOptions referenceOptions;
      referenceOptions.output = type;
      referenceOptions.enforcement = enforcement;
      algorithm::TOPPRA reference(path, constraints(false), referenceOptions);
      EXPECT_EQ(reference.computePathParameterization(), ReturnCode::OK);
      const double T2 = reference.makeParameterizer()->duration();
      PlanOptions algoOptions;
      algoOptions.output = type;
      algoOptions.enforcement = enforcement;
      algoOptions.duration = 2 * T2;
      algorithm::TOPPRA algo(path, constraints(false), algoOptions);
      EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
      EXPECT_NEAR(algo.makeParameterizer()->duration(), 2 * T2, 1e-9 * T2);
      ASSERT_TRUE(algo.parameterizationData().minimum_duration.has_value());
      EXPECT_NEAR(*algo.parameterizationData().minimum_duration, T2, 1e-9 * T2);
      const Maxima m = sample(*algo.makeParameterizer(), v, a, Vector());
      const Maxima m0 = sample(*reference.makeParameterizer(), v, a, Vector());
      EXPECT_NEAR(m.v, m0.v / 2, 1e-3);
      EXPECT_NEAR(m.a, m0.a / 4, 1e-3);
    }
  }
}

TEST(Algorithm, RejectsTargetDurationWhenLimitsExcludeRest) {
  // One joint lifting against a static load torque close to its limit: the
  // time-optimal motion ends with a deceleration that the load provides,
  // but a motion a hundred times slower needs the load torque all along,
  // and that one exceeds the limit on the second half of the path.
  const GeometricPathPtr path = straightLine(Vector::Zero(1), Vector::Ones(1));
  auto invdyn = [](const Vector& q, const Vector&, const Vector& qdd) {
    return Vector(qdd + 2.2 * q + Vector::Constant(1, 0.5));
  };
  const Vector lim = Vector::Constant(1, 2.0);
  auto make = [&](double duration) {
    PlanOptions options;
    options.duration = duration;
    return std::make_unique<algorithm::TOPPRA>(
        path,
        LinearConstraintPtrs{std::make_shared<constraint::JointTorque>(invdyn, lim),
                             std::make_shared<constraint::JointVelocity>(Vector::Constant(1, 5.0))},
        options);
  };
  auto optimal = make(0);
  EXPECT_EQ(optimal->computePathParameterization(), ReturnCode::OK);
  const double T = optimal->makeParameterizer()->duration();
  auto slow = make(100 * T);
  EXPECT_EQ(slow->computePathParameterization(), ReturnCode::ERR_LIMITS_NOT_SATISFIED);
  EXPECT_FALSE(slow->parameterizationData().limits_satisfied);
  EXPECT_TRUE(slow->parameterizationData().max_limit_ratio.has_value() &&
              *slow->parameterizationData().max_limit_ratio > 1.2);
  EXPECT_NE(slow->parameterizationData().message.find("excludes rest"), std::string::npos);
}

TEST(Algorithm, Toppra3EvaluatesNonlinearConstraintsAtInteriorSamples) {
  // Straight 1-DOF path on [0, 1] with N = 20 uniform intervals (width 0.05)
  // and no endpoint refinement so interval k = 5 is [0.25, 0.30]. With a high
  // velocity limit (vlim = 20), the robot accelerates at full torque (+tauMax)
  // across [0.25, 0.30]. A narrow Gaussian gravity bulge strictly inside
  // [0.25, 0.30] vanishes at both gridpoint ends (s = 0.25, 0.30) but reaches
  // 90% of the torque limit inside the interval: linear interpolation from the
  // knots completely misses it (producing torque ratio ~1.9), whereas direct
  // nonlinear interior evaluation catches both midpoint peaks (even unchecked)
  // and off-center peaks (via handleViolation + extra interior samples).
  const GeometricPathPtr path = straightLine(Vector::Zero(1), Vector::Ones(1));
  const double tauMax = 10.0;
  const Vector vlim = Vector::Constant(1, 20.0), jlim = Vector::Constant(1, 500.0),
               tlim = Vector::Constant(1, tauMax);

  auto makeGravityBulge = [&](double sPeak, double sigma) {
    return [tauMax, sPeak, sigma](const Vector& q, const Vector&, const Vector& qdd) {
      const double d = (q[0] - sPeak) / sigma;
      Vector tau(1);
      tau[0] = qdd[0] + 0.90 * tauMax * std::exp(-d * d);
      return tau;
    };
  };

  auto worstTorqueRatio = [](const Parameterizer& traj, auto&& invdyn, double lim) {
    const Vector ts = Vector::LinSpaced(20001, 0, traj.duration());
    Vectors q, qd, qdd, qddd;
    traj.evalDerivatives(ts, q, qd, qdd, qddd);
    double worst = 0;
    for (std::size_t i = 0; i < q.size(); ++i)
      worst = std::max(worst, invdyn(q[i], qd[i], qdd[i]).cwiseAbs().maxCoeff() / lim);
    return worst;
  };

  // Case 1: Bulge centered at the interval midpoint (s = 0.275, theta ~ 0.5).
  // Even a SINGLE unchecked TOPPRA3 solve (limit enforcement disabled) must
  // detect the interior gravity peak directly and keep torque near 1.0
  // (linear interpolation from the knots yields ~1.9).
  {
    auto invdyn = makeGravityBulge(0.275, 0.008);
    // Verify the bulge is negligible at both gridpoint ends of [0.25, 0.30].
    EXPECT_LT(invdyn(Vector::Constant(1, 0.25), Vector::Zero(1), Vector::Zero(1))[0], 1e-2);
    EXPECT_LT(invdyn(Vector::Constant(1, 0.30), Vector::Zero(1), Vector::Zero(1))[0], 1e-2);
    LimitEnforcementOptions unchecked;
    unchecked.max_iterations = 0;
    algorithm::Toppra3Core algo(path, {std::make_shared<constraint::JointVelocity>(vlim),
                                       std::make_shared<constraint::JointTorque>(invdyn, tlim),
                                       std::make_shared<constraint::JointJerk>(jlim)});
    PlanOptions opts = strictPlanOptions().withIntervals(20);
    opts.enforcement = unchecked;
    algo.configure(opts);
    algo.setEndpointRefinement(0);
    EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
    const double ratio = worstTorqueRatio(*algo.makeParameterizer(), invdyn, tauMax);
    std::cout << "    midpoint gravity bulge (unchecked): max torque ratio " << ratio << "\n";
    EXPECT_LE(ratio, 1.15);
  }

  // Case 2: Bulge off-center at s = 0.265 (theta ~ 0.3 inside [0.25, 0.30]).
  // handleViolation inserts an extra sample at the peak, and direct nonlinear
  // evaluation satisfies the limit with NO grid refinement and NO uniform
  // slowdown.
  {
    auto invdyn = makeGravityBulge(0.265, 0.006);
    LimitEnforcementOptions enf;
    enf.grid_refinements = 0;
    enf.uniform_slowdown = false;
    algorithm::Toppra3Core algo(path, {std::make_shared<constraint::JointVelocity>(vlim),
                                       std::make_shared<constraint::JointTorque>(invdyn, tlim),
                                       std::make_shared<constraint::JointJerk>(jlim)});
    algo.setIntervals(20);
    algo.setEndpointRefinement(0);
    algo.setLimitEnforcement(enf);
    EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
    const auto& d = algo.parameterizationData();
    EXPECT_TRUE(d.limits_satisfied);
    EXPECT_EQ(d.time_scaling, 1);
    EXPECT_EQ(d.gridpoints.size(), 21);
    const double ratio = worstTorqueRatio(*algo.makeParameterizer(), invdyn, tauMax);
    std::cout << "    off-center gravity bulge (enforced, no grid refinement): ratio " << ratio
              << " in " << algo.enforcementSolves() << " solves\n";
    EXPECT_LE(ratio, 1 + 2e-3);
  }

  // Case 3: Non-constant-F nonlinear constraint (ToolAccelerationNorm) with a
  // localized interior static-force bulge on a 2-DOF curved path.
  {
    const GeometricPathPtr path2 = wavyPath(2, 4, 5);
    const double amax = 6.0;
    auto toolAcc = [](const Vector& q, const Vector& qd, const Vector& qdd) {
      Vector a(2);
      const double bump = 4.0 * std::exp(-std::pow((q[0] - 0.1) / 0.08, 2));
      a[0] = qdd[0] - 0.5 * qd[1] * qd[1] + bump;
      a[1] = qdd[1] + 0.5 * qd[0] * qd[0];
      return a;
    };
    algorithm::TOPPRA3 algo(path2,
                            {std::make_shared<constraint::JointVelocity>(Vector::Constant(2, 2.0)),
                             std::make_shared<constraint::ToolAccelerationNorm>(toolAcc, amax),
                             std::make_shared<constraint::JointJerk>(Vector::Constant(2, 60.0))},
                            withIntervals(40));
    EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
    EXPECT_TRUE(algo.parameterizationData().limits_satisfied);
    const auto traj = algo.makeParameterizer();
    const Vector ts = Vector::LinSpaced(20001, 0, traj->duration());
    Vectors q, qd, qdd, qddd;
    traj->evalDerivatives(ts, q, qd, qdd, qddd);
    double worst = 0;
    for (std::size_t i = 0; i < q.size(); ++i)
      worst = std::max(worst, toolAcc(q[i], qd[i], qdd[i]).norm() / amax);
    EXPECT_LE(worst, 1 + 2e-3);
  }
}

TEST(Algorithm, Toppra3ElasticPhaseTwoConvergesWithTightNonlinearConstraints) {
  // Fine grids (N = 1200, 2000) with tight nonlinear torque + jerk limits:
  // exercises third-order solver robustness under strong coupling.
  const int dof = 3;
  const GeometricPathPtr path = wavyPath(dof, 6, 9);
  const Vector vlim = Vector::Constant(dof, 2.0), alim = Vector::Constant(dof, 5.0),
               jlim = Vector::Constant(dof, 35.0);
  const Vector inertia = (Vector(3) << 1.5, 1.0, 0.6).finished();
  const Vector gravity = (Vector(3) << 20.0, 12.0, 5.0).finished();
  auto invdyn = [&](const Vector& q, const Vector& qd, const Vector& qdd) {
    Vector tau(3);
    for (int j = 0; j < 3; ++j)
      tau[j] = inertia[j] * qdd[j] + gravity[j] * std::sin(q[j]) +
               0.4 * inertia[j] * qd[j] * qd[(j + 1) % 3];
    return tau;
  };
  // Tight torque limits leaving only ~10% headroom above peak gravity.
  Vector tlim = Vector::Zero(dof);
  for (const Vector& q : path->eval(Vector::LinSpaced(2001, 0, 1)))
    tlim = tlim.cwiseMax((gravity.array() * q.array().sin()).abs().matrix());
  tlim /= 0.90;

  double refDuration = 0;
  for (int N : {400, 1200, 2000}) {
    algorithm::TOPPRA3 algo(path,
                            {std::make_shared<constraint::JointVelocity>(vlim),
                             std::make_shared<constraint::JointAcceleration>(alim),
                             std::make_shared<constraint::JointTorque>(invdyn, tlim),
                             std::make_shared<constraint::JointJerk>(jlim)},
                            withIntervals(N));
    EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
    const auto& d = algo.parameterizationData();
    EXPECT_TRUE(d.limits_satisfied);
    EXPECT_EQ(d.time_scaling, 1);
    const auto traj = algo.makeParameterizer();
    EXPECT_TRUE(traj->validate());
    const Maxima m = sample(*traj, vlim, alim, jlim);
    EXPECT_LE(m.v, 1 + 2e-3);
    EXPECT_LE(m.a, 1 + 2e-3);
    EXPECT_LE(m.j, 1 + 2e-3);
    const Vector ts = Vector::LinSpaced(10001, 0, traj->duration());
    Vectors q, qd, qdd, qddd;
    traj->evalDerivatives(ts, q, qd, qdd, qddd);
    double worstTau = 0;
    for (std::size_t i = 0; i < q.size(); ++i)
      worstTau =
          std::max(worstTau, invdyn(q[i], qd[i], qdd[i]).cwiseQuotient(tlim).cwiseAbs().maxCoeff());
    EXPECT_LE(worstTau, 1 + 2e-3);
    if (N == 400) refDuration = traj->duration();
    // Fine grids must not regress duration compared to N = 400.
    EXPECT_LE(traj->duration(), refDuration * 1.01);
    std::cout << "    N = " << N << ": duration " << traj->duration() << " s, max torque ratio "
              << worstTau << "\n";
  }
}

TEST(Algorithm, Toppra3SupportsCustomThirdOrderConstraintsAndIdentityToolJerk) {
  const GeometricPathPtr path = wavyPath(3, 5, 13);
  const Vector vlim = Vector::Constant(3, 1.5), alim = Vector::Constant(3, 5.0),
               jlim = Vector::Constant(3, 25.0);

  // ToolJerk with identity kinematics matches JointJerk closely.
  auto idJerk = [](const Vector&, const Vector&, const Vector&, const Vector& qddd) {
    return qddd;
  };
  algorithm::TOPPRA3 ref(path,
                         {std::make_shared<constraint::JointVelocity>(vlim),
                          std::make_shared<constraint::JointAcceleration>(alim),
                          std::make_shared<constraint::JointJerk>(jlim)},
                         withIntervals(120));
  algorithm::TOPPRA3 tool(path,
                          {std::make_shared<constraint::JointVelocity>(vlim),
                           std::make_shared<constraint::JointAcceleration>(alim),
                           std::make_shared<constraint::ToolJerk>(idJerk, jlim)},
                          withIntervals(120));
  EXPECT_EQ(ref.computePathParameterization(), ReturnCode::OK);
  EXPECT_EQ(tool.computePathParameterization(), ReturnCode::OK);
  EXPECT_TRUE(tool.parameterizationData().limits_satisfied);
  const double dRef = ref.makeParameterizer()->duration();
  const double dTool = tool.makeParameterizer()->duration();
  EXPECT_NEAR(dTool, dRef, 5e-3 * dRef);

  // Custom user-defined order() == 3 LinearConstraint subclass bounding a
  // weighted linear combination of joint jerks: |w^T qddd| <= limit.
  struct WeightedJerkSum : LinearConstraint {
    Vector w;
    value_type limit;
    WeightedJerkSum(Vector weights, value_type lim)
        : LinearConstraint(0, 0, true, false, false), w(std::move(weights)), limit(lim) {}
    int order() const override { return 3; }
    Eigen::Index nbThirdOrderRows() const override { return 2; }
    void computeThirdOrderParams(value_type, const Vector&, const Vector& dq, const Vector& ddq,
                                 const Vector& dddq, Vector& Fa, Vector& Fb, Vector& Fc, Vector& Fe,
                                 Vector& Fd, Vector& G) const override {
      const value_type a = w.dot(dq), b = 3 * w.dot(ddq), c = w.dot(dddq);
      Fa = (Vector(2) << a, -a).finished();
      Fb = (Vector(2) << b, -b).finished();
      Fc = (Vector(2) << c, -c).finished();
      Fe = Vector::Zero(2);
      Fd = Vector::Zero(2);
      G = Vector::Constant(2, limit);
    }
    using LinearConstraint::limitRatios;
    void limitRatios(const Eigen::Ref<const Vector>&, const Eigen::Ref<const Matrix>&,
                     const Eigen::Ref<const Matrix>&, const Eigen::Ref<const Matrix>&,
                     const Eigen::Ref<const Matrix>& qddd, Matrix& ratios) const override {
      ratios = (w.transpose() * qddd).cwiseAbs() / limit;
    }
    void computeParamsImpl(const GeometricPath&, const Vector&, Vectors&, Vectors&, Vectors&,
                           Matrices&, Vectors&, Bounds&, Bounds&) const override {}
  };

  const Vector weights = (Vector(3) << 1.0, -0.5, 0.8).finished();
  const double sumLimit = 12.0;
  auto customC = std::make_shared<WeightedJerkSum>(weights, sumLimit);
  algorithm::TOPPRA3 customAlgo(path,
                                {std::make_shared<constraint::JointVelocity>(vlim),
                                 std::make_shared<constraint::JointAcceleration>(alim), customC},
                                withIntervals(100));
  EXPECT_EQ(customAlgo.computePathParameterization(), ReturnCode::OK);
  EXPECT_TRUE(customAlgo.parameterizationData().limits_satisfied);
  const ParameterizerPtr traj = customAlgo.makeParameterizer();
  const Vector ts = Vector::LinSpaced(10001, 0, traj->duration());
  Vectors q, qd, qdd, qddd;
  traj->evalDerivatives(ts, q, qd, qdd, qddd);
  double maxRatio = 0;
  for (const Vector& jv : qddd) maxRatio = std::max(maxRatio, std::abs(weights.dot(jv)) / sumLimit);
  EXPECT_LE(maxRatio, 1.0 + 1e-3);
  EXPECT_GE(maxRatio, 0.95);
  EXPECT_NEAR(customC->limitRatios(*traj, ts).maxCoeff(), maxRatio, 1e-12);

  // Target duration works seamlessly with generalized third-order constraints.
  PlanOptions slowedOptions;
  slowedOptions.intervals = 100;
  slowedOptions.duration = 1.5 * traj->duration();
  algorithm::TOPPRA3 slowed(path,
                            {std::make_shared<constraint::JointVelocity>(vlim),
                             std::make_shared<constraint::JointAcceleration>(alim), customC},
                            slowedOptions);
  EXPECT_EQ(slowed.computePathParameterization(), ReturnCode::OK);
  EXPECT_TRUE(slowed.parameterizationData().limits_satisfied);
  EXPECT_NEAR(slowed.makeParameterizer()->duration(), 1.5 * traj->duration(),
              1e-8 * traj->duration());
}

TEST(Algorithm, BatchedLimitRatiosMatchIndividualSamples) {
  // JointAcceleration with the samples of each batch checked one at a time.
  struct BatchedAcceleration : constraint::JointAcceleration {
    using constraint::JointAcceleration::JointAcceleration;
    using constraint::JointAcceleration::limitRatios;
    mutable int batches = 0;
    void limitRatios(const Eigen::Ref<const Vector>& s, const Eigen::Ref<const Matrix>& q,
                     const Eigen::Ref<const Matrix>& qd, const Eigen::Ref<const Matrix>& qdd,
                     const Eigen::Ref<const Matrix>& qddd, Matrix& ratios) const override {
      ++batches;
      Matrix r;
      for (Eigen::Index t = 0; t < s.size(); ++t) {
        constraint::JointAcceleration::limitRatios(s.segment(t, 1), q.col(t), qd.col(t), qdd.col(t),
                                                   qddd.col(t), r);
        if (t == 0) ratios.resize(r.rows(), s.size());
        ratios.col(t) = r.col(0);
      }
    }
  };
  const int dof = 3;
  const GeometricPathPtr path = wavyPath(dof, 6, 5);
  const Vector v = Vector::Constant(dof, 1.5), a = Vector::Constant(dof, 4.0);
  auto batched = std::make_shared<BatchedAcceleration>(a);
  algorithm::TOPPRA reference(path,
                              {std::make_shared<constraint::JointVelocity>(v),
                               std::make_shared<constraint::JointAcceleration>(a)},
                              withIntervals(60));
  algorithm::TOPPRA withBatches(path, {std::make_shared<constraint::JointVelocity>(v), batched},
                                withIntervals(60));
  EXPECT_EQ(reference.computePathParameterization(), ReturnCode::OK);
  EXPECT_EQ(withBatches.computePathParameterization(), ReturnCode::OK);
  EXPECT_GT(batched->batches, 0);
  const ParameterizationData& d0 = reference.parameterizationData();
  const ParameterizationData& d1 = withBatches.parameterizationData();
  EXPECT_TRUE(d1.limits_satisfied);
  ASSERT_TRUE(d0.max_limit_ratio.has_value() && d1.max_limit_ratio.has_value());
  EXPECT_NEAR(*d1.max_limit_ratio, *d0.max_limit_ratio, 1e-9);
  const double T = reference.makeParameterizer()->duration();
  EXPECT_NEAR(withBatches.makeParameterizer()->duration(), T, 1e-9 * T);
}

TEST(Algorithm, CycleTimeAlignsDurationAndSamples) {
  const int dof = 4;
  const GeometricPathPtr path = wavyPath(dof, 6, 17);
  const Vector v = Vector::Constant(dof, 1.5), a = Vector::Constant(dof, 5.0),
               j = Vector::Constant(dof, 40.0);
  auto constraints = [&](bool jerk) {
    LinearConstraintPtrs c{std::make_shared<constraint::JointVelocity>(v),
                           std::make_shared<constraint::JointAcceleration>(a)};
    if (jerk) c.push_back(std::make_shared<constraint::JointJerk>(j));
    return c;
  };

  // Unquantized baselines.
  algorithm::TOPPRA base2(path, constraints(false));
  EXPECT_EQ(base2.options().cycle_time, 0.0);
  EXPECT_EQ(base2.computePathParameterization(), ReturnCode::OK);
  const double T2_opt = base2.makeParameterizer()->duration();

  algorithm::TOPPRA3 base3(path, constraints(true));
  EXPECT_EQ(base3.options().cycle_time, 0.0);
  EXPECT_EQ(base3.computePathParameterization(), ReturnCode::OK);
  const double T3_opt = base3.makeParameterizer()->duration();

  for (double dt : {0.001, 0.004}) {
    // TOPPRA
    {
      PlanOptions algoOptions;
      algoOptions.cycle_time = dt;
      algorithm::TOPPRA algo(path, constraints(false), algoOptions);
      EXPECT_EQ(algo.options().cycle_time, dt);
      EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
      const ParameterizationData& d = algo.parameterizationData();
      EXPECT_TRUE(d.limits_satisfied);
      EXPECT_EQ(d.time_scaling, 1.0);
      ASSERT_TRUE(d.minimum_duration.has_value());
      EXPECT_NEAR(*d.minimum_duration, T2_opt, 1e-9 * T2_opt);
      const ParameterizerPtr traj = algo.makeParameterizer();
      EXPECT_TRUE(traj->validate());
      const double steps = traj->duration() / dt;
      EXPECT_NEAR(steps, std::round(steps), 1e-9);
      EXPECT_GE(traj->duration(), *d.minimum_duration * (1 - 1e-12));
      EXPECT_LT(traj->duration(), *d.minimum_duration + dt + 1e-9);
      const Maxima m = sample(*traj, v, a, Vector());
      EXPECT_LE(m.v, 1 + 2e-3);
      EXPECT_LE(m.a, 1 + 2e-3);

      Vector times;
      Vectors sq, sqd, sqdd, sqddd;
      traj->sampleAtCycle(dt, times, sq, sqd, sqdd, sqddd);
      const Eigen::Index K = static_cast<Eigen::Index>(std::llround(steps));
      EXPECT_EQ(times.size(), K + 1);
      EXPECT_NEAR(times[0], 0.0, 1e-15);
      EXPECT_NEAR(times[K], K * dt, 1e-12);
      EXPECT_NEAR(times[K], traj->duration(), 1e-9 * dt);
      EXPECT_LT((sq.front() - path->evalSingle(0.0, 0)).cwiseAbs().maxCoeff(), 1e-12);
      EXPECT_LT((sq.back() - path->evalSingle(1.0, 0)).cwiseAbs().maxCoeff(), 1e-12);
      EXPECT_LT(sqd.back().cwiseAbs().maxCoeff(), 1e-9);
    }

    // TOPPRA3
    {
      PlanOptions algoOptions;
      algoOptions.cycle_time = dt;
      algorithm::TOPPRA3 algo(path, constraints(true), algoOptions);
      EXPECT_EQ(algo.options().cycle_time, dt);
      EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
      const ParameterizationData& d = algo.parameterizationData();
      EXPECT_TRUE(d.limits_satisfied);
      EXPECT_EQ(d.time_scaling, 1.0);
      ASSERT_TRUE(d.minimum_duration.has_value());
      EXPECT_NEAR(*d.minimum_duration, T3_opt, 1e-9 * T3_opt);
      const ParameterizerPtr traj = algo.makeParameterizer();
      EXPECT_TRUE(traj->validate());
      const double steps = traj->duration() / dt;
      EXPECT_NEAR(steps, std::round(steps), 1e-9);
      EXPECT_GE(traj->duration(), *d.minimum_duration * (1 - 1e-12));
      EXPECT_LT(traj->duration(), *d.minimum_duration + dt + 1e-9);
      const Maxima m = sample(*traj, v, a, j);
      EXPECT_LE(m.v, 1 + 2e-3);
      EXPECT_LE(m.a, 1 + 2e-3);
      EXPECT_LE(m.j, 1 + 2e-3);

      Vector times;
      Vectors sq, sqd, sqdd, sqddd;
      traj->sampleAtCycle(dt, times, sq, sqd, sqdd, sqddd);
      const Eigen::Index K = static_cast<Eigen::Index>(std::llround(steps));
      EXPECT_EQ(times.size(), K + 1);
      for (Eigen::Index k = 0; k <= K; ++k) EXPECT_NEAR(times[k], k * dt, 1e-12);
      EXPECT_LT((sq.back() - path->evalSingle(1.0, 0)).cwiseAbs().maxCoeff(), 1e-12);
      EXPECT_LT(sqd.back().cwiseAbs().maxCoeff(), 1e-9);
      EXPECT_LT(sqdd.back().cwiseAbs().maxCoeff(), 1e-9);
    }
  }

  // Interaction with the target duration:
  // 1) Target shorter than optimal still returns ERR_TARGET_DURATION.
  {
    PlanOptions algoOptions;
    algoOptions.cycle_time = 0.004;
    algoOptions.duration = 0.8 * T3_opt;
    algorithm::TOPPRA3 algo(path, constraints(true), algoOptions);
    EXPECT_EQ(algo.computePathParameterization(), ReturnCode::ERR_TARGET_DURATION);
    ASSERT_TRUE(algo.parameterizationData().minimum_duration.has_value());
    EXPECT_NEAR(*algo.parameterizationData().minimum_duration, T3_opt, 1e-9 * T3_opt);
  }
  // 2) Target already aligned to dt stays exact.
  {
    const double dt = 0.004;
    const double aligned_target = std::ceil(1.5 * T3_opt / dt) * dt;
    PlanOptions algoOptions;
    algoOptions.cycle_time = dt;
    algoOptions.duration = aligned_target;
    algorithm::TOPPRA3 algo(path, constraints(true), algoOptions);
    EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
    EXPECT_NEAR(algo.makeParameterizer()->duration(), aligned_target, 1e-9);
  }
  // 3) Target not aligned to dt snaps up to the next integer multiple of dt.
  {
    const double dt = 0.004;
    const double k_base = std::ceil(1.5 * T3_opt / dt);
    const double unaligned_target = (k_base + 0.37) * dt;
    PlanOptions algoOptions;
    algoOptions.cycle_time = dt;
    algoOptions.duration = unaligned_target;
    algorithm::TOPPRA3 algo(path, constraints(true), algoOptions);
    EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
    EXPECT_NEAR(algo.makeParameterizer()->duration(), (k_base + 1.0) * dt, 1e-9);
  }
  // 4) Large dt (>= optimal) quantizes to at least 1 * dt.
  {
    const double big_dt = 10.0 * std::ceil(T3_opt + 1.0);
    PlanOptions algoOptions;
    algoOptions.cycle_time = big_dt;
    algorithm::TOPPRA3 algo(path, constraints(true), algoOptions);
    EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
    EXPECT_NEAR(algo.makeParameterizer()->duration(), big_dt, 1e-9 * big_dt);
  }
  // 5) A cycle time of 0 disables quantization.
  {
    PlanOptions algoOptions;
    algoOptions.cycle_time = 0.0;
    algorithm::TOPPRA3 algo(path, constraints(true), algoOptions);
    EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
    ASSERT_TRUE(algo.parameterizationData().minimum_duration.has_value());
    EXPECT_NEAR(*algo.parameterizationData().minimum_duration, T3_opt, 1e-9 * T3_opt);
    EXPECT_NEAR(algo.makeParameterizer()->duration(), T3_opt, 1e-9 * T3_opt);
  }

  // 6) An optimal duration that is already a whole number of cycles (up to the
  //    rounding of T / dt) is not stretched by an extra cycle, however many
  //    cycles it lasts.
  {
    int stretched = 0;
    for (int cycles = 7; cycles < 40000; cycles += 797) {
      PlanOptions algoOptions;
      algoOptions.cycle_time = T3_opt / cycles;
      algorithm::TOPPRA3 algo(path, constraints(true), algoOptions);
      EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
      const double T = algo.makeParameterizer()->duration();
      if (!(std::abs(T - T3_opt) <= 1e-9 * T3_opt)) ++stretched;
    }
    EXPECT_EQ(stretched, 0);
  }

  // Invalid cycle times fail with ERR_INVALID_INPUT.
  for (double invalid : {-0.001, std::numeric_limits<double>::quiet_NaN(),
                         std::numeric_limits<double>::infinity()}) {
    PlanOptions algoOptions;
    algoOptions.cycle_time = invalid;
    EXPECT_EQ(solve(algorithm::TOPPRA3(path, constraints(true), algoOptions)),
              ReturnCode::ERR_INVALID_INPUT);
  }

  // sampleAtCycle on an unquantized trajectory clamps the final timestamp to duration.
  {
    const ParameterizerPtr unaligned = base3.makeParameterizer();
    const double dt = 0.037;  // deliberately non-divisor
    Vector times;
    Vectors sq, sqd, sqdd, sqddd;
    unaligned->sampleAtCycle(dt, times, sq, sqd, sqdd, sqddd);
    const Eigen::Index K = static_cast<Eigen::Index>(std::ceil(unaligned->duration() / dt));
    EXPECT_EQ(times.size(), K + 1);
    for (Eigen::Index k = 0; k < K; ++k) EXPECT_NEAR(times[k], k * dt, 1e-12);
    EXPECT_NEAR(times[K], unaligned->duration(), 1e-15);
    EXPECT_LT((sq.back() - path->evalSingle(1.0, 0)).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_ANY_THROW(unaligned->sampleAtCycle(0.0, times, sq, sqd, sqdd, sqddd));
    EXPECT_ANY_THROW(unaligned->sampleAtCycle(-0.01, times, sq, sqd, sqdd, sqddd));
    EXPECT_ANY_THROW(unaligned->sampleAtCycle(std::numeric_limits<double>::quiet_NaN(), times, sq,
                                              sqd, sqdd, sqddd));
    EXPECT_ANY_THROW(unaligned->sampleAtCycle(std::numeric_limits<double>::infinity(), times, sq,
                                              sqd, sqdd, sqddd));
  }
}

TEST(Algorithm, Toppra3ReportsInfiniteCostsForNonfiniteIntervalDuration) {
  // The implementation of TOPPRA3, with its duration evaluation exposed.
  struct InspectModel : algorithm::Toppra3Core {
    using Toppra3Core::duration;
    using Toppra3Core::Toppra3Core;
  };
  const Vector s = Vector::LinSpaced(2, 0, 1);
  const Vectors wp = {Vector::Constant(1, 0), Vector::Constant(1, 1)};
  const auto path = PiecewisePolyPath::cubicSpline(wp, s);
  const Vector vlim = Vector::Constant(1, 1), alim = Vector::Constant(1, 2),
               jlim = Vector::Constant(1, 10);
  InspectModel algo(path, {std::make_shared<constraint::JointVelocity>(vlim),
                           std::make_shared<constraint::JointAcceleration>(alim),
                           std::make_shared<constraint::JointJerk>(jlim)});
  algo.setGridpoints(Vector::LinSpaced(7, 0, 1));
  EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);

  const ParameterizationData& data = algo.parameterizationData();
  Vector x = data.path_velocities_squared;
  Vector a = data.path_accelerations;
  // Make interior interval 2 have v0 == 0, v1 == 0, a0 == a1 == 0 so intervalDuration returns +inf,
  // while interval 0 still has positive speed at knot 1.
  x[2] = 0;
  x[3] = 0;
  a[2] = 0;
  a[3] = 0;

  const value_type dur = algo.duration(x, a);
  EXPECT_TRUE(!std::isnan(dur) && std::isinf(dur) && dur > 0);
}

TEST(Algorithm, ValidatesToppra3AndLimitEnforcementOptions) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  const GeometricPathPtr path = straightLine(Vector::Zero(1), Vector::Ones(1));
  const LinearConstraintPtrs c{std::make_shared<constraint::JointVelocity>(Vector::Ones(1))};

  auto badTopp3 = [&](auto mutate) {
    PlanOptions options;
    mutate(options.toppra3);
    EXPECT_EQ(solve(algorithm::TOPPRA3(path, c, options)), ReturnCode::ERR_INVALID_INPUT);
  };
  badTopp3([](auto& o) { o.max_iterations = -1; });
  badTopp3([](auto& o) { o.tolerance = -1e-4; });
  badTopp3([&](auto& o) { o.tolerance = nan; });

  auto badEnf = [&](auto mutate) {
    PlanOptions options;
    mutate(options.enforcement);
    EXPECT_EQ(solve(algorithm::TOPPRA3(path, c, options)), ReturnCode::ERR_INVALID_INPUT);
  };
  badEnf([](auto& e) { e.max_iterations = -1; });
  badEnf([](auto& e) { e.tolerance = -1e-4; });
  badEnf([&](auto& e) { e.tolerance = nan; });
  badEnf([&](auto& e) { e.tolerance = inf; });
  badEnf([](auto& e) { e.grid_refinements = -1; });
  badEnf([](auto& e) { e.samples_per_segment = 0; });
  badEnf([](auto& e) { e.samples_per_segment = -4; });
}

TEST(Algorithm, ToppraForwardPassHandlesNearlyHorizontalRows) {
  // 1. 1-DOF cubic q(s) = -(s - 0.5)^2 + eps * (s - 0.5)^3 on [0, 1].
  // Near s = 0.5, the next-gridpoint acceleration coefficient q' + 2 * d * q'' is O(eps * d^2),
  // which previously bypassed kRelativeZero slack and blew up rem / a in forwardStep().
  for (double eps : {0.0, 1e-10, -1e-10, 1e-9, -1e-9, 1e-8, -1e-8}) {
    Matrix c(4, 1);
    c(0, 0) = eps;
    c(1, 0) = -1.0 - 1.5 * eps;
    c(2, 0) = 1.0 + 0.75 * eps;
    c(3, 0) = -0.25 - 0.125 * eps;
    const auto path =
        std::make_shared<PiecewisePolyPath>(Matrices{c}, std::vector<double>{0.0, 1.0});
    for (double amax : {1.37, 10.2187068370775}) {
      const LinearConstraintPtrs lims{
          std::make_shared<constraint::JointVelocity>(Vector::Constant(1, 100.0)),
          std::make_shared<constraint::JointAcceleration>(Vector::Constant(1, amax)),
      };
      for (int N : {100, 200, 256}) {
        for (bool fast : {false, true}) {
          PlanOptions opts = fast ? fastPlanOptions() : strictPlanOptions();
          opts.algorithm = PlanOptions::Algorithm::TOPPRA;
          opts.intervals = N;
          opts.enforcement.grid_refinements = 0;
          const PlanResult res = plan(path, lims, opts);
          ASSERT_TRUE(res.ok()) << "eps=" << eps << " amax=" << amax << " N=" << N
                                << " fast=" << fast << " status=" << toString(res.status())
                                << " msg=" << res.data.message;
          EXPECT_TRUE(res.data.limits_satisfied);
          ASSERT_TRUE(res.trajectory != nullptr);
          EXPECT_TRUE(std::isfinite(res.trajectory->duration()));
          EXPECT_GT(res.trajectory->duration(), 0.0);
          EXPECT_LE(res.data.max_limit_ratio.value_or(0.0), 1.0 + opts.enforcement.tolerance);
        }
      }
    }
  }

  // 2. Smooth 6-DOF symmetric cubic spline with per-axis ToolVelocity + ToolAcceleration
  // (mirrors the 64-waypoint spherical-wrist elbow arch that triggered ERR_FAIL_FORWARD_PASS
  // in fast mode due to a ~1.8e-12 normalized slope on joint 2).
  auto rodrigues = [](const Eigen::Vector3d& axis, double angle) {
    const double c = std::cos(angle), s = std::sin(angle), v = 1.0 - c;
    const double x = axis.x(), y = axis.y(), z = axis.z();
    Eigen::Matrix3d R;
    R << x * x * v + c, x * y * v - z * s, x * z * v + y * s, y * x * v + z * s, y * y * v + c,
        y * z * v - x * s, z * x * v - y * s, z * y * v + x * s, z * z * v + c;
    return R;
  };
  struct JointDef {
    Eigen::Vector3d xyz, axis;
  };
  const JointDef joints[6] = {
      {{0.0, 0.0, 0.40}, {0, 0, 1}}, {{0.0, 0.0, 0.0}, {0, 1, 0}}, {{0.45, 0.0, 0.0}, {0, 1, 0}},
      {{0.40, 0.0, 0.0}, {0, 0, 1}}, {{0.0, 0.0, 0.0}, {0, 1, 0}}, {{0.0, 0.0, 0.0}, {0, 0, 1}},
  };
  const Eigen::Vector3d tool_xyz(0.0, 0.0, 0.12);
  auto toolState = [&](const Vector& q, const Vector& qd, const Vector* qdd) {
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d w = Eigen::Vector3d::Zero(), alpha = Eigen::Vector3d::Zero();
    Eigen::Vector3d v = Eigen::Vector3d::Zero(), a = Eigen::Vector3d::Zero();
    for (int i = 0; i < 6; ++i) {
      const Eigen::Vector3d r = R * joints[i].xyz;
      const Eigen::Vector3d wr = w.cross(r);
      v += wr;
      if (qdd) a += alpha.cross(r) + w.cross(wr);
      const Eigen::Vector3d z = R * joints[i].axis;
      if (qdd) alpha += (*qdd)[i] * z + qd[i] * w.cross(z);
      w += qd[i] * z;
      R = R * rodrigues(joints[i].axis, q[i]);
    }
    const Eigen::Vector3d rt = R * tool_xyz;
    const Eigen::Vector3d wrt = w.cross(rt);
    v += wrt;
    if (qdd) a += alpha.cross(rt) + w.cross(wrt);
    return std::pair<Vector, Vector>(v, a);
  };

  constexpr double kPi = 3.14159265358979323846;
  constexpr int kNumWaypoints = 64;
  constexpr double kA2 = 0.45, kA3 = 0.40, kD1 = 0.40, kDt = 0.12;
  const double r_peak = 0.83, r_end = 0.62, z_off = 0.02, phi0 = 0.3, dphi = 0.25;
  const Eigen::Matrix3d R_tgt = rodrigues({0, 0, 1}, phi0) * rodrigues({0, 1, 0}, 0.45);
  Vectors wps;
  wps.reserve(kNumWaypoints);
  for (int i = 0; i < kNumWaypoints; ++i) {
    const double u = static_cast<double>(i) / static_cast<double>(kNumWaypoints - 1);
    const double r = r_end + (r_peak - r_end) * std::sin(kPi * u);
    const double phi = phi0 + dphi * (u - 0.5);
    const Eigen::Vector3d pw(r * std::cos(phi), r * std::sin(phi), kD1 + z_off);
    const Eigen::Vector3d p_tcp = pw + kDt * R_tgt.col(2);
    const Eigen::Vector3d pw_ik = p_tcp - kDt * R_tgt.col(2);
    const double q1 = std::atan2(pw_ik.y(), pw_ik.x());
    const double rho = std::hypot(pw_ik.x(), pw_ik.y());
    const double h = -(pw_ik.z() - kD1);
    const double c3 =
        std::clamp((rho * rho + h * h - kA2 * kA2 - kA3 * kA3) / (2.0 * kA2 * kA3), -1.0, 1.0);
    const double s3 = std::sqrt(std::max(0.0, 1.0 - c3 * c3));
    const double q3 = std::atan2(s3, c3);
    const double q2 = std::atan2(h, rho) - std::atan2(kA3 * s3, kA2 + kA3 * c3);
    const Eigen::Matrix3d R03 = rodrigues({0, 0, 1}, q1) * rodrigues({0, 1, 0}, q2 + q3);
    const Eigen::Matrix3d R36 = R03.transpose() * R_tgt;
    const double q5 = std::atan2(std::hypot(R36(0, 2), R36(1, 2)), R36(2, 2));
    const double q4 = std::atan2(R36(1, 2), R36(0, 2));
    const double q6 = std::atan2(R36(2, 1), -R36(2, 0));
    Vector q(6);
    q << q1, q2, q3, q4, q5, q6;
    wps.push_back(q);
  }
  const auto path6 =
      PiecewisePolyPath::cubicSpline(wps, {}, {BoundaryCond::Clamped, BoundaryCond::Clamped});
  Vector vmax(6), amax(6), tv(3), ta(3);
  vmax << 3.5, 3.7, 4.3, 4.0, 4.1, 3.8;
  amax << 12.3, 12.5, 10.2, 11.5, 16.4, 16.6;
  tv << 0.56, 0.65, 1.07;
  ta << 7.7, 7.8, 4.5;
  const LinearConstraintPtrs lims6{
      std::make_shared<constraint::JointVelocity>(vmax),
      std::make_shared<constraint::JointAcceleration>(amax),
      std::make_shared<constraint::ToolVelocity>(
          [&](const Vector& q, const Vector& qd) -> Vector {
            return toolState(q, qd, nullptr).first;
          },
          tv),
      std::make_shared<constraint::ToolAcceleration>(
          [&](const Vector& q, const Vector& qd, const Vector& qdd) -> Vector {
            return toolState(q, qd, &qdd).second;
          },
          ta),
  };
  PlanOptions strictOpts = strictPlanOptions();
  strictOpts.algorithm = PlanOptions::Algorithm::TOPPRA;
  PlanOptions fastOpts = fastPlanOptions();
  fastOpts.algorithm = PlanOptions::Algorithm::TOPPRA;
  const PlanResult strictRes = plan(path6, lims6, strictOpts);
  const PlanResult fastRes = plan(path6, lims6, fastOpts);
  ASSERT_TRUE(strictRes.ok()) << strictRes.data.message;
  ASSERT_TRUE(fastRes.ok()) << fastRes.data.message;
  EXPECT_TRUE(strictRes.data.limits_satisfied);
  EXPECT_TRUE(fastRes.data.limits_satisfied);
  const double dStrict = strictRes.trajectory->duration();
  const double dFast = fastRes.trajectory->duration();
  EXPECT_NEAR(dFast, dStrict, 0.01 * dStrict);
}

TEST(Algorithm, JerkOnlyRestToRestAndMovingEnd) {
  const auto path = straightLine(Vector::Zero(1), Vector::Ones(1));
  const LinearConstraintPtrs jerkOnly{
      std::make_shared<constraint::JointJerk>(Vector::Constant(1, 10.0)),
  };

  {
    PlanOptions opts = strictPlanOptions();
    opts.algorithm = PlanOptions::Algorithm::TOPPRA3;
    opts.toppra3.zero_end_acceleration = true;
    const PlanResult res = plan(path, jerkOnly, opts);
    ASSERT_TRUE(res.ok()) << res.data.message;
    EXPECT_TRUE(res.data.limits_satisfied);
    EXPECT_LE(jerkOnly[0]->maxLimitRatio(*res.trajectory, 64), 1.0 + 1e-3);
  }
  {
    PlanOptions opts = strictPlanOptions();
    opts.algorithm = PlanOptions::Algorithm::TOPPRA3;
    opts.toppra3.zero_end_acceleration = false;
    const PlanResult res = plan(path, jerkOnly, opts);
    EXPECT_EQ(res.status(), ReturnCode::ERR_INVALID_INPUT);
    EXPECT_NE(res.data.message.find("No constraint bounds the path velocity"), std::string::npos)
        << res.data.message;
  }

  for (const double vEnd : {0.5, 0.0}) {
    SCOPED_TRACE(vEnd);
    PathState start, end;
    start.velocity = 0.5;
    end.velocity = vEnd;
    PlanOptions opts = strictPlanOptions();
    opts.algorithm = PlanOptions::Algorithm::TOPPRA3;
    const PlanResult res = plan(path, jerkOnly, start, end, opts);
    ASSERT_TRUE(res.ok()) << res.data.message;
    EXPECT_TRUE(res.data.limits_satisfied);
    EXPECT_LE(jerkOnly[0]->maxLimitRatio(*res.trajectory, 64), 1.0 + 1e-3);
  }
}

TEST(Algorithm, CustomConstraintNegativeInfinityUpperBoundRejected) {
  const auto path = straightLine(Vector::Zero(1), Vector::Ones(1));
  auto vel = std::make_shared<constraint::JointVelocity>(Vector::Constant(1, 2.0));
  auto acc = std::make_shared<constraint::JointAcceleration>(Vector::Constant(1, 5.0));
  auto jrk = std::make_shared<constraint::JointJerk>(Vector::Constant(1, 20.0));

  struct NegInfSecondOrder : LinearConstraint {
    NegInfSecondOrder() : LinearConstraint(1, 1, false, false, false) {}
    void computeParamsImpl(const GeometricPath& p, const Vector& g, Vectors& a, Vectors& b,
                           Vectors& c, Matrices& F, Vectors& gv, Bounds&, Bounds&) const override {
      const Eigen::Index n = g.size();
      a = p.eval(g, 1);
      b = p.eval(g, 2);
      c.assign(static_cast<std::size_t>(n), Vector::Zero(1));
      F.assign(static_cast<std::size_t>(n), Matrix::Ones(1, 1));
      gv.assign(static_cast<std::size_t>(n),
                Vector::Constant(1, -std::numeric_limits<value_type>::infinity()));
    }
  };

  struct NegInfThirdOrderInteriorOnly : LinearConstraint {
    explicit NegInfThirdOrderInteriorOnly(bool interiorOnly)
        : LinearConstraint(0, 0, false, false, false), m_interiorOnly(interiorOnly) {}
    bool m_interiorOnly;
    int order() const override { return 3; }
    Eigen::Index nbThirdOrderRows() const override { return 1; }
    void computeParamsImpl(const GeometricPath&, const Vector&, Vectors&, Vectors&, Vectors&,
                           Matrices&, Vectors&, Bounds&, Bounds&) const override {}
    void computeThirdOrderParams(value_type s, const Vector&, const Vector& dq, const Vector& ddq,
                                 const Vector& dddq, Vector& Fa, Vector& Fb, Vector& Fc, Vector& Fe,
                                 Vector& Fd, Vector& G) const override {
      Fa = dq.head(1);
      Fb = 3.0 * ddq.head(1);
      Fc = dddq.head(1);
      Fe = Vector::Zero(1);
      Fd = Vector::Zero(1);
      const bool bad = !m_interiorOnly || (s > 0.41 && s < 0.49);
      G = Vector::Constant(1, bad ? -std::numeric_limits<value_type>::infinity() : 100.0);
    }
  };

  for (const bool enforce : {false, true}) {
    SCOPED_TRACE(enforce);
    PlanOptions opts = strictPlanOptions();
    opts.algorithm = PlanOptions::Algorithm::TOPPRA3;
    opts.intervals = 10;
    opts.enforcement.enabled = enforce;

    const PlanResult res2 =
        plan(path, {vel, acc, jrk, std::make_shared<NegInfSecondOrder>()}, opts);
    EXPECT_FALSE(res2.ok()) << "2nd-order -infty should be rejected (enforce=" << enforce << ")";

    const PlanResult res3 =
        plan(path, {vel, acc, jrk, std::make_shared<NegInfThirdOrderInteriorOnly>(false)}, opts);
    EXPECT_FALSE(res3.ok()) << "3rd-order -infty should be rejected (enforce=" << enforce << ")";

    // Knots at 0.0, 0.1, ..., 1.0 are finite (+100); interior sample inside (0.41, 0.49) is -infty.
    const PlanResult res3Int =
        plan(path, {vel, acc, jrk, std::make_shared<NegInfThirdOrderInteriorOnly>(true)}, opts);
    EXPECT_FALSE(res3Int.ok()) << "3rd-order interior -infty should be rejected (enforce="
                               << enforce << ")";
  }
}

TEST(Algorithm, CustomConstraintOrderOneRejected) {
  struct OrderOneConstraint : LinearConstraint {
    OrderOneConstraint() : LinearConstraint(0, 0, true, false, false) {}
    int order() const override { return 1; }
    void computeParamsImpl(const GeometricPath&, const Vector&, Vectors&, Vectors&, Vectors&,
                           Matrices&, Vectors&, Bounds&, Bounds&) const override {}
  };

  const auto path = straightLine(Vector::Zero(1), Vector::Ones(1));
  const LinearConstraintPtrs cs{
      std::make_shared<constraint::JointVelocity>(Vector::Constant(1, 2.0)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(1, 5.0)),
      std::make_shared<OrderOneConstraint>(),
  };

  PlanOptions toppraOpts = strictPlanOptions();
  toppraOpts.algorithm = PlanOptions::Algorithm::TOPPRA;
  EXPECT_EQ(plan(path, cs, toppraOpts).status(), ReturnCode::ERR_INVALID_INPUT);

  PlanOptions toppra3Opts = strictPlanOptions();
  toppra3Opts.algorithm = PlanOptions::Algorithm::TOPPRA3;
  EXPECT_EQ(plan(path, cs, toppra3Opts).status(), ReturnCode::ERR_INVALID_INPUT);

  PlanOptions autoOpts = strictPlanOptions();
  autoOpts.algorithm = PlanOptions::Algorithm::Auto;
  EXPECT_EQ(plan(path, cs, autoOpts).status(), ReturnCode::ERR_INVALID_INPUT);
}

TEST(Algorithm, ToppraQuinticSplineIgnoresToppra3Options) {
  const auto path = straightLine(Vector::Zero(1), Vector::Ones(1));
  const LinearConstraintPtrs cs{
      std::make_shared<constraint::JointVelocity>(Vector::Constant(1, 2.0)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(1, 5.0)),
  };

  PlanOptions opts = strictPlanOptions();
  opts.algorithm = PlanOptions::Algorithm::TOPPRA;
  opts.output = OutputType::QuinticSpline;
  opts.toppra3.max_iterations = -1;

  // Non-default rest sub-segment (position set, velocity and acceleration zero).
  PathState startRest, endRest;
  startRest.position = 0.1;
  endRest.position = 0.9;
  const PlanResult restSub = plan(path, cs, startRest, endRest, opts);
  ASSERT_EQ(restSub.status(), ReturnCode::OK) << restSub.data.message;

  // Moving start routed through Toppra3Core(..., asToppra=true).
  PathState startMoving;
  startMoving.velocity = 0.5;
  const PlanResult moving = plan(path, cs, startMoving, PathState{}, opts);
  ASSERT_EQ(moving.status(), ReturnCode::OK) << moving.data.message;
}
