// Behavior on inputs that a production caller will eventually send: other
// units, non-smooth paths, invalid values, grids too coarse for the path.
#include <gtest/gtest.h>

#include <vegam/all.hpp>

#include "test_options.hpp"
#include "test_random.hpp"

#include <iostream>
#include <limits>
#include <random>

#include "algorithm/toppra3_core.hpp"
#include "solver/lp2d.hpp"

using namespace vegam;

namespace {

Vectors randomWaypoints(int dof, int nwp, unsigned seed) {
  return vegam_test::randomWaypoints(nwp, dof, seed);
}

// Waypoints in [-1, 1] that are the same on every platform (the raw output
// of minstd_rand is specified by the standard; rand() is not).
Vectors portableWaypoints(int dof, int nwp, unsigned seed) {
  return vegam_test::randomWaypoints(nwp, dof, seed);
}

// Clamped cubic spline through the waypoints, over [0, length].
GeometricPathPtr splinePath(const Vectors& w, double length = 1) {
  return PiecewisePolyPath::cubicSpline(
      w, Vector::LinSpaced(static_cast<Eigen::Index>(w.size()), 0, length),
      {BoundaryCond::Clamped, BoundaryCond::Clamped});
}

// Piecewise linear path through the waypoints.
PiecewisePolyPathPtr polyline(const Vectors& w) {
  Matrices coefficients;
  std::vector<value_type> breakpoints{0};
  for (std::size_t i = 0; i + 1 < w.size(); ++i) {
    Matrix c(2, w[i].size());
    c.row(0) = (w[i + 1] - w[i]).transpose();
    c.row(1) = w[i].transpose();
    coefficients.push_back(c);
    breakpoints.push_back(static_cast<value_type>(i + 1));
  }
  return std::make_shared<PiecewisePolyPath>(coefficients, breakpoints);
}

LinearConstraintPtrs limits(const Vector& v, const Vector& a, const Vector& j = Vector()) {
  LinearConstraintPtrs c{std::make_shared<constraint::JointVelocity>(v),
                         std::make_shared<constraint::JointAcceleration>(a)};
  if (j.size()) c.push_back(std::make_shared<constraint::JointJerk>(j));
  return c;
}

// Largest limit ratios of a trajectory sampled densely in time.
double worstRatio(const Parameterizer& traj, const Vector& v, const Vector& a, const Vector& j,
                  int n = 20001) {
  const Vector ts = Vector::LinSpaced(n, 0, traj.duration());
  Vectors q, qd, qdd, qddd;
  traj.evalDerivatives(ts, q, qd, qdd, qddd);
  double worst = 0;
  for (int i = 0; i < n; ++i) {
    worst = std::max(worst, qd[i].cwiseQuotient(v).cwiseAbs().maxCoeff());
    worst = std::max(worst, qdd[i].cwiseQuotient(a).cwiseAbs().maxCoeff());
    if (j.size()) worst = std::max(worst, qddd[i].cwiseQuotient(j).cwiseAbs().maxCoeff());
  }
  return worst;
}

template <class F>
std::string messageOf(F&& f) {
  try {
    f();
  } catch (const std::invalid_argument& e) {
    return e.what();
  }
  return "";
}

// The message of a computation that rejects its input as invalid ("" otherwise).
std::string invalidInputMessage(PathParameterizationAlgorithm& algo) {
  if (algo.computePathParameterization() != ReturnCode::ERR_INVALID_INPUT) return "";
  return algo.parameterizationData().message;
}

}  // namespace

TEST(Robustness, Toppra3EnforcesSecondOrderLimitsWithoutJerkConstraints) {
  // Used to read out of bounds: the limit enforcement asked the jerk
  // refinement, which had not run, to constrain the violating samples.
  const Vector v = Vector::Constant(3, 2.0), a = Vector::Constant(3, 5.0);
  for (unsigned seed : {1u, 2u, 3u}) {
    algorithm::TOPPRA3 algo(splinePath(randomWaypoints(3, 6, seed)), limits(v, a),
                            withIntervals(60));
    EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
    EXPECT_TRUE(algo.parameterizationData().limits_satisfied);
    EXPECT_LE(worstRatio(*algo.makeParameterizer(), v, a, Vector()), 1 + 1e-3);
  }
}

namespace {
struct Durations {
  double second, third;
};

Durations solveDurations(const Vectors& w, double length, double timeScale) {
  const Vector v = Vector::Constant(6, 2.0 / timeScale);
  const Vector a = Vector::Constant(6, 5.0 / (timeScale * timeScale));
  const Vector j = Vector::Constant(6, 30.0 / (timeScale * timeScale * timeScale));
  const auto path = splinePath(w, length);
  algorithm::TOPPRA second(path, limits(v, a), withIntervals(100));
  algorithm::TOPPRA3 third(path, limits(v, a, j), withIntervals(100));
  EXPECT_EQ(second.computePathParameterization(), ReturnCode::OK);
  EXPECT_EQ(third.computePathParameterization(), ReturnCode::OK);
  EXPECT_TRUE(third.parameterizationData().limits_satisfied);
  return {second.makeParameterizer()->duration(), third.makeParameterizer()->duration()};
}

void checkDurations(const Durations& actual, const Durations& reference, double timeScale) {
  EXPECT_NEAR(actual.second / timeScale, reference.second, 1e-6 * reference.second);
  EXPECT_NEAR(actual.third / timeScale, reference.third, 1e-3 * reference.third);
}
}  // namespace

TEST(Robustness, DurationIsIndependentOfPathParameterUnits) {
  const Vectors w = randomWaypoints(6, 6, 7);
  const Durations reference = solveDurations(w, 1, 1);
  for (double length : {1e-3, 1e-5, 1e4, 1e7}) {
    SCOPED_TRACE(length);
    checkDurations(solveDurations(w, length, 1), reference, 1);
  }
}

TEST(Robustness, DurationScalesWithLimitsFromMillisecondsToHours) {
  const Vectors w = randomWaypoints(6, 6, 8);
  const Durations reference = solveDurations(w, 1, 1);
  for (double k : {1e-3, 1e3, 1e5}) {
    SCOPED_TRACE(k);
    checkDurations(solveDurations(w, 1, k), reference, k);
  }
}

TEST(Robustness, LP2DVariableScalingHandlesUnitChanges) {
  // max y1 s.t. y0 + y1 <= 2, -y0 + y1 <= 0, within [0, 10]^2: (1, 1).
  solver::RowsX3 rows(2, 3);
  rows << 1, 1, 2, -1, 1, 0;
  solver::LP2D lp;
  Eigen::Vector2d y;
  EXPECT_TRUE(lp.solve({0, 1}, rows, {0, 0}, {10, 10}, y));
  EXPECT_NEAR(y[0], 1, 1e-9);
  EXPECT_NEAR(y[1], 1, 1e-9);
  // The same problem with y0 in units of 1e6 and y1 in units of 1e-9, which
  // the unit tolerances cannot resolve without the scale.
  const double s0 = 1e6, s1 = 1e-9;
  solver::RowsX3 scaled(2, 3);
  scaled << 1 / s0, 1 / s1, 2, -1 / s0, 1 / s1, 0;
  lp.resetWarmStart();
  EXPECT_TRUE(lp.solve({0, 1}, scaled, {0, 0}, {10 * s0, 10 * s1}, y, {s0, s1}));
  EXPECT_NEAR(y[0] / s0, 1, 1e-9);
  EXPECT_NEAR(y[1] / s1, 1, 1e-9);
  // Infeasible in the scaled units as well: y1 >= 3 against y1 <= 2 - y0.
  solver::RowsX3 infeasible(3, 3);
  infeasible << 1 / s0, 1 / s1, 2, -1 / s0, 1 / s1, 0, 0, -1 / s1, -3;
  lp.resetWarmStart();
  EXPECT_FALSE(lp.solve({0, 1}, infeasible, {0, 0}, {10 * s0, 10 * s1}, y, {s0, s1}));
}

TEST(Robustness, DerivativeJumpMeasuresPolynomialContinuity) {
  const Vectors w = randomWaypoints(4, 30, 11);
  const auto spline = std::dynamic_pointer_cast<PiecewisePolyPath>(splinePath(w));
  for (int order : {0, 1, 2}) EXPECT_LT(spline->derivativeJump(order), 1e-9);
  EXPECT_GT(spline->derivativeJump(3), 1e-3);  // a cubic spline is C2, not C3
  EXPECT_EQ(spline->derivativeJump(4), 0);

  double where = -1;
  const auto corners = polyline(w);
  EXPECT_LT(corners->derivativeJump(0), 1e-12);
  EXPECT_GT(corners->derivativeJump(1, &where), 0.1);
  EXPECT_TRUE(where >= 1 && where <= 28);

  // A single right angle has a known jump location.
  const auto corner = polyline({Vector::Zero(2), Vector::Unit(2, 0), Vector::Ones(2)});
  EXPECT_GT(corner->derivativeJump(1, &where), 0.5);
  EXPECT_EQ(where, 1);

  // The second derivative vanishes at the ends of the blends. Measure
  // roundoff relative to the derivatives inside the pieces.
  const auto blends = PiecewisePolyPath::blendedWaypoints(randomWaypoints(3, 6, 4), 1e-4);
  EXPECT_LT(blends->derivativeJump(2), 1e-10);

  // A joint that does not move only carries roundoff, which is not a jump.
  Vectors still = w;
  for (Vector& q : still) q[2] = 0.7;
  const auto partial = std::dynamic_pointer_cast<PiecewisePolyPath>(splinePath(still));
  for (int order : {0, 1, 2}) EXPECT_LT(partial->derivativeJump(order), 1e-9);
}

TEST(Robustness, RejectsDerivativeJumpsUnlessDeviationIsAllowed) {
  const Vectors w = randomWaypoints(3, 5, 12);
  const Vector v = Vector::Constant(3, 2.0), a = Vector::Constant(3, 5.0),
               j = Vector::Constant(3, 30.0);
  // Corners: the joint velocities of any trajectory that does not stop at
  // them would jump, while every sample of it satisfies the limits.
  for (bool jerk : {false, true}) {
    const GeometricPathPtr path = polyline(w);
    auto make = [&](const GeometricPathPtr& p) -> std::unique_ptr<PathParameterizationAlgorithm> {
      if (jerk) return std::make_unique<algorithm::TOPPRA3>(p, limits(v, a, j));
      return std::make_unique<algorithm::TOPPRA>(p, limits(v, a));
    };
    auto rejected = make(path);
    const std::string message = invalidInputMessage(*rejected);
    EXPECT_NE(message.find("first derivative of the path is discontinuous"), std::string::npos);
    EXPECT_NE(message.find("smoothPath"), std::string::npos);
    // Rounding the corners within a tube makes the path usable.
    auto algo = make(smoothPath(path, 0.05));
    EXPECT_EQ(algo->computePathParameterization(), ReturnCode::OK);
    const ParameterizerPtr traj = algo->makeParameterizer();
    EXPECT_TRUE(traj->validate());
    // No velocity jump: neighboring samples differ by at most the
    // acceleration limit times the time step.
    const Vector ts = Vector::LinSpaced(20001, 0, traj->duration());
    const Vectors qd = traj->eval(ts, 1);
    double step = 0;
    for (std::size_t i = 0; i + 1 < qd.size(); ++i)
      step = std::max(step, (qd[i + 1] - qd[i]).cwiseAbs().maxCoeff());
    EXPECT_LE(step, 1.05 * 5.0 * (ts[1] - ts[0]));
  }

  // A C1 path (Hermite spline) is fine for second-order limits, but its
  // acceleration jumps are infinite jerk.
  Vectors tangents;
  for (std::size_t i = 0; i < w.size(); ++i)
    tangents.push_back(i == 0 || i + 1 == w.size() ? Vector(Vector::Zero(3))
                                                   : Vector(0.5 * (w[i + 1] - w[i - 1])));
  const auto hermite =
      PiecewisePolyPath::cubicHermiteSpline(w, tangents, (Vector(5) << 0, 1, 2, 3, 4).finished());
  EXPECT_LT(hermite->derivativeJump(1), 1e-9);
  EXPECT_GT(hermite->derivativeJump(2), 1e-3);
  algorithm::TOPPRA second(hermite, limits(v, a));
  EXPECT_EQ(second.computePathParameterization(), ReturnCode::OK);
  algorithm::TOPPRA3 noJerk(hermite, limits(v, a));
  EXPECT_EQ(noJerk.computePathParameterization(), ReturnCode::OK);
  algorithm::TOPPRA3 third(hermite, limits(v, a, j));
  const std::string message = invalidInputMessage(third);
  EXPECT_NE(message.find("second derivative of the path is discontinuous"), std::string::npos);
  algorithm::TOPPRA3 rounded(smoothPath(hermite, 0.05), limits(v, a, j));
  EXPECT_EQ(rounded.computePathParameterization(), ReturnCode::OK);
  EXPECT_LE(worstRatio(*rounded.makeParameterizer(), v, a, j), 1 + 2e-3);
}

TEST(Robustness, ReportsInvalidValues) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const Vector one = Vector::Ones(2);
  Vector bad = one;
  bad[1] = nan;
  auto idDyn = [](const Vector&, const Vector&, const Vector& qdd) { return qdd; };
  EXPECT_ANY_THROW(constraint::JointVelocity(constraint::Limits(-one, bad)));
  EXPECT_ANY_THROW(constraint::JointAcceleration(constraint::Limits(-bad, one)));
  EXPECT_ANY_THROW(constraint::JointJerk(constraint::Limits(-one, bad)));
  EXPECT_ANY_THROW(constraint::JointTorque(idDyn, constraint::Limits(-one, bad)));
  EXPECT_ANY_THROW(constraint::ToolVelocity([](const Vector&, const Vector& qd) { return qd; },
                                            constraint::Limits(-one, bad)));
  // An infinite limit means no limit.
  Vector open = one;
  open[1] = infty;
  const GeometricPathPtr path = splinePath(randomWaypoints(2, 5, 13));
  algorithm::TOPPRA3 unlimited(path, {std::make_shared<constraint::JointVelocity>(open),
                                      std::make_shared<constraint::JointAcceleration>(5 * open),
                                      std::make_shared<constraint::JointJerk>(30 * open)});
  EXPECT_EQ(unlimited.computePathParameterization(), ReturnCode::OK);
  EXPECT_TRUE(unlimited.parameterizationData().limits_satisfied);

  algorithm::TOPPRA algo(path, limits(one, 5 * one));
  EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);

  // A path that is not finite: cubicSpline rejects NaN upfront, and the
  // algorithm also catches non-finite values from a custom GeometricPath.
  Vectors w = randomWaypoints(2, 5, 13);
  w[2][0] = nan;
  EXPECT_NE(messageOf([&] { splinePath(w); }).find("finite"), std::string::npos);
  struct NanPath : GeometricPath {
    explicit NanPath(double bad) : GeometricPath(2), bad(bad) {}
    Vector evalSingle(value_type s, int order = 0) const override {
      if (order == 0) return (Vector(2) << s, s).finished();
      if (order == 1) return (Vector(2) << 1.0, s > 0.4 ? bad : 1.0).finished();
      return Vector::Zero(2);
    }
    Bound pathInterval() const override { return Bound(0, 1); }
    double bad;
  };
  algorithm::TOPPRA onNan(std::make_shared<NanPath>(nan), limits(one, 5 * one), withIntervals(20));
  EXPECT_NE(invalidInputMessage(onNan).find("not finite"), std::string::npos);

  // User functions returning the wrong size, or values that are not finite.
  for (int kind = 0; kind < 3; ++kind) {
    auto dynamics = [kind, nan](const Vector&, const Vector&, const Vector& qdd) -> Vector {
      if (kind == 0) return Vector::Zero(3);
      if (kind == 1) return Vector::Constant(2, nan);
      return qdd;
    };
    algorithm::TOPPRA withTorque(path,
                                 {std::make_shared<constraint::JointVelocity>(one),
                                  std::make_shared<constraint::JointTorque>(dynamics, 5 * one)});
    if (kind == 2) {
      EXPECT_EQ(withTorque.computePathParameterization(), ReturnCode::OK);
    } else {
      const std::string message = invalidInputMessage(withTorque);
      EXPECT_NE(message.find("JointTorque: the inverse dynamics returned"), std::string::npos);
    }
  }
  // Torque limits for another number of joints.
  const Vector three = Vector::Ones(3);
  algorithm::TOPPRA mismatch(path, {std::make_shared<constraint::JointTorque>(idDyn, three)});
  EXPECT_NE(invalidInputMessage(mismatch).find("dof mismatch"), std::string::npos);
}

TEST(Robustness, RejectsLimitsThatForbidMotion) {
  const GeometricPathPtr path = splinePath(randomWaypoints(2, 5, 14));
  Vector v = Vector::Ones(2);
  v[1] = 0;  // joint 1 must move but may not
  const Vector a = Vector::Constant(2, 5.0), j = Vector::Constant(2, 30.0);
  algorithm::TOPPRA second(path, limits(v, a));
  EXPECT_EQ(second.computePathParameterization(), ReturnCode::ERR_FAIL_CONTROLLABLE);
  EXPECT_NE(second.parameterizationData().message.find("no positive path velocity"),
            std::string::npos);
  algorithm::TOPPRA3 third(path, limits(v, a, j));
  EXPECT_EQ(third.computePathParameterization(), ReturnCode::ERR_FAIL_CONTROLLABLE);
}

TEST(Robustness, RefinesCoarseGridOrSlowsTrajectory) {
  // 39 spline segments with one interval each, and a single re-solve per
  // grid: the limits vary too much between gridpoints for one round of
  // local tightening to bring the output within them.
  const int dof = 7;
  const GeometricPathPtr path = splinePath(portableWaypoints(dof, 40, 1));
  const Vector v = Vector::Constant(dof, 1.0), a = Vector::Constant(dof, 10.0),
               j = Vector::Constant(dof, 1000.0);

  // Reference: a grid fine enough.
  algorithm::TOPPRA3 fine(path, limits(v, a, j), withIntervals(800));
  EXPECT_EQ(fine.computePathParameterization(), ReturnCode::OK);
  EXPECT_EQ(fine.parameterizationData().time_scaling, 1);
  const double Tfine = fine.makeParameterizer()->duration();

  // Neither remedy: the failure is reported, with the best attempt.
  PlanOptions strictOptions = strictPlanOptions().withIntervals(39);
  strictOptions.enforcement.max_iterations = 2;
  strictOptions.enforcement.grid_refinements = 0;
  strictOptions.enforcement.uniform_slowdown = false;
  algorithm::TOPPRA3 strict(path, limits(v, a, j), strictOptions);
  EXPECT_EQ(strict.computePathParameterization(), ReturnCode::ERR_LIMITS_NOT_SATISFIED);
  const ParameterizationData before = strict.parameterizationData();
  EXPECT_FALSE(before.limits_satisfied);
  EXPECT_TRUE(before.max_limit_ratio.has_value() && *before.max_limit_ratio > 1.02);
  EXPECT_EQ(before.status, ReturnCode::ERR_LIMITS_NOT_SATISFIED);
  EXPECT_EQ(strict.makeParameterizer(), nullptr);
  const ParameterizerPtr best = strict.makeBestAttempt();
  ASSERT_NE(best, nullptr);
  const double Tviolating = best->duration();
  EXPECT_GT(worstRatio(*best, v, a, j), 1.02);

  // Uniform slow-down only: within the limits, at the cost of duration.
  PlanOptions slowedOptions = strictOptions;
  slowedOptions.enforcement.uniform_slowdown = true;
  algorithm::TOPPRA3 slowed(path, limits(v, a, j), slowedOptions);
  EXPECT_EQ(slowed.computePathParameterization(), ReturnCode::OK);
  const ParameterizationData& ds = slowed.parameterizationData();
  EXPECT_TRUE(ds.limits_satisfied);
  EXPECT_TRUE(ds.max_limit_ratio.has_value() && *ds.max_limit_ratio <= 1 + 1e-4);
  // The smallest stretch that works: no more than the worst ratio, which
  // is what a velocity needs (accelerations and jerks need less).
  EXPECT_GT(ds.time_scaling, 1.02);
  EXPECT_LE(ds.time_scaling, *before.max_limit_ratio * (1 + 1e-3));
  EXPECT_EQ(ds.gridpoints.size(), before.gridpoints.size());
  const ParameterizerPtr slowTraj = slowed.makeParameterizer();
  EXPECT_NEAR(slowTraj->duration(), ds.time_scaling * Tviolating, 1e-9 * Tviolating);
  const double slowRatio = worstRatio(*slowTraj, v, a, j);
  EXPECT_LE(slowRatio, 1 + 1e-3);
  EXPECT_GE(slowRatio, 0.98);
  EXPECT_NE(slowed.parameterizationData().message.find("slowed down uniformly"), std::string::npos);

  // Default remedies: the grid is refined instead, which costs little
  // duration.
  PlanOptions refinedOptions = strictPlanOptions().withIntervals(39);
  refinedOptions.enforcement.max_iterations = 2;
  algorithm::TOPPRA3 refined(path, limits(v, a, j), refinedOptions);
  EXPECT_EQ(refined.computePathParameterization(), ReturnCode::OK);
  const ParameterizationData& dr = refined.parameterizationData();
  EXPECT_TRUE(dr.limits_satisfied);
  EXPECT_EQ(dr.time_scaling, 1);
  EXPECT_GT(dr.gridpoints.size(), before.gridpoints.size());
  const ParameterizerPtr refinedTraj = refined.makeParameterizer();
  EXPECT_LE(worstRatio(*refinedTraj, v, a, j), 1 + 2e-3);
  EXPECT_LE(refinedTraj->duration(), 1.25 * Tfine);
  EXPECT_LT(refinedTraj->duration(), slowTraj->duration());
  std::cout << "    coarse grid: violating " << Tviolating << " s (ratio "
            << before.max_limit_ratio.value_or(-1) << "), slowed down " << slowTraj->duration()
            << " s, refined " << refinedTraj->duration() << " s on " << dr.gridpoints.size() - 1
            << " intervals, fine grid " << Tfine << " s\n";
  // Repeating the solve should reproduce the same grid.
  const Vector refinedGrid = dr.gridpoints;
  ASSERT_EQ(refined.computePathParameterization(), ReturnCode::OK);
  EXPECT_EQ(refined.parameterizationData().gridpoints, refinedGrid);
}

TEST(Robustness, RespectsLowVelocityLimitWithoutFallback) {
  // Velocity limits that the acceleration and jerk limits let the robot
  // reach within a small fraction of a gridpoint interval (slow, precise
  // motions): the output is the velocity-limited motion itself. The
  // bounds on the path velocity are enforced over each interval, where
  // sampling them let the velocity bulge between the samples, by factors
  // that only the uniform slow-down fallback could remove.
  struct Case {
    const char* name;
    GeometricPathPtr path;
    int dof;
  };
  Vectors reversal;
  for (double q : {0.0, 0.5, -0.3, 0.4, 0.0}) reversal.push_back(Vector::Constant(1, q));
  const std::vector<Case> cases{
      {"3 joints", splinePath(portableWaypoints(3, 6, 5)), 3},
      {"7 joints", splinePath(portableWaypoints(7, 10, 7)), 7},
      // The bound on the path velocity is infinite where the joint reverses.
      {"one joint going back and forth", splinePath(reversal), 1}};
  for (const Case& c : cases) {
    for (double vmax : {1e-2, 1e-3}) {
      const Vector v = Vector::Constant(c.dof, vmax), a = Vector::Constant(c.dof, 15.0),
                   j = Vector::Constant(c.dof, 300.0);
      // Duration of the motion that follows the velocity limits exactly.
      const int m = 20001;
      const Vectors dq = c.path->eval(Vector::LinSpaced(m, 0, 1), 1);
      double lower = 0;
      for (int i = 0; i < m; ++i)
        lower += dq[i].cwiseQuotient(v).cwiseAbs().maxCoeff() * (i == 0 || i == m - 1 ? 0.5 : 1.0) /
                 (m - 1);
      for (int N : {100, 400}) {
        algorithm::TOPPRA3 algo(c.path, limits(v, a, j), withIntervals(N));
        EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
        const ParameterizationData& d = algo.parameterizationData();
        EXPECT_TRUE(d.limits_satisfied);
        EXPECT_EQ(d.time_scaling, 1);
        const ParameterizerPtr traj = algo.makeParameterizer();
        EXPECT_LE(worstRatio(*traj, v, a, j), 1 + 2e-3);
        // The path is never followed backward.
        Vector s, sd, sdd, sddd;
        traj->evalPathPosition(Vector::LinSpaced(20001, 0, traj->duration()), s, sd, sdd, sddd);
        EXPECT_GE(sd.minCoeff(), -1e-9 * sd.maxCoeff());
        // The bounds between gridpoints are conservative, by an amount that
        // vanishes with the square of the interval length.
        EXPECT_GE(traj->duration(), lower * (1 - 1e-3));
        EXPECT_LE(traj->duration(), (N == 100 ? 1.04 : 1.01) * lower);
        std::cout << "    " << c.name << ", limit " << vmax << ", " << N
                  << " intervals: " << traj->duration() / lower
                  << " of the velocity-limited time\n";
      }
    }
  }
}

TEST(Robustness, LimitEnforcementChecksSelectedOutputByDefault) {
  EXPECT_GT(LimitEnforcementOptions().max_iterations, 1);
  // 11 spline segments on 100 intervals: the breakpoints of the path, where
  // its second derivative has a kink, fall inside gridpoint intervals.
  const int dof = 6;
  const GeometricPathPtr path = splinePath(portableWaypoints(dof, 12, 3));
  const Vector v = Vector::Constant(dof, 1.0), a = Vector::Constant(dof, 5.0);
  for (OutputType type : {OutputType::Default, OutputType::ConstAccel, OutputType::QuinticSpline}) {
    // The solution of the discretized problem alone exceeds the limits
    // between the gridpoints.
    LimitEnforcementOptions off;
    off.max_iterations = 0;
    PlanOptions rawOptions;
    rawOptions.intervals = 100;
    rawOptions.output = type;
    rawOptions.enforcement = off;
    algorithm::TOPPRA raw(path, limits(v, a), rawOptions);
    EXPECT_EQ(raw.computePathParameterization(), ReturnCode::OK);
    EXPECT_FALSE(raw.parameterizationData().limits_satisfied);
    const double before = worstRatio(*raw.makeParameterizer(), v, a, Vector());
    EXPECT_GT(before, 1.02);

    PlanOptions algoOptions;
    algoOptions.intervals = 100;
    algoOptions.output = type;
    algorithm::TOPPRA algo(path, limits(v, a), algoOptions);
    EXPECT_GT(algo.options().enforcement.max_iterations, 1);
    EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
    EXPECT_TRUE(algo.parameterizationData().limits_satisfied);
    const ParameterizerPtr traj = algo.makeParameterizer();
    const double after = worstRatio(*traj, v, a, Vector());
    EXPECT_LE(after, 1 + 2e-3);
    EXPECT_GE(traj->duration(), raw.makeParameterizer()->duration());
    EXPECT_LE(traj->duration(), 1.25 * raw.makeParameterizer()->duration());
    std::cout << "    output type " << static_cast<int>(type) << ": limit ratio " << before
              << " unchecked, " << after << " enforced, duration "
              << raw.makeParameterizer()->duration() << " -> " << traj->duration() << " s\n";
  }
  // The same with the jerk-limited algorithm and its default output.
  const Vector j = Vector::Constant(dof, 50.0);
  algorithm::TOPPRA3 algo(path, limits(v, a, j), withIntervals(100));
  EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
  EXPECT_TRUE(algo.parameterizationData().limits_satisfied);
  EXPECT_LE(worstRatio(*algo.makeParameterizer(), v, a, j), 1 + 2e-3);
}

TEST(Robustness, Toppra3ProposesGridpointsFromPathSegments) {
  using TOPPRA3 = algorithm::Toppra3Core;  // its default gridpoints
  auto intervals = [](const Vector& g) { return g.size() - 1; };
  auto isUniform = [](const Vector& g) {
    const Vector d = g.tail(g.size() - 1) - g.head(g.size() - 1);
    return d.maxCoeff() - d.minCoeff() < 1e-12 * (g[g.size() - 1] - g[0]);
  };
  // Up to intervalsPerSegment intervals per segment, scaled by intrinsic
  // turning (independent of path parameter units).
  for (double length : {1.0, 2000.0}) {
    const GeometricPathPtr path = splinePath(portableWaypoints(6, 9, 3), length);
    const Vector g = TOPPRA3::proposeGridpoints(*path);
    EXPECT_GE(intervals(g), 8 * 14);
    EXPECT_LE(intervals(g), 8 * 15);
    EXPECT_TRUE(g[0] == 0 && g[g.size() - 1] == length);
    const Eigen::Index g7 = intervals(TOPPRA3::proposeGridpoints(*path, 7));
    EXPECT_GE(g7, 8 * 6);
    EXPECT_LE(g7, 8 * 7);
    if (length == 1.0) {
      const GeometricPathPtr scaled = splinePath(portableWaypoints(6, 9, 3), 2000.0);
      const Vector gs = TOPPRA3::proposeGridpoints(*scaled);
      EXPECT_EQ(gs.size(), g.size());
      EXPECT_LT((gs / 2000.0 - g).cwiseAbs().maxCoeff(), 1e-12);
    }
  }
  // A path of one or two segments gets the minimum.
  EXPECT_EQ(intervals(TOPPRA3::proposeGridpoints(*splinePath(portableWaypoints(6, 2, 3)))), 40);
  EXPECT_EQ(intervals(TOPPRA3::proposeGridpoints(*splinePath(portableWaypoints(6, 3, 3)))), 40);
  EXPECT_EQ(intervals(TOPPRA3::proposeGridpoints(*splinePath(portableWaypoints(6, 3, 3)), 15, 64)),
            64);
  // A multi-segment straight line stays at minIntervals instead of inflating
  // to a fixed per-segment density floor.
  {
    Vectors line(41);
    for (int i = 0; i < 41; ++i) line[i] = Vector::Constant(6, i / 40.0);
    const GeometricPathPtr straight = PiecewisePolyPath::cubicSpline(
        line, Vector::LinSpaced(41, 0, 1), {BoundaryCond::Natural, BoundaryCond::Natural});
    EXPECT_EQ(intervals(TOPPRA3::proposeGridpoints(*straight)), 40);
  }
  // Every segment that turns the path gets its intervals, up to
  // maxIntervals in total: beyond, the segments share them.
  {
    const GeometricPathPtr path = splinePath(portableWaypoints(6, 80, 3));
    const Eigen::Index all = intervals(TOPPRA3::proposeGridpoints(*path));
    EXPECT_GT(all, 79 * 12);
    EXPECT_LE(all, 79 * 15);
    const Eigen::Index shared = intervals(TOPPRA3::proposeGridpoints(*path, 15, 40, 400));
    EXPECT_GT(shared, 360);
    EXPECT_LE(shared, 400);
    const GeometricPathPtr longPath = splinePath(portableWaypoints(6, 200, 3));
    EXPECT_GT(intervals(TOPPRA3::proposeGridpoints(*longPath)), 2000);
    EXPECT_LE(intervals(TOPPRA3::proposeGridpoints(*longPath, 15, 40, 400)), 400);
  }
  // Breakpoints at irregular positions, some of them much closer than the
  // spacing: redundant smooth knots stay compact instead of blowing up to
  // 400 intervals, while preserving duration relative to the sparse curve.
  {
    std::minstd_rand generator(11);
    std::vector<value_type> breaks{0};
    for (int i = 0; i < 300; ++i)
      breaks.push_back((generator() - generator.min()) /
                       static_cast<double>(generator.max() - generator.min()));
    breaks.push_back(1);
    std::sort(breaks.begin(), breaks.end());
    breaks.erase(std::unique(breaks.begin(), breaks.end()), breaks.end());
    const GeometricPathPtr smooth = splinePath(portableWaypoints(3, 6, 5));
    const Vector S = Eigen::Map<const Vector>(breaks.data(), breaks.size());
    const GeometricPathPtr dense = PiecewisePolyPath::cubicSpline(
        smooth->eval(S), S, {BoundaryCond::Clamped, BoundaryCond::Clamped});
    const Vector g = TOPPRA3::proposeGridpoints(*dense);
    EXPECT_TRUE(g[0] == 0 && g[g.size() - 1] == 1);
    const Vector d = g.tail(g.size() - 1) - g.head(g.size() - 1);
    EXPECT_GT(d.minCoeff(), 0);
    EXPECT_LE(intervals(g), 120);
    EXPECT_GE(intervals(g), 40);
    // The trajectory on these gridpoints is as fast as on the sparse
    // description of the same curve.
    const Vector v = Vector::Constant(3, 1.0), a = Vector::Constant(3, 5.0),
                 j = Vector::Constant(3, 100.0);
    algorithm::TOPPRA3 onDense(dense, limits(v, a, j)), onSmooth(smooth, limits(v, a, j));
    EXPECT_EQ(onDense.computePathParameterization(), ReturnCode::OK);
    EXPECT_EQ(onSmooth.computePathParameterization(), ReturnCode::OK);
    EXPECT_TRUE(onDense.parameterizationData().limits_satisfied);
    EXPECT_LE(onDense.parameterizationData().gridpoints.size() - 1, 140);
    const double Tdense = onDense.makeParameterizer()->duration(),
                 Tsmooth = onSmooth.makeParameterizer()->duration();
    EXPECT_LT(std::abs(Tdense / Tsmooth - 1), 0.01);
    std::cout << "    " << breaks.size() << " irregular breakpoints: " << intervals(g)
              << " proposed intervals, " << onDense.parameterizationData().gridpoints.size() - 1
              << " used, duration " << Tdense << " s (" << Tsmooth << " s with 5 segments)\n";
  }
  // A smooth 41-knot path (UR5e-like transfer) proposes a compact grid instead
  // of a fixed 400-interval density floor, satisfies limits, and preserves
  // duration within 1%.
  {
    auto ramp = [](double s, double center) {
      const double t = std::clamp((s - center + 0.05) / 0.1, 0.0, 1.0);
      return 0.1 * (t * t * t - 0.5 * t * t * t * t) + std::max(s - center - 0.05, 0.0);
    };
    const int K = 41;
    const Vector S = Vector::LinSpaced(K, 0, 1);
    Vectors w(K);
    for (int i = 0; i < K; ++i) {
      const double s = S[i];
      const double f = ramp(s, 0.25), l = ramp(s, 0.75);
      const double x = 2.0 * (f - l);
      const double z = 0.15 * (1.0 - 4.0 * (s - f)) + 0.15 * 4.0 * l;
      w[i] = (Vector(3) << x, z, 0.5 * x + 0.2 * z).finished();
    }
    const GeometricPathPtr smooth41 =
        PiecewisePolyPath::cubicSpline(w, S, {BoundaryCond::Natural, BoundaryCond::Natural});
    const Vector g = TOPPRA3::proposeGridpoints(*smooth41);
    EXPECT_LT(intervals(g), 100);
    const Vector v = Vector::Constant(3, 3.0), a = Vector::Constant(3, 15.0),
                 j = Vector::Constant(3, 150.0);
    algorithm::TOPPRA3 compact(smooth41, limits(v, a, j));
    algorithm::TOPPRA3 dense(smooth41, limits(v, a, j), withIntervals(400));
    EXPECT_EQ(compact.computePathParameterization(), ReturnCode::OK);
    EXPECT_EQ(dense.computePathParameterization(), ReturnCode::OK);
    EXPECT_TRUE(compact.parameterizationData().limits_satisfied);
    EXPECT_LT(compact.parameterizationData().gridpoints.size() - 1, 100);
    EXPECT_LE(worstRatio(*compact.makeParameterizer(), v, a, j), 1.001);
    EXPECT_LT(compact.makeParameterizer()->duration() / dense.makeParameterizer()->duration() - 1.0,
              0.01);
  }
  // Random 6-DOF splines with close-waypoint pairs (1e-3 jitter, both
  // chord-length parameterized and irregular s-knots) avoid peak poisoning and
  // ungraded discontinuity jumps, matching a dense 400-interval solve closely
  // while remaining invariant under path-parameter scaling.
  {
    std::minstd_rand rng(2026);
    auto randUnit = [&]() {
      return (rng() - rng.min()) / static_cast<double>(rng.max() - rng.min());
    };
    auto randVec = [&](int dof, double scale) {
      Vector q(dof);
      for (int d = 0; d < dof; ++d) q[d] = scale * (2.0 * randUnit() - 1.0);
      return q;
    };
    auto buildSpline = [](const Vectors& w, const std::vector<value_type>& s) {
      const Vector S = Eigen::Map<const Vector>(s.data(), static_cast<Eigen::Index>(s.size()));
      return PiecewisePolyPath::cubicSpline(w, S, {BoundaryCond::Clamped, BoundaryCond::Clamped});
    };
    const Vector v = Vector::Constant(6, 2.0), a = Vector::Constant(6, 10.0),
                 j = Vector::Constant(6, 50.0);
    std::vector<double> overheads;
    overheads.reserve(20);
    GeometricPathPtr scaleUnit, scale2000;
    for (int caseIdx = 0; caseIdx < 20; ++caseIdx) {
      const bool irregularS = (caseIdx >= 10);
      Vectors w;
      std::vector<value_type> s;
      if (!irregularS) {
        for (int i = 0; i < 10; ++i) w.push_back(randVec(6, 1.5));
        for (int c = 0; c < 2; ++c) {
          const std::size_t idx = rng() % w.size();
          w.insert(w.begin() + static_cast<std::ptrdiff_t>(idx + 1), w[idx] + randVec(6, 1e-3));
        }
        s.resize(w.size(), 0.0);
        for (std::size_t i = 1; i < w.size(); ++i)
          s[i] = s[i - 1] + std::max(1e-12, (w[i] - w[i - 1]).norm());
        const double total = s.back();
        for (value_type& si : s) si /= total;
      } else {
        for (int i = 0; i < 10; ++i) s.push_back(i / 9.0);
        for (int c = 0; c < 2; ++c) {
          const std::size_t idx = 1 + (rng() % (s.size() - 2));
          s.insert(s.begin() + static_cast<std::ptrdiff_t>(idx + 1),
                   s[idx] + 1e-3 * (0.5 + randUnit()));
        }
        std::sort(s.begin(), s.end());
        for (std::size_t i = 0; i < s.size(); ++i) w.push_back(randVec(6, 1.5));
      }
      const GeometricPathPtr path = buildSpline(w, s);
      if (caseIdx == 0) {
        scaleUnit = path;
        std::vector<value_type> sScaled = s;
        for (value_type& si : sScaled) si *= 2000.0;
        scale2000 = buildSpline(w, sScaled);
      }
      algorithm::TOPPRA3 def(path, limits(v, a, j), strictPlanOptions());
      algorithm::TOPPRA3 dense(path, limits(v, a, j), strictPlanOptions().withIntervals(400));
      EXPECT_EQ(def.computePathParameterization(), ReturnCode::OK);
      EXPECT_EQ(dense.computePathParameterization(), ReturnCode::OK);
      EXPECT_TRUE(def.parameterizationData().limits_satisfied);
      EXPECT_LE(worstRatio(*def.makeParameterizer(), v, a, j), 1.001);
      overheads.push_back(
          def.makeParameterizer()->duration() / dense.makeParameterizer()->duration() - 1.0);
    }
    std::sort(overheads.begin(), overheads.end());
    const double med = overheads[overheads.size() / 2];
    const double maxOh = overheads.back();
    EXPECT_LT(med, 0.01);
    EXPECT_LT(maxOh, 0.05);
    const Vector g1 = TOPPRA3::proposeGridpoints(*scaleUnit);
    const Vector g2000 = TOPPRA3::proposeGridpoints(*scale2000);
    EXPECT_EQ(g2000.size(), g1.size());
    EXPECT_LT((g2000 / 2000.0 - g1).cwiseAbs().maxCoeff(), 1e-12);
    std::cout << "    close-waypoint 1e-3 jitter (20 paths): median " << 100.0 * med << "%, max "
              << 100.0 * maxOh << "% vs 400-interval dense\n";
  }
  // A path that is not piecewise polynomial: intervals per turn of the path.
  {
    struct Wave : GeometricPath {
      explicit Wave(double turns) : GeometricPath(2), w(turns * M_PI) {}
      Vector evalSingle(value_type s, int order = 0) const override {
        Vector q(2);
        if (order == 0)
          q << std::sin(w * s), s;
        else if (order == 1)
          q << w * std::cos(w * s), 1;
        else if (order == 2)
          q << -w * w * std::sin(w * s), 0;
        else
          q << -w * w * w * std::cos(w * s), 0;
        return q;
      }
      Bound pathInterval() const override { return Bound(0, 1); }
      double w;
    };
    // q' of the first joint goes from its peak to minus its peak once per
    // half period: two turns.
    EXPECT_EQ(intervals(TOPPRA3::proposeGridpoints(Wave(1e-9))), 40);
    EXPECT_LE(std::abs(intervals(TOPPRA3::proposeGridpoints(Wave(4))) - 15 * (1 + 8)), 1);
    EXPECT_GT(intervals(TOPPRA3::proposeGridpoints(Wave(200))), 2000);
    EXPECT_EQ(intervals(TOPPRA3::proposeGridpoints(Wave(200), 15, 40, 400)), 400);
    EXPECT_TRUE(isUniform(TOPPRA3::proposeGridpoints(Wave(4))));

    // Numerical derivative noise (1e-15) on a stationary joint of a custom
    // straight-line path must not blow up the grid to maxIntervals.
    struct NoisyLine : GeometricPath {
      NoisyLine() : GeometricPath(2) {}
      Vector evalSingle(value_type s, int order = 0) const override {
        if (order == 0) return (Vector(2) << s, 0.0).finished();
        if (order == 1) return (Vector(2) << 1.0, 1e-15 * std::sin(1000.0 * s)).finished();
        return Vector::Zero(2);
      }
      Bound pathInterval() const override { return Bound(0, 1); }
    };
    EXPECT_EQ(intervals(TOPPRA3::proposeGridpoints(NoisyLine())), 40);
  }
  const GeometricPathPtr path = splinePath(portableWaypoints(6, 9, 3));
  EXPECT_ANY_THROW(TOPPRA3::proposeGridpoints(*path, 0));
  EXPECT_ANY_THROW(TOPPRA3::proposeGridpoints(*path, 15, 0));
  EXPECT_ANY_THROW(TOPPRA3::proposeGridpoints(*path, 15, 40, -1));
  EXPECT_ANY_THROW(TOPPRA3::proposeGridpoints(*path, 15, 40, 39));

  // The proposal is the default of TOPPRA3 (with its refined end intervals);
  // TOPPRA starts the proposal of toppra from it and refines its end intervals too.
  const Vector v = Vector::Constant(6, 1.0), a = Vector::Constant(6, 5.0),
               j = Vector::Constant(6, 100.0);
  const Vector defaultProposal = TOPPRA3::proposeGridpoints(*path);
  algorithm::TOPPRA3 third(path, limits(v, a, j), strictPlanOptions());
  EXPECT_EQ(third.computePathParameterization(), ReturnCode::OK);
  EXPECT_EQ(third.parameterizationData().gridpoints.size() - 1,
            intervals(defaultProposal) + 2 * algorithm::Toppra3Core::kEndpointRefinement);
  algorithm::TOPPRA second(path, limits(v, a));
  EXPECT_EQ(second.computePathParameterization(), ReturnCode::OK);
  {
    const Vector& g = second.parameterizationData().gridpoints;
    const Vector proposed = detail::AlgorithmCore::proposeGridpoints(*path);
    constexpr int halvings = detail::AlgorithmCore::kGridHalvings;
    ASSERT_EQ(g.size(), proposed.size() + 2 * halvings);
    EXPECT_EQ(g.segment(halvings + 1, proposed.size() - 2),
              proposed.segment(1, proposed.size() - 2));
    EXPECT_NEAR(g[1] - g[0], std::ldexp(proposed[1] - proposed[0], -halvings), 1e-12);
    EXPECT_GE(g.size(), defaultProposal.size());
    // Without limit enforcement the grid is finer.
    PlanOptions unchecked;
    unchecked.enforcement.enabled = false;
    algorithm::TOPPRA open(path, limits(v, a), unchecked);
    EXPECT_EQ(open.computePathParameterization(), ReturnCode::OK);
    EXPECT_GT(open.parameterizationData().gridpoints.size(), g.size());
    // A limit step gets a gridpoint and finer intervals on both sides.
    const double mid = 0.5 * (proposed[0] + proposed[proposed.size() - 1]);
    const Vector at = Vector::Constant(2, mid), factors = (Vector(2) << 1.0, 0.5).finished();
    algorithm::TOPPRA stepped(
        path,
        {std::make_shared<constraint::JointVelocity>(constraint::Limits(v).scaled(at, factors)),
         std::make_shared<constraint::JointAcceleration>(a)});
    EXPECT_EQ(stepped.computePathParameterization(), ReturnCode::OK);
    EXPECT_GE(stepped.parameterizationData().gridpoints.size(), proposed.size() + 4 * halvings);
    // Gridpoints that the caller chose stay as they are.
    PlanOptions own;
    own.gridpoints = proposed;
    algorithm::TOPPRA chosen(path, limits(v, a), own);
    EXPECT_EQ(chosen.computePathParameterization(), ReturnCode::OK);
    EXPECT_EQ(chosen.parameterizationData().gridpoints, proposed);
    algorithm::TOPPRA secondUniform(path, limits(v, a), withIntervals(100));
    EXPECT_EQ(secondUniform.computePathParameterization(), ReturnCode::OK);
    EXPECT_EQ(secondUniform.parameterizationData().gridpoints.size(), 101);
  }
  // PlanOptions::intervals replaces it.
  algorithm::TOPPRA3 uniform(path, limits(v, a, j), withIntervals(50));
  EXPECT_EQ(uniform.computePathParameterization(), ReturnCode::OK);
  EXPECT_GT(uniform.parameterizationData().gridpoints.size() - 1,
            50 + 2 * algorithm::Toppra3Core::kEndpointRefinement);
  EXPECT_LE(uniform.parameterizationData().gridpoints.size() - 1,
            50 + 7 + 2 * algorithm::Toppra3Core::kEndpointRefinement);
}

TEST(Robustness, ToppraDefaultGridPreservesBlendedPathParity) {
  const auto path = PiecewisePolyPath::blendedWaypoints(portableWaypoints(6, 10, 42), 0.05);
  const Vector v = Vector::Constant(6, 2.0), a = Vector::Constant(6, 6.0),
               j = Vector::Constant(6, 40.0);
  PlanOptions opt2;
  opt2.algorithm = PlanOptions::Algorithm::TOPPRA;
  const PlanResult r2 = plan(path, limits(v, a), opt2);
  PlanOptions opt3;
  opt3.algorithm = PlanOptions::Algorithm::TOPPRA3;
  const PlanResult r3 = plan(path, limits(v, a, j), opt3);
  ASSERT_EQ(r2.data.status, ReturnCode::OK);
  ASSERT_EQ(r3.data.status, ReturnCode::OK);
  EXPECT_LE(r2.trajectory->duration(), r3.trajectory->duration() * 1.002);
}

TEST(Robustness, Toppra3ProposeGridpointsPreservesPolylineCorners) {
  const Vectors wps = portableWaypoints(6, 6, 7);
  std::vector<value_type> breaks{0.0};
  Matrices coeffs;
  for (std::size_t i = 0; i + 1 < wps.size(); ++i) {
    const value_type len = (wps[i + 1] - wps[i]).norm();
    Matrix c(2, wps[i].size());
    c.row(0) = ((wps[i + 1] - wps[i]) / len).transpose();
    c.row(1) = wps[i].transpose();
    coeffs.push_back(c);
    breaks.push_back(breaks.back() + len);
  }
  const auto polyline = std::make_shared<PiecewisePolyPath>(coeffs, breaks);
  const Vector grid = algorithm::Toppra3Core::proposeGridpoints(*polyline);
  for (std::size_t i = 1; i + 1 < breaks.size(); ++i) {
    EXPECT_LE((grid.array() - breaks[i]).abs().minCoeff(), 1e-12)
        << "missing interior corner breakpoint " << breaks[i];
  }
}

TEST(Robustness, DefaultGridPreservesDurationAndFinerGridsNeverLoseTime) {
  struct Case {
    const char* name;
    GeometricPathPtr path;
    Vector v, a, j;
    double tolerance;
  };
  auto uniformLimits = [](int dof, double v, double a, double j) {
    return std::array<Vector, 3>{Vector::Constant(dof, v), Vector::Constant(dof, a),
                                 Vector::Constant(dof, j)};
  };
  std::vector<Case> cases;
  {
    const auto l = uniformLimits(6, 2.0, 8.0, 200.0);
    cases.push_back(
        {"8 segments, fast", splinePath(portableWaypoints(6, 9, 3)), l[0], l[1], l[2], 0.006});
  }
  {
    const auto l = uniformLimits(6, 0.05, 1.0, 5.0);
    cases.push_back(
        {"8 segments, slow", splinePath(portableWaypoints(6, 9, 3)), l[0], l[1], l[2], 0.006});
  }
  {
    // A straight move so short that it is jerk-limited throughout.
    Vectors w{Vector::Zero(2), Vector::Constant(2, 0.02)};
    const auto l = uniformLimits(2, 1.0, 5.0, 50.0);
    cases.push_back({"short straight move", polyline(w), l[0], l[1], l[2], 0.003});
  }
  {
    Vectors w{Vector::Zero(2), Vector::Constant(2, 3.0)};
    const auto l = uniformLimits(2, 1.0, 5.0, 50.0);
    cases.push_back({"long straight move", polyline(w), l[0], l[1], l[2], 0.006});
  }
  for (const Case& c : cases) {
    std::vector<double> durations;
    // The default, and uniform grids up to 1600 intervals: grids of 800
    // intervals and more once gave trajectories up to 9% longer on short
    // moves, because the model was linearized at a floor of the path
    // velocity instead of the velocities of the refined end intervals.
    for (int N : {0, 200, 400, 800, 1600}) {
      algorithm::TOPPRA3 algo(c.path, limits(c.v, c.a, c.j), strictPlanOptions().withIntervals(N));
      EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
      EXPECT_TRUE(algo.parameterizationData().limits_satisfied);
      durations.push_back(algo.makeParameterizer()->duration());
    }
    const double best = *std::min_element(durations.begin(), durations.end());
    std::cout << "    " << c.name << ": default " << durations[0] / best;
    for (std::size_t i = 1; i < durations.size(); ++i) std::cout << ", " << durations[i] / best;
    std::cout << " of the best (default, then 200 to 1600 intervals)\n";
    EXPECT_LE(durations[0], (1 + c.tolerance) * best);
    for (std::size_t i = 2; i < durations.size(); ++i) EXPECT_LE(durations[i], 1.002 * best);
  }
}

TEST(Robustness, RetriesFailedJerkRefinementOnFinerGrid) {
  // A refinement that finds no profile on fewer than 100 intervals.
  struct NeedsFineGrid : algorithm::Toppra3Core {
    using Toppra3Core::Toppra3Core;
    ReturnCode refine() override {
      ++attempts;
      if (m_N < 100) {
        m_messages << "TOPPRA3: could not find a jerk-feasible profile (test).\n";
        return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
      }
      return Toppra3Core::refine();
    }
    int attempts = 0;
  };
  const GeometricPathPtr path = splinePath(portableWaypoints(3, 4, 7));
  const Vector v = Vector::Constant(3, 1.0), a = Vector::Constant(3, 5.0),
               j = Vector::Constant(3, 100.0);
  NeedsFineGrid algo(path, limits(v, a, j));
  algo.setIntervals(30);
  EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
  const ParameterizationData& data = algo.parameterizationData();
  EXPECT_TRUE(data.limits_satisfied);
  // 30 intervals (46 with the refined ends), then 60 and 120.
  EXPECT_GE(data.gridpoints.size() - 1, 120);
  EXPECT_NE(algo.parameterizationData().message.find("bisected"), std::string::npos);
  EXPECT_LE(worstRatio(*algo.makeParameterizer(), v, a, j), 1 + 2e-3);

  NeedsFineGrid strict(path, limits(v, a, j));
  strict.setIntervals(30);
  LimitEnforcementOptions e;
  e.grid_refinements = 0;
  strict.setLimitEnforcement(e);
  EXPECT_EQ(strict.computePathParameterization(), ReturnCode::ERR_FAIL_JERK_REFINEMENT);
  // Not enough refinements to reach 100 intervals: the failure is reported.
  NeedsFineGrid once(path, limits(v, a, j));
  once.setIntervals(10);
  e.grid_refinements = 1;
  once.setLimitEnforcement(e);
  EXPECT_EQ(once.computePathParameterization(), ReturnCode::ERR_FAIL_JERK_REFINEMENT);
}

TEST(Robustness, RespectsLimitsBetweenEnforcementSamples) {
  // One joint going back and forth through 40 waypoints on 3 gridpoint
  // intervals per segment: its acceleration swings over its whole range
  // within an interval, and peaks between the regular samples of the
  // output (16 per interval) by more than ten times the tolerance. The
  // output is also sampled at those peaks.
  for (unsigned seed : {1u, 2u, 3u, 4u}) {
    const GeometricPathPtr path = splinePath(portableWaypoints(1, 40, seed));
    const Vector v = Vector::Constant(1, 0.8), a = Vector::Constant(1, 4.0),
                 j = Vector::Constant(1, 150.0);
    algorithm::TOPPRA3 algo(path, limits(v, a, j), strictPlanOptions().withIntervals(117));
    EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
    EXPECT_TRUE(algo.parameterizationData().limits_satisfied);
    const double ratio = worstRatio(*algo.makeParameterizer(), v, a, j, 200001);
    EXPECT_LE(ratio, 1 + 3e-4);
    std::cout << "    seed " << seed << ": limit ratio " << ratio << " on "
              << algo.parameterizationData().gridpoints.size() - 1 << " intervals\n";
  }
}

TEST(Robustness, TightensTorqueInRemainingGravityHeadroom) {
  // Three joints holding a load: gravity alone takes most of each torque
  // limit somewhere on the path. The limit
  // enforcement scales the headroom that the static torque leaves, not the
  // limit: scaling the limit by the 0.3% of its margin leaves less than
  // nothing of a headroom of 0.1%, and the trajectory used to be found on
  // finer grids or by slowing it down uniformly, up to 6 times. A headroom
  // that has to be more than halved is the sign of gridpoints too coarse
  // for the static load: they are bisected.
  const int dof = 3;
  const Vector inertia = (Vector(3) << 2.0, 1.0, 0.5).finished();
  const Vector gravity = (Vector(3) << 40.0, 15.0, 4.0).finished();
  auto invdyn = [&](const Vector& q, const Vector& qd, const Vector& qdd) {
    Vector tau(3);
    for (int j = 0; j < 3; ++j)
      tau[j] = inertia[j] * qdd[j] + gravity[j] * std::cos(q[j]) +
               0.3 * inertia[j] * qd[j] * qd[(j + 2) % 3];
    return tau;
  };
  const Vector v = Vector::Constant(dof, 3.0), jerk = Vector::Constant(dof, 400.0);
  for (double load : {0.9, 0.999}) {
    int slowed = 0, refined = 0;
    double worst = 0, excess = 0;
    for (unsigned seed : {1u, 2u, 3u, 4u, 5u, 6u}) {
      Vectors w = portableWaypoints(dof, 6, seed);
      for (Vector& q : w) q *= 1.2;
      const GeometricPathPtr path = splinePath(w);
      // Limits that the static torque (gravity) reaches to the given fraction.
      Vector limit = Vector::Zero(dof);
      const Vectors qs = path->eval(Vector::LinSpaced(2001, 0, 1));
      for (const Vector& q : qs)
        limit = limit.cwiseMax((gravity.array() * q.array().cos()).abs().matrix());
      limit /= load;
      for (bool third : {false, true}) {
        double duration[2];
        for (int fine = 0; fine < 2; ++fine) {
          LinearConstraintPtrs constraints{
              std::make_shared<constraint::JointVelocity>(v),
              std::make_shared<constraint::JointTorque>(invdyn, limit)};
          if (third) constraints.push_back(std::make_shared<constraint::JointJerk>(jerk));
          const int N = fine ? 400 : 50;
          std::unique_ptr<PathParameterizationAlgorithm> algo;
          if (third)
            algo = std::make_unique<algorithm::TOPPRA3>(path, constraints,
                                                        strictPlanOptions().withIntervals(N));
          else
            algo = std::make_unique<algorithm::TOPPRA>(path, constraints,
                                                       strictPlanOptions().withIntervals(N));
          EXPECT_EQ(algo->computePathParameterization(), ReturnCode::OK);
          const ParameterizationData& d = algo->parameterizationData();
          EXPECT_TRUE(d.limits_satisfied);
          const ParameterizerPtr traj = algo->makeParameterizer();
          duration[fine] = traj->duration();
          if (fine) continue;
          if (d.time_scaling != 1) ++slowed;
          if (d.gridpoints.size() > N + 1 + 16) ++refined;
          // Torques of the output, sampled densely in time.
          const Vector ts = Vector::LinSpaced(20001, 0, traj->duration());
          Vectors q, qd, qdd, qddd;
          traj->evalDerivatives(ts, q, qd, qdd, qddd);
          for (std::size_t i = 0; i < q.size(); ++i) {
            const Vector tau = invdyn(q[i], qd[i], qdd[i]);
            worst = std::max(worst, tau.cwiseQuotient(limit).cwiseAbs().maxCoeff());
          }
        }
        // (The second-order algorithm loses 10% on 50 intervals whatever
        // the load: it bounds the output between gridpoints conservatively.)
        if (third) excess = std::max(excess, duration[0] / duration[1] - 1);
      }
    }
    EXPECT_EQ(slowed, 0);
    EXPECT_LE(worst, 1 + 2e-4);
    // An ordinary load needs no finer gridpoints; an extreme one stays within
    // the limits and close to the 400-interval duration.
    if (load < 0.95) EXPECT_EQ(refined, 0);
    EXPECT_LT(excess, (load < 0.95 ? 0.03 : 0.25));
    std::cout << "    gravity at " << 100 * load << "% of the limits, 12 trajectories on 50 "
              << "intervals: " << slowed << " slowed down uniformly, " << refined
              << " on finer gridpoints, largest torque ratio " << worst
              << ", jerk-limited ones up to " << 100 * excess << "% longer than on 400 intervals\n";
  }
}

namespace {

PiecewisePolyPathPtr blended(const Vectors& w, double tolerance) {
  return PiecewisePolyPath::blendedWaypoints(w, tolerance);
}

}  // namespace

TEST(Robustness, BlendedWaypointsRespectLimitsAtEveryTolerance) {
  // From a tolerance that makes the robot nearly stop at each waypoint to
  // one that lets it cut the corners: the blends differ in length by a
  // factor 2000, and at the tight end they are far shorter than a gridpoint
  // interval of a uniform grid.
  const Vector v = Vector::Constant(6, 2.0), a = Vector::Constant(6, 8.0),
               j = Vector::Constant(6, 80.0);
  for (unsigned seed : {1u, 2u}) {
    const Vectors w = portableWaypoints(6, 6, seed);
    // Stopping at each waypoint.
    double stopping = 0;
    for (std::size_t i = 0; i + 1 < w.size(); ++i) {
      algorithm::TOPPRA3 line(blended({w[i], w[i + 1]}, 1), limits(v, a, j));
      EXPECT_EQ(line.computePathParameterization(), ReturnCode::OK);
      stopping += line.makeParameterizer()->duration();
    }
    double previous3 = stopping * (1 + 1e-3), previous2 = infty;
    std::cout << "    seed " << seed << ": stopping at the waypoints " << stopping << " s;";
    for (double tolerance : {1e-4, 1e-3, 1e-2, 0.05, 0.2}) {
      const auto path = blended(w, tolerance);
      algorithm::TOPPRA3 third(path, limits(v, a, j));
      EXPECT_EQ(third.computePathParameterization(), ReturnCode::OK);
      const auto& data = third.parameterizationData();
      EXPECT_TRUE(data.limits_satisfied);
      EXPECT_LE(data.time_scaling, 1 + 1e-3);
      const auto traj3 = third.makeParameterizer();
      EXPECT_LE(worstRatio(*traj3, v, a, j, 200001), 1 + 1e-3);
      // A larger tolerance never costs time (beyond what the grid loses).
      EXPECT_LE(traj3->duration(), previous3 * (1 + 2e-3));
      previous3 = traj3->duration();

      algorithm::TOPPRA second(path, limits(v, a));
      EXPECT_EQ(second.computePathParameterization(), ReturnCode::OK);
      EXPECT_TRUE(second.parameterizationData().limits_satisfied);
      EXPECT_LE(second.parameterizationData().time_scaling, 1 + 1e-3);
      const auto traj2 = second.makeParameterizer();
      EXPECT_LE(worstRatio(*traj2, v, a, Vector(), 200001), 1 + 1e-3);
      EXPECT_LE(traj2->duration(), previous2 * (1 + 2e-3));
      EXPECT_LE(traj2->duration(), traj3->duration() * (1 + 1e-3));
      previous2 = traj2->duration();
      std::cout << " " << tolerance << ": " << traj3->duration() << " ("
                << data.gridpoints.size() - 1 << " intervals), second order " << traj2->duration()
                << ";";
    }
    std::cout << "\n";
    // Cutting the corners by 0.2 rad saves a good part of the time.
    EXPECT_LT(previous3, 0.9 * stopping);
  }
}

TEST(Robustness, DefaultGridResolvesShortBlends) {
  const Vectors w = portableWaypoints(6, 8, 4);
  for (double tolerance : {1e-5, 1e-3, 0.1}) {
    const auto path = blended(w, tolerance);
    const auto& breaks = path->breakpoints();
    const double length = breaks.back();
    for (int which = 0; which < 2; ++which) {
      const Vector g = which == 0 ? algorithm::Toppra3Core::proposeGridpoints(*path)
                                  : detail::AlgorithmCore::proposeGridpoints(*path);
      EXPECT_TRUE(g[0] == 0 && g[g.size() - 1] == length);
      // Every breakpoint is a gridpoint, with gridpoints inside each blend
      // (the segments that are not lines).
      Eigen::Index k = 0;
      Eigen::Index fewest = g.size();
      for (std::size_t i = 0; i + 1 < breaks.size(); ++i) {
        while (k < g.size() && g[k] < breaks[i] - 1e-12 * length) ++k;
        EXPECT_TRUE(k < g.size() && std::abs(g[k] - breaks[i]) <= 1e-12 * length);
        Eigen::Index inside = 0;
        for (Eigen::Index m = k + 1; m < g.size() && g[m] < breaks[i + 1] - 1e-12 * length; ++m)
          ++inside;
        if (!path->segmentCoefficients(i).topRows(5).isZero(0)) fewest = std::min(fewest, inside);
      }
      EXPECT_GE(fewest, 7);
      const Vector d = g.tail(g.size() - 1) - g.head(g.size() - 1);
      EXPECT_GT(d.minCoeff(), 0);
      if (which == 0) {
        // Neighboring intervals differ by a factor 2 at most, so that the
        // short intervals of a blend grow into the long ones of a line.
        double jump = 1;
        for (Eigen::Index i = 0; i + 1 < d.size(); ++i)
          jump = std::max(jump, std::max(d[i] / d[i + 1], d[i + 1] / d[i]));
        EXPECT_LE(jump, 2.1);
        std::cout << "    tolerance " << tolerance << ": " << d.size() << " intervals, at least "
                  << fewest << " gridpoints inside a segment, neighbors within a factor " << jump
                  << "\n";
      }
    }
  }
}

TEST(Robustness, LimitCheckDetectsSubsampleBlends) {
  // 50 uniform intervals on a path whose blends are 1e-4 of an interval
  // long: neither a gridpoint nor one of the 16 samples of an interval
  // falls into most of them, and the robot would cross them at full speed,
  // with an acceleration thousands of times the limit. The output is
  // sampled inside every piece that the breakpoints cut out of an interval.
  const Vector v = Vector::Constant(6, 2.0), a = Vector::Constant(6, 8.0),
               j = Vector::Constant(6, 80.0);
  const Vectors w = portableWaypoints(6, 5, 2);
  const auto path = blended(w, 1e-6);
  for (int order : {2, 3}) {
    std::unique_ptr<PathParameterizationAlgorithm> algo;
    if (order == 2)
      algo = std::make_unique<algorithm::TOPPRA>(path, limits(v, a), withIntervals(50));
    else
      algo = std::make_unique<algorithm::TOPPRA3>(path, limits(v, a, j), withIntervals(50));
    const ReturnCode code = algo->computePathParameterization();
    const auto& data = algo->parameterizationData();
    std::cout << "    order " << order << ": code " << static_cast<int>(code)
              << ", limits satisfied " << data.limits_satisfied << ", limit ratio "
              << data.max_limit_ratio.value_or(-1) << ", slowed down by " << data.time_scaling
              << ", " << data.gridpoints.size() - 1 << " intervals\n";
    // Gridpoints this coarse cannot cross the blends at full speed: either the
    // trajectory is slowed down uniformly (order 2) or slowed locally at the
    // detected blend corners (order 3), staying within the limits everywhere.
    EXPECT_EQ(code, ReturnCode::OK);
    EXPECT_TRUE(data.limits_satisfied);
    const ParameterizerPtr traj = algo->makeParameterizer();
    if (order == 2)
      EXPECT_GT(data.time_scaling, 2);
    else
      EXPECT_TRUE(data.time_scaling > 2 || traj->duration() > 5.0);
    const double ratio = worstRatio(*traj, v, a, order == 3 ? j : Vector(), 2000001);
    std::cout << "      sampled limit ratio " << ratio << "\n";
    EXPECT_LE(ratio, 1 + 1e-3);
  }
}

TEST(Robustness, RejectsUnboundedMotion) {
  // Without a limit that bounds the path velocity somewhere, the fastest
  // motion is infinitely fast there: this used to return a trajectory of a
  // few microseconds, cut off at an internal cap.
  const double inf = std::numeric_limits<double>::infinity();
  const Vectors w = portableWaypoints(3, 6, 3);
  const auto path = splinePath(w);
  const Vector v = Vector::Constant(3, 2.0), a = Vector::Constant(3, 8.0),
               j = Vector::Constant(3, 80.0), unlimited = Vector::Constant(3, inf);
  auto velocity = [](const Vector& limit) {
    return std::make_shared<constraint::JointVelocity>(limit);
  };
  auto acceleration = [](const Vector& limit) {
    return std::make_shared<constraint::JointAcceleration>(limit);
  };
  auto jerk = [](const Vector& limit) { return std::make_shared<constraint::JointJerk>(limit); };
  auto unbounded = [&](PathParameterizationAlgorithm&& algo) {
    const std::string message = invalidInputMessage(algo);
    if (message.find("No constraint bounds the path velocity") == std::string::npos)
      std::cout << "    message: '" << message << "'\n";
    return message.find("No constraint bounds the path velocity") != std::string::npos;
  };
  EXPECT_TRUE(unbounded(algorithm::TOPPRA(path, {})));
  EXPECT_TRUE(unbounded(algorithm::TOPPRA3(path, {})));
  EXPECT_TRUE(unbounded(algorithm::TOPPRA(path, {velocity(unlimited)})));
  EXPECT_TRUE(unbounded(algorithm::TOPPRA(path, {velocity(unlimited), acceleration(unlimited)})));
  // Jerk limits alone leave the path velocity unbounded when end accelerations are free
  // (including clamped splines, whose zero end derivatives free both end accelerations).
  {
    PlanOptions freeEndOpts;
    freeEndOpts.toppra3.zero_end_acceleration = false;
    EXPECT_TRUE(unbounded(algorithm::TOPPRA3(path, {jerk(j)}, freeEndOpts)));
    const auto freePath = PiecewisePolyPath::cubicSpline(
        w, Vector::LinSpaced(static_cast<Eigen::Index>(w.size()), 0, 1));
    EXPECT_TRUE(unbounded(algorithm::TOPPRA3(freePath, {jerk(j)}, freeEndOpts)));
    // With fixed zero end accelerations on a non-clamped path, jerk limits alone bound rest-to-rest
    // motion.
    const auto jerkOnly = jerk(j);
    algorithm::TOPPRA3 bounded(freePath, {jerkOnly});
    ASSERT_EQ(bounded.computePathParameterization(), ReturnCode::OK)
        << bounded.parameterizationData().message;
    EXPECT_TRUE(bounded.parameterizationData().limits_satisfied);
    const auto traj = bounded.makeParameterizer();
    ASSERT_TRUE(traj);
    EXPECT_LE(jerkOnly->maxLimitRatio(*traj, 64), 1.0 + 1e-3);
  }
  // A limit on a joint that does not move bounds nothing.
  {
    Vectors still = w;
    for (Vector& q : still) q[1] = 0.25;
    Vector one = unlimited;
    one[1] = 2.0;
    EXPECT_TRUE(unbounded(algorithm::TOPPRA(splinePath(still), {velocity(one)})));
    // On the path where that joint moves, it bounds the whole motion (a
    // spline through distinct waypoints has no stretch where it rests).
    algorithm::TOPPRA moving(path, {velocity(one), acceleration(one * 4)});
    EXPECT_EQ(moving.computePathParameterization(), ReturnCode::OK);
    EXPECT_TRUE(moving.parameterizationData().limits_satisfied);
  }
  // One kind of limit is enough.
  for (int which = 0; which < 4; ++which) {
    LinearConstraintPtrs c;
    if (which == 0) c = {velocity(v)};
    if (which == 1) c = {acceleration(a)};
    if (which == 2) c = {acceleration(a), jerk(j)};
    if (which == 3) c = {velocity(v), jerk(j)};
    std::unique_ptr<PathParameterizationAlgorithm> algo;
    if (which < 2)
      algo = std::make_unique<algorithm::TOPPRA>(path, c);
    else
      algo = std::make_unique<algorithm::TOPPRA3>(path, c);
    const ReturnCode code = algo->computePathParameterization();
    const auto& data = algo->parameterizationData();
    std::cout << "    limits " << which << ": code " << static_cast<int>(code) << ", duration "
              << algo->makeParameterizer()->duration() << " s\n";
    EXPECT_EQ(code, ReturnCode::OK);
    EXPECT_TRUE(data.limits_satisfied);
    EXPECT_GT(algo->makeParameterizer()->duration(), 0.1);
  }

  // An acceleration-only tight-blend BlendedPath (L = 20, tol = 1e-6) is
  // bounded by the acceleration limits: the tiny blend curvature must not
  // collapse m_xScale and trigger a false-positive unbounded-motion error.
  {
    const Vectors corner{(Vector(2) << 0.0, 0.0).finished(), (Vector(2) << 10.0, 0.0).finished(),
                         (Vector(2) << 10.0, 10.0).finished()};
    const auto tightBlend = blended(corner, 1e-6);
    const Vector alim = Vector::Constant(2, 5.0), jlim = Vector::Constant(2, 50.0);
    {
      algorithm::TOPPRA second(tightBlend, {acceleration(alim)});
      EXPECT_EQ(second.computePathParameterization(), ReturnCode::OK);
      EXPECT_TRUE(second.parameterizationData().limits_satisfied);
      const ParameterizerPtr traj = second.makeParameterizer();
      // Two 10-unit straight legs at a = 5 with a tight corner: ~2 * 2*sqrt(10/5) = 5.657 s.
      EXPECT_TRUE(traj->duration() > 5.5 && traj->duration() < 6.0);
      const Vector ts = Vector::LinSpaced(50001, 0, traj->duration());
      Vectors q, qd, qdd, qddd;
      traj->evalDerivatives(ts, q, qd, qdd, qddd);
      double worstA = 0;
      for (std::size_t i = 0; i < qdd.size(); ++i)
        worstA = std::max(worstA, qdd[i].cwiseQuotient(alim).cwiseAbs().maxCoeff());
      EXPECT_LE(worstA, 1 + 1e-3);
    }
    {
      algorithm::TOPPRA3 third(tightBlend, {acceleration(alim), jerk(jlim)});
      EXPECT_EQ(third.computePathParameterization(), ReturnCode::OK);
      EXPECT_TRUE(third.parameterizationData().limits_satisfied);
      const ParameterizerPtr traj = third.makeParameterizer();
      EXPECT_TRUE(traj->duration() > 5.5 && traj->duration() < 6.5);
    }
    // A path where one leg moves ONLY along an unconstrained joint is genuinely
    // unbounded and must still be rejected as invalid input.
    Vector partialA = Vector::Constant(2, inf);
    partialA[0] = 5.0;  // constrains leg 1 (x), leaves leg 2 (y) completely unbounded
    EXPECT_TRUE(unbounded(algorithm::TOPPRA(tightBlend, {acceleration(partialA)})));
  }
}

TEST(Robustness, BisectsCoarseGridVelocityStops) {
  // The forward pass takes the largest velocity at each gridpoint, which is
  // the fastest motion only where a larger velocity now never forces a
  // smaller one at the next gridpoint. Where the path bends much within an
  // interval, it does: the pass runs into a gridpoint that it can only
  // leave from rest, and the robot stops in the middle of its path. The
  // gridpoints are too coarse there, and are bisected.
  const Vector v = Vector::Constant(7, 2.0), a = Vector::Constant(7, 8.0);
  const auto path = splinePath(portableWaypoints(7, 40, 7));
  auto stops = [](const PathParameterizationAlgorithm& algo) {
    const Vector& x = algo.parameterizationData().path_velocities_squared;
    int n = 0;
    for (Eigen::Index i = 1; i + 1 < x.size(); ++i)
      n += x[i] <= 1e-6 * std::min(x[i - 1], x[i + 1]);
    return n;
  };
  LimitEnforcementOptions fixed;
  fixed.grid_refinements = 0;
  PlanOptions coarseOptions;
  coarseOptions.intervals = 100;
  coarseOptions.enforcement = fixed;
  algorithm::TOPPRA coarse(path, limits(v, a), coarseOptions);
  EXPECT_EQ(coarse.computePathParameterization(), ReturnCode::OK);
  const double stopping = coarse.makeParameterizer()->duration();
  EXPECT_EQ(stops(coarse), 1);
  // Left as it is, it is reported.
  EXPECT_NE(
      coarse.parameterizationData().message.find("The path velocity drops to zero at 1 gridpoint"),
      std::string::npos);

  algorithm::TOPPRA refined(path, limits(v, a), strictPlanOptions().withIntervals(100));
  EXPECT_EQ(refined.computePathParameterization(), ReturnCode::OK);
  const auto& data = refined.parameterizationData();
  const double duration = refined.makeParameterizer()->duration();
  std::cout << "    100 intervals: " << stopping << " s with a stop; refined: " << duration
            << " s on " << data.gridpoints.size() - 1 << " intervals, " << stops(refined)
            << " stops\n";
  EXPECT_TRUE(data.limits_satisfied);
  EXPECT_EQ(stops(refined), 0);
  // Local adaptive refinement bisects around the stop instead of doubling
  // every interval on the path, and maintains 2:1 grading.
  EXPECT_GT(data.gridpoints.size() - 1, 100);
  EXPECT_LT(data.gridpoints.size() - 1, 200);
  EXPECT_LT(duration, stopping);
  {
    const Vector h = data.gridpoints.tail(data.gridpoints.size() - 1) -
                     data.gridpoints.head(data.gridpoints.size() - 1);
    for (Eigen::Index i = 0; i + 1 < h.size(); ++i)
      EXPECT_LE(std::max(h[i] / h[i + 1], h[i + 1] / h[i]), 2.25);
  }
  EXPECT_NE(refined.parameterizationData().message.find(
                "too coarse for the path there; they were bisected"),
            std::string::npos);
  EXPECT_EQ(refined.parameterizationData().message.find("drops to zero"), std::string::npos);
  EXPECT_LE(worstRatio(*refined.makeParameterizer(), v, a, Vector()), 1 + 1e-3);

  // The default gridpoints follow the path closely enough.
  algorithm::TOPPRA automatic(path, limits(v, a));
  EXPECT_EQ(automatic.computePathParameterization(), ReturnCode::OK);
  EXPECT_EQ(stops(automatic), 0);
  EXPECT_LE(automatic.makeParameterizer()->duration(), duration * (1 + 1e-3));
}

TEST(Robustness, Toppra3KeepsReachableTargetWhenRefinementRemovesADip) {
  // The refined profile removes a dip near the final knot but takes 4.12 s.
  Vectors waypoints;
  for (double q : {-0.98, 0.39, -0.3, 0.55, 0.85}) waypoints.push_back(Vector::Constant(1, q));
  const auto path = splinePath(waypoints);
  const Vector v = Vector::Constant(1, 2), a = Vector::Constant(1, 5), j = Vector::Constant(1, 40);
  PlanOptions options = withIntervals(4);
  options.duration = 3.5;
  for (int passes : {0, 3}) {
    options.enforcement.grid_refinements = passes;
    const auto result = plan(path, limits(v, a, j), options);
    ASSERT_TRUE(result.ok()) << result.data.message;
    EXPECT_TRUE(result.data.limits_satisfied);
    EXPECT_NEAR(result.trajectory->duration(), options.duration, 1e-9);
    EXPECT_LE(worstRatio(*result.trajectory, v, a, j), 1.001);
  }
}

TEST(Robustness, Toppra3ResolvesStopLiftedByVelocityWarmStart) {
  // The forward pass stops at the middle knot. After tightening, its speed
  // reaches 4.2% of the slower neighbor and the unrefined profile takes 5.02 s.
  using Point = Eigen::Vector2d;
  const auto path = splinePath({Point(-0.84, 0.85), Point(-0.1, -0.36), Point(-0.82, -0.54),
                                Point(0.41, -0.48), Point(0.56, -0.53)});
  const Vector v = Vector::Constant(2, 2), a = Vector::Constant(2, 5), j = Vector::Constant(2, 40);
  PlanOptions options = withIntervals(4);
  for (double target : {0.0, 3.8}) {
    options.duration = target;
    const auto result = plan(path, limits(v, a, j), options);
    ASSERT_TRUE(result.ok()) << result.data.message;
    EXPECT_TRUE(result.data.limits_satisfied);
    ASSERT_TRUE(result.data.minimum_duration.has_value());
    EXPECT_LT(*result.data.minimum_duration, 3.8);
    if (target > 0) EXPECT_NEAR(result.trajectory->duration(), target, 1e-9);
    EXPECT_LE(worstRatio(*result.trajectory, v, a, j), 1.001);
  }
}

TEST(Robustness, Toppra3RefinesDeeperStopsFirst) {
  // Treating all speeds below 10% of their neighbors as stops splits two
  // regions together and leaves this trajectory at 12.98 s.
  auto waypoints = portableWaypoints(3, 10, 2183);
  for (auto& q : waypoints) q = (q.array() * 100).round() * 0.01;
  const Vector v = Vector::Constant(3, 2), a = Vector::Constant(3, 5), j = Vector::Constant(3, 40);
  const auto result = plan(splinePath(waypoints), limits(v, a, j), withIntervals(4));
  ASSERT_TRUE(result.ok()) << result.data.message;
  EXPECT_TRUE(result.data.limits_satisfied);
  EXPECT_LT(result.trajectory->duration(), 11);
  EXPECT_LE(worstRatio(*result.trajectory, v, a, j), 1.001);
}

TEST(Robustness, Toppra3KeepsBestAttemptAcrossForwardGridRetry) {
  Vectors waypoints;
  for (double q : {-0.94, -0.25, -0.42, -0.19, 0.83, -0.4, -0.53, 0.82, 0.79})
    waypoints.push_back(Vector::Constant(1, q));
  const auto path = splinePath(waypoints);
  const Vector v = Vector::Constant(1, 2), a = Vector::Constant(1, 5), j = Vector::Constant(1, 40);
  PlanOptions options = strictPlanOptions().withIntervals(4);
  const auto best = plan(path, limits(v, a, j), options);
  ASSERT_TRUE(best.ok()) << best.data.message;
  ASSERT_LT(best.trajectory->duration(), 5.55);
  // Neither attempt can reach 4 s. The retry used to replace the verified
  // 5.41 s motion with a 92 s trajectory and report that as the minimum.
  options.duration = 4;
  algorithm::TOPPRA3 solver(path, limits(v, a, j), options);
  for (int call = 0; call < 2; ++call) {
    ASSERT_EQ(solver.computePathParameterization(), ReturnCode::ERR_TARGET_DURATION);
    const auto& data = solver.parameterizationData();
    ASSERT_TRUE(data.minimum_duration.has_value());
    EXPECT_LE(*data.minimum_duration, best.trajectory->duration() + 1e-9);
    EXPECT_TRUE(data.limits_satisfied);
    EXPECT_EQ(solver.makeParameterizer(), nullptr);
    const auto trajectory = solver.makeBestAttempt();
    ASSERT_TRUE(trajectory);
    EXPECT_NEAR(trajectory->duration(), *data.minimum_duration, 1e-9);
    EXPECT_LE(worstRatio(*trajectory, v, a, j), 1.001);
  }

  // Without enough solves to satisfy the limits, keep the smaller overshoot.
  // The first grid overshoots by 2.3%, the input grid by 7.4%.
  options.duration = 0;
  options.enforcement.max_iterations = 2;
  options.enforcement.grid_refinements = 1;
  options.enforcement.uniform_slowdown = false;
  const auto attempt = plan(path, limits(v, a, j), options);
  ASSERT_EQ(attempt.status(), ReturnCode::ERR_LIMITS_NOT_SATISFIED);
  EXPECT_EQ(attempt.trajectory, nullptr);
  ASSERT_TRUE(attempt.best_attempt);
  ASSERT_TRUE(attempt.data.max_limit_ratio.has_value());
  EXPECT_LT(*attempt.data.max_limit_ratio, 1.03);
  EXPECT_LT(worstRatio(*attempt.best_attempt, v, a, j), 1.03);
}

TEST(Robustness, Toppra3SharesGridBudgetAcrossForwardGridRetry) {
  struct CountingSolver : algorithm::Toppra3Core {
    using Toppra3Core::Toppra3Core;
    int refinedGrids = 0;
    ReturnCode refine() override {
      if (m_solveIndex == 0 && m_adaptedGrid.size() > 0) ++refinedGrids;
      return Toppra3Core::refine();
    }
  };
  Vectors waypoints;
  for (double q : {-0.99, 0.9, -0.28, -0.36, -0.5, -0.61, -0.5, 0.13, 0.52})
    waypoints.push_back(Vector::Constant(1, q));
  CountingSolver solver(
      splinePath(waypoints),
      limits(Vector::Constant(1, 2), Vector::Constant(1, 5), Vector::Constant(1, 40)));
  PlanOptions options = withIntervals(4);
  options.duration = 3;
  options.enforcement.grid_refinements = 1;
  solver.configure(options);
  ASSERT_EQ(solver.computePathParameterization(), ReturnCode::ERR_TARGET_DURATION);
  EXPECT_LE(solver.refinedGrids, 1);
}

TEST(Robustness, Toppra3SplitsForwardStopsBeforeJerkRefinement) {
  // Direct third-order optimization solves the automatic grid in a single
  // enforcement without introducing interior velocity stops.
  struct CountingSolver : algorithm::Toppra3Core {
    using Toppra3Core::Toppra3Core;
    int enforcements = 0, refinedGrids = 0;
    ReturnCode refine() override {
      if (m_solveIndex == 0) {
        ++enforcements;
        if (m_adaptedGrid.size() > 0) ++refinedGrids;
      }
      return Toppra3Core::refine();
    }
  };
  const Vector v = Vector::Constant(1, 2), a = Vector::Constant(1, 5), j = Vector::Constant(1, 40);
  const auto path = splinePath(portableWaypoints(1, 8, 1));
  const auto slowEnd = [](double s) { return s < 0.5 ? 1.0 : 0.3; };
  const LinearConstraintPtrs stepped{
      std::make_shared<constraint::JointVelocity>(constraint::Limits(v).scaled(slowEnd)),
      std::make_shared<constraint::JointAcceleration>(constraint::Limits(a).scaled(slowEnd)),
      std::make_shared<constraint::JointJerk>(constraint::Limits(j).scaled(slowEnd))};
  for (const PlanOptions& options : {strictPlanOptions(), fastPlanOptions()}) {
    for (const bool steps : {false, true}) {
      CountingSolver solver(path, steps ? stepped : limits(v, a, j));
      solver.configure(options);
      ASSERT_EQ(solver.computePathParameterization(), ReturnCode::OK);
      const ParameterizationData& data = solver.parameterizationData();
      EXPECT_TRUE(data.limits_satisfied);
      EXPECT_EQ(solver.enforcements, 1);
      const Eigen::Index inner = data.path_velocities_squared.size() - 2;
      EXPECT_GT(data.path_velocities_squared.segment(1, inner).minCoeff(), 0);
      EXPECT_LT(solver.makeParameterizer()->duration(), steps ? 7.7 : 4.3);
    }
  }
  // A target duration below the optimum respects the grid_refinements budget.
  PlanOptions retryOptions = fastPlanOptions();
  retryOptions.duration = 2.0;
  retryOptions.enforcement.grid_refinements = 1;
  CountingSolver retrySolver(path, limits(v, a, j));
  retrySolver.configure(retryOptions);
  ASSERT_EQ(retrySolver.computePathParameterization(), ReturnCode::ERR_TARGET_DURATION);
  EXPECT_LE(retrySolver.refinedGrids, 1);
}

TEST(Robustness, Toppra3RetryDoesNotDropPositionDependentCap) {
  // Position-dependent cap placed at a midpoint introduced during grid refinement.
  // Retrying on the coarser input grid must not silently drop the cap.
  Vectors waypoints;
  for (double q : {-0.99, 0.9, -0.28, -0.36, -0.5, -0.61, -0.5, 0.13, 0.52})
    waypoints.push_back(Vector::Constant(1, q));
  const auto path = splinePath(waypoints);
  const auto velLimits = constraint::Limits(Vector::Constant(1, 2.0)).scaled([](double s) {
    return std::abs(s - 0.3125) < 0.001 ? 0.01 : 1.0;
  });
  LinearConstraintPtrs cs{std::make_shared<constraint::JointVelocity>(velLimits),
                          std::make_shared<constraint::JointAcceleration>(Vector::Constant(1, 5.0)),
                          std::make_shared<constraint::JointJerk>(Vector::Constant(1, 40.0))};
  PlanOptions options = withIntervals(4);
  options.enforcement.grid_refinements = 1;
  options.duration = 9.3;
  const auto result = plan(path, cs, options);
  EXPECT_NE(result.status(), ReturnCode::OK);
  EXPECT_EQ(result.status(), ReturnCode::ERR_TARGET_DURATION);
  EXPECT_EQ(result.trajectory, nullptr);
  ASSERT_TRUE(result.best_attempt);
  const Vector times = result.best_attempt->timesAtPathPositions(Vector::Constant(1, 0.3125));
  EXPECT_LE(result.best_attempt->evalSingle(times[0], 1).cwiseAbs().maxCoeff(), 0.021);
}

TEST(Robustness, Toppra3RetryDoesNotSuppressNonfiniteConstraintError) {
  class NarrowNaNConstraint : public LinearConstraint {
   public:
    NarrowNaNConstraint() : LinearConstraint(0, 0, true, false, false) {}
    void limitRatios(const Eigen::Ref<const Vector>& s, const Eigen::Ref<const Matrix>&,
                     const Eigen::Ref<const Matrix>&, const Eigen::Ref<const Matrix>&,
                     const Eigen::Ref<const Matrix>&, Matrix& ratios) const override {
      ratios.setConstant(1, s.size(), 0.5);
      for (Eigen::Index i = 0; i < s.size(); ++i)
        if (std::abs(s[i] - 0.3125) < 0.001)
          ratios(0, i) = std::numeric_limits<value_type>::quiet_NaN();
    }

   protected:
    void computeParamsImpl(const GeometricPath&, const Vector&, Vectors&, Vectors&, Vectors&,
                           Matrices&, Vectors&, Bounds&, Bounds&) const override {}
  };
  Vectors waypoints;
  for (double q : {-0.99, 0.9, -0.28, -0.36, -0.5, -0.61, -0.5, 0.13, 0.52})
    waypoints.push_back(Vector::Constant(1, q));
  const auto path = splinePath(waypoints);
  LinearConstraintPtrs cs{std::make_shared<constraint::JointVelocity>(Vector::Constant(1, 2.0)),
                          std::make_shared<constraint::JointAcceleration>(Vector::Constant(1, 5.0)),
                          std::make_shared<constraint::JointJerk>(Vector::Constant(1, 40.0)),
                          std::make_shared<NarrowNaNConstraint>()};
  PlanOptions options = withIntervals(4);
  options.enforcement.grid_refinements = 1;
  options.duration = 9.3;
  const auto result = plan(path, cs, options);
  EXPECT_EQ(result.status(), ReturnCode::ERR_UNKNOWN);
}

TEST(Robustness, Toppra3KeepsShorterTrajectoryWhenBothGridsMissTarget) {
  Vectors waypoints;
  for (double q : {-0.98, 0.39, -0.3, 0.55, 0.85}) waypoints.push_back(Vector::Constant(1, q));
  const auto path = splinePath(waypoints);
  const Vector v = Vector::Constant(1, 2), a = Vector::Constant(1, 5), j = Vector::Constant(1, 40);
  PlanOptions options = withIntervals(4);
  options.duration = 3.0;
  const auto result = plan(path, limits(v, a, j), options);
  EXPECT_EQ(result.status(), ReturnCode::ERR_TARGET_DURATION);
  ASSERT_TRUE(result.data.minimum_duration.has_value());
  EXPECT_LT(*result.data.minimum_duration, 3.5);
  EXPECT_EQ(result.trajectory, nullptr);
  ASSERT_TRUE(result.best_attempt);
  EXPECT_NEAR(result.best_attempt->duration(), *result.data.minimum_duration, 1e-9);
  EXPECT_LE(worstRatio(*result.best_attempt, v, a, j), 1.001);
}

TEST(Robustness, Toppra3IpmCountersTrackSolvesAndIterations) {
  algorithm::Toppra3Core model(
      splinePath({Vector::Constant(1, 0.0), Vector::Constant(1, 1.0)}),
      limits(Vector::Constant(1, 2), Vector::Constant(1, 5), Vector::Constant(1, 40)));
  model.setEndpointRefinement(0);
  model.setIntervals(10);
  ASSERT_EQ(model.computePathParameterization(), ReturnCode::OK);
  EXPECT_GE(model.ipmSolves(), 1u);
  EXPECT_GT(model.ipmIterations(), 0u);
}

TEST(Robustness, Toppra3RefinesNearStopsAfterWarmStarting) {
  // On this coarse grid the enforcement warm start lifts a stop just above
  // zero. Without local bisection the 3.4 s target is rejected at 3.96 s.
  Vectors waypoints;
  for (double q : {-0.99, -0.9, -0.12, 0.63, -0.34, 0.15})
    waypoints.push_back(Vector::Constant(1, q));
  const auto path = splinePath(waypoints);
  const auto constraints =
      limits(Vector::Constant(1, 2), Vector::Constant(1, 5), Vector::Constant(1, 40));
  PlanOptions options = withIntervals(8);
  for (double target : {0.0, 3.4}) {
    options.duration = target;
    const auto result = plan(path, constraints, options);
    ASSERT_TRUE(result.ok()) << result.data.message;
    EXPECT_TRUE(result.data.limits_satisfied);
    ASSERT_TRUE(result.data.minimum_duration.has_value());
    EXPECT_LT(*result.data.minimum_duration, 3.4);
    if (target > 0) EXPECT_NEAR(result.trajectory->duration(), target, 1e-9);
  }
}

TEST(Robustness, Toppra3ResolvesSmoothedCornersBeforeJerkOptimization) {
  // Smoothing inserts knots at some of the midpoints the solver would try.
  // Waiting for the jerk solve to expose each stop took 44 LPs on four grids.
  auto points = portableWaypoints(6, 8, 8);
  for (auto& q : points) q *= 1.5;
  const auto lines = polyline(points);
  PlanOptions options;
  options.gridpoints = algorithm::Toppra3Core::proposeGridpoints(*lines);
  const auto path = smoothPath(lines, 0.05, options.gridpoints);
  const Vector v = Vector::Constant(6, 2), a = Vector::Constant(6, 8), j = Vector::Constant(6, 80);
  algorithm::Toppra3Core solver(path, limits(v, a, j));
  solver.configure(options);
  ASSERT_EQ(solver.computePathParameterization(), ReturnCode::OK);
  const auto trajectory = solver.makeParameterizer();
  EXPECT_TRUE(solver.parameterizationData().limits_satisfied);
  EXPECT_LE(worstRatio(*trajectory, v, a, j), 1.001);
  EXPECT_LT(trajectory->duration(), 9.224);
  EXPECT_LT(solver.ipmSolves(), 24u);
  EXPECT_LE(solver.enforcementSolves(), options.enforcement.max_iterations);
  const Eigen::Index refined = solver.gridpoints().size();

  // A fixed-grid request must not add extra grid splits and still stays within limits.
  options.enforcement.grid_refinements = 0;
  solver.configure(options);
  ASSERT_EQ(solver.computePathParameterization(), ReturnCode::OK);
  EXPECT_TRUE(solver.parameterizationData().limits_satisfied);
  EXPECT_LE(worstRatio(*solver.makeParameterizer(), v, a, j), 1.001);
  EXPECT_LE(solver.gridpoints().size(), refined);
  EXPECT_LT(solver.currentDuration(), 9.224);
}

TEST(Robustness, Toppra3BacktracksRejectedNearConvergentStep) {
  // Dense 6-DOF spline where near-convergence backtracking accepts a shorter
  // feasible step and avoids an extra LP without losing feasibility.
  const auto path = splinePath(portableWaypoints(6, 6, 100));
  const Vector v = Vector::Constant(6, 2), a = Vector::Constant(6, 5), j = Vector::Constant(6, 30);
  algorithm::Toppra3Core solver(path, limits(v, a, j));
  solver.configure(withIntervals(400));
  ASSERT_EQ(solver.computePathParameterization(), ReturnCode::OK);
  const auto trajectory = solver.makeParameterizer();
  EXPECT_TRUE(solver.parameterizationData().limits_satisfied);
  EXPECT_LE(worstRatio(*trajectory, v, a, j), 1.001);
  EXPECT_LE(solver.ipmSolves(), 6u);
}

TEST(Robustness, JerkRefinementStartsWithinAccelerationLimitsOnFineGrids) {
  // A joint that nearly stops in the middle of its path lets the path
  // velocity peak there. The starting point of the jerk refinement capped
  // the velocities by the profile of a start from rest all along the path:
  // far from the end that cut such a peak off, which the acceleration
  // limits do not allow, and on fine gridpoints no step from there was
  // feasible (the refinement failed, and bisecting the gridpoints as well).
  const Vector v = Vector::Constant(1, 0.8), a = Vector::Constant(1, 4.0),
               j = Vector::Constant(1, 150.0);
  const auto path = splinePath(portableWaypoints(1, 40, 14));
  for (int N : {400, 1200}) {
    algorithm::TOPPRA3 algo(path, limits(v, a, j), withIntervals(N));
    const ReturnCode code = algo.computePathParameterization();
    const auto& data = algo.parameterizationData();
    std::cout << "    " << N << " intervals: code " << static_cast<int>(code) << ", "
              << data.gridpoints.size() - 1 << " intervals after refinement\n";
    EXPECT_EQ(code, ReturnCode::OK);
    EXPECT_TRUE(data.limits_satisfied);
    // The ends and the breakpoints add gridpoints; nothing was bisected.
    EXPECT_LT(data.gridpoints.size() - 1, N + 60);
    if (code == ReturnCode::OK) {
      std::cout << "      duration " << algo.makeParameterizer()->duration() << " s\n";
      EXPECT_LE(worstRatio(*algo.makeParameterizer(), v, a, j, 200001), 1 + 1e-3);
    }
  }
}

TEST(Robustness, LocalRefinementResolvesFeaturesWithTwoToOneGrading) {
  // Straight 1-DOF path q(s) = s on [0, 1] with a loose velocity limit so the
  // robot is accelerating at full torque through q = 0.253, where a localized
  // nonlinear gravity spike reaches 99.8% of the torque limit (negligible
  // elsewhere). On N = 100 uniform intervals, TOPPRA loses static headroom /
  // violates locally around s = 0.25 and refines ONLY that region across
  // multiple levels while preserving 2:1 grading and using far fewer intervals
  // than global doubling (200 / 400).
  const Vectors linePts{Vector::Zero(1), Vector::Ones(1)};
  const GeometricPathPtr path = polyline(linePts);
  const double tauMax = 10.0;
  auto invdyn = [tauMax](const Vector& q, const Vector&, const Vector& qdd) {
    const double d = (q[0] - 0.253) / 0.008;
    Vector tau(1);
    tau[0] = qdd[0] + 0.998 * tauMax * std::exp(-d * d);
    return tau;
  };
  const Vector vlim = Vector::Constant(1, 20.0), tlim = Vector::Constant(1, tauMax);
  LinearConstraintPtrs cs{std::make_shared<constraint::JointVelocity>(vlim),
                          std::make_shared<constraint::JointTorque>(invdyn, tlim)};

  // Without refinement: slower because coarse headroom tightening throttles
  // the neighborhood of the spike.
  LimitEnforcementOptions fixed;
  fixed.grid_refinements = 0;
  PlanOptions coarseOptions;
  coarseOptions.intervals = 100;
  coarseOptions.enforcement = fixed;
  algorithm::TOPPRA coarse(path, cs, coarseOptions);
  EXPECT_EQ(coarse.computePathParameterization(), ReturnCode::OK);
  const double Tcoarse = coarse.makeParameterizer()->duration();

  // With local adaptive refinement: far fewer intervals than global doubling
  // (< 200), strict 2:1 grading everywhere, faster than coarse, and all limits
  // respected on dense sampling.
  algorithm::TOPPRA adaptive(path, cs, withIntervals(100));
  EXPECT_EQ(adaptive.computePathParameterization(), ReturnCode::OK);
  const ParameterizationData& d = adaptive.parameterizationData();
  EXPECT_TRUE(d.limits_satisfied);
  EXPECT_EQ(d.time_scaling, 1);
  const Eigen::Index nIntervals = d.gridpoints.size() - 1;
  EXPECT_GT(nIntervals, 100);
  EXPECT_LT(nIntervals, 160);
  const Vector h = d.gridpoints.tail(nIntervals) - d.gridpoints.head(nIntervals);
  double maxRatio = 1.0;
  for (Eigen::Index i = 0; i + 1 < nIntervals; ++i)
    maxRatio = std::max(maxRatio, std::max(h[i] / h[i + 1], h[i + 1] / h[i]));
  std::cout << "    localized torque spike on N=100: " << nIntervals
            << " intervals (max adjacent ratio " << maxRatio << "), duration " << Tcoarse << " -> "
            << adaptive.makeParameterizer()->duration() << " s\n";
  EXPECT_LE(maxRatio, 2.25);
  EXPECT_LT(adaptive.makeParameterizer()->duration(), Tcoarse);

  const auto traj = adaptive.makeParameterizer();
  const Vector ts = Vector::LinSpaced(20001, 0, traj->duration());
  Vectors q, qd, qdd, qddd;
  traj->evalDerivatives(ts, q, qd, qdd, qddd);
  double worstTau = 0;
  for (std::size_t i = 0; i < q.size(); ++i)
    worstTau = std::max(worstTau, std::abs(invdyn(q[i], qd[i], qdd[i])[0]) / tauMax);
  EXPECT_LE(worstTau, 1 + 1e-3);
}

TEST(Robustness, LocalRefinementRecoversFromCoarseForwardPassFailure) {
  // Simulates a coarse-grid forward-pass failure localized at s = 0.5 that
  // disappears once the interval containing s = 0.5 is bisected below
  // hThreshold (requiring two local bisection levels on N = 40, where initial
  // h = 0.025 -> 0.0125 -> 0.00625 < 0.008).
  struct CoarseForwardFail : algorithm::ToppraCore {
    using ToppraCore::ToppraCore;
    value_type hThreshold = 0.008;
    int failCount = 0;
    ReturnCode computeForwardPass() override {
      const Vector& grid = m_data.gridpoints;
      for (Eigen::Index i = 0; i < m_N; ++i) {
        if (grid[i] <= 0.5 && grid[i + 1] > 0.5 && m_deltas[i] > hThreshold) {
          m_failedStage = i;
          m_startVelocityInfeasible = false;
          ++failCount;
          m_messages << "Forward pass failed at coarse gridpoint " << i << ".\n";
          return ReturnCode::ERR_FAIL_FORWARD_PASS;
        }
      }
      return ToppraCore::computeForwardPass();
    }
  };

  const GeometricPathPtr path = splinePath(portableWaypoints(3, 5, 19));
  const Vector v = Vector::Constant(3, 1.5), a = Vector::Constant(3, 6.0);

  // Disabled refinement: returns ERR_FAIL_FORWARD_PASS.
  CoarseForwardFail strict(path, limits(v, a));
  strict.setIntervals(40);
  LimitEnforcementOptions noRef;
  noRef.grid_refinements = 0;
  strict.setLimitEnforcement(noRef);
  EXPECT_EQ(strict.computePathParameterization(), ReturnCode::ERR_FAIL_FORWARD_PASS);

  // Default adaptive refinement: locally bisects around s = 0.5 across 2
  // levels (with 2:1 grading propagation!) and succeeds with far fewer than
  // 4 * 40 = 160 (or even 2 * 40 = 80) intervals!
  CoarseForwardFail adaptive(path, limits(v, a));
  adaptive.setIntervals(40);
  EXPECT_EQ(adaptive.computePathParameterization(), ReturnCode::OK);
  const ParameterizationData& d = adaptive.parameterizationData();
  EXPECT_TRUE(d.limits_satisfied);
  EXPECT_EQ(adaptive.failCount, 2);
  const Eigen::Index nInt = d.gridpoints.size() - 1;
  EXPECT_GT(nInt, 40);
  EXPECT_LT(nInt, 70);
  const Vector h = d.gridpoints.tail(nInt) - d.gridpoints.head(nInt);
  double maxRatio = 1.0;
  for (Eigen::Index i = 0; i + 1 < nInt; ++i)
    maxRatio = std::max(maxRatio, std::max(h[i] / h[i + 1], h[i + 1] / h[i]));
  std::cout << "    coarse forward-pass recovery on N=40: " << nInt << " intervals after "
            << adaptive.failCount << " local refinements (max adjacent ratio " << maxRatio << ")\n";
  EXPECT_LE(maxRatio, 2.25);
  EXPECT_NE(adaptive.parameterizationData().message.find("bisected"), std::string::npos);
  EXPECT_LE(worstRatio(*adaptive.makeParameterizer(), v, a, Vector()), 1 + 2e-3);
}

TEST(Robustness, ToolAccelerationNormTightensHeadroomUnderNearLimitGravity) {
  // Horizontal wavy spline in XY (z == 0) with vertical gravity g = 9.81 and
  // norm limit 9.82 (99.9% used by out-of-plane gravity; only 0.443 m/s^2 of
  // horizontal acceleration headroom). Because c1 == c2 == 0, Fc == 0 and
  // ToolAccelerationNorm::hasStaticPart() must signal the static offset so
  // limit enforcement tightens the horizontal headroom directly.
  Vectors w = portableWaypoints(3, 6, 4);
  for (Vector& q : w) q[2] = 0.0;
  const GeometricPathPtr path = splinePath(w);
  const double g = 9.81, limit = 9.82;
  auto specificForce = [g](const Vector&, const Vector&, const Vector& qdd) {
    Vector f = qdd;
    f[2] += g;
    return f;
  };
  const Vector v = Vector::Constant(3, 5.0), j = Vector::Constant(3, 50.0);

  for (bool third : {false, true}) {
    auto norm = std::make_shared<constraint::ToolAccelerationNorm>(specificForce, limit);
    LinearConstraintPtrs cs{std::make_shared<constraint::JointVelocity>(v), norm};
    if (third) cs.push_back(std::make_shared<constraint::JointJerk>(j));
    std::unique_ptr<PathParameterizationAlgorithm> algo;
    if (third)
      algo = std::make_unique<algorithm::TOPPRA3>(path, cs, withIntervals(50));
    else
      algo = std::make_unique<algorithm::TOPPRA>(path, cs, withIntervals(50));
    EXPECT_EQ(algo->computePathParameterization(), ReturnCode::OK);
    EXPECT_TRUE(norm->hasStaticPart(*path, Vector::LinSpaced(51, 0, 1)));
    const ParameterizationData& pd = algo->parameterizationData();
    EXPECT_TRUE(pd.limits_satisfied);
    EXPECT_EQ(pd.time_scaling, 1);
    const ParameterizerPtr traj = algo->makeParameterizer();
    const Vector ts = Vector::LinSpaced(20001, 0, traj->duration());
    Vectors q, qd, qdd, qddd;
    traj->evalDerivatives(ts, q, qd, qdd, qddd);
    double maxNorm = 0, maxHoriz = 0;
    for (std::size_t i = 0; i < q.size(); ++i) {
      maxNorm = std::max(maxNorm, specificForce(q[i], qd[i], qdd[i]).norm());
      maxHoriz = std::max(maxHoriz, qdd[i].head(2).norm());
    }
    const double horizHeadroom = std::sqrt(limit * limit - g * g);
    EXPECT_LE(maxNorm, limit * (1 + 2e-4));
    EXPECT_GE(maxHoriz, 0.90 * horizHeadroom);
  }
}

TEST(Robustness, SingleIterationLimitEnforcementOnlyVerifies) {
  const GeometricPathPtr path = splinePath(randomWaypoints(3, 6, 3));
  const Vector v = Vector::Constant(3, 2.0), a = Vector::Constant(3, 5.0),
               j = Vector::Constant(3, 30.0);
  const LinearConstraintPtrs cs = limits(v, a, j);

  // enabled = false disables output checking even when max_iterations > 0.
  {
    LimitEnforcementOptions opts;
    opts.enabled = false;
    opts.max_iterations = 10;
    PlanOptions algoOptions;
    algoOptions.intervals = 6;
    algoOptions.enforcement = opts;
    algorithm::TOPPRA3 algo(path, cs, algoOptions);
    EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
    EXPECT_FALSE(algo.parameterizationData().limits_satisfied);
    EXPECT_FALSE(algo.parameterizationData().max_limit_ratio.has_value());
    EXPECT_FALSE(algo.parameterizationData().limiting_constraint.has_value());
    EXPECT_FALSE(algo.parameterizationData().limiting_position.has_value());
  }

  // max_iterations = 1 solves once and verifies continuous output without retrying.
  {
    LimitEnforcementOptions opts;
    opts.max_iterations = 1;
    opts.grid_refinements = 0;
    opts.uniform_slowdown = false;
    PlanOptions algoOptions;
    algoOptions.intervals = 6;
    algoOptions.enforcement = opts;
    algorithm::TOPPRA3 algo(path, cs, algoOptions);
    EXPECT_EQ(algo.computePathParameterization(), ReturnCode::ERR_LIMITS_NOT_SATISFIED);
    const ParameterizationData& data = algo.parameterizationData();
    EXPECT_FALSE(data.limits_satisfied);
    EXPECT_TRUE(data.max_limit_ratio.has_value() && *data.max_limit_ratio > 1 + opts.tolerance);
  }

  // max_iterations = 1 with default grid_refinements and uniform_slowdown checks
  // each grid once (no tightening retries) and still applies remedies to satisfy limits.
  {
    LimitEnforcementOptions opts;
    opts.max_iterations = 1;
    PlanOptions algoOptions;
    algoOptions.intervals = 6;
    algoOptions.enforcement = opts;
    algorithm::TOPPRA3 algo(path, cs, algoOptions);
    EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
    const ParameterizationData& data = algo.parameterizationData();
    EXPECT_TRUE(data.limits_satisfied);
    EXPECT_TRUE(data.max_limit_ratio.has_value() && *data.max_limit_ratio <= 1 + opts.tolerance);
    EXPECT_TRUE(data.gridpoints.size() > 7 || data.time_scaling > 1);
  }

  // max_iterations = 1 succeeds when the first solve is already within limits.
  {
    const GeometricPathPtr line = PiecewisePolyPath::cubicSpline({Vector::Zero(3), Vector::Ones(3)},
                                                                 Vector::LinSpaced(2, 0, 1));
    LimitEnforcementOptions opts;
    opts.max_iterations = 1;
    opts.grid_refinements = 0;
    opts.uniform_slowdown = false;
    PlanOptions algoOptions;
    algoOptions.intervals = 40;
    algoOptions.enforcement = opts;
    algorithm::TOPPRA algo(line, limits(v, a), algoOptions);
    EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
    const ParameterizationData& data = algo.parameterizationData();
    EXPECT_TRUE(data.limits_satisfied);
    EXPECT_TRUE(data.max_limit_ratio.has_value() && *data.max_limit_ratio > 0 &&
                *data.max_limit_ratio <= 1 + opts.tolerance);
  }
}
