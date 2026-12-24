// The interpolated joint torques that plan() uses in fast mode for the joint torque limits.
#include <gtest/gtest.h>

#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vegam/all.hpp>

#include "algorithm/torque_curve.hpp"
#include "limit_ratio_helpers.hpp"

using namespace vegam;
using constraint::JointTorque;
using constraint::Limits;
using detail::TorqueCurve;

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

// Shoulder and elbow pitch of an arm in a vertical plane, with link lengths of 0.6 m and 0.5 m and
// their masses at the ends. `friction` adds a viscous term, which JointTorque does not allow.
struct Arm {
  double friction = 0;
  std::shared_ptr<int> calls = std::make_shared<int>(0);

  Vector torque(const Vector& q, const Vector& qd, const Vector& qdd) const {
    constexpr double m1 = 4, m2 = 3, l1 = 0.6, l2 = 0.5, g = 9.81;
    const double c2 = std::cos(q[1]), h = m2 * l1 * l2 * std::sin(q[1]);
    const double m22 = m2 * l2 * l2, m12 = m22 + m2 * l1 * l2 * c2,
                 m11 = m1 * l1 * l1 + m22 + m2 * l1 * l1 + 2 * m2 * l1 * l2 * c2;
    const double elbow = m2 * g * l2 * std::cos(q[0] + q[1]);
    Vector tau(2);
    tau[0] = m11 * qdd[0] + m12 * qdd[1] - h * (2 * qd[0] * qd[1] + qd[1] * qd[1]) +
             (m1 + m2) * g * l1 * std::cos(q[0]) + elbow;
    tau[1] = m12 * qdd[0] + m22 * qdd[1] + h * qd[0] * qd[0] + elbow;
    return tau + friction * qd;
  }
  JointTorque::InverseDynamics function() const {
    return [arm = *this](const Vector& q, const Vector& qd, const Vector& qdd) {
      ++*arm.calls;
      return arm.torque(q, qd, qdd);
    };
  }
};

// Curves only cover the exact constraint type, so this always calls its function.
struct DirectTorque : JointTorque {
  using JointTorque::JointTorque;
};

Vector vec(double a, double b) { return (Vector(2) << a, b).finished(); }
const Vector kTorque = vec(110, 35);

template <typename Constraint = JointTorque>
LinearConstraintPtr torqueLimit(const Arm& arm, const Limits& limits = kTorque) {
  return std::make_shared<Constraint>(arm.function(), limits);
}

LinearConstraintPtrs jointLimits(bool jerk) {
  LinearConstraintPtrs out{std::make_shared<constraint::JointVelocity>(vec(3, 3)),
                           std::make_shared<constraint::JointAcceleration>(vec(15, 15))};
  if (jerk) out.push_back(std::make_shared<constraint::JointJerk>(vec(150, 150)));
  return out;
}

LinearConstraintPtrs operator+(LinearConstraintPtrs a, const LinearConstraintPtr& b) {
  a.push_back(b);
  return a;
}

Vectors waypoints(unsigned seed, int count = 6) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> step(-0.9, 0.9);
  Vectors w{vec(0.6, -1.0)};
  while (static_cast<int>(w.size()) < count) w.push_back(w.back() + vec(step(rng), step(rng)));
  return w;
}

PiecewisePolyPathPtr spline(unsigned seed) {
  return PiecewisePolyPath::cubicSpline(waypoints(seed));
}
// The second derivative of this path jumps at its breakpoints.
PiecewisePolyPathPtr blend(unsigned seed) {
  return PiecewisePolyPath::blendedWaypoints(waypoints(seed), 0.05);
}

Vector uniformGrid(const GeometricPath& path, int n) {
  return Vector::LinSpaced(n + 1, path.pathInterval()[0], path.pathInterval()[1]);
}

// Largest limit ratio on a dense grid of the trajectory, from the functions themselves.
double worstRatio(const PlanResult& result, const LinearConstraintPtrs& constraints) {
  constexpr int n = 4000;
  const Vector ts = Vector::LinSpaced(n, 0, result.trajectory->duration());
  Vector s, sd, sdd, sddd;
  result.trajectory->evalPathPosition(ts, s, sd, sdd, sddd);
  Vectors q, qd, qdd, qddd;
  result.trajectory->evalDerivatives(ts, q, qd, qdd, qddd);
  double worst = 0;
  for (int i = 0; i < n; ++i) {
    for (const auto& c : constraints)
      worst = std::max(worst, limitRatio(*c, s[i], q[i], qd[i], qdd[i], qddd[i]));
  }
  return worst;
}

void expectValid(const PlanResult& result, const LinearConstraintPtrs& constraints) {
  ASSERT_TRUE(result.ok()) << result.data.message;
  EXPECT_TRUE(result.data.limits_satisfied);
  EXPECT_LE(worstRatio(result, constraints), 1 + 1.5e-3);
}

// Checks the coefficients and limit ratios of the curve against the inverse dynamics.
void expectAccurate(const TorqueCurve& curve, const Arm& arm, const PiecewisePolyPath& path,
                    const Vector& grid) {
  ASSERT_TRUE(curve.ready());
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> unit(0, 1);
  const Vector lower = curve.lower().head(2), upper = curve.upper().head(2);
  for (int i = 0; i < 2000; ++i) {
    const Eigen::Index k = std::min<Eigen::Index>(
        static_cast<Eigen::Index>(unit(rng) * (grid.size() - 1)), grid.size() - 2);
    const double h = grid[k + 1] - grid[k], u = unit(rng) * h, s = grid[k] + u;
    const Vector q = path.evalSingle(s, 0), dq = path.evalSingle(s, 1), ddq = path.evalSingle(s, 2);
    // At most the joint speed limit, and the accelerations that it goes with.
    const double top = 3 / std::max(1e-3, dq.cwiseAbs().maxCoeff()), sd = top * unit(rng),
                 sdd = 5 * top * (unit(rng) - 0.5);
    const Vector tau = arm.torque(q, sd * dq, sdd * dq + sd * sd * ddq);
    double ratios[2];
    curve.ratios(k, u, sd, sdd, ratios);
    TorqueCurve::Coefficients f, df, before, after, unused;
    curve.eval(k, u, f, df);
    for (int j = 0; j < 2; ++j) {
      const double exact = std::max(tau[j] / upper[j], tau[j] / lower[j]);
      EXPECT_NEAR(ratios[j], exact, 1e-3 * std::max(1.0, exact)) << "s = " << s;
      EXPECT_NEAR(f.a[j] * sdd + f.b[j] * sd * sd + f.c[j], tau[j],
                  1e-3 * std::max(upper[j], std::abs(tau[j])));
    }
    // The slopes are those of the interpolant.
    const double e = 1e-5 * h;
    if (u < 2 * e || u > h - 2 * e) continue;
    curve.eval(k, u - e, before, unused);
    curve.eval(k, u + e, after, unused);
    for (const auto x : {&TorqueCurve::Coefficients::a, &TorqueCurve::Coefficients::b,
                         &TorqueCurve::Coefficients::c}) {
      const TorqueCurve::Joints numeric = (after.*x - before.*x) / (2 * e);
      const double size = (f.*x).abs().maxCoeff() / h + (df.*x).abs().maxCoeff();
      // Pieces only meet continuously, so skip the few differences across their ends.
      if (((unused.*x) - (df.*x)).abs().maxCoeff() > 1e-3 * size) continue;
      EXPECT_LE((numeric - df.*x).abs().maxCoeff(), 1e-3 * size + 1e-9);
    }
  }
}

}  // namespace

TEST(TorqueCurve, MatchesInverseDynamics) {
  const Arm arm;
  for (unsigned seed = 1; seed <= 6; ++seed) {
    for (const auto& path : {spline(seed), blend(seed)}) {
      SCOPED_TRACE(seed);
      const LinearConstraintPtrs limits = jointLimits(true) + torqueLimit(arm);
      const auto curve = TorqueCurve::create(limits, *path);
      ASSERT_TRUE(curve);
      EXPECT_FALSE(curve->ready());
      EXPECT_EQ(curve->constraintId(), 3u);
      EXPECT_EQ(curve->dof(), 2);
      const Vector grid = uniformGrid(*path, 60);
      curve->setGrid(grid);
      EXPECT_TRUE(curve->onGrid(grid));
      EXPECT_FALSE(curve->onGrid(uniformGrid(*path, 30)));
      expectAccurate(*curve, arm, *path, grid);
    }
  }
}

// The coefficients at the gridpoints come from the same calls as in JointTorque, on both sides of a
// jump of the second path derivative.
TEST(TorqueCurve, HandlesJumpsAtGridpoints) {
  const Arm arm;
  for (unsigned seed = 1; seed <= 6; ++seed) {
    SCOPED_TRACE(seed);
    const auto path = blend(seed);
    const std::vector<double>& breaks = path->breakpoints();
    // The breakpoints, and the middles between them. The blends need many pieces per interval.
    Vector grid(2 * static_cast<Eigen::Index>(breaks.size()) - 1);
    for (std::size_t i = 0; i < breaks.size(); ++i) {
      const Eigen::Index k = 2 * static_cast<Eigen::Index>(i);
      grid[k] = breaks[i];
      if (i > 0) grid[k - 1] = 0.5 * (breaks[i - 1] + breaks[i]);
    }
    const LinearConstraintPtrs limits{torqueLimit(arm)};
    const auto curve = TorqueCurve::create(limits, *path);
    ASSERT_TRUE(curve);
    curve->setGrid(grid);
    expectAccurate(*curve, arm, *path, grid);
    const Vector zero = Vector::Zero(2);
    for (Eigen::Index i = 0; i < grid.size(); ++i) {
      const Vector q = path->evalSingle(grid[i], 0), dq = path->evalSingle(grid[i], 1);
      const Vector c = arm.torque(q, zero, zero), a = arm.torque(q, zero, dq) - c;
      EXPECT_EQ(Vector(curve->a(i).head(2)), a);
      EXPECT_EQ(Vector(curve->c(i).head(2)), c);
      if (i + 1 == grid.size()) continue;
      const Vector ddq = path->evalSingle(grid[i] + 1e-9 * (grid[i + 1] - grid[i]), 2);
      const Vector b = arm.torque(q, dq, ddq) - c;
      EXPECT_LE((Vector(curve->b(i).head(2)) - b).norm(), 1e-6 * (1 + b.norm()));
    }
  }
}

TEST(TorqueCurve, RefiningTheGridOnlyEvaluatesNewIntervals) {
  const Arm arm;
  const auto path = spline(3);
  const LinearConstraintPtrs limits = jointLimits(true) + torqueLimit(arm);
  const auto curve = TorqueCurve::create(limits, *path);
  ASSERT_TRUE(curve);
  const Vector grid = uniformGrid(*path, 60);
  curve->setGrid(grid);
  // Three calls per gridpoint, three in each interval and two to check it, and some more in the
  // intervals with a waypoint.
  EXPECT_LE(*arm.calls, 10 * 60);
  *arm.calls = 0;
  curve->setGrid(grid);
  EXPECT_EQ(*arm.calls, 0);
  Vector finer(grid.size() + 1);
  finer << grid.head(12), 0.5 * (grid[11] + grid[12]), grid.tail(grid.size() - 12);
  curve->setGrid(finer);
  EXPECT_GT(*arm.calls, 0);
  EXPECT_LE(*arm.calls, 25);
  expectAccurate(*curve, arm, *path, finer);
  // Back to a coarser grid.
  curve->setGrid(grid);
  expectAccurate(*curve, arm, *path, grid);
}

TEST(TorqueCurve, OnlyCoversWhatItCanRepresent) {
  const Arm arm;
  const auto path = spline(4);
  auto create = [&](const LinearConstraintPtrs& limits) {
    return TorqueCurve::create(limits, *path);
  };
  EXPECT_TRUE(create({torqueLimit(arm)}));
  EXPECT_TRUE(create({torqueLimit(arm, Limits(vec(-60, -30), vec(110, 35)))}));
  EXPECT_TRUE(create({torqueLimit(arm, vec(110, kInf))}));
  EXPECT_FALSE(create({}));
  EXPECT_FALSE(create(jointLimits(true)));
  EXPECT_FALSE(create({torqueLimit<DirectTorque>(arm)}));
  EXPECT_FALSE(create({torqueLimit(arm), torqueLimit(arm)}));
  EXPECT_FALSE(create({torqueLimit(arm, vec(110, 0))}));
  EXPECT_FALSE(create({torqueLimit(arm, Limits(vec(10, -30), vec(110, 35)))}));
  const Limits varying =
      Limits(kTorque).scaled(vec(path->pathInterval()[0], path->pathInterval()[1]), vec(1, 0.8));
  EXPECT_FALSE(create({torqueLimit(arm, varying)}));
  // Too many joints, or another number of joints than the path.
  auto inertia = [](const Vector&, const Vector&, const Vector& qdd) { return qdd; };
  for (const Eigen::Index dof : {8, 9}) {
    const auto wide =
        PiecewisePolyPath::cubicSpline({Vector::Zero(dof), Vector::Ones(dof), Vector::Zero(dof)});
    const LinearConstraintPtrs limits{
        std::make_shared<JointTorque>(inertia, Vector(Vector::Ones(dof)))};
    EXPECT_EQ(TorqueCurve::create(limits, *wide) != nullptr, dof <= TorqueCurve::kMaxDof);
    EXPECT_FALSE(create(limits));
  }
}

TEST(TorqueCurve, RejectsOtherFunctions) {
  const auto path = spline(5);
  Arm sticky;
  sticky.friction = 5;
  const Arm arm;
  auto wrongSize = [](const Vector&, const Vector&, const Vector&) { return Vector(); };
  auto notFinite = [](const Vector&, const Vector&, const Vector&) {
    return Vector(Vector::Constant(2, std::nan("")));
  };
  // Not finite only between the gridpoints.
  const Vector grid = uniformGrid(*path, 60);
  const Vector hole = path->evalSingle(0.5 * (grid[30] + grid[31]), 0);
  auto withHole = [=](const Vector& q, const Vector& qd, const Vector& qdd) {
    return q == hole ? Vector(Vector::Constant(2, kInf)) : arm.torque(q, qd, qdd);
  };
  for (const JointTorque::InverseDynamics& f :
       {sticky.function(), JointTorque::InverseDynamics(wrongSize),
        JointTorque::InverseDynamics(notFinite), JointTorque::InverseDynamics(withHole)}) {
    const LinearConstraintPtrs limits =
        jointLimits(true) + std::make_shared<JointTorque>(f, kTorque);
    const auto curve = TorqueCurve::create(limits, *path);
    ASSERT_TRUE(curve);
    curve->setGrid(grid);
    EXPECT_FALSE(curve->ready());
    EXPECT_FALSE(curve->onGrid(grid));
  }
  // The first interval already shows it, and other grids do not try again.
  EXPECT_LE(*sticky.calls, 3 * grid.size() + 40);
  const LinearConstraintPtrs limits = jointLimits(true) + torqueLimit(sticky);
  const auto curve = TorqueCurve::create(limits, *path);
  curve->setGrid(grid);
  *sticky.calls = 0;
  curve->setGrid(uniformGrid(*path, 80));
  EXPECT_FALSE(curve->ready());
  EXPECT_EQ(*sticky.calls, 0);
}

TEST(TorqueCurve, RejectedFunctionsBehaveAsBefore) {
  Arm sticky;
  sticky.friction = 1;
  const auto path = spline(1);
  const LinearConstraintPtrs limits = jointLimits(true) + torqueLimit(sticky),
                             direct = jointLimits(true) + torqueLimit<DirectTorque>(sticky);
  const PlanResult a = plan(path, limits, fastPlanOptions()),
                   b = plan(path, direct, fastPlanOptions());
  expectValid(a, limits);
  ASSERT_TRUE(b.ok());
  EXPECT_EQ(a.data.gridpoints, b.data.gridpoints);
  EXPECT_EQ(a.data.path_velocities_squared, b.data.path_velocities_squared);

  auto wrongSize = [](const Vector&, const Vector&, const Vector&) { return Vector(); };
  const PlanResult failed =
      plan(path, jointLimits(true) + std::make_shared<JointTorque>(wrongSize, kTorque),
           fastPlanOptions());
  EXPECT_EQ(failed.status(), ReturnCode::ERR_INVALID_INPUT);
  EXPECT_NE(failed.data.message.find("returned 0 torques for 2 torque limits"), std::string::npos)
      << failed.data.message;
}

TEST(TorqueCurve, PlansMatchDirectEvaluation) {
  const Arm arm, directArm;
  struct Case {
    const char* name;
    Limits limits;
    bool jerk;
  };
  const std::vector<Case> cases{
      {"jerk", kTorque, true},
      {"no jerk", kTorque, false},
      {"tight", vec(80, 24), true},  // little more than gravity needs
      {"tight, no jerk", vec(80, 24), false},
      {"asymmetric", Limits(vec(-70, -30), vec(110, 35)), true},
      {"unlimited joint", vec(90, kInf), true},
      {"never reached", vec(2000, 1000), true},
  };
  for (const Case& test : cases) {
    SCOPED_TRACE(test.name);
    double total = 0, directTotal = 0;
    *arm.calls = *directArm.calls = 0;
    for (unsigned seed = 1; seed <= 6; ++seed) {
      for (const auto& path : {spline(seed), blend(seed)}) {
        SCOPED_TRACE(seed);
        const LinearConstraintPtrs curve = jointLimits(test.jerk) + torqueLimit(arm, test.limits);
        const LinearConstraintPtrs direct =
            jointLimits(test.jerk) + torqueLimit<DirectTorque>(directArm, test.limits);
        const PlanResult a = plan(path, curve, fastPlanOptions());
        const PlanResult b = plan(path, direct, fastPlanOptions());
        ASSERT_TRUE(a.ok() && b.ok()) << a.data.message << b.data.message;
        EXPECT_LT(a.trajectory->duration(), 1.03 * b.trajectory->duration());
        total += a.trajectory->duration();
        directTotal += b.trajectory->duration();
        const int calls = *arm.calls;
        expectValid(a, curve);
        *arm.calls = calls;
      }
    }
    EXPECT_LT(total, 1.004 * directTotal);
    // Without a jerk limit, TOPPRA evaluates fewer samples.
    EXPECT_LT((test.jerk ? 2.5 : 1.5) * *arm.calls, *directArm.calls);
  }
}

// With tool limits too, TOPPRA3 takes the rows of both from their curves.
TEST(TorqueCurve, CombinesWithToolLimits) {
  const Arm arm, directArm;
  auto velocity = [](const Vector& q, const Vector& qd) {
    const double t = q[0] + q[1], w = qd[0] + qd[1];
    return Vector(vec(-0.6 * std::sin(q[0]) * qd[0] - 0.5 * std::sin(t) * w,
                      0.6 * std::cos(q[0]) * qd[0] + 0.5 * std::cos(t) * w));
  };
  auto acceleration = [](const Vector& q, const Vector& qd, const Vector& qdd) {
    const double t = q[0] + q[1], w = qd[0] + qd[1], wd = qdd[0] + qdd[1];
    return Vector(vec(-0.6 * (std::sin(q[0]) * qdd[0] + std::cos(q[0]) * qd[0] * qd[0]) -
                          0.5 * (std::sin(t) * wd + std::cos(t) * w * w),
                      0.6 * (std::cos(q[0]) * qdd[0] - std::sin(q[0]) * qd[0] * qd[0]) +
                          0.5 * (std::cos(t) * wd - std::sin(t) * w * w)));
  };
  const LinearConstraintPtrs others =
      jointLimits(true) + std::make_shared<constraint::ToolVelocityNorm>(velocity, 1.0) +
      std::make_shared<constraint::ToolAccelerationNorm>(acceleration, 5.0);
  double total = 0, directTotal = 0;
  for (unsigned seed = 1; seed <= 6; ++seed) {
    SCOPED_TRACE(seed);
    const auto path = spline(seed);
    const LinearConstraintPtrs limits = others + torqueLimit(arm, vec(90, 28));
    const PlanResult a = plan(path, limits, fastPlanOptions());
    const PlanResult b =
        plan(path, others + torqueLimit<DirectTorque>(directArm, vec(90, 28)), fastPlanOptions());
    const int calls = *arm.calls;
    expectValid(a, limits);
    *arm.calls = calls;
    ASSERT_TRUE(a.ok() && b.ok());
    total += a.trajectory->duration();
    directTotal += b.trajectory->duration();
  }
  EXPECT_LT(total, 1.004 * directTotal);
  EXPECT_LT(2 * *arm.calls, *directArm.calls);
}

TEST(TorqueCurve, StrictOptionsCallTheFunction) {
  const Arm arm, directArm;
  const auto path = spline(2);
  for (const bool jerk : {false, true}) {
    const PlanResult a = plan(path, jointLimits(jerk) + torqueLimit(arm), strictPlanOptions());
    const PlanResult b =
        plan(path, jointLimits(jerk) + torqueLimit<DirectTorque>(directArm), strictPlanOptions());
    ASSERT_TRUE(a.ok() && b.ok());
    EXPECT_EQ(*arm.calls, *directArm.calls);
    EXPECT_EQ(a.data.gridpoints, b.data.gridpoints);
    EXPECT_EQ(a.data.path_velocities_squared, b.data.path_velocities_squared);
  }
}

TEST(TorqueCurve, RepeatedSolvesAgree) {
  const Arm arm;
  const auto path = blend(6);
  algorithm::TOPPRA3 solver(path, jointLimits(true) + torqueLimit(arm), fastPlanOptions());
  ASSERT_EQ(solver.computePathParameterization(), ReturnCode::OK);
  const double duration = solver.makeParameterizer()->duration();
  ASSERT_EQ(solver.computePathParameterization(), ReturnCode::OK);
  EXPECT_NEAR(solver.makeParameterizer()->duration(), duration, 1e-3 * duration);
}
