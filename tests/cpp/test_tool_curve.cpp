// The interpolated tool motion that TOPPRA3 uses in fast mode for the tool norm limits.
#include <gtest/gtest.h>

#include <Eigen/Geometry>
#include <cmath>
#include <functional>
#include <random>
#include <vegam/all.hpp>

#include "algorithm/tool_curve.hpp"
#include "is_near.hpp"
#include "limit_ratio_helpers.hpp"

using namespace vegam;
using detail::ToolCurve;
using detail::ToolCurves;

namespace {

// Value and first three time derivatives of a scalar.
struct Jet {
  double d[4];
};
Jet operator+(const Jet& a, const Jet& b) {
  Jet r;
  for (int i = 0; i < 4; ++i) r.d[i] = a.d[i] + b.d[i];
  return r;
}
Jet operator*(const Jet& a, const Jet& b) {
  return {{a.d[0] * b.d[0], a.d[1] * b.d[0] + a.d[0] * b.d[1],
           a.d[2] * b.d[0] + 2 * a.d[1] * b.d[1] + a.d[0] * b.d[2],
           a.d[3] * b.d[0] + 3 * a.d[2] * b.d[1] + 3 * a.d[1] * b.d[2] + a.d[0] * b.d[3]}};
}
// f(a), from the first three derivatives of f.
Jet compose(const Jet& a, double f, double f1, double f2, double f3) {
  const double x = a.d[1], y = a.d[2], z = a.d[3];
  return {{f, f1 * x, f1 * y + f2 * x * x, f1 * z + 3 * f2 * x * y + f3 * x * x * x}};
}
Jet sin(const Jet& a) {
  const double s = std::sin(a.d[0]), c = std::cos(a.d[0]);
  return compose(a, s, c, -s, -c);
}
Jet cos(const Jet& a) {
  const double s = std::sin(a.d[0]), c = std::cos(a.d[0]);
  return compose(a, c, -s, -c, s);
}

// Shoulder yaw, shoulder pitch and elbow pitch of an arm. The twist is the linear velocity of the
// tool, then its angular velocity.
struct Arm {
  std::shared_ptr<int> calls = std::make_shared<int>(0);

  // Twist (order 1), its derivative (2) or its second derivative (3).
  Vector derivative(int order, const Vector& q, const Vector& qd, const Vector& qdd,
                    const Vector& qddd) const {
    ++*calls;
    Jet x[3], rate[3];
    for (int i = 0; i < 3; ++i) {
      x[i] = {{q[i], qd[i], qdd[i], qddd[i]}};
      rate[i] = {{qd[i], qdd[i], qddd[i], 0}};
    }
    const Jet upper{{0.6, 0, 0, 0}}, lower{{0.5, 0, 0, 0}}, minus{{-1, 0, 0, 0}};
    const Jet reach = upper * cos(x[1]) + lower * cos(x[1] + x[2]);
    const Jet position[3] = {cos(x[0]) * reach, sin(x[0]) * reach,
                             upper * sin(x[1]) + lower * sin(x[1] + x[2])};
    const Jet pitch = rate[1] + rate[2];
    const Jet angular[3] = {sin(x[0]) * pitch, minus * cos(x[0]) * pitch, rate[0]};
    Vector out(6);
    for (int i = 0; i < 3; ++i) {
      out[i] = position[i].d[order];
      out[3 + i] = angular[i].d[order - 1];
    }
    return out;
  }

  constraint::ToolVelocityNorm::Kinematics velocity() const {
    return [arm = *this](const Vector& q, const Vector& qd) {
      const Vector zero = Vector::Zero(3);
      return arm.derivative(1, q, qd, zero, zero);
    };
  }
  constraint::ToolAccelerationNorm::Kinematics acceleration() const {
    return [arm = *this](const Vector& q, const Vector& qd, const Vector& qdd) {
      return arm.derivative(2, q, qd, qdd, Vector::Zero(3));
    };
  }
  constraint::ToolJerkNorm::Kinematics jerk() const {
    return [arm = *this](const Vector& q, const Vector& qd, const Vector& qdd, const Vector& qddd) {
      return arm.derivative(3, q, qd, qdd, qddd);
    };
  }
};

// Curves only cover the exact constraint types, so these always call their functions.
struct DirectVelocityNorm : constraint::ToolVelocityNorm {
  using ToolVelocityNorm::ToolVelocityNorm;
};
struct DirectAccelerationNorm : constraint::ToolAccelerationNorm {
  using ToolAccelerationNorm::ToolAccelerationNorm;
};
struct DirectJerkNorm : constraint::ToolJerkNorm {
  using ToolJerkNorm::ToolJerkNorm;
};

using Axes = std::vector<Eigen::Index>;
const Axes kLinear{0, 1, 2}, kAngular{3, 4, 5};

template <typename VelocityNorm = constraint::ToolVelocityNorm,
          typename AccelerationNorm = constraint::ToolAccelerationNorm,
          typename JerkNorm = constraint::ToolJerkNorm, typename Limit>
LinearConstraintPtrs toolLimits(const Arm& arm, const Limit& v, const Limit& a, const Limit& j,
                                const Axes& axes = kLinear) {
  return {std::make_shared<VelocityNorm>(arm.velocity(), v, axes),
          std::make_shared<AccelerationNorm>(arm.acceleration(), a, axes),
          std::make_shared<JerkNorm>(arm.jerk(), j, axes)};
}

template <typename Limit>
LinearConstraintPtrs directToolLimits(const Arm& arm, const Limit& v, const Limit& a,
                                      const Limit& j, const Axes& axes = kLinear) {
  return toolLimits<DirectVelocityNorm, DirectAccelerationNorm, DirectJerkNorm>(arm, v, a, j, axes);
}

LinearConstraintPtrs jointLimits() {
  return {std::make_shared<constraint::JointVelocity>(Vector::Constant(3, 3.0)),
          std::make_shared<constraint::JointAcceleration>(Vector::Constant(3, 12.0)),
          std::make_shared<constraint::JointJerk>(Vector::Constant(3, 150.0))};
}

LinearConstraintPtrs operator+(LinearConstraintPtrs a, const LinearConstraintPtrs& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

Vectors waypoints(unsigned seed, int count = 5, double maxStep = 0.9) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> step(-maxStep, maxStep);
  Vectors w{(Vector(3) << 0.1, 0.5, -1.2).finished()};
  while (static_cast<int>(w.size()) < count) {
    Vector next = w.back();
    for (int i = 0; i < 3; ++i) next[i] += step(rng);
    w.push_back(next);
  }
  return w;
}

PiecewisePolyPathPtr spline(unsigned seed) {
  return PiecewisePolyPath::cubicSpline(waypoints(seed));
}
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

// Checks the norms of every ready curve against the kinematics functions for motions within the
// tool speed limit. Terms far above the limit can cancel, so the error is relative to their size.
void expectAccurate(const ToolCurves& curves, const PiecewisePolyPath& path, const Vector& grid) {
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> unit(0, 1);
  for (const ToolCurve* curve : curves.ready()) {
    for (int i = 0; i < 2000; ++i) {
      const Eigen::Index k = std::min<Eigen::Index>(
          static_cast<Eigen::Index>(unit(rng) * (grid.size() - 1)), grid.size() - 2);
      const double u = unit(rng) * (grid[k + 1] - grid[k]), s = grid[k] + u;
      const Vector q = path.evalSingle(s, 0), dq = path.evalSingle(s, 1),
                   ddq = path.evalSingle(s, 2), dddq = path.evalSingle(s, 3);
      const double tangent =
          curve->velocity()
              ? curve->velocity()->toolVelocity(q, dq).norm()
              : (curve->acceleration()
                     ? curve->acceleration()->toolAcceleration(q, Vector::Zero(3), dq).norm()
                     : curve->jerk()->toolJerk(q, Vector::Zero(3), Vector::Zero(3), dq).norm());
      if (tangent < 1e-3) continue;
      const double sd = std::min(
                       20.0, (curve->velocity() ? curve->velocity()->limitAt(s) : 0.8) / tangent),
                   sdd = 3 * (unit(rng) - 0.5), sddd = 30 * (unit(rng) - 0.5);
      const Vector qd = dq * sd, qdd = dq * sdd + ddq * sd * sd,
                   qddd = dq * sddd + 3 * ddq * sd * sdd + dddq * sd * sd * sd;
      ToolCurve::V3 tv, ta, tj;
      curve->values(k, u, sd, sdd, sddd, tv, ta, tj);
      const double norms[3] = {tv.norm(), ta.norm(), tj.norm()};
      if (curve->velocity()) {
        const double v = curve->velocity()->toolVelocity(q, qd).norm();
        EXPECT_NEAR(norms[ToolCurve::kVelocity], v, 1e-3 * v);
      }
      if (curve->acceleration()) {
        const auto& tool = *curve->acceleration();
        const double a = tool.toolAcceleration(q, qd, qdd).norm(),
                     size = std::abs(sdd) * tangent +
                            sd * sd * tool.toolAcceleration(q, dq, ddq).norm();
        EXPECT_NEAR(norms[ToolCurve::kAcceleration], a,
                    1e-3 * std::max(size, curve->acceleration()->limitAt(s)));
      }
      if (curve->jerk()) {
        const double j = curve->jerk()->toolJerk(q, qd, qdd, qddd).norm();
        const double d2Norm = curve->acceleration()
                                  ? curve->acceleration()->toolAcceleration(q, dq, ddq).norm()
                                  : curve->d2(k).norm();
        const double size = std::abs(sddd) * tangent + 3 * sd * std::abs(sdd) * d2Norm +
                            sd * sd * sd * curve->jerk()->toolJerk(q, dq, ddq, dddq).norm();
        EXPECT_NEAR(norms[ToolCurve::kJerk], j, 1e-3 * std::max(size, curve->jerk()->limitAt(s)));
      }
    }
  }
}

}  // namespace

TEST(ToolCurve, MatchesKinematicsFunctions) {
  const Arm arm;
  for (unsigned seed = 1; seed <= 6; ++seed) {
    for (const auto& path : {spline(seed), blend(seed)}) {
      const Vector grid = uniformGrid(*path, 40);
      const LinearConstraintPtrs all = toolLimits(arm, 0.8, 4.0, 60.0);
      // With all limits, without a jerk limit, and with only a speed limit.
      for (std::size_t count = 1; count <= 3; ++count) {
        const LinearConstraintPtrs limits(all.begin(),
                                          all.begin() + static_cast<std::ptrdiff_t>(count));
        const auto curves = ToolCurves::create(limits, *path);
        ASSERT_TRUE(curves);
        curves->setGrid(grid);
        ASSERT_EQ(curves->ready().size(), 1u);
        for (std::size_t c = 0; c < count; ++c) EXPECT_EQ(curves->find(c), curves->ready()[0]);
        expectAccurate(*curves, *path, grid);
      }
    }
  }
}

TEST(ToolCurve, RefiningTheGridOnlyEvaluatesNewIntervals) {
  const Arm arm;
  const auto path = spline(3);
  const LinearConstraintPtrs limits = toolLimits(arm, 0.8, 4.0, 60.0);
  const auto curves = ToolCurves::create(limits, *path);
  ASSERT_TRUE(curves);
  const Vector grid = uniformGrid(*path, 40);
  curves->setGrid(grid);
  *arm.calls = 0;
  curves->setGrid(grid);
  EXPECT_EQ(*arm.calls, 0);
  Vector finer(grid.size() + 1);
  finer << grid.head(11), 0.5 * (grid[10] + grid[11]), grid.tail(grid.size() - 11);
  curves->setGrid(finer);
  EXPECT_EQ(*arm.calls, 0);
  ASSERT_EQ(curves->ready().size(), 1u);
  expectAccurate(*curves, *path, finer);
  // Back to a coarser grid.
  curves->setGrid(grid);
  ASSERT_EQ(curves->ready().size(), 1u);
  expectAccurate(*curves, *path, grid);
}

TEST(ToolCurve, GroupsConstraintsByAxes) {
  const Arm arm;
  const auto path = spline(2);
  const LinearConstraintPtrs limits =
      jointLimits() + toolLimits(arm, 0.8, 4.0, 60.0, kLinear) +
      toolLimits(arm, 1.5, 10.0, 150.0, kAngular) +
      LinearConstraintPtrs{
          std::make_shared<constraint::ToolVelocityNorm>(arm.velocity(), 0.5, Axes{2})};
  const auto curves = ToolCurves::create(limits, *path);
  ASSERT_TRUE(curves);
  const Vector grid = uniformGrid(*path, 40);
  curves->setGrid(grid);
  EXPECT_EQ(curves->ready().size(), 3u);
  for (std::size_t c = 0; c < 3; ++c) EXPECT_EQ(curves->find(c), nullptr);
  for (std::size_t c = 3; c < limits.size(); ++c) ASSERT_NE(curves->find(c), nullptr);
  EXPECT_EQ(curves->find(3), curves->find(5));
  EXPECT_NE(curves->find(3), curves->find(6));
  EXPECT_EQ(curves->quantity(7), ToolCurve::kAcceleration);
  expectAccurate(*curves, *path, grid);
}

TEST(ToolCurve, FindsPlaneOfPlanarMotion) {
  const Arm arm;
  Vectors w = waypoints(4);
  for (Vector& q : w) q[0] = 0.3;  // no yaw: the tool stays in a vertical plane
  const auto path = PiecewisePolyPath::cubicSpline(w);
  const LinearConstraintPtrs limits = toolLimits(arm, 0.8, 4.0, 60.0);
  for (const auto& p : {path, spline(4)}) {
    const auto curves = ToolCurves::create(limits, *p);
    curves->setGrid(uniformGrid(*p, 40));
    ASSERT_EQ(curves->ready().size(), 1u);
    const Eigen::Vector3d normal = curves->ready()[0]->planeNormal(20);
    if (p == path)
      EXPECT_NEAR(std::abs(normal.dot(Eigen::Vector3d(std::sin(0.3), -std::cos(0.3), 0))), 1, 1e-9);
    else
      EXPECT_TRUE(normal.isZero(0));
  }
}

// Functions that do not describe the motion of one tool point in a fixed frame.
TEST(ToolCurve, RejectsInconsistentFunctions) {
  const Arm arm;
  const auto path = spline(5);
  const Vector zero = Vector::Zero(3);
  const auto velocity = arm.velocity();
  const auto acceleration = arm.acceleration();
  const auto jerk = arm.jerk();
  using Velocity = constraint::ToolVelocityNorm;
  using Acceleration = constraint::ToolAccelerationNorm;
  using Jerk = constraint::ToolJerkNorm;
  auto gravity = [=](const Vector& q, const Vector& qd, const Vector& qdd) {
    Vector a = acceleration(q, qd, qdd);
    a[2] += 9.81;
    return a;
  };
  auto otherPoint = [=](const Vector& q, const Vector& qd) {
    return Vector(1.1 * velocity(q, qd));
  };
  auto toolFrame = [=](const Vector& q, const Vector& qd) {
    const Eigen::Matrix3d R = Eigen::AngleAxisd(-q[0], Eigen::Vector3d::UnitZ()).toRotationMatrix();
    return Vector(R * velocity(q, qd).head<3>());
  };
  auto noCurvature = [=](const Vector& q, const Vector&, const Vector& qdd, const Vector& qddd) {
    return jerk(q, zero, qdd, qddd);
  };
  auto wrongSize = [](const Vector&, const Vector&) { return Vector(); };
  auto changingSize = [=](const Vector& q, const Vector& qd) {
    return Vector(velocity(q, qd).head(q[1] > 0.5 ? 3 : 2));
  };
  auto notFinite = [](const Vector&, const Vector&) {
    return Vector(Vector::Constant(3, std::nan("")));
  };
  auto acc = [&](constraint::ToolAccelerationNorm::Kinematics f) {
    return std::make_shared<Acceleration>(std::move(f), 4.0, kLinear);
  };
  auto vel = [&](constraint::ToolVelocityNorm::Kinematics f) {
    return std::make_shared<Velocity>(std::move(f), 0.8);
  };
  const std::vector<LinearConstraintPtrs> cases{
      {acc(gravity)},
      {vel(wrongSize)},
      {vel(changingSize)},
      {vel(notFinite)},
      {std::make_shared<Velocity>(otherPoint, 0.8, kLinear), acc(acceleration)},
      {std::make_shared<Velocity>(toolFrame, 0.8, kLinear), acc(acceleration)},
      {acc(acceleration), std::make_shared<Jerk>(noCurvature, 60.0, kLinear)},
      {std::make_shared<Velocity>(velocity, 0.8)},  // six components
  };
  for (std::size_t i = 0; i < cases.size(); ++i) {
    SCOPED_TRACE(i);
    const auto curves = ToolCurves::create(cases[i], *path);
    ASSERT_TRUE(curves);
    bool rejected = false;
    try {
      curves->setGrid(uniformGrid(*path, 40));
      rejected = curves->ready().empty();
    } catch (const std::invalid_argument&) {
      rejected = true;  // from the constraint itself
    }
    EXPECT_TRUE(rejected);
  }
  // A jerk-only constraint without acceleration is covered by ToolCurve via exact split.
  {
    const LinearConstraintPtrs jerkLimits{std::make_shared<Jerk>(jerk, 60.0, kLinear)};
    const auto jerkOnly = ToolCurves::create(jerkLimits, *path);
    ASSERT_TRUE(jerkOnly);
    const Vector grid = uniformGrid(*path, 40);
    jerkOnly->setGrid(grid);
    EXPECT_EQ(jerkOnly->ready().size(), 1u);
    expectAccurate(*jerkOnly, *path, grid);
    // A jerk callback missing curvature terms must be rejected at both coarse and fine grids.
    for (int n : {40, 2000}) {
      const LinearConstraintPtrs badLimits{std::make_shared<Jerk>(noCurvature, 60.0, kLinear)};
      const auto badJerk = ToolCurves::create(badLimits, *path);
      ASSERT_TRUE(badJerk);
      badJerk->setGrid(uniformGrid(*path, n));
      EXPECT_TRUE(badJerk->ready().empty());
    }
  }
  EXPECT_FALSE(ToolCurves::create(directToolLimits(arm, 0.8, 4.0, 60.0), *path));
  EXPECT_FALSE(ToolCurves::create(jointLimits(), *path));
}

TEST(ToolCurve, RejectedFunctionsStillLimitTheMotion) {
  const Arm arm;
  const auto acceleration = arm.acceleration();
  auto gravity = [=](const Vector& q, const Vector& qd, const Vector& qdd) {
    Vector a = acceleration(q, qd, qdd);
    a[2] += 1.5;
    return a;
  };
  const LinearConstraintPtrs limits =
      jointLimits() + LinearConstraintPtrs{std::make_shared<constraint::ToolAccelerationNorm>(
                          gravity, 5.0, kLinear)};
  const auto path = spline(1);
  expectValid(plan(path, limits, fastPlanOptions()), limits);
}

// Speed limits on another link (e.g. elbow) must not be combined with TCP acceleration/jerk limits.
TEST(ToolCurve, RejectsDifferentLinksWithJerk) {
  const Arm arm;
  auto elbowVelocity = [](const Vector& q, const Vector& qd) {
    const double s0 = std::sin(q[0]), c0 = std::cos(q[0]);
    const double s1 = std::sin(q[1]), c1 = std::cos(q[1]);
    const double r = 0.6 * c1, dr = -0.6 * s1 * qd[1];
    return (Vector(3) << dr * c0 - r * s0 * qd[0], dr * s0 + r * c0 * qd[0], 0.6 * c1 * qd[1])
        .finished();
  };
  const auto path = spline(2);
  const LinearConstraintPtrs elbowPlusTcp =
      jointLimits() +
      LinearConstraintPtrs{
          std::make_shared<constraint::ToolVelocityNorm>(elbowVelocity, 0.25),
          std::make_shared<constraint::ToolAccelerationNorm>(arm.acceleration(), 5.0, kLinear),
          std::make_shared<constraint::ToolJerkNorm>(arm.jerk(), 60.0, kLinear),
      };
  expectValid(plan(path, elbowPlusTcp, fastPlanOptions()), elbowPlusTcp);

  LinearConstraintPtrs bothLinks = elbowPlusTcp;
  bothLinks.push_back(std::make_shared<constraint::ToolVelocityNorm>(arm.velocity(), 0.5, kLinear));
  expectValid(plan(path, bothLinks, fastPlanOptions()), bothLinks);
}

// Degenerate tool frames (p'=p''=0 at a C2 transition into translation, or e1 turning onto the
// interval's reference axis in 3D) must still emit valid jerk constraints.
TEST(ToolCurve, HandlesDegenerateJerkFrames) {
  auto idVel = [](const Vector&, const Vector& qd) { return qd; };
  auto idAcc = [](const Vector&, const Vector&, const Vector& qdd) { return qdd; };
  auto idJerk = [](const Vector&, const Vector&, const Vector&, const Vector& qddd) {
    return qddd;
  };

  // Pure wrist rotation (q3 moves while TCP x,y,z stay stationary) transitioning C2 into translation.
  {
    auto tcpVel = [](const Vector&, const Vector& qd) { return Vector(qd.head<3>()); };
    auto tcpAcc = [](const Vector&, const Vector&, const Vector& qdd) {
      return Vector(qdd.head<3>());
    };
    auto tcpJerk = [](const Vector&, const Vector&, const Vector&, const Vector& qddd) {
      return Vector(qddd.head<3>());
    };
    Matrix c0 = Matrix::Zero(4, 4), c1 = Matrix::Zero(4, 4);
    c0(2, 3) = 1.0;  // q3 = s on [0, 1]
    c1(0, 0) = 1.0;  // x = (s - 1)^3 on [1, 2]: p'=0, p''=0, p'''=6 at s=1+
    c1(2, 3) = 1.0;
    c1(3, 3) = 1.0;
    const auto path =
        std::make_shared<PiecewisePolyPath>(Matrices{c0, c1}, std::vector<double>{0.0, 1.0, 2.0});
    const LinearConstraintPtrs limits{
        std::make_shared<constraint::JointVelocity>(Vector::Constant(4, 5.0)),
        std::make_shared<constraint::JointAcceleration>(Vector::Constant(4, 20.0)),
        std::make_shared<constraint::ToolVelocityNorm>(tcpVel, 5.0),
        std::make_shared<constraint::ToolAccelerationNorm>(tcpAcc, 20.0),
        std::make_shared<constraint::ToolJerkNorm>(tcpJerk, 5.0),
    };
    const PlanResult fast = plan(path, limits, fastPlanOptions());
    const PlanResult strict = plan(path, limits, strictPlanOptions());
    expectValid(fast, limits);
    ASSERT_TRUE(strict.ok());
    EXPECT_LT(fast.trajectory->duration(), 1.05 * strict.trajectory->duration());
  }

  // 3D C2 blend from XY approach into pure vertical +Z lift (e1 == Unit(2) where axis == 2).
  {
    Matrix c0(5, 3), c1 = Matrix::Zero(5, 3);
    c0.col(0) << 0.0, -10.0, 30.0, -30.0, 10.0;
    c0.col(1) << 20.0, -70.0, 90.0, -50.0, 10.0;
    c0.col(2) << 0.0, -0.05 / 3.0, 0.05, 0.0, -0.05 * 2.0 / 3.0;
    c1(3, 2) = 0.05;
    const auto path =
        std::make_shared<PiecewisePolyPath>(Matrices{c0, c1}, std::vector<double>{0.0, 1.0, 2.0});
    const LinearConstraintPtrs limits{
        std::make_shared<constraint::JointVelocity>(Vector::Constant(3, 50.0)),
        std::make_shared<constraint::JointAcceleration>(Vector::Constant(3, 200.0)),
        std::make_shared<constraint::ToolVelocityNorm>(idVel, 50.0),
        std::make_shared<constraint::ToolAccelerationNorm>(idAcc, 200.0),
        std::make_shared<constraint::ToolJerkNorm>(idJerk, 10.0),
    };
    const PlanResult fast = plan(path, limits, fastPlanOptions());
    const PlanResult strict = plan(path, limits, strictPlanOptions());
    expectValid(fast, limits);
    ASSERT_TRUE(strict.ok());
    EXPECT_LT(fast.trajectory->duration(), 1.05 * strict.trajectory->duration());
  }
}

TEST(ToolCurve, PlansMatchDirectEvaluation) {
  const Arm arm, directArm;
  const Vector knots = (Vector(4) << 0, 0.4, 0.6, 1).finished(),
               factors = (Vector(4) << 1, 0.4, 0.4, 1).finished();
  auto constant = [](double limit) -> constraint::ScalarLimitFn {
    return [limit](double) { return limit; };
  };
  struct Case {
    const char* name;
    std::function<LinearConstraintPtrs(bool direct)> limits;
  };
  auto limits = [&](bool direct, auto v, auto a, auto j, const Axes& axes) {
    return direct ? directToolLimits(directArm, v, a, j, axes) : toolLimits(arm, v, a, j, axes);
  };
  double end = 1;  // of the path
  auto varying = [&](double limit) {
    return constraint::scaledLimit(limit, Vector(end * knots), factors);
  };
  const double inf = std::numeric_limits<double>::infinity();
  const std::vector<Case> cases{
      {"constant", [&](bool d) { return limits(d, 0.7, 3.0, 40.0, kLinear); }},
      {"varying",
       [&](bool d) { return limits(d, varying(0.9), varying(4.0), varying(60.0), kLinear); }},
      {"step",
       [&](bool d) {
         const double at = 0.5 * end;
         auto step = [at](double s) { return s < at ? 0.9 : 0.4; };
         return limits(d, constraint::ScalarLimitFn(step), constant(4.0), constant(60.0), kLinear);
       }},
      {"angular", [&](bool d) { return limits(d, 1.0, 6.0, 90.0, kAngular); }},
      {"both",
       [&](bool d) {
         return limits(d, 0.8, 4.0, 60.0, kLinear) + limits(d, 1.2, 8.0, 120.0, kAngular);
       }},
      {"plane", [&](bool d) { return limits(d, 0.6, 3.0, 40.0, Axes{0, 1}); }},
      {"vertical", [&](bool d) { return limits(d, 0.4, 2.0, 30.0, Axes{2}); }},
      {"unlimited acceleration", [&](bool d) { return limits(d, 0.7, inf, 40.0, kLinear); }},
  };
  for (const Case& test : cases) {
    SCOPED_TRACE(test.name);
    double total = 0, directTotal = 0;
    *arm.calls = *directArm.calls = 0;
    for (unsigned seed = 1; seed <= 4; ++seed) {
      for (const auto& path : {spline(seed), blend(seed)}) {
        SCOPED_TRACE(seed);
        end = path->pathInterval()[1];
        const LinearConstraintPtrs curve = jointLimits() + test.limits(false),
                                   direct = jointLimits() + test.limits(true);
        const PlanResult a = plan(path, curve, fastPlanOptions());
        const PlanResult b = plan(path, direct, fastPlanOptions());
        ASSERT_TRUE(a.ok() && b.ok()) << a.data.message << b.data.message;
        const bool isStep = std::string(test.name) == "step";
        EXPECT_LT(a.trajectory->duration(), (isStep ? 1.025 : 1.02) * b.trajectory->duration());
        total += a.trajectory->duration();
        directTotal += b.trajectory->duration();
        const int calls = *arm.calls;
        expectValid(a, curve);
        *arm.calls = calls;
      }
    }
    const bool isStep = std::string(test.name) == "step";
    EXPECT_LT(total, (isStep ? 1.01 : 1.002) * directTotal);
    EXPECT_LT(5 * *arm.calls, *directArm.calls);
  }
}

TEST(ToolCurve, StrictOptionsCallTheFunctions) {
  const Arm arm, directArm;
  const auto path = spline(2);
  const PlanResult a =
      plan(path, jointLimits() + toolLimits(arm, 0.7, 3.0, 40.0), strictPlanOptions());
  const PlanResult b =
      plan(path, jointLimits() + directToolLimits(directArm, 0.7, 3.0, 40.0), strictPlanOptions());
  ASSERT_TRUE(a.ok() && b.ok());
  EXPECT_EQ(*arm.calls, *directArm.calls);
  EXPECT_TRUE(isNear(a.data.gridpoints, b.data.gridpoints));
  EXPECT_TRUE(isNear(a.data.path_velocities_squared, b.data.path_velocities_squared, 1e-9));
}

TEST(ToolCurve, StopAtFirstValidGivesValidMotions) {
  const Arm arm;
  const PlanOptions full = fastPlanOptions();
  EXPECT_FALSE(full.toppra3.stop_at_first_valid);
  PlanOptions first = full;
  first.toppra3.stop_at_first_valid = true;
  double total = 0, firstTotal = 0;
  for (unsigned seed = 1; seed <= 8; ++seed) {
    SCOPED_TRACE(seed);
    for (const auto& path : {spline(seed), blend(seed)}) {
      for (const LinearConstraintPtrs& limits :
           {jointLimits(), jointLimits() + toolLimits(arm, 0.7, 3.0, 40.0)}) {
        const PlanResult a = plan(path, limits, full), b = plan(path, limits, first);
        expectValid(a, limits);
        expectValid(b, limits);
        ASSERT_TRUE(a.ok() && b.ok());
        EXPECT_LT(b.trajectory->duration(), 1.15 * a.trajectory->duration());
        total += a.trajectory->duration();
        firstTotal += b.trajectory->duration();
      }
    }
  }
  EXPECT_GE(firstTotal, total);
  EXPECT_LT(firstTotal, 1.03 * total);
}

TEST(ToolCurve, RepeatedSolvesAgree) {
  const Arm arm;
  const auto path = blend(6);
  algorithm::TOPPRA3 solver(path, jointLimits() + toolLimits(arm, 0.7, 3.0, 40.0),
                            fastPlanOptions());
  ASSERT_EQ(solver.computePathParameterization(), ReturnCode::OK);
  const double duration = solver.makeParameterizer()->duration();
  *arm.calls = 0;
  ASSERT_EQ(solver.computePathParameterization(), ReturnCode::OK);
  EXPECT_NEAR(solver.makeParameterizer()->duration(), duration, 1e-3 * duration);
  EXPECT_LT(*arm.calls, 1000);
}

// A step limit that is too tight leaves the linear program without a solution. The solver then
// recovers with much larger programs, which made long paths slower than direct evaluation.
TEST(ToolCurve, LongPathsNeedNoFallbackPrograms) {
  const Arm arm;
  PlanOptions options = fastPlanOptions();
  options.enforcement.enabled = false;
  options.enforcement.grid_refinements = 0;
  for (unsigned seed = 1; seed <= 12; ++seed) {
    SCOPED_TRACE(seed);
    const auto path = PiecewisePolyPath::cubicSpline(waypoints(seed, 40, 0.5), {});
    int programs = 0, failed = 0;
    setLogHandler(
        [&](LogLevel, const std::string& message) {
          programs += message.find("lp its") != std::string::npos;
          failed += message.find("BandedLP failed") != std::string::npos;
        },
        LogLevel::Debug);
    const PlanResult result = plan(path, jointLimits() + toolLimits(arm, 1.0, 6.0, 25.0), options);
    setLogHandler(LogHandler());
    EXPECT_TRUE(result.ok());
    EXPECT_GT(programs, 0);
    EXPECT_EQ(failed, 0);
  }
}

// The first jerk-limited motion can exceed the torque limits by a few percent while being faster
// than any motion within them. The solver kept it instead of the first motion within the limits,
// and then needed many small steps.
TEST(ToolCurve, LeavesProfilesThatViolateTorqueLimits) {
  const Arm arm;
  auto torque = [](const Vector& q, const Vector&, const Vector& qdd) {
    const double elbow = 15 * std::cos(q[1] + q[2]);
    return Vector(2 * qdd + Eigen::Vector3d(0, 40 * std::cos(q[1]) + elbow, elbow));
  };
  LinearConstraintPtrs limits = jointLimits() + toolLimits(arm, 1.0, 6.0, 25.0);
  limits.push_back(std::make_shared<constraint::JointTorque>(
      torque, Vector(Eigen::Vector3d(31.5, 57.75, 15.75))));
  PlanOptions options = fastPlanOptions();
  options.enforcement.enabled = false;
  options.enforcement.grid_refinements = 0;
  int programs = 0;
  setLogHandler(
      [&](LogLevel, const std::string& message) {
        programs += message.find("lp its") != std::string::npos;
      },
      LogLevel::Debug);
  const PlanResult result =
      plan(PiecewisePolyPath::cubicSpline(waypoints(27, 3), {}), limits, options);
  setLogHandler(LogHandler());
  EXPECT_TRUE(result.ok());
  EXPECT_GT(programs, 0);
  EXPECT_LE(programs, 8);
}

namespace {
struct DirectToolVelocity : constraint::ToolVelocity {
  using ToolVelocity::ToolVelocity;
};
struct DirectToolAcceleration : constraint::ToolAcceleration {
  using ToolAcceleration::ToolAcceleration;
};
struct DirectToolJerk : constraint::ToolJerk {
  using ToolJerk::ToolJerk;
};
}  // namespace

TEST(ToolCurve, ComponentwiseMatchesDirectEvaluation) {
  const Arm arm, directArm;
  const Vector vLo = (Vector(3) << -0.6, -0.8, -0.7).finished(),
               vHi = (Vector(3) << 0.8, 0.6, 0.9).finished();
  const Vector aLo = (Vector(3) << -3.5, -4.0, -3.0).finished(),
               aHi = (Vector(3) << 4.0, 3.5, 4.5).finished();
  const Vector jLo = (Vector(3) << -45.0, -50.0, -40.0).finished(),
               jHi = (Vector(3) << 50.0, 45.0, 55.0).finished();
  const Vector pos = (Vector(4) << 0.0, 0.5, 0.5, 1.0).finished();
  const Vector fac = (Vector(4) << 0.5, 0.5, 1.0, 1.0).finished();
  for (bool stepped : {false, true}) {
    auto lim = [&](const Vector& lo, const Vector& hi) {
      return stepped ? constraint::Limits(lo, hi).scaled(pos, fac) : constraint::Limits(lo, hi);
    };
    const LinearConstraintPtrs fastLimits =
        jointLimits() +
        LinearConstraintPtrs{
            std::make_shared<constraint::ToolVelocity>(arm.velocity(), lim(vLo, vHi), kLinear),
            std::make_shared<constraint::ToolAcceleration>(arm.acceleration(), lim(aLo, aHi),
                                                           kLinear),
            std::make_shared<constraint::ToolJerk>(arm.jerk(), lim(jLo, jHi), kLinear)};
    const LinearConstraintPtrs directLimits =
        jointLimits() +
        LinearConstraintPtrs{
            std::make_shared<DirectToolVelocity>(directArm.velocity(), lim(vLo, vHi), kLinear),
            std::make_shared<DirectToolAcceleration>(directArm.acceleration(), lim(aLo, aHi),
                                                     kLinear),
            std::make_shared<DirectToolJerk>(directArm.jerk(), lim(jLo, jHi), kLinear)};
    for (const auto& path : {spline(3), blend(4)}) {
      *arm.calls = *directArm.calls = 0;
      const PlanResult fast = plan(path, fastLimits, fastPlanOptions());
      const PlanResult direct = plan(path, directLimits, fastPlanOptions());
      expectValid(fast, directLimits);
      expectValid(direct, directLimits);
      EXPECT_NEAR(fast.trajectory->duration(), direct.trajectory->duration(),
                  0.015 * direct.trajectory->duration());
      EXPECT_LT(*arm.calls, *directArm.calls / 2);
    }
  }
}

TEST(ToolCurve, SharesCurveBetweenNormAndComponentwise) {
  const Arm arm, directArm;
  const auto path = spline(5);
  const LinearConstraintPtrs box{
      std::make_shared<constraint::ToolVelocity>(arm.velocity(), Vector::Constant(3, 0.7), kLinear),
      std::make_shared<constraint::ToolAcceleration>(arm.acceleration(), Vector::Constant(3, 3.2),
                                                     kLinear),
      std::make_shared<constraint::ToolJerk>(arm.jerk(), Vector::Constant(3, 40.0), kLinear)};
  const LinearConstraintPtrs combined = toolLimits(arm, 0.9, 4.0, 50.0, kLinear) + box;
  const auto curves = ToolCurves::create(combined, *path);
  ASSERT_TRUE(curves);
  curves->setGrid(uniformGrid(*path, 40));
  ASSERT_EQ(curves->ready().size(), 1u);
  for (std::size_t c = 0; c < combined.size(); ++c) EXPECT_EQ(curves->find(c), curves->ready()[0]);

  const LinearConstraintPtrs direct =
      jointLimits() + directToolLimits(directArm, 0.9, 4.0, 50.0, kLinear) +
      LinearConstraintPtrs{
          std::make_shared<DirectToolVelocity>(directArm.velocity(), Vector::Constant(3, 0.7),
                                               kLinear),
          std::make_shared<DirectToolAcceleration>(directArm.acceleration(),
                                                   Vector::Constant(3, 3.2), kLinear),
          std::make_shared<DirectToolJerk>(directArm.jerk(), Vector::Constant(3, 40.0), kLinear)};
  *arm.calls = *directArm.calls = 0;
  const PlanResult fast = plan(path, jointLimits() + combined, fastPlanOptions());
  const PlanResult ref = plan(path, direct, fastPlanOptions());
  expectValid(fast, direct);
  expectValid(ref, direct);
  EXPECT_NEAR(fast.trajectory->duration(), ref.trajectory->duration(),
              0.015 * ref.trajectory->duration());
  EXPECT_LT(*arm.calls, *directArm.calls / 3);
}

TEST(ToolCurve, RejectsMismatchedNormAndComponentwise) {
  const Arm arm;
  const auto path = spline(2);
  auto doubledAcc = [fn = arm.acceleration()](const Vector& q, const Vector& qd,
                                              const Vector& qdd) {
    return Vector(2.0 * fn(q, qd, qdd));
  };
  const LinearConstraintPtrs mixed =
      toolLimits(arm, 1.0, 5.0, 50.0, kLinear) +
      LinearConstraintPtrs{std::make_shared<constraint::ToolAcceleration>(
          doubledAcc, Vector::Constant(3, 4.0), kLinear)};
  const auto curves = ToolCurves::create(mixed, *path);
  ASSERT_TRUE(curves);
  curves->setGrid(uniformGrid(*path, 30));
  EXPECT_TRUE(curves->ready().empty());
  const PlanResult result = plan(path, jointLimits() + mixed, fastPlanOptions());
  expectValid(result, jointLimits() + mixed);
}

TEST(ToolCurve, SkipsComponentwiseWithMoreThanThreeAxes) {
  const Arm arm;
  const auto path = spline(2);
  const LinearConstraintPtrs fullTwist{
      std::make_shared<constraint::ToolVelocity>(arm.velocity(), Vector::Constant(6, 1.5)),
      std::make_shared<constraint::ToolAcceleration>(arm.acceleration(), Vector::Constant(6, 8.0))};
  EXPECT_EQ(ToolCurves::create(fullTwist, *path), nullptr);
  const PlanResult result = plan(path, jointLimits() + fullTwist, fastPlanOptions());
  expectValid(result, jointLimits() + fullTwist);
}

TEST(ToolCurve, ComponentwiseOneSidedZeroAndInfiniteBounds) {
  auto v3 = [](double x, double y, double z) { return Vector((Vector(3) << x, y, z).finished()); };
  auto vel = [](const Vector&, const Vector& dq) { return dq; };
  auto acc = [](const Vector&, const Vector&, const Vector& ddq) { return ddq; };
  auto jrk = [](const Vector&, const Vector&, const Vector&, const Vector& dddq) { return dddq; };
  const Vector vLo = v3(-0.5, -1.0, -1.0), vHi = v3(1.0, 1.0, 1.0);
  // One-sided zero lower bound a_y >= 0 on the first half of the path (where y accelerates in +y),
  // and symmetric bounds on the second half; plus one-sided infinite jerk bounds.
  auto accLim = constraint::Limits(3, [=](value_type s) -> std::pair<Vector, Vector> {
    return {s >= 0.1 && s < 0.3 ? v3(-4.0, 0.0, -4.0) : v3(-4.0, -4.0, -4.0), v3(4.0, 4.0, 4.0)};
  });
  const Vector jLo = v3(-infty, -30.0, -30.0), jHi = v3(30.0, 30.0, infty);
  const auto path = PiecewisePolyPath::cubicSpline(
      {v3(0.0, 0.0, 0.0), v3(0.5, 0.05, 0.1), v3(1.0, 0.20, 0.2)}, Vector::LinSpaced(3, 0.0, 1.0));
  const LinearConstraintPtrs fastLimits =
      jointLimits() +
      LinearConstraintPtrs{
          std::make_shared<constraint::ToolVelocity>(vel, constraint::Limits(vLo, vHi)),
          std::make_shared<constraint::ToolAcceleration>(acc, accLim),
          std::make_shared<constraint::ToolJerk>(jrk, constraint::Limits(jLo, jHi))};
  const LinearConstraintPtrs directLimits =
      jointLimits() +
      LinearConstraintPtrs{std::make_shared<DirectToolVelocity>(vel, constraint::Limits(vLo, vHi)),
                           std::make_shared<DirectToolAcceleration>(acc, accLim),
                           std::make_shared<DirectToolJerk>(jrk, constraint::Limits(jLo, jHi))};
  const PlanResult fast = plan(path, fastLimits, fastPlanOptions());
  const PlanResult direct = plan(path, directLimits, fastPlanOptions());
  EXPECT_TRUE(fast.ok()) << fast.data.message;
  EXPECT_TRUE(direct.ok()) << direct.data.message;
  if (!fast.ok() || !direct.ok()) return;
  expectValid(fast, directLimits);
  expectValid(direct, directLimits);
  EXPECT_NEAR(fast.trajectory->duration(), direct.trajectory->duration(),
              0.02 * direct.trajectory->duration());
}

TEST(ToolCurve, PlanarXZToolJerkNormStaysConstrained) {
  auto v3 = [](double x, double y, double z) { return Vector((Vector(3) << x, y, z).finished()); };
  // Planar path in the XZ plane (y == 0, plane normal = +e_y). When tool jerk W aligns with e_z
  // (centripetal jerk), rotating as a 3D frame puts unitOrthogonal(e_z) = e_y into frame.row(1),
  // leaving the in-plane x component unconstrained by unitPolygon2D().
  const auto path =
      PiecewisePolyPath::cubicSpline({v3(0.0, 0.0, 0.0), v3(0.5, 0.0, 0.0), v3(0.8, 0.0, 0.3),
                                      v3(0.5, 0.0, 0.6), v3(0.0, 0.0, 0.6)},
                                     Vector::LinSpaced(5, 0.0, 1.0));
  auto vel = [](const Vector&, const Vector& dq) { return dq; };
  auto acc = [](const Vector&, const Vector&, const Vector& ddq) { return ddq; };
  auto jrk = [](const Vector&, const Vector&, const Vector&, const Vector& dddq) { return dddq; };
  const LinearConstraintPtrs limits =
      jointLimits() +
      LinearConstraintPtrs{std::make_shared<constraint::ToolVelocityNorm>(vel, 1.0),
                           std::make_shared<constraint::ToolAccelerationNorm>(acc, 3.0),
                           std::make_shared<constraint::ToolJerkNorm>(jrk, 15.0)};
  PlanOptions opts = fastPlanOptions();
  opts.enforcement.enabled = false;
  opts.enforcement.grid_refinements = 0;
  const PlanResult result = plan(path, limits, opts);
  ASSERT_TRUE(result.ok()) << result.data.message;
  const Vector t = Vector::LinSpaced(2001, 0, result.trajectory->duration());
  const Vectors qddd = result.trajectory->eval(t, 3);
  double maxJerk = 0;
  for (const Vector& j : qddd) maxJerk = std::max(maxJerk, j.norm());
  EXPECT_LE(maxJerk, 15.0 * 1.05);
}

TEST(ToolCurve, SeparatesLinearNormAndAngularBoxWithEmptyAxes) {
  const Arm arm, directArm;
  const auto path = spline(4);
  auto linVel = [fn = arm.velocity()](const Vector& q, const Vector& qd) -> Vector {
    return fn(q, qd).head<3>();
  };
  auto linAcc = [fn = arm.acceleration()](const Vector& q, const Vector& qd,
                                          const Vector& qdd) -> Vector {
    return fn(q, qd, qdd).head<3>();
  };
  auto linJrk = [fn = arm.jerk()](const Vector& q, const Vector& qd, const Vector& qdd,
                                  const Vector& qddd) -> Vector {
    return fn(q, qd, qdd, qddd).head<3>();
  };
  auto angVel = [fn = arm.velocity()](const Vector& q, const Vector& qd) -> Vector {
    return fn(q, qd).tail<3>();
  };
  auto angAcc = [fn = arm.acceleration()](const Vector& q, const Vector& qd,
                                          const Vector& qdd) -> Vector {
    return fn(q, qd, qdd).tail<3>();
  };
  auto angJrk = [fn = arm.jerk()](const Vector& q, const Vector& qd, const Vector& qdd,
                                  const Vector& qddd) -> Vector {
    return fn(q, qd, qdd, qddd).tail<3>();
  };
  const LinearConstraintPtrs combined{
      std::make_shared<constraint::ToolVelocityNorm>(linVel, 0.9),
      std::make_shared<constraint::ToolAccelerationNorm>(linAcc, 4.0),
      std::make_shared<constraint::ToolJerkNorm>(linJrk, 50.0),
      std::make_shared<constraint::ToolVelocity>(angVel, Vector::Constant(3, 1.5)),
      std::make_shared<constraint::ToolAcceleration>(angAcc, Vector::Constant(3, 6.0)),
      std::make_shared<constraint::ToolJerk>(angJrk, Vector::Constant(3, 60.0))};
  const auto curves = ToolCurves::create(combined, *path);
  ASSERT_TRUE(curves);
  curves->setGrid(uniformGrid(*path, 40));
  ASSERT_EQ(curves->ready().size(), 2u);
  EXPECT_NE(curves->find(0), nullptr);
  EXPECT_NE(curves->find(3), nullptr);
  EXPECT_NE(curves->find(0), curves->find(3));
  for (std::size_t c = 0; c < 3; ++c) EXPECT_EQ(curves->find(c), curves->find(0));
  for (std::size_t c = 3; c < 6; ++c) EXPECT_EQ(curves->find(c), curves->find(3));

  const LinearConstraintPtrs fastLimits = jointLimits() + combined;
  const LinearConstraintPtrs directLimits =
      jointLimits() +
      LinearConstraintPtrs{
          std::make_shared<DirectVelocityNorm>(
              [fn = directArm.velocity()](const Vector& q, const Vector& qd) -> Vector {
                return fn(q, qd).head<3>();
              },
              0.9),
          std::make_shared<DirectAccelerationNorm>(
              [fn = directArm.acceleration()](const Vector& q, const Vector& qd, const Vector& qdd)
                  -> Vector { return fn(q, qd, qdd).head<3>(); },
              4.0),
          std::make_shared<DirectJerkNorm>(
              [fn = directArm.jerk()](const Vector& q, const Vector& qd, const Vector& qdd,
                                      const Vector& qddd) -> Vector {
                return fn(q, qd, qdd, qddd).head<3>();
              },
              50.0),
          std::make_shared<DirectToolVelocity>(
              [fn = directArm.velocity()](const Vector& q, const Vector& qd) -> Vector {
                return fn(q, qd).tail<3>();
              },
              Vector::Constant(3, 1.5)),
          std::make_shared<DirectToolAcceleration>(
              [fn = directArm.acceleration()](const Vector& q, const Vector& qd, const Vector& qdd)
                  -> Vector { return fn(q, qd, qdd).tail<3>(); },
              Vector::Constant(3, 6.0)),
          std::make_shared<DirectToolJerk>(
              [fn = directArm.jerk()](const Vector& q, const Vector& qd, const Vector& qdd,
                                      const Vector& qddd) -> Vector {
                return fn(q, qd, qdd, qddd).tail<3>();
              },
              Vector::Constant(3, 60.0))};
  const PlanResult fast = plan(path, fastLimits, fastPlanOptions());
  const PlanResult direct = plan(path, directLimits, fastPlanOptions());
  ASSERT_TRUE(fast.ok()) << fast.data.message;
  ASSERT_TRUE(direct.ok()) << direct.data.message;
  expectValid(fast, directLimits);
  expectValid(direct, directLimits);
  EXPECT_NEAR(fast.trajectory->duration(), direct.trajectory->duration(),
              0.015 * direct.trajectory->duration());
}

TEST(ToolCurve, Invalid4DNormDoesNotPoisonValid3DCurve) {
  auto v3 = [](double x, double y, double z) { return Vector((Vector(3) << x, y, z).finished()); };
  const auto path = PiecewisePolyPath::cubicSpline(
      {v3(0, 0, 0), v3(0.4, 0.2, 0.1), v3(0.8, -0.1, 0.5), v3(1.2, 0.3, 0.4)},
      Vector::LinSpaced(4, 0, 1));
  auto vel4d = [](const Vector&, const Vector& dq) {
    Vector out(4);
    out << dq[0], dq[1], dq[2], dq[0] + dq[1];
    return out;
  };
  auto acc3d = [](const Vector&, const Vector&, const Vector& ddq) { return ddq; };
  const LinearConstraintPtrs cs{
      std::make_shared<constraint::ToolVelocityNorm>(vel4d, 2.0),
      std::make_shared<constraint::ToolAccelerationNorm>(acc3d, 5.0),
  };
  const auto curves = ToolCurves::create(cs, *path);
  ASSERT_TRUE(curves);
  curves->setGrid(uniformGrid(*path, 20));
  EXPECT_EQ(curves->find(0), nullptr);
  ASSERT_NE(curves->find(1), nullptr);
  EXPECT_EQ(curves->ready().size(), 1u);
}

TEST(ToolCurve, SeparatesEmptyAxesMapsMatchingAtOnePoint) {
  auto v3 = [](double x, double y, double z) { return Vector((Vector(3) << x, y, z).finished()); };
  const auto path = PiecewisePolyPath::cubicSpline(
      {v3(0, 0, 0), v3(0.3, 0.5, 0.2), v3(0.8, 0.1, 0.7), v3(1.1, 0.6, 0.3)},
      Vector::LinSpaced(4, 0, 1));
  const Vector qMid = path->evalSingle(0.5, 0);
  auto velA = [](const Vector&, const Vector& dq) { return dq; };
  auto accB = [qMid](const Vector& q, const Vector& dq, const Vector& ddq) {
    const Vector d = q - qMid;
    return Vector(ddq.array() + d.array() * ddq.array() + dq.array() * dq.array());
  };
  const LinearConstraintPtrs cs{
      std::make_shared<constraint::ToolVelocityNorm>(velA, 1.5),
      std::make_shared<constraint::ToolAcceleration>(accB, Vector::Constant(3, 5.0)),
  };
  const auto curves = ToolCurves::create(cs, *path);
  ASSERT_TRUE(curves);
  curves->setGrid(uniformGrid(*path, 20));
  ASSERT_EQ(curves->ready().size(), 2u);
  EXPECT_NE(curves->find(0), nullptr);
  EXPECT_NE(curves->find(1), nullptr);
  EXPECT_NE(curves->find(0), curves->find(1));
}

TEST(ToolCurve, SeparatesEmptyAxesMapsWhenSampleFractionsStationary) {
  auto v3 = [](double x, double y, double z) { return Vector((Vector(3) << x, y, z).finished()); };
  const std::vector<value_type> breaks = {0.0, 0.25, 0.5, 0.75, 1.0};
  const Vectors wps = {v3(0, 0, 0), v3(0.4, 0.1, 0.2), v3(0.1, 0.5, 0.3), v3(0.6, 0.2, 0.7),
                       v3(1.0, 0.8, 0.4)};
  Matrices coefs;
  for (int i = 0; i < 4; ++i) {
    const double h = 0.25;
    const Vector dp = wps[i + 1] - wps[i];
    Matrix C(4, 3);
    C.row(0) = (-2.0 / (h * h * h)) * dp.transpose();
    C.row(1) = (3.0 / (h * h)) * dp.transpose();
    C.row(2).setZero();
    C.row(3) = wps[i].transpose();
    coefs.push_back(C);
  }
  const auto path = std::make_shared<PiecewisePolyPath>(coefs, breaks);
  auto velA = [](const Vector&, const Vector& dq) { return dq; };
  auto accB = [](const Vector&, const Vector&, const Vector& ddq) {
    return Vector((Vector(3) << ddq[1], -ddq[0], 2.0 * ddq[2]).finished());
  };
  const LinearConstraintPtrs cs{
      std::make_shared<constraint::ToolVelocityNorm>(velA, 1.5),
      std::make_shared<constraint::ToolAcceleration>(accB, Vector::Constant(3, 5.0)),
  };
  const auto curves = ToolCurves::create(cs, *path);
  ASSERT_TRUE(curves);
  curves->setGrid(uniformGrid(*path, 20));
  ASSERT_EQ(curves->ready().size(), 2u);
  EXPECT_NE(curves->find(0), nullptr);
  EXPECT_NE(curves->find(1), nullptr);
  EXPECT_NE(curves->find(0), curves->find(1));
}

TEST(ToolCurve, JerkOnlyPlansMatchDirectEvaluation) {
  const Arm arm, directArm;
  for (const auto& path : {spline(2), blend(3)}) {
    const LinearConstraintPtrs fastLimits{
        std::make_shared<constraint::JointVelocity>(Vector::Constant(3, 2.5)),
        std::make_shared<constraint::ToolJerkNorm>(arm.jerk(), 45.0, kLinear),
        std::make_shared<constraint::ToolJerk>(
            [fn = arm.jerk()](const Vector& q, const Vector& qd, const Vector& qdd,
                              const Vector& qddd) -> Vector {
              return fn(q, qd, qdd, qddd).head<3>();
            },
            Vector::Constant(3, 35.0), kLinear),
    };
    const LinearConstraintPtrs directLimits{
        std::make_shared<constraint::JointVelocity>(Vector::Constant(3, 2.5)),
        std::make_shared<DirectJerkNorm>(directArm.jerk(), 45.0, kLinear),
        std::make_shared<DirectToolJerk>(
            [fn = directArm.jerk()](const Vector& q, const Vector& qd, const Vector& qdd,
                                    const Vector& qddd) -> Vector {
              return fn(q, qd, qdd, qddd).head<3>();
            },
            Vector::Constant(3, 35.0), kLinear),
    };
    *arm.calls = *directArm.calls = 0;
    const PlanResult fast = plan(path, fastLimits, fastPlanOptions());
    const int fastCalls = *arm.calls;
    const PlanResult direct = plan(path, directLimits, fastPlanOptions());
    ASSERT_TRUE(fast.ok()) << fast.data.message;
    ASSERT_TRUE(direct.ok()) << direct.data.message;
    expectValid(fast, directLimits);
    EXPECT_LT(fastCalls, *directArm.calls / 3);
    EXPECT_NEAR(fast.trajectory->duration(), direct.trajectory->duration(),
                0.02 * direct.trajectory->duration());
  }
}

TEST(ToolCurve, NonUniformSplineBuildsToolCurve) {
  const Arm arm;
  const Vectors wps = waypoints(7, 41, 0.8);
  const int segments = static_cast<int>(wps.size()) - 1;
  Vector knots(segments + 1);
  knots[0] = 0.0;
  for (int i = 1; i <= segments; ++i) knots[i] = knots[i - 1] + ((i % 2 == 0) ? 0.3 : 2.2);
  knots /= knots[segments];
  const auto path = PiecewisePolyPath::cubicSpline(wps, knots);
  const LinearConstraintPtrs cs{
      std::make_shared<constraint::ToolAccelerationNorm>(arm.acceleration(), 5.0, kLinear),
      std::make_shared<constraint::ToolJerkNorm>(arm.jerk(), 50.0, kLinear),
  };
  const auto curves = ToolCurves::create(cs, *path);
  ASSERT_TRUE(curves);
  curves->setGrid(uniformGrid(*path, 80));
  ASSERT_EQ(curves->ready().size(), 1u);
}
