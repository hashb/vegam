// Tests of the tool (Cartesian) velocity and acceleration constraints.
#include <gtest/gtest.h>

#include <iostream>

#include <vegam/all.hpp>

#include "limit_ratio_helpers.hpp"

#include "test_options.hpp"
#include "test_random.hpp"

#include "constraint/batch_scale.hpp"
#include "constraint/raw_params.hpp"

using namespace vegam;

namespace {

GeometricPathPtr randomPath(int dof, int nwp, unsigned seed) {
  const Vectors w = vegam_test::randomWaypoints(nwp, dof, seed);
  return PiecewisePolyPath::cubicSpline(w, Vector::LinSpaced(nwp, 0, 1),
                                        {BoundaryCond::Clamped, BoundaryCond::Clamped});
}

// Planar 2R arm with link lengths l1, l2: tip position, velocity and
// acceleration in the plane (axis 0 = x, axis 1 = y).
struct Planar2R {
  double l1 = 1.0, l2 = 0.7;

  Eigen::Matrix2d jacobian(const Vector& q) const {
    const double s1 = std::sin(q[0]), c1 = std::cos(q[0]);
    const double s12 = std::sin(q[0] + q[1]), c12 = std::cos(q[0] + q[1]);
    Eigen::Matrix2d J;
    J << -l1 * s1 - l2 * s12, -l2 * s12, l1 * c1 + l2 * c12, l2 * c12;
    return J;
  }
  Vector velocity(const Vector& q, const Vector& qd) const { return jacobian(q) * qd; }
  Vector acceleration(const Vector& q, const Vector& qd, const Vector& qdd) const {
    const double c1 = std::cos(q[0]), s1 = std::sin(q[0]);
    const double c12 = std::cos(q[0] + q[1]), s12 = std::sin(q[0] + q[1]);
    const double w1 = qd[0], w12 = qd[0] + qd[1];
    Vector centripetal(2);
    centripetal << -l1 * c1 * w1 * w1 - l2 * c12 * w12 * w12,
        -l1 * s1 * w1 * w1 - l2 * s12 * w12 * w12;
    return jacobian(q) * qdd + centripetal;
  }
  Vector jerk(const Vector& q, const Vector& qd, const Vector& qdd, const Vector& qddd) const {
    const double c1 = std::cos(q[0]), s1 = std::sin(q[0]);
    const double c12 = std::cos(q[0] + q[1]), s12 = std::sin(q[0] + q[1]);
    const double w1 = qd[0], w12 = qd[0] + qd[1];
    const double a1 = qdd[0], a12 = qdd[0] + qdd[1];
    const double j1 = qddd[0], j12 = qddd[0] + qddd[1];
    Vector out(2);
    out[0] = -l1 * (s1 * j1 + 3 * c1 * w1 * a1 - s1 * w1 * w1 * w1) -
             l2 * (s12 * j12 + 3 * c12 * w12 * a12 - s12 * w12 * w12 * w12);
    out[1] = l1 * (c1 * j1 - 3 * s1 * w1 * a1 - c1 * w1 * w1 * w1) +
             l2 * (c12 * j12 - 3 * s12 * w12 * a12 - c12 * w12 * w12 * w12);
    return out;
  }
};

// Nonlinear 2-DOF planar manipulator with configuration-dependent inertia,
// Coriolis/centrifugal coupling, and gravity.
struct TwoLinkDynamics {
  double m1 = 2.0, m2 = 1.5, l1 = 0.8, lc1 = 0.4, lc2 = 0.35;
  double I1 = 0.4, I2 = 0.25, g = 9.81;

  Vector tau(const Vector& q, const Vector& qd, const Vector& qdd) const {
    const double alpha = I1 + I2 + m1 * lc1 * lc1 + m2 * (l1 * l1 + lc2 * lc2);
    const double beta = m2 * l1 * lc2;
    const double delta = I2 + m2 * lc2 * lc2;
    const double g1 = (m1 * lc1 + m2 * l1) * g;
    const double g2 = m2 * lc2 * g;
    const double c2 = std::cos(q[1]), s2 = std::sin(q[1]);
    const double M11 = alpha + 2 * beta * c2;
    const double M12 = delta + beta * c2;
    const double M22 = delta;
    const double h = -beta * s2;
    Vector out(2);
    out[0] = M11 * qdd[0] + M12 * qdd[1] + h * (2 * qd[0] * qd[1] + qd[1] * qd[1]) +
             g1 * std::cos(q[0]) + g2 * std::cos(q[0] + q[1]);
    out[1] = M12 * qdd[0] + M22 * qdd[1] - h * qd[0] * qd[0] + g2 * std::cos(q[0] + q[1]);
    return out;
  }

  Vector tauDot(const Vector& q, const Vector& qd, const Vector& qdd, const Vector& qddd) const {
    const double alpha = I1 + I2 + m1 * lc1 * lc1 + m2 * (l1 * l1 + lc2 * lc2);
    const double beta = m2 * l1 * lc2;
    const double delta = I2 + m2 * lc2 * lc2;
    const double g1 = (m1 * lc1 + m2 * l1) * g;
    const double g2 = m2 * lc2 * g;
    const double c2 = std::cos(q[1]), s2 = std::sin(q[1]);
    const double M11 = alpha + 2 * beta * c2;
    const double M12 = delta + beta * c2;
    const double M22 = delta;
    const double h = -beta * s2;
    const double hd = -beta * c2 * qd[1];
    const double dg1 = -g1 * std::sin(q[0]) * qd[0] - g2 * std::sin(q[0] + q[1]) * (qd[0] + qd[1]);
    const double dg2 = -g2 * std::sin(q[0] + q[1]) * (qd[0] + qd[1]);
    Vector out(2);
    out[0] = M11 * qddd[0] + M12 * qddd[1] +
             h * (4 * qd[1] * qdd[0] + 2 * qd[0] * qdd[1] + 3 * qd[1] * qdd[1]) +
             hd * (2 * qd[0] * qd[1] + qd[1] * qd[1]) + dg1;
    out[1] = M12 * qddd[0] + M22 * qddd[1] + h * (qd[1] * qdd[0] - 2 * qd[0] * qdd[0]) -
             hd * qd[0] * qd[0] + dg2;
    return out;
  }
};

struct ToolMaxima {
  double vx = 0, vy = 0, ax = 0, ay = 0;
};

ToolMaxima sampleTool(const Planar2R& arm, const Parameterizer& traj, int n = 10001) {
  const Vector ts = Vector::LinSpaced(n, 0, traj.duration());
  const Vectors q = traj.eval(ts, 0), qd = traj.eval(ts, 1), qdd = traj.eval(ts, 2);
  ToolMaxima m;
  for (int i = 0; i < n; ++i) {
    const Vector v = arm.velocity(q[i], qd[i]);
    const Vector a = arm.acceleration(q[i], qd[i], qdd[i]);
    m.vx = std::max(m.vx, std::abs(v[0]));
    m.vy = std::max(m.vy, std::abs(v[1]));
    m.ax = std::max(m.ax, std::abs(a[0]));
    m.ay = std::max(m.ay, std::abs(a[1]));
  }
  return m;
}

double duration(const LinearConstraintPtrs& constraints, const GeometricPathPtr& path, bool jerk,
                int N = 100) {
  std::unique_ptr<PathParameterizationAlgorithm> algo;
  if (jerk)
    algo = std::make_unique<algorithm::TOPPRA3>(path, constraints, withIntervals(N));
  else
    algo = std::make_unique<algorithm::TOPPRA>(path, constraints, withIntervals(N));
  if (algo->computePathParameterization() != ReturnCode::OK) return -1;
  return algo->makeParameterizer()->duration();
}

}  // namespace

TEST(Constraints, SharesPathDerivativesAndInvalidatesCache) {
  struct CountingPath : GeometricPath {
    explicit CountingPath(GeometricPathPtr source)
        : GeometricPath(source->dof()), source(std::move(source)) {}
    Vector evalSingle(value_type s, int order) const override {
      return source->evalSingle(s, order);
    }
    Vectors eval(const Vector& grid, int order) const override {
      ++calls[order];
      return source->eval(grid, order);
    }
    Bound pathInterval() const override { return source->pathInterval(); }
    GeometricPathPtr source;
    mutable std::array<int, 3> calls{{0, 0, 0}};
  };
  const auto source = randomPath(2, 5, 19);
  const auto path = std::make_shared<CountingPath>(source);
  const Vector lim = Vector::Constant(2, 10);
  auto velocity = [](const Vector&, const Vector& qd) { return qd; };
  auto acceleration = [](const Vector&, const Vector&, const Vector& qdd) { return qdd; };
  LinearConstraintPtrs constraints{
      std::make_shared<constraint::JointVelocity>(lim),
      std::make_shared<constraint::JointAcceleration>(lim),
      std::make_shared<constraint::JointTorque>(acceleration, lim),
      std::make_shared<constraint::ToolVelocity>(velocity, lim),
      std::make_shared<constraint::ToolAcceleration>(acceleration, lim)};
  // One solve each: the limit enforcement samples the output and solves
  // again, which is not what is counted here.
  LimitEnforcementOptions once;
  once.max_iterations = 0;
  PlanOptions options = withIntervals(100);
  options.enforcement = once;
  options.fast_mode = false;
  algorithm::TOPPRA cached(path, constraints, options), reference(source, constraints, options);
  EXPECT_EQ(cached.computePathParameterization(), ReturnCode::OK);
  EXPECT_EQ(reference.computePathParameterization(), ReturnCode::OK);
  for (int count : path->calls) EXPECT_EQ(count, 1);
  EXPECT_LT((cached.parameterizationData().path_velocities_squared -
             reference.parameterizationData().path_velocities_squared)
                .norm(),
            1e-12);
  EXPECT_EQ(cached.computePathParameterization(), ReturnCode::OK);
  for (int count : path->calls) EXPECT_EQ(count, 1);
  options.intervals = 80;
  algorithm::TOPPRA coarser(path, constraints, options);
  EXPECT_EQ(coarser.computePathParameterization(), ReturnCode::OK);
  for (int count : path->calls) EXPECT_EQ(count, 2);

  // Joint-only constraints never request positions, and standalone callers
  // keep using the original parameter construction API.
  path->calls.fill(0);
  PlanOptions jointOptions;
  jointOptions.intervals = 80;
  jointOptions.enforcement = once;
  algorithm::TOPPRA joint(path, {constraints[0], constraints[1]}, jointOptions);
  EXPECT_EQ(joint.computePathParameterization(), ReturnCode::OK);
  EXPECT_TRUE(path->calls[0] == 0 && path->calls[1] == 1 && path->calls[2] == 1);
  Vectors a, b, c, g;
  Matrices F;
  Bounds u, x;
  detail::computeRawParams(*constraints[0], *path, Vector::LinSpaced(81, 0, 1), a, b, c, F, g, u,
                           x);
  EXPECT_EQ(x.size(), 81);
  EXPECT_EQ(path->calls[1], 2);
}

TEST(Constraints, IdentityToolKinematicsMatchJointConstraints) {
  const GeometricPathPtr path = randomPath(4, 6, 5);
  const Vector vlim = Vector::Constant(4, 1.0), alim = Vector::Constant(4, 2.5);
  auto identityVel = [](const Vector&, const Vector& qd) { return qd; };
  auto identityAcc = [](const Vector&, const Vector&, const Vector& qdd) { return qdd; };
  LinearConstraintPtrs joint{std::make_shared<constraint::JointVelocity>(vlim),
                             std::make_shared<constraint::JointAcceleration>(alim)};
  LinearConstraintPtrs tool{std::make_shared<constraint::ToolVelocity>(identityVel, vlim),
                            std::make_shared<constraint::ToolAcceleration>(identityAcc, alim)};
  const double Tjoint2 = duration(joint, path, false);
  ASSERT_GT(Tjoint2, 0);
  EXPECT_NEAR(duration(tool, path, false), Tjoint2, 1e-9 * Tjoint2);

  const auto jerk = std::make_shared<constraint::JointJerk>(Vector::Constant(4, 20.0));
  joint.push_back(jerk);
  tool.push_back(jerk);
  const double Tjoint3 = duration(joint, path, true);
  ASSERT_GT(Tjoint3, 0);
  EXPECT_NEAR(duration(tool, path, true), Tjoint3, 1e-9 * Tjoint3);

  // Different limits make reordering the selected axes observable.
  const Vector v2 = (Vector(2) << 1.2, 1.0).finished();
  const Vector a2 = (Vector(2) << 3.5, 2.5).finished();
  LinearConstraintPtrs sub{std::make_shared<constraint::ToolVelocity>(
                               identityVel, v2, constraint::ToolVelocity::Axes{3, 1}),
                           std::make_shared<constraint::ToolAcceleration>(
                               identityAcc, a2, constraint::ToolAcceleration::Axes{3, 1})};
  const Vector inf2 = Vector::Constant(4, 1e6);
  Vector vsub = inf2, asub = inf2;
  vsub[3] = v2[0];
  vsub[1] = v2[1];
  asub[3] = a2[0];
  asub[1] = a2[1];
  LinearConstraintPtrs jsub{std::make_shared<constraint::JointVelocity>(vsub),
                            std::make_shared<constraint::JointAcceleration>(asub)};
  const double Ts = duration(sub, path, false), Tjs = duration(jsub, path, false);
  EXPECT_GT(Ts, 0);
  EXPECT_NEAR(Ts, Tjs, 1e-9 * Tjs);
  EXPECT_LT(Ts, Tjoint2);
}

TEST(Constraints, SelectedToolAxesOnPlanarArm) {
  const Planar2R arm;
  Vectors w;
  w.push_back((Vector(2) << 0.2, 0.4).finished());
  w.push_back((Vector(2) << 1.0, 1.2).finished());
  w.push_back((Vector(2) << 1.8, 0.5).finished());
  w.push_back((Vector(2) << 2.6, 1.5).finished());
  const auto path = PiecewisePolyPath::cubicSpline(w, Vector::LinSpaced(4, 0, 1),
                                                   {BoundaryCond::Clamped, BoundaryCond::Clamped});
  auto vel = [&](const Vector& q, const Vector& qd) { return arm.velocity(q, qd); };
  auto acc = [&](const Vector& q, const Vector& qd, const Vector& qdd) {
    return arm.acceleration(q, qd, qdd);
  };
  const Vector qvlim = Vector::Constant(2, 3.0), qalim = Vector::Constant(2, 10.0),
               jlim = Vector::Constant(2, 100.0);
  const double vmax = 0.8, amax = 3.0;
  LinearConstraintPtrs joint{std::make_shared<constraint::JointVelocity>(qvlim),
                             std::make_shared<constraint::JointAcceleration>(qalim),
                             std::make_shared<constraint::JointJerk>(jlim)};

  // x only.
  LinearConstraintPtrs xonly = joint;
  xonly.push_back(std::make_shared<constraint::ToolVelocity>(vel, Vector::Constant(1, vmax),
                                                             constraint::ToolVelocity::Axes{0}));
  xonly.push_back(std::make_shared<constraint::ToolAcceleration>(
      acc, Vector::Constant(1, amax), constraint::ToolAcceleration::Axes{0}));
  // x and y.
  LinearConstraintPtrs xy = joint;
  xy.push_back(std::make_shared<constraint::ToolVelocity>(vel, Vector::Constant(2, vmax),
                                                          constraint::ToolVelocity::Axes{0, 1}));
  xy.push_back(std::make_shared<constraint::ToolAcceleration>(
      acc, Vector::Constant(2, amax)));  // all axes by default

  algorithm::TOPPRA3 algo_joint(path, joint, withIntervals(100)),
      algo_x(path, xonly, withIntervals(100)), algo_xy(path, xy, withIntervals(100));
  for (algorithm::TOPPRA3* a : {&algo_joint, &algo_x, &algo_xy}) {
    EXPECT_EQ(a->computePathParameterization(), ReturnCode::OK);
    EXPECT_TRUE(a->parameterizationData().limits_satisfied);
  }
  const ParameterizerPtr tj = algo_joint.makeParameterizer(), tx = algo_x.makeParameterizer(),
                         txy = algo_xy.makeParameterizer();
  const ToolMaxima mj = sampleTool(arm, *tj), mx = sampleTool(arm, *tx),
                   mxy = sampleTool(arm, *txy);
  const double tol = 1 + 2e-3;
  // The tool limits bind.
  EXPECT_TRUE(mj.vx > vmax * tol || mj.ax > amax * tol);
  EXPECT_GT(tx->duration(), tj->duration() * 1.01);
  // x only: x within the limits, y not.
  EXPECT_LE(mx.vx, vmax * tol);
  EXPECT_LE(mx.ax, amax * tol);
  EXPECT_TRUE(mx.vy > vmax * tol || mx.ay > amax * tol);
  // x and y: both within the limits, longer trajectory.
  EXPECT_LE(mxy.vx, vmax * tol);
  EXPECT_LE(mxy.vy, vmax * tol);
  EXPECT_LE(mxy.ax, amax * tol);
  EXPECT_LE(mxy.ay, amax * tol);
  EXPECT_GT(txy->duration(), tx->duration() * 1.01);

  // The second-order (TOPPRA) solution also satisfies the tool limits at the
  // gridpoints.
  LinearConstraintPtrs second(xy.begin(), xy.end());
  second.erase(second.begin() + 2);  // the jerk constraint
  algorithm::TOPPRA toppra(path, second, withIntervals(200));
  EXPECT_EQ(toppra.computePathParameterization(), ReturnCode::OK);
  const ToolMaxima m2 = sampleTool(arm, *toppra.makeParameterizer(), 201);
  EXPECT_LE(m2.vx, vmax * 1.02);
  EXPECT_LE(m2.vy, vmax * 1.02);
  EXPECT_LE(m2.ax, amax * 1.02);
  EXPECT_LE(m2.ay, amax * 1.02);
}

TEST(Constraints, ValidatesToolArguments) {
  auto vel = [](const Vector&, const Vector& qd) { return qd; };
  auto acc = [](const Vector&, const Vector&, const Vector& qdd) { return qdd; };
  const Vector one = Vector::Ones(2), two = Vector::Ones(3);
  EXPECT_ANY_THROW(constraint::ToolVelocity(vel, constraint::Limits(one, two)));
  EXPECT_ANY_THROW(constraint::ToolVelocity(vel, constraint::Limits(one, -one)));
  EXPECT_ANY_THROW(constraint::ToolVelocity(vel, Vector()));
  EXPECT_ANY_THROW(constraint::ToolVelocity(vel, one, constraint::ToolVelocity::Axes{0}));
  EXPECT_ANY_THROW(constraint::ToolVelocity(vel, one, constraint::ToolVelocity::Axes{0, -1}));
  EXPECT_ANY_THROW(constraint::ToolVelocity(vel, one, constraint::ToolVelocity::Axes{0, 0}));
  EXPECT_ANY_THROW(constraint::ToolVelocity(constraint::ToolVelocity::Kinematics(), one));
  EXPECT_ANY_THROW(constraint::ToolAcceleration(acc, constraint::Limits(one, two)));
  EXPECT_ANY_THROW(
      constraint::ToolAcceleration(acc, one, constraint::ToolAcceleration::Axes{1, 2, 3}));
  EXPECT_ANY_THROW(
      constraint::ToolAcceleration(acc, one, constraint::ToolAcceleration::Axes{1, 1}));
  // Mismatch between the kinematics output and the limits or axes is found
  // when the constraint is evaluated.
  const GeometricPathPtr path = randomPath(3, 4, 1);
  constraint::ToolVelocity v(vel, one);  // 2 limits, 3 components
  constraint::ToolAcceleration a(acc, one, constraint::ToolAcceleration::Axes{0, 5});
  EXPECT_ANY_THROW(
      limitRatio(v, 0, Vector::Zero(3), Vector::Zero(3), Vector::Zero(3), Vector::Zero(3)));
  EXPECT_ANY_THROW(
      limitRatio(a, 0, Vector::Zero(3), Vector::Zero(3), Vector::Zero(3), Vector::Zero(3)));
  algorithm::TOPPRA algo(path, {std::make_shared<constraint::ToolVelocity>(vel, one)});
  EXPECT_EQ(algo.computePathParameterization(), ReturnCode::ERR_INVALID_INPUT);
}

namespace {

// Largest tool speed and tool acceleration norm over the trajectory, and the
// smallest acceleration norm.
struct NormExtrema {
  double v = 0, a = 0, amin = infty;
};

template <typename Velocity, typename Acceleration>
NormExtrema sampleNorms(const Parameterizer& traj, Velocity velocity, Acceleration acceleration,
                        int n = 20001) {
  const Vector ts = Vector::LinSpaced(n, 0, traj.duration());
  const Vectors q = traj.eval(ts, 0), qd = traj.eval(ts, 1), qdd = traj.eval(ts, 2);
  NormExtrema m;
  for (int i = 0; i < n; ++i) {
    m.v = std::max(m.v, velocity(q[i], qd[i]).norm());
    const double a = acceleration(q[i], qd[i], qdd[i]).norm();
    m.a = std::max(m.a, a);
    m.amin = std::min(m.amin, a);
  }
  return m;
}

Vector identityVelocity(const Vector&, const Vector& qd) { return qd; }
Vector identityAcceleration(const Vector&, const Vector&, const Vector& qdd) { return qdd; }

// A straight line from `from` to `to`, with a path parameter proportional to
// the distance.
GeometricPathPtr straightLine(const Vector& from, const Vector& to) {
  Vectors w;
  for (int i = 0; i < 5; ++i) w.push_back(from + (to - from) * i / 4.0);
  return PiecewisePolyPath::cubicSpline(w, Vector::LinSpaced(5, 0, 1),
                                        {BoundaryCond::Natural, BoundaryCond::Natural});
}

// An arc of a circle of the given radius, in the plane of the first two
// coordinates.
GeometricPathPtr arc(int dof, double radius, double angle) {
  Vectors w;
  const int n = 41;
  for (int i = 0; i < n; ++i) {
    Vector p = Vector::Zero(dof);
    p[0] = radius * std::cos(angle * i / (n - 1));
    p[1] = radius * std::sin(angle * i / (n - 1));
    w.push_back(p);
  }
  return PiecewisePolyPath::cubicSpline(w, Vector::LinSpaced(n, 0, 1),
                                        {BoundaryCond::NotAKnot, BoundaryCond::NotAKnot});
}

}  // namespace

TEST(Constraints, ToolNormLimitsBoundSpeedAndAccelerationInEveryDirection) {
  const Planar2R arm;
  Vectors w;
  w.push_back((Vector(2) << 0.2, 0.4).finished());
  w.push_back((Vector(2) << 1.0, 1.2).finished());
  w.push_back((Vector(2) << 1.8, 0.5).finished());
  w.push_back((Vector(2) << 2.6, 1.5).finished());
  const auto path = PiecewisePolyPath::cubicSpline(w, Vector::LinSpaced(4, 0, 1),
                                                   {BoundaryCond::Clamped, BoundaryCond::Clamped});
  auto vel = [&](const Vector& q, const Vector& qd) { return arm.velocity(q, qd); };
  auto acc = [&](const Vector& q, const Vector& qd, const Vector& qdd) {
    return arm.acceleration(q, qd, qdd);
  };
  const double vmax = 0.8, amax = 1.5;
  for (bool jerk : {false, true}) {
    LinearConstraintPtrs joint{
        std::make_shared<constraint::JointVelocity>(Vector::Constant(2, 3.0)),
        std::make_shared<constraint::JointAcceleration>(Vector::Constant(2, 10.0))};
    if (jerk) joint.push_back(std::make_shared<constraint::JointJerk>(Vector::Constant(2, 100.0)));
    // Per axis limits: the box that contains the disk of the norm limit, and
    // the box that the disk contains.
    auto box = [&](double scale) {
      LinearConstraintPtrs cs = joint;
      cs.push_back(
          std::make_shared<constraint::ToolVelocity>(vel, Vector::Constant(2, scale * vmax)));
      cs.push_back(
          std::make_shared<constraint::ToolAcceleration>(acc, Vector::Constant(2, scale * amax)));
      return cs;
    };
    LinearConstraintPtrs norm = joint;
    norm.push_back(std::make_shared<constraint::ToolVelocityNorm>(vel, vmax));
    norm.push_back(std::make_shared<constraint::ToolAccelerationNorm>(acc, amax));

    std::unique_ptr<PathParameterizationAlgorithm> algo;
    if (jerk)
      algo = std::make_unique<algorithm::TOPPRA3>(path, norm, withIntervals(200));
    else
      algo = std::make_unique<algorithm::TOPPRA>(path, norm, withIntervals(200));
    EXPECT_EQ(algo->computePathParameterization(), ReturnCode::OK);
    EXPECT_TRUE(algo->parameterizationData().limits_satisfied);
    const ParameterizerPtr traj = algo->makeParameterizer();
    const NormExtrema m = sampleNorms(*traj, vel, acc);
    EXPECT_LE(m.v, vmax * (1 + 2e-3));
    EXPECT_LE(m.a, amax * (1 + 2e-3));
    // Both limits are reached.
    EXPECT_GE(m.v, vmax * 0.99);
    EXPECT_GE(m.a, amax * 0.97);

    const double outer = duration(box(1), path, jerk, 200),
                 inner = duration(box(std::sqrt(0.5)), path, jerk, 200);
    EXPECT_GT(outer, 0);
    EXPECT_GT(traj->duration(), outer * 1.01);
    EXPECT_LT(traj->duration(), inner * 0.99);
  }
}

TEST(Constraints, ToolAccelerationNormIsExactOnStraightMotion) {
  const Vector from = (Vector(3) << 0.1, 0.2, 0.3).finished(),
               to = (Vector(3) << 0.5, -0.1, 0.3).finished();
  const auto path = straightLine(from, to);
  const double D = (to - from).norm(), amax = 2.0;
  // Whatever the polygon: one of its vertices is along the motion.
  for (int directions : {4, 16}) {
    algorithm::TOPPRA algo(
        path,
        {std::make_shared<constraint::ToolAccelerationNorm>(
            identityAcceleration, amax, constraint::ToolAccelerationNorm::Axes(), directions)},
        withIntervals(200));
    EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
    const ParameterizerPtr traj = algo.makeParameterizer();
    // Bang-bang: accelerate over half of the distance, then brake.
    EXPECT_LT(std::abs(traj->duration() / (2 * std::sqrt(D / amax)) - 1), 2e-3);
    const NormExtrema m = sampleNorms(*traj, identityVelocity, identityAcceleration);
    EXPECT_LE(m.a, amax * (1 + 1e-3));
  }

  // With a speed limit: accelerate, cruise, brake.
  const double vmax = 0.4;
  algorithm::TOPPRA algo(
      path,
      {std::make_shared<constraint::ToolVelocityNorm>(identityVelocity, vmax),
       std::make_shared<constraint::ToolAccelerationNorm>(identityAcceleration, amax)},
      withIntervals(200));
  EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
  const ParameterizerPtr traj = algo.makeParameterizer();
  EXPECT_LT(std::abs(traj->duration() / (D / vmax + vmax / amax) - 1), 2e-3);
  const NormExtrema m = sampleNorms(*traj, identityVelocity, identityAcceleration);
  EXPECT_LE(m.v, vmax * (1 + 1e-3));
  EXPECT_GE(m.v, vmax * (1 - 1e-3));

  // What the tool carries also feels gravity: the norm of the acceleration
  // minus gravity is bounded, which leaves sqrt(limit^2 - g^2) to a
  // horizontal motion.
  const double g = 9.81, felt = 12.0;
  auto specificForce = [g](const Vector&, const Vector&, const Vector& qdd) {
    Vector f = qdd;
    f[2] += g;
    return f;
  };
  algorithm::TOPPRA carried(
      path, {std::make_shared<constraint::ToolAccelerationNorm>(specificForce, felt)},
      withIntervals(200));
  EXPECT_EQ(carried.computePathParameterization(), ReturnCode::OK);
  const double horizontal = std::sqrt(felt * felt - g * g);
  EXPECT_LT(std::abs(carried.makeParameterizer()->duration() / (2 * std::sqrt(D / horizontal)) - 1),
            2e-3);
  const NormExtrema mc = sampleNorms(*carried.makeParameterizer(), identityVelocity, specificForce);
  EXPECT_LE(mc.a, felt * (1 + 1e-3));
  EXPECT_GE(mc.a, felt * (1 - 1e-3));
  // A limit below gravity cannot be met by a horizontal motion.
  algorithm::TOPPRA impossible(
      path, {std::make_shared<constraint::ToolAccelerationNorm>(specificForce, 5.0)},
      withIntervals(200));
  EXPECT_EQ(impossible.computePathParameterization(), ReturnCode::ERR_FAIL_CONTROLLABLE);
  // An infinite limit is no limit.
  algorithm::TOPPRA unbounded(
      path,
      {std::make_shared<constraint::JointAcceleration>(Vector::Constant(3, 1.0)),
       std::make_shared<constraint::ToolVelocityNorm>(identityVelocity, infty),
       std::make_shared<constraint::ToolAccelerationNorm>(identityAcceleration, infty)},
      withIntervals(100)),
      reference(path, {std::make_shared<constraint::JointAcceleration>(Vector::Constant(3, 1.0))},
                withIntervals(100));
  EXPECT_EQ(unbounded.computePathParameterization(), ReturnCode::OK);
  EXPECT_EQ(reference.computePathParameterization(), ReturnCode::OK);
  EXPECT_LT(std::abs(unbounded.makeParameterizer()->duration() -
                     reference.makeParameterizer()->duration()),
            1e-9);
}

TEST(Constraints, ToolAccelerationNormStaysNearLimitOnCurvedMotion) {
  // Three quarters of a circle, with nothing but the acceleration norm to
  // bound the motion: the optimal acceleration has the norm of the limit all
  // along, turning from tangential to centripetal and back.
  const double amax = 2.0;
  for (int dof : {2, 3}) {
    const auto path = arc(dof, 0.3, 4.7);
    double previous = infty;
    for (int directions : {4, 8, 16, 32}) {
      algorithm::TOPPRA algo(
          path,
          {std::make_shared<constraint::ToolAccelerationNorm>(
              identityAcceleration, amax, constraint::ToolAccelerationNorm::Axes(), directions)},
          withIntervals(400));
      EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
      EXPECT_TRUE(algo.parameterizationData().limits_satisfied);
      const ParameterizerPtr traj = algo.makeParameterizer();
      const NormExtrema m = sampleNorms(*traj, identityVelocity, identityAcceleration);
      EXPECT_LE(m.a, amax * (1 + 1e-3));
      EXPECT_GE(m.a, amax * 0.99);
      // No further below the limit than the sides of the polygon, up to the
      // discretization.
      EXPECT_GE(m.amin, amax * (std::cos(M_PI / directions) - 0.03));
      // More directions, shorter motion.
      EXPECT_LT(traj->duration(), previous);
      previous = traj->duration();
    }
  }
  // With jerk limits as well, and on two axes of three (the third one is
  // not bounded).
  const auto path = arc(3, 0.3, 4.7);
  algorithm::TOPPRA3 algo(
      path,
      {std::make_shared<constraint::ToolAccelerationNorm>(
           identityAcceleration, amax, constraint::ToolAccelerationNorm::Axes{0, 1}),
       std::make_shared<constraint::JointJerk>(Vector::Constant(3, 100.0))},
      withIntervals(400));
  EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
  EXPECT_TRUE(algo.parameterizationData().limits_satisfied);
  const NormExtrema m =
      sampleNorms(*algo.makeParameterizer(), identityVelocity, identityAcceleration);
  EXPECT_LE(m.a, amax * (1 + 2e-3));
  EXPECT_GE(m.a, amax * 0.98);
}

TEST(Constraints, ToolNormLimitsValidateArgumentsAndReportRatio) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  using VAxes = constraint::ToolVelocityNorm::Axes;
  using AAxes = constraint::ToolAccelerationNorm::Axes;
  EXPECT_ANY_THROW(constraint::ToolVelocityNorm(identityVelocity, -1.0));
  EXPECT_ANY_THROW(constraint::ToolVelocityNorm(identityVelocity, nan));
  EXPECT_ANY_THROW(constraint::ToolVelocityNorm(identityVelocity, 1.0, VAxes{0, -1}));
  EXPECT_ANY_THROW(constraint::ToolVelocityNorm(identityVelocity, 1.0, VAxes{0, 0}));
  EXPECT_ANY_THROW(constraint::ToolVelocityNorm(constraint::ToolVelocityNorm::Kinematics(), 1.0));
  EXPECT_ANY_THROW(constraint::ToolAccelerationNorm(identityAcceleration, -1.0));
  EXPECT_ANY_THROW(constraint::ToolAccelerationNorm(identityAcceleration, nan));
  EXPECT_ANY_THROW(constraint::ToolAccelerationNorm(identityAcceleration, 1.0, AAxes{-2}));
  EXPECT_ANY_THROW(constraint::ToolAccelerationNorm(identityAcceleration, 1.0, AAxes{1, 1}));
  EXPECT_ANY_THROW(constraint::ToolAccelerationNorm(identityAcceleration, 1.0, AAxes(), 3));
  EXPECT_ANY_THROW(constraint::ToolAccelerationNorm(identityAcceleration, 1.0, AAxes(), 7));
  EXPECT_ANY_THROW(
      constraint::ToolAccelerationNorm(constraint::ToolAccelerationNorm::Kinematics(), 1.0));

  const Vector zero = Vector::Zero(3), w = (Vector(3) << 3, 4, 12).finished();
  const constraint::ToolVelocityNorm v(identityVelocity, 2.0),
      vxy(identityVelocity, 2.0, VAxes{0, 1});
  const constraint::ToolAccelerationNorm a(identityAcceleration, 2.0),
      axy(identityAcceleration, 2.0, AAxes{1, 0}, 32);
  EXPECT_LT(std::abs(limitRatio(v, 0, zero, w, zero, zero) - 6.5), 1e-12);
  EXPECT_LT(std::abs(limitRatio(vxy, 0, zero, w, zero, zero) - 2.5), 1e-12);
  EXPECT_LT(std::abs(limitRatio(a, 0, zero, zero, w, zero) - 6.5), 1e-12);
  EXPECT_LT(std::abs(limitRatio(axy, 0, zero, zero, w, zero) - 2.5), 1e-12);
  EXPECT_EQ(limitRatio(v, 0, zero, zero, w, zero), 0);
  EXPECT_EQ(a.directions(), 16);
  EXPECT_EQ(axy.directions(), 32);
  // An axis that the kinematics does not have is found when the constraint
  // is evaluated; a non-finite tool velocity as well.
  const constraint::ToolVelocityNorm missing(identityVelocity, 1.0, VAxes{0, 5});
  EXPECT_ANY_THROW(limitRatio(missing, 0, zero, zero, zero, zero));
  auto broken = [nan](const Vector&, const Vector& qd) { return (qd * nan).eval(); };
  algorithm::TOPPRA algo(randomPath(3, 4, 1),
                         {std::make_shared<constraint::ToolVelocityNorm>(broken, 1.0)});
  EXPECT_EQ(algo.computePathParameterization(), ReturnCode::ERR_INVALID_INPUT);

  // Empty kinematics output must be rejected rather than triggering UB.
  auto emptyVel = [](const Vector&, const Vector&) { return Vector(); };
  auto emptyAcc = [](const Vector&, const Vector&, const Vector&) { return Vector(); };
  const constraint::ToolVelocityNorm vEmpty(emptyVel, 1.0);
  const constraint::ToolAccelerationNorm aEmpty(emptyAcc, 1.0);
  EXPECT_ANY_THROW(limitRatio(vEmpty, 0, zero, zero, zero, zero));
  EXPECT_ANY_THROW(limitRatio(aEmpty, 0, zero, zero, zero, zero));
  algorithm::TOPPRA algoEmptyAcc(
      randomPath(3, 4, 1), {std::make_shared<constraint::ToolAccelerationNorm>(emptyAcc, 1.0)});
  EXPECT_EQ(algoEmptyAcc.computePathParameterization(), ReturnCode::ERR_INVALID_INPUT);
}

TEST(Constraints, FiniteRatiosWhenConstantLimitReciprocalsOverflow) {
  const double tiny = std::numeric_limits<double>::min() / 8;
  const Vector zero = Vector::Zero(3);
  const Vector lower = (Vector(3) << -1, -tiny, 0).finished();
  const Vector upper = (Vector(3) << tiny, 2, 4).finished();
  const constraint::JointVelocity velocity(constraint::Limits(lower, upper));
  const Vector qd = (Vector(3) << tiny / 2, -tiny, 2).finished();
  const Vector ratios = sampleRatios(velocity, 0, zero, qd, zero, zero);
  EXPECT_DOUBLE_EQ(ratios[0], 0.5);
  EXPECT_DOUBLE_EQ(ratios[1], 1);
  EXPECT_DOUBLE_EQ(ratios[2], 0.5);
}

TEST(Constraints, ReportsLimitRatiosForEachBoundedQuantity) {
  const Vector zero = Vector::Zero(3);
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  Vector ratios;
  auto same = [](const Vector& a, std::initializer_list<double> b) {
    if (a.size() != static_cast<Eigen::Index>(b.size())) return false;
    Eigen::Index i = 0;
    for (double x : b) {
      const double y = a[i++];
      if (!(y == x || std::abs(y - x) <= 1e-12 * std::abs(x))) return false;
    }
    return true;
  };

  // Joint 0 has the usual limits around zero; the limits of the other two
  // exclude zero, [0.5, 2] and [-3, -1]: a value between zero and such a
  // limit is as far outside as one beyond the other limit.
  const Vector lower = (Vector(3) << -1, 0.5, -3).finished(),
               upper = (Vector(3) << 2, 2, -1).finished();
  const constraint::JointVelocity velocity(constraint::Limits(lower, upper));
  auto ratiosOf = [&](double v0, double v1, double v2) {
    const Vector qd = (Vector(3) << v0, v1, v2).finished();
    ratios = sampleRatios(velocity, 0, zero, qd, zero, zero);
    const double largest = limitRatio(velocity, 0, zero, qd, zero, zero);
    // The single ratio is the largest of them (not a number if one is).
    if (ratios.hasNaN())
      EXPECT_TRUE(std::isnan(largest));
    else
      EXPECT_TRUE(same(Vector::Constant(1, largest), {ratios.maxCoeff()}));
    return ratios;
  };
  EXPECT_TRUE(same(ratiosOf(1, 1, -2), {0.5, 0.5, 2.0 / 3}));
  EXPECT_TRUE(same(ratiosOf(-0.5, 2, -1), {0.5, 1, 1}));
  EXPECT_TRUE(same(ratiosOf(-2, 0.5, -3), {2, 1, 1}));
  EXPECT_TRUE(same(ratiosOf(3, 4, -6), {1.5, 2, 2}));
  EXPECT_TRUE(same(ratiosOf(0, 0.25, -0.5), {0, 2, 2}));   // too slow: limit / value
  EXPECT_TRUE(same(ratiosOf(0, -1, 0.1), {0, inf, inf}));  // the wrong way
  EXPECT_TRUE(same(ratiosOf(0, 0, 0), {0, inf, inf}));     // at rest
  EXPECT_TRUE(std::isnan(ratiosOf(nan, 1, -2)[0]));
  EXPECT_TRUE(std::isnan(ratiosOf(0, nan, -2)[1]));
  EXPECT_TRUE(std::isnan(ratiosOf(0, 1, nan)[2]));
  // A limit of zero on one side: nothing is allowed beyond it.
  const constraint::JointAcceleration oneSided(
      constraint::Limits(Vector::Zero(3), Vector::Ones(3)));
  ratios = sampleRatios(oneSided, 0, zero, zero, (Vector(3) << 0.5, 0, -1e-3).finished(), zero);
  EXPECT_TRUE(same(ratios, {0.5, 0, inf}));

  // Every built-in constraint on a vector of quantities: one ratio each,
  // the largest of which is limitRatio.
  const Vector q = (Vector(3) << 0.3, -0.4, 0.9).finished(),
               qd = (Vector(3) << 0.7, -1.1, 0.2).finished(),
               qdd = (Vector(3) << -2, 0.6, 1.4).finished(),
               qddd = (Vector(3) << 5, -9, 3).finished();
  const Vector lim = (Vector(3) << 1, 2, 4).finished();
  auto tool = [](const Vector& q, const Vector& v) {
    return Vector((Vector(3) << v[0] + q[1] * v[2], v[1] - v[2], q[0] * v[0]).finished());
  };
  auto toolAcc = [](const Vector&, const Vector& qd, const Vector& qdd) {
    return Vector((Vector(3) << qdd[0] + qd[1] * qd[1], qdd[1], qdd[2] - qd[0]).finished());
  };
  auto dynamics = [](const Vector& q, const Vector& qd, const Vector& qdd) {
    return Vector(2 * qdd + 0.5 * qd + q);
  };
  const LinearConstraintPtrs all{
      std::make_shared<constraint::JointVelocity>(constraint::Limits(-2 * lim, lim)),
      std::make_shared<constraint::JointAcceleration>(lim),
      std::make_shared<constraint::JointJerk>(constraint::Limits(-3 * lim, 2 * lim)),
      std::make_shared<constraint::JointTorque>(dynamics, constraint::Limits(-lim, 3 * lim)),
      std::make_shared<constraint::ToolVelocity>(tool, lim),
      std::make_shared<constraint::ToolVelocity>(tool, lim.head(2),
                                                 constraint::ToolVelocity::Axes{2, 0}),
      std::make_shared<constraint::ToolAcceleration>(toolAcc, constraint::Limits(-lim, 2 * lim))};
  const Eigen::Index sizes[] = {3, 3, 3, 3, 3, 2, 3};
  for (std::size_t i = 0; i < all.size(); ++i) {
    ratios = sampleRatios(*all[i], 0, q, qd, qdd, qddd);
    EXPECT_EQ(ratios.size(), sizes[i]);
    EXPECT_GT(ratios.minCoeff(), 0);
    EXPECT_NEAR(ratios.maxCoeff(), limitRatio(*all[i], 0, q, qd, qdd, qddd), 1e-12);
  }
  ratios = sampleRatios(*all[0], 0, q, qd, qdd, qddd);
  EXPECT_TRUE(same(ratios, {0.7, 1.1 / 4, 0.05}));
  ratios = sampleRatios(*all[2], 0, q, qd, qdd, qddd);
  EXPECT_TRUE(same(ratios, {2.5, 1.5, 3.0 / 8}));

  // A constraint of its own that implements limitRatios with one ratio has
  // that one; one that does not implement it cannot be checked.
  struct Custom : LinearConstraint {
    explicit Custom(bool checked) : LinearConstraint(0, 0, true, false, true), checked(checked) {}
    using LinearConstraint::limitRatios;
    void limitRatios(const Eigen::Ref<const Vector>& s, const Eigen::Ref<const Matrix>& q,
                     const Eigen::Ref<const Matrix>& qd, const Eigen::Ref<const Matrix>& qdd,
                     const Eigen::Ref<const Matrix>& qddd, Matrix& ratios) const override {
      if (checked)
        ratios = qd.colwise().norm() / 2;
      else
        LinearConstraint::limitRatios(s, q, qd, qdd, qddd, ratios);
    }
    void computeParamsImpl(const GeometricPath&, const Vector&, Vectors&, Vectors&, Vectors&,
                           Matrices&, Vectors&, Bounds&, Bounds&) const override {}
    bool checked;
  };
  ratios = sampleRatios(Custom(true), 0, q, qd, qdd, qddd);
  EXPECT_TRUE(same(ratios, {qd.norm() / 2}));
  EXPECT_NEAR(limitRatio(Custom(true), 0, q, qd, qdd, qddd), qd.norm() / 2, 1e-12);
  ratios = sampleRatios(Custom(false), 0, q, qd, qdd, qddd);
  EXPECT_TRUE(same(ratios, {-1}));
  EXPECT_LT(limitRatio(Custom(false), 0, q, qd, qdd, qddd), 0);
}

TEST(Constraints, ExactFiveTermThirdOrderKinematicsAndDynamics) {
  // 1. Planar 2R arm ToolJerk (pure kinematics: E = 0, D = 0, plus non-zero E and D).
  const Planar2R arm;
  const Vector q = (Vector(2) << 0.7, -0.9).finished();
  const Vector dq = (Vector(2) << 1.3, -0.6).finished();
  const Vector ddq = (Vector(2) << -0.8, 1.5).finished();
  const Vector dddq = (Vector(2) << 2.1, -1.7).finished();
  auto armJerk = [&](const Vector& q_, const Vector& qd_, const Vector& qdd_, const Vector& qddd_) {
    return arm.jerk(q_, qd_, qdd_, qddd_);
  };
  const Vector jlim = (Vector(2) << 10.0, 20.0).finished();
  const constraint::ToolJerk tj(armJerk, constraint::Limits(-jlim, 2 * jlim));
  EXPECT_EQ(tj.order(), 3);
  EXPECT_EQ(tj.nbThirdOrderRows(), 4);
  Vector Fa, Fb, Fc, Fe, Fd, G;
  tj.computeThirdOrderParams(0, q, dq, ddq, dddq, Fa, Fb, Fc, Fe, Fd, G);
  EXPECT_TRUE(Fa.size() == 4 && G.size() == 4);
  // Check G = [upper; -lower] and lower rows are exact negations of upper rows.
  EXPECT_LT((G.head(2) - 2 * jlim).norm(), 1e-12);
  EXPECT_LT((G.tail(2) - jlim).norm(), 1e-12);
  EXPECT_LT((Fa.head(2) + Fa.tail(2)).norm(), 1e-12);
  EXPECT_LT((Fb.head(2) + Fb.tail(2)).norm(), 1e-12);
  EXPECT_LT((Fc.head(2) + Fc.tail(2)).norm(), 1e-12);
  EXPECT_LT(Fe.norm(), 1e-12);
  EXPECT_LT(Fd.norm(), 1e-12);
  // Verify exact reconstruction across arbitrary (sd, sdd, sddd).
  for (auto triple : std::vector<std::array<double, 3>>{
           {0.0, 0.0, 3.5}, {1.7, -2.3, 4.1}, {-0.9, 5.2, -1.8}, {2.4, 0.0, 0.0}}) {
    const double sd = triple[0], sdd = triple[1], sddd = triple[2];
    const Vector qd = dq * sd;
    const Vector qdd = dq * sdd + ddq * (sd * sd);
    const Vector qddd = dq * sddd + 3 * ddq * (sd * sdd) + dddq * (sd * sd * sd);
    const Vector exact = arm.jerk(q, qd, qdd, qddd);
    const Vector recon = Fa.head(2) * sddd + Fb.head(2) * (sd * sdd) + Fc.head(2) * (sd * sd * sd) +
                         Fe.head(2) * sd + Fd.head(2);
    EXPECT_LT((recon - exact).norm(), 1e-11);
  }
  // Verify invariance under extreme path-parameter rescaling (s -> s / scale).
  for (double sScale : {1e-4, 1e4}) {
    Vector sFa, sFb, sFc, sFe, sFd, sG;
    tj.computeThirdOrderParams(0, q, dq * sScale, ddq * (sScale * sScale),
                               dddq * (sScale * sScale * sScale), sFa, sFb, sFc, sFe, sFd, sG);
    EXPECT_LT((sFa.head(2) / sScale - Fa.head(2)).norm(), 1e-10);
    EXPECT_LT((sFb.head(2) / (sScale * sScale) - Fb.head(2)).norm(), 1e-10);
    EXPECT_LT((sFc.head(2) / (sScale * sScale * sScale) - Fc.head(2)).norm(), 1e-10);
    EXPECT_LT((sFe.head(2) / sScale - Fe.head(2)).norm(), 1e-10);
    EXPECT_LT((sFd.head(2) - Fd.head(2)).norm(), 1e-10);
  }

  // 2. ToolJerk with velocity-linear term (E != 0) and constant offset (D != 0).
  const Vector offset = (Vector(2) << 0.4, -0.7).finished();
  Eigen::Matrix2d Klin;
  Klin << 1.5, -0.8, 0.3, 2.2;
  auto jerkWithOffset = [&](const Vector& q_, const Vector& qd_, const Vector& qdd_,
                            const Vector& qddd_) {
    return Vector(arm.jerk(q_, qd_, qdd_, qddd_) + Klin * qd_ + offset);
  };
  const constraint::ToolJerk tjFull(jerkWithOffset, jlim);
  tjFull.computeThirdOrderParams(0, q, dq, ddq, dddq, Fa, Fb, Fc, Fe, Fd, G);
  EXPECT_LT((Fe.head(2) - Klin * dq).norm(), 1e-11);
  EXPECT_LT((Fd.head(2) - offset).norm(), 1e-11);
  for (auto triple : std::vector<std::array<double, 3>>{{0.5, -1.2, 2.7}, {2.3, 1.9, -3.4}}) {
    const double sd = triple[0], sdd = triple[1], sddd = triple[2];
    const Vector qd = dq * sd;
    const Vector qdd = dq * sdd + ddq * (sd * sd);
    const Vector qddd = dq * sddd + 3 * ddq * (sd * sdd) + dddq * (sd * sd * sd);
    const Vector exact = jerkWithOffset(q, qd, qdd, qddd);
    const Vector recon = Fa.head(2) * sddd + Fb.head(2) * (sd * sdd) + Fc.head(2) * (sd * sd * sd) +
                         Fe.head(2) * sd + Fd.head(2);
    EXPECT_LT((recon - exact).norm(), 1e-11);
  }

  // 3. Nonlinear 2-DOF manipulator JointTorqueRate: analytic vs finite-difference.
  const TwoLinkDynamics dyn;
  auto invDynDot = [&](const Vector& q_, const Vector& qd_, const Vector& qdd_,
                       const Vector& qddd_) { return dyn.tauDot(q_, qd_, qdd_, qddd_); };
  auto invDyn = [&](const Vector& q_, const Vector& qd_, const Vector& qdd_) {
    return dyn.tau(q_, qd_, qdd_);
  };
  const Vector tdLim = (Vector(2) << 150.0, 80.0).finished();
  const constraint::JointTorqueRate trAnalytic(invDynDot, tdLim);
  const constraint::JointTorqueRate trFD(invDyn, tdLim);
  EXPECT_TRUE(trAnalytic.order() == 3 && trFD.order() == 3);
  EXPECT_TRUE(trAnalytic.nbThirdOrderRows() == 4 && trFD.nbThirdOrderRows() == 4);

  Vector aFa, aFb, aFc, aFe, aFd, aG;
  Vector fFa, fFb, fFc, fFe, fFd, fG;
  trAnalytic.computeThirdOrderParams(0, q, dq, ddq, dddq, aFa, aFb, aFc, aFe, aFd, aG);
  trFD.computeThirdOrderParams(0, q, dq, ddq, dddq, fFa, fFb, fFc, fFe, fFd, fG);
  // Gravity gradient term E = (dg/dq) * dq must be nonzero and exact!
  const double g1 = (dyn.m1 * dyn.lc1 + dyn.m2 * dyn.l1) * dyn.g;
  const double g2 = dyn.m2 * dyn.lc2 * dyn.g;
  Vector expectedE(2);
  expectedE[0] = -g1 * std::sin(q[0]) * dq[0] - g2 * std::sin(q[0] + q[1]) * (dq[0] + dq[1]);
  expectedE[1] = -g2 * std::sin(q[0] + q[1]) * (dq[0] + dq[1]);
  EXPECT_GT(expectedE.norm(), 1.0);
  EXPECT_LT((aFe.head(2) - expectedE).norm(), 1e-11);
  EXPECT_LT(aFd.norm(), 1e-12);
  // Finite-difference decomposition must match analytic decomposition tightly.
  EXPECT_LT((fFa - aFa).norm(), 1e-9);
  EXPECT_LT((fFb - aFb).norm(), 1e-6);
  EXPECT_LT((fFc - aFc).norm(), 1e-6);
  EXPECT_LT((fFe - aFe).norm(), 1e-6);
  EXPECT_LT((fFd - aFd).norm(), 1e-11);
  EXPECT_LT((fG - aG).norm(), 1e-12);
  // Exact reconstruction of nonlinear tau_dot(q, qd, qdd, qddd).
  for (auto triple :
       std::vector<std::array<double, 3>>{{0.0, 0.0, 2.0}, {1.2, -0.7, 3.1}, {2.5, 1.4, -2.2}}) {
    const double sd = triple[0], sdd = triple[1], sddd = triple[2];
    const Vector qd = dq * sd;
    const Vector qdd = dq * sdd + ddq * (sd * sd);
    const Vector qddd = dq * sddd + 3 * ddq * (sd * sdd) + dddq * (sd * sd * sd);
    const Vector exact = dyn.tauDot(q, qd, qdd, qddd);
    const Vector reconA = aFa.head(2) * sddd + aFb.head(2) * (sd * sdd) +
                          aFc.head(2) * (sd * sd * sd) + aFe.head(2) * sd + aFd.head(2);
    const Vector reconF = fFa.head(2) * sddd + fFb.head(2) * (sd * sdd) +
                          fFc.head(2) * (sd * sd * sd) + fFe.head(2) * sd + fFd.head(2);
    EXPECT_LT((reconA - exact).norm(), 1e-10);
    EXPECT_LT((reconF - exact).norm(), 1e-5);
    EXPECT_LT((trFD.torqueRate(q, qd, qdd, qddd) - exact).norm(), 1e-5);
  }

  // 4. JointJerk::computeThirdOrderParams matches canonical form.
  const constraint::JointJerk jj(constraint::Limits(-jlim, 2 * jlim));
  EXPECT_EQ(jj.nbThirdOrderRows(), 4);
  jj.computeThirdOrderParams(0, q, dq, ddq, dddq, Fa, Fb, Fc, Fe, Fd, G);
  EXPECT_LT((Fa.head(2) - dq).norm(), 1e-12);
  EXPECT_LT((Fb.head(2) - 3 * ddq).norm(), 1e-12);
  EXPECT_LT((Fc.head(2) - dddq).norm(), 1e-12);
  EXPECT_TRUE(Fe.norm() < 1e-12 && Fd.norm() < 1e-12);
  EXPECT_LT((G.head(2) - 2 * jlim).norm(), 1e-12);
  EXPECT_LT((G.tail(2) - jlim).norm(), 1e-12);

  // 5. ToolJerkNorm polyhedron properties: inscribed and exact along +-A (2D and 3D).
  auto id3 = [](const Vector&, const Vector&, const Vector&, const Vector& qddd) { return qddd; };
  const Vector q3 = Vector::Zero(3);
  const Vector dq3 = (Vector(3) << 1.0, 0.5, -0.25).finished();
  const Vector ddq3 = (Vector(3) << -0.3, 1.2, 0.4).finished();
  const Vector dddq3 = (Vector(3) << 0.2, -0.4, 1.5).finished();
  const double jmax = 12.0;
  for (int dirs : {12, 26, 32, 42}) {
    const constraint::ToolJerkNorm tjn(id3, jmax, {}, dirs);
    EXPECT_TRUE(tjn.order() == 3 && tjn.directions() == dirs && tjn.nbThirdOrderRows() == dirs);
    tjn.computeThirdOrderParams(0, q3, dq3, ddq3, dddq3, Fa, Fb, Fc, Fe, Fd, G);
    EXPECT_TRUE(Fa.size() == dirs && G.size() == dirs);
    // Purely tangential jerk (sd = 0, sdd = 0, sddd = +-jmax / ||dq3||) must be exact!
    const double sdddMax = jmax / dq3.norm();
    const double maxPos = (Fa * sdddMax - G).maxCoeff();
    const double maxNeg = (Fa * (-sdddMax) - G).maxCoeff();
    EXPECT_NEAR(maxPos, 0.0, 1e-10);
    EXPECT_NEAR(maxNeg, 0.0, 1e-10);
  }
}

TEST(Constraints, ThirdOrderConstraintsValidateArgumentsAndReportRatios) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  auto idJerk = [](const Vector&, const Vector&, const Vector&, const Vector& qddd) {
    return qddd;
  };
  auto idDyn = [](const Vector&, const Vector&, const Vector& qdd) { return qdd; };
  const Vector one = Vector::Ones(2), two = Vector::Ones(3);
  Vector withNan = Vector::Ones(2);
  withNan[1] = nan;

  // ToolJerk argument validation
  EXPECT_ANY_THROW(constraint::ToolJerk(constraint::ToolJerk::Kinematics(), one));
  EXPECT_ANY_THROW(constraint::ToolJerk(idJerk, constraint::Limits(one, two)));
  EXPECT_ANY_THROW(constraint::ToolJerk(idJerk, constraint::Limits(one, -one)));
  EXPECT_ANY_THROW(constraint::ToolJerk(idJerk, -one));
  EXPECT_ANY_THROW(constraint::ToolJerk(idJerk, withNan));
  EXPECT_ANY_THROW(constraint::ToolJerk(idJerk, Vector()));
  EXPECT_ANY_THROW(constraint::ToolJerk(idJerk, one, constraint::ToolJerk::Axes{0}));
  EXPECT_ANY_THROW(constraint::ToolJerk(idJerk, one, constraint::ToolJerk::Axes{0, -1}));
  EXPECT_ANY_THROW(constraint::ToolJerk(idJerk, one, constraint::ToolJerk::Axes{0, 0}));
  const constraint::ToolJerk badAxis(idJerk, one, constraint::ToolJerk::Axes{0, 5});
  EXPECT_ANY_THROW(limitRatio(badAxis, 0, two, two, two, two));

  // ToolJerkNorm argument validation
  EXPECT_ANY_THROW(constraint::ToolJerkNorm(constraint::ToolJerkNorm::Kinematics(), 1.0));
  EXPECT_ANY_THROW(constraint::ToolJerkNorm(idJerk, -1.0));
  EXPECT_ANY_THROW(constraint::ToolJerkNorm(idJerk, nan));
  EXPECT_ANY_THROW(constraint::ToolJerkNorm(idJerk, 1.0, constraint::ToolJerkNorm::Axes{-1}));
  EXPECT_ANY_THROW(constraint::ToolJerkNorm(idJerk, 1.0, constraint::ToolJerkNorm::Axes{1, 1}));
  EXPECT_ANY_THROW(constraint::ToolJerkNorm(idJerk, 1.0, {}, 4));  // < 6
  EXPECT_ANY_THROW(constraint::ToolJerkNorm(idJerk, 1.0, {}, 7));  // odd
  const constraint::ToolJerkNorm badNormAxis(idJerk, 1.0, {0, 5});
  EXPECT_ANY_THROW(limitRatio(badNormAxis, 0, two, two, two, two));

  // JointTorqueRate argument validation
  EXPECT_ANY_THROW(
      constraint::JointTorqueRate(constraint::JointTorqueRate::InverseDynamicsDot(), one));
  EXPECT_ANY_THROW(
      constraint::JointTorqueRate(constraint::JointTorqueRate::InverseDynamics(), one));
  EXPECT_ANY_THROW(constraint::JointTorqueRate(idJerk, constraint::Limits(one, two)));
  EXPECT_ANY_THROW(constraint::JointTorqueRate(idJerk, constraint::Limits(one, -one)));
  EXPECT_ANY_THROW(constraint::JointTorqueRate(idDyn, -one));
  EXPECT_ANY_THROW(constraint::JointTorqueRate(idJerk, withNan));
  EXPECT_ANY_THROW(constraint::JointTorqueRate(idJerk, Vector()));

  // Static factories resolve generic-lambda ambiguity and make finite-differencing explicit.
  auto genericDot = [](const auto&, const auto&, const auto&, const auto& qddd) { return qddd; };
  auto genericDyn = [](const auto&, const auto&, const auto& qdd) { return qdd; };
  const Vector three = Vector::Constant(3, 2.0);
  const auto rateDot = constraint::JointTorqueRate::fromInverseDynamicsDot(genericDot, three);
  const auto rateFd = constraint::JointTorqueRate::fromInverseDynamics(genericDyn, three);
  EXPECT_TRUE(rateDot.inverseDynamics() == nullptr);
  EXPECT_TRUE(rateFd.inverseDynamics() != nullptr);
  EXPECT_NEAR(
      rateDot.torqueRate(Vector::Zero(3), Vector::Zero(3), Vector::Zero(3), Vector::Ones(3))[0],
      1.0, 1e-12);
  EXPECT_NEAR(
      rateFd.torqueRate(Vector::Zero(3), Vector::Zero(3), Vector::Zero(3), Vector::Ones(3))[0], 1.0,
      1e-12);

  // LinearConstraint copy constructor is protected to prevent slicing.
  static_assert(!std::is_copy_constructible_v<LinearConstraint>);

  // Limits(lower, upper) validates eagerly (non-empty, finite/non-NaN, ordered).
  EXPECT_THROW(constraint::Limits(Vector(), Vector()), std::invalid_argument);
  EXPECT_THROW(constraint::Limits(withNan, two), std::invalid_argument);
  EXPECT_THROW(constraint::Limits(one, -one), std::invalid_argument);

  // limitRatio & limitRatios consistency
  const Vector zero = Vector::Zero(3), w = (Vector(3) << 3, -4, 12).finished();
  const constraint::ToolJerk tj(idJerk, (Vector(2) << 2, 8).finished(),
                                constraint::ToolJerk::Axes{0, 2});
  const constraint::ToolJerkNorm tjn(idJerk, 2.0),
      tjnXY(idJerk, 2.0, constraint::ToolJerkNorm::Axes{0, 1}, 16);
  const constraint::JointTorqueRate tr(idJerk, Vector::Constant(3, 4.0));
  EXPECT_EQ(tr.dof(), 3);
  Vector ratios;
  ratios = sampleRatios(tj, 0, zero, zero, zero, w);
  EXPECT_EQ(ratios.size(), 2);
  EXPECT_NEAR(ratios[0], 1.5, 1e-12);
  EXPECT_NEAR(ratios[1], 1.5, 1e-12);
  EXPECT_NEAR(limitRatio(tj, 0, zero, zero, zero, w), 1.5, 1e-12);
  EXPECT_NEAR(limitRatio(tjn, 0, zero, zero, zero, w), 6.5, 1e-12);
  EXPECT_NEAR(limitRatio(tjnXY, 0, zero, zero, zero, w), 2.5, 1e-12);
  EXPECT_EQ(limitRatio(tjn, 0, zero, zero, zero, zero), 0);
  ratios = sampleRatios(tr, 0, zero, zero, zero, w);
  EXPECT_EQ(ratios.size(), 3);
  EXPECT_NEAR(ratios.maxCoeff(), 3.0, 1e-12);
  EXPECT_NEAR(limitRatio(tr, 0, zero, zero, zero, w), 3.0, 1e-12);

  // TOPPRA rejects all order() == 3 constraints
  const GeometricPathPtr path = randomPath(2, 4, 7);
  EXPECT_EQ(solve(algorithm::TOPPRA(path, {std::make_shared<constraint::ToolJerk>(idJerk, one)})),
            ReturnCode::ERR_INVALID_INPUT);
  EXPECT_EQ(
      solve(algorithm::TOPPRA(path, {std::make_shared<constraint::ToolJerkNorm>(idJerk, 5.0)})),
      ReturnCode::ERR_INVALID_INPUT);
  EXPECT_EQ(
      solve(algorithm::TOPPRA(path, {std::make_shared<constraint::JointTorqueRate>(idJerk, one)})),
      ReturnCode::ERR_INVALID_INPUT);
  EXPECT_EQ(
      solve(algorithm::TOPPRA(path, {std::make_shared<constraint::JointTorqueRate>(idDyn, one)})),
      ReturnCode::ERR_INVALID_INPUT);

  // TOPPRA3 rejects order() > 3 constraints
  struct FourthOrder : LinearConstraint {
    FourthOrder() : LinearConstraint(0, 0, true, false, false) {}
    int order() const override { return 4; }
    void computeParamsImpl(const GeometricPath&, const Vector&, Vectors&, Vectors&, Vectors&,
                           Matrices&, Vectors&, Bounds&, Bounds&) const override {}
  };
  EXPECT_EQ(solve(algorithm::TOPPRA3(path, {std::make_shared<FourthOrder>()})),
            ReturnCode::ERR_INVALID_INPUT);

  // Print methods produce clean output (no trailing comma, no "Has \n" for order 3)
  std::ostringstream os;
  os << tj << tjn << tr;
  EXPECT_NE(os.str().find("ToolJerk"), std::string::npos);
  EXPECT_NE(os.str().find("ToolJerkNorm"), std::string::npos);
  EXPECT_NE(os.str().find("JointTorqueRate"), std::string::npos);
  EXPECT_EQ(os.str().find("    Has \n"), std::string::npos);
  EXPECT_NE(os.str().find("Order: 3"), std::string::npos);
  std::ostringstream os2;
  os2 << constraint::JointVelocity(one);
  EXPECT_NE(os2.str().find("Has bounds on x\n"), std::string::npos);
}

TEST(Constraints, Toppra3SolvesWithToolJerkNormAndJointTorqueRate) {
  const Planar2R arm;
  const TwoLinkDynamics dyn;
  Vectors w;
  w.push_back((Vector(2) << 0.2, 0.4).finished());
  w.push_back((Vector(2) << 1.0, 1.2).finished());
  w.push_back((Vector(2) << 1.8, 0.5).finished());
  w.push_back((Vector(2) << 2.5, 1.4).finished());
  const auto path = PiecewisePolyPath::cubicSpline(w, Vector::LinSpaced(4, 0, 1),
                                                   {BoundaryCond::Clamped, BoundaryCond::Clamped});

  auto vel = [&](const Vector& q, const Vector& qd) { return arm.velocity(q, qd); };
  auto acc = [&](const Vector& q, const Vector& qd, const Vector& qdd) {
    return arm.acceleration(q, qd, qdd);
  };
  auto jrk = [&](const Vector& q, const Vector& qd, const Vector& qdd, const Vector& qddd) {
    return arm.jerk(q, qd, qdd, qddd);
  };
  auto tau = [&](const Vector& q, const Vector& qd, const Vector& qdd) {
    return dyn.tau(q, qd, qdd);
  };
  auto tauDot = [&](const Vector& q, const Vector& qd, const Vector& qdd, const Vector& qddd) {
    return dyn.tauDot(q, qd, qdd, qddd);
  };

  const Vector vlim = Vector::Constant(2, 2.5);
  const Vector alim = Vector::Constant(2, 8.0);
  const LinearConstraintPtrs base{std::make_shared<constraint::JointVelocity>(vlim),
                                  std::make_shared<constraint::JointAcceleration>(alim)};

  // Dense sampler returning max ratio across a list of constraints.
  auto denseMaxRatio = [](const Parameterizer& traj, const LinearConstraintPtrs& cs,
                          int n = 10001) {
    const Vector ts = Vector::LinSpaced(n, 0, traj.duration());
    Vectors q, qd, qdd, qddd;
    traj.evalDerivatives(ts, q, qd, qdd, qddd);
    std::vector<double> maxR(cs.size(), 0.0);
    for (int i = 0; i < n; ++i)
      for (std::size_t c = 0; c < cs.size(); ++c)
        maxR[c] = std::max(maxR[c], limitRatio(*cs[c], 0, q[i], qd[i], qdd[i], qddd[i]));
    return maxR;
  };

  // 1. ToolJerk on x-only vs x-and-y of planar 2R arm.
  const double tjMax = 15.0;
  LinearConstraintPtrs csX = base;
  csX.push_back(std::make_shared<constraint::ToolJerk>(jrk, Vector::Constant(1, tjMax),
                                                       constraint::ToolJerk::Axes{0}));
  LinearConstraintPtrs csXY = base;
  csXY.push_back(std::make_shared<constraint::ToolJerk>(jrk, Vector::Constant(2, tjMax)));

  algorithm::TOPPRA3 algoX(path, csX, withIntervals(100)), algoXY(path, csXY, withIntervals(100));
  EXPECT_EQ(algoX.computePathParameterization(), ReturnCode::OK);
  EXPECT_TRUE(algoX.parameterizationData().limits_satisfied);
  EXPECT_EQ(algoXY.computePathParameterization(), ReturnCode::OK);
  EXPECT_TRUE(algoXY.parameterizationData().limits_satisfied);
  const auto rX = denseMaxRatio(*algoX.makeParameterizer(), csX);
  const auto rXY = denseMaxRatio(*algoXY.makeParameterizer(), csXY);
  for (double r : rX) EXPECT_LE(r, 1.0 + 1e-3);
  for (double r : rXY) EXPECT_LE(r, 1.0 + 1e-3);
  EXPECT_GE(rXY[2], 0.95);  // tool jerk actually binds
  EXPECT_GT(algoXY.makeParameterizer()->duration(), algoX.makeParameterizer()->duration() * 1.005);

  // 2. ToolJerkNorm on planar 2R arm: sits strictly between outer and inner boxes.
  LinearConstraintPtrs csNorm = base;
  csNorm.push_back(std::make_shared<constraint::ToolJerkNorm>(jrk, tjMax));
  LinearConstraintPtrs csInner = base;
  csInner.push_back(
      std::make_shared<constraint::ToolJerk>(jrk, Vector::Constant(2, tjMax * std::sqrt(0.5))));
  algorithm::TOPPRA3 algoNorm(path, csNorm, withIntervals(100)),
      algoInner(path, csInner, withIntervals(100));
  EXPECT_EQ(algoNorm.computePathParameterization(), ReturnCode::OK);
  EXPECT_TRUE(algoNorm.parameterizationData().limits_satisfied);
  EXPECT_EQ(algoInner.computePathParameterization(), ReturnCode::OK);
  const auto rNorm = denseMaxRatio(*algoNorm.makeParameterizer(), csNorm);
  for (double r : rNorm) EXPECT_LE(r, 1.0 + 1e-3);
  EXPECT_GE(rNorm[2], 0.97);
  EXPECT_GT(algoNorm.makeParameterizer()->duration(),
            algoXY.makeParameterizer()->duration() * 1.005);
  EXPECT_LT(algoNorm.makeParameterizer()->duration(),
            algoInner.makeParameterizer()->duration() * 0.995);

  // 3. JointTorqueRate: analytic invDynDot vs finite-difference invDyn match!
  const Vector tdLim = (Vector(2) << 120.0, 50.0).finished();
  LinearConstraintPtrs csTrA = base, csTrF = base;
  csTrA.push_back(std::make_shared<constraint::JointTorqueRate>(tauDot, tdLim));
  csTrF.push_back(std::make_shared<constraint::JointTorqueRate>(tau, tdLim));
  algorithm::TOPPRA3 algoTrA(path, csTrA, withIntervals(100)),
      algoTrF(path, csTrF, withIntervals(100));
  EXPECT_EQ(algoTrA.computePathParameterization(), ReturnCode::OK);
  EXPECT_TRUE(algoTrA.parameterizationData().limits_satisfied);
  EXPECT_EQ(algoTrF.computePathParameterization(), ReturnCode::OK);
  EXPECT_TRUE(algoTrF.parameterizationData().limits_satisfied);
  const double dTrA = algoTrA.makeParameterizer()->duration();
  const double dTrF = algoTrF.makeParameterizer()->duration();
  EXPECT_NEAR(dTrA, dTrF, 1e-3 * dTrA);
  const auto rTrA = denseMaxRatio(*algoTrA.makeParameterizer(), csTrA);
  const auto rTrF = denseMaxRatio(*algoTrF.makeParameterizer(), csTrF);
  for (double r : rTrA) EXPECT_LE(r, 1.0 + 1e-3);
  for (double r : rTrF) EXPECT_LE(r, 1.0 + 1e-3);
  EXPECT_GE(rTrA[2], 0.95);  // torque rate binds

  // 4. Gravity-gradient-dominated JointTorqueRate (large E * sd term).
  TwoLinkDynamics heavy = dyn;
  heavy.g = 30.0;
  auto heavyTauDot = [&](const Vector& q, const Vector& qd, const Vector& qdd, const Vector& qddd) {
    return heavy.tauDot(q, qd, qdd, qddd);
  };
  LinearConstraintPtrs csGrav = base;
  csGrav.push_back(std::make_shared<constraint::JointTorqueRate>(
      heavyTauDot, (Vector(2) << 80.0, 30.0).finished()));
  algorithm::TOPPRA3 algoGrav(path, csGrav, withIntervals(100));
  EXPECT_EQ(algoGrav.computePathParameterization(), ReturnCode::OK);
  EXPECT_TRUE(algoGrav.parameterizationData().limits_satisfied);
  const auto rGrav = denseMaxRatio(*algoGrav.makeParameterizer(), csGrav);
  for (double r : rGrav) EXPECT_LE(r, 1.0 + 1e-3);

  // 5. All constraints combined simultaneously:
  //    JointVel + JointAcc + JointTorque + JointJerk + ToolVelNorm +
  //    ToolAccNorm + ToolJerkNorm + JointTorqueRate.
  LinearConstraintPtrs csAll{
      std::make_shared<constraint::JointVelocity>(vlim),
      std::make_shared<constraint::JointAcceleration>(alim),
      std::make_shared<constraint::JointTorque>(tau, Vector::Constant(2, 60.0)),
      std::make_shared<constraint::JointJerk>(Vector::Constant(2, 40.0)),
      std::make_shared<constraint::ToolVelocityNorm>(vel, 1.5),
      std::make_shared<constraint::ToolAccelerationNorm>(acc, 5.0),
      std::make_shared<constraint::ToolJerkNorm>(jrk, 20.0),
      std::make_shared<constraint::JointTorqueRate>(tauDot, tdLim)};
  algorithm::TOPPRA3 algoAll(path, csAll, withIntervals(100));
  EXPECT_EQ(algoAll.computePathParameterization(), ReturnCode::OK);
  EXPECT_TRUE(algoAll.parameterizationData().limits_satisfied);
  const auto rAll = denseMaxRatio(*algoAll.makeParameterizer(), csAll);
  for (double r : rAll) EXPECT_LE(r, 1.0 + 1e-3);
}

TEST(Constraints, ToolJerkNormHandlesStraightAndCurved3DPaths) {
  auto idJerk3 = [](const Vector&, const Vector&, const Vector&, const Vector& qddd) {
    return qddd;
  };
  // 1. 3D straight line: exact S-curve optimality.
  const Vector from = (Vector(3) << 0.1, -0.2, 0.3).finished();
  const Vector to = (Vector(3) << 0.9, 0.4, -0.1).finished();
  const auto line = straightLine(from, to);
  const double L = (to - from).norm();
  const double vmax = 0.8, amax = 2.0, jmax = 8.0;
  // Analytic S-curve duration for distance L with (vmax, amax, jmax):
  auto sCurveTime = [](double dist, double v, double a, double j) {
    auto accelT = [&](double vp) {
      return vp >= a * a / j ? vp / a + a / j : 2 * std::sqrt(vp / j);
    };
    if (dist >= v * accelT(v)) return accelT(v) + dist / v;
    double lo = 0, hi = v;
    for (int it = 0; it < 200; ++it) {
      const double mid = 0.5 * (lo + hi);
      (mid * accelT(mid) > dist ? hi : lo) = mid;
    }
    return 2 * accelT(lo);
  };
  const double Topt = sCurveTime(L, vmax, amax, jmax);
  for (int dirs : {12, 32}) {
    algorithm::TOPPRA3 algo(
        line,
        {std::make_shared<constraint::ToolVelocityNorm>(identityVelocity, vmax),
         std::make_shared<constraint::ToolAccelerationNorm>(identityAcceleration, amax),
         std::make_shared<constraint::ToolJerkNorm>(idJerk3, jmax, constraint::ToolJerkNorm::Axes(),
                                                    dirs)},
        withIntervals(200));
    EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
    EXPECT_TRUE(algo.parameterizationData().limits_satisfied);
    const ParameterizerPtr traj = algo.makeParameterizer();
    EXPECT_GE(traj->duration(), Topt * (1 - 2e-3));
    EXPECT_LE(traj->duration(), Topt * 1.02);
    const Vector ts = Vector::LinSpaced(10001, 0, traj->duration());
    Vectors q, qd, qdd, qddd;
    traj->evalDerivatives(ts, q, qd, qdd, qddd);
    double maxJ = 0;
    for (const Vector& jv : qddd) maxJ = std::max(maxJ, jv.norm());
    EXPECT_LE(maxJ, jmax * (1 + 1e-3));
    EXPECT_GE(maxJ, jmax * 0.98);
  }

  // 2. Spatial 3D curved path (helical twist, genuine 3D span of A, B, C).
  Vectors w3;
  const int nwp = 9;
  for (int i = 0; i < nwp; ++i) {
    const double t = 2.0 * M_PI * i / (nwp - 1);
    Vector p(3);
    p << 0.4 * std::cos(t), 0.4 * std::sin(t), 0.25 * t;
    w3.push_back(p);
  }
  const auto helix = PiecewisePolyPath::cubicSpline(w3, Vector::LinSpaced(nwp, 0, 1),
                                                    {BoundaryCond::Clamped, BoundaryCond::Clamped});
  double prevDur = infty;
  for (int dirs : {12, 32, 62}) {
    algorithm::TOPPRA3 algo(
        helix,
        {std::make_shared<constraint::ToolVelocityNorm>(identityVelocity, 1.5),
         std::make_shared<constraint::ToolAccelerationNorm>(identityAcceleration, 6.0),
         std::make_shared<constraint::ToolJerkNorm>(idJerk3, 12.0, constraint::ToolJerkNorm::Axes(),
                                                    dirs)},
        strictPlanOptions().withIntervals(120));
    EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
    EXPECT_TRUE(algo.parameterizationData().limits_satisfied);
    const ParameterizerPtr traj = algo.makeParameterizer();
    const Vector ts = Vector::LinSpaced(10001, 0, traj->duration());
    Vectors q, qd, qdd, qddd;
    traj->evalDerivatives(ts, q, qd, qdd, qddd);
    double maxJ = 0;
    for (const Vector& jv : qddd) maxJ = std::max(maxJ, jv.norm());
    EXPECT_LE(maxJ, 12.0 * (1 + 1e-3));
    EXPECT_LT(traj->duration(), prevDur);
    prevDur = traj->duration();
  }

  // 3. Infeasible constant offset in ToolJerkNorm fails cleanly.
  auto offsetJerk = [](const Vector&, const Vector&, const Vector&, const Vector& qddd) {
    Vector j = qddd;
    j[2] += 10.0;
    return j;
  };
  algorithm::TOPPRA3 impossible(
      line,
      {std::make_shared<constraint::JointVelocity>(Vector::Constant(3, 1.0)),
       std::make_shared<constraint::ToolJerkNorm>(offsetJerk, 5.0)},
      withIntervals(40));
  EXPECT_EQ(impossible.computePathParameterization(), ReturnCode::ERR_FAIL_JERK_REFINEMENT);

  // 4. Higher-dimensional (m > 3) ToolJerkNorm, 1D axis selection, infinite limit,
  //    feasible constant offset, and asymmetric/one-sided ToolJerk + scale-invariant JointTorqueRate.
  auto jerk6D = [](const Vector&, const Vector&, const Vector&, const Vector& qddd) {
    Vector j = Vector::Zero(6);
    j.head(3) = qddd;
    j[3] = 0.5 * qddd[0];
    j[4] = -0.3 * qddd[1];
    j[5] = 0.2 * qddd[2];
    return j;
  };
  algorithm::TOPPRA3 algo6D(
      helix,
      {std::make_shared<constraint::JointVelocity>(Vector::Constant(3, 1.5)),
       std::make_shared<constraint::JointAcceleration>(Vector::Constant(3, 6.0)),
       std::make_shared<constraint::ToolJerkNorm>(jerk6D, 12.0)},
      withIntervals(80));
  EXPECT_EQ(algo6D.computePathParameterization(), ReturnCode::OK);
  EXPECT_TRUE(algo6D.parameterizationData().limits_satisfied);

  // Single-axis (1D) ToolJerkNorm and infinite limit (no-op).
  algorithm::TOPPRA3 algo1D(
      helix,
      {std::make_shared<constraint::JointVelocity>(Vector::Constant(3, 1.5)),
       std::make_shared<constraint::JointAcceleration>(Vector::Constant(3, 6.0)),
       std::make_shared<constraint::ToolJerkNorm>(idJerk3, 10.0, constraint::ToolJerkNorm::Axes{0}),
       std::make_shared<constraint::ToolJerkNorm>(idJerk3, infty)},
      withIntervals(80));
  EXPECT_EQ(algo1D.computePathParameterization(), ReturnCode::OK);
  EXPECT_TRUE(algo1D.parameterizationData().limits_satisfied);

  // Feasible constant offset in ToolJerkNorm on a horizontal straight line.
  auto feasibleOffset = [](const Vector&, const Vector&, const Vector&, const Vector& qddd) {
    Vector j = qddd;
    j[2] += 3.0;
    return j;
  };
  const auto hline =
      straightLine((Vector(3) << 0, 0, 0).finished(), (Vector(3) << 0.8, 0.0, 0.0).finished());
  algorithm::TOPPRA3 withOffset(
      hline,
      {std::make_shared<constraint::JointVelocity>(Vector::Constant(3, 2.0)),
       std::make_shared<constraint::JointAcceleration>(Vector::Constant(3, 10.0)),
       std::make_shared<constraint::ToolJerkNorm>(feasibleOffset, 5.0)},
      withIntervals(80));
  EXPECT_EQ(withOffset.computePathParameterization(), ReturnCode::OK);
  EXPECT_TRUE(withOffset.parameterizationData().limits_satisfied);
  // Effective tangential limit is sqrt(5^2 - 3^2) = 4.0, matching analytic S-curve.
  {
    const auto traj = withOffset.makeParameterizer();
    const double ToptOff = sCurveTime(0.8, 2.0, 10.0, 4.0);
    EXPECT_GE(traj->duration(), ToptOff * (1 - 2e-3));
    EXPECT_LE(traj->duration(), ToptOff * 1.02);
    const Vector ts = Vector::LinSpaced(5001, 0, traj->duration());
    Vectors q, qd, qdd, qddd;
    traj->evalDerivatives(ts, q, qd, qdd, qddd);
    double maxNorm = 0;
    for (std::size_t i = 0; i < q.size(); ++i)
      maxNorm = std::max(maxNorm, feasibleOffset(q[i], qd[i], qdd[i], qddd[i]).norm());
    EXPECT_LE(maxNorm, 5.0 * (1 + 1e-3));
    EXPECT_GE(maxNorm, 4.95);
  }

  // Asymmetric / one-sided infinite ToolJerk limits.
  const Vector asymLo = (Vector(3) << -10.0, -infty, -15.0).finished();
  const Vector asymHi = (Vector(3) << 25.0, 12.0, infty).finished();
  algorithm::TOPPRA3 asymAlgo(
      helix,
      {std::make_shared<constraint::JointVelocity>(Vector::Constant(3, 1.5)),
       std::make_shared<constraint::JointAcceleration>(Vector::Constant(3, 6.0)),
       std::make_shared<constraint::ToolJerk>(idJerk3, constraint::Limits(asymLo, asymHi))},
      withIntervals(80));
  EXPECT_EQ(asymAlgo.computePathParameterization(), ReturnCode::OK);
  EXPECT_TRUE(asymAlgo.parameterizationData().limits_satisfied);

  // Path-parameter scale invariance for JointTorqueRate (FD mode).
  const TwoLinkDynamics dyn;
  auto invDyn = [&](const Vector& q_, const Vector& qd_, const Vector& qdd_) {
    return dyn.tau(q_, qd_, qdd_);
  };
  Vectors w2;
  w2.push_back((Vector(2) << 0.2, 0.4).finished());
  w2.push_back((Vector(2) << 1.1, 1.0).finished());
  w2.push_back((Vector(2) << 2.0, 0.6).finished());
  const auto p1 = PiecewisePolyPath::cubicSpline(w2, Vector::LinSpaced(3, 0, 1),
                                                 {BoundaryCond::Clamped, BoundaryCond::Clamped});
  const auto pScaled = PiecewisePolyPath::cubicSpline(
      w2, Vector::LinSpaced(3, 0, 1e3), {BoundaryCond::Clamped, BoundaryCond::Clamped});
  const LinearConstraintPtrs trCs{
      std::make_shared<constraint::JointVelocity>(Vector::Constant(2, 2.0)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(2, 6.0)),
      std::make_shared<constraint::JointTorqueRate>(invDyn, (Vector(2) << 100.0, 45.0).finished())};
  algorithm::TOPPRA3 tr1(p1, trCs, withIntervals(80)), tr2(pScaled, trCs, withIntervals(80));
  EXPECT_EQ(tr1.computePathParameterization(), ReturnCode::OK);
  EXPECT_EQ(tr2.computePathParameterization(), ReturnCode::OK);
  EXPECT_TRUE(tr1.parameterizationData().limits_satisfied);
  EXPECT_TRUE(tr2.parameterizationData().limits_satisfied);
  EXPECT_NEAR(tr1.makeParameterizer()->duration(), tr2.makeParameterizer()->duration(),
              1e-3 * tr1.makeParameterizer()->duration());

  // Missing computeThirdOrderParams override on an order()==3 subclass fails with ERR_UNKNOWN.
  struct UnimplementedThirdOrder : LinearConstraint {
    UnimplementedThirdOrder() : LinearConstraint(0, 0, true, false, false) {}
    int order() const override { return 3; }
    void computeParamsImpl(const GeometricPath&, const Vector&, Vectors&, Vectors&, Vectors&,
                           Matrices&, Vectors&, Bounds&, Bounds&) const override {}
  };
  algorithm::TOPPRA3 badThird(
      p1, {std::make_shared<constraint::JointVelocity>(Vector::Constant(2, 2.0)),
           std::make_shared<UnimplementedThirdOrder>()});
  EXPECT_EQ(badThird.computePathParameterization(), ReturnCode::ERR_UNKNOWN);
  EXPECT_NE(badThird.parameterizationData().message.find("computeThirdOrderParams"),
            std::string::npos);
}

TEST(Constraints, ToolAccelerationNormHandlesNonpositiveRadiusAndFourSides) {
  // 1. Downward-curving vertical circular arc in XZ passing through horizontal
  // crest at s = 0.5: q(s) = (r sin(theta), 0, r cos(theta)), theta in [-0.5, 0.5].
  const double r = 0.5, g = 9.81;
  auto verticalArc = [r](double theta_half) {
    Vectors w;
    const int n = 41;
    for (int i = 0; i < n; ++i) {
      const double th = -theta_half + 2 * theta_half * i / (n - 1);
      Vector p(3);
      p << r * std::sin(th), 0.0, r * std::cos(th);
      w.push_back(p);
    }
    return PiecewisePolyPath::cubicSpline(w, Vector::LinSpaced(n, 0, 1),
                                          {BoundaryCond::NotAKnot, BoundaryCond::NotAKnot});
  };
  const auto crestArc = verticalArc(0.5);
  auto constGravity = [g](const Vector&, const Vector&, const Vector& qdd) {
    Vector f = qdd;
    f[2] += g;
    return f;
  };
  // At s = 0.5 (horizontal crest): e1 = (1,0,0), e2 = (0,0,-1), c1 = 0,
  // c2 = -g = -9.81. With limit = 9.81, r2 == 0 and c2 != 0; with limit = 5.0,
  // r2 < 0 while R_sq = 25 > 0. Both have non-empty feasible speed ranges!
  {
    algorithm::TOPPRA atBoundary(
        crestArc, {std::make_shared<constraint::ToolAccelerationNorm>(constGravity, g)},
        withIntervals(40));
    EXPECT_EQ(atBoundary.computeFeasibleSets(), ReturnCode::OK);
    const Matrix& X = atBoundary.parameterizationData().feasible_sets;
    EXPECT_EQ(X(20, 0), 0);
    // Centripetal acceleration at crest is r * (theta_span)^2 * x = r * 1.0 * x;
    // |g - r * x| <= g => x <= 2 * g / r = 39.24.
    EXPECT_GT(X(20, 1), 0.9 * (2 * g / r));

    algorithm::TOPPRA belowGravity(
        crestArc, {std::make_shared<constraint::ToolAccelerationNorm>(constGravity, 5.0)},
        withIntervals(40));
    EXPECT_EQ(belowGravity.computeFeasibleSets(), ReturnCode::OK);
    const Matrix& X5 = belowGravity.parameterizationData().feasible_sets;
    EXPECT_GT(X5(20, 0), 0);
    EXPECT_GT(X5(20, 1), X5(20, 0));
  }

  // 2. Full rest-to-rest TOPPRA and TOPPRA3 on a downward-curving arc where
  // C(q) reaches |C| == 9.81 == limit right at the crest (r2 == 0, c2 == -9.81),
  // while |C(q)| < 9.81 away from the crest so rest-to-rest is feasible.
  {
    auto crestLoad = [g](const Vector& q, const Vector&, const Vector& qdd) {
      Vector f = qdd;
      f[2] += g * std::cos(q[0]);  // equals +9.81 at crest q[0] == 0
      return f;
    };
    const auto path = verticalArc(0.8);
    for (bool jerk : {false, true}) {
      auto tan = std::make_shared<constraint::ToolAccelerationNorm>(crestLoad, g);
      LinearConstraintPtrs cs{std::make_shared<constraint::JointVelocity>(Vector::Constant(3, 5.0)),
                              tan};
      if (jerk) cs.push_back(std::make_shared<constraint::JointJerk>(Vector::Constant(3, 200.0)));
      std::unique_ptr<PathParameterizationAlgorithm> algo;
      if (jerk)
        algo = std::make_unique<algorithm::TOPPRA3>(path, cs, withIntervals(80));
      else
        algo = std::make_unique<algorithm::TOPPRA>(path, cs, withIntervals(80));
      EXPECT_EQ(algo->computePathParameterization(), ReturnCode::OK);
      EXPECT_TRUE(algo->parameterizationData().limits_satisfied);
      // Strictly positive velocity over the crest s = 0.5 (where r2 == 0, c2 != 0).
      const Vector& x = algo->parameterizationData().path_velocities_squared;
      EXPECT_GT(x[x.size() / 2], 0);
      const ParameterizerPtr traj = algo->makeParameterizer();
      const NormExtrema m = sampleNorms(*traj, identityVelocity, crestLoad);
      EXPECT_LE(m.a, g * (1 + 2e-4));
    }
  }

  // 3. directions = 4 with 99% in-plane gravity (c2 = -0.99 * R at crest) must not
  // collapse the opposite arc of the inscribed polygon.
  {
    const double lim99 = g / 0.99;
    constraint::ToolAccelerationNorm poly4(constGravity, lim99, {}, 4);
    const Vector grid = Vector::LinSpaced(41, 0, 1);
    Vectors a, b, c, rhs;
    Matrices F;
    Bounds ub, xb;
    detail::computeRawParams(poly4, *crestArc, grid, a, b, c, F, rhs, ub, xb);
    // At the crest (index 20), R == lim99 and c2 == -0.99 * R.
    // Proportional allocation gives n_upper = 3, n_lower = 1, so every side
    // has g_k / R >= cos(pi/3) = 0.5 (vs 0.0706 with the old 50/50 split).
    EXPECT_GT(rhs[20].minCoeff() / lim99, 0.5);
    // Rest state (c1, c2) remains inside the polygon.
    EXPECT_LE((F[20] * c[20] - rhs[20]).maxCoeff(), 1e-12);

    // Full solve with directions = 4 stays well-conditioned and not collapsed vs directions = 32.
    const constraint::ToolAccelerationNorm::Axes allAxes;
    algorithm::TOPPRA algo4(
        crestArc,
        {std::make_shared<constraint::ToolAccelerationNorm>(constGravity, lim99, allAxes, 4)},
        withIntervals(80));
    algorithm::TOPPRA algo32(
        crestArc,
        {std::make_shared<constraint::ToolAccelerationNorm>(constGravity, lim99, allAxes, 32)},
        withIntervals(80));
    EXPECT_EQ(algo4.computePathParameterization(), ReturnCode::OK);
    EXPECT_EQ(algo32.computePathParameterization(), ReturnCode::OK);
    EXPECT_TRUE(algo4.parameterizationData().limits_satisfied);
    const double T4 = algo4.makeParameterizer()->duration();
    const double T32 = algo32.makeParameterizer()->duration();
    EXPECT_LT(T4, 1.5 * T32);
    const NormExtrema m4 = sampleNorms(*algo4.makeParameterizer(), identityVelocity, constGravity);
    EXPECT_LE(m4.a, lim99 * (1 + 2e-4));
  }
}

TEST(Constraints, ToolJerkNormHandlesDiskEdgesAndRejects4DSpan) {
  // 1. 2D span with static offset D = (0, d2):
  //    - |d2| == limit and |d2| > limit still have a non-empty disk (R_sq == limit^2 > 0),
  //      so G must be positive (not -1).
  //    - |d2| = 0.99 * limit with directions = 6 distributes sides proportionally so no arc
  //      collapses (every G_k / R > 0.7).
  const Vector q = Vector::Zero(2);
  const Vector dq = (Vector(2) << 1, 0).finished();
  const Vector ddq = (Vector(2) << 0, 1).finished();
  const Vector dddq = Vector::Zero(2);
  auto jerkWithOffset = [](double d2) {
    return [d2](const Vector&, const Vector&, const Vector&, const Vector& qddd) {
      Vector j = qddd;
      j[1] += d2;
      return j;
    };
  };
  {
    Vector Fa, Fb, Fc, Fe, Fd, G;
    // |d2| == limit (r2 == 0, d2 != 0)
    constraint::ToolJerkNorm atBoundary(jerkWithOffset(10.0), 10.0, {}, 6);
    atBoundary.computeThirdOrderParams(0, q, dq, ddq, dddq, Fa, Fb, Fc, Fe, Fd, G);
    EXPECT_GT(G.minCoeff(), 0);
    // Rest state (sddd=0, sd=0) lies right on the boundary vertex: Fd <= G.
    EXPECT_LE((Fd - G).maxCoeff(), 1e-12);

    // |d2| > limit while out-of-plane D is zero (r2 < 0, R_sq > 0)
    constraint::ToolJerkNorm beyondRest(jerkWithOffset(15.0), 10.0, {}, 6);
    beyondRest.computeThirdOrderParams(0, q, dq, ddq, dddq, Fa, Fb, Fc, Fe, Fd, G);
    EXPECT_GT(G.minCoeff(), 0);

    // |d2| = 0.99 * limit with directions = 6: proportional allocation gives n_upper = 1,
    // n_lower = 5, so every G_k / R >= cos(pi/5) ~ 0.809 (vs ~0.52 with 3/3 split).
    constraint::ToolJerkNorm nearBoundary(jerkWithOffset(-9.9), 10.0, {}, 6);
    nearBoundary.computeThirdOrderParams(0, q, dq, ddq, dddq, Fa, Fb, Fc, Fe, Fd, G);
    EXPECT_GT(G.minCoeff() / 10.0, 0.75);
    EXPECT_LE((Fd - G).maxCoeff(), 1e-12);
  }

  // 2. For m > 3, a 3D dynamic span (E == 0) succeeds, whereas a genuinely 4D
  //    span with E orthogonal to span(A, B, C) throws std::invalid_argument.
  {
    const Vector q4 = Vector::Zero(4);
    const Vector dq4 = (Vector(4) << 1, 0, 0, 0).finished();
    const Vector ddq4 = (Vector(4) << 0, 1, 0, 0).finished();
    const Vector dddq4 = (Vector(4) << 0, 0, 1, 0).finished();
    auto pure4D = [](const Vector&, const Vector&, const Vector&, const Vector& qddd) {
      return qddd;
    };
    auto span4D = [](const Vector&, const Vector& qd, const Vector&, const Vector& qddd) {
      Vector j = qddd;
      j[3] += qd[0];  // linear-in-sd E along e4, orthogonal to A, B, C in span(e1, e2, e3)
      return j;
    };
    Vector Fa, Fb, Fc, Fe, Fd, G;
    constraint::ToolJerkNorm ok3D(pure4D, 10.0, {}, 12);
    ok3D.computeThirdOrderParams(0, q4, dq4, ddq4, dddq4, Fa, Fb, Fc, Fe, Fd, G);
    EXPECT_GT(G.minCoeff(), 0);

    constraint::ToolJerkNorm bad4D(span4D, 10.0, {}, 12);
    EXPECT_ANY_THROW(bad4D.computeThirdOrderParams(0, q4, dq4, ddq4, dddq4, Fa, Fb, Fc, Fe, Fd, G));
  }
}

// TOPPRA3 interpolates each ToolJerkNorm row linearly over an interval, so
// row r must be the same polygon side at both ends: when the jerk at rest
// varies, the split of the sides between the arcs must not change within an
// interval, or the interpolated polygon leaves the disk |j| <= limit.
TEST(Constraints, ToolJerkNormRowsStayInscribedWithVaryingJerkAtRest) {
  // One joint on q(s) = s, tool jerk j = (qddd, qd^3 + g(q)): A = (1, 0),
  // C = (0, 1), B = E = 0, and jerk at rest D = (0, g(s)) varying along s.
  for (int K : {6, 8, 32}) {
    for (const auto& g :
         {std::make_pair(0.10, 0.50), std::make_pair(0.20, 0.70), std::make_pair(-0.50, 0.30),
          std::make_pair(0.00, 0.90), std::make_pair(0.30, 0.33), std::make_pair(-0.90, 0.90),
          // |g| >= limit: the chord through the jerk at rest
          // degenerates at both ends.
          std::make_pair(1.00, 1.20), std::make_pair(-1.20, 1.20)}) {
      const value_type g0 = g.first, g1 = g.second, limit = 1.0;
      auto jerk = [g0, g1](const Vector& q, const Vector& qd, const Vector&, const Vector& qddd) {
        Vector j(2);
        j << qddd[0], qd[0] * qd[0] * qd[0] + g0 + (g1 - g0) * q[0];
        return j;
      };
      const constraint::ToolJerkNorm tjn(jerk, limit, {}, K);
      const GeometricPathPtr path = PiecewisePolyPath::cubicSpline(
          {Vector::Zero(1), Vector::Ones(1)}, (Vector(2) << 0, 1).finished());
      const Vector grid = (Vector(2) << 0, 1).finished();
      const Vectors q{Vector::Zero(1), Vector::Ones(1)}, dq{Vector::Ones(1), Vector::Ones(1)},
          ddq{Vector::Zero(1), Vector::Zero(1)}, dddq{Vector::Zero(1)};
      Vectors Fa, Fb, Fc, Fe, Fd, G;
      tjn.computeThirdOrderIntervalParams(*path, grid, q, dq, ddq, dddq, dddq, Fa, Fb, Fc, Fe, Fd,
                                          G);
      // Row r in the variables x = (sddd, sd^3): Fa x1 + Fc x2 <= G - Fd, with
      // (Fa, Fc) the unit normal of a side of the polygon inscribed in the
      // disk |(x1, x2 + g(s))| <= limit.
      // Interpolate the rows at interior points as TOPPRA3 does and check
      // that the polygon stays inside the disk |(x1, x2 + g(s))| <= limit:
      // rays from the disk center must leave the polygon within the limit.
      value_type worstReach = 0;
      for (value_type lam : {0.25, 0.5, 0.75}) {
        const value_type gl = g0 + lam * (g1 - g0);
        for (int iu = 0; iu < 720; ++iu) {
          const value_type th = 2 * M_PI * iu / 720;
          const value_type u1 = std::cos(th), u2 = std::sin(th);
          value_type reach = std::numeric_limits<value_type>::infinity();
          for (Eigen::Index r = 0; r < K; ++r) {
            const value_type fa = Fa[0][r] + lam * (Fa[1][r] - Fa[0][r]);
            const value_type fc = Fc[0][r] + lam * (Fc[1][r] - Fc[0][r]);
            const value_type fd = Fd[0][r] + lam * (Fd[1][r] - Fd[0][r]);
            const value_type gr = G[0][r] + lam * (G[1][r] - G[0][r]);
            const value_type slope = fa * u1 + fc * u2;
            if (slope > 1e-12) reach = std::min(reach, (gr - fd + fc * gl) / slope);
          }
          worstReach = std::max(worstReach, reach / limit);
        }
      }
      if (worstReach > 1 + 1e-6)
        std::cerr << "  K = " << K << ", g: " << g0 << " -> " << g1
                  << ": interpolated polygon reaches " << worstReach << " x limit\n";
      EXPECT_LE(worstReach, 1 + 1e-6);
    }
  }
}

TEST(Constraints, Toppra3UsesOverriddenJointJerkRows) {
  struct InfeasibleJerk : constraint::JointJerk {
    using JointJerk::JointJerk;

    void computeThirdOrderParams(value_type, const Vector&, const Vector&, const Vector&,
                                 const Vector&, Vector& Fa, Vector& Fb, Vector& Fc, Vector& Fe,
                                 Vector& Fd, Vector& G) const override {
      Fa = Fb = Fc = Fe = Fd = Vector::Zero(2);
      G = Vector::Constant(2, -1);
    }
  };
  const auto path = PiecewisePolyPath::cubicSpline({Vector::Zero(1), Vector::Ones(1)});
  const LinearConstraintPtrs cs{
      std::make_shared<constraint::JointVelocity>(Vector::Ones(1)),
      std::make_shared<constraint::JointAcceleration>(Vector::Ones(1)),
      std::make_shared<InfeasibleJerk>(Vector::Constant(1, 100)),
  };
  EXPECT_EQ(plan(path, cs).status(), ReturnCode::ERR_FAIL_JERK_REFINEMENT);
}

TEST(Constraints, JointJerkSupportsZeroBoundsSubclassesAndScaledOverloads) {
  // JointJerk is not final and allows 0 bounds (and scale(s) == 0).
  struct SubJerk : constraint::JointJerk {
    using JointJerk::JointJerk;
  };
  const SubJerk zeroUpper(constraint::Limits(Vector::Constant(2, -5.0), Vector::Zero(2)));
  EXPECT_TRUE(zeroUpper.lowerLimit().has_value() && zeroUpper.upperLimit().has_value());
  const constraint::JointJerk zeroSym(Vector::Zero(2));
  EXPECT_EQ(
      limitRatio(zeroSym, 0, Vector::Zero(2), Vector::Zero(2), Vector::Zero(2), Vector::Zero(2)),
      0.0);
  EXPECT_TRUE(std::isinf(
      limitRatio(zeroSym, 0, Vector::Zero(2), Vector::Zero(2), Vector::Zero(2), Vector::Ones(2))));
  // Symmetric zero limits do not print "-0".
  {
    const constraint::JointJerk halfZero((Vector(2) << 0.0, 1.0).finished());
    std::ostringstream oss;
    halfZero.print(oss);
    EXPECT_EQ(oss.str().find("-0"), std::string::npos);
    EXPECT_FALSE(std::signbit((*halfZero.lowerLimit())[0]));
  }
  // Infeasible zero jerk limit on a moving joint returns ERR_LIMITS_NOT_SATISFIED (never throws).
  {
    const auto line = PiecewisePolyPath::cubicSpline({Vector::Zero(2), Vector::Ones(2)});
    const LinearConstraintPtrs cs{
        std::make_shared<constraint::JointVelocity>(Vector::Ones(2)),
        std::make_shared<constraint::JointAcceleration>(Vector::Constant(2, 2.0)),
        std::make_shared<constraint::JointJerk>((Vector(2) << 0.0, 10.0).finished()),
    };
    algorithm::TOPPRA3 algo(line, cs);
    const ReturnCode rc = algo.computePathParameterization();
    EXPECT_TRUE(
        (rc == ReturnCode::ERR_LIMITS_NOT_SATISFIED || rc == ReturnCode::ERR_FAIL_JERK_REFINEMENT));
    const PlanResult res = plan(line, cs);
    EXPECT_FALSE(res.ok());
    EXPECT_NE(res.status(), ReturnCode::ERR_INVALID_INPUT);
    EXPECT_TRUE((res.status() == ReturnCode::ERR_LIMITS_NOT_SATISFIED ||
                 res.status() == ReturnCode::ERR_FAIL_JERK_REFINEMENT));
  }
  // maxLimitRatio default sampling matches explicit fine sampling.
  {
    const auto line = PiecewisePolyPath::cubicSpline({Vector::Zero(2), Vector::Ones(2)});
    auto vel = std::make_shared<constraint::JointVelocity>(Vector::Constant(2, 1.5));
    auto acc = std::make_shared<constraint::JointAcceleration>(Vector::Constant(2, 4.0));
    const PlanResult res = plan(line, {vel, acc});
    ASSERT_TRUE(res.ok());
    const value_type rDefault = vel->maxLimitRatio(*res.trajectory);
    const value_type rFine =
        vel->limitRatios(*res.trajectory, Vector::LinSpaced(501, 0, res.trajectory->duration()))
            .maxCoeff();
    EXPECT_NEAR(rDefault, rFine, 1e-3);
    EXPECT_ANY_THROW(vel->maxLimitRatio(*res.trajectory, 0));
  }
  const constraint::JointJerk scaledToZero(
      constraint::Limits(Vector::Constant(2, 10.0)).scaled([](value_type s) {
        return s < 0.5 ? 0.0 : 1.0;
      }));
  EXPECT_TRUE(!scaledToZero.lowerLimit().has_value() && !scaledToZero.upperLimit().has_value());
  EXPECT_EQ(scaledToZero.limitsAt(0.2).second, Vector::Zero(2));
  EXPECT_EQ(scaledToZero.limitsAt(0.8).second, Vector::Constant(2, 10.0));

  // Symmetric scaled overloads on Tool*, Tool*Norm, JointTorque, JointTorqueRate.
  auto half = [](value_type) { return 0.5; };
  auto id2 = [](const Vector&, const Vector& qd) { return qd; };
  auto id3 = [](const Vector&, const Vector&, const Vector& qdd) { return qdd; };
  auto id4 = [](const Vector&, const Vector&, const Vector&, const Vector& qddd) { return qddd; };
  const Vector lim = Vector::Constant(2, 4.0);
  const constraint::ToolVelocity tv(id2, constraint::Limits(lim).scaled(half));
  const constraint::ToolAcceleration ta(id3, constraint::Limits(lim).scaled(half));
  const constraint::ToolJerk tj(id4, constraint::Limits(lim).scaled(half));
  const constraint::ToolVelocityNorm tvn(id2, constraint::scaledLimit(4.0, half));
  const constraint::ToolAccelerationNorm tan(id3, constraint::scaledLimit(4.0, half));
  const constraint::ToolJerkNorm tjn(id4, constraint::scaledLimit(4.0, half));
  const constraint::JointTorque jt(id3, constraint::Limits(lim).scaled(half));
  const constraint::JointTorqueRate jtr1(id3, constraint::Limits(lim).scaled(half));
  const constraint::JointTorqueRate jtr2(id4, constraint::Limits(lim).scaled(half));
  EXPECT_TRUE(!tv.lowerLimit().has_value() && tv.limitsAt(0.5).second == 0.5 * lim);
  EXPECT_TRUE(!ta.lowerLimit().has_value() && ta.limitsAt(0.5).second == 0.5 * lim);
  EXPECT_TRUE(!tj.lowerLimit().has_value() && tj.limitsAt(0.5).second == 0.5 * lim);
  EXPECT_TRUE(!tvn.limit().has_value() && tvn.limitAt(0.5) == 2.0);
  EXPECT_TRUE(!tan.limit().has_value() && tan.limitAt(0.5) == 2.0);
  EXPECT_TRUE(!tjn.limit().has_value() && tjn.limitAt(0.5) == 2.0);
  EXPECT_TRUE(!jt.lowerLimit().has_value() && jt.limitsAt(0.5).second == 0.5 * lim);
  EXPECT_TRUE(!jtr1.lowerLimit().has_value() && jtr1.limitsAt(0.5).second == 0.5 * lim);
  EXPECT_TRUE(!jtr2.lowerLimit().has_value() && jtr2.limitsAt(0.5).second == 0.5 * lim);
}

TEST(Constraints, DirectScaledLimitsMatchCallbackOnEdgeCases) {
  // Asymmetric bounds including infinite, zero, and zero-excluding components.
  Vector lo(4), hi(4);
  lo << -4.0, -infty, 0.0, 2.0;
  hi << 8.0, 5.0, 0.0, 6.0;
  auto scaleFn = [](value_type s) {
    if (s < 0.25) return value_type(0.0);
    if (s < 0.5) return std::numeric_limits<value_type>::denorm_min();
    return 0.5 + s;
  };
  const constraint::Limits direct = constraint::Limits(lo, hi).scaled(scaleFn);
  EXPECT_TRUE(direct.varies());
  EXPECT_TRUE(detail::LimitsAccess::isScaled(direct));
  EXPECT_EQ(direct.lower().size(), 0);
  EXPECT_EQ(direct.upper().size(), 0);
  EXPECT_EQ(detail::LimitsAccess::baseLower(direct), lo);
  EXPECT_EQ(detail::LimitsAccess::baseUpper(direct), hi);

  // Compare direct scaled path against a general BoundsLimitFn callback.
  const constraint::Limits general(4, constraint::scaledLimits(lo, hi, scaleFn));
  const constraint::JointVelocity vDirect(direct);
  const constraint::JointVelocity vGeneral(general);

  Vector s(5);
  s << 0.1, 0.3, 0.5, 0.75, 1.0;
  Matrix q = Matrix::Zero(4, 5), qd(4, 5), qdd = Matrix::Zero(4, 5), qddd = Matrix::Zero(4, 5);
  qd.col(0) << 0.0, -10.0, 0.0, 0.0;
  qd.col(1) << 1.0, -2.0, 1.0, 3.0;
  qd.col(2) << 4.0, -100.0, 0.0, 3.0;
  qd.col(3) << -5.0, 6.25, 0.0, 5.0;
  qd.col(4) << 12.0, 7.5, 0.0, 1.5;

  Matrix rDirect, rGeneral;
  vDirect.limitRatios(s, q, qd, qdd, qddd, rDirect);
  vGeneral.limitRatios(s, q, qd, qdd, qddd, rGeneral);
  ASSERT_EQ(rDirect.rows(), rGeneral.rows());
  ASSERT_EQ(rDirect.cols(), rGeneral.cols());
  for (Eigen::Index i = 0; i < rDirect.cols(); ++i) {
    for (Eigen::Index j = 0; j < rDirect.rows(); ++j) {
      if (std::isinf(rGeneral(j, i)))
        EXPECT_TRUE(std::isinf(rDirect(j, i))) << "at (" << j << ", " << i << ")";
      else
        EXPECT_NEAR(rDirect(j, i), rGeneral(j, i), 1e-12) << "at (" << j << ", " << i << ")";
    }
  }

  // Also test the fast reciprocal path (bounds containing zero) with infinite + zero bounds.
  Vector lo2(3), hi2(3);
  lo2 << -4.0, -infty, 0.0;
  hi2 << 8.0, 5.0, 6.0;
  const constraint::JointAcceleration aDirect(constraint::Limits(lo2, hi2).scaled(scaleFn));
  const constraint::JointAcceleration aGeneral(
      constraint::Limits(3, constraint::scaledLimits(lo2, hi2, scaleFn)));
  Matrix q2 = Matrix::Zero(3, 5), qdd2(3, 5);
  qdd2.col(0) << 0.0, -10.0, 0.0;
  qdd2.col(1) << 1.0, -2.0, 1.0;
  qdd2.col(2) << 4.0, -100.0, -1.0;
  qdd2.col(3) << -5.0, 6.25, 3.0;
  qdd2.col(4) << 12.0, 7.5, 0.0;
  aDirect.limitRatios(s, q2, q2, qdd2, q2, rDirect);
  aGeneral.limitRatios(s, q2, q2, qdd2, q2, rGeneral);
  for (Eigen::Index i = 0; i < rDirect.cols(); ++i) {
    for (Eigen::Index j = 0; j < rDirect.rows(); ++j) {
      if (std::isinf(rGeneral(j, i)))
        EXPECT_TRUE(std::isinf(rDirect(j, i))) << "at (" << j << ", " << i << ")";
      else
        EXPECT_NEAR(rDirect(j, i), rGeneral(j, i), 1e-12) << "at (" << j << ", " << i << ")";
    }
  }

  // limitsInto matches limitsAt and rejects mismatched output buffer sizes.
  Vector outLo(4), outHi(4);
  for (Eigen::Index i = 0; i < s.size(); ++i) {
    vDirect.limitsInto(s[i], outLo, outHi);
    const auto expected = vDirect.limitsAt(s[i]);
    EXPECT_EQ(outLo, expected.first);
    EXPECT_EQ(outHi, expected.second);
  }
  Vector wrongLo, wrongHi(3);
  EXPECT_THROW(vDirect.limitsInto(0.0, wrongLo, outHi), std::invalid_argument);
  EXPECT_THROW(vDirect.limitsInto(0.0, outLo, wrongHi), std::invalid_argument);
  EXPECT_THROW(vGeneral.limitsInto(0.0, wrongLo, wrongHi), std::invalid_argument);
}

TEST(Constraints, PiecewiseLinearScalePointsAndSteps) {
  Vector pos(6), fac(6);
  // Ramp up [0.2, 0.3], flat [0.3, 0.7], step down at 0.7, flat [0.7, 1.0].
  pos << 0.2, 0.3, 0.7, 0.7, 0.9, 1.0;
  fac << 0.3, 1.0, 1.0, 0.4, 0.4, 0.2;
  const Vector vlim = Vector::Constant(2, 4.0);
  const constraint::Limits lim = constraint::Limits(vlim).scaled(pos, fac);
  EXPECT_TRUE(lim.varies());
  EXPECT_TRUE(detail::LimitsAccess::isScaled(lim));
  EXPECT_TRUE(detail::LimitsAccess::hasScalePoints(lim));
  const constraint::JointVelocity vel(lim);

  // Clamped outside range, linear inside ramp, right-hand side at step knot.
  EXPECT_NEAR(vel.limitsAt(0.0).second[0], 1.2, 1e-12);
  EXPECT_NEAR(vel.limitsAt(0.25).second[0], 2.6, 1e-12);
  EXPECT_NEAR(vel.limitsAt(0.5).second[0], 4.0, 1e-12);
  EXPECT_NEAR(vel.limitsAt(0.7).second[0], 1.6, 1e-12);
  EXPECT_NEAR(vel.limitsAt(0.95).second[0], 1.2, 1e-12);
  EXPECT_NEAR(vel.limitsAt(1.5).second[0], 0.8, 1e-12);

  // Batched ratios match scalar limitsAt for both sorted and unsorted s.
  Vector s(6);
  s << 0.0, 0.25, 0.5, 0.7, 0.95, 1.5;
  Matrix q = Matrix::Zero(2, 6), qd = Matrix::Constant(2, 6, 2.0), qdd = Matrix::Zero(2, 6),
         qddd = Matrix::Zero(2, 6), ratios;
  vel.limitRatios(s, q, qd, qdd, qddd, ratios);
  for (Eigen::Index i = 0; i < s.size(); ++i)
    EXPECT_NEAR(ratios(0, i), 2.0 / vel.limitsAt(s[i]).second[0], 1e-12);

  Vector sUnsorted(6);
  sUnsorted << 0.95, 0.0, 0.7, 0.25, 1.5, 0.5;
  vel.limitRatios(sUnsorted, q, qd, qdd, qddd, ratios);
  for (Eigen::Index i = 0; i < sUnsorted.size(); ++i)
    EXPECT_NEAR(ratios(0, i), 2.0 / vel.limitsAt(sUnsorted[i]).second[0], 1e-12);

  // Norm scaledLimit overload.
  auto normFn = constraint::scaledLimit(10.0, pos, fac);
  EXPECT_NEAR(normFn(0.25), 6.5, 1e-12);
  EXPECT_NEAR(normFn(0.7), 4.0, 1e-12);

  // Validation errors.
  EXPECT_THROW(constraint::piecewiseLinearScale(Vector(), Vector()), std::invalid_argument);
  EXPECT_THROW(constraint::piecewiseLinearScale(Vector::Zero(2), Vector::Ones(3)),
               std::invalid_argument);
  Vector badOrder(2);
  badOrder << 1.0, 0.5;
  EXPECT_THROW(constraint::piecewiseLinearScale(badOrder, Vector::Ones(2)), std::invalid_argument);
  Vector negFac(2);
  negFac << 1.0, -0.1;
  EXPECT_THROW(constraint::piecewiseLinearScale(Vector::LinSpaced(2, 0, 1), negFac),
               std::invalid_argument);

  // Duplicate first knot: non-monotonic s revisiting kp[0] must use kv[0], not kv[1].
  {
    Vector dupPos(3), dupFac(3);
    dupPos << 0.0, 0.0, 1.0;
    dupFac << 2.0, 1.0, 1.0;
    const constraint::JointVelocity dupVel(constraint::Limits(vlim).scaled(dupPos, dupFac));
    Vector sRev(3);
    sRev << 0.5, 0.0, 0.25;
    Matrix qdRev(2, 3), emptyMat(0, 3), dupRatios;
    qdRev.setOnes();
    dupVel.limitRatios(sRev, emptyMat, qdRev, emptyMat, emptyMat, dupRatios);
    EXPECT_NEAR(dupRatios(0, 0), 1.0 / (1.0 * vlim[0]), 1e-12);
    EXPECT_NEAR(dupRatios(0, 1), 1.0 / (2.0 * vlim[0]), 1e-12);
    EXPECT_NEAR(dupRatios(1, 1), 1.0 / (2.0 * vlim[1]), 1e-12);
    EXPECT_NEAR(dupRatios(0, 2), 1.0 / (1.0 * vlim[0]), 1e-12);
  }

  // NaN path positions must throw cleanly rather than reading past the knot arrays.
  const double nan = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(vel.limitsAt(nan), std::invalid_argument);
  EXPECT_THROW(normFn(nan), std::invalid_argument);
  Vector sNan(2);
  sNan << 0.5, nan;
  Matrix q2 = Matrix::Zero(2, 2), qd2 = Matrix::Ones(2, 2);
  EXPECT_THROW(vel.limitRatios(sNan, q2, qd2, q2, q2, ratios), std::invalid_argument);

  // Precondition checks on evalScales / writeScaledBounds.
  const constraint::JointVelocity unscaled(vlim);
  Vector scalesOut;
  EXPECT_THROW(detail::ConstraintAccess::evalScales(unscaled, s, scalesOut), std::logic_error);
  Vector lo2(2), hi2(2), badLo(1);
  EXPECT_THROW(detail::ConstraintAccess::writeScaledBounds(vel, -0.5, lo2, hi2),
               std::invalid_argument);
  EXPECT_THROW(detail::ConstraintAccess::writeScaledBounds(vel, nan, lo2, hi2),
               std::invalid_argument);
  EXPECT_THROW(detail::ConstraintAccess::writeScaledBounds(vel, 1.0, badLo, hi2),
               std::invalid_argument);
  const constraint::JointVelocity generalVarying(
      constraint::Limits(2, [&](value_type) { return std::make_pair(Vector(-vlim), vlim); }));
  EXPECT_THROW(detail::ConstraintAccess::writeScaledBounds(generalVarying, 1.0, lo2, hi2),
               std::logic_error);
}

TEST(Constraints, RequiredDerivativesSkipsUnusedOrders) {
  const Vector lim = Vector::Ones(3);
  const constraint::JointVelocity vel(lim);
  const constraint::JointAcceleration acc(lim);
  const constraint::JointJerk jerk(lim);
  auto idyn = [](const Vector& q, const Vector& qd, const Vector& qdd) {
    return Vector(q + qd + qdd);
  };
  const constraint::JointTorque torque(idyn, lim);
  auto tvel = [](const Vector&, const Vector& qd) { return qd; };
  auto tacc = [](const Vector&, const Vector&, const Vector& qdd) { return qdd; };
  const constraint::ToolVelocity toolVel(tvel, lim);
  const constraint::ToolVelocityNorm toolVelNorm(tvel, 1.0);
  const constraint::ToolAcceleration toolAcc(tacc, lim);
  const constraint::ToolAccelerationNorm toolAccNorm(tacc, 1.0);

  EXPECT_EQ(vel.requiredDerivatives(), LinearConstraint::kNeedQd);
  EXPECT_EQ(acc.requiredDerivatives(), LinearConstraint::kNeedQdd);
  EXPECT_EQ(jerk.requiredDerivatives(), LinearConstraint::kNeedQddd);
  EXPECT_EQ(torque.requiredDerivatives(),
            LinearConstraint::kNeedQ | LinearConstraint::kNeedQd | LinearConstraint::kNeedQdd);
  EXPECT_EQ(toolVel.requiredDerivatives(), LinearConstraint::kNeedQ | LinearConstraint::kNeedQd);
  EXPECT_EQ(toolVelNorm.requiredDerivatives(),
            LinearConstraint::kNeedQ | LinearConstraint::kNeedQd);
  EXPECT_EQ(toolAcc.requiredDerivatives(),
            LinearConstraint::kNeedQ | LinearConstraint::kNeedQd | LinearConstraint::kNeedQdd);
  EXPECT_EQ(toolAccNorm.requiredDerivatives(),
            LinearConstraint::kNeedQ | LinearConstraint::kNeedQd | LinearConstraint::kNeedQdd);

  // Custom path counting evalColumns calls by derivative order.
  struct CountingPath : GeometricPath {
    explicit CountingPath(GeometricPathPtr inner)
        : GeometricPath(inner->dof(), inner->configSize()), inner(std::move(inner)) {}
    Bound pathInterval() const override { return inner->pathInterval(); }
    Vector evalSingle(value_type pos, int order) const override {
      return inner->evalSingle(pos, order);
    }
    void evalColumns(const Vector& positions, int order, Eigen::Ref<Matrix> out) const override {
      ++columnCalls[order];
      inner->evalColumns(positions, order, out);
    }
    GeometricPathPtr inner;
    mutable int columnCalls[4] = {0, 0, 0, 0};
  };

  const GeometricPathPtr poly = randomPath(3, 5, 42);
  auto counting = std::make_shared<CountingPath>(poly);
  auto velPtr = std::make_shared<constraint::JointVelocity>(Vector::Constant(3, 1.5));
  auto accPtr = std::make_shared<constraint::JointAcceleration>(Vector::Constant(3, 3.0));
  PlanOptions opt;
  opt.intervals = 40;
  algorithm::TOPPRA algo(counting, {velPtr, accPtr}, opt);
  ASSERT_EQ(algo.computePathParameterization(), ReturnCode::OK);
  EXPECT_EQ(counting->columnCalls[0], 0);
  EXPECT_GT(counting->columnCalls[1], 0);
  EXPECT_GT(counting->columnCalls[2], 0);
  EXPECT_EQ(counting->columnCalls[3], 0);

  // Masked limitRatios(traj, times) matches full evalDerivatives on PiecewisePolyPath too.
  algorithm::TOPPRA algoPoly(poly, {velPtr, accPtr}, opt);
  ASSERT_EQ(algoPoly.computePathParameterization(), ReturnCode::OK);
  const auto traj = algoPoly.makeParameterizer();
  const Vector times = Vector::LinSpaced(51, -0.05, traj->duration() + 0.05);
  Matrix q(3, times.size()), qd(3, times.size()), qdd(3, times.size()), qddd(3, times.size());
  Vector s;
  traj->evalDerivatives(times, q, qd, qdd, qddd, &s);
  Matrix refVel, refAcc, refJerk;
  velPtr->limitRatios(s, q, qd, qdd, qddd, refVel);
  accPtr->limitRatios(s, q, qd, qdd, qddd, refAcc);
  jerk.limitRatios(s, q, qd, qdd, qddd, refJerk);
  EXPECT_TRUE(velPtr->limitRatios(*traj, times).isApprox(refVel, 1e-12));
  EXPECT_TRUE(accPtr->limitRatios(*traj, times).isApprox(refAcc, 1e-12));
  EXPECT_TRUE(jerk.limitRatios(*traj, times).isApprox(refJerk, 1e-12));

  // Custom LinearConstraint without requiredDerivatives override still receives all four matrices.
  struct InspectingConstraint : LinearConstraint {
    InspectingConstraint() : LinearConstraint(0, 0, true, false, false) {}
    using LinearConstraint::limitRatios;
    void limitRatios(const Eigen::Ref<const Vector>& s, const Eigen::Ref<const Matrix>& q,
                     const Eigen::Ref<const Matrix>& qd, const Eigen::Ref<const Matrix>& qdd,
                     const Eigen::Ref<const Matrix>& qddd, Matrix& ratios) const override {
      sawAllFour =
          sawAllFour && q.rows() == 3 && qd.rows() == 3 && qdd.rows() == 3 && qddd.rows() == 3;
      ratios.setConstant(1, s.size(), 0.25);
    }
    void computeParamsImpl(const GeometricPath&, const Vector&, Vectors&, Vectors&, Vectors&,
                           Matrices&, Vectors&, Bounds&, Bounds&) const override {}
    mutable bool sawAllFour = true;
  };
  auto custom = std::make_shared<InspectingConstraint>();
  PlanOptions opt2;
  opt2.intervals = 20;
  algorithm::TOPPRA algoCustom(poly, {velPtr, accPtr, custom}, opt2);
  ASSERT_EQ(algoCustom.computePathParameterization(), ReturnCode::OK);
  EXPECT_TRUE(custom->sawAllFour);

  // Velocity-only plan over a custom (non-PiecewisePolyPath) path: must not touch p2 scratch
  // (aborted in Debug builds under Eigen column bounds checks).
  auto countingVelOnly = std::make_shared<CountingPath>(poly);
  algorithm::TOPPRA algoVelOnly(countingVelOnly, {velPtr}, opt2);
  ASSERT_EQ(algoVelOnly.computePathParameterization(), ReturnCode::OK);
  EXPECT_EQ(countingVelOnly->columnCalls[0], 0);
  EXPECT_GT(countingVelOnly->columnCalls[1], 0);
  EXPECT_EQ(countingVelOnly->columnCalls[2], 0);
  EXPECT_EQ(countingVelOnly->columnCalls[3], 0);

  // Custom constraint requesting any 4-bit derivative mask (in particular kNeedQ combined with
  // JointAcceleration's kNeedQdd, hitting evalPolyBatchMaskedRuntime without sddd) on both
  // PiecewisePolyPath and a custom GeometricPath.
  struct MaskedConstraint : LinearConstraint {
    explicit MaskedConstraint(unsigned mask)
        : LinearConstraint(0, 0, true, false, false), mask(mask) {}
    unsigned requiredDerivatives() const override { return mask; }
    using LinearConstraint::limitRatios;
    void limitRatios(const Eigen::Ref<const Vector>& s, const Eigen::Ref<const Matrix>& q,
                     const Eigen::Ref<const Matrix>& qd, const Eigen::Ref<const Matrix>& qdd,
                     const Eigen::Ref<const Matrix>& qddd, Matrix& ratios) const override {
      seenQ = seenQ && (!(mask & kNeedQ) || (q.rows() == 3 && q.allFinite()));
      seenQd = seenQd && (!(mask & kNeedQd) || (qd.rows() == 3 && qd.allFinite()));
      seenQdd = seenQdd && (!(mask & kNeedQdd) || (qdd.rows() == 3 && qdd.allFinite()));
      seenQddd = seenQddd && (!(mask & kNeedQddd) || (qddd.rows() == 3 && qddd.allFinite()));
      ratios.setConstant(1, s.size(), 0.25);
    }
    void computeParamsImpl(const GeometricPath&, const Vector&, Vectors&, Vectors&, Vectors&,
                           Matrices&, Vectors&, Bounds&, Bounds&) const override {}
    unsigned mask;
    mutable bool seenQ = true, seenQd = true, seenQdd = true, seenQddd = true;
  };

  for (const GeometricPathPtr& testPath :
       {poly, GeometricPathPtr(std::make_shared<CountingPath>(poly))}) {
    auto qOnly = std::make_shared<MaskedConstraint>(LinearConstraint::kNeedQ);
    algorithm::TOPPRA algoQAcc(testPath, {qOnly, accPtr}, opt2);
    ASSERT_EQ(algoQAcc.computePathParameterization(), ReturnCode::OK);
    EXPECT_TRUE(qOnly->seenQ);

    // Exercise all 16 mask combinations via TOPPRA OutputSamples + limitRatios(traj, times).
    const auto testTraj = algoQAcc.makeParameterizer();
    const Vector ts = Vector::LinSpaced(11, 0.0, testTraj->duration());
    for (unsigned mask = 0; mask <= LinearConstraint::kNeedAllDerivatives; ++mask) {
      auto mc = std::make_shared<MaskedConstraint>(mask);
      const LinearConstraintPtr base = (mask & LinearConstraint::kNeedQd)
                                           ? LinearConstraintPtr(velPtr)
                                           : LinearConstraintPtr(accPtr);
      algorithm::TOPPRA algoMask(testPath, {base, mc}, opt2);
      ASSERT_EQ(algoMask.computePathParameterization(), ReturnCode::OK) << "mask=" << mask;
      const Matrix mr = mc->limitRatios(*testTraj, ts);
      EXPECT_EQ(mr.cols(), ts.size()) << "mask=" << mask;
      EXPECT_TRUE(mc->seenQ && mc->seenQd && mc->seenQdd && mc->seenQddd) << "mask=" << mask;
    }
  }

  // C++ subclass of a built-in constraint that overrides limitRatios without overriding
  // requiredDerivatives() must still receive all four derivative matrices.
  struct AccSubclass : constraint::JointAcceleration {
    explicit AccSubclass(const Vector& alim) : JointAcceleration(alim) {}
    using JointAcceleration::limitRatios;
    void limitRatios(const Eigen::Ref<const Vector>& s, const Eigen::Ref<const Matrix>& q,
                     const Eigen::Ref<const Matrix>& qd, const Eigen::Ref<const Matrix>& qdd,
                     const Eigen::Ref<const Matrix>& qddd, Matrix& ratios) const override {
      sawAllFour = sawAllFour && q.rows() == 3 && qd.rows() == 3 && qdd.rows() == 3 &&
                   qddd.rows() == 3 && q.allFinite() && qd.allFinite() && qdd.allFinite() &&
                   qddd.allFinite();
      JointAcceleration::limitRatios(s, q, qd, qdd, qddd, ratios);
    }
    mutable bool sawAllFour = true;
  };
  auto accSub = std::make_shared<AccSubclass>(Vector::Constant(3, 3.0));
  EXPECT_EQ(accSub->requiredDerivatives(), LinearConstraint::kNeedAllDerivatives);
  algorithm::TOPPRA algoSub(poly, {velPtr, accSub}, opt2);
  ASSERT_EQ(algoSub.computePathParameterization(), ReturnCode::OK);
  EXPECT_TRUE(accSub->sawAllFour);
}
