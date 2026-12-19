// Tests of path-position-dependent limits.
#include <gtest/gtest.h>

#include <vegam/all.hpp>

#include "limit_ratio_helpers.hpp"

#include "test_options.hpp"

#include <cmath>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

using namespace vegam;

namespace {

// Keep the batch signature, which the bindings override, apart from the trajectory one.
using Ratios = void (LinearConstraint::*)(const Eigen::Ref<const Vector>&,
                                          const Eigen::Ref<const Matrix>&,
                                          const Eigen::Ref<const Matrix>&,
                                          const Eigen::Ref<const Matrix>&,
                                          const Eigen::Ref<const Matrix>&, Matrix&) const;
static_assert(
    std::is_same_v<decltype(static_cast<Ratios>(&LinearConstraint::limitRatios)), Ratios>);

// A limit of `value` on [s_start, s_end] and `defaultLimit` elsewhere, with
// C2 quintic ramps of width `ramp` outside the interval (no ramp: a step).
struct Zone {
  double s_start, s_end, value, ramp;
};

double zoneWeight(double s, const Zone& z) {
  if (s >= z.s_start && s <= z.s_end) return 1;
  if (!(z.ramp > 0)) return 0;
  const double d = s < z.s_start ? z.s_start - s : s - z.s_end;
  if (d >= z.ramp) return 0;
  const double t = 1 - d / z.ramp;
  return t * t * t * (t * (6 * t - 15) + 10);
}

// The smallest of the zone limits that apply at s (all of them restrict).
constraint::ScalarLimitFn zoneLimit(double defaultLimit, std::vector<Zone> zones) {
  return [defaultLimit, zones](value_type s) {
    double limit = defaultLimit;
    for (const Zone& z : zones)
      limit = std::min(limit, defaultLimit + zoneWeight(s, z) * (z.value - defaultLimit));
    return limit;
  };
}

constraint::ScalarLimitFn zoneScale(std::vector<Zone> zones) {
  return zoneLimit(1.0, std::move(zones));
}

GeometricPathPtr straightLine(const Vector& from, const Vector& to) {
  Vectors w;
  for (int i = 0; i < 5; ++i) w.push_back(from + (to - from) * i / 4.0);
  return PiecewisePolyPath::cubicSpline(w, Vector::LinSpaced(5, 0, 1),
                                        {BoundaryCond::Natural, BoundaryCond::Natural});
}

GeometricPathPtr curvedPath2D() {
  Vectors w;
  w.push_back((Vector(2) << 0.2, 0.4).finished());
  w.push_back((Vector(2) << 1.0, 1.3).finished());
  w.push_back((Vector(2) << 1.9, 0.5).finished());
  w.push_back((Vector(2) << 2.5, 1.4).finished());
  return PiecewisePolyPath::cubicSpline(w, Vector::LinSpaced(4, 0, 1),
                                        {BoundaryCond::Clamped, BoundaryCond::Clamped});
}

// Planar 2R manipulator with realistic inertial, Coriolis/centrifugal, and
// gravity dynamics, plus TCP kinematics.
struct DynamicPlanar2R {
  double l1 = 0.8, l2 = 0.6;
  double m1 = 4.0, m2 = 2.5;
  double lc1 = 0.4, lc2 = 0.3;
  double I1 = 4.0 * 0.8 * 0.8 / 12.0;
  double I2 = 2.5 * 0.6 * 0.6 / 12.0;
  double g = 9.81;

  Matrix massMatrix(const Vector& q) const {
    const double c2 = std::cos(q[1]);
    Matrix M(2, 2);
    M(0, 0) = I1 + I2 + m1 * lc1 * lc1 + m2 * (l1 * l1 + lc2 * lc2 + 2.0 * l1 * lc2 * c2);
    M(0, 1) = I2 + m2 * (lc2 * lc2 + l1 * lc2 * c2);
    M(1, 0) = M(0, 1);
    M(1, 1) = I2 + m2 * lc2 * lc2;
    return M;
  }

  Vector inverseDynamics(const Vector& q, const Vector& qd, const Vector& qdd) const {
    const double s2 = std::sin(q[1]);
    const double h = -m2 * l1 * lc2 * s2;
    Vector coriolis(2);
    coriolis << h * (2.0 * qd[0] * qd[1] + qd[1] * qd[1]), -h * qd[0] * qd[0];
    Vector gravity(2);
    gravity << (m1 * lc1 + m2 * l1) * g * std::cos(q[0]) + m2 * lc2 * g * std::cos(q[0] + q[1]),
        m2 * lc2 * g * std::cos(q[0] + q[1]);
    return massMatrix(q) * qdd + coriolis + gravity;
  }

  Matrix tcpJacobian(const Vector& q) const {
    const double s1 = std::sin(q[0]), c1 = std::cos(q[0]);
    const double s12 = std::sin(q[0] + q[1]), c12 = std::cos(q[0] + q[1]);
    Matrix J(2, 2);
    J << -l1 * s1 - l2 * s12, -l2 * s12, l1 * c1 + l2 * c12, l2 * c12;
    return J;
  }

  Vector tcpVelocity(const Vector& q, const Vector& qd) const { return tcpJacobian(q) * qd; }

  Vector tcpAcceleration(const Vector& q, const Vector& qd, const Vector& qdd) const {
    const double c1 = std::cos(q[0]), s1 = std::sin(q[0]);
    const double c12 = std::cos(q[0] + q[1]), s12 = std::sin(q[0] + q[1]);
    const double w1 = qd[0], w12 = qd[0] + qd[1];
    Vector cent(2);
    cent << -l1 * c1 * w1 * w1 - l2 * c12 * w12 * w12, -l1 * s1 * w1 * w1 - l2 * s12 * w12 * w12;
    return tcpJacobian(q) * qdd + cent;
  }
};

// Evaluate dense samples (q, qd, qdd, qddd, s) of a parameterizer.
struct DenseSamples {
  Vector s;
  Vectors q, qd, qdd, qddd;
};

DenseSamples sampleDense(const Parameterizer& traj, int n = 20001) {
  DenseSamples out;
  const Vector ts = Vector::LinSpaced(n, 0, traj.duration());
  Vector sd, sdd, sddd;
  traj.evalPathPosition(ts, out.s, sd, sdd, sddd);
  traj.evalDerivatives(ts, out.q, out.qd, out.qdd, out.qddd);
  return out;
}

double maxConstraintRatio(const LinearConstraint& lc, const DenseSamples& ds) {
  double rmax = 0;
  for (std::size_t i = 0; i < ds.q.size(); ++i)
    rmax = std::max(rmax, limitRatio(lc, ds.s[i], ds.q[i], ds.qd[i], ds.qdd[i], ds.qddd[i]));
  return rmax;
}

}  // namespace

TEST(CobotConstraints, VaryingVelocityAndAccelerationLimitsWithBothAlgorithms) {
  const auto path = straightLine(Vector::Zero(2), (Vector(2) << 2.0, 1.0).finished());
  const Vector vnom = Vector::Constant(2, 2.0);
  const Vector anom = Vector::Constant(2, 6.0);
  const Vector jnom = Vector::Constant(2, 40.0);

  // Slow approach [0, 0.15] (25%) and retreat [0.85, 1.0] (25%) with smooth 0.05 ramp.
  const auto velZones = zoneScale({{0.0, 0.15, 0.25, 0.05}, {0.85, 1.0, 0.25, 0.05}});

  // Gentle acceleration zone in the middle [0.4, 0.6] (40%) with 0.05 ramp.
  const auto accZones = zoneScale({{0.4, 0.6, 0.4, 0.05}});

  auto pcVel =
      std::make_shared<constraint::JointVelocity>(constraint::Limits(vnom).scaled(velZones));
  auto pcAcc =
      std::make_shared<constraint::JointAcceleration>(constraint::Limits(anom).scaled(accZones));
  EXPECT_TRUE(pcVel->isPositionDependent());
  EXPECT_TRUE(!pcVel->lowerLimit().has_value() && !pcVel->upperLimit().has_value());
  EXPECT_TRUE(pcAcc->isPositionDependent());
  EXPECT_TRUE(!pcAcc->lowerLimit().has_value() && !pcAcc->upperLimit().has_value());
  EXPECT_FALSE(pcAcc->constantF());
  // The ratio is that of the limit at the path position: 25% in the zones.
  const Vector z2 = Vector::Zero(2), o2 = Vector::Ones(2);
  EXPECT_NEAR(limitRatio(*pcVel, 0.05, z2, o2, z2, z2), 4 * limitRatio(*pcVel, 0.5, z2, o2, z2, z2),
              1e-12);

  for (bool jerk : {false, true}) {
    LinearConstraintPtrs cs{pcVel, pcAcc};
    if (jerk) cs.push_back(std::make_shared<constraint::JointJerk>(jnom));
    std::unique_ptr<PathParameterizationAlgorithm> algo;
    if (jerk)
      algo = std::make_unique<algorithm::TOPPRA3>(path, cs, withIntervals(120));
    else
      algo = std::make_unique<algorithm::TOPPRA>(path, cs, withIntervals(120));
    EXPECT_EQ(algo->computePathParameterization(), ReturnCode::OK);
    EXPECT_TRUE(algo->parameterizationData().limits_satisfied);

    const ParameterizerPtr traj = algo->makeParameterizer();
    const DenseSamples ds = sampleDense(*traj);
    EXPECT_LE(maxConstraintRatio(*pcVel, ds), 1.0 + 2e-3);
    EXPECT_LE(maxConstraintRatio(*pcAcc, ds), 1.0 + 2e-3);

    // Check speeds inside approach/retreat zones vs cruise zone.
    double maxSpeedSlow = 0, maxSpeedFast = 0;
    for (std::size_t i = 0; i < ds.q.size(); ++i) {
      const double v0 = std::abs(ds.qd[i][0]);
      if (ds.s[i] <= 0.15 || ds.s[i] >= 0.85)
        maxSpeedSlow = std::max(maxSpeedSlow, v0);
      else if (ds.s[i] >= 0.30 && ds.s[i] <= 0.70)
        maxSpeedFast = std::max(maxSpeedFast, v0);
    }
    EXPECT_LE(maxSpeedSlow, 0.5 * (1.0 + 2e-3));
    EXPECT_GE(maxSpeedSlow, 0.45);  // actually uses the approach speed
    EXPECT_GE(maxSpeedFast, 1.8);   // accelerates close to full 2.0 rad/s outside zones

    // Duration must lie strictly between all-fast and all-slow constant limits.
    LinearConstraintPtrs fastCs{std::make_shared<constraint::JointVelocity>(vnom),
                                std::make_shared<constraint::JointAcceleration>(anom)};
    LinearConstraintPtrs slowCs{std::make_shared<constraint::JointVelocity>(0.25 * vnom),
                                std::make_shared<constraint::JointAcceleration>(0.4 * anom)};
    if (jerk) {
      fastCs.push_back(std::make_shared<constraint::JointJerk>(jnom));
      slowCs.push_back(std::make_shared<constraint::JointJerk>(jnom));
    }
    std::unique_ptr<PathParameterizationAlgorithm> aFast, aSlow;
    if (jerk) {
      aFast = std::make_unique<algorithm::TOPPRA3>(path, fastCs, withIntervals(120));
      aSlow = std::make_unique<algorithm::TOPPRA3>(path, slowCs, withIntervals(120));
    } else {
      aFast = std::make_unique<algorithm::TOPPRA>(path, fastCs, withIntervals(120));
      aSlow = std::make_unique<algorithm::TOPPRA>(path, slowCs, withIntervals(120));
    }
    EXPECT_EQ(aFast->computePathParameterization(), ReturnCode::OK);
    EXPECT_EQ(aSlow->computePathParameterization(), ReturnCode::OK);
    EXPECT_GT(traj->duration(), aFast->makeParameterizer()->duration() * 1.1);
    EXPECT_LT(traj->duration(), aSlow->makeParameterizer()->duration() * 0.9);
  }
}

TEST(CobotConstraints, VaryingJointTorqueAndJerkLimits) {
  const DynamicPlanar2R arm;
  const auto path = curvedPath2D();
  auto invDyn = [&](const Vector& q, const Vector& qd, const Vector& qdd) {
    return arm.inverseDynamics(q, qd, qdd);
  };

  // Static gravity torque on curvedPath2D is <= ~45 N*m on joint 0, ~10 N*m on joint 1.
  const Vector tauNom = (Vector(2) << 90.0, 40.0).finished();
  const Vector tauZone = (Vector(2) << 60.0, 22.0).finished();
  const constraint::BoundsLimitFn tauZones = [=](value_type s) {
    const Vector lim = tauNom + zoneWeight(s, {0.3, 0.7, 0, 0.05}) * (tauZone - tauNom);
    return std::make_pair(Vector(-lim), lim);
  };

  const Vector jNom = Vector::Constant(2, 60.0);
  const auto jerkZones = zoneScale({{0.0, 0.25, 0.25, 0.05}, {0.75, 1.0, 0.25, 0.05}});

  auto pcVel = std::make_shared<constraint::JointVelocity>(Vector::Constant(2, 3.0));
  auto pcTorque =
      std::make_shared<constraint::JointTorque>(invDyn, constraint::Limits(2, tauZones));
  auto pcJerk = std::make_shared<constraint::JointJerk>(constraint::Limits(jNom).scaled(jerkZones));
  EXPECT_FALSE(pcTorque->constantF());
  EXPECT_TRUE(pcTorque->isPositionDependent());
  EXPECT_FALSE(pcTorque->lowerLimit().has_value());
  EXPECT_TRUE(pcJerk->isPositionDependent());
  EXPECT_FALSE(pcJerk->lowerLimit().has_value());
  EXPECT_NEAR(pcJerk->limitsAt(0.1).second[0], 15.0, 1e-12);
  EXPECT_NEAR(pcJerk->limitsAt(0.1).first[0], -15.0, 1e-12);
  EXPECT_NEAR(pcJerk->limitsAt(0.5).second[0], 60.0, 1e-12);

  // TOPPRA with the varying torque limits.
  algorithm::TOPPRA toppra(path, {pcVel, pcTorque}, withIntervals(120));
  EXPECT_EQ(toppra.computePathParameterization(), ReturnCode::OK);
  EXPECT_TRUE(toppra.parameterizationData().limits_satisfied);
  const DenseSamples ds2 = sampleDense(*toppra.makeParameterizer());
  EXPECT_LE(maxConstraintRatio(*pcTorque, ds2), 1.0 + 2e-3);

  // TOPPRA3 with the varying torque and jerk limits.
  algorithm::TOPPRA3 toppra3(path, {pcVel, pcTorque, pcJerk}, withIntervals(100));
  EXPECT_EQ(toppra3.computePathParameterization(), ReturnCode::OK);
  EXPECT_TRUE(toppra3.parameterizationData().limits_satisfied);
  const DenseSamples ds3 = sampleDense(*toppra3.makeParameterizer());
  EXPECT_LE(maxConstraintRatio(*pcTorque, ds3), 1.0 + 2e-3);
  EXPECT_LE(maxConstraintRatio(*pcJerk, ds3), 1.0 + 2e-3);

  // Verify jerk actually stays <= 15 inside [0, 0.25] and exceeds 15 in the middle [0.35, 0.65].
  double maxJerkEnd = 0, maxJerkMid = 0;
  for (std::size_t i = 0; i < ds3.q.size(); ++i) {
    const double j = ds3.qddd[i].cwiseAbs().maxCoeff();
    if (ds3.s[i] <= 0.25 || ds3.s[i] >= 0.75)
      maxJerkEnd = std::max(maxJerkEnd, j);
    else if (ds3.s[i] >= 0.35 && ds3.s[i] <= 0.65)
      maxJerkMid = std::max(maxJerkMid, j);
  }
  EXPECT_LE(maxJerkEnd, 15.0 * (1.0 + 2e-3));
  EXPECT_GT(maxJerkMid, 18.0);
}

TEST(CobotConstraints, VaryingJointJerkGivesThirdOrderRowsAtEachGridpoint) {
  const auto path = curvedPath2D();
  const Vector jNom = Vector::Constant(2, 60.0);
  const auto zones = zoneScale({{0.0, 0.25, 0.25, 0.05}});
  const constraint::JointJerk zone(constraint::Limits(jNom).scaled(zones)), fixed(jNom);
  const constraint::JointJerk byFn(constraint::Limits(2, [&](value_type s) {
    return std::make_pair(Vector(-jNom * zones(s)), Vector(jNom * zones(s)));
  }));
  EXPECT_EQ(zone.nbThirdOrderRows(), 4);
  EXPECT_EQ(byFn.nbThirdOrderRows(), 4);

  const Vector grid = Vector::LinSpaced(9, 0, 1);
  const Vectors q = path->eval(grid, 0), dq = path->eval(grid, 1), ddq = path->eval(grid, 2),
                dddq = path->eval(grid, 3);
  const Vectors start(dddq.begin(), dddq.end() - 1), end(dddq.begin() + 1, dddq.end());
  Vectors Fa, Fb, Fc, Fe, Fd, G, Fa0, Fb0, Fc0, Fe0, Fd0, G0;
  fixed.computeThirdOrderIntervalParams(*path, grid, q, dq, ddq, start, end, Fa0, Fb0, Fc0, Fe0,
                                        Fd0, G0);
  for (const constraint::JointJerk* jc : {&zone, &byFn}) {
    jc->computeThirdOrderIntervalParams(*path, grid, q, dq, ddq, start, end, Fa, Fb, Fc, Fe, Fd, G);
    EXPECT_EQ(G.size(), 16);
    for (Eigen::Index k = 0; k < 8; ++k) {
      for (int e = 0; e < 2; ++e) {
        const std::size_t i = static_cast<std::size_t>(2 * k + e);
        const auto b = jc->limitsAt(grid[k + e]);
        EXPECT_LT((G[i].head(2) - b.second).norm(), 1e-12);
        EXPECT_LT((G[i].tail(2) + b.first).norm(), 1e-12);
        EXPECT_LT((Fa[i] - Fa0[i]).norm() + (Fb[i] - Fb0[i]).norm() + (Fc[i] - Fc0[i]).norm(),
                  1e-12);
      }
    }
  }
}

TEST(CobotConstraints, ToolJerkAndTorqueRateUseCorrectKnotSide) {
  const auto path = straightLine(Vector::Zero(1), Vector::Ones(1));
  const Vector grid = Vector::LinSpaced(3, 0, 1);
  const Vectors q = path->eval(grid, 0), dq = path->eval(grid, 1), ddq = path->eval(grid, 2);
  const Vectors start{Vector::Constant(1, 2), Vector::Constant(1, 5)};
  const Vectors end{Vector::Constant(1, -3), Vector::Constant(1, -7)};
  auto jerk = [](const Vector&, const Vector&, const Vector&, const Vector& j) { return j; };
  constraint::BoundsLimitFn bounds = [](value_type s) {
    return std::make_pair(Vector::Constant(1, -1 - s).eval(), Vector::Constant(1, 4 - s).eval());
  };
  const constraint::ToolJerk tool(jerk, constraint::Limits(1, bounds));
  const constraint::JointTorqueRate rate(jerk, constraint::Limits(1, bounds));
  EXPECT_EQ(rate.dof(), 1);
  for (const LinearConstraint* limit : std::vector<const LinearConstraint*>{&tool, &rate}) {
    Vectors Fa, Fb, Fc, Fe, Fd, G;
    limit->computeThirdOrderIntervalParams(*path, grid, q, dq, ddq, start, end, Fa, Fb, Fc, Fe, Fd,
                                           G);
    for (std::size_t i = 0; i < 4; ++i) {
      const auto s = grid[(i + 1) / 2];
      const auto d3 = (i % 2 == 0 ? start : end)[i / 2][0];
      EXPECT_NEAR(G[i][0], 4 - s, 1e-12);
      EXPECT_NEAR(G[i][1], 1 + s, 1e-12);
      EXPECT_NEAR(Fc[i][0], d3, 1e-12);
      EXPECT_NEAR(Fc[i][1], -d3, 1e-12);
    }
  }
}

TEST(CobotConstraints, VaryingToolJerkNormSubtractsStaticOffsetAtKnots) {
  const auto path = straightLine(Vector::Zero(1), Vector::Ones(1));
  const Vector grid = Vector::LinSpaced(3, 0, 1);
  const Vectors q = path->eval(grid, 0), dq = path->eval(grid, 1), ddq = path->eval(grid, 2);
  const Vectors d3(2, Vector::Zero(1));
  auto cap = [](value_type s) { return 0.25 + 1.5 * s; };
  constraint::ToolJerkNorm limit(
      [](const Vector&, const Vector&, const Vector&, const Vector& j) {
        return (Vector(2) << j[0], 0.5).finished();
      },
      cap);
  Vectors Fa, Fb, Fc, Fe, Fd, G;
  limit.computeThirdOrderIntervalParams(*path, grid, q, dq, ddq, d3, d3, Fa, Fb, Fc, Fe, Fd, G);
  EXPECT_TRUE((Fd[0].array() > G[0].array()).any());  // At s=0 even rest exceeds the cap.
  for (std::size_t i = 1; i < G.size(); ++i) {
    const auto localCap = cap(grid[(i + 1) / 2]);
    value_type upper = infty;
    for (Eigen::Index r = 0; r < Fa[i].size(); ++r)
      if (Fa[i][r] > 0) upper = std::min(upper, (G[i][r] - Fd[i][r]) / Fa[i][r]);
    EXPECT_NEAR(upper, std::sqrt(localCap * localCap - 0.25), 1e-10);
  }
}

TEST(CobotConstraints, VaryingToolVelocityAndAccelerationNorms) {
  const DynamicPlanar2R arm;
  const auto path = curvedPath2D();
  auto vel = [&](const Vector& q, const Vector& qd) { return arm.tcpVelocity(q, qd); };
  auto acc = [&](const Vector& q, const Vector& qd, const Vector& qdd) {
    return arm.tcpAcceleration(q, qd, qdd);
  };

  // Slow zone [0.35, 0.65]: 0.25 m/s, fast elsewhere: 1.2 m/s.
  const auto vZone = zoneLimit(1.2, {{0.35, 0.65, 0.25, 0.05}});
  const auto aZone = zoneLimit(4.0, {{0.35, 0.65, 1.2, 0.05}});

  auto pcTv = std::make_shared<constraint::ToolVelocityNorm>(vel, vZone);
  auto pcTa = std::make_shared<constraint::ToolAccelerationNorm>(acc, aZone);
  EXPECT_TRUE(pcTv->isPositionDependent());
  EXPECT_FALSE(pcTv->limit().has_value());
  EXPECT_TRUE(pcTa->isPositionDependent());
  EXPECT_FALSE(pcTa->limit().has_value());

  for (bool jerk : {false, true}) {
    LinearConstraintPtrs cs{
        std::make_shared<constraint::JointVelocity>(Vector::Constant(2, 4.0)),
        std::make_shared<constraint::JointAcceleration>(Vector::Constant(2, 12.0)), pcTv, pcTa};
    if (jerk) cs.push_back(std::make_shared<constraint::JointJerk>(Vector::Constant(2, 120.0)));
    std::unique_ptr<PathParameterizationAlgorithm> algo;
    if (jerk)
      algo = std::make_unique<algorithm::TOPPRA3>(path, cs, withIntervals(120));
    else
      algo = std::make_unique<algorithm::TOPPRA>(path, cs, withIntervals(120));
    EXPECT_EQ(algo->computePathParameterization(), ReturnCode::OK);
    EXPECT_TRUE(algo->parameterizationData().limits_satisfied);

    const DenseSamples ds = sampleDense(*algo->makeParameterizer());
    EXPECT_LE(maxConstraintRatio(*pcTv, ds), 1.0 + 2e-3);
    EXPECT_LE(maxConstraintRatio(*pcTa, ds), 1.0 + 2e-3);

    double maxVZone = 0, maxVOut = 0;
    for (std::size_t i = 0; i < ds.q.size(); ++i) {
      const double spd = vel(ds.q[i], ds.qd[i]).norm();
      if (ds.s[i] >= 0.35 && ds.s[i] <= 0.65)
        maxVZone = std::max(maxVZone, spd);
      else if (ds.s[i] <= 0.25 || ds.s[i] >= 0.75)
        maxVOut = std::max(maxVOut, spd);
    }
    EXPECT_LE(maxVZone, 0.25 * (1.0 + 2e-3));
    EXPECT_GE(maxVZone, 0.24);
    EXPECT_GE(maxVOut, 0.8);
  }
}
