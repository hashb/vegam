// The interpolated joint torques that plan() uses in fast mode for the joint torque and torque rate
// limits.
#include <gtest/gtest.h>

#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vegam/all.hpp>

#include "algorithm/limit_steps.hpp"
#include "algorithm/torque_curve.hpp"
#include "constraint/raw_params.hpp"
#include "is_near.hpp"
#include "limit_ratio_helpers.hpp"

using namespace vegam;
using constraint::JointTorque;
using constraint::JointTorqueRate;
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
  // The time derivative of torque().
  Vector torqueRate(const Vector& q, const Vector& qd, const Vector& qdd,
                    const Vector& qddd) const {
    constexpr double m1 = 4, m2 = 3, l1 = 0.6, l2 = 0.5, g = 9.81, k = m2 * l1 * l2;
    const double s2 = std::sin(q[1]), c2 = std::cos(q[1]), h = k * s2, dh = k * c2 * qd[1];
    const double m22 = m2 * l2 * l2, m12 = m22 + k * c2,
                 m11 = m1 * l1 * l1 + m22 + m2 * l1 * l1 + 2 * k * c2, dm12 = -k * s2 * qd[1];
    const double elbow = -m2 * g * l2 * std::sin(q[0] + q[1]) * (qd[0] + qd[1]);
    Vector out(2);
    out[0] = m11 * qddd[0] + m12 * qddd[1] + dm12 * (2 * qdd[0] + qdd[1]) -
             dh * (2 * qd[0] * qd[1] + qd[1] * qd[1]) -
             2 * h * (qdd[0] * qd[1] + qd[0] * qdd[1] + qd[1] * qdd[1]) -
             (m1 + m2) * g * l1 * std::sin(q[0]) * qd[0] + elbow;
    out[1] = m12 * qddd[0] + m22 * qddd[1] + dm12 * qdd[0] + dh * qd[0] * qd[0] +
             2 * h * qd[0] * qdd[0] + elbow;
    return out + friction * qdd;
  }
  JointTorque::InverseDynamics function() const {
    return [arm = *this](const Vector& q, const Vector& qd, const Vector& qdd) {
      ++*arm.calls;
      return arm.torque(q, qd, qdd);
    };
  }
  JointTorqueRate::InverseDynamicsDot rateFunction() const {
    return [arm = *this](const Vector& q, const Vector& qd, const Vector& qdd, const Vector& qddd) {
      ++*arm.calls;
      return arm.torqueRate(q, qd, qdd, qddd);
    };
  }
};

// Non-JointTorque / non-JointTorqueRate wrappers bypass TorqueCurve to provide an exact direct
// callback oracle (subclasses of JointTorque / JointTorqueRate now keep curve interpolation).
struct DirectTorque : constraint::ComponentwiseConstraint {
  DirectTorque(JointTorque::InverseDynamics fn, const Limits& limits)
      : ComponentwiseConstraint(limits, "torque", limits.size() * 2, limits.size(),
                                !limits.varies(), false, false),
        inner(std::move(fn), limits) {}

  unsigned requiredDerivatives() const override { return kNeedQ | kNeedQd | kNeedQdd; }

 protected:
  void computeParamsImpl(const GeometricPath& path, const Vector& gridpoints, Vectors& a,
                         Vectors& b, Vectors& c, Matrices& F, Vectors& g, Bounds& ubound,
                         Bounds& xbound) const override {
    detail::ConstraintAccess::computeRawParams(inner, path, gridpoints, a, b, c, F, g, ubound,
                                               xbound);
  }
  Vector boundedValue(const Vector& q, const Vector& qd, const Vector& qdd,
                      const Vector&) const override {
    if (qd.size() != m_count || qdd.size() != m_count)
      throw std::invalid_argument("JointTorque: expected velocity and acceleration of size " +
                                  std::to_string(m_count) + ", got " + std::to_string(qd.size()) +
                                  " and " + std::to_string(qdd.size()) + ".");
    Vector tau;
    inner.computeInverseDynamics(q, qd, qdd, tau);
    if (tau.size() != m_count)
      throw std::invalid_argument("JointTorque: the inverse dynamics returned " +
                                  std::to_string(tau.size()) + " torques for " +
                                  std::to_string(m_count) + " torque limits.");
    if (!tau.allFinite())
      throw std::invalid_argument(
          "JointTorque: the inverse dynamics returned torques that are not finite.");
    return tau;
  }

  JointTorque inner;
};

struct DirectTorqueRate : constraint::ThirdOrderComponentwiseConstraint {
  DirectTorqueRate(JointTorqueRate::InverseDynamicsDot fn, const Limits& limits)
      : ThirdOrderComponentwiseConstraint(limits, "torque rate", 0, 0, true, false, false),
        inner(std::move(fn), limits) {}
  DirectTorqueRate(JointTorqueRate::InverseDynamics fn, const Limits& limits)
      : ThirdOrderComponentwiseConstraint(limits, "torque rate", 0, 0, true, false, false),
        inner(std::move(fn), limits) {}

 protected:
  void computeParamsImpl(const GeometricPath&, const Vector&, Vectors&, Vectors&, Vectors&,
                         Matrices&, Vectors&, Bounds&, Bounds&) const override {}
  Vector boundedValue(const Vector& q, const Vector& qd, const Vector& qdd,
                      const Vector& qddd) const override {
    return inner.torqueRate(q, qd, qdd, qddd);
  }

  JointTorqueRate inner;
};

Vector vec(double a, double b) { return (Vector(2) << a, b).finished(); }
const Vector kTorque = vec(110, 35);
const Vector kTorqueRate = vec(700, 250);

template <typename Constraint = JointTorque>
LinearConstraintPtr torqueLimit(const Arm& arm, const Limits& limits = kTorque) {
  return std::make_shared<Constraint>(arm.function(), limits);
}

// Takes finite differences of the inverse dynamics.
template <typename Constraint = JointTorqueRate>
LinearConstraintPtr torqueRateLimit(const Arm& arm, const Limits& limits = kTorqueRate) {
  return std::make_shared<Constraint>(arm.function(), limits);
}
// Calls the exact torque rate.
template <typename Constraint = JointTorqueRate>
LinearConstraintPtr exactRateLimit(const Arm& arm, const Limits& limits = kTorqueRate) {
  return std::make_shared<Constraint>(arm.rateFunction(), limits);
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
  Vector lower(2), upper(2);
  const auto& lim = curve.limits(0);
  for (int j = 0; j < 2; ++j) {
    lower[j] = (lim.loMask & (1u << j)) ? lim.lower[j] : -kInf;
    upper[j] = (lim.hiMask & (1u << j)) ? lim.upper[j] : kInf;
  }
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
    curve.evalRatios(k, u, sd, sdd, 0, ratios, nullptr);
    TorqueCurve::Coefficients f, df, before, after, unused;
    curve.evalBlock(curve.locate(k, u), 0, &f, &df);
    for (int j = 0; j < 2; ++j) {
      const double exact = std::max(tau[j] / upper[j], tau[j] / lower[j]);
      const double scale = std::min(upper[j], -lower[j]);
      EXPECT_NEAR(ratios[j], exact, 1e-3 * std::max(1.0, exact)) << "s = " << s;
      EXPECT_NEAR(f.a[j] * sdd + f.b[j] * sd * sd + f.c[j], tau[j],
                  1e-3 * std::max(scale, std::abs(tau[j])));
    }
    // The slopes are those of the interpolant.
    const double e = 1e-5 * h;
    if (u < 2 * e || u > h - 2 * e) continue;
    curve.evalBlock(curve.locate(k, u - e), 0, &before, &unused);
    curve.evalBlock(curve.locate(k, u + e), 0, &after, &unused);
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

// The same for the torque rate, for motions at up to the joint limits.
void expectAccurateRate(const TorqueCurve& curve, const Arm& arm, const PiecewisePolyPath& path,
                        const Vector& grid) {
  ASSERT_TRUE(curve.ready() && curve.hasRate());
  std::mt19937 rng(8);
  std::uniform_real_distribution<double> unit(0, 1), both(-1, 1);
  Vector lower(2), upper(2);
  const auto& rlim = curve.rateLimits(0);
  for (int j = 0; j < 2; ++j) {
    lower[j] = (rlim.loMask & (1u << j)) ? rlim.lower[j] : -kInf;
    upper[j] = (rlim.hiMask & (1u << j)) ? rlim.upper[j] : kInf;
  }
  for (int i = 0; i < 2000; ++i) {
    const Eigen::Index k = std::min<Eigen::Index>(
        static_cast<Eigen::Index>(unit(rng) * (grid.size() - 1)), grid.size() - 2);
    const double h = grid[k + 1] - grid[k], u = unit(rng) * h, s = grid[k] + u;
    const Vector q = path.evalSingle(s, 0), dq = path.evalSingle(s, 1), ddq = path.evalSingle(s, 2),
                 dddq = path.evalSingle(s, 3);
    auto within = [](double limit, const Vector& d) {
      return limit / std::max(1e-3, d.cwiseAbs().maxCoeff());
    };
    const double sd = unit(rng) * std::min({within(3, dq), std::sqrt(within(15, ddq)),
                                            std::cbrt(within(150, dddq))}),
                 sdd = both(rng) * std::min(within(15, dq), within(50, ddq) / std::max(1e-3, sd)),
                 sddd = both(rng) * within(150, dq);
    const Vector rate = arm.torqueRate(q, sd * dq, sdd * dq + sd * sd * ddq,
                                       sddd * dq + 3 * sd * sdd * ddq + sd * sd * sd * dddq);
    double ratios[2];
    curve.evalRatios(k, u, sd, sdd, sddd, nullptr, ratios);
    TorqueCurve::RateCoefficients f, df, before, after, unused;
    curve.evalBlock(curve.locate(k, u), 0, nullptr, nullptr, &f, &df);
    const TorqueCurve::Joints interpolated = f.at(sd, sdd, sddd);
    for (int j = 0; j < 2; ++j) {
      const double exact = std::max(rate[j] / upper[j], rate[j] / lower[j]);
      const double scale = std::min(upper[j], -lower[j]);
      EXPECT_NEAR(ratios[j], exact, 2e-3 * std::max(1.0, exact)) << "s = " << s;
      EXPECT_NEAR(interpolated[j], rate[j], 2e-3 * std::max(scale, std::abs(rate[j])));
    }
    // The slopes are those of the interpolant, except across the ends of its pieces.
    const double e = 1e-5 * h;
    if (u < 2 * e || u > h - 2 * e) continue;
    curve.evalBlock(curve.locate(k, u - e), 0, nullptr, nullptr, &before, &unused);
    curve.evalBlock(curve.locate(k, u + e), 0, nullptr, nullptr, &after, &unused);
    for (const auto x : {&TorqueCurve::RateCoefficients::a, &TorqueCurve::RateCoefficients::p,
                         &TorqueCurve::RateCoefficients::q, &TorqueCurve::RateCoefficients::r}) {
      const TorqueCurve::Joints numeric = (after.*x - before.*x) / (2 * e);
      const double size = (f.*x).abs().maxCoeff() / h + (df.*x).abs().maxCoeff();
      if (((unused.*x) - (df.*x)).abs().maxCoeff() > 1e-3 * size) continue;
      EXPECT_LE((numeric - df.*x).abs().maxCoeff(), 1e-3 * size + 1e-6);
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
      EXPECT_TRUE(isNear(curve->a(i).head(2).matrix(), a));
      EXPECT_TRUE(isNear(curve->c(i).head(2).matrix(), c));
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
  EXPECT_EQ(*arm.calls, 0);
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
  // Arbitrary DOF works when matching the path, and mismatched DOF is rejected.
  auto inertia = [](const Vector&, const Vector&, const Vector& qdd) { return qdd; };
  for (const Eigen::Index dof : {8, 9, 16, 17}) {
    const auto wide =
        PiecewisePolyPath::cubicSpline({Vector::Zero(dof), Vector::Ones(dof), Vector::Zero(dof)});
    const LinearConstraintPtrs limits{
        std::make_shared<JointTorque>(inertia, Vector(Vector::Ones(dof)))};
    EXPECT_TRUE(TorqueCurve::create(limits, *wide) != nullptr);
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
  // Not finite only on a small band between gridpoints.
  const Vector grid = uniformGrid(*path, 60);
  const Vector hole = path->evalSingle(0.5 * (grid[30] + grid[31]), 0);
  const double radius =
      0.4 * (path->evalSingle(grid[31], 0) - path->evalSingle(grid[30], 0)).norm();
  auto withHole = [=](const Vector& q, const Vector& qd, const Vector& qdd) {
    return (q - hole).norm() <= radius ? Vector(Vector::Constant(2, kInf)) : arm.torque(q, qd, qdd);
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
  EXPECT_TRUE(isNear(a.data.gridpoints, b.data.gridpoints));
  EXPECT_TRUE(isNear(a.data.path_velocities_squared, b.data.path_velocities_squared, 1e-9));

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
    EXPECT_TRUE(isNear(a.data.gridpoints, b.data.gridpoints));
    EXPECT_TRUE(isNear(a.data.path_velocities_squared, b.data.path_velocities_squared, 1e-9));
  }
}

TEST(TorqueCurve, FastModeFlagDecoupledFromTolerance) {
  const auto path = spline(4);
  // Looser tolerances (5e-4) with fast_mode = false must still evaluate callbacks directly.
  {
    const Arm arm, directArm;
    const PlanOptions opts = fastPlanOptions().withFastMode(false);
    const PlanResult a = plan(path, jointLimits(true) + torqueLimit(arm), opts);
    const PlanResult b = plan(path, jointLimits(true) + torqueLimit<DirectTorque>(directArm), opts);
    ASSERT_TRUE(a.ok() && b.ok());
    EXPECT_EQ(*arm.calls, *directArm.calls);
  }
  // Tighter tolerances (1e-4) with fast_mode = true must still interpolate curves and certify 1e-4.
  {
    const Arm arm, directArm;
    const PlanOptions opts = strictPlanOptions().withFastMode(true);
    const PlanResult a = plan(path, jointLimits(true) + torqueLimit(arm), opts);
    const PlanResult b = plan(path, jointLimits(true) + torqueLimit<DirectTorque>(directArm), opts);
    ASSERT_TRUE(a.ok() && b.ok());
    EXPECT_LT(2 * *arm.calls, *directArm.calls);
    const auto limits = jointLimits(true) + torqueLimit(arm);
    expectValid(a, limits);
    EXPECT_LE(a.data.max_limit_ratio, 1 + opts.enforcement.tolerance);
    EXPECT_LE(worstRatio(a, limits), 1 + 3 * opts.enforcement.tolerance);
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

TEST(TorqueCurve, SubclassOverridingOnlyDynamicsKeepsFastPath) {
  struct CustomTorque : JointTorque {
    CustomTorque(Arm arm, const Limits& limits) : JointTorque(limits), arm(std::move(arm)) {}
    void computeInverseDynamics(const Vector& q, const Vector& qd, const Vector& qdd,
                                Vector& tau) const override {
      ++*arm.calls;
      tau = arm.torque(q, qd, qdd);
    }
    Arm arm;
  };
  struct CustomTorqueRate : JointTorqueRate {
    CustomTorqueRate(Arm arm, const Limits& limits)
        : JointTorqueRate(limits), arm(std::move(arm)) {}
    void computeInverseDynamicsDot(const Vector& q, const Vector& qd, const Vector& qdd,
                                   const Vector& qddd, Vector& tauDot) const override {
      ++*arm.calls;
      tauDot = arm.torqueRate(q, qd, qdd, qddd);
    }
    Arm arm;
  };

  const auto path = spline(3);
  const Arm subArm, subRateArm, directArm, directRateArm;
  const auto subTorque = std::make_shared<CustomTorque>(subArm, kTorque);
  const auto subRate = std::make_shared<CustomTorqueRate>(subRateArm, kTorqueRate);
  EXPECT_EQ(subTorque->requiredDerivatives(),
            LinearConstraint::kNeedQ | LinearConstraint::kNeedQd | LinearConstraint::kNeedQdd);

  const LinearConstraintPtrs subLimits = jointLimits(true) + subTorque + subRate;
  const auto curve = TorqueCurve::create(subLimits, *path);
  ASSERT_TRUE(curve);
  EXPECT_TRUE(curve->hasTorque());
  EXPECT_TRUE(curve->hasRate());

  const LinearConstraintPtrs directLimits = jointLimits(true) +
                                            torqueLimit<DirectTorque>(directArm) +
                                            exactRateLimit<DirectTorqueRate>(directRateArm);
  const PlanResult a = plan(path, subLimits, fastPlanOptions());
  const PlanResult b = plan(path, directLimits, fastPlanOptions());
  ASSERT_TRUE(a.ok() && b.ok()) << a.data.message << b.data.message;
  EXPECT_LT(2 * (*subArm.calls + *subRateArm.calls), *directArm.calls + *directRateArm.calls);
  EXPECT_NEAR(a.trajectory->duration(), b.trajectory->duration(), 0.03 * b.trajectory->duration());

  // Confirm Toppra3Core enables curveMode() for subclasses just like built-in JointTorque/Rate.
  const Arm builtinArm, builtinRateArm;
  const LinearConstraintPtrs builtinLimits =
      jointLimits(true) +
      std::make_shared<constraint::JointTorque>(
          [builtinArm](const Vector& q, const Vector& qd, const Vector& qdd) {
            return builtinArm.torque(q, qd, qdd);
          },
          kTorque) +
      std::make_shared<constraint::JointTorqueRate>(
          [builtinRateArm](const Vector& q, const Vector& qd, const Vector& qdd,
                           const Vector& qddd) {
            return builtinRateArm.torqueRate(q, qd, qdd, qddd);
          },
          kTorqueRate);
  const PlanResult builtinRes = plan(path, builtinLimits, fastPlanOptions());
  ASSERT_TRUE(builtinRes.ok()) << builtinRes.data.message;
  EXPECT_EQ(a.data.gridpoints.size(), builtinRes.data.gridpoints.size());

  // Friction in a subclass is still safely rejected by TorqueCurve::matches() and falls back.
  Arm sticky;
  sticky.friction = 5;
  const auto stickySub = std::make_shared<CustomTorque>(sticky, kTorque);
  const auto stickyLimits = jointLimits(true) + stickySub;
  const auto stickyCurve = TorqueCurve::create(stickyLimits, *path);
  ASSERT_TRUE(stickyCurve);
  stickyCurve->setGrid(uniformGrid(*path, 60));
  EXPECT_FALSE(stickyCurve->ready());
  expectValid(plan(path, stickyLimits, fastPlanOptions()), stickyLimits);

  // Stepped limits on a JointTorque subclass are still detected by LimitSteps.
  const Vector sPos = (Vector(4) << 0.0, 0.5, 0.5, 1.0).finished();
  const Vector sFac = (Vector(4) << 0.6, 0.6, 1.0, 1.0).finished();
  const auto steppedSub =
      std::make_shared<CustomTorque>(subArm, Limits(kTorque).scaled(sPos, sFac));
  const detail::LimitSteps steps(jointLimits(true) + steppedSub, *path);
  EXPECT_TRUE(steps.onlySteps(3));
}

TEST(TorqueCurve, MatchesTorqueRate) {
  const Arm arm;
  struct Case {
    const char* name;
    LinearConstraintPtrs limits;
    bool torque;
  };
  const std::vector<Case> cases{
      {"both", {torqueLimit(arm), torqueRateLimit(arm)}, true},
      {"exact rate", {torqueLimit(arm), exactRateLimit(arm)}, true},
      {"rate only", {torqueRateLimit(arm)}, false},
  };
  for (const Case& test : cases) {
    SCOPED_TRACE(test.name);
    for (unsigned seed = 1; seed <= 6; ++seed) {
      for (const auto& path : {spline(seed), blend(seed)}) {
        SCOPED_TRACE(seed);
        LinearConstraintPtrs limits = jointLimits(true);
        limits.insert(limits.end(), test.limits.begin(), test.limits.end());
        const auto curve = TorqueCurve::create(limits, *path);
        ASSERT_TRUE(curve);
        const Vector grid = uniformGrid(*path, 60);
        curve->setGrid(grid);
        ASSERT_TRUE(curve->ready());
        EXPECT_EQ(curve->hasTorque(), test.torque);
        EXPECT_EQ(curve->constraintId(), test.torque ? 3u : TorqueCurve::kNone);
        EXPECT_EQ(curve->rateId(), limits.size() - 1);
        expectAccurateRate(*curve, arm, *path, grid);
        if (test.torque) expectAccurate(*curve, arm, *path, grid);
      }
    }
  }
}

TEST(TorqueCurve, RefinesTheGridWithATorqueRate) {
  const Arm arm;
  const auto path = spline(3);
  const LinearConstraintPtrs limits = jointLimits(true) + torqueLimit(arm) + exactRateLimit(arm);
  const auto curve = TorqueCurve::create(limits, *path);
  ASSERT_TRUE(curve);
  const Vector grid = uniformGrid(*path, 60);
  curve->setGrid(grid);
  // Three calls per gridpoint, nine in each interval and three to check it, and some more in the
  // intervals with a waypoint.
  EXPECT_LE(*arm.calls, 18 * 60);
  Vector finer(grid.size() + 1);
  finer << grid.head(12), 0.5 * (grid[11] + grid[12]), grid.tail(grid.size() - 12);
  *arm.calls = 0;
  curve->setGrid(finer);
  EXPECT_EQ(*arm.calls, 0);
  expectAccurateRate(*curve, arm, *path, finer);
  curve->setGrid(grid);
  expectAccurateRate(*curve, arm, *path, grid);
}

TEST(TorqueCurve, OnlyCoversTorqueRatesThatItCanRepresent) {
  const Arm arm;
  const auto path = spline(4);
  const Limits varying =
      Limits(kTorqueRate)
          .scaled(vec(path->pathInterval()[0], path->pathInterval()[1]), vec(1, 0.8));
  const LinearConstraintPtr torque = torqueLimit(arm), rate = torqueRateLimit(arm);
  // Without the rate, the curve still covers the torques.
  auto covers = [&](const LinearConstraintPtrs& limits, bool hasTorque, bool hasRate) {
    const auto curve = TorqueCurve::create(limits, *path);
    if (!hasTorque && !hasRate) return curve == nullptr;
    return curve && curve->hasTorque() == hasTorque && curve->hasRate() == hasRate;
  };
  EXPECT_TRUE(covers({torque, rate}, true, true));
  EXPECT_TRUE(covers({rate, torque}, true, true));
  EXPECT_TRUE(covers({torque, exactRateLimit(arm)}, true, true));
  EXPECT_TRUE(covers({rate}, false, true));
  EXPECT_TRUE(covers({torqueRateLimit(arm, Limits(vec(-600, -200), vec(700, kInf)))}, false, true));
  EXPECT_TRUE(covers({torqueLimit<DirectTorque>(arm), rate}, false, true));
  EXPECT_TRUE(covers({torque, torque, rate}, false, true));
  // There are no inverse dynamics to interpolate.
  EXPECT_TRUE(covers({exactRateLimit(arm)}, false, false));
  EXPECT_TRUE(covers({torqueLimit<DirectTorque>(arm), exactRateLimit(arm)}, false, false));
  EXPECT_TRUE(covers({torque, rate, rate}, true, false));
  EXPECT_TRUE(covers({torque, torqueRateLimit<DirectTorqueRate>(arm)}, true, false));
  EXPECT_TRUE(covers({torque, torqueRateLimit(arm, varying)}, true, false));
  EXPECT_TRUE(covers({torque, torqueRateLimit(arm, vec(700, 0))}, true, false));
  EXPECT_TRUE(
      covers({torque, torqueRateLimit(arm, Limits(vec(10, -30), vec(700, 250)))}, true, false));
}

// Limits on one side only are checked just as accurately.
TEST(TorqueCurve, ChecksOneSidedLimits) {
  const Arm arm;
  Arm sticky;
  sticky.friction = 5;
  const auto path = spline(1);
  const Vector grid = uniformGrid(*path, 60), unlimited = vec(kInf, kInf);
  for (const Limits& torque : {Limits(-unlimited, kTorque), Limits(-kTorque, unlimited)}) {
    for (const Limits& rate : {Limits(-unlimited, kTorqueRate), Limits(-kTorqueRate, unlimited)}) {
      const LinearConstraintPtrs limits =
          jointLimits(true) + torqueLimit(arm, torque) + torqueRateLimit(arm, rate);
      const auto curve = TorqueCurve::create(limits, *path);
      ASSERT_TRUE(curve);
      curve->setGrid(grid);
      expectAccurate(*curve, arm, *path, grid);
      expectAccurateRate(*curve, arm, *path, grid);
      expectValid(plan(path, limits, fastPlanOptions()), limits);

      const LinearConstraintPtrs otherRate =
          jointLimits(true) + torqueLimit(arm, torque) + torqueRateLimit(sticky, rate);
      const auto torqueOnly = TorqueCurve::create(otherRate, *path);
      torqueOnly->setGrid(grid);
      EXPECT_TRUE(torqueOnly->ready());
      EXPECT_FALSE(torqueOnly->hasRate());
    }
    const LinearConstraintPtrs friction = jointLimits(true) + torqueLimit(sticky, torque);
    const auto rejected = TorqueCurve::create(friction, *path);
    rejected->setGrid(grid);
    EXPECT_FALSE(rejected->ready());
  }
}

// The torques stay on the curve if only the rate does not match them. The plan is the same as with
// a rate that never uses a curve.
TEST(TorqueCurve, DropsOnlyTheRate) {
  const Arm arm;
  Arm sticky;
  sticky.friction = 5;
  const auto path = spline(1);
  const Vector grid = uniformGrid(*path, 60);
  for (const LinearConstraintPtr& rate : {exactRateLimit(sticky), torqueRateLimit(sticky)}) {
    const LinearConstraintPtrs limits = jointLimits(true) + torqueLimit(arm) + rate;
    const auto curve = TorqueCurve::create(limits, *path);
    ASSERT_TRUE(curve);
    EXPECT_TRUE(curve->hasRate());
    curve->setGrid(grid);
    EXPECT_TRUE(curve->hasTorque());
    EXPECT_FALSE(curve->hasRate());
    EXPECT_EQ(curve->rateId(), TorqueCurve::kNone);
    expectAccurate(*curve, arm, *path, grid);
  }
  const LinearConstraintPtrs torque = jointLimits(true) + torqueLimit(arm);
  const LinearConstraintPtrs limits = torque + torqueRateLimit(sticky);
  const PlanResult a = plan(path, limits, fastPlanOptions()),
                   b = plan(path, torque + torqueRateLimit<DirectTorqueRate>(sticky),
                            fastPlanOptions());
  expectValid(a, limits);
  ASSERT_TRUE(b.ok());
  EXPECT_TRUE(isNear(a.data.gridpoints, b.data.gridpoints));
  EXPECT_TRUE(isNear(a.data.path_velocities_squared, b.data.path_velocities_squared, 1e-9));
}

TEST(TorqueCurve, ReportsInvalidTorqueRates) {
  const Arm arm;
  const auto path = spline(1);
  auto wrongSize = [](const Vector&, const Vector&, const Vector&, const Vector&) {
    return Vector();
  };
  auto notFinite = [](const Vector&, const Vector&, const Vector&, const Vector&) {
    return Vector(Vector::Constant(2, std::nan("")));
  };
  auto wrongTorqueSize = [](const Vector&, const Vector&, const Vector&) { return Vector(); };
  const LinearConstraintPtrs torque = jointLimits(true) + torqueLimit(arm);
  auto message = [&](const LinearConstraintPtr& rate) {
    const PlanResult result = plan(path, torque + rate, fastPlanOptions());
    EXPECT_EQ(result.status(), ReturnCode::ERR_INVALID_INPUT);
    return result.data.message;
  };
  for (const JointTorqueRate::InverseDynamicsDot& f :
       {JointTorqueRate::InverseDynamicsDot(wrongSize),
        JointTorqueRate::InverseDynamicsDot(notFinite)})
    EXPECT_EQ(message(std::make_shared<JointTorqueRate>(f, kTorqueRate)),
              message(std::make_shared<DirectTorqueRate>(f, kTorqueRate)));
  const JointTorqueRate::InverseDynamics f = wrongTorqueSize;
  EXPECT_EQ(message(std::make_shared<JointTorqueRate>(f, kTorqueRate)),
            message(std::make_shared<DirectTorqueRate>(f, kTorqueRate)));
}

// With friction in both functions, neither uses the curve.
TEST(TorqueCurve, RejectsATorqueRateWithFriction) {
  Arm sticky;
  sticky.friction = 5;
  const auto path = spline(1);
  for (const LinearConstraintPtrs& own :
       {LinearConstraintPtrs{torqueLimit(sticky), torqueRateLimit(sticky)},
        LinearConstraintPtrs{torqueRateLimit(sticky)}}) {
    LinearConstraintPtrs limits = jointLimits(true);
    limits.insert(limits.end(), own.begin(), own.end());
    const auto curve = TorqueCurve::create(limits, *path);
    ASSERT_TRUE(curve);
    curve->setGrid(uniformGrid(*path, 60));
    EXPECT_FALSE(curve->ready());
    expectValid(plan(path, limits, fastPlanOptions()), limits);
  }
}

TEST(TorqueCurve, TorqueRatePlansMatchDirectEvaluation) {
  const Arm arm, directArm;
  struct Case {
    const char* name;
    Limits torque, rate;
    bool jerk, exact, torqueLimited = true;
  };
  const std::vector<Case> cases{
      {"finite differences", kTorque, kTorqueRate, true, false},
      {"exact", kTorque, kTorqueRate, true, true},
      {"no jerk limit", kTorque, kTorqueRate, false, false},
      {"tight", vec(80, 24), vec(200, 60), true, true},
      {"asymmetric", kTorque, Limits(vec(-300, -200), vec(500, 150)), true, false},
      {"unlimited joint", kTorque, vec(400, kInf), true, false},
      {"never reached", kTorque, vec(2e4, 1e4), true, true},
      {"rate only", kTorque, kTorqueRate, true, false, false},
      {"rate only, no jerk limit", kTorque, kTorqueRate, false, false, false},
  };
  for (const Case& test : cases) {
    SCOPED_TRACE(test.name);
    double total = 0, directTotal = 0;
    *arm.calls = *directArm.calls = 0;
    for (unsigned seed = 1; seed <= 6; ++seed) {
      for (const auto& path : {spline(seed), blend(seed)}) {
        SCOPED_TRACE(seed);
        LinearConstraintPtrs curve = jointLimits(test.jerk), direct = curve;
        if (test.torqueLimited) {
          curve.push_back(torqueLimit(arm, test.torque));
          direct.push_back(torqueLimit(directArm, test.torque));
        }
        curve.push_back(test.exact ? exactRateLimit(arm, test.rate)
                                   : torqueRateLimit(arm, test.rate));
        direct.push_back(test.exact ? exactRateLimit<DirectTorqueRate>(directArm, test.rate)
                                    : torqueRateLimit<DirectTorqueRate>(directArm, test.rate));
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
    EXPECT_LT(2.5 * *arm.calls, *directArm.calls);
  }
}

TEST(TorqueCurve, StrictOptionsCallTheTorqueRate) {
  const Arm arm, directArm;
  const auto path = spline(2);
  const LinearConstraintPtrs limits = jointLimits(true) + torqueLimit(arm) + torqueRateLimit(arm),
                             direct = jointLimits(true) + torqueLimit<DirectTorque>(directArm) +
                                      torqueRateLimit<DirectTorqueRate>(directArm);
  const PlanResult a = plan(path, limits, strictPlanOptions()),
                   b = plan(path, direct, strictPlanOptions());
  ASSERT_TRUE(a.ok() && b.ok());
  EXPECT_EQ(*arm.calls, *directArm.calls);
  EXPECT_TRUE(isNear(a.data.path_velocities_squared, b.data.path_velocities_squared, 1e-9));
}

// Viscous friction must still be rejected when the velocity limit puts sd_max = 1 (x = 1), where
// evaluateNode() extracts b.
TEST(TorqueCurve, RejectsFrictionAtUnitPathSpeed) {
  Arm sticky;
  sticky.friction = 5;
  const auto path = PiecewisePolyPath::cubicSpline({vec(0, -0.5), vec(1, -0.5), vec(2, -0.5)});
  const LinearConstraintPtrs limits{
      std::make_shared<constraint::JointVelocity>(vec(2, 2)),
      std::make_shared<constraint::JointAcceleration>(vec(15, 15)),
      torqueLimit(sticky, vec(62, 22)),
  };
  const auto curve = TorqueCurve::create(limits, *path);
  ASSERT_TRUE(curve);
  curve->setGrid(uniformGrid(*path, 20));
  EXPECT_FALSE(curve->ready());
  expectValid(plan(path, limits, fastPlanOptions()), limits);
}

// Asymmetric finite limits must check interpolation accuracy against the tighter side so errors on
// the tighter limit stay below the enforcement tolerance.
TEST(TorqueCurve, AccurateOnStronglyAsymmetricLimits) {
  const Arm arm;
  std::mt19937 rng(8);
  std::uniform_real_distribution<double> step(-1.0, 1.0);
  Vectors w{vec(1.4, -0.3)};
  while (w.size() < 5) w.push_back(w.back() + vec(step(rng) * 0.4, step(rng) * 1.2));
  const auto path = PiecewisePolyPath::cubicSpline(w);
  const LinearConstraintPtr torque = torqueLimit(arm, Limits(vec(-10, -25), vec(150, 150)));
  const LinearConstraintPtrs limits{
      std::make_shared<constraint::JointVelocity>(vec(3, 3)),
      std::make_shared<constraint::JointAcceleration>(vec(20, 20)),
      torque,
  };
  const Vector grid = uniformGrid(*path, 8);
  const auto curve = TorqueCurve::create(limits, *path);
  ASSERT_TRUE(curve);
  curve->setGrid(grid);
  ASSERT_TRUE(curve->ready());
  for (Eigen::Index k = 0; k + 1 < grid.size(); ++k) {
    const double h = grid[k + 1] - grid[k];
    for (int m = 1; m < 10; ++m) {
      const double u = h * m / 10.0, s = grid[k] + u;
      const Vector q = path->evalSingle(s, 0), dq = path->evalSingle(s, 1),
                   ddq = path->evalSingle(s, 2);
      const double sd = 0.5 / std::max(1e-3, dq.cwiseAbs().maxCoeff()), sdd = -1.0;
      const Vector tau = arm.torque(q, sd * dq, sdd * dq + sd * sd * ddq);
      double r[2];
      curve->evalRatios(k, u, sd, sdd, 0, r, nullptr);
      const double exact0 = std::max(tau[0] / 150.0, tau[0] / -10.0);
      const double exact1 = std::max(tau[1] / 150.0, tau[1] / -25.0);
      EXPECT_NEAR(r[0], exact0, 5e-4 * std::max(1.0, exact0));
      EXPECT_NEAR(r[1], exact1, 5e-4 * std::max(1.0, exact1));
    }
  }
  const PlanResult result = plan(path, limits, fastPlanOptions());
  expectValid(result, limits);
  EXPECT_LE(worstRatio(result, {torque}), 1 + fastPlanOptions().enforcement.tolerance + 1e-4);
}

// Without a torque or joint acceleration constraint, matchesRate() must not pass huge dummy
// accelerations (~1e15..1e30) to user dynamics callbacks.
TEST(TorqueCurve, RateOnlyDoesNotPassExtremeAccelerations) {
  const Arm arm;
  double maxQd = 0, maxQdd = 0;
  auto spy = [&](const Vector& q, const Vector& qd, const Vector& qdd) {
    maxQd = std::max(maxQd, qd.cwiseAbs().maxCoeff());
    maxQdd = std::max(maxQdd, qdd.cwiseAbs().maxCoeff());
    return arm.torque(q, qd, qdd);
  };
  const auto path = PiecewisePolyPath::cubicSpline({vec(0, 0), vec(1, 0), vec(2, 0)});
  const LinearConstraintPtrs limits{
      std::make_shared<constraint::JointVelocity>(vec(3, 3)),
      std::make_shared<JointTorqueRate>(JointTorqueRate::InverseDynamics(spy), kTorqueRate),
  };
  const auto curve = TorqueCurve::create(limits, *path);
  ASSERT_TRUE(curve);
  curve->setGrid(uniformGrid(*path, 20));
  EXPECT_TRUE(curve->ready());
  EXPECT_LT(maxQd, 1e3);
  EXPECT_LT(maxQdd, 1e4);
}

TEST(TorqueCurve, MergesSmoothIntervalsOnDenseGrids) {
  for (const auto& path : {spline(3), blend(4)}) {
    const Vector grid = uniformGrid(*path, 400);
    // Quadratic (torque only) and quartic (torque + torque rate) on dense grids.
    for (bool withRate : {false, true}) {
      const Arm arm;
      LinearConstraintPtrs limits = jointLimits(withRate) + torqueLimit(arm);
      if (withRate) limits.push_back(torqueRateLimit(arm));
      const auto curve = TorqueCurve::create(limits, *path);
      ASSERT_TRUE(curve);
      curve->setGrid(grid);
      ASSERT_TRUE(curve->ready());
      EXPECT_LT(*arm.calls, withRate ? 1800 : 1600);
      expectAccurate(*curve, arm, *path, grid);
      if (withRate) expectAccurateRate(*curve, arm, *path, grid);
      // Grid refinement after dense chunking preserves accuracy and only evaluates new intervals.
      *arm.calls = 0;
      Vector finer(grid.size() + 1);
      finer << grid.head(201), 0.5 * (grid[200] + grid[201]), grid.tail(grid.size() - 201);
      curve->setGrid(finer);
      ASSERT_TRUE(curve->ready());
      if (withRate) ASSERT_TRUE(curve->hasRate());
      EXPECT_EQ(*arm.calls, 0);
      expectAccurate(*curve, arm, *path, finer);
      if (withRate) expectAccurateRate(*curve, arm, *path, finer);
      // Second refinement in the same merged chunk must keep piece ordering and accuracy intact.
      *arm.calls = 0;
      Vector finer2(finer.size() + 2);
      finer2 << finer.head(199), 0.5 * (finer[198] + finer[199]), finer.segment(199, 4),
          0.5 * (finer[202] + finer[203]), finer.tail(finer.size() - 203);
      curve->setGrid(finer2);
      ASSERT_TRUE(curve->ready());
      if (withRate) ASSERT_TRUE(curve->hasRate());
      expectAccurate(*curve, arm, *path, finer2);
      if (withRate) expectAccurateRate(*curve, arm, *path, finer2);
      // Third refinement adjacent to the earlier refined intervals.
      Vector finer3(finer2.size() + 1);
      finer3 << finer2.head(202), 0.5 * (finer2[201] + finer2[202]),
          finer2.tail(finer2.size() - 202);
      curve->setGrid(finer3);
      ASSERT_TRUE(curve->ready());
      if (withRate) ASSERT_TRUE(curve->hasRate());
      expectAccurate(*curve, arm, *path, finer3);
      if (withRate) expectAccurateRate(*curve, arm, *path, finer3);
    }
  }
}

TEST(TorqueCurve, DenseChunkSplitAndRefinementPreservesPieceOrder) {
  // Sharp localized nonlinearity causes a merged dense-grid chunk to split internally.
  // Subsequent refinements inside the chunk must not corrupt piece ordering or evaluation.
  const auto path = PiecewisePolyPath::cubicSpline({vec(0.0, 0.0), vec(0.5, 0.2), vec(1.0, 0.0)},
                                                   Vector::LinSpaced(3, 0.0, 1.0));
  auto bumpTorque = [](const Vector& q, const Vector& qd, const Vector& qdd) -> Vector {
    const double d = (q[0] - 0.52) / 0.025;
    const double g = 5.0 * std::exp(-d * d);
    Vector tau(2);
    tau[0] = (1.0 + 0.5 * g) * qdd[0] + 0.2 * qd[0] * qd[0] + g;
    tau[1] = 1.0 * qdd[1] + 0.1 * qd[1] * qd[1] + 0.5 * std::sin(3.0 * q[0]);
    return tau;
  };
  const LinearConstraintPtrs limits{
      std::make_shared<constraint::JointVelocity>(vec(4.0, 4.0)),
      std::make_shared<constraint::JointAcceleration>(vec(20.0, 20.0)),
      std::make_shared<constraint::JointTorque>(bumpTorque, vec(25.0, 25.0)),
  };
  const auto curve = TorqueCurve::create(limits, *path);
  ASSERT_TRUE(curve);
  const Vector grid = uniformGrid(*path, 400);
  curve->setGrid(grid);
  ASSERT_TRUE(curve->ready());

  // Refine an interval inside the chunk containing the bump, then refine a second time so
  // copying an interval after a refined one hits any out-of-order piece starts.
  Vector finer1(grid.size() + 1);
  finer1 << grid.head(205), 0.5 * (grid[204] + grid[205]), grid.tail(grid.size() - 205);
  curve->setGrid(finer1);
  ASSERT_TRUE(curve->ready());

  Vector finer2(finer1.size() + 1);
  finer2 << finer1.head(10), 0.5 * (finer1[9] + finer1[10]), finer1.tail(finer1.size() - 10);
  curve->setGrid(finer2);
  ASSERT_TRUE(curve->ready());

  // Verify accuracy across every interval around the bump (intervals 180..230).
  const Vector zero = Vector::Zero(2);
  for (Eigen::Index k = 180; k < 230; ++k) {
    const double h = finer2[k + 1] - finer2[k];
    for (double frac : {0.1, 0.5, 0.9}) {
      const double u = frac * h, s = finer2[k] + u;
      const Vector q = path->evalSingle(s, 0), dq = path->evalSingle(s, 1),
                   ddq = path->evalSingle(s, 2);
      TorqueCurve::Coefficients f, df;
      curve->evalBlock(curve->locate(k, u), 0, &f, &df);
      const Vector exactC = bumpTorque(q, zero, zero);
      const Vector exactA = bumpTorque(q, zero, dq) - exactC;
      EXPECT_NEAR(f.c[0], exactC[0], 0.05) << "k=" << k << " frac=" << frac;
      EXPECT_NEAR(f.a[0], exactA[0], 0.05) << "k=" << k << " frac=" << frac;
    }
  }
}

TEST(TorqueCurve, InfiniteAndSubnormalBoundsHandledCleanly) {
  const Arm arm;
  const auto path = PiecewisePolyPath::cubicSpline({vec(0.0, 0.0), vec(0.8, -0.6), vec(1.4, 0.4)},
                                                   Vector::LinSpaced(3, 0.0, 1.0));
  const Vector grid = uniformGrid(*path, 20);

  // Subnormal torque bound whose reciprocal overflows to +inf must not be accepted into
  // reciprocal-based TorqueCurve.
  {
    const double sub = std::numeric_limits<double>::denorm_min() * 4.0;
    const LinearConstraintPtrs cs{
        std::make_shared<constraint::JointVelocity>(vec(3.0, 3.0)),
        std::make_shared<constraint::JointTorque>(
            arm.function(), constraint::Limits(vec(-sub, -10.0), vec(sub, 10.0))),
    };
    const auto curve = TorqueCurve::create(cs, *path);
    EXPECT_FALSE(curve);
  }

  // Unbounded joint (+inf/-inf) in JointTorque and JointTorqueRate must give exact 0 ratio on
  // the unbounded joint and match exact planning without bogus infinite-bound LP rows.
  {
    const LinearConstraintPtrs cs{
        std::make_shared<constraint::JointVelocity>(vec(3.0, 3.0)),
        std::make_shared<constraint::JointAcceleration>(vec(15.0, 15.0)),
        std::make_shared<constraint::JointTorque>(
            arm.function(), constraint::Limits(vec(-100.0, -kInf), vec(100.0, kInf))),
        std::make_shared<constraint::JointTorqueRate>(
            arm.rateFunction(), constraint::Limits(vec(-250.0, -kInf), vec(250.0, kInf))),
    };
    const auto curve = TorqueCurve::create(cs, *path);
    ASSERT_TRUE(curve);
    curve->setGrid(grid);
    ASSERT_TRUE(curve->ready());
    ASSERT_TRUE(curve->hasTorque());
    ASSERT_TRUE(curve->hasRate());
    EXPECT_EQ(curve->limits(0).hiMask, 1u);
    EXPECT_EQ(curve->limits(0).loMask, 1u);
    EXPECT_EQ(curve->rateLimits(0).hiMask, 1u);
    EXPECT_EQ(curve->rateLimits(0).loMask, 1u);
    double tRatios[2], rRatios[2];
    curve->evalRatios(5, 0.5 * (grid[6] - grid[5]), 1.0, 2.0, 3.0, tRatios, rRatios);
    EXPECT_EQ(tRatios[1], 0.0);
    EXPECT_EQ(rRatios[1], 0.0);
    const PlanResult fastRes = plan(path, cs, fastPlanOptions());
    const PlanResult strictRes = plan(path, cs, strictPlanOptions());
    ASSERT_TRUE(fastRes.ok()) << fastRes.data.message;
    ASSERT_TRUE(strictRes.ok()) << strictRes.data.message;
    EXPECT_TRUE(fastRes.data.limits_satisfied);
    for (const auto& c : cs) EXPECT_LE(c->maxLimitRatio(*fastRes.trajectory, 64), 1.0 + 1e-3);
    EXPECT_NEAR(fastRes.trajectory->duration(), strictRes.trajectory->duration(),
                0.02 * strictRes.trajectory->duration());
  }

  // One-sided infinite bounds (only upper or only lower finite per joint).
  {
    const LinearConstraintPtrs cs{
        std::make_shared<constraint::JointVelocity>(vec(3.0, 3.0)),
        std::make_shared<constraint::JointAcceleration>(vec(15.0, 15.0)),
        std::make_shared<constraint::JointTorque>(
            arm.function(), constraint::Limits(vec(-100.0, -kInf), vec(kInf, 100.0))),
        std::make_shared<constraint::JointTorqueRate>(
            arm.rateFunction(), constraint::Limits(vec(-kInf, -250.0), vec(250.0, kInf))),
    };
    const auto curve = TorqueCurve::create(cs, *path);
    ASSERT_TRUE(curve);
    curve->setGrid(grid);
    ASSERT_TRUE(curve->ready());
    EXPECT_EQ(curve->limits(0).loMask, 1u);
    EXPECT_EQ(curve->limits(0).hiMask, 2u);
    EXPECT_EQ(curve->rateLimits(0).hiMask, 1u);
    EXPECT_EQ(curve->rateLimits(0).loMask, 2u);
    const PlanResult fastRes = plan(path, cs, fastPlanOptions());
    const PlanResult strictRes = plan(path, cs, strictPlanOptions());
    ASSERT_TRUE(fastRes.ok()) << fastRes.data.message;
    ASSERT_TRUE(strictRes.ok()) << strictRes.data.message;
    EXPECT_TRUE(fastRes.data.limits_satisfied);
    for (const auto& c : cs) EXPECT_LE(c->maxLimitRatio(*fastRes.trajectory, 64), 1.0 + 1e-3);
    EXPECT_NEAR(fastRes.trajectory->duration(), strictRes.trajectory->duration(),
                0.02 * strictRes.trajectory->duration());
  }
}

TEST(TorqueCurve, SupportsMoreThanEightDof) {
  auto makeDyn = [](const std::shared_ptr<int>& calls) {
    auto tau = [calls](const Vector& q, const Vector& qd, const Vector& qdd) {
      ++*calls;
      const Eigen::Index n = q.size();
      Vector out(n);
      for (Eigen::Index j = 0; j < n; ++j) {
        const double m = 1.0 + 0.1 * static_cast<double>(j) + 0.25 * std::cos(q[j]);
        const double c = -0.25 * std::sin(q[j]) * qd[j] * qd[j];
        const double g = (2.0 + 0.3 * static_cast<double>(j)) * std::sin(q[j]);
        out[j] = m * qdd[j] + c + g;
      }
      return out;
    };
    auto tauDot = [calls](const Vector& q, const Vector& qd, const Vector& qdd,
                          const Vector& qddd) {
      ++*calls;
      const Eigen::Index n = q.size();
      Vector out(n);
      for (Eigen::Index j = 0; j < n; ++j) {
        const double m = 1.0 + 0.1 * static_cast<double>(j) + 0.25 * std::cos(q[j]);
        const double dm = -0.25 * std::sin(q[j]) * qd[j];
        const double ddm = -0.25 * std::cos(q[j]) * qd[j] * qd[j];
        const double dg = (2.0 + 0.3 * static_cast<double>(j)) * std::cos(q[j]) * qd[j];
        out[j] = m * qddd[j] + 3 * dm * qdd[j] + ddm * qd[j] + dg;
      }
      return out;
    };
    return std::make_pair(tau, tauDot);
  };

  for (const Eigen::Index dof : {9, 12, 17}) {
    SCOPED_TRACE(dof);
    std::mt19937 rng(42 + static_cast<unsigned>(dof));
    std::uniform_real_distribution<double> step(-0.7, 0.7);
    Vectors w{Vector::Zero(dof)};
    for (int k = 0; k < 5; ++k) {
      Vector next = w.back();
      for (Eigen::Index j = 0; j < dof; ++j) next[j] += step(rng);
      w.push_back(next);
    }
    const auto path = PiecewisePolyPath::cubicSpline(w);
    const auto calls = std::make_shared<int>(0);
    const auto [tau, tauDot] = makeDyn(calls);
    Vector tLo = Vector::Constant(dof, -25.0), tHi = Vector::Constant(dof, 25.0);
    Vector rLo = Vector::Constant(dof, -180.0), rHi = Vector::Constant(dof, 180.0);
    // Asymmetric and one-sided infinite bounds in block >= 1.
    tHi[8] = kInf;
    rLo[8] = -kInf;
    const double mid = 0.5 * (path->pathInterval()[0] + path->pathInterval()[1]);
    const Vector pos = (Vector(4) << path->pathInterval()[0], mid, mid, path->pathInterval()[1])
                           .finished(),
                 fac = (Vector(4) << 1.0, 1.0, 0.7, 0.7).finished();
    const LinearConstraintPtrs limits{
        std::make_shared<constraint::JointVelocity>(Vector::Constant(dof, 2.5)),
        std::make_shared<constraint::JointAcceleration>(Vector::Constant(dof, 10.0)),
        std::make_shared<constraint::JointJerk>(Vector::Constant(dof, 80.0)),
        std::make_shared<JointTorque>(tau, Limits(tLo, tHi).scaled(pos, fac)),
        std::make_shared<JointTorqueRate>(tauDot, Limits(rLo, rHi).scaled(pos, fac)),
    };

    const LinearConstraintPtrs constLimits{
        std::make_shared<constraint::JointVelocity>(Vector::Constant(dof, 2.5)),
        std::make_shared<constraint::JointAcceleration>(Vector::Constant(dof, 10.0)),
        std::make_shared<constraint::JointJerk>(Vector::Constant(dof, 80.0)),
        std::make_shared<JointTorque>(tau, Limits(tLo, tHi)),
        std::make_shared<JointTorqueRate>(tauDot, Limits(rLo, rHi)),
    };
    const auto constCurve = TorqueCurve::create(constLimits, *path);
    ASSERT_TRUE(constCurve);
    EXPECT_EQ(constCurve->numBlocks(), static_cast<std::size_t>((dof + 7) / 8));
    const Vector grid = uniformGrid(*path, 60);
    constCurve->setGrid(grid);
    ASSERT_TRUE(constCurve->ready());
    ASSERT_TRUE(constCurve->hasTorque());
    ASSERT_TRUE(constCurve->hasRate());

    // Refine one interval inside a merged chunk to test shifted multi-block piece reuse.
    Vector finer(grid.size() + 1);
    finer << grid.head(15), 0.5 * (grid[14] + grid[15]), grid.tail(grid.size() - 15);
    constCurve->setGrid(finer);
    ASSERT_TRUE(constCurve->ready());
    for (Eigen::Index k : {Eigen::Index(0), Eigen::Index(14), Eigen::Index(15), Eigen::Index(16),
                           finer.size() - 2}) {
      const double u = 0.37 * (finer[k + 1] - finer[k]), s = finer[k] + u;
      const Vector q = path->evalSingle(s, 0), dq = path->evalSingle(s, 1),
                   ddq = path->evalSingle(s, 2), dddq = path->evalSingle(s, 3);
      const double sd = 0.8, sdd = -1.2, sddd = 4.0;
      const Vector qd = dq * sd, qdd = dq * sdd + ddq * (sd * sd),
                   qddd = dq * sddd + 3 * ddq * (sd * sdd) + dddq * (sd * sd * sd);
      const Vector exactT = tau(q, qd, qdd), exactR = tauDot(q, qd, qdd, qddd);
      Vector tRat(dof), rRat(dof);
      constCurve->evalRatios(k, u, sd, sdd, sddd, tRat.data(), rRat.data());
      for (Eigen::Index j = 0; j < dof; ++j) {
        const double expT = std::max(std::isfinite(tHi[j]) ? exactT[j] / tHi[j] : 0.0,
                                     std::isfinite(tLo[j]) ? exactT[j] / tLo[j] : 0.0);
        const double expR = std::max(std::isfinite(rHi[j]) ? exactR[j] / rHi[j] : 0.0,
                                     std::isfinite(rLo[j]) ? exactR[j] / rLo[j] : 0.0);
        EXPECT_NEAR(tRat[j], expT, 2e-3 * std::max(1.0, std::abs(expT)));
        EXPECT_NEAR(rRat[j], expR, 4e-3 * std::max(1.0, std::abs(expR)));
      }
    }

    *calls = 0;
    const PlanResult fastRes = plan(path, limits, fastPlanOptions());
    const int fastCalls = *calls;
    *calls = 0;
    const PlanResult strictRes = plan(path, limits, strictPlanOptions());
    ASSERT_TRUE(fastRes.ok()) << fastRes.data.message;
    ASSERT_TRUE(strictRes.ok()) << strictRes.data.message;
    EXPECT_TRUE(fastRes.data.limits_satisfied);
    EXPECT_LT(fastCalls, *calls / 2);
    for (const auto& c : limits) EXPECT_LE(c->maxLimitRatio(*fastRes.trajectory, 64), 1.0 + 1e-3);
    EXPECT_NEAR(fastRes.trajectory->duration(), strictRes.trajectory->duration(),
                0.03 * strictRes.trajectory->duration());
  }
}

TEST(TorqueCurve, SetGridRejectsInvalidLimitRegion) {
  const Arm arm;
  const auto path = spline(4);
  const double s0 = path->pathInterval()[0], s1 = path->pathInterval()[1];
  const double mid = 0.5 * (s0 + s1);
  auto failFlag = std::make_shared<bool>(false);
  const Limits lim = Limits(kTorque).scaled([failFlag, mid](double s) -> double {
    return (*failFlag && std::abs(s - mid) < 0.05) ? 0.0 : 1.0;
  });
  const LinearConstraintPtrs limits = jointLimits(true) + torqueLimit(arm, lim);
  detail::LimitSteps steps(limits, *path);
  const auto curve = TorqueCurve::create(limits, *path, &steps);
  ASSERT_TRUE(curve);
  const Vector grid = steps.addTo(uniformGrid(*path, 11));
  steps.setGrid(grid);
  *failFlag = true;
  curve->setGrid(grid);
  EXPECT_FALSE(curve->ready());
}
