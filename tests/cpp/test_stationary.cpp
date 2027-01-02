// A path that does not move (a motion to the current configuration, which
// planners and robot programs produce) is a valid request: its trajectory
// holds the start at rest, for no time unless a duration is requested.
#include <gtest/gtest.h>

#include <vegam/all.hpp>

using namespace vegam;

namespace {

GeometricPathPtr constantSpline(const Vector& q, int nwp = 4) {
  return PiecewisePolyPath::cubicSpline(Vectors(nwp, q), Vector::LinSpaced(nwp, 0, 1),
                                        {BoundaryCond::Clamped, BoundaryCond::Clamped});
}

LinearConstraintPtrs jointLimits(int dof, bool jerk = true) {
  LinearConstraintPtrs c{std::make_shared<constraint::JointVelocity>(Vector::Ones(dof)),
                         std::make_shared<constraint::JointAcceleration>(Vector::Ones(dof))};
  if (jerk) c.push_back(std::make_shared<constraint::JointJerk>(Vector::Constant(dof, 10)));
  return c;
}

// A path of the user that stays at q.
class ConstantPath : public GeometricPath {
 public:
  explicit ConstantPath(Vector q) : GeometricPath(static_cast<int>(q.size())), m_q(std::move(q)) {}
  Vector evalSingle(value_type, int order) const override {
    return order == 0 ? m_q : Vector::Zero(m_q.size());
  }
  bool isConstant() const override { return true; }
  Bound pathInterval() const override { return Bound(0, 2); }

 private:
  Vector m_q;
};

void checkHolds(const Parameterizer& traj, const Vector& q, double duration) {
  EXPECT_EQ(traj.duration(), duration);
  const Vector ts = Vector::LinSpaced(5, 0, duration);
  Vectors qs, qd, qdd, qddd;
  traj.evalDerivatives(ts, qs, qd, qdd, qddd);
  for (int i = 0; i < ts.size(); ++i) {
    EXPECT_EQ((qs[i] - q).norm(), 0);
    EXPECT_TRUE(qd[i].norm() == 0 && qdd[i].norm() == 0 && qddd[i].norm() == 0);
  }
}

}  // namespace

TEST(Stationary, ConstantPathHasZeroDuration) {
  const Vector q = (Vector(3) << 0.3, -1.2, 2.0).finished();
  for (bool jerk : {false, true}) {
    std::unique_ptr<PathParameterizationAlgorithm> algo;
    if (jerk)
      algo = std::make_unique<algorithm::TOPPRA3>(constantSpline(q), jointLimits(3));
    else
      algo = std::make_unique<algorithm::TOPPRA>(constantSpline(q), jointLimits(3, false));
    EXPECT_EQ(algo->computePathParameterization(), ReturnCode::OK);
    const ParameterizationData& data = algo->parameterizationData();
    EXPECT_TRUE(data.stationary);
    EXPECT_TRUE(data.limits_satisfied);
    EXPECT_TRUE(data.max_limit_ratio.has_value() && *data.max_limit_ratio == 0);
    EXPECT_TRUE(data.minimum_duration.has_value() && *data.minimum_duration == 0);
    EXPECT_EQ(data.path_velocities_squared.size(), data.gridpoints.size());
    EXPECT_EQ(data.path_velocities_squared.cwiseAbs().maxCoeff(), 0);
    const ParameterizerPtr traj = algo->makeParameterizer();
    EXPECT_NE(dynamic_cast<const parameterizer::Stationary*>(traj.get()), nullptr);
    checkHolds(*traj, q, 0);
    Vector times;
    Vectors qs, qd, qdd, qddd;
    traj->sampleAtCycle(0.001, times, qs, qd, qdd, qddd);
    EXPECT_TRUE(times.size() == 1 && (qs[0] - q).norm() == 0);
  }
  // Waypoints joined by lines, all the same.
  auto blended = PiecewisePolyPath::blendedWaypoints(Vectors(3, q), 0.01);
  EXPECT_EQ(blended->waypointPositions(), Vector::Zero(3));
  algorithm::TOPPRA3 lines(blended, jointLimits(3));
  EXPECT_EQ(lines.computePathParameterization(), ReturnCode::OK);
  checkHolds(*lines.makeParameterizer(), q, 0);
  // Also a path of the user, which explicitly declares itself constant.
  algorithm::TOPPRA3 custom(std::make_shared<ConstantPath>(q), jointLimits(3));
  EXPECT_EQ(custom.computePathParameterization(), ReturnCode::OK);
  EXPECT_TRUE(custom.parameterizationData().stationary);
  checkHolds(*custom.makeParameterizer(), q, 0);
}

TEST(Stationary, ConstantPathHoldsForTargetDurationAndCycleTime) {
  const Vector q = Vector::Constant(2, 0.5);
  PlanOptions algoOptions;
  algoOptions.duration = 0.75;
  algorithm::TOPPRA3 algo(constantSpline(q), jointLimits(2), algoOptions);
  EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
  EXPECT_TRUE(algo.parameterizationData().minimum_duration.has_value() &&
              *algo.parameterizationData().minimum_duration == 0);
  checkHolds(*algo.makeParameterizer(), q, 0.75);
  algoOptions.duration = 0.0101;
  algoOptions.cycle_time = 0.004;
  algorithm::TOPPRA3 quantized(constantSpline(q), jointLimits(2), algoOptions);
  EXPECT_EQ(quantized.computePathParameterization(), ReturnCode::OK);
  EXPECT_NEAR(quantized.makeParameterizer()->duration(), 0.012, 1e-15);
  algoOptions.duration = 0.0;
  algorithm::TOPPRA3 atRest(constantSpline(q), jointLimits(2), algoOptions);
  EXPECT_EQ(atRest.computePathParameterization(), ReturnCode::OK);
  EXPECT_EQ(atRest.makeParameterizer()->duration(), 0);
}

TEST(Stationary, ConstantPathChecksLimitsAtRest) {
  const Vector q = Vector::Constant(2, 0.4);
  // Gravity above the torque limit: the robot cannot even hold still.
  auto gravity = [](const Vector& qq, const Vector&, const Vector& qdd) -> Vector {
    return (qdd + 10 * qq.array().cos().matrix()).eval();
  };
  LinearConstraintPtrs constraints = jointLimits(2);
  constraints.push_back(std::make_shared<constraint::JointTorque>(gravity, Vector::Constant(2, 5)));
  algorithm::TOPPRA3 algo(constantSpline(q), constraints);
  EXPECT_EQ(algo.computePathParameterization(), ReturnCode::ERR_LIMITS_NOT_SATISFIED);
  const ParameterizationData& data = algo.parameterizationData();
  EXPECT_TRUE(data.stationary);
  EXPECT_FALSE(data.limits_satisfied);
  EXPECT_FALSE(data.minimum_duration.has_value());
  EXPECT_TRUE(data.limiting_constraint.has_value() && *data.limiting_constraint == 3);
  ASSERT_TRUE(data.max_limit_ratio.has_value());
  EXPECT_NEAR(*data.max_limit_ratio, 10 * std::cos(0.4) / 5, 1e-12);
  EXPECT_TRUE(data.failure_position.has_value() && std::isfinite(*data.failure_position));
}

TEST(Stationary, ReturningToStartIsNotStationary) {
  // The same start and goal, but the robot moves in between.
  const Vector a = Vector::Zero(2), b = Vector::Ones(2);
  auto loop = PiecewisePolyPath::cubicSpline(Vectors{a, b, a}, Vector::LinSpaced(3, 0, 1),
                                             {BoundaryCond::Clamped, BoundaryCond::Clamped});
  algorithm::TOPPRA3 algo(loop, jointLimits(2));
  EXPECT_EQ(algo.computePathParameterization(), ReturnCode::OK);
  EXPECT_FALSE(algo.parameterizationData().stationary);
  EXPECT_GT(algo.makeParameterizer()->duration(), 0);
  // A motion far below the round-off of the configuration is no motion; one
  // above it is a motion.
  for (double amplitude : {1e-17, 1e-9}) {
    Vectors w(3, Vector::Constant(2, 1.0));
    w[1][0] += amplitude;
    auto tiny = PiecewisePolyPath::cubicSpline(w, Vector::LinSpaced(3, 0, 1),
                                               {BoundaryCond::Clamped, BoundaryCond::Clamped});
    algorithm::TOPPRA3 small(tiny, jointLimits(2));
    EXPECT_EQ(small.computePathParameterization(), ReturnCode::OK);
    EXPECT_EQ(small.parameterizationData().stationary, (amplitude < 1e-12));
  }
}

TEST(Stationary, HoldChecksAlgebraicLoadsWithoutRatioCallback) {
  // An extension can describe a payload load algebraically without supplying
  // the optional continuous-output ratio callback. At rest the exact static
  // row is available directly: the payload requires 2 N m and the cap is 1.
  class Load : public LinearConstraint {
   public:
    explicit Load(double cap) : LinearConstraint(1, 1, true, false, false), cap_(cap) {}
    void computeParamsImpl(const GeometricPath&, const Vector& grid, Vectors& a, Vectors& b,
                           Vectors& c, Matrices& F, Vectors& g, Bounds&, Bounds&) const override {
      for (Eigen::Index i = 0; i < grid.size(); ++i) {
        a[i][0] = b[i][0] = 0;
        c[i][0] = 2;
      }
      F[0](0, 0) = 1;
      g[0][0] = cap_;
    }

   private:
    double cap_;
  };
  const auto path = constantSpline(Vector::Zero(1));
  PlanOptions options;
  options.duration = 1;
  const auto failed = plan(path, {std::make_shared<Load>(1)}, options);
  EXPECT_EQ(failed.status(), ReturnCode::ERR_LIMITS_NOT_SATISFIED);
  EXPECT_EQ(failed.trajectory, nullptr);
  ASSERT_TRUE(failed.best_attempt);
  EXPECT_EQ(failed.best_attempt->duration(), 1);
  EXPECT_TRUE(!failed.data.limits_satisfied && failed.data.limiting_constraint.has_value() &&
              *failed.data.limiting_constraint == 0);
  ASSERT_TRUE(failed.data.max_limit_ratio.has_value());
  EXPECT_NEAR(*failed.data.max_limit_ratio, 2, 1e-12);
  EXPECT_TRUE(failed.data.failure_position.has_value() &&
              std::isfinite(*failed.data.failure_position));
  const auto held = plan(path, {std::make_shared<Load>(2)}, options);
  EXPECT_TRUE(held.ok() && held.data.stationary);
  ASSERT_TRUE(held.data.max_limit_ratio.has_value());
  EXPECT_NEAR(*held.data.max_limit_ratio, 1, 1e-12);
  if (held.trajectory) EXPECT_EQ(held.trajectory->duration(), 1);
}

TEST(Stationary, HoldChecksCanonicalSpeedAndAccelerationBounds) {
  class RestBound : public LinearConstraint {
   public:
    explicit RestBound(bool speed) : LinearConstraint(0, 0, true, !speed, speed) {}
    void computeParamsImpl(const GeometricPath&, const Vector&, Vectors&, Vectors&, Vectors&,
                           Matrices&, Vectors&, Bounds& u, Bounds& x) const override {
      // All other knots have their default bounds, which contain zero.
      if (hasXbounds())
        x[1] = Bound(0.5, 1);
      else
        u[1] = Bound(-2, -1);
    }
  };
  PlanOptions options;
  options.intervals = 2;
  for (bool speed : {false, true}) {
    const auto result =
        plan(constantSpline(Vector::Zero(1)), {std::make_shared<RestBound>(speed)}, options);
    EXPECT_EQ(result.status(), ReturnCode::ERR_LIMITS_NOT_SATISFIED);
    EXPECT_TRUE(result.data.max_limit_ratio.has_value() &&
                std::isinf(*result.data.max_limit_ratio));
    ASSERT_TRUE(result.data.failure_position.has_value());
    EXPECT_NEAR(*result.data.failure_position, 0.5, 1e-12);
  }
}

TEST(Stationary, HoldChecksBothThirdOrderRowsAtInteriorKnot) {
  class StaticRow : public LinearConstraint {
   public:
    explicit StaticRow(int side) : LinearConstraint(0, 0, true, false, false), side_(side) {}
    int order() const override { return 3; }
    void computeThirdOrderIntervalParams(const GeometricPath&, const Vector& grid, const Vectors&,
                                         const Vectors&, const Vectors&, const Vectors&,
                                         const Vectors&, Vectors& a, Vectors& b, Vectors& c,
                                         Vectors& e, Vectors& d, Vectors& g) const override {
      a.assign(2 * (grid.size() - 1), Vector::Zero(1));
      b = c = e = a;
      g.assign(a.size(), Vector::Constant(1, -2));
      d = g;
      if (side_ >= 0) d[side_][0] = -1;
    }
    void computeParamsImpl(const GeometricPath&, const Vector&, Vectors&, Vectors&, Vectors&,
                           Matrices&, Vectors&, Bounds&, Bounds&) const override {}

   private:
    int side_;
  };
  PlanOptions options;
  options.intervals = 2;
  const auto path = constantSpline(Vector::Zero(1));
  for (int side : {1, 2}) {
    const auto result = plan(path, {std::make_shared<StaticRow>(side)}, options);
    EXPECT_EQ(result.status(), ReturnCode::ERR_LIMITS_NOT_SATISFIED);
    ASSERT_TRUE(result.data.max_limit_ratio.has_value());
    EXPECT_NEAR(*result.data.max_limit_ratio, 2, 1e-12);
    EXPECT_GE(result.data.gridpoints.size(), 2);
    if (result.data.gridpoints.size() >= 2) {
      ASSERT_TRUE(result.data.failure_position.has_value());
      EXPECT_NEAR(*result.data.failure_position, result.data.gridpoints[1], 1e-12);
    }
  }
  EXPECT_TRUE(plan(path, {std::make_shared<StaticRow>(-1)}, options).ok());
}
