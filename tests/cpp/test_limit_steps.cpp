// Limits that step along the path, e.g. in slow zones: each step becomes a gridpoint, and planning
// takes about as long as with constant limits.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <vegam/all.hpp>

#include "algorithm/limit_steps.hpp"
#include "algorithm/toppra3_core.hpp"
#include "algorithm/torque_curve.hpp"
#include "limit_ratio_helpers.hpp"

using namespace vegam;
using constraint::Limits;
using constraint::scaledLimit;
using detail::LimitSteps;

namespace {

Vector vec(std::initializer_list<double> values) {
  return Eigen::Map<const Vector>(values.begin(), static_cast<Eigen::Index>(values.size()));
}

// Factors of the limits: `low` before `from` and after `to`, and 1 in between.
struct Zones {
  double from = 1.0 / 3, to = 2.0 / 3, low = 0.3;
  Vector positions() const { return vec({0, from, from, to, to, 1}); }
  Vector factors() const { return vec({low, low, 1, 1, low, low}); }
  constraint::ScalarLimitFn function() const {
    return [z = *this](double s) { return s >= z.from && s < z.to ? 1.0 : z.low; };
  }
};

const Vector kVelocity = vec({3, 3}), kAcceleration = vec({15, 15}), kJerk = vec({150, 150});
const Vector kTorque = vec({110, 60}), kTorqueRate = vec({700, 250});

// An arm in a horizontal plane, with link lengths of 0.6 m and 0.5 m.
Vector torque(const Vector& q, const Vector& qd, const Vector& qdd) {
  const double c = std::cos(q[1]), h = 0.9 * std::sin(q[1]);
  const double m22 = 0.75, m12 = m22 + 0.9 * c, m11 = 3.27 + 1.8 * c;
  return vec({m11 * qdd[0] + m12 * qdd[1] - h * (2 * qd[0] * qd[1] + qd[1] * qd[1]),
              m12 * qdd[0] + m22 * qdd[1] + h * qd[0] * qd[0]});
}
// The path of its end, which is a cubic polynomial of the joint positions here for simplicity.
Vector toolVelocity(const Vector& q, const Vector& qd) {
  return vec({0.6 * qd[0], 0.5 * qd[1], 0.2 * (q[0] * qd[1] + q[1] * qd[0])});
}

PiecewisePolyPathPtr spline(unsigned seed, int count = 6) {
  std::minstd_rand rng(seed);
  auto step = [&] { return 1.8 * (rng() - rng.min()) / double(rng.max() - rng.min()) - 0.9; };
  Vectors w{vec({0.6, -1})};
  while (static_cast<int>(w.size()) < count) {
    const double a = step(), b = step();
    w.push_back(w.back() + vec({a, b}));
  }
  return PiecewisePolyPath::cubicSpline(w, Vector::LinSpaced(count, 0, 1),
                                        {BoundaryCond::Clamped, BoundaryCond::Clamped});
}

using Scale = std::function<Limits(const Vector&)>;
// All joint limits, scaled by `scale`, and a tool speed limit.
LinearConstraintPtrs allLimits(const Scale& scale, constraint::ScalarLimitFn speed,
                               std::shared_ptr<int> calls = std::make_shared<int>(0)) {
  auto counted = [calls](const Vector& q, const Vector& qd, const Vector& qdd) {
    ++*calls;
    return torque(q, qd, qdd);
  };
  return {std::make_shared<constraint::JointVelocity>(scale(kVelocity)),
          std::make_shared<constraint::JointAcceleration>(scale(kAcceleration)),
          std::make_shared<constraint::JointJerk>(scale(kJerk)),
          std::make_shared<constraint::ToolVelocityNorm>(toolVelocity, speed),
          std::make_shared<constraint::JointTorque>(counted, scale(kTorque)),
          std::make_shared<constraint::JointTorqueRate>(counted, scale(kTorqueRate))};
}

LinearConstraintPtrs steppedLimits(const Zones& z,
                                   std::shared_ptr<int> calls = std::make_shared<int>(0)) {
  return allLimits([&](const Vector& v) { return Limits(v).scaled(z.positions(), z.factors()); },
                   scaledLimit(1.5, z.positions(), z.factors()), calls);
}

// Largest limit ratio on a dense grid. The limits apply right up to each step.
double worstRatio(const PlanResult& result, const LinearConstraintPtrs& constraints,
                  const std::function<bool(double)>& skip = nullptr) {
  constexpr int n = 20000;
  const Vector ts = Vector::LinSpaced(n, 0, result.trajectory->duration());
  Vector s, sd, sdd, sddd;
  result.trajectory->evalPathPosition(ts, s, sd, sdd, sddd);
  Vectors q, qd, qdd, qddd;
  result.trajectory->evalDerivatives(ts, q, qd, qdd, qddd);
  double worst = 0;
  for (int i = 0; i < n; ++i) {
    if (skip && skip(s[i])) continue;
    for (const auto& c : constraints)
      worst = std::max(worst, limitRatio(*c, s[i], q[i], qd[i], qdd[i], qddd[i]));
  }
  return worst;
}

bool contains(const Vector& grid, double s, double tolerance = 1e-14) {
  return (grid.array() - s).abs().minCoeff() <= tolerance;
}

template <typename Constraint = constraint::JointVelocity>
LinearConstraintPtr limit(const Limits& limits) {
  return std::make_shared<Constraint>(limits);
}

}  // namespace

TEST(LimitSteps, FindsStepsOfEveryKindOfLimit) {
  const auto path = spline(1);
  const Zones z;
  const auto scale = z.function();
  const LinearConstraintPtrs varying{
      limit(Limits(kVelocity).scaled(z.positions(), z.factors())),
      limit(Limits(kVelocity).scaled(scale)),
      limit(Limits(2, constraint::symmetricLimits(
                          [&](double s) -> Vector { return scale(s) * kVelocity; }))),
      std::make_shared<constraint::ToolVelocityNorm>(toolVelocity, scaledLimit(1, scale)),
      std::make_shared<constraint::ToolVelocityNorm>(toolVelocity,
                                                     scaledLimit(1, z.positions(), z.factors())),
  };
  for (const auto& c : varying) {
    LimitSteps steps({c}, *path);
    EXPECT_FALSE(steps.anyContinuous());
    EXPECT_TRUE(steps.isStep(z.from));
    EXPECT_TRUE(steps.isStep(z.to));
    EXPECT_EQ(steps.zones(0).size(), 3u);
    const Vector grid = steps.addTo(Vector::LinSpaced(51, 0, 1));
    steps.setGrid(grid);
    EXPECT_TRUE(steps.constantInIntervals());
    const std::vector<LimitSteps::GridStep> at = steps.gridSteps(0);
    ASSERT_EQ(at.size(), 2u);
    // The gridpoints use the tighter limits: those before the first step, and after the second one.
    const Vector sides = steps.tighterSides(0);
    EXPECT_EQ(grid[at[0].gridpoint], z.from);
    EXPECT_LT(sides[at[0].gridpoint], z.from);
    EXPECT_EQ(grid[at[1].gridpoint], z.to);
    EXPECT_GT(sides[at[1].gridpoint], z.to);
    EXPECT_LE((sides - grid).cwiseAbs().maxCoeff(), 1e-9);
  }
  // Together they still have two steps, and other limits do not add any.
  LinearConstraintPtrs all = varying;
  all.push_back(limit(kVelocity));
  all.push_back(limit(Limits(kVelocity).scaled([](double) { return 0.5; })));
  LimitSteps steps(all, *path);
  EXPECT_FALSE(steps.anyContinuous());
  const Vector grid = steps.addTo(Vector::LinSpaced(2, 0, 1));
  EXPECT_EQ(grid.size(), 4);
  steps.setGrid(grid);
  EXPECT_TRUE(steps.gridSteps(all.size() - 1).empty());
  EXPECT_EQ(steps.tighterSides(all.size() - 1), grid);
}

TEST(LimitSteps, FindsEveryZoneThatTheCheckEnforces) {
  const auto path = spline(1);
  // Also narrower ones than the 0.5% of the path that it has to, and any width with scale points.
  for (const double width : {0.0011, 0.0051, 0.02}) {
    for (double from = 0.01; from < 0.97; from += 0.0137) {
      const Zones z{from, from + width};
      const LimitSteps steps({limit(Limits(kVelocity).scaled(z.function()))}, *path);
      EXPECT_TRUE(steps.isStep(z.from)) << from;
      EXPECT_TRUE(steps.isStep(z.to)) << from;
    }
  }
  const Zones narrow{0.5, 0.5001};
  const LimitSteps steps({limit(Limits(kVelocity).scaled(narrow.positions(), narrow.factors()))},
                         *path);
  EXPECT_TRUE(steps.isStep(narrow.from));
  EXPECT_TRUE(steps.isStep(narrow.to));
}

TEST(LimitSteps, RecognizesContinuousLimits) {
  const auto path = spline(1);
  struct Custom : constraint::JointVelocity {
    using constraint::JointVelocity::JointVelocity;
  };
  const Zones z;
  const Limits stepped = Limits(kVelocity).scaled(z.positions(), z.factors());
  auto continuous = [&](const LinearConstraintPtr& c) {
    LimitSteps steps({c}, *path);
    steps.setGrid(steps.addTo(Vector::LinSpaced(51, 0, 1)));
    EXPECT_EQ(steps.anyContinuous(), !steps.constantInIntervals(0));
    return steps.anyContinuous();
  };
  EXPECT_FALSE(continuous(limit(stepped)));
  EXPECT_TRUE(continuous(limit<Custom>(stepped)));  // it could override its limits
  EXPECT_TRUE(continuous(limit(Limits(kVelocity).scaled(vec({0.4, 0.5}), vec({1, 0.5})))));
  EXPECT_TRUE(continuous(limit(Limits(kVelocity).scaled(vec({0.4, 0.4, 0.9}), vec({1, 0.5, 1})))));
  EXPECT_TRUE(continuous(limit(Limits(kVelocity).scaled([](double s) { return 1 - 0.5 * s; }))));
  // Another value between two samples.
  EXPECT_TRUE(continuous(limit(Limits(kVelocity).scaled([](double s) {
    return s < 0.5012 ? 1.0 : s < 0.5018 ? 0.5 : 0.7;
  }))));
  EXPECT_TRUE(continuous(limit(Limits(kVelocity).scaled([](double s) {
    if (s > 0.5) throw std::runtime_error("no limit here");
    return 1.0;
  }))));
  // Changes outside the path do not matter.
  EXPECT_FALSE(continuous(
      limit(Limits(kVelocity).scaled(vec({-1, 0, 0, 1, 1, 2}), vec({0.1, 0.2, 1, 1, 0.5, 0.1})))));
}

TEST(LimitSteps, PutsStepsOnTheGrid) {
  const auto path = spline(1);  // waypoints at multiples of 0.2
  auto stepsAt = [&](const Vector& at) {
    Vector positions(2 * at.size()), factors(2 * at.size());
    for (Eigen::Index i = 0; i < at.size(); ++i) {
      positions[2 * i] = positions[2 * i + 1] = at[i];
      factors[2 * i] = i % 2 ? 0.5 : 1;
      factors[2 * i + 1] = i % 2 ? 1 : 0.5;
    }
    return LimitSteps({limit(Limits(kVelocity).scaled(positions, factors))}, *path);
  };
  const Vector grid = Vector::LinSpaced(11, 0, 1);
  EXPECT_EQ(stepsAt(vec({0.4})).addTo(grid), grid);
  // Adds a gridpoint, or moves one that is close, but not a waypoint.
  EXPECT_EQ(stepsAt(vec({0.35})).addTo(grid).size(), 12);
  const Vector moved = stepsAt(vec({0.31})).addTo(grid);
  EXPECT_EQ(moved.size(), 11);
  EXPECT_EQ(moved[3], 0.31);
  const Vector kept = stepsAt(vec({0.41})).addTo(grid);
  EXPECT_EQ(kept.size(), 12);
  EXPECT_TRUE(contains(kept, 0.4) && contains(kept, 0.41));

  // Without a gridpoint of their own, steps are treated like continuous limits.
  for (const Vector& at : {vec({0.4001}), vec({0.5, 0.5001}), vec({1e-4})}) {
    LimitSteps steps = stepsAt(at);
    steps.setGrid(steps.addTo(grid));
    EXPECT_FALSE(steps.constantInIntervals());
    EXPECT_LT(static_cast<Eigen::Index>(steps.gridSteps(0).size()), at.size());
  }
  // The other ones still are, with the tighter side.
  LimitSteps some = stepsAt(vec({0.35, 0.6001}));
  some.setGrid(some.addTo(grid));
  EXPECT_FALSE(some.constantInIntervals());
  ASSERT_EQ(some.gridSteps(0).size(), 1u);
  EXPECT_EQ(some.gridSteps(0)[0].gridpoint, 4);
  EXPECT_FALSE(some.gridSteps(0)[0].tighterBefore);
  EXPECT_GT(some.tighterSides(0)[4], 0.35);

  LimitSteps steps = stepsAt(vec({0.35}));
  steps.setGrid(grid);
  EXPECT_FALSE(steps.constantInIntervals());
  EXPECT_EQ(steps.tighterSides(0), grid);
}

// The point of all this: no repeated solves, no finer grid and no extra model calls.
TEST(LimitSteps, PlansWithTheEffortOfConstantLimits) {
  for (unsigned seed = 1; seed <= 6; ++seed) {
    SCOPED_TRACE(seed);
    const auto path = spline(seed);
    auto solve = [&](const LinearConstraintPtrs& limits, int& solves) {
      algorithm::Toppra3Core core(path, limits);
      core.configure(fastPlanOptions());
      EXPECT_EQ(core.computePathParameterization(), ReturnCode::OK);
      EXPECT_EQ(core.parameterizationData().time_scaling, 1);
      solves = core.enforcementSolves();
      return core.gridpoints();
    };
    const auto calls = std::make_shared<int>(0), constantCalls = std::make_shared<int>(0);
    int solves = 0, constantSolves = 0;
    const Zones z;
    const Vector grid = solve(steppedLimits(z, calls), solves);
    const Vector constantGrid = solve(allLimits([](const Vector& v) { return Limits(v); },
                                                [](double) { return 1.5; }, constantCalls),
                                      constantSolves);
    EXPECT_TRUE(contains(grid, z.from) && contains(grid, z.to));
    EXPECT_LE(grid.size(), constantGrid.size() + 6);
    EXPECT_LE(solves, constantSolves + 2);
    EXPECT_LE(*calls, 1.5 * *constantCalls);
  }
}

// One test per path, so that they run in parallel.
class LimitStepsPath : public testing::TestWithParam<unsigned> {};
INSTANTIATE_TEST_SUITE_P(Seeds, LimitStepsPath, testing::Range(1u, 6u));

TEST_P(LimitStepsPath, PlansStayWithinTheLimitsUpToEachStep) {
  const auto path = spline(GetParam());
  // Steps anywhere, at waypoints, close to one, and close to each other or to the ends.
  for (const Zones& z : {Zones{}, Zones{0.2, 0.8}, Zones{0.404, 0.61}, Zones{0.5, 0.52},
                         Zones{0.013, 0.98}, Zones{0.45, 0.55, 1.0}}) {
    SCOPED_TRACE(testing::Message() << "zone " << z.from << " " << z.to);
    const LinearConstraintPtrs limits = steppedLimits(z);
    const LinearConstraintPtrs secondOrder{limits[0], limits[1], limits[3], limits[4]};
    for (const auto& options : {fastPlanOptions(), strictPlanOptions()}) {
      for (const auto& constraints : {limits, secondOrder}) {
        const PlanResult result = plan(path, constraints, options);
        ASSERT_TRUE(result.ok()) << result.data.message;
        EXPECT_TRUE(result.data.limits_satisfied);
        EXPECT_LE(worstRatio(result, constraints), 1 + 1.5e-3);
      }
    }
  }
}

// Such steps are not gridpoints. The motion can use the looser limit up to 0.25% of the path away.
TEST(LimitSteps, PlansWithStepsNextToWaypoints) {
  const Zones z{0.4002, 0.7};
  auto nextToStep = [&](double s) { return std::abs(s - z.from) < 0.0025; };
  for (unsigned seed = 1; seed <= 5; ++seed) {
    SCOPED_TRACE(seed);
    const LinearConstraintPtrs limits = steppedLimits(z);
    const PlanResult result = plan(spline(seed), limits);
    ASSERT_TRUE(result.ok()) << result.data.message;
    EXPECT_TRUE(result.data.limits_satisfied);
    EXPECT_LE(worstRatio(result, limits, nextToStep), 1 + 1.5e-3);
  }
}

TEST(LimitSteps, FunctionsPlanLikeScalePoints) {
  const Zones z;
  for (unsigned seed = 1; seed <= 4; ++seed) {
    SCOPED_TRACE(seed);
    const auto path = spline(seed);
    const PlanResult points = plan(path, steppedLimits(z));
    const auto scale = z.function();
    const PlanResult scaled =
        plan(path, allLimits([&](const Vector& v) { return Limits(v).scaled(scale); },
                             scaledLimit(1.5, scale)));
    const PlanResult general = plan(
        path, allLimits(
                  [&](const Vector& v) {
                    return Limits(2, constraint::symmetricLimits(
                                         [v, scale](double s) -> Vector { return scale(s) * v; }));
                  },
                  scaledLimit(1.5, scale)));
    ASSERT_TRUE(points.ok() && scaled.ok() && general.ok());
    EXPECT_NEAR(scaled.trajectory->duration(), points.trajectory->duration(), 1e-9);
    EXPECT_NEAR(general.trajectory->duration(), points.trajectory->duration(), 1e-9);
  }
}

// The faster motion of the middle part must not depend on a limit that it never reaches elsewhere,
// and tighter zones only make it slower.
TEST(LimitSteps, DurationGrowsWithTighterZones) {
  for (unsigned seed = 1; seed <= 4; ++seed) {
    SCOPED_TRACE(seed);
    const auto path = spline(seed);
    double previous = 0;
    for (const double low : {1.0, 0.8, 0.6, 0.4, 0.2}) {
      const PlanResult result = plan(path, steppedLimits({0.3, 0.7, low}));
      ASSERT_TRUE(result.ok()) << result.data.message;
      EXPECT_GT(result.trajectory->duration(), previous);
      previous = result.trajectory->duration();
    }
  }
}

TEST(LimitSteps, AppliesToEveryDefaultGrid) {
  const auto path = spline(2);
  const Zones z;
  const LinearConstraintPtrs limits = steppedLimits(z);
  const LinearConstraintPtrs secondOrder{limits[0], limits[1]};
  PlanOptions off = fastPlanOptions();
  off.enforcement.enabled = false;
  for (const PlanOptions& options : {fastPlanOptions(), strictPlanOptions(), off}) {
    for (const auto& constraints : {limits, secondOrder}) {
      const PlanResult result = plan(path, constraints, options);
      ASSERT_TRUE(result.trajectory);
      EXPECT_TRUE(contains(result.data.gridpoints, z.from));
      EXPECT_TRUE(contains(result.data.gridpoints, z.to));
    }
  }
  // Grids from the caller stay as they are.
  PlanOptions own = fastPlanOptions();
  own.enforcement.grid_refinements = 0;
  own.gridpoints = Vector::LinSpaced(101, 0, 1);
  const PlanResult result = plan(path, secondOrder, own);
  ASSERT_TRUE(result.ok());
  EXPECT_EQ(result.data.gridpoints, own.gridpoints);
}

TEST(LimitSteps, TorqueCurveHasTheLimitsOfEachInterval) {
  const auto path = spline(3);
  const Zones z;
  auto create = [&](const LinearConstraintPtrs& limits, const LimitSteps& steps) {
    return detail::TorqueCurve::create(limits, *path, &steps);
  };
  const LinearConstraintPtrs limits = steppedLimits(z);
  LimitSteps steps(limits, *path);
  EXPECT_FALSE(detail::TorqueCurve::create(limits, *path));
  const auto curve = create(limits, steps);
  ASSERT_TRUE(curve && curve->hasTorque() && curve->hasRate());
  const Vector coarse = Vector::LinSpaced(41, 0, 1);
  steps.setGrid(coarse);
  curve->setGrid(coarse);
  EXPECT_FALSE(curve->ready());  // the steps are inside intervals
  const Vector grid = steps.addTo(coarse);
  steps.setGrid(grid);
  curve->setGrid(grid);
  ASSERT_TRUE(curve->ready());
  for (Eigen::Index k = 0; k + 1 < grid.size(); ++k) {
    const double factor = z.function()(0.5 * (grid[k] + grid[k + 1]));
    EXPECT_TRUE(curve->limits(k).upper.head(2).matrix().isApprox(factor * kTorque));
    EXPECT_TRUE(curve->limits(k).lower.head(2).matrix().isApprox(-factor * kTorque));
    EXPECT_TRUE(curve->rateLimits(k).upper.head(2).matrix().isApprox(factor * kTorqueRate));
    double ratios[2];
    const double u = 0.3 * (grid[k + 1] - grid[k]), s = grid[k] + u;
    curve->evalRatios(k, u, 0.8, 1.5, 0, ratios, nullptr);
    const Vector dq = path->evalSingle(s, 1), ddq = path->evalSingle(s, 2);
    const Vector tau = torque(path->evalSingle(s, 0), 0.8 * dq, 1.5 * dq + 0.64 * ddq);
    for (int j = 0; j < 2; ++j)
      EXPECT_NEAR(ratios[j], std::abs(tau[j]) / (factor * kTorque[j]), 1e-3);
  }
  // A zone without any torque needs the function itself.
  const LinearConstraintPtrs none{std::make_shared<constraint::JointTorque>(
      torque, Limits(kTorque).scaled(Zones{0.3, 0.6, 0}.function()))};
  EXPECT_FALSE(create(none, LimitSteps(none, *path)));
}

TEST(LimitSteps, HandlesMixedAndSignedSteps) {
  const auto path = spline(1);
  auto inspect = [&](const LinearConstraintPtr& c) {
    LimitSteps steps({c}, *path);
    const Vector grid = steps.addTo(Vector::LinSpaced(21, 0, 1));
    steps.setGrid(grid);
    return std::make_pair(steps.gridSteps(0), steps.mixedGridSteps(0));
  };
  // Opposite per-joint steps: joint 0 loosens while joint 1 tightens.
  const auto oppJoints = limit(Limits(2, constraint::symmetricLimits([](double s) {
                                        return s < 0.5 ? vec({1, 4}) : vec({4, 0.4});
                                      })));
  {
    const auto [gs, mixed] = inspect(oppJoints);
    ASSERT_EQ(gs.size(), 1u);
    EXPECT_TRUE(gs[0].bothSides);
    ASSERT_EQ(mixed.size(), 1u);
    EXPECT_EQ(mixed[0], gs[0].gridpoint);
  }
  // Asymmetric opposite step: lower bound loosens while upper bound tightens.
  const auto oppAsym = limit(Limits(2, [](double s) -> std::pair<Vector, Vector> {
    if (s < 0.5) return {vec({-10, -10}), vec({5, 10})};
    return {vec({-20, -10}), vec({0.4, 10})};
  }));
  {
    const auto [gs, mixed] = inspect(oppAsym);
    ASSERT_EQ(gs.size(), 1u);
    EXPECT_TRUE(gs[0].bothSides);
    EXPECT_EQ(mixed.size(), 1u);
  }
  // Shifted positive bounds [1, 5] -> [2, 5]: side after the step is strictly tighter.
  const auto shiftedPos = limit(Limits(2, [](double s) -> std::pair<Vector, Vector> {
    return {s < 0.5 ? vec({1, -3}) : vec({2, -3}), vec({5, 3})};
  }));
  {
    const auto [gs, mixed] = inspect(shiftedPos);
    ASSERT_EQ(gs.size(), 1u);
    EXPECT_FALSE(gs[0].bothSides);
    EXPECT_FALSE(gs[0].tighterBefore);
    EXPECT_TRUE(mixed.empty());
  }
  // Shifted negative bounds [-5, -1] -> [-5, -2]: side after the step is strictly tighter.
  const auto shiftedNeg = limit(Limits(2, [](double s) -> std::pair<Vector, Vector> {
    return {vec({-5, -3}), s < 0.5 ? vec({-1, 3}) : vec({-2, 3})};
  }));
  {
    const auto [gs, mixed] = inspect(shiftedNeg);
    ASSERT_EQ(gs.size(), 1u);
    EXPECT_FALSE(gs[0].bothSides);
    EXPECT_FALSE(gs[0].tighterBefore);
    EXPECT_TRUE(mixed.empty());
  }
  // Scaled shifted bounds: lower bound tightens after while upper bound tightens before.
  const auto scaledShifted =
      limit(Limits(vec({1, -3}), vec({5, 3})).scaled(vec({0, 0.5, 0.5, 1}), vec({0.5, 0.5, 1, 1})));
  {
    const auto [gs, mixed] = inspect(scaledShifted);
    ASSERT_EQ(gs.size(), 1u);
    EXPECT_TRUE(gs[0].bothSides);
    EXPECT_EQ(mixed.size(), 1u);
  }
}

TEST(LimitSteps, PlansWithOppositePerJointSteps) {
  const auto path = spline(2);
  PlanOptions off = fastPlanOptions();
  off.enforcement.enabled = false;

  // Joint velocity stepping in opposite directions on joints 0 and 1.
  const auto oppVel = limit(Limits(2, constraint::symmetricLimits([](double s) {
                                     return s < 0.5 ? vec({1, 4}) : vec({4, 0.4});
                                   })));
  const auto oppAcc = limit<constraint::JointAcceleration>(Limits(
      2,
      constraint::symmetricLimits([](double s) { return s < 0.5 ? vec({8, 25}) : vec({25, 4}); })));
  const auto oppTorque = std::make_shared<constraint::JointTorque>(
      torque, Limits(2, [](double s) -> std::pair<Vector, Vector> {
        if (s < 0.5) return {vec({-25, -60}), vec({110, 60})};
        return {vec({-110, -15}), vec({20, 15})};
      }));
  auto toolJerk = [](const Vector& q, const Vector& qd, const Vector& qdd, const Vector& qddd) {
    return vec({0.6 * qddd[0], 0.5 * qddd[1],
                0.2 * (q[0] * qddd[1] + 3 * qd[0] * qdd[1] + 3 * qdd[0] * qd[1] + qddd[0] * q[1])});
  };
  const auto oppToolJerk = std::make_shared<constraint::ToolJerk>(
      toolJerk, Limits(3, constraint::symmetricLimits([](double s) {
                         return s < 0.5 ? vec({40, 200, 200}) : vec({200, 30, 200});
                       })));
  const LinearConstraintPtrs secondOrder{oppVel, oppAcc, oppTorque};
  const LinearConstraintPtrs thirdOrder{
      oppVel, oppAcc, oppTorque, std::make_shared<constraint::JointJerk>(kJerk), oppToolJerk};

  for (const auto& constraints : {secondOrder, thirdOrder}) {
    const PlanResult resOff = plan(path, constraints, off);
    ASSERT_TRUE(resOff.ok()) << resOff.data.message;
    // Near the step, both sides must already be respected before enforcement runs.
    EXPECT_LE(worstRatio(resOff, constraints, [](double s) { return std::abs(s - 0.5) > 0.05; }),
              1.02);

    const PlanResult resOn = plan(path, constraints, fastPlanOptions());
    ASSERT_TRUE(resOn.ok()) << resOn.data.message;
    EXPECT_TRUE(resOn.data.limits_satisfied);
    EXPECT_LE(worstRatio(resOn, constraints), 1 + 1.5e-3);
  }

  // Velocity-only comparison against two separate single-joint constraints: durations should match.
  const auto acc = limit<constraint::JointAcceleration>(kAcceleration);
  const LinearConstraintPtrs combined{oppVel, acc};
  const LinearConstraintPtrs split{
      limit(Limits(2, constraint::symmetricLimits(
                          [](double s) { return s < 0.5 ? vec({1, infty}) : vec({4, infty}); }))),
      limit(Limits(2, constraint::symmetricLimits(
                          [](double s) { return s < 0.5 ? vec({infty, 4}) : vec({infty, 0.4}); }))),
      acc,
  };
  const PlanResult rCombined = plan(path, combined, fastPlanOptions());
  const PlanResult rSplit = plan(path, split, fastPlanOptions());
  ASSERT_TRUE(rCombined.ok() && rSplit.ok());
  EXPECT_LE(worstRatio(rCombined, combined), 1 + 1.5e-3);
  EXPECT_NEAR(rCombined.trajectory->duration(), rSplit.trajectory->duration(),
              0.02 * rSplit.trajectory->duration());
}

TEST(LimitSteps, PreservesStepsNearFilteredSmoothKnots) {
  const Vector knots = Vector::LinSpaced(60, 0.0, 1.0);
  Vectors wps;
  wps.reserve(static_cast<size_t>(knots.size()));
  for (Eigen::Index i = 0; i < knots.size(); ++i) {
    const double s = knots[i];
    wps.push_back(vec({s * s, 0.5 * s}));
  }
  const auto path = PiecewisePolyPath::cubicSpline(wps, knots);
  // Test both the 0.2*h merge window and the 1e-6*h snap window around a filtered smooth knot.
  for (const double offset : {5e-9, 5e-4}) {
    const double step = knots[30] + offset;
    const Vector pos = vec({0.0, step, step, 1.0}), fac = vec({0.05, 0.05, 1.0, 1.0});
    int tauCalls = 0;
    auto tauFn = [&](const Vector& q, const Vector&, const Vector& qdd) {
      ++tauCalls;
      return vec({qdd[0] + 0.1 * q[0], qdd[1]});
    };
    const LinearConstraintPtrs cs{
        limit(Limits(vec({2.0, 2.0})).scaled(pos, fac)),
        limit<constraint::JointAcceleration>(vec({10.0, 10.0})),
        std::make_shared<constraint::JointJerk>(vec({50.0, 50.0})),
        std::make_shared<constraint::JointTorque>(tauFn,
                                                  Limits(vec({20.0, 20.0})).scaled(pos, fac)),
    };
    const PlanResult res = plan(path, cs, fastPlanOptions());
    ASSERT_TRUE(res.ok()) << res.data.message;
    EXPECT_TRUE(res.data.limits_satisfied);
    EXPECT_TRUE(contains(res.data.gridpoints, step, 1e-13)) << offset;
    EXPECT_LT(tauCalls, 1500) << offset;  // TorqueCurve remains active because step stays on-grid
    EXPECT_LE(worstRatio(res, cs), 1 + 1.5e-3) << offset;
  }
}
