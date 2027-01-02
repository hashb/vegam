// Reachable states of a section with a given duration (reach.hpp), and the optimizer that uses them.
#include <gtest/gtest.h>

#include <vegam/all.hpp>

#include "algorithm/zuegig/block.hpp"
#include "algorithm/zuegig/calculator_waypoints.hpp"
#include "algorithm/zuegig/plateau.hpp"
#include "algorithm/zuegig/position.hpp"
#include "algorithm/zuegig/reach.hpp"
#include "algorithm/zuegig/roots.hpp"
#include "algorithm/zuegig/utils.hpp"
#include "algorithm/zuegig/waypoints_exact.hpp"
#include "limit_ratio_helpers.hpp"
#include "test_random.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <tuple>
#include <vector>

using namespace vegam;
namespace zuegig = vegam::detail::zuegig;

namespace {

double uniform(std::mt19937& rng, double lo, double hi) {
  return std::uniform_real_distribution<double>(lo, hi)(rng);
}

zuegig::ReachLimits randomLimits(std::mt19937& rng) {
  return {uniform(rng, 0.5, 2), uniform(rng, 0.5, 2), -uniform(rng, 0.5, 2), uniform(rng, 0.5, 4)};
}

struct Motion {
  double t, v0, a0, v1, a1, dp;
};

// Motion with a random jerk, which keeps the limits -v_max..v_max and a_min..a_max.
Motion randomMotion(std::mt19937& rng, const zuegig::ReachLimits& l) {
  constexpr double kStep = 1e-3;
  double p = 0, v = uniform(rng, -0.7, 0.7) * l.v_max, a = uniform(rng, -0.3, 0.3);
  Motion m{uniform(rng, 0.05, 4), v, a, 0, 0, 0};
  double jerk = 0;
  const int steps = static_cast<int>(m.t / kStep);
  m.t = steps * kStep;
  for (int i = 0; i < steps; ++i) {
    if (rng() % 150 == 0) jerk = uniform(rng, -1, 1) * l.j_max;
    double j = jerk;
    // Full jerk back if the acceleration or the velocity at zero acceleration gets too large
    const double peak = v + 0.5 * a * std::abs(a) / l.j_max;
    if (a > 0.97 * l.a_max || peak > 0.95 * l.v_max) j = -l.j_max;
    if (a < 0.97 * l.a_min || peak < -0.95 * l.v_max) j = l.j_max;
    std::tie(p, v, a) = zuegig::integrate(kStep, p, v, a, j);
  }
  m.v1 = v;
  m.a1 = a;
  m.dp = p;
  return m;
}

// Compares gradients with central differences. Next to a corner, both sides differ, which is allowed
// for a few cases.
template <size_t N, class F>
bool gradientMatches(const F& f, std::array<double, N> x, const double* grad) {
  constexpr double kStep = 1e-6;
  for (size_t i = 0; i < N; ++i) {
    const double at = x[i];
    x[i] = at + kStep;
    const double up = f(x);
    x[i] = at - kStep;
    const double down = f(x);
    x[i] = at;
    if (!(std::abs((up - down) / (2 * kStep) - grad[i]) < 1e-4 * (1 + std::abs(grad[i])))) {
      return false;
    }
  }
  return true;
}

TEST(ZuegigReach, ContainsAllMotions) {
  std::mt19937 rng(1);
  for (int i = 0; i < 2000; ++i) {
    const auto l = randomLimits(rng);
    const zuegig::ReachLimits mirrored{l.v_max, -l.a_min, -l.a_max, l.j_max};
    const Motion m = randomMotion(rng, l);
    EXPECT_LE(m.v1 - m.v0, zuegig::max_velocity_change(m.t, m.a0, m.a1, l).value + 1e-9);
    EXPECT_GE(m.v1 - m.v0, -zuegig::max_velocity_change(m.t, -m.a0, -m.a1, mirrored).value - 1e-9);
    EXPECT_LE(m.dp, zuegig::max_displacement(m.t, m.v0, m.a0, m.v1, m.a1, l).value + 1e-9);
    EXPECT_GE(m.dp,
              -zuegig::max_displacement(m.t, -m.v0, -m.a0, -m.v1, -m.a1, mirrored).value - 1e-9);
  }
}

TEST(ZuegigReach, FastestMotionsAreAtTheLimits) {
  // The shortest duration for a displacement is the one at which it is the largest or smallest one.
  std::mt19937 rng(2);
  for (int i = 0; i < 2000; ++i) {
    const auto l = randomLimits(rng);
    const Motion m = randomMotion(rng, l);
    zuegig::Profile input;
    input.set_boundary(0, m.v0, m.a0, m.dp, m.v1, m.a1);
    zuegig::PositionThirdOrderStep1 step1{0,       m.v0,     m.a0,    m.dp,    m.v1,   m.a1,
                                          l.v_max, -l.v_max, l.a_max, l.a_min, l.j_max};
    zuegig::Block block;
    ASSERT_TRUE(step1.get_profile(input, block)) << i;
    const zuegig::ReachLimits mirrored{l.v_max, -l.a_min, -l.a_max, l.j_max};
    const double up = zuegig::max_displacement(block.t_min, m.v0, m.a0, m.v1, m.a1, l).value;
    const double down =
        -zuegig::max_displacement(block.t_min, -m.v0, -m.a0, -m.v1, -m.a1, mirrored).value;
    EXPECT_LT(std::min(std::abs(up - m.dp), std::abs(down - m.dp)), 1e-7) << i;
  }
}

TEST(ZuegigReach, Gradients) {
  constexpr int kCases = 5000;
  std::mt19937 rng(3);
  int corners = 0;
  for (int i = 0; i < kCases; ++i) {
    const auto l = randomLimits(rng);
    const Motion m = randomMotion(rng, l);
    const std::array<double, 5> x{m.t, m.v0, m.a0, m.v1, m.a1};
    const auto position = [&](const std::array<double, 5>& y) {
      return zuegig::max_displacement(y[0], y[1], y[2], y[3], y[4], l).value;
    };
    const auto velocity = [&](const std::array<double, 5>& y) {
      return zuegig::max_velocity_change(y[0], y[2], y[4], l).value;
    };
    corners += !gradientMatches(position, x,
                                zuegig::max_displacement(m.t, m.v0, m.a0, m.v1, m.a1, l).grad);
    corners += !gradientMatches(velocity, x, zuegig::max_velocity_change(m.t, m.a0, m.a1, l).grad);
    for (const auto distance : {zuegig::stopping_distance, zuegig::resting_distance}) {
      const auto [value, by_v, by_a] = distance(m.v0, m.a0, l.a_min, l.j_max);
      if (!std::isfinite(value)) continue;
      const double grad[2]{by_v, by_a};
      corners += !gradientMatches<2>(
          [&](const std::array<double, 2>& y) { return distance(y[0], y[1], l.a_min, l.j_max)[0]; },
          {m.v0, m.a0}, grad);
    }
  }
  EXPECT_LT(corners, kCases / 100);
}

TEST(ZuegigReach, StoppingDistances) {
  // Full jerk down to the lowest acceleration, until the velocity is zero
  std::mt19937 rng(4);
  for (int i = 0; i < 300; ++i) {
    const auto l = randomLimits(rng);
    const double v0 = uniform(rng, 0, 2), a0 = uniform(rng, l.a_min, l.a_max);
    constexpr double kStep = 1e-5;
    double p = 0, v = v0, a = a0;
    while (v > 0 || a > 0)
      std::tie(p, v, a) = zuegig::integrate(kStep, p, v, a, a > l.a_min ? -l.j_max : 0.0);
    const double turn = zuegig::stopping_distance(v0, a0, l.a_min, l.j_max)[0];
    const double rest = zuegig::resting_distance(v0, a0, l.a_min, l.j_max)[0];
    EXPECT_NEAR(turn, p, 3e-4);
    EXPECT_GE(rest, turn - 1e-9);
  }
  // From a constant velocity to rest: twice the same ramp, v / 2 on average
  EXPECT_NEAR(zuegig::resting_distance(1, 0, -10, 4)[0], 0.5, 1e-12);
  // Away from the limit
  EXPECT_LT(zuegig::stopping_distance(-1, 0.1, -1, 1)[0], -1e300);
  EXPECT_LT(zuegig::resting_distance(-1, 0.1, -1, 1)[0], -1e300);
}

struct Limits3 {
  Vector v, a, j;
  LinearConstraintPtrs constraints(double room = 1) const {
    return {std::make_shared<constraint::JointVelocity>(Vector(v * room)),
            std::make_shared<constraint::JointAcceleration>(Vector(a * room)),
            std::make_shared<constraint::JointJerk>(Vector(j * room))};
  }
};

Limits3 randomJointLimits(int dof, std::mt19937& rng) {
  Limits3 l{Vector(dof), Vector(dof), Vector(dof)};
  for (int d = 0; d < dof; ++d) {
    l.v[d] = uniform(rng, 1, 4);
    l.a[d] = uniform(rng, 5, 20);
    l.j[d] = uniform(rng, 50, 500);
  }
  return l;
}

void expectValid(const Parameterizer& trajectory, const Vectors& waypoints, const Limits3& l,
                 const ZuegigOptions& options = {}) {
  const Vector times = trajectory.waypointTimes();
  ASSERT_EQ(times.size(), static_cast<Eigen::Index>(waypoints.size()));
  for (size_t k = 0; k < waypoints.size(); ++k)
    EXPECT_LT((trajectory.evalSingle(times[static_cast<Eigen::Index>(k)]) - waypoints[k]).norm(),
              1e-7);
  for (int i = 0; i <= 1000; ++i) {
    const double t = trajectory.duration() * i / 1000;
    EXPECT_LT((trajectory.evalSingle(t, 1).cwiseAbs().array() / l.v.array()).maxCoeff(), 1 + 1e-5);
    EXPECT_LT((trajectory.evalSingle(t, 2).cwiseAbs().array() / l.a.array()).maxCoeff(), 1 + 1e-5);
    EXPECT_LT((trajectory.evalSingle(t, 3).cwiseAbs().array() / l.j.array()).maxCoeff(), 1 + 1e-5);
    if (options.upper_bound.size() > 0) {
      const Vector q = trajectory.evalSingle(t);
      EXPECT_LT((q - options.upper_bound).maxCoeff(), 1e-6);
      EXPECT_GT((q - options.lower_bound).minCoeff(), -1e-6);
    }
  }
}

// Random problem with the same values for all standard libraries
struct Problem {
  Vectors waypoints;
  Limits3 limits;
};
Problem referenceProblem(unsigned seed) {
  std::mt19937 rng(seed);
  const auto number = [&](double lo, double hi) {
    return lo + (hi - lo) * static_cast<double>(rng() % 1001) / 1000;
  };
  const int dof = 1 + static_cast<int>(seed % 9);  // the matrices are larger with 9 joints
  const int count = seed % 5 == 0 ? 25 : 3 + static_cast<int>(seed % 7);
  Problem p{{}, {Vector(dof), Vector(dof), Vector(dof)}};
  for (int d = 0; d < dof; ++d) {
    p.limits.v[d] = number(1, 4);
    p.limits.a[d] = number(5, 20);
    p.limits.j[d] = number(50, 500);
  }
  for (int k = 0; k < count; ++k) {
    Vector q(dof);
    for (int d = 0; d < dof; ++d) q[d] = number(-1, 1);
    p.waypoints.push_back(q);
  }
  return p;
}

//! Largest distance from the straight lines between the waypoints
double pathDeviation(const Parameterizer& trajectory, const Vectors& waypoints) {
  const Vector times = trajectory.waypointTimes();
  double worst = 0;
  for (size_t k = 0; k + 1 < waypoints.size(); ++k) {
    const double t0 = times[static_cast<Eigen::Index>(k)],
                 t1 = times[static_cast<Eigen::Index>(k) + 1];
    const Vector line = waypoints[k + 1] - waypoints[k];
    for (int i = 0; i <= 100; ++i) {
      const Vector q = trajectory.evalSingle(t0 + (t1 - t0) * i / 100) - waypoints[k];
      const double part = std::clamp(q.dot(line) / line.squaredNorm(), 0.0, 1.0);
      worst = std::max(worst, (q - part * line).norm());
    }
  }
  return worst;
}

TEST(ZuegigExact, RestToRestIsNotSlower) {
  // Shortest durations of an earlier version, which combined an interior-point method, a Bellman
  // search, and a sequence of linear programs
  constexpr std::array<double, 20> kReference{
      12.6801, 1.3718, 3.0389, 3.3060, 3.9761, 21.2858, 6.6071, 1.7985, 3.1576, 1.9942,
      11.1130, 4.8538, 4.4240, 5.7877, 2.1392, 22.2230, 3.0805, 4.2718, 2.0484, 4.1707};
  constexpr std::array<double, 20> kWithDeviation{
      12.6801, 1.4238, 3.2815, 3.4299, 4.8046, 23.6076, 7.5426, 2.1098, 3.7316, 1.9942,
      11.3972, 5.2435, 5.1271, 6.7376, 2.1765, 24.3037, 3.4706, 4.6399, 2.0484, 4.4999};
  double total = 0, total_deviation = 0;
  for (unsigned seed = 0; seed < kReference.size(); ++seed) {
    SCOPED_TRACE(seed);
    const auto [waypoints, l] = referenceProblem(seed);
    const PlanResult result = planWaypoints(waypoints, l.constraints());
    ASSERT_TRUE(result.ok()) << result.data.message;
    expectValid(*result.trajectory, waypoints, l);
    const double ratio = result.trajectory->duration() / kReference[seed];
    EXPECT_LT(ratio, 1.02);
    total += ratio;

    const auto options = ZuegigOptions().withMaxPathDeviation(0.1);
    const PlanResult near = planWaypoints(waypoints, l.constraints(), options);
    ASSERT_TRUE(near.ok()) << near.data.message;
    expectValid(*near.trajectory, waypoints, l);
    EXPECT_LT(pathDeviation(*near.trajectory, waypoints), 0.1 + 1e-5);
    const double near_ratio = near.trajectory->duration() / kWithDeviation[seed];
    EXPECT_LT(near_ratio, 1.05);
    total_deviation += near_ratio;
  }
  EXPECT_LT(total / kReference.size(), 1.002);
  EXPECT_LT(total_deviation / kReference.size(), 1);
}

TEST(ZuegigExact, StraightLineIsASingleJoint) {
  // The slowest joint moves as if it was alone, and the others stay on the line
  std::mt19937 rng(11);
  for (unsigned seed = 0; seed < 20; ++seed) {
    SCOPED_TRACE(seed);
    const Limits3 alone = randomJointLimits(1, rng);
    const Vector direction = (Vector(3) << 1, 0.5, -0.8).finished();
    const Limits3 l{Vector::Constant(3, alone.v[0]), Vector::Constant(3, alone.a[0]),
                    Vector::Constant(3, alone.j[0])};
    Vectors scalar, waypoints;
    for (int k = 0; k < 6; ++k) {
      scalar.push_back(Vector::Constant(1, uniform(rng, -1, 1)));
      waypoints.push_back(scalar.back()[0] * direction);
    }
    const PlanResult one = planWaypoints(scalar, alone.constraints());
    const PlanResult three = planWaypoints(waypoints, l.constraints());
    ASSERT_TRUE(one.ok() && three.ok());
    expectValid(*three.trajectory, waypoints, l);
    // Rounding can change which of several nearly equal motions is found, hence the tolerance
    EXPECT_NEAR(one.trajectory->duration(), three.trajectory->duration(),
                1e-3 * one.trajectory->duration());
    for (int i = 0; i <= 200; ++i) {
      const Vector q = three.trajectory->evalSingle(three.trajectory->duration() * i / 200);
      EXPECT_LT((q - q[0] * direction).norm(), 1e-8);
    }

    // From the middle of that motion
    const double t = 0.3 * three.trajectory->duration();
    const JointState start = three.trajectory->jointState(t);
    const Vector times = three.trajectory->waypointTimes();
    Vectors rest{start.position};
    for (size_t k = 0; k < waypoints.size(); ++k)
      if (times[static_cast<Eigen::Index>(k)] > t + 1e-3) rest.push_back(waypoints[k]);
    const PlanResult moving = planWaypoints(rest, l.constraints(1 + 2e-6), start, {});
    ASSERT_TRUE(moving.ok()) << moving.data.message;
    expectValid(*moving.trajectory, rest, l);
    // Each optimization stops when the next step improves it by less than 1e-3
    EXPECT_LT(moving.trajectory->duration(), (three.trajectory->duration() - t) * 1.002);
  }
}

// Plan through many points of a known motion, from its start and from its middle. The known motion is a valid solution.
TEST(ZuegigExact, DensePathIsAsFastAsAKnownMotion) {
  std::mt19937 rng(13);
  for (unsigned seed = 0; seed < 12; ++seed) {
    SCOPED_TRACE(seed);
    const Eigen::Index n = 1 + seed % 6;
    const Limits3 l = randomJointLimits(n, rng);
    Vectors corners;
    for (int k = 0; k < 5; ++k) {
      Vector q(n);
      for (Eigen::Index i = 0; i < n; ++i) q[i] = uniform(rng, -1, 1);
      corners.push_back(q);
    }
    const PlanResult known = planWaypoints(corners, l.constraints());
    ASSERT_TRUE(known.ok());
    const double duration = known.trajectory->duration();
    for (const double from : {0.0, 0.37}) {
      SCOPED_TRACE(from);
      const int points = seed % 2 ? 80 : 40;
      Vectors dense;
      for (int k = 0; k <= points; ++k) {
        dense.push_back(known.trajectory->evalSingle(duration * (from + (1 - from) * k / points)));
      }
      const JointState start = known.trajectory->jointState(duration * from);
      const PlanResult result = planWaypoints(dense, l.constraints(1 + 2e-6), start, {});
      ASSERT_TRUE(result.ok()) << result.data.message;
      expectValid(*result.trajectory, dense, l);
      EXPECT_LT(result.trajectory->duration(), duration * (1 - from) * 1.01);
    }
  }
}

// Plan again from a state shortly before a waypoint. In such a short section, all joints can need nearly the same
// duration, and rounding errors matter.
TEST(ZuegigExact, ReplansShortlyBeforeAWaypoint) {
  std::mt19937 rng(17);
  int slower = 0, problems = 0;
  for (unsigned seed = 0; seed < 100; ++seed) {
    SCOPED_TRACE(seed);
    const Eigen::Index n = 3 + seed % 5;
    const Limits3 l = randomJointLimits(n, rng);
    Vectors waypoints;
    Vector phase(n), frequency(n);
    for (Eigen::Index i = 0; i < n; ++i) {
      phase[i] = uniform(rng, 0, 6);
      frequency[i] = uniform(rng, 0.2, 0.6);
    }
    for (int k = 0; k < 12; ++k) {
      waypoints.push_back((phase + k * frequency).array().sin().matrix());
    }
    const PlanResult known = planWaypoints(waypoints, l.constraints());
    ASSERT_TRUE(known.ok());
    const double duration = known.trajectory->duration();
    const Vector times = known.trajectory->waypointTimes();
    for (const int k : {3, 5, 7}) {
      SCOPED_TRACE(k);
      const double t = times[k] - 0.0005 * duration;
      const JointState start = known.trajectory->jointState(t);
      Vectors rest{start.position};
      rest.insert(rest.end(), waypoints.begin() + k, waypoints.end());
      const PlanResult result = planWaypoints(rest, l.constraints(1 + 2e-6), start, {});
      ASSERT_TRUE(result.ok()) << result.data.message;
      expectValid(*result.trajectory, rest, l);
      slower += result.trajectory->duration() > (duration - t) * 1.01;
      ++problems;
    }
  }
  // The positions of the known motion have rounding errors, too, so that a few of these starts are not quite possible
  EXPECT_LE(slower, 10) << "of " << problems;
}

// The section between two waypoints that nearly coincide is very short, if the motion does not turn there
TEST(ZuegigExact, NearlyEqualWaypointsAreNotSlowerThanStopping) {
  std::mt19937 rng(23);
  for (unsigned seed = 0; seed < 120; ++seed) {
    SCOPED_TRACE(seed);
    const bool onLine = seed >= 60;  // the line must not be preferred to a faster stop
    const Eigen::Index n = 1 + seed % 4;
    const Limits3 l = randomJointLimits(n, rng);
    const double distance = std::pow(10.0, -4.0 - seed % 6);
    Vectors waypoints;
    for (int k = 0; k < 6; ++k) {
      Vector q(n);
      for (Eigen::Index i = 0; i < n; ++i) q[i] = uniform(rng, -1, 1);
      if (onLine) q.setConstant(q[0]);
      waypoints.push_back(q);
      if (k % 2) waypoints.push_back(q + Vector::Constant(n, distance));
    }
    double stopping = 0.0;
    for (size_t k = 1; k < waypoints.size(); ++k) {
      const PlanResult one = planWaypoints({waypoints[k - 1], waypoints[k]}, l.constraints());
      ASSERT_TRUE(one.ok());
      stopping += one.trajectory->duration();
    }
    const PlanResult result = planWaypoints(waypoints, l.constraints());
    ASSERT_TRUE(result.ok()) << result.data.message;
    expectValid(*result.trajectory, waypoints, l);
    EXPECT_LT(result.trajectory->duration(), stopping * (1 + 1e-9));
  }
}

// Plan from rest to rest, and again from the states at two times. That part of the first motion is a
// valid solution, which the second one should not exceed.
void replan(bool bounds) {
  std::mt19937 rng(bounds ? 6 : 7);
  constexpr int kProblems = 40;
  int slower = 0;
  for (unsigned seed = 0; seed < kProblems; ++seed) {
    SCOPED_TRACE(seed);
    const int dof = 1 + static_cast<int>(seed % 7);
    const Vectors waypoints =
        vegam_test::randomWaypoints(4 + static_cast<int>(seed % 9), dof, 100 + seed);
    const Limits3 l = randomJointLimits(dof, rng);
    ZuegigOptions options;
    if (bounds) {
      options.lower_bound = options.upper_bound = waypoints.front();
      for (const Vector& q : waypoints) {
        options.lower_bound = options.lower_bound.cwiseMin(q);
        options.upper_bound = options.upper_bound.cwiseMax(q);
      }
      options.lower_bound.array() -= 0.01;
      options.upper_bound.array() += 0.01;
    }
    const PlanResult full = planWaypoints(waypoints, l.constraints(), options);
    ASSERT_TRUE(full.ok()) << full.data.message;
    const double T = full.trajectory->duration();
    const double t0 = uniform(rng, 0.05, 0.5) * T, t1 = uniform(rng, 0.6, 0.95) * T;
    const JointState start = full.trajectory->jointState(t0), end = full.trajectory->jointState(t1);
    const Vector times = full.trajectory->waypointTimes();
    Vectors between{start.position};
    for (size_t k = 0; k < waypoints.size(); ++k) {
      const double t = times[static_cast<Eigen::Index>(k)];
      if (t > t0 + 1e-3 * T && t < t1 - 1e-3 * T) between.push_back(waypoints[k]);
    }
    between.push_back(end.position);
    const PlanResult result = planWaypoints(between, l.constraints(1 + 2e-6), start, end, options);
    ASSERT_TRUE(result.ok()) << result.data.message;
    expectValid(*result.trajectory, between, l, options);
    slower += result.trajectory->duration() > (t1 - t0) * 1.001;
  }
  EXPECT_LE(slower, 1);
}

TEST(ZuegigExact, ReplansAreNotSlower) { replan(false); }

TEST(ZuegigExact, ReplansWithPositionBoundsAreNotSlower) { replan(true); }

TEST(ZuegigExact, LimitsThatDependOnTheSection) {
  // A slow zone in the middle: each section keeps its own limits
  std::mt19937 rng(8);
  const Limits3 l = randomJointLimits(3, rng);
  const Vectors waypoints = vegam_test::randomWaypoints(6, 3, 9);
  const auto limits = [&](const Vector& x) {
    return constraint::Limits(x).scaled((Vector(4) << 0, 0.4, 0.6, 1).finished(),
                                        (Vector(4) << 1, 0.4, 0.4, 1).finished());
  };
  const LinearConstraintPtrs scaled{std::make_shared<constraint::JointVelocity>(limits(l.v)),
                                    std::make_shared<constraint::JointAcceleration>(l.a),
                                    std::make_shared<constraint::JointJerk>(l.j)};
  const PlanResult on = planWaypoints(waypoints, scaled);
  const Limits3 slow{Vector(0.4 * l.v), l.a, l.j};
  const PlanResult fast = planWaypoints(waypoints, l.constraints());
  const PlanResult slowest = planWaypoints(waypoints, slow.constraints());
  ASSERT_TRUE(on.ok() && fast.ok() && slowest.ok()) << on.data.message;
  expectValid(*on.trajectory, waypoints, l);
  EXPECT_GT(on.trajectory->duration(), fast.trajectory->duration());
  EXPECT_LT(on.trajectory->duration(), slowest.trajectory->duration());
  const Vector times = on.trajectory->waypointTimes();
  for (int i = 0; i <= 200; ++i) {
    const double t = times[2] + (times[3] - times[2]) * i / 200;
    EXPECT_LT((on.trajectory->evalSingle(t, 1).cwiseAbs().array() / l.v.array()).maxCoeff(),
              0.4 + 1e-5);
  }
}

TEST(ZuegigReach, FindPlateauHandlesInteriorConcaveGap) {
  const zuegig::WaypointsSectionLimits lim{-10.0, 10.0, -10.0, 10.0, 1.0, -1e9, 1e9};
  zuegig::Plateau out;
  ASSERT_TRUE(zuegig::find_plateau(4.5, 0.0, 0.0, 4.0, 0.0, 8.05, lim, out));
  EXPECT_GE(out.cruise, 0.0);
  EXPECT_NEAR(out.velocity, 0.03811164, 1e-5);
  EXPECT_NEAR(out.displacement(), 8.05, 1e-10);

  // Symmetric right branch
  ASSERT_TRUE(zuegig::find_plateau(4.5, 0.0, 0.0, 4.0, 0.0, 9.95, lim, out));
  EXPECT_GE(out.cruise, 0.0);
  EXPECT_NEAR(out.velocity, 3.96188836, 1e-5);
  EXPECT_NEAR(out.displacement(), 9.95, 1e-10);

  // Unreachable displacement inside the gap
  EXPECT_FALSE(zuegig::find_plateau(4.5, 0.0, 0.0, 4.0, 0.0, 9.0, lim, out));
}

TEST(ZuegigReach, Step2Acc0Acc1AndAcc1BranchesWorkInBothDirections) {
  const auto integrate_profile = [](double v0, double a0, const std::array<double, 7>& t,
                                    const std::array<double, 7>& j) {
    double p = 0.0, v = v0, a = a0;
    for (size_t i = 0; i < 7; ++i) std::tie(p, v, a) = zuegig::integrate(t[i], p, v, a, j[i]);
    return std::tuple{p, v, a};
  };
  const auto check_case = [&](double tf, double v0, double a0, double pf, double vf, double af,
                              double v_max, double v_min, double a_max, double a_min,
                              double j_max) {
    zuegig::Profile p;
    p.set_boundary(0.0, v0, a0, pf, vf, af);
    zuegig::PositionThirdOrderStep2 step2{tf, 0.0,   v0,    a0,    pf,    vf,
                                          af, v_max, v_min, a_max, a_min, j_max};
    ASSERT_TRUE(step2.get_profile(p));
    ASSERT_NEAR(p.t_sum.back(), tf, 1e-9);
    EXPECT_NEAR(p.p.back(), pf, 1e-6);
    EXPECT_NEAR(p.v.back(), vf, 1e-6);
    EXPECT_NEAR(p.a.back(), af, 1e-6);
    for (size_t i = 0; i < 7; ++i) {
      EXPECT_GE(p.t[i], -1e-12);
      EXPECT_LE(std::abs(p.j[i]), j_max * (1.0 + 1e-9));
      EXPECT_GE(p.v[i], v_min - 1e-6);
      EXPECT_LE(p.v[i], v_max + 1e-6);
      EXPECT_GE(p.a[i], a_min - 1e-6);
      EXPECT_LE(p.a[i], a_max + 1e-6);
    }
  };
  // ACC0_ACC1 with a0 = af = 0 (UP)
  {
    const double a_max = 2.0, a_min = -2.0, j_max = 2.0, jf = 1.0;
    const std::array<double, 7> t{a_max / jf, 0.5, a_max / jf, 0.0, -a_min / jf, 0.7, -a_min / jf};
    const std::array<double, 7> j{jf, 0.0, -jf, 0.0, -jf, 0.0, jf};
    const auto [pf, vf, af] = integrate_profile(0.2, 0.0, t, j);
    check_case(std::accumulate(t.begin(), t.end(), 0.0), 0.2, 0.0, pf, vf, af, 20.0, -20.0, a_max,
               a_min, j_max);
  }
  // ACC0_ACC1 general (DOWN)
  {
    const double a_max = 2.0, a_min = -2.0, j_max = 2.0, jf = -1.0, a0 = 0.5, af = -0.3;
    const std::array<double, 7> t{(a_min - a0) / jf, 0.5, a_min / jf,       0.0,
                                  -a_max / jf,       0.7, (af - a_max) / jf};
    const std::array<double, 7> j{jf, 0.0, -jf, 0.0, -jf, 0.0, jf};
    const auto [pf, vf, af_chk] = integrate_profile(0.3, a0, t, j);
    check_case(std::accumulate(t.begin(), t.end(), 0.0), 0.3, a0, pf, vf, af_chk, 20.0, -20.0,
               a_max, a_min, j_max);
  }
  // ACC1 UDDU (UP)
  {
    const double a_max = 3.0, a_min = -3.0, j_max = 2.0, a0 = -0.5, af = 0.4;
    const double t0 = 0.6, t6 = 0.5, t2 = t0 + t6 - (af - a0) / j_max;
    const std::array<double, 7> t{t0, 0.0, t2, 0.0, 0.0, 0.8, t6};
    const std::array<double, 7> j{j_max, 0.0, -j_max, 0.0, -j_max, 0.0, j_max};
    const auto [pf, vf, af_chk] = integrate_profile(0.1, a0, t, j);
    check_case(std::accumulate(t.begin(), t.end(), 0.0), 0.1, a0, pf, vf, af_chk, 20.0, -20.0,
               a_max, a_min, j_max);
  }
  // ACC1 UDUD Solution 1 (UP and DOWN)
  for (double sgn : {1.0, -1.0}) {
    const double a_max = 2.0, a_min = -2.0, j_max = 2.0, j = sgn * j_max;
    const double a_lim = sgn > 0 ? a_max : a_min;
    const double a0 = 0.3 * sgn, af = -0.2 * sgn, t2 = 0.4, t3 = 0.5, t5 = 0.6;
    const std::array<double, 7> t{0.0, 0.0, t2, t3, (a_lim - a0) / j + t2, t5, (a_lim - af) / j};
    const std::array<double, 7> js{j, 0.0, -j, 0.0, j, 0.0, -j};
    const auto [pf, vf, af_chk] = integrate_profile(0.2, a0, t, js);
    check_case(std::accumulate(t.begin(), t.end(), 0.0), 0.2, a0, pf, vf, af_chk, 20.0, -20.0,
               a_max, a_min, j_max);
  }
}

TEST(ZuegigReach, BlockPairsFiveUnsortedProfilesByDuration) {
  std::array<zuegig::Profile, 6> profiles{};
  const std::array<double, 5> times{5.0, 1.0, 4.0, 2.0, 3.0};
  const std::array<zuegig::Profile::Direction, 5> dirs{
      zuegig::Profile::Direction::UP, zuegig::Profile::Direction::DOWN,
      zuegig::Profile::Direction::UP, zuegig::Profile::Direction::DOWN,
      zuegig::Profile::Direction::UP,
  };
  for (size_t i = 0; i < 5; ++i) {
    profiles[i].t_sum.back() = times[i];
    profiles[i].direction = dirs[i];
  }
  zuegig::Block block;
  ASSERT_TRUE(zuegig::Block::calculate_block(block, profiles, 5));
  EXPECT_DOUBLE_EQ(block.t_min, 1.0);
  ASSERT_TRUE(block.a.has_value());
  ASSERT_TRUE(block.b.has_value());
  EXPECT_DOUBLE_EQ(block.a->left, 2.0);
  EXPECT_DOUBLE_EQ(block.a->right, 3.0);
  EXPECT_DOUBLE_EQ(block.b->left, 4.0);
  EXPECT_DOUBLE_EQ(block.b->right, 5.0);
}

TEST(ZuegigReach, SolveCubicKeepsTinyConstantTermRoot) {
  const double tf = 1e9, pd = 1e-7, j_max = 1.0;
  const double a = 1.0, b = 3.0 * tf, c = 3.0 * tf * tf, d = -6.0 * pd / j_max;
  auto roots = zuegig::roots::solve_cubic(a, b, c, d);
  ASSERT_NE(roots.begin(), roots.end());
  const double r = *roots.begin();
  EXPECT_GT(r, 0.0);
  EXPECT_NEAR(r, -d / c, 1e-6 * std::abs(d / c));
}

TEST(ZuegigReach, WaypointsExactStaysValidWithAggressiveDurationShrinkage) {
  const std::vector<double> pos{0.0, 1.0, 1.02, 2.0};
  const zuegig::WaypointsSectionLimits lim{-1.0, 1.0, -2.0, 2.0, 10.0, 0.0, 2.0};
  const std::vector<zuegig::WaypointsSectionLimits> limits{lim, lim, lim};
  const std::vector<zuegig::WaypointsStateBounds> bounds{
      {0.0, 0.0, 0.0, 0.0},
      {-1.0, 1.0, -2.0, 2.0},
      {-1.0, 1.0, -2.0, 2.0},
      {0.0, 0.0, 0.0, 0.0},
  };
  std::vector<double> v{0.0, 0.99, 0.99, 0.0};
  std::vector<double> a{0.0, 0.5, -0.5, 0.0};
  std::vector<double> h{2.0, 0.5, 2.0};
  zuegig::WaypointsExact exact;
  exact.set_problem(3, 1, pos.data(), limits.data(), bounds.data());
  const double dur = exact.solve(40, 0.0, v.data(), a.data(), h.data());
  EXPECT_TRUE(std::isfinite(dur));
  for (size_t i = 1; i < 3; ++i) {
    EXPECT_GE(v[i], -1.0 - 1e-6);
    EXPECT_LE(v[i], 1.0 + 1e-6);
    EXPECT_GE(a[i], -2.0 - 1e-6);
    EXPECT_LE(a[i], 2.0 + 1e-6);
  }
}

}  // namespace
