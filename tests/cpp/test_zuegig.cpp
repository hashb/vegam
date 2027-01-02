#include <gtest/gtest.h>
#include <vegam/all.hpp>

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

#include "algorithm/zuegig/block.hpp"
#include "algorithm/zuegig/calculator_waypoints.hpp"
#include "algorithm/zuegig/position.hpp"
#include "algorithm/zuegig/waypoints_exact.hpp"
#include "algorithm/zuegig/waypoints_start.hpp"

using namespace vegam;
namespace zuegig = vegam::detail::zuegig;

namespace {

LinearConstraintPtrs makeLimits(const Vector& v, const Vector& a, const Vector& j) {
  return {
      std::make_shared<constraint::JointVelocity>(v),
      std::make_shared<constraint::JointAcceleration>(a),
      std::make_shared<constraint::JointJerk>(j),
  };
}

void checkBounds(const PlanResult& result, const Vectors& poses, const Vector& v_min,
                 const Vector& v_max, const Vector& a_min, const Vector& a_max, const Vector& j) {
  ASSERT_TRUE(result.ok()) << result.data.message;
  ASSERT_TRUE(result.trajectory);
  const auto& traj = *result.trajectory;
  ASSERT_TRUE(traj.validate());
  const Vector wp_times = traj.waypointTimes();
  ASSERT_EQ(wp_times.size(), static_cast<Eigen::Index>(poses.size()));
  EXPECT_EQ(wp_times[0], 0.0);
  EXPECT_NEAR(wp_times[poses.size() - 1], traj.duration(), 1e-12 * std::max(1.0, traj.duration()));
  for (size_t i = 0; i < poses.size(); ++i) {
    const double t = wp_times[static_cast<Eigen::Index>(i)];
    if (i && poses[i] != poses[i - 1]) EXPECT_GT(t, wp_times[static_cast<Eigen::Index>(i) - 1]);
    EXPECT_LT((traj.evalSingle(t) - poses[i]).norm(),
              i + 1 < poses.size() && poses[i] != poses[i + 1] ? 1e-9 : 2e-8);
  }
  for (double t : {0.0, traj.duration()}) {
    EXPECT_LT(traj.evalSingle(t, 1).norm(), 1e-9);
    EXPECT_LT(traj.evalSingle(t, 2).norm(), 1e-8);
  }
  auto path = std::dynamic_pointer_cast<PiecewisePolyPath>(traj.geometricPath());
  ASSERT_TRUE(path);
  ASSERT_EQ(path->degree(), 3);
  for (Eigen::Index i = 0; i + 1 < traj.times().size(); ++i) {
    const double t = traj.times()[i], end = traj.times()[i + 1], h = end - t;
    const Vector q0 = traj.evalSingle(t), v0 = traj.evalSingle(t, 1), a0 = traj.evalSingle(t, 2),
                 jerk = traj.evalSingle(t, 3);
    EXPECT_LT((q0 + h * (v0 + h * (a0 / 2 + h * jerk / 6)) - traj.evalSingle(end)).norm(), 2e-8);
    EXPECT_LT((v0 + h * (a0 + h * jerk / 2) - traj.evalSingle(end, 1)).norm(), 2e-8);
    EXPECT_LT((a0 + h * jerk - traj.evalSingle(end, 2)).norm(), 1e-7);
    for (Eigen::Index d = 0; d < j.size(); ++d) {
      EXPECT_LE(std::abs(jerk[d]), j[d] * 1.0000001);
      const double a1 = a0[d] + h * jerk[d];
      EXPECT_GE(std::min(a0[d], a1), a_min[d] * 1.0000001);
      EXPECT_LE(std::max(a0[d], a1), a_max[d] * 1.0000001);
      const double root = jerk[d] == 0 ? 0.0 : std::clamp(-a0[d] / jerk[d], 0.0, h);
      for (double u : {0.0, root, h}) {
        const double vu = v0[d] + u * (a0[d] + u * jerk[d] / 2.0);
        EXPECT_GE(vu, v_min[d] * 1.0000001);
        EXPECT_LE(vu, v_max[d] * 1.0000001);
      }
    }
  }
}

void check(const PlanResult& result, const Vectors& poses, const Vector& v, const Vector& a,
           const Vector& j) {
  checkBounds(result, poses, -v, v, -a, a, j);
}

double distanceToSegment(const Vector& p, const Vector& a, const Vector& b) {
  const Vector ab = b - a;
  const double len2 = ab.squaredNorm();
  if (!(len2 > 0.0)) return (p - a).norm();
  const double u = std::clamp((p - a).dot(ab) / len2, 0.0, 1.0);
  return (p - (a + u * ab)).norm();
}

Vectors resamplePolyline(const Vectors& poly, std::size_t n_wp) {
  std::vector<double> cum(poly.size(), 0.0);
  for (std::size_t i = 1; i < poly.size(); ++i)
    cum[i] = cum[i - 1] + (poly[i] - poly[i - 1]).norm();
  const double total = cum.back();
  Vectors out;
  out.reserve(n_wp);
  for (std::size_t k = 0; k < n_wp; ++k) {
    const double s = total * static_cast<double>(k) / static_cast<double>(n_wp - 1);
    std::size_t i = 0;
    while (i + 2 < poly.size() && cum[i + 1] < s) ++i;
    const double seg = cum[i + 1] - cum[i];
    const double alpha = seg > 0.0 ? (s - cum[i]) / seg : 0.0;
    out.push_back(poly[i] + alpha * (poly[i + 1] - poly[i]));
  }
  return out;
}

void checkMaxPathDeviation(const Parameterizer& traj, const Vectors& poses, double max_dev,
                           int samples = 10) {
  const Vector wp_times = traj.waypointTimes();
  ASSERT_EQ(wp_times.size(), static_cast<Eigen::Index>(poses.size()));
  for (std::size_t k = 0; k + 1 < poses.size(); ++k) {
    const double t0 = wp_times[static_cast<Eigen::Index>(k)];
    const double t1 = wp_times[static_cast<Eigen::Index>(k + 1)];
    for (int j = 0; j <= samples; ++j) {
      const double t = t0 + (t1 - t0) * static_cast<double>(j) / samples;
      const Vector q = traj.evalSingle(t);
      EXPECT_LE(distanceToSegment(q, poses[k], poses[k + 1]), max_dev + 1e-6);
    }
  }
}

}  // namespace

TEST(Zuegig, PassesExactPosesWithCubicSplineOutput) {
  using Point = Eigen::Vector3d;
  Vectors poses{Point(0, 0, 2), Point(0.15, -0.1, 2), Point(1.2, 0.5, 2), Point(0.8, -0.4, 2),
                Point(-0.1, 0, 2)};
  const Point v(2, 1, 3), a(4, 8, 5), j(40, 35, 50);
  const PlanResult result = planWaypoints(poses, makeLimits(v, a, j));
  check(result, poses, v, a, j);
  EXPECT_TRUE(std::dynamic_pointer_cast<parameterizer::CubicSpline>(result.trajectory));
  EXPECT_TRUE(result.data.limits_satisfied);
  EXPECT_FALSE(result.data.stationary);
  EXPECT_GE(result.data.compute_time, 0.0);
  const Vector wp_times = result.trajectory->waypointTimes();
  EXPECT_GT(result.trajectory->evalSingle(wp_times[1], 1).norm(), 0.1);
  for (double t : result.trajectory->times()) {
    EXPECT_EQ(result.trajectory->evalSingle(t)[2], 2);
    EXPECT_EQ(result.trajectory->evalSingle(t, 3)[2], 0);
  }
}

TEST(Zuegig, DuplicateAndStationaryPoses) {
  Vector p = Vector::Zero(2), q = Vector::Ones(2), r = -q;
  Vectors poses{p, p, q, q, r, r};
  const PlanResult result = planWaypoints(poses, makeLimits(q, 3 * q, 12 * q));
  check(result, poses, q, 3 * q, 12 * q);
  const Vector wp_times = result.trajectory->waypointTimes();
  for (int i : {0, 2, 4}) EXPECT_EQ(wp_times[i], wp_times[i + 1]);

  const PlanResult stat = planWaypoints({q, q, q}, makeLimits(q, q, q));
  ASSERT_TRUE(stat.ok()) << stat.data.message;
  EXPECT_TRUE(stat.data.stationary);
  EXPECT_TRUE(std::dynamic_pointer_cast<parameterizer::Stationary>(stat.trajectory));
  EXPECT_EQ(stat.trajectory->duration(), 0.0);
  EXPECT_TRUE(stat.trajectory->waypointTimes().isZero());
  EXPECT_EQ(stat.trajectory->evalSingle(0.0), q);

  const PlanResult timed_stat = planWaypoints(
      {q, q, q}, makeLimits(q, q, q), ZuegigOptions().withDuration(0.25).withCycleTime(0.04));
  ASSERT_TRUE(timed_stat.ok()) << timed_stat.data.message;
  EXPECT_TRUE(timed_stat.data.stationary);
  EXPECT_NEAR(timed_stat.trajectory->duration(), 0.28, 1e-12);
  EXPECT_EQ(timed_stat.data.minimum_duration, 0.0);
}

TEST(Zuegig, JerkLimitedRestToRest) {
  Vector unit = Vector::Ones(1);
  Vectors poses{0 * unit, unit};
  // Four equal spans with jerk +4,-4,-4,+4 cover one unit in two seconds.
  const PlanResult result = planWaypoints(poses, makeLimits(2 * unit, 3 * unit, 4 * unit));
  check(result, poses, 2 * unit, 3 * unit, 4 * unit);
  EXPECT_NEAR(result.trajectory->duration(), 2.0, 1e-9);
}

TEST(Zuegig, SixAxisExample) {
  Vectors poses;
  for (int i = 0; i < 6; ++i) {
    Vector p(6);
    for (int d = 0; d < 6; ++d) p[d] = std::sin(0.7 * i + 0.4 * d) * (1 + 0.1 * d);
    poses.push_back(p);
  }
  const Vector v = Vector::Constant(6, 2), a = Vector::Constant(6, 5), j = Vector::Constant(6, 30);
  check(planWaypoints(poses, makeLimits(v, a, j)), poses, v, a, j);
}

TEST(Zuegig, ShortInitialSection) {
  using Point = Eigen::Vector2d;
  Vectors poses{Point(1, -1), Point(1.000005, -1.000004), Point(0.4, 0.5), Point(0.6, -0.7)};
  const Point v(2, 3), a(4, 8), j(30, 45);
  check(planWaypoints(poses, makeLimits(v, a, j)), poses, v, a, j);
}

TEST(Zuegig, PathDeviationLimit) {
  using Point = Eigen::Vector2d;
  Vectors poses{Point(0, 0), Point(1, 0), Point(1, 1)};
  const Point v(2, 2), a(5, 5), j(40, 40);
  const ZuegigOptions options = ZuegigOptions().withMaxPathDeviation(0.05);
  const PlanResult result = planWaypoints(poses, makeLimits(v, a, j), options);
  check(result, poses, v, a, j);
  const double T = result.trajectory->duration();
  for (int i = 0; i <= 400; ++i) {
    const double t = T * static_cast<double>(i) / 400.0;
    const Vector q = result.trajectory->evalSingle(t);
    const double dist = std::min(distanceToSegment(q, poses[0], poses[1]),
                                 distanceToSegment(q, poses[1], poses[2]));
    EXPECT_LE(dist, options.max_path_deviation + 1e-6);
  }
}

TEST(Zuegig, ZeroPathDeviation) {
  using Point = Eigen::Vector2d;
  const ZuegigOptions options = ZuegigOptions().withMaxPathDeviation(0.0);
  const Point v(2, 2), a(5, 5), j(40, 40);

  // Stops at the corner and at the reversal, but not at the waypoint within a straight line
  Vectors poses{Point(0, 0), Point(0.4, 0.2), Point(1, 0.5), Point(1, 1), Point(1, 0.3)};
  const PlanResult result = planWaypoints(poses, makeLimits(v, a, j), options);
  check(result, poses, v, a, j);
  checkMaxPathDeviation(*result.trajectory, poses, 0.0, 200);
  const Vector times = result.trajectory->waypointTimes();
  EXPECT_GT(result.trajectory->evalSingle(times[1], 1).norm(), 0.1);
  EXPECT_LT(result.trajectory->evalSingle(times[2], 1).norm(), 1e-9);
  EXPECT_LT(result.trajectory->evalSingle(times[3], 1).norm(), 1e-9);
}

TEST(Zuegig, PathDeviationOfShortOvershoot) {
  // The overshoot at the reversal is shorter than the sample spacing of the deviation check
  using Point = Eigen::Vector2d;
  const Vectors poses{Point(0.07, 0.07), Point(-0.13, -0.13), Point(0.52, 0.52)};
  const Point v(1.3, 1.3), a(19, 19), j(100, 100);
  const PlanResult result =
      planWaypoints(poses, makeLimits(v, a, j), ZuegigOptions().withMaxPathDeviation(1e-4));
  check(result, poses, v, a, j);
  checkMaxPathDeviation(*result.trajectory, poses, 1e-4, 1000);
}

TEST(Zuegig, PathDeviationOfSingleJoint) {
  // The path reverses shortly after a waypoint, a small speed there leads to a short overshoot
  Vectors poses;
  for (double q : {0.0, 0.48, 0.625, 0.627, -0.296, -0.295, -0.96, -1.227})
    poses.push_back(Vector::Constant(1, q));
  const Vector one = Vector::Ones(1);
  for (double max_dev : {0.0, 1e-5}) {
    const PlanResult result = planWaypoints(poses, makeLimits(one, 4 * one, 30 * one),
                                            ZuegigOptions().withMaxPathDeviation(max_dev));
    check(result, poses, one, 4 * one, 30 * one);
    checkMaxPathDeviation(*result.trajectory, poses, max_dev, 1000);
  }
}

TEST(Zuegig, PositionBounds) {
  using Point = Eigen::Vector2d;
  Vectors poses{Point(0.0, 0.0), Point(0.9, 0.2), Point(0.1, 0.9), Point(0.8, 0.8)};
  const Point v(2, 2), a(6, 6), j(40, 40);
  const ZuegigOptions options =
      ZuegigOptions().withLowerBound(Point(-0.05, -0.05)).withUpperBound(Point(0.95, 0.95));
  const PlanResult result = planWaypoints(poses, makeLimits(v, a, j), options);
  check(result, poses, v, a, j);
  const double T = result.trajectory->duration();
  for (int i = 0; i <= 400; ++i) {
    const double t = T * static_cast<double>(i) / 400.0;
    const Vector q = result.trajectory->evalSingle(t);
    for (Eigen::Index d = 0; d < q.size(); ++d) {
      EXPECT_GE(q[d], options.lower_bound[d] - 1e-6);
      EXPECT_LE(q[d], options.upper_bound[d] + 1e-6);
    }
  }
}

TEST(Zuegig, DuplicateToleranceAndSmoothingSteps) {
  using Point = Eigen::Vector2d;
  Vectors poses{Point(0.0, 0.0), Point(0.5, 0.2), Point(0.50001, 0.2 - 0.00001), Point(1.0, 0.0)};
  const Point v(2, 2), a(5, 5), j(40, 40);
  const PlanResult dup =
      planWaypoints(poses, makeLimits(v, a, j), ZuegigOptions().withDuplicateTolerance(1e-4));
  ASSERT_TRUE(dup.ok()) << dup.data.message;
  const Vector wp_times = dup.trajectory->waypointTimes();
  ASSERT_EQ(wp_times.size(), 4);
  EXPECT_EQ(wp_times[1], wp_times[2]);
  EXPECT_LT((dup.trajectory->evalSingle(wp_times[1]) - poses[1]).norm(), 1e-9);
  EXPECT_LT((dup.trajectory->evalSingle(wp_times[2]) - poses[2]).norm(), 2e-5);

  // Near-duplicates at both ends: the first and the last waypoint are reached exactly
  const Vectors ends{Point(0, 0), Point(1e-5, 0), Point(0.5, 0.2), Point(1, 1e-5), Point(1, 0)};
  const PlanResult merged =
      planWaypoints(ends, makeLimits(v, a, j), ZuegigOptions().withDuplicateTolerance(1e-4));
  ASSERT_TRUE(merged.ok()) << merged.data.message;
  const Vector end_times = merged.trajectory->waypointTimes();
  ASSERT_EQ(end_times.size(), 5);
  EXPECT_EQ(end_times[0], end_times[1]);
  EXPECT_EQ(end_times[3], end_times[4]);
  EXPECT_LT((merged.trajectory->evalSingle(0.0) - ends.front()).norm(), 1e-12);
  EXPECT_LT((merged.trajectory->evalSingle(end_times[4]) - ends.back()).norm(), 1e-9);

  // All waypoints are close to each other, but the ends still differ
  const Vectors close{Point(0, 0), Point(1e-5, 0), Point(2e-5, 0), Point(3e-5, 0)};
  const PlanResult short_move =
      planWaypoints(close, makeLimits(v, a, j), ZuegigOptions().withDuplicateTolerance(1e-4));
  ASSERT_TRUE(short_move.ok()) << short_move.data.message;
  const double short_duration = short_move.trajectory->duration();
  EXPECT_GT(short_duration, 0.0);
  EXPECT_LT((short_move.trajectory->evalSingle(short_duration) - close.back()).norm(), 1e-12);

  const PlanResult base = planWaypoints(poses, makeLimits(v, a, j));
  const PlanResult smooth =
      planWaypoints(poses, makeLimits(v, a, j), ZuegigOptions().withSmoothingSteps(8));
  check(base, poses, v, a, j);
  check(smooth, poses, v, a, j);
  EXPECT_LE(smooth.trajectory->duration(), base.trajectory->duration() * (1.0 + 1e-6));
}

TEST(Zuegig, DurationAndCycleTimeAndTargetError) {
  using Point = Eigen::Vector2d;
  Vectors poses{Point(0.0, 0.0), Point(1.0, 0.0), Point(1.0, 1.0)};
  const Point v(2, 2), a(5, 5), j(40, 40);
  const LinearConstraintPtrs limits = makeLimits(v, a, j);

  const PlanResult base = planWaypoints(poses, limits);
  ASSERT_TRUE(base.ok()) << base.data.message;
  const double min_dur = base.trajectory->duration();
  ASSERT_TRUE(base.data.minimum_duration.has_value());
  EXPECT_NEAR(*base.data.minimum_duration, min_dur, 1e-12);

  const double target = min_dur * 1.5;
  const PlanResult stretched =
      planWaypoints(poses, limits, ZuegigOptions().withDuration(target).withCycleTime(0.004));
  check(stretched, poses, v, a, j);
  EXPECT_TRUE(std::dynamic_pointer_cast<parameterizer::CubicSpline>(stretched.trajectory));
  EXPECT_NEAR(*stretched.data.minimum_duration, min_dur, 1e-12);
  EXPECT_GE(stretched.trajectory->duration(), target - 1e-12);
  EXPECT_LT(stretched.trajectory->duration(), target + 0.004 + 1e-12);
  const double ticks = stretched.trajectory->duration() / 0.004;
  EXPECT_NEAR(ticks, std::round(ticks), 1e-9);
  EXPECT_NEAR(stretched.trajectory->waypointTimes()[1],
              base.trajectory->waypointTimes()[1] * (stretched.trajectory->duration() / min_dur),
              1e-9);

  const PlanResult too_short =
      planWaypoints(poses, limits, ZuegigOptions().withDuration(min_dur * 0.5));
  EXPECT_FALSE(too_short.ok());
  EXPECT_EQ(too_short.status(), ReturnCode::ERR_TARGET_DURATION);
  EXPECT_EQ(too_short.trajectory, nullptr);
  ASSERT_TRUE(too_short.best_attempt);
  EXPECT_TRUE(std::dynamic_pointer_cast<parameterizer::CubicSpline>(too_short.best_attempt));
  EXPECT_NEAR(too_short.best_attempt->duration(), min_dur, 1e-12);
  EXPECT_NEAR(*too_short.data.minimum_duration, min_dur, 1e-12);
  EXPECT_TRUE(too_short.data.limits_satisfied);
  ASSERT_TRUE(too_short.data.max_limit_ratio.has_value());
  EXPECT_LE(*too_short.data.max_limit_ratio, 1.0005);
  EXPECT_FALSE(too_short.data.message.empty());
}

TEST(Zuegig, AsymmetricLimitsAndIntersection) {
  using Point = Eigen::Vector2d;
  Vectors poses{Point(0.0, 0.0), Point(1.2, -0.5), Point(0.2, 0.8), Point(1.0, 0.0)};
  const Point v_lo1(-1.0, -2.5), v_hi1(2.5, 1.2);
  const Point v_lo2(-2.0, -0.8), v_hi2(2.0, 2.0);
  const Point a_lo(-3.0, -6.0), a_hi(6.0, 3.0);
  const Point j(35.0, 40.0);
  const LinearConstraintPtrs constraints{
      std::make_shared<constraint::JointVelocity>(constraint::Limits(v_lo1, v_hi1)),
      std::make_shared<constraint::JointVelocity>(constraint::Limits(v_lo2, v_hi2)),
      std::make_shared<constraint::JointAcceleration>(constraint::Limits(a_lo, a_hi)),
      std::make_shared<constraint::JointJerk>(j),
  };
  const PlanResult res = planWaypoints(poses, constraints);
  checkBounds(res, poses, v_lo1.cwiseMax(v_lo2), v_hi1.cwiseMin(v_hi2), a_lo, a_hi, j);
}

TEST(Zuegig, ParameterizerWaypointTimesWorksForPlanPaths) {
  Vectors poses;
  poses.push_back(Eigen::Vector2d(0.0, 0.0));
  poses.push_back(Eigen::Vector2d(1.0, 0.5));
  poses.push_back(Eigen::Vector2d(0.5, 1.2));
  const auto spline =
      PiecewisePolyPath::cubicSpline(poses, {}, {BoundaryCond::Clamped, BoundaryCond::Clamped});
  const PlanResult res = plan(spline, makeLimits(Vector::Constant(2, 2.0), Vector::Constant(2, 5.0),
                                                 Vector::Constant(2, 30.0)));
  ASSERT_TRUE(res.ok()) << res.data.message;
  const Vector wp_times = res.trajectory->waypointTimes();
  ASSERT_EQ(wp_times.size(), static_cast<Eigen::Index>(poses.size()));
  EXPECT_EQ(wp_times, res.trajectory->timesAtPathPositions(spline->waypointPositions()));
  for (size_t i = 0; i < poses.size(); ++i)
    EXPECT_LT(
        (res.trajectory->evalSingle(wp_times[static_cast<Eigen::Index>(i)]) - poses[i]).norm(),
        1e-9);
}

TEST(Zuegig, SteppedAndVaryingLimits) {
  constexpr int kSegs = 9;
  Vectors poses;
  for (int i = 0; i <= kSegs; ++i) {
    const double t = static_cast<double>(i) / kSegs;
    poses.push_back(Eigen::Vector3d(1.2 * t, 0.4 * std::sin(3.14159265358979324 * t), -0.6 * t));
  }
  const Eigen::Vector3d v(2.5, 2.5, 2.5), a(10.0, 10.0, 10.0), j(80.0, 80.0, 80.0);
  const Vector step_pos =
      (Vector(6) << 0.0, 1.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0, 1.0).finished();
  const Vector step_fac = (Vector(6) << 0.3, 0.3, 1.0, 1.0, 0.3, 0.3).finished();
  const LinearConstraintPtrs stepped{
      std::make_shared<constraint::JointVelocity>(constraint::Limits(v).scaled(step_pos, step_fac)),
      std::make_shared<constraint::JointAcceleration>(
          constraint::Limits(a).scaled(step_pos, step_fac)),
      std::make_shared<constraint::JointJerk>(constraint::Limits(j).scaled(step_pos, step_fac)),
  };
  const PlanResult res_step = planWaypoints(poses, stepped);
  ASSERT_TRUE(res_step.ok()) << res_step.data.message;
  const PlanResult res_full = planWaypoints(poses, makeLimits(v, a, j));
  const PlanResult res_slow = planWaypoints(poses, makeLimits(0.3 * v, 0.3 * a, 0.3 * j));
  ASSERT_TRUE(res_full.ok()) << res_full.data.message;
  ASSERT_TRUE(res_slow.ok()) << res_slow.data.message;
  EXPECT_GT(res_step.trajectory->duration(), res_full.trajectory->duration());
  EXPECT_LT(res_step.trajectory->duration(), res_slow.trajectory->duration());

  const Vector wp_t = res_step.trajectory->waypointTimes();
  ASSERT_EQ(wp_t.size(), static_cast<Eigen::Index>(poses.size()));
  for (size_t i = 0; i < poses.size(); ++i)
    EXPECT_LT(
        (res_step.trajectory->evalSingle(wp_t[static_cast<Eigen::Index>(i)]) - poses[i]).norm(),
        1e-8);
  const double T = res_step.trajectory->duration();
  for (int i = 0; i <= 2000; ++i) {
    const double t = T * static_cast<double>(i) / 2000.0;
    const auto it = std::upper_bound(wp_t.data(), wp_t.data() + wp_t.size() - 1, t);
    const std::size_t seg =
        std::min<std::size_t>(static_cast<std::size_t>(it - wp_t.data() - 1), kSegs - 1);
    const double scale = (seg >= 3 && seg < 6) ? 1.0 : 0.3;
    Vector q(3), qd(3), qdd(3), qddd(3);
    res_step.trajectory->evalDerivativesSingle(t, q, qd, qdd, qddd);
    EXPECT_LE(qd.cwiseQuotient(scale * v).cwiseAbs().maxCoeff(), 1.0001);
    EXPECT_LE(qdd.cwiseQuotient(scale * a).cwiseAbs().maxCoeff(), 1.0001);
    EXPECT_LE(qddd.cwiseQuotient(scale * j).cwiseAbs().maxCoeff(), 1.0001);
  }

  auto ramp_fn = [](value_type s) { return 0.5 + 0.5 * s; };
  const LinearConstraintPtrs smooth{
      std::make_shared<constraint::JointVelocity>(constraint::Limits(v).scaled(ramp_fn)),
      std::make_shared<constraint::JointAcceleration>(constraint::Limits(a).scaled(ramp_fn)),
      std::make_shared<constraint::JointJerk>(constraint::Limits(j).scaled(ramp_fn)),
  };
  const PlanResult res_smooth = planWaypoints(poses, smooth);
  ASSERT_TRUE(res_smooth.ok()) << res_smooth.data.message;
  const Vector sm_t = res_smooth.trajectory->waypointTimes();
  for (int i = 0; i <= 1000; ++i) {
    const double t = res_smooth.trajectory->duration() * static_cast<double>(i) / 1000.0;
    const auto it = std::upper_bound(sm_t.data(), sm_t.data() + sm_t.size() - 1, t);
    const std::size_t seg =
        std::min<std::size_t>(static_cast<std::size_t>(it - sm_t.data() - 1), kSegs - 1);
    const double scale = 0.5 + 0.5 * (static_cast<double>(seg) / kSegs);
    Vector q(3), qd(3), qdd(3), qddd(3);
    res_smooth.trajectory->evalDerivativesSingle(t, q, qd, qdd, qddd);
    EXPECT_LE(qd.cwiseQuotient(scale * v).cwiseAbs().maxCoeff(), 1.0001);
    EXPECT_LE(qdd.cwiseQuotient(scale * a).cwiseAbs().maxCoeff(), 1.0001);
    EXPECT_LE(qddd.cwiseQuotient(scale * j).cwiseAbs().maxCoeff(), 1.0001);
  }
}

TEST(Zuegig, SteppedLimitsKeepSectionTimesConsistent) {
  // A failed attempt to speed up a section used to change its profiles, but not the arrival times
  const auto value = [](double x) { return Vector(Vector::Constant(1, x)); };
  const Vectors poses{value(-0.05), value(-0.10), value(-0.15), value(0.0)};
  const Vector positions = (Vector(4) << 0.0, 1.0 / 3.0, 1.0 / 3.0, 1.0).finished();
  const Vector factors = (Vector(4) << 0.2, 0.2, 1.0, 1.0).finished();
  const auto limits = [&](double limit) {
    return constraint::Limits(value(limit)).scaled(positions, factors);
  };
  const PlanResult result =
      planWaypoints(poses, {std::make_shared<constraint::JointVelocity>(limits(2.0)),
                            std::make_shared<constraint::JointAcceleration>(limits(19.0)),
                            std::make_shared<constraint::JointJerk>(limits(340.0))});
  check(result, poses, value(2.0), value(19.0), value(340.0));
}

TEST(Zuegig, VerifiesOutputAndDetectsMissedNarrowDip) {
  // Normal rest-to-rest solve populates verification diagnostics honestly.
  const Vectors poses{Vector::Zero(2), (Vector(2) << 1.0, 0.4).finished(),
                      (Vector(2) << 0.5, 1.2).finished()};
  const Vector v = Vector::Constant(2, 2.0), a = Vector::Constant(2, 5.0),
               j = Vector::Constant(2, 40.0);
  const PlanResult okRes = planWaypoints(poses, makeLimits(v, a, j));
  ASSERT_TRUE(okRes.ok()) << okRes.data.message;
  EXPECT_TRUE(okRes.data.limits_satisfied);
  ASSERT_TRUE(okRes.data.max_limit_ratio.has_value());
  EXPECT_LE(*okRes.data.max_limit_ratio, 1.0005);
  ASSERT_TRUE(okRes.data.limiting_constraint.has_value());
  EXPECT_GE(*okRes.data.limiting_constraint, 0);
  ASSERT_TRUE(okRes.data.limiting_position.has_value());
  EXPECT_GE(*okRes.data.limiting_position, 0.0);
  EXPECT_LE(*okRes.data.limiting_position, 1.0);

  // Stationary solve also runs verification.
  const PlanResult stat = planWaypoints({Vector::Ones(2), Vector::Ones(2)}, makeLimits(v, a, j));
  ASSERT_TRUE(stat.ok());
  EXPECT_TRUE(stat.data.limits_satisfied);
  ASSERT_TRUE(stat.data.max_limit_ratio.has_value());
  EXPECT_DOUBLE_EQ(*stat.data.max_limit_ratio, 0.0);

  // A narrow dip strictly between zuegig's 9 sample fractions (0.375 and 0.5) is caught
  // by the post-solve verification pass and reported in limits_satisfied / warnings.
  auto narrowDip = [](value_type s) { return (s >= 0.45 && s <= 0.48) ? 0.1 : 1.0; };
  const LinearConstraintPtrs dipLimits{
      std::make_shared<constraint::JointVelocity>(constraint::Limits(v).scaled(narrowDip)),
      std::make_shared<constraint::JointAcceleration>(a),
      std::make_shared<constraint::JointJerk>(j),
  };
  const PlanResult dip = planWaypoints({Vector::Zero(2), Vector::Constant(2, 2.0)}, dipLimits);
  ASSERT_TRUE(dip.ok());
  EXPECT_FALSE(dip.data.limits_satisfied);
  ASSERT_TRUE(dip.data.max_limit_ratio.has_value());
  EXPECT_GT(*dip.data.max_limit_ratio, 1.5);
  ASSERT_TRUE(dip.data.limiting_position.has_value());
  EXPECT_GE(*dip.data.limiting_position, 0.45);
  EXPECT_LE(*dip.data.limiting_position, 0.48);
  EXPECT_FALSE(dip.data.warnings.empty());
}

TEST(Zuegig, ReturnsInvalidInputWithoutThrowing) {
  const Vector q0 = Vector::Zero(2), q1 = Vector::Ones(2);
  const Vectors poses{q0, q1};
  const auto vel = std::make_shared<constraint::JointVelocity>(Vector::Constant(2, 2.0));
  const auto acc = std::make_shared<constraint::JointAcceleration>(Vector::Constant(2, 5.0));
  const auto jrk = std::make_shared<constraint::JointJerk>(Vector::Constant(2, 30.0));
  const auto zero_varying = std::make_shared<constraint::JointVelocity>(
      constraint::Limits(Vector::Constant(2, 2.0)).scaled([](value_type) { return 0.0; }));
  const auto throwing_varying = std::make_shared<constraint::JointVelocity>(
      constraint::Limits(Vector::Constant(2, 2.0)).scaled([](value_type) -> value_type {
        throw std::runtime_error("boom");
      }));
  const auto torque = std::make_shared<constraint::JointTorque>(
      [](const Vector&, const Vector&, const Vector& qdd) { return qdd; },
      Vector::Constant(2, 5.0));
  const auto tool = std::make_shared<constraint::ToolVelocity>(
      [](const Vector&, const Vector& qd) { return qd; }, Vector::Constant(2, 2.0));
  const auto asym_jerk = std::make_shared<constraint::JointJerk>(
      constraint::Limits(Vector::Constant(2, -20.0), Vector::Constant(2, 30.0)));
  const auto wrong_dof = std::make_shared<constraint::JointVelocity>(Vector::Ones(3));

  auto expectInvalid = [](const PlanResult& r) {
    EXPECT_FALSE(r.ok());
    EXPECT_EQ(r.status(), ReturnCode::ERR_INVALID_INPUT);
    EXPECT_FALSE(r.trajectory);
    EXPECT_FALSE(r.data.message.empty());
  };

  expectInvalid(planWaypoints(poses, {acc, jrk}));
  expectInvalid(planWaypoints(poses, {vel, jrk}));
  expectInvalid(planWaypoints(poses, {vel, acc}));
  expectInvalid(planWaypoints(poses, {vel, acc, jrk, nullptr}));
  expectInvalid(planWaypoints(poses, {zero_varying, acc, jrk}));
  const PlanResult threw = planWaypoints(poses, {throwing_varying, acc, jrk});
  EXPECT_FALSE(threw.ok());
  EXPECT_EQ(threw.status(), ReturnCode::ERR_UNKNOWN);
  EXPECT_FALSE(threw.trajectory);
  EXPECT_FALSE(threw.data.message.empty());
  expectInvalid(planWaypoints(poses, {vel, acc, jrk, torque}));
  expectInvalid(planWaypoints(poses, {vel, acc, jrk, tool}));
  expectInvalid(planWaypoints(poses, {vel, acc, asym_jerk}));
  expectInvalid(planWaypoints(poses, {wrong_dof, acc, jrk}));
  expectInvalid(planWaypoints({q0}, {vel, acc, jrk}));
  expectInvalid(planWaypoints({q0, infty * q1}, {vel, acc, jrk}));
  expectInvalid(planWaypoints(poses, {vel, acc, jrk}, ZuegigOptions().withSmoothingSteps(-1)));
  expectInvalid(planWaypoints(poses, {vel, acc, jrk}, ZuegigOptions().withMaxPathDeviation(-0.1)));
  expectInvalid(
      planWaypoints(poses, {vel, acc, jrk}, ZuegigOptions().withDuplicateTolerance(-1e-3)));
  expectInvalid(
      planWaypoints(poses, {vel, acc, jrk}, ZuegigOptions().withDuplicateTolerance(infty)));
  expectInvalid(planWaypoints(poses, {vel, acc, jrk}, ZuegigOptions().withDuration(-0.1)));
  expectInvalid(planWaypoints(poses, {vel, acc, jrk}, ZuegigOptions().withCycleTime(-0.004)));
  expectInvalid(planWaypoints(
      poses, {vel, acc, jrk},
      ZuegigOptions().withLowerBound(Vector::Zero(2)).withUpperBound(Vector::Ones(1))));
  expectInvalid(planWaypoints(
      poses, {vel, acc, jrk},
      ZuegigOptions().withLowerBound(Vector::Ones(2)).withUpperBound(Vector::Zero(2))));
  expectInvalid(planWaypoints(
      {-q1, q1}, {vel, acc, jrk},
      ZuegigOptions().withLowerBound(Vector::Zero(2)).withUpperBound(Vector::Ones(2))));

  EXPECT_THROW((parameterizer::CubicSpline(nullptr)), std::invalid_argument);
  const auto valid_path =
      PiecewisePolyPath::cubicSpline({q0, q1}, {}, {BoundaryCond::Clamped, BoundaryCond::Clamped});
  EXPECT_THROW((parameterizer::CubicSpline(valid_path, -1.0)), std::invalid_argument);
}

TEST(Zuegig, DenseCollinearLineNoReversal) {
  Vectors poses;
  constexpr std::size_t kCount = 61;
  poses.reserve(kCount);
  for (std::size_t i = 0; i < kCount; ++i) {
    Vector q(1);
    q << 3.0 * static_cast<double>(i) / static_cast<double>(kCount - 1);
    poses.push_back(q);
  }
  const Vector v = Vector::Constant(1, 1.0);
  const Vector a = Vector::Constant(1, 2.0);
  const Vector j = Vector::Constant(1, 5.0);
  const PlanResult result = planWaypoints(poses, makeLimits(v, a, j));
  check(result, poses, v, a, j);
  EXPECT_LE(result.trajectory->duration(), 4.05);
  const double T = result.trajectory->duration();
  for (int i = 0; i <= 1000; ++i) {
    const double t = T * static_cast<double>(i) / 1000.0;
    EXPECT_GE(result.trajectory->evalSingle(t, 1)[0], -1e-6);
  }
}

TEST(Zuegig, DenseRectanglePathFollowing) {
  Vectors poly(5, Vector(2));
  poly[0] << -1.5, -1.0;
  poly[1] << 1.5, -1.0;
  poly[2] << 1.5, 1.0;
  poly[3] << -1.5, 1.0;
  poly[4] << -1.5, -1.0;
  const Vectors poses = resamplePolyline(poly, 200);
  const Vector v = Vector::Constant(2, 1.0);
  const Vector a = Vector::Constant(2, 2.0);
  const Vector j = Vector::Constant(2, 5.0);

  for (double max_dev : {infty, 0.05}) {
    const ZuegigOptions options = ZuegigOptions().withMaxPathDeviation(max_dev);
    const PlanResult result = planWaypoints(poses, makeLimits(v, a, j), options);
    check(result, poses, v, a, j);
    EXPECT_LT(result.trajectory->duration(), 16.0);
    if (std::isfinite(max_dev)) checkMaxPathDeviation(*result.trajectory, poses, max_dev);

    const Vector wp_times = result.trajectory->waypointTimes();
    for (std::size_t k = 1; k + 2 < poses.size(); ++k) {
      const Vector prev = poses[k] - poses[k - 1];
      const Vector seg = poses[k + 1] - poses[k];
      const Vector next = poses[k + 2] - poses[k + 1];
      if (prev.norm() <= 1e-12 || seg.norm() <= 1e-12 || next.norm() <= 1e-12) continue;
      if (prev.normalized().dot(seg.normalized()) < 0.999 ||
          seg.normalized().dot(next.normalized()) < 0.999)
        continue;
      const Vector dir = seg.normalized();
      const double t0 = wp_times[static_cast<Eigen::Index>(k)];
      const double t1 = wp_times[static_cast<Eigen::Index>(k + 1)];
      for (int s = 0; s <= 10; ++s) {
        const double t = t0 + (t1 - t0) * static_cast<double>(s) / 10.0;
        EXPECT_GE(result.trajectory->evalSingle(t, 1).dot(dir), -1e-3);
      }
    }
  }
}

TEST(Zuegig, DenseSpiralAndTrianglePathFollowing) {
  Vectors tri_poly(4, Vector(2));
  tri_poly[0] << -0.9, -0.5;
  tri_poly[1] << 0.9, -0.5;
  tri_poly[2] << 0.0, 1.05;
  tri_poly[3] << -0.9, -0.5;
  const Vectors tri = resamplePolyline(tri_poly, 200);

  Vectors spiral_dense;
  constexpr int kDense = 4000;
  spiral_dense.reserve(kDense + 1);
  for (int i = 0; i <= kDense; ++i) {
    const double frac = static_cast<double>(i) / static_cast<double>(kDense);
    const double theta = 6.0 * 3.14159265358979323846 * frac;
    Vector q(2);
    q << frac * std::cos(theta), frac * std::sin(theta);
    spiral_dense.push_back(q);
  }
  const Vectors spiral = resamplePolyline(spiral_dense, 200);

  const Vector v = Vector::Constant(2, 1.0);
  const Vector a = Vector::Constant(2, 2.0);
  const Vector j = Vector::Constant(2, 5.0);

  for (double max_dev : {infty, 0.05}) {
    const ZuegigOptions options = ZuegigOptions().withMaxPathDeviation(max_dev);
    const PlanResult tri_res = planWaypoints(tri, makeLimits(v, a, j), options);
    check(tri_res, tri, v, a, j);
    EXPECT_LT(tri_res.trajectory->duration(), 11.0);
    if (std::isfinite(max_dev)) checkMaxPathDeviation(*tri_res.trajectory, tri, max_dev);

    const PlanResult spiral_res = planWaypoints(spiral, makeLimits(v, a, j), options);
    check(spiral_res, spiral, v, a, j);
    EXPECT_LT(spiral_res.trajectory->duration(), 16.0);
    if (std::isfinite(max_dev)) checkMaxPathDeviation(*spiral_res.trajectory, spiral, max_dev);
  }
}

TEST(Zuegig, MetamorphicResamplingInvariance) {
  auto verifyResampled = [](const Vectors& sparse, const Vector& v, const Vector& a,
                            const Vector& j) {
    const LinearConstraintPtrs lims = makeLimits(v, a, j);
    const PlanResult base_res = planWaypoints(sparse, lims);
    check(base_res, sparse, v, a, j);
    const double t_base = base_res.trajectory->duration();

    constexpr int kSamples = 80;
    Vectors dense;
    dense.reserve(kSamples);
    for (int i = 0; i < kSamples; ++i) {
      const double t = t_base * static_cast<double>(i) / static_cast<double>(kSamples - 1);
      dense.push_back(base_res.trajectory->evalSingle(t, 0));
    }

    const PlanResult dense_res = planWaypoints(dense, lims);
    check(dense_res, dense, v, a, j);
    const double t_dense = dense_res.trajectory->duration();
    EXPECT_LE(t_dense, 1.25 * t_base);

    double l_poly = 0.0;
    for (std::size_t k = 0; k + 1 < dense.size(); ++k) l_poly += (dense[k + 1] - dense[k]).norm();
    const Vector wp_times = dense_res.trajectory->waypointTimes();
    double l_traj = 0.0;
    for (std::size_t k = 0; k + 1 < dense.size(); ++k) {
      const double t0 = wp_times[static_cast<Eigen::Index>(k)];
      const double t1 = wp_times[static_cast<Eigen::Index>(k + 1)];
      if (t1 - t0 <= 1e-12) continue;
      constexpr int kSub = 6;
      Vector prev_q = dense_res.trajectory->evalSingle(t0, 0);
      for (int s = 1; s <= kSub; ++s) {
        const double ts = t0 + (t1 - t0) * static_cast<double>(s) / static_cast<double>(kSub);
        const Vector q = dense_res.trajectory->evalSingle(ts, 0);
        l_traj += (q - prev_q).norm();
        prev_q = q;
      }
      if (k > 0 && k + 2 < dense.size()) {
        const Vector p_ch = dense[k] - dense[k - 1];
        const Vector c_ch = dense[k + 1] - dense[k];
        const Vector n_ch = dense[k + 2] - dense[k + 1];
        if (p_ch.norm() > 1e-4 && c_ch.norm() > 1e-4 && n_ch.norm() > 1e-4 &&
            p_ch.normalized().dot(c_ch.normalized()) > 0.85 &&
            c_ch.normalized().dot(n_ch.normalized()) > 0.85) {
          const Vector dir = c_ch.normalized();
          const double v_tol = std::max(0.05 * (c_ch.norm() / (t1 - t0)), 1e-3);
          for (int s = 0; s <= kSub; ++s) {
            const double ts = t0 + (t1 - t0) * static_cast<double>(s) / static_cast<double>(kSub);
            EXPECT_GE(dense_res.trajectory->evalSingle(ts, 1).dot(dir), -v_tol);
          }
        }
      }
    }
    EXPECT_LE(l_traj / std::max(l_poly, 1e-9), 1.05);
  };

  Vectors rect(5, Vector(2));
  rect[0] << -1.5, -1.0;
  rect[1] << 1.5, -1.0;
  rect[2] << 1.5, 1.0;
  rect[3] << -1.5, 1.0;
  rect[4] << -1.5, -1.0;
  verifyResampled(rect, Vector::Constant(2, 1.0), Vector::Constant(2, 2.0),
                  Vector::Constant(2, 5.0));

  Vectors curve3d(4, Vector(3));
  curve3d[0] << 0.0, 0.0, 0.0;
  curve3d[1] << 1.0, 0.4, -0.3;
  curve3d[2] << 0.5, 1.2, 0.6;
  curve3d[3] << -0.4, 0.8, 1.1;
  verifyResampled(curve3d, (Vector(3) << 1.5, 2.0, 1.2).finished(),
                  (Vector(3) << 4.0, 5.0, 3.0).finished(),
                  (Vector(3) << 25.0, 30.0, 20.0).finished());
}

TEST(Zuegig, RegressionsParabolaHairpinAndBlockedReversals) {
  auto countSmoothReversals = [](const Parameterizer& traj, const Vectors& wps) {
    const Vector wp_t = traj.waypointTimes();
    const std::size_t S = wps.size() - 1;
    const int kSub = (S > 60) ? 6 : 12;
    int revs = 0;
    for (std::size_t k = 1; k + 1 < S; ++k) {
      const double t0 = wp_t[static_cast<Eigen::Index>(k)];
      const double t1 = wp_t[static_cast<Eigen::Index>(k + 1)];
      const double dt = t1 - t0;
      if (dt <= 1e-12) continue;
      const Vector prev = wps[k] - wps[k - 1];
      const Vector seg = wps[k + 1] - wps[k];
      const Vector next = wps[k + 2] - wps[k + 1];
      if (prev.norm() <= 1e-9 || seg.norm() <= 1e-4 || next.norm() <= 1e-9) continue;
      const Vector dp = prev.normalized(), dc = seg.normalized(), dn = next.normalized();
      if (dp.dot(dc) <= 0.85 || dc.dot(dn) <= 0.85) continue;
      const double v_tol = std::max(0.05 * (seg.norm() / dt), 1e-3);
      for (int j = 0; j <= kSub; ++j) {
        const double tj = t0 + dt * static_cast<double>(j) / static_cast<double>(kSub);
        if (traj.evalSingle(tj, 1).dot(dc) < -v_tol) {
          ++revs;
          break;
        }
      }
    }
    return revs;
  };

  // 1. Symmetric constant-acceleration parabola boundary (dp = 0, v0 = -v1, a0 = a1 != 0)
  // on a smooth 6-DOF shoulder-singularity-like sweep (previously triggered a ~3.8x fallback).
  {
    constexpr double kPi = 3.14159265358979323846;
    constexpr double kA2 = 0.45, kA3 = 0.40, kD1 = 0.40;
    constexpr int kN = 68;
    Vectors wps;
    wps.reserve(kN);
    for (int i = 0; i < kN; ++i) {
      const double u = static_cast<double>(i) / static_cast<double>(kN - 1);
      const double x = 0.40 * (2.0 * u - 1.0);
      const double y = 0.015;
      const double z = 0.50;
      const double q1 = std::atan2(y, x);
      const double rho = std::hypot(x, y);
      const double h = -(z - kD1);
      const double c3 =
          std::clamp((rho * rho + h * h - kA2 * kA2 - kA3 * kA3) / (2.0 * kA2 * kA3), -1.0, 1.0);
      const double s3 = std::sqrt(std::max(0.0, 1.0 - c3 * c3));
      const double q3 = std::atan2(s3, c3);
      const double q2 = std::atan2(h, rho) - std::atan2(kA3 * s3, kA2 + kA3 * c3);
      Vector q(6);
      q << q1, q2, q3, 0.2 * u, 0.7 + 0.1 * std::sin(kPi * u), -0.3 * u;
      wps.push_back(q);
    }
    const Vector v = Vector::Constant(6, 3.8);
    const Vector a = Vector::Constant(6, 14.0);
    const Vector j = Vector::Constant(6, 120.0);
    const LinearConstraintPtrs lims = makeLimits(v, a, j);
    const auto blended = PiecewisePolyPath::blendedWaypoints(wps, 0.03);
    const PlanResult t3 = plan(blended, lims, fastPlanOptions());
    const PlanResult zr = planWaypoints(wps, lims);
    ASSERT_TRUE(t3.ok());
    check(zr, wps, v, a, j);
    EXPECT_LE(zr.trajectory->duration(), 1.50 * t3.trajectory->duration() + 0.1);
  }

  // 2. Dense uniform-time resampling of a 2-DOF path with a 180-degree hairpin.
  {
    Vectors sparse(4, Vector(2));
    sparse[0] << 0.0, 0.0;
    sparse[1] << 0.8, 0.02;
    sparse[2] << 0.02, 0.04;
    sparse[3] << 0.6, 0.6;
    const Vector v = (Vector(2) << 2.0, 2.0).finished();
    const Vector a = (Vector(2) << 8.0, 8.0).finished();
    const Vector j = (Vector(2) << 80.0, 80.0).finished();
    const LinearConstraintPtrs lims = makeLimits(v, a, j);
    const PlanResult base = planWaypoints(sparse, lims);
    ASSERT_TRUE(base.ok());
    const double t_base = base.trajectory->duration();

    constexpr int kDense = 92;
    Vectors dense;
    dense.reserve(kDense);
    for (int i = 0; i < kDense; ++i) {
      dense.push_back(base.trajectory->evalSingle(
          t_base * static_cast<double>(i) / static_cast<double>(kDense - 1), 0));
    }
    const PlanResult res = planWaypoints(dense, lims);
    check(res, dense, v, a, j);
    EXPECT_LE(res.trajectory->duration(), 1.20 * t_base + 0.02);
    EXPECT_EQ(countSmoothReversals(*res.trajectory, dense), 0);
  }

  // 3. Dense 3D helix and dense path with a large branch jump + max_path_deviation.
  {
    constexpr double kPi = 3.14159265358979323846;
    constexpr int kHelix = 188;
    Vectors helix;
    helix.reserve(kHelix);
    for (int i = 0; i < kHelix; ++i) {
      const double u = static_cast<double>(i) / static_cast<double>(kHelix - 1);
      const double th = 6.0 * kPi * u;
      Vector q(3);
      q << 0.7 * std::cos(th), 0.7 * std::sin(th), 1.5 * u;
      helix.push_back(q);
    }
    const Vector vh = Vector::Constant(3, 2.5);
    const Vector ah = Vector::Constant(3, 8.0);
    const Vector jh = Vector::Constant(3, 60.0);
    const PlanResult hres = planWaypoints(helix, makeLimits(vh, ah, jh));
    check(hres, helix, vh, ah, jh);
    EXPECT_EQ(countSmoothReversals(*hres.trajectory, helix), 0);

    Vectors jump_path;
    for (int i = 0; i < 30; ++i) {
      const double u = static_cast<double>(i) / 29.0;
      const double jump = (i >= 12) ? 4.5 : 0.0;
      Vector q(6);
      q << 0.05 * i, -0.04 * i + jump, 0.03 * i, 0.02 * i, 0.01 * i, 0.5 * u;
      jump_path.push_back(q);
    }
    const Vector vj = Vector::Constant(6, 3.5);
    const Vector aj = Vector::Constant(6, 12.0);
    const Vector jj = Vector::Constant(6, 100.0);
    ZuegigOptions zopts;
    zopts.max_path_deviation = 0.03;
    const PlanResult jres = planWaypoints(jump_path, makeLimits(vj, aj, jj), zopts);
    check(jres, jump_path, vj, aj, jj);
    checkMaxPathDeviation(*jres.trajectory, jump_path, zopts.max_path_deviation);
    EXPECT_EQ(countSmoothReversals(*jres.trajectory, jump_path), 0);
  }
}

TEST(Zuegig, BlockCalculateHandlesAllOppositeDirectionPairs) {
  auto makeProf = [](double t_end, zuegig::Profile::Direction dir) {
    zuegig::Profile p;
    p.t_sum.fill(t_end);
    p.direction = dir;
    return p;
  };

  // Duplicate opposite-direction pair at (1, 2) (seen in cart6:967011053).
  {
    std::array<zuegig::Profile, 4> profs{
        makeProf(0.015718386400636483, zuegig::Profile::Direction::UP),
        makeProf(0.022713719050840374, zuegig::Profile::Direction::UP),
        makeProf(0.022713719050840346, zuegig::Profile::Direction::DOWN),
        makeProf(0.086356248356354137, zuegig::Profile::Direction::DOWN),
    };
    zuegig::Block blk;
    ASSERT_TRUE(zuegig::Block::calculate_block(blk, profs, 4));
    EXPECT_NEAR(blk.t_min, 0.015718386400636483, 1e-15);
    ASSERT_TRUE(blk.a.has_value());
    if (blk.a) {
      EXPECT_NEAR(blk.a->left, 0.022713719050840374, 1e-15);
      EXPECT_NEAR(blk.a->right, 0.086356248356354137, 1e-15);
    }
  }

  // Duplicate opposite-direction pair at (0, 2) (seen in cart6:190004335).
  {
    std::array<zuegig::Profile, 4> profs{
        makeProf(0.013050891684293933, zuegig::Profile::Direction::UP),
        makeProf(0.016427598571748695, zuegig::Profile::Direction::UP),
        makeProf(0.013050891684293939, zuegig::Profile::Direction::DOWN),
        makeProf(0.11393366263961219, zuegig::Profile::Direction::DOWN),
    };
    zuegig::Block blk;
    ASSERT_TRUE(zuegig::Block::calculate_block(blk, profs, 4));
    EXPECT_NEAR(blk.t_min, 0.013050891684293933, 1e-15);
    ASSERT_TRUE(blk.a.has_value());
    if (blk.a) {
      EXPECT_NEAR(blk.a->left, 0.016427598571748695, 1e-15);
      EXPECT_NEAR(blk.a->right, 0.11393366263961219, 1e-15);
    }
  }
}

TEST(Zuegig, DenseApproachBeforeBranchJumpDoesNotReverse) {
  Vectors wps;
  for (int i = 0; i < 35; ++i) {
    Vector q(6);
    const double s = 0.065 * static_cast<double>(i);
    const double jump = (i >= 12) ? 4.65 : 0.0;
    q << s, -0.3 * s + 0.1 * jump, 0.25 * s - 0.99 * jump, 0.05 * s, 0.04 * s, 0.03 * s;
    wps.push_back(q);
  }
  const Vector v = Vector::Constant(6, 3.0);
  const Vector a = Vector::Constant(6, 12.0);
  const Vector j = Vector::Constant(6, 100.0);
  ZuegigOptions zopts;
  zopts.max_path_deviation = 0.03;
  const PlanResult res = planWaypoints(wps, makeLimits(v, a, j), zopts);
  check(res, wps, v, a, j);
  checkMaxPathDeviation(*res.trajectory, wps, zopts.max_path_deviation);

  const Vector wp_t = res.trajectory->waypointTimes();
  for (std::size_t k = 1; k + 2 < wps.size(); ++k) {
    const Vector prev = wps[k] - wps[k - 1];
    const Vector seg = wps[k + 1] - wps[k];
    const Vector next = wps[k + 2] - wps[k + 1];
    if (prev.norm() <= 1e-9 || seg.norm() <= 1e-4 || next.norm() <= 1e-9) continue;
    const Vector dp = prev.normalized(), dc = seg.normalized(), dn = next.normalized();
    if (dp.dot(dc) <= 0.85 || dc.dot(dn) <= 0.85) continue;
    const double dt = wp_t[static_cast<Eigen::Index>(k + 1)] - wp_t[static_cast<Eigen::Index>(k)];
    const double v_tol = std::max(0.05 * (seg.norm() / dt), 1e-3);
    for (int i = 0; i <= 12; ++i) {
      const double tj = wp_t[static_cast<Eigen::Index>(k)] + dt * static_cast<double>(i) / 12.0;
      EXPECT_GE(res.trajectory->evalSingle(tj, 1).dot(dc), -v_tol) << "seg=" << k << " i=" << i;
    }
  }
}

TEST(Zuegig, StepOneFindsSymmetricReversal) {
  // The fastest profile returns to its start position with mirrored velocity and is a double
  // root of the general equations. Previously, only a profile of 0.166 s was found.
  const double v = 0.13042732651928843, a = 2.4014186579677222;
  zuegig::PositionThirdOrderStep1 step1{0.0, -v, a, 0.0, v, a, 1.0, -1.0, 3.0, -3.0, 20.0};
  zuegig::Profile input;
  input.set_boundary(0.0, -v, a, 0.0, v, a);
  zuegig::Block block;
  ASSERT_TRUE(step1.get_profile(input, block));
  // Ramp to the acceleration limit, hold it, and ramp down
  const double ramp = (3.0 - a) / 20.0;
  const double hold = (2.0 * v - ramp * (3.0 + a)) / 3.0;
  EXPECT_NEAR(block.t_min, 2.0 * ramp + hold, 1e-9);
  EXPECT_FALSE(block.is_blocked(0.12));
}

TEST(Zuegig, JointOptimizerConvergesOnCircle) {
  constexpr std::size_t kSections = 199, kDofs = 2;
  std::vector<double> pos((kSections + 1) * kDofs), v(pos.size(), 0.0), a(pos.size(), 0.0);
  std::vector<double> h(kSections);
  for (std::size_t k = 0; k <= kSections; ++k) {
    const double phi = 2.0 * M_PI * static_cast<double>(k) / kSections;
    pos[2 * k] = std::cos(phi);
    pos[2 * k + 1] = std::sin(phi);
  }
  const std::vector<zuegig::WaypointsSectionLimits> limits(
      kSections * kDofs, {-1.0, 1.0, -3.0, 3.0, 20.0, -infty, infty});
  const std::vector<zuegig::WaypointsStateBounds> bounds((kSections + 1) * kDofs,
                                                         {-1.0, 1.0, -3.0, 3.0});
  zuegig::WaypointsStart start;
  start.set_problem(kSections, kDofs, pos.data(), limits.data(), v.data(), a.data());
  start.follow_path(v.data(), a.data(), h.data());
  zuegig::WaypointsExact solver;
  solver.set_problem(kSections, kDofs, pos.data(), limits.data(), bounds.data());
  const double duration = solver.solve(30, 1e-5, v.data(), a.data(), h.data());
  // The perimeter of the circle in the maximum norm is a lower bound at unit velocity
  EXPECT_GT(duration, 4.0 * std::sqrt(2.0));
  EXPECT_LT(duration, 7.0);
  double sum = 0.0;
  for (double hk : h) {
    EXPECT_GT(hk, 0.0);
    sum += hk;
  }
  EXPECT_NEAR(sum, duration, 1e-9);
}

TEST(Zuegig, JointOptimizationShortensDensePaths) {
  // With a search for the states one waypoint after the other: hexagon 6.95 s, star 11.39 s
  const Vector v = Vector::Constant(2, 1.0), a = Vector::Constant(2, 3.0),
               j = Vector::Constant(2, 20.0);
  const auto polygon = [](const std::vector<double>& radii, std::size_t n_wp) {
    Vectors poly;
    for (std::size_t i = 0; i <= radii.size(); ++i) {
      const double phi = 2.0 * M_PI * static_cast<double>(i) / static_cast<double>(radii.size());
      Vector p(2);
      p << std::cos(phi), std::sin(phi);
      poly.push_back(radii[i % radii.size()] * p);
    }
    return resamplePolyline(poly, n_wp);
  };
  const Vectors hexagon = polygon(std::vector<double>(6, 0.6), 120);
  const PlanResult hexagon_result = planWaypoints(hexagon, makeLimits(v, a, j));
  check(hexagon_result, hexagon, v, a, j);
  EXPECT_LT(hexagon_result.trajectory->duration(), 5.4);

  std::vector<double> star_radii;
  for (int i = 0; i < 5; ++i) star_radii.insert(star_radii.end(), {1.0, 0.4});
  const Vectors star = polygon(star_radii, 150);
  const PlanResult star_result = planWaypoints(star, makeLimits(v, a, j));
  check(star_result, star, v, a, j);
  EXPECT_LT(star_result.trajectory->duration(), 9.6);
}

TEST(Zuegig, JointOptimizationTinySectionsAndTightPositionBounds) {
  // Uneven spacing with sections down to 1e-4 of the path, and paths which touch their position
  // bounds: the section profiles have to stay continuous and within all limits.
  std::mt19937_64 rng(7);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  for (int c = 0; c < 24; ++c) {
    const Eigen::Index dof = 1 + c % 4;
    const std::size_t n_wp = 5 + static_cast<std::size_t>(uniform(rng) * 60);
    const Vector phase = Vector::Random(dof), freq = Vector::Random(dof) * 6.0;
    std::vector<double> s(n_wp, 0.0);
    for (std::size_t i = 1; i < n_wp; ++i) s[i] = s[i - 1] + std::pow(uniform(rng), 4) + 1e-4;
    Vectors poses(n_wp, Vector(dof));
    Vector lower = Vector::Constant(dof, infty), upper = Vector::Constant(dof, -infty);
    for (std::size_t i = 0; i < n_wp; ++i) {
      poses[i] = (freq * (s[i] / s.back()) + 3.0 * phase).array().sin();
      lower = lower.cwiseMin(poses[i]);
      upper = upper.cwiseMax(poses[i]);
    }
    const Vector v = Vector::Constant(dof, 1.5), a = Vector::Constant(dof, 8.0),
                 j = Vector::Constant(dof, 60.0);
    SCOPED_TRACE(c);
    check(planWaypoints(poses, makeLimits(v, a, j)), poses, v, a, j);

    const PlanResult bounded = planWaypoints(
        poses, makeLimits(v, a, j), ZuegigOptions().withLowerBound(lower).withUpperBound(upper));
    check(bounded, poses, v, a, j);
    const Vector times = Vector::LinSpaced(500, 0.0, bounded.trajectory->duration());
    for (const Vector& q : bounded.trajectory->eval(times)) {
      EXPECT_GE((q - lower).minCoeff(), -1e-6);
      EXPECT_LE((q - upper).maxCoeff(), 1e-6);
    }
  }
}

TEST(Zuegig, DurationScalesWithLimits) {
  // Scaling the velocity, acceleration and jerk limits by k, k^2 and k^3 stretches the time by
  // 1/k. With fixed thresholds in seconds, k = 0.1 was 1.6% longer and k = 1000 failed.
  const Vectors poses = {
      (Vector(5) << -0.5297580334, -0.1180643773, 0.7299506988, -0.4936709999, -0.00739126441)
          .finished(),
      (Vector(5) << -0.3253386985, 0.552104531, 0.3396922777, -0.466011799, -1.075958639)
          .finished(),
      (Vector(5) << -0.2485876715, 1.221304079, 1.460090609, -0.9391240973, -0.5739162342)
          .finished(),
      (Vector(5) << -1.348667126, -0.4305043035, 0.8703130541, -0.8814499412, 0.7799985254)
          .finished()};
  const Vector v = (Vector(5) << 1.91, 2.63, 1.44, 1.5, 2.64).finished();
  const Vector a = (Vector(5) << 7.86, 3.49, 4.2, 6.06, 6.55).finished();
  const Vector j = (Vector(5) << 72.2, 97.9, 61.7, 45.3, 98.1).finished();
  const PlanResult base = planWaypoints(poses, makeLimits(v, a, j));
  check(base, poses, v, a, j);
  for (const double k : {1e-6, 1e-3, 0.00333, 0.1, 0.5, 2.0, 30.0, 1e3}) {
    const PlanResult scaled = planWaypoints(poses, makeLimits(k * v, k * k * a, k * k * k * j));
    ASSERT_TRUE(scaled.ok()) << scaled.data.message;
    EXPECT_NEAR(scaled.trajectory->duration() * k / base.trajectory->duration(), 1.0, 1e-4)
        << "k=" << k;
  }
}

TEST(Zuegig, DurationDoesNotDependOnTheUnitOfLength) {
  // With fixed thresholds in the unit of the positions, motions a thousand times smaller were up to
  // 1.5 times as long, and some of those ten thousand times smaller failed.
  std::mt19937 rng(4);
  std::uniform_real_distribution<double> uniform(0, 1);
  for (int i = 0; i < 20; ++i) {
    const Eigen::Index n = 2 + i % 3;
    const auto random = [&](double lo, double hi) -> Vector {
      return Vector::NullaryExpr(n, [&](Eigen::Index) { return lo + (hi - lo) * uniform(rng); });
    };
    Vectors poses;
    for (int k = 0; k < 4 + i % 4; ++k) poses.push_back(random(-1, 1));
    const Vector v = random(1, 3), a = random(3, 12), j = random(20, 120), far = random(-10, 10);
    ZuegigOptions options;
    if (i % 4 == 3) options.max_path_deviation = 0.1;
    const PlanResult base = planWaypoints(poses, makeLimits(v, a, j), options);
    ASSERT_TRUE(base.ok()) << base.data.message;
    for (const double k : {1e-6, 1e-4, 1e-3, 0.03, 1e3, 1e6})
      for (const bool moved : {false, true}) {
        Vectors scaled;
        for (const Vector& q : poses) scaled.push_back(k * q + (moved ? 1.0 : 0.0) * far);
        ZuegigOptions o = options;
        o.max_path_deviation *= k;
        const PlanResult result = planWaypoints(scaled, makeLimits(k * v, k * a, k * j), o);
        ASSERT_TRUE(result.ok()) << result.data.message;
        // Rounding changes the problem slightly, in particular the moved positions
        EXPECT_NEAR(result.trajectory->duration() / base.trajectory->duration(), 1.0,
                    moved ? 5e-3 : 1e-3)
            << "k=" << k << " moved=" << moved << " i=" << i;
      }
  }
}

TEST(Zuegig, UltraShortScaledTrajectoryPreservesSwitchTimes) {
  const Vectors poses = {
      (Vector(2) << 0.0, 0.0).finished(),
      (Vector(2) << 1.0, 0.5).finished(),
      (Vector(2) << 2.0, 0.0).finished(),
  };
  const Vector v = Vector::Constant(2, 1.0);
  const Vector a = Vector::Constant(2, 2.0);
  const Vector j = Vector::Constant(2, 10.0);
  const double k = 1e14;
  const PlanResult result = planWaypoints(poses, makeLimits(k * v, k * k * a, k * k * k * j));
  ASSERT_TRUE(result.ok()) << result.data.message;
  ASSERT_TRUE(result.trajectory);
  EXPECT_GT(result.trajectory->duration(), 0.0);
  EXPECT_LT(result.trajectory->duration(), 1e-13);
  EXPECT_GT(result.trajectory->times().size(), 3);
  EXPECT_TRUE(result.trajectory->validate());
  for (Eigen::Index i = 0; i < result.trajectory->times().size(); ++i) {
    const double t = result.trajectory->times()[i];
    EXPECT_TRUE(result.trajectory->evalSingle(t, 0).allFinite());
    EXPECT_TRUE(result.trajectory->evalSingle(t, 1).allFinite());
    EXPECT_TRUE(result.trajectory->evalSingle(t, 2).allFinite());
    EXPECT_TRUE(result.trajectory->evalSingle(t, 3).allFinite());
  }
}

TEST(Zuegig, NearCollinearZeroDeviationDoesNotFail) {
  const Vectors poses = {
      (Vector(2) << 0.0, 0.0).finished(),
      (Vector(2) << 1.0, 0.0).finished(),
      (Vector(2) << 2.0, 1e-6).finished(),
  };
  const Vector v = Vector::Constant(2, 2.0);
  const Vector a = Vector::Constant(2, 10.0);
  const Vector j = Vector::Constant(2, 100.0);
  const PlanResult result =
      planWaypoints(poses, makeLimits(v, a, j), ZuegigOptions().withMaxPathDeviation(0.0));
  check(result, poses, v, a, j);
}

TEST(Zuegig, MovingEndWithZeroVelocityAndAsymmetricBraking) {
  // v = 0 with large a != 0 and small jerk requires jerk-based length scaling
  {
    const Vectors poses = {(Vector(1) << 0.0).finished(), (Vector(1) << 1e-4).finished()};
    const Vector v = Vector::Constant(1, 20.0);
    const Vector a = Vector::Constant(1, 10.0);
    const Vector j = Vector::Constant(1, 1.0);
    JointState start;
    start.position = poses.front();
    start.velocity = Vector::Zero(1);
    start.acceleration = Vector::Constant(1, 5.0);
    const PlanResult result = planWaypoints(poses, makeLimits(v, a, j), start, {});
    ASSERT_TRUE(result.ok()) << result.data.message;
    ASSERT_TRUE(result.trajectory->validate());
    EXPECT_TRUE(result.trajectory->evalSingle(0.0, 1).allFinite());
  }
  // Asymmetric braking limits at start and end
  {
    const Vectors poses = {(Vector(1) << 0.0).finished(), (Vector(1) << 1.0).finished()};
    const Vector v_min = Vector::Constant(1, -10.0), v_max = Vector::Constant(1, 10.0);
    const Vector a_min = Vector::Constant(1, -1.0), a_max = Vector::Constant(1, 100.0);
    const Vector j = Vector::Constant(1, 50.0);
    JointState start;
    start.position = poses.front();
    start.velocity = Vector::Constant(1, 5.0);
    start.acceleration = Vector::Zero(1);
    const LinearConstraintPtrs lims{
        std::make_shared<constraint::JointVelocity>(constraint::Limits(v_min, v_max)),
        std::make_shared<constraint::JointAcceleration>(constraint::Limits(a_min, a_max)),
        std::make_shared<constraint::JointJerk>(j),
    };
    const PlanResult result = planWaypoints(poses, lims, start, {});
    ASSERT_TRUE(result.ok()) << result.data.message;
    ASSERT_TRUE(result.trajectory->validate());
    const double T = result.trajectory->duration();
    EXPECT_LT((result.trajectory->evalSingle(T) - poses.back()).norm(), 1e-8);
    EXPECT_TRUE(result.trajectory->evalSingle(0.0, 2).allFinite());
  }
}

TEST(Zuegig, ExtremeLengthAndTimeScaleProducesNoNaN) {
  const Vectors poses = {(Vector(2) << 0.0, 0.0).finished(),
                         (Vector(2) << 1e-20, 2e-20).finished()};
  const Vector v = Vector::Constant(2, 1e80);
  const Vector a = Vector::Constant(2, 1e160);
  const Vector j = Vector::Constant(2, 1e240);
  const PlanResult result = planWaypoints(poses, makeLimits(v, a, j));
  ASSERT_TRUE(result.ok()) << result.data.message;
  ASSERT_TRUE(result.trajectory);
  for (Eigen::Index i = 0; i < result.trajectory->times().size(); ++i) {
    const double t = result.trajectory->times()[i];
    for (int order = 0; order <= 3; ++order)
      EXPECT_TRUE(result.trajectory->evalSingle(t, order).allFinite())
          << "i=" << i << " order=" << order;
  }
}
