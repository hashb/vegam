#include <gtest/gtest.h>
#include <vegam/all.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

using namespace vegam;
using algorithm::WaypointSolver;

namespace {
void check(const algorithm::WaypointResult& result, const Vectors& poses, const Vector& v,
           const Vector& a, const Vector& j) {
  const auto& traj = *result.trajectory;
  ASSERT_TRUE(traj.validate());
  ASSERT_EQ(result.waypoint_times.size(), static_cast<Eigen::Index>(poses.size()));
  EXPECT_EQ(result.waypoint_times[0], 0);
  EXPECT_NEAR(result.waypoint_times[poses.size() - 1], traj.duration(), 1e-12 * traj.duration());
  for (size_t i = 0; i < poses.size(); ++i) {
    const double t = result.waypoint_times[i];
    if (i && poses[i] != poses[i - 1]) EXPECT_GT(t, result.waypoint_times[i - 1]);
    EXPECT_LT((traj.evalSingle(t) - poses[i]).norm(), 1e-9);
  }
  for (double t : {0., traj.duration()}) {
    EXPECT_LT(traj.evalSingle(t, 1).norm(), 1e-9);
    EXPECT_LT(traj.evalSingle(t, 2).norm(), 1e-8);
  }
  // Independently check the polynomial returned to callers, including interior
  // speed extrema where acceleration changes sign.
  auto path = std::dynamic_pointer_cast<PiecewisePolyPath>(traj.geometricPath());
  ASSERT_TRUE(path);
  ASSERT_EQ(path->degree(), 3);
  for (Eigen::Index i = 0; i + 1 < traj.times().size(); ++i) {
    const double t = traj.times()[i], end = traj.times()[i + 1], h = end - t;
    const Vector q0 = traj.evalSingle(t), v0 = traj.evalSingle(t, 1), a0 = traj.evalSingle(t, 2),
                 jerk = traj.evalSingle(t, 3);
    EXPECT_LT((q0 + h * (v0 + h * (a0 / 2 + h * jerk / 6)) - traj.evalSingle(end)).norm(), 1e-9);
    EXPECT_LT((v0 + h * (a0 + h * jerk / 2) - traj.evalSingle(end, 1)).norm(), 1e-8);
    EXPECT_LT((a0 + h * jerk - traj.evalSingle(end, 2)).norm(), 1e-7);
    for (Eigen::Index d = 0; d < v.size(); ++d) {
      EXPECT_LE(std::abs(jerk[d]), j[d] * 1.0000001);
      EXPECT_LE(std::max(std::abs(a0[d]), std::abs(a0[d] + h * jerk[d])), a[d] * 1.0000001);
      double root = jerk[d] == 0 ? 0 : std::clamp(-a0[d] / jerk[d], 0., h);
      for (double u : {0., root, h})
        EXPECT_LE(std::abs(v0[d] + u * (a0[d] + u * jerk[d] / 2)), v[d] * 1.0000001);
    }
  }
}
}  // namespace

TEST(WaypointSolver, PassesExactPosesWithContinuousAcceleration) {
  using Point = Eigen::Vector3d;
  Vectors poses{Point(0, 0, 2), Point(0.15, -0.1, 2), Point(1.2, 0.5, 2), Point(0.8, -0.4, 2),
                Point(-0.1, 0, 2)};
  const Point v(2, 1, 3), a(4, 8, 5), j(40, 35, 50);
  auto result = WaypointSolver().solve(poses, v, a, j);
  check(result, poses, v, a, j);
  EXPECT_GT(result.trajectory->evalSingle(result.waypoint_times[1], 1).norm(), 0.1);
  for (double t : result.trajectory->times()) {
    EXPECT_EQ(result.trajectory->evalSingle(t)[2], 2);
    EXPECT_EQ(result.trajectory->evalSingle(t, 3)[2], 0);
  }
}

TEST(WaypointSolver, DuplicateAndStationaryPoses) {
  Vector p = Vector::Zero(2), q = Vector::Ones(2), r = -q;
  Vectors poses{p, p, q, q, r, r};
  auto result = WaypointSolver().solve(poses, q, 3 * q, 12 * q);
  check(result, poses, q, 3 * q, 12 * q);
  for (int i : {0, 2, 4}) EXPECT_EQ(result.waypoint_times[i], result.waypoint_times[i + 1]);
  result = WaypointSolver().solve({q, q, q}, q, q, q);
  EXPECT_EQ(result.trajectory->duration(), 0);
  EXPECT_TRUE(result.waypoint_times.isZero());
  EXPECT_EQ(result.trajectory->evalSingle(0), q);
}

TEST(WaypointSolver, JerkLimitedRestToRestAndSmoothingBudget) {
  algorithm::WaypointOptions settings;
  settings.spans_per_section = 4;
  settings.time_tolerance = 1e-4;
  settings.smoothing = 0;
  Vector unit = Vector::Ones(1);
  Vectors poses{0 * unit, unit};
  // Four equal spans with jerk +4,-4,-4,+4 cover one unit in two seconds.
  auto result = WaypointSolver(settings).solve(poses, 2 * unit, 3 * unit, 4 * unit);
  check(result, poses, 2 * unit, 3 * unit, 4 * unit);
  EXPECT_NEAR(result.trajectory->duration(), 2, 3e-4);
  settings.smoothing = 0.05;
  auto smooth = WaypointSolver(settings).solve(poses, 2 * unit, 3 * unit, 4 * unit);
  EXPECT_NEAR(smooth.trajectory->duration(), 2.1, 4e-4);
  EXPECT_LT(smooth.trajectory->evalSingle(0, 3)[0], result.trajectory->evalSingle(0, 3)[0]);
}

TEST(WaypointSolver, SixAxisExample) {
  Vectors poses;
  for (int i = 0; i < 6; ++i) {
    Vector p(6);
    for (int d = 0; d < 6; ++d) p[d] = std::sin(0.7 * i + 0.4 * d) * (1 + 0.1 * d);
    poses.push_back(p);
  }
  const Vector v = Vector::Constant(6, 2), a = Vector::Constant(6, 5), j = Vector::Constant(6, 30);
  check(WaypointSolver().solve(poses, v, a, j), poses, v, a, j);
}

TEST(WaypointSolver, ShortInitialSection) {
  using Point = Eigen::Vector2d;
  Vectors poses{Point(1, -1), Point(1.000005, -1.000004), Point(0.4, 0.5), Point(0.6, -0.7)};
  const Point v(2, 3), a(4, 8), j(30, 45);
  check(WaypointSolver().solve(poses, v, a, j), poses, v, a, j);
}

TEST(WaypointSolver, RejectsInvalidInputs) {
  const Vector one = Vector::Ones(2), zero = Vector::Zero(2);
  const WaypointSolver solver;
  EXPECT_THROW(solver.solve({one}, one, one, one), std::invalid_argument);
  EXPECT_THROW(solver.solve({one, Vector::Zero(1)}, one, one, one), std::invalid_argument);
  EXPECT_THROW(solver.solve({one, zero}, one, zero, one), std::invalid_argument);
  EXPECT_THROW(solver.solve({one, zero}, one, one, Vector::Ones(1)), std::invalid_argument);
  EXPECT_THROW(solver.solve({one, infty * one}, one, one, one), std::invalid_argument);
  EXPECT_THROW(solver.solve({one, zero}, infty * one, one, one), std::invalid_argument);
  EXPECT_THROW(WaypointSolver({3, 0.01, 0}), std::invalid_argument);
  EXPECT_THROW(WaypointSolver({4, 0, 0}), std::invalid_argument);
  EXPECT_THROW(WaypointSolver({4, 0.01, -0.1}), std::invalid_argument);
}
