// Constraints and paths are shared between computations running on several
// threads (one constraint list per robot, many motions at once). The
// computations must not interfere: each gives the result it gives alone. Run
// under ThreadSanitizer in CI, this also checks that there is no data race.
#include <gtest/gtest.h>

#include <vegam/all.hpp>

#include "test_options.hpp"

#include <random>
#include <thread>

using namespace vegam;

namespace {

GeometricPathPtr spline(int dof, int nwp, unsigned seed) {
  std::minstd_rand g(seed);
  Vectors w;
  for (int i = 0; i < nwp; ++i) {
    Vector q(dof);
    for (int j = 0; j < dof; ++j)
      q[j] = 2.0 * (g() - g.min()) / static_cast<double>(g.max() - g.min()) - 1;
    w.push_back(q);
  }
  return PiecewisePolyPath::cubicSpline(w, Vector::LinSpaced(nwp, 0, 1),
                                        {BoundaryCond::Clamped, BoundaryCond::Clamped});
}

}  // namespace

TEST(Concurrency, SharedConstraintsMatchSerialResults) {
  const int dof = 3;
  auto dynamics = [](const Vector& q, const Vector& qd, const Vector& qdd) -> Vector {
    return (qdd + 0.3 * qd + 2 * q.array().sin().matrix()).eval();
  };
  // A specific force with gravity: its static part depends on the path
  // (ToolAccelerationNorm::hasStaticPart).
  auto specificForce = [](const Vector& q, const Vector&, const Vector& qdd) -> Vector {
    Vector f = qdd;
    f[2] += 3 * std::cos(q[0]);
    return f;
  };
  // Slower between s = 0.3 and 0.5.
  auto velocity = std::make_shared<constraint::JointVelocity>(
      constraint::Limits(Vector::Constant(dof, 2)).scaled([](value_type s) {
        return s >= 0.3 && s <= 0.5 ? 0.5 : 1.0;
      }));
  const LinearConstraintPtrs shared{
      velocity, std::make_shared<constraint::JointAcceleration>(Vector::Constant(dof, 5)),
      std::make_shared<constraint::JointJerk>(Vector::Constant(dof, 50)),
      std::make_shared<constraint::JointTorque>(dynamics, Vector::Constant(dof, 8)),
      std::make_shared<constraint::ToolAccelerationNorm>(specificForce, 8.0)};
  std::vector<GeometricPathPtr> paths;
  for (unsigned seed = 1; seed <= 4; ++seed) paths.push_back(spline(dof, 4, seed));

  auto solve = [&](const GeometricPathPtr& path) {
    algorithm::TOPPRA3 algo(path, shared, withIntervals(30));
    const ReturnCode rc = algo.computePathParameterization();
    const ParameterizationData& data = algo.parameterizationData();
    return std::make_tuple(rc, rc == ReturnCode::OK ? algo.makeParameterizer()->duration() : 0.0,
                           data.max_limit_ratio, data.path_velocities_squared);
  };
  std::vector<decltype(solve(paths[0]))> serial;
  for (const GeometricPathPtr& p : paths) serial.push_back(solve(p));

  // Every thread runs every path, in a different order.
  const int threads = 4;
  std::vector<std::vector<decltype(solve(paths[0]))>> results(threads);
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; ++t)
    pool.emplace_back([&, t] {
      results[t].resize(paths.size());
      for (std::size_t k = 0; k < paths.size(); ++k) {
        const std::size_t i = (k + t) % paths.size();
        results[t][i] = solve(paths[i]);
      }
    });
  for (std::thread& t : pool) t.join();
  for (int t = 0; t < threads; ++t)
    for (std::size_t i = 0; i < paths.size(); ++i) {
      EXPECT_EQ(std::get<0>(results[t][i]), std::get<0>(serial[i]));
      EXPECT_EQ(std::get<1>(results[t][i]), std::get<1>(serial[i]));
      EXPECT_EQ(std::get<2>(results[t][i]), std::get<2>(serial[i]));
      EXPECT_EQ(std::get<3>(results[t][i]), std::get<3>(serial[i]));
    }
  for (const auto& r : serial) EXPECT_EQ(std::get<0>(r), ReturnCode::OK);
}

TEST(Concurrency, PiecewisePolyPathCopiesAreReadableConcurrently) {
  const auto original = std::dynamic_pointer_cast<PiecewisePolyPath>(spline(6, 12, 99));
  ASSERT_NE(original, nullptr);
  PiecewisePolyPath copied(*original);
  PiecewisePolyPath moved(std::move(copied));
  PiecewisePolyPath assigned = *original;
  assigned = moved;

  const int threads = 4;
  std::vector<std::size_t> counts(threads, 0);
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; ++t)
    pool.emplace_back([&, t] {
      std::size_t segments = 0;
      for (std::size_t i = 0; i < assigned.numSegments(); ++i)
        segments += assigned.segmentCoefficients(i).allFinite() ? 1 : 0;
      counts[static_cast<std::size_t>(t)] = segments;
    });
  for (std::thread& t : pool) t.join();
  for (int t = 0; t < threads; ++t) EXPECT_EQ(counts[static_cast<std::size_t>(t)], 11u);
  EXPECT_EQ(assigned.numSegments(), original->numSegments());
  for (std::size_t i = 0; i < original->numSegments(); ++i)
    EXPECT_EQ(assigned.segmentCoefficients(i), original->segmentCoefficients(i));
}
