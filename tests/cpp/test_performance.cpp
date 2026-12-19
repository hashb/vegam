#include <gtest/gtest.h>

#include <chrono>
#include <random>

#include <vegam/all.hpp>

using namespace vegam;

TEST(Robustness, LongPathLimitEnforcementCost) {
  // A planner path of 200 waypoints joined by lines (7 joints). Its first
  // solve exceeds the limits at corners all along the path; the solves that
  // follow only re-solve near them (local re-solves, see docs/design.md),
  // where re-solving the whole path every time took
  // 4 to 16 times as long as one solve (18 s on another such path). The
  // bound leaves room for slower machines and sanitizers (about 2.1 times
  // in a Release build, 2.5 times under AddressSanitizer).
  const int dof = 7;
  std::minstd_rand g(0);
  Vectors w;
  Vector q = Vector::Zero(dof);
  for (int i = 0; i < 200; ++i) {
    for (int k = 0; k < dof; ++k)
      q[k] += 0.3 * ((g() - g.min()) / static_cast<double>(g.max() - g.min()) - 0.5);
    w.push_back(q);
  }
  auto path = PiecewisePolyPath::blendedWaypoints(w, 0.01);
  const LinearConstraintPtrs constraints = {
      std::make_shared<constraint::JointVelocity>(Vector::Constant(dof, 2)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(dof, 8)),
      std::make_shared<constraint::JointJerk>(Vector::Constant(dof, 100))};
  auto timed = [&](bool enforce) {
    LimitEnforcementOptions options;
    if (!enforce) options.max_iterations = 0;
    PlanOptions algoOptions;
    algoOptions.enforcement = options;
    algorithm::TOPPRA3 algo(path, constraints, algoOptions);
    const auto t0 = std::chrono::steady_clock::now();
    const ReturnCode status = algo.computePathParameterization();
    const auto elapsed = std::chrono::steady_clock::now() - t0;
    EXPECT_EQ(status, ReturnCode::OK);
    if (enforce) EXPECT_TRUE(algo.parameterizationData().limits_satisfied);
    return std::chrono::duration<double>(elapsed).count();
  };
  const double single = timed(false), full = timed(true);
  EXPECT_LE(full, 3.5 * single) << "Single solve took " << single << " s";
}
