// Check selected trajectories on a dense grid independent of the solver's
// samples. Sampled enforcement can still miss violations between checks.
#include <gtest/gtest.h>

#include <vegam/all.hpp>

#include "limit_ratio_helpers.hpp"

#include <random>

#include "algorithm/toppra3_core.hpp"

using namespace vegam;

namespace {

// Uniform values in [0, 1) from the raw output of minstd_rand, which the
// standard specifies (std::uniform_real_distribution is not portable).
struct Portable {
  explicit Portable(unsigned seed) : g(seed) {}
  double operator()() { return (g() - g.min()) / static_cast<double>(g.max() - g.min() + 1.0); }
  std::minstd_rand g;
};

// Largest limit ratio of the constraints over n samples uniform in time,
// with the path position of each sample for position-dependent limits.
double denseLimitRatio(const Parameterizer& traj, const LinearConstraintPtrs& constraints) {
  constexpr int n = 40001;
  const Vector ts = Vector::LinSpaced(n, 0, traj.duration());
  Vectors q, qd, qdd, qddd;
  traj.evalDerivatives(ts, q, qd, qdd, qddd);
  Vector s, sd, sdd, sddd;
  traj.evalPathPosition(ts, s, sd, sdd, sddd);
  double worst = 0;
  for (int i = 0; i < n; ++i)
    for (const LinearConstraintPtr& c : constraints)
      worst = std::max(worst, limitRatio(*c, s[i], q[i], qd[i], qdd[i], qddd[i]));
  return worst;
}

}  // namespace

TEST(LimitGuarantees, RequiresConsistentPhysicalLimitRatiosAcrossSamples) {
  struct PartialCheck : constraint::JointVelocity {
    PartialCheck() : JointVelocity(Vector::Ones(1)) {}
    using constraint::JointVelocity::limitRatios;
    void limitRatios(const Eigen::Ref<const Vector>& s, const Eigen::Ref<const Matrix>&,
                     const Eigen::Ref<const Matrix>&, const Eigen::Ref<const Matrix>&,
                     const Eigen::Ref<const Matrix>&, Matrix& ratios) const override {
      ratios.resize(1, s.size());
      for (Eigen::Index i = 0; i < s.size(); ++i) ratios(0, i) = s[i] < 0.5 ? -1.0 : 9.0;
    }
  };
  const auto path =
      PiecewisePolyPath::cubicSpline({Vector::Zero(1), Vector::Ones(1)}, Vector::LinSpaced(2, 0, 1),
                                     {BoundaryCond::Natural, BoundaryCond::Natural});
  const auto acceleration = std::make_shared<constraint::JointAcceleration>(Vector::Constant(1, 2));
  const auto reference =
      plan(path, {std::make_shared<constraint::JointVelocity>(Vector::Ones(1)), acceleration});
  ASSERT_TRUE(reference.ok());
  const auto speed = std::make_shared<PartialCheck>();
  const auto result = plan(path, {speed, acceleration});
  EXPECT_EQ(result.status(), ReturnCode::ERR_INVALID_INPUT);
  EXPECT_FALSE(result.data.limits_satisfied);
  EXPECT_ANY_THROW(speed->maxLimitRatio(*reference.trajectory));
}

// Limit enforcement that re-solves the whole path every time.
const detail::EnforcementTuning wholePathResolves = [] {
  detail::EnforcementTuning tuning;
  tuning.local_resolve_window = 0;
  return tuning;
}();

TEST(LimitGuarantees, LocalResolvesPreserveLimitsAndDuration) {
  // Blended planner paths, whose limit violations after the first solve
  // are at a few corners: the later solves keep the rest of the profile
  // (EnforcementTuning::local_resolve_window). Their outputs must be
  // within the limits on dense samples, as those of whole-path solves, and
  // last about as long.
  const int dof = 7;
  constexpr int trials = 8;
  int local = 0;
  double sumRelative = 0;
  for (unsigned seed = 1; seed <= trials; ++seed) {
    SCOPED_TRACE(seed);
    Portable rnd(seed);
    Vectors w;
    Vector q = Vector::Zero(dof);
    for (int i = 0; i < 40; ++i) {
      for (int j = 0; j < dof; ++j) q[j] += 0.3 * (rnd() - 0.5);
      w.push_back(q);
    }
    auto path = PiecewisePolyPath::blendedWaypoints(w, 0.01);
    const LinearConstraintPtrs constraints = {
        std::make_shared<constraint::JointVelocity>(Vector::Constant(dof, 2)),
        std::make_shared<constraint::JointAcceleration>(Vector::Constant(dof, 8)),
        std::make_shared<constraint::JointJerk>(Vector::Constant(dof, 100))};
    double duration[2];
    for (int m = 0; m < 2; ++m) {
      SCOPED_TRACE(m);
      algorithm::Toppra3Core algo(path, constraints);
      if (m == 0) algo.setEnforcementTuning(wholePathResolves);
      ASSERT_EQ(algo.computePathParameterization(), ReturnCode::OK);
      EXPECT_TRUE(algo.parameterizationData().limits_satisfied);
      if (m == 0) {
        EXPECT_EQ(algo.localLpSolves(), 0u);
      } else if (algo.localLpSolves() > 0) {
        ++local;
      }
      const ParameterizerPtr traj = algo.makeParameterizer();
      EXPECT_LE(denseLimitRatio(*traj, constraints), 1 + 3e-3);
      duration[m] = traj->duration();
    }
    const double relative = duration[1] / duration[0] - 1;
    EXPECT_LE(relative, 0.01);
    sumRelative += relative;
  }
  EXPECT_GE(local, 4);
  EXPECT_LE(sumRelative / trials, 0.002);
}

TEST(LimitGuarantees, LocalResolvesUseNoMoreProgramsThanWholePath) {
  // Each program of a local re-solve covers part of the path only, so as
  // long as they need no more programs, they cost less. Two ways to need
  // many more: keeping a violation (within the feasibility tolerance) in a
  // fixed part, which no program can remove, and fixing a part that leaves
  // the programs with the actual rows no solution (tight blends on a
  // refined grid), where the elastic programs make slow progress. Both
  // happened on these problems before the local re-solves freed the
  // violated intervals and gave up at once on a program without solution.
  struct Case {
    int dof, waypoints;
    double amplitude, tolerance;
    int intervals;
  };
  const Case cases[] = {{6, 20, 1.5, 1e-3, 0}, {6, 40, 0.3, 1e-4, 0}, {6, 20, 1.5, 1e-4, 0},
                        {7, 7, 1.5, 0, 400},   {7, 13, 1.5, 0, 400},  {6, 11, 1.5, 0, 800}};
  std::size_t programs[2] = {}, localPrograms = 0;
  unsigned seed = 0;
  for (const Case& c : cases) {
    Portable rnd(++seed);
    SCOPED_TRACE(seed);
    Vectors w;
    for (int i = 0; i < c.waypoints; ++i) {
      Vector q(c.dof);
      for (int j = 0; j < c.dof; ++j) q[j] = c.amplitude * (2 * rnd() - 1);
      w.push_back(q);
    }
    GeometricPathPtr path =
        c.tolerance > 0 ? GeometricPathPtr(PiecewisePolyPath::blendedWaypoints(w, c.tolerance))
                        : GeometricPathPtr(PiecewisePolyPath::cubicSpline(
                              w, Vector::LinSpaced(c.waypoints, 0, 1),
                              {BoundaryCond::Clamped, BoundaryCond::Clamped}));
    const LinearConstraintPtrs constraints = {
        std::make_shared<constraint::JointVelocity>(Vector::Constant(c.dof, 2)),
        std::make_shared<constraint::JointAcceleration>(Vector::Constant(c.dof, 8)),
        std::make_shared<constraint::JointJerk>(Vector::Constant(c.dof, 80))};
    std::size_t count[2];
    for (int m = 0; m < 2; ++m) {
      algorithm::Toppra3Core algo(path, constraints);
      if (c.intervals > 0) algo.setIntervals(c.intervals);
      if (m == 0) algo.setEnforcementTuning(wholePathResolves);
      ASSERT_EQ(algo.computePathParameterization(), ReturnCode::OK);
      EXPECT_TRUE(algo.parameterizationData().limits_satisfied);
      count[m] = algo.lpSolves();
      EXPECT_GT(count[m], 0u);
      programs[m] += count[m];
      if (m == 0) {
        EXPECT_EQ(algo.localLpSolves(), 0u);
      } else {
        localPrograms += algo.localLpSolves();
      }
    }
    EXPECT_LE(count[1], count[0] + 2);
  }
  EXPECT_GT(localPrograms, 0u);
  EXPECT_LE(programs[1], programs[0]);
}
