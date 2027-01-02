// Check selected trajectories on a dense grid independent of the solver's
// samples. Sampled enforcement can still miss violations between checks.
#include <gtest/gtest.h>

#include <vegam/all.hpp>

#include "limit_ratio_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <random>

#include "algorithm/output_samples.hpp"
#include "algorithm/toppra3_core.hpp"
#include "algorithm/toppra_core.hpp"

using namespace vegam;

namespace {

// Uniform values in [0, 1) from the raw output of minstd_rand, which the
// standard specifies (std::uniform_real_distribution is not portable).
struct Portable {
  explicit Portable(unsigned seed) : g(seed) {}
  double operator()() { return (g() - g.min()) / static_cast<double>(g.max() - g.min() + 1.0); }
  std::minstd_rand g;
};

// Waypoints in [-1, 1] that are the same on every platform (matches test_robustness.cpp).
Vectors portableWaypoints(int dof, int nwp, unsigned seed) {
  std::minstd_rand generator(seed);
  Vectors w;
  for (int i = 0; i < nwp; ++i) {
    Vector q(dof);
    for (int j = 0; j < dof; ++j)
      q[j] = 2.0 * (generator() - generator.min()) /
                 static_cast<double>(generator.max() - generator.min()) -
             1;
    w.push_back(q);
  }
  return w;
}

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
        EXPECT_EQ(algo.localIpmSolves(), 0u);
      } else if (algo.localIpmSolves() > 0) {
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
      count[m] = algo.ipmSolves();
      EXPECT_GT(count[m], 0u);
      programs[m] += count[m];
      if (m == 0) {
        EXPECT_EQ(algo.localIpmSolves(), 0u);
      } else {
        localPrograms += algo.localIpmSolves();
      }
    }
    EXPECT_LE(count[1], count[0] + 2);
  }
  EXPECT_GT(localPrograms, 0u);
  EXPECT_LE(programs[1], programs[0]);
}

TEST(LimitGuarantees, TighterLimitsNeverShortenMotion) {
  constexpr int kTrials = 20;
  for (int i = 0; i < kTrials; ++i) {
    SCOPED_TRACE(i);
    const unsigned seed = static_cast<unsigned>(1001 + i);
    Portable rnd(seed);
    const int dof = 3 + static_cast<int>(rnd() * 5.0);
    const int nwp = 4 + static_cast<int>(rnd() * 7.0);
    const bool useToppra3 = (i % 2 == 1);
    const Vectors w = portableWaypoints(dof, nwp, seed + 5000u);
    const auto path =
        PiecewisePolyPath::cubicSpline(w, {}, {BoundaryCond::Clamped, BoundaryCond::Clamped});
    Vector vmax(dof), amax(dof), jmax(dof);
    for (int j = 0; j < dof; ++j) {
      vmax[j] = 1.5 + 2.0 * rnd();
      amax[j] = 4.0 + 8.0 * rnd();
      jmax[j] = 30.0 + 90.0 * rnd();
    }
    LinearConstraintPtrs base = {std::make_shared<constraint::JointVelocity>(vmax),
                                 std::make_shared<constraint::JointAcceleration>(amax)};
    LinearConstraintPtrs tight = {std::make_shared<constraint::JointVelocity>(0.99 * vmax),
                                  std::make_shared<constraint::JointAcceleration>(0.99 * amax)};
    if (useToppra3) {
      base.push_back(std::make_shared<constraint::JointJerk>(jmax));
      tight.push_back(std::make_shared<constraint::JointJerk>(0.99 * jmax));
    }
    PlanOptions opts = fastPlanOptions();
    opts.algorithm = useToppra3 ? PlanOptions::Algorithm::TOPPRA3 : PlanOptions::Algorithm::TOPPRA;
    const PlanResult rBase = plan(path, base, opts);
    ASSERT_TRUE(rBase.ok() && rBase.trajectory) << rBase.data.message;
    const PlanResult rTight = plan(path, tight, opts);
    ASSERT_TRUE(rTight.ok() && rTight.trajectory) << rTight.data.message;
    EXPECT_GE(rTight.trajectory->duration(), rBase.trajectory->duration() * (1.0 - 5e-3));
  }
}

TEST(LimitGuarantees, Toppra3NeverFasterThanToppra) {
  constexpr int kTrials = 20;
  for (int i = 0; i < kTrials; ++i) {
    SCOPED_TRACE(i);
    const unsigned seed = static_cast<unsigned>(2001 + i);
    Portable rnd(seed);
    const int dof = 3 + static_cast<int>(rnd() * 5.0);
    const int nwp = 4 + static_cast<int>(rnd() * 7.0);
    const Vectors w = portableWaypoints(dof, nwp, seed + 5000u);
    const GeometricPathPtr path =
        (i % 2 == 1) ? GeometricPathPtr(PiecewisePolyPath::blendedWaypoints(w, 0.05))
                     : GeometricPathPtr(PiecewisePolyPath::cubicSpline(
                           w, {}, {BoundaryCond::Clamped, BoundaryCond::Clamped}));
    Vector vmax(dof), amax(dof), jmax(dof);
    for (int j = 0; j < dof; ++j) {
      vmax[j] = 1.2 + 2.3 * rnd();
      amax[j] = 3.0 + 9.0 * rnd();
      jmax[j] = 20.0 + 130.0 * rnd();
    }
    LinearConstraintPtrs lims2 = {std::make_shared<constraint::JointVelocity>(vmax),
                                  std::make_shared<constraint::JointAcceleration>(amax)};
    LinearConstraintPtrs lims3 = lims2;
    lims3.push_back(std::make_shared<constraint::JointJerk>(jmax));
    PlanOptions opts2 = fastPlanOptions();
    opts2.algorithm = PlanOptions::Algorithm::TOPPRA;
    PlanOptions opts3 = fastPlanOptions();
    opts3.algorithm = PlanOptions::Algorithm::TOPPRA3;
    const PlanResult r2 = plan(path, lims2, opts2);
    ASSERT_TRUE(r2.ok() && r2.trajectory) << r2.data.message;
    const PlanResult r3 = plan(path, lims3, opts3);
    ASSERT_TRUE(r3.ok() && r3.trajectory) << r3.data.message;
    EXPECT_GE(r3.trajectory->duration(), r2.trajectory->duration() * (1.0 - 5e-3));
  }
}

TEST(LimitGuarantees, TimeAtPathPositionRoundTrips) {
  constexpr int kTrials = 20;
  for (int i = 0; i < kTrials; ++i) {
    SCOPED_TRACE(i);
    const unsigned seed = static_cast<unsigned>(3001 + i);
    Portable rnd(seed);
    const int dof = 3 + static_cast<int>(rnd() * 5.0);
    const int nwp = 4 + static_cast<int>(rnd() * 7.0);
    const bool useBlend = (i % 2 == 1);
    const bool useToppra3 = ((i / 2) % 2 == 1);
    const Vectors w = portableWaypoints(dof, nwp, seed + 5000u);
    const GeometricPathPtr path =
        useBlend ? GeometricPathPtr(PiecewisePolyPath::blendedWaypoints(w, 0.05))
                 : GeometricPathPtr(PiecewisePolyPath::cubicSpline(
                       w, {}, {BoundaryCond::Clamped, BoundaryCond::Clamped}));
    Vector vmax(dof), amax(dof), jmax(dof);
    for (int j = 0; j < dof; ++j) {
      vmax[j] = 1.5 + 2.0 * rnd();
      amax[j] = 4.0 + 8.0 * rnd();
      jmax[j] = 30.0 + 90.0 * rnd();
    }
    LinearConstraintPtrs lims = {std::make_shared<constraint::JointVelocity>(vmax),
                                 std::make_shared<constraint::JointAcceleration>(amax)};
    if (useToppra3) lims.push_back(std::make_shared<constraint::JointJerk>(jmax));
    PlanOptions opts = fastPlanOptions();
    opts.algorithm = useToppra3 ? PlanOptions::Algorithm::TOPPRA3 : PlanOptions::Algorithm::TOPPRA;
    const PlanResult r = plan(path, lims, opts);
    ASSERT_TRUE(r.ok() && r.trajectory) << r.data.message;

    const auto& traj = *r.trajectory;
    const double T = traj.duration();
    const Bound iv = path->pathInterval();
    const double s0 = iv[0], L = iv[1] - iv[0];
    ASSERT_GT(L, 0.0);
    const double tol = std::max(1e-4 * L, 1e-6);
    for (int k = 1; k <= 6; ++k) {
      const double s = s0 + (L * k) / 7.0;
      const double t = traj.timeAtPathPosition(s);
      ASSERT_TRUE(std::isfinite(t));
      EXPECT_GE(t, -1e-9);
      EXPECT_LE(t, T + 1e-9);
      double sRt = 0.0, sd = 0.0, sdd = 0.0, sddd = 0.0;
      traj.evalPathPositionSingle(std::clamp(t, 0.0, T), sRt, sd, sdd, sddd);
      EXPECT_LE(std::abs(sRt - s), tol);
    }
  }
}

TEST(LimitGuarantees, IncrementalEnforcementSkipsUnchangedIntervals) {
  struct CountingAcc : constraint::JointAcceleration {
    explicit CountingAcc(const Vector& lim) : JointAcceleration(lim) {}
    using JointAcceleration::limitRatios;
    void limitRatios(const Eigen::Ref<const Vector>& s, const Eigen::Ref<const Matrix>& q,
                     const Eigen::Ref<const Matrix>& qd, const Eigen::Ref<const Matrix>& qdd,
                     const Eigen::Ref<const Matrix>& qddd, Matrix& ratios) const override {
      totalSamples += s.size();
      JointAcceleration::limitRatios(s, q, qd, qdd, qddd, ratios);
    }
    mutable Eigen::Index totalSamples = 0;
  };

  const Vectors w = portableWaypoints(6, 7, 9001u);
  const GeometricPathPtr path = PiecewisePolyPath::blendedWaypoints(w, 0.08);
  const Vector vmax = Vector::Constant(6, 2.0);
  const Vector amax = Vector::Constant(6, 6.0);
  const Vector jmax = Vector::Constant(6, 60.0);

  // TOPPRA (ConstAccel) multi-iteration solve skips unchanged clean intervals.
  PlanOptions opt1 = fastPlanOptions();
  opt1.algorithm = PlanOptions::Algorithm::TOPPRA;
  opt1.intervals = 200;
  opt1.enforcement.grid_refinements = 0;
  auto acc1Once = std::make_shared<CountingAcc>(amax);
  PlanOptions opt1Once = opt1;
  opt1Once.enforcement.max_iterations = 1;
  algorithm::ToppraCore algo1Once(path,
                                  {std::make_shared<constraint::JointVelocity>(vmax), acc1Once});
  algo1Once.configure(opt1Once);
  ASSERT_EQ(algo1Once.computePathParameterization(), ReturnCode::OK);
  const Eigen::Index firstPass1 = acc1Once->totalSamples;

  auto acc1 = std::make_shared<CountingAcc>(amax);
  algorithm::ToppraCore algo1(path, {std::make_shared<constraint::JointVelocity>(vmax), acc1});
  algo1.configure(opt1);
  ASSERT_EQ(algo1.computePathParameterization(), ReturnCode::OK);
  const int solves1 = algo1.enforcementSolves();
  ASSERT_GT(solves1, 1);
  // Incremental passes skip unchanged clean intervals and evaluate strictly fewer samples than
  // repeating the first pass on every enforcement solve.
  EXPECT_LT(acc1->totalSamples, firstPass1 * solves1);
  const auto traj1 = algo1.makeParameterizer();
  EXPECT_LE(denseLimitRatio(*traj1, {std::make_shared<constraint::JointVelocity>(vmax), acc1}),
            1.0 + 2e-3);

  // TOPPRA3 (QuinticSpline) multi-iteration solve skips unchanged clean intervals.
  auto acc2 = std::make_shared<CountingAcc>(amax);
  PlanOptions opt2 = fastPlanOptions();
  opt2.algorithm = PlanOptions::Algorithm::TOPPRA3;
  opt2.intervals = 60;
  opt2.enforcement.grid_refinements = 0;
  algorithm::Toppra3Core algo2(path, {std::make_shared<constraint::JointVelocity>(vmax), acc2,
                                      std::make_shared<constraint::JointJerk>(jmax)});
  algo2.configure(opt2);
  ASSERT_EQ(algo2.computePathParameterization(), ReturnCode::OK);
  const int solves2 = algo2.enforcementSolves();
  const Eigen::Index acc2Samples = acc2->totalSamples;
  const auto traj2 = algo2.makeParameterizer();
  if (solves2 > 1) {
    const Vector& times2 = traj2->times();
    const Eigen::Index N2 = times2.size() - 1;
    const int effM2 = std::max(16, opt2.enforcement.samples_per_segment);
    const value_type mean_dt2 = times2[N2] / (N2 * effM2);
    Eigen::Index fullPass2 = 0;
    for (Eigen::Index k = 0; k < N2; ++k) {
      const int Mk = std::max<int>(
          effM2, static_cast<int>(std::min<value_type>(
                     64.0 * effM2, std::ceil((times2[k + 1] - times2[k]) / mean_dt2))));
      fullPass2 += Mk + 1;
    }
    EXPECT_LT(acc2Samples, fullPass2 * solves2);
  }
  EXPECT_LE(denseLimitRatio(*traj2, {std::make_shared<constraint::JointVelocity>(vmax), acc2,
                                     std::make_shared<constraint::JointJerk>(jmax)}),
            1.0 + 2e-3);
}

TEST(LimitGuarantees, IncrementalCheckReevaluatesWhenSubdivisionCountShrinks) {
  // When later enforcement passes lengthen total duration, mean_dt grows and an unchanged
  // interval can drop to a smaller subdivision count Mk with shifted interior sample locations.
  // Skipping it hides a violation near a slow-zone edge until applyTargetDuration() runs a full
  // check and falsely rejects the plan with ERR_LIMITS_NOT_SATISFIED.
  Vectors wps(3, Vector(6));
  wps[0] << -0.8, -1.0, 0.5, 0.8, -0.5, 0.5;
  wps[1] << 0.5, 0.3, 0.6, -0.6, -0.4, -1.1;
  wps[2] << -0.7, 0.5, 0.6, 0.5, 0.9, -0.5;
  const auto path = PiecewisePolyPath::blendedWaypoints(wps, 0.08);
  const Bound interval = path->pathInterval();
  const value_type start = interval[0], span = interval[1] - interval[0];
  auto slowZone = [start, span](value_type s) -> value_type {
    const value_type u = (s - start) / span;
    return (0.14 < u && u < 0.22) ? 0.5 : 1.0;
  };
  Vector vlim(6), alim(6);
  vlim << 2.1, 1.9, 1.8, 1.5, 2.9, 2.4;
  alim << 8.0, 8.0, 4.0, 9.0, 7.0, 7.0;
  const LinearConstraintPtrs cs{
      std::make_shared<constraint::JointVelocity>(constraint::Limits(vlim).scaled(slowZone)),
      std::make_shared<constraint::JointAcceleration>(constraint::Limits(alim).scaled(slowZone)),
  };
  PlanOptions opt = fastPlanOptions();
  opt.cycle_time = 0.001;
  const PlanResult res = plan(path, cs, opt);
  ASSERT_TRUE(res.ok()) << res.data.message;
  EXPECT_LE(res.data.max_limit_ratio.value_or(0.0), 1.0 + 1e-3);
}

TEST(LimitGuarantees, AdaptiveSamplingReducesSamplesWithoutViolations) {
  struct CountingAcc : constraint::JointAcceleration {
    explicit CountingAcc(const Vector& lim) : JointAcceleration(lim) {}
    using JointAcceleration::limitRatios;
    void limitRatios(const Eigen::Ref<const Vector>& s, const Eigen::Ref<const Matrix>& q,
                     const Eigen::Ref<const Matrix>& qd, const Eigen::Ref<const Matrix>& qdd,
                     const Eigen::Ref<const Matrix>& qddd, Matrix& ratios) const override {
      totalSamples += s.size();
      JointAcceleration::limitRatios(s, q, qd, qdd, qddd, ratios);
    }
    mutable Eigen::Index totalSamples = 0;
  };

  const Vectors w = portableWaypoints(6, 5, 4242u);
  const GeometricPathPtr path =
      PiecewisePolyPath::cubicSpline(w, {}, {BoundaryCond::Clamped, BoundaryCond::Clamped});
  const Vector vmax = Vector::Constant(6, 1.0);
  const Vector amax = Vector::Constant(6, 5.0);
  auto acc = std::make_shared<CountingAcc>(amax);
  PlanOptions opt = fastPlanOptions();
  opt.algorithm = PlanOptions::Algorithm::TOPPRA;
  opt.intervals = 400;
  opt.enforcement.samples_per_segment = 4;
  opt.enforcement.grid_refinements = 0;
  algorithm::ToppraCore algo(path, {std::make_shared<constraint::JointVelocity>(vmax), acc});
  algo.configure(opt);
  ASSERT_EQ(algo.computePathParameterization(), ReturnCode::OK);
  const auto traj = algo.makeParameterizer();
  EXPECT_LE(denseLimitRatio(*traj, {std::make_shared<constraint::JointVelocity>(vmax), acc}),
            1.0 + 2e-3);

  // Custom smooth GeometricPath with high-frequency interior curvature must NOT be skipped
  // by coarse 3-point probing (would miss >5x acceleration violations).
  struct WavyCustomPath : GeometricPath {
    WavyCustomPath() : GeometricPath(1, 1) {}
    Bound pathInterval() const override { return Bound(0.0, 1.0); }
    Vector evalSingle(value_type s, int order) const override {
      constexpr double kW = 2.0 * 3.14159265358979323846 * 40.0;
      constexpr double kAmp = 5e-4;
      Vector v(1);
      if (order == 0)
        v[0] = s + kAmp * std::sin(kW * s);
      else if (order == 1)
        v[0] = 1.0 + kAmp * kW * std::cos(kW * s);
      else if (order == 2)
        v[0] = -kAmp * kW * kW * std::sin(kW * s);
      else
        v[0] = -kAmp * kW * kW * kW * std::cos(kW * s);
      return v;
    }
  };
  auto wavy = std::make_shared<WavyCustomPath>();
  const LinearConstraintPtrs wavyCs{
      std::make_shared<constraint::JointVelocity>(Vector::Constant(1, 1.0)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(1, 5.0))};
  PlanOptions optWavy = fastPlanOptions();
  optWavy.intervals = 40;
  const PlanResult wavyRes = plan(wavy, wavyCs, optWavy);
  ASSERT_TRUE(wavyRes.ok());
  EXPECT_LE(denseLimitRatio(*wavyRes.trajectory, wavyCs), 1.0 + 2e-3);

  // Short-blend path with default samples_per_segment = 4 must keep full blend resolution.
  Vectors corner(3);
  corner[0] = (Vector(2) << 0.0, 0.0).finished();
  corner[1] = (Vector(2) << 1.0, 0.0).finished();
  corner[2] = (Vector(2) << 1.0, 1.0).finished();
  const auto blended = PiecewisePolyPath::blendedWaypoints(corner, 0.02);
  const LinearConstraintPtrs blendCs{
      std::make_shared<constraint::JointVelocity>(Vector::Constant(2, 2.0)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(2, 5.0))};
  PlanOptions optBlend = fastPlanOptions();
  optBlend.intervals = 40;
  const PlanResult blendRes = plan(blended, blendCs, optBlend);
  ASSERT_TRUE(blendRes.ok());
  EXPECT_LE(denseLimitRatio(*blendRes.trajectory, blendCs), 1.0 + 2e-3);

  // Path-varying slow zone wider than 2 * delta (0.5% of path) must be enforced even on a
  // coarse 10-interval grid (delta = 0.25% resolution rule).
  Vectors lineW(2);
  lineW[0] = Vector::Zero(1);
  lineW[1] = Vector::Ones(1);
  const auto line = PiecewisePolyPath::cubicSpline(lineW, Vector::LinSpaced(2, 0.0, 1.0));
  auto zoneScale = [](value_type s) { return (s > 0.52 && s < 0.53) ? 0.25 : 1.0; };
  auto slowVel = std::make_shared<constraint::JointVelocity>(
      constraint::Limits(Vector::Constant(1, 1.0)).scaled(zoneScale));
  auto lineAcc = std::make_shared<constraint::JointAcceleration>(Vector::Constant(1, 20.0));
  PlanOptions optCoarse = fastPlanOptions();
  optCoarse.intervals = 10;
  const PlanResult coarseRes = plan(line, {slowVel, lineAcc}, optCoarse);
  ASSERT_TRUE(coarseRes.ok());
  // Check well inside the 1% zone (0.0025 margin from each step edge): speed must be <= 0.25.
  const value_type tMid = coarseRes.trajectory->timeAtPathPosition(0.525);
  EXPECT_LE(coarseRes.trajectory->evalSingle(tMid, 1).cwiseAbs().maxCoeff(), 0.25 * (1.0 + 2e-3));
}

TEST(LimitGuarantees, AdaptiveSamplingRefinesSignReversalsAndExcludesNonlinearConstraints) {
  // 1. Sign reversals inside a spline interval must trigger coarse refinement rather than
  // appearing concave-up in unsigned limit ratios (101-point noisy sinusoid, intervals=100).
  {
    Portable prng(46u);
    Vector amp(6), phase(6);
    for (int j = 0; j < 6; ++j) {
      amp[j] = 0.2 + 0.4 * prng();
      phase[j] = -3.0 + 6.0 * prng();
    }
    const Vector t = Vector::LinSpaced(101, 0.0, 10.0);
    Vectors wps(101, Vector(6));
    for (int i = 0; i < 101; ++i) {
      for (int j = 0; j < 6; ++j) {
        const value_type noise = 0.01 * (2.0 * prng() - 1.0);
        wps[i][j] =
            amp[j] * std::sin(2.0 * 3.14159265358979323846 * t[i] / 10.0 + phase[j]) + noise;
      }
    }
    const auto path = PiecewisePolyPath::cubicSpline(wps, t);
    Vector alim(6);
    alim << 8.0, 8.0, 8.0, 12.0, 12.0, 12.0;
    const LinearConstraintPtrs cs{
        std::make_shared<constraint::JointVelocity>(Vector::Constant(6, 3.14)),
        std::make_shared<constraint::JointAcceleration>(alim),
    };
    PlanOptions opt = fastPlanOptions();
    opt.intervals = 100;
    const PlanResult res = plan(path, cs, opt);
    ASSERT_TRUE(res.ok());
    EXPECT_LE(denseLimitRatio(*res.trajectory, cs), 1.0 + 5e-3);
  }

  // 2. Nonlinear componentwise constraints (ToolVelocity, zero-gravity JointTorque) must stay
  // on full Mk rather than using the 3-point coarse check.
  {
    struct CountingToolVel : constraint::ToolVelocity {
      CountingToolVel(Kinematics fn, const constraint::Limits& lim, Axes axes)
          : ToolVelocity(std::move(fn), lim, std::move(axes)) {}
      using ToolVelocity::limitRatios;
      void limitRatios(const Eigen::Ref<const Vector>& s, const Eigen::Ref<const Matrix>& q,
                       const Eigen::Ref<const Matrix>& qd, const Eigen::Ref<const Matrix>& qdd,
                       const Eigen::Ref<const Matrix>& qddd, Matrix& ratios) const override {
        totalSamples += s.size();
        ToolVelocity::limitRatios(s, q, qd, qdd, qddd, ratios);
      }
      mutable Eigen::Index totalSamples = 0;
    };

    const Vectors w = portableWaypoints(2, 6, 909u);
    const auto path = PiecewisePolyPath::cubicSpline(w);
    auto toolVelFn = [](const Vector& q, const Vector& qd) {
      const value_type s0 = std::sin(q[0]), c0 = std::cos(q[0]);
      const value_type s01 = std::sin(q[0] + q[1]), c01 = std::cos(q[0] + q[1]);
      Vector v(2);
      v[0] = -s0 * qd[0] - s01 * (qd[0] + qd[1]);
      v[1] = c0 * qd[0] + c01 * (qd[0] + qd[1]);
      return v;
    };
    auto tv = std::make_shared<CountingToolVel>(
        toolVelFn, constraint::Limits(Vector::Constant(2, 1.0)), std::vector<Eigen::Index>{0, 1});
    const LinearConstraintPtrs cs{
        std::make_shared<constraint::JointVelocity>(Vector::Constant(2, 3.0)),
        std::make_shared<constraint::JointAcceleration>(Vector::Constant(2, 10.0)),
        tv,
    };
    PlanOptions opt = fastPlanOptions();
    opt.intervals = 60;
    opt.enforcement.grid_refinements = 0;
    algorithm::ToppraCore algo(path, cs);
    algo.configure(opt);
    ASSERT_EQ(algo.computePathParameterization(), ReturnCode::OK);
    // First pass alone must evaluate at least N * (M + 1) samples (no 3-point coarse shortcut).
    const Eigen::Index fullPassMin =
        static_cast<Eigen::Index>(opt.intervals) * (opt.enforcement.samples_per_segment + 1);
    EXPECT_GE(tv->totalSamples, fullPassMin);
    const auto traj = algo.makeParameterizer();
    EXPECT_LE(denseLimitRatio(*traj, cs), 1.0 + 5e-3);
  }
}

TEST(LimitGuarantees, MixedNegativeAndNaNRatiosRejected) {
  const auto path = PiecewisePolyPath::cubicSpline(portableWaypoints(2, 3, 123u));
  auto vel = std::make_shared<constraint::JointVelocity>(Vector::Constant(2, 2.0));
  auto acc = std::make_shared<constraint::JointAcceleration>(Vector::Constant(2, 5.0));

  for (int rows : {2, 3, 6}) {
    struct BadRatiosConstraint : LinearConstraint {
      explicit BadRatiosConstraint(int r) : LinearConstraint(0, 0, true, false, false), rows(r) {}
      int rows;
      void computeParamsImpl(const GeometricPath&, const Vector&, Vectors&, Vectors&, Vectors&,
                             Matrices&, Vectors&, Bounds&, Bounds&) const override {}
      void limitRatios(const Eigen::Ref<const Vector>& s, const Eigen::Ref<const Matrix>&,
                       const Eigen::Ref<const Matrix>&, const Eigen::Ref<const Matrix>&,
                       const Eigen::Ref<const Matrix>&, Matrix& ratios) const override {
        ratios.setZero(rows, s.size());
        if (s.size() > 0) {
          if (rows == 2) {
            ratios(0, 0) = std::numeric_limits<double>::quiet_NaN();
            ratios(1, 0) = -1.0;
          } else {
            ratios(0, 0) = -1.0;
            ratios(1, 0) = std::numeric_limits<double>::quiet_NaN();
            ratios(2, 0) = 0.5;
          }
        }
      }
    };
    PlanOptions opt = fastPlanOptions();
    opt.intervals = 10;
    const PlanResult res = plan(path, {vel, acc, std::make_shared<BadRatiosConstraint>(rows)}, opt);
    EXPECT_EQ(res.status(), ReturnCode::ERR_INVALID_INPUT) << "rows=" << rows;
  }
}

TEST(LimitGuarantees, ExactRatioUpdateInvalidatesIncrementalIntervalCache) {
  const auto path = PiecewisePolyPath::cubicSpline(portableWaypoints(2, 4, 321u));
  const LinearConstraintPtrs cs{
      std::make_shared<constraint::JointVelocity>(Vector::Constant(2, 3.0)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(2, 10.0)),
  };
  PlanOptions opt = fastPlanOptions();
  opt.intervals = 12;
  const PlanResult res = plan(path, cs, opt);
  ASSERT_TRUE(res.ok()) << res.data.message;

  detail::OutputSamples samples;
  samples.beginSolve(cs.size());
  samples.sample(*res.trajectory, res.data.gridpoints, *path, cs, opt.enforcement, nullptr, nullptr,
                 false, false);
  const value_type limit = 1.0 + opt.enforcement.tolerance;
  // Exact re-verification finds a violation on interval 3 and a tighter clean ratio on interval 5.
  const value_type pos3 = 0.5 * (res.data.gridpoints[3] + res.data.gridpoints[4]);
  const value_type pos5 = 0.5 * (res.data.gridpoints[5] + res.data.gridpoints[6]);
  samples.noteExactRatio(1, 3, limit + 3e-4, pos3, limit);
  samples.noteExactRatio(1, 5, limit - 1e-5, pos5, limit);

  // Incremental re-sample of the exact same trajectory must NOT skip interval 3, and must report
  // the updated exact cached ratio for skipped interval 5.
  samples.sample(*res.trajectory, res.data.gridpoints, *path, cs, opt.enforcement, nullptr, nullptr,
                 false, true);
  EXPECT_TRUE(samples.isPartial());
  EXPECT_FALSE(samples.intervalSkipped(3));
  EXPECT_TRUE(samples.intervalSkipped(5));
  EXPECT_NEAR(samples.cachedMaxRatio(1, 5), limit - 1e-5, 1e-12);
  EXPECT_NEAR(samples.cachedWorstPos(1, 5), pos5, 1e-12);
}

TEST(LimitGuarantees, PositiveLowerVelocityBoundTightenedCorrectly) {
  const auto path = PiecewisePolyPath::cubicSpline({Vector::Zero(1), Vector::Ones(1)},
                                                   (Vector(2) << 0.0, 1.0).finished());
  const auto vel = std::make_shared<constraint::JointVelocity>(
      constraint::Limits(Vector::Constant(1, 1.0), Vector::Constant(1, 5.0)));
  const auto acc = std::make_shared<constraint::JointAcceleration>(Vector::Constant(1, 10.0));
  const auto jrk = std::make_shared<constraint::JointJerk>(Vector::Constant(1, 100.0));
  PathState start, end;
  start.velocity = 1.0;
  end.velocity = 1.0;

  for (const PlanOptions::Algorithm algo :
       {PlanOptions::Algorithm::TOPPRA, PlanOptions::Algorithm::TOPPRA3}) {
    for (const bool fast : {false, true}) {
      SCOPED_TRACE(static_cast<int>(algo) * 10 + (fast ? 1 : 0));
      PlanOptions opt = fast ? fastPlanOptions() : strictPlanOptions();
      opt.algorithm = algo;
      const LinearConstraintPtrs cs = (algo == PlanOptions::Algorithm::TOPPRA3)
                                          ? LinearConstraintPtrs{vel, acc, jrk}
                                          : LinearConstraintPtrs{vel, acc};
      const PlanResult res = plan(path, cs, start, end, opt);
      ASSERT_TRUE(res.ok()) << res.data.message;
      EXPECT_TRUE(res.data.limits_satisfied);
      const Parameterizer& traj = *res.trajectory;
      const Vector ts = Vector::LinSpaced(501, 0.0, traj.duration());
      for (Eigen::Index i = 0; i < ts.size(); ++i) {
        const value_type v = traj.evalSingle(ts[i], 1)[0];
        EXPECT_GE(v, 1.0 - 2e-3) << "t=" << ts[i];
        EXPECT_LE(v, 5.0 + 2e-3) << "t=" << ts[i];
      }
    }
  }
}
