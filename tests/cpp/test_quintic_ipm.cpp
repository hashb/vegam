#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <random>
#include <vector>
#include <vegam/all.hpp>

#include "algorithm/toppra3_core.hpp"
#include "solver/band3_cholesky.hpp"
#include "solver/interval_kinematics.hpp"
#include "solver/profile_repair.hpp"
#include "solver/quintic_ipm.hpp"

using namespace vegam;

namespace {

GeometricPathPtr straightLine(const Vector& q0, const Vector& q1) {
  return PiecewisePolyPath::cubicSpline({q0, q1}, (Vector(2) << 0.0, 1.0).finished());
}

Vectors randomWaypoints(int nwp, int dof, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> dist(-1.2, 1.2);
  Vectors wps;
  wps.reserve(static_cast<std::size_t>(nwp));
  for (int i = 0; i < nwp; ++i) {
    Vector q(dof);
    for (int j = 0; j < dof; ++j) q[j] = dist(rng);
    wps.push_back(std::move(q));
  }
  return wps;
}

GeometricPathPtr wavySpline(int dof, int nwp, unsigned seed,
                            BoundaryCond bc = BoundaryCond::Clamped) {
  const Vectors w = randomWaypoints(nwp, dof, seed);
  return PiecewisePolyPath::cubicSpline(w, Vector::LinSpaced(nwp, 0.0, 1.0), {bc, bc});
}

double bangCoastBang(double L, double v, double a) {
  if (L >= v * v / a) return L / v + v / a;
  return 2.0 * std::sqrt(L / a);
}

double sCurve(double L, double v, double a, double j) {
  auto accelTime = [&](double vp) {
    return vp >= a * a / j ? vp / a + a / j : 2.0 * std::sqrt(vp / j);
  };
  if (L >= v * accelTime(v)) return accelTime(v) + L / v;
  double lo = 0.0, hi = v;
  for (int it = 0; it < 200; ++it) {
    const double mid = 0.5 * (lo + hi);
    (mid * accelTime(mid) > L ? hi : lo) = mid;
  }
  return 2.0 * accelTime(lo);
}

struct Ratios {
  double v = 0.0;
  double a = 0.0;
  double j = 0.0;
};

Ratios sampleJointRatios(const Parameterizer& traj, const Vector& vlim, const Vector& alim,
                         const Vector& jlim, int n = 8001) {
  const Vector ts = Vector::LinSpaced(n, 0.0, traj.duration());
  const Vectors qd = traj.eval(ts, 1);
  const Vectors qdd = traj.eval(ts, 2);
  const Vectors qddd = traj.eval(ts, 3);
  Ratios r;
  for (int i = 0; i < n; ++i) {
    if (vlim.size() > 0) r.v = std::max(r.v, qd[i].cwiseQuotient(vlim).cwiseAbs().maxCoeff());
    if (alim.size() > 0) r.a = std::max(r.a, qdd[i].cwiseQuotient(alim).cwiseAbs().maxCoeff());
    if (jlim.size() > 0) r.j = std::max(r.j, qddd[i].cwiseQuotient(jlim).cwiseAbs().maxCoeff());
  }
  return r;
}

Vector planar2LinkToolVel(const Vector& q, const Vector& qd) {
  const double th1 = q[0], th2 = q[0] + q[1];
  const double dth1 = qd[0], dth2 = qd[0] + qd[1];
  Vector v(2);
  v[0] = -std::sin(th1) * dth1 - std::sin(th2) * dth2;
  v[1] = std::cos(th1) * dth1 + std::cos(th2) * dth2;
  return v;
}

Vector planar2LinkToolAcc(const Vector& q, const Vector& qd, const Vector& qdd) {
  const double th1 = q[0], th2 = q[0] + q[1];
  const double dth1 = qd[0], dth2 = qd[0] + qd[1];
  const double ddth1 = qdd[0], ddth2 = qdd[0] + qdd[1];
  Vector a(2);
  a[0] = -std::cos(th1) * dth1 * dth1 - std::sin(th1) * ddth1 - std::cos(th2) * dth2 * dth2 -
         std::sin(th2) * ddth2;
  a[1] = -std::sin(th1) * dth1 * dth1 + std::cos(th1) * ddth1 - std::sin(th2) * dth2 * dth2 +
         std::cos(th2) * ddth2;
  return a;
}

Vector planar2LinkToolJerk(const Vector& q, const Vector& qd, const Vector& qdd,
                           const Vector& qddd) {
  const double th1 = q[0], th2 = q[0] + q[1];
  const double d1 = qd[0], d2 = qd[0] + qd[1];
  const double dd1 = qdd[0], dd2 = qdd[0] + qdd[1];
  const double ddd1 = qddd[0], ddd2 = qddd[0] + qddd[1];
  const double s1 = std::sin(th1), c1 = std::cos(th1);
  const double s2 = std::sin(th2), c2 = std::cos(th2);
  Vector j(2);
  j[0] = (s1 * d1 * d1 * d1 - 3.0 * c1 * d1 * dd1 - s1 * ddd1) +
         (s2 * d2 * d2 * d2 - 3.0 * c2 * d2 * dd2 - s2 * ddd2);
  j[1] = (-c1 * d1 * d1 * d1 - 3.0 * s1 * d1 * dd1 + c1 * ddd1) +
         (-c2 * d2 * d2 * d2 - 3.0 * s2 * d2 * dd2 + c2 * ddd2);
  return j;
}

constraint::JointTorque::InverseDynamics planar2LinkDynamics() {
  return [](const Vector& q, const Vector& qd, const Vector& qdd) -> Vector {
    const double c1 = std::cos(q[1]), s1 = std::sin(q[1]);
    const double m11 = 1.6 + 0.6 * c1;
    const double m12 = 0.4 + 0.3 * c1;
    const double m22 = 0.4;
    const double h = -0.3 * s1;
    const double c_0 = h * (2.0 * qd[0] * qd[1] + qd[1] * qd[1]);
    const double c_1 = -h * qd[0] * qd[0];
    const double g0 = 5.0 * std::cos(q[0]) + 2.0 * std::cos(q[0] + q[1]);
    const double g1 = 2.0 * std::cos(q[0] + q[1]);
    Vector tau(2);
    tau[0] = m11 * qdd[0] + m12 * qdd[1] + c_0 + g0;
    tau[1] = m12 * qdd[0] + m22 * qdd[1] + c_1 + g1;
    return tau;
  };
}

// Build a self-contained 1D S-curve QuinticProblem with optional extra redundant constraints
// (to exercise the dynamic working set when totalRows > 400).
solver::QuinticProblem make1DProblem(Eigen::Index N, double L, double V, double A, double J,
                                     int redundantRowsPerSample = 0, double interiorVLo = 0.0) {
  solver::QuinticProblem p;
  p.N = N;
  p.vScale = V;
  p.pathLength = L;
  p.deltas = Vector::Constant(N, L / static_cast<double>(N));
  p.xLo = Vector::Zero(N + 1);
  p.xHi = Vector::Constant(N + 1, V * V);
  p.xHi[0] = 0.0;
  p.xHi[N] = 0.0;
  if (interiorVLo > 0.0) {
    for (Eigen::Index k = N / 4; k <= 3 * N / 4; ++k) p.xLo[k] = interiorVLo * interiorVLo;
  }
  p.aLo = Vector::Constant(N + 1, -A);
  p.aHi = Vector::Constant(N + 1, A);
  p.aLo[0] = p.aHi[0] = 0.0;
  p.aLo[N] = p.aHi[N] = 0.0;
  p.freeX.assign(static_cast<std::size_t>(N + 1), 1);
  p.freeA.assign(static_cast<std::size_t>(N + 1), 1);
  p.freeX[0] = p.freeX[static_cast<std::size_t>(N)] = 0;
  p.freeA[0] = p.freeA[static_cast<std::size_t>(N)] = 0;

  p.knotBox2Begin.assign(static_cast<std::size_t>(N + 1), 0);
  p.knotBox2End.assign(static_cast<std::size_t>(N + 1), 0);
  p.knotNorm2Begin.assign(static_cast<std::size_t>(N + 1), 0);
  p.knotNorm2End.assign(static_cast<std::size_t>(N + 1), 0);

  const std::array<double, 4> thetas = {0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0};
  p.sampleBegin.resize(static_cast<std::size_t>(N + 1), 0);
  for (Eigen::Index k = 0; k < N; ++k) {
    p.sampleBegin[static_cast<std::size_t>(k)] = static_cast<std::uint32_t>(p.samples.size());
    for (double th : thetas) {
      solver::FlatSample s;
      s.basis = solver::QuinticBasis::make(th);
      s.vMin = 0.0;
      s.vMax = V;
      s.box2Begin = static_cast<std::uint32_t>(p.sampBox2.size());
      if (th > 0.0 && th < 1.0) {
        p.sampBox2.push_back({1.0, 0.0, A, A, 1.0 / A, 1.0 / A});
        for (int r = 0; r < redundantRowsPerSample; ++r) {
          const double loose = A * (1.8 + 0.1 * r);
          p.sampBox2.push_back({1.0, 0.0, loose, loose, 1.0 / loose, 1.0 / loose});
        }
      }
      s.box2End = static_cast<std::uint32_t>(p.sampBox2.size());
      s.norm2Begin = s.norm2End = static_cast<std::uint32_t>(p.sampNorm2.size());
      s.box3Begin = static_cast<std::uint32_t>(p.sampBox3.size());
      p.sampBox3.push_back({1.0, 0.0, 0.0, 0.0, J, J, 1.0 / J, 1.0 / J});
      for (int r = 0; r < redundantRowsPerSample; ++r) {
        const double loose = J * (1.8 + 0.1 * r);
        p.sampBox3.push_back({1.0, 0.0, 0.0, 0.0, loose, loose, 1.0 / loose, 1.0 / loose});
      }
      s.box3End = static_cast<std::uint32_t>(p.sampBox3.size());
      s.norm3Begin = s.norm3End = static_cast<std::uint32_t>(p.sampNorm3.size());
      p.samples.push_back(s);
    }
  }
  p.sampleBegin[static_cast<std::size_t>(N)] = static_cast<std::uint32_t>(p.samples.size());
  return p;
}

}  // namespace

TEST(QuinticIPMMath, Band3CholeskyMatchesEigenLDLT) {
  std::mt19937 rng(123);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  for (int n : {1, 2, 3, 4, 6, 10, 24, 120}) {
    Matrix H = Matrix::Zero(n, n);
    std::vector<value_type> raw(static_cast<std::size_t>(n) * solver::Band3Cholesky::kBand, 0.0);
    for (int i = 0; i < n; ++i) {
      double offSum = 0.0;
      for (int off = 1; off < solver::Band3Cholesky::kBand && i - off >= 0; ++off) {
        const double v = dist(rng);
        H(i, i - off) = v;
        H(i - off, i) = v;
        raw[static_cast<std::size_t>(i) * solver::Band3Cholesky::kBand +
            static_cast<std::size_t>(off)] = v;
        offSum += std::abs(v);
      }
      const double diag = 2.0 * offSum + 1.5 + std::abs(dist(rng));
      H(i, i) = diag;
      raw[static_cast<std::size_t>(i) * solver::Band3Cholesky::kBand] = diag;
    }

    Vector b(n);
    for (int i = 0; i < n; ++i) b[i] = dist(rng);
    const Vector ref = H.ldlt().solve(b);

    solver::Band3Cholesky chol;
    chol.resize(n);
    ASSERT_TRUE(chol.computeScaling(raw));
    chol.loadScaled(raw, 0.0, true);
    ASSERT_TRUE(chol.factorize());
    Vector sol = b;
    chol.solveScaledInPlace(sol);
    EXPECT_LE((sol - ref).cwiseAbs().maxCoeff(), 1e-11) << "n=" << n;

    // Indefinite matrix with negative diagonal: computeScaling rejects it and
    // Gershgorin regularization yields a strict SPD descent solve.
    if (n >= 4) {
      raw[solver::Band3Cholesky::kBand] = -5.0;  // negative diagonal at i = 1
      EXPECT_FALSE(chol.computeScaling(raw));
      ASSERT_TRUE(chol.computeGershgorinScaling(raw));
      chol.loadScaled(raw, 2.0, false);
      ASSERT_TRUE(chol.factorize());
      Vector gSol = b;
      chol.solveScaledInPlace(gSol);
      EXPECT_TRUE(gSol.allFinite());
      EXPECT_GT(b.dot(gSol), 0.0);
    }
  }
}

TEST(QuinticIPMMath, WorkingSetMatchesDirectAndActiveSetCarryOver) {
  const double L = 2.0, V = 1.5, A = 3.0, J = 12.0;
  const Eigen::Index N = 40;
  const double expected = sCurve(L, V, A, J);

  // Direct solve (totalRows <= 400): no working-set filtering.
  const solver::QuinticProblem pDirect = make1DProblem(N, L, V, A, J, /*redundant=*/0);
  // Large problem (totalRows > 400): triggers dynamic active working-set outer loop.
  const solver::QuinticProblem pLarge = make1DProblem(N, L, V, A, J, /*redundant=*/4);

  auto makeSeed = [&](const solver::QuinticProblem& prob, Vector& x, Vector& a) {
    x = Vector::Constant(N + 1, 0.16);
    x[0] = x[N] = 0.0;
    a = Vector::Zero(N + 1);
    bool rf = true;
    solver::QuinticIPM tmp;
    const value_type g = 0.9 * tmp.computeMaxFeasibleScale(prob, x, a, rf);
    ASSERT_TRUE(rf && g > 0.0);
    x *= g * g;
    a *= g * g;
  };

  solver::QuinticIPM::Options opts;
  opts.max_iterations = 80;
  opts.tolerance = 1e-6;

  solver::QuinticIPM ipmDirect, ipmLarge;
  Vector xD, aD, xL, aL;
  makeSeed(pDirect, xD, aD);
  makeSeed(pLarge, xL, aL);
  ASSERT_EQ(ipmDirect.solve(pDirect, xD, aD, opts), solver::QuinticIPM::Status::Optimal);
  ASSERT_EQ(ipmLarge.solve(pLarge, xL, aL, opts), solver::QuinticIPM::Status::Optimal);
  EXPECT_NEAR(ipmDirect.finalObjective(), expected, 0.02 * expected);
  EXPECT_NEAR(ipmLarge.finalObjective(), ipmDirect.finalObjective(), 1e-4 * expected);

  // Export ActiveSet from pLarge and reuse on a slightly tightened warm-start solve.
  solver::QuinticIPM::ActiveSet ws;
  ipmLarge.exportActiveSet(ws);
  ASSERT_TRUE(ws.matches(pLarge));
  ws.knotDirty.assign(static_cast<std::size_t>(N + 1), 0);
  ws.ivDirty.assign(static_cast<std::size_t>(N), 0);
  solver::QuinticProblem pTight = pLarge;
  pTight.sampBox3[0].hi *= 0.98;
  pTight.sampBox3[0].invHi = 1.0 / pTight.sampBox3[0].hi;
  ws.ivDirty[0] = 1;

  Vector xW = xL, aW = aL;
  {
    bool rf = true;
    const value_type g = 0.95 * ipmLarge.computeMaxFeasibleScale(pTight, xW, aW, rf);
    ASSERT_TRUE(rf && g > 0.0);
    xW *= g * g;
    aW *= g * g;
  }
  solver::QuinticIPM::Options wOpts = opts;
  wOpts.warm_start = true;
  wOpts.warm_active_set = &ws;
  ASSERT_EQ(ipmLarge.solve(pTight, xW, aW, wOpts), solver::QuinticIPM::Status::Optimal);
  EXPECT_LE(ipmLarge.iterations(), 25);
  EXPECT_NEAR(ipmLarge.finalObjective(), ipmDirect.finalObjective(), 0.02 * expected);
}

TEST(QuinticIPMMath, LocalWindowPreservesFixedKnotsAndPhaseIRestoresFeasibility) {
  const double L = 2.0, V = 1.5, A = 3.0, J = 12.0;
  const Eigen::Index N = 30;
  solver::QuinticProblem prob = make1DProblem(N, L, V, A, J);

  Vector x = Vector::Constant(N + 1, 0.25);
  x[0] = x[N] = 0.0;
  Vector a = Vector::Zero(N + 1);
  solver::QuinticIPM ipm;
  {
    bool rf = true;
    const value_type g = 0.9 * ipm.computeMaxFeasibleScale(prob, x, a, rf);
    ASSERT_TRUE(rf && g > 0.0);
    x *= g * g;
    a *= g * g;
  }
  solver::QuinticIPM::Options opts;
  opts.max_iterations = 80;
  opts.tolerance = 1e-5;
  ASSERT_EQ(ipm.solve(prob, x, a, opts), solver::QuinticIPM::Status::Optimal);

  // Freeze all knots except interior window [10, 20] and tighten jerk inside it.
  solver::QuinticProblem local = prob;
  std::fill(local.freeX.begin(), local.freeX.end(), 0);
  std::fill(local.freeA.begin(), local.freeA.end(), 0);
  for (Eigen::Index k = 10; k <= 20; ++k) {
    local.freeX[static_cast<std::size_t>(k)] = 1;
    local.freeA[static_cast<std::size_t>(k)] = 1;
  }
  const Vector xOrig = x, aOrig = a;
  solver::QuinticIPM::Options lOpts = opts;
  lOpts.warm_start = true;
  ASSERT_EQ(ipm.solve(local, x, a, lOpts), solver::QuinticIPM::Status::Optimal);
  for (Eigen::Index k = 0; k <= N; ++k) {
    if (k < 10 || k > 20) {
      EXPECT_DOUBLE_EQ(x[k], xOrig[k]);
      EXPECT_DOUBLE_EQ(a[k], aOrig[k]);
    }
  }

  // Non-rest-feasible lower velocity bound (xLo > 0 on interior): Phase-I restores strict
  // feasibility and solve() reaches Optimal.
  solver::QuinticProblem pPhaseI = make1DProblem(N, L, V, A, J, 0, /*interiorVLo=*/0.5);
  Vector xP = Vector::Constant(N + 1, 0.04);
  xP[0] = xP[N] = 0.0;
  Vector aP = Vector::Zero(N + 1);
  bool restFeas = true;
  (void)ipm.computeMaxFeasibleScale(pPhaseI, xP, aP, restFeas);
  EXPECT_FALSE(restFeas);
  const auto p1 = ipm.solvePhaseI(pPhaseI, xP, aP, 40);
  ASSERT_TRUE(p1.feasible);
  ASSERT_EQ(ipm.solve(pPhaseI, xP, aP, opts), solver::QuinticIPM::Status::Optimal);
  for (Eigen::Index k = N / 4; k <= 3 * N / 4; ++k) EXPECT_GE(xP[k], 0.25 - 1e-6);

  // Contradictory box bounds (xLo > xHi) fail cleanly.
  solver::QuinticProblem bad = prob;
  bad.xLo[N / 2] = V * V + 1.0;
  Vector xB = Vector::Constant(N + 1, 0.25);
  xB[0] = xB[N] = 0.0;
  Vector aB = Vector::Zero(N + 1);
  EXPECT_FALSE(ipm.solvePhaseI(bad, xB, aB, 25).feasible);
}

TEST(QuinticIPM, MatchesBangCoastBangTime) {
  for (double L : {0.5, 4.0}) {
    const double V = 2.0, A = 4.0;
    const auto path = straightLine(Vector::Zero(1), Vector::Constant(1, L));
    LinearConstraintPtrs lims{
        std::make_shared<constraint::JointVelocity>(Vector::Constant(1, V)),
        std::make_shared<constraint::JointAcceleration>(Vector::Constant(1, A)),
    };
    PlanOptions opts = strictPlanOptions().withAlgorithm(PlanOptions::Algorithm::TOPPRA3);
    opts.intervals = 80;
    opts.output = OutputType::ConstAccel;
    const PlanResult res = plan(path, lims, opts);
    ASSERT_TRUE(res.ok()) << res.data.message;
    const double expected = bangCoastBang(L, V, A);
    EXPECT_NEAR(res.trajectory->duration(), expected, 0.02 * expected);
    const Ratios r = sampleJointRatios(*res.trajectory, Vector::Constant(1, V),
                                       Vector::Constant(1, A), Vector());
    EXPECT_LE(r.v, 1.0 + opts.enforcement.tolerance + 1e-3);
    EXPECT_LE(r.a, 1.0 + opts.enforcement.tolerance + 1e-3);
  }
}

TEST(QuinticIPM, MatchesSCurveTime) {
  const double L = 2.0, V = 1.5, A = 3.0, J = 12.0;
  const auto path = straightLine(Vector::Zero(1), Vector::Constant(1, L));
  LinearConstraintPtrs lims{
      std::make_shared<constraint::JointVelocity>(Vector::Constant(1, V)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(1, A)),
      std::make_shared<constraint::JointJerk>(Vector::Constant(1, J)),
  };
  PlanOptions opts = strictPlanOptions().withAlgorithm(PlanOptions::Algorithm::TOPPRA3);
  opts.intervals = 60;
  const PlanResult res = plan(path, lims, opts);
  ASSERT_TRUE(res.ok()) << res.data.message;
  const double expected = sCurve(L, V, A, J);
  EXPECT_NEAR(res.trajectory->duration(), expected, 0.015 * expected);
  const Ratios r = sampleJointRatios(*res.trajectory, Vector::Constant(1, V),
                                     Vector::Constant(1, A), Vector::Constant(1, J));
  EXPECT_LE(r.v, 1.002);
  EXPECT_LE(r.a, 1.002);
  EXPECT_LE(r.j, 1.002);
}

TEST(QuinticIPM, WavyMultiDofSplinesAndPaths) {
  for (unsigned seed : {1u, 2u, 3u}) {
    const auto path = wavySpline(6, 6, seed);
    const Vector vLim = Vector::Constant(6, 2.0);
    const Vector aLim = Vector::Constant(6, 6.0);
    const Vector jLim = Vector::Constant(6, 40.0);
    LinearConstraintPtrs lims{
        std::make_shared<constraint::JointVelocity>(vLim),
        std::make_shared<constraint::JointAcceleration>(aLim),
        std::make_shared<constraint::JointJerk>(jLim),
    };
    const PlanResult rFast =
        plan(path, lims, fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::TOPPRA3));
    const PlanResult rStrict =
        plan(path, lims, strictPlanOptions().withAlgorithm(PlanOptions::Algorithm::TOPPRA3));
    ASSERT_TRUE(rFast.ok()) << rFast.data.message;
    ASSERT_TRUE(rStrict.ok()) << rStrict.data.message;
    EXPECT_TRUE(rFast.data.limits_satisfied);
    EXPECT_TRUE(rStrict.data.limits_satisfied);
    EXPECT_NEAR(rFast.trajectory->duration(), rStrict.trajectory->duration(),
                0.015 * rStrict.trajectory->duration());
    const Ratios rf = sampleJointRatios(*rFast.trajectory, vLim, aLim, jLim);
    EXPECT_LE(rf.v, 1.005);
    EXPECT_LE(rf.a, 1.005);
    EXPECT_LE(rf.j, 1.005);
  }
}

TEST(QuinticIPM, TorqueAndTorqueRateConstraints) {
  const auto path = wavySpline(2, 5, 11);
  auto dyn = planar2LinkDynamics();
  LinearConstraintPtrs lims{
      std::make_shared<constraint::JointVelocity>(Vector::Constant(2, 3.0)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(2, 12.0)),
      std::make_shared<constraint::JointTorque>(dyn, Vector::Constant(2, 12.0)),
      std::make_shared<constraint::JointJerk>(Vector::Constant(2, 80.0)),
      std::make_shared<constraint::JointTorqueRate>(
          constraint::JointTorqueRate::InverseDynamics(dyn), Vector::Constant(2, 100.0)),
  };
  for (const PlanOptions& opts :
       {fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::TOPPRA3),
        strictPlanOptions().withAlgorithm(PlanOptions::Algorithm::TOPPRA3)}) {
    const PlanResult res = plan(path, lims, opts);
    ASSERT_TRUE(res.ok()) << res.data.message;
    EXPECT_TRUE(res.data.limits_satisfied);
    const Vector ts = Vector::LinSpaced(2001, 0.0, res.trajectory->duration());
    const Vectors q = res.trajectory->eval(ts, 0), qd = res.trajectory->eval(ts, 1),
                  qdd = res.trajectory->eval(ts, 2);
    double maxTau = 0.0;
    for (std::size_t i = 0; i < q.size(); ++i)
      maxTau = std::max(maxTau, dyn(q[i], qd[i], qdd[i]).cwiseAbs().maxCoeff());
    EXPECT_LE(maxTau, 12.0 * (1.0 + opts.enforcement.tolerance + 1e-3));
  }
}

TEST(QuinticIPM, ToolConstraintsAxisAndNorm) {
  const auto path = wavySpline(2, 5, 23);
  LinearConstraintPtrs lims{
      std::make_shared<constraint::JointVelocity>(Vector::Constant(2, 4.0)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(2, 15.0)),
      std::make_shared<constraint::JointJerk>(Vector::Constant(2, 120.0)),
      std::make_shared<constraint::ToolVelocityNorm>(planar2LinkToolVel, 1.2),
      std::make_shared<constraint::ToolAccelerationNorm>(planar2LinkToolAcc, 4.0),
      std::make_shared<constraint::ToolJerkNorm>(planar2LinkToolJerk, 30.0),
      std::make_shared<constraint::ToolVelocity>(planar2LinkToolVel, Vector::Constant(2, 1.0)),
      std::make_shared<constraint::ToolAcceleration>(planar2LinkToolAcc, Vector::Constant(2, 3.5)),
      std::make_shared<constraint::ToolJerk>(planar2LinkToolJerk, Vector::Constant(2, 25.0)),
  };
  for (const PlanOptions& opts :
       {fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::TOPPRA3),
        strictPlanOptions().withAlgorithm(PlanOptions::Algorithm::TOPPRA3)}) {
    const PlanResult res = plan(path, lims, opts);
    ASSERT_TRUE(res.ok()) << res.data.message;
    EXPECT_TRUE(res.data.limits_satisfied);
    const Vector ts = Vector::LinSpaced(2001, 0.0, res.trajectory->duration());
    const Vectors q = res.trajectory->eval(ts, 0), qd = res.trajectory->eval(ts, 1),
                  qdd = res.trajectory->eval(ts, 2), qddd = res.trajectory->eval(ts, 3);
    double maxTv = 0.0, maxTa = 0.0, maxTj = 0.0;
    for (std::size_t i = 0; i < q.size(); ++i) {
      maxTv = std::max(maxTv, planar2LinkToolVel(q[i], qd[i]).norm() / 1.2);
      maxTa = std::max(maxTa, planar2LinkToolAcc(q[i], qd[i], qdd[i]).norm() / 4.0);
      maxTj = std::max(maxTj, planar2LinkToolJerk(q[i], qd[i], qdd[i], qddd[i]).norm() / 30.0);
    }
    EXPECT_LE(maxTv, 1.005);
    EXPECT_LE(maxTa, 1.005);
    EXPECT_LE(maxTj, 1.005);
  }
}

TEST(QuinticIPM, SteppedAndAsymmetricLimitsAndMultigridLongPath) {
  const auto path = wavySpline(4, 6, 31);
  const Vector pos = (Vector(6) << 0.0, 1.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0, 1.0).finished();
  const Vector fac = (Vector(6) << 0.3, 0.3, 1.0, 1.0, 0.3, 0.3).finished();
  LinearConstraintPtrs lims{
      std::make_shared<constraint::JointVelocity>(
          constraint::Limits(Vector::Constant(4, -2.0), Vector::Constant(4, 3.0)).scaled(pos, fac)),
      std::make_shared<constraint::JointAcceleration>(
          constraint::Limits(Vector::Constant(4, 8.0)).scaled(pos, fac)),
      std::make_shared<constraint::JointJerk>(
          constraint::Limits(Vector::Constant(4, 60.0)).scaled(pos, fac)),
  };
  const PlanResult res =
      plan(path, lims, fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::TOPPRA3));
  ASSERT_TRUE(res.ok()) << res.data.message;
  EXPECT_TRUE(res.data.limits_satisfied);

  // Long path (N >= 100) with stepped limits exercises 2-level coarseWarmStart prolongation.
  const auto longPath = wavySpline(6, 20, 43);
  const Vector posL = (Vector(6) << 0.0, 0.35, 0.35, 0.65, 0.65, 1.0).finished();
  const Vector facL = (Vector(6) << 1.0, 1.0, 0.4, 0.4, 1.0, 1.0).finished();
  LinearConstraintPtrs limsLong{
      std::make_shared<constraint::JointVelocity>(
          constraint::Limits(Vector::Constant(6, 2.5)).scaled(posL, facL)),
      std::make_shared<constraint::JointAcceleration>(
          constraint::Limits(Vector::Constant(6, 10.0)).scaled(posL, facL)),
      std::make_shared<constraint::JointJerk>(
          constraint::Limits(Vector::Constant(6, 80.0)).scaled(posL, facL)),
  };
  for (const PlanOptions& opts : {fastPlanOptions(), strictPlanOptions()}) {
    const PlanResult rLong = plan(longPath, limsLong, opts);
    ASSERT_TRUE(rLong.ok()) << rLong.data.message;
    EXPECT_TRUE(rLong.data.limits_satisfied);
    EXPECT_GE(rLong.data.gridpoints.size(), 101);
  }

  // Clamped (zero-tangent) spline with zero_end_acceleration=false and enforcement=false.
  const auto clamped = wavySpline(4, 6, 37, BoundaryCond::Clamped);
  LinearConstraintPtrs lims3{
      std::make_shared<constraint::JointVelocity>(Vector::Constant(4, 2.5)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(4, 15.0)),
      std::make_shared<constraint::JointJerk>(Vector::Constant(4, 150.0)),
  };
  PlanOptions optsClamped;
  optsClamped.intervals = 200;
  optsClamped.enforcement.enabled = false;
  optsClamped.enforcement.grid_refinements = 0;
  optsClamped.toppra3.zero_end_acceleration = false;
  algorithm::TOPPRA3 solver(clamped, lims3, optsClamped);
  ASSERT_EQ(solver.computePathParameterization(), ReturnCode::OK)
      << solver.parameterizationData().message;
  const auto traj = solver.makeParameterizer();
  ASSERT_NE(traj, nullptr);
  const Vector tc = Vector::LinSpaced(4001, 0.0, traj->duration());
  const Vectors qddd = traj->eval(tc, 3);
  double worstJerk = 0.0;
  for (const Vector& j : qddd) worstJerk = std::max(worstJerk, j.cwiseAbs().maxCoeff() / 150.0);
  EXPECT_LT(worstJerk, 1.15);
}

TEST(QuinticIPM, InteriorLowerVelocityBoundTriggersPhaseI) {
  const auto path = straightLine(Vector::Zero(1), Vector::Constant(1, 2.0));
  auto velFn = [](value_type s) -> std::pair<Vector, Vector> {
    const double lo = (s > 0.25 && s < 0.75) ? 0.5 : 0.0;
    return {Vector::Constant(1, lo), Vector::Constant(1, 2.0)};
  };
  LinearConstraintPtrs lims{
      std::make_shared<constraint::JointVelocity>(constraint::Limits(1, velFn)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(1, 5.0)),
      std::make_shared<constraint::JointJerk>(Vector::Constant(1, 30.0)),
  };
  const PlanResult res =
      plan(path, lims, strictPlanOptions().withAlgorithm(PlanOptions::Algorithm::TOPPRA3));
  ASSERT_TRUE(res.ok()) << res.data.message;
  EXPECT_TRUE(res.data.limits_satisfied);
}

TEST(QuinticIPM, StationaryInfeasibleAndInvalidInputs) {
  auto still =
      PiecewisePolyPath::cubicSpline(Vectors(3, Vector::Ones(2)), Vector::LinSpaced(3, 0, 1),
                                     {BoundaryCond::Clamped, BoundaryCond::Clamped});
  LinearConstraintPtrs lims{
      std::make_shared<constraint::JointVelocity>(Vector::Constant(2, 2.0)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(2, 5.0)),
      std::make_shared<constraint::JointJerk>(Vector::Constant(2, 30.0)),
  };
  const PlanResult stat =
      plan(still, lims, fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::TOPPRA3));
  ASSERT_TRUE(stat.ok()) << stat.data.message;
  EXPECT_TRUE(stat.data.stationary);
  EXPECT_EQ(stat.trajectory->duration(), 0.0);

  // Infeasible static gravity torque.
  auto line1 = straightLine(Vector::Constant(1, -1.0), Vector::Constant(1, 1.0));
  LinearConstraintPtrs badTorque{
      std::make_shared<constraint::JointVelocity>(Vector::Constant(1, 2.0)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(1, 5.0)),
      std::make_shared<constraint::JointJerk>(Vector::Constant(1, 30.0)),
      std::make_shared<constraint::JointTorque>(
          [](const Vector& q, const Vector&, const Vector& qdd) -> Vector {
            return (qdd + Vector::Constant(1, 3.0 * std::cos(q[0]))).eval();
          },
          Vector::Constant(1, 1.0)),
  };
  const PlanResult inf =
      plan(line1, badTorque, fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::TOPPRA3));
  EXPECT_FALSE(inf.ok());
  EXPECT_EQ(inf.trajectory, nullptr);

  // Invalid options.
  PlanOptions badOpts = fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::TOPPRA3);
  badOpts.toppra3.max_iterations = -1;
  EXPECT_EQ(plan(line1, lims, badOpts).status(), ReturnCode::ERR_INVALID_INPUT);
  badOpts = fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::TOPPRA3);
  badOpts.toppra3.tolerance = -1.0;
  EXPECT_EQ(plan(line1, lims, badOpts).status(), ReturnCode::ERR_INVALID_INPUT);
  badOpts = fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::TOPPRA3);
  badOpts.toppra3.tolerance = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(plan(line1, lims, badOpts).status(), ReturnCode::ERR_INVALID_INPUT);
}

TEST(QuinticIPM, PlanApiDurationCycleTimeAndOutputs) {
  const auto path = wavySpline(3, 4, 41);
  LinearConstraintPtrs lims{
      std::make_shared<constraint::JointVelocity>(Vector::Constant(3, 2.0)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(3, 6.0)),
      std::make_shared<constraint::JointJerk>(Vector::Constant(3, 40.0)),
  };
  PlanOptions opts = fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::TOPPRA3);
  opts.cycle_time = 0.004;
  const PlanResult res = plan(path, lims, opts);
  ASSERT_TRUE(res.ok()) << res.data.message;
  const double ticks = res.trajectory->duration() / 0.004;
  EXPECT_NEAR(ticks, std::round(ticks), 1e-6);

  opts.duration = res.trajectory->duration() + 0.5;
  const PlanResult stretched = plan(path, lims, opts);
  ASSERT_TRUE(stretched.ok()) << stretched.data.message;
  EXPECT_GE(stretched.trajectory->duration(), opts.duration - 1e-9);

  PlanOptions caOpts = fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::TOPPRA3);
  caOpts.output = OutputType::ConstAccel;
  const PlanResult caRes = plan(path, lims, caOpts);
  ASSERT_TRUE(caRes.ok()) << caRes.data.message;
  EXPECT_NE(dynamic_cast<const parameterizer::ConstAccel*>(caRes.trajectory.get()), nullptr);

  PlanOptions shortOpts = fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::TOPPRA3);
  shortOpts.duration = 0.25 * res.trajectory->duration();
  EXPECT_EQ(plan(path, lims, shortOpts).status(), ReturnCode::ERR_TARGET_DURATION);
}

TEST(QuinticIPM, ExtremeEndpointSpanRatioAndMicroBlend) {
  Vectors microWps{
      (Vector(1) << -0.60690349819143741).finished(),
      (Vector(1) << -0.6069375062698521).finished(),
      (Vector(1) << -0.6068992384173949).finished(),
      (Vector(1) << -0.60691632303658294).finished(),
      (Vector(1) << -0.60695066240344908).finished(),
  };
  const auto microPath = PiecewisePolyPath::blendedWaypoints(microWps, 1.4457357912384592e-7);
  const Vector vLim = Vector::Constant(1, 4.2920824129816983);
  const Vector aLim = Vector::Constant(1, 10.864445037275024);
  const Vector jLim = Vector::Constant(1, 118.97231764784172);
  LinearConstraintPtrs microLims{
      std::make_shared<constraint::JointVelocity>(vLim),
      std::make_shared<constraint::JointAcceleration>(aLim),
      std::make_shared<constraint::JointJerk>(jLim),
  };
  const PlanResult microRes =
      plan(microPath, microLims, fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::TOPPRA3));
  ASSERT_TRUE(microRes.ok()) << microRes.data.message;
  EXPECT_TRUE(microRes.data.limits_satisfied);
  EXPECT_LE(microRes.data.time_scaling, 1.05);
  const Ratios mr = sampleJointRatios(*microRes.trajectory, vLim, aLim, jLim, 2001);
  EXPECT_LE(mr.j, 1.005);

  const auto line = straightLine(Vector::Zero(3), Vector::Ones(3));
  Vector skewGrid(13);
  skewGrid << 0.0, 1e-4, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0 - 1e-4, 1.0;
  LinearConstraintPtrs lims3{
      std::make_shared<constraint::JointVelocity>(Vector::Constant(3, 2.0)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(3, 8.0)),
      std::make_shared<constraint::JointJerk>(Vector::Constant(3, 50.0)),
  };
  PlanOptions skewOpts = fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::TOPPRA3);
  skewOpts.gridpoints = skewGrid;
  const PlanResult skewRes = plan(line, lims3, skewOpts);
  ASSERT_TRUE(skewRes.ok()) << skewRes.data.message;
  EXPECT_TRUE(skewRes.data.limits_satisfied);
}

TEST(QuinticIPM, MinimalGridN2AndZeroLimitDiagnostic) {
  const auto line = straightLine(Vector::Zero(2), Vector::Constant(2, 1.0));
  LinearConstraintPtrs lims2{
      std::make_shared<constraint::JointVelocity>(Vector::Constant(2, 2.0)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(2, 6.0)),
  };
  LinearConstraintPtrs lims3 = lims2;
  lims3.push_back(std::make_shared<constraint::JointJerk>(Vector::Constant(2, 30.0)));

  for (bool thirdOrder : {false, true}) {
    for (bool zeroEndA : {false, true}) {
      PlanOptions opts;
      opts.algorithm = PlanOptions::Algorithm::TOPPRA3;
      opts.intervals = 2;
      opts.enforcement.enabled = false;
      opts.enforcement.grid_refinements = 0;
      opts.toppra3.zero_end_acceleration = zeroEndA;
      const PlanResult res = plan(line, thirdOrder ? lims3 : lims2, opts);
      ASSERT_TRUE(res.ok()) << "3rd=" << thirdOrder << " zeroEndA=" << zeroEndA << " "
                            << res.data.message;
      EXPECT_GT(res.trajectory->duration(), 0.0);
    }
  }

  LinearConstraintPtrs zeroVel{
      std::make_shared<constraint::JointVelocity>((Vector(2) << 0.0, 2.0).finished()),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(2, 6.0)),
      std::make_shared<constraint::JointJerk>(Vector::Constant(2, 30.0)),
  };
  const PlanResult zRes =
      plan(line, zeroVel, fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::TOPPRA3));
  EXPECT_FALSE(zRes.ok());
}

TEST(QuinticIPM, NarrowLimitDropAndHermiteJumpRegressions) {
  Vectors wps{
      (Vector(3) << -0.30547816884894174, -0.91158990866450695, -1.0446049576933947).finished(),
      (Vector(3) << -0.26415976363806692, 0.78792304348344655, -0.46929771784611374).finished(),
      (Vector(3) << 1.3005245273316288, 0.14202821080722894, -0.65401489416815306).finished(),
      (Vector(3) << -0.33957387918848581, -1.3397369646228827, -0.73223876141008393).finished(),
      (Vector(3) << 1.4474008305616071, -0.32846540292460191, -1.1767434420959675).finished(),
      (Vector(3) << 0.98984967066627594, 1.1884791077086341, 0.68259163612038187).finished(),
  };
  const auto path =
      PiecewisePolyPath::cubicSpline(wps, {}, {BoundaryCond::Clamped, BoundaryCond::Clamped});
  const std::vector<double> ps = {
      0.0, 0.23260392249168563, 0.23425312627758274, 0.24524781818356345, 0.24689702196946056, 1.0};
  const std::vector<double> pv = {1.0, 1.0, 0.36162516049160442, 0.36162516049160442, 1.0, 1.0};
  auto scaleFn = [=](double s) {
    for (std::size_t i = 0; i + 1 < ps.size(); ++i) {
      if (s <= ps[i + 1]) {
        const double t = (s - ps[i]) / (ps[i + 1] - ps[i]);
        return pv[i] + t * (pv[i + 1] - pv[i]);
      }
    }
    return pv.back();
  };
  Vector vmax(3), amax(3), jmax(3);
  vmax << 2.5043483376032949, 1.6811882121042727, 2.2931331639701389;
  amax << 6.837313293805992, 5.3531759226588029, 11.961798638831258;
  jmax << 50.0, 50.0, 80.0;
  LinearConstraintPtrs lims{
      std::make_shared<constraint::JointVelocity>(constraint::Limits(vmax).scaled(scaleFn)),
      std::make_shared<constraint::JointAcceleration>(constraint::Limits(amax).scaled(scaleFn)),
      std::make_shared<constraint::JointJerk>(constraint::Limits(jmax).scaled(scaleFn)),
  };
  const PlanResult dropRes =
      plan(path, lims, fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::TOPPRA3));
  ASSERT_TRUE(dropRes.ok()) << dropRes.data.message;
  EXPECT_TRUE(dropRes.data.limits_satisfied);
  const Vector ts = Vector::LinSpaced(8001, 0.0, dropRes.trajectory->duration());
  Vector s, sd, sdd, sddd;
  dropRes.trajectory->evalPathPosition(ts, s, sd, sdd, sddd);
  const Vectors qd = dropRes.trajectory->eval(ts, 1);
  const Vectors qdd = dropRes.trajectory->eval(ts, 2);
  double maxV = 0.0, maxA = 0.0;
  for (Eigen::Index i = 0; i < ts.size(); ++i) {
    const double sc = scaleFn(s[i]);
    const std::size_t ui = static_cast<std::size_t>(i);
    maxV = std::max(maxV, qd[ui].cwiseQuotient(sc * vmax).cwiseAbs().maxCoeff());
    maxA = std::max(maxA, qdd[ui].cwiseQuotient(sc * amax).cwiseAbs().maxCoeff());
  }
  EXPECT_LE(maxV, 1.005);
  EXPECT_LE(maxA, 1.005);

  const Vectors hWps = randomWaypoints(8, 4, 77);
  const Vectors hDerivs = randomWaypoints(8, 4, 88);
  const auto hermite =
      PiecewisePolyPath::cubicHermiteSpline(hWps, hDerivs, Vector::LinSpaced(8, 0.0, 1.0));
  const Vector hv = Vector::Constant(4, 2.0), ha = Vector::Constant(4, 6.0);
  LinearConstraintPtrs hLims{
      std::make_shared<constraint::JointVelocity>(hv),
      std::make_shared<constraint::JointAcceleration>(ha),
  };
  PlanOptions hOpts = fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::TOPPRA3);
  hOpts.intervals = 35;
  const PlanResult hRes = plan(hermite, hLims, hOpts);
  ASSERT_TRUE(hRes.ok()) << hRes.data.message;
  EXPECT_TRUE(hRes.data.limits_satisfied);
  EXPECT_LE(hRes.data.time_scaling, 1.02);
  const Ratios hr = sampleJointRatios(*hRes.trajectory, hv, ha, Vector(), 4001);
  EXPECT_LE(hr.v, 1.005);
  EXPECT_LE(hr.a, 1.005);
}

TEST(QuinticIPMMath, WorkingSetNeverSkipsDeferredInactiveRows) {
  // Craft a large problem (totalRows > 400) where 5 (<16) initially-inactive
  // interior-sample rows sit far from the cold seed (slack > 0.90), enter
  // (0, 0.45) at an intermediate syncWorkingSet() (0 < nAdded < 16), and become
  // strictly binding at the optimum. Deferred rows must still be rebuilt or
  // checked at convergence so Optimal is never returned infeasible.
  const double L = 2.0, V = 2.0, A = 4.0, J = 20.0;
  const Eigen::Index N = 30;
  solver::QuinticProblem prob = make1DProblem(N, L, V, A, J, /*redundant=*/4);

  // Append 5 tight speed-squared cap rows (0*sdd + 1*sd^2 <= xCapMid) on
  // interior samples (theta = 1/3) for k in [12..16].
  const double xCapMid = 0.55 * V * V;
  std::vector<solver::FlatBox2> newSampBox2;
  newSampBox2.reserve(prob.sampBox2.size() + 8);
  for (Eigen::Index k = 0; k < N; ++k) {
    const std::size_t uk = static_cast<std::size_t>(k);
    for (std::uint32_t p = prob.sampleBegin[uk]; p < prob.sampleBegin[uk + 1]; ++p) {
      auto& smp = prob.samples[p];
      const std::uint32_t b0 = static_cast<std::uint32_t>(newSampBox2.size());
      newSampBox2.insert(newSampBox2.end(), prob.sampBox2.begin() + smp.box2Begin,
                         prob.sampBox2.begin() + smp.box2End);
      if (k >= 12 && k <= 16 && std::abs(smp.basis.theta - 1.0 / 3.0) < 1e-6) {
        newSampBox2.push_back({0.0, 1.0, infty, xCapMid, 0.0, 1.0 / xCapMid});
      }
      smp.box2Begin = b0;
      smp.box2End = static_cast<std::uint32_t>(newSampBox2.size());
    }
  }
  prob.sampBox2.swap(newSampBox2);

  Vector x = Vector::Constant(N + 1, 0.04);
  x[0] = x[N] = 0.0;
  Vector a = Vector::Zero(N + 1);
  bool rf = true;
  solver::QuinticIPM ipm;
  const value_type g = 0.85 * ipm.computeMaxFeasibleScale(prob, x, a, rf);
  ASSERT_TRUE(rf && g > 0.0);
  x *= g * g;
  a *= g * g;

  solver::QuinticIPM::Options opts;
  opts.max_iterations = 80;
  opts.tolerance = 1e-6;
  ASSERT_EQ(ipm.solve(prob, x, a, opts), solver::QuinticIPM::Status::Optimal);

  // Every single constraint in prob — including the 5 deferred interior rows —
  // must be strictly satisfied at the returned Optimal iterate.
  bool rfOut = true;
  const value_type gOut = ipm.computeMaxFeasibleScale(prob, x, a, rfOut);
  EXPECT_TRUE(rfOut);
  EXPECT_GE(gOut, 1.0 - 1e-9);
}

TEST(QuinticIPM, UncachedSteppedToolVelocityLimitsEnforced) {
  const auto path = wavySpline(2, 6, 41);
  const Vector vlim = Vector::Constant(2, 3.0);
  const Vector alim = Vector::Constant(2, 10.0);
  const Vector jlim = Vector::Constant(2, 60.0);

  // Continuous + stepped tool velocity limits so ToolCurve cannot cache piecewise-constant
  // limits (forces the uncached knot evaluation path with stepsAt(k) == true).
  auto toolVelNormLim = [](double s) {
    const double smooth = 1.0 + 0.1 * std::sin(3.0 * s);
    return (s >= 0.4 && s <= 0.7) ? 0.35 * smooth : 1.5 * smooth;
  };
  auto toolVelBoxLim = [](double s) -> std::pair<Vector, Vector> {
    const double smooth = 1.0 + 0.1 * std::cos(2.0 * s);
    const double lim = (s >= 0.4 && s <= 0.7) ? 0.32 * smooth : 1.4 * smooth;
    return {Vector::Constant(2, -lim), Vector::Constant(2, lim)};
  };

  const Vector stepPos = (Vector(6) << 0.0, 0.4, 0.4, 0.7, 0.7, 1.0).finished();
  const Vector stepFac = (Vector(6) << 1.0, 1.0, 0.9, 0.9, 1.0, 1.0).finished();
  LinearConstraintPtrs cs{
      std::make_shared<constraint::JointVelocity>(
          constraint::Limits(vlim).scaled(stepPos, stepFac)),
      std::make_shared<constraint::JointAcceleration>(alim),
      std::make_shared<constraint::JointJerk>(jlim),
      std::make_shared<constraint::ToolVelocityNorm>(planar2LinkToolVel, toolVelNormLim),
      std::make_shared<constraint::ToolVelocity>(planar2LinkToolVel,
                                                 constraint::Limits(2, toolVelBoxLim)),
  };

  for (bool fast : {true, false}) {
    const PlanOptions opts = (fast ? fastPlanOptions() : strictPlanOptions())
                                 .withAlgorithm(PlanOptions::Algorithm::TOPPRA3);
    const PlanResult res = plan(path, cs, opts);
    ASSERT_TRUE(res.ok()) << "fast=" << fast << " msg=" << res.data.message;
    EXPECT_TRUE(res.data.limits_satisfied) << "fast=" << fast;
    const Vector ts = Vector::LinSpaced(4001, 0.0, res.trajectory->duration());
    Vector s, sd, sdd, sddd;
    res.trajectory->evalPathPosition(ts, s, sd, sdd, sddd);
    const Vectors q = res.trajectory->eval(ts, 0);
    const Vectors qd = res.trajectory->eval(ts, 1);
    double maxNormR = 0.0, maxBoxR = 0.0;
    for (Eigen::Index i = 0; i < ts.size(); ++i) {
      const std::size_t ui = static_cast<std::size_t>(i);
      const Vector tv = planar2LinkToolVel(q[ui], qd[ui]);
      maxNormR = std::max(maxNormR, tv.norm() / toolVelNormLim(s[i]));
      const auto lim = toolVelBoxLim(s[i]);
      maxBoxR = std::max(maxBoxR, tv.cwiseAbs().cwiseQuotient(lim.second).maxCoeff());
    }
    EXPECT_LE(maxNormR, 1.005) << "fast=" << fast;
    EXPECT_LE(maxBoxR, 1.005) << "fast=" << fast;
  }
}

TEST(QuinticIPM, NearSingularToolJacobianWithSteppedDrop) {
  // 2-link arm sweeping very close to full extension (q[1] ~= 0.02 rad, near singular Jacobian)
  // with an abrupt stepped drop in tool acceleration and tool jerk inside a single spline segment.
  Vectors wps{
      (Vector(2) << 0.1, 0.6).finished(),
      (Vector(2) << 0.6, 0.02).finished(),
      (Vector(2) << 1.1, 0.5).finished(),
  };
  const auto path = PiecewisePolyPath::cubicSpline(wps, (Vector(3) << 0.0, 0.5, 1.0).finished(),
                                                   {BoundaryCond::Clamped, BoundaryCond::Clamped});
  const Vector vlim = Vector::Constant(2, 2.5);
  const Vector alim = Vector::Constant(2, 8.0);
  const Vector jlim = Vector::Constant(2, 45.0);

  const Vector stepPos = (Vector(6) << 0.0, 0.2, 0.2, 0.4, 0.4, 1.0).finished();
  const Vector stepFac = (Vector(6) << 1.0, 1.0, 0.2, 0.2, 1.0, 1.0).finished();
  auto stepAcc = [](double s) { return (s >= 0.2 && s <= 0.4) ? 1.2 : 6.0; };
  auto stepJrk = [](double s) { return (s >= 0.2 && s <= 0.4) ? 8.0 : 40.0; };

  LinearConstraintPtrs cs{
      std::make_shared<constraint::JointVelocity>(vlim),
      std::make_shared<constraint::JointAcceleration>(alim),
      std::make_shared<constraint::JointJerk>(jlim),
      std::make_shared<constraint::ToolAccelerationNorm>(
          planar2LinkToolAcc, constraint::scaledLimit(6.0, stepPos, stepFac)),
      std::make_shared<constraint::ToolJerkNorm>(planar2LinkToolJerk,
                                                 constraint::scaledLimit(40.0, stepPos, stepFac)),
  };

  for (bool fast : {true, false}) {
    const PlanOptions opts = (fast ? fastPlanOptions() : strictPlanOptions())
                                 .withAlgorithm(PlanOptions::Algorithm::TOPPRA3);
    const PlanResult res = plan(path, cs, opts);
    ASSERT_TRUE(res.ok()) << "fast=" << fast << " msg=" << res.data.message;
    EXPECT_TRUE(res.data.limits_satisfied) << "fast=" << fast;
    const Vector ts = Vector::LinSpaced(4001, 0.0, res.trajectory->duration());
    Vector s, sd, sdd, sddd;
    res.trajectory->evalPathPosition(ts, s, sd, sdd, sddd);
    const Vectors q = res.trajectory->eval(ts, 0);
    const Vectors qd = res.trajectory->eval(ts, 1);
    const Vectors qdd = res.trajectory->eval(ts, 2);
    const Vectors qddd = res.trajectory->eval(ts, 3);
    double maxA = 0.0, maxJ = 0.0;
    for (Eigen::Index i = 0; i < ts.size(); ++i) {
      const std::size_t ui = static_cast<std::size_t>(i);
      maxA = std::max(maxA, planar2LinkToolAcc(q[ui], qd[ui], qdd[ui]).norm() / stepAcc(s[i]));
      maxJ = std::max(maxJ,
                      planar2LinkToolJerk(q[ui], qd[ui], qdd[ui], qddd[ui]).norm() / stepJrk(s[i]));
    }
    EXPECT_LE(maxA, 1.005) << "fast=" << fast;
    EXPECT_LE(maxJ, 1.005) << "fast=" << fast;
  }
}

TEST(QuinticIPM, BoundaryGridAndOptionCases) {
  const auto path = straightLine(Vector::Zero(2), Vector::Constant(2, 1.0));
  const Vector vlim = Vector::Constant(2, 2.0);
  const Vector alim = Vector::Constant(2, 5.0);
  const Vector jlim = Vector::Constant(2, 30.0);
  LinearConstraintPtrs cs{
      std::make_shared<constraint::JointVelocity>(vlim),
      std::make_shared<constraint::JointAcceleration>(alim),
      std::make_shared<constraint::JointJerk>(jlim),
  };

  for (int intervals : {1, 2, 4}) {
    PlanOptions opts = fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::TOPPRA3);
    opts.intervals = intervals;
    const PlanResult res = plan(path, cs, opts);
    ASSERT_TRUE(res.ok()) << "N=" << intervals << " msg=" << res.data.message;
    EXPECT_TRUE(res.data.limits_satisfied) << "N=" << intervals;
    const Ratios r = sampleJointRatios(*res.trajectory, vlim, alim, jlim, 2001);
    EXPECT_LE(r.v, 1.005);
    EXPECT_LE(r.a, 1.005);
    EXPECT_LE(r.j, 1.005);
  }

  // Without refinement (max_iterations = 0) only the limit enforcement can keep the jerk limits.
  for (PlanOptions opts : {fastPlanOptions(), strictPlanOptions()}) {
    opts.toppra3.max_iterations = 0;
    const PlanResult checked = plan(path, cs, opts);
    ASSERT_TRUE(checked.ok()) << checked.data.message;
    EXPECT_LE(sampleJointRatios(*checked.trajectory, vlim, alim, jlim, 2001).j, 1.005);
    opts.enforcement.enabled = false;
    const PlanResult unchecked = plan(path, cs, opts);
    EXPECT_EQ(unchecked.status(), ReturnCode::ERR_FAIL_JERK_REFINEMENT);
    // The diagnostics still hold the second-order profile.
    EXPECT_GT(unchecked.data.path_velocities_squared.maxCoeff(), 0.0);
    opts.enforcement = LimitEnforcementOptions();
    opts.enforcement.max_iterations = 0;
    EXPECT_EQ(plan(path, cs, opts).status(), ReturnCode::ERR_FAIL_JERK_REFINEMENT);
  }
  {
    PlanOptions opts = strictPlanOptions().withAlgorithm(PlanOptions::Algorithm::TOPPRA3);
    opts.toppra3.stop_at_first_valid = true;
    const PlanResult res = plan(path, cs, opts);
    ASSERT_TRUE(res.ok()) << res.data.message;
    EXPECT_TRUE(res.data.limits_satisfied);
  }
}

TEST(QuinticIPM, SlackMinimumSpeedDoesNotChangeTheMotion) {
  // The time-optimal motion is already faster than these minimum speeds, so they cost nothing.
  const auto path = straightLine(Vector::Constant(1, 0.0), Vector::Constant(1, 1.0));
  const Vector vmax = Vector::Constant(1, 1.0);
  auto solve = [&](value_type minimumSpeed, value_type end, const PlanOptions& options) {
    const constraint::Limits velocity(1, [=](value_type s) -> std::pair<Vector, Vector> {
      return {Vector::Constant(1, s > 0.2 && s < end ? minimumSpeed : 0.0), vmax};
    });
    return plan(path,
                {std::make_shared<constraint::JointVelocity>(velocity),
                 std::make_shared<constraint::JointAcceleration>(Vector::Constant(1, 10.0)),
                 std::make_shared<constraint::JointJerk>(Vector::Constant(1, 20.0))},
                options);
  };
  for (const PlanOptions& options : {fastPlanOptions(), strictPlanOptions()}) {
    const PlanResult reference = solve(0.0, 0.6, options);
    ASSERT_TRUE(reference.ok()) << reference.data.message;
    for (const value_type end : {0.6, 0.7, 0.8})
      for (const value_type minimumSpeed : {0.4, 0.6, 0.8}) {
        const PlanResult result = solve(minimumSpeed, end, options);
        ASSERT_TRUE(result.ok()) << minimumSpeed << " until " << end << ": " << result.data.message;
        EXPECT_LT(result.trajectory->duration(), 1.01 * reference.trajectory->duration())
            << minimumSpeed << " until " << end;
      }
  }
}

TEST(QuinticIPM, HeavyGravityNonRestFeasibleTorqueAndRate) {
  // Asymmetric gravity torque where static rest violates the lower/upper bound on part
  // of the path unless the arm accelerates, combined with JointTorqueRate.
  const auto path =
      straightLine((Vector(2) << 0.0, 0.0).finished(), (Vector(2) << 0.8, -0.5).finished());
  const Vector vlim = Vector::Constant(2, 3.0);
  const Vector alim = Vector::Constant(2, 12.0);
  const Vector tauLo = (Vector(2) << -12.0, -6.0).finished();
  const Vector tauHi = (Vector(2) << 12.0, 6.0).finished();
  const Vector rateLim = Vector::Constant(2, 80.0);

  // Feasible heavy-gravity case (gravity up to 7.0 vs limit 12.0, with asymmetric torque bounds
  // that are tight near rest on joint 0).
  LinearConstraintPtrs csTight{
      std::make_shared<constraint::JointVelocity>(vlim),
      std::make_shared<constraint::JointAcceleration>(alim),
      std::make_shared<constraint::JointTorque>(
          planar2LinkDynamics(), constraint::Limits((Vector(2) << -12.0, -6.0).finished(),
                                                    (Vector(2) << 7.5, 6.0).finished())),
      std::make_shared<constraint::JointTorqueRate>(planar2LinkDynamics(), rateLim),
  };
  for (bool fast : {true, false}) {
    const PlanResult res = plan(path, csTight,
                                (fast ? fastPlanOptions() : strictPlanOptions())
                                    .withAlgorithm(PlanOptions::Algorithm::TOPPRA3));
    ASSERT_TRUE(res.ok()) << "fast=" << fast << " msg=" << res.data.message;
    EXPECT_TRUE(res.data.limits_satisfied) << "fast=" << fast;
  }

  // Strictly infeasible heavy-gravity case (static gravity 7.0 exceeds torque limit 3.0 at rest
  // where qdd=0 is enforced at endpoints): must cleanly fail without NaN or crash.
  LinearConstraintPtrs csInfeas{
      std::make_shared<constraint::JointVelocity>(vlim),
      std::make_shared<constraint::JointAcceleration>(alim),
      std::make_shared<constraint::JointTorque>(
          planar2LinkDynamics(),
          constraint::Limits(Vector::Constant(2, -3.0), Vector::Constant(2, 3.0))),
      std::make_shared<constraint::JointTorqueRate>(planar2LinkDynamics(), rateLim),
  };
  const PlanResult infRes =
      plan(path, csInfeas, fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::TOPPRA3));
  EXPECT_FALSE(infRes.ok());
  EXPECT_NE(infRes.status(), ReturnCode::OK);
}

TEST(QuinticIPM, ControllableSetsEmptyOnlyForThirdOrder) {
  const auto path = straightLine(Vector::Zero(1), Vector::Constant(1, 2.0));
  const LinearConstraintPtrs lims2{
      std::make_shared<constraint::JointVelocity>(Vector::Constant(1, 2.0)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(1, 5.0)),
  };
  LinearConstraintPtrs lims3 = lims2;
  lims3.push_back(std::make_shared<constraint::JointJerk>(Vector::Constant(1, 30.0)));

  // TOPPRA and pure second-order TOPPRA3 populate controllable_sets with shape (N + 1, 2).
  const PlanResult toppraRes =
      plan(path, lims2, fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::TOPPRA));
  ASSERT_TRUE(toppraRes.ok()) << toppraRes.data.message;
  EXPECT_EQ(toppraRes.data.controllable_sets.rows(), toppraRes.data.gridpoints.size());
  EXPECT_EQ(toppraRes.data.controllable_sets.cols(), 2);

  const PlanResult t3SecondRes =
      plan(path, lims2, fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::TOPPRA3));
  ASSERT_TRUE(t3SecondRes.ok()) << t3SecondRes.data.message;
  EXPECT_EQ(t3SecondRes.data.controllable_sets.rows(), t3SecondRes.data.gridpoints.size());
  EXPECT_EQ(t3SecondRes.data.controllable_sets.cols(), 2);

  // Third-order TOPPRA3 skips reachability and leaves controllable_sets empty.
  const PlanResult t3ThirdRes =
      plan(path, lims3, fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::TOPPRA3));
  ASSERT_TRUE(t3ThirdRes.ok()) << t3ThirdRes.data.message;
  EXPECT_EQ(t3ThirdRes.data.controllable_sets.size(), 0);

  // Rest-infeasible third-order TOPPRA3 exercises seedFromSecondOrder(); it must not leak
  // temporary second-order controllable_sets into ParameterizationData.
  auto velFn = [](value_type s) -> std::pair<Vector, Vector> {
    const double lo = (s > 0.25 && s < 0.75) ? 0.5 : 0.0;
    return {Vector::Constant(1, lo), Vector::Constant(1, 2.0)};
  };
  const LinearConstraintPtrs limsRestInfeas{
      std::make_shared<constraint::JointVelocity>(constraint::Limits(1, velFn)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(1, 5.0)),
      std::make_shared<constraint::JointJerk>(Vector::Constant(1, 30.0)),
  };
  const PlanResult seedRes = plan(
      path, limsRestInfeas, strictPlanOptions().withAlgorithm(PlanOptions::Algorithm::TOPPRA3));
  ASSERT_TRUE(seedRes.ok()) << seedRes.data.message;
  EXPECT_EQ(seedRes.data.controllable_sets.size(), 0);
}

TEST(QuinticIPMMath, MovingEndsEnforceP1P2MonotonicityAndRestUnchanged) {
  auto makeSingleIv = [](double x0, double a0, double x1, double a1) {
    solver::QuinticProblem p;
    p.N = 1;
    p.vScale = 1.0;
    p.pathLength = 1.0;
    p.deltas = Vector::Constant(1, 1.0);
    p.xLo = Vector::Zero(2);
    p.xHi = Vector::Constant(2, 10.0);
    p.aLo = Vector::Constant(2, -10.0);
    p.aHi = Vector::Constant(2, 10.0);
    p.freeX = {0, 0};
    p.freeA = {0, 0};
    p.knotBox2Begin = {0, 0};
    p.knotBox2End = {0, 0};
    p.knotNorm2Begin = {0, 0};
    p.knotNorm2End = {0, 0};
    p.sampleBegin = {0, 0};
    Vector x(2), a(2);
    x << x0, x1;
    a << a0, a1;
    return std::make_tuple(p, x, a);
  };

  solver::QuinticIPM ipm;
  solver::QuinticIPM::Options opts;
  opts.max_iterations = 50;
  opts.tolerance = 1e-6;

  // Moving start with negative fixed a0: disc = 1 - 2.9/3 > 0, but P1 = v0 + a0*T/3 < 0.
  {
    auto [p, x, a] = makeSingleIv(1.0, -2.9, 1.0, 0.0);
    EXPECT_EQ(ipm.solve(p, x, a, opts), solver::QuinticIPM::Status::InitialInfeasible);
    EXPECT_GT(solver::profileExcess(p, x, a), 0.0);
    p.freeX = {1, 1};
    bool rf = true;
    EXPECT_DOUBLE_EQ(ipm.computeMaxFeasibleScale(p, x, a, rf), 0.0);
    EXPECT_FALSE(rf);
  }
  // Symmetric moving end with positive fixed a1: P2 = v1 - a1*T/3 < 0.
  {
    auto [p, x, a] = makeSingleIv(1.0, 0.0, 1.0, 2.9);
    EXPECT_EQ(ipm.solve(p, x, a, opts), solver::QuinticIPM::Status::InitialInfeasible);
    EXPECT_GT(solver::profileExcess(p, x, a), 0.0);
    p.freeX = {1, 1};
    bool rf = true;
    EXPECT_DOUBLE_EQ(ipm.computeMaxFeasibleScale(p, x, a, rf), 0.0);
    EXPECT_FALSE(rf);
  }
  // Moving start with negative fixed a0 and free interior knots stays strictly monotone (P1 > 0).
  {
    const Eigen::Index N = 4;
    solver::QuinticProblem p = make1DProblem(N, 1.0, 4.0, 20.0, 500.0);
    p.xHi[0] = 10.0;
    p.aLo[0] = -10.0;
    p.aHi[0] = 10.0;
    Vector x = Vector::Constant(N + 1, 2.0);
    x[0] = 1.0;
    x[N] = 0.0;
    Vector a = Vector::Zero(N + 1);
    a[0] = -2.5;
    a[N] = 0.0;
    bool rf = true;
    const value_type g0 = ipm.computeMaxFeasibleScale(p, x, a, rf);
    ASSERT_GT(g0, 0.0);
    ASSERT_EQ(ipm.solve(p, x, a, opts), solver::QuinticIPM::Status::Optimal);
    solver::IntervalKinematicsX kin0;
    ASSERT_TRUE(kin0.computePrimal(p.deltas[0], x[0], a[0], x[1], a[1], true, true));
    EXPECT_GT(kin0.P1, 0.0);
    for (int i = 0; i <= 20; ++i) {
      const auto basis = solver::QuinticBasis::make(i / 20.0);
      value_type sd = 0.0, sdd = 0.0, sddd = 0.0;
      kin0.evalSample(basis, sd, sdd, sddd);
      EXPECT_GE(sd, 0.0) << "theta=" << basis.theta;
    }
  }
  // Rest-to-rest (x[0] = 0, a[0] = 0, fixed) remains unaffected.
  {
    solver::QuinticProblem p = make1DProblem(10, 2.0, 1.5, 3.0, 12.0);
    Vector x = Vector::Constant(11, 0.16);
    x[0] = x[10] = 0.0;
    Vector a = Vector::Zero(11);
    bool rf = true;
    const value_type g = 0.9 * ipm.computeMaxFeasibleScale(p, x, a, rf);
    ASSERT_TRUE(rf && g > 0.0);
    x *= g * g;
    a *= g * g;
    EXPECT_EQ(ipm.solve(p, x, a, opts), solver::QuinticIPM::Status::Optimal);
  }
}

TEST(QuinticIPMMath, ComputeMaxFeasibleScaleHandlesNonMonotoneFlatBox3) {
  auto makeBox3Test = [](double c, double e, double lo, double hi) {
    solver::QuinticProblem p;
    p.N = 1;
    p.vScale = 1.0;
    p.pathLength = 1.0;
    p.deltas = Vector::Constant(1, 1.0);
    p.xLo = Vector::Zero(2);
    p.xHi = Vector::Constant(2, 10.0);
    p.aLo = Vector::Constant(2, -10.0);
    p.aHi = Vector::Constant(2, 10.0);
    p.freeX = {1, 1};
    p.freeA = {0, 0};
    p.knotBox2Begin = {0, 0};
    p.knotBox2End = {0, 0};
    p.knotNorm2Begin = {0, 0};
    p.knotNorm2End = {0, 0};
    solver::FlatSample s;
    s.basis = solver::QuinticBasis::make(0.5);  // sd = 1, sdd = 0, sddd = 0
    s.box3Begin = 0;
    s.box3End = 1;
    p.sampBox3.push_back({0.0, 0.0, c, e, lo, hi, 1.0 / lo, 1.0 / hi});
    p.samples.push_back(s);
    p.sampleBegin = {0, 1};
    return p;
  };

  solver::QuinticIPM ipm;
  const Vector x = Vector::Ones(2);
  const Vector a = Vector::Zero(2);

  // p(g) = -100 * g^3 + 10 * g peaks at g* = sqrt(1/30) with p(g*) = 1.217 > 1, while p(1) = -90.
  for (const double sign : {1.0, -1.0}) {
    const double A = -100.0 * sign, B = 10.0 * sign;
    const solver::QuinticProblem p = makeBox3Test(A, B, 1.0, 1.0);
    bool rf = true;
    const value_type g = ipm.computeMaxFeasibleScale(p, x, a, rf);
    EXPECT_TRUE(rf);
    EXPECT_GT(g, 0.11);
    EXPECT_LT(g, 0.12);
    for (int i = 0; i <= 200; ++i) {
      const double t = g * (static_cast<double>(i) / 200.0);
      const double val = (A * t * t + B) * t;
      EXPECT_LE(val, 1.0 + 1e-12) << "sign=" << sign << " t=" << t;
      EXPECT_GE(val, -1.0 - 1e-12) << "sign=" << sign << " t=" << t;
    }
  }
  // Upper peak 1.217 <= 2.0 with loose lower bound 100.0: entire interval [0, 1] is feasible.
  {
    const solver::QuinticProblem p = makeBox3Test(-100.0, 10.0, 100.0, 2.0);
    bool rf = true;
    EXPECT_DOUBLE_EQ(ipm.computeMaxFeasibleScale(p, x, a, rf), 1.0);
    EXPECT_TRUE(rf);
  }
  // Symmetric lower peak -1.217 >= -2.0 with loose upper bound 100.0.
  {
    const solver::QuinticProblem p = makeBox3Test(100.0, -10.0, 2.0, 100.0);
    bool rf = true;
    EXPECT_DOUBLE_EQ(ipm.computeMaxFeasibleScale(p, x, a, rf), 1.0);
    EXPECT_TRUE(rf);
  }
}

TEST(QuinticIPMMath, ProfileRepairSignedAccelBoundsInfeasibleRowsAndDegenerateInputs) {
  auto makeBasic = []() {
    solver::QuinticProblem p = make1DProblem(4, 1.0, 4.0, 10.0, 100.0);
    p.xHi.setConstant(16.0);
    p.freeX = {0, 1, 1, 1, 0};
    p.freeA = {1, 1, 1, 1, 1};
    Vector x = Vector::Constant(5, 1.0);
    Vector a = Vector::Zero(5);
    return std::make_tuple(p, x, a);
  };

  // N == 0 must return infinity safely across all entry points.
  {
    solver::QuinticProblem empty;
    Vector x, a;
    EXPECT_TRUE(std::isinf(solver::profileExcess(empty, x, a)));
    EXPECT_TRUE(std::isinf(solver::approximateProfile(empty, x, a)));
    EXPECT_TRUE(std::isinf(solver::repairProfile(empty, x, a, 0.01)));
  }

  // Signed acceleration bounds: aLo[0] >= 0 and aHi[N] <= 0.
  {
    auto [p, x, a] = makeBasic();
    p.aLo[0] = 1.0;
    p.aHi[0] = 5.0;
    p.aLo[4] = -5.0;
    p.aHi[4] = -1.0;
    EXPECT_GT(solver::profileExcess(p, x, a), 0.0);
    a[0] = 1.5;
    a[4] = -1.5;
    EXPECT_LT(solver::profileExcess(p, x, a), 0.0);
    // Zero bounds (aHi == 0 or aLo == 0) must still flag violations.
    p.aHi[0] = 0.0;
    p.aLo[0] = -5.0;
    a[0] = 0.5;
    EXPECT_GT(solver::profileExcess(p, x, a), 0.0);
  }

  // Infeasible invR2 <= 0 (knotNorm2, sampNorm2, sampNorm3), xHi <= 0, and vMax <= 0.
  {
    auto [p, x, a] = makeBasic();
    p.knotNorm2.push_back({{1.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, 0.0});
    p.knotNorm2Begin[2] = 0;
    p.knotNorm2End[2] = 1;
    EXPECT_GE(solver::profileExcess(p, x, a), 1.0);
    EXPECT_GE(solver::repairProfile(p, x, a, 0.01), 1.0);
    EXPECT_GE(solver::approximateProfile(p, x, a), 1.0);
  }
  {
    auto [p, x, a] = makeBasic();
    p.sampNorm2.push_back({{1.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, -1.0});
    p.samples[0].norm2Begin = 0;
    p.samples[0].norm2End = 1;
    EXPECT_GE(solver::profileExcess(p, x, a), 1.0);
    EXPECT_GE(solver::repairProfile(p, x, a, 0.01), 1.0);
  }
  {
    auto [p, x, a] = makeBasic();
    p.sampNorm3.push_back({{1.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, 0.0});
    p.samples[0].norm3Begin = 0;
    p.samples[0].norm3End = 1;
    EXPECT_GE(solver::profileExcess(p, x, a), 1.0);
    EXPECT_GE(solver::approximateProfile(p, x, a), 1.0);
  }
  {
    auto [p, x, a] = makeBasic();
    p.xHi[2] = 0.0;
    EXPECT_GE(solver::profileExcess(p, x, a), 1.0);
    EXPECT_GE(solver::approximateProfile(p, x, a), 1.0);
  }
  {
    auto [p, x, a] = makeBasic();
    p.samples[0].vMax = 0.0;
    EXPECT_GE(solver::profileExcess(p, x, a), 1.0);
  }

  // Tiny acceleration and speed values must not overflow stiffness or produce NaN.
  {
    auto [p, x, a] = makeBasic();
    x.setConstant(1e-10);
    a.setConstant(1e-200);
    const value_type exRep = solver::repairProfile(p, x, a, 0.01);
    EXPECT_FALSE(std::isnan(exRep));
    EXPECT_TRUE(x.allFinite());
    EXPECT_TRUE(a.allFinite());
    const value_type exApp = solver::approximateProfile(p, x, a);
    EXPECT_FALSE(std::isnan(exApp));
    EXPECT_TRUE(x.allFinite());
    EXPECT_TRUE(a.allFinite());
  }
}

TEST(QuinticIPMMath, FixedProblemVerifiesAllConstraints) {
  auto makeFixed = []() {
    solver::QuinticProblem p = make1DProblem(2, 2.0, 2.0, 5.0, 50.0);
    p.xLo.setZero();
    p.xHi.setConstant(4.0);
    p.aLo.setConstant(-5.0);
    p.aHi.setConstant(5.0);
    std::fill(p.freeX.begin(), p.freeX.end(), 0);
    std::fill(p.freeA.begin(), p.freeA.end(), 0);
    Vector x = Vector::Ones(3);
    Vector a = Vector::Zero(3);
    return std::make_tuple(p, x, a);
  };

  solver::QuinticIPM ipm;
  solver::QuinticIPM::Options opts;

  {
    auto [p, x, a] = makeFixed();
    ASSERT_EQ(ipm.solve(p, x, a, opts), solver::QuinticIPM::Status::Optimal);
    EXPECT_NEAR(ipm.finalObjective(), 2.0, 1e-12);
    EXPECT_DOUBLE_EQ(ipm.finalGap(), 0.0);
  }
  {
    auto [p, x, a] = makeFixed();
    a[1] = 10.0;  // exceeds aHi and triggers disc <= 0
    EXPECT_EQ(ipm.solve(p, x, a, opts), solver::QuinticIPM::Status::InitialInfeasible);
  }
  {
    auto [p, x, a] = makeFixed();
    p.xHi[1] = 0.5;
    EXPECT_EQ(ipm.solve(p, x, a, opts), solver::QuinticIPM::Status::InitialInfeasible);
  }
  {
    auto [p, x, a] = makeFixed();
    p.knotBox2.push_back({0.0, 1.0, infty, 1.0, 0.0, 1.0});  // slack == 0 at x[1] = 1
    p.knotBox2Begin[1] = 0;
    p.knotBox2End[1] = 1;
    EXPECT_EQ(ipm.solve(p, x, a, opts), solver::QuinticIPM::Status::InitialInfeasible);
  }
  {
    auto [p, x, a] = makeFixed();
    p.knotNorm2.push_back({{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, 1.0});  // norm == 1 at x[1] = 1
    p.knotNorm2Begin[1] = 0;
    p.knotNorm2End[1] = 1;
    EXPECT_EQ(ipm.solve(p, x, a, opts), solver::QuinticIPM::Status::InitialInfeasible);
  }
  {
    auto [p, x, a] = makeFixed();
    p.sampBox2.push_back({0.0, 1.0, infty, 0.5, 0.0, 2.0});
    p.samples[0].box2Begin = static_cast<std::uint32_t>(p.sampBox2.size() - 1);
    p.samples[0].box2End = static_cast<std::uint32_t>(p.sampBox2.size());
    EXPECT_EQ(ipm.solve(p, x, a, opts), solver::QuinticIPM::Status::InitialInfeasible);
  }
  {
    auto [p, x, a] = makeFixed();
    p.sampNorm2.push_back({{0.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, 1.0});
    p.samples[0].norm2Begin = 0;
    p.samples[0].norm2End = 1;
    EXPECT_EQ(ipm.solve(p, x, a, opts), solver::QuinticIPM::Status::InitialInfeasible);
  }
  {
    auto [p, x, a] = makeFixed();
    p.sampBox3.push_back({0.0, 0.0, 1.0, 0.0, infty, 0.5, 0.0, 2.0});
    p.samples[0].box3Begin = static_cast<std::uint32_t>(p.sampBox3.size() - 1);
    p.samples[0].box3End = static_cast<std::uint32_t>(p.sampBox3.size());
    EXPECT_EQ(ipm.solve(p, x, a, opts), solver::QuinticIPM::Status::InitialInfeasible);
  }
  {
    auto [p, x, a] = makeFixed();
    p.sampNorm3.push_back({{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, 1.0});
    p.samples[0].norm3Begin = 0;
    p.samples[0].norm3End = 1;
    EXPECT_EQ(ipm.solve(p, x, a, opts), solver::QuinticIPM::Status::InitialInfeasible);
  }
  {
    auto [p, x, a] = makeFixed();
    p.velW0 = Vector::Constant(2, 2.0);
    p.velW1 = Vector::Constant(2, 2.0);
    EXPECT_EQ(ipm.solve(p, x, a, opts), solver::QuinticIPM::Status::InitialInfeasible);
  }
}

TEST(QuinticIPMMath, StallAndNonFiniteNeverReturnFalseOptimal) {
  solver::QuinticIPM ipm;
  solver::QuinticIPM::Options opts;
  opts.max_iterations = 50;
  opts.tolerance = 1e-11;

  // Non-finite constraint coefficient must fail cleanly instead of returning Optimal.
  {
    solver::QuinticProblem p = make1DProblem(6, 2.0, 1.5, 3.0, 12.0);
    p.sampBox2[0].a = std::numeric_limits<value_type>::quiet_NaN();
    Vector x = Vector::Constant(7, 0.16);
    x[0] = x[6] = 0.0;
    Vector a = Vector::Zero(7);
    EXPECT_NE(ipm.solve(p, x, a, opts), solver::QuinticIPM::Status::Optimal);
  }
  // Extremely tight barrier tolerance with tiny feasible headroom must never claim Optimal
  // with a stale gap above tolerance or an infeasible iterate.
  {
    solver::QuinticProblem p = make1DProblem(10, 2.0, 1.5, 3.0, 12.0);
    p.xHi.setConstant(1e-10 + 1e-15);
    p.xHi[0] = p.xHi[10] = 0.0;
    Vector x = Vector::Constant(11, 1e-10);
    x[0] = x[10] = 0.0;
    Vector a = Vector::Zero(11);
    const auto st = ipm.solve(p, x, a, opts);
    if (st == solver::QuinticIPM::Status::Optimal) {
      EXPECT_LE(ipm.finalGap(), 10.0 * opts.tolerance + 1e-12);
      bool rf = true;
      EXPECT_GE(ipm.computeMaxFeasibleScale(p, x, a, rf), 1.0 - 1e-9);
    } else {
      EXPECT_TRUE(st == solver::QuinticIPM::Status::MaxIterations ||
                  st == solver::QuinticIPM::Status::NumericalFailure);
    }
  }
}
