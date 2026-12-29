#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <memory>
#include <random>
#include <thread>
#include <vector>
#include <Eigen/Cholesky>
#include <vegam/all.hpp>

#include "solver/pentadiagonal_cholesky.hpp"
#include "solver/pentadiagonal_ipm.hpp"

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

}  // namespace

TEST(CertTOPPMath, PentadiagonalCholeskyMatchesEigenLDLT) {
  std::mt19937 rng(123);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  for (int n : {1, 2, 3, 4, 7, 25, 120}) {
    Matrix H = Matrix::Zero(n, n);
    std::vector<value_type> raw(static_cast<std::size_t>(n) * 3, 0.0);
    for (int i = 0; i < n; ++i) {
      double offSum = 0.0;
      for (int off = 1; off <= 2 && i - off >= 0; ++off) {
        const double v = dist(rng);
        H(i, i - off) = v;
        H(i - off, i) = v;
        raw[static_cast<std::size_t>(i) * 3 + static_cast<std::size_t>(off)] = v;
        offSum += std::abs(v);
      }
      const double diag = 2.0 * offSum + 1.5 + std::abs(dist(rng));
      H(i, i) = diag;
      raw[static_cast<std::size_t>(i) * 3] = diag;
    }

    Vector b(n);
    for (int i = 0; i < n; ++i) b[i] = dist(rng);
    const Vector ref = H.ldlt().solve(b);

    solver::PentadiagonalCholesky chol;
    chol.resize(n);
    ASSERT_TRUE(chol.computeScaling(raw));
    chol.loadScaled(raw, 0.0, true);
    ASSERT_TRUE(chol.factorize());
    Vector sol = b;
    chol.solveScaledInPlace(sol);
    EXPECT_LE((sol - ref).cwiseAbs().maxCoeff(), 1e-11) << "n=" << n;

    // Indefinite matrix with negative diagonal: Gershgorin regularization must produce SPD shift.
    if (n >= 4) {
      raw[3] = -5.0;  // negative diagonal at i = 1
      ASSERT_TRUE(chol.computeGershgorinScaling(raw));
      chol.loadScaled(raw, 2.0, false);
      ASSERT_TRUE(chol.factorize());
      Vector gSol = b;
      chol.solveScaledInPlace(gSol);
      EXPECT_TRUE(gSol.allFinite());
      EXPECT_GT(b.dot(gSol), 0.0);  // strict descent for SPD matrix
    }
  }
}

TEST(CertTOPP, MatchesBangCoastBangTime) {
  for (double L : {0.5, 4.0}) {
    const double V = 2.0, A = 4.0;
    const auto path = straightLine(Vector::Zero(1), Vector::Constant(1, L));
    LinearConstraintPtrs lims{
        std::make_shared<constraint::JointVelocity>(Vector::Constant(1, V)),
        std::make_shared<constraint::JointAcceleration>(Vector::Constant(1, A)),
    };
    PlanOptions opts = strictPlanOptions().withAlgorithm(PlanOptions::Algorithm::CertTOPP);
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

TEST(CertTOPP, MatchesSCurveTime) {
  const double L = 2.0, V = 1.5, A = 3.0, J = 12.0;
  const auto path = straightLine(Vector::Zero(1), Vector::Constant(1, L));
  LinearConstraintPtrs lims{
      std::make_shared<constraint::JointVelocity>(Vector::Constant(1, V)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(1, A)),
      std::make_shared<constraint::JointJerk>(Vector::Constant(1, J)),
  };
  PlanOptions opts = strictPlanOptions().withAlgorithm(PlanOptions::Algorithm::CertTOPP);
  opts.intervals = 60;
  const PlanResult res = plan(path, lims, opts);
  ASSERT_TRUE(res.ok()) << res.data.message;
  const double expected = sCurve(L, V, A, J);
  EXPECT_NEAR(res.trajectory->duration(), expected, 0.03 * expected);
  const Ratios r = sampleJointRatios(*res.trajectory, Vector::Constant(1, V),
                                     Vector::Constant(1, A), Vector::Constant(1, J));
  EXPECT_LE(r.v, 1.002);
  EXPECT_LE(r.a, 1.002);
  EXPECT_LE(r.j, 1.002);
}

TEST(CertTOPP, GlobalOptimalityCertificateProvesTightGap) {
  // Paper Section VI & Table III: on free-endpoint-acceleration discretized problems (P)
  // with tight IPM tolerance, the closed-form O(Nm) certificate passes the pointwise sign
  // test (Eq. 38) and certifies relative optimality gap < 1e-6 without solving (R).
  const auto path = wavySpline(6, 5, 7, BoundaryCond::Natural);
  const Vector vLim = Vector::Constant(6, 2.5);
  const Vector aLim = Vector::Constant(6, 8.0);
  const Vector jLim = Vector::Constant(6, 35.0);
  LinearConstraintPtrs lims{
      std::make_shared<constraint::JointVelocity>(vLim),
      std::make_shared<constraint::JointAcceleration>(aLim),
      std::make_shared<constraint::JointJerk>(jLim),
  };

  PlanOptions opts;
  opts.intervals = 120;
  opts.enforcement.enabled = false;
  opts.certtopp.zero_end_acceleration = false;
  opts.certtopp.tolerance = 1e-9;
  opts.certtopp.max_iterations = 150;

  algorithm::CertTOPP solver(path, lims, opts);
  ASSERT_EQ(solver.computePathParameterization(), ReturnCode::OK)
      << solver.parameterizationData().message;

  const auto cert = solver.certificate();
  ASSERT_TRUE(cert.has_value());
  EXPECT_GT(cert->primal_time, 0.0);
  EXPECT_LE(cert->dual_lower_bound, cert->primal_time + 1e-12);
  EXPECT_TRUE(cert->exactness_test_passed)
      << "min_nu=" << cert->min_nu << " failing=" << cert->failing_nodes;
  EXPECT_LT(cert->relative_gap, 1e-6)
      << "primal=" << cert->primal_time << " dual=" << cert->dual_lower_bound;

  // Also test certificate with rigid-body torque limits (planar 2-link arm with gravity):
  // (a) an instance where the pointwise sign test (Eq. 38) passes directly (exact zero gap),
  // (b) an instance where a P-to-N reversal fails Eq. 38 and Section VI-C local-window repair
  //     tightens the rigorous lower bound to < 1e-3 relative gap.
  LinearConstraintPtrs lims2{
      std::make_shared<constraint::JointVelocity>(Vector::Constant(2, 3.0)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(2, 10.0)),
      std::make_shared<constraint::JointTorque>(planar2LinkDynamics(), Vector::Constant(2, 12.0)),
      std::make_shared<constraint::JointJerk>(Vector::Constant(2, 40.0)),
  };
  {
    const auto pExact = wavySpline(2, 4, 7, BoundaryCond::Natural);
    algorithm::CertTOPP solverExact(pExact, lims2, opts);
    ASSERT_EQ(solverExact.computePathParameterization(), ReturnCode::OK)
        << solverExact.parameterizationData().message;
    const auto certExact = solverExact.certificate();
    ASSERT_TRUE(certExact.has_value());
    EXPECT_LE(certExact->dual_lower_bound, certExact->primal_time + 1e-12);
    EXPECT_TRUE(certExact->exactness_test_passed)
        << "min_nu=" << certExact->min_nu << " failing=" << certExact->failing_nodes;
    EXPECT_LT(certExact->relative_gap, 1e-6);
  }
  {
    const auto pRepair = wavySpline(2, 4, 19, BoundaryCond::Natural);
    algorithm::CertTOPP solverRepair(pRepair, lims2, opts);
    ASSERT_EQ(solverRepair.computePathParameterization(), ReturnCode::OK)
        << solverRepair.parameterizationData().message;
    const auto certRepair = solverRepair.certificate();
    ASSERT_TRUE(certRepair.has_value());
    EXPECT_LE(certRepair->dual_lower_bound, certRepair->primal_time + 1e-12);
    EXPECT_LT(certRepair->relative_gap, 1e-3)
        << "min_nu=" << certRepair->min_nu << " gap=" << certRepair->relative_gap;
  }
}

TEST(CertTOPP, WavyMultiDofSplinesAndPaths) {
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
        plan(path, lims, fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::CertTOPP));
    const PlanResult rStrict =
        plan(path, lims, strictPlanOptions().withAlgorithm(PlanOptions::Algorithm::CertTOPP));
    const PlanResult rToppra3 =
        plan(path, lims, strictPlanOptions().withAlgorithm(PlanOptions::Algorithm::TOPPRA3));
    ASSERT_TRUE(rFast.ok()) << rFast.data.message;
    ASSERT_TRUE(rStrict.ok()) << rStrict.data.message;
    ASSERT_TRUE(rToppra3.ok()) << rToppra3.data.message;
    EXPECT_TRUE(rFast.data.limits_satisfied);
    EXPECT_TRUE(rStrict.data.limits_satisfied);
    EXPECT_NEAR(rStrict.trajectory->duration(), rToppra3.trajectory->duration(),
                0.03 * rToppra3.trajectory->duration());
    const Ratios rf = sampleJointRatios(*rFast.trajectory, vLim, aLim, jLim);
    EXPECT_LE(rf.v, 1.005);
    EXPECT_LE(rf.a, 1.005);
    EXPECT_LE(rf.j, 1.005);
  }
}

TEST(CertTOPP, TorqueAndTorqueRateConstraints) {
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
       {fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::CertTOPP),
        strictPlanOptions().withAlgorithm(PlanOptions::Algorithm::CertTOPP)}) {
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

TEST(CertTOPP, ToolConstraintsAxisAndNorm) {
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
       {fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::CertTOPP),
        strictPlanOptions().withAlgorithm(PlanOptions::Algorithm::CertTOPP)}) {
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

TEST(CertTOPP, SteppedAndAsymmetricLimits) {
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
      plan(path, lims, fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::CertTOPP));
  ASSERT_TRUE(res.ok()) << res.data.message;
  EXPECT_TRUE(res.data.limits_satisfied);

  // Unenforced stepped 2nd-order QuinticSpline must respect step-boundary acceleration limits
  // without smearing the looser side into the tighter zone.
  LinearConstraintPtrs lims2{lims[0], lims[1]};
  PlanOptions opts2 = fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::CertTOPP);
  opts2.enforcement.enabled = false;
  opts2.enforcement.grid_refinements = 0;
  const PlanResult res2 = plan(path, lims2, opts2);
  ASSERT_TRUE(res2.ok()) << res2.data.message;
  const Vector ts = Vector::LinSpaced(2001, 0.0, res2.trajectory->duration());
  Vector s, sd, sdd, sddd;
  res2.trajectory->evalPathPosition(ts, s, sd, sdd, sddd);
  const Vectors qdd = res2.trajectory->eval(ts, 2);
  double worstAcc = 0.0;
  for (Eigen::Index i = 0; i < ts.size(); ++i) {
    const double sc = (s[i] >= 1.0 / 3.0 && s[i] < 2.0 / 3.0) ? 1.0 : 0.3;
    worstAcc =
        std::max(worstAcc, qdd[static_cast<std::size_t>(i)].cwiseAbs().maxCoeff() / (sc * 8.0));
  }
  EXPECT_LT(worstAcc, 1.4);

  // Clamped (zero-tangent) spline with zero_end_acceleration=false and enforcement=false must
  // avoid the k=1 B-spline cancellation spike while preserving the O(Nm) optimality certificate.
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
  optsClamped.certtopp.zero_end_acceleration = false;
  algorithm::CertTOPP solver(clamped, lims3, optsClamped);
  ASSERT_EQ(solver.computePathParameterization(), ReturnCode::OK)
      << solver.parameterizationData().message;
  const auto traj = solver.makeParameterizer();
  ASSERT_NE(traj, nullptr);
  const Vector tc = Vector::LinSpaced(4001, 0.0, traj->duration());
  const Vectors qddd = traj->eval(tc, 3);
  double worstJerk = 0.0;
  for (const Vector& j : qddd) worstJerk = std::max(worstJerk, j.cwiseAbs().maxCoeff() / 150.0);
  EXPECT_LT(worstJerk, 1.25);
  const auto cert = solver.certificate();
  ASSERT_TRUE(cert.has_value());
  EXPECT_LT(cert->relative_gap, 5e-2);
}

TEST(CertTOPP, InteriorLowerVelocityBoundTriggersPhaseI) {
  const auto path = straightLine(Vector::Zero(1), Vector::Constant(1, 2.0));
  // Positive lower velocity bound on the interior (0.2, 0.8), 0 at rest ends.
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
      plan(path, lims, strictPlanOptions().withAlgorithm(PlanOptions::Algorithm::CertTOPP));
  ASSERT_TRUE(res.ok()) << res.data.message;
  EXPECT_TRUE(res.data.limits_satisfied);
}

TEST(CertTOPP, StationaryInfeasibleAndInvalidInputs) {
  // Stationary path.
  auto still =
      PiecewisePolyPath::cubicSpline(Vectors(3, Vector::Ones(2)), Vector::LinSpaced(3, 0, 1),
                                     {BoundaryCond::Clamped, BoundaryCond::Clamped});
  LinearConstraintPtrs lims{
      std::make_shared<constraint::JointVelocity>(Vector::Constant(2, 2.0)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(2, 5.0)),
      std::make_shared<constraint::JointJerk>(Vector::Constant(2, 30.0)),
  };
  const PlanResult stat =
      plan(still, lims, fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::CertTOPP));
  ASSERT_TRUE(stat.ok()) << stat.data.message;
  EXPECT_TRUE(stat.data.stationary);
  EXPECT_EQ(stat.trajectory->duration(), 0.0);

  // Infeasible static gravity torque.
  auto line1 = straightLine(Vector::Constant(1, -1.0), Vector::Constant(1, 1.0));
  LinearConstraintPtrs badTorque{
      std::make_shared<constraint::JointVelocity>(Vector::Constant(1, 2.0)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(1, 5.0)),
      std::make_shared<constraint::JointTorque>(
          [](const Vector& q, const Vector&, const Vector& qdd) -> Vector {
            return (qdd + Vector::Constant(1, 3.0 * std::cos(q[0]))).eval();
          },
          Vector::Constant(1, 1.0)),
  };
  const PlanResult inf =
      plan(line1, badTorque, fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::CertTOPP));
  EXPECT_EQ(inf.status(), ReturnCode::ERR_FAIL_CONTROLLABLE);
  EXPECT_EQ(inf.trajectory, nullptr);

  // Invalid options.
  PlanOptions badOpts = fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::CertTOPP);
  badOpts.certtopp.max_iterations = 0;
  EXPECT_EQ(plan(line1, lims, badOpts).status(), ReturnCode::ERR_INVALID_INPUT);
  badOpts = fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::CertTOPP);
  badOpts.certtopp.tolerance = -1.0;
  EXPECT_EQ(plan(line1, lims, badOpts).status(), ReturnCode::ERR_INVALID_INPUT);
}

TEST(CertTOPP, PlanApiDurationCycleTimeAndOutputs) {
  const auto path = wavySpline(3, 4, 41);
  LinearConstraintPtrs lims{
      std::make_shared<constraint::JointVelocity>(Vector::Constant(3, 2.0)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(3, 6.0)),
      std::make_shared<constraint::JointJerk>(Vector::Constant(3, 40.0)),
  };
  PlanOptions opts = fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::CertTOPP);
  opts.cycle_time = 0.004;
  const PlanResult res = plan(path, lims, opts);
  ASSERT_TRUE(res.ok()) << res.data.message;
  const double ticks = res.trajectory->duration() / 0.004;
  EXPECT_NEAR(ticks, std::round(ticks), 1e-6);

  opts.duration = res.trajectory->duration() + 0.5;
  const PlanResult stretched = plan(path, lims, opts);
  ASSERT_TRUE(stretched.ok()) << stretched.data.message;
  EXPECT_GE(stretched.trajectory->duration(), opts.duration - 1e-9);

  // ConstAccel output with 3rd-order constraints.
  PlanOptions caOpts = fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::CertTOPP);
  caOpts.output = OutputType::ConstAccel;
  const PlanResult caRes = plan(path, lims, caOpts);
  ASSERT_TRUE(caRes.ok()) << caRes.data.message;
  EXPECT_NE(dynamic_cast<const parameterizer::ConstAccel*>(caRes.trajectory.get()), nullptr);

  // Impossible shorter target duration returns ERR_TARGET_DURATION.
  PlanOptions shortOpts = fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::CertTOPP);
  shortOpts.duration = 0.25 * res.trajectory->duration();
  EXPECT_EQ(plan(path, lims, shortOpts).status(), ReturnCode::ERR_TARGET_DURATION);
}

TEST(CertTOPP, CertificateWithTorqueRateAndToolNorm) {
  // Verify Theorem 2-3 certificate and Section VI-C local-window repair when both
  // JointTorqueRate (e * sqrt(b) term) and smooth quadratic ToolAccNorm/ToolJerkNorm are active.
  auto dyn = planar2LinkDynamics();
  LinearConstraintPtrs lims{
      std::make_shared<constraint::JointVelocity>(Vector::Constant(2, 3.0)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(2, 12.0)),
      std::make_shared<constraint::JointTorque>(dyn, Vector::Constant(2, 12.0)),
      std::make_shared<constraint::JointJerk>(Vector::Constant(2, 50.0)),
      std::make_shared<constraint::JointTorqueRate>(
          constraint::JointTorqueRate::InverseDynamics(dyn), Vector::Constant(2, 60.0)),
      std::make_shared<constraint::ToolAccelerationNorm>(planar2LinkToolAcc, 6.0),
      std::make_shared<constraint::ToolJerkNorm>(planar2LinkToolJerk, 40.0),
  };
  PlanOptions opts;
  opts.intervals = 200;
  opts.enforcement.enabled = false;
  opts.enforcement.grid_refinements = 0;
  opts.certtopp.zero_end_acceleration = false;
  opts.certtopp.tolerance = 1e-8;
  opts.certtopp.max_iterations = 120;

  for (unsigned seed : {7u, 19u, 29u}) {
    const auto path = wavySpline(2, 5, seed, BoundaryCond::Natural);
    algorithm::CertTOPP solver(path, lims, opts);
    ASSERT_EQ(solver.computePathParameterization(), ReturnCode::OK)
        << solver.parameterizationData().message;
    const auto cert = solver.certificate();
    ASSERT_TRUE(cert.has_value());
    EXPECT_GT(cert->primal_time, 0.0);
    EXPECT_LE(cert->dual_lower_bound, cert->primal_time + 1e-12);
    EXPECT_LT(cert->relative_gap, 2e-2)
        << "seed=" << seed << " min_nu=" << cert->min_nu << " gap=" << cert->relative_gap;
  }
}

TEST(CertTOPP, ExtremeEndpointSpanRatioAndMicroBlend) {
  // Blended micro-motion corner (regression for dynamic interior handleViolation(): without
  // interior sampling, knot jerk cancels while mid-span jerk spikes ~8x).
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
      plan(microPath, microLims, fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::CertTOPP));
  ASSERT_TRUE(microRes.ok()) << microRes.data.message;
  EXPECT_TRUE(microRes.data.limits_satisfied);
  EXPECT_LE(microRes.data.time_scaling, 1.05);
  const Ratios mr = sampleJointRatios(*microRes.trajectory, vLim, aLim, jLim, 2001);
  EXPECT_LE(mr.j, 1.005);

  // Highly skewed endpoint span ratio (1e-4 first/last span vs unit interior spans).
  const auto line = straightLine(Vector::Zero(3), Vector::Ones(3));
  Vector skewGrid(13);
  skewGrid << 0.0, 1e-4, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0 - 1e-4, 1.0;
  LinearConstraintPtrs lims3{
      std::make_shared<constraint::JointVelocity>(Vector::Constant(3, 2.0)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(3, 8.0)),
      std::make_shared<constraint::JointJerk>(Vector::Constant(3, 50.0)),
  };
  PlanOptions skewOpts = fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::CertTOPP);
  skewOpts.gridpoints = skewGrid;
  const PlanResult skewRes = plan(line, lims3, skewOpts);
  ASSERT_TRUE(skewRes.ok()) << skewRes.data.message;
  EXPECT_TRUE(skewRes.data.limits_satisfied);
}

TEST(CertTOPP, MinimalGridN2AndZeroLimitDiagnostic) {
  const auto line = straightLine(Vector::Zero(2), Vector::Constant(2, 1.0));
  LinearConstraintPtrs lims2{
      std::make_shared<constraint::JointVelocity>(Vector::Constant(2, 2.0)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(2, 6.0)),
  };
  LinearConstraintPtrs lims3 = lims2;
  lims3.push_back(std::make_shared<constraint::JointJerk>(Vector::Constant(2, 30.0)));

  // N = 2 minimal grid across 2nd-order, 3rd-order, zero_end_acceleration true/false.
  for (bool thirdOrder : {false, true}) {
    for (bool zeroEndA : {false, true}) {
      PlanOptions opts;
      opts.algorithm = PlanOptions::Algorithm::CertTOPP;
      opts.intervals = 2;
      opts.enforcement.enabled = false;
      opts.enforcement.grid_refinements = 0;
      opts.certtopp.zero_end_acceleration = zeroEndA;
      const PlanResult res = plan(line, thirdOrder ? lims3 : lims2, opts);
      ASSERT_TRUE(res.ok()) << "3rd=" << thirdOrder << " zeroEndA=" << zeroEndA << " "
                            << res.data.message;
      EXPECT_GT(res.trajectory->duration(), 0.0);
    }
  }

  // Zero velocity limit on a moving joint reports ERR_FAIL_CONTROLLABLE with "zero limit".
  LinearConstraintPtrs zeroVel{
      std::make_shared<constraint::JointVelocity>((Vector(2) << 0.0, 2.0).finished()),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(2, 6.0)),
  };
  const PlanResult zRes =
      plan(line, zeroVel, fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::CertTOPP));
  EXPECT_EQ(zRes.status(), ReturnCode::ERR_FAIL_CONTROLLABLE);
  EXPECT_NE(zRes.data.message.find("zero limit"), std::string::npos) << zRes.data.message;

  // Non-finite tolerance & negative intervals_per_segment rejected cleanly.
  PlanOptions badOpts = fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::CertTOPP);
  badOpts.certtopp.tolerance = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(plan(line, lims3, badOpts).status(), ReturnCode::ERR_INVALID_INPUT);
  badOpts = fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::CertTOPP);
  badOpts.certtopp.tolerance = std::numeric_limits<double>::infinity();
  EXPECT_EQ(plan(line, lims3, badOpts).status(), ReturnCode::ERR_INVALID_INPUT);
  badOpts = fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::CertTOPP);
  badOpts.certtopp.intervals_per_segment = -1;
  EXPECT_EQ(plan(line, lims3, badOpts).status(), ReturnCode::ERR_INVALID_INPUT);
}

TEST(CertTOPPMath, CertificateRejectsNegativeThirdOrderRhsAndFixedBoundaries) {
  using IPM = solver::PentadiagonalIPM;

  IPM::Problem prob;
  prob.n = 5;
  prob.w = Vector::Ones(5);
  prob.xUpper = Vector::Constant(5, 4.0);
  prob.xLower = Vector::Zero(5);

  // One paired 3-sample nonlinear row at i = 2.
  prob.nlPIdx = {2};
  prob.nlPCm = {-1.0};
  prob.nlPC0 = {2.0};
  prob.nlPCp = {-1.0};
  prob.nlPE = {0.0};
  prob.nlPRhsHi = {10.0};
  prob.nlPRhsLo = {10.0};
  prob.nlPInvHi = {0.1};
  prob.nlPInvLo = {0.1};
  prob.nNlP = 1;

  // One one-sided 3-sample nonlinear row at i = 1.
  prob.nl1Idx = {1};
  prob.nl1Cm = {1.0};
  prob.nl1C0 = {-2.0};
  prob.nl1Cp = {1.0};
  prob.nl1E = {0.0};
  prob.nl1Rhs = {10.0};
  prob.nl1Inv = {0.1};
  prob.nl1Sign = {1.0};
  prob.nNl1 = 1;

  IPM ipm;
  IPM::Options opts;
  opts.tolerance = 1e-9;
  opts.max_iterations = 100;
  opts.compute_certificate = true;

  Vector x = Vector::Constant(5, 1.0);
  IPM::DualState duals;
  ASSERT_EQ(ipm.solve(prob, x, opts, &duals), IPM::Status::Optimal);
  ASSERT_TRUE(ipm.certificate().valid);
  EXPECT_LT(ipm.certificate().relative_gap, 1e-5);

  const auto lazyCert = IPM::computeCertificate(prob, x, duals);
  ASSERT_TRUE(lazyCert.valid);
  EXPECT_NEAR(lazyCert.primal_time, ipm.certificate().primal_time, 1e-12);
  EXPECT_NEAR(lazyCert.dual_lower_bound, ipm.certificate().dual_lower_bound, 1e-12);
  EXPECT_NEAR(lazyCert.relative_gap, ipm.certificate().relative_gap, 1e-12);

  // Guard 1: negative nlPRhsHi must be rejected.
  {
    IPM::Problem bad = prob;
    bad.nlPRhsHi[0] = -1e-3;
    EXPECT_FALSE(IPM::computeCertificate(bad, x, duals).valid);
  }
  // Guard 2: negative nlPRhsLo must be rejected.
  {
    IPM::Problem bad = prob;
    bad.nlPRhsLo[0] = -1e-3;
    EXPECT_FALSE(IPM::computeCertificate(bad, x, duals).valid);
  }
  // Guard 3: negative nl1Rhs must be rejected both via computeCertificate() and direct solve().
  {
    IPM::Problem bad = prob;
    bad.nl1Rhs[0] = -1e-3;
    EXPECT_FALSE(IPM::computeCertificate(bad, x, duals).valid);

    IPM::Problem feasNeg;
    feasNeg.n = 3;
    feasNeg.w = Vector::Ones(3);
    feasNeg.xUpper = Vector::Constant(3, 4.0);
    feasNeg.xLower = Vector::Zero(3);
    feasNeg.nl1Idx = {1};
    feasNeg.nl1Cm = {0.0};
    feasNeg.nl1C0 = {-1.0};
    feasNeg.nl1Cp = {0.0};
    feasNeg.nl1E = {-2.0};
    feasNeg.nl1Rhs = {-0.1};  // sqrt(x_1) * (-x_1 - 2) <= -0.1 is strictly feasible at x = 1.
    feasNeg.nl1Inv = {1.0};
    feasNeg.nl1Sign = {1.0};
    feasNeg.nNl1 = 1;
    Vector xNeg = Vector::Constant(3, 1.0);
    IPM::DualState dualsNeg;
    ASSERT_EQ(ipm.solve(feasNeg, xNeg, opts, &dualsNeg), IPM::Status::Optimal);
    EXPECT_FALSE(ipm.certificate().valid);
    EXPECT_FALSE(IPM::computeCertificate(feasNeg, xNeg, dualsNeg).valid);
  }
  // Guard 4: nonzero fixedLeft must be rejected both via computeCertificate() and direct solve().
  {
    IPM::Problem bad = prob;
    bad.fixedLeft = 0.25;
    EXPECT_FALSE(IPM::computeCertificate(bad, x, duals).valid);
    Vector xFix = Vector::Constant(5, 1.0);
    ASSERT_EQ(ipm.solve(bad, xFix, opts), IPM::Status::Optimal);
    EXPECT_FALSE(ipm.certificate().valid);
  }
  // Guard 5: nonzero fixedRight must be rejected both via computeCertificate() and direct solve().
  {
    IPM::Problem bad = prob;
    bad.fixedRight = 0.25;
    EXPECT_FALSE(IPM::computeCertificate(bad, x, duals).valid);
    Vector xFix = Vector::Constant(5, 1.0);
    ASSERT_EQ(ipm.solve(bad, xFix, opts), IPM::Status::Optimal);
    EXPECT_FALSE(ipm.certificate().valid);
  }
  // Guard 6: negative scaling factor, invalid box bounds, non-PSD quadratics, bad duals/sizes.
  {
    IPM::Problem bad = prob;
    bad.nlPInvHi[0] = -0.1;
    EXPECT_FALSE(IPM::computeCertificate(bad, x, duals).valid);
  }
  {
    IPM::Problem bad = prob;
    bad.nl1Inv[0] = -0.1;
    EXPECT_FALSE(IPM::computeCertificate(bad, x, duals).valid);
  }
  {
    IPM::Problem bad = prob;
    bad.xUpper[2] = 0.0;
    EXPECT_FALSE(IPM::computeCertificate(bad, x, duals).valid);
    bad.xUpper[2] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_FALSE(IPM::computeCertificate(bad, x, duals).valid);
  }
  {
    IPM::Problem bad = prob;
    bad.xLower[1] = 5.0;  // xLower > xUpper (4.0)
    EXPECT_FALSE(IPM::computeCertificate(bad, x, duals).valid);
    bad.xLower[1] = -0.1;
    EXPECT_FALSE(IPM::computeCertificate(bad, x, duals).valid);
  }
  {
    IPM::Problem bad = prob;
    bad.quad2Idx = {0};
    bad.quad2Q0 = {1.0};
    bad.quad2Q1 = {2.0};  // q1^2 = 4 > q0 * q2 = 1 (indefinite)
    bad.quad2Q2 = {1.0};
    bad.nQuad2 = 1;
    IPM::DualState badD = duals;
    badD.zQuad2 = Vector::Ones(1);
    EXPECT_FALSE(IPM::computeCertificate(bad, x, badD).valid);
  }
  {
    IPM::DualState badD = duals;
    badD.zNlPHi[0] = -1e-6;
    EXPECT_FALSE(IPM::computeCertificate(prob, x, badD).valid);
  }
  {
    IPM::Problem bad = prob;
    bad.nlPRhsHi.clear();  // truncated problem array
    EXPECT_FALSE(IPM::computeCertificate(bad, x, duals).valid);
  }
}

TEST(CertTOPP, CertificateInvalidatedByTargetStretchSlowdownAndResets) {
  const auto line = straightLine(Vector::Zero(2), Vector::Ones(2));
  LinearConstraintPtrs lims3{
      std::make_shared<constraint::JointVelocity>(Vector::Constant(2, 2.0)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(2, 6.0)),
      std::make_shared<constraint::JointJerk>(Vector::Constant(2, 30.0)),
  };

  // 1. Target duration stretching invalidates the optimal-time certificate.
  PlanOptions opts;
  opts.intervals = 60;
  opts.enforcement.enabled = false;
  opts.certtopp.zero_end_acceleration = false;
  algorithm::CertTOPP optSolver(line, lims3, opts);
  ASSERT_EQ(optSolver.computePathParameterization(), ReturnCode::OK);
  const auto optCert = optSolver.certificate();
  ASSERT_TRUE(optCert.has_value());
  const double optDur = optSolver.makeParameterizer()->duration();

  PlanOptions stretchedOpts = opts;
  stretchedOpts.duration = optDur + 2.0;
  algorithm::CertTOPP stretchedSolver(line, lims3, stretchedOpts);
  ASSERT_EQ(stretchedSolver.computePathParameterization(), ReturnCode::OK);
  EXPECT_GE(stretchedSolver.makeParameterizer()->duration(), stretchedOpts.duration - 1e-9);
  EXPECT_FALSE(stretchedSolver.certificate().has_value());

  // 2. Cycle-time quantization that stretches duration also invalidates the certificate.
  PlanOptions cycleOpts = opts;
  cycleOpts.cycle_time = 0.5;
  algorithm::CertTOPP cycleSolver(line, lims3, cycleOpts);
  ASSERT_EQ(cycleSolver.computePathParameterization(), ReturnCode::OK);
  ASSERT_GT(cycleSolver.makeParameterizer()->duration(), optDur + 1e-6);
  EXPECT_FALSE(cycleSolver.certificate().has_value());

  // 3. Uniform slowdown on 2nd-order enf=ON (when max_iterations=1 forces slowdown) invalidates.
  const auto wavy = wavySpline(4, 12, 53, BoundaryCond::Natural);
  LinearConstraintPtrs lims2{
      std::make_shared<constraint::JointVelocity>(Vector::Constant(4, 3.0)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(4, 10.0)),
  };
  PlanOptions slowOpts = fastPlanOptions();
  slowOpts.intervals = 15;  // coarse grid so solve 0 violates and triggers uniform slowdown
  slowOpts.enforcement.max_iterations = 1;
  slowOpts.enforcement.grid_refinements = 0;
  slowOpts.enforcement.uniform_slowdown = true;
  algorithm::CertTOPP slowSolver(wavy, lims2, slowOpts);
  ASSERT_EQ(slowSolver.computePathParameterization(), ReturnCode::OK);
  ASSERT_GT(slowSolver.parameterizationData().time_scaling, 1.0);
  EXPECT_FALSE(slowSolver.certificate().has_value());

  // 4. Calling computeFeasibleSets() on a fresh solver yields no certificate, and re-solving
  //    computePathParameterization() produces a fresh matching certificate.
  algorithm::CertTOPP reuseSolver(line, lims3, opts);
  ASSERT_EQ(reuseSolver.computeFeasibleSets(), ReturnCode::OK);
  EXPECT_FALSE(reuseSolver.certificate().has_value());
  ASSERT_EQ(reuseSolver.computePathParameterization(), ReturnCode::OK);
  const auto reuseCert = reuseSolver.certificate();
  ASSERT_TRUE(reuseCert.has_value());
  EXPECT_NEAR(reuseCert->dual_lower_bound, optCert->dual_lower_bound, 1e-12);
}

TEST(CertTOPP, NarrowLimitDropAndHermiteJumpRegressions) {
  // Regression 1: continuous narrow_limit_drop ramp inside a grid interval (fuzz 110261318).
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
  Vector vmax(3), amax(3);
  vmax << 2.5043483376032949, 1.6811882121042727, 2.2931331639701389;
  amax << 6.837313293805992, 5.3531759226588029, 11.961798638831258;
  LinearConstraintPtrs lims{
      std::make_shared<constraint::JointVelocity>(constraint::Limits(vmax).scaled(scaleFn)),
      std::make_shared<constraint::JointAcceleration>(constraint::Limits(amax).scaled(scaleFn)),
  };
  const PlanResult dropRes =
      plan(path, lims, fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::CertTOPP));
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

  // Regression 2: C1 cubic Hermite spline with discontinuous q''(s) at waypoints.
  const Vectors hWps = randomWaypoints(8, 4, 77);
  const Vectors hDerivs = randomWaypoints(8, 4, 88);
  const auto hermite =
      PiecewisePolyPath::cubicHermiteSpline(hWps, hDerivs, Vector::LinSpaced(8, 0.0, 1.0));
  const Vector hv = Vector::Constant(4, 2.0), ha = Vector::Constant(4, 6.0);
  LinearConstraintPtrs hLims{
      std::make_shared<constraint::JointVelocity>(hv),
      std::make_shared<constraint::JointAcceleration>(ha),
  };
  PlanOptions hOpts = fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::CertTOPP);
  hOpts.intervals = 35;
  const PlanResult hRes = plan(hermite, hLims, hOpts);
  ASSERT_TRUE(hRes.ok()) << hRes.data.message;
  EXPECT_TRUE(hRes.data.limits_satisfied);
  EXPECT_LE(hRes.data.time_scaling, 1.02);
  const Ratios hr = sampleJointRatios(*hRes.trajectory, hv, ha, Vector(), 4001);
  EXPECT_LE(hr.v, 1.005);
  EXPECT_LE(hr.a, 1.005);
}

TEST(CertTOPP, LazyCertificateCachingAndThreadSafety) {
  LinearConstraintPtrs lims2{
      std::make_shared<constraint::JointVelocity>(Vector::Constant(2, 3.0)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(2, 10.0)),
      std::make_shared<constraint::JointTorque>(planar2LinkDynamics(), Vector::Constant(2, 12.0)),
      std::make_shared<constraint::JointJerk>(Vector::Constant(2, 40.0)),
  };
  PlanOptions opts;
  opts.intervals = 120;
  opts.enforcement.enabled = false;
  opts.certtopp.zero_end_acceleration = false;
  opts.certtopp.tolerance = 1e-8;
  opts.certtopp.max_iterations = 150;

  // Unsolved solver has no certificate.
  const auto pRepair = wavySpline(2, 4, 19, BoundaryCond::Natural);
  algorithm::CertTOPP solver(pRepair, lims2, opts);
  EXPECT_FALSE(solver.certificate().has_value());

  ASSERT_EQ(solver.computePathParameterization(), ReturnCode::OK)
      << solver.parameterizationData().message;

  // Concurrently trigger lazy certificate computation (including Section VI-C local repair)
  // across 4 threads to verify thread safety (under TSAN) and deterministic caching.
  constexpr int kThreads = 4;
  std::atomic<int> ready{0};
  std::atomic<bool> go{false};
  std::vector<std::optional<algorithm::OptimalityCertificate>> results(kThreads);
  std::vector<std::thread> threads;
  threads.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t]() {
      ready.fetch_add(1, std::memory_order_acq_rel);
      while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      results[static_cast<std::size_t>(t)] = solver.certificate();
    });
  }
  while (ready.load(std::memory_order_acquire) < kThreads) {
    std::this_thread::yield();
  }
  go.store(true, std::memory_order_release);
  for (auto& th : threads) th.join();

  ASSERT_TRUE(results[0].has_value());
  EXPECT_LT(results[0]->relative_gap, 1e-3);
  for (int t = 1; t < kThreads; ++t) {
    ASSERT_TRUE(results[static_cast<std::size_t>(t)].has_value());
    EXPECT_EQ(results[static_cast<std::size_t>(t)]->primal_time, results[0]->primal_time);
    EXPECT_EQ(results[static_cast<std::size_t>(t)]->dual_lower_bound, results[0]->dual_lower_bound);
    EXPECT_EQ(results[static_cast<std::size_t>(t)]->relative_gap, results[0]->relative_gap);
    EXPECT_EQ(results[static_cast<std::size_t>(t)]->exactness_test_passed,
              results[0]->exactness_test_passed);
    EXPECT_EQ(results[static_cast<std::size_t>(t)]->min_nu, results[0]->min_nu);
    EXPECT_EQ(results[static_cast<std::size_t>(t)]->failing_nodes, results[0]->failing_nodes);
  }

  // Subsequent call returns the exact cached certificate.
  const auto cached = solver.certificate();
  ASSERT_TRUE(cached.has_value());
  EXPECT_EQ(cached->dual_lower_bound, results[0]->dual_lower_bound);

  // Stationary path returns no certificate.
  auto still =
      PiecewisePolyPath::cubicSpline(Vectors(3, Vector::Ones(2)), Vector::LinSpaced(3, 0, 1),
                                     {BoundaryCond::Clamped, BoundaryCond::Clamped});
  algorithm::CertTOPP statSolver(still, lims2, opts);
  ASSERT_EQ(statSolver.computePathParameterization(), ReturnCode::OK);
  EXPECT_FALSE(statSolver.certificate().has_value());
}
