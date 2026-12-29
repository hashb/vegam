#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <random>
#include <vector>
#include <Eigen/Cholesky>
#include <vegam/all.hpp>

#include "algorithm/bspline_basis.hpp"
#include "solver/banded_cholesky.hpp"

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

// 2-link planar arm tool kinematics: p(q) = (cos q0 + cos(q0+q1), sin q0 + sin(q0+q1)).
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

// 2-DOF gravity-loaded nonlinear rigid-body dynamics: tau = M(q) qdd + C(q, qd) qd + g(q).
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

TEST(TimeOptMath, BandedCholeskyMatchesEigenLDLT) {
  std::mt19937 rng(42);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  for (int n : {1, 2, 3, 4, 7, 25, 120}) {
    Matrix H = Matrix::Zero(n, n);
    solver::BandedCholesky4 chol;
    chol.resize(n);
    chol.setZero();
    for (int i = 0; i < n; ++i) {
      double offSum = 0.0;
      for (int off = 1; off <= 3 && i - off >= 0; ++off) {
        const double v = dist(rng);
        H(i, i - off) = v;
        H(i - off, i) = v;
        chol.at(i, i - off) = v;
        offSum += std::abs(v);
      }
      const double diag = 4.0 + 2.0 * offSum + std::abs(dist(rng));
      H(i, i) = diag;
      chol.at(i, i) = diag;
    }
    ASSERT_TRUE(chol.factorize());
    Vector b(n);
    for (int i = 0; i < n; ++i) b[i] = dist(rng);
    Vector x = b;
    chol.solveInPlace(x);
    const Vector ref = H.ldlt().solve(b);
    EXPECT_LT((x - ref).cwiseAbs().maxCoeff(), 1e-11) << "failed for n=" << n;
  }

  solver::BandedCholesky4 indef;
  indef.resize(4);
  indef.setZero();
  indef.at(0, 0) = 1.0;
  indef.at(1, 0) = 2.0;
  indef.at(1, 1) = 1.0;
  indef.at(2, 2) = 1.0;
  indef.at(3, 3) = 1.0;
  EXPECT_FALSE(indef.factorize());
}

TEST(TimeOptMath, ClampedCubicBSplinePropertiesAndDerivatives) {
  const std::vector<Vector> breakSets = {
      (Vector(2) << 0.0, 1.0).finished(),
      (Vector(4) << 0.0, 0.25, 0.6, 1.0).finished(),
      (Vector(7) << -1.0, -0.95, -0.4, 0.1, 0.12, 0.8, 2.0).finished(),
  };

  for (const Vector& brk : breakSets) {
    detail::ClampedCubicBSpline bs;
    bs.init(brk);
    const Eigen::Index L = bs.numControls();
    ASSERT_EQ(L, brk.size() + 2);

    const auto s0 = bs.eval(brk[0]);
    EXPECT_EQ(s0.span, 0);
    EXPECT_NEAR(s0.b[0], 1.0, 1e-13);
    EXPECT_NEAR(s0.b[1], 0.0, 1e-13);
    const auto s1 = bs.eval(brk[brk.size() - 1]);
    EXPECT_EQ(s1.span, bs.numSpans() - 1);
    EXPECT_NEAR(s1.b[3], 1.0, 1e-13);
    EXPECT_NEAR(s1.b[2], 0.0, 1e-13);

    Vector grev(L);
    for (Eigen::Index l = 0; l < L; ++l) grev[l] = bs.greville(l);

    for (Eigen::Index k = 0; k < bs.numSpans(); ++k) {
      const double a = brk[k], b = brk[k + 1];
      const double h = b - a;
      for (double f : {0.1, 0.37, 0.5, 0.83}) {
        const double s = a + f * h;
        const auto cur = bs.evalInSpan(k, s);
        double sumB = 0.0, sumDB = 0.0, sumDDB = 0.0, lin = 0.0, dlin = 0.0, ddlin = 0.0;
        for (int j = 0; j < 4; ++j) {
          EXPECT_GE(cur.b[j], -1e-14);
          sumB += cur.b[j];
          sumDB += cur.db[j];
          sumDDB += cur.ddb[j];
          lin += cur.b[j] * grev[k + j];
          dlin += cur.db[j] * grev[k + j];
          ddlin += cur.ddb[j] * grev[k + j];
        }
        EXPECT_NEAR(sumB, 1.0, 1e-13);
        EXPECT_NEAR(sumDB, 0.0, 1e-12);
        EXPECT_NEAR(sumDDB, 0.0, 1e-10);
        EXPECT_NEAR(lin, s, 1e-12);
        EXPECT_NEAR(dlin, 1.0, 1e-11);
        EXPECT_NEAR(ddlin, 0.0, 1e-10);

        const double eps = std::min(1e-6 * h, 1e-6);
        const auto p = bs.evalInSpan(k, s + eps);
        const auto m = bs.evalInSpan(k, s - eps);
        for (int j = 0; j < 4; ++j) {
          const double fd1 = (p.b[j] - m.b[j]) / (2.0 * eps);
          const double fd2 = (p.db[j] - m.db[j]) / (2.0 * eps);
          EXPECT_NEAR(cur.db[j], fd1, 1e-6 * (1.0 + std::abs(cur.db[j])));
          EXPECT_NEAR(cur.ddb[j], fd2, 1e-5 * (1.0 + std::abs(cur.ddb[j])));
        }
      }
    }
  }
}

TEST(TimeOpt, MatchesBangCoastBangTime) {
  const Vector q0 = Vector::Zero(2);
  const Vector q1 = (Vector(2) << 2.0, -1.0).finished();
  const Vector vlim = Vector::Constant(2, 1.0);
  const Vector alim = Vector::Constant(2, 2.0);
  const GeometricPathPtr path = straightLine(q0, q1);
  LinearConstraintPtrs lims = {
      std::make_shared<constraint::JointVelocity>(vlim),
      std::make_shared<constraint::JointAcceleration>(alim),
  };

  PlanOptions opts;
  opts.intervals = 100;
  algorithm::TimeOpt algo(path, lims, opts);
  ASSERT_EQ(algo.computePathParameterization(), ReturnCode::OK)
      << algo.parameterizationData().message;
  const ParameterizerPtr traj = algo.makeParameterizer();
  ASSERT_NE(traj, nullptr);
  EXPECT_TRUE(traj->validate());

  const double T_exact = bangCoastBang(1.0, 0.5, 1.0);
  EXPECT_NEAR(traj->duration(), T_exact, 0.02 * T_exact);

  const Ratios m = sampleJointRatios(*traj, vlim, alim, Vector());
  EXPECT_LE(m.v, 1.0 + 1e-4);
  EXPECT_LE(m.a, 1.0 + 1e-4);
  EXPECT_LT(traj->evalSingle(0.0, 1).cwiseAbs().maxCoeff(), 1e-9);
  EXPECT_LT(traj->evalSingle(traj->duration(), 1).cwiseAbs().maxCoeff(), 1e-9);
}

TEST(TimeOpt, MatchesSCurveTime) {
  const Vector q0 = Vector::Zero(2);
  const Vector q1 = (Vector(2) << 1.5, 0.75).finished();
  const Vector vlim = Vector::Constant(2, 1.0);
  const Vector alim = Vector::Constant(2, 2.0);
  const Vector jlim = Vector::Constant(2, 8.0);
  const GeometricPathPtr path = straightLine(q0, q1);
  LinearConstraintPtrs lims = {
      std::make_shared<constraint::JointVelocity>(vlim),
      std::make_shared<constraint::JointAcceleration>(alim),
      std::make_shared<constraint::JointJerk>(jlim),
  };

  const double T_exact = sCurve(1.0, 1.0 / 1.5, 2.0 / 1.5, 8.0 / 1.5);

  for (bool zeroEndA : {true, false}) {
    PlanOptions opts;
    opts.intervals = 100;
    opts.timeopt.zero_end_acceleration = zeroEndA;
    algorithm::TimeOpt algo(path, lims, opts);
    ASSERT_EQ(algo.computePathParameterization(), ReturnCode::OK)
        << "zeroEndA=" << zeroEndA << " msg=" << algo.parameterizationData().message;
    const ParameterizerPtr traj = algo.makeParameterizer();
    ASSERT_NE(traj, nullptr);
    EXPECT_TRUE(traj->validate());

    const Ratios m = sampleJointRatios(*traj, vlim, alim, jlim);
    EXPECT_LE(m.v, 1.0 + 1e-4) << "zeroEndA=" << zeroEndA;
    EXPECT_LE(m.a, 1.0 + 1e-4) << "zeroEndA=" << zeroEndA;
    EXPECT_LE(m.j, 1.0 + 1e-4) << "zeroEndA=" << zeroEndA;
    EXPECT_LT(traj->evalSingle(0.0, 1).cwiseAbs().maxCoeff(), 1e-9);
    EXPECT_LT(traj->evalSingle(traj->duration(), 1).cwiseAbs().maxCoeff(), 1e-9);
    if (zeroEndA) {
      EXPECT_LT(traj->evalSingle(0.0, 2).cwiseAbs().maxCoeff(), 1e-9);
      EXPECT_LT(traj->evalSingle(traj->duration(), 2).cwiseAbs().maxCoeff(), 1e-9);
      EXPECT_GE(traj->duration(), T_exact * 0.999);
      EXPECT_LE(traj->duration(), T_exact * 1.05);
    } else {
      EXPECT_LE(traj->duration(), T_exact * 1.05);
    }
  }
}

TEST(TimeOpt, WavyMultiDofSplinesAndPaths) {
  const Vector vlim = Vector::Constant(6, 2.0);
  const Vector alim = Vector::Constant(6, 5.0);
  const Vector jlim = Vector::Constant(6, 20.0);
  LinearConstraintPtrs lims2 = {
      std::make_shared<constraint::JointVelocity>(vlim),
      std::make_shared<constraint::JointAcceleration>(alim),
  };
  LinearConstraintPtrs lims3 = {
      std::make_shared<constraint::JointVelocity>(vlim),
      std::make_shared<constraint::JointAcceleration>(alim),
      std::make_shared<constraint::JointJerk>(jlim),
  };

  for (BoundaryCond bc : {BoundaryCond::Clamped, BoundaryCond::NotAKnot, BoundaryCond::Natural}) {
    const GeometricPathPtr path = wavySpline(6, 6, 7, bc);
    PlanResult rRef =
        plan(path, lims3, PlanOptions{}.withAlgorithm(PlanOptions::Algorithm::TOPPRA3));
    ASSERT_TRUE(rRef.ok());

    PlanResult rOpt =
        plan(path, lims3, PlanOptions{}.withAlgorithm(PlanOptions::Algorithm::TimeOpt));
    ASSERT_TRUE(rOpt.ok()) << "message=" << rOpt.data.message;
    ASSERT_NE(rOpt.trajectory, nullptr);
    EXPECT_TRUE(rOpt.trajectory->validate());
    const Ratios m = sampleJointRatios(*rOpt.trajectory, vlim, alim, jlim);
    EXPECT_LE(m.v, 1.0 + 1e-4);
    EXPECT_LE(m.a, 1.0 + 1e-4);
    EXPECT_LE(m.j, 1.0 + 1e-4);
    EXPECT_LE(rOpt.trajectory->duration(), rRef.trajectory->duration() * 1.15);
  }

  // Blended waypoints (C2 smooth bends) with 3rd-order limits.
  {
    const Vectors wps = randomWaypoints(5, 6, 13);
    const GeometricPathPtr blended = PiecewisePolyPath::blendedWaypoints(wps, 0.15);
    PlanResult rOpt =
        plan(blended, lims3, PlanOptions{}.withAlgorithm(PlanOptions::Algorithm::TimeOpt));
    ASSERT_TRUE(rOpt.ok()) << rOpt.data.message;
    const Ratios m = sampleJointRatios(*rOpt.trajectory, vlim, alim, jlim);
    EXPECT_LE(m.v, 1.0 + 1e-4);
    EXPECT_LE(m.a, 1.0 + 1e-4);
    EXPECT_LE(m.j, 1.0 + 1e-4);
  }

  // C1 CubicHermiteSpline with 2nd-order limits.
  {
    const Vectors wps = randomWaypoints(4, 6, 19);
    const Vectors dqs(4, Vector::Zero(6));
    const GeometricPathPtr hermite =
        PiecewisePolyPath::cubicHermiteSpline(wps, dqs, Vector::LinSpaced(4, 0.0, 1.0));
    PlanResult rOpt =
        plan(hermite, lims2, PlanOptions{}.withAlgorithm(PlanOptions::Algorithm::TimeOpt));
    ASSERT_TRUE(rOpt.ok()) << rOpt.data.message;
    const Ratios m = sampleJointRatios(*rOpt.trajectory, vlim, alim, Vector());
    EXPECT_LE(m.v, 1.0 + 1e-4);
    EXPECT_LE(m.a, 1.0 + 1e-4);
  }
}

TEST(TimeOpt, TorqueAndTorqueRateConstraints) {
  const GeometricPathPtr path = wavySpline(2, 4, 23);
  const auto dyn = planar2LinkDynamics();
  const Vector vlim = Vector::Constant(2, 2.5);
  const Vector alim = Vector::Constant(2, 8.0);
  const Vector tlim = (Vector(2) << 18.0, 8.0).finished();
  const Vector tdlim = (Vector(2) << 60.0, 30.0).finished();

  // 2nd-order torque only (plus velocity).
  {
    LinearConstraintPtrs lims = {
        std::make_shared<constraint::JointVelocity>(vlim),
        std::make_shared<constraint::JointTorque>(dyn, tlim),
    };
    PlanResult res = plan(path, lims, PlanOptions{}.withAlgorithm(PlanOptions::Algorithm::TimeOpt));
    ASSERT_TRUE(res.ok()) << res.data.message;
    const Vector ts = Vector::LinSpaced(4001, 0.0, res.trajectory->duration());
    const Vectors qs = res.trajectory->eval(ts, 0);
    const Vectors qds = res.trajectory->eval(ts, 1);
    const Vectors qdds = res.trajectory->eval(ts, 2);
    double maxTau = 0.0;
    for (Eigen::Index i = 0; i < ts.size(); ++i) {
      const Vector tau = dyn(qs[i], qds[i], qdds[i]);
      maxTau = std::max(maxTau, tau.cwiseQuotient(tlim).cwiseAbs().maxCoeff());
    }
    EXPECT_LE(maxTau, 1.0 + 2e-4);
  }

  // 3rd-order torque + torque rate + velocity + acceleration.
  {
    LinearConstraintPtrs lims = {
        std::make_shared<constraint::JointVelocity>(vlim),
        std::make_shared<constraint::JointAcceleration>(alim),
        std::make_shared<constraint::JointTorque>(dyn, tlim),
        std::make_shared<constraint::JointTorqueRate>(dyn, tdlim),
    };
    PlanResult res = plan(path, lims, PlanOptions{}.withAlgorithm(PlanOptions::Algorithm::TimeOpt));
    ASSERT_TRUE(res.ok()) << res.data.message;
    const Vector ts = Vector::LinSpaced(4001, 0.0, res.trajectory->duration());
    const Vectors qs = res.trajectory->eval(ts, 0);
    const Vectors qds = res.trajectory->eval(ts, 1);
    const Vectors qdds = res.trajectory->eval(ts, 2);
    double maxTau = 0.0;
    double maxTauDot = 0.0;
    Vector prevTau;
    for (Eigen::Index i = 0; i < ts.size(); ++i) {
      const Vector tau = dyn(qs[i], qds[i], qdds[i]);
      maxTau = std::max(maxTau, tau.cwiseQuotient(tlim).cwiseAbs().maxCoeff());
      if (i > 0) {
        const Vector td = (tau - prevTau) / (ts[i] - ts[i - 1]);
        maxTauDot = std::max(maxTauDot, td.cwiseQuotient(tdlim).cwiseAbs().maxCoeff());
      }
      prevTau = tau;
    }
    EXPECT_LE(maxTau, 1.0 + 2e-4);
    EXPECT_LE(maxTauDot, 1.0 + 2e-3);
  }
}

TEST(TimeOpt, ToolConstraintsAxisAndNorm) {
  const Vectors wps = {
      (Vector(2) << 0.2, 0.4).finished(),
      (Vector(2) << 0.9, 1.1).finished(),
      (Vector(2) << 1.4, 0.3).finished(),
      (Vector(2) << 0.5, -0.5).finished(),
  };
  const GeometricPathPtr path = PiecewisePolyPath::cubicSpline(
      wps, Vector::LinSpaced(4, 0.0, 1.0), {BoundaryCond::Clamped, BoundaryCond::Clamped});
  const Vector jv = Vector::Constant(2, 4.0);
  const Vector ja = Vector::Constant(2, 12.0);
  const Vector tv = Vector::Constant(2, 1.0);
  const Vector ta = Vector::Constant(2, 3.0);
  const Vector tj = Vector::Constant(2, 15.0);

  // Per-axis and norm tool limits under strictPlanOptions() (both 2nd-order and 3rd-order)
  // must converge without falling back to large uniform slowdown.
  for (bool thirdOrder : {false, true}) {
    for (bool useNorm : {false, true}) {
      LinearConstraintPtrs lims = {
          std::make_shared<constraint::JointVelocity>(jv),
          std::make_shared<constraint::JointAcceleration>(ja),
      };
      if (useNorm) {
        lims.push_back(std::make_shared<constraint::ToolVelocityNorm>(planar2LinkToolVel, 0.8));
        lims.push_back(std::make_shared<constraint::ToolAccelerationNorm>(planar2LinkToolAcc, 2.5));
        if (thirdOrder) {
          lims.push_back(std::make_shared<constraint::ToolJerkNorm>(planar2LinkToolJerk, 12.0));
        }
      } else {
        lims.push_back(std::make_shared<constraint::ToolVelocity>(planar2LinkToolVel, tv));
        lims.push_back(std::make_shared<constraint::ToolAcceleration>(planar2LinkToolAcc, ta));
        if (thirdOrder) {
          lims.push_back(std::make_shared<constraint::ToolJerk>(planar2LinkToolJerk, tj));
        }
      }
      const PlanOptions refOpts = strictPlanOptions();
      const PlanOptions toOpts = refOpts.withAlgorithm(PlanOptions::Algorithm::TimeOpt);
      const PlanResult res = plan(path, lims, toOpts);
      const PlanResult ref = plan(path, lims, refOpts);
      ASSERT_TRUE(res.ok()) << "3rd=" << thirdOrder << " norm=" << useNorm << " "
                            << res.data.message;
      ASSERT_TRUE(ref.ok()) << ref.data.message;
      EXPECT_TRUE(res.data.limits_satisfied);
      ASSERT_TRUE(res.data.max_limit_ratio.has_value());
      EXPECT_LE(*res.data.max_limit_ratio, 1.0 + toOpts.enforcement.tolerance);
      EXPECT_LE(res.data.time_scaling, 1.005);
      EXPECT_LE(res.trajectory->duration(), ref.trajectory->duration() * 1.06);
    }
  }
}

TEST(TimeOpt, AsymmetricAndPathVaryingLimits) {
  const GeometricPathPtr path = wavySpline(3, 5, 31);
  const Vector vlo = (Vector(3) << -0.8, -1.5, -1.0).finished();
  const Vector vhi = (Vector(3) << 1.5, 0.7, 2.0).finished();
  const Vector alo = (Vector(3) << -3.0, -2.0, -4.0).finished();
  const Vector ahi = (Vector(3) << 2.0, 4.0, 2.5).finished();
  const Vector jlo = (Vector(3) << -15.0, -10.0, -12.0).finished();
  const Vector jhi = (Vector(3) << 10.0, 18.0, 14.0).finished();

  // Stepped velocity zone in [0.35, 0.65] at 0.3x speed.
  const Vector pos = (Vector(6) << 0.0, 0.35, 0.35, 0.65, 0.65, 1.0).finished();
  const Vector fac = (Vector(6) << 1.0, 1.0, 0.3, 0.3, 1.0, 1.0).finished();
  LinearConstraintPtrs lims = {
      std::make_shared<constraint::JointVelocity>(constraint::Limits(vlo, vhi).scaled(pos, fac)),
      std::make_shared<constraint::JointAcceleration>(constraint::Limits(alo, ahi)),
      std::make_shared<constraint::JointJerk>(constraint::Limits(jlo, jhi)),
  };

  PlanResult res = plan(path, lims, PlanOptions{}.withAlgorithm(PlanOptions::Algorithm::TimeOpt));
  ASSERT_TRUE(res.ok()) << res.data.message;
  EXPECT_TRUE(res.data.limits_satisfied);
  ASSERT_TRUE(res.data.max_limit_ratio.has_value());
  EXPECT_LE(*res.data.max_limit_ratio, 1.0 + 1e-4);

  const Vector ts = Vector::LinSpaced(4001, 0.0, res.trajectory->duration());
  Vector ss, ssd, ssdd, ssddd;
  res.trajectory->evalPathPosition(ts, ss, ssd, ssdd, ssddd);
  const Vectors qds = res.trajectory->eval(ts, 1);
  for (Eigen::Index i = 0; i < ts.size(); ++i) {
    if (ss[i] > 0.36 && ss[i] < 0.64) {
      for (int d = 0; d < 3; ++d) {
        EXPECT_GE(qds[i][d], 0.3 * vlo[d] * (1.0 + 2e-3));
        EXPECT_LE(qds[i][d], 0.3 * vhi[d] * (1.0 + 2e-3));
      }
    }
  }
}

TEST(TimeOpt, InteriorLowerVelocityBoundTriggersPhaseI) {
  const GeometricPathPtr path = straightLine(Vector::Zero(1), Vector::Ones(1));

  struct MidLowerBound : LinearConstraint {
    explicit MidLowerBound(double xMin) : LinearConstraint(0, 0, true, false, true), xMin(xMin) {}
    void computeParamsImpl(const GeometricPath&, const Vector& grid, Vectors&, Vectors&, Vectors&,
                           Matrices&, Vectors&, Bounds&, Bounds& xbound) const override {
      for (Eigen::Index i = 0; i < grid.size(); ++i) {
        if (std::abs(grid[i] - 0.5) < 1e-12) xbound[i] = Bound(xMin, 10.0);
      }
    }
    double xMin;
  };

  // Feasible interior lower bound: |u| <= 1 allows x(0.5) up to 1.0; require x(0.5) >= 0.5.
  {
    PlanOptions opts;
    opts.intervals = 20;
    algorithm::TimeOpt algo(
        path,
        {std::make_shared<MidLowerBound>(0.5),
         std::make_shared<constraint::JointAcceleration>(Vector::Constant(1, 1.0))},
        opts);
    ASSERT_EQ(algo.computePathParameterization(), ReturnCode::OK)
        << algo.parameterizationData().message;
    const auto& d = algo.parameterizationData();
    EXPECT_GE(d.path_velocities_squared[10], 0.5 - 1e-4);
  }

  // Infeasible interior lower bound: |u| <= 1 cannot reach x(0.5) >= 1.5 from rest.
  {
    PlanOptions opts;
    opts.intervals = 20;
    algorithm::TimeOpt algo(
        path,
        {std::make_shared<MidLowerBound>(1.5),
         std::make_shared<constraint::JointAcceleration>(Vector::Constant(1, 1.0))},
        opts);
    EXPECT_NE(algo.computePathParameterization(), ReturnCode::OK);
  }
}

TEST(TimeOpt, StationaryInfeasibleAndInvalidInputs) {
  const Vector vlim = Vector::Constant(2, 1.0);
  const Vector alim = Vector::Constant(2, 2.0);

  // Stationary path.
  {
    const GeometricPathPtr stat = straightLine(Vector::Ones(2), Vector::Ones(2));
    PlanResult res = plan(stat,
                          {std::make_shared<constraint::JointVelocity>(vlim),
                           std::make_shared<constraint::JointAcceleration>(alim)},
                          PlanOptions{}.withAlgorithm(PlanOptions::Algorithm::TimeOpt));
    EXPECT_TRUE(res.ok());
    EXPECT_TRUE(res.data.stationary);
    EXPECT_EQ(res.trajectory->duration(), 0.0);
  }

  // Gravity exceeds torque limit at rest.
  {
    const GeometricPathPtr path = straightLine(Vector::Zero(2), Vector::Constant(2, 0.5));
    const auto dyn = planar2LinkDynamics();
    PlanResult res =
        plan(path,
             {std::make_shared<constraint::JointVelocity>(vlim),
              std::make_shared<constraint::JointTorque>(dyn, Vector::Constant(2, 1.0))},
             PlanOptions{}.withAlgorithm(PlanOptions::Algorithm::TimeOpt));
    EXPECT_FALSE(res.ok());
    EXPECT_EQ(res.status(), ReturnCode::ERR_FAIL_CONTROLLABLE);
  }

  // Velocity lower bound excludes rest.
  {
    const GeometricPathPtr path = straightLine(Vector::Zero(1), Vector::Ones(1));
    PlanResult res =
        plan(path,
             {std::make_shared<constraint::JointVelocity>(
                  constraint::Limits(Vector::Constant(1, 0.5), Vector::Constant(1, 1.0))),
              std::make_shared<constraint::JointAcceleration>(Vector::Constant(1, 2.0))},
             PlanOptions{}.withAlgorithm(PlanOptions::Algorithm::TimeOpt));
    EXPECT_FALSE(res.ok());
  }

  // Invalid TimeOptOptions.
  const GeometricPathPtr path = straightLine(Vector::Zero(2), Vector::Ones(2));
  LinearConstraintPtrs lims = {
      std::make_shared<constraint::JointVelocity>(vlim),
      std::make_shared<constraint::JointAcceleration>(alim),
  };
  {
    PlanOptions bad = PlanOptions{}.withAlgorithm(PlanOptions::Algorithm::TimeOpt);
    bad.timeopt.max_iterations = 0;
    EXPECT_EQ(plan(path, lims, bad).status(), ReturnCode::ERR_INVALID_INPUT);
  }
  {
    PlanOptions bad = PlanOptions{}.withAlgorithm(PlanOptions::Algorithm::TimeOpt);
    bad.timeopt.tolerance = -1e-4;
    EXPECT_EQ(plan(path, lims, bad).status(), ReturnCode::ERR_INVALID_INPUT);
    bad.timeopt.tolerance = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(plan(path, lims, bad).status(), ReturnCode::ERR_INVALID_INPUT);
  }
  {
    PlanOptions bad = PlanOptions{}.withAlgorithm(PlanOptions::Algorithm::TimeOpt);
    bad.timeopt.num_control_points = 3;
    EXPECT_EQ(plan(path, lims, bad).status(), ReturnCode::ERR_INVALID_INPUT);
  }
  {
    PlanOptions bad = PlanOptions{}.withAlgorithm(PlanOptions::Algorithm::TimeOpt);
    bad.timeopt.samples_per_span = -1;
    EXPECT_EQ(plan(path, lims, bad).status(), ReturnCode::ERR_INVALID_INPUT);
  }
  {
    PlanOptions bad = PlanOptions{}.withAlgorithm(PlanOptions::Algorithm::TimeOpt);
    bad.timeopt.intervals_per_segment = -1;
    EXPECT_EQ(plan(path, lims, bad).status(), ReturnCode::ERR_INVALID_INPUT);
  }
}

TEST(TimeOpt, PlanApiDurationCycleTimeControlsAndOutputs) {
  const GeometricPathPtr path = wavySpline(4, 5, 41);
  const Vector vlim = Vector::Constant(4, 1.5);
  const Vector alim = Vector::Constant(4, 4.0);
  const Vector jlim = Vector::Constant(4, 18.0);
  LinearConstraintPtrs lims = {
      std::make_shared<constraint::JointVelocity>(vlim),
      std::make_shared<constraint::JointAcceleration>(alim),
      std::make_shared<constraint::JointJerk>(jlim),
  };

  // Fast and strict presets with TimeOpt.
  const PlanResult rFast =
      plan(path, lims, fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::TimeOpt));
  ASSERT_TRUE(rFast.ok()) << rFast.data.message;
  const PlanResult rStrict =
      plan(path, lims, strictPlanOptions().withAlgorithm(PlanOptions::Algorithm::TimeOpt));
  ASSERT_TRUE(rStrict.ok()) << rStrict.data.message;
  EXPECT_TRUE(rStrict.data.limits_satisfied);
  EXPECT_LE(*rStrict.data.max_limit_ratio, 1.0 + 1e-4);

  // Target duration > minimum_duration.
  const double target = rStrict.trajectory->duration() * 1.4;
  const PlanResult rDur =
      plan(path, lims,
           PlanOptions{}.withAlgorithm(PlanOptions::Algorithm::TimeOpt).withDuration(target));
  ASSERT_TRUE(rDur.ok()) << rDur.data.message;
  EXPECT_NEAR(rDur.trajectory->duration(), target, 1e-4);

  // Target duration < minimum_duration fails with ERR_TARGET_DURATION.
  const PlanResult rShort = plan(path, lims,
                                 PlanOptions{}
                                     .withAlgorithm(PlanOptions::Algorithm::TimeOpt)
                                     .withDuration(rStrict.trajectory->duration() * 0.25));
  EXPECT_EQ(rShort.status(), ReturnCode::ERR_TARGET_DURATION);

  // Cycle time quantization.
  const PlanResult rCycle = plan(
      path, lims, PlanOptions{}.withAlgorithm(PlanOptions::Algorithm::TimeOpt).withCycleTime(0.01));
  ASSERT_TRUE(rCycle.ok()) << rCycle.data.message;
  const double ticks = rCycle.trajectory->duration() / 0.01;
  EXPECT_NEAR(ticks, std::round(ticks), 1e-9);

  // Explicit reduced B-spline control point counts (L < N).
  for (int L : {12, 24}) {
    PlanOptions opts = PlanOptions{}.withAlgorithm(PlanOptions::Algorithm::TimeOpt);
    opts.intervals = 80;
    opts.timeopt.num_control_points = L;
    const PlanResult rL = plan(path, lims, opts);
    ASSERT_TRUE(rL.ok()) << "L=" << L << " msg=" << rL.data.message;
    const Ratios m = sampleJointRatios(*rL.trajectory, vlim, alim, jlim);
    EXPECT_LE(m.v, 1.0 + 1e-4);
    EXPECT_LE(m.a, 1.0 + 1e-4);
    EXPECT_LE(m.j, 1.0 + 1e-4);
  }

  // Smaller intervals_per_segment proposes fewer gridpoints while still satisfying limits.
  {
    PlanOptions fineOpts = fastPlanOptions().withAlgorithm(PlanOptions::Algorithm::TimeOpt);
    PlanOptions coarseOpts = fineOpts;
    coarseOpts.timeopt.intervals_per_segment = 5;
    const PlanResult rFine = plan(path, lims, fineOpts);
    const PlanResult rCoarse = plan(path, lims, coarseOpts);
    ASSERT_TRUE(rFine.ok()) << rFine.data.message;
    ASSERT_TRUE(rCoarse.ok()) << rCoarse.data.message;
    EXPECT_TRUE(rCoarse.data.limits_satisfied);
    EXPECT_LT(rCoarse.data.gridpoints.size(), rFine.data.gridpoints.size());
    const Ratios m = sampleJointRatios(*rCoarse.trajectory, vlim, alim, jlim);
    EXPECT_LE(m.v, 1.0 + coarseOpts.enforcement.tolerance + 1e-4);
    EXPECT_LE(m.a, 1.0 + coarseOpts.enforcement.tolerance + 1e-4);
    EXPECT_LE(m.j, 1.0 + coarseOpts.enforcement.tolerance + 1e-4);
    EXPECT_LE(rCoarse.trajectory->duration(), rFine.trajectory->duration() * 1.1);
  }

  // ConstAccel output on 2nd-order problem + computeFeasibleSets().
  {
    LinearConstraintPtrs lims2 = {
        std::make_shared<constraint::JointVelocity>(vlim),
        std::make_shared<constraint::JointAcceleration>(alim),
    };
    PlanOptions opts;
    opts.intervals = 60;
    opts.output = OutputType::ConstAccel;
    algorithm::TimeOpt algo(path, lims2, opts);
    ASSERT_EQ(algo.computePathParameterization(), ReturnCode::OK);
    ASSERT_EQ(algo.computeFeasibleSets(), ReturnCode::OK);
    const auto& d = algo.parameterizationData();
    EXPECT_EQ(d.feasible_sets.rows(), 61);
    EXPECT_EQ(d.feasible_sets.cols(), 2);
    const ParameterizerPtr traj = algo.makeParameterizer();
    ASSERT_NE(traj, nullptr);
    EXPECT_TRUE(traj->validate());
    const Ratios m = sampleJointRatios(*traj, vlim, alim, Vector());
    EXPECT_LE(m.v, 1.0 + 1e-4);
    EXPECT_LE(m.a, 1.0 + 1e-4);
  }
}

TEST(TimeOpt, ExtremeEndpointSpanRatio) {
  // Tiny sub-millimeter legs at both ends separated by a large wrist flip cause
  // geometrically refined endpoint intervals to have normalized Greville abscissae < 1e-6.
  Vectors wps;
  Vector q = Vector::Zero(6);
  wps.push_back(q);
  for (int i = 1; i <= 6; ++i) {
    q += Vector::Constant(6, 5e-4 * ((i % 2) ? 1.0 : -0.6));
    wps.push_back(q);
  }
  q[4] -= 1.8;
  q[3] -= 0.7;
  wps.push_back(q);
  for (int i = 1; i <= 5; ++i) {
    q += Vector::Constant(6, 5e-4 * ((i % 2) ? -0.8 : 0.9));
    wps.push_back(q);
  }
  const GeometricPathPtr path = PiecewisePolyPath::blendedWaypoints(wps, 0.01);
  const Vector vlim = Vector::Constant(6, 2.0);
  const Vector alim = Vector::Constant(6, 6.0);
  const Vector jlim = Vector::Constant(6, 80.0);
  LinearConstraintPtrs lims = {
      std::make_shared<constraint::JointVelocity>(vlim),
      std::make_shared<constraint::JointAcceleration>(alim),
      std::make_shared<constraint::JointJerk>(jlim),
  };

  for (const PlanOptions& preset : {fastPlanOptions(), strictPlanOptions()}) {
    const PlanResult res = plan(path, lims, preset.withAlgorithm(PlanOptions::Algorithm::TimeOpt));
    ASSERT_TRUE(res.ok()) << res.data.message;
    EXPECT_TRUE(res.data.limits_satisfied);
    EXPECT_LT(res.data.gridpoints.size(), 1000);
    const Ratios m = sampleJointRatios(*res.trajectory, vlim, alim, jlim);
    EXPECT_LE(m.v, 1.0 + preset.enforcement.tolerance + 1e-4);
    EXPECT_LE(m.a, 1.0 + preset.enforcement.tolerance + 1e-4);
    EXPECT_LE(m.j, 1.0 + preset.enforcement.tolerance + 1e-4);
  }

  // Extreme 1e-5 endpoint knot spacing next to 0.5 interior spans: Hessian diagonals differ by
  // many orders of magnitude; TimeOpt must not stall and should match TOPPRA3 duration closely.
  Vector ss(7);
  ss << 0.0, 1e-5, 2e-5, 0.5, 0.99998, 0.99999, 1.0;
  Vectors spWps(7);
  for (int i = 0; i < 7; ++i)
    spWps[i] = (Vector(2) << ss[i], 0.2 * std::sin(3.0 * ss[i])).finished();
  const GeometricPathPtr skewPath =
      PiecewisePolyPath::cubicSpline(spWps, ss, {BoundaryCond::Clamped, BoundaryCond::Clamped});
  const Vector v2 = Vector::Constant(2, 1.0), a2 = Vector::Constant(2, 2.0),
               j2 = Vector::Constant(2, 10.0);
  LinearConstraintPtrs lims2 = {
      std::make_shared<constraint::JointVelocity>(v2),
      std::make_shared<constraint::JointAcceleration>(a2),
      std::make_shared<constraint::JointJerk>(j2),
  };
  for (const PlanOptions& preset : {fastPlanOptions(), strictPlanOptions()}) {
    const PlanResult to =
        plan(skewPath, lims2, preset.withAlgorithm(PlanOptions::Algorithm::TimeOpt));
    const PlanResult t3 =
        plan(skewPath, lims2, preset.withAlgorithm(PlanOptions::Algorithm::TOPPRA3));
    ASSERT_TRUE(to.ok()) << to.data.message;
    ASSERT_TRUE(t3.ok()) << t3.data.message;
    EXPECT_TRUE(to.data.limits_satisfied);
    EXPECT_LE(to.trajectory->duration(), t3.trajectory->duration() * 1.05);
  }
}
