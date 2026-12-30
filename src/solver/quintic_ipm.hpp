// Direct nonlinear primal-dual interior-point solver optimizing QuinticSpline
// nodal states u = (x_0, a_0, ..., x_N, a_N), where x_k = sdot_k^2 >= 0 and
// a_k = sddot_k, over exact quartic/quintic interval kinematics with a symmetric
// band-3 (2x2 block-tridiagonal) Cholesky solver.
//
// Why (x_k, a_k) instead of (v_k, a_k):
//   - All 1st/2nd-order knot box constraints (velocity, acceleration, torque, tool
//     accel box) are 100% LINEAR in (x_k, a_k) (zero curvature!).
//   - ToolAccelerationNorm ||p1 a_k + p2 x_k||^2 <= R^2 is a strictly CONVEX ellipsoid.
//   - Interval duration T_k(sqrt(x_0), a_0, sqrt(x_1), a_1) is strictly CONVEX in x.
//   - 3rd-order jerk constraints drop from cubic (v^3) to degree 3/2 (x^{3/2}).
//   - Fixed rest endpoints (x_0 = 0, x_N = 0) are never differentiated w.r.t. x.
//
// All constraints are packed once into flat contiguous arrays (QuinticProblem) so
// every IPM iteration sweeps L2/L3-resident arrays with zero virtual calls, zero
// spline/curve evaluations, and supports O(|W|) local-window warm retries.
#ifndef VEGAM_SOLVER_QUINTIC_IPM_HPP
#define VEGAM_SOLVER_QUINTIC_IPM_HPP

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>
#include <vegam/vegam.hpp>

#include "solver/band3_cholesky.hpp"

namespace vegam {
namespace solver {

/// Precomputed Hermite polynomial basis at normalized time fraction theta in [0, 1].
struct QuinticBasis {
  value_type theta;
  value_type h00, h01, h10, h11;  // sd(theta) = h00 v0 + h01 v1 + T (h10 a0 + h11 a1)
  value_type cd, cb0, cb1;        // sdd(theta) = cd (v1-v0)/T + cb0 a0 + cb1 a1
  value_type ce, cf0, cf1;        // sddd(theta) = (ce (v1-v0)/T + cf0 a0 + cf1 a1) / T
  value_type sv0, sv1, sa0, sa1;  // s(theta)-s_k = T(sv0 v0 + sv1 v1) + T^2(sa0 a0 + sa1 a1)

  static QuinticBasis make(value_type t) {
    const value_type t2 = t * t, t3 = t2 * t, t4 = t3 * t;
    return {t,
            2 * t3 - 3 * t2 + 1,
            -2 * t3 + 3 * t2,
            t3 - 2 * t2 + t,
            t3 - t2,
            6 * t * (1 - t),
            3 * t2 - 4 * t + 1,
            3 * t2 - 2 * t,
            6 - 12 * t,
            6 * t - 4,
            6 * t - 2,
            0.5 * t4 - t3 + t,
            t3 - 0.5 * t4,
            0.25 * t4 - (2.0 / 3.0) * t3 + 0.5 * t2,
            0.25 * t4 - (1.0 / 3.0) * t3};
  }
};

/// Two-sided (or one-sided when invLo == 0 or invHi == 0) 2nd-order box constraint:
///   f = a * sdd + b * sd^2,  sHi = (hi - f) * invHi,  sLo = (lo + f) * invLo.
/// At knots, sd^2 === x_k so f is exact linear in (x_k, a_k).
struct FlatBox2 {
  value_type a, b, lo, hi, invLo, invHi;
};

/// Exact smooth 2nd-order 3D Euclidean norm^2:
///   w = p1 * sdd + p2 * sd^2,  s = 1 - ||w||^2 * invR2  (invR2 < 0 => infeasible R <= 0).
struct FlatNorm2 {
  value_type p1[3], p2[3], invR2;
};

/// Two-sided (or one-sided when invLo == 0 or invHi == 0) 3rd-order box constraint:
///   f = a * sddd + b * sd * sdd + c * sd^3 + e * sd,
///   sHi = (hi - f) * invHi,  sLo = (lo + f) * invLo.
struct FlatBox3 {
  value_type a, b, c, e, lo, hi, invLo, invHi;
};

/// Exact smooth 3rd-order 3D Euclidean norm^2:
///   w = p1 * sddd + (3 * p2) * sd * sdd + p3 * sd^3,  s = 1 - ||w||^2 * invR2.
struct FlatNorm3 {
  value_type p1[3], p2[3], p3[3], invR2;
};

/// One collocation sample inside an interval, indexing into QuinticProblem flat pools.
struct FlatSample {
  QuinticBasis basis;
  value_type vMin = 0.0;
  value_type vMax = infty;
  std::uint32_t box2Begin = 0, box2End = 0;
  std::uint32_t norm2Begin = 0, norm2End = 0;
  std::uint32_t box3Begin = 0, box3End = 0;
  std::uint32_t norm3Begin = 0, norm3End = 0;
};

/// Self-contained flat-array problem description for QuinticIPM.
struct QuinticProblem {
  Eigen::Index N = 0;
  value_type vScale = 1.0;
  value_type pathLength = 1.0;
  Vector deltas;                   // size N
  Vector xLo, xHi;                 // size N + 1 (x_k = v_k^2 bounds)
  Vector aLo, aHi;                 // size N + 1 (a_k bounds)
  std::vector<char> freeX, freeA;  // size N + 1

  // Knot 2nd-order constraint ranges (size N + 1 each).
  std::vector<std::uint32_t> knotBox2Begin, knotBox2End;
  std::vector<std::uint32_t> knotNorm2Begin, knotNorm2End;

  // Interval collocation sample ranges (size N + 1, CSR).
  std::vector<std::uint32_t> sampleBegin;
  std::vector<FlatSample> samples;

  // Contiguous flat constraint pools.
  std::vector<FlatBox2> knotBox2, sampBox2;
  std::vector<FlatNorm2> knotNorm2, sampNorm2;
  std::vector<FlatBox3> sampBox3;
  std::vector<FlatNorm3> sampNorm3;

  // Optional Bernstein degree-4 continuous-interval velocity hull (size 0 or N, empty in fast mode):
  // linear weight w(theta) = (1 - theta) * velW0[k] + theta * velW1[k] enforcing w(theta)*sd(theta) <= 1.
  Vector velW0, velW1;

  // Optional smoothness regularization (empty in fast mode -> pure Band-3).
  // bulgeWeight (size 0 or N): L2 quadratic acceleration arch penalty per interval.
  // knotJumpScale (size 0 or N+1): pseudo-Huber C^3 knot jerk-jump penalty (Band-5).
  Vector bulgeWeight;
  Vector knotJumpScale;
  value_type knotJumpPenalty = 0.0;
  value_type knotJumpHuber = 5e-3;

  void clearPools() {
    knotBox2.clear();
    knotNorm2.clear();
    sampBox2.clear();
    sampNorm2.clear();
    sampBox3.clear();
    sampNorm3.clear();
    samples.clear();
  }
};

/// Exact QuinticSpline kinematics and derivatives in (x_0, a_0, x_1, a_1) with v = sqrt(x).
struct IntervalKinematicsX {
  value_type D = 0, x0 = 0, a0 = 0, x1 = 0, a1 = 0;
  value_type v0 = 0, v1 = 0, iv0 = 0, iv1 = 0;  // iv = 1 / (2 v) = dv / dx
  value_type beta = 0, alpha = 0, M = 0, T = 0, invT = 0, invT2 = 0, dv = 0;
  value_type P1 = 0, P2 = 0;
  std::array<value_type, 4> gTv{};  // grad T w.r.t. (v0, a0, v1, a1)
  std::array<value_type, 4> gTx{};  // grad T w.r.t. (x0, a0, x1, a1)

  bool compute(value_type D_, value_type x0_, value_type a0_, value_type x1_, value_type a1_,
               bool checkP1, bool checkP2) {
    if (x0_ < 0.0 || x1_ < 0.0) return false;
    D = D_;
    x0 = x0_;
    a0 = a0_;
    x1 = x1_;
    a1 = a1_;
    v0 = std::sqrt(x0);
    v1 = std::sqrt(x1);
    beta = 0.5 * (v0 + v1);
    alpha = (a0 - a1) / 12.0;
    const value_type disc = beta * beta + 4.0 * alpha * D;
    if (!(beta > 0.0) || !(disc > 0.0)) return false;
    M = std::sqrt(disc);
    const value_type denom = beta + M;
    if (!(denom > 0.0) || !std::isfinite(M)) return false;
    T = (2.0 * D) / denom;
    if (!(T > 0.0) || !std::isfinite(T)) return false;
    P1 = v0 + (a0 * T) / 3.0;
    P2 = v1 - (a1 * T) / 3.0;
    if ((checkP1 && !(P1 > 0.0)) || (checkP2 && !(P2 > 0.0))) return false;
    iv0 = x0 > 0.0 ? (0.5 / v0) : 0.0;
    iv1 = x1 > 0.0 ? (0.5 / v1) : 0.0;
    invT = 1.0 / T;
    invT2 = invT * invT;
    dv = (v1 - v0) * invT;
    const value_type gV = -0.5 * T / M;
    const value_type gA = -(T * T) / (12.0 * M);
    gTv = {gV, gA, gV, -gA};
    gTx = {gV * iv0, gA, gV * iv1, -gA};
    return true;
  }

  /// Evaluate exact (sd, sdd, sddd) at basis point b.
  void evalSample(const QuinticBasis& b, value_type& sd, value_type& sdd, value_type& sddd) const {
    if (b.theta <= 0.0) {
      sd = v0;
      sdd = a0;
      sddd = (6.0 * dv - 4.0 * a0 - 2.0 * a1) * invT;
      return;
    }
    if (b.theta >= 1.0) {
      sd = v1;
      sdd = a1;
      sddd = (-6.0 * dv + 2.0 * a0 + 4.0 * a1) * invT;
      return;
    }
    sd = b.h00 * v0 + b.h01 * v1 + T * (b.h10 * a0 + b.h11 * a1);
    sdd = b.cd * dv + b.cb0 * a0 + b.cb1 * a1;
    sddd = (b.ce * dv + b.cf0 * a0 + b.cf1 * a1) * invT;
  }

  /// Compute 3x4 Jacobian Jv w.r.t. (v0, a0, v1, a1) and Jx w.r.t. (x0, a0, x1, a1).
  /// Rows: 0 = sd, 1 = sdd, 2 = sddd.
  void sampleJacobian(const QuinticBasis& b, value_type Jv[3][4], value_type Jx[3][4]) const {
    const value_type Nj = b.ce * dv + b.cf0 * a0 + b.cf1 * a1;
    const value_type ceT2 = b.ce * invT2;
    const value_type jT = (Nj + b.ce * dv) * invT2;
    Jv[2][0] = -ceT2 - jT * gTv[0];
    Jv[2][1] = b.cf0 * invT - jT * gTv[1];
    Jv[2][2] = ceT2 - jT * gTv[2];
    Jv[2][3] = b.cf1 * invT - jT * gTv[3];

    if (b.theta <= 0.0) {
      Jv[0][0] = 1.0;
      Jv[0][1] = Jv[0][2] = Jv[0][3] = 0.0;
      Jv[1][0] = 0.0;
      Jv[1][1] = 1.0;
      Jv[1][2] = Jv[1][3] = 0.0;
    } else if (b.theta >= 1.0) {
      Jv[0][0] = Jv[0][1] = 0.0;
      Jv[0][2] = 1.0;
      Jv[0][3] = 0.0;
      Jv[1][0] = Jv[1][1] = Jv[1][2] = 0.0;
      Jv[1][3] = 1.0;
    } else {
      const value_type Ca = b.h10 * a0 + b.h11 * a1;
      Jv[0][0] = b.h00 + Ca * gTv[0];
      Jv[0][1] = T * b.h10 + Ca * gTv[1];
      Jv[0][2] = b.h01 + Ca * gTv[2];
      Jv[0][3] = T * b.h11 + Ca * gTv[3];
      const value_type cddvT = b.cd * dv * invT;
      const value_type cdT = b.cd * invT;
      Jv[1][0] = -cdT - cddvT * gTv[0];
      Jv[1][1] = b.cb0 - cddvT * gTv[1];
      Jv[1][2] = cdT - cddvT * gTv[2];
      Jv[1][3] = b.cb1 - cddvT * gTv[3];
    }

    for (int r = 0; r < 3; ++r) {
      Jx[r][0] = Jv[r][0] * iv0;
      Jx[r][1] = Jv[r][1];
      Jx[r][2] = Jv[r][2] * iv1;
      Jx[r][3] = Jv[r][3];
    }
  }

  /// Fast specialized projection of symmetric 3x3 W into 4x4 Hloc when theta <= 0
  /// (Jx[0] = [iv0,0,0,0], Jx[1] = [0,1,0,0], Jx[2] = j2[0..3]) or theta >= 1
  /// (Jx[0] = [0,0,iv1,0], Jx[1] = [0,0,0,1], Jx[2] = j2[0..3]).
  static void project3x4Endpoint(int iV, int iA, value_type iv, const value_type j2[4],
                                 const value_type W[3][3], value_type Hloc[4][4]) {
    const value_type w00 = W[0][0], w10 = W[1][0], w11 = W[1][1];
    const value_type w20 = W[2][0], w21 = W[2][1], w22 = W[2][2];
    // (0,0), (1,0), (1,1) terms directly on (iV, iA)
    Hloc[iV][iV] += iv * iv * w00;
    Hloc[iA][iV] += iv * w10;
    Hloc[iA][iA] += w11;
    // Cross terms between (iV, iA) and j2
    const value_type ivW20 = iv * w20;
    for (int c = 0; c < 4; ++c) {
      const value_type tV = ivW20 * j2[c];
      const value_type tA = w21 * j2[c];
      if (iV >= c)
        Hloc[iV][c] += tV;
      else
        Hloc[c][iV] += tV;
      if (iA >= c)
        Hloc[iA][c] += tA;
      else
        Hloc[c][iA] += tA;
    }
    Hloc[iV][iV] += ivW20 * j2[iV];
    Hloc[iA][iA] += w21 * j2[iA];
    // Rank-1 outer product w22 * j2 * j2^T
    for (int r = 0; r < 4; ++r) {
      const value_type wr = w22 * j2[r];
      for (int c = 0; c <= r; ++c) Hloc[r][c] += wr * j2[c];
    }
  }

  /// Accumulate exact 2nd-order kinematic curvature scalars of (w0 * sd + w1 * sdd + w2 * sddd)
  /// into interval-level rank-2 accumulators (collapsed once per interval instead of per sample).
  void accumKinematicCurvature(const QuinticBasis& b, const value_type Jv[3][4], value_type w0,
                               value_type w1, value_type w2, value_type& sumHT, value_type& sumGG,
                               value_type sumVec[4], value_type& sumGV0, value_type& sumGV1) const {
    const value_type Nj = b.ce * dv + b.cf0 * a0 + b.cf1 * a1;
    if (b.theta <= 0.0 || b.theta >= 1.0) {
      const bool atStart = b.theta <= 0.0;
      sumHT -= w2 * ((Nj + b.ce * dv) * invT2);
      sumGG += w2 * ((4.0 * b.ce * dv + 2.0 * Nj) * invT2 * invT);
      const value_type q0 = w2 * (2.0 * b.ce * invT2 * invT);
      sumVec[0] += q0;
      sumVec[1] -= w2 * (b.cf0 * invT2);
      sumVec[2] -= q0;
      sumVec[3] -= w2 * (b.cf1 * invT2);
      sumGV0 += (atStart ? w0 : 0.0) + w2 * Jv[2][0];
      sumGV1 += (atStart ? 0.0 : w0) + w2 * Jv[2][2];
      return;
    }
    const value_type Ca = b.h10 * a0 + b.h11 * a1;
    sumHT += w0 * Ca - w1 * (b.cd * dv * invT) - w2 * ((Nj + b.ce * dv) * invT2);
    sumGG += w1 * (2.0 * b.cd * dv * invT2) + w2 * ((4.0 * b.ce * dv + 2.0 * Nj) * invT2 * invT);
    const value_type q0 = w1 * (b.cd * invT2) + w2 * (2.0 * b.ce * invT2 * invT);
    sumVec[0] += q0;
    sumVec[1] += w0 * b.h10 - w2 * (b.cf0 * invT2);
    sumVec[2] -= q0;
    sumVec[3] += w0 * b.h11 - w2 * (b.cf1 * invT2);
    sumGV0 += w0 * Jv[0][0] + w1 * Jv[1][0] + w2 * Jv[2][0];
    sumGV1 += w0 * Jv[0][2] + w1 * Jv[1][2] + w2 * Jv[2][2];
  }
};

class QuinticIPM {
 public:
  enum class Status { Optimal, MaxIterations, InitialInfeasible, NumericalFailure };

  struct ActiveSet {
    std::vector<std::uint8_t> k2, kn2, s2, sn2, s3, sn3;
    std::vector<char> knotDirty, ivDirty;
    void clear() {
      k2.clear();
      kn2.clear();
      s2.clear();
      sn2.clear();
      s3.clear();
      sn3.clear();
      knotDirty.clear();
      ivDirty.clear();
    }
    bool matches(const QuinticProblem& p) const {
      return k2.size() == p.knotBox2.size() && kn2.size() == p.knotNorm2.size() &&
             s2.size() == p.sampBox2.size() && sn2.size() == p.sampNorm2.size() &&
             s3.size() == p.sampBox3.size() && sn3.size() == p.sampNorm3.size();
    }
  };

  struct Options {
    int max_iterations = 50;
    value_type tolerance = 1e-4;
    bool warm_start = false;
    bool stop_at_first_valid = false;
    bool use_exact_hessian = true;
    value_type init_barrier = 0.0;  // <= 0 selects default cold (0.60) / warm barrier
    const ActiveSet* warm_active_set = nullptr;
  };

  void exportActiveSet(ActiveSet& out) const {
    auto strip = [](const std::vector<std::uint8_t>& src, std::vector<std::uint8_t>& dst) {
      dst.resize(src.size());
      for (std::size_t i = 0; i < src.size(); ++i) dst[i] = src[i] & 0x0Fu;
    };
    strip(m_actK2, out.k2);
    strip(m_actKN2, out.kn2);
    strip(m_actS2, out.s2);
    strip(m_actSN2, out.sn2);
    strip(m_actS3, out.s3);
    strip(m_actSN3, out.sn3);
  }

  struct PhaseIResult {
    bool feasible = false;
    Eigen::Index worstKnot = -1;
    value_type maxViolation = 0.0;
  };

  int iterations() const { return m_iterations; }
  value_type finalGap() const { return m_finalGap; }
  value_type finalObjective() const { return m_finalObj; }
  Eigen::Index constraintCount() const { return m_numConstraints; }

  /// Solve the QuinticProblem over (x_k, a_k). Automatically restricts work to the active
  /// knot/interval subset defined by (prob.freeX, prob.freeA) for O(|W|) local retries,
  /// and uses an exact active working-set outer loop on large problems.
  Status solve(const QuinticProblem& prob, Vector& x, Vector& a, const Options& opts);

  /// Exact 1-step time scaling: largest gamma in (0, 1] such that (gamma^2 * x, gamma^2 * a)
  /// satisfies every constraint in `prob`. If `ivGamma` is non-null, also records the per-interval
  /// (and adjacent knot) max feasible scale in `ivGamma` (size N) for local cold-start clamping.
  value_type computeMaxFeasibleScale(const QuinticProblem& prob, const Vector& x, const Vector& a,
                                     bool& restFeasible, Vector* ivGamma = nullptr) const;

  /// Damped Gauss-Newton Phase-I feasibility restoration (respects active window!).
  PhaseIResult solvePhaseI(const QuinticProblem& prob, Vector& x, Vector& a, int maxIterations = 40,
                           const std::vector<char>* freeXOverride = nullptr,
                           const std::vector<char>* freeAOverride = nullptr,
                           std::vector<char>* violatedKnots = nullptr);

 private:
  /// Pre-scaled one-sided branchless constraint rows for fast L1/L2-resident IPM sweeps.
  struct WorkBox2 {
    value_type a, b, rhs;  // s = rhs - (a * sdd + b * sd^2) > 0
  };
  struct WorkBox3 {
    value_type a, b, c, e, rhs;  // s = rhs - (a * sddd + b * sd*sdd + c * sd^3 + e * sd) > 0
  };
  struct CompactWork {
    std::vector<std::uint32_t> knotBox2Begin, knotBox2End;    // indexed by activeKnots
    std::vector<std::uint32_t> knotNorm2Begin, knotNorm2End;  // indexed by activeKnots
    std::vector<std::uint32_t> sampleBegin;                   // indexed by activeIntervals (+1)
    std::vector<FlatSample> samples;
    std::vector<WorkBox2> knotBox2, sampBox2;
    std::vector<FlatNorm2> knotNorm2, sampNorm2;
    std::vector<WorkBox3> sampBox3;
    std::vector<FlatNorm3> sampNorm3;
  };

  // Active window description (for O(|W|) local retries or full-grid solves).
  struct ActiveWindow {
    Eigen::Index kBegin = 0, kEnd = 0;  // knot range [kBegin, kEnd] inclusive
    Eigen::Index nKnots = 0;            // kEnd - kBegin + 1
    Eigen::Index nVar = 0;              // 2 * nKnots
    Eigen::Index nFree = 0;
    std::vector<Eigen::Index> activeKnots;      // knots with freeX || freeA
    std::vector<Eigen::Index> activeIntervals;  // intervals touching any free knot
    std::vector<char> freeMask;                 // size nVar (local indices)
  };

  static void buildCompactWork(const QuinticProblem& prob, const ActiveWindow& win,
                               const std::vector<std::uint8_t>* actK2,
                               const std::vector<std::uint8_t>* actKN2,
                               const std::vector<std::uint8_t>* actS2,
                               const std::vector<std::uint8_t>* actSN2,
                               const std::vector<std::uint8_t>* actS3,
                               const std::vector<std::uint8_t>* actSN3, CompactWork& out);
  static value_type solveCubicScale(value_type A, value_type B, value_type h) {
    if (!(h > 0.0)) return 0.0;
    if (A <= 0.0) return B > 0.0 ? h / B : infty;
    if (B <= 0.0) return std::cbrt(h / A);
    value_type g = std::min(std::cbrt(h / A), h / B);
    for (int it = 0; it < 4; ++it) {
      const value_type f = (A * g * g + B) * g - h;
      if (f <= 0.0) break;
      const value_type df = 3.0 * A * g * g + B;
      if (!(df > 0.0)) break;
      g -= f / df;
    }
    return std::max<value_type>(0.0, g);
  }

  static void project3x4(const value_type J[3][4], const value_type W[3][3],
                         value_type Hloc[4][4]) {
    value_type Wf[3][3];
    for (int r = 0; r < 3; ++r) {
      Wf[r][r] = W[r][r];
      for (int c = 0; c < r; ++c) Wf[r][c] = Wf[c][r] = W[r][c];
    }
    value_type TJ[3][4];
    for (int q = 0; q < 3; ++q)
      for (int col = 0; col < 4; ++col)
        TJ[q][col] = Wf[q][0] * J[0][col] + Wf[q][1] * J[1][col] + Wf[q][2] * J[2][col];
    for (int r = 0; r < 4; ++r)
      for (int c = 0; c <= r; ++c)
        Hloc[r][c] += J[0][r] * TJ[0][c] + J[1][r] * TJ[1][c] + J[2][r] * TJ[2][c];
  }

  template <int kBand>
  static void scatter4x4(std::vector<value_type>& H, Eigen::Index locK,
                         const value_type Hloc[4][4]) {
    const Eigen::Index base = 2 * locK;
    value_type* data = H.data();
    for (int r = 0; r < 4; ++r) {
      value_type* row = data + static_cast<std::size_t>(base + r) * kBand;
      for (int c = 0; c <= r; ++c) row[r - c] += Hloc[r][c];
    }
  }

  template <int kBand>
  static void scatter2x2(std::vector<value_type>& H, Eigen::Index locK, value_type h00,
                         value_type h10, value_type h11) {
    const std::size_t base = static_cast<std::size_t>(2 * locK) * kBand;
    H[base] += h00;
    H[base + kBand + 1] += h10;
    H[base + kBand] += h11;
  }

  template <int kBand>
  static void applyFixedMask(std::vector<value_type>& H, const std::vector<char>& freeMask,
                             Eigen::Index nVar) {
    value_type* data = H.data();
    for (Eigen::Index i = 0; i < nVar; ++i) {
      if (freeMask[static_cast<std::size_t>(i)]) continue;
      value_type* row = data + static_cast<std::size_t>(i) * kBand;
      row[0] = 1.0;
      for (int off = 1; off < kBand; ++off) row[off] = 0.0;
      for (int off = 1; off < kBand && i + off < nVar; ++off)
        data[static_cast<std::size_t>(i + off) * kBand + off] = 0.0;
    }
  }

  template <class Chol>
  static bool factorWithChol(Chol& chol, const std::vector<value_type>& H, bool exactTry) {
    if (exactTry) {
      if (!chol.computeScaling(H)) return false;
      for (const value_type reg : {1e-11, 1e-8, 1e-6}) {
        chol.loadScaled(H, reg, true);
        if (chol.factorize(1e-14)) return true;
      }
      return false;
    }
    if (chol.computeScaling(H)) {
      for (const value_type reg : {1e-11, 1e-8, 1e-5, 1e-3, 1e-1}) {
        chol.loadScaled(H, reg, true);
        if (chol.factorize(1e-14)) return true;
      }
    }
    if (!chol.computeGershgorinScaling(H)) return false;
    for (const value_type reg : {1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0}) {
      chol.loadScaled(H, reg, false);
      if (chol.factorize(1e-14)) return true;
    }
    return false;
  }

  template <int HalfBand>
  Status solveImpl(const QuinticProblem& prob, Vector& x, Vector& a, const Options& opts);

  static void buildWindow(const QuinticProblem& prob, ActiveWindow& win,
                          const std::vector<char>* freeXOverride = nullptr,
                          const std::vector<char>* freeAOverride = nullptr) {
    const std::vector<char>& fX = freeXOverride ? *freeXOverride : prob.freeX;
    const std::vector<char>& fA = freeAOverride ? *freeAOverride : prob.freeA;
    const Eigen::Index N = prob.N;
    win.activeKnots.clear();
    win.activeIntervals.clear();
    win.kBegin = N + 1;
    win.kEnd = -1;
    win.nFree = 0;
    for (Eigen::Index k = 0; k <= N; ++k) {
      const bool fx = fX[static_cast<std::size_t>(k)] != 0;
      const bool fa = fA[static_cast<std::size_t>(k)] != 0;
      if (fx || fa) {
        win.activeKnots.push_back(k);
        win.kBegin = std::min(win.kBegin, k);
        win.kEnd = std::max(win.kEnd, k);
        win.nFree += (fx ? 1 : 0) + (fa ? 1 : 0);
      }
    }
    if (win.nFree == 0) {
      win.kBegin = 0;
      win.kEnd = N;
    } else {
      // Include one boundary neighbor knot on each side so incident intervals are inside [kBegin, kEnd].
      win.kBegin = std::max<Eigen::Index>(0, win.kBegin - 1);
      win.kEnd = std::min<Eigen::Index>(N, win.kEnd + 1);
    }
    win.nKnots = win.kEnd - win.kBegin + 1;
    win.nVar = 2 * win.nKnots;
    win.freeMask.assign(static_cast<std::size_t>(win.nVar), 0);
    for (Eigen::Index k = win.kBegin; k <= win.kEnd; ++k) {
      const Eigen::Index lk = k - win.kBegin;
      win.freeMask[static_cast<std::size_t>(2 * lk)] = fX[static_cast<std::size_t>(k)];
      win.freeMask[static_cast<std::size_t>(2 * lk + 1)] = fA[static_cast<std::size_t>(k)];
    }
    for (Eigen::Index k = win.kBegin; k < win.kEnd; ++k) {
      const std::size_t uk = static_cast<std::size_t>(k);
      if (fX[uk] || fA[uk] || fX[uk + 1] || fA[uk + 1]) win.activeIntervals.push_back(k);
    }
  }

  Band3Cholesky m_chol;
  Band5Cholesky m_chol5;
  std::vector<value_type> m_Hexact, m_Hgn;
  std::vector<IntervalKinematicsX> m_kin;
  std::vector<value_type> m_slacks, m_slacksTrial, m_invSlacks, m_lam, m_lamTmp, m_dlam;
  Vector m_xRef, m_vRef, m_gF, m_bInv, m_du;
  Vector m_xTrial, m_aTrial, m_xBest, m_aBest, m_xSafe, m_aSafe;
  ActiveWindow m_win;
  CompactWork m_compact;
  std::vector<std::uint8_t> m_actK2, m_actKN2, m_actS2, m_actSN2, m_actS3, m_actSN3;
  int m_iterations = 0;
  value_type m_finalGap = infty;
  value_type m_finalObj = infty;
  Eigen::Index m_numConstraints = 0;
};

// ============================================================================
// Implementation
// ============================================================================

inline value_type QuinticIPM::computeMaxFeasibleScale(const QuinticProblem& prob, const Vector& x,
                                                      const Vector& a, bool& restFeasible,
                                                      Vector* ivGamma) const {
  const Eigen::Index N = prob.N;
  value_type gMax = 1.0;
  restFeasible = true;
  if (ivGamma) ivGamma->setOnes(N);

  for (Eigen::Index k = 0; k <= N; ++k) {
    const std::size_t uk = static_cast<std::size_t>(k);
    const value_type xk = x[k], ak = a[k];
    value_type gK = ivGamma ? 1.0 : gMax;
    value_type gK2 = gK * gK;
    auto tightenK = [&](value_type cand) {
      if (cand < gK) {
        gK = cand;
        gK2 = gK * gK;
      }
    };
    if (prob.freeX[uk]) {
      if (prob.xLo[k] > 0.0) restFeasible = false;
      const value_type xhi = prob.xHi[k];
      if (std::isfinite(xhi)) {
        if (!(xhi > 0.0))
          restFeasible = false;
        else if (xk * gK2 > xhi)
          tightenK(std::sqrt(xhi / xk));
      }
    }
    if (prob.freeA[uk]) {
      const value_type alo = prob.aLo[k], ahi = prob.aHi[k];
      if (std::isfinite(alo)) {
        if (alo > 0.0 || (alo == 0.0 && !(ak > 0.0)))
          restFeasible = false;
        else if (ak < 0.0 && alo < 0.0 && (-ak) * gK2 > (-alo))
          tightenK(std::sqrt((-alo) / (-ak)));
      }
      if (std::isfinite(ahi)) {
        if (ahi < 0.0 || (ahi == 0.0 && !(ak < 0.0)))
          restFeasible = false;
        else if (ak > 0.0 && ahi > 0.0 && ak * gK2 > ahi)
          tightenK(std::sqrt(ahi / ak));
      }
    }
    if (prob.freeX[uk] || prob.freeA[uk]) {
      for (std::uint32_t r = prob.knotBox2Begin[uk]; r < prob.knotBox2End[uk]; ++r) {
        const FlatBox2& b = prob.knotBox2[r];
        const value_type f = b.a * ak + b.b * xk;
        if (b.invHi > 0.0) {
          if (!(b.hi > 0.0))
            restFeasible = false;
          else if (f * gK2 > b.hi)
            tightenK(std::sqrt(b.hi / f));
        }
        if (b.invLo > 0.0) {
          if (!(b.lo > 0.0))
            restFeasible = false;
          else if ((-f) * gK2 > b.lo)
            tightenK(std::sqrt(b.lo / (-f)));
        }
      }
      value_type gK4 = gK2 * gK2;
      for (std::uint32_t r = prob.knotNorm2Begin[uk]; r < prob.knotNorm2End[uk]; ++r) {
        const FlatNorm2& n = prob.knotNorm2[r];
        if (!(n.invR2 > 0.0)) {
          restFeasible = false;
          continue;
        }
        const value_type w0 = n.p1[0] * ak + n.p2[0] * xk;
        const value_type w1 = n.p1[1] * ak + n.p2[1] * xk;
        const value_type w2 = n.p1[2] * ak + n.p2[2] * xk;
        const value_type n2 = (w0 * w0 + w1 * w1 + w2 * w2) * n.invR2;
        if (n2 * gK4 > 1.0) {
          tightenK(1.0 / std::sqrt(std::sqrt(n2)));
          gK4 = gK2 * gK2;
        }
      }
    }
    gMax = std::min(gMax, gK);
    if (ivGamma && gK < 1.0) {
      if (k > 0) (*ivGamma)[k - 1] = std::min((*ivGamma)[k - 1], gK);
      if (k < N) (*ivGamma)[k] = std::min((*ivGamma)[k], gK);
    }
  }

  for (Eigen::Index k = 0; k < N; ++k) {
    const std::size_t uk = static_cast<std::size_t>(k);
    if (!prob.freeX[uk] && !prob.freeA[uk] && !prob.freeX[uk + 1] && !prob.freeA[uk + 1]) continue;
    IntervalKinematicsX kin;
    if (!kin.compute(prob.deltas[k], x[k], a[k], x[k + 1], a[k + 1], k > 0, k + 1 < N)) {
      restFeasible = false;
      return 0.0;
    }
    value_type gIv = ivGamma ? (*ivGamma)[k] : gMax;
    value_type gIv2 = gIv * gIv, gIv3 = gIv2 * gIv, gIv4 = gIv2 * gIv2, gIv6 = gIv3 * gIv3;
    auto tightenIv = [&](value_type cand) {
      if (cand < gIv) {
        gIv = cand;
        gIv2 = gIv * gIv;
        gIv3 = gIv2 * gIv;
        gIv4 = gIv2 * gIv2;
        gIv6 = gIv3 * gIv3;
      }
    };
    if (prob.velW0.size() == N) {
      const value_type w0 = prob.velW0[k], w1 = prob.velW1[k];
      if (w0 > 0.0 || w1 > 0.0) {
        const value_type c1 = 0.25 * (w1 * kin.v0 + 3.0 * w0 * kin.P1);
        const value_type c2 = 0.5 * (w1 * kin.P1 + w0 * kin.P2);
        const value_type c3 = 0.25 * (3.0 * w1 * kin.P2 + w0 * kin.v1);
        if (c1 * gIv > 1.0) tightenIv(1.0 / c1);
        if (c2 * gIv > 1.0) tightenIv(1.0 / c2);
        if (c3 * gIv > 1.0) tightenIv(1.0 / c3);
      }
    }
    for (std::uint32_t p = prob.sampleBegin[uk]; p < prob.sampleBegin[uk + 1]; ++p) {
      const FlatSample& smp = prob.samples[p];
      value_type sd, sdd, sddd;
      kin.evalSample(smp.basis, sd, sdd, sddd);
      const value_type sd2 = sd * sd, sd3 = sd2 * sd, sdsdd = sd * sdd, sdsdd3 = 3.0 * sdsdd;
      if (smp.vMin > 0.0) restFeasible = false;
      if (std::isfinite(smp.vMax)) {
        if (!(smp.vMax > 0.0))
          restFeasible = false;
        else if (sd * gIv > smp.vMax)
          tightenIv(smp.vMax / sd);
      }
      for (std::uint32_t r = smp.box2Begin; r < smp.box2End; ++r) {
        const FlatBox2& b = prob.sampBox2[r];
        const value_type f = b.a * sdd + b.b * sd2;
        if (b.invHi > 0.0) {
          if (!(b.hi > 0.0))
            restFeasible = false;
          else if (f * gIv2 > b.hi)
            tightenIv(std::sqrt(b.hi / f));
        }
        if (b.invLo > 0.0) {
          if (!(b.lo > 0.0))
            restFeasible = false;
          else if ((-f) * gIv2 > b.lo)
            tightenIv(std::sqrt(b.lo / (-f)));
        }
      }
      for (std::uint32_t r = smp.norm2Begin; r < smp.norm2End; ++r) {
        const FlatNorm2& n = prob.sampNorm2[r];
        if (!(n.invR2 > 0.0)) {
          restFeasible = false;
          continue;
        }
        const value_type w0 = n.p1[0] * sdd + n.p2[0] * sd2;
        const value_type w1 = n.p1[1] * sdd + n.p2[1] * sd2;
        const value_type w2 = n.p1[2] * sdd + n.p2[2] * sd2;
        const value_type n2 = (w0 * w0 + w1 * w1 + w2 * w2) * n.invR2;
        if (n2 * gIv4 > 1.0) tightenIv(1.0 / std::sqrt(std::sqrt(n2)));
      }
      for (std::uint32_t r = smp.box3Begin; r < smp.box3End; ++r) {
        const FlatBox3& b = prob.sampBox3[r];
        const value_type A = b.a * sddd + b.b * sdsdd + b.c * sd3;
        const value_type B = b.e * sd;
        if (b.invHi > 0.0) {
          if (!(b.hi > 0.0))
            restFeasible = false;
          else if ((A * gIv2 + B) * gIv > b.hi)
            tightenIv(solveCubicScale(A, B, b.hi));
        }
        if (b.invLo > 0.0) {
          if (!(b.lo > 0.0))
            restFeasible = false;
          else if ((-A * gIv2 - B) * gIv > b.lo)
            tightenIv(solveCubicScale(-A, -B, b.lo));
        }
      }
      for (std::uint32_t r = smp.norm3Begin; r < smp.norm3End; ++r) {
        const FlatNorm3& n = prob.sampNorm3[r];
        if (!(n.invR2 > 0.0)) {
          restFeasible = false;
          continue;
        }
        const value_type w0 = n.p1[0] * sddd + n.p2[0] * sdsdd3 + n.p3[0] * sd3;
        const value_type w1 = n.p1[1] * sddd + n.p2[1] * sdsdd3 + n.p3[1] * sd3;
        const value_type w2 = n.p1[2] * sddd + n.p2[2] * sdsdd3 + n.p3[2] * sd3;
        const value_type n2 = (w0 * w0 + w1 * w1 + w2 * w2) * n.invR2;
        if (n2 * gIv6 > 1.0) tightenIv(1.0 / std::cbrt(std::sqrt(n2)));
      }
    }
    gMax = std::min(gMax, gIv);
    if (ivGamma) (*ivGamma)[k] = gIv;
  }
  return gMax;
}

inline QuinticIPM::PhaseIResult QuinticIPM::solvePhaseI(const QuinticProblem& prob, Vector& x,
                                                        Vector& a, int maxIterations,
                                                        const std::vector<char>* freeXOverride,
                                                        const std::vector<char>* freeAOverride,
                                                        std::vector<char>* violatedKnots) {
  const std::vector<char>& fX = freeXOverride ? *freeXOverride : prob.freeX;
  const std::vector<char>& fA = freeAOverride ? *freeAOverride : prob.freeA;
  buildWindow(prob, m_win, freeXOverride, freeAOverride);
  const Eigen::Index N = prob.N;
  const Eigen::Index k0 = m_win.kBegin, nVar = m_win.nVar;
  const value_type xSc = std::max<value_type>(prob.vScale * prob.vScale, 1e-24);
  const value_type aSc =
      std::max<value_type>(xSc / std::max<value_type>(prob.pathLength, 1e-12), 1e-12);
  m_chol.resize(nVar);
  m_Hgn.assign(static_cast<std::size_t>(nVar) * Band3Cholesky::kBand, 0.0);
  m_gF.resize(nVar);
  m_du.resize(nVar);
  m_xTrial = x;
  m_aTrial = a;

  const value_type epsMargin = 5e-5;
  const value_type kDomBarrier = 1e-10;
  const bool isLocalWin = m_win.activeIntervals.size() < static_cast<std::size_t>(N);
  const bool useCompactPhaseI = isLocalWin && m_win.activeIntervals.size() > 8;
  value_type lmDiag = isLocalWin ? 1e-4 : 1e-7;
  Vector invXScale(N + 1), invAScale(N + 1);
  auto updateInvScales = [&]() {
    for (Eigen::Index k = 0; k <= N; ++k) {
      invXScale[k] = 1.0 / std::max<value_type>(x[k], 1e-6 * xSc);
      invAScale[k] = 1.0 / std::max<value_type>(std::abs(a[k]), aSc);
    }
  };
  updateInvScales();

  auto scanPhaseICandidates = [&](const Vector& xx, const Vector& aa, value_type candMargin,
                                  value_type& maxRawViol, Eigen::Index& worstKnot, bool recordMask,
                                  bool addCands, std::size_t& nAdded) -> bool {
    maxRawViol = -infty;
    worstKnot = -1;
    nAdded = 0;
    if (recordMask && violatedKnots) violatedKnots->assign(static_cast<std::size_t>(N) + 1, 0);
    auto checkC = [&](value_type c, Eigen::Index knot) {
      if (c > maxRawViol) {
        maxRawViol = c;
        worstKnot = knot;
      }
      if (recordMask && violatedKnots && c >= 0.0 && knot >= 0 && knot <= N)
        (*violatedKnots)[static_cast<std::size_t>(knot)] = 1;
    };
    for (Eigen::Index k : m_win.activeKnots) {
      const std::size_t uk = static_cast<std::size_t>(k);
      const value_type xk = xx[k], ak = aa[k];
      if (fX[uk]) {
        if (!(xk > 0.0)) return false;
        const value_type xlo = prob.xLo[k], xhi = prob.xHi[k];
        const value_type invSc = 1.0 / (std::isfinite(xhi) && xhi > 0.0 ? xhi : xSc);
        checkC((xlo - xk) * invSc, k);
        if (std::isfinite(xhi)) checkC((xk - xhi) * invSc, k);
      }
      if (fA[uk]) {
        const value_type alo = prob.aLo[k], ahi = prob.aHi[k];
        if (k == 0 && alo == 0.0 && !(ak > 0.0)) return false;
        if (k == N && ahi == 0.0 && !(ak < 0.0)) return false;
        if (std::isfinite(alo)) checkC((alo - ak) / std::max<value_type>(std::abs(alo), aSc), k);
        if (std::isfinite(ahi)) checkC((ak - ahi) / std::max<value_type>(std::abs(ahi), aSc), k);
      }
      for (std::uint32_t ri = prob.knotBox2Begin[uk]; ri < prob.knotBox2End[uk]; ++ri) {
        const FlatBox2& b = prob.knotBox2[ri];
        const value_type f = b.a * ak + b.b * xk;
        if (b.invHi > 0.0) {
          const value_type c = (f - b.hi) * b.invHi;
          checkC(c, k);
          if (addCands && c > candMargin && !(m_actK2[ri] & 1u)) {
            m_actK2[ri] |= 1u;
            ++nAdded;
          }
        }
        if (b.invLo > 0.0) {
          const value_type c = (-f - b.lo) * b.invLo;
          checkC(c, k);
          if (addCands && c > candMargin && !(m_actK2[ri] & 2u)) {
            m_actK2[ri] |= 2u;
            ++nAdded;
          }
        }
      }
      for (std::uint32_t ri = prob.knotNorm2Begin[uk]; ri < prob.knotNorm2End[uk]; ++ri) {
        const FlatNorm2& n = prob.knotNorm2[ri];
        const value_type w0 = n.p1[0] * ak + n.p2[0] * xk;
        const value_type w1 = n.p1[1] * ak + n.p2[1] * xk;
        const value_type w2 = n.p1[2] * ak + n.p2[2] * xk;
        const value_type c = n.invR2 > 0.0 ? ((w0 * w0 + w1 * w1 + w2 * w2) * n.invR2 - 1.0) : 1.0;
        checkC(c, k);
        if (addCands && c > candMargin && !m_actKN2[ri]) {
          m_actKN2[ri] = 1u;
          ++nAdded;
        }
      }
    }
    for (Eigen::Index k : m_win.activeIntervals) {
      const std::size_t uk = static_cast<std::size_t>(k);
      IntervalKinematicsX kin;
      if (!kin.compute(prob.deltas[k], xx[k], aa[k], xx[k + 1], aa[k + 1], k > 0, k + 1 < N))
        return false;
      if (prob.velW0.size() == N) {
        const value_type w0 = prob.velW0[k], w1 = prob.velW1[k];
        if (w0 > 0.0 || w1 > 0.0) {
          checkC(0.25 * (w1 * kin.v0 + 3.0 * w0 * kin.P1) - 1.0, k);
          checkC(0.5 * (w1 * kin.P1 + w0 * kin.P2) - 1.0, k);
          checkC(0.25 * (3.0 * w1 * kin.P2 + w0 * kin.v1) - 1.0, k);
        }
      }
      for (std::uint32_t p = prob.sampleBegin[uk]; p < prob.sampleBegin[uk + 1]; ++p) {
        const FlatSample& smp = prob.samples[p];
        value_type sd, sdd, sddd;
        kin.evalSample(smp.basis, sd, sdd, sddd);
        const value_type sd2 = sd * sd, sd3 = sd2 * sd, sdsdd = sd * sdd, sdsdd3 = 3.0 * sdsdd;
        if (smp.vMin > 0.0)
          checkC((smp.vMin - sd) / std::max<value_type>(smp.vMin, prob.vScale * 1e-6), k);
        if (std::isfinite(smp.vMax)) checkC(smp.vMax > 0.0 ? (sd / smp.vMax - 1.0) : 1.0, k);
        for (std::uint32_t ri = smp.box2Begin; ri < smp.box2End; ++ri) {
          const FlatBox2& b = prob.sampBox2[ri];
          const value_type f = b.a * sdd + b.b * sd2;
          if (b.invHi > 0.0) {
            const value_type c = (f - b.hi) * b.invHi;
            checkC(c, k);
            if (addCands && c > candMargin && !(m_actS2[ri] & 1u)) {
              m_actS2[ri] |= 1u;
              ++nAdded;
            }
          }
          if (b.invLo > 0.0) {
            const value_type c = (-f - b.lo) * b.invLo;
            checkC(c, k);
            if (addCands && c > candMargin && !(m_actS2[ri] & 2u)) {
              m_actS2[ri] |= 2u;
              ++nAdded;
            }
          }
        }
        for (std::uint32_t ri = smp.norm2Begin; ri < smp.norm2End; ++ri) {
          const FlatNorm2& n = prob.sampNorm2[ri];
          const value_type w0 = n.p1[0] * sdd + n.p2[0] * sd2;
          const value_type w1 = n.p1[1] * sdd + n.p2[1] * sd2;
          const value_type w2 = n.p1[2] * sdd + n.p2[2] * sd2;
          const value_type c =
              n.invR2 > 0.0 ? ((w0 * w0 + w1 * w1 + w2 * w2) * n.invR2 - 1.0) : 1.0;
          checkC(c, k);
          if (addCands && c > candMargin && !m_actSN2[ri]) {
            m_actSN2[ri] = 1u;
            ++nAdded;
          }
        }
        for (std::uint32_t ri = smp.box3Begin; ri < smp.box3End; ++ri) {
          const FlatBox3& b = prob.sampBox3[ri];
          const value_type f = b.a * sddd + b.b * sdsdd + b.c * sd3 + b.e * sd;
          if (b.invHi > 0.0) {
            const value_type c = (f - b.hi) * b.invHi;
            checkC(c, k);
            if (addCands && c > candMargin && !(m_actS3[ri] & 1u)) {
              m_actS3[ri] |= 1u;
              ++nAdded;
            }
          }
          if (b.invLo > 0.0) {
            const value_type c = (-f - b.lo) * b.invLo;
            checkC(c, k);
            if (addCands && c > candMargin && !(m_actS3[ri] & 2u)) {
              m_actS3[ri] |= 2u;
              ++nAdded;
            }
          }
        }
        for (std::uint32_t ri = smp.norm3Begin; ri < smp.norm3End; ++ri) {
          const FlatNorm3& n = prob.sampNorm3[ri];
          const value_type w0 = n.p1[0] * sddd + n.p2[0] * sdsdd3 + n.p3[0] * sd3;
          const value_type w1 = n.p1[1] * sddd + n.p2[1] * sdsdd3 + n.p3[1] * sd3;
          const value_type w2 = n.p1[2] * sddd + n.p2[2] * sdsdd3 + n.p3[2] * sd3;
          const value_type c =
              n.invR2 > 0.0 ? ((w0 * w0 + w1 * w1 + w2 * w2) * n.invR2 - 1.0) : 1.0;
          checkC(c, k);
          if (addCands && c > candMargin && !m_actSN3[ri]) {
            m_actSN3[ri] = 1u;
            ++nAdded;
          }
        }
      }
    }
    return true;
  };

  if (useCompactPhaseI) {
    m_actK2.assign(prob.knotBox2.size(), 0);
    m_actKN2.assign(prob.knotNorm2.size(), 0);
    m_actS2.assign(prob.sampBox2.size(), 0);
    m_actSN2.assign(prob.sampNorm2.size(), 0);
    m_actS3.assign(prob.sampBox3.size(), 0);
    m_actSN3.assign(prob.sampNorm3.size(), 0);
    value_type initViol = 0.0;
    Eigen::Index initKnot = -1;
    std::size_t nInit = 0;
    if (!scanPhaseICandidates(x, a, -0.45, initViol, initKnot, false, true, nInit)) {
      PhaseIResult rFail;
      return rFail;
    }
    if (initViol < -1e-9) {
      PhaseIResult rOk;
      rOk.feasible = true;
      rOk.worstKnot = initKnot;
      rOk.maxViolation = initViol;
      return rOk;
    }
    buildCompactWork(prob, m_win, &m_actK2, &m_actKN2, &m_actS2, &m_actSN2, &m_actS3, &m_actSN3,
                     m_compact);
  } else {
    buildCompactWork(prob, m_win, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, m_compact);
  }

  auto evalPhaseICompact = [&](const Vector& xx, const Vector& aa, bool needDerivs,
                               value_type& energy, value_type& maxRawViol,
                               Eigen::Index& worstKnot) -> bool {
    const CompactWork& cw = m_compact;
    energy = 0.0;
    maxRawViol = -infty;
    worstKnot = -1;
    if (needDerivs) {
      std::fill(m_Hgn.begin(), m_Hgn.end(), 0.0);
      m_gF.setZero();
    }
    auto hinge1 = [&](value_type c, Eigen::Index knot, value_type& rOut) -> bool {
      if (c > maxRawViol) {
        maxRawViol = c;
        worstKnot = knot;
      }
      const value_type r = c + epsMargin;
      if (!(r > 0.0)) return false;
      energy += 0.5 * r * r;
      rOut = r;
      return needDerivs;
    };
    for (std::size_t ki = 0; ki < m_win.activeKnots.size(); ++ki) {
      const Eigen::Index k = m_win.activeKnots[ki];
      const std::size_t uk = static_cast<std::size_t>(k);
      const Eigen::Index lk = k - k0;
      const value_type xk = xx[k], ak = aa[k];
      if (fX[uk]) {
        if (!(xk > 0.0)) return false;
        const value_type ixS = invXScale[k];
        if (needDerivs)
          m_Hgn[static_cast<std::size_t>(2 * lk) * Band3Cholesky::kBand] += lmDiag * ixS * ixS;
        const value_type xlo = prob.xLo[k], xhi = prob.xHi[k];
        const value_type invSc = 1.0 / (std::isfinite(xhi) && xhi > 0.0 ? xhi : xSc);
        energy -= kDomBarrier * std::log(xk * invSc);
        if (needDerivs) {
          m_gF[2 * lk] -= kDomBarrier / xk;
          m_Hgn[static_cast<std::size_t>(2 * lk) * Band3Cholesky::kBand] += kDomBarrier / (xk * xk);
        }
        value_type r;
        if (hinge1((xlo - xk) * invSc, k, r)) {
          m_gF[2 * lk] -= r * invSc;
          m_Hgn[static_cast<std::size_t>(2 * lk) * Band3Cholesky::kBand] += invSc * invSc;
        }
        if (std::isfinite(xhi) && hinge1((xk - xhi) * invSc, k, r)) {
          m_gF[2 * lk] += r * invSc;
          m_Hgn[static_cast<std::size_t>(2 * lk) * Band3Cholesky::kBand] += invSc * invSc;
        }
      }
      if (fA[uk]) {
        const value_type iaS = invAScale[k];
        if (needDerivs)
          m_Hgn[static_cast<std::size_t>(2 * lk + 1) * Band3Cholesky::kBand] += lmDiag * iaS * iaS;
        const value_type alo = prob.aLo[k], ahi = prob.aHi[k];
        if (k == 0 && alo == 0.0 && !(ak > 0.0)) return false;
        if (k == N && ahi == 0.0 && !(ak < 0.0)) return false;
        value_type r;
        if (std::isfinite(alo)) {
          const value_type invSc = 1.0 / std::max<value_type>(std::abs(alo), aSc);
          if (hinge1((alo - ak) * invSc, k, r)) {
            m_gF[2 * lk + 1] -= r * invSc;
            m_Hgn[static_cast<std::size_t>(2 * lk + 1) * Band3Cholesky::kBand] += invSc * invSc;
          }
        }
        if (std::isfinite(ahi)) {
          const value_type invSc = 1.0 / std::max<value_type>(std::abs(ahi), aSc);
          if (hinge1((ak - ahi) * invSc, k, r)) {
            m_gF[2 * lk + 1] += r * invSc;
            m_Hgn[static_cast<std::size_t>(2 * lk + 1) * Band3Cholesky::kBand] += invSc * invSc;
          }
        }
      }
      value_type gx = 0.0, ga = 0.0, h00 = 0.0, h10 = 0.0, h11 = 0.0;
      for (std::uint32_t ri = cw.knotBox2Begin[ki]; ri < cw.knotBox2End[ki]; ++ri) {
        const WorkBox2& b = cw.knotBox2[ri];
        value_type r;
        if (hinge1(b.a * ak + b.b * xk - b.rhs, k, r)) {
          gx += r * b.b;
          ga += r * b.a;
          h00 += b.b * b.b;
          h10 += b.a * b.b;
          h11 += b.a * b.a;
        }
      }
      for (std::uint32_t ri = cw.knotNorm2Begin[ki]; ri < cw.knotNorm2End[ki]; ++ri) {
        const FlatNorm2& n = cw.knotNorm2[ri];
        const value_type w0 = n.p1[0] * ak + n.p2[0] * xk;
        const value_type w1 = n.p1[1] * ak + n.p2[1] * xk;
        const value_type w2 = n.p1[2] * ak + n.p2[2] * xk;
        const value_type c = n.invR2 > 0.0 ? ((w0 * w0 + w1 * w1 + w2 * w2) * n.invR2 - 1.0) : 1.0;
        value_type r;
        if (hinge1(c, k, r)) {
          const value_type twoInv = n.invR2 > 0.0 ? 2.0 * n.invR2 : 2.0;
          const value_type dx = twoInv * (w0 * n.p2[0] + w1 * n.p2[1] + w2 * n.p2[2]);
          const value_type da = twoInv * (w0 * n.p1[0] + w1 * n.p1[1] + w2 * n.p1[2]);
          gx += r * dx;
          ga += r * da;
          h00 += dx * dx;
          h10 += da * dx;
          h11 += da * da;
        }
      }
      if (needDerivs) {
        m_gF[2 * lk] += gx;
        m_gF[2 * lk + 1] += ga;
        scatter2x2<Band3Cholesky::kBand>(m_Hgn, lk, h00, h10, h11);
      }
    }
    for (std::size_t ai = 0; ai < m_win.activeIntervals.size(); ++ai) {
      const Eigen::Index k = m_win.activeIntervals[ai];
      const Eigen::Index lk = k - k0;
      const bool hasP1 = k > 0, hasP2 = k + 1 < N;
      IntervalKinematicsX kin;
      if (!kin.compute(prob.deltas[k], xx[k], aa[k], xx[k + 1], aa[k + 1], hasP1, hasP2))
        return false;
      value_type Hloc[4][4]{};
      auto addDomP = [&](value_type P, const value_type gPx[4]) {
        energy -= kDomBarrier * std::log(P / prob.vScale);
        if (!needDerivs) return;
        const value_type invP = 1.0 / P, w = kDomBarrier * invP, sig = w * invP;
        for (int r = 0; r < 4; ++r) {
          m_gF[2 * lk + r] -= w * gPx[r];
          for (int c = 0; c <= r; ++c) Hloc[r][c] += sig * gPx[r] * gPx[c];
        }
      };
      const value_type gP1[4] = {
          (1.0 + (kin.a0 / 3.0) * kin.gTv[0]) * kin.iv0, kin.T / 3.0 + (kin.a0 / 3.0) * kin.gTv[1],
          ((kin.a0 / 3.0) * kin.gTv[2]) * kin.iv1, (kin.a0 / 3.0) * kin.gTv[3]};
      const value_type gP2[4] = {(-(kin.a1 / 3.0) * kin.gTv[0]) * kin.iv0,
                                 -(kin.a1 / 3.0) * kin.gTv[1],
                                 (1.0 - (kin.a1 / 3.0) * kin.gTv[2]) * kin.iv1,
                                 -kin.T / 3.0 - (kin.a1 / 3.0) * kin.gTv[3]};
      if (hasP1) addDomP(kin.P1, gP1);
      if (hasP2) addDomP(kin.P2, gP2);
      if (prob.velW0.size() == N) {
        const value_type w0 = prob.velW0[k], w1 = prob.velW1[k];
        if (w0 > 0.0 || w1 > 0.0) {
          auto addVelH = [&](value_type c, value_type a0, value_type a1, value_type a2,
                             value_type a3) {
            value_type r;
            if (!hinge1(c - 1.0, k, r)) return;
            const value_type g[4] = {
                a0 * kin.iv0 + a1 * gP1[0] + a2 * gP2[0], a1 * gP1[1] + a2 * gP2[1],
                a1 * gP1[2] + a2 * gP2[2] + a3 * kin.iv1, a1 * gP1[3] + a2 * gP2[3]};
            for (int rr = 0; rr < 4; ++rr) {
              m_gF[2 * lk + rr] += r * g[rr];
              for (int cc = 0; cc <= rr; ++cc) Hloc[rr][cc] += g[rr] * g[cc];
            }
          };
          addVelH(0.25 * (w1 * kin.v0 + 3.0 * w0 * kin.P1), 0.25 * w1, 0.75 * w0, 0.0, 0.0);
          addVelH(0.5 * (w1 * kin.P1 + w0 * kin.P2), 0.0, 0.5 * w1, 0.5 * w0, 0.0);
          addVelH(0.25 * (3.0 * w1 * kin.P2 + w0 * kin.v1), 0.0, 0.0, 0.75 * w1, 0.25 * w0);
        }
      }
      for (std::uint32_t p = cw.sampleBegin[ai]; p < cw.sampleBegin[ai + 1]; ++p) {
        const FlatSample& smp = cw.samples[p];
        value_type sd, sdd, sddd;
        kin.evalSample(smp.basis, sd, sdd, sddd);
        const value_type sd2 = sd * sd, sd3 = sd2 * sd, sdsdd = sd * sdd, sdsdd3 = 3.0 * sdsdd;
        value_type wG[3]{}, W[3][3]{};
        bool anyAct = false;
        auto push3 = [&](value_type c, value_type d0, value_type d1, value_type d2) {
          value_type r;
          if (!hinge1(c, k, r)) return;
          anyAct = true;
          wG[0] += r * d0;
          wG[1] += r * d1;
          wG[2] += r * d2;
          W[0][0] += d0 * d0;
          W[1][0] += d1 * d0;
          W[1][1] += d1 * d1;
          W[2][0] += d2 * d0;
          W[2][1] += d2 * d1;
          W[2][2] += d2 * d2;
        };
        if (smp.vMin > 0.0) {
          const value_type invV = 1.0 / std::max<value_type>(smp.vMin, prob.vScale * 1e-6);
          push3((smp.vMin - sd) * invV, -invV, 0.0, 0.0);
        }
        if (std::isfinite(smp.vMax)) {
          const value_type invV = smp.vMax > 0.0 ? 1.0 / smp.vMax : 1.0;
          push3(smp.vMax > 0.0 ? (sd * invV - 1.0) : 1.0, invV, 0.0, 0.0);
        }
        for (std::uint32_t ri = smp.box2Begin; ri < smp.box2End; ++ri) {
          const WorkBox2& b = cw.sampBox2[ri];
          push3(b.a * sdd + b.b * sd2 - b.rhs, 2.0 * b.b * sd, b.a, 0.0);
        }
        for (std::uint32_t ri = smp.norm2Begin; ri < smp.norm2End; ++ri) {
          const FlatNorm2& n = cw.sampNorm2[ri];
          const value_type w0 = n.p1[0] * sdd + n.p2[0] * sd2;
          const value_type w1 = n.p1[1] * sdd + n.p2[1] * sd2;
          const value_type w2 = n.p1[2] * sdd + n.p2[2] * sd2;
          const value_type twoInv = n.invR2 > 0.0 ? 2.0 * n.invR2 : 2.0;
          const value_type c =
              n.invR2 > 0.0 ? ((w0 * w0 + w1 * w1 + w2 * w2) * n.invR2 - 1.0) : 1.0;
          const value_type d0 = twoInv * (2.0 * sd) * (w0 * n.p2[0] + w1 * n.p2[1] + w2 * n.p2[2]);
          const value_type d1 = twoInv * (w0 * n.p1[0] + w1 * n.p1[1] + w2 * n.p1[2]);
          push3(c, d0, d1, 0.0);
        }
        for (std::uint32_t ri = smp.box3Begin; ri < smp.box3End; ++ri) {
          const WorkBox3& b = cw.sampBox3[ri];
          push3(b.a * sddd + b.b * sdsdd + b.c * sd3 + b.e * sd - b.rhs,
                b.b * sdd + 3.0 * b.c * sd2 + b.e, b.b * sd, b.a);
        }
        for (std::uint32_t ri = smp.norm3Begin; ri < smp.norm3End; ++ri) {
          const FlatNorm3& n = cw.sampNorm3[ri];
          const value_type w0 = n.p1[0] * sddd + n.p2[0] * sdsdd3 + n.p3[0] * sd3;
          const value_type w1 = n.p1[1] * sddd + n.p2[1] * sdsdd3 + n.p3[1] * sd3;
          const value_type w2 = n.p1[2] * sddd + n.p2[2] * sdsdd3 + n.p3[2] * sd3;
          const value_type twoInv = n.invR2 > 0.0 ? 2.0 * n.invR2 : 2.0;
          const value_type c =
              n.invR2 > 0.0 ? ((w0 * w0 + w1 * w1 + w2 * w2) * n.invR2 - 1.0) : 1.0;
          const value_type wp2 = w0 * n.p2[0] + w1 * n.p2[1] + w2 * n.p2[2];
          const value_type wp3 = w0 * n.p3[0] + w1 * n.p3[1] + w2 * n.p3[2];
          const value_type wp1 = w0 * n.p1[0] + w1 * n.p1[1] + w2 * n.p1[2];
          push3(c, twoInv * (3.0 * sdd * wp2 + 3.0 * sd2 * wp3), twoInv * (3.0 * sd * wp2),
                twoInv * wp1);
        }
        if (anyAct) {
          value_type Jv[3][4], Jx[3][4];
          kin.sampleJacobian(smp.basis, Jv, Jx);
          for (int col = 0; col < 4; ++col)
            m_gF[2 * lk + col] += wG[0] * Jx[0][col] + wG[1] * Jx[1][col] + wG[2] * Jx[2][col];
          project3x4(Jx, W, Hloc);
        }
      }
      if (needDerivs) scatter4x4<Band3Cholesky::kBand>(m_Hgn, lk, Hloc);
    }
    return true;
  };
  PhaseIResult res;
  value_type energy = 0.0, maxViol = 0.0;
  Eigen::Index wKnot = -1;
  int nExpand = 0;
  for (int it = 0; it < maxIterations; ++it) {
    if (!evalPhaseICompact(x, a, true, energy, maxViol, wKnot)) break;
    res.worstKnot = wKnot;
    res.maxViolation = maxViol;
    if (maxViol < -1e-9) {
      if (!useCompactPhaseI) {
        res.feasible = true;
        return res;
      }
      // Verify all non-candidate rows once; if any outside row crossed >= 0, expand & continue!
      value_type fullViol = 0.0;
      Eigen::Index fullKnot = -1;
      std::size_t nAdded = 0;
      if (!scanPhaseICandidates(x, a, -0.45, fullViol, fullKnot, false, true, nAdded)) break;
      res.worstKnot = fullKnot;
      res.maxViolation = fullViol;
      if (fullViol < -1e-9) {
        res.feasible = true;
        return res;
      }
      if (nAdded == 0) break;
      buildCompactWork(prob, m_win, &m_actK2, &m_actKN2, &m_actS2, &m_actSN2, &m_actS3, &m_actSN3,
                       m_compact);
      if (nExpand < 4) {
        ++nExpand;
        --it;
      }
      continue;
    }
    applyFixedMask<Band3Cholesky::kBand>(m_Hgn, m_win.freeMask, nVar);
    for (Eigen::Index i = 0; i < nVar; ++i)
      if (!m_win.freeMask[static_cast<std::size_t>(i)]) m_gF[i] = 0.0;
    if (!factorWithChol(m_chol, m_Hgn, false)) break;
    m_du = -m_gF;
    m_chol.solveScaledInPlace(m_du);
    const value_type dirDeriv = m_gF.dot(m_du);
    if (!(dirDeriv < 0.0)) break;

    value_type alpha = 1.0;
    for (Eigen::Index k : m_win.activeKnots) {
      const Eigen::Index lk = k - k0;
      if (fX[static_cast<std::size_t>(k)]) {
        const value_type dx = m_du[2 * lk];
        if (dx < 0.0) alpha = std::min(alpha, (-0.95 * x[k]) / dx);
      }
      if (fA[static_cast<std::size_t>(k)]) {
        const value_type da = m_du[2 * lk + 1];
        if (k == 0 && prob.aLo[0] == 0.0 && da < 0.0) alpha = std::min(alpha, (-0.95 * a[0]) / da);
        if (k == N && prob.aHi[N] == 0.0 && da > 0.0) alpha = std::min(alpha, (-0.95 * a[N]) / da);
      }
    }
    // Also pre-cap alpha on linearized P1/P2 positivity so backtracking never wastes halvings.
    for (Eigen::Index k : m_win.activeIntervals) {
      const Eigen::Index lk = k - k0;
      IntervalKinematicsX kin;
      if (!kin.compute(prob.deltas[k], x[k], a[k], x[k + 1], a[k + 1], k > 0, k + 1 < N)) continue;
      const value_type dz[4] = {m_du[2 * lk], m_du[2 * lk + 1], m_du[2 * lk + 2], m_du[2 * lk + 3]};
      const value_type dT =
          kin.gTx[0] * dz[0] + kin.gTx[1] * dz[1] + kin.gTx[2] * dz[2] + kin.gTx[3] * dz[3];
      if (k > 0) {
        const value_type dP1 = dz[0] * kin.iv0 + (kin.T * dz[1] + kin.a0 * dT) / 3.0;
        if (dP1 < 0.0) alpha = std::min(alpha, (-0.9 * kin.P1) / dP1);
      }
      if (k + 1 < N) {
        const value_type dP2 = dz[2] * kin.iv1 - (kin.T * dz[3] + kin.a1 * dT) / 3.0;
        if (dP2 < 0.0) alpha = std::min(alpha, (-0.9 * kin.P2) / dP2);
      }
    }
    bool accepted = false;
    int lsUsed = 0;
    value_type tEnergy = 0.0, tViol = 0.0;
    Eigen::Index tKnot = -1;
    for (int ls = 0; ls < 16; ++ls) {
      for (Eigen::Index k : m_win.activeKnots) {
        const Eigen::Index lk = k - k0;
        m_xTrial[k] = x[k] + alpha * m_du[2 * lk];
        m_aTrial[k] = a[k] + alpha * m_du[2 * lk + 1];
      }
      if (evalPhaseICompact(m_xTrial, m_aTrial, false, tEnergy, tViol, tKnot) &&
          tEnergy <= energy + 1e-4 * alpha * dirDeriv) {
        for (Eigen::Index k : m_win.activeKnots) {
          x[k] = m_xTrial[k];
          a[k] = m_aTrial[k];
        }
        accepted = true;
        lsUsed = ls;
        break;
      }
      alpha *= 0.5;
    }
    if (!accepted) {
      if (lmDiag < 1e4) {
        lmDiag = std::min<value_type>(lmDiag * 100.0, 1e4);
        continue;
      }
      break;
    }
    if (isLocalWin && alpha < 0.25)
      lmDiag = std::min<value_type>(lmDiag * 10.0, 1e4);
    else if (!isLocalWin || lsUsed == 0)
      lmDiag = std::max<value_type>(isLocalWin ? 1e-6 : 1e-7, lmDiag * 0.25);
    updateInvScales();
  }
  std::size_t nAdded = 0;
  if (scanPhaseICandidates(x, a, -0.20, maxViol, wKnot, true, false, nAdded)) {
    res.worstKnot = wKnot;
    res.maxViolation = maxViol;
    res.feasible = maxViol < 0.0;
  }
  return res;
}

inline void QuinticIPM::buildCompactWork(
    const QuinticProblem& prob, const ActiveWindow& win, const std::vector<std::uint8_t>* actK2,
    const std::vector<std::uint8_t>* actKN2, const std::vector<std::uint8_t>* actS2,
    const std::vector<std::uint8_t>* actSN2, const std::vector<std::uint8_t>* actS3,
    const std::vector<std::uint8_t>* actSN3, CompactWork& out) {
  const std::size_t nK = win.activeKnots.size();
  const std::size_t nIv = win.activeIntervals.size();
  out.knotBox2Begin.resize(nK);
  out.knotBox2End.resize(nK);
  out.knotNorm2Begin.resize(nK);
  out.knotNorm2End.resize(nK);
  out.knotBox2.clear();
  out.knotNorm2.clear();

  for (std::size_t ki = 0; ki < nK; ++ki) {
    const std::size_t uk = static_cast<std::size_t>(win.activeKnots[ki]);
    out.knotBox2Begin[ki] = static_cast<std::uint32_t>(out.knotBox2.size());
    for (std::uint32_t r = prob.knotBox2Begin[uk]; r < prob.knotBox2End[uk]; ++r) {
      const std::uint8_t mask = actK2 ? (*actK2)[r] : 3u;
      if (!mask) continue;
      const FlatBox2& b = prob.knotBox2[r];
      if ((mask & 1u) && b.invHi > 0.0)
        out.knotBox2.push_back({b.a * b.invHi, b.b * b.invHi, b.hi * b.invHi});
      if ((mask & 2u) && b.invLo > 0.0)
        out.knotBox2.push_back({-b.a * b.invLo, -b.b * b.invLo, b.lo * b.invLo});
    }
    out.knotBox2End[ki] = static_cast<std::uint32_t>(out.knotBox2.size());

    out.knotNorm2Begin[ki] = static_cast<std::uint32_t>(out.knotNorm2.size());
    for (std::uint32_t r = prob.knotNorm2Begin[uk]; r < prob.knotNorm2End[uk]; ++r) {
      if (actKN2 && !(*actKN2)[r]) continue;
      out.knotNorm2.push_back(prob.knotNorm2[r]);
    }
    out.knotNorm2End[ki] = static_cast<std::uint32_t>(out.knotNorm2.size());
  }

  out.sampleBegin.resize(nIv + 1);
  out.samples.clear();
  out.sampBox2.clear();
  out.sampNorm2.clear();
  out.sampBox3.clear();
  out.sampNorm3.clear();

  for (std::size_t ai = 0; ai < nIv; ++ai) {
    const std::size_t uk = static_cast<std::size_t>(win.activeIntervals[ai]);
    out.sampleBegin[ai] = static_cast<std::uint32_t>(out.samples.size());
    for (std::uint32_t p = prob.sampleBegin[uk]; p < prob.sampleBegin[uk + 1]; ++p) {
      const FlatSample& src = prob.samples[p];
      FlatSample dst;
      dst.basis = src.basis;
      dst.vMin = src.vMin;
      dst.vMax = src.vMax;

      dst.box2Begin = static_cast<std::uint32_t>(out.sampBox2.size());
      for (std::uint32_t r = src.box2Begin; r < src.box2End; ++r) {
        const std::uint8_t mask = actS2 ? (*actS2)[r] : 3u;
        if (!mask) continue;
        const FlatBox2& b = prob.sampBox2[r];
        if ((mask & 1u) && b.invHi > 0.0)
          out.sampBox2.push_back({b.a * b.invHi, b.b * b.invHi, b.hi * b.invHi});
        if ((mask & 2u) && b.invLo > 0.0)
          out.sampBox2.push_back({-b.a * b.invLo, -b.b * b.invLo, b.lo * b.invLo});
      }
      dst.box2End = static_cast<std::uint32_t>(out.sampBox2.size());

      dst.norm2Begin = static_cast<std::uint32_t>(out.sampNorm2.size());
      for (std::uint32_t r = src.norm2Begin; r < src.norm2End; ++r) {
        if (actSN2 && !(*actSN2)[r]) continue;
        out.sampNorm2.push_back(prob.sampNorm2[r]);
      }
      dst.norm2End = static_cast<std::uint32_t>(out.sampNorm2.size());

      dst.box3Begin = static_cast<std::uint32_t>(out.sampBox3.size());
      for (std::uint32_t r = src.box3Begin; r < src.box3End; ++r) {
        const std::uint8_t mask = actS3 ? (*actS3)[r] : 3u;
        if (!mask) continue;
        const FlatBox3& b = prob.sampBox3[r];
        if ((mask & 1u) && b.invHi > 0.0)
          out.sampBox3.push_back(
              {b.a * b.invHi, b.b * b.invHi, b.c * b.invHi, b.e * b.invHi, b.hi * b.invHi});
        if ((mask & 2u) && b.invLo > 0.0)
          out.sampBox3.push_back(
              {-b.a * b.invLo, -b.b * b.invLo, -b.c * b.invLo, -b.e * b.invLo, b.lo * b.invLo});
      }
      dst.box3End = static_cast<std::uint32_t>(out.sampBox3.size());

      dst.norm3Begin = static_cast<std::uint32_t>(out.sampNorm3.size());
      for (std::uint32_t r = src.norm3Begin; r < src.norm3End; ++r) {
        if (actSN3 && !(*actSN3)[r]) continue;
        out.sampNorm3.push_back(prob.sampNorm3[r]);
      }
      dst.norm3End = static_cast<std::uint32_t>(out.sampNorm3.size());

      // Drop completely empty samples to avoid redundant evalSample / Jacobian / Hessian work.
      if (dst.vMin > 0.0 || std::isfinite(dst.vMax) || dst.box2Begin < dst.box2End ||
          dst.norm2Begin < dst.norm2End || dst.box3Begin < dst.box3End ||
          dst.norm3Begin < dst.norm3End) {
        out.samples.push_back(dst);
      }
    }
  }
  out.sampleBegin[nIv] = static_cast<std::uint32_t>(out.samples.size());
}

inline QuinticIPM::Status QuinticIPM::solve(const QuinticProblem& prob, Vector& x, Vector& a,
                                            const Options& opts) {
  if (prob.knotJumpScale.size() == prob.N + 1 && prob.knotJumpPenalty > 0.0)
    return solveImpl<5>(prob, x, a, opts);
  return solveImpl<3>(prob, x, a, opts);
}

template <int HalfBand>
inline QuinticIPM::Status QuinticIPM::solveImpl(const QuinticProblem& prob, Vector& x, Vector& a,
                                                const Options& opts) {
  constexpr int kBand = BandCholesky<HalfBand>::kBand;
  auto& chol = [&]() -> BandCholesky<HalfBand>& {
    if constexpr (HalfBand == 5)
      return m_chol5;
    else
      return m_chol;
  }();
  const std::vector<char>& fX = prob.freeX;
  const std::vector<char>& fA = prob.freeA;
  buildWindow(prob, m_win);
  const Eigen::Index N = prob.N;
  const Eigen::Index k0 = m_win.kBegin, nVar = m_win.nVar;
  const value_type vSc = std::max<value_type>(prob.vScale, 1e-12);
  const value_type xSc = vSc * vSc;
  const value_type aSc =
      std::max<value_type>(xSc / std::max<value_type>(prob.pathLength, 1e-12), 1e-12);

  m_iterations = 0;
  m_finalGap = infty;
  m_finalObj = infty;

  const std::size_t totalRows = prob.knotBox2.size() + prob.knotNorm2.size() +
                                prob.sampBox2.size() + prob.sampNorm2.size() +
                                prob.sampBox3.size() + prob.sampNorm3.size();
  const bool useWS = totalRows > 400 && m_win.activeIntervals.size() > 8;

  if (!useWS) {
    m_actK2.clear();
    m_actKN2.clear();
    m_actS2.clear();
    m_actSN2.clear();
    m_actS3.clear();
    m_actSN3.clear();
    buildCompactWork(prob, m_win, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, m_compact);
  } else {
    const ActiveSet* warmWS =
        (opts.warm_active_set && opts.warm_active_set->matches(prob) &&
         opts.warm_active_set->knotDirty.size() == static_cast<std::size_t>(N) + 1 &&
         opts.warm_active_set->ivDirty.size() == static_cast<std::size_t>(N))
            ? opts.warm_active_set
            : nullptr;
    if (warmWS) {
      m_actK2 = warmWS->k2;
      m_actKN2 = warmWS->kn2;
      m_actS2 = warmWS->s2;
      m_actSN2 = warmWS->sn2;
      m_actS3 = warmWS->s3;
      m_actSN3 = warmWS->sn3;
    } else {
      m_actK2.assign(prob.knotBox2.size(), 0);
      m_actKN2.assign(prob.knotNorm2.size(), 0);
      m_actS2.assign(prob.sampBox2.size(), 0);
      m_actSN2.assign(prob.sampNorm2.size(), 0);
      m_actS3.assign(prob.sampBox3.size(), 0);
      m_actSN3.assign(prob.sampNorm3.size(), 0);
    }

    const value_type wBox2Thr = 0.55;
    const value_type wNorm2Thr = 0.60;
    const value_type wBox3Thr = 0.68;
    const value_type wNorm3Thr = 0.70;

    auto seedBox2 = [&](const std::vector<FlatBox2>& pool, std::uint32_t b0, std::uint32_t b1,
                        std::vector<std::uint8_t>& act, value_type sdd, value_type sd2, bool isWarm,
                        bool isEnd) -> bool {
      struct Cand {
        std::uint32_t r;
        std::uint8_t bit;
        value_type score;
      };
      Cand bestS = {0, 0, infty};
      Cand bestAPos = {0, 0, -1.0}, bestANeg = {0, 0, -1.0}, bestB = {0, 0, -1.0};
      bool anyWarm = false;
      for (std::uint32_t r = b0; r < b1; ++r) {
        const FlatBox2& b = pool[r];
        const value_type f = b.a * sdd + b.b * sd2;
        auto consider = [&](std::uint8_t bit, value_type s, value_type aSens,
                            value_type bSens) -> bool {
          if (!std::isfinite(s) || !(s > 0.0)) return false;
          if (isWarm) {
            if (s < wBox2Thr) {
              act[r] |= bit;
              anyWarm = true;
            } else if (s < bestS.score) {
              bestS = {r, bit, s};
            }
            return true;
          }
          if (s < bestS.score) bestS = {r, bit, s};
          if (isEnd) {
            if (aSens > bestAPos.score) bestAPos = {r, bit, aSens};
            if (-aSens > bestANeg.score) bestANeg = {r, bit, -aSens};
            if (bSens > bestB.score) bestB = {r, bit, bSens};
          }
          return true;
        };
        if (b.invHi > 0.0 && !consider(1u, (b.hi - f) * b.invHi, b.a * b.invHi, b.b * b.invHi))
          return false;
        if (b.invLo > 0.0 && !consider(2u, (b.lo + f) * b.invLo, -b.a * b.invLo, -b.b * b.invLo))
          return false;
      }
      if (isWarm) {
        if (!anyWarm && isEnd && bestS.bit) act[bestS.r] |= bestS.bit;
        return true;
      }
      if (bestS.bit && (isEnd || bestS.score < 0.80)) act[bestS.r] |= bestS.bit;
      if (bestAPos.bit && bestAPos.score > 0.0) act[bestAPos.r] |= bestAPos.bit;
      if (bestANeg.bit && bestANeg.score > 0.0) act[bestANeg.r] |= bestANeg.bit;
      if (bestB.bit && bestB.score > 0.0) act[bestB.r] |= bestB.bit;
      return true;
    };

    auto seedNorm2 = [&](const std::vector<FlatNorm2>& pool, std::uint32_t b0, std::uint32_t b1,
                         std::vector<std::uint8_t>& act, value_type sdd, value_type sd2,
                         bool isWarm, bool isEnd) -> bool {
      std::uint32_t bestR = b1;
      value_type bestS = infty;
      for (std::uint32_t r = b0; r < b1; ++r) {
        const FlatNorm2& n = pool[r];
        if (!(n.invR2 > 0.0)) return false;
        const value_type w0 = n.p1[0] * sdd + n.p2[0] * sd2;
        const value_type w1 = n.p1[1] * sdd + n.p2[1] * sd2;
        const value_type w2 = n.p1[2] * sdd + n.p2[2] * sd2;
        const value_type s = 1.0 - (w0 * w0 + w1 * w1 + w2 * w2) * n.invR2;
        if (!std::isfinite(s) || !(s > 0.0)) return false;
        if (isWarm) {
          if (s < wNorm2Thr) act[r] = 1u;
        } else if (isEnd) {
          if (s < 0.80) act[r] = 1u;
          if (s < bestS) {
            bestS = s;
            bestR = r;
          }
        } else if (s < 0.50) {
          act[r] = 1u;
        }
      }
      if (!isWarm && isEnd && bestR < b1 && bestS < 0.99) act[bestR] = 1u;
      return true;
    };

    auto seedBox3 = [&](std::uint32_t b0, std::uint32_t b1, value_type sd, value_type sdd,
                        value_type sddd, bool isWarm, bool isEnd) -> bool {
      struct Cand {
        std::uint32_t r;
        std::uint8_t bit;
        value_type score;
      };
      Cand bestS = {0, 0, infty};
      Cand bestJPos = {0, 0, -1.0}, bestJNeg = {0, 0, -1.0}, bestC = {0, 0, -1.0};
      bool anyWarm = false;
      const value_type sd3 = sd * sd * sd, sdsdd = sd * sdd;
      for (std::uint32_t r = b0; r < b1; ++r) {
        const FlatBox3& b = prob.sampBox3[r];
        const value_type f = b.a * sddd + b.b * sdsdd + b.c * sd3 + b.e * sd;
        auto consider = [&](std::uint8_t bit, value_type s, value_type jSens,
                            value_type cSens) -> bool {
          if (!std::isfinite(s) || !(s > 0.0)) return false;
          if (isWarm) {
            if (s < wBox3Thr) {
              m_actS3[r] |= bit;
              anyWarm = true;
            } else if (s < bestS.score) {
              bestS = {r, bit, s};
            }
            return true;
          }
          if (s < bestS.score) bestS = {r, bit, s};
          if (isEnd) {
            if (jSens > bestJPos.score) bestJPos = {r, bit, jSens};
            if (-jSens > bestJNeg.score) bestJNeg = {r, bit, -jSens};
            if (cSens > bestC.score) bestC = {r, bit, cSens};
          }
          return true;
        };
        if (b.invHi > 0.0 && !consider(1u, (b.hi - f) * b.invHi, b.a * b.invHi, b.c * b.invHi))
          return false;
        if (b.invLo > 0.0 && !consider(2u, (b.lo + f) * b.invLo, -b.a * b.invLo, -b.c * b.invLo))
          return false;
      }
      if (isWarm) {
        if (!anyWarm && isEnd && bestS.bit) m_actS3[bestS.r] |= bestS.bit;
        return true;
      }
      if (bestS.bit && (isEnd || bestS.score < 0.80)) m_actS3[bestS.r] |= bestS.bit;
      if (bestJPos.bit && bestJPos.score > 0.0) m_actS3[bestJPos.r] |= bestJPos.bit;
      if (bestJNeg.bit && bestJNeg.score > 0.0) m_actS3[bestJNeg.r] |= bestJNeg.bit;
      if (bestC.bit && bestC.score > 0.0) m_actS3[bestC.r] |= bestC.bit;
      return true;
    };

    auto seedNorm3 = [&](std::uint32_t b0, std::uint32_t b1, value_type sd, value_type sdd,
                         value_type sddd, bool isWarm, bool isEnd) -> bool {
      const value_type sd3 = sd * sd * sd, sdsdd3 = 3.0 * sd * sdd;
      std::uint32_t bestR = b1;
      value_type bestS = infty;
      for (std::uint32_t r = b0; r < b1; ++r) {
        const FlatNorm3& n = prob.sampNorm3[r];
        if (!(n.invR2 > 0.0)) return false;
        const value_type w0 = n.p1[0] * sddd + n.p2[0] * sdsdd3 + n.p3[0] * sd3;
        const value_type w1 = n.p1[1] * sddd + n.p2[1] * sdsdd3 + n.p3[1] * sd3;
        const value_type w2 = n.p1[2] * sddd + n.p2[2] * sdsdd3 + n.p3[2] * sd3;
        const value_type s = 1.0 - (w0 * w0 + w1 * w1 + w2 * w2) * n.invR2;
        if (!std::isfinite(s) || !(s > 0.0)) return false;
        if (isWarm) {
          if (s < wNorm3Thr) m_actSN3[r] = 1u;
        } else if (isEnd) {
          if (s < 0.80) m_actSN3[r] = 1u;
          if (s < bestS) {
            bestS = s;
            bestR = r;
          }
        } else if (s < 0.50) {
          m_actSN3[r] = 1u;
        }
      }
      if (!isWarm && isEnd && bestR < b1 && bestS < 0.995) m_actSN3[bestR] = 1u;
      return true;
    };

    for (Eigen::Index k : m_win.activeKnots) {
      const std::size_t uk = static_cast<std::size_t>(k);
      if (warmWS && !warmWS->knotDirty[uk]) continue;
      if (warmWS) {
        std::fill(m_actK2.begin() + prob.knotBox2Begin[uk], m_actK2.begin() + prob.knotBox2End[uk],
                  0);
        std::fill(m_actKN2.begin() + prob.knotNorm2Begin[uk],
                  m_actKN2.begin() + prob.knotNorm2End[uk], 0);
      }
      if (!seedBox2(prob.knotBox2, prob.knotBox2Begin[uk], prob.knotBox2End[uk], m_actK2, a[k],
                    x[k], opts.warm_start, true) ||
          !seedNorm2(prob.knotNorm2, prob.knotNorm2Begin[uk], prob.knotNorm2End[uk], m_actKN2, a[k],
                     x[k], opts.warm_start, true))
        return Status::InitialInfeasible;
    }
    for (Eigen::Index k : m_win.activeIntervals) {
      const std::size_t uk = static_cast<std::size_t>(k);
      if (warmWS && !warmWS->ivDirty[uk]) continue;
      IntervalKinematicsX kin;
      if (!kin.compute(prob.deltas[k], x[k], a[k], x[k + 1], a[k + 1], k > 0, k + 1 < N))
        return Status::InitialInfeasible;
      for (std::uint32_t p = prob.sampleBegin[uk]; p < prob.sampleBegin[uk + 1]; ++p) {
        const FlatSample& smp = prob.samples[p];
        if (warmWS) {
          std::fill(m_actS2.begin() + smp.box2Begin, m_actS2.begin() + smp.box2End, 0);
          std::fill(m_actSN2.begin() + smp.norm2Begin, m_actSN2.begin() + smp.norm2End, 0);
          std::fill(m_actS3.begin() + smp.box3Begin, m_actS3.begin() + smp.box3End, 0);
          std::fill(m_actSN3.begin() + smp.norm3Begin, m_actSN3.begin() + smp.norm3End, 0);
        }
        const bool isEnd = smp.basis.theta <= 0.0 || smp.basis.theta >= 1.0;
        value_type sd, sdd, sddd;
        kin.evalSample(smp.basis, sd, sdd, sddd);
        const value_type sd2 = sd * sd;
        if (!seedBox2(prob.sampBox2, smp.box2Begin, smp.box2End, m_actS2, sdd, sd2, opts.warm_start,
                      isEnd) ||
            !seedNorm2(prob.sampNorm2, smp.norm2Begin, smp.norm2End, m_actSN2, sdd, sd2,
                       opts.warm_start, isEnd) ||
            !seedBox3(smp.box3Begin, smp.box3End, sd, sdd, sddd, opts.warm_start, isEnd) ||
            !seedNorm3(smp.norm3Begin, smp.norm3End, sd, sdd, sddd, opts.warm_start, isEnd))
          return Status::InitialInfeasible;
      }
    }
    buildCompactWork(prob, m_win, &m_actK2, &m_actKN2, &m_actS2, &m_actSN2, &m_actS3, &m_actSN3,
                     m_compact);
    for (auto& v : m_actK2) v |= static_cast<std::uint8_t>((v & 3u) << 4);
    for (auto& v : m_actKN2) v |= static_cast<std::uint8_t>((v & 1u) << 4);
    for (auto& v : m_actS2) v |= static_cast<std::uint8_t>((v & 3u) << 4);
    for (auto& v : m_actSN2) v |= static_cast<std::uint8_t>((v & 1u) << 4);
    for (auto& v : m_actS3) v |= static_cast<std::uint8_t>((v & 3u) << 4);
    for (auto& v : m_actSN3) v |= static_cast<std::uint8_t>((v & 1u) << 4);
  }

  const CompactWork& cw = m_compact;

  // Per-knot O(1) constant scales so refined endpoint slacks (x > xLo, P1, P2) match interior scale.
  m_xRef.resize(N + 1);
  m_vRef.resize(N + 1);
  for (Eigen::Index k = 0; k <= N; ++k) {
    const value_type xr = std::max<value_type>(x[k], 1e-12 * xSc);
    m_xRef[k] = xr;
    m_vRef[k] = std::sqrt(xr);
  }

  // Exact upper bound on constraint count inside m_compact (for buffer pre-sizing).
  auto compactMaxConstraints = [&]() -> std::size_t {
    return 4 * m_win.activeKnots.size() + 5 * m_win.activeIntervals.size() + 2 * cw.samples.size() +
           cw.knotBox2.size() + cw.knotNorm2.size() + cw.sampBox2.size() + cw.sampNorm2.size() +
           cw.sampBox3.size() + cw.sampNorm3.size();
  };

  // Helper: evaluate slacks, objective F, and log-barrier sum across the active window.
  auto evalWindowState = [&](const Vector& xx, const Vector& aa, bool recordSlacks, bool abortEarly,
                             value_type& objOut, value_type& logSumOut,
                             std::size_t& countOut) -> bool {
    std::size_t idx = 0;
    value_type logSum = 0.0;
    value_type logProd = 1.0;
    objOut = 0.0;
    value_type* sOut = recordSlacks ? m_slacksTrial.data() : nullptr;

    // Multiply positive slacks in batches to cut std::log calls ~50-100x without underflow.
    auto pushS = [&](value_type s) -> bool {
      if (!std::isfinite(s) || !(s > 0.0)) return false;
      logProd *= s;
      if (logProd < 1e-100 || logProd > 1e100) {
        logSum += std::log(logProd);
        logProd = 1.0;
      }
      if (sOut) sOut[idx] = s;
      ++idx;
      return true;
    };

    for (std::size_t ki = 0; ki < m_win.activeKnots.size(); ++ki) {
      const Eigen::Index k = m_win.activeKnots[ki];
      const std::size_t uk = static_cast<std::size_t>(k);
      const value_type xk = xx[k], ak = aa[k];
      if (fX[uk]) {
        const value_type xlo = prob.xLo[k], xhi = prob.xHi[k];
        if (!pushS((xk - xlo) / m_xRef[k])) return false;
        if (std::isfinite(xhi)) {
          const value_type sc = std::max<value_type>(xhi, m_xRef[k]);
          if (!pushS((xhi - xk) / sc)) return false;
        }
      }
      if (fA[uk]) {
        const value_type alo = prob.aLo[k], ahi = prob.aHi[k];
        if (std::isfinite(alo)) {
          const value_type sc = std::max<value_type>(std::abs(alo), aSc);
          if (!pushS((ak - alo) / sc)) return false;
        }
        if (std::isfinite(ahi)) {
          const value_type sc = std::max<value_type>(std::abs(ahi), aSc);
          if (!pushS((ahi - ak) / sc)) return false;
        }
      }
      for (std::uint32_t ri = cw.knotBox2Begin[ki]; ri < cw.knotBox2End[ki]; ++ri) {
        const WorkBox2& b = cw.knotBox2[ri];
        if (!pushS(b.rhs - (b.a * ak + b.b * xk))) return false;
      }
      for (std::uint32_t ri = cw.knotNorm2Begin[ki]; ri < cw.knotNorm2End[ki]; ++ri) {
        const FlatNorm2& n = cw.knotNorm2[ri];
        if (!(n.invR2 > 0.0)) return false;
        const value_type w0 = n.p1[0] * ak + n.p2[0] * xk;
        const value_type w1 = n.p1[1] * ak + n.p2[1] * xk;
        const value_type w2 = n.p1[2] * ak + n.p2[2] * xk;
        if (!pushS(1.0 - (w0 * w0 + w1 * w1 + w2 * w2) * n.invR2)) return false;
      }
    }

    for (std::size_t ai = 0; ai < m_win.activeIntervals.size(); ++ai) {
      const Eigen::Index k = m_win.activeIntervals[ai];
      const bool hasP1 = k > 0, hasP2 = k + 1 < N;
      IntervalKinematicsX kin;
      if (!kin.compute(prob.deltas[k], xx[k], aa[k], xx[k + 1], aa[k + 1], hasP1, hasP2))
        return false;
      objOut += kin.T;
      if (prob.bulgeWeight.size() == N) {
        const value_type bw = prob.bulgeWeight[k];
        if (bw > 0.0) {
          const value_type bulge = 0.75 * (kin.a0 + kin.a1) - 1.5 * kin.dv;
          objOut += 0.5 * bw * bulge * bulge;
        }
      }
      if (hasP1 && !pushS(kin.P1 / m_vRef[k])) return false;
      if (hasP2 && !pushS(kin.P2 / m_vRef[k + 1])) return false;
      if (prob.velW0.size() == N) {
        const value_type w0 = prob.velW0[k], w1 = prob.velW1[k];
        if (w0 > 0.0 || w1 > 0.0) {
          if (!pushS(1.0 - 0.25 * (w1 * kin.v0 + 3.0 * w0 * kin.P1))) return false;
          if (!pushS(1.0 - 0.5 * (w1 * kin.P1 + w0 * kin.P2))) return false;
          if (!pushS(1.0 - 0.25 * (3.0 * w1 * kin.P2 + w0 * kin.v1))) return false;
        }
      }

      for (std::uint32_t p = cw.sampleBegin[ai]; p < cw.sampleBegin[ai + 1]; ++p) {
        const FlatSample& smp = cw.samples[p];
        value_type sd, sdd, sddd;
        kin.evalSample(smp.basis, sd, sdd, sddd);
        const value_type sd2 = sd * sd, sd3 = sd2 * sd, sdsdd = sd * sdd, sdsdd3 = 3.0 * sdsdd;
        if (smp.vMin > 0.0 && !pushS((sd - smp.vMin) / std::max<value_type>(smp.vMin, m_vRef[k])))
          return false;
        if (std::isfinite(smp.vMax)) {
          if (!(smp.vMax > 0.0) || !pushS(1.0 - sd / smp.vMax)) return false;
        }
        for (std::uint32_t ri = smp.box2Begin; ri < smp.box2End; ++ri) {
          const WorkBox2& b = cw.sampBox2[ri];
          if (!pushS(b.rhs - (b.a * sdd + b.b * sd2))) return false;
        }
        for (std::uint32_t ri = smp.norm2Begin; ri < smp.norm2End; ++ri) {
          const FlatNorm2& n = cw.sampNorm2[ri];
          if (!(n.invR2 > 0.0)) return false;
          const value_type w0 = n.p1[0] * sdd + n.p2[0] * sd2;
          const value_type w1 = n.p1[1] * sdd + n.p2[1] * sd2;
          const value_type w2 = n.p1[2] * sdd + n.p2[2] * sd2;
          if (!pushS(1.0 - (w0 * w0 + w1 * w1 + w2 * w2) * n.invR2)) return false;
        }
        for (std::uint32_t ri = smp.box3Begin; ri < smp.box3End; ++ri) {
          const WorkBox3& b = cw.sampBox3[ri];
          if (!pushS(b.rhs - (b.a * sddd + b.b * sdsdd + b.c * sd3 + b.e * sd))) return false;
        }
        for (std::uint32_t ri = smp.norm3Begin; ri < smp.norm3End; ++ri) {
          const FlatNorm3& n = cw.sampNorm3[ri];
          if (!(n.invR2 > 0.0)) return false;
          const value_type w0 = n.p1[0] * sddd + n.p2[0] * sdsdd3 + n.p3[0] * sd3;
          const value_type w1 = n.p1[1] * sddd + n.p2[1] * sdsdd3 + n.p3[1] * sd3;
          const value_type w2 = n.p1[2] * sddd + n.p2[2] * sdsdd3 + n.p3[2] * sd3;
          if (!pushS(1.0 - (w0 * w0 + w1 * w1 + w2 * w2) * n.invR2)) return false;
        }
      }
      (void)abortEarly;
    }
    if constexpr (HalfBand == 5) {
      const value_type gamma = prob.knotJumpPenalty;
      const value_type delta = prob.knotJumpHuber;
      const value_type invDelta = 1.0 / delta;
      const value_type gammaDelta = gamma * delta;
      const Eigen::Index kLo = std::max<Eigen::Index>(1, m_win.kBegin);
      const Eigen::Index kHi = std::min<Eigen::Index>(N - 1, m_win.kEnd);
      for (Eigen::Index k = kLo; k <= kHi; ++k) {
        const value_type w = prob.knotJumpScale[k];
        if (!(w > 0.0)) continue;
        const std::size_t uk = static_cast<std::size_t>(k);
        if (!fX[uk - 1] && !fA[uk - 1] && !fX[uk] && !fA[uk] && !fX[uk + 1] && !fA[uk + 1])
          continue;
        IntervalKinematicsX kinL, kinR;
        if (!kinL.compute(prob.deltas[k - 1], xx[k - 1], aa[k - 1], xx[k], aa[k], k - 1 > 0,
                          k < N) ||
            !kinR.compute(prob.deltas[k], xx[k], aa[k], xx[k + 1], aa[k + 1], k > 0, k + 1 < N))
          return false;
        const value_type jL = (-6.0 * kinL.dv + 2.0 * kinL.a0 + 4.0 * kinL.a1) * kinL.invT;
        const value_type jR = (6.0 * kinR.dv - 4.0 * kinR.a0 - 2.0 * kinR.a1) * kinR.invT;
        const value_type u = w * (jR - jL) * invDelta;
        objOut += gammaDelta * (std::sqrt(1.0 + u * u) - 1.0);
      }
    }
    if (logProd != 1.0) logSum += std::log(logProd);
    logSumOut = logSum;
    countOut = idx;
    return std::isfinite(objOut);
  };

  value_type F = 0.0, logSum = 0.0;
  std::size_t M = 0;
  m_slacksTrial.resize(compactMaxConstraints());
  if (!evalWindowState(x, a, true, true, F, logSum, M)) return Status::InitialInfeasible;
  m_numConstraints = static_cast<Eigen::Index>(M);
  if (m_win.nFree == 0 || M == 0) {
    m_finalObj = F;
    m_finalGap = 0.0;
    return Status::Optimal;
  }

  m_slacks.resize(M);
  std::copy_n(m_slacksTrial.data(), M, m_slacks.data());
  m_invSlacks.resize(M);
  m_lam.resize(M);
  m_dlam.resize(M);
  auto fillInvSlacks = [&]() {
    m_invSlacks.resize(M);
    const value_type* const sP = m_slacks.data();
    value_type* const isP = m_invSlacks.data();
    for (std::size_t j = 0; j < M; ++j) isP[j] = 1.0 / sP[j];
  };
  fillInvSlacks();

  chol.resize(nVar);
  m_Hexact.assign(static_cast<std::size_t>(nVar) * kBand, 0.0);
  m_Hgn.assign(static_cast<std::size_t>(nVar) * kBand, 0.0);
  m_kin.resize(m_win.activeIntervals.size());
  m_gF.resize(nVar);
  m_bInv.resize(nVar);
  m_du.resize(nVar);
  m_xTrial = x;
  m_aTrial = a;
  m_xBest = x;
  m_aBest = a;
  m_xSafe = x;
  m_aSafe = a;
  value_type Fbest = F;

  value_type Mf = static_cast<value_type>(M);
  value_type invM = 1.0 / Mf;
  const value_type tol = std::max<value_type>(opts.tolerance, 1e-11);
  const value_type effTol = opts.stop_at_first_valid ? std::max<value_type>(tol, 3e-2) : tol;
  const value_type initGamma0 =
      opts.init_barrier > 0.0
          ? opts.init_barrier
          : (opts.warm_start ? std::clamp<value_type>(6.0 * effTol, 2e-3, 1.5e-2) : 0.60);
  value_type mu = std::max<value_type>(1e-12, initGamma0 * F * invM);
  for (std::size_t j = 0; j < M; ++j) m_lam[j] = mu * m_invSlacks[j];

  const value_type centerThreshFine = (effTol >= 5e-4) ? 1.0e-1 : ((effTol >= 1e-4) ? 5e-2 : 1e-2);
  constexpr value_type kXi = 0.995;
  constexpr value_type kDualLo = 1e-5;
  constexpr value_type kDualHi = 1e5;

  bool canScaleGlobally = (m_win.activeIntervals.size() == static_cast<std::size_t>(N));
  if (canScaleGlobally) {
    for (Eigen::Index k = 0; k <= N; ++k) {
      const std::size_t uk = static_cast<std::size_t>(k);
      if ((!fX[uk] && x[k] != 0.0) || (!fA[uk] && a[k] != 0.0)) {
        canScaleGlobally = false;
        break;
      }
    }
  }

  // Dynamic working-set scanner (inactive rows only) and 1D safe-backtrack expansion.
  auto scanInactive = [&](const Vector& xx, const Vector& aa, value_type addMargin,
                          bool earlyStopOnViol, std::size_t& nAdded, std::size_t& nViol) -> bool {
    nAdded = 0;
    nViol = 0;
    for (Eigen::Index k : m_win.activeKnots) {
      const std::size_t uk = static_cast<std::size_t>(k);
      const value_type xk = xx[k], ak = aa[k];
      for (std::uint32_t r = prob.knotBox2Begin[uk]; r < prob.knotBox2End[uk]; ++r) {
        const std::uint8_t mask = m_actK2[r];
        const FlatBox2& b = prob.knotBox2[r];
        if ((b.invHi <= 0.0 || (mask & 1u)) && (b.invLo <= 0.0 || (mask & 2u))) continue;
        const value_type f = b.a * ak + b.b * xk;
        if (b.invHi > 0.0 && !(mask & 1u)) {
          const value_type s = (b.hi - f) * b.invHi;
          if (!(s > 0.0) || s < addMargin) {
            m_actK2[r] |= 1u;
            ++nAdded;
            if (!(s > 0.0)) {
              ++nViol;
              if (earlyStopOnViol) return false;
            }
          }
        }
        if (b.invLo > 0.0 && !(mask & 2u)) {
          const value_type s = (b.lo + f) * b.invLo;
          if (!(s > 0.0) || s < addMargin) {
            m_actK2[r] |= 2u;
            ++nAdded;
            if (!(s > 0.0)) {
              ++nViol;
              if (earlyStopOnViol) return false;
            }
          }
        }
      }
      for (std::uint32_t r = prob.knotNorm2Begin[uk]; r < prob.knotNorm2End[uk]; ++r) {
        if (m_actKN2[r]) continue;
        const FlatNorm2& n = prob.knotNorm2[r];
        const value_type w0 = n.p1[0] * ak + n.p2[0] * xk;
        const value_type w1 = n.p1[1] * ak + n.p2[1] * xk;
        const value_type w2 = n.p1[2] * ak + n.p2[2] * xk;
        const value_type s = n.invR2 > 0.0 ? (1.0 - (w0 * w0 + w1 * w1 + w2 * w2) * n.invR2) : -1.0;
        if (!(s > 0.0) || s < addMargin) {
          m_actKN2[r] = 1u;
          ++nAdded;
          if (!(s > 0.0)) {
            ++nViol;
            if (earlyStopOnViol) return false;
          }
        }
      }
    }
    for (Eigen::Index k : m_win.activeIntervals) {
      const std::size_t uk = static_cast<std::size_t>(k);
      IntervalKinematicsX kin;
      if (!kin.compute(prob.deltas[k], xx[k], aa[k], xx[k + 1], aa[k + 1], k > 0, k + 1 < N))
        return false;
      for (std::uint32_t p = prob.sampleBegin[uk]; p < prob.sampleBegin[uk + 1]; ++p) {
        const FlatSample& smp = prob.samples[p];
        value_type sd, sdd, sddd;
        kin.evalSample(smp.basis, sd, sdd, sddd);
        const value_type sd2 = sd * sd, sd3 = sd2 * sd, sdsdd = sd * sdd, sdsdd3 = 3.0 * sdsdd;
        for (std::uint32_t r = smp.box2Begin; r < smp.box2End; ++r) {
          const std::uint8_t mask = m_actS2[r];
          const FlatBox2& b = prob.sampBox2[r];
          if ((b.invHi <= 0.0 || (mask & 1u)) && (b.invLo <= 0.0 || (mask & 2u))) continue;
          const value_type f = b.a * sdd + b.b * sd2;
          if (b.invHi > 0.0 && !(mask & 1u)) {
            const value_type s = (b.hi - f) * b.invHi;
            if (!(s > 0.0) || s < addMargin) {
              m_actS2[r] |= 1u;
              ++nAdded;
              if (!(s > 0.0)) {
                ++nViol;
                if (earlyStopOnViol) return false;
              }
            }
          }
          if (b.invLo > 0.0 && !(mask & 2u)) {
            const value_type s = (b.lo + f) * b.invLo;
            if (!(s > 0.0) || s < addMargin) {
              m_actS2[r] |= 2u;
              ++nAdded;
              if (!(s > 0.0)) {
                ++nViol;
                if (earlyStopOnViol) return false;
              }
            }
          }
        }
        for (std::uint32_t r = smp.norm2Begin; r < smp.norm2End; ++r) {
          if (m_actSN2[r]) continue;
          const FlatNorm2& n = prob.sampNorm2[r];
          const value_type w0 = n.p1[0] * sdd + n.p2[0] * sd2;
          const value_type w1 = n.p1[1] * sdd + n.p2[1] * sd2;
          const value_type w2 = n.p1[2] * sdd + n.p2[2] * sd2;
          const value_type s =
              n.invR2 > 0.0 ? (1.0 - (w0 * w0 + w1 * w1 + w2 * w2) * n.invR2) : -1.0;
          if (!(s > 0.0) || s < addMargin) {
            m_actSN2[r] = 1u;
            ++nAdded;
            if (!(s > 0.0)) {
              ++nViol;
              if (earlyStopOnViol) return false;
            }
          }
        }
        for (std::uint32_t r = smp.box3Begin; r < smp.box3End; ++r) {
          const std::uint8_t mask = m_actS3[r];
          const FlatBox3& b = prob.sampBox3[r];
          if ((b.invHi <= 0.0 || (mask & 1u)) && (b.invLo <= 0.0 || (mask & 2u))) continue;
          const value_type f = b.a * sddd + b.b * sdsdd + b.c * sd3 + b.e * sd;
          if (b.invHi > 0.0 && !(mask & 1u)) {
            const value_type s = (b.hi - f) * b.invHi;
            if (!(s > 0.0) || s < addMargin) {
              m_actS3[r] |= 1u;
              ++nAdded;
              if (!(s > 0.0)) {
                ++nViol;
                if (earlyStopOnViol) return false;
              }
            }
          }
          if (b.invLo > 0.0 && !(mask & 2u)) {
            const value_type s = (b.lo + f) * b.invLo;
            if (!(s > 0.0) || s < addMargin) {
              m_actS3[r] |= 2u;
              ++nAdded;
              if (!(s > 0.0)) {
                ++nViol;
                if (earlyStopOnViol) return false;
              }
            }
          }
        }
        for (std::uint32_t r = smp.norm3Begin; r < smp.norm3End; ++r) {
          if (m_actSN3[r]) continue;
          const FlatNorm3& n = prob.sampNorm3[r];
          const value_type w0 = n.p1[0] * sddd + n.p2[0] * sdsdd3 + n.p3[0] * sd3;
          const value_type w1 = n.p1[1] * sddd + n.p2[1] * sdsdd3 + n.p3[1] * sd3;
          const value_type w2 = n.p1[2] * sddd + n.p2[2] * sdsdd3 + n.p3[2] * sd3;
          const value_type s =
              n.invR2 > 0.0 ? (1.0 - (w0 * w0 + w1 * w1 + w2 * w2) * n.invR2) : -1.0;
          if (!(s > 0.0) || s < addMargin) {
            m_actSN3[r] = 1u;
            ++nAdded;
            if (!(s > 0.0)) {
              ++nViol;
              if (earlyStopOnViol) return false;
            }
          }
        }
      }
    }
    return true;
  };

  // Preserve existing primal-dual multipliers across working-set expansion (zero warm-dual wipe!).
  auto remapAndPromoteDuals = [&](std::size_t oldM, std::size_t newM, value_type newMu) {
    m_lamTmp.resize(newM);
    std::size_t oldIdx = 0, newIdx = 0;
    auto copyOld = [&]() {
      if (newIdx >= newM) return;
      const value_type muOverS = newMu * m_invSlacks[newIdx];
      const value_type lPrev = oldIdx < oldM ? m_lam[oldIdx++] : muOverS;
      m_lamTmp[newIdx++] =
          std::max<value_type>(1e-15, std::clamp(lPrev, kDualLo * muOverS, kDualHi * muOverS));
    };
    auto emitMask = [&](std::uint8_t& mask, std::uint8_t bit, value_type invVal) {
      if (!(mask & bit) || !(invVal > 0.0)) return;
      if (mask & static_cast<std::uint8_t>(bit << 4)) {
        copyOld();
      } else {
        if (newIdx < newM) m_lamTmp[newIdx] = newMu * m_invSlacks[newIdx];
        ++newIdx;
      }
      mask |= static_cast<std::uint8_t>(bit << 4);
    };
    for (Eigen::Index k : m_win.activeKnots) {
      const std::size_t uk = static_cast<std::size_t>(k);
      if (fX[uk]) {
        copyOld();
        if (std::isfinite(prob.xHi[k])) copyOld();
      }
      if (fA[uk]) {
        if (std::isfinite(prob.aLo[k])) copyOld();
        if (std::isfinite(prob.aHi[k])) copyOld();
      }
      for (std::uint32_t r = prob.knotBox2Begin[uk]; r < prob.knotBox2End[uk]; ++r) {
        const FlatBox2& b = prob.knotBox2[r];
        emitMask(m_actK2[r], 1u, b.invHi);
        emitMask(m_actK2[r], 2u, b.invLo);
      }
      for (std::uint32_t r = prob.knotNorm2Begin[uk]; r < prob.knotNorm2End[uk]; ++r)
        emitMask(m_actKN2[r], 1u, 1.0);
    }
    for (Eigen::Index k : m_win.activeIntervals) {
      const std::size_t uk = static_cast<std::size_t>(k);
      if (k > 0) copyOld();
      if (k + 1 < N) copyOld();
      if (prob.velW0.size() == N && (prob.velW0[k] > 0.0 || prob.velW1[k] > 0.0)) {
        copyOld();
        copyOld();
        copyOld();
      }
      for (std::uint32_t p = prob.sampleBegin[uk]; p < prob.sampleBegin[uk + 1]; ++p) {
        const FlatSample& smp = prob.samples[p];
        if (smp.vMin > 0.0) copyOld();
        if (std::isfinite(smp.vMax)) copyOld();
        for (std::uint32_t r = smp.box2Begin; r < smp.box2End; ++r) {
          const FlatBox2& b = prob.sampBox2[r];
          emitMask(m_actS2[r], 1u, b.invHi);
          emitMask(m_actS2[r], 2u, b.invLo);
        }
        for (std::uint32_t r = smp.norm2Begin; r < smp.norm2End; ++r)
          emitMask(m_actSN2[r], 1u, 1.0);
        for (std::uint32_t r = smp.box3Begin; r < smp.box3End; ++r) {
          const FlatBox3& b = prob.sampBox3[r];
          emitMask(m_actS3[r], 1u, b.invHi);
          emitMask(m_actS3[r], 2u, b.invLo);
        }
        for (std::uint32_t r = smp.norm3Begin; r < smp.norm3End; ++r)
          emitMask(m_actSN3[r], 1u, 1.0);
      }
    }
    if (oldIdx == oldM && newIdx == newM) {
      m_lam.swap(m_lamTmp);
    } else {
      m_lam.resize(newM);
      for (std::size_t j = 0; j < newM; ++j) m_lam[j] = newMu * m_invSlacks[j];
    }
  };

  // Sync working set in-place without restarting the IPM:
  // returns true if (x, a) is certified strictly feasible for ALL of `prob`.
  bool wsFailed = false;
  auto syncWorkingSet = [&](value_type addMargin, bool isFinal) -> bool {
    std::size_t nAdded = 0, nViol = 0;
    const bool scanOk = scanInactive(x, a, addMargin, false, nAdded, nViol);
    bool alreadyBuilt = false;
    const std::size_t oldM = M;
    std::size_t newM = 0;
    value_type newF = F, newLog = logSum;
    if (scanOk && nViol == 0) {
      m_xSafe = x;
      m_aSafe = a;
      if (F < Fbest) {
        Fbest = F;
        m_xBest = x;
        m_aBest = a;
      }
      if (nAdded < 16 || isFinal) return true;
      buildCompactWork(prob, m_win, &m_actK2, &m_actKN2, &m_actS2, &m_actSN2, &m_actS3, &m_actSN3,
                       m_compact);
      alreadyBuilt = true;
      m_slacksTrial.resize(compactMaxConstraints());
      if (evalWindowState(x, a, true, true, newF, newLog, newM)) {
        F = newF;
        logSum = newLog;
        M = newM;
        Mf = static_cast<value_type>(M);
        invM = 1.0 / Mf;
        m_numConstraints = static_cast<Eigen::Index>(M);
        m_slacks.resize(M);
        m_dlam.resize(M);
        std::copy_n(m_slacksTrial.data(), M, m_slacks.data());
        fillInvSlacks();
        mu *= static_cast<value_type>(oldM) * invM;
        remapAndPromoteDuals(oldM, M, mu);
        return true;
      }
      // Rare FP rounding: a newly scaled WorkBox slack rounded <= 0. Fall through to recovery.
    }

    if (!alreadyBuilt)
      buildCompactWork(prob, m_win, &m_actK2, &m_actKN2, &m_actS2, &m_actSN2, &m_actS3, &m_actSN3,
                       m_compact);

    // Fast 1-shot time-scaling if violation is tiny (gFull >= 0.95), else 5-step bisection
    // toward certified feasible (m_xSafe, m_aSafe), falling back to time-scaling if tau collapses.
    bool recovered = false;
    value_type gFull = 0.0;
    bool rfFull = false;
    if (canScaleGlobally) {
      rfFull = true;
      gFull = computeMaxFeasibleScale(prob, x, a, rfFull);
      if (rfFull && std::isfinite(gFull) && gFull >= 0.95 && gFull < 1.0) {
        const value_type gSafe = 0.98 * gFull;
        const value_type g2 = gSafe * gSafe;
        for (Eigen::Index k : m_win.activeKnots) {
          m_xTrial[k] = g2 * x[k];
          m_aTrial[k] = g2 * a[k];
        }
        m_slacksTrial.resize(compactMaxConstraints());
        if (evalWindowState(m_xTrial, m_aTrial, true, true, newF, newLog, newM)) recovered = true;
      }
    }

    if (!recovered) {
      value_type tauLo = 0.0, tauHi = 1.0;
      for (int bs = 0; bs < 5; ++bs) {
        const value_type tauMid = 0.5 * (tauLo + tauHi);
        for (Eigen::Index k : m_win.activeKnots) {
          m_xTrial[k] = m_xSafe[k] + tauMid * (x[k] - m_xSafe[k]);
          m_aTrial[k] = m_aSafe[k] + tauMid * (a[k] - m_aSafe[k]);
        }
        value_type tmpF = 0.0, tmpLog = 0.0;
        std::size_t tmpM = 0;
        if (evalWindowState(m_xTrial, m_aTrial, false, true, tmpF, tmpLog, tmpM))
          tauLo = tauMid;
        else
          tauHi = tauMid;
      }

      value_type tauSafe = tauLo > 0.0 ? 0.85 * tauLo : 0.0;
      std::size_t extraAdded = 0;
      for (int chk = 0; chk < 3 && tauSafe > 0.0; ++chk) {
        for (Eigen::Index k : m_win.activeKnots) {
          m_xTrial[k] = m_xSafe[k] + tauSafe * (x[k] - m_xSafe[k]);
          m_aTrial[k] = m_aSafe[k] + tauSafe * (a[k] - m_aSafe[k]);
        }
        std::size_t bAdd = 0, bViol = 0;
        if (scanInactive(m_xTrial, m_aTrial, 0.0, true, bAdd, bViol) && bViol == 0) break;
        extraAdded += bAdd;
        tauSafe *= 0.5;
        if (chk == 2) tauSafe = 0.0;
      }
      if (extraAdded > 0)
        buildCompactWork(prob, m_win, &m_actK2, &m_actKN2, &m_actS2, &m_actSN2, &m_actS3, &m_actSN3,
                         m_compact);
      m_slacksTrial.resize(compactMaxConstraints());
      // If chord bisection collapsed to tauSafe == 0, prefer exact time-scaling when it beats Fbest.
      if (tauSafe == 0.0 && canScaleGlobally && rfFull && std::isfinite(gFull) && gFull > 0.30 &&
          gFull < 1.0 && F / (0.96 * gFull) < Fbest) {
        const value_type gSafe = 0.96 * gFull;
        const value_type g2 = gSafe * gSafe;
        for (Eigen::Index k : m_win.activeKnots) {
          m_xTrial[k] = g2 * x[k];
          m_aTrial[k] = g2 * a[k];
        }
        recovered = evalWindowState(m_xTrial, m_aTrial, true, true, newF, newLog, newM);
      }
      if (!recovered) {
        auto applyTau = [&](value_type tau) -> bool {
          for (Eigen::Index k : m_win.activeKnots) {
            m_xTrial[k] = m_xSafe[k] + tau * (x[k] - m_xSafe[k]);
            m_aTrial[k] = m_aSafe[k] + tau * (a[k] - m_aSafe[k]);
          }
          return evalWindowState(m_xTrial, m_aTrial, true, true, newF, newLog, newM);
        };
        if (!applyTau(tauSafe)) {
          tauSafe = 0.0;
          recovered = applyTau(0.0);
        } else {
          recovered = true;
        }
        if (!recovered && canScaleGlobally) {
          bool rfSafe = true;
          const value_type gSafe0 = computeMaxFeasibleScale(prob, m_xSafe, m_aSafe, rfSafe);
          if (rfSafe && std::isfinite(gSafe0) && gSafe0 > 0.0) {
            const value_type gs = 0.98 * std::min<value_type>(gSafe0, 1.0);
            const value_type g2 = gs * gs;
            for (Eigen::Index k : m_win.activeKnots) {
              m_xTrial[k] = g2 * m_xSafe[k];
              m_aTrial[k] = g2 * m_aSafe[k];
            }
            recovered = evalWindowState(m_xTrial, m_aTrial, true, true, newF, newLog, newM);
          }
        }
      }
    }
    if (!recovered || newM == 0) {
      wsFailed = true;
      return false;
    }
    for (Eigen::Index k : m_win.activeKnots) {
      x[k] = m_xTrial[k];
      a[k] = m_aTrial[k];
    }
    m_xSafe = x;
    m_aSafe = a;
    F = newF;
    logSum = newLog;
    if (F < Fbest) {
      Fbest = F;
      m_xBest = x;
      m_aBest = a;
    }
    M = newM;
    Mf = static_cast<value_type>(M);
    invM = 1.0 / Mf;
    m_numConstraints = static_cast<Eigen::Index>(M);
    m_slacks.resize(M);
    m_dlam.resize(M);
    std::copy_n(m_slacksTrial.data(), M, m_slacks.data());
    fillInvSlacks();
    mu *= static_cast<value_type>(oldM) * invM;
    if (isFinal) mu = std::max<value_type>(mu, 2.0 * effTol * F * invM);
    remapAndPromoteDuals(oldM, M, mu);
    return false;
  };

  // Helper: division-free linearized primal/dual step bounds (aPMax, aDMax) and dlam.
  auto evalDualStep = [&](const Vector& du, value_type targetMu, value_type& aPMax,
                          value_type& aDMax) {
    std::size_t idx = 0;
    aPMax = 1.0;
    aDMax = 1.0;
    const value_type* const sIn = m_slacks.data();
    const value_type* const invSIn = m_invSlacks.data();
    const value_type* const lIn = m_lam.data();
    value_type* const dlamOut = m_dlam.data();

    auto step1 = [&](value_type dc) {
      const value_type s = sIn[idx], invS = invSIn[idx], l = lIn[idx];
      if (dc * aPMax > kXi * s) aPMax = (kXi * s) / dc;
      const value_type dl = (targetMu + l * dc) * invS - l;
      dlamOut[idx] = dl;
      if (dl * aDMax < -kXi * l) aDMax = (-kXi * l) / dl;
      ++idx;
    };

    for (std::size_t ki = 0; ki < m_win.activeKnots.size(); ++ki) {
      const Eigen::Index k = m_win.activeKnots[ki];
      const std::size_t uk = static_cast<std::size_t>(k);
      const Eigen::Index lk = k - k0;
      const value_type xk = x[k], ak = a[k];
      const value_type dx = du[2 * lk], da = du[2 * lk + 1];
      if (fX[uk]) {
        if (dx < 0.0) aPMax = std::min(aPMax, (-kXi * xk) / dx);
        step1(-dx / m_xRef[k]);
        const value_type xhi = prob.xHi[k];
        if (std::isfinite(xhi)) step1(dx / std::max<value_type>(xhi, m_xRef[k]));
      }
      if (fA[uk]) {
        const value_type alo = prob.aLo[k], ahi = prob.aHi[k];
        if (std::isfinite(alo)) step1(-da / std::max<value_type>(std::abs(alo), aSc));
        if (std::isfinite(ahi)) step1(da / std::max<value_type>(std::abs(ahi), aSc));
      }
      for (std::uint32_t ri = cw.knotBox2Begin[ki]; ri < cw.knotBox2End[ki]; ++ri) {
        const WorkBox2& b = cw.knotBox2[ri];
        step1(b.a * da + b.b * dx);
      }
      for (std::uint32_t ri = cw.knotNorm2Begin[ki]; ri < cw.knotNorm2End[ki]; ++ri) {
        const FlatNorm2& n = cw.knotNorm2[ri];
        const value_type w0 = n.p1[0] * ak + n.p2[0] * xk;
        const value_type w1 = n.p1[1] * ak + n.p2[1] * xk;
        const value_type w2 = n.p1[2] * ak + n.p2[2] * xk;
        const value_type twoInv = 2.0 * n.invR2;
        const value_type gx = twoInv * (w0 * n.p2[0] + w1 * n.p2[1] + w2 * n.p2[2]);
        const value_type ga = twoInv * (w0 * n.p1[0] + w1 * n.p1[1] + w2 * n.p1[2]);
        step1(gx * dx + ga * da);
      }
    }

    for (std::size_t ai = 0; ai < m_win.activeIntervals.size(); ++ai) {
      const Eigen::Index k = m_win.activeIntervals[ai];
      const Eigen::Index lk = k - k0;
      const IntervalKinematicsX& kin = m_kin[ai];
      const value_type dz[4] = {du[2 * lk], du[2 * lk + 1], du[2 * lk + 2], du[2 * lk + 3]};
      const value_type dT =
          kin.gTx[0] * dz[0] + kin.gTx[1] * dz[1] + kin.gTx[2] * dz[2] + kin.gTx[3] * dz[3];
      const value_type dv0 = kin.iv0 * dz[0], dv1 = kin.iv1 * dz[2], ddv = dv1 - dv0;
      const value_type da0 = dz[1], da1 = dz[3];
      const value_type dP1 = dv0 + (kin.T * da0 + kin.a0 * dT) / 3.0;
      const value_type dP2 = dv1 - (kin.T * da1 + kin.a1 * dT) / 3.0;
      if (k > 0) step1(-dP1 / m_vRef[k]);
      if (k + 1 < N) step1(-dP2 / m_vRef[k + 1]);
      if (prob.velW0.size() == N) {
        const value_type w0 = prob.velW0[k], w1 = prob.velW1[k];
        if (w0 > 0.0 || w1 > 0.0) {
          step1(0.25 * (w1 * dv0 + 3.0 * w0 * dP1));
          step1(0.5 * (w1 * dP1 + w0 * dP2));
          step1(0.25 * (3.0 * w1 * dP2 + w0 * dv1));
        }
      }
      for (std::uint32_t p = cw.sampleBegin[ai]; p < cw.sampleBegin[ai + 1]; ++p) {
        const FlatSample& smp = cw.samples[p];
        const QuinticBasis& basis = smp.basis;
        value_type sd, sdd, sddd, dsd, dsdd, dsddd;
        if (basis.theta <= 0.0) {
          sd = kin.v0;
          sdd = kin.a0;
          const value_type Nj = 6.0 * kin.dv - 4.0 * kin.a0 - 2.0 * kin.a1;
          sddd = Nj * kin.invT;
          dsd = dv0;
          dsdd = da0;
          dsddd = (6.0 * kin.invT2) * ddv - kin.invT * (4.0 * da0 + 2.0 * da1) -
                  ((Nj + 6.0 * kin.dv) * kin.invT2) * dT;
        } else if (basis.theta >= 1.0) {
          sd = kin.v1;
          sdd = kin.a1;
          const value_type Nj = -6.0 * kin.dv + 2.0 * kin.a0 + 4.0 * kin.a1;
          sddd = Nj * kin.invT;
          dsd = dv1;
          dsdd = da1;
          dsddd = (-6.0 * kin.invT2) * ddv + kin.invT * (2.0 * da0 + 4.0 * da1) -
                  ((Nj - 6.0 * kin.dv) * kin.invT2) * dT;
        } else {
          const value_type Ca = basis.h10 * kin.a0 + basis.h11 * kin.a1;
          const value_type Nj = basis.ce * kin.dv + basis.cf0 * kin.a0 + basis.cf1 * kin.a1;
          sd = basis.h00 * kin.v0 + basis.h01 * kin.v1 + kin.T * Ca;
          sdd = basis.cd * kin.dv + basis.cb0 * kin.a0 + basis.cb1 * kin.a1;
          sddd = Nj * kin.invT;
          dsd = basis.h00 * dv0 + basis.h01 * dv1 + kin.T * (basis.h10 * da0 + basis.h11 * da1) +
                Ca * dT;
          dsdd = (basis.cd * kin.invT) * ddv + basis.cb0 * da0 + basis.cb1 * da1 -
                 (basis.cd * kin.dv * kin.invT) * dT;
          dsddd = (basis.ce * kin.invT2) * ddv + kin.invT * (basis.cf0 * da0 + basis.cf1 * da1) -
                  ((Nj + basis.ce * kin.dv) * kin.invT2) * dT;
        }
        const value_type sd2 = sd * sd, sd3 = sd2 * sd, sdsdd3 = 3.0 * sd * sdd;

        if (smp.vMin > 0.0) step1(-dsd / std::max<value_type>(smp.vMin, m_vRef[k]));
        if (std::isfinite(smp.vMax)) step1(dsd / smp.vMax);
        for (std::uint32_t ri = smp.box2Begin; ri < smp.box2End; ++ri) {
          const WorkBox2& b = cw.sampBox2[ri];
          step1((2.0 * b.b * sd) * dsd + b.a * dsdd);
        }
        for (std::uint32_t ri = smp.norm2Begin; ri < smp.norm2End; ++ri) {
          const FlatNorm2& n = cw.sampNorm2[ri];
          const value_type w0 = n.p1[0] * sdd + n.p2[0] * sd2;
          const value_type w1 = n.p1[1] * sdd + n.p2[1] * sd2;
          const value_type w2 = n.p1[2] * sdd + n.p2[2] * sd2;
          const value_type twoInv = 2.0 * n.invR2;
          const value_type d0 = twoInv * (2.0 * sd) * (w0 * n.p2[0] + w1 * n.p2[1] + w2 * n.p2[2]);
          const value_type d1 = twoInv * (w0 * n.p1[0] + w1 * n.p1[1] + w2 * n.p1[2]);
          step1(d0 * dsd + d1 * dsdd);
        }
        for (std::uint32_t ri = smp.box3Begin; ri < smp.box3End; ++ri) {
          const WorkBox3& b = cw.sampBox3[ri];
          step1((b.b * sdd + 3.0 * b.c * sd2 + b.e) * dsd + (b.b * sd) * dsdd + b.a * dsddd);
        }
        for (std::uint32_t ri = smp.norm3Begin; ri < smp.norm3End; ++ri) {
          const FlatNorm3& n = cw.sampNorm3[ri];
          const value_type w0 = n.p1[0] * sddd + n.p2[0] * sdsdd3 + n.p3[0] * sd3;
          const value_type w1 = n.p1[1] * sddd + n.p2[1] * sdsdd3 + n.p3[1] * sd3;
          const value_type w2 = n.p1[2] * sddd + n.p2[2] * sdsdd3 + n.p3[2] * sd3;
          const value_type twoInv = 2.0 * n.invR2;
          const value_type wp2 = w0 * n.p2[0] + w1 * n.p2[1] + w2 * n.p2[2];
          const value_type wp3 = w0 * n.p3[0] + w1 * n.p3[1] + w2 * n.p3[2];
          const value_type wp1 = w0 * n.p1[0] + w1 * n.p1[1] + w2 * n.p1[2];
          step1(twoInv * ((3.0 * sdd * wp2 + 3.0 * sd2 * wp3) * dsd + (3.0 * sd * wp2) * dsdd +
                          wp1 * dsddd));
        }
      }
    }
  };

  // Helper: assemble either exact Newton or SPD Gauss-Newton Hessian (and optionally gF, bInv).
  auto assembleSystem = [&](bool buildExact, std::vector<value_type>& Hout,
                            bool fillGrads) -> bool {
    std::fill(Hout.begin(), Hout.end(), 0.0);
    if (fillGrads) {
      m_gF.setZero();
      m_bInv.setZero();
    }

    std::size_t idx = 0;
    const value_type* const invSIn = m_invSlacks.data();
    const value_type* const lIn = m_lam.data();
    for (std::size_t ki = 0; ki < m_win.activeKnots.size(); ++ki) {
      const Eigen::Index k = m_win.activeKnots[ki];
      const std::size_t uk = static_cast<std::size_t>(k);
      const Eigen::Index lk = k - k0;
      const value_type xk = x[k], ak = a[k];
      value_type bx = 0.0, ba = 0.0, h00 = 0.0, h10 = 0.0, h11 = 0.0;

      if (fX[uk]) {
        const value_type invR = 1.0 / m_xRef[k];
        {
          const value_type invS = invSIn[idx], l = lIn[idx++];
          bx -= invR * invS;
          h00 += (l * invS) * invR * invR;
        }
        const value_type xhi = prob.xHi[k];
        if (std::isfinite(xhi)) {
          const value_type invH = 1.0 / std::max<value_type>(xhi, m_xRef[k]);
          const value_type invS = invSIn[idx], l = lIn[idx++];
          bx += invH * invS;
          h00 += (l * invS) * invH * invH;
        }
      }
      if (fA[uk]) {
        const value_type alo = prob.aLo[k], ahi = prob.aHi[k];
        if (std::isfinite(alo)) {
          const value_type invSc = 1.0 / std::max<value_type>(std::abs(alo), aSc);
          const value_type invS = invSIn[idx], l = lIn[idx++];
          ba -= invSc * invS;
          h11 += (l * invS) * invSc * invSc;
        }
        if (std::isfinite(ahi)) {
          const value_type invSc = 1.0 / std::max<value_type>(std::abs(ahi), aSc);
          const value_type invS = invSIn[idx], l = lIn[idx++];
          ba += invSc * invS;
          h11 += (l * invS) * invSc * invSc;
        }
      }
      // Knot 2nd-order constraints are 100% LINEAR in (x_k, a_k) — zero curvature!
      for (std::uint32_t ri = cw.knotBox2Begin[ki]; ri < cw.knotBox2End[ki]; ++ri) {
        const WorkBox2& b = cw.knotBox2[ri];
        const value_type invS = invSIn[idx], l = lIn[idx++];
        const value_type sig = l * invS;
        bx += invS * b.b;
        ba += invS * b.a;
        h00 += sig * b.b * b.b;
        h10 += sig * b.a * b.b;
        h11 += sig * b.a * b.a;
      }
      // Knot Norm2 is a 100% CONVEX ELLIPSOID in (x_k, a_k) — exact Hessian is PSD!
      for (std::uint32_t ri = cw.knotNorm2Begin[ki]; ri < cw.knotNorm2End[ki]; ++ri) {
        const FlatNorm2& n = cw.knotNorm2[ri];
        const value_type invS = invSIn[idx], l = lIn[idx++];
        const value_type w0 = n.p1[0] * ak + n.p2[0] * xk;
        const value_type w1 = n.p1[1] * ak + n.p2[1] * xk;
        const value_type w2 = n.p1[2] * ak + n.p2[2] * xk;
        const value_type twoInv = 2.0 * n.invR2;
        const value_type dx = twoInv * (w0 * n.p2[0] + w1 * n.p2[1] + w2 * n.p2[2]);
        const value_type da = twoInv * (w0 * n.p1[0] + w1 * n.p1[1] + w2 * n.p1[2]);
        const value_type sig = l * invS;
        const value_type cGN = twoInv * l;
        bx += invS * dx;
        ba += invS * da;
        h00 += sig * dx * dx + cGN * (n.p2[0] * n.p2[0] + n.p2[1] * n.p2[1] + n.p2[2] * n.p2[2]);
        h10 += sig * da * dx + cGN * (n.p1[0] * n.p2[0] + n.p1[1] * n.p2[1] + n.p1[2] * n.p2[2]);
        h11 += sig * da * da + cGN * (n.p1[0] * n.p1[0] + n.p1[1] * n.p1[1] + n.p1[2] * n.p1[2]);
      }
      if (fillGrads) {
        m_bInv[2 * lk] += bx;
        m_bInv[2 * lk + 1] += ba;
      }
      scatter2x2<kBand>(Hout, lk, h00, h10, h11);
    }

    for (std::size_t ai = 0; ai < m_win.activeIntervals.size(); ++ai) {
      const Eigen::Index k = m_win.activeIntervals[ai];
      const Eigen::Index lk = k - k0;
      const bool hasP1 = k > 0, hasP2 = k + 1 < N;
      IntervalKinematicsX& kin = m_kin[ai];
      if (fillGrads) {
        if (!kin.compute(prob.deltas[k], x[k], a[k], x[k + 1], a[k + 1], hasP1, hasP2))
          return false;
        for (int w = 0; w < 4; ++w) m_gF[2 * lk + w] += kin.gTx[w];
      }

      value_type Hloc[4][4]{};
      const value_type invKinM = 1.0 / kin.M;
      const value_type pVec[4] = {0.5, kin.T / 6.0, 0.5, -kin.T / 6.0};
      const value_type dSc[4] = {kin.iv0, 1.0, kin.iv1, 1.0};
      value_type sumHT = 0.0, sumGG = 0.0, sumVec[4]{};
      value_type sumGV0 = kin.gTv[0], sumGV1 = kin.gTv[2];
      if (buildExact) {
        sumHT = 1.0;
      } else {
        const value_type cTgn = 2.0 * kin.invT;
        const value_type cA = (kin.T * kin.T * kin.T) / (72.0 * kin.M * kin.M);
        for (int r = 0; r < 4; ++r)
          for (int c = 0; c <= r; ++c) Hloc[r][c] += cTgn * kin.gTx[r] * kin.gTx[c];
        Hloc[1][1] += cA;
        Hloc[3][1] -= cA;
        Hloc[3][3] += cA;
      }

      // Optional Band-3 L2 smoothness penalty on quadratic acceleration arch (bulge).
      if (prob.bulgeWeight.size() == N) {
        const value_type bw = prob.bulgeWeight[k];
        if (bw > 0.0) {
          const value_type bulge = 0.75 * (kin.a0 + kin.a1) - 1.5 * kin.dv;
          const value_type d15T = 1.5 * kin.invT;
          const value_type d15dvT = d15T * kin.dv;
          const value_type gBv[4] = {d15T + d15dvT * kin.gTv[0], 0.75 + d15dvT * kin.gTv[1],
                                     -d15T + d15dvT * kin.gTv[2], 0.75 + d15dvT * kin.gTv[3]};
          const value_type gBx[4] = {gBv[0] * kin.iv0, gBv[1], gBv[2] * kin.iv1, gBv[3]};
          if (fillGrads)
            for (int w = 0; w < 4; ++w) m_gF[2 * lk + w] += (bw * bulge) * gBx[w];
          for (int r = 0; r < 4; ++r)
            for (int c = 0; c <= r; ++c) Hloc[r][c] += bw * gBx[r] * gBx[c];
        }
      }

      auto addPBarrier = [&](value_type invRef, const value_type gPv[4], value_type aSign,
                             value_type aVal, int aIdx) {
        const value_type invS = invSIn[idx], l = lIn[idx++];
        const value_type invSc = -invRef;
        const value_type sig = (l * invS) * invSc * invSc;
        const value_type gPx[4] = {gPv[0] * kin.iv0, gPv[1], gPv[2] * kin.iv1, gPv[3]};
        for (int r = 0; r < 4; ++r) {
          if (fillGrads) m_bInv[2 * lk + r] += (invS * invSc) * gPx[r];
          for (int c = 0; c <= r; ++c) Hloc[r][c] += sig * gPx[r] * gPx[c];
        }
        if (buildExact) {
          const value_type wP = l * invSc * (aSign / 3.0);
          sumHT += wP * aVal;
          sumVec[aIdx] += wP;
          sumGV0 += l * invSc * gPv[0];
          sumGV1 += l * invSc * gPv[2];
        }
      };
      const value_type gP1v[4] = {1.0 + (kin.a0 / 3.0) * kin.gTv[0],
                                  kin.T / 3.0 + (kin.a0 / 3.0) * kin.gTv[1],
                                  (kin.a0 / 3.0) * kin.gTv[2], (kin.a0 / 3.0) * kin.gTv[3]};
      const value_type gP2v[4] = {-(kin.a1 / 3.0) * kin.gTv[0], -(kin.a1 / 3.0) * kin.gTv[1],
                                  1.0 - (kin.a1 / 3.0) * kin.gTv[2],
                                  -kin.T / 3.0 - (kin.a1 / 3.0) * kin.gTv[3]};
      if (hasP1) addPBarrier(1.0 / m_vRef[k], gP1v, 1.0, kin.a0, 1);
      if (hasP2) addPBarrier(1.0 / m_vRef[k + 1], gP2v, -1.0, kin.a1, 3);
      if (prob.velW0.size() == N) {
        const value_type w0 = prob.velW0[k], w1 = prob.velW1[k];
        if (w0 > 0.0 || w1 > 0.0) {
          auto addVelHull = [&](value_type a0, value_type a1, value_type a2, value_type a3) {
            const value_type invS = invSIn[idx], l = lIn[idx++];
            const value_type sig = l * invS;
            const value_type gCv[4] = {
                a0 + a1 * gP1v[0] + a2 * gP2v[0], a1 * gP1v[1] + a2 * gP2v[1],
                a1 * gP1v[2] + a2 * gP2v[2] + a3, a1 * gP1v[3] + a2 * gP2v[3]};
            const value_type gCx[4] = {gCv[0] * kin.iv0, gCv[1], gCv[2] * kin.iv1, gCv[3]};
            for (int r = 0; r < 4; ++r) {
              if (fillGrads) m_bInv[2 * lk + r] += invS * gCx[r];
              for (int c = 0; c <= r; ++c) Hloc[r][c] += sig * gCx[r] * gCx[c];
            }
            if (buildExact) {
              sumHT += l * (a1 * (kin.a0 / 3.0) - a2 * (kin.a1 / 3.0));
              sumVec[1] += l * (a1 / 3.0);
              sumVec[3] -= l * (a2 / 3.0);
              sumGV0 += l * gCv[0];
              sumGV1 += l * gCv[2];
            }
          };
          addVelHull(0.25 * w1, 0.75 * w0, 0.0, 0.0);
          addVelHull(0.0, 0.5 * w1, 0.5 * w0, 0.0);
          addVelHull(0.0, 0.0, 0.75 * w1, 0.25 * w0);
        }
      }

      for (std::uint32_t p = cw.sampleBegin[ai]; p < cw.sampleBegin[ai + 1]; ++p) {
        const FlatSample& smp = cw.samples[p];
        value_type sd, sdd, sddd;
        kin.evalSample(smp.basis, sd, sdd, sddd);
        const value_type sd2 = sd * sd, sd3 = sd2 * sd, sdsdd3 = 3.0 * sd * sdd;
        value_type wBar[3]{}, wLam[3]{}, W[3][3]{};

        auto accumR1 = [&](value_type d0, value_type d1, value_type d2, value_type invS,
                           value_type l) {
          const value_type sig = l * invS;
          wBar[0] += invS * d0;
          wBar[1] += invS * d1;
          wBar[2] += invS * d2;
          wLam[0] += l * d0;
          wLam[1] += l * d1;
          wLam[2] += l * d2;
          W[0][0] += sig * d0 * d0;
          W[1][0] += sig * d1 * d0;
          W[1][1] += sig * d1 * d1;
          W[2][0] += sig * d2 * d0;
          W[2][1] += sig * d2 * d1;
          W[2][2] += sig * d2 * d2;
        };

        if (smp.vMin > 0.0) {
          const value_type invV = 1.0 / std::max<value_type>(smp.vMin, m_vRef[k]);
          const value_type invS = invSIn[idx], l = lIn[idx++];
          accumR1(-invV, 0.0, 0.0, invS, l);
        }
        if (std::isfinite(smp.vMax)) {
          const value_type invV = 1.0 / smp.vMax;
          const value_type invS = invSIn[idx], l = lIn[idx++];
          accumR1(invV, 0.0, 0.0, invS, l);
        }
        for (std::uint32_t ri = smp.box2Begin; ri < smp.box2End; ++ri) {
          const WorkBox2& b = cw.sampBox2[ri];
          const value_type invS = invSIn[idx], l = lIn[idx++];
          accumR1(2.0 * b.b * sd, b.a, 0.0, invS, l);
          if (buildExact) W[0][0] += l * (2.0 * b.b);
        }
        for (std::uint32_t ri = smp.norm2Begin; ri < smp.norm2End; ++ri) {
          const FlatNorm2& n = cw.sampNorm2[ri];
          const value_type invS = invSIn[idx], l = lIn[idx++];
          const value_type w0 = n.p1[0] * sdd + n.p2[0] * sd2;
          const value_type w1 = n.p1[1] * sdd + n.p2[1] * sd2;
          const value_type w2 = n.p1[2] * sdd + n.p2[2] * sd2;
          const value_type twoInv = 2.0 * n.invR2;
          const value_type wp2 = w0 * n.p2[0] + w1 * n.p2[1] + w2 * n.p2[2];
          const value_type wp1 = w0 * n.p1[0] + w1 * n.p1[1] + w2 * n.p1[2];
          accumR1(twoInv * (2.0 * sd * wp2), twoInv * wp1, 0.0, invS, l);
          const value_type cGN = twoInv * l;
          const value_type p22 = n.p2[0] * n.p2[0] + n.p2[1] * n.p2[1] + n.p2[2] * n.p2[2];
          const value_type p12 = n.p1[0] * n.p2[0] + n.p1[1] * n.p2[1] + n.p1[2] * n.p2[2];
          const value_type p11 = n.p1[0] * n.p1[0] + n.p1[1] * n.p1[1] + n.p1[2] * n.p1[2];
          W[0][0] += cGN * (4.0 * sd2 * p22);
          W[1][0] += cGN * (2.0 * sd * p12);
          W[1][1] += cGN * p11;
          if (buildExact) W[0][0] += (2.0 * cGN) * wp2;
        }
        for (std::uint32_t ri = smp.box3Begin; ri < smp.box3End; ++ri) {
          const WorkBox3& b = cw.sampBox3[ri];
          const value_type invS = invSIn[idx], l = lIn[idx++];
          accumR1(b.b * sdd + 3.0 * b.c * sd2 + b.e, b.b * sd, b.a, invS, l);
          if (buildExact) {
            W[0][0] += l * (6.0 * b.c * sd);
            W[1][0] += l * b.b;
          }
        }
        for (std::uint32_t ri = smp.norm3Begin; ri < smp.norm3End; ++ri) {
          const FlatNorm3& n = cw.sampNorm3[ri];
          const value_type invS = invSIn[idx], l = lIn[idx++];
          const value_type w0 = n.p1[0] * sddd + n.p2[0] * sdsdd3 + n.p3[0] * sd3;
          const value_type w1 = n.p1[1] * sddd + n.p2[1] * sdsdd3 + n.p3[1] * sd3;
          const value_type w2 = n.p1[2] * sddd + n.p2[2] * sdsdd3 + n.p3[2] * sd3;
          const value_type twoInv = 2.0 * n.invR2;
          const value_type wp2 = w0 * n.p2[0] + w1 * n.p2[1] + w2 * n.p2[2];
          const value_type wp3 = w0 * n.p3[0] + w1 * n.p3[1] + w2 * n.p3[2];
          const value_type wp1 = w0 * n.p1[0] + w1 * n.p1[1] + w2 * n.p1[2];
          accumR1(twoInv * (3.0 * sdd * wp2 + 3.0 * sd2 * wp3), twoInv * (3.0 * sd * wp2),
                  twoInv * wp1, invS, l);
          const value_type cGN = twoInv * l;
          const value_type j0[3] = {3.0 * sdd * n.p2[0] + 3.0 * sd2 * n.p3[0],
                                    3.0 * sdd * n.p2[1] + 3.0 * sd2 * n.p3[1],
                                    3.0 * sdd * n.p2[2] + 3.0 * sd2 * n.p3[2]};
          const value_type j1[3] = {3.0 * sd * n.p2[0], 3.0 * sd * n.p2[1], 3.0 * sd * n.p2[2]};
          const value_type* j2 = n.p1;
          auto dot3 = [](const value_type u[3], const value_type v[3]) {
            return u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
          };
          W[0][0] += cGN * dot3(j0, j0);
          W[1][0] += cGN * dot3(j1, j0);
          W[1][1] += cGN * dot3(j1, j1);
          W[2][0] += cGN * dot3(j2, j0);
          W[2][1] += cGN * dot3(j2, j1);
          W[2][2] += cGN * dot3(j2, j2);
          if (buildExact) {
            W[0][0] += (6.0 * sd * cGN) * wp3;
            W[1][0] += (3.0 * cGN) * wp2;
          }
        }

        value_type Jv[3][4], Jx[3][4];
        kin.sampleJacobian(smp.basis, Jv, Jx);
        if (smp.basis.theta <= 0.0) {
          if (fillGrads) {
            m_bInv[2 * lk] += wBar[0] * kin.iv0 + wBar[2] * Jx[2][0];
            m_bInv[2 * lk + 1] += wBar[1] + wBar[2] * Jx[2][1];
            m_bInv[2 * lk + 2] += wBar[2] * Jx[2][2];
            m_bInv[2 * lk + 3] += wBar[2] * Jx[2][3];
          }
          IntervalKinematicsX::project3x4Endpoint(0, 1, kin.iv0, Jx[2], W, Hloc);
        } else if (smp.basis.theta >= 1.0) {
          if (fillGrads) {
            m_bInv[2 * lk] += wBar[2] * Jx[2][0];
            m_bInv[2 * lk + 1] += wBar[2] * Jx[2][1];
            m_bInv[2 * lk + 2] += wBar[0] * kin.iv1 + wBar[2] * Jx[2][2];
            m_bInv[2 * lk + 3] += wBar[1] + wBar[2] * Jx[2][3];
          }
          IntervalKinematicsX::project3x4Endpoint(2, 3, kin.iv1, Jx[2], W, Hloc);
        } else {
          if (fillGrads) {
            for (int col = 0; col < 4; ++col)
              m_bInv[2 * lk + col] +=
                  wBar[0] * Jx[0][col] + wBar[1] * Jx[1][col] + wBar[2] * Jx[2][col];
          }
          project3x4(Jx, W, Hloc);
        }
        if (buildExact)
          kin.accumKinematicCurvature(smp.basis, Jv, wLam[0], wLam[1], wLam[2], sumHT, sumGG,
                                      sumVec, sumGV0, sumGV1);
      }
      // Collapsed interval-level exact kinematic curvature (objective + P1/P2 + all samples).
      if (buildExact) {
        const value_type totalGG = sumGG - sumHT * (2.0 * kin.alpha * invKinM);
        const value_type cP = -sumHT * invKinM;
        const value_type vTot[4] = {sumVec[0] + cP * pVec[0], sumVec[1] + cP * pVec[1],
                                    sumVec[2] + cP * pVec[2], sumVec[3] + cP * pVec[3]};
        for (int r = 0; r < 4; ++r) {
          const value_type vr = vTot[r], gr = kin.gTv[r], dr = dSc[r];
          for (int c = 0; c <= r; ++c)
            Hloc[r][c] +=
                dr * (totalGG * gr * kin.gTv[c] + vr * kin.gTv[c] + gr * vTot[c]) * dSc[c];
        }
      }
      if (kin.x0 > 0.0) Hloc[0][0] -= (kin.iv0 / (2.0 * kin.x0)) * sumGV0;
      if (kin.x1 > 0.0) Hloc[2][2] -= (kin.iv1 / (2.0 * kin.x1)) * sumGV1;
      scatter4x4<kBand>(Hout, lk, Hloc);
    }

    if constexpr (HalfBand == 5) {
      const value_type gamma = prob.knotJumpPenalty;
      const value_type delta = prob.knotJumpHuber;
      const value_type invDelta = 1.0 / delta;
      const Eigen::Index kLo = std::max<Eigen::Index>(1, m_win.kBegin);
      const Eigen::Index kHi = std::min<Eigen::Index>(N - 1, m_win.kEnd);
      const bool fullWin = (m_win.activeIntervals.size() == static_cast<std::size_t>(N));
      for (Eigen::Index k = kLo; k <= kHi; ++k) {
        const value_type w = prob.knotJumpScale[k];
        if (!(w > 0.0)) continue;
        const std::size_t uk = static_cast<std::size_t>(k);
        if (!fX[uk - 1] && !fA[uk - 1] && !fX[uk] && !fA[uk] && !fX[uk + 1] && !fA[uk + 1])
          continue;
        IntervalKinematicsX kinLBuf, kinRBuf;
        const IntervalKinematicsX* pL = nullptr;
        const IntervalKinematicsX* pR = nullptr;
        if (fullWin) {
          pL = &m_kin[uk - 1];
          pR = &m_kin[uk];
        } else {
          if (!kinLBuf.compute(prob.deltas[k - 1], x[k - 1], a[k - 1], x[k], a[k], k - 1 > 0,
                               k < N) ||
              !kinRBuf.compute(prob.deltas[k], x[k], a[k], x[k + 1], a[k + 1], k > 0, k + 1 < N))
            return false;
          pL = &kinLBuf;
          pR = &kinRBuf;
        }
        const IntervalKinematicsX &kinL = *pL, &kinR = *pR;
        const value_type NjL = -6.0 * kinL.dv + 2.0 * kinL.a0 + 4.0 * kinL.a1;
        const value_type NjR = 6.0 * kinR.dv - 4.0 * kinR.a0 - 2.0 * kinR.a1;
        const value_type u = w * (NjR * kinR.invT - NjL * kinL.invT) * invDelta;
        const value_type q = std::sqrt(1.0 + u * u);
        const value_type dPsi = gamma * (u / q);
        // Convex MM/IRLS secant curvature gamma / (delta * q) >= psi'' avoids q^3 collapse.
        const value_type ddPsi = gamma * invDelta / q;
        const value_type cTL = -(NjL - 6.0 * kinL.dv) * kinL.invT2;
        const value_type gL[4] = {(6.0 * kinL.invT2 + cTL * kinL.gTv[0]) * kinL.iv0,
                                  2.0 * kinL.invT + cTL * kinL.gTv[1],
                                  (-6.0 * kinL.invT2 + cTL * kinL.gTv[2]) * kinL.iv1,
                                  4.0 * kinL.invT + cTL * kinL.gTv[3]};
        const value_type cTR = -(NjR + 6.0 * kinR.dv) * kinR.invT2;
        const value_type gR[4] = {(-6.0 * kinR.invT2 + cTR * kinR.gTv[0]) * kinR.iv0,
                                  -4.0 * kinR.invT + cTR * kinR.gTv[1],
                                  (6.0 * kinR.invT2 + cTR * kinR.gTv[2]) * kinR.iv1,
                                  -2.0 * kinR.invT + cTR * kinR.gTv[3]};
        const value_type g6[6] = {-w * gL[0],          -w * gL[1], w * (gR[0] - gL[2]),
                                  w * (gR[1] - gL[3]), w * gR[2],  w * gR[3]};
        const Eigen::Index base = 2 * (k - 1 - k0);
        for (int rr = 0; rr < 6; ++rr) {
          const Eigen::Index gi = base + rr;
          if (gi < 0 || gi >= nVar) continue;
          if (fillGrads) m_gF[gi] += dPsi * g6[rr];
          value_type* row = Hout.data() + static_cast<std::size_t>(gi) * kBand;
          const value_type dg = ddPsi * g6[rr];
          for (int cc = 0; cc <= rr; ++cc) {
            const Eigen::Index gj = base + cc;
            if (gj < 0 || gj >= nVar) continue;
            row[rr - cc] += dg * g6[cc];
          }
        }
      }
    }

    applyFixedMask<kBand>(Hout, m_win.freeMask, nVar);
    if (fillGrads) {
      for (Eigen::Index i = 0; i < nVar; ++i) {
        if (!m_win.freeMask[static_cast<std::size_t>(i)]) {
          m_gF[i] = 0.0;
          m_bInv[i] = 0.0;
        }
      }
    }
    return true;
  };

  bool converged = false;

  for (int it = 0, maxIt = opts.max_iterations; it < maxIt; ++it) {
    m_iterations = it + 1;
    m_finalGap = (Mf * mu) / std::max<value_type>(F, 1e-12);
    m_finalObj = F;

    // 1. Assemble single Hessian (exact Newton if enabled, else SPD Gauss-Newton).
    if (!assembleSystem(opts.use_exact_hessian, opts.use_exact_hessian ? m_Hexact : m_Hgn, true))
      return Status::NumericalFailure;

    // 2. Factorize Hessian (lazy GN assembly only on rare exact-Newton indefiniteness).
    bool usedExact = false;
    bool gnBuilt = !opts.use_exact_hessian;
    if (opts.use_exact_hessian && factorWithChol(chol, m_Hexact, true)) {
      usedExact = true;
    } else {
      if (!gnBuilt) {
        if (!assembleSystem(false, m_Hgn, false)) return Status::NumericalFailure;
        gnBuilt = true;
      }
      if (!factorWithChol(chol, m_Hgn, false)) return Status::NumericalFailure;
    }

    // 3. Cached-factorization barrier reduction (H does not depend on mu!):
    //    drop mu faster while far from optimum, tighten centering near convergence.
    value_type dec = 0.0;
    for (int muRed = 0; muRed < 10; ++muRed) {
      for (Eigen::Index i = 0; i < nVar; ++i) m_du[i] = -(m_gF[i] + mu * m_bInv[i]);
      chol.solveScaledInPlace(m_du);
      dec = -(m_gF + mu * m_bInv).dot(m_du);
      const value_type kMu = Mf * mu;
      if (!std::isfinite(dec)) break;
      if (kMu <= effTol * F && dec <= effTol * F) {
        m_finalGap = kMu / std::max<value_type>(F, 1e-12);
        converged = true;
        break;
      }
      const value_type muHat = kMu / std::max<value_type>(F, 1e-12);
      const value_type cThresh = (muHat > 0.15) ? 0.35 : centerThreshFine;
      const value_type mDrop = (muHat > 0.15) ? 0.25 : 0.20;
      if (dec <= cThresh * kMu && kMu > effTol * F) {
        const value_type nextHat = std::min<value_type>(mDrop * muHat, muHat * std::sqrt(muHat));
        const value_type muMin = (effTol >= 5e-4 ? 0.65 : 0.25) * effTol * F * invM;
        mu = std::max(muMin, nextHat * F * invM);
        continue;
      }
      break;
    }
    if (converged) {
      if (!useWS || syncWorkingSet(0.15, true)) break;
      if (wsFailed) return Status::NumericalFailure;
      converged = false;
      if (opts.max_iterations >= 20 && maxIt < opts.max_iterations + 8) ++maxIt;
      continue;
    }

    if (!(dec > 0.0) || !std::isfinite(dec)) {
      if (!gnBuilt) {
        if (!assembleSystem(false, m_Hgn, false)) return Status::NumericalFailure;
        gnBuilt = true;
      }
      if (!factorWithChol(chol, m_Hgn, false)) return Status::NumericalFailure;
      usedExact = false;
      for (Eigen::Index i = 0; i < nVar; ++i) m_du[i] = -(m_gF[i] + mu * m_bInv[i]);
      chol.solveScaledInPlace(m_du);
      dec = -(m_gF + mu * m_bInv).dot(m_du);
      if (!(dec > 0.0) || !std::isfinite(dec)) {
        if (!useWS || syncWorkingSet(0.15, true)) {
          converged = true;
          break;
        }
        if (wsFailed) return Status::NumericalFailure;
        continue;
      }
    }

    // 4. Single dual-step & fraction-to-boundary pass.
    value_type aMax = 1.0, aZ = 1.0;
    evalDualStep(m_du, mu, aMax, aZ);

    // 5. Backtracking line search on barrier merit F - mu * sum log(s) with batched logs.
    const value_type phi0 = F - mu * logSum;
    value_type alpha = 0.97 * aMax;
    value_type Fnew = F, logSumNew = logSum;
    bool accepted = false;
    std::size_t cnt = 0;
    for (int bt = 0; bt < 20 && alpha >= 1e-12; ++bt) {
      for (Eigen::Index k : m_win.activeKnots) {
        const Eigen::Index lk = k - k0;
        m_xTrial[k] = x[k] + alpha * m_du[2 * lk];
        m_aTrial[k] = a[k] + alpha * m_du[2 * lk + 1];
      }
      if (evalWindowState(m_xTrial, m_aTrial, true, true, Fnew, logSumNew, cnt)) {
        const value_type phiNew = Fnew - mu * logSumNew;
        if (phiNew <= phi0 - 1e-4 * alpha * dec + 1e-14 * std::abs(phi0)) {
          accepted = true;
          break;
        }
      }
      alpha *= 0.5;
    }

    if (!accepted && usedExact) {
      // Fallback: pure SPD Gauss-Newton step (lazily assembled).
      if (!gnBuilt) {
        if (!assembleSystem(false, m_Hgn, false)) return Status::NumericalFailure;
        gnBuilt = true;
      }
      if (factorWithChol(chol, m_Hgn, false)) {
        for (Eigen::Index i = 0; i < nVar; ++i) m_du[i] = -(m_gF[i] + mu * m_bInv[i]);
        chol.solveScaledInPlace(m_du);
        dec = -(m_gF + mu * m_bInv).dot(m_du);
        if (dec > 0.0 && std::isfinite(dec)) {
          evalDualStep(m_du, mu, aMax, aZ);
          alpha = 0.97 * aMax;
          for (int bt = 0; bt < 20 && alpha >= 1e-12; ++bt) {
            for (Eigen::Index k : m_win.activeKnots) {
              const Eigen::Index lk = k - k0;
              m_xTrial[k] = x[k] + alpha * m_du[2 * lk];
              m_aTrial[k] = a[k] + alpha * m_du[2 * lk + 1];
            }
            if (evalWindowState(m_xTrial, m_aTrial, true, true, Fnew, logSumNew, cnt)) {
              const value_type phiNew = Fnew - mu * logSumNew;
              if (phiNew <= phi0 - 1e-4 * alpha * dec + 1e-14 * std::abs(phi0)) {
                accepted = true;
                break;
              }
            }
            alpha *= 0.5;
          }
        }
      }
    }
    if (!accepted) {
      if (Mf * mu <= 10.0 * effTol * F) {
        if (!useWS || syncWorkingSet(0.15, true)) {
          converged = true;
          break;
        }
        if (wsFailed) return Status::NumericalFailure;
        continue;
      } else {
        const value_type muMin = 0.1 * effTol * F * invM;
        if (mu > 2.0 * muMin) {
          mu = std::max(muMin, 0.2 * mu);
          for (std::size_t j = 0; j < M; ++j) m_lam[j] = mu / m_slacks[j];
          continue;
        }
      }
      break;
    }

    for (Eigen::Index k : m_win.activeKnots) {
      x[k] = m_xTrial[k];
      a[k] = m_aTrial[k];
    }
    m_slacks.swap(m_slacksTrial);
    fillInvSlacks();
    F = Fnew;
    logSum = logSumNew;

    // Never let relative barrier weight M*mu/F grow above 0.65 as F drops sharply on cold starts.
    if (Mf * mu > 0.65 * F) mu = 0.65 * F * invM;
    m_finalGap = (Mf * mu) / std::max<value_type>(F, 1e-12);

    // Update dual multipliers with IPOPT/PentadiagonalIPM box safeguard (division-free!).
    const value_type effAZ =
        alpha < 0.25 ? std::min(aZ, std::max<value_type>(2.0 * alpha, 0.15)) : aZ;
    for (std::size_t j = 0; j < M; ++j) {
      const value_type muOverS = mu * m_invSlacks[j];
      const value_type lNew = m_lam[j] + effAZ * m_dlam[j];
      m_lam[j] =
          std::max<value_type>(1e-15, std::clamp(lNew, kDualLo * muOverS, kDualHi * muOverS));
    }

    if (!useWS) {
      if (F < Fbest) {
        Fbest = F;
        m_xBest = x;
        m_aBest = a;
      }
    } else if (opts.warm_start ? (it == 8 || (it > 8 && (it - 8) % 6 == 0))
                               : (it == 4 || (it > 4 && (it - 4) % 6 == 0))) {
      const value_type curGap = (Mf * mu) / std::max<value_type>(F, 1e-12);
      syncWorkingSet(curGap > 0.05 ? 0.45 : 0.22, false);
      if (wsFailed) return Status::NumericalFailure;
    }
  }

  if (useWS && !converged) {
    syncWorkingSet(0.15, true);
    if (wsFailed) return Status::NumericalFailure;
  }
  m_finalGap = (Mf * mu) / std::max<value_type>(F, 1e-12);

  x = m_xBest;
  a = m_aBest;
  m_finalObj = Fbest;
  return converged ? Status::Optimal : Status::MaxIterations;
}

}  // namespace solver
}  // namespace vegam

#endif  // VEGAM_SOLVER_QUINTIC_IPM_HPP
