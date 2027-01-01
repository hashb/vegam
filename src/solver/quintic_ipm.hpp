// Direct nonlinear primal-dual interior-point solver optimizing QuinticSpline
// nodal states (x_k, a_k) = (sdot_k^2, sddot_k) over exact interval kinematics
// with band-3 (or band-5 with C^3 jerk-jump regularization) LDL^T solves.
// Constraints are stored in flat contiguous arrays (QuinticProblem) for
// cache-local sweeps and O(|W|) local-window retries.
// Inspired by the direct banded interior-point solver of Chen & Ding, "Fast Jerk-Limited
// Time-Optimal Path Parameterization with Global Optimality Certificates", arXiv:2612.21150, 2026.
#ifndef VEGAM_SOLVER_QUINTIC_IPM_HPP
#define VEGAM_SOLVER_QUINTIC_IPM_HPP

#include <Eigen/Core>
#include <array>
#include <cstddef>
#include <cstdint>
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
  value_type beta = 0, alpha = 0, M = 0, invM = 0, T = 0, invT = 0, invT2 = 0, dv = 0;
  value_type P1 = 0, P2 = 0;
  std::array<value_type, 4> gTv{};  // grad T w.r.t. (v0, a0, v1, a1)
  std::array<value_type, 4> gTx{};  // grad T w.r.t. (x0, a0, x1, a1)

  bool computePrimalFromV(value_type D_, value_type inv2D, value_type x0_, value_type v0_,
                          value_type a0_, value_type x1_, value_type v1_, value_type a1_,
                          bool checkP1, bool checkP2);
  bool computePrimal(value_type D_, value_type x0_, value_type a0_, value_type x1_, value_type a1_,
                     bool checkP1, bool checkP2);
  void computeDerivs(value_type iv0_, value_type iv1_);
  bool compute(value_type D_, value_type x0_, value_type a0_, value_type x1_, value_type a1_,
               bool checkP1, bool checkP2);
  void evalSample(const QuinticBasis& b, value_type& sd, value_type& sdd, value_type& sddd) const;
  void sampleJacobian(const QuinticBasis& b, value_type Jv[3][4], value_type Jx[3][4]) const;
  static void project3x4Endpoint(int iV, int iA, value_type iv, const value_type j2[4],
                                 const value_type W[3][3], value_type Hloc[4][4]);
  void accumKinematicCurvature(const QuinticBasis& b, const value_type Jv[3][4], value_type w0,
                               value_type w1, value_type w2, value_type& sumHT, value_type& sumGG,
                               value_type sumVec[4], value_type& sumGV0, value_type& sumGV1) const;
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
    value_type init_barrier = 0.0;  // <= 0 selects default cold (0.60) / warm barrier
    /// Multiplies how well a barrier problem must be solved before the barrier is reduced. Smaller
    /// values keep a start with little room to some limits from stopping early.
    value_type centering = 1.0;
    const ActiveSet* warm_active_set = nullptr;
  };

  struct PhaseIResult {
    bool feasible = false;
    Eigen::Index worstKnot = -1;
    value_type maxViolation = 0.0;
  };

  void exportActiveSet(ActiveSet& out) const;

  int iterations() const { return m_iterations; }
  value_type finalGap() const { return m_finalGap; }
  value_type finalObjective() const { return m_finalObj; }

  /// Solve the QuinticProblem over (x_k, a_k). Automatically restricts work to the active
  /// knot/interval subset defined by (prob.freeX, prob.freeA) for O(|W|) local retries,
  /// and uses an exact active working-set outer loop on large problems.
  Status solve(const QuinticProblem& prob, Vector& x, Vector& a, const Options& opts);

  /// Exact 1-step time scaling: largest gamma in (0, 1] such that (gamma^2 * x, gamma^2 * a)
  /// satisfies every constraint in `prob`. If `ivGamma` is non-null, also records the per-interval
  /// (and adjacent knot) max feasible scale in `ivGamma` (size N) for local cold-start clamping.
  value_type computeMaxFeasibleScale(const QuinticProblem& prob, const Vector& x, const Vector& a,
                                     bool& restFeasible, Vector* ivGamma = nullptr) const;

  /// Damped Gauss-Newton Phase-I feasibility restoration on the active window.
  PhaseIResult solvePhaseI(const QuinticProblem& prob, Vector& x, Vector& a, int maxIterations = 40,
                           std::vector<char>* violatedKnots = nullptr);

 private:
  /// Pre-scaled one-sided branchless constraint rows for fast L1/L2-resident IPM sweeps.
  struct WorkBox2 {
    value_type a, b, rhs;  // s = rhs - (a * sdd + b * sd^2) > 0
  };
  struct WorkBox3 {
    value_type a, b, c, e, rhs;  // s = rhs - (a * sddd + b * sd*sdd + c * sd^3 + e * sd) > 0
  };
  /// Precomputed Gram matrix of (p1, p2) scaled by invR2 (g11 < 0 encodes invR2 <= 0).
  struct WorkNorm2 {
    value_type g11, g12, g22;
  };
  /// Precomputed Gram matrix of (p1, 3*p2, p3) scaled by invR2 (g11 < 0 encodes invR2 <= 0).
  struct WorkNorm3 {
    value_type g11, g12, g13, g22, g23, g33;
  };
  struct CompactWork {
    std::vector<std::uint32_t> knotBox2Begin, knotBox2End;    // indexed by activeKnots
    std::vector<std::uint32_t> knotNorm2Begin, knotNorm2End;  // indexed by activeKnots
    std::vector<std::uint32_t> sampleBegin;                   // indexed by activeIntervals (+1)
    std::vector<FlatSample> samples;
    std::vector<WorkBox2> knotBox2, sampBox2;
    std::vector<WorkNorm2> knotNorm2, sampNorm2;
    std::vector<WorkBox3> sampBox3;
    std::vector<WorkNorm3> sampNorm3;
  };

  /// Active window description (for O(|W|) local retries or full-grid solves).
  struct ActiveWindow {
    Eigen::Index kBegin = 0, kEnd = 0;  // knot range [kBegin, kEnd] inclusive
    Eigen::Index nKnots = 0;            // kEnd - kBegin + 1
    Eigen::Index nVar = 0;              // 2 * nKnots
    Eigen::Index nFree = 0;
    std::vector<Eigen::Index> activeKnots;      // knots with freeX || freeA
    std::vector<Eigen::Index> activeIntervals;  // intervals touching any free knot
    std::vector<char> freeMask;                 // size nVar (local indices)
  };

  static void buildWindow(const QuinticProblem& prob, ActiveWindow& win);
  static void buildCompactWork(const QuinticProblem& prob, const ActiveWindow& win,
                               const std::vector<std::uint8_t>* actK2,
                               const std::vector<std::uint8_t>* actKN2,
                               const std::vector<std::uint8_t>* actS2,
                               const std::vector<std::uint8_t>* actSN2,
                               const std::vector<std::uint8_t>* actS3,
                               const std::vector<std::uint8_t>* actSN3, CompactWork& out);
  template <int HalfBand>
  Status solveImpl(const QuinticProblem& prob, Vector& x, Vector& a, const Options& opts);

  Band3Cholesky m_chol;
  Band5Cholesky m_chol5;
  std::vector<value_type> m_Hexact, m_Hgn;
  std::vector<IntervalKinematicsX> m_kin, m_kinTrial;
  std::vector<value_type> m_inv2D, m_vCur, m_vBuf, m_ivBuf;
  std::vector<value_type> m_slacks, m_slacksTrial, m_invSlacks, m_lam, m_lamTmp, m_dlam;
  Vector m_xRef, m_vRef, m_gF, m_bInv, m_du;
  Vector m_xTrial, m_aTrial, m_xBest, m_aBest, m_xSafe, m_aSafe;
  ActiveWindow m_win;
  CompactWork m_compact;
  std::vector<std::uint8_t> m_actK2, m_actKN2, m_actS2, m_actSN2, m_actS3, m_actSN3;
  int m_iterations = 0;
  value_type m_finalGap = infty;
  value_type m_finalObj = infty;
};

}  // namespace solver
}  // namespace vegam

#endif  // VEGAM_SOLVER_QUINTIC_IPM_HPP
