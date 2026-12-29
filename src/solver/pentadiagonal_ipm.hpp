// Direct pentadiagonal primal-dual barrier interior-point solver and O(Nm) global
// optimality certificate for jerk- and torque-limited TOPP (Chen & Ding, arXiv:2612.21150).
//
// Solves directly in interior squared path speeds x = (b_1, ..., b_{N-1}) > 0 (b_0 = b_N = 0):
//
//   minimize   T(x) = sum_{i=0}^{n-1} w_i / sqrt(x_i)
//   subject to xLower_i <= x_i <= xUpper_i
//              -rhsLo <= am * x_i + ap * x_{i+1} <= rhsHi                  (paired 2-sample linear)
//              am * x_i + ap * x_{i+1} <= rhs                              (1-sided 2-sample linear)
//              q0 * x_i^2 + 2 q1 * x_i x_{i+1} + q2 * x_{i+1}^2 <= 1       (2-sample norm^2)
//              -rhsLo <= sqrt(x_i) * (cm x_{i-1} + c0 x_i + cp x_{i+1} + e) <= rhsHi (paired 3-sample)
//              sign * sqrt(x_i) * (cm x_{i-1} + c0 x_i + cp x_{i+1} + e) <= rhs      (1-sided 3-sample)
//              x_i * Q(x_{i-1}, x_i, x_{i+1}) <= 1                         (3-sample norm^2)
//              c_ep(x_end, a_end) <= rhs_ep                                (optional Quintic endpoint)
//
// Every constraint couples at most three consecutive interior speeds, so the exact reduced
// Newton Hessian H is symmetric pentadiagonal (half-bandwidth 2) and solved in O(N) via
// PentadiagonalCholesky.
#ifndef VEGAM_SOLVER_PENTADIAGONAL_IPM_HPP
#define VEGAM_SOLVER_PENTADIAGONAL_IPM_HPP

#include <cstdint>
#include <vector>
#include <vegam/vegam.hpp>

#include "solver/pentadiagonal_cholesky.hpp"

namespace vegam {
namespace solver {

class PentadiagonalIPM {
 public:
  enum class Status { Optimal, MaxIterations, InitialInfeasible, NumericalFailure };

  struct Options {
    int max_iterations = 80;
    value_type tolerance = 1e-6;
    value_type initial_gamma0 =
        1e-2;  // paper: 1.0 with torque, 1e-2 without; smaller on warm retries
    bool compute_certificate = true;
  };

  struct Certificate {
    bool valid = false;  // true when certificate applies (no epRows) and nu_i >= 0
    bool exactness_test_passed =
        false;  // true when raw mapped multipliers satisfy nu_i >= 0 everywhere
    value_type primal_time = 0.0;
    value_type dual_lower_bound = 0.0;
    value_type relative_gap = infty;
    value_type min_nu = 0.0;
    int failing_nodes = 0;
  };

  /// QuinticSpline endpoint sample touching at most 3 consecutive interior variables
  /// (0, 1, 2) at start or (n-1, n-2, n-3) at end (still half-bandwidth 2 / pentadiagonal).
  struct EpSample {
    bool isStart = true;
    bool zeroA0 = true;
    bool hasCol2 = false;
    int32_t col0 = 0;
    int32_t col1 = 0;
    int32_t col2 = 0;
    value_type xCoeff0 = 0.0;  // x_end = xCoeff0*x[col0] + xCoeff1*x[col1] + xCoeff2*x[col2]
    value_type xCoeff1 = 0.0;
    value_type xCoeff2 = 0.0;
    value_type aCoeff0 = 0.0;  // a_signed = aCoeff0*x[col0] + aCoeff1*x[col1] + aCoeff2*x[col2]
    value_type aCoeff1 = 0.0;
    value_type aCoeff2 = 0.0;
    value_type D = 0.0;
    value_type theta = 0.0;
    std::size_t rowBegin = 0;
    std::size_t rowEnd = 0;
  };

  /// Scalar 2nd- or 3rd-order constraint row evaluated at its owning EpSample.
  struct EndpointRow {
    bool isSecondOrder = false;  // true: Fa*sdd + Fb*sd^2 <= rhs; false: 3rd-order
    value_type Fa = 0.0, Fb = 0.0, Fc = 0.0, Fe = 0.0;
    value_type rhs = infty;
  };

  /// QuinticSpline endpoint kinematics (sd, sdd_signed, sddd) and partials w.r.t. (x_end, a_signed).
  struct EndpointKinematics {
    value_type sd = 0.0, sdd = 0.0, sddd = 0.0;
    value_type dsd_dx = 0.0, dsd_da = 0.0;
    value_type dsdd_dx = 0.0, dsdd_da = 0.0;
    value_type dsddd_dx = 0.0, dsddd_da = 0.0;
    bool valid = false;
  };

  using EpRow = EndpointRow;

  struct Problem {
    Eigen::Index n = 0;           // interior variables x_0 .. x_{n-1} (b_1 .. b_{N-1})
    value_type fixedLeft = 0.0;   // fixed x[-1] for local-window solves (0 on full path)
    value_type fixedRight = 0.0;  // fixed x[n] for local-window solves (0 on full path)
    Vector w;                     // positive objective weights w_i > 0
    Vector xUpper;                // finite upper bounds B_i (infty if unbounded)
    Vector xLower;                // lower bounds >= 0 (only > 0 adds a barrier constraint)

    // Paired 2-sample linear: -rhsLo <= am * x[i] + ap * x[i+1] <= rhsHi, i in [0, n-2].
    std::vector<int32_t> linPIdx;
    std::vector<value_type> linPAm, linPAp;
    std::vector<value_type> linPRhsHi, linPRhsLo;
    std::vector<value_type> linPInvHi, linPInvLo;
    Eigen::Index nLinP = 0;

    // One-sided 2-sample linear: am * x[i] + ap * x[i+1] <= rhs, i in [0, n-2].
    std::vector<int32_t> lin1Idx;
    std::vector<value_type> lin1Am, lin1Ap;
    std::vector<value_type> lin1Rhs, lin1Inv;
    Eigen::Index nLin1 = 0;

    // One-sided 3-sample linear: am * x[i-1] + a0 * x[i] + ap * x[i+1] <= rhs, i in [0, n-1].
    // am = 0 when idx == 0, ap = 0 when idx == n - 1.
    std::vector<int32_t> lin3Idx;
    std::vector<value_type> lin3Am, lin3A0, lin3Ap;
    std::vector<value_type> lin3Rhs, lin3Inv;
    Eigen::Index nLin3 = 0;

    // 2-sample normalized Euclidean norm^2: q0 x_i^2 + 2 q1 x_i x_{i+1} + q2 x_{i+1}^2 <= 1.
    std::vector<int32_t> quad2Idx;
    std::vector<value_type> quad2Q0, quad2Q1, quad2Q2;
    Eigen::Index nQuad2 = 0;

    // Paired 3-sample nonlinear: -rhsLo <= sqrt(x_i) * (cm x_{i-1} + c0 x_i + cp x_{i+1} + e) <= rhsHi.
    // cm = 0 when idx == 0, cp = 0 when idx == n - 1.
    std::vector<int32_t> nlPIdx;
    std::vector<value_type> nlPCm, nlPC0, nlPCp, nlPE;
    std::vector<value_type> nlPRhsHi, nlPRhsLo;
    std::vector<value_type> nlPInvHi, nlPInvLo;
    Eigen::Index nNlP = 0;

    // One-sided 3-sample nonlinear: sign * sqrt(x_i) * (cm x_{i-1} + c0 x_i + cp x_{i+1} + e) <= rhs.
    std::vector<int32_t> nl1Idx;
    std::vector<value_type> nl1Cm, nl1C0, nl1Cp, nl1E;
    std::vector<value_type> nl1Rhs, nl1Inv, nl1Sign;
    Eigen::Index nNl1 = 0;

    // 3-sample normalized Euclidean norm^2: x_i * Q(x_{i-1}, x_i, x_{i+1}) <= 1.
    // qmm = qm0 = qmp = 0 when idx == 0; qpp = q0p = qmp = 0 when idx == n - 1.
    std::vector<int32_t> quad3Idx;
    std::vector<value_type> quad3Qmm, quad3Q00, quad3Qpp;
    std::vector<value_type> quad3Qm0, quad3Qmp, quad3Q0p;
    Eigen::Index nQuad3 = 0;

    // Optional endpoint QuinticSpline constraints (on (0, 1) and (n-2, n-1)).
    std::vector<EpSample> epSamples;
    std::vector<EpRow> epRows;
    Eigen::Index nEp = 0;
  };

  struct PhaseIInfo {
    Eigen::Index worstNode = -1;  // in [0, n-1], or -1 for start, -2 for end
  };

  /// Final IPM constraint multipliers required to evaluate the Section VI certificate on demand.
  struct DualState {
    Vector zLinPHi, zLinPLo, zLin1, zLin3, zQuad2;
    Vector zNlPHi, zNlPLo, zNl1, zQuad3;
  };

  /// Batch-extract exact local-window subproblems on sorted disjoint windows [L, U] (with gap >= 4
  /// between windows) in a single O(N) pass, holding xFixed fixed outside. Boundary constraints at
  /// L-1 and U+1 fold into exact 1D box bounds on x[L] and x[U].
  static bool extractWindowProblems(const Problem& full, const Vector& xFixed,
                                    const std::vector<std::pair<Eigen::Index, Eigen::Index>>& wins,
                                    std::vector<Problem>& subs);

  /// Evaluate the Section VI O(Nm) global optimality certificate (and Section VI-C local-window
  /// repair when needed) from a solved Problem, primal iterate `x`, and final `DualState`.
  static Certificate computeCertificate(const Problem& prob, const Vector& x,
                                        const DualState& duals);

  /// Solve Problem (P) via Algorithm 1 starting from strictly feasible `x > 0`.
  /// Updates `x` in place to the best strictly feasible iterate found. When `dualsOut` is
  /// non-null, moves the final IPM multipliers into `*dualsOut` for lazy certificate evaluation.
  Status solve(const Problem& prob, Vector& x, const Options& opts, DualState* dualsOut = nullptr);

  /// Damped pentadiagonal Gauss-Newton Phase-I fallback minimizing squared-hinge constraint
  /// violation when Lemma 2 scaling cannot produce a strictly feasible start (e.g. xLower > 0).
  bool solvePhaseI(const Problem& prob, const Vector& xSeed, Vector& x, PhaseIInfo* info = nullptr);

  int iterations() const { return m_iterations; }
  const Certificate& certificate() const { return m_certificate; }

  /// Evaluate QuinticSpline kinematics and partials on a rest endpoint interval of length D.
  static inline EndpointKinematics evalEndpointQuintic(value_type D, value_type theta, value_type x,
                                                       value_type a, bool zeroA0 = true) {
    EndpointKinematics out;
    if (!(x > 0.0) || !(D > 0.0)) return out;
    const value_type a0 = zeroA0 ? 0.0 : (0.5 * x / D);
    const value_type da0_dx = zeroA0 ? 0.0 : (0.5 / D);
    const value_type disc = (zeroA0 ? 0.25 : (5.0 / 12.0)) * x - (a * D) / 3.0;
    if (!(disc > 1e-18 * x)) return out;
    const value_type ddisc_dx = zeroA0 ? 0.25 : (5.0 / 12.0);
    const value_type v = std::sqrt(x);
    const value_type q = std::sqrt(disc);
    const value_type denom = 0.5 * v + q;
    if (!(denom > 0.0)) return out;
    const value_type T = (2.0 * D) / denom;
    const value_type T2 = T * T;
    const value_type invT = 1.0 / T;
    const value_type invT2 = invT * invT;
    const value_type invT3 = invT2 * invT;

    const value_type dv_dx = 0.5 / v;
    const value_type ddenom_dx = 0.25 / v + 0.5 * ddisc_dx / q;
    const value_type ddenom_da = -D / (6.0 * q);
    const value_type dT_dx = -(T / denom) * ddenom_dx;
    const value_type dT_da = -(T / denom) * ddenom_da;

    const value_type vT = v * T;
    const value_type a0T2 = a0 * T2;
    const value_type a1T2 = a * T2;
    const value_type dvT_dx = dv_dx * T + v * dT_dx;
    const value_type dvT_da = v * dT_da;
    const value_type da0T2_dx = da0_dx * T2 + 2.0 * a0 * T * dT_dx;
    const value_type da0T2_da = 2.0 * a0 * T * dT_da;
    const value_type da1T2_dx = 2.0 * a * T * dT_dx;
    const value_type da1T2_da = T2 + 2.0 * a * T * dT_da;

    // P2 = 0.5 a0 T^2
    // P3 = 10 D - 4 vT - 1.5 a0 T^2 + 0.5 a1 T^2
    // P4 = -15 D + 7 vT + 1.5 a0 T^2 - a1 T^2
    // P5 = 6 D - 3 vT - 0.5 a0 T^2 + 0.5 a1 T^2 (vanishes identically when T solves
    // intervalDuration)
    const value_type th = theta, th2 = th * th, th3 = th2 * th, th4 = th3 * th;
    const value_type P2 = 0.5 * a0T2;
    const value_type P3 = 10.0 * D - 4.0 * vT - 1.5 * a0T2 + 0.5 * a1T2;
    const value_type P4 = -15.0 * D + 7.0 * vT + 1.5 * a0T2 - a1T2;
    const value_type P5 = 6.0 * D - 3.0 * vT - 0.5 * a0T2 + 0.5 * a1T2;

    const value_type dP2_dx = 0.5 * da0T2_dx;
    const value_type dP2_da = 0.5 * da0T2_da;
    const value_type dP3_dx = -4.0 * dvT_dx - 1.5 * da0T2_dx + 0.5 * da1T2_dx;
    const value_type dP3_da = -4.0 * dvT_da - 1.5 * da0T2_da + 0.5 * da1T2_da;
    const value_type dP4_dx = 7.0 * dvT_dx + 1.5 * da0T2_dx - da1T2_dx;
    const value_type dP4_da = 7.0 * dvT_da + 1.5 * da0T2_da - da1T2_da;
    const value_type dP5_dx = -3.0 * dvT_dx - 0.5 * da0T2_dx + 0.5 * da1T2_dx;
    const value_type dP5_da = -3.0 * dvT_da - 0.5 * da0T2_da + 0.5 * da1T2_da;

    const value_type Nv = 2.0 * P2 * th + 3.0 * P3 * th2 + 4.0 * P4 * th3 + 5.0 * P5 * th4;
    const value_type dNv_dx =
        2.0 * dP2_dx * th + 3.0 * dP3_dx * th2 + 4.0 * dP4_dx * th3 + 5.0 * dP5_dx * th4;
    const value_type dNv_da =
        2.0 * dP2_da * th + 3.0 * dP3_da * th2 + 4.0 * dP4_da * th3 + 5.0 * dP5_da * th4;

    const value_type Na = 2.0 * P2 + 6.0 * P3 * th + 12.0 * P4 * th2 + 20.0 * P5 * th3;
    const value_type dNa_dx =
        2.0 * dP2_dx + 6.0 * dP3_dx * th + 12.0 * dP4_dx * th2 + 20.0 * dP5_dx * th3;
    const value_type dNa_da =
        2.0 * dP2_da + 6.0 * dP3_da * th + 12.0 * dP4_da * th2 + 20.0 * dP5_da * th3;

    const value_type Nj = 6.0 * P3 + 24.0 * P4 * th + 60.0 * P5 * th2;
    const value_type dNj_dx = 6.0 * dP3_dx + 24.0 * dP4_dx * th + 60.0 * dP5_dx * th2;
    const value_type dNj_da = 6.0 * dP3_da + 24.0 * dP4_da * th + 60.0 * dP5_da * th2;

    out.sd = Nv * invT;
    out.dsd_dx = (dNv_dx - out.sd * dT_dx) * invT;
    out.dsd_da = (dNv_da - out.sd * dT_da) * invT;

    out.sdd = Na * invT2;
    out.dsdd_dx = (dNa_dx - 2.0 * out.sdd * T * dT_dx) * invT2;
    out.dsdd_da = (dNa_da - 2.0 * out.sdd * T * dT_da) * invT2;

    out.sddd = Nj * invT3;
    out.dsddd_dx = (dNj_dx - 3.0 * out.sddd * T2 * dT_dx) * invT3;
    out.dsddd_da = (dNj_da - 3.0 * out.sddd * T2 * dT_da) * invT3;
    out.valid = std::isfinite(out.sd) && std::isfinite(out.sdd) && std::isfinite(out.sddd);
    return out;
  }

  static inline value_type evalEndpointRowValue(const EndpointRow& ep,
                                                const EndpointKinematics& ek) {
    return ep.isSecondOrder ? (ep.Fa * ek.sdd + ep.Fb * ek.sd * ek.sd)
                            : (ep.Fa * ek.sddd + ep.Fb * ek.sd * ek.sdd +
                               ep.Fc * ek.sd * ek.sd * ek.sd + ep.Fe * ek.sd);
  }

  static inline void evalEndpointRowGrad(const EndpointRow& ep, const EndpointKinematics& ek,
                                         value_type& dcdx, value_type& dcda) {
    if (ep.isSecondOrder) {
      dcdx = ep.Fa * ek.dsdd_dx + 2.0 * ep.Fb * ek.sd * ek.dsd_dx;
      dcda = ep.Fa * ek.dsdd_da + 2.0 * ep.Fb * ek.sd * ek.dsd_da;
    } else {
      const value_type dcdsd = ep.Fb * ek.sdd + 3.0 * ep.Fc * ek.sd * ek.sd + ep.Fe;
      const value_type dcdsdd = ep.Fb * ek.sd;
      dcdx = ep.Fa * ek.dsddd_dx + dcdsd * ek.dsd_dx + dcdsdd * ek.dsdd_dx;
      dcda = ep.Fa * ek.dsddd_da + dcdsd * ek.dsd_da + dcdsdd * ek.dsdd_da;
    }
  }

 private:
  struct Workspace;

  PentadiagonalCholesky m_chol;
  int m_iterations = 0;
  Certificate m_certificate;
};

}  // namespace solver
}  // namespace vegam

#endif  // VEGAM_SOLVER_PENTADIAGONAL_IPM_HPP
