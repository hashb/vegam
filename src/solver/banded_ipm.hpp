// Banded Mehrotra predictor-corrector interior-point solver (and Phase-I feasibility solver)
// for width-4 B-spline timing optimization problems:
//
//   minimize   f(r) = sum_q w_q / sqrt(b_q^T r)
//   subject to 0 < r <= rUpper
//              -rhsLo <= a_i^T r <= rhsHi                          (paired linear)
//              a_i^T r <= rhs_i                                    (one-sided linear)
//              -rhsLo <= sqrt(b_s^T r) * (p_i^T r + e_i) <= rhsHi  (paired 3rd-order nonlinear)
//              sign_i * sqrt(b_s^T r) * (p_i^T r + e_i) <= rhs_i   (one-sided 3rd-order nonlinear)
//              c_ep(x_end, a_end) <= rhs_ep                        (endpoint QuinticSpline rows)
//
// Every objective and constraint gradient has support on at most 4 consecutive variables, so
// the Gauss-Newton normal matrix is symmetric positive-definite with half-bandwidth 3 and is
// factored in O(n) via BandedCholesky4.
#ifndef VEGAM_SOLVER_BANDED_IPM_HPP
#define VEGAM_SOLVER_BANDED_IPM_HPP

#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
#include <vegam/vegam.hpp>

#include "solver/banded_cholesky.hpp"

namespace vegam {
namespace solver {

class BandedIPM {
 public:
  enum class Status { Optimal, MaxIterations, InitialInfeasible, NumericalFailure };

  struct Options {
    int max_iterations = 100;
    value_type tolerance = 1e-4;
    value_type initial_mu_scale = 300.0;
  };

  /// Quadrature sample for f(r) = sum_q w_q / sqrt(b_q^T r).
  struct ObjSample {
    Eigen::Index span = 0;
    std::array<value_type, 4> b{};
    value_type w = 0.0;
  };

  /// Shared endpoint QuinticSpline evaluation point (isStart, theta) grouping multiple rows.
  struct EndpointSample {
    bool isStart = true;  // true: [g_0, g_1] using (x_1, a_1); false: [g_{N-1}, g_N]
    bool zeroA0 = true;   // true: a0 = 0 at rest end; false: a0 = x / (2 D) at rest end
    Eigen::Index colStart = 0;
    std::array<value_type, 4> bx{};  // x_end = bx^T r
    std::array<value_type, 4> ba{};  // a_signed = ba^T r (>= 0)
    value_type D = 0.0;              // interval length
    value_type theta = 0.0;          // time fraction in [0, 1] (0 = rest end, 1 = interior knot)
    std::size_t rowBegin = 0;
    std::size_t rowEnd = 0;
  };

  /// Scalar 2nd- or 3rd-order constraint row evaluated at its owning EndpointSample.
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

  /// Prepacked colStart-sorted SoA problem data consumed by BandedIPM::solve and solvePhaseI.
  struct Problem {
    Eigen::Index nFree = 0;
    std::vector<ObjSample> obj;

    // Paired linear rows (-rhsLo <= a^T r <= rhsHi) sorted by colStart in SoA layout.
    std::vector<int32_t> linPCol;
    std::vector<value_type> linPA[4];
    std::vector<value_type> linPRhsHi;
    std::vector<value_type> linPRhsLo;
    Eigen::Index nLinP = 0;

    // One-sided linear rows (a^T r <= rhs) sorted by colStart in SoA layout.
    std::vector<int32_t> lin1Col;
    std::vector<value_type> lin1A[4];
    std::vector<value_type> lin1Rhs;
    Eigen::Index nLin1 = 0;

    // Nonlinear 3rd-order samples sorted by colStart in SoA layout.
    std::vector<int32_t> nlSmpCol;
    std::vector<value_type> nlSmpB[4];
    Eigen::Index nNlSmp = 0;

    // Paired nonlinear rows (-rhsLo <= sqrt(x) * (p^T r + e) <= rhsHi) in colStart SoA layout.
    std::vector<int32_t> nlPCol;
    std::vector<int32_t> nlPSmp;
    std::vector<value_type> nlPB[4];
    std::vector<value_type> nlPP[4];
    std::vector<value_type> nlPE;
    std::vector<value_type> nlPRhsHi;
    std::vector<value_type> nlPRhsLo;
    Eigen::Index nNlP = 0;

    // One-sided nonlinear rows (sign * sqrt(x) * (p^T r + e) <= rhs) in colStart SoA layout.
    std::vector<int32_t> nl1Col;
    std::vector<int32_t> nl1Smp;
    std::vector<value_type> nl1B[4];
    std::vector<value_type> nl1P[4];
    std::vector<value_type> nl1E;
    std::vector<value_type> nl1Rhs;
    std::vector<value_type> nl1Sign;
    Eigen::Index nNl1 = 0;

    // Endpoint QuinticSpline samples & rows (2nd- and 3rd-order).
    std::vector<EndpointSample> epSamples;
    std::vector<EndpointRow> epRows;
    Eigen::Index nEp = 0;

    // Variable upper bounds on free controls (0 < r_j <= rUpper_j).
    Vector rUpper;
  };

  /// Diagnostic location of the worst remaining constraint violation after solvePhaseI.
  struct PhaseIInfo {
    /// >= 0: interior colStart group index; -1: start endpoint / unspecified; -2: end endpoint.
    Eigen::Index worstGroup = -1;
  };

  /// Solve the banded interior-point problem starting from strictly feasible `r`.
  /// On any status other than `InitialInfeasible`, `r` is updated to the best strictly feasible
  /// iterate found.
  Status solve(const Problem& prob, Vector& r, const Options& opts);

  /// Damped banded Gauss-Newton Phase-I solver minimizing squared-hinge constraint violation
  /// from `rSeed` to find a strictly feasible iterate `r`. Returns true if strictly feasible.
  bool solvePhaseI(const Problem& prob, const Vector& rSeed, Vector& r, PhaseIInfo* info = nullptr);

  /// Number of primal-dual Newton iterations performed in the last `solve` call.
  int iterations() const { return m_iterations; }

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

  BandedCholesky4 m_chol;
  int m_iterations = 0;
};

}  // namespace solver
}  // namespace vegam

#endif  // VEGAM_SOLVER_BANDED_IPM_HPP
