#ifndef VEGAM_ALGORITHM_CERTTOPP_HPP
#define VEGAM_ALGORITHM_CERTTOPP_HPP

#include <optional>
#include <vegam/algorithm.hpp>

namespace vegam {
namespace algorithm {

/// A posteriori O(Nm) global optimality certificate for the discretized problem (P)
/// from the closed-form Lagrangian dual of the convex relaxation (R)
/// (Chen & Ding, arXiv:2612.21150, Section VI).
struct OptimalityCertificate {
  value_type primal_time = 0;          ///< Discretized objective T(b) at the returned solution.
  value_type dual_lower_bound = 0;     ///< Rigorous global lower bound q(y, lambda) <= val(P).
  value_type relative_gap = 0;         ///< Certified relative optimality gap (T(b) - q) / T(b).
  bool exactness_test_passed = false;  ///< True if Theorem 3 sign test nu_i >= 0 held everywhere.
  value_type min_nu = 0;               ///< Minimum value of nu_i across all interior nodes.
  int failing_nodes = 0;               ///< Count of interior nodes where raw nu_i < 0.
};

/// Direct pentadiagonal primal-dual interior-point timing optimizer with lattice-based
/// warm starting and linear-time global optimality certificates
/// (Chen & Ding, "Fast Jerk-Limited Time-Optimal Path Parameterization with Global
/// Optimality Certificates", arXiv:2612.21150).
///
/// Accepts second- and third-order constraints (joint velocity, acceleration, jerk,
/// torque, torque rate, tool constraints, and custom linear constraints).
/// Default output: parameterizer::QuinticSpline.
class CertTOPP : public PathParameterizationAlgorithm {
 public:
  /// Accepts second- and third-order constraints. Ignores `options.algorithm` and
  /// `options.toppra3`.
  CertTOPP(const GeometricPathPtr& path, LinearConstraintPtrs constraints,
           const PlanOptions& options = PlanOptions());

  /// Global optimality certificate of the last discretized solve, when applicable
  /// (unset before solving, on stationary paths, or when nonlinear endpoint QuinticSpline
  /// constraints are active).
  std::optional<OptimalityCertificate> certificate() const;
};

}  // namespace algorithm
}  // namespace vegam

#endif  // VEGAM_ALGORITHM_CERTTOPP_HPP
