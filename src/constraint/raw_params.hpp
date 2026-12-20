#ifndef VEGAM_SRC_CONSTRAINT_RAW_PARAMS_HPP
#define VEGAM_SRC_CONSTRAINT_RAW_PARAMS_HPP

#include <vegam/constraint.hpp>

namespace vegam {
namespace detail {

/// Solver access to the canonical form of a LinearConstraint.
struct ConstraintAccess {
  /// Size the outputs for `gridpoints` and evaluate the canonical second-order
  /// coefficients with LinearConstraint::computeParamsImpl.
  static void computeRawParams(const LinearConstraint& constraint, const GeometricPath& path,
                               const Vector& gridpoints, Vectors& a, Vectors& b, Vectors& c,
                               Matrices& F, Vectors& g, Bounds& ubound, Bounds& xbound);
};

inline void computeRawParams(const LinearConstraint& constraint, const GeometricPath& path,
                             const Vector& gridpoints, Vectors& a, Vectors& b, Vectors& c,
                             Matrices& F, Vectors& g, Bounds& ubound, Bounds& xbound) {
  ConstraintAccess::computeRawParams(constraint, path, gridpoints, a, b, c, F, g, ubound, xbound);
}

}  // namespace detail
}  // namespace vegam

#endif  // VEGAM_SRC_CONSTRAINT_RAW_PARAMS_HPP
