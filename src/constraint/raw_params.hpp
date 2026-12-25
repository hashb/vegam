#ifndef VEGAM_SRC_CONSTRAINT_RAW_PARAMS_HPP
#define VEGAM_SRC_CONSTRAINT_RAW_PARAMS_HPP

#include <vegam/constraint.hpp>
#include <vegam/constraint/componentwise.hpp>

namespace vegam {
namespace detail {

/// Solver access to the canonical form of a LinearConstraint.
struct ConstraintAccess {
  /// Size the outputs for `gridpoints` and evaluate the canonical second-order
  /// coefficients with LinearConstraint::computeParamsImpl.
  static void computeRawParams(const LinearConstraint& constraint, const GeometricPath& path,
                               const Vector& gridpoints, Vectors& a, Vectors& b, Vectors& c,
                               Matrices& F, Vectors& g, Bounds& ubound, Bounds& xbound);

  static Bound velocityBound(const Vector& w, const Vector& lower, const Vector& upper) {
    return LinearConstraint::velocityBound(w, lower, upper);
  }
  static void boxRatios(const Eigen::Ref<const Vector>& value, const Vector& lower,
                        const Vector& upper, bool excludeZero, Eigen::Ref<Vector> ratios) {
    LinearConstraint::boxRatios(value, lower, upper, excludeZero, ratios);
  }
  static bool limitsExcludeZero(const Vector& lower, const Vector& upper) {
    return LinearConstraint::limitsExcludeZero(lower, upper);
  }
  static void ratiosOf(const constraint::ComponentwiseConstraint& box,
                       const Eigen::Ref<const Vector>& s, const Eigen::Ref<const Matrix>& values,
                       Matrix& ratios) {
    box.ratiosOf(s, values, ratios);
  }
};

inline void computeRawParams(const LinearConstraint& constraint, const GeometricPath& path,
                             const Vector& gridpoints, Vectors& a, Vectors& b, Vectors& c,
                             Matrices& F, Vectors& g, Bounds& ubound, Bounds& xbound) {
  ConstraintAccess::computeRawParams(constraint, path, gridpoints, a, b, c, F, g, ubound, xbound);
}

}  // namespace detail
}  // namespace vegam

#endif  // VEGAM_SRC_CONSTRAINT_RAW_PARAMS_HPP
