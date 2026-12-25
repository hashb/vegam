#ifndef VEGAM_CONSTRAINT_COMPONENTWISE_HPP
#define VEGAM_CONSTRAINT_COMPONENTWISE_HPP

#include <optional>
#include <utility>
#include <vegam/constraint.hpp>
#include <vegam/constraint/limit_functions.hpp>

namespace vegam::detail {
struct ConstraintAccess;
}

namespace vegam::constraint {

/// Base class for constraints with componentwise `[lower(s), upper(s)]` box limits.
class ComponentwiseConstraint : public LinearConstraint {
  friend struct vegam::detail::ConstraintAccess;

 public:
  /// Number of bounded components.
  Eigen::Index count() const { return m_count; }
  bool isPositionDependent() const override { return hasVaryingLimits(); }
  /// Constant lower bounds (unset when the limits vary with s).
  std::optional<Vector> lowerLimit() const {
    if (hasVaryingLimits()) return std::nullopt;
    return m_lower;
  }
  /// Constant upper bounds (unset when the limits vary with s).
  std::optional<Vector> upperLimit() const {
    if (hasVaryingLimits()) return std::nullopt;
    return m_upper;
  }
  /// (lower, upper) bounds at path position s.
  std::pair<Vector, Vector> limitsAt(value_type s) const;
  /// Write (lower, upper) bounds at path position s into pre-sized buffers (avoids allocation
  /// for constant and scalar-scaled limits).
  void limitsInto(value_type s, Eigen::Ref<Vector> lower, Eigen::Ref<Vector> upper) const;
  /// Whether limits are constant bounds multiplied by a scalar scale along s.
  bool isScaled() const { return static_cast<bool>(m_scaleFn); }
  /// Whether scaled limits are backed by piecewise-linear C++ knot arrays.
  bool hasScalePoints() const { return m_scalePositions.size() > 0; }
  /// Positions and factors of these knots (empty without them). A repeated position is a step.
  const Vector& scalePositions() const { return m_scalePositions; }
  const Vector& scaleFactors() const { return m_scaleFactors; }
  /// Evaluate scalar scale factors for a batch of path positions (requires isScaled()).
  void evalScales(const Eigen::Ref<const Vector>& s, Vector& scales) const;
  /// Write `[scale * lower, scale * upper]` into pre-sized buffers (requires !hasVaryingLimits() or
  /// isScaled()).
  void writeScaledBounds(value_type scale, Eigen::Ref<Vector> lower,
                         Eigen::Ref<Vector> upper) const;

  using LinearConstraint::limitRatios;
  void limitRatios(const Eigen::Ref<const Vector>& s, const Eigen::Ref<const Matrix>& q,
                   const Eigen::Ref<const Matrix>& qd, const Eigen::Ref<const Matrix>& qdd,
                   const Eigen::Ref<const Matrix>& qddd, Matrix& ratios) const override;

 protected:
  /// Store `limits` on `quantity` ("velocity", ...; named in error messages), checking that
  /// constant limits are ordered. The other arguments are those of LinearConstraint.
  ComponentwiseConstraint(const Limits& limits, const char* quantity, Eigen::Index k,
                          Eigen::Index m, bool constantF, bool uBound, bool xBound);
  bool hasVaryingLimits() const {
    return static_cast<bool>(m_limitFn) || static_cast<bool>(m_scaleFn);
  }
  value_type scaleAt(value_type s) const;
  /// The bounded quantity at (q, qd, qdd, qddd), compared with the limits by limitRatios().
  virtual Vector boundedValue(const Vector& q, const Vector& qd, const Vector& qdd,
                              const Vector& qddd) const = 0;
  /// Ratios of `values` to the limits: column `i` is the bounded quantity at path position
  /// `s[i]`.
  void ratiosOf(const Eigen::Ref<const Vector>& s, const Eigen::Ref<const Matrix>& values,
                Matrix& ratios) const;

  Eigen::Index m_count = 0;
  Vector m_lower, m_upper;        ///< Constant or nominal bounds (empty for general callbacks).
  Vector m_invLower, m_invUpper;  ///< Reciprocals for constant/nominal bounds containing zero.
  bool m_excludeZero = false;
  BoundsLimitFn m_limitFn;  ///< Varying limits (empty when constant or scalar-scaled).
  ScalarLimitFn m_scaleFn;  ///< Scalar scale factor on [m_lower, m_upper] (empty otherwise).
  Vector m_scalePositions, m_scaleFactors;  ///< Piecewise-linear scale knots (if provided).
  std::function<void(const Eigen::Ref<const Vector>&, Vector&)> m_batchScaleFn;
  const char* m_quantity;
};

/// Base class for third-order componentwise constraints (e.g., ToolJerk, JointTorqueRate),
/// emitting paired `+-value <= (upper, -lower)` rows via third-order canonical decomposition.
class ThirdOrderComponentwiseConstraint : public ComponentwiseConstraint {
 public:
  int order() const override { return 3; }
  Eigen::Index nbThirdOrderRows() const override { return 2 * m_count; }
  void computeThirdOrderParams(value_type s, const Vector& q, const Vector& dq, const Vector& ddq,
                               const Vector& dddq, Vector& Fa, Vector& Fb, Vector& Fc, Vector& Fe,
                               Vector& Fd, Vector& G) const override;

 protected:
  using ComponentwiseConstraint::ComponentwiseConstraint;

 private:
  void fillRows(const Vector& lower, const Vector& upper, const Vector& q, const Vector& dq,
                const Vector& ddq, const Vector& dddq, Vector& Fa, Vector& Fb, Vector& Fc,
                Vector& Fe, Vector& Fd, Vector& G) const;
};

}  // namespace vegam::constraint
#endif
