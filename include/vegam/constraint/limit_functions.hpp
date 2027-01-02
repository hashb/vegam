#ifndef VEGAM_CONSTRAINT_LIMIT_FUNCTIONS_HPP
#define VEGAM_CONSTRAINT_LIMIT_FUNCTIONS_HPP

#include <functional>
#include <utility>
#include <vegam/vegam.hpp>

namespace vegam {
namespace detail {
struct LimitsAccess;
}  // namespace detail

namespace constraint {

/// Function returning per-component [lower, upper] limits at path position s.
using BoundsLimitFn = std::function<std::pair<Vector, Vector>(value_type s)>;

/// Function returning symmetric positive per-component limits at path position s.
using VectorLimitFn = std::function<Vector(value_type s)>;

/// Function returning a non-negative scalar limit or scale factor at path position s.
using ScalarLimitFn = std::function<value_type(value_type s)>;

/// Piecewise-linear scale factor interpolating knots `(positions[i], factors[i])`, clamped outside
/// the knot range. Repeated positions create a step. `positions` must be finite and non-decreasing;
/// `factors` must be finite and non-negative.
VEGAM_EXPORT ScalarLimitFn piecewiseLinearScale(const Vector& positions, const Vector& factors);

/// Multiply a nominal scalar limit by a non-negative finite factor at s.
VEGAM_EXPORT ScalarLimitFn scaledLimit(value_type nominal, ScalarLimitFn scale);

/// Multiply a nominal scalar limit by a piecewise-linear scale defined at `(positions, factors)`.
VEGAM_EXPORT ScalarLimitFn scaledLimit(value_type nominal, const Vector& positions,
                                       const Vector& factors);

/// Wrap a symmetric vector limit function `s -> lim(s)` as `s -> (-lim(s), lim(s))`.
VEGAM_EXPORT BoundsLimitFn symmetricLimits(VectorLimitFn limitFn);

/// Scale constant `[lower, upper]` vector bounds by a path-position-dependent
/// non-negative scalar factor `scaleFn(s)`.
VEGAM_EXPORT BoundsLimitFn scaledLimits(const Vector& lower, const Vector& upper,
                                        ScalarLimitFn scaleFn);

/// Per-component limits `[lower(s), upper(s)]` of a constraint: constant, or varying with the
/// path position s. A vector converts to symmetric limits, so `JointVelocity(vmax)` works.
class VEGAM_EXPORT Limits {
 public:
  /// Symmetric constant limits `[-limit, limit]` (`limit` non-negative).
  template <class Derived>
  Limits(const Eigen::MatrixBase<Derived>& limit) : Limits(symmetric(limit)) {}
  /// Constant limits `[lower, upper]`.
  Limits(const Vector& lower, const Vector& upper);
  /// Limits `limitFn(s) = (lower, upper)` on `size` components, varying with the path position s.
  Limits(Eigen::Index size, BoundsLimitFn limitFn);

  /// These constant limits multiplied by the non-negative factor `scaleFn(s)` along the path.
  Limits scaled(ScalarLimitFn scaleFn) const;
  /// These constant limits multiplied by a piecewise-linear scale defined at `(positions, factors)`.
  Limits scaled(const Vector& positions, const Vector& factors) const;

  /// Number of limited components.
  Eigen::Index size() const { return m_size; }
  /// Whether the limits vary with the path position.
  bool varies() const { return static_cast<bool>(m_limitFn) || static_cast<bool>(m_scaleFn); }
  /// Constant lower limits (empty when the limits vary).
  const Vector& lower() const;
  /// Constant upper limits (empty when the limits vary).
  const Vector& upper() const;
  /// The limit function (empty when the limits are constant).
  const BoundsLimitFn& function() const { return m_limitFn; }

 private:
  friend struct vegam::detail::LimitsAccess;
  using BatchScaleFn = std::function<void(const Eigen::Ref<const Vector>&, Vector&)>;

  /// Whether the limits are constant bounds multiplied by a scalar function of s.
  bool isScaled() const { return static_cast<bool>(m_scaleFn); }
  /// Whether the limits use piecewise-linear scale points `(scalePositions(), scaleFactors())`.
  bool hasScalePoints() const { return m_scalePositions.size() > 0; }
  /// Nominal lower limits (populated for constant and scaled limits; empty for general callbacks).
  const Vector& baseLower() const { return m_lower; }
  /// Nominal upper limits (populated for constant and scaled limits; empty for general callbacks).
  const Vector& baseUpper() const { return m_upper; }
  /// The scalar scale function (empty unless constructed via scaled()).
  const ScalarLimitFn& scaleFunction() const { return m_scaleFn; }
  /// Scale knot positions (empty unless constructed via scaled(positions, factors)).
  const Vector& scalePositions() const { return m_scalePositions; }
  /// Scale knot factors (empty unless constructed via scaled(positions, factors)).
  const Vector& scaleFactors() const { return m_scaleFactors; }

  static Limits symmetric(const Eigen::Ref<const Matrix>& limit);

  Eigen::Index m_size = 0;
  Vector m_lower, m_upper;
  BoundsLimitFn m_limitFn;
  ScalarLimitFn m_scaleFn;
  Vector m_scalePositions, m_scaleFactors;
  BatchScaleFn m_batchScaleFn;
};

}  // namespace constraint
}  // namespace vegam

#endif  // VEGAM_CONSTRAINT_LIMIT_FUNCTIONS_HPP
