#ifndef VEGAM_CONSTRAINT_TOOL_ACCELERATION_NORM_HPP
#define VEGAM_CONSTRAINT_TOOL_ACCELERATION_NORM_HPP

#include <functional>
#include <optional>
#include <vector>
#include <vegam/constraint.hpp>
#include <vegam/constraint/limit_functions.hpp>

namespace vegam {
namespace constraint {

/// Euclidean norm tool acceleration constraint: `|a(q, qd, qdd)|_2 <= limit(s)` on selected `axes`.
/// Approximated conservatively by an inscribed polygon with `directions` faces (even, >= 4; see
/// docs/design.md).
class ToolAccelerationNorm : public LinearConstraint {
 public:
  /// Tool quantity as a function of the joint state.
  using Kinematics = std::function<Vector(const Vector& q, const Vector& qd, const Vector& qdd)>;
  /// Indices of the selected tool components.
  using Axes = std::vector<Eigen::Index>;

  /// Constant `limit`.
  ToolAccelerationNorm(Kinematics toolAcceleration, value_type limit, Axes axes = Axes(),
                       int directions = 16);
  /// Limit `limitFn(s)` that varies with the path position s (see also scaledLimit()).
  ToolAccelerationNorm(Kinematics toolAcceleration, ScalarLimitFn limitFn, Axes axes = Axes(),
                       int directions = 16);

  /// Constant limit (unset when it varies with s).
  std::optional<value_type> limit() const {
    if (m_limitFn) return std::nullopt;
    return m_limit;
  }
  bool isPositionDependent() const override { return static_cast<bool>(m_limitFn); }
  /// Limit at path position s.
  value_type limitAt(value_type s) const;
  /// Selected components (empty = all).
  const Axes& axes() const { return m_axes; }
  /// Number of faces of the polytope approximating the norm ball.
  int directions() const { return static_cast<int>(nbConstraints()); }
  bool hasStaticPart(const GeometricPath& path, const Vector& gridpoints) const override;

  /// The tool acceleration function at (q, qd, qdd).
  Vector toolAcceleration(const Vector& q, const Vector& qd, const Vector& qdd) const;

  using LinearConstraint::limitRatios;
  void limitRatios(const Eigen::Ref<const Vector>& s, const Eigen::Ref<const Matrix>& q,
                   const Eigen::Ref<const Matrix>& qd, const Eigen::Ref<const Matrix>& qdd,
                   const Eigen::Ref<const Matrix>& qddd, Matrix& ratios) const override;

  unsigned requiredDerivatives() const override {
    return typeid(*this) == typeid(ToolAccelerationNorm) ? (kNeedQ | kNeedQd | kNeedQdd)
                                                         : kNeedAllDerivatives;
  }

  std::ostream& print(std::ostream& os) const override;

 protected:
  void computeParamsImpl(const GeometricPath& path, const Vector& gridpoints, Vectors& a,
                         Vectors& b, Vectors& c, Matrices& F, Vectors& g, Bounds& ubound,
                         Bounds& xbound) const override;

  Kinematics m_toolAcceleration;
  value_type m_limit = 0;
  ScalarLimitFn m_limitFn;
  Axes m_axes;
};

}  // namespace constraint
}  // namespace vegam

#endif
