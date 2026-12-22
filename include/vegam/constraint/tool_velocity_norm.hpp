#ifndef VEGAM_CONSTRAINT_TOOL_VELOCITY_NORM_HPP
#define VEGAM_CONSTRAINT_TOOL_VELOCITY_NORM_HPP

#include <functional>
#include <optional>
#include <vector>
#include <vegam/constraint.hpp>
#include <vegam/constraint/limit_functions.hpp>

namespace vegam {
namespace constraint {

/// Euclidean norm tool speed constraint: `|v(q, qd)|_2 <= limit(s)` on selected `axes`.
class ToolVelocityNorm : public LinearConstraint {
 public:
  /// Tool quantity as a function of the joint state.
  using Kinematics = std::function<Vector(const Vector& q, const Vector& qd)>;
  /// Indices of the selected tool components.
  using Axes = std::vector<Eigen::Index>;

  /// Constant `limit`.
  ToolVelocityNorm(Kinematics toolVelocity, value_type limit, Axes axes = Axes());
  /// Limit `limitFn(s)` that varies with the path position s (see also scaledLimit()).
  ToolVelocityNorm(Kinematics toolVelocity, ScalarLimitFn limitFn, Axes axes = Axes());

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

  /// The tool velocity function at (q, qd).
  Vector toolVelocity(const Vector& q, const Vector& qd) const;

  using LinearConstraint::limitRatios;
  void limitRatios(const Eigen::Ref<const Vector>& s, const Eigen::Ref<const Matrix>& q,
                   const Eigen::Ref<const Matrix>& qd, const Eigen::Ref<const Matrix>& qdd,
                   const Eigen::Ref<const Matrix>& qddd, Matrix& ratios) const override;

  unsigned requiredDerivatives() const override {
    return typeid(*this) == typeid(ToolVelocityNorm) ? (kNeedQ | kNeedQd) : kNeedAllDerivatives;
  }

  std::ostream& print(std::ostream& os) const override;

 protected:
  void computeParamsImpl(const GeometricPath& path, const Vector& gridpoints, Vectors& a,
                         Vectors& b, Vectors& c, Matrices& F, Vectors& g, Bounds& ubound,
                         Bounds& xbound) const override;

  Kinematics m_toolVelocity;
  value_type m_limit = 0;
  ScalarLimitFn m_limitFn;
  Axes m_axes;
};

}  // namespace constraint
}  // namespace vegam

#endif
