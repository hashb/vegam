#ifndef VEGAM_CONSTRAINT_TOOL_ACCELERATION_HPP
#define VEGAM_CONSTRAINT_TOOL_ACCELERATION_HPP

#include <functional>
#include <vector>
#include <vegam/constraint/componentwise.hpp>

namespace vegam {
namespace constraint {

/// Per-axis tool acceleration constraint: `lower <= a(q, qd, qdd) <= upper` on selected `axes`.
/// `toolAcceleration` must be affine in `qdd` and quadratic in `qd` (may include a static offset).
class ToolAcceleration : public ComponentwiseConstraint {
 public:
  /// Tool quantity as a function of the joint state.
  using Kinematics = std::function<Vector(const Vector& q, const Vector& qd, const Vector& qdd)>;
  /// Indices of the selected tool components.
  using Axes = std::vector<Eigen::Index>;

  /// `limits` on the tool quantity (a vector `max` gives `[-max, max]`).
  ToolAcceleration(Kinematics toolAcceleration, const Limits& limits, Axes axes = Axes());

  /// Selected components (empty = all).
  const Axes& axes() const { return m_axes; }
  /// The tool acceleration function at (q, qd, qdd).
  Vector toolAcceleration(const Vector& q, const Vector& qd, const Vector& qdd) const;

  unsigned requiredDerivatives() const override {
    return typeid(*this) == typeid(ToolAcceleration) ? (kNeedQ | kNeedQd | kNeedQdd)
                                                     : kNeedAllDerivatives;
  }

  std::ostream& print(std::ostream& os) const override;

 protected:
  Vector boundedValue(const Vector& q, const Vector& qd, const Vector& qdd,
                      const Vector&) const override {
    return toolAcceleration(q, qd, qdd);
  }

  void computeParamsImpl(const GeometricPath& path, const Vector& gridpoints, Vectors& a,
                         Vectors& b, Vectors& c, Matrices& F, Vectors& g, Bounds& ubound,
                         Bounds& xbound) const override;

  Kinematics m_toolAcceleration;
  Axes m_axes;
};

}  // namespace constraint
}  // namespace vegam

#endif
