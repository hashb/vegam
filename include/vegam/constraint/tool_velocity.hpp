#ifndef VEGAM_CONSTRAINT_TOOL_VELOCITY_HPP
#define VEGAM_CONSTRAINT_TOOL_VELOCITY_HPP

#include <functional>
#include <vector>
#include <vegam/constraint/componentwise.hpp>

namespace vegam {
namespace constraint {

/// Per-axis tool velocity constraint: `lower <= v(q, qd) <= upper` on selected `axes` (empty = all).
/// `toolVelocity(q, qd)` must be linear in `qd`.
class ToolVelocity : public ComponentwiseConstraint {
 public:
  /// Tool quantity as a function of the joint state.
  using Kinematics = std::function<Vector(const Vector& q, const Vector& qd)>;
  /// Indices of the selected tool components.
  using Axes = std::vector<Eigen::Index>;

  /// `limits` on the tool quantity (a vector `max` gives `[-max, max]`).
  ToolVelocity(Kinematics toolVelocity, const Limits& limits, Axes axes = Axes());

  /// Selected components (empty = all).
  const Axes& axes() const { return m_axes; }
  /// The tool velocity function at (q, qd).
  Vector toolVelocity(const Vector& q, const Vector& qd) const;

  unsigned requiredDerivatives() const override {
    return typeid(*this) == typeid(ToolVelocity) ? (kNeedQ | kNeedQd) : kNeedAllDerivatives;
  }

  std::ostream& print(std::ostream& os) const override;

 protected:
  Vector boundedValue(const Vector& q, const Vector& qd, const Vector&,
                      const Vector&) const override {
    return toolVelocity(q, qd);
  }

  void computeParamsImpl(const GeometricPath& path, const Vector& gridpoints, Vectors& a,
                         Vectors& b, Vectors& c, Matrices& F, Vectors& g, Bounds& ubound,
                         Bounds& xbound) const override;

  Kinematics m_toolVelocity;
  Axes m_axes;
};

}  // namespace constraint
}  // namespace vegam

#endif
