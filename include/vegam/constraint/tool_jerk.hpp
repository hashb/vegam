#ifndef VEGAM_CONSTRAINT_TOOL_JERK_HPP
#define VEGAM_CONSTRAINT_TOOL_JERK_HPP

#include <functional>
#include <vector>
#include <vegam/constraint/componentwise.hpp>

namespace vegam {
namespace constraint {

/// Per-axis tool jerk constraint: `lower <= j(q, qd, qdd, qddd) <= upper` on selected `axes`
/// (requires TOPPRA3).
class VEGAM_EXPORT ToolJerk : public ThirdOrderComponentwiseConstraint {
 public:
  /// Tool quantity as a function of the joint state.
  using Kinematics = std::function<Vector(const Vector& q, const Vector& qd, const Vector& qdd,
                                          const Vector& qddd)>;
  /// Indices of the selected tool components.
  using Axes = std::vector<Eigen::Index>;

  /// `limits` on the tool quantity (a vector `max` gives `[-max, max]`).
  ToolJerk(Kinematics toolJerk, const Limits& limits, Axes axes = Axes());

  /// Selected components (empty = all).
  const Axes& axes() const { return m_axes; }
  /// The tool jerk function at (q, qd, qdd, qddd).
  Vector toolJerk(const Vector& q, const Vector& qd, const Vector& qdd, const Vector& qddd) const;

  std::ostream& print(std::ostream& os) const override;

 protected:
  Vector boundedValue(const Vector& q, const Vector& qd, const Vector& qdd,
                      const Vector& qddd) const override {
    return toolJerk(q, qd, qdd, qddd);
  }

  void computeParamsImpl(const GeometricPath&, const Vector&, Vectors&, Vectors&, Vectors&,
                         Matrices&, Vectors&, Bounds&, Bounds&) const override {}

  Kinematics m_toolJerk;
  Axes m_axes;
};

}  // namespace constraint
}  // namespace vegam

#endif
