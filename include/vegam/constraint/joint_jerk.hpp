#ifndef VEGAM_CONSTRAINT_JOINT_JERK_HPP
#define VEGAM_CONSTRAINT_JOINT_JERK_HPP

#include <vegam/constraint/componentwise.hpp>

namespace vegam {
namespace constraint {

/// Third-order joint jerk constraint: `lower(s) <= d^3 q / dt^3 <= upper(s)` (requires TOPPRA3).
class JointJerk : public ComponentwiseConstraint {
 public:
  /// Limits on the joint jerks (a vector `jmax` gives `[-jmax, jmax]`).
  explicit JointJerk(const Limits& limits);

  int order() const override { return 3; }
  Eigen::Index nbThirdOrderRows() const override { return 2 * m_count; }

  /// Number of joints.
  Eigen::Index dof() const { return m_count; }

  void computeThirdOrderParams(value_type s, const Vector& q, const Vector& dq, const Vector& ddq,
                               const Vector& dddq, Vector& Fa, Vector& Fb, Vector& Fc, Vector& Fe,
                               Vector& Fd, Vector& G) const override;

  using LinearConstraint::limitRatios;
  void limitRatios(const Eigen::Ref<const Vector>& s, const Eigen::Ref<const Matrix>&,
                   const Eigen::Ref<const Matrix>&, const Eigen::Ref<const Matrix>&,
                   const Eigen::Ref<const Matrix>& qddd, Matrix& ratios) const override {
    ratiosOf(s, qddd, ratios);
  }

  unsigned requiredDerivatives() const override {
    return typeid(*this) == typeid(JointJerk) ? kNeedQddd : kNeedAllDerivatives;
  }

  std::ostream& print(std::ostream& os) const override;

 protected:
  void computeParamsImpl(const GeometricPath&, const Vector&, Vectors&, Vectors&, Vectors&,
                         Matrices&, Vectors&, Bounds&, Bounds&) const override {}
  Vector boundedValue(const Vector&, const Vector&, const Vector&,
                      const Vector& qddd) const override {
    return qddd;
  }
};

}  // namespace constraint
}  // namespace vegam

#endif
