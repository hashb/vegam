// Portions of this file (the JointVelocity constraint) are derived from
// toppra (https://github.com/hungpham2511/toppra).
// Copyright (c) 2017 Hung Pham, MIT License; the license text is in the NOTICE
// file at the root of this repository.
// Modified for vegam.

#ifndef VEGAM_CONSTRAINT_JOINT_VELOCITY_HPP
#define VEGAM_CONSTRAINT_JOINT_VELOCITY_HPP

#include <vegam/constraint/componentwise.hpp>

namespace vegam {
namespace constraint {

/// Joint velocity constraint: `lower(s) <= q_s(s) sd <= upper(s)`, where `q_s` is the derivative
/// of the path (bounds on `x = sd^2`).
class JointVelocity : public ComponentwiseConstraint {
 public:
  /// Limits on the joint velocities (a vector `vmax` gives `[-vmax, vmax]`).
  explicit JointVelocity(const Limits& limits);

  /// Number of joints.
  Eigen::Index dof() const { return m_count; }

  using LinearConstraint::limitRatios;
  void limitRatios(const Eigen::Ref<const Vector>& s, const Eigen::Ref<const Matrix>&,
                   const Eigen::Ref<const Matrix>& qd, const Eigen::Ref<const Matrix>&,
                   const Eigen::Ref<const Matrix>&, Matrix& ratios) const override {
    ratiosOf(s, qd, ratios);
  }

  unsigned requiredDerivatives() const override {
    return typeid(*this) == typeid(JointVelocity) ? kNeedQd : kNeedAllDerivatives;
  }

  std::ostream& print(std::ostream& os) const override;

 protected:
  void computeParamsImpl(const GeometricPath& path, const Vector& gridpoints, Vectors& a,
                         Vectors& b, Vectors& c, Matrices& F, Vectors& g, Bounds& ubound,
                         Bounds& xbound) const override;
  Vector boundedValue(const Vector&, const Vector& qd, const Vector&,
                      const Vector&) const override {
    return qd;
  }
};

}  // namespace constraint
}  // namespace vegam

#endif
