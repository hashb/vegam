// Portions of this file (the JointAcceleration constraint) are derived
// from toppra (https://github.com/hungpham2511/toppra).
// Copyright (c) 2017 Hung Pham, MIT License; the license text is in the NOTICE
// file at the root of this repository.
// Modified for vegam.

#ifndef VEGAM_CONSTRAINT_JOINT_ACCELERATION_HPP
#define VEGAM_CONSTRAINT_JOINT_ACCELERATION_HPP

#include <vegam/constraint/componentwise.hpp>

namespace vegam {
namespace constraint {

/// Joint acceleration constraint: `lower(s) <= q_s(s) u + q_ss(s) x <= upper(s)`, where `q_s` and `q_ss`
/// are the first and second derivatives of the path, `u = sdd` and `x = sd^2`.
class JointAcceleration : public ComponentwiseConstraint {
 public:
  /// Limits on the joint accelerations (a vector `amax` gives `[-amax, amax]`).
  explicit JointAcceleration(const Limits& limits);

  /// Number of joints.
  Eigen::Index dof() const { return m_count; }

  using LinearConstraint::limitRatios;
  void limitRatios(const Eigen::Ref<const Vector>& s, const Eigen::Ref<const Matrix>&,
                   const Eigen::Ref<const Matrix>&, const Eigen::Ref<const Matrix>& qdd,
                   const Eigen::Ref<const Matrix>&, Matrix& ratios) const override {
    ratiosOf(s, qdd, ratios);
  }

  unsigned requiredDerivatives() const override {
    return typeid(*this) == typeid(JointAcceleration) ? kNeedQdd : kNeedAllDerivatives;
  }

  std::ostream& print(std::ostream& os) const override;

 protected:
  void computeParamsImpl(const GeometricPath& path, const Vector& gridpoints, Vectors& a,
                         Vectors& b, Vectors& c, Matrices& F, Vectors& g, Bounds& ubound,
                         Bounds& xbound) const override;
  Vector boundedValue(const Vector&, const Vector&, const Vector& qdd,
                      const Vector&) const override {
    return qdd;
  }
};

}  // namespace constraint
}  // namespace vegam

#endif
