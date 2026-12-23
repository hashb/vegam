// Portions of this file (the JointTorque constraint) are derived from toppra
// (https://github.com/hungpham2511/toppra).
// Copyright (c) 2017 Hung Pham, MIT License; the license text is in the NOTICE
// file at the root of this repository.
// Modified for vegam.

#ifndef VEGAM_CONSTRAINT_JOINT_TORQUE_HPP
#define VEGAM_CONSTRAINT_JOINT_TORQUE_HPP

#include <functional>
#include <vegam/constraint/componentwise.hpp>

namespace vegam {
namespace constraint {

/// Joint torque constraint on `tau = M(q) qdd + C(q, qd) qd + g(q)`.
///
/// `inverseDynamics(q, qd, qdd)` (or overridden computeInverseDynamics) must compute
/// `M(q) qdd + C(q, qd) qd + g(q)` with velocity terms quadratic in `qd`. Friction is not
/// modeled: leave torque headroom for it in the limits.
class JointTorque : public ComponentwiseConstraint {
 public:
  /// Inverse dynamics tau(q, qd, qdd).
  using InverseDynamics =
      std::function<Vector(const Vector& q, const Vector& qd, const Vector& qdd)>;

  /// Torque `limits` (a vector `tmax` gives `[-tmax, tmax]`) on `inverseDynamics`.
  JointTorque(InverseDynamics inverseDynamics, const Limits& limits);

  /// tau = inverseDynamics(q, qd, qdd); override to compute it without a std::function.
  virtual void computeInverseDynamics(const Vector& q, const Vector& qd, const Vector& qdd,
                                      Vector& tau) const;

  /// Number of joints.
  Eigen::Index dof() const { return m_count; }

  unsigned requiredDerivatives() const override {
    return typeid(*this) == typeid(JointTorque) ? (kNeedQ | kNeedQd | kNeedQdd)
                                                : kNeedAllDerivatives;
  }

  std::ostream& print(std::ostream& os) const override;

 protected:
  /// For C++ subclasses overriding computeInverseDynamics directly.
  explicit JointTorque(const Limits& limits);

  void computeParamsImpl(const GeometricPath& path, const Vector& gridpoints, Vectors& a,
                         Vectors& b, Vectors& c, Matrices& F, Vectors& g, Bounds& ubound,
                         Bounds& xbound) const override;
  void checkTorques(const Vector& tau) const;
  /// Joint torques from the inverse dynamics.
  Vector boundedValue(const Vector& q, const Vector& qd, const Vector& qdd,
                      const Vector& qddd) const override;

  InverseDynamics m_inverseDynamics;
};

}  // namespace constraint
}  // namespace vegam

#endif
