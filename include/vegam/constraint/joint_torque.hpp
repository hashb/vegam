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
///
/// All constraint hooks except `computeInverseDynamics()` (and `print()`) are `final`, so C++
/// subclasses overriding only `computeInverseDynamics()` automatically keep TorqueCurve
/// interpolation, stepped-limit detection, and derivative masking.
class VEGAM_EXPORT JointTorque : public ComponentwiseConstraint {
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

  bool hasLinearInequalities() const final {
    return ComponentwiseConstraint::hasLinearInequalities();
  }
  bool hasUbounds() const final { return ComponentwiseConstraint::hasUbounds(); }
  bool hasXbounds() const final { return ComponentwiseConstraint::hasXbounds(); }
  int order() const final { return ComponentwiseConstraint::order(); }
  Eigen::Index nbThirdOrderRows() const final {
    return ComponentwiseConstraint::nbThirdOrderRows();
  }
  void computeThirdOrderParams(value_type s, const Vector& q, const Vector& dq, const Vector& ddq,
                               const Vector& dddq, Vector& Fa, Vector& Fb, Vector& Fc, Vector& Fe,
                               Vector& Fd, Vector& G) const final {
    ComponentwiseConstraint::computeThirdOrderParams(s, q, dq, ddq, dddq, Fa, Fb, Fc, Fe, Fd, G);
  }
  void computeThirdOrderIntervalParams(const GeometricPath& path, const Vector& gridpoints,
                                       const Vectors& q, const Vectors& dq, const Vectors& ddq,
                                       const Vectors& dddqStart, const Vectors& dddqEnd,
                                       Vectors& Fa, Vectors& Fb, Vectors& Fc, Vectors& Fe,
                                       Vectors& Fd, Vectors& G) const final {
    ComponentwiseConstraint::computeThirdOrderIntervalParams(
        path, gridpoints, q, dq, ddq, dddqStart, dddqEnd, Fa, Fb, Fc, Fe, Fd, G);
  }
  bool hasStaticPart(const GeometricPath& path, const Vector& gridpoints) const final {
    return ComponentwiseConstraint::hasStaticPart(path, gridpoints);
  }
  bool isPositionDependent() const final { return ComponentwiseConstraint::isPositionDependent(); }
  using ComponentwiseConstraint::limitRatios;
  void limitRatios(const Eigen::Ref<const Vector>& s, const Eigen::Ref<const Matrix>& q,
                   const Eigen::Ref<const Matrix>& qd, const Eigen::Ref<const Matrix>& qdd,
                   const Eigen::Ref<const Matrix>& qddd, Matrix& ratios) const final {
    ComponentwiseConstraint::limitRatios(s, q, qd, qdd, qddd, ratios);
  }
  unsigned requiredDerivatives() const final;

  std::ostream& print(std::ostream& os) const override;

 protected:
  /// For C++ subclasses overriding computeInverseDynamics directly.
  explicit JointTorque(const Limits& limits);

  void computeParamsImpl(const GeometricPath& path, const Vector& gridpoints, Vectors& a,
                         Vectors& b, Vectors& c, Matrices& F, Vectors& g, Bounds& ubound,
                         Bounds& xbound) const final;
  void checkTorques(const Vector& tau) const;
  /// Joint torques from the inverse dynamics.
  Vector boundedValue(const Vector& q, const Vector& qd, const Vector& qdd,
                      const Vector& qddd) const final;

  InverseDynamics m_inverseDynamics;
};

}  // namespace constraint
}  // namespace vegam

#endif
