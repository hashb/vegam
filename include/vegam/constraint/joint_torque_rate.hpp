#ifndef VEGAM_CONSTRAINT_JOINT_TORQUE_RATE_HPP
#define VEGAM_CONSTRAINT_JOINT_TORQUE_RATE_HPP

#include <functional>
#include <vegam/constraint/componentwise.hpp>

namespace vegam {
namespace constraint {

/// Third-order joint torque-rate constraint: `lower <= d(tau)/dt <= upper` (requires TOPPRA3).
/// Accepts either an analytic `InverseDynamicsDot` or a plain `InverseDynamics` (differentiated
/// via scale-adapted central finite differences).
///
/// All constraint hooks except `computeInverseDynamicsDot()` (and `print()`) are `final`, so C++
/// subclasses overriding only `computeInverseDynamicsDot()` automatically keep TorqueCurve
/// interpolation and stepped-limit detection when paired with a `JointTorque` (or `JointTorque`
/// subclass). Standalone `JointTorqueRate` subclasses without a `JointTorque` or
/// `InverseDynamics` callback fall back to direct evaluation, since fitting the torque quartic
/// requires torque values.
class VEGAM_EXPORT JointTorqueRate : public ThirdOrderComponentwiseConstraint {
 public:
  /// Time derivative of the inverse dynamics, d(tau)/dt at (q, qd, qdd, qddd).
  using InverseDynamicsDot = std::function<Vector(const Vector& q, const Vector& qd,
                                                  const Vector& qdd, const Vector& qddd)>;
  /// Inverse dynamics tau(q, qd, qdd).
  using InverseDynamics =
      std::function<Vector(const Vector& q, const Vector& qd, const Vector& qdd)>;

  /// Torque-rate `limits` (a vector `rmax` gives `[-rmax, rmax]`) on the analytic
  /// time derivative of the inverse dynamics.
  JointTorqueRate(InverseDynamicsDot inverseDynamicsDot, const Limits& limits);
  /// Torque-rate `limits` on `inverseDynamics`, differentiated by finite differences.
  JointTorqueRate(InverseDynamics inverseDynamics, const Limits& limits);

  /// Construct from an analytic time derivative d(tau)/dt (avoids constructor overload ambiguity
  /// with generic lambdas or overloaded functors).
  static JointTorqueRate fromInverseDynamicsDot(InverseDynamicsDot inverseDynamicsDot,
                                                const Limits& limits);
  /// Construct from `inverseDynamics` tau(q, qd, qdd), differentiated by central finite
  /// differences (avoids constructor overload ambiguity and makes finite-differencing explicit).
  static JointTorqueRate fromInverseDynamics(InverseDynamics inverseDynamics, const Limits& limits);

  /// Number of joints.
  Eigen::Index dof() const { return m_count; }

  /// d(tau)/dt of the inverse dynamics; override to compute it without a std::function.
  virtual void computeInverseDynamicsDot(const Vector& q, const Vector& qd, const Vector& qdd,
                                         const Vector& qddd, Vector& tauDot) const;
  /// d(tau)/dt at (q, qd, qdd, qddd).
  Vector torqueRate(const Vector& q, const Vector& qd, const Vector& qdd, const Vector& qddd) const;

  /// The function that finite differences are taken of (empty with an `InverseDynamicsDot`).
  const InverseDynamics& inverseDynamics() const { return m_invDyn; }

  bool hasLinearInequalities() const final {
    return ThirdOrderComponentwiseConstraint::hasLinearInequalities();
  }
  bool hasUbounds() const final { return ThirdOrderComponentwiseConstraint::hasUbounds(); }
  bool hasXbounds() const final { return ThirdOrderComponentwiseConstraint::hasXbounds(); }
  int order() const final { return ThirdOrderComponentwiseConstraint::order(); }
  Eigen::Index nbThirdOrderRows() const final {
    return ThirdOrderComponentwiseConstraint::nbThirdOrderRows();
  }
  void computeThirdOrderParams(value_type s, const Vector& q, const Vector& dq, const Vector& ddq,
                               const Vector& dddq, Vector& Fa, Vector& Fb, Vector& Fc, Vector& Fe,
                               Vector& Fd, Vector& G) const final {
    ThirdOrderComponentwiseConstraint::computeThirdOrderParams(s, q, dq, ddq, dddq, Fa, Fb, Fc, Fe,
                                                               Fd, G);
  }
  void computeThirdOrderIntervalParams(const GeometricPath& path, const Vector& gridpoints,
                                       const Vectors& q, const Vectors& dq, const Vectors& ddq,
                                       const Vectors& dddqStart, const Vectors& dddqEnd,
                                       Vectors& Fa, Vectors& Fb, Vectors& Fc, Vectors& Fe,
                                       Vectors& Fd, Vectors& G) const final {
    ThirdOrderComponentwiseConstraint::computeThirdOrderIntervalParams(
        path, gridpoints, q, dq, ddq, dddqStart, dddqEnd, Fa, Fb, Fc, Fe, Fd, G);
  }
  bool hasStaticPart(const GeometricPath& path, const Vector& gridpoints) const final {
    return ThirdOrderComponentwiseConstraint::hasStaticPart(path, gridpoints);
  }
  bool isPositionDependent() const final {
    return ThirdOrderComponentwiseConstraint::isPositionDependent();
  }
  using ThirdOrderComponentwiseConstraint::limitRatios;
  void limitRatios(const Eigen::Ref<const Vector>& s, const Eigen::Ref<const Matrix>& q,
                   const Eigen::Ref<const Matrix>& qd, const Eigen::Ref<const Matrix>& qdd,
                   const Eigen::Ref<const Matrix>& qddd, Matrix& ratios) const final {
    ThirdOrderComponentwiseConstraint::limitRatios(s, q, qd, qdd, qddd, ratios);
  }
  unsigned requiredDerivatives() const final { return kNeedAllDerivatives; }

  std::ostream& print(std::ostream& os) const override;

 protected:
  /// For C++ subclasses overriding computeInverseDynamicsDot directly.
  explicit JointTorqueRate(const Limits& limits);

  void computeParamsImpl(const GeometricPath&, const Vector&, Vectors&, Vectors&, Vectors&,
                         Matrices&, Vectors&, Bounds&, Bounds&) const final {}

  void checkTorqueRates(const Vector& tauDot) const;

  Vector boundedValue(const Vector& q, const Vector& qd, const Vector& qdd,
                      const Vector& qddd) const final;

  InverseDynamicsDot m_invDynDot;
  InverseDynamics m_invDyn;
};

}  // namespace constraint
}  // namespace vegam

#endif
