#ifndef VEGAM_CONSTRAINT_JOINT_TORQUE_RATE_HPP
#define VEGAM_CONSTRAINT_JOINT_TORQUE_RATE_HPP

#include <functional>
#include <vegam/constraint/componentwise.hpp>

namespace vegam {
namespace constraint {

/// Third-order joint torque-rate constraint: `lower <= d(tau)/dt <= upper` (requires TOPPRA3).
/// Accepts either an analytic `InverseDynamicsDot` or a plain `InverseDynamics` (differentiated
/// via scale-adapted central finite differences).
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

  /// Number of joints.
  Eigen::Index dof() const { return m_count; }

  /// d(tau)/dt of the inverse dynamics; override to compute it without a std::function.
  virtual void computeInverseDynamicsDot(const Vector& q, const Vector& qd, const Vector& qdd,
                                         const Vector& qddd, Vector& tauDot) const;
  /// d(tau)/dt at (q, qd, qdd, qddd).
  Vector torqueRate(const Vector& q, const Vector& qd, const Vector& qdd, const Vector& qddd) const;

  /// The function that finite differences are taken of (empty with an `InverseDynamicsDot`).
  const InverseDynamics& inverseDynamics() const { return m_invDyn; }

  std::ostream& print(std::ostream& os) const override;

 protected:
  /// For C++ subclasses overriding computeInverseDynamicsDot directly.
  explicit JointTorqueRate(const Limits& limits);

  void computeParamsImpl(const GeometricPath&, const Vector&, Vectors&, Vectors&, Vectors&,
                         Matrices&, Vectors&, Bounds&, Bounds&) const override {}

  void checkTorqueRates(const Vector& tauDot) const;

  Vector boundedValue(const Vector& q, const Vector& qd, const Vector& qdd,
                      const Vector& qddd) const override;

  InverseDynamicsDot m_invDynDot;
  InverseDynamics m_invDyn;
};

}  // namespace constraint
}  // namespace vegam

#endif
