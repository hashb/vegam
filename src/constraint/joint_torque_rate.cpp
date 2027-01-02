#include "constraint/bounds_helpers.hpp"

#include <vegam/constraint/joint_torque_rate.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace vegam {
namespace constraint {

JointTorqueRate::JointTorqueRate(const Limits& limits)
    : ThirdOrderComponentwiseConstraint(limits, "torque rate", 0, 0, true, false, false) {}

JointTorqueRate::JointTorqueRate(InverseDynamicsDot inverseDynamicsDot, const Limits& limits)
    : JointTorqueRate(limits) {
  if (!inverseDynamicsDot)
    throw std::invalid_argument("JointTorqueRate: no inverse dynamics derivative function.");
  m_invDynDot = std::move(inverseDynamicsDot);
}

JointTorqueRate::JointTorqueRate(InverseDynamics inverseDynamics, const Limits& limits)
    : JointTorqueRate(limits) {
  if (!inverseDynamics)
    throw std::invalid_argument("JointTorqueRate: no inverse dynamics function.");
  m_invDyn = std::move(inverseDynamics);
}

JointTorqueRate JointTorqueRate::fromInverseDynamicsDot(InverseDynamicsDot inverseDynamicsDot,
                                                        const Limits& limits) {
  return JointTorqueRate(std::move(inverseDynamicsDot), limits);
}

JointTorqueRate JointTorqueRate::fromInverseDynamics(InverseDynamics inverseDynamics,
                                                     const Limits& limits) {
  return JointTorqueRate(std::move(inverseDynamics), limits);
}

void JointTorqueRate::checkTorqueRates(const Vector& tauDot) const {
  if (tauDot.size() != m_count)
    throw std::invalid_argument("JointTorqueRate: dynamics returned " +
                                std::to_string(tauDot.size()) + " values for " +
                                std::to_string(m_count) + " torque rate limits.");
  if (!tauDot.allFinite())
    throw std::invalid_argument("JointTorqueRate: dynamics returned values that are not finite.");
}

void JointTorqueRate::computeInverseDynamicsDot(const Vector& q, const Vector& qd,
                                                const Vector& qdd, const Vector& qddd,
                                                Vector& tauDot) const {
  if (m_invDynDot) {
    tauDot = m_invDynDot(q, qd, qdd, qddd);
    checkTorqueRates(tauDot);
    return;
  }
  if (!m_invDyn)
    throw std::logic_error(
        "JointTorqueRate: no dynamics function provided and "
        "computeInverseDynamicsDot is not overridden.");
  const Eigen::Index dof = qd.size();
  if (q.size() != dof || qdd.size() != dof || qddd.size() != dof)
    throw std::invalid_argument(
        "JointTorqueRate: q, qd, qdd, qddd dimensions must match for finite-difference mode.");
  if (!q.allFinite() || !qd.allFinite() || !qdd.allFinite() || !qddd.allFinite())
    throw std::invalid_argument("JointTorqueRate: q, qd, qdd, qddd must be finite.");
  const value_type n1 = dof > 0 ? qd.lpNorm<Eigen::Infinity>() : 0;
  const value_type n2 = dof > 0 ? qdd.lpNorm<Eigen::Infinity>() : 0;
  const value_type n3 = dof > 0 ? qddd.lpNorm<Eigen::Infinity>() : 0;
  if (n1 == 0 && n2 == 0) {
    if (n3 == 0) {
      const Vector tau0 = m_invDyn(q, qd, qdd);
      checkTorqueRates(tau0);
      tauDot.setZero(m_count);
      return;
    }
    // tau(q, 0, qdd) = M(q) qdd + g(q) is affine in qdd, so central difference
    // with unit-scaled direction is exact and free of truncation error.
    const Vector dir = qddd / n3;
    const Vector tauPlus = m_invDyn(q, qd, dir);
    const Vector tauMinus = m_invDyn(q, qd, -dir);
    checkTorqueRates(tauPlus);
    checkTorqueRates(tauMinus);
    tauDot = (0.5 * n3) * (tauPlus - tauMinus);
    return;
  }
  const value_type rate = std::max({n1, std::sqrt(n2), std::cbrt(n3)});
  const value_type eps = 1e-5 / rate;
  const Vector tauPlus = m_invDyn(q + eps * qd, qd + eps * qdd, qdd + eps * qddd);
  const Vector tauMinus = m_invDyn(q - eps * qd, qd - eps * qdd, qdd - eps * qddd);
  checkTorqueRates(tauPlus);
  checkTorqueRates(tauMinus);
  tauDot = (tauPlus - tauMinus) / (2 * eps);
}

Vector JointTorqueRate::torqueRate(const Vector& q, const Vector& qd, const Vector& qdd,
                                   const Vector& qddd) const {
  checkDof(m_count, qd.size(), "JointTorqueRate");
  checkDof(m_count, qdd.size(), "JointTorqueRate");
  checkDof(m_count, qddd.size(), "JointTorqueRate");
  Vector out;
  computeInverseDynamicsDot(q, qd, qdd, qddd, out);
  checkTorqueRates(out);
  return out;
}

std::ostream& JointTorqueRate::print(std::ostream& os) const {
  os << "JointTorqueRate\n";
  LinearConstraint::print(os);
  if (hasVaryingLimits())
    os << "    Path-dependent torque rate limits (dof = " << m_count << ")\n";
  else
    os << "    Lower torque rate limit: " << m_lower.transpose() << "\n"
       << "    Upper torque rate limit: " << m_upper.transpose() << "\n";
  return os;
}

Vector JointTorqueRate::boundedValue(const Vector& q, const Vector& qd, const Vector& qdd,
                                     const Vector& qddd) const {
  return torqueRate(q, qd, qdd, qddd);
}

}  // namespace constraint
}  // namespace vegam
