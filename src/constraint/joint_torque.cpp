// Portions of this file (the JointTorque constraint) are derived from toppra
// (https://github.com/hungpham2511/toppra).
// Copyright (c) 2017 Hung Pham, MIT License; the license text is in the NOTICE
// file at the root of this repository.
// Modified for vegam.

#include <vegam/constraint/joint_torque.hpp>

#include <stdexcept>
#include <string>
#include <utility>
#include <vegam/geometric_path.hpp>

#include "bounds_helpers.hpp"
#include "exact_type.hpp"
#include "path_derivative_cache.hpp"

namespace vegam {
namespace constraint {

JointTorque::JointTorque(const Limits& limits)
    : ComponentwiseConstraint(limits, "torque", limits.size() * 2, limits.size(), !limits.varies(),
                              false, false) {}

JointTorque::JointTorque(InverseDynamics inverseDynamics, const Limits& limits)
    : JointTorque(limits) {
  if (!inverseDynamics)
    throw std::invalid_argument("JointTorque: inverse dynamics callback must not be null.");
  m_inverseDynamics = std::move(inverseDynamics);
}

unsigned JointTorque::requiredDerivatives() const {
  return detail::isExactType<JointTorque>(*this) ? (kNeedQ | kNeedQd | kNeedQdd)
                                                 : kNeedAllDerivatives;
}

void JointTorque::computeInverseDynamics(const Vector& q, const Vector& qd, const Vector& qdd,
                                         Vector& tau) const {
  if (!m_inverseDynamics)
    throw std::logic_error(
        "JointTorque: no inverse dynamics function was provided and "
        "computeInverseDynamics is not overridden.");
  tau = m_inverseDynamics(q, qd, qdd);
}

void JointTorque::checkTorques(const Vector& tau) const {
  if (tau.size() != m_count)
    throw std::invalid_argument("JointTorque: the inverse dynamics returned " +
                                std::to_string(tau.size()) + " torques for " +
                                std::to_string(m_count) + " torque limits.");
  if (!tau.allFinite())
    throw std::invalid_argument(
        "JointTorque: the inverse dynamics returned torques that are not finite.");
}

std::ostream& JointTorque::print(std::ostream& os) const {
  os << "JointTorque\n";
  LinearConstraint::print(os);
  if (hasVaryingLimits())
    os << "    Path-position-dependent torque limits (dof = " << m_count << ")\n";
  else
    os << "    Lower torque limit: " << m_lower.transpose() << "\n"
       << "    Upper torque limit: " << m_upper.transpose() << "\n";
  return os;
}

void JointTorque::computeParamsImpl(const GeometricPath& path, const Vector& gridpoints, Vectors& a,
                                    Vectors& b, Vectors& c, Matrices& F, Vectors& g, Bounds&,
                                    Bounds&) const {
  const detail::PathDerivativeCache local(path, gridpoints);
  const detail::PathDerivativeCache& pathData = detail::activePathDerivatives(local);
  const Eigen::Index ndofs = m_count;
  checkDof(ndofs, path.dof(), "JointTorque");
  auto inverseDynamics = [&](const Vector& q, const Vector& qd, const Vector& qdd, Vector& tau) {
    computeInverseDynamics(q, qd, qdd, tau);
    checkTorques(tau);
  };
  if (!hasVaryingLimits()) {
    fillBoxConstraintMatrix(F[0], ndofs);
    g[0].head(ndofs) = m_upper;
    g[0].tail(ndofs) = -m_lower;
  } else {
    Vector lo(ndofs), hi(ndofs);
    for (Eigen::Index i = 0; i < gridpoints.size(); ++i) {
      fillBoxConstraintMatrix(F[i], ndofs);
      limitsInto(gridpoints[i], lo, hi);
      g[i].head(ndofs) = hi;
      g[i].tail(ndofs) = -lo;
    }
  }

  const Vectors& qs = pathData.eval(0);
  const Vectors& dqs = pathData.eval(1);
  const Vectors& ddqs = pathData.eval(2);
  const Vector zero = Vector::Zero(ndofs);

  // Decompose M(q) qdd + C(q, qd) qd + g(q) = a u + b x + c.
  for (std::size_t i = 0; i < qs.size(); ++i) {
    inverseDynamics(qs[i], zero, zero, c[i]);
    inverseDynamics(qs[i], zero, dqs[i], a[i]);
    a[i] -= c[i];
    inverseDynamics(qs[i], dqs[i], ddqs[i], b[i]);
    b[i] -= c[i];
  }
}

Vector JointTorque::boundedValue(const Vector& q, const Vector& qd, const Vector& qdd,
                                 const Vector&) const {
  if (qd.size() != m_count || qdd.size() != m_count)
    throw std::invalid_argument("JointTorque: expected velocity and acceleration of size " +
                                std::to_string(m_count) + ", got " + std::to_string(qd.size()) +
                                " and " + std::to_string(qdd.size()) + ".");
  Vector tau;
  computeInverseDynamics(q, qd, qdd, tau);
  checkTorques(tau);
  return tau;
}

}  // namespace constraint
}  // namespace vegam
