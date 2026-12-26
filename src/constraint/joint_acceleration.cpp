// Portions of this file (the JointAcceleration constraint) are derived
// from toppra (https://github.com/hungpham2511/toppra).
// Copyright (c) 2017 Hung Pham, MIT License; the license text is in the NOTICE
// file at the root of this repository.
// Modified for vegam.

#include <vegam/constraint/joint_acceleration.hpp>

#include <vegam/geometric_path.hpp>

#include "bounds_helpers.hpp"
#include "exact_type.hpp"
#include "path_derivative_cache.hpp"

namespace vegam {
namespace constraint {

JointAcceleration::JointAcceleration(const Limits& limits)
    : ComponentwiseConstraint(limits, "acceleration", limits.size() * 2, limits.size(),
                              !limits.varies(), false, false) {}

unsigned JointAcceleration::requiredDerivatives() const {
  return detail::isExactType<JointAcceleration>(*this) ? kNeedQdd : kNeedAllDerivatives;
}

std::ostream& JointAcceleration::print(std::ostream& os) const {
  os << "JointAcceleration\n";
  LinearConstraint::print(os);
  if (hasVaryingLimits())
    return os << "    Path-position-dependent acceleration limits (dof = " << m_count << ")\n";
  return os << "    Lower acceleration limit: " << m_lower.transpose() << "\n"
            << "    Upper acceleration limit: " << m_upper.transpose() << "\n";
}

void JointAcceleration::computeParamsImpl(const GeometricPath& path, const Vector& gridpoints,
                                          Vectors& a, Vectors& b, Vectors& c, Matrices& F,
                                          Vectors& g, Bounds&, Bounds&) const {
  const detail::PathDerivativeCache local(path, gridpoints);
  const detail::PathDerivativeCache& pathData = detail::activePathDerivatives(local);
  const Eigen::Index ndofs = nbVariables();
  checkDof(ndofs, path.dof(), "JointAcceleration");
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
  a = pathData.eval(1);
  b = pathData.eval(2);
  for (Vector& ci : c) ci.setZero();
}

}  // namespace constraint
}  // namespace vegam
