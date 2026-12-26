// Portions of this file (the JointVelocity constraint) are derived from
// toppra (https://github.com/hungpham2511/toppra).
// Copyright (c) 2017 Hung Pham, MIT License; the license text is in the NOTICE
// file at the root of this repository.
// Modified for vegam.

#include <vegam/constraint/joint_velocity.hpp>

#include <vegam/geometric_path.hpp>

#include "bounds_helpers.hpp"
#include "exact_type.hpp"
#include "path_derivative_cache.hpp"

namespace vegam {
namespace constraint {

JointVelocity::JointVelocity(const Limits& limits)
    : ComponentwiseConstraint(limits, "velocity", 0, 0, true, false, true) {}

unsigned JointVelocity::requiredDerivatives() const {
  return detail::isExactType<JointVelocity>(*this) ? kNeedQd : kNeedAllDerivatives;
}

std::ostream& JointVelocity::print(std::ostream& os) const {
  os << "JointVelocity\n";
  LinearConstraint::print(os);
  if (hasVaryingLimits())
    return os << "    Path-position-dependent velocity limits (dof = " << m_count << ")\n";
  return os << "    Lower velocity limit: " << m_lower.transpose() << "\n"
            << "    Upper velocity limit: " << m_upper.transpose() << "\n";
}

void JointVelocity::computeParamsImpl(const GeometricPath& path, const Vector& gridpoints, Vectors&,
                                      Vectors&, Vectors&, Matrices&, Vectors&, Bounds&,
                                      Bounds& xbound) const {
  const detail::PathDerivativeCache local(path, gridpoints);
  const detail::PathDerivativeCache& pathData = detail::activePathDerivatives(local);
  checkDof(m_count, path.dof(), "JointVelocity");
  const Vectors& qs = pathData.eval(1);
  if (!hasVaryingLimits()) {
    for (std::size_t i = 0; i < qs.size(); ++i) xbound[i] = velocityBound(qs[i], m_lower, m_upper);
  } else if (isScaled()) {
    Vector scales;
    evalScales(gridpoints, scales);
    Vector lo(m_count), hi(m_count);
    for (std::size_t i = 0; i < qs.size(); ++i) {
      writeScaledBounds(scales[static_cast<Eigen::Index>(i)], lo, hi);
      xbound[i] = velocityBound(qs[i], lo, hi);
    }
  } else {
    Vector lo(m_count), hi(m_count);
    for (std::size_t i = 0; i < qs.size(); ++i) {
      limitsInto(gridpoints[i], lo, hi);
      xbound[i] = velocityBound(qs[i], lo, hi);
    }
  }
}

}  // namespace constraint
}  // namespace vegam
