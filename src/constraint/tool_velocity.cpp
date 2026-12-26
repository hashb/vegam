#include <vegam/constraint/tool_velocity.hpp>

#include <stdexcept>

#include "exact_type.hpp"
#include "path_derivative_cache.hpp"
#include "tool_axes.hpp"

namespace vegam {
namespace constraint {

ToolVelocity::ToolVelocity(Kinematics toolVelocity, const Limits& limits, Axes axes)
    : ComponentwiseConstraint(limits, "tool velocity", 0, 0, true, false, true),
      m_toolVelocity(std::move(toolVelocity)),
      m_axes(std::move(axes)) {
  if (!m_toolVelocity) throw std::invalid_argument("ToolVelocity: no tool velocity function.");
  checkToolAxes("ToolVelocity", m_count, m_axes);
}

unsigned ToolVelocity::requiredDerivatives() const {
  return detail::isExactType<ToolVelocity>(*this) ? (kNeedQ | kNeedQd) : kNeedAllDerivatives;
}

std::ostream& ToolVelocity::print(std::ostream& os) const {
  os << "ToolVelocity\n";
  LinearConstraint::print(os);
  printToolAxes(os, m_axes);
  if (hasVaryingLimits()) return os << "    Path-dependent component limits\n";
  return os << "    Lower velocity limit: " << m_lower.transpose() << "\n"
            << "    Upper velocity limit: " << m_upper.transpose() << "\n";
}

Vector ToolVelocity::toolVelocity(const Vector& q, const Vector& qd) const {
  return selectToolAxes("ToolVelocity", m_toolVelocity(q, qd), m_axes, m_count);
}

void ToolVelocity::computeParamsImpl(const GeometricPath& path, const Vector& gridpoints, Vectors&,
                                     Vectors&, Vectors&, Matrices&, Vectors&, Bounds&,
                                     Bounds& xbound) const {
  const detail::PathDerivativeCache local(path, gridpoints);
  const detail::PathDerivativeCache& pathData = detail::activePathDerivatives(local);
  const Vectors& qs = pathData.eval(0);
  const Vectors& dqs = pathData.eval(1);
  Vector lo, hi;
  if (hasVaryingLimits()) {
    lo.resize(m_count);
    hi.resize(m_count);
  }
  for (std::size_t i = 0; i < qs.size(); ++i) {
    const Vector v = toolVelocity(qs[i], dqs[i]);
    if (hasVaryingLimits()) {
      limitsInto(gridpoints[i], lo, hi);
      xbound[i] = velocityBound(v, lo, hi);
    } else {
      xbound[i] = velocityBound(v, m_lower, m_upper);
    }
  }
}

}  // namespace constraint
}  // namespace vegam
