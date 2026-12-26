#include <vegam/constraint/tool_acceleration.hpp>

#include <stdexcept>
#include <vegam/geometric_path.hpp>

#include "bounds_helpers.hpp"
#include "exact_type.hpp"
#include "path_derivative_cache.hpp"
#include "tool_axes.hpp"

namespace vegam {
namespace constraint {

ToolAcceleration::ToolAcceleration(Kinematics toolAcceleration, const Limits& limits, Axes axes)
    : ComponentwiseConstraint(limits, "tool acceleration", 2 * limits.size(), limits.size(),
                              !limits.varies(), false, false),
      m_toolAcceleration(std::move(toolAcceleration)),
      m_axes(std::move(axes)) {
  if (!m_toolAcceleration)
    throw std::invalid_argument("ToolAcceleration: no tool acceleration function.");
  checkToolAxes("ToolAcceleration", m_count, m_axes);
}

unsigned ToolAcceleration::requiredDerivatives() const {
  return detail::isExactType<ToolAcceleration>(*this) ? (kNeedQ | kNeedQd | kNeedQdd)
                                                      : kNeedAllDerivatives;
}

std::ostream& ToolAcceleration::print(std::ostream& os) const {
  os << "ToolAcceleration\n";
  LinearConstraint::print(os);
  printToolAxes(os, m_axes);
  if (hasVaryingLimits()) return os << "    Path-dependent component limits\n";
  return os << "    Lower acceleration limit: " << m_lower.transpose() << "\n"
            << "    Upper acceleration limit: " << m_upper.transpose() << "\n";
}

Vector ToolAcceleration::toolAcceleration(const Vector& q, const Vector& qd,
                                          const Vector& qdd) const {
  return selectToolAxes("ToolAcceleration", m_toolAcceleration(q, qd, qdd), m_axes, m_count);
}

void ToolAcceleration::computeParamsImpl(const GeometricPath& path, const Vector& gridpoints,
                                         Vectors& a, Vectors& b, Vectors& c, Matrices& F,
                                         Vectors& g, Bounds&, Bounds&) const {
  const detail::PathDerivativeCache local(path, gridpoints);
  const detail::PathDerivativeCache& pathData = detail::activePathDerivatives(local);
  const Eigen::Index n = m_count;
  fillBoxConstraintMatrix(F[0], n);
  if (!hasVaryingLimits()) g[0] << m_upper, -m_lower;

  const Vectors& qs = pathData.eval(0);
  const Vectors& dqs = pathData.eval(1);
  const Vectors& ddqs = pathData.eval(2);
  const Vector zero = Vector::Zero(path.dof());
  Vector lo, hi;
  if (hasVaryingLimits()) {
    lo.resize(n);
    hi.resize(n);
  }
  for (std::size_t i = 0; i < qs.size(); ++i) {
    if (hasVaryingLimits()) {
      limitsInto(gridpoints[i], lo, hi);
      if (i > 0) F[i] = F[0];
      g[i] << hi, -lo;
    }
    c[i] = toolAcceleration(qs[i], zero, zero);
    a[i] = toolAcceleration(qs[i], zero, dqs[i]) - c[i];
    b[i] = toolAcceleration(qs[i], dqs[i], ddqs[i]) - c[i];
  }
}

}  // namespace constraint
}  // namespace vegam
