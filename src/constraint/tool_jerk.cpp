#include <vegam/constraint/tool_jerk.hpp>

#include <stdexcept>

#include "tool_axes.hpp"

namespace vegam {
namespace constraint {

ToolJerk::ToolJerk(Kinematics toolJerk, const Limits& limits, Axes axes)
    : ThirdOrderComponentwiseConstraint(limits, "tool jerk", 0, 0, true, false, false),
      m_toolJerk(std::move(toolJerk)),
      m_axes(std::move(axes)) {
  if (!m_toolJerk) throw std::invalid_argument("ToolJerk: no tool jerk function.");
  checkToolAxes("ToolJerk", m_count, m_axes);
}

std::ostream& ToolJerk::print(std::ostream& os) const {
  os << "ToolJerk\n";
  LinearConstraint::print(os);
  printToolAxes(os, m_axes);
  if (hasVaryingLimits()) return os << "    Path-dependent component limits\n";
  return os << "    Lower jerk limit: " << m_lower.transpose() << "\n"
            << "    Upper jerk limit: " << m_upper.transpose() << "\n";
}

Vector ToolJerk::toolJerk(const Vector& q, const Vector& qd, const Vector& qdd,
                          const Vector& qddd) const {
  return selectToolAxes("ToolJerk", m_toolJerk(q, qd, qdd, qddd), m_axes, m_count);
}

}  // namespace constraint
}  // namespace vegam
