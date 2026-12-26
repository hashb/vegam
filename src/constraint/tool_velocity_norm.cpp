#include <vegam/constraint/tool_velocity_norm.hpp>

#include <stdexcept>

#include "exact_type.hpp"
#include "limit_ratios.hpp"
#include "path_derivative_cache.hpp"
#include "tool_axes.hpp"

namespace vegam {
namespace constraint {

ToolVelocityNorm::ToolVelocityNorm(Kinematics toolVelocity, value_type limit, Axes axes)
    : LinearConstraint(0, 0, true, false, true),
      m_toolVelocity(std::move(toolVelocity)),
      m_limit(limit),
      m_axes(std::move(axes)) {
  if (!m_toolVelocity) throw std::invalid_argument("ToolVelocityNorm: no tool velocity function.");
  checkToolNormLimit("ToolVelocityNorm", "speed", m_limit, m_axes);
}

ToolVelocityNorm::ToolVelocityNorm(Kinematics toolVelocity, ScalarLimitFn limitFn, Axes axes)
    : LinearConstraint(0, 0, true, false, true),
      m_toolVelocity(std::move(toolVelocity)),
      m_limitFn(std::move(limitFn)),
      m_axes(std::move(axes)) {
  if (!m_toolVelocity) throw std::invalid_argument("ToolVelocityNorm: no tool velocity function.");
  if (!m_limitFn) throw std::invalid_argument("ToolVelocityNorm: no speed limit function.");
  checkToolNormLimit("ToolVelocityNorm", "speed", 0.0, m_axes);
}

unsigned ToolVelocityNorm::requiredDerivatives() const {
  return detail::isExactType<ToolVelocityNorm>(*this) ? (kNeedQ | kNeedQd) : kNeedAllDerivatives;
}

value_type ToolVelocityNorm::limitAt(value_type s) const {
  if (!m_limitFn) return m_limit;
  const value_type lim = m_limitFn(s);
  if (!(lim >= 0))
    throw std::invalid_argument("ToolVelocityNorm: the speed limit must be a non-negative number.");
  return lim;
}

std::ostream& ToolVelocityNorm::print(std::ostream& os) const {
  os << "ToolVelocityNorm\n";
  LinearConstraint::print(os);
  printToolAxes(os, m_axes);
  if (m_limitFn) return os << "    Speed limit: path-position-dependent\n";
  return os << "    Speed limit: " << m_limit << "\n";
}

Vector ToolVelocityNorm::toolVelocity(const Vector& q, const Vector& qd) const {
  return selectToolAxes("ToolVelocityNorm", m_toolVelocity(q, qd), m_axes, -1);
}

void ToolVelocityNorm::computeParamsImpl(const GeometricPath& path, const Vector& gridpoints,
                                         Vectors&, Vectors&, Vectors&, Matrices&, Vectors&, Bounds&,
                                         Bounds& xbound) const {
  const detail::PathDerivativeCache local(path, gridpoints);
  const detail::PathDerivativeCache& pathData = detail::activePathDerivatives(local);
  const Vectors& qs = pathData.eval(0);
  const Vectors& dqs = pathData.eval(1);
  for (std::size_t i = 0; i < qs.size(); ++i) {
    const value_type lim = limitAt(gridpoints[i]);
    const value_type w = toolVelocity(qs[i], dqs[i]).norm();
    const value_type sdmax = w > 0 ? lim / w : infty;
    xbound[i] << 0, sdmax * sdmax;
  }
}

void ToolVelocityNorm::limitRatios(const Eigen::Ref<const Vector>& s,
                                   const Eigen::Ref<const Matrix>& q,
                                   const Eigen::Ref<const Matrix>& qd,
                                   const Eigen::Ref<const Matrix>& qdd,
                                   const Eigen::Ref<const Matrix>& qddd, Matrix& ratios) const {
  const Eigen::Index n = s.size();
  detail::checkSampleCounts(n, q, qd, qdd, qddd);
  ratios.resize(1, n);
  Vector qi, qdi;
  for (Eigen::Index i = 0; i < n; ++i) {
    qi = q.col(i);
    qdi = qd.col(i);
    ratios(0, i) = normRatio(toolVelocity(qi, qdi).norm(), limitAt(s[i]));
  }
}

}  // namespace constraint
}  // namespace vegam
