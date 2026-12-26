#include <vegam/constraint/tool_acceleration_norm.hpp>

#include <cmath>
#include <stdexcept>
#include <vegam/geometric_path.hpp>

#include "exact_type.hpp"
#include "limit_ratios.hpp"
#include "norm_polytope.hpp"
#include "path_derivative_cache.hpp"
#include "tool_axes.hpp"

namespace vegam {
namespace constraint {

ToolAccelerationNorm::ToolAccelerationNorm(Kinematics toolAcceleration, value_type limit, Axes axes,
                                           int directions)
    : LinearConstraint(directions, 2, false, false, false),
      m_toolAcceleration(std::move(toolAcceleration)),
      m_limit(limit),
      m_axes(std::move(axes)) {
  if (!m_toolAcceleration)
    throw std::invalid_argument("ToolAccelerationNorm: no tool acceleration function.");
  checkToolNormLimit("ToolAccelerationNorm", "acceleration", m_limit, m_axes);
  if (directions < 4 || directions % 2 != 0)
    throw std::invalid_argument(
        "ToolAccelerationNorm: the number of directions must be even and at least 4.");
}

ToolAccelerationNorm::ToolAccelerationNorm(Kinematics toolAcceleration, ScalarLimitFn limitFn,
                                           Axes axes, int directions)
    : LinearConstraint(directions, 2, false, false, false),
      m_toolAcceleration(std::move(toolAcceleration)),
      m_limitFn(std::move(limitFn)),
      m_axes(std::move(axes)) {
  if (!m_toolAcceleration)
    throw std::invalid_argument("ToolAccelerationNorm: no tool acceleration function.");
  if (!m_limitFn)
    throw std::invalid_argument("ToolAccelerationNorm: no acceleration limit function.");
  checkToolNormLimit("ToolAccelerationNorm", "acceleration", 0.0, m_axes);
  if (directions < 4 || directions % 2 != 0)
    throw std::invalid_argument(
        "ToolAccelerationNorm: the number of directions must be even and at least 4.");
}

unsigned ToolAccelerationNorm::requiredDerivatives() const {
  return detail::isExactType<ToolAccelerationNorm>(*this) ? (kNeedQ | kNeedQd | kNeedQdd)
                                                          : kNeedAllDerivatives;
}

value_type ToolAccelerationNorm::limitAt(value_type s) const {
  if (!m_limitFn) return m_limit;
  const value_type lim = m_limitFn(s);
  if (!(lim >= 0))
    throw std::invalid_argument(
        "ToolAccelerationNorm: the acceleration limit must be a non-negative number.");
  return lim;
}

std::ostream& ToolAccelerationNorm::print(std::ostream& os) const {
  os << "ToolAccelerationNorm\n";
  LinearConstraint::print(os);
  printToolAxes(os, m_axes);
  if (m_limitFn)
    os << "    Acceleration limit: path-position-dependent\n";
  else
    os << "    Acceleration limit: " << m_limit << "\n";
  return os << "    Directions: " << directions() << "\n";
}

Vector ToolAccelerationNorm::toolAcceleration(const Vector& q, const Vector& qd,
                                              const Vector& qdd) const {
  return selectToolAxes("ToolAccelerationNorm", m_toolAcceleration(q, qd, qdd), m_axes, -1);
}

bool ToolAccelerationNorm::hasStaticPart(const GeometricPath& path,
                                         const Vector& gridpoints) const {
  const detail::PathDerivativeCache local(path, gridpoints);
  const Vectors& qs = detail::activePathDerivatives(local).eval(0);
  const Vector zero = Vector::Zero(path.dof());
  for (const Vector& q : qs)
    if (toolAcceleration(q, zero, zero).squaredNorm() > 0) return true;
  return false;
}

void ToolAccelerationNorm::computeParamsImpl(const GeometricPath& path, const Vector& gridpoints,
                                             Vectors& a, Vectors& b, Vectors& c, Matrices& F,
                                             Vectors& g, Bounds&, Bounds&) const {
  const detail::PathDerivativeCache local(path, gridpoints);
  const detail::PathDerivativeCache& pathData = detail::activePathDerivatives(local);
  const int K = directions();
  const Vectors& qs = pathData.eval(0);
  const Vectors& dqs = pathData.eval(1);
  const Vectors& ddqs = pathData.eval(2);
  const Vector zero = Vector::Zero(path.dof());
  // Orthonormal frame (e1, e2) in span(A, B), tracked continuously across gridpoints.
  const std::size_t n = qs.size();
  Vectors As(n), Bs(n), Cs(n), e1s(n), e2s(n);
  for (std::size_t i = 0; i < n; ++i) {
    Cs[i] = toolAcceleration(qs[i], zero, zero);
    As[i] = toolAcceleration(qs[i], zero, dqs[i]);
    Bs[i] = toolAcceleration(qs[i], dqs[i], ddqs[i]);
    // Both these differences and the frame shared by adjacent points
    // require the same component count, even with Eigen assertions disabled.
    const Eigen::Index m = Cs.front().size();
    if (Cs[i].size() != m || As[i].size() != m || Bs[i].size() != m)
      throw std::invalid_argument("ToolAccelerationNorm: kinematics output size changed.");
    As[i] -= Cs[i];
    Bs[i] -= Cs[i];
    const value_type eps = 1e-9 * std::max(As[i].norm(), Bs[i].norm());
    Vector e1 = unitOrthogonal(As[i], Vector(), eps);
    if (e1.size() == 0) e1 = unitOrthogonal(Bs[i], Vector(), eps);
    if (e1.size() == 0 && i > 0) e1 = e1s[i - 1];
    if (e1.size() == 0) e1 = Vector::Unit(As[i].size(), 0);
    if (i > 0 && e1.dot(e1s[i - 1]) < 0) e1 = -e1;
    e1s[i] = e1;
    e2s[i] = unitOrthogonal(Bs[i], e1, eps);
  }
  smoothFrameAxis(e1s, e2s);

  for (std::size_t i = 0; i < n; ++i) {
    const Vector &A = As[i], &B = Bs[i], &C = Cs[i], &e1 = e1s[i];
    const Vector e2 = e2s[i].size() > 0 ? e2s[i] : Vector::Zero(A.size()).eval();
    const value_type lim = limitAt(gridpoints[i]);
    a[i].setZero();
    b[i].setZero();
    c[i].setZero();
    F[i].setZero();
    if (!std::isfinite(lim)) {
      g[i].setConstant(infty);
      continue;
    }
    // In the coordinates (y1, y2) of the plane, the limit is the disk of
    // radius R = sqrt(limit^2 - |part of C normal to the plane|^2), as u and x
    // cannot change that part.
    const value_type c1 = e1.dot(C), c2 = e2.dot(C);
    const value_type R_sq = lim * lim - (C - c1 * e1 - c2 * e2).squaredNorm();
    if (R_sq < 0) {
      // The out-of-plane part of C alone exceeds the limit: an infeasible stage.
      g[i].setConstant(-1);
      continue;
    }
    forEachInscribed2DSide(K, R_sq, c2, [&](int k, value_type nx, value_type ny, value_type rhs) {
      F[i](k, 0) = nx;
      F[i](k, 1) = ny;
      g[i][k] = rhs;
    });
    a[i] << e1.dot(A), e2.dot(A);
    b[i] << e1.dot(B), e2.dot(B);
    c[i] << c1, c2;
  }
}

void ToolAccelerationNorm::limitRatios(const Eigen::Ref<const Vector>& s,
                                       const Eigen::Ref<const Matrix>& q,
                                       const Eigen::Ref<const Matrix>& qd,
                                       const Eigen::Ref<const Matrix>& qdd,
                                       const Eigen::Ref<const Matrix>& qddd, Matrix& ratios) const {
  const Eigen::Index n = s.size();
  detail::checkSampleCounts(n, q, qd, qdd, qddd);
  ratios.resize(1, n);
  Vector qi, qdi, qddi;
  for (Eigen::Index i = 0; i < n; ++i) {
    qi = q.col(i);
    qdi = qd.col(i);
    qddi = qdd.col(i);
    ratios(0, i) = normRatio(toolAcceleration(qi, qdi, qddi).norm(), limitAt(s[i]));
  }
}

}  // namespace constraint
}  // namespace vegam
