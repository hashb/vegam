#include <cmath>
#include <vegam/constraint/componentwise.hpp>
#include <stdexcept>
#include <string>

#include "bounds_helpers.hpp"
#include "limit_ratios.hpp"
#include "third_order_decomp.hpp"

namespace vegam::constraint {

ComponentwiseConstraint::ComponentwiseConstraint(const Limits& limits, const char* quantity,
                                                 Eigen::Index k, Eigen::Index m, bool constantF,
                                                 bool uBound, bool xBound)
    : LinearConstraint(k, m, constantF, uBound, xBound),
      m_count(limits.size()),
      m_limitFn(limits.isScaled() ? BoundsLimitFn() : limits.function()),
      m_scaleFn(limits.scaleFunction()),
      m_quantity(quantity) {
  if (m_limitFn) return;
  m_lower = limits.baseLower();
  m_upper = limits.baseUpper();
  if (m_count == 0)
    throw std::invalid_argument(std::string(quantity) + " limits must not be empty.");
  checkOrderedLimits(m_lower, m_upper, -1, quantity);
  normalizeSignedZero(m_lower);
  normalizeSignedZero(m_upper);
  m_excludeZero = limitsExcludeZero(m_lower, m_upper);
  if (!m_excludeZero) {
    // A subnormal bound can have an infinite reciprocal even when the ratio
    // is finite. Leave the cache empty to use direct division for this box.
    for (Eigen::Index j = 0; j < m_count; ++j)
      if (std::fpclassify(m_lower[j]) == FP_SUBNORMAL ||
          std::fpclassify(m_upper[j]) == FP_SUBNORMAL)
        return;
    m_invLower.resize(m_count);
    m_invUpper.resize(m_count);
    for (Eigen::Index j = 0; j < m_count; ++j) {
      m_invLower[j] = m_lower[j] < 0 ? 1.0 / m_lower[j] : -infty;
      m_invUpper[j] = m_upper[j] > 0 ? 1.0 / m_upper[j] : infty;
    }
  }
}

value_type ComponentwiseConstraint::scaleAt(value_type s) const {
  const value_type scale = m_scaleFn(s);
  if (!std::isfinite(scale) || scale < 0)
    throw std::invalid_argument("scaledLimits: scale factor must be finite and non-negative.");
  return scale;
}

void ComponentwiseConstraint::writeScaledBounds(value_type scale, Eigen::Ref<Vector> lower,
                                                Eigen::Ref<Vector> upper) const {
  for (Eigen::Index j = 0; j < m_count; ++j) {
    lower[j] = std::isfinite(m_lower[j]) ? scale * m_lower[j] : m_lower[j];
    if (lower[j] == 0) lower[j] = 0;
    upper[j] = std::isfinite(m_upper[j]) ? scale * m_upper[j] : m_upper[j];
    if (upper[j] == 0) upper[j] = 0;
  }
}

void ComponentwiseConstraint::limitsInto(value_type s, Eigen::Ref<Vector> lower,
                                         Eigen::Ref<Vector> upper) const {
  if (lower.size() != m_count || upper.size() != m_count)
    throw std::invalid_argument("limitsInto: output buffers must have size " +
                                std::to_string(m_count) + ".");
  if (m_scaleFn) {
    writeScaledBounds(scaleAt(s), lower, upper);
    return;
  }
  if (!m_limitFn) {
    lower = m_lower;
    upper = m_upper;
    return;
  }
  auto bounds = m_limitFn(s);
  checkOrderedLimits(bounds.first, bounds.second, m_count, m_quantity);
  lower = bounds.first;
  upper = bounds.second;
}

std::pair<Vector, Vector> ComponentwiseConstraint::limitsAt(value_type s) const {
  if (m_scaleFn) {
    Vector lo(m_count), hi(m_count);
    writeScaledBounds(scaleAt(s), lo, hi);
    return {std::move(lo), std::move(hi)};
  }
  if (!m_limitFn) return {m_lower, m_upper};
  auto bounds = m_limitFn(s);
  checkOrderedLimits(bounds.first, bounds.second, m_count, m_quantity);
  return bounds;
}

void ComponentwiseConstraint::ratiosOf(const Eigen::Ref<const Vector>& s,
                                       const Eigen::Ref<const Matrix>& values,
                                       Matrix& ratios) const {
  const Eigen::Index n = s.size();
  if (values.cols() != n)
    throw std::invalid_argument("Limit ratios: sample counts of s and the values must match.");
  ratios.resize(values.rows(), n);
  if (m_scaleFn) {
    const Eigen::Index m = m_count;
    if (values.rows() != m)
      throw std::invalid_argument("Limit ratios: value and bounds must have the same size.");
    const bool fastRecip = m_invLower.size() != 0;
    const value_type* invL = fastRecip ? m_invLower.data() : nullptr;
    const value_type* invU = fastRecip ? m_invUpper.data() : nullptr;
    Vector loBuf, hiBuf;
    for (Eigen::Index i = 0; i < n; ++i) {
      const value_type scale = scaleAt(s[i]);
      if (fastRecip && scale > 0) {
        const value_type invScale = 1.0 / scale;
        if (std::isfinite(invScale)) {
          const value_type* vcol = values.col(i).data();
          value_type* rcol = ratios.col(i).data();
          for (Eigen::Index j = 0; j < m; ++j) {
            const value_type v = vcol[j];
            rcol[j] = v > 0 ? (v * invU[j]) * invScale : (v < 0 ? (v * invL[j]) * invScale : v);
          }
          continue;
        }
      }
      if (loBuf.size() != m) {
        loBuf.resize(m);
        hiBuf.resize(m);
      }
      writeScaledBounds(scale, loBuf, hiBuf);
      boxRatios(values.col(i), loBuf, hiBuf, limitsExcludeZero(loBuf, hiBuf), ratios.col(i));
    }
    return;
  }
  if (!m_limitFn) {
    if (m_invLower.size() != 0 && values.rows() == m_count) {
      const value_type* invL = m_invLower.data();
      const value_type* invU = m_invUpper.data();
      const Eigen::Index m = m_count;
      for (Eigen::Index i = 0; i < n; ++i) {
        const value_type* vcol = values.col(i).data();
        value_type* rcol = ratios.col(i).data();
        for (Eigen::Index j = 0; j < m; ++j) {
          const value_type v = vcol[j];
          rcol[j] = v > 0 ? v * invU[j] : (v < 0 ? v * invL[j] : v);
        }
      }
      return;
    }
    for (Eigen::Index i = 0; i < n; ++i)
      boxRatios(values.col(i), m_lower, m_upper, m_excludeZero, ratios.col(i));
    return;
  }
  for (Eigen::Index i = 0; i < n; ++i) {
    const auto [lo, hi] = limitsAt(s[i]);
    boxRatios(values.col(i), lo, hi, limitsExcludeZero(lo, hi), ratios.col(i));
  }
}

void ComponentwiseConstraint::limitRatios(const Eigen::Ref<const Vector>& s,
                                          const Eigen::Ref<const Matrix>& q,
                                          const Eigen::Ref<const Matrix>& qd,
                                          const Eigen::Ref<const Matrix>& qdd,
                                          const Eigen::Ref<const Matrix>& qddd,
                                          Matrix& ratios) const {
  const Eigen::Index n = s.size();
  detail::checkSampleCounts(n, q, qd, qdd, qddd);
  Matrix values(m_count, n);
  Vector qi, qdi, qddi, qdddi;
  for (Eigen::Index i = 0; i < n; ++i) {
    qi = q.col(i);
    qdi = qd.col(i);
    qddi = qdd.col(i);
    qdddi = qddd.col(i);
    const Vector value = boundedValue(qi, qdi, qddi, qdddi);
    if (value.size() != m_count)
      throw std::invalid_argument("Limit ratios: value and bounds must have the same size.");
    values.col(i) = value;
  }
  ratiosOf(s, values, ratios);
}

void ThirdOrderComponentwiseConstraint::fillRows(const Vector& lower, const Vector& upper,
                                                 const Vector& q, const Vector& dq,
                                                 const Vector& ddq, const Vector& dddq, Vector& Fa,
                                                 Vector& Fb, Vector& Fc, Vector& Fe, Vector& Fd,
                                                 Vector& G) const {
  Vector A, B, C, E, D;
  decomposeThirdOrder(
      "Third-order constraint",
      [this](const Vector& x, const Vector& xd, const Vector& xdd, const Vector& xddd) {
        return boundedValue(x, xd, xdd, xddd);
      },
      q, dq, ddq, dddq, A, B, C, E, D);
  auto signedRows = [](const Vector& v, Vector& rows) {
    rows.resize(2 * v.size());
    rows << v, -v;
  };
  signedRows(A, Fa);
  signedRows(B, Fb);
  signedRows(C, Fc);
  signedRows(E, Fe);
  signedRows(D, Fd);
  G.resize(2 * m_count);
  G << upper, -lower;
}

void ThirdOrderComponentwiseConstraint::computeThirdOrderParams(value_type s, const Vector& q,
                                                                const Vector& dq, const Vector& ddq,
                                                                const Vector& dddq, Vector& Fa,
                                                                Vector& Fb, Vector& Fc, Vector& Fe,
                                                                Vector& Fd, Vector& G) const {
  if (!hasVaryingLimits())
    return fillRows(m_lower, m_upper, q, dq, ddq, dddq, Fa, Fb, Fc, Fe, Fd, G);
  Vector lo(m_count), hi(m_count);
  limitsInto(s, lo, hi);
  fillRows(lo, hi, q, dq, ddq, dddq, Fa, Fb, Fc, Fe, Fd, G);
}

}  // namespace vegam::constraint
