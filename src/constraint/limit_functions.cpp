#include <vegam/constraint/limit_functions.hpp>

#include "bounds_helpers.hpp"

#include <cmath>
#include <stdexcept>

namespace vegam {
namespace constraint {

namespace {

Vector scaleVector(const Vector& v, value_type scale) {
  Vector out(v.size());
  for (Eigen::Index j = 0; j < v.size(); ++j) {
    out[j] = std::isfinite(v[j]) ? scale * v[j] : v[j];
    if (out[j] == 0) out[j] = 0;
  }
  return out;
}

}  // namespace

BoundsLimitFn symmetricLimits(VectorLimitFn limitFn) {
  if (!limitFn) throw std::invalid_argument("symmetricLimits: limit function must not be null.");
  return [fn = std::move(limitFn)](value_type s) -> std::pair<Vector, Vector> {
    Vector upper = fn(s);
    if (upper.hasNaN() || (upper.array() < 0).any())
      throw std::invalid_argument(
          "symmetricLimits: symmetric limit must be non-negative and not NaN.");
    Vector lower = -upper;
    normalizeSignedZero(lower);
    normalizeSignedZero(upper);
    return {std::move(lower), std::move(upper)};
  };
}

ScalarLimitFn scaledLimit(value_type nominal, ScalarLimitFn scale) {
  if (!(nominal >= 0))
    throw std::invalid_argument("scaledLimit: nominal limit must be non-negative.");
  if (!scale) throw std::invalid_argument("scaledLimit: scale function must not be null.");
  return [nominal, fn = std::move(scale)](value_type s) {
    const value_type factor = fn(s);
    if (!std::isfinite(factor) || factor < 0)
      throw std::invalid_argument("scaledLimit: scale factor must be finite and non-negative.");
    return std::isfinite(nominal) ? factor * nominal : nominal;
  };
}

BoundsLimitFn scaledLimits(const Vector& lower, const Vector& upper, ScalarLimitFn scaleFn) {
  if (lower.size() == 0 || lower.size() != upper.size())
    throw std::invalid_argument(
        "scaledLimits: lower and upper limits must be non-empty and of equal size.");
  checkOrderedLimits(lower, upper, lower.size(), "scaled");
  if (!scaleFn) throw std::invalid_argument("scaledLimits: scale function must not be null.");
  return [lower, upper, fn = std::move(scaleFn)](value_type s) -> std::pair<Vector, Vector> {
    const value_type scale = fn(s);
    if (!std::isfinite(scale) || scale < 0)
      throw std::invalid_argument("scaledLimits: scale factor must be finite and non-negative.");
    return {scaleVector(lower, scale), scaleVector(upper, scale)};
  };
}

Limits::Limits(const Vector& lower, const Vector& upper)
    : m_size(lower.size()), m_lower(lower), m_upper(upper) {
  if (upper.size() != lower.size())
    throw std::invalid_argument("Limits: lower and upper limits must have the same size.");
}

Limits::Limits(Eigen::Index size, BoundsLimitFn limitFn)
    : m_size(size), m_limitFn(std::move(limitFn)) {
  if (size <= 0) throw std::invalid_argument("Limits: the number of components must be positive.");
  if (!m_limitFn) throw std::invalid_argument("Limits: limit function must not be null.");
}

Limits Limits::symmetric(const Eigen::Ref<const Matrix>& limit) {
  if (limit.cols() != 1) throw std::invalid_argument("Limits: a symmetric limit must be a vector.");
  const Vector upper = limit.col(0);
  if (upper.hasNaN() || (upper.array() < 0).any())
    throw std::invalid_argument("Limits: symmetric limit must be non-negative and not NaN.");
  return Limits(-upper, upper);
}

const Vector& Limits::lower() const {
  static const Vector kEmpty;
  return varies() ? kEmpty : m_lower;
}

const Vector& Limits::upper() const {
  static const Vector kEmpty;
  return varies() ? kEmpty : m_upper;
}

Limits Limits::scaled(ScalarLimitFn scaleFn) const {
  if (varies()) throw std::invalid_argument("Limits: only constant limits can be scaled.");
  if (m_lower.size() == 0 || m_lower.size() != m_upper.size())
    throw std::invalid_argument(
        "scaledLimits: lower and upper limits must be non-empty and of equal size.");
  checkOrderedLimits(m_lower, m_upper, m_lower.size(), "scaled");
  if (!scaleFn) throw std::invalid_argument("scaledLimits: scale function must not be null.");
  Limits out(m_lower, m_upper);
  out.m_scaleFn = scaleFn;
  out.m_limitFn = scaledLimits(m_lower, m_upper, std::move(scaleFn));
  return out;
}

}  // namespace constraint
}  // namespace vegam
