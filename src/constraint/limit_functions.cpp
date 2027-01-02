#include <vegam/constraint/limit_functions.hpp>

#include "bounds_helpers.hpp"

#include <algorithm>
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

void validateScalePoints(const Vector& positions, const Vector& factors) {
  if (positions.size() == 0)
    throw std::invalid_argument("piecewiseLinearScale: at least one point is required.");
  if (positions.size() != factors.size())
    throw std::invalid_argument(
        "piecewiseLinearScale: positions and factors must have the same length.");
  for (Eigen::Index i = 0; i < positions.size(); ++i) {
    if (!std::isfinite(positions[i]))
      throw std::invalid_argument("piecewiseLinearScale: positions must be finite.");
    if (i > 0 && !(positions[i] >= positions[i - 1]))
      throw std::invalid_argument("piecewiseLinearScale: positions must be non-decreasing.");
    if (!std::isfinite(factors[i]) || factors[i] < 0)
      throw std::invalid_argument(
          "piecewiseLinearScale: scale factors must be finite and non-negative.");
  }
}

inline value_type evalPiecewiseLinearAt(const value_type* kp, const value_type* kv, Eigen::Index nk,
                                        value_type x) {
  if (std::isnan(x))
    throw std::invalid_argument("piecewiseLinearScale: path position must not be NaN.");
  if (x <= kp[0]) return kv[0];
  if (x >= kp[nk - 1]) return kv[nk - 1];
  const value_type* it = std::upper_bound(kp, kp + nk, x);
  const Eigen::Index i = static_cast<Eigen::Index>(it - kp);
  const value_type s0 = kp[i - 1], s1 = kp[i];
  if (s1 <= s0) return kv[i];
  const value_type ds = s1 - s0;
  const value_type w =
      std::isfinite(ds) ? (x - s0) / ds : (0.5 * x - 0.5 * s0) / (0.5 * s1 - 0.5 * s0);
  return (1 - w) * kv[i - 1] + w * kv[i];
}

}  // namespace

ScalarLimitFn piecewiseLinearScale(const Vector& positions, const Vector& factors) {
  validateScalePoints(positions, factors);
  return [kp = positions, kv = factors](value_type s) {
    return evalPiecewiseLinearAt(kp.data(), kv.data(), kp.size(), s);
  };
}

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

ScalarLimitFn scaledLimit(value_type nominal, const Vector& positions, const Vector& factors) {
  return scaledLimit(nominal, piecewiseLinearScale(positions, factors));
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
  if (lower.size() == 0 || upper.size() != lower.size())
    throw std::invalid_argument("Limits: lower and upper limits must be non-empty and equal size.");
  checkOrderedLimits(m_lower, m_upper, m_size, "Limits");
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

Limits Limits::scaled(const Vector& positions, const Vector& factors) const {
  if (varies()) throw std::invalid_argument("Limits: only constant limits can be scaled.");
  validateScalePoints(positions, factors);
  Limits out = scaled(piecewiseLinearScale(positions, factors));
  out.m_scalePositions = positions;
  out.m_scaleFactors = factors;
  return out;
}

}  // namespace constraint
}  // namespace vegam
