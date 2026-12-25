#include <algorithm>
#include <cmath>
#include <vegam/constraint/componentwise.hpp>
#include <stdexcept>
#include <string>

#include "batch_scale.hpp"
#include "bounds_helpers.hpp"
#include "limit_ratios.hpp"
#include "third_order_decomp.hpp"

namespace vegam::constraint {

namespace {

inline value_type evalScalePointsCursor(const value_type* kp, const value_type* kv, Eigen::Index nk,
                                        value_type x, value_type prevX, Eigen::Index& idx) {
  if (std::isnan(x))
    throw std::invalid_argument("piecewiseLinearScale: path position must not be NaN.");
  if (x <= kp[0]) {
    idx = 0;
    return kv[0];
  }
  if (x >= kp[nk - 1]) {
    idx = nk;
    return kv[nk - 1];
  }
  if (x >= prevX) {
    while (idx < nk && kp[idx] <= x) ++idx;
  } else {
    idx = static_cast<Eigen::Index>(std::upper_bound(kp, kp + nk, x) - kp);
  }
  const value_type s0 = kp[idx - 1], s1 = kp[idx];
  if (s1 <= s0 || kv[idx - 1] == kv[idx]) return kv[idx];
  const value_type ds = s1 - s0;
  const value_type w =
      std::isfinite(ds) ? (x - s0) / ds : (0.5 * x - 0.5 * s0) / (0.5 * s1 - 0.5 * s0);
  return (1 - w) * kv[idx - 1] + w * kv[idx];
}

}  // namespace

ComponentwiseConstraint::ComponentwiseConstraint(const Limits& limits, const char* quantity,
                                                 Eigen::Index k, Eigen::Index m, bool constantF,
                                                 bool uBound, bool xBound)
    : LinearConstraint(k, m, constantF, uBound, xBound),
      m_count(limits.size()),
      m_limitFn(limits.isScaled() ? BoundsLimitFn() : limits.function()),
      m_scaleFn(limits.scaleFunction()),
      m_scalePositions(limits.scalePositions()),
      m_scaleFactors(limits.scaleFactors()),
      m_batchScaleFn(detail::LimitsAccess::batchScale(limits)),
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
  if (m_scalePositions.size() > 0) {
    Eigen::Index idx = 0;
    return evalScalePointsCursor(m_scalePositions.data(), m_scaleFactors.data(),
                                 m_scalePositions.size(), s, infty, idx);
  }
  const value_type scale = m_scaleFn(s);
  if (!std::isfinite(scale) || scale < 0)
    throw std::invalid_argument("scaledLimits: scale factor must be finite and non-negative.");
  return scale;
}

void ComponentwiseConstraint::evalScales(const Eigen::Ref<const Vector>& s, Vector& scales) const {
  if (!isScaled()) throw std::logic_error("evalScales: constraint does not have scaled limits.");
  const Eigen::Index n = s.size();
  scales.resize(n);
  if (n == 0) return;
  if (m_scalePositions.size() > 0) {
    const value_type* kp = m_scalePositions.data();
    const value_type* kv = m_scaleFactors.data();
    const Eigen::Index nk = m_scalePositions.size();
    Eigen::Index idx = 0;
    value_type prevX = infty;
    for (Eigen::Index i = 0; i < n; ++i) {
      const value_type x = s[i];
      scales[i] = evalScalePointsCursor(kp, kv, nk, x, prevX, idx);
      prevX = x;
    }
    return;
  }
  if (m_batchScaleFn) {
    m_batchScaleFn(s, scales);
    if (scales.size() != n)
      throw std::invalid_argument("scaledLimits: batch scale callback returned wrong length.");
    for (Eigen::Index i = 0; i < n; ++i)
      if (!std::isfinite(scales[i]) || scales[i] < 0)
        throw std::invalid_argument("scaledLimits: scale factor must be finite and non-negative.");
    return;
  }
  for (Eigen::Index i = 0; i < n; ++i) scales[i] = scaleAt(s[i]);
}

void ComponentwiseConstraint::writeScaledBounds(value_type scale, Eigen::Ref<Vector> lower,
                                                Eigen::Ref<Vector> upper) const {
  if (m_limitFn)
    throw std::logic_error(
        "writeScaledBounds: constraint uses general varying limits, not scaled base limits.");
  if (lower.size() != m_count || upper.size() != m_count)
    throw std::invalid_argument("writeScaledBounds: output buffers must have size " +
                                std::to_string(m_count) + ".");
  if (!std::isfinite(scale) || scale < 0)
    throw std::invalid_argument("writeScaledBounds: scale factor must be finite and non-negative.");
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
  auto evalFastCols = [&](Eigen::Index i0, Eigen::Index i1, const value_type* invL,
                          const value_type* invU, Eigen::Index m) {
    for (Eigen::Index i = i0; i < i1; ++i) {
      const value_type* vcol = values.col(i).data();
      value_type* rcol = ratios.col(i).data();
      for (Eigen::Index j = 0; j < m; ++j) {
        const value_type v = vcol[j];
        rcol[j] = v > 0 ? v * invU[j] : (v < 0 ? v * invL[j] : v);
      }
    }
  };
  if (m_scaleFn) {
    const Eigen::Index m = m_count;
    if (values.rows() != m)
      throw std::invalid_argument("Limit ratios: value and bounds must have the same size.");
    const bool fastRecip = m_invLower.size() != 0;
    const value_type* invL = fastRecip ? m_invLower.data() : nullptr;
    const value_type* invU = fastRecip ? m_invUpper.data() : nullptr;
    Vector loBuf, hiBuf, sInvL, sInvU;
    value_type prevScale = -1;
    bool prevScaledOk = false;
    auto prepScale = [&](value_type scale) {
      if (scale == prevScale) return prevScaledOk;
      prevScale = scale;
      prevScaledOk = false;
      if (!fastRecip || !(scale > 0)) return false;
      const value_type invScale = 1.0 / scale;
      if (!std::isfinite(invScale)) return false;
      if (sInvL.size() != m) {
        sInvL.resize(m);
        sInvU.resize(m);
      }
      for (Eigen::Index j = 0; j < m; ++j) {
        sInvL[j] = invL[j] * invScale;
        sInvU[j] = invU[j] * invScale;
        if ((std::isfinite(invL[j]) && !std::isfinite(sInvL[j])) ||
            (std::isfinite(invU[j]) && !std::isfinite(sInvU[j])))
          return false;
      }
      prevScaledOk = true;
      return true;
    };
    auto evalSample = [&](Eigen::Index i, value_type scale) {
      if (prepScale(scale)) {
        evalFastCols(i, i + 1, sInvL.data(), sInvU.data(), m);
        return;
      }
      if (loBuf.size() != m) {
        loBuf.resize(m);
        hiBuf.resize(m);
      }
      writeScaledBounds(scale, loBuf, hiBuf);
      boxRatios(values.col(i), loBuf, hiBuf, limitsExcludeZero(loBuf, hiBuf), ratios.col(i));
    };
    if (m_scalePositions.size() > 0) {
      const value_type* kp = m_scalePositions.data();
      const value_type* kv = m_scaleFactors.data();
      const Eigen::Index nk = m_scalePositions.size();
      Eigen::Index idx = 0;
      value_type prevX = infty;
      for (Eigen::Index i = 0; i < n;) {
        const value_type x = s[i];
        const value_type scale = evalScalePointsCursor(kp, kv, nk, x, prevX, idx);
        prevX = x;
        // Run-length fast path when consecutive samples stay inside a constant scale piece.
        if (idx > 0 && idx < nk && kv[idx - 1] == kv[idx] && prepScale(scale)) {
          const value_type lo = kp[idx - 1], hi = kp[idx];
          Eigen::Index j = i + 1;
          if (lo == kp[0] && kv[0] != scale) {
            while (j < n && s[j] > lo && s[j] < hi) ++j;
          } else {
            while (j < n && s[j] >= lo && s[j] < hi) ++j;
          }
          evalFastCols(i, j, sInvL.data(), sInvU.data(), m);
          prevX = s[j - 1];
          i = j;
          continue;
        }
        evalSample(i++, scale);
      }
    } else if (m_batchScaleFn) {
      Vector scales;
      evalScales(s, scales);
      for (Eigen::Index i = 0; i < n; ++i) evalSample(i, scales[i]);
    } else {
      for (Eigen::Index i = 0; i < n; ++i) evalSample(i, scaleAt(s[i]));
    }
    return;
  }
  if (!m_limitFn) {
    if (m_invLower.size() != 0 && values.rows() == m_count) {
      evalFastCols(0, n, m_invLower.data(), m_invUpper.data(), m_count);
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
  const bool hasQ = q.rows() > 0;
  const bool hasQd = qd.rows() > 0;
  const bool hasQdd = qdd.rows() > 0;
  const bool hasQddd = qddd.rows() > 0;
  for (Eigen::Index i = 0; i < n; ++i) {
    if (hasQ) qi = q.col(i);
    if (hasQd) qdi = qd.col(i);
    if (hasQdd) qddi = qdd.col(i);
    if (hasQddd) qdddi = qddd.col(i);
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
