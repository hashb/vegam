#ifndef VEGAM_DETAIL_POLY_EXTREMA_HPP
#define VEGAM_DETAIL_POLY_EXTREMA_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>
#include <vector>
#include <vegam/vegam.hpp>

namespace vegam::detail {

// Horner evaluation of polynomial coefficients `a` (length `n`, highest power first) at `t`.
inline value_type evaluatePolynomial(const value_type* a, std::size_t n, value_type t) {
  value_type v = a[0];
  for (std::size_t i = 1; i < n; ++i) v = v * t + a[i];
  return v;
}

inline value_type evaluatePolynomial(const std::vector<value_type>& a, value_type t) {
  return evaluatePolynomial(a.data(), a.size(), t);
}

// The positive scale factor keeps successive derivatives from growing factorially.
inline std::vector<value_type> scaledDerivative(const std::vector<value_type>& a) {
  const std::size_t degree = a.size() - 1;
  std::vector<value_type> derivative(degree);
  for (std::size_t i = 0; i < degree; ++i) derivative[i] = a[i] * (value_type(degree - i) / degree);
  return derivative;
}

// Interior roots that separate intervals of constant sign. Each root can be
// bracketed on a monotone interval delimited by a turning point of this polynomial.
inline std::vector<value_type> crossingRoots(const std::vector<value_type>& a) {
  if (a.size() <= 1) return {};
  if (a.size() == 2) {
    if (a[0] == 0) return {};
    const value_type t = -a[1] / a[0];
    return t > 0 && t < 1 ? std::vector<value_type>{t} : std::vector<value_type>{};
  }
  auto ends = crossingRoots(scaledDerivative(a));
  ends.push_back(1);
  std::vector<value_type> roots;
  value_type left = 0, fLeft = a.back();
  for (value_type right : ends) {
    const value_type fRight = evaluatePolynomial(a, right);
    if (fLeft != 0 && fRight != 0 && (fLeft < 0) != (fRight < 0)) {
      value_type lo = left, hi = right;
      for (int i = 0; i < 64; ++i) {
        const value_type mid = lo + 0.5 * (hi - lo);
        if (mid == lo || mid == hi) break;
        const value_type f = evaluatePolynomial(a, mid);
        if (f == 0) {
          lo = hi = mid;
          break;
        }
        if ((f < 0) == (fLeft < 0))
          lo = mid;
        else
          hi = mid;
      }
      roots.push_back(lo + 0.5 * (hi - lo));
    } else if (fRight == 0 && right < 1) {
      roots.push_back(right);
    }
    left = right;
    fLeft = fRight;
  }
  return roots;
}

// Scale stripped coefficients [first..deg] from [0, h] to [0, 1] without computing 0 * inf.
inline bool scaleToUnit(const Eigen::Ref<const Vector>& col, Eigen::Index first, Eigen::Index deg,
                        value_type h, value_type* out) {
  const Eigen::Index effDeg = deg - first;
  value_type hpow = 1;
  bool allFinite = true;
  for (Eigen::Index j = 0; j <= effDeg; ++j) {
    const value_type c = col[deg - j];
    const value_type scaled = (c == 0) ? value_type(0) : c * hpow;
    out[static_cast<std::size_t>(effDeg - j)] = scaled;
    if (!std::isfinite(scaled)) allFinite = false;
    if (j < effDeg) hpow *= h;
  }
  return allFinite;
}

// Range of a polynomial column (highest power first) over [0, h].
inline std::pair<value_type, value_type> polyExtrema(const Eigen::Ref<const Vector>& col,
                                                     value_type h) {
  const Eigen::Index deg = col.size() - 1;
  Eigen::Index first = 0;
  while (first < deg && col[first] == 0) ++first;
  const Eigen::Index effDeg = deg - first;
  if (effDeg == 0) return {col[deg], col[deg]};

  // Normalize to t in [0, 1] to avoid roots in very different scales when the
  // sampling grid is nonuniform.
  auto checkRange = [&](const value_type* a, std::size_t n, auto&& addInterior) {
    value_type mn = a[n - 1], mx = mn;
    auto check = [&](value_type t) {
      if (t >= 0 && t <= 1) {
        const value_type v = evaluatePolynomial(a, n, t);
        if (std::isnan(v)) {
          mn = mx = v;
        } else {
          mn = std::min(mn, v);
          mx = std::max(mx, v);
        }
      }
    };
    check(1);
    addInterior(check);
    return std::pair<value_type, value_type>{mn, mx};
  };

  auto fallbackEndpoints = [&]() -> std::pair<value_type, value_type> {
    value_type v0 = col[deg];
    value_type v1 = col[first];
    for (Eigen::Index k = first + 1; k <= deg; ++k) v1 = v1 * h + col[k];
    if (std::isnan(v0) || std::isnan(v1)) {
      const value_type nan = std::isnan(v0) ? v0 : v1;
      return {nan, nan};
    }
    return {std::min(v0, v1), std::max(v0, v1)};
  };

  if (effDeg <= 3) {
    std::array<value_type, 4> buf{};
    const std::size_t n = static_cast<std::size_t>(effDeg) + 1;
    if (!scaleToUnit(col, first, deg, h, buf.data())) return fallbackEndpoints();
    return checkRange(buf.data(), n, [&](auto&& check) {
      if (effDeg <= 1) return;
      const value_type c3 = effDeg == 3 ? buf[0] : 0;
      const value_type c2 = effDeg == 3 ? buf[1] : buf[0];
      const value_type c1 = effDeg == 3 ? buf[2] : buf[1];
      const value_type scale = std::max({std::abs(3 * c3), std::abs(2 * c2), std::abs(c1)});
      if (scale == 0) return;
      const value_type A = 3 * c3 / scale, B = 2 * c2 / scale, C = c1 / scale;
      if (A == 0) {
        if (B != 0) check(-C / B);
      } else {
        const value_type disc = B * B - 4 * A * C;
        if (disc >= 0) {
          const value_type q = -0.5 * (B + std::copysign(std::sqrt(disc), B));
          check(q / A);
          if (q != 0) check(C / q);
        }
      }
    });
  }

  std::vector<value_type> a(static_cast<std::size_t>(effDeg) + 1);
  if (!scaleToUnit(col, first, deg, h, a.data())) return fallbackEndpoints();
  return checkRange(a.data(), a.size(), [&](auto&& check) {
    for (value_type t : crossingRoots(scaledDerivative(a))) check(t);
  });
}

}  // namespace vegam::detail

#endif
