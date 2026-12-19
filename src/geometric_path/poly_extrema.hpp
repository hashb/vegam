#ifndef VEGAM_DETAIL_POLY_EXTREMA_HPP
#define VEGAM_DETAIL_POLY_EXTREMA_HPP

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>
#include <vegam/vegam.hpp>

namespace vegam::detail {

// Horner evaluation of polynomial coefficients `a` (highest power first) at `t`.
inline value_type evaluatePolynomial(const std::vector<value_type>& a, value_type t) {
  value_type v = a.front();
  for (std::size_t i = 1; i < a.size(); ++i) v = v * t + a[i];
  return v;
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

// Range of a polynomial column (highest power first) over [0, h].
inline std::pair<value_type, value_type> polyExtrema(const Eigen::Ref<const Vector>& col,
                                                     value_type h) {
  const Eigen::Index rows = col.size();
  const Eigen::Index deg = rows - 1;
  // Normalize to t in [0, 1] to avoid roots in very different scales when the
  // sampling grid is nonuniform.
  std::vector<value_type> a(static_cast<std::size_t>(rows));
  value_type hpow = 1;
  for (Eigen::Index k = deg; k >= 0; --k) {
    a[static_cast<std::size_t>(k)] = col[k] * hpow;
    hpow *= h;
  }
  value_type mn = a.back(), mx = mn;
  auto check = [&](value_type t) {
    if (t >= 0 && t <= 1) {
      const value_type v = evaluatePolynomial(a, t);
      mn = std::min(mn, v);
      mx = std::max(mx, v);
    }
  };
  check(1);
  if (deg <= 1) return {mn, mx};
  if (deg <= 3) {
    const value_type c3 = deg == 3 ? a[0] : 0;
    const value_type c2 = deg == 3 ? a[1] : a[0];
    const value_type c1 = deg == 3 ? a[2] : a[1];
    const value_type scale = std::max({std::abs(3 * c3), std::abs(2 * c2), std::abs(c1)});
    if (scale == 0) return {mn, mx};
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
    return {mn, mx};
  }
  for (value_type t : crossingRoots(scaledDerivative(a))) check(t);
  return {mn, mx};
}

}  // namespace vegam::detail

#endif
