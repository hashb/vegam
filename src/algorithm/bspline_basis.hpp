// Clamped non-uniform cubic B-spline basis evaluation (values, 1st and 2nd derivatives)
// using Piegl & Tiller's Cox-de Boor Algorithm A2.3.
#ifndef VEGAM_SRC_ALGORITHM_BSPLINE_BASIS_HPP
#define VEGAM_SRC_ALGORITHM_BSPLINE_BASIS_HPP

#include <algorithm>
#include <array>
#include <stdexcept>
#include <vector>
#include <vegam/vegam.hpp>

namespace vegam {
namespace detail {

struct CubicBSplineSample {
  Eigen::Index span = 0;  // 0 <= span < M; supports controls span .. span + 3
  std::array<value_type, 4> b{};
  std::array<value_type, 4> db{};
  std::array<value_type, 4> ddb{};
};

class ClampedCubicBSpline {
 public:
  // Construct from strictly increasing distinct breakpoints t[0] < t[1] < ... < t[M] (M >= 1).
  void init(const Vector& breaks) {
    const Eigen::Index np = breaks.size();
    if (np < 2) throw std::invalid_argument("ClampedCubicBSpline: need at least 2 breakpoints.");
    m_spans = np - 1;
    m_numControls = m_spans + 3;
    m_breaks = breaks;
    // Full clamped knot vector of length M + 7: 4 copies of t[0], t[1..M-1], 4 copies of t[M].
    m_knots.resize(static_cast<std::size_t>(m_spans + 7));
    for (int k = 0; k < 4; ++k) m_knots[static_cast<std::size_t>(k)] = breaks[0];
    for (Eigen::Index k = 1; k < m_spans; ++k) m_knots[static_cast<std::size_t>(k + 3)] = breaks[k];
    for (int k = 0; k < 4; ++k)
      m_knots[static_cast<std::size_t>(m_spans + 3 + k)] = breaks[m_spans];
  }

  Eigen::Index numSpans() const { return m_spans; }
  Eigen::Index numControls() const { return m_numControls; }
  const Vector& breakpoints() const { return m_breaks; }

  // Greville abscissae: bar_xi[l] = (xi[l+1] + xi[l+2] + xi[l+3]) / 3, l = 0..L-1.
  value_type greville(Eigen::Index l) const {
    const std::size_t ul = static_cast<std::size_t>(l);
    return (m_knots[ul + 1] + m_knots[ul + 2] + m_knots[ul + 3]) / 3.0;
  }

  // Locate span index k in [0, M - 1] such that breaks[k] <= s <= breaks[k + 1].
  Eigen::Index findSpan(value_type s) const {
    if (s <= m_breaks[0]) return 0;
    if (s >= m_breaks[m_spans]) return m_spans - 1;
    const value_type* begin = m_breaks.data();
    const auto it = std::upper_bound(begin + 1, begin + m_spans, s);
    return static_cast<Eigen::Index>(it - begin) - 1;
  }

  // Evaluate B_{span+j}(s), B'_{span+j}(s), B''_{span+j}(s) for j = 0..3 at `s` inside `span`.
  CubicBSplineSample evalInSpan(Eigen::Index span, value_type s) const {
    constexpr int p = 3;
    constexpr int n = 2;
    const std::size_t i = static_cast<std::size_t>(span + p);  // knot index: U[i] <= s <= U[i+1]
    const value_type* U = m_knots.data();

    value_type ndu[p + 1][p + 1];
    value_type left[p + 1];
    value_type right[p + 1];
    ndu[0][0] = 1.0;
    for (int j = 1; j <= p; ++j) {
      left[j] = s - U[i + 1 - static_cast<std::size_t>(j)];
      right[j] = U[i + static_cast<std::size_t>(j)] - s;
      value_type saved = 0.0;
      for (int r = 0; r < j; ++r) {
        ndu[j][r] = right[r + 1] + left[j - r];
        const value_type temp = ndu[r][j - 1] / ndu[j][r];
        ndu[r][j] = saved + right[r + 1] * temp;
        saved = left[j - r] * temp;
      }
      ndu[j][j] = saved;
    }

    value_type ders[n + 1][p + 1];
    for (int j = 0; j <= p; ++j) ders[0][j] = ndu[j][p];

    value_type a[2][p + 1];
    for (int r = 0; r <= p; ++r) {
      int s1 = 0, s2 = 1;
      a[0][0] = 1.0;
      for (int k = 1; k <= n; ++k) {
        value_type d = 0.0;
        const int rk = r - k;
        const int pk = p - k;
        if (r >= k) {
          a[s2][0] = a[s1][0] / ndu[pk + 1][rk];
          d = a[s2][0] * ndu[rk][pk];
        }
        const int j1 = (rk >= -1) ? 1 : -rk;
        const int j2 = (r - 1 <= pk) ? (k - 1) : (p - r);
        for (int j = j1; j <= j2; ++j) {
          a[s2][j] = (a[s1][j] - a[s1][j - 1]) / ndu[pk + 1][rk + j];
          d += a[s2][j] * ndu[rk + j][pk];
        }
        if (r <= pk) {
          a[s2][k] = -a[s1][k - 1] / ndu[pk + 1][r];
          d += a[s2][k] * ndu[r][pk];
        }
        ders[k][r] = d;
        std::swap(s1, s2);
      }
    }

    // Scale derivatives by p! / (p - k)!: k=1 -> *3, k=2 -> *6.
    CubicBSplineSample out;
    out.span = span;
    for (int j = 0; j <= p; ++j) {
      out.b[static_cast<std::size_t>(j)] = ders[0][j];
      out.db[static_cast<std::size_t>(j)] = 3.0 * ders[1][j];
      out.ddb[static_cast<std::size_t>(j)] = 6.0 * ders[2][j];
    }
    return out;
  }

  CubicBSplineSample eval(value_type s) const { return evalInSpan(findSpan(s), s); }

  // Exact knot refinement (Piegl & Tiller, The NURBS Book, Algorithm A5.4, p = 3).
  // Inserts strictly increasing knots `newKnots` (in (breaks[0], breaks[M])) into this spline
  // and returns the refined full control vector representing the identical spline curve.
  Vector refineControls(const Vector& fullCtrl, const std::vector<value_type>& newKnots) const {
    if (newKnots.empty()) return fullCtrl;
    constexpr Eigen::Index p = 3;
    const Eigen::Index n = m_numControls - 1;
    const Eigen::Index r = static_cast<Eigen::Index>(newKnots.size()) - 1;
    const Eigen::Index a = findSpan(newKnots.front()) + p;
    const Eigen::Index b = findSpan(newKnots.back()) + p + 1;
    const value_type* U = m_knots.data();

    Vector Q(m_numControls + r + 1);
    std::vector<value_type> Ubar(m_knots.size() + newKnots.size());

    for (Eigen::Index j = 0; j <= a - p; ++j) Q[j] = fullCtrl[j];
    for (Eigen::Index j = b - 1; j <= n; ++j) Q[j + r + 1] = fullCtrl[j];
    for (Eigen::Index j = 0; j <= a; ++j) Ubar[static_cast<std::size_t>(j)] = U[j];
    for (Eigen::Index j = b + p; j <= n + p + 1; ++j)
      Ubar[static_cast<std::size_t>(j + r + 1)] = U[j];

    Eigen::Index i = b + p - 1;
    Eigen::Index k = b + p + r;
    for (Eigen::Index j = r; j >= 0; --j) {
      const value_type x = newKnots[static_cast<std::size_t>(j)];
      while (x <= U[i] && i > a) {
        Q[k - p - 1] = fullCtrl[i - p - 1];
        Ubar[static_cast<std::size_t>(k)] = U[i];
        --k;
        --i;
      }
      Q[k - p - 1] = Q[k - p];
      for (Eigen::Index l = 1; l <= p; ++l) {
        const Eigen::Index ind = k - p + l;
        value_type alfa = Ubar[static_cast<std::size_t>(k + l)] - x;
        if (alfa == 0.0) {
          Q[ind - 1] = Q[ind];
        } else {
          alfa /= (Ubar[static_cast<std::size_t>(k + l)] - U[i - p + l]);
          Q[ind - 1] = alfa * Q[ind - 1] + (1.0 - alfa) * Q[ind];
        }
      }
      Ubar[static_cast<std::size_t>(k)] = x;
      --k;
    }
    return Q;
  }

 private:
  Eigen::Index m_spans = 0;
  Eigen::Index m_numControls = 0;
  Vector m_breaks;
  std::vector<value_type> m_knots;
};

}  // namespace detail
}  // namespace vegam

#endif  // VEGAM_SRC_ALGORITHM_BSPLINE_BASIS_HPP
