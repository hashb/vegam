// Unit-diagonal banded symmetric LDL^T factorization and triangular solve
// (half-bandwidth HalfBand, band width HalfBand + 1), matching the 2x2 block-tridiagonal
// (HalfBand = 3) and block-pentadiagonal (HalfBand = 5) structure of QuinticSpline IPM.
#ifndef VEGAM_SOLVER_BAND3_CHOLESKY_HPP
#define VEGAM_SOLVER_BAND3_CHOLESKY_HPP

#include <algorithm>
#include <cmath>
#include <vector>
#include <vegam/vegam.hpp>

namespace vegam {
namespace solver {

template <int HalfBand>
class BandCholesky {
 public:
  static constexpr int kHalfBand = HalfBand;
  static constexpr int kBand = HalfBand + 1;  // diagonal (offset 0) + HalfBand subdiagonals

  void resize(Eigen::Index n) {
    m_n = n;
    m_L.assign(static_cast<std::size_t>(n) * kBand, 0.0);
    m_invD.assign(static_cast<std::size_t>(n), 0.0);
    m_scale.assign(static_cast<std::size_t>(n), 1.0);
  }

  void setZero() { std::fill(m_L.begin(), m_L.end(), 0.0); }

  Eigen::Index size() const { return m_n; }
  value_type* data() { return m_L.data(); }
  const value_type* data() const { return m_L.data(); }

  // Element H(row, col) with row >= col and row - col < kBand.
  value_type& at(Eigen::Index row, Eigen::Index col) {
    return m_L[static_cast<std::size_t>(row) * kBand + static_cast<std::size_t>(row - col)];
  }
  value_type at(Eigen::Index row, Eigen::Index col) const {
    return m_L[static_cast<std::size_t>(row) * kBand + static_cast<std::size_t>(row - col)];
  }

  // Symmetric Jacobi diagonal scaling s_i = 1 / sqrt(H_{ii}) from the diagonal of `src`.
  bool computeScaling(const std::vector<value_type>& src, bool allowZeroDiag = false) {
    const value_type* s = src.data();
    value_type* sc = m_scale.data();
    for (Eigen::Index i = 0; i < m_n; ++i) {
      const value_type d = s[static_cast<std::size_t>(i) * kBand];
      if (!std::isfinite(d) || d < 0.0) return false;
      if (d > 0.0) {
        const value_type invSqrt = 1.0 / std::sqrt(d);
        if (!std::isfinite(invSqrt)) return false;
        sc[i] = invSqrt;
      } else if (allowZeroDiag) {
        sc[i] = 0.0;
      } else {
        return false;
      }
    }
    return true;
  }

  // Positive Gershgorin row scaling s_i = 1 / sqrt(d_i) so that H + delta * diag(d) is
  // strictly diagonally dominant and SPD for delta >= 1 even when H is indefinite.
  bool computeGershgorinScaling(const std::vector<value_type>& src) {
    const Eigen::Index n = m_n;
    const value_type* s = src.data();
    value_type* sc = m_scale.data();
    value_type maxAbs = 0.0;
    for (Eigen::Index i = 0; i < n; ++i) {
      const value_type* row = s + static_cast<std::size_t>(i) * kBand;
      for (int o = 0; o < kBand; ++o) {
        if (!std::isfinite(row[o])) return false;
        if (i >= o) maxAbs = std::max(maxAbs, std::abs(row[o]));
      }
    }
    const value_type floorVal = std::max<value_type>(1e-30 * maxAbs, 1e-300);
    for (Eigen::Index i = 0; i < n; ++i) {
      const value_type* row = s + static_cast<std::size_t>(i) * kBand;
      value_type offSum = 0.0;
      for (int o = 1; o <= HalfBand; ++o) {
        if (i >= o) offSum += std::abs(row[o]);
        if (i + o < n) offSum += std::abs(s[static_cast<std::size_t>(i + o) * kBand + o]);
      }
      const value_type d = std::max({row[0], std::abs(row[0]) + offSum, floorVal});
      const value_type invSqrt = 1.0 / std::sqrt(d);
      if (!std::isfinite(invSqrt)) return false;
      sc[i] = invSqrt;
    }
    return true;
  }

  // Copy `src` into m_L as S * H * S + relReg * I using the scaling from computeScaling()
  // (exactUnitDiag = true) or computeGershgorinScaling() (exactUnitDiag = false).
  void loadScaled(const std::vector<value_type>& src, value_type relReg = 0.0,
                  bool exactUnitDiag = true) {
    const value_type* s = src.data();
    const value_type* sc = m_scale.data();
    value_type* dst = m_L.data();
    const value_type unitDiagVal = 1.0 + relReg;
    for (Eigen::Index i = 0; i < m_n; ++i) {
      const value_type si = sc[i];
      const value_type* srcRow = s + static_cast<std::size_t>(i) * kBand;
      value_type* dstRow = dst + static_cast<std::size_t>(i) * kBand;
      if (exactUnitDiag) {
        dstRow[0] = (si > 0.0) ? unitDiagVal : 1.0;
      } else {
        dstRow[0] = (srcRow[0] * si) * si + relReg;
      }
      for (int o = 1; o <= HalfBand; ++o)
        dstRow[o] = (i >= o) ? ((srcRow[o] * si) * sc[i - o]) : 0.0;
    }
  }

  // Factorize in-place as L * D * L^T (unit diagonal L, storing D_i^{-1} in m_invD).
  // Returns false if any pivot is <= pivotFloor or non-finite.
  bool factorize(value_type pivotFloor = 1e-18) {
    const Eigen::Index n = m_n;
    if (n <= 0) return true;
    value_type* L = m_L.data();
    value_type* invD = m_invD.data();

    if constexpr (HalfBand == 3) {
      {
        const value_type d0 = L[0];
        if (!std::isfinite(d0) || !(d0 > pivotFloor)) return false;
        invD[0] = 1.0 / d0;
      }
      if (n == 1) return true;
      {
        value_type* L1 = L + kBand;
        const value_type t1 = L1[1];
        const value_type l1 = t1 * invD[0];
        L1[1] = l1;
        const value_type d1 = L1[0] - l1 * t1;
        if (!std::isfinite(d1) || !(d1 > pivotFloor)) return false;
        invD[1] = 1.0 / d1;
      }
      if (n == 2) return true;
      {
        value_type* L2 = L + 2 * kBand;
        const value_type l11 = L[kBand + 1];
        const value_type t2 = L2[2];
        const value_type l2 = t2 * invD[0];
        const value_type t1 = L2[1] - t2 * l11;
        const value_type l1 = t1 * invD[1];
        L2[2] = l2;
        L2[1] = l1;
        const value_type d2 = L2[0] - l2 * t2 - l1 * t1;
        if (!std::isfinite(d2) || !(d2 > pivotFloor)) return false;
        invD[2] = 1.0 / d2;
      }
      for (Eigen::Index i = 3; i < n; ++i) {
        value_type* Li = L + static_cast<std::size_t>(i) * kBand;
        const value_type* Lm1 = Li - kBand;
        const value_type* Lm2 = Li - 2 * kBand;
        const value_type t3 = Li[3];
        const value_type l3 = t3 * invD[i - 3];
        const value_type t2 = Li[2] - t3 * Lm2[1];
        const value_type l2 = t2 * invD[i - 2];
        const value_type t1 = Li[1] - t3 * Lm1[2] - t2 * Lm1[1];
        const value_type l1 = t1 * invD[i - 1];
        Li[3] = l3;
        Li[2] = l2;
        Li[1] = l1;
        const value_type di = Li[0] - l3 * t3 - l2 * t2 - l1 * t1;
        if (!std::isfinite(di) || !(di > pivotFloor)) return false;
        invD[i] = 1.0 / di;
      }
      return true;
    } else {
      for (Eigen::Index i = 0; i < n; ++i) {
        value_type* Li = L + static_cast<std::size_t>(i) * kBand;
        const int maxOff = static_cast<int>(std::min<Eigen::Index>(i, HalfBand));
        value_type t[kBand]{};
        value_type di = Li[0];
        for (int o = maxOff; o >= 1; --o) {
          const value_type* Lj = Li - static_cast<std::size_t>(o) * kBand;
          value_type to = Li[o];
          for (int q = maxOff; q > o; --q) to -= t[q] * Lj[q - o];
          const value_type lo = to * invD[i - o];
          t[o] = to;
          Li[o] = lo;
          di -= lo * to;
        }
        if (!std::isfinite(di) || !(di > pivotFloor)) return false;
        invD[i] = 1.0 / di;
      }
      return true;
    }
  }

  // Solve (L * D * L^T) x = b in-place.
  void solveInPlace(value_type* x) const {
    const Eigen::Index n = m_n;
    if (n <= 0) return;
    const value_type* L = m_L.data();
    const value_type* invD = m_invD.data();

    if constexpr (HalfBand == 3) {
      if (n > 1) x[1] -= L[kBand + 1] * x[0];
      if (n > 2) x[2] -= L[2 * kBand + 2] * x[0] + L[2 * kBand + 1] * x[1];
      for (Eigen::Index i = 3; i < n; ++i) {
        const value_type* Li = L + static_cast<std::size_t>(i) * kBand;
        x[i] -= Li[3] * x[i - 3] + Li[2] * x[i - 2] + Li[1] * x[i - 1];
      }
      for (Eigen::Index i = 0; i < n; ++i) x[i] *= invD[i];
      for (Eigen::Index i = n - 1; i >= 3; --i) {
        const value_type xi = x[i];
        const value_type* Li = L + static_cast<std::size_t>(i) * kBand;
        x[i - 1] -= Li[1] * xi;
        x[i - 2] -= Li[2] * xi;
        x[i - 3] -= Li[3] * xi;
      }
      if (n > 2) {
        const value_type x2 = x[2];
        x[1] -= L[2 * kBand + 1] * x2;
        x[0] -= L[2 * kBand + 2] * x2;
      }
      if (n > 1) x[0] -= L[kBand + 1] * x[1];
    } else {
      for (Eigen::Index i = 1; i < n; ++i) {
        const value_type* Li = L + static_cast<std::size_t>(i) * kBand;
        const int maxOff = static_cast<int>(std::min<Eigen::Index>(i, HalfBand));
        value_type sum = 0.0;
        for (int o = 1; o <= maxOff; ++o) sum += Li[o] * x[i - o];
        x[i] -= sum;
      }
      for (Eigen::Index i = 0; i < n; ++i) x[i] *= invD[i];
      for (Eigen::Index i = n - 1; i >= 1; --i) {
        const value_type xi = x[i];
        const value_type* Li = L + static_cast<std::size_t>(i) * kBand;
        const int maxOff = static_cast<int>(std::min<Eigen::Index>(i, HalfBand));
        for (int o = 1; o <= maxOff; ++o) x[i - o] -= Li[o] * xi;
      }
    }
  }

  void solveInPlace(Vector& x) const { solveInPlace(x.data()); }

  // Solve (S^{-1} L D L^T S^{-1}) x = b in-place using the stored scaling.
  void solveScaledInPlace(value_type* x) const {
    const value_type* sc = m_scale.data();
    for (Eigen::Index i = 0; i < m_n; ++i) x[i] *= sc[i];
    solveInPlace(x);
    for (Eigen::Index i = 0; i < m_n; ++i) x[i] *= sc[i];
  }

  void solveScaledInPlace(Vector& x) const { solveScaledInPlace(x.data()); }

 private:
  Eigen::Index m_n = 0;
  std::vector<value_type> m_L;
  std::vector<value_type> m_invD;
  std::vector<value_type> m_scale;
};

using Band3Cholesky = BandCholesky<3>;
using Band5Cholesky = BandCholesky<5>;

}  // namespace solver
}  // namespace vegam

#endif  // VEGAM_SOLVER_BAND3_CHOLESKY_HPP
