// Unit-diagonal pentadiagonal LDL^T factorization and triangular solve for symmetric
// matrices with half-bandwidth 2 (band width 3: diagonal plus 2 subdiagonals), matching
// the 3-sample local coupling of arXiv:2612.21150.
#ifndef VEGAM_SOLVER_PENTADIAGONAL_CHOLESKY_HPP
#define VEGAM_SOLVER_PENTADIAGONAL_CHOLESKY_HPP

#include <algorithm>
#include <cmath>
#include <vector>
#include <vegam/vegam.hpp>

namespace vegam {
namespace solver {

class PentadiagonalCholesky {
 public:
  static constexpr int kBand = 3;  // diagonal (offset 0) + 2 subdiagonals (offsets 1, 2)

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

  // Compute symmetric Jacobi diagonal scaling s_i = 1 / sqrt(H_{ii}) from the diagonal of `src`.
  // Returns false if any diagonal entry is non-finite or <= 0 (unless allowZeroDiag is true).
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

  // Compute positive row-wise Gershgorin reference scaling s_i = 1 / sqrt(d_i) where
  // d_i = max(H_{ii}, |H_{ii}| + sum_{j != i} |H_{ij}|, floor) so that for delta >= 1,
  // H + delta * diag(d) is guaranteed strictly diagonally dominant and SPD even if H is
  // indefinite with negative diagonal entries.
  bool computeGershgorinScaling(const std::vector<value_type>& src) {
    const Eigen::Index n = m_n;
    const value_type* s = src.data();
    value_type* sc = m_scale.data();
    value_type maxAbs = 0.0;
    for (Eigen::Index i = 0; i < n; ++i) {
      const value_type* row = s + static_cast<std::size_t>(i) * kBand;
      if (!std::isfinite(row[0]) || !std::isfinite(row[1]) || !std::isfinite(row[2])) return false;
      maxAbs = std::max(maxAbs, std::abs(row[0]));
      if (i >= 1) maxAbs = std::max(maxAbs, std::abs(row[1]));
      if (i >= 2) maxAbs = std::max(maxAbs, std::abs(row[2]));
    }
    const value_type floorVal = std::max<value_type>(1e-30 * maxAbs, 1e-300);
    for (Eigen::Index i = 0; i < n; ++i) {
      const value_type* row = s + static_cast<std::size_t>(i) * kBand;
      value_type offSum = 0.0;
      if (i >= 1) offSum += std::abs(row[1]);
      if (i >= 2) offSum += std::abs(row[2]);
      if (i + 1 < n) offSum += std::abs(s[static_cast<std::size_t>(i + 1) * kBand + 1]);
      if (i + 2 < n) offSum += std::abs(s[static_cast<std::size_t>(i + 2) * kBand + 2]);
      const value_type d = std::max({row[0], std::abs(row[0]) + offSum, floorVal});
      const value_type invSqrt = 1.0 / std::sqrt(d);
      if (!std::isfinite(invSqrt)) return false;
      sc[i] = invSqrt;
    }
    return true;
  }

  // Copy `src` into m_L as S * H * S + relReg * I using the scaling computed by computeScaling()
  // (where (S * H * S)_{ii} = 1 when H_{ii} > 0) or computeGershgorinScaling() (where
  // (S * H * S)_{ii} = H_{ii} * s_i^2 <= 1).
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
      dstRow[1] = (i >= 1) ? ((srcRow[1] * si) * sc[i - 1]) : 0.0;
      dstRow[2] = (i >= 2) ? ((srcRow[2] * si) * sc[i - 2]) : 0.0;
    }
  }

  // Factorize in-place as L * D * L^T (unit diagonal L, storing D_i^{-1} in m_invD).
  // Returns false if any pivot is <= pivotFloor or non-finite.
  bool factorize(value_type pivotFloor = 1e-18) {
    const Eigen::Index n = m_n;
    if (n <= 0) return true;
    value_type* L = m_L.data();
    value_type* invD = m_invD.data();

    // i = 0
    {
      const value_type d0 = L[0];
      if (!std::isfinite(d0) || !(d0 > pivotFloor)) return false;
      invD[0] = 1.0 / d0;
    }
    if (n == 1) return true;

    // i = 1
    {
      value_type* L1 = L + kBand;
      const value_type t1 = L1[1];
      const value_type l1 = t1 * invD[0];
      L1[1] = l1;
      const value_type d1 = L1[0] - l1 * t1;
      if (!std::isfinite(d1) || !(d1 > pivotFloor)) return false;
      invD[1] = 1.0 / d1;
    }

    // i >= 2
    for (Eigen::Index i = 2; i < n; ++i) {
      value_type* Li = L + static_cast<std::size_t>(i) * kBand;
      const value_type lPrev1 = L[static_cast<std::size_t>(i - 1) * kBand + 1];
      const value_type t2 = Li[2];
      const value_type l2 = t2 * invD[i - 2];
      const value_type t1 = Li[1] - t2 * lPrev1;
      const value_type l1 = t1 * invD[i - 1];
      Li[2] = l2;
      Li[1] = l1;
      const value_type di = Li[0] - l2 * t2 - l1 * t1;
      if (!std::isfinite(di) || !(di > pivotFloor)) return false;
      invD[i] = 1.0 / di;
    }
    return true;
  }

  // Solve (L * D * L^T) x = b in-place.
  void solveInPlace(value_type* x) const {
    const Eigen::Index n = m_n;
    if (n <= 0) return;
    const value_type* L = m_L.data();
    const value_type* invD = m_invD.data();

    // Forward substitution: L y = b
    if (n > 1) x[1] -= L[kBand + 1] * x[0];
    for (Eigen::Index i = 2; i < n; ++i) {
      const value_type* Li = L + static_cast<std::size_t>(i) * kBand;
      x[i] -= Li[2] * x[i - 2] + Li[1] * x[i - 1];
    }

    // Diagonal solve: D z = y
    for (Eigen::Index i = 0; i < n; ++i) x[i] *= invD[i];

    // Backward substitution: L^T x = z
    for (Eigen::Index i = n - 1; i >= 2; --i) {
      const value_type xi = x[i];
      const value_type* Li = L + static_cast<std::size_t>(i) * kBand;
      x[i - 1] -= Li[1] * xi;
      x[i - 2] -= Li[2] * xi;
    }
    if (n > 1) x[0] -= L[kBand + 1] * x[1];
  }

  void solveInPlace(Vector& x) const { solveInPlace(x.data()); }

  // Solve (S^{-1} L D L^T S^{-1}) x = b in-place using the scaling from computeScaling()
  // or computeGershgorinScaling().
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

}  // namespace solver
}  // namespace vegam

#endif  // VEGAM_SOLVER_PENTADIAGONAL_CHOLESKY_HPP
