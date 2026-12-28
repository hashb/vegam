// Unit-diagonal banded LDL^T factorization and triangular solve for symmetric
// positive-definite banded matrices with half-bandwidth 3 (band width 4: diagonal
// plus 3 subdiagonals), matching the 4-control local support of cubic B-splines.
#ifndef VEGAM_SOLVER_BANDED_CHOLESKY_HPP
#define VEGAM_SOLVER_BANDED_CHOLESKY_HPP

#include <algorithm>
#include <cmath>
#include <vector>
#include <vegam/vegam.hpp>

namespace vegam {
namespace solver {

class BandedCholesky4 {
 public:
  static constexpr int kBand = 4;  // diagonal (offset 0) + 3 subdiagonals (offsets 1..3)

  void resize(Eigen::Index n) {
    m_n = n;
    m_L.assign(static_cast<std::size_t>(n) * kBand, 0.0);
    m_invD.assign(static_cast<std::size_t>(n), 0.0);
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

  // Copy lower-triangular band from `src` (length n * 4) and add diagonal damping `reg`.
  void loadFrom(const std::vector<value_type>& src, value_type reg = 0.0) {
    m_L = src;
    if (reg > 0.0) {
      value_type* d = m_L.data();
      for (Eigen::Index i = 0; i < m_n; ++i) d[i * kBand] += reg;
    }
  }

  // Factorize in-place as L * D * L^T (unit diagonal L, storing D_i^{-1} in m_invD).
  // Returns false if any pivot is <= pivotFloor or non-finite.
  bool factorize(value_type pivotFloor = 1e-18) {
    const Eigen::Index n = m_n;
    value_type* L = m_L.data();
    value_type* invD = m_invD.data();
    for (Eigen::Index i = 0; i < n; ++i) {
      value_type* Li = L + i * kBand;
      const Eigen::Index jStart = i > 3 ? i - 3 : 0;
      for (Eigen::Index j = jStart; j < i; ++j) {
        const Eigen::Index off = i - j;  // in {1, 2, 3}
        value_type sum = Li[off];
        const value_type* Lj = L + j * kBand;
        // Li[i - k] currently holds L(i, k) * D(k), and Lj[j - k] holds L(j, k).
        for (Eigen::Index k = jStart; k < j; ++k) sum -= Li[i - k] * Lj[j - k];
        Li[off] = sum;
      }
      value_type diag = Li[0];
      for (Eigen::Index j = jStart; j < i; ++j) {
        const Eigen::Index off = i - j;
        const value_type lij_dj = Li[off];
        const value_type lij = lij_dj * invD[j];
        Li[off] = lij;
        diag -= lij * lij_dj;
      }
      if (!std::isfinite(diag) || !(diag > pivotFloor)) return false;
      invD[i] = 1.0 / diag;
    }
    return true;
  }

  // Solve (L * D * L^T) x = b in-place (reusing the cached factorization).
  void solveInPlace(value_type* x) const {
    const Eigen::Index n = m_n;
    const value_type* L = m_L.data();
    const value_type* invD = m_invD.data();
    // Forward substitution: L y = b
    if (n > 1) x[1] -= L[kBand + 1] * x[0];
    if (n > 2) x[2] -= L[2 * kBand + 2] * x[0] + L[2 * kBand + 1] * x[1];
    for (Eigen::Index i = 3; i < n; ++i) {
      const value_type* Li = L + i * kBand;
      x[i] -= Li[3] * x[i - 3] + Li[2] * x[i - 2] + Li[1] * x[i - 1];
    }
    // Diagonal solve: D z = y
    for (Eigen::Index i = 0; i < n; ++i) x[i] *= invD[i];
    // Backward substitution: L^T x = z
    for (Eigen::Index i = n - 1; i >= 3; --i) {
      const value_type xi = x[i];
      const value_type* Li = L + i * kBand;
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
  }

  void solveInPlace(Vector& x) const { solveInPlace(x.data()); }

 private:
  Eigen::Index m_n = 0;
  std::vector<value_type> m_L;
  std::vector<value_type> m_invD;
};

}  // namespace solver
}  // namespace vegam

#endif  // VEGAM_SOLVER_BANDED_CHOLESKY_HPP
