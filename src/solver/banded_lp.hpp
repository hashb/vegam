#ifndef VEGAM_SOLVER_BANDED_LP_HPP
#define VEGAM_SOLVER_BANDED_LP_HPP

#include <array>
#include <cstddef>
#include <type_traits>
#include <vegam/vegam.hpp>
#include "solver/banded_lp_kernels.hpp"

namespace vegam {
namespace solver {

/// Mehrotra predictor-corrector interior-point solver for banded LPs:
/// `min f^T x + sum w_k |c_k^T x - d_k|  s.t.  A x <= b`, with row bandwidth
/// <= kWidth and L1 cost bandwidth <= kCostWidth (see docs/design.md).
class BandedLP {
 public:
  static constexpr int kWidth = 4;
  static constexpr int kCostWidth = 6;
  static_assert(std::is_same_v<value_type, double> && std::is_same_v<Eigen::Index, std::ptrdiff_t>,
                "BandedLP kernel dispatch requires double and std::ptrdiff_t");

  enum class Status { Optimal, MaxIterations, NumericalFailure };

  struct Options {
    int max_iterations = 100;
    value_type tolerance = 1e-9;
    int max_correctors = 2;  ///< Max Gondzio multiple centrality correctors per iteration.
  };

  void reset(Eigen::Index n);

  /// Set native variable box bounds `lb[j] <= x[j] <= ub[j]` for `0 <= j < n`.
  void setVariableBounds(const Vector& lb, const Vector& ub);

  /// Add `sum_{w < kWidth} coefs[w] * x[start + w] <= rhs` (out-of-range entries must be 0).
  void addRow(Eigen::Index start, const value_type* coefs, value_type rhs);

  /// Add `weight * |sum_{w < width} coefs[w] * x[start + w] - target|` to the objective.
  void addAbsoluteCost(Eigen::Index start, const value_type* coefs, value_type target,
                       value_type weight, int width = kWidth);

  Eigen::Index nbRows() const { return static_cast<Eigen::Index>(m_rows.size()); }
  Eigen::Index nbAbsoluteCosts() const { return static_cast<Eigen::Index>(m_absCosts.size()); }
  bool hasVariableBounds() const { return m_hasBounds; }

  struct WarmStart {
    Vector x, s, y;
    bool valid() const { return x.size() > 0 && s.size() > 0 && s.size() == y.size(); }
  };

  /// Solve starting from `x` (need not be feasible); writes last iterate back to `x`.
  /// When `warm` is provided and compatible, applies a shifted primal-dual warm start
  /// and updates `warm` with the converged state.
  Status solve(const Vector& f, Vector& x, WarmStart* warm = nullptr);

  Options& options() { return m_options; }
  int iterations() const { return m_iterations; }
  /// Override the runtime-detected kernel ISA (primarily for testing).
  void setKernelIsa(detail::KernelIsa isa);

 private:
  void multiply(const Vector& x, Vector& out) const;
  void multiplyTransposed(const Vector& y, Vector& out) const;
  bool factorNormalMatrix(const Vector& d, const Vector& tmp, Vector& rhs);
  void solveNormal(Vector& rhs);
  void fusedCorrectorRhsMultiplyTransposed(value_type smu, Vector& out);
  void improveCentrality(value_type mu, value_type sigma, value_type& ap, value_type& ad);
  // Pad to at least kCostWidth columns so kernels avoid bounds checks.
  Eigen::Index nbInternalVars() const { return m_n > kCostWidth ? m_n : Eigen::Index(kCostWidth); }
  void groupRows();

  Eigen::Index m_n = 0;
  struct Row {
    Eigen::Index start;
    std::array<value_type, kWidth> coef;
    value_type rhs;
  };
  using AbsoluteCost = detail::AbsCost;
  std::vector<Row> m_rows;
  std::vector<AbsoluteCost> m_absCosts;
  Vector m_lb, m_ub;
  bool m_hasBounds = false;
  std::vector<value_type> m_absInvDiag, m_absOff, m_absRatio;
  std::vector<Eigen::Index> m_groupBegin, m_next;
  std::vector<value_type> m_a[kWidth];  // SoA rows grouped by start column
  Vector m_b;
  std::vector<value_type>
      m_L;  // lower band: (i, i - d) at i * Band + d (unit diag; slot 0 scratch)
  std::vector<value_type> m_invD;  // 1 / D_i for LDL^T factorization
  std::vector<value_type> m_U;     // upper band: (i, i + d) at i * (Band - 1) + (d - 1)
  Vector m_f, m_x;
  Vector m_s, m_y, m_rp, m_rd, m_dx, m_dy, m_ds, m_tmp, m_scaling, m_z, m_Ax, m_Adx;
  Vector m_ddx, m_Addx;
  Options m_options;
  int m_iterations = 0;
  const detail::BandedLPKernelOps* m_ops = &detail::activeKernelOps();
};

}  // namespace solver
}  // namespace vegam

#endif
