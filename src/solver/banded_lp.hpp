#ifndef VEGAM_SOLVER_BANDED_LP_HPP
#define VEGAM_SOLVER_BANDED_LP_HPP

#include <array>
#include <vegam/vegam.hpp>

namespace vegam {
namespace solver {

/// Mehrotra predictor-corrector interior-point solver for banded LPs and convex QPs:
/// `min f^T x + sum w_k |c_k^T x - d_k| + 0.5 sum q_k (a_k^T x - t_k)^2  s.t.  A x <= b`,
/// with row bandwidth <= kWidth and cost bandwidth <= kCostWidth.
class BandedLP {
 public:
  static constexpr int kWidth = 4;
  static constexpr int kCostWidth = 6;

  enum class Status { Optimal, MaxIterations, NumericalFailure };

  struct Options {
    int max_iterations = 100;
    value_type tolerance = 1e-9;
    int max_correctors = 2;
    bool abort_on_divergence = false;
  };

  struct WarmStart {
    Vector x, s, y;
    bool valid() const { return x.size() > 0 && s.size() > 0 && s.size() == y.size(); }
  };

  void reset(Eigen::Index n);
  void setVariableBounds(const Vector& lb, const Vector& ub);
  void addRow(Eigen::Index start, const value_type* coefs, value_type rhs);
  void addAbsoluteCost(Eigen::Index start, const value_type* coefs, value_type target,
                       value_type weight, int width = kWidth);
  void addQuadraticCost(Eigen::Index start, const value_type* coefs, value_type target,
                        value_type weight, int width = kWidth);

  Eigen::Index nbRows() const { return static_cast<Eigen::Index>(m_rows.size()); }
  Eigen::Index nbAbsoluteCosts() const { return static_cast<Eigen::Index>(m_absCosts.size()); }
  bool hasVariableBounds() const { return m_hasBounds; }

  Status solve(const Vector& f, Vector& x, WarmStart* warm = nullptr);
  Options& options() { return m_options; }
  int iterations() const { return m_iterations; }

 private:
  struct Row {
    Eigen::Index start;
    std::array<value_type, kWidth> coef;
    value_type rhs;
  };
  struct CostTerm {
    Eigen::Index start;
    std::array<value_type, kCostWidth> coef;
    value_type target, weight;
    int width;
  };

  Eigen::Index nbInternalVars() const { return m_n > kCostWidth ? m_n : Eigen::Index(kCostWidth); }
  bool useWideBand() const { return m_hasWideAbsCost || m_hasWideQuadCost; }
  void pushCostTerm(std::vector<CostTerm>& dst, bool& hasWide, Eigen::Index start,
                    const value_type* coefs, value_type target, value_type weight, int width,
                    const char* what);
  void groupRows();
  void multiply(const Vector& x, Vector& out) const;
  template <bool Corrector>
  void transposePass(const value_type* y, value_type smu, Vector& out);
  template <int Band>
  void buildQuadraticMatrixT();
  template <int Band>
  void computeGradientT(const Vector& x, Vector& grad) const;
  template <int Band>
  bool factorNormalMatrixT(const Vector& d, const Vector& tmp, Vector& rhs);
  template <int Band>
  void solveNormalT(Vector& rhs);
  bool factorNormalMatrix(const Vector& d, const Vector& tmp, Vector& rhs);
  void solveNormal(Vector& rhs);
  void computeGradient(const Vector& x, Vector& grad) const;
  void improveCentrality(value_type mu, value_type sigma, value_type& ap, value_type& ad);

  Eigen::Index m_n = 0;
  std::vector<Row> m_rows;
  std::vector<CostTerm> m_absCosts, m_quadCosts;
  Vector m_lb, m_ub;
  bool m_hasBounds = false, m_hasWideAbsCost = false, m_hasWideQuadCost = false;
  std::vector<value_type> m_Q, m_absInvDiag, m_absOff, m_absRatio;
  value_type m_quadConst = 0;
  std::vector<Eigen::Index> m_groupBegin, m_next;
  std::vector<value_type> m_a[kWidth];
  Vector m_b;
  std::vector<value_type> m_L, m_invD, m_U;
  Vector m_f, m_grad, m_x, m_s, m_invS, m_y, m_rp, m_rd, m_dx, m_dy, m_ds, m_tmp, m_scaling, m_z,
      m_Ax, m_Adx, m_ddx, m_Addx;
  Options m_options;
  int m_iterations = 0;
};

}  // namespace solver
}  // namespace vegam

#endif
