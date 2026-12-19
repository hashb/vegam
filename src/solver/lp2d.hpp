#ifndef VEGAM_SOLVER_LP2D_HPP
#define VEGAM_SOLVER_LP2D_HPP

#include <array>
#include <vegam/vegam.hpp>

namespace vegam {
namespace solver {

/// Rows `a0 * y0 + a1 * y1 <= b` stored as `[a0 a1 b]`.
using RowsX3 = Eigen::Matrix<value_type, Eigen::Dynamic, 3, Eigen::RowMajor>;

/// Allocation-free warm-started Seidel 2D LP solver:
/// `max c^T y  s.t.  rows * [y; -1] <= 0,  low <= y <= high` (finite box).
class LP2D {
 public:
  void reserve(Eigen::Index nrows);

  /// Returns true if feasible and writes optimum to `y`. Solved in `y / scale`.
  bool solve(const Eigen::Vector2d& c, const Eigen::Ref<const RowsX3>& rows,
             const Eigen::Vector2d& low, const Eigen::Vector2d& high, Eigen::Vector2d& y,
             const Eigen::Vector2d& scale = Eigen::Vector2d::Ones());

  /// Same as solve(), assuming caller already validated finite inputs and `b > -inf`.
  bool solveValidated(const Eigen::Vector2d& c, const Eigen::Ref<const RowsX3>& rows,
                      const Eigen::Vector2d& low, const Eigen::Vector2d& high, Eigen::Vector2d& y,
                      const Eigen::Vector2d& scale = Eigen::Vector2d::Ones());

  void resetWarmStart() { m_active = {-1, -1}; }

 private:
  RowsX3 m_rows;
  std::vector<int> m_order;
  std::array<int, 2> m_active{{-1, -1}};
};

}  // namespace solver
}  // namespace vegam

#endif
