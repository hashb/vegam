#include <gtest/gtest.h>

#include <functional>
#include <random>
#include "solver/lp2d.hpp"
#include <Eigen/Dense>

using namespace vegam;

namespace {

// Brute force LP: max c.y over the vertices of {A y <= b} (rows of A include
// the box). Returns -inf if infeasible.
double bruteForceMax(const Eigen::VectorXd& c, const Eigen::MatrixXd& A, const Eigen::VectorXd& b) {
  const int n = static_cast<int>(c.size()), m = static_cast<int>(A.rows());
  double best = -infty;
  std::vector<int> idx(n);
  std::function<void(int, int)> rec = [&](int start, int depth) {
    if (depth == n) {
      Eigen::MatrixXd M(n, n);
      Eigen::VectorXd r(n);
      for (int k = 0; k < n; ++k) {
        M.row(k) = A.row(idx[k]);
        r[k] = b[idx[k]];
      }
      Eigen::FullPivLU<Eigen::MatrixXd> lu(M);
      if (lu.rank() < n) return;
      const Eigen::VectorXd y = lu.solve(r);
      if (((A * y - b).array() <= 1e-9 * (1 + b.cwiseAbs().maxCoeff())).all())
        best = std::max(best, c.dot(y));
      return;
    }
    for (int i = start; i < m; ++i) {
      idx[depth] = i;
      rec(i + 1, depth + 1);
    }
  };
  rec(0, 0);
  return best;
}

}  // namespace

TEST(Solvers, LP2DMatchesBruteForceOnRandomProblems) {
  std::mt19937 gen(42);
  std::normal_distribution<double> nd;
  solver::LP2D lp;
  int feasible = 0;
  for (int trial = 0; trial < 300; ++trial) {
    const int m = 3 + trial % 12;
    solver::RowsX3 rows(m, 3);
    for (int r = 0; r < m; ++r) rows.row(r) << nd(gen), nd(gen), nd(gen) + 0.5;
    const Eigen::Vector2d low(-2 - std::abs(nd(gen)), -1), high(1, 2 + std::abs(nd(gen)));
    const Eigen::Vector2d c(nd(gen), nd(gen));
    Eigen::MatrixXd A(m + 4, 2);
    Eigen::VectorXd b(m + 4);
    A.topRows(m) = rows.leftCols(2);
    b.head(m) = rows.col(2);
    A.bottomRows(4) << -1, 0, 1, 0, 0, -1, 0, 1;
    b.tail(4) << -low[0], high[0], -low[1], high[1];
    const double ref = bruteForceMax(c, A, b);
    Eigen::Vector2d y;
    const bool ok = lp.solve(c, rows, low, high, y);
    EXPECT_EQ(ok, std::isfinite(ref));
    if (ok && std::isfinite(ref)) {
      ++feasible;
      EXPECT_NEAR(c.dot(y), ref, 1e-7 * (1 + std::abs(ref)));
      EXPECT_TRUE(((A * y - b).array() <= 1e-7).all());
    }
  }
  EXPECT_GT(feasible, 100);
}

TEST(Solvers, LP2DHandlesTighteningRowOrderAndWarmStarts) {
  // Every successive pair cuts off the previous optimum. In insertion
  // order this requires quadratic prefix rescans without the fallback.
  const int pairs = 4096;
  solver::LP2D lp;
  solver::RowsX3 rows(2 * pairs + 1, 3);
  const Eigen::Vector2d low(-2, -2), high(2, 2);
  for (double theta : {0.0, 0.37}) {
    const Eigen::Vector2d a(std::cos(theta), std::sin(theta));
    const Eigen::Vector2d b(-std::sin(theta), std::cos(theta));
    const Eigen::Vector2d c = a + b;
    for (int i = 0; i < pairs; ++i) {
      const double rhs = 1 - 0.75 * (i + 1) / pairs;
      rows.row(2 * i) << a[0], a[1], rhs;
      rows.row(2 * i + 1) << b[0], b[1], rhs;
    }
    lp.resetWarmStart();
    Eigen::Vector2d cold, warm, repeated;
    EXPECT_TRUE(lp.solve(c, rows.topRows(2 * pairs), low, high, cold));
    EXPECT_LE((cold - 0.25 * c).norm(), 1e-8);
    EXPECT_TRUE(
        ((rows.topRows(2 * pairs).leftCols(2) * cold - rows.topRows(2 * pairs).col(2)).array() <=
         1e-9)
            .all());
    EXPECT_TRUE(lp.solve(c, rows.topRows(2 * pairs), low, high, warm));
    EXPECT_LE((warm - cold).norm(), 1e-9);
    lp.resetWarmStart();
    EXPECT_TRUE(lp.solve(c, rows.topRows(2 * pairs), low, high, repeated));
    EXPECT_TRUE((repeated.array() == cold.array()).all());

    // The extra lower bound contradicts the tightest upper bounds, even
    // when the shuffled suffix encounters it before those upper bounds.
    rows.row(2 * pairs) << -a[0], -a[1], -0.5;
    lp.resetWarmStart();
    EXPECT_FALSE(lp.solve(c, rows, low, high, repeated));
  }
}

TEST(Solvers, LP2DRejectsNonfiniteInputsAndNaNRows) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const Eigen::Vector2d c(1, 1), low(-1, -1), high(1, 1);
  solver::RowsX3 valid(1, 3);
  valid << 1, 1, 1;
  solver::LP2D lp;
  Eigen::Vector2d y;

  // NaN in row coefficients or RHS must return false (never true with NaN y).
  for (int col = 0; col < 3; ++col) {
    solver::RowsX3 bad(2, 3);
    bad << 1, 1, 1, 1, 0, 0.5;
    bad(1, col) = nan;
    lp.resetWarmStart();
    EXPECT_FALSE(lp.solve(c, bad, low, high, y));
  }
  // Infinite row coefficients and -inf RHS must return false; +inf RHS is redundant.
  {
    solver::RowsX3 infCoef(1, 3);
    infCoef << infty, 1, 1;
    EXPECT_FALSE(lp.solve(c, infCoef, low, high, y));

    solver::RowsX3 negInfRhs(1, 3);
    negInfRhs << 0, 1, -infty;
    EXPECT_FALSE(lp.solve(c, negInfRhs, low, high, y));

    solver::RowsX3 posInfRhs(2, 3);
    posInfRhs << 1, 1, 1, 0, 1, infty;
    EXPECT_TRUE(lp.solve(c, posInfRhs, low, high, y));
    EXPECT_TRUE(y.allFinite());
    EXPECT_NEAR(y[0] + y[1], 1.0, 1e-9);
  }
  // Non-finite c, low, high, or non-positive/non-finite scale must return false.
  EXPECT_FALSE(lp.solve(Eigen::Vector2d(nan, 1), valid, low, high, y));
  EXPECT_FALSE(lp.solve(Eigen::Vector2d(infty, 1), valid, low, high, y));
  EXPECT_FALSE(lp.solve(c, valid, Eigen::Vector2d(nan, -1), high, y));
  EXPECT_FALSE(lp.solve(c, valid, Eigen::Vector2d(-infty, -1), high, y));
  EXPECT_FALSE(lp.solve(c, valid, low, Eigen::Vector2d(1, nan), y));
  EXPECT_FALSE(lp.solve(c, valid, low, Eigen::Vector2d(1, infty), y));
  EXPECT_FALSE(lp.solve(c, valid, low, high, y, Eigen::Vector2d(0, 1)));
  EXPECT_FALSE(lp.solve(c, valid, low, high, y, Eigen::Vector2d(-1, 1)));
  EXPECT_FALSE(lp.solve(c, valid, low, high, y, Eigen::Vector2d(nan, 1)));
  EXPECT_FALSE(lp.solve(c, valid, low, high, y, Eigen::Vector2d(infty, 1)));
}
TEST(Solvers, LP2DKeepsBindingRowInsideLargeBox) {
  // x <= 1e12 binds halfway across the finite box. Both choices of units
  // must yield the same answer in the caller's coordinates.
  solver::RowsX3 rows(1, 3);
  rows << 1, 0, 1e12;
  for (double scaleX : {1e12, 1.0}) {
    solver::LP2D lp;
    Eigen::Vector2d point;
    const bool ok = lp.solve({1, 0}, rows, {0, 0}, {2e12, 1}, point, {scaleX, 1});
    EXPECT_TRUE(ok);
    if (ok) EXPECT_NEAR(point[0] / 1e12, 1, 1e-8);
  }
  // A row that holds over the whole box is dropped, and one that no point
  // of the box satisfies is infeasible, also with tiny coefficients.
  rows << 1e-15, 0, 1;
  Eigen::Vector2d point;
  solver::LP2D lp;
  EXPECT_TRUE(lp.solve({1, 0}, rows, {0, 0}, {2, 1}, point, {1, 1}));
  EXPECT_NEAR(point[0], 2, 1e-12);
  rows << -1e-15, 0, -1;
  EXPECT_FALSE(lp.solve({1, 0}, rows, {0, 0}, {2, 1}, point, {1, 1}));
}
