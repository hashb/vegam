#include <gtest/gtest.h>

#include <functional>
#include <iostream>
#include <random>
#include "solver/banded_ipm.hpp"
#include "solver/banded_lp.hpp"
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

TEST(Solvers, BandedLPMatchesBruteForceOnSmallProblems) {
  std::mt19937 gen(7);
  std::normal_distribution<double> nd;
  solver::BandedLP lp;
  const int n = 3, W = solver::BandedLP::kWidth;
  for (int trial = 0; trial < 60; ++trial) {
    lp.reset(n);
    std::vector<std::vector<double>> dense;
    std::vector<double> rhs;
    auto add = [&](Eigen::Index start, std::array<double, 4> c, double r) {
      lp.addRow(start, c.data(), r);
      std::vector<double> row(n, 0.0);
      for (int w = 0; w < W; ++w)
        if (start + w >= 0 && start + w < n) row[start + w] = c[w];
      dense.push_back(row);
      rhs.push_back(r);
    };
    // Box 0 <= x <= 2 (keeps the problem bounded), then random rows that are
    // satisfied at x = 0.5.
    for (int j = 0; j < n; ++j) {
      add(j, {1, 0, 0, 0}, 2);
      add(j, {-1, 0, 0, 0}, 0);
    }
    for (int r = 0; r < 8; ++r) {
      const Eigen::Index start = static_cast<int>(gen() % 4) - 1;
      std::array<double, 4> c{nd(gen), nd(gen), nd(gen), nd(gen)};
      double at_half = 0;
      for (int w = 0; w < W; ++w) {
        if (start + w < 0 || start + w >= n) c[w] = 0;
        at_half += 0.5 * c[w];
      }
      add(start, c, at_half + std::abs(nd(gen)));
    }
    Eigen::VectorXd f(n);
    for (int j = 0; j < n; ++j) f[j] = nd(gen);
    Eigen::MatrixXd A(dense.size(), n);
    for (std::size_t r = 0; r < dense.size(); ++r)
      for (int j = 0; j < n; ++j) A(r, j) = dense[r][j];
    const Eigen::VectorXd b = Eigen::Map<Eigen::VectorXd>(rhs.data(), rhs.size());
    const double ref = -bruteForceMax(-f, A, b);
    Vector x = Vector::Zero(n);
    EXPECT_EQ(lp.solve(f, x), solver::BandedLP::Status::Optimal);
    EXPECT_NEAR(f.dot(x), ref, 1e-6 * (1 + std::abs(ref)));
    EXPECT_TRUE(((A * x - b).array() <= 1e-7).all());
  }
}

namespace {
// x_i in [0, 1 + 0.1 i], x_{i+1} - x_i <= step. Optionally add loose upper bounds.
void buildChain(solver::BandedLP& lp, int n, double step, double looseBound = infty) {
  lp.reset(n);
  for (int i = 0; i < n; ++i) {
    const double up[4] = {1, 0, 0, 0}, lo[4] = {-1, 0, 0, 0};
    lp.addRow(i, up, 1 + 0.1 * i);
    lp.addRow(i, lo, 0);
    if (std::isfinite(looseBound)) lp.addRow(i, up, looseBound);
    if (i + 1 < n) {
      const double d[4] = {-1, 1, 0, 0};
      lp.addRow(i, d, step);
    }
  }
}
}  // namespace

TEST(Solvers, BandedLPScalesToLongChains) {
  const int n = 2000;
  solver::BandedLP lp;
  buildChain(lp, n, 0.05);
  Vector x = Vector::Zero(n);
  EXPECT_EQ(lp.solve(-Vector::Ones(n), x), solver::BandedLP::Status::Optimal);
  for (int i = 0; i < n; ++i) EXPECT_NEAR(x[i], 1 + 0.05 * i, 1e-6);
}

TEST(Solvers, BandedLPSeparableAbsoluteValueCosts) {
  // min sum_i f_i x_i + w_i |x_i - d_i| over the box [0, 1]^n: x_i is d_i
  // when |f_i| < w_i and a bound otherwise. The weights span two orders of
  // magnitude.
  std::mt19937 gen(23);
  std::uniform_real_distribution<double> ud(0, 1);
  solver::BandedLP lp;
  for (int n : {1, 2, 5, 6, 7, 40}) {
    lp.reset(n);
    Vector f(n), expected(n);
    for (int i = 0; i < n; ++i) {
      const double up[4] = {1, 0, 0, 0}, lo[4] = {-1, 0, 0, 0};
      lp.addRow(i, up, 1);
      lp.addRow(i, lo, 0);
      const double w = std::pow(10.0, -1 + 2 * ud(gen)), d = 0.1 + 0.8 * ud(gen);
      const double c = i % 2 ? -2.0 : 0.5;  // w |c x - c d| = w |c| |x - d|
      lp.addAbsoluteCost(i, &c, c * d, w / std::abs(c), 1);
      switch (i % 3) {
        case 0:
          f[i] = (2 * ud(gen) - 1) * 0.9 * w;
          expected[i] = d;
          break;
        case 1:
          f[i] = (1.1 + ud(gen)) * w;
          expected[i] = 0;
          break;
        default:
          f[i] = -(1.1 + ud(gen)) * w;
          expected[i] = 1;
          break;
      }
    }
    EXPECT_EQ(lp.nbAbsoluteCosts(), n);
    for (double start : {-2.0, 0.5, 3.0}) {
      Vector x = Vector::Constant(n, start);
      EXPECT_EQ(lp.solve(f, x), solver::BandedLP::Status::Optimal);
      EXPECT_LT((x - expected).cwiseAbs().maxCoeff(), 1e-6);
    }
  }
}

TEST(Solvers, BandedLPAbsoluteValueCostsMatchKKTSolutions) {
  // Term i is w_i |c_i^T x - d_i| with c_i on the columns i, ..., i + 5, so
  // that the matrix C of the c_i is triangular and nonsingular. All terms
  // vanish at the expected point and f = -C^T g with subgradients
  // |g_i| < w_i: the point is the unique minimizer, at a kink of every
  // term. Additional terms that do not vanish there act as linear costs.
  std::mt19937 gen(29);
  std::normal_distribution<double> nd;
  std::uniform_real_distribution<double> ud(0, 1);
  solver::BandedLP lp;
  for (int n : {1, 3, 6, 11, 32}) {
    lp.reset(n);
    Vector expected(n), f = Vector::Zero(n);
    for (int i = 0; i < n; ++i) expected[i] = 0.2 + 0.6 * ud(gen);
    for (int i = 0; i < n; ++i) {
      const double up[4] = {1, 0, 0, 0}, lo[4] = {-1, 0, 0, 0};
      lp.addRow(i, up, 1);
      lp.addRow(i, lo, 0);
      const int width = std::min(6, n - i);
      double c[6]{};
      Vector row = Vector::Zero(n);
      for (int w = 0; w < width; ++w) row[i + w] = c[w] = nd(gen);
      row[i] = c[0] = c[0] < 0 ? c[0] - 1 : c[0] + 1;
      const double weight = std::pow(10.0, -2 + 4 * ud(gen));
      lp.addAbsoluteCost(i, c, row.dot(expected), weight, width);
      f -= (1.6 * ud(gen) - 0.8) * weight * row;
      if (i % 4 == 0) {
        // Inactive term: its gradient at the expected point is sign * w * c.
        double e[6]{};
        Vector other = Vector::Zero(n);
        for (int w = 0; w < width; ++w) other[i + w] = e[w] = nd(gen);
        const double sign = i % 8 ? 1 : -1;
        lp.addAbsoluteCost(i, e, other.dot(expected) - sign * (0.5 + ud(gen)), 0.3, width);
        f -= sign * 0.3 * other;
      }
      // Costs of weight zero are dropped.
      lp.addAbsoluteCost(i, c, 0.0, 0.0, width);
    }
    EXPECT_EQ(lp.nbAbsoluteCosts(), n + (n + 3) / 4);
    for (double start : {-2.0, 0.5, 3.0}) {
      Vector x = Vector::Constant(n, start);
      EXPECT_EQ(lp.solve(f, x), solver::BandedLP::Status::Optimal);
      EXPECT_LT((x - expected).cwiseAbs().maxCoeff(), 1e-6);
    }
    // reset must clear the costs.
    lp.reset(n);
    EXPECT_EQ(lp.nbAbsoluteCosts(), 0);
    for (int i = 0; i < n; ++i) {
      const double up[4] = {1, 0, 0, 0}, lo[4] = {-1, 0, 0, 0};
      lp.addRow(i, up, 1);
      lp.addRow(i, lo, 0);
    }
    Vector x = Vector::Zero(n);
    EXPECT_EQ(lp.solve(-Vector::Ones(n), x), solver::BandedLP::Status::Optimal);
    EXPECT_LT((x - Vector::Ones(n)).cwiseAbs().maxCoeff(), 1e-7);
  }
}

TEST(Solvers, BandedLPTotalVariationAndInvalidInputs) {
  // min sum_i |x_i - y_i| + w sum_i |x_{i+1} - x_i| with a step signal y
  // carrying one outlier. Flattening the outlier saves 2 w of variation
  // per unit of misfit and flattening the step (of 12 samples) w per 12
  // units, so for 1/2 < w < 12 the minimizer is the step without the
  // outlier.
  const int n = 30;
  solver::BandedLP lp;
  lp.reset(n);
  Vector y(n), expected(n);
  for (int i = 0; i < n; ++i) {
    expected[i] = i < 12 ? 0.25 : 0.75;
    y[i] = i == 20 ? 0.95 : expected[i];
    const double up[4] = {1, 0, 0, 0}, lo[4] = {-1, 0, 0, 0}, one = 1;
    lp.addRow(i, up, 1);
    lp.addRow(i, lo, 0);
    lp.addAbsoluteCost(i, &one, y[i], 1.0, 1);
    const double diff[2] = {-1, 1};
    if (i + 1 < n) lp.addAbsoluteCost(i, diff, 0.0, 0.8, 2);
  }
  Vector x = Vector::Constant(n, 0.5);
  EXPECT_EQ(lp.solve(Vector::Zero(n), x), solver::BandedLP::Status::Optimal);
  EXPECT_LT((x - expected).cwiseAbs().maxCoeff(), 1e-6);

  const double c[7] = {1, 1, 1, 1, 1, 1, 1};
  const double bad[2] = {1, std::numeric_limits<double>::quiet_NaN()};
  EXPECT_ANY_THROW(lp.addAbsoluteCost(-1, c, 0.0, 1.0));
  EXPECT_ANY_THROW(lp.addAbsoluteCost(n, c, 0.0, 1.0));
  EXPECT_ANY_THROW(lp.addAbsoluteCost(0, c, 0.0, 1.0, 7));
  EXPECT_ANY_THROW(lp.addAbsoluteCost(0, c, 0.0, 1.0, 0));
  EXPECT_ANY_THROW(lp.addAbsoluteCost(0, c, 0.0, -1.0));
  EXPECT_ANY_THROW(lp.addAbsoluteCost(0, c, infty, 1.0));
  EXPECT_ANY_THROW(lp.addAbsoluteCost(0, bad, 0.0, 1.0, 2));

  // A rejected cost must leave the coefficients of the next cost intact.
  const double one = 1;
  const int end = n - 1;
  lp.addAbsoluteCost(end, &one, 0.1, 20.0, 1);
  EXPECT_EQ(lp.solve(Vector::Zero(n), x), solver::BandedLP::Status::Optimal);
  EXPECT_NEAR(x[end], 0.1, 1e-6);
}

TEST(Solvers, BandedLPMaintainsAccuracyWithLargeSlacksAndInfeasibleStarts) {
  // The upper bound at x_0 and each adjacent difference determine the
  // unique optimum. Loose redundant bounds produce a wide range of s/y
  // near convergence, exercising the direct primal slack directions.
  const int n = 32;
  solver::BandedLP lp;
  lp.options().tolerance = 1e-10;
  const Vector f = -Vector::Ones(n);
  for (double slack : {1.0, 1e3, 1e6}) {
    buildChain(lp, n, 0.02, slack + 10);
    for (double start : {0.0, -10.0, 10.0, 1e3}) {
      Vector x = Vector::Constant(n, start);
      EXPECT_EQ(lp.solve(f, x), solver::BandedLP::Status::Optimal);
      EXPECT_TRUE(x.allFinite());
      for (int i = 0; i < n; ++i) {
        EXPECT_NEAR(x[i], 1 + 0.02 * i, 1e-8);
        EXPECT_GE(x[i], -1e-9);
        EXPECT_LE(x[i], 1 + 0.1 * i + 1e-9);
        if (i + 1 < n) EXPECT_LE(x[i + 1] - x[i], 0.02 + 1e-9);
      }
    }
  }
}

TEST(Solvers, BandedLPRejectsInfeasibilityRegardlessOfOtherRowScales) {
  // y <= 0 and y >= 1 contradict each other for every x. The objective and
  // the upper bound on x give a large scale unrelated to those rows, which
  // must not set their tolerance.
  solver::BandedLP lp;
  lp.reset(2);
  const double positive[4] = {1, 0, 0, 0}, negative[4] = {-1, 0, 0, 0};
  lp.addRow(0, positive, 1e12);
  lp.addRow(1, positive, 0);
  lp.addRow(1, negative, -1);
  Vector objective(2), point(2);
  objective << -1, 0;
  point << 1e12, 0;
  EXPECT_NE(lp.solve(objective, point), solver::BandedLP::Status::Optimal);
}

TEST(Solvers, BandedLPFeasibilityRejectsNonfiniteRows) {
  using LP = solver::BandedLP;
  LP lp;
  LP::WarmStart warm;
  lp.reset(1);
  const double unit[4] = {1, 0, 0, 0};
  lp.addRow(0, unit, 1);
  Vector x = Vector::Constant(1, std::numeric_limits<double>::quiet_NaN());
  EXPECT_EQ(lp.solve(Vector::Zero(1), x, &warm), LP::Status::NumericalFailure);
  EXPECT_FALSE(warm.valid());

  // Finite inputs can also overflow during A*x, cancelling to NaN.
  lp.reset(2);
  const double huge[4] = {1e308, -1e308, 0, 0};
  lp.addRow(0, huge, -1);
  x = Vector::Constant(2, 2);
  EXPECT_EQ(lp.solve(Vector::Zero(2), x, &warm), LP::Status::NumericalFailure);
  EXPECT_FALSE(warm.valid());

  // NaN right-hand side and NaN row coefficients must also fail.
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  lp.reset(1);
  lp.addRow(0, unit, qnan);
  x = Vector::Zero(1);
  EXPECT_EQ(lp.solve(Vector::Zero(1), x, &warm), LP::Status::NumericalFailure);
  EXPECT_FALSE(warm.valid());

  lp.reset(1);
  const double nanCoef[4] = {qnan, 0, 0, 0};
  lp.addRow(0, nanCoef, 1);
  x = Vector::Zero(1);
  EXPECT_EQ(lp.solve(Vector::Zero(1), x, &warm), LP::Status::NumericalFailure);
  EXPECT_FALSE(warm.valid());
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

TEST(Solvers, BandedLPGondzioCorrectorsReduceIterationsOnDegenerateProblems) {
  // Long coupled banded chains with tight 1st/2nd/3rd differences, wide
  // redundant slacks and width-6 absolute-value costs: Gondzio multiple
  // centrality correctors should match Mehrotra's optimum while taking fewer
  // interior-point iterations overall.
  auto buildDegenerateChain = [](solver::BandedLP& lp, int n) {
    lp.reset(n);
    for (int i = 0; i < n; ++i) {
      const double up[4] = {1, 0, 0, 0}, lo[4] = {-1, 0, 0, 0};
      lp.addRow(i, up, 1.0 + 0.1 * i);
      lp.addRow(i, lo, 0.0);
      lp.addRow(i, up, 1e4 + 10.0);
      if (i + 1 < n) {
        const double d1[4] = {-1, 1, 0, 0}, d2[4] = {1, -1, 0, 0};
        lp.addRow(i, d1, 0.05);
        lp.addRow(i, d2, 0.05);
      }
      if (i + 2 < n) {
        const double c1[4] = {1, -2, 1, 0}, c2[4] = {-1, 2, -1, 0};
        lp.addRow(i, c1, 0.002);
        lp.addRow(i, c2, 0.002);
      }
      if (i + 3 < n) {
        const double j1[4] = {-1, 3, -3, 1}, j2[4] = {1, -3, 3, -1};
        lp.addRow(i, j1, 0.001);
        lp.addRow(i, j2, 0.001);
      }
      const double one = 1.0;
      if (i % 5 == 0) lp.addAbsoluteCost(i, &one, 0.5 + 0.02 * i, 0.1, 1);
    }
  };
  int itsMehrotra = 0, itsGondzio = 0;
  for (int n : {400, 1000}) {
    solver::BandedLP lp0, lp2;
    lp0.options().max_correctors = 0;
    lp2.options().max_correctors = 2;
    buildDegenerateChain(lp0, n);
    buildDegenerateChain(lp2, n);
    const Vector f = -Vector::Ones(n);
    Vector x0 = Vector::Zero(n), x2 = Vector::Zero(n);
    EXPECT_EQ(lp0.solve(f, x0), solver::BandedLP::Status::Optimal);
    EXPECT_EQ(lp2.solve(f, x2), solver::BandedLP::Status::Optimal);
    EXPECT_TRUE(x2.allFinite());
    EXPECT_NEAR(f.dot(x2), f.dot(x0), 1e-6 * (1 + std::abs(f.dot(x0))));
    itsMehrotra += lp0.iterations();
    itsGondzio += lp2.iterations();
  }
  // Coupled random banded LPs with width-6 absolute-value costs.
  std::mt19937 gen(123);
  std::normal_distribution<double> nd;
  for (int trial = 0; trial < 12; ++trial) {
    const int n = 300;
    solver::BandedLP lp0, lp2;
    lp0.options().max_correctors = 0;
    lp2.options().max_correctors = 2;
    lp0.reset(n);
    lp2.reset(n);
    const Vector xtrue = Vector::Ones(n);
    for (int i = 0; i < n; ++i) {
      const double up[4] = {1, 0, 0, 0}, lo[4] = {-1, 0, 0, 0};
      lp0.addRow(i, up, 3.0);
      lp0.addRow(i, lo, 0.0);
      lp2.addRow(i, up, 3.0);
      lp2.addRow(i, lo, 0.0);
      for (int r = 0; r < 6; ++r) {
        double c[4] = {nd(gen), nd(gen), nd(gen), nd(gen)};
        if (i + 3 >= n)
          for (int w = n - i; w < 4; ++w) c[w] = 0;
        double rhs = 0;
        for (int w = 0; w < 4; ++w)
          if (i + w < n) rhs += c[w] * xtrue[i + w];
        const double b = rhs + 0.01 * std::abs(nd(gen));
        lp0.addRow(i, c, b);
        lp2.addRow(i, c, b);
      }
      if (i + 5 < n) {
        const double c6[6] = {1, -2, 1, -1, 2, -1};
        lp0.addAbsoluteCost(i, c6, 0.0, 0.05, 6);
        lp2.addAbsoluteCost(i, c6, 0.0, 0.05, 6);
      }
    }
    Vector f(n);
    for (int i = 0; i < n; ++i) f[i] = nd(gen);
    Vector x0 = Vector::Constant(n, 0.2), x2 = x0;
    EXPECT_EQ(lp0.solve(f, x0), solver::BandedLP::Status::Optimal);
    EXPECT_EQ(lp2.solve(f, x2), solver::BandedLP::Status::Optimal);
    EXPECT_NEAR(f.dot(x2), f.dot(x0), 1e-5 * (1 + std::abs(f.dot(x0))));
    itsMehrotra += lp0.iterations();
    itsGondzio += lp2.iterations();
  }
  std::cout << "    Gondzio iterations: " << itsGondzio << " vs Mehrotra " << itsMehrotra << "\n";
  EXPECT_LT(itsGondzio, itsMehrotra);

  // Exact one-sided L1 hinge penalty max(0, c^T x - rhs) = 0.5(|c^T x - rhs| +
  // c^T x - rhs) recovers the minimum-violation point on an otherwise
  // conflicting system (the encoding used by TOPPRA3 elastic Phase 2).
  {
    solver::BandedLP lp;
    lp.reset(2);
    const double up[4] = {1, 0, 0, 0}, lo[4] = {-1, 0, 0, 0};
    // Box: x0 in [0, 1], x1 in [0, 1].
    lp.addRow(0, up, 1.0);
    lp.addRow(0, lo, 0.0);
    lp.addRow(1, up, 1.0);
    lp.addRow(1, lo, 0.0);
    // Soft conflicting constraints: x0 + x1 <= 0.4 and -(x0 + x1) <= -1.2
    // (weighted 20 vs 5) plus small linear cost -x0 - 0.5 x1: the stronger
    // constraint x0 + x1 <= 0.4 must bind tightly (x0 + x1 = 0.4), and within
    // that line -x0 - 0.5 x1 picks (0.4, 0.0).
    Vector f(2);
    f << -1.0, -0.5;
    const double c1[4] = {1, 1, 0, 0};
    const double c2[4] = {-1, -1, 0, 0};
    const double w1 = 20.0, w2 = 5.0;
    f[0] += 0.5 * w1 * c1[0] + 0.5 * w2 * c2[0];
    f[1] += 0.5 * w1 * c1[1] + 0.5 * w2 * c2[1];
    lp.addAbsoluteCost(0, c1, 0.4, 0.5 * w1, 2);
    lp.addAbsoluteCost(0, c2, -1.2, 0.5 * w2, 2);
    Vector x = Vector::Constant(2, 0.5);
    EXPECT_EQ(lp.solve(f, x), solver::BandedLP::Status::Optimal);
    EXPECT_NEAR(x[0], 0.4, 1e-6);
    EXPECT_NEAR(x[1], 0.0, 1e-6);
  }

  // An unconstrained LP with zero rows fails cleanly instead of producing NaN.
  {
    solver::BandedLP empty;
    empty.reset(2);
    Vector x = Vector::Zero(2);
    EXPECT_EQ(empty.solve(Vector::Ones(2), x), solver::BandedLP::Status::NumericalFailure);
  }

  // Starting far from the feasible region induces massive step cancellation in
  // incremental A * x updates; recomputing A * x before Optimal keeps true
  // primal feasibility within tolerance.
  {
    solver::BandedLP lp;
    lp.reset(3);
    const double up[4] = {1, 0, 0, 0}, lo[4] = {-1, 0, 0, 0};
    for (int i = 0; i < 3; ++i) {
      lp.addRow(i, up, 1.0);
      lp.addRow(i, lo, 0.0);
    }
    const double sumRow[4] = {1, 1, 1, 0};
    lp.addRow(0, sumRow, 1.5);
    Vector f(3);
    f << -3.0, -2.0, -1.0;
    Vector x = Vector::Constant(3, 1e12);
    EXPECT_EQ(lp.solve(f, x), solver::BandedLP::Status::Optimal);
    EXPECT_GE(x.minCoeff(), -1e-7);
    EXPECT_LE(x.maxCoeff(), 1.0 + 1e-7);
    EXPECT_LE(x.sum(), 1.5 + 1e-7);
    EXPECT_NEAR(x[0], 1.0, 1e-6);
    EXPECT_NEAR(x[1], 0.5, 1e-6);
    EXPECT_NEAR(x[2], 0.0, 1e-6);
  }
}

TEST(Solvers, BandedLPNativeBoundsMatchExplicitRows) {
  std::mt19937 gen(101);
  std::normal_distribution<double> nd;
  for (int n : {1, 3, 6, 15}) {
    solver::BandedLP lpRows, lpBounds;
    lpRows.reset(n);
    lpBounds.reset(n);
    Vector lb(n), ub(n);
    for (int j = 0; j < n; ++j) {
      lb[j] = -1.0 + 0.1 * (j % 3);
      ub[j] = lb[j] + 1.5 + 0.2 * (j % 4);
      const double up[4] = {1, 0, 0, 0}, lo[4] = {-1, 0, 0, 0};
      lpRows.addRow(j, up, ub[j]);
      lpRows.addRow(j, lo, -lb[j]);
    }
    lpBounds.setVariableBounds(lb, ub);
    const Vector mid = 0.5 * (lb + ub);
    for (int r = 0; r < 3 * n; ++r) {
      const Eigen::Index start = static_cast<int>(gen() % n);
      std::array<double, 4> c{nd(gen), nd(gen), nd(gen), nd(gen)};
      double atMid = 0;
      for (int w = 0; w < solver::BandedLP::kWidth; ++w) {
        if (start + w >= n) c[w] = 0;
        if (start + w < n) atMid += c[w] * mid[start + w];
      }
      const double rhs = atMid + 0.2 + std::abs(nd(gen));
      lpRows.addRow(start, c.data(), rhs);
      lpBounds.addRow(start, c.data(), rhs);
    }
    if (n >= 6) {
      const double c6[6] = {0.5, -0.3, 0.2, -0.4, 0.1, 0.3};
      lpRows.addAbsoluteCost(0, c6, 0.2, 1.5, 6);
      lpBounds.addAbsoluteCost(0, c6, 0.2, 1.5, 6);
    }
    Vector f(n);
    for (int j = 0; j < n; ++j) f[j] = nd(gen);
    Vector xRows = mid, xBounds = mid;
    ASSERT_EQ(lpRows.solve(f, xRows), solver::BandedLP::Status::Optimal);
    ASSERT_EQ(lpBounds.solve(f, xBounds), solver::BandedLP::Status::Optimal);
    EXPECT_TRUE(xBounds.isApprox(xRows, 1e-7));
    EXPECT_EQ(lpBounds.iterations(), lpRows.iterations());
  }
  solver::BandedLP bad;
  bad.reset(2);
  Vector lb(2), ub(2);
  lb << 1.0, 0.0;
  ub << 0.5, 1.0;
  EXPECT_THROW(bad.setVariableBounds(lb, ub), std::invalid_argument);
  EXPECT_THROW(bad.setVariableBounds(Vector::Zero(1), Vector::Ones(1)), std::invalid_argument);
}

TEST(Solvers, BandedLPAbortsDivergingSolveWhenEnabled) {
  // Strongly infeasible LP: x >= 1 and x <= -1 with tight objective.
  solver::BandedLP lp;
  lp.reset(2);
  const double pos[4] = {1, 0, 0, 0};
  const double neg[4] = {-1, 0, 0, 0};
  lp.addRow(0, pos, -1.0);
  lp.addRow(0, neg, -1.0);
  lp.addRow(1, pos, -1.0);
  lp.addRow(1, neg, -1.0);
  const Vector f = Vector::Constant(2, 1.0);

  Vector xDefault = Vector::Zero(2);
  lp.options().tolerance = 1e-6;
  lp.options().max_correctors = 0;
  lp.options().abort_on_divergence = false;
  EXPECT_EQ(lp.solve(f, xDefault), solver::BandedLP::Status::NumericalFailure);
  const int defaultIters = lp.iterations();
  EXPECT_GT(defaultIters, 6);
  EXPECT_LT(defaultIters, 25);

  Vector xAbort = Vector::Zero(2);
  lp.options().abort_on_divergence = true;
  EXPECT_EQ(lp.solve(f, xAbort), solver::BandedLP::Status::NumericalFailure);
  EXPECT_GE(lp.iterations(), 6);
  EXPECT_LT(lp.iterations(), defaultIters);

  // Feasible LP must still converge to the same optimum when enabled.
  solver::BandedLP feasible;
  feasible.reset(2);
  feasible.addRow(0, pos, 2.0);
  feasible.addRow(0, neg, 0.0);
  feasible.addRow(1, pos, 3.0);
  feasible.addRow(1, neg, 0.0);
  Vector xRef = Vector::Ones(2), xOpt = Vector::Ones(2);
  feasible.options().tolerance = 1e-8;
  feasible.options().abort_on_divergence = false;
  ASSERT_EQ(feasible.solve(-f, xRef), solver::BandedLP::Status::Optimal);
  feasible.options().abort_on_divergence = true;
  ASSERT_EQ(feasible.solve(-f, xOpt), solver::BandedLP::Status::Optimal);
  EXPECT_TRUE(xOpt.isApprox(xRef, 1e-7));
}

TEST(Solvers, BandedLPQuadraticCostMatchesExactOptimum) {
  // Width-4 constrained QP: min -2 x0 - x1 + 0.5 * 2 * (x0 - 0.5)^2 + 0.5 * 4 * (x0 + x1 - 1)^2
  // subject to x0 in [0, 2], x1 in [0, 2], x0 + x1 <= 1.2.
  // Unconstrained minimizer satisfies:
  //   -2 + 2(x0 - 0.5) + 4(x0 + x1 - 1) = 0  =>  6 x0 + 4 x1 = 7
  //   -1 + 4(x0 + x1 - 1) = 0                =>  4 x0 + 4 x1 = 5  =>  x0 = 1, x1 = 0.25 (x0+x1=1.25 > 1.2).
  // So x0 + x1 = 1.2 binds: minimizing -2 x0 - (1.2 - x0) + (x0 - 0.5)^2 + 2*(0.2)^2
  // gives -1 + 2(x0 - 0.5) = 0 => x0 = 1.0, x1 = 0.2.
  {
    solver::BandedLP qp;
    qp.reset(2);
    qp.setVariableBounds(Vector::Zero(2), Vector::Constant(2, 2.0));
    const double sumRow[4] = {1, 1, 0, 0};
    qp.addRow(0, sumRow, 1.2);
    const double c0[4] = {1, 0, 0, 0};
    qp.addQuadraticCost(0, c0, 0.5, 2.0, 1);
    qp.addQuadraticCost(0, sumRow, 1.0, 4.0, 2);
    Vector f(2);
    f << -2.0, -1.0;
    Vector x = Vector::Constant(2, 0.5);
    qp.options().tolerance = 1e-9;
    ASSERT_EQ(qp.solve(f, x), solver::BandedLP::Status::Optimal);
    EXPECT_NEAR(x[0], 1.0, 1e-7);
    EXPECT_NEAR(x[1], 0.2, 1e-7);
  }

  // Width-6 banded QP with strictly interior optimum matches dense linear solve Q x + f = 0,
  // and warm-starting from the optimum converges cleanly.
  {
    constexpr int n = 10;
    solver::BandedLP qp;
    qp.reset(n);
    qp.setVariableBounds(Vector::Constant(n, -10.0), Vector::Constant(n, 10.0));
    Matrix Q = Matrix::Zero(n, n);
    Vector f = Vector::LinSpaced(n, -1.0, 1.5);
    Vector qLin = Vector::Zero(n);
    const double c6[6] = {1.0, -1.5, 0.5, -0.5, 1.5, -1.0};
    for (int i = 0; i < n; ++i) {
      const double one = 1.0;
      const double d = 0.2 * i;
      qp.addQuadraticCost(i, &one, d, 2.0, 1);
      Q(i, i) += 2.0;
      qLin[i] -= 2.0 * d;
      if (i + 5 < n) {
        const double w = 0.5, t = 0.1 * i;
        qp.addQuadraticCost(i, c6, t, w, 6);
        for (int a = 0; a < 6; ++a) {
          qLin[i + a] -= w * t * c6[a];
          for (int b = 0; b < 6; ++b) Q(i + a, i + b) += w * c6[a] * c6[b];
        }
      }
    }
    const Vector xExact = Q.ldlt().solve(-(f + qLin));
    Vector x = Vector::Zero(n);
    solver::BandedLP::WarmStart warm;
    qp.options().tolerance = 1e-9;
    ASSERT_EQ(qp.solve(f, x, &warm), solver::BandedLP::Status::Optimal);
    EXPECT_TRUE(x.isApprox(xExact, 1e-6));
    ASSERT_TRUE(warm.valid());
    Vector xWarm = Vector::Zero(n);
    ASSERT_EQ(qp.solve(f, xWarm, &warm), solver::BandedLP::Status::Optimal);
    EXPECT_TRUE(xWarm.isApprox(xExact, 1e-6));
  }

  // Invalid quadratic cost inputs throw.
  {
    solver::BandedLP qp;
    qp.reset(4);
    const double one = 1.0;
    EXPECT_THROW(qp.addQuadraticCost(0, &one, 0.0, -1.0, 1), std::invalid_argument);
    EXPECT_THROW(qp.addQuadraticCost(0, &one, infty, 1.0, 1), std::invalid_argument);
  }
}

TEST(Solvers, BandedIPMSolvesLinearNonlinearAndPhaseI) {
  solver::BandedIPM::Problem prob;
  prob.nFree = 4;
  prob.rUpper = Vector::Constant(4, 10.0);
  for (int j = 0; j < 4; ++j) {
    solver::BandedIPM::ObjSample os;
    os.span = 0;
    os.b[static_cast<std::size_t>(j)] = 1.0;
    os.w = 1.0;
    prob.obj.push_back(os);
  }

  // Paired linear row: -1.0 <= r0 + r1 + r2 + r3 <= 4.0 (unique optimum at r = [1, 1, 1, 1]).
  prob.nLinP = 1;
  prob.linPCol = {0};
  for (int d = 0; d < 4; ++d) prob.linPA[d] = {1.0};
  prob.linPRhsHi = {4.0};
  prob.linPRhsLo = {1.0};

  // One-sided linear row: r0 - r1 <= 0.5 (inactive at optimum).
  prob.nLin1 = 1;
  prob.lin1Col = {0};
  prob.lin1A[0] = {1.0};
  prob.lin1A[1] = {-1.0};
  prob.lin1A[2] = {0.0};
  prob.lin1A[3] = {0.0};
  prob.lin1Rhs = {0.5};

  solver::BandedIPM ipm;
  solver::BandedIPM::Options opts;
  opts.tolerance = 1e-8;
  opts.max_iterations = 80;
  opts.initial_mu_scale = 1.0;

  // Rejects an infeasible initial iterate.
  Vector rBad = Vector::Constant(4, 2.0);
  EXPECT_EQ(ipm.solve(prob, rBad, opts), solver::BandedIPM::Status::InitialInfeasible);

  // Solves the linear-constrained convex problem to the analytic optimum.
  Vector r = Vector::Constant(4, 0.5);
  EXPECT_EQ(ipm.solve(prob, r, opts), solver::BandedIPM::Status::Optimal);
  EXPECT_GT(ipm.iterations(), 0);
  EXPECT_TRUE(r.isApprox(Vector::Constant(4, 1.0), 1e-5)) << r.transpose();

  // Add paired 3rd-order nonlinear constraint: |sqrt(r0) * r0| <= 0.512 => r0 <= 0.64.
  // Remaining sum 3.36 splits evenly across r1 = r2 = r3 = 1.12.
  prob.nNlSmp = 1;
  prob.nlSmpCol = {0};
  prob.nlSmpB[0] = {1.0};
  prob.nlSmpB[1] = {0.0};
  prob.nlSmpB[2] = {0.0};
  prob.nlSmpB[3] = {0.0};
  prob.nNlP = 1;
  prob.nlPCol = {0};
  prob.nlPSmp = {0};
  prob.nlPB[0] = {1.0};
  prob.nlPB[1] = {0.0};
  prob.nlPB[2] = {0.0};
  prob.nlPB[3] = {0.0};
  prob.nlPP[0] = {1.0};
  prob.nlPP[1] = {0.0};
  prob.nlPP[2] = {0.0};
  prob.nlPP[3] = {0.0};
  prob.nlPE = {0.0};
  prob.nlPRhsHi = {0.512};
  prob.nlPRhsLo = {0.512};

  Vector rNl = Vector::Constant(4, 0.2);
  EXPECT_EQ(ipm.solve(prob, rNl, opts), solver::BandedIPM::Status::Optimal);
  Vector rExpected(4);
  rExpected << 0.64, 1.12, 1.12, 1.12;
  EXPECT_TRUE(rNl.isApprox(rExpected, 1e-4)) << rNl.transpose();

  // Phase-I finds a strictly feasible point when rest-like scaling fails (r0 >= 0.3).
  prob.nLin1 = 2;
  prob.lin1Col.push_back(0);
  prob.lin1A[0].push_back(-1.0);
  prob.lin1A[1].push_back(0.0);
  prob.lin1A[2].push_back(0.0);
  prob.lin1A[3].push_back(0.0);
  prob.lin1Rhs.push_back(-0.3);

  Vector rPhaseI;
  solver::BandedIPM::PhaseIInfo info;
  ASSERT_TRUE(ipm.solvePhaseI(prob, Vector::Constant(4, 0.05), rPhaseI, &info));
  EXPECT_GT(rPhaseI[0], 0.3);
  EXPECT_LT(rPhaseI.sum(), 4.0);
  EXPECT_EQ(ipm.solve(prob, rPhaseI, opts), solver::BandedIPM::Status::Optimal);
  EXPECT_TRUE(rPhaseI.isApprox(rExpected, 1e-4)) << rPhaseI.transpose();

  // Phase-I reports infeasibility when constraints conflict (r0 >= 5.0 while sum <= 4.0).
  prob.lin1Rhs.back() = -5.0;
  Vector rInf;
  EXPECT_FALSE(ipm.solvePhaseI(prob, Vector::Constant(4, 0.2), rInf, &info));
  EXPECT_EQ(info.worstGroup, 0);
}

TEST(Solvers, BandedIPMHandlesBadlyScaledDiagonals) {
  // First 4 controls are capped at 1e-6 while the remaining 16 can reach 1e4.
  // Near optimality the Hessian diagonals span >1e16; global max-diagonal damping would stall
  // the large-bound controls completely, whereas Jacobi-equilibrated relative damping moves all
  // variables cleanly to their bounds.
  const int n = 20;
  solver::BandedIPM::Problem prob;
  prob.nFree = n;
  prob.rUpper = Vector::Constant(n, 1e6);
  for (int j = 0; j < n; ++j) {
    solver::BandedIPM::ObjSample os;
    const int c = std::clamp(j - 1, 0, n - 4);
    os.span = c;
    os.b[static_cast<std::size_t>(j - c)] = 1.0;
    os.w = 1.0;
    prob.obj.push_back(os);

    prob.lin1Col.push_back(c);
    for (int d = 0; d < 4; ++d) prob.lin1A[d].push_back(d == (j - c) ? 1.0 : 0.0);
    prob.lin1Rhs.push_back(j < 4 ? 1e-6 : 1e4);
  }
  prob.nLin1 = n;

  solver::BandedIPM ipm;
  solver::BandedIPM::Options opts;
  opts.tolerance = 1e-6;
  opts.max_iterations = 80;
  opts.initial_mu_scale = 1.0;

  Vector r(n);
  for (int j = 0; j < n; ++j) r[j] = (j < 4) ? 1e-7 : 1.0;
  EXPECT_EQ(ipm.solve(prob, r, opts), solver::BandedIPM::Status::Optimal);
  for (int j = 0; j < 4; ++j) EXPECT_NEAR(r[j], 1e-6, 1e-9);
  for (int j = 4; j < n; ++j) EXPECT_NEAR(r[j], 1e4, 50.0);
}
