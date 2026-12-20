#include <gtest/gtest.h>

#include <functional>
#include <iostream>
#include <random>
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

TEST(Solvers, BandedLPDispatchedKernelsMatchDefault) {
  const int n = 40;
  std::mt19937 gen(2026);
  std::normal_distribution<double> nd;
  Vector lb(n), ub(n), f(n);
  for (int j = 0; j < n; ++j) {
    lb[j] = -1.0 + 0.05 * (j % 5);
    ub[j] = lb[j] + 1.5 + 0.1 * (j % 4);
    f[j] = nd(gen);
  }
  const Vector mid = 0.5 * (lb + ub);
  struct RowData {
    Eigen::Index start;
    std::array<double, 4> coef;
    double rhs;
  };
  std::vector<RowData> rows;
  for (int r = 0; r < 4 * n; ++r) {
    const Eigen::Index start = static_cast<int>(gen() % n);
    std::array<double, 4> c{nd(gen), nd(gen), nd(gen), nd(gen)};
    double atMid = 0;
    for (int w = 0; w < solver::BandedLP::kWidth; ++w) {
      if (start + w >= n)
        c[w] = 0;
      else
        atMid += c[w] * mid[start + w];
    }
    rows.push_back({start, c, atMid + 0.2 + std::abs(nd(gen))});
  }
  auto configure = [&](solver::BandedLP& lp, solver::detail::KernelIsa isa, bool withAbs) {
    lp.setKernelIsa(isa);
    lp.reset(n);
    lp.setVariableBounds(lb, ub);
    for (const RowData& row : rows) lp.addRow(row.start, row.coef.data(), row.rhs);
    if (withAbs) {
      const double c4[4] = {0.4, -0.2, 0.3, -0.1};
      const double c6[6] = {0.5, -0.3, 0.2, -0.4, 0.1, 0.3};
      for (int k = 0; k + 6 <= n; k += 5) {
        lp.addAbsoluteCost(k, c4, 0.1, 0.8, 4);
        lp.addAbsoluteCost(k, c6, -0.1, 1.2, 6);
      }
    }
  };
  const solver::detail::KernelIsa activeIsa = solver::detail::detectKernelIsa();
  EXPECT_TRUE(solver::detail::kernelIsaCompiled(solver::detail::KernelIsa::Default));
  EXPECT_TRUE(solver::detail::kernelIsaCompiled(activeIsa));
  for (bool withAbs : {false, true}) {
    solver::BandedLP ref, dispatched;
    configure(ref, solver::detail::KernelIsa::Default, withAbs);
    configure(dispatched, activeIsa, withAbs);
    Vector xRef = mid, xDisp = mid;
    ASSERT_EQ(ref.solve(f, xRef), solver::BandedLP::Status::Optimal);
    ASSERT_EQ(dispatched.solve(f, xDisp), solver::BandedLP::Status::Optimal);
    EXPECT_LE((xDisp - xRef).cwiseAbs().maxCoeff(), 1e-10);
    EXPECT_EQ(dispatched.iterations(), ref.iterations());
  }
  // Degenerate chain with loose redundant bounds to exercise Gondzio centrality correctors.
  {
    const int chainN = 32;
    solver::BandedLP refChain, dispChain;
    refChain.setKernelIsa(solver::detail::KernelIsa::Default);
    dispChain.setKernelIsa(activeIsa);
    buildChain(refChain, chainN, 0.02, 1e6 + 10.0);
    buildChain(dispChain, chainN, 0.02, 1e6 + 10.0);
    const Vector fChain = -Vector::Ones(chainN);
    Vector xRef = Vector::Constant(chainN, -10.0);
    Vector xDisp = Vector::Constant(chainN, -10.0);
    ASSERT_EQ(refChain.solve(fChain, xRef), solver::BandedLP::Status::Optimal);
    ASSERT_EQ(dispChain.solve(fChain, xDisp), solver::BandedLP::Status::Optimal);
    EXPECT_LE((xDisp - xRef).cwiseAbs().maxCoeff(), 1e-10);
    EXPECT_EQ(dispChain.iterations(), refChain.iterations());
  }
}

namespace {

void expectVecClose(const std::vector<double>& got, const std::vector<double>& ref, double tol,
                    const char* label) {
  ASSERT_EQ(got.size(), ref.size()) << label;
  double maxRef = 1.0;
  for (double v : ref) {
    if (std::isfinite(v)) maxRef = std::max(maxRef, std::abs(v));
  }
  for (std::size_t idx = 0; idx < ref.size(); ++idx) {
    EXPECT_EQ(std::isfinite(got[idx]), std::isfinite(ref[idx])) << label << " idx=" << idx;
    if (std::isfinite(ref[idx])) {
      EXPECT_LE(std::abs(got[idx] - ref[idx]), tol * maxRef) << label << " idx=" << idx;
    }
  }
}

void expectScalarClose(double got, double ref, double tol, const char* label) {
  EXPECT_EQ(std::isfinite(got), std::isfinite(ref)) << label;
  if (std::isfinite(ref)) {
    const double scale = std::max(1.0, std::max(std::abs(got), std::abs(ref)));
    EXPECT_LE(std::abs(got - ref), tol * scale) << label;
  }
}

}  // namespace

TEST(Solvers, BandedLPKernelsMatchDefaultAcrossAllEdgeSizes) {
  using solver::detail::AbsCost;
  using solver::detail::BandedLPKernelOps;
  using solver::detail::detectKernelIsa;
  using solver::detail::KernelIsa;
  using solver::detail::kernelOpsFor;

  const KernelIsa detected = detectKernelIsa();
  const BandedLPKernelOps& refOps = kernelOpsFor(KernelIsa::Default);

  // Verify safe clamping: requesting an ISA above detected never crashes and returns detected.
  const BandedLPKernelOps& reqAvx512 = kernelOpsFor(KernelIsa::Avx512);
  const BandedLPKernelOps& reqAvx2 = kernelOpsFor(KernelIsa::Avx2);
  if (detected != KernelIsa::Avx512) {
    EXPECT_EQ(&reqAvx512, &kernelOpsFor(detected));
  }
  if (detected == KernelIsa::Default) {
    EXPECT_EQ(&reqAvx2, &refOps);
  }

  std::vector<KernelIsa> isasToTest;
  if (detected == KernelIsa::Avx512) {
    isasToTest = {KernelIsa::Avx2, KernelIsa::Avx512};
  } else {
    isasToTest = {detected};
  }

  std::mt19937 gen(4242);
  std::uniform_real_distribution<double> signedDist(-3.0, 3.0);
  std::uniform_real_distribution<double> posDist(0.05, 5.0);
  const std::vector<std::ptrdiff_t> sizes = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64, 65};

  for (KernelIsa testIsa : isasToTest) {
    const BandedLPKernelOps& ops = kernelOpsFor(testIsa);
    for (std::ptrdiff_t m : sizes) {
      const std::size_t ms = static_cast<std::size_t>(m);
      std::vector<double> axd(ms), bd(ms), sd(ms), yd(ms), adxd(ms), rpdIn(ms), ddIn(ms), zd(ms);
      std::vector<double> dsdIn(ms), dydIn(ms), tmpIn(ms);
      for (std::size_t idx = 0; idx < ms; ++idx) {
        axd[idx] = signedDist(gen);
        bd[idx] = signedDist(gen);
        sd[idx] = posDist(gen);
        yd[idx] = posDist(gen);
        adxd[idx] = signedDist(gen);
        rpdIn[idx] = signedDist(gen);
        ddIn[idx] = yd[idx] / sd[idx];
        zd[idx] = signedDist(gen);
        dsdIn[idx] = signedDist(gen);
        dydIn[idx] = signedDist(gen);
        tmpIn[idx] = signedDist(gen);
      }

      // 1. preparePredictor
      {
        std::vector<double> rpRef(ms), DRef(ms), tRef(ms), rpGot(ms), DGot(ms), tGot(ms);
        double gapRef = 0, rpnRef = 0, gapGot = 0, rpnGot = 0;
        refOps.preparePredictor(m, axd.data(), sd.data(), yd.data(), bd.data(), rpRef.data(),
                                DRef.data(), tRef.data(), gapRef, rpnRef);
        ops.preparePredictor(m, axd.data(), sd.data(), yd.data(), bd.data(), rpGot.data(),
                             DGot.data(), tGot.data(), gapGot, rpnGot);
        expectVecClose(rpGot, rpRef, 1e-12, "preparePredictor.rp");
        expectVecClose(DGot, DRef, 1e-12, "preparePredictor.D");
        expectVecClose(tGot, tRef, 1e-12, "preparePredictor.tmp");
        expectScalarClose(gapGot, gapRef, 1e-12, "preparePredictor.gap");
        expectScalarClose(rpnGot, rpnRef, 1e-12, "preparePredictor.rpNorm");
      }

      // 2. affineStep: (a) qmax > 1 & qmin < 0, (b) qmax <= 1 & qmin >= 0
      for (int regime = 0; regime < 2; ++regime) {
        std::vector<double> adxAff = adxd;
        if (regime == 0 && ms > 0) {
          adxAff[0] = 2.5 * sd[0] - rpdIn[0];
          if (ms > 1) adxAff[1] = -1.5 * sd[1] - rpdIn[1];
        } else if (regime == 1) {
          for (std::size_t idx = 0; idx < ms; ++idx) adxAff[idx] = 0.25 * sd[idx] - rpdIn[idx];
        }
        std::vector<double> dyRef(ms), dsRef(ms), dyGot(ms), dsGot(ms);
        double apRef = 0, adRef = 0, s1Ref = 0, s2Ref = 0, s3Ref = 0;
        double apGot = 0, adGot = 0, s1Got = 0, s2Got = 0, s3Got = 0;
        refOps.affineStep(m, adxAff.data(), rpdIn.data(), sd.data(), yd.data(), dyRef.data(),
                          dsRef.data(), apRef, adRef, s1Ref, s2Ref, s3Ref);
        ops.affineStep(m, adxAff.data(), rpdIn.data(), sd.data(), yd.data(), dyGot.data(),
                       dsGot.data(), apGot, adGot, s1Got, s2Got, s3Got);
        expectVecClose(dyGot, dyRef, 1e-11, "affineStep.dy");
        expectVecClose(dsGot, dsRef, 1e-11, "affineStep.ds");
        expectScalarClose(apGot, apRef, 1e-11, "affineStep.ap");
        expectScalarClose(adGot, adRef, 1e-11, "affineStep.ad");
        expectScalarClose(s1Got, s1Ref, 1e-11, "affineStep.S1");
        expectScalarClose(s2Got, s2Ref, 1e-11, "affineStep.S2");
        expectScalarClose(s3Got, s3Ref, 1e-11, "affineStep.S3");
      }

      // 3. correctorStep (exercise positive, zero, subnormal -1e-320, and normal negative steps)
      {
        std::vector<double> adxCorr = adxd, rpCorr = rpdIn, zCorr = zd;
        for (std::size_t idx = 0; idx < ms; ++idx) {
          switch (idx % 4) {
            case 0:  // ds > 0, dy > 0
              adxCorr[idx] = -0.5;
              rpCorr[idx] = 0.0;
              zCorr[idx] = -1.0;
              break;
            case 1:  // ds == 0, dy == 0
              adxCorr[idx] = 0.0;
              rpCorr[idx] = 0.0;
              zCorr[idx] = 0.0;
              break;
            case 2:  // ds = -1e-320, dy = -1e-320
              adxCorr[idx] = 1e-320;
              rpCorr[idx] = 0.0;
              zCorr[idx] = ddIn[idx] * 1e-320 + 1e-320;
              break;
            default:  // normal negative
              adxCorr[idx] = 0.8;
              rpCorr[idx] = 0.3;
              zCorr[idx] = ddIn[idx] * 1.1 + 0.7;
              break;
          }
        }
        std::vector<double> dyRef(ms), dsRef(ms), dyGot(ms), dsGot(ms);
        double apRef = 0, adRef = 0, apGot = 0, adGot = 0;
        refOps.correctorStep(m, adxCorr.data(), rpCorr.data(), ddIn.data(), sd.data(), yd.data(),
                             zCorr.data(), dyRef.data(), dsRef.data(), apRef, adRef);
        ops.correctorStep(m, adxCorr.data(), rpCorr.data(), ddIn.data(), sd.data(), yd.data(),
                          zCorr.data(), dyGot.data(), dsGot.data(), apGot, adGot);
        expectVecClose(dyGot, dyRef, 1e-12, "correctorStep.dy");
        expectVecClose(dsGot, dsRef, 1e-12, "correctorStep.ds");
        expectScalarClose(apGot, apRef, 1e-12, "correctorStep.ap");
        expectScalarClose(adGot, adRef, 1e-12, "correctorStep.ad");
      }

      // 4. centralityTarget (cover all 4 branches plus neutral band)
      {
        std::vector<double> sCt(ms), yCt(ms), dsCt(ms), dyCt(ms);
        for (std::size_t idx = 0; idx < ms; ++idx) {
          switch (idx % 5) {
            case 0:  // st < 0 && yt < 0 -> vt = -(st * yt)
              sCt[idx] = 0.1;
              dsCt[idx] = -1.0;
              yCt[idx] = 0.1;
              dyCt[idx] = -1.0;
              break;
            case 1:  // vt < lo_t
              sCt[idx] = 0.05;
              dsCt[idx] = 0.0;
              yCt[idx] = 0.5;
              dyCt[idx] = 0.0;
              break;
            case 2:  // vt > hi_t unclamped
              sCt[idx] = 1.0;
              dsCt[idx] = 0.0;
              yCt[idx] = 1.5;
              dyCt[idx] = 0.0;
              break;
            case 3:  // vt > hi_t clamped to -hi_t
              sCt[idx] = 2.0;
              dsCt[idx] = 0.0;
              yCt[idx] = 2.5;
              dyCt[idx] = 0.0;
              break;
            default:  // lo_t <= vt <= hi_t -> t = 0
              sCt[idx] = 0.5;
              dsCt[idx] = 0.0;
              yCt[idx] = 1.0;
              dyCt[idx] = 0.0;
              break;
          }
        }
        std::vector<double> tRef(ms), tGot(ms);
        const double tmaxRef = refOps.centralityTarget(
            m, sCt.data(), yCt.data(), dsCt.data(), dyCt.data(), tRef.data(), 0.5, 0.5, 0.2, 1.0);
        const double tmaxGot = ops.centralityTarget(m, sCt.data(), yCt.data(), dsCt.data(),
                                                    dyCt.data(), tGot.data(), 0.5, 0.5, 0.2, 1.0);
        expectVecClose(tGot, tRef, 1e-12, "centralityTarget.tmp");
        expectScalarClose(tmaxGot, tmaxRef, 1e-12, "centralityTarget.tmax");
      }

      // 5. centralityStep
      {
        std::vector<double> addx(ms), dsCs(ms), dyCs(ms), tCs(ms);
        for (std::size_t idx = 0; idx < ms; ++idx) {
          switch (idx % 4) {
            case 0:  // ds_try > 0, dy_try > 0
              addx[idx] = -0.5;
              dsCs[idx] = 0.2;
              dyCs[idx] = ddIn[idx] * 0.5 + 0.3;
              tCs[idx] = 0.0;
              break;
            case 1:  // ds_try == 0, dy_try == 0
              addx[idx] = 0.0;
              dsCs[idx] = 0.0;
              dyCs[idx] = 0.0;
              tCs[idx] = 0.0;
              break;
            case 2:  // subnormal negative
              addx[idx] = 1e-320;
              dsCs[idx] = 0.0;
              dyCs[idx] = -ddIn[idx] * 1e-320 - 1e-320;
              tCs[idx] = 0.0;
              break;
            default:  // normal negative
              addx[idx] = adxd[idx];
              dsCs[idx] = dsdIn[idx];
              dyCs[idx] = dydIn[idx];
              tCs[idx] = tmpIn[idx];
              break;
          }
        }
        double apRef = 0, adRef = 0, apGot = 0, adGot = 0;
        refOps.centralityStep(m, addx.data(), sd.data(), yd.data(), dsCs.data(), dyCs.data(),
                              ddIn.data(), tCs.data(), apRef, adRef);
        ops.centralityStep(m, addx.data(), sd.data(), yd.data(), dsCs.data(), dyCs.data(),
                           ddIn.data(), tCs.data(), apGot, adGot);
        expectScalarClose(apGot, apRef, 1e-12, "centralityStep.ap");
        expectScalarClose(adGot, adRef, 1e-12, "centralityStep.ad");
      }

      // 6. updateStep (exercise 1e-300 floor clamping and normal updates)
      {
        std::vector<double> dsUp = dsdIn, dyUp = dydIn;
        if (ms > 0) {
          dsUp[0] = -10.0 * sd[0];
          dyUp[0] = -10.0 * yd[0];
        }
        std::vector<double> axRef = axd, sRef = sd, yRef = yd;
        std::vector<double> axGot = axd, sGot = sd, yGot = yd;
        refOps.updateStep(m, adxd.data(), dsUp.data(), dyUp.data(), 0.8, 0.7, axRef.data(),
                          sRef.data(), yRef.data());
        ops.updateStep(m, adxd.data(), dsUp.data(), dyUp.data(), 0.8, 0.7, axGot.data(),
                       sGot.data(), yGot.data());
        expectVecClose(axGot, axRef, 1e-12, "updateStep.Ax");
        expectVecClose(sGot, sRef, 1e-12, "updateStep.s");
        expectVecClose(yGot, yRef, 1e-12, "updateStep.y");
      }
    }

    // 7-11. Matrix, fused corrector, factorization, and solve kernels across edge dimensions.
    for (std::ptrdiff_t n :
         {std::ptrdiff_t(1), std::ptrdiff_t(4), std::ptrdiff_t(6), std::ptrdiff_t(7),
          std::ptrdiff_t(8), std::ptrdiff_t(9), std::ptrdiff_t(17)}) {
      const std::ptrdiff_t nn = std::max<std::ptrdiff_t>(n, 6);
      const std::ptrdiff_t groups = nn - 3;
      std::vector<std::ptrdiff_t> groupBegin(static_cast<std::size_t>(groups + 1), 0);
      std::vector<double> a0, a1, a2, a3;
      auto pushRow = [&](double c0, double c1, double c2, double c3) {
        a0.push_back(c0);
        a1.push_back(c1);
        a2.push_back(c2);
        a3.push_back(c3);
      };
      for (std::ptrdiff_t g = 0; g < groups; ++g) {
        if (g == 0) {
          // Unit rows for columns 0..3 keep group 1 empty while guaranteeing positive definiteness.
          pushRow(1.0, 0.0, 0.0, 0.0);
          pushRow(0.0, 1.0, 0.0, 0.0);
          pushRow(0.0, 0.0, 1.0, 0.0);
          pushRow(0.0, 0.0, 0.0, 1.0);
          for (int extra = 0; extra < 13; ++extra) {
            pushRow(signedDist(gen), signedDist(gen), signedDist(gen), signedDist(gen));
          }
        } else if (g == 1) {
          // Intentionally empty group (r0 == r1) with unit row for col 4 shifted to g=2 when needed.
          if (groups == 2) pushRow(0.0, 0.0, 0.0, 1.0);
        } else {
          if (g == 2) pushRow(0.0, 0.0, 1.0, 0.0);
          pushRow(0.0, 0.0, 0.0, 1.0);
          const int extraCount = static_cast<int>((g % 5) + 1) * ((g == 2) ? 3 : 1);
          for (int extra = 0; extra < extraCount; ++extra) {
            pushRow(signedDist(gen), signedDist(gen), signedDist(gen), signedDist(gen));
          }
        }
        groupBegin[static_cast<std::size_t>(g + 1)] = static_cast<std::ptrdiff_t>(a0.size());
      }
      const std::ptrdiff_t mRows = static_cast<std::ptrdiff_t>(a0.size());

      std::vector<AbsCost> absCosts;
      absCosts.push_back({0, {0.4, -0.2, 0.0, 0.3, 0.0, 0.0}, 0.1, 0.8, 4});
      absCosts.push_back({nn - 6, {0.5, 0.0, 0.2, -0.4, 0.1, 0.3}, -0.1, 1.2, 6});
      if (nn >= 9) {
        absCosts.push_back({2, {0.0, 0.6, -0.1, 0.2, 0.0, 0.0}, 0.3, 0.7, 4});
        absCosts.push_back({1, {0.2, -0.3, 0.0, 0.4, -0.2, 0.5}, -0.2, 1.5, 6});
      }
      const std::ptrdiff_t Kval = static_cast<std::ptrdiff_t>(absCosts.size());

      for (bool hasBounds : {false, true}) {
        // Test K = 0 (Band = 4) and K > 0 (Band = 6)
        for (int pass = 0; pass < 2; ++pass) {
          const bool withAbs = (pass == 1);
          const std::ptrdiff_t K = withAbs ? Kval : 0;
          const int band = withAbs ? 6 : 4;
          const int sub = band - 1;
          const AbsCost* acPtr = withAbs ? absCosts.data() : nullptr;
          const std::ptrdiff_t mTot = mRows + 2 * K + (hasBounds ? 2 * n : 0);
          const std::ptrdiff_t nVars = nn + K;

          std::vector<double> xVec(static_cast<std::size_t>(nVars));
          std::vector<double> yVec(static_cast<std::size_t>(mTot));
          std::vector<double> dVec(static_cast<std::size_t>(mTot));
          std::vector<double> tVec(static_cast<std::size_t>(mTot));
          std::vector<double> dsVec(static_cast<std::size_t>(mTot));
          std::vector<double> dyVec(static_cast<std::size_t>(mTot));
          std::vector<double> sVec(static_cast<std::size_t>(mTot));
          for (std::size_t idx = 0; idx < xVec.size(); ++idx) xVec[idx] = signedDist(gen);
          for (std::size_t idx = 0; idx < yVec.size(); ++idx) {
            yVec[idx] = posDist(gen);
            dVec[idx] = posDist(gen);
            tVec[idx] = signedDist(gen);
            dsVec[idx] = signedDist(gen);
            dyVec[idx] = signedDist(gen);
            sVec[idx] = posDist(gen);
          }

          // multiply
          std::vector<double> mulRef(static_cast<std::size_t>(mTot), 0.0);
          std::vector<double> mulGot(static_cast<std::size_t>(mTot), 0.0);
          refOps.multiply(nn, mRows, K, n, hasBounds, groups, groupBegin.data(), a0.data(),
                          a1.data(), a2.data(), a3.data(), acPtr, xVec.data(), mulRef.data());
          ops.multiply(nn, mRows, K, n, hasBounds, groups, groupBegin.data(), a0.data(), a1.data(),
                       a2.data(), a3.data(), acPtr, xVec.data(), mulGot.data());
          expectVecClose(mulGot, mulRef, 1e-12, "multiply");

          // multiplyTransposed
          std::vector<double> mtRef(static_cast<std::size_t>(nVars), 0.0);
          std::vector<double> mtGot(static_cast<std::size_t>(nVars), 0.0);
          refOps.multiplyTransposed(nn, mRows, K, n, hasBounds, groups, groupBegin.data(),
                                    a0.data(), a1.data(), a2.data(), a3.data(), acPtr, yVec.data(),
                                    mtRef.data());
          ops.multiplyTransposed(nn, mRows, K, n, hasBounds, groups, groupBegin.data(), a0.data(),
                                 a1.data(), a2.data(), a3.data(), acPtr, yVec.data(), mtGot.data());
          expectVecClose(mtGot, mtRef, 1e-12, "multiplyTransposed");

          // fusedCorrectorRhs
          std::vector<double> zRef(static_cast<std::size_t>(mTot), 0.0);
          std::vector<double> zGot(static_cast<std::size_t>(mTot), 0.0);
          std::vector<double> fRef(static_cast<std::size_t>(nVars), 0.0);
          std::vector<double> fGot(static_cast<std::size_t>(nVars), 0.0);
          refOps.fusedCorrectorRhs(nn, mRows, K, n, hasBounds, groups, groupBegin.data(), a0.data(),
                                   a1.data(), a2.data(), a3.data(), acPtr, dsVec.data(),
                                   dyVec.data(), sVec.data(), yVec.data(), tVec.data(), zRef.data(),
                                   fRef.data(), 0.15);
          ops.fusedCorrectorRhs(nn, mRows, K, n, hasBounds, groups, groupBegin.data(), a0.data(),
                                a1.data(), a2.data(), a3.data(), acPtr, dsVec.data(), dyVec.data(),
                                sVec.data(), yVec.data(), tVec.data(), zGot.data(), fGot.data(),
                                0.15);
          expectVecClose(zGot, zRef, 1e-12, "fusedCorrectorRhs.z");
          expectVecClose(fGot, fRef, 1e-12, "fusedCorrectorRhs.out");

          // factorNormal + solveNormal
          std::vector<double> lRef(static_cast<std::size_t>(nn * band), 0.0);
          std::vector<double> lGot(static_cast<std::size_t>(nn * band), 0.0);
          std::vector<double> invDRef(static_cast<std::size_t>(nn), 0.0);
          std::vector<double> invDGot(static_cast<std::size_t>(nn), 0.0);
          std::vector<double> uRef(static_cast<std::size_t>(nn * sub), 0.0);
          std::vector<double> uGot(static_cast<std::size_t>(nn * sub), 0.0);
          std::vector<double> rhsRef(static_cast<std::size_t>(nVars), 0.0);
          std::vector<double> rhsGot(static_cast<std::size_t>(nVars), 0.0);
          std::vector<double> aidRef(static_cast<std::size_t>(K), 0.0);
          std::vector<double> aidGot(static_cast<std::size_t>(K), 0.0);
          std::vector<double> aoffRef(static_cast<std::size_t>(K), 0.0);
          std::vector<double> aoffGot(static_cast<std::size_t>(K), 0.0);
          std::vector<double> aratRef(static_cast<std::size_t>(K), 0.0);
          std::vector<double> aratGot(static_cast<std::size_t>(K), 0.0);
          if (!withAbs) {
            ASSERT_TRUE(refOps.factorNormal4(
                nn, mRows, 0, n, hasBounds, groups, groupBegin.data(), a0.data(), a1.data(),
                a2.data(), a3.data(), nullptr, dVec.data(), tVec.data(), lRef.data(),
                invDRef.data(), uRef.data(), nullptr, nullptr, nullptr, rhsRef.data()));
            ASSERT_TRUE(ops.factorNormal4(nn, mRows, 0, n, hasBounds, groups, groupBegin.data(),
                                          a0.data(), a1.data(), a2.data(), a3.data(), nullptr,
                                          dVec.data(), tVec.data(), lGot.data(), invDGot.data(),
                                          uGot.data(), nullptr, nullptr, nullptr, rhsGot.data()));
            expectVecClose(lGot, lRef, 1e-10, "factorNormal4.L");
            expectVecClose(invDGot, invDRef, 1e-10, "factorNormal4.invD");
            expectVecClose(uGot, uRef, 1e-10, "factorNormal4.U");
            expectVecClose(rhsGot, rhsRef, 1e-10, "factorNormal4.rhs");

            refOps.solveNormal4(nn, 0, nullptr, nullptr, nullptr, nullptr, lRef.data(), uRef.data(),
                                invDRef.data(), rhsRef.data());
            ops.solveNormal4(nn, 0, nullptr, nullptr, nullptr, nullptr, lGot.data(), uGot.data(),
                             invDGot.data(), rhsGot.data());
            expectVecClose(rhsGot, rhsRef, 1e-10, "solveNormal4.r");
          } else {
            ASSERT_TRUE(refOps.factorNormal6(
                nn, mRows, K, n, hasBounds, groups, groupBegin.data(), a0.data(), a1.data(),
                a2.data(), a3.data(), acPtr, dVec.data(), tVec.data(), lRef.data(), invDRef.data(),
                uRef.data(), aidRef.data(), aoffRef.data(), aratRef.data(), rhsRef.data()));
            ASSERT_TRUE(ops.factorNormal6(
                nn, mRows, K, n, hasBounds, groups, groupBegin.data(), a0.data(), a1.data(),
                a2.data(), a3.data(), acPtr, dVec.data(), tVec.data(), lGot.data(), invDGot.data(),
                uGot.data(), aidGot.data(), aoffGot.data(), aratGot.data(), rhsGot.data()));
            expectVecClose(lGot, lRef, 1e-10, "factorNormal6.L");
            expectVecClose(invDGot, invDRef, 1e-10, "factorNormal6.invD");
            expectVecClose(uGot, uRef, 1e-10, "factorNormal6.U");
            expectVecClose(aidGot, aidRef, 1e-10, "factorNormal6.absInvDiag");
            expectVecClose(aoffGot, aoffRef, 1e-10, "factorNormal6.absOff");
            expectVecClose(aratGot, aratRef, 1e-10, "factorNormal6.absRatio");
            expectVecClose(rhsGot, rhsRef, 1e-10, "factorNormal6.rhs");

            refOps.solveNormal6(nn, K, acPtr, aidRef.data(), aoffRef.data(), aratRef.data(),
                                lRef.data(), uRef.data(), invDRef.data(), rhsRef.data());
            ops.solveNormal6(nn, K, acPtr, aidGot.data(), aoffGot.data(), aratGot.data(),
                             lGot.data(), uGot.data(), invDGot.data(), rhsGot.data());
            expectVecClose(rhsGot, rhsRef, 1e-10, "solveNormal6.r");
          }
        }
      }
    }

    // Failure paths for factorNormal4 and factorNormal6.
    {
      const std::ptrdiff_t nn = 6, mRows = 4, K = 1, n = 6, groups = 3;
      const std::ptrdiff_t groupBegin[4] = {0, 4, 4, 4};
      const double a0[4] = {1, 0, 0, 0}, a1[4] = {0, 1, 0, 0};
      const double a2[4] = {0, 0, 1, 0}, a3[4] = {0, 0, 0, 1};
      const AbsCost ac{0, {1, 0, 0, 0, 0, 0}, 0.0, 1.0, 4};
      const double qnan = std::numeric_limits<double>::quiet_NaN();
      for (double badVal : {0.0, qnan}) {
        std::vector<double> d4(4, badVal), t4(4, 0.0), l4(nn * 4, 0.0), inv4(nn, 0.0);
        std::vector<double> u4(nn * 3, 0.0), rhs4(nn, 0.0);
        EXPECT_FALSE(refOps.factorNormal4(nn, mRows, 0, n, false, groups, groupBegin, a0, a1, a2,
                                          a3, nullptr, d4.data(), t4.data(), l4.data(), inv4.data(),
                                          u4.data(), nullptr, nullptr, nullptr, rhs4.data()));
        l4.assign(nn * 4, 0.0);
        rhs4.assign(nn, 0.0);
        EXPECT_FALSE(ops.factorNormal4(nn, mRows, 0, n, false, groups, groupBegin, a0, a1, a2, a3,
                                       nullptr, d4.data(), t4.data(), l4.data(), inv4.data(),
                                       u4.data(), nullptr, nullptr, nullptr, rhs4.data()));

        std::vector<double> d6(6, 1.0), t6(6, 0.0), l6(nn * 6, 0.0), inv6(nn, 0.0);
        std::vector<double> u6(nn * 5, 0.0), rhs6(nn + K, 0.0);
        double aid = 0, aoff = 0, arat = 0;
        d6[4] = badVal;
        d6[5] = badVal;
        EXPECT_FALSE(refOps.factorNormal6(nn, mRows, K, n, false, groups, groupBegin, a0, a1, a2,
                                          a3, &ac, d6.data(), t6.data(), l6.data(), inv6.data(),
                                          u6.data(), &aid, &aoff, &arat, rhs6.data()));
        l6.assign(nn * 6, 0.0);
        rhs6.assign(nn + K, 0.0);
        EXPECT_FALSE(ops.factorNormal6(nn, mRows, K, n, false, groups, groupBegin, a0, a1, a2, a3,
                                       &ac, d6.data(), t6.data(), l6.data(), inv6.data(), u6.data(),
                                       &aid, &aoff, &arat, rhs6.data()));
      }
    }
  }
}
