#include "solver/lp2d.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <random>

namespace vegam {
namespace solver {

namespace {
// Rows and the objective are normalized to unit length in the scaled
// variables, so this is an absolute distance tolerance relative to the
// magnitude of the right-hand side.
constexpr value_type kFeasTol = 1e-9;
constexpr value_type kTiny = 1e-12;

inline value_type tol(value_type b) { return kFeasTol * (1 + std::abs(b)); }

// Feasible parameters t on a boundary line. The row that establishes
// either endpoint can warm-start the next solve.
struct LineInterval {
  value_type lo = -infty, hi = infty;
  int loRow = -1, hiRow = -1;

  bool cut(value_type coef, value_type rhs, int row = -1) {
    if (std::abs(coef) < kTiny) return rhs >= -tol(rhs);
    const value_type t = rhs / coef;
    if (coef > 0 && t < hi) {
      hi = t;
      hiRow = row;
    } else if (coef < 0 && t > lo) {
      lo = t;
      loRow = row;
    }
    return true;
  }
};

}  // namespace

void LP2D::reserve(Eigen::Index nrows) {
  if (m_rows.rows() < nrows) m_rows.resize(nrows, 3);
  if (static_cast<Eigen::Index>(m_order.capacity()) < nrows) m_order.reserve(nrows);
}

bool LP2D::solveValidated(const Eigen::Vector2d& c_in, const Eigen::Ref<const RowsX3>& rows,
                          const Eigen::Vector2d& low_in, const Eigen::Vector2d& high_in,
                          Eigen::Vector2d& y, const Eigen::Vector2d& scale) {
  assert(c_in.allFinite() && low_in.allFinite() && high_in.allFinite() && scale.allFinite() &&
         scale[0] > 0 && scale[1] > 0);
  const Eigen::Index m = rows.rows();
  reserve(m);
  // Work in the scaled variables y / scale.
  Eigen::Vector2d c = c_in.cwiseProduct(scale);
  const value_type cnorm = c.norm();
  if (cnorm > 0 && std::isfinite(cnorm)) c /= cnorm;
  const Eigen::Vector2d low = low_in.cwiseQuotient(scale);
  const Eigen::Vector2d high = high_in.cwiseQuotient(scale);
  const value_type s0 = scale[0], s1 = scale[1];
  for (int j = 0; j < 2; ++j)
    if (!(low[j] <= high[j] + tol(high[j]))) return false;

  // Normalize rows and drop degenerate ones. Keep the warm-start rows first.
  m_order.clear();
  auto push = [&](Eigen::Index r) -> bool {
    const value_type a0 = rows(r, 0) * s0, a1 = rows(r, 1) * s1, b = rows(r, 2);
    assert(std::isfinite(rows(r, 0)) && std::isfinite(rows(r, 1)) && (b > -infty));
    const value_type amax =
        std::max(a0 * low[0], a0 * high[0]) + std::max(a1 * low[1], a1 * high[1]);
    if (amax <= b) return true;
    const value_type sq = a0 * a0 + a1 * a1;
    const value_type n = (sq > 1e-300 && sq < 1e300) ? std::sqrt(sq) : std::hypot(a0, a1);
    if (n < std::numeric_limits<value_type>::min()) return b >= 0;
    const value_type bn = b / n;
    if (!std::isfinite(bn)) return bn > 0;
    m_rows.row(r) << a0 / n, a1 / n, bn;
    m_order.push_back(static_cast<int>(r));
    return true;
  };
  const int w0 = m_active[0] < m ? m_active[0] : -1;
  const int w1 = (m_active[1] < m && m_active[1] != w0) ? m_active[1] : -1;
  if (w0 >= 0 && !push(w0)) return false;
  if (w1 >= 0 && !push(w1)) return false;
  for (Eigen::Index r = 0; r < m; ++r)
    if (r != w0 && r != w1 && !push(r)) return false;

  for (int j = 0; j < 2; ++j) y[j] = (c[j] < 0) ? low[j] : high[j];
  std::array<int, 2> active{{-1, -1}};

  // Fall back to deterministic shuffling of the remaining suffix if boundary
  // solves exceed a linear work budget.
  std::size_t scanned = 0;
  bool shuffled = false;
  for (std::size_t p = 0; p < m_order.size(); ++p) {
    const int r = m_order[p];
    const value_type a0 = m_rows(r, 0), a1 = m_rows(r, 1), b = m_rows(r, 2);
    if (a0 * y[0] + a1 * y[1] <= b + tol(b)) continue;

    // The optimum lies on the line a.y = b: y = p0 + t d.
    const Eigen::Vector2d p0(a0 * b, a1 * b), d(-a1, a0);
    LineInterval interval;
    bool ok = true;
    for (int j = 0; j < 2 && ok; ++j) {
      ok = interval.cut(d[j], high[j] - p0[j]) && interval.cut(-d[j], p0[j] - low[j]);
    }
    for (std::size_t q = 0; q < p && ok; ++q) {
      const int k = m_order[q];
      const value_type ad = m_rows(k, 0) * d[0] + m_rows(k, 1) * d[1];
      const value_type ap = m_rows(k, 0) * p0[0] + m_rows(k, 1) * p0[1];
      ok = interval.cut(ad, m_rows(k, 2) - ap, k);
    }
    if (!ok) return false;
    scanned += p;
    value_type t;
    int binding;
    const value_type lo = interval.lo, hi = interval.hi;
    if (lo > hi) {
      if (lo - hi > kFeasTol * (1 + std::abs(lo) + std::abs(hi))) return false;
      t = 0.5 * (lo + hi);
      binding = interval.hiRow;
    } else {
      const value_type cd = c.dot(d);
      if (cd > kTiny) {
        t = hi;
        binding = interval.hiRow;
      } else if (cd < -kTiny) {
        t = lo;
        binding = interval.loRow;
      } else {
        // Objective orthogonal to the line: stay as close as possible to the
        // previous optimum.
        t = std::min(hi, std::max(lo, d.dot(y - p0)));
        binding = -1;
      }
    }
    y = p0 + t * d;
    active = {{r, binding}};
    if (!shuffled && scanned > 4 * m_order.size()) {
      // Raw minstd_rand output is standard-specified across platforms (unlike std::shuffle).
      std::minstd_rand generator(0x5eed);
      for (std::size_t i = m_order.size() - 1; i > p + 1; --i)
        std::swap(m_order[i], m_order[p + 1 + generator() % (i - p)]);
      shuffled = true;
    }
  }
  y = y.cwiseProduct(scale);
  if (!y.allFinite()) return false;
  m_active = active;
  return true;
}

bool LP2D::solve(const Eigen::Vector2d& c, const Eigen::Ref<const RowsX3>& rows,
                 const Eigen::Vector2d& low, const Eigen::Vector2d& high, Eigen::Vector2d& y,
                 const Eigen::Vector2d& scale) {
  // Validate once in a flat pass so solveValidated() keeps optimal register
  // allocation without shrink-wrapping spills around hypot().
  const value_type s0 = scale[0], s1 = scale[1];
  const value_type finiteIn = c[0] * 0.0 + c[1] * 0.0 + low[0] * 0.0 + low[1] * 0.0 +
                              high[0] * 0.0 + high[1] * 0.0 + s0 * 0.0 + s1 * 0.0;
  if (!(finiteIn == 0.0 && s0 > 0 && s1 > 0)) return false;
  const value_type scaledIn = (c[0] * s0) * 0.0 + (c[1] * s1) * 0.0 + (low[0] / s0) * 0.0 +
                              (low[1] / s1) * 0.0 + (high[0] / s0) * 0.0 + (high[1] / s1) * 0.0;
  if (!(scaledIn == 0.0)) return false;
  const Eigen::Index m = rows.rows();
  for (Eigen::Index r = 0; r < m; ++r) {
    const value_type a0 = rows(r, 0) * s0, a1 = rows(r, 1) * s1, b = rows(r, 2);
    if (!(a0 * 0.0 + a1 * 0.0 == 0.0 && b > -infty)) return false;
  }
  return solveValidated(c, rows, low, high, y, scale);
}

}  // namespace solver
}  // namespace vegam
