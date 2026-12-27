// Shared path-native piecewise-polynomial curve storage, span collection, and jump detection
// for path-interpolated constraint curves (ToolCurve, TorqueCurve).
#ifndef VEGAM_SRC_ALGORITHM_CURVE_GRID_HPP
#define VEGAM_SRC_ALGORITHM_CURVE_GRID_HPP

#include <Eigen/Core>
#include <algorithm>
#include <cstddef>
#include <vector>
#include <vegam/geometric_path/piecewise_poly_path.hpp>

#include "algorithm/limit_steps.hpp"
#include "tolerances.hpp"

namespace vegam {
namespace detail {

constexpr value_type kCurveMinPiece = 1e-6;
constexpr value_type kCurveJumpTol = 1e-8;

inline std::vector<value_type> collectSmoothSpans(const PiecewisePolyPath& path,
                                                  const LimitSteps* steps) {
  const Bound I = path.pathInterval();
  const value_type gap = kCurveMinPiece * (I[1] - I[0]);
  std::vector<value_type> knots;
  knots.push_back(I[0]);
  for (value_type b : path.breakpoints())
    if (b > I[0] + gap && b < I[1] - gap) knots.push_back(b);
  if (steps)
    for (value_type s : steps->positions())
      if (s > I[0] + gap && s < I[1] - gap) knots.push_back(s);
  knots.push_back(I[1]);
  std::sort(knots.begin(), knots.end());
  std::vector<value_type> unique{knots.front()};
  for (std::size_t i = 1; i < knots.size(); ++i)
    if (knots[i] - unique.back() > gap) unique.push_back(knots[i]);
  unique.back() = I[1];
  return unique;
}

template <class Piece>
struct PiecewiseCurve {
  Vector grid;
  std::vector<Piece> pieces;
  std::vector<std::size_t> firstPiece;
  bool singlePiece = false;

  bool onGrid(const Vector& g) const { return g.size() == grid.size() && g == grid; }

  struct Located {
    const Piece* piece;
    value_type u;
  };

  Located locate(Eigen::Index k, value_type u) const {
    if (singlePiece) {
      const std::size_t p = firstPiece[static_cast<std::size_t>(k)];
      return {&pieces[p], u + (grid[k] - pieces[p].start)};
    }
    const value_type s = grid[k] + u;
    const value_type end = grid[k + 1] - 1e-12 * (grid[k + 1] - grid[k]);
    std::size_t p = firstPiece[static_cast<std::size_t>(k)];
    while (p + 1 < pieces.size() && pieces[p + 1].start <= s && pieces[p + 1].start < end) ++p;
    return {&pieces[p], s - pieces[p].start};
  }

  void mapToGrid(const Vector& newGrid) {
    grid = newGrid;
    const std::size_t N = static_cast<std::size_t>(grid.size()) - 1;
    firstPiece.resize(N);
    singlePiece = true;
    std::size_t p = 0;
    for (std::size_t k = 0; k < N; ++k) {
      const Eigen::Index ik = static_cast<Eigen::Index>(k);
      const value_type s0 = grid[ik], s1 = grid[ik + 1], eps = 1e-12 * (s1 - s0);
      while (p + 1 < pieces.size() && pieces[p + 1].start <= s0 + eps) ++p;
      firstPiece[k] = p;
      if (p + 1 < pieces.size() && pieces[p + 1].start < s1 - eps) singlePiece = false;
    }
  }
};

inline bool pathDerivativeJumps(const PiecewisePolyPath& path, int order, value_type s,
                                value_type hBefore, value_type hAfter, const Vector& rightVal,
                                value_type change, Vector& leftOut) {
  if (!(hBefore > 0 && hAfter > 0)) return false;
  path.evalInto(s - kOneSidedOffset * hBefore, order, leftOut);
  return (leftOut - rightVal).cwiseAbs().maxCoeff() >
         kCurveJumpTol * (rightVal.cwiseAbs().maxCoeff() + change);
}

template <class T>
inline void fitQuartic5(const T& f0, const T& f1, const T& f2, const T& f3, const T& f4,
                        value_type invStep, T& c0, T& c1, T& c2, T& c3, T& c4) {
  const value_type r = invStep, r2 = r * r;
  c0 = f0;
  c1 = (-25 * f0 + 48 * f1 - 36 * f2 + 16 * f3 - 3 * f4) * (r / 12);
  c2 = (35 * f0 - 104 * f1 + 114 * f2 - 56 * f3 + 11 * f4) * (r2 / 24);
  c3 = (-5 * f0 + 18 * f1 - 24 * f2 + 14 * f3 - 3 * f4) * (r2 * r / 12);
  c4 = (f0 - 4 * f1 + 6 * f2 - 4 * f3 + f4) * (r2 * r2 / 24);
}

template <class Node, class EvalNode, class FitSpan>
inline bool buildCurveSpans(const PiecewisePolyPath& path, const LimitSteps* steps,
                            std::size_t maxPiecesPerNode, Node& n0, Node& n1, EvalNode&& evalNode,
                            FitSpan&& fitSpan) {
  const std::vector<value_type> knots = collectSmoothSpans(path, steps);
  const std::size_t nSpans = knots.size() - 1;
  const std::size_t maxPieces = maxPiecesPerNode * std::max<std::size_t>(knots.size(), 64);
  if (!evalNode(knots[0], 0.0, knots[1] - knots[0], n0)) return false;
  for (std::size_t j = 0; j < nSpans; ++j) {
    const value_type s0 = knots[j], s1 = knots[j + 1];
    const value_type hNext = j + 1 < nSpans ? knots[j + 2] - s1 : 0.0;
    if (!evalNode(s1, s1 - s0, hNext, n1) || !fitSpan(s0, s1, n0, n1, maxPieces)) return false;
    std::swap(n0, n1);
  }
  return true;
}

}  // namespace detail
}  // namespace vegam

#endif  // VEGAM_SRC_ALGORITHM_CURVE_GRID_HPP
