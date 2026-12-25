// Shared grid-matching, breakpoint splitting, jump detection, and piece lookup for
// path-interpolated constraint curves (ToolCurve, TorqueCurve).
#ifndef VEGAM_SRC_ALGORITHM_CURVE_GRID_HPP
#define VEGAM_SRC_ALGORITHM_CURVE_GRID_HPP

#include <Eigen/Core>
#include <algorithm>
#include <cstddef>
#include <vector>
#include <vegam/geometric_path/piecewise_poly_path.hpp>

#include "tolerances.hpp"

namespace vegam {
namespace detail {

constexpr value_type kCurveMinPiece =
    1e-6;                                   // minimum gap between breakpoints, relative to interval
constexpr value_type kCurveJumpTol = 1e-8;  // relative threshold for one-sided derivative jumps

// Maps each index of `newGrid` to its matching index in `oldGrid`, or -1 if absent.
inline std::vector<Eigen::Index> matchGridNodes(const Vector& oldGrid, const Vector& newGrid) {
  const Eigen::Index nOld = oldGrid.size(), nNew = newGrid.size();
  std::vector<Eigen::Index> matched(static_cast<std::size_t>(nNew), -1);
  for (Eigen::Index i = 0, o = 0; i < nNew; ++i) {
    while (o < nOld && oldGrid[o] < newGrid[i]) ++o;
    if (o < nOld && oldGrid[o] == newGrid[i]) matched[static_cast<std::size_t>(i)] = o;
  }
  return matched;
}

// Finds the piece covering s = grid[k] + u (never stepping past grid[k + 1]) and updates `u` to
// the distance from the start of that piece.
template <class StartAt>
inline std::size_t locateCurvePiece(const Vector& grid, const std::vector<std::size_t>& firstPiece,
                                    std::size_t pieceCount, const StartAt& startAt, Eigen::Index k,
                                    value_type& u) {
  const value_type s = grid[k] + u;
  const value_type end = grid[k + 1];
  std::size_t p = firstPiece[static_cast<std::size_t>(k)];
  while (p + 1 < pieceCount && startAt(p + 1) <= s && startAt(p + 1) < end) ++p;
  u = s - startAt(p);
  return p;
}

// Largest kEnd > k such that [grid[k], grid[kEnd]] contains no path breakpoints, no stops
// flagged by `stopAt`, and spans at most `segFraction` of its enclosing path segment. Only merges
// intervals on grids above 50 intervals when `allowMerge` is true.
template <class StopAt>
inline std::size_t smoothChunkEnd(const Vector& grid, const std::vector<value_type>& breaks,
                                  std::size_t& breakIdx, std::size_t k, bool allowMerge,
                                  value_type segFraction, const StopAt& stopAt) {
  const std::size_t N = static_cast<std::size_t>(grid.size()) - 1;
  const Eigen::Index ik = static_cast<Eigen::Index>(k);
  while (breakIdx < breaks.size() && breaks[breakIdx] <= grid[ik]) ++breakIdx;
  if (!allowMerge || N <= 50 || (breakIdx < breaks.size() && breaks[breakIdx] < grid[ik + 1]))
    return k + 1;
  const value_type segStart = breakIdx > 0 ? breaks[breakIdx - 1] : grid[0];
  const value_type segEnd =
      breakIdx < breaks.size() ? breaks[breakIdx] : grid[static_cast<Eigen::Index>(N)];
  const value_type maxSpan = segFraction * (segEnd - segStart);
  std::size_t kEnd = k + 1;
  while (kEnd < N) {
    const Eigen::Index iNext = static_cast<Eigen::Index>(kEnd) + 1;
    if (grid[iNext] - grid[ik] > maxSpan) break;
    if (breakIdx < breaks.size() && breaks[breakIdx] < grid[iNext]) break;
    if (stopAt(static_cast<Eigen::Index>(kEnd))) break;
    ++kEnd;
  }
  return kEnd;
}

// Whether the `order`-th path derivative jumps across `s` (writes the left-sided derivative into
// `leftOut`).
inline bool pathDerivativeJumps(const PiecewisePolyPath& path, int order, value_type s,
                                value_type hBefore, value_type hAfter, const Vector& rightVal,
                                value_type change, Vector& leftOut) {
  if (!(hBefore > 0 && hAfter > 0)) return false;
  path.evalInto(s - kOneSidedOffset * hBefore, order, leftOut);
  return (leftOut - rightVal).cwiseAbs().maxCoeff() >
         kCurveJumpTol * (rightVal.cwiseAbs().maxCoeff() + change);
}

// Splits grid interval [s0, s1] at any interior path breakpoints separated by more than
// kCurveMinPiece * (s1 - s0), calling `evalNode(s, hBefore, hAfter, out)` at each interior
// breakpoint and `addSpan(start, end, n0, n1)` on each smooth sub-span.
template <class Node, class EvalNode, class AddSpan>
inline bool forEachBreakpointSpan(const PiecewisePolyPath& path, value_type s0, value_type s1,
                                  std::size_t& breakIdx, const Node& startNode, const Node& endNode,
                                  EvalNode&& evalNode, AddSpan&& addSpan) {
  const std::vector<value_type>& breaks = path.breakpoints();
  const value_type gap = kCurveMinPiece * (s1 - s0);
  value_type start = s0;
  Node node = startNode;
  while (breakIdx < breaks.size() && breaks[breakIdx] <= start + gap) ++breakIdx;
  for (; breakIdx < breaks.size() && breaks[breakIdx] < s1 - gap; ++breakIdx) {
    if (breaks[breakIdx] <= start + gap) continue;
    Node next;
    if (!evalNode(breaks[breakIdx], breaks[breakIdx] - start, s1 - breaks[breakIdx], next) ||
        !addSpan(start, breaks[breakIdx], node, next))
      return false;
    start = breaks[breakIdx];
    node = next;
  }
  return addSpan(start, s1, node, endNode);
}

}  // namespace detail
}  // namespace vegam

#endif  // VEGAM_SRC_ALGORITHM_CURVE_GRID_HPP
