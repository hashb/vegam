// Shared piecewise-polynomial curve storage, grid matching, breakpoint splitting, and jump
// detection for path-interpolated constraint curves (ToolCurve, TorqueCurve).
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

constexpr value_type kCurveMinPiece = 1e-6;
constexpr value_type kCurveJumpTol = 1e-8;

inline std::vector<Eigen::Index> matchGridNodes(const Vector& oldGrid, const Vector& newGrid) {
  const Eigen::Index nOld = oldGrid.size(), nNew = newGrid.size();
  std::vector<Eigen::Index> matched(static_cast<std::size_t>(nNew), -1);
  for (Eigen::Index i = 0, o = 0; i < nNew; ++i) {
    while (o < nOld && oldGrid[o] < newGrid[i]) ++o;
    if (o < nOld && oldGrid[o] == newGrid[i]) matched[static_cast<std::size_t>(i)] = o;
  }
  return matched;
}

template <class Piece>
struct PiecewiseCurve {
  static constexpr std::size_t kNone = static_cast<std::size_t>(-1);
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
    const value_type s = grid[k] + u, end = grid[k + 1];
    std::size_t p = firstPiece[static_cast<std::size_t>(k)];
    while (p + 1 < pieces.size() && pieces[p + 1].start <= s && pieces[p + 1].start < end) ++p;
    return {&pieces[p], s - pieces[p].start};
  }

  template <class ShiftPiece>
  std::size_t reuseOldInterval(const std::vector<Piece>& oldPieces,
                               const std::vector<std::size_t>& oldFirst, const Vector& oldGrid,
                               std::size_t o, std::size_t k, value_type sk,
                               std::size_t lastOldPiece, ShiftPiece&& shiftPiece) {
    std::size_t pBegin = oldFirst[o], pEnd = pBegin + 1;
    const value_type oEnd = oldGrid[static_cast<Eigen::Index>(o) + 1];
    while (pEnd < oldPieces.size() && oldPieces[pEnd].start < oEnd) ++pEnd;
    if (pBegin == lastOldPiece) {
      firstPiece[k] = pieces.size() - 1;
      ++pBegin;
    } else {
      firstPiece[k] = pieces.size();
      if (oldPieces[pBegin].start < sk) {
        pieces.push_back(shiftPiece(oldPieces[pBegin], sk));
        ++pBegin;
      }
    }
    if (pBegin < pEnd)
      pieces.insert(pieces.end(), oldPieces.begin() + static_cast<std::ptrdiff_t>(pBegin),
                    oldPieces.begin() + static_cast<std::ptrdiff_t>(pEnd));
    return pEnd - 1;
  }

  void finalize(const Vector& newGrid) {
    grid = newGrid;
    const std::size_t N = static_cast<std::size_t>(grid.size()) - 1;
    singlePiece = true;
    for (std::size_t k = 0; k < N; ++k) {
      const std::size_t next = firstPiece[k] + 1;
      if (next < pieces.size() && pieces[next].start < grid[static_cast<Eigen::Index>(k) + 1]) {
        singlePiece = false;
        break;
      }
    }
  }
};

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
    if (grid[iNext] - grid[ik] > maxSpan ||
        (breakIdx < breaks.size() && breaks[breakIdx] < grid[iNext]) ||
        stopAt(static_cast<Eigen::Index>(kEnd)))
      break;
    ++kEnd;
  }
  return kEnd;
}

inline bool pathDerivativeJumps(const PiecewisePolyPath& path, int order, value_type s,
                                value_type hBefore, value_type hAfter, const Vector& rightVal,
                                value_type change, Vector& leftOut) {
  if (!(hBefore > 0 && hAfter > 0)) return false;
  path.evalInto(s - kOneSidedOffset * hBefore, order, leftOut);
  return (leftOut - rightVal).cwiseAbs().maxCoeff() >
         kCurveJumpTol * (rightVal.cwiseAbs().maxCoeff() + change);
}

template <class Node, class EvalNode, class AddSpan>
inline bool forEachBreakpointSpan(const PiecewisePolyPath& path, value_type s0, value_type s1,
                                  std::size_t& breakIdx, const Node& startNode, const Node& endNode,
                                  EvalNode&& evalNode, AddSpan&& addSpan) {
  const auto& breaks = path.breakpoints();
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
