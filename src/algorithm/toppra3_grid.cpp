#include "algorithm/toppra3_core.hpp"

#include "tolerances.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vegam/geometric_path/piecewise_poly_path.hpp>

namespace vegam {
namespace algorithm {
namespace {
constexpr int kGridSamples = 1000;
constexpr value_type kLn2 = 0.69314718055994531;
constexpr value_type kGridGrading = kLn2;  // adjacent intervals differ by at most exp(kLn2) = 2x
constexpr value_type kShortSegment = 15.0 / 400;
constexpr int kTurnSamples = 4;
constexpr value_type kBreakpointSpacing = 0.2;

struct GridCountProfile {
  std::vector<value_type> positions;
  std::vector<value_type> count;
  std::vector<std::size_t> anchors;
};

GridCountProfile piecewisePolyCountProfile(const PiecewisePolyPath& pp, const Bound& I,
                                           int intervalsPerSegment, int minIntervals,
                                           int maxIntervals) {
  std::vector<value_type> breaks{I[0]};
  for (value_type b : pp.breakpoints())
    if (b > breaks.back() && b < I[1]) breaks.push_back(b);
  breaks.push_back(I[1]);
  const std::size_t segments = breaks.size() - 1;
  const value_type length = I[1] - I[0];
  const value_type perSegment =
      std::max<value_type>(intervalsPerSegment, static_cast<value_type>(minIntervals) / segments);

  // Measure how much each segment turns the path: largest change of q' relative
  // to the largest |q'| of each moving joint, from kTurnSamples intervals per segment.
  Vector S(kTurnSamples * segments + 1);
  for (std::size_t i = 0; i < segments; ++i)
    for (int k = 0; k < kTurnSamples; ++k)
      S[kTurnSamples * i + k] = breaks[i] + (breaks[i + 1] - breaks[i]) * k / kTurnSamples;
  S[S.size() - 1] = I[1];
  Vectors dq;
  pp.evalInto(S, 1, dq);
  Vector peak = Vector::Zero(pp.dof());
  for (const Vector& d : dq) peak = peak.cwiseMax(d.cwiseAbs());
  const value_type moving = vegam::detail::kNegligibleMotion * peak.maxCoeff();
  std::vector<value_type> turn(segments, 0.0);
  for (std::size_t i = 0; i < segments; ++i) {
    Vector change = Vector::Zero(pp.dof());
    for (int k = 0; k < kTurnSamples; ++k)
      change += (dq[kTurnSamples * i + k + 1] - dq[kTurnSamples * i + k]).cwiseAbs();
    for (Eigen::Index j = 0; j < peak.size(); ++j)
      if (peak[j] > moving) turn[i] = std::max(turn[i], change[j] / peak[j]);
    if (!std::isfinite(turn[i])) turn[i] = 0;
  }

  // Assign interval counts per segment, scaling down if total exceeds maxIntervals.
  std::vector<value_type> intervals(segments);
  auto assign = [&](value_type each) {
    value_type sum = 0;
    for (std::size_t i = 0; i < segments; ++i) {
      const value_type share = (breaks[i + 1] - breaks[i]) / (kShortSegment * length);
      intervals[i] = each * std::min<value_type>(1, std::max(share, turn[i]));
      sum += intervals[i];
    }
    return sum;
  };
  const value_type total = assign(perSegment);
  if (total > maxIntervals) assign(perSegment * maxIntervals / total);

  // Graded spacing at breakpoints so neighboring intervals differ by at most 2x.
  std::vector<value_type> h(segments), H(segments + 1);
  for (std::size_t i = 0; i < segments; ++i) h[i] = (breaks[i + 1] - breaks[i]) / intervals[i];
  H[0] = h[0];
  H[segments] = h[segments - 1];
  for (std::size_t i = 1; i < segments; ++i) H[i] = std::min(h[i - 1], h[i]);
  const value_type g = kGridGrading;
  for (std::size_t i = 0; i < segments; ++i)
    H[i + 1] = std::min(H[i + 1], H[i] + g * (breaks[i + 1] - breaks[i]));
  for (std::size_t i = segments; i-- > 0;)
    H[i] = std::min(H[i], H[i + 1] + g * (breaks[i + 1] - breaks[i]));

  GridCountProfile profile;
  profile.positions.push_back(I[0]);
  profile.count.push_back(0.0);
  profile.anchors.push_back(0);
  for (std::size_t i = 0; i < segments; ++i) {
    // Interval length min(h, H0 + g x, H1 + g (len - x)): ramp from each end
    // and flat middle, integrated analytically into cumulative interval count.
    const value_type len = breaks[i + 1] - breaks[i], H0 = H[i], H1 = H[i + 1];
    const value_type xm = std::min(len, std::max(0.0, 0.5 * (len + (H1 - H0) / g)));
    const value_type xl = std::min(xm, std::max(0.0, (h[i] - H0) / g));
    const value_type xr = std::max(xm, std::min(len, len - (h[i] - H1) / g));
    const value_type cl = std::log1p(g * xl / H0) / g;
    const value_type cr = std::log1p(g * (len - xr) / H1) / g;
    const value_type c0 = profile.count.back(), all = cl + (xr - xl) / h[i] + cr;
    for (int k = 1; k < cl; ++k) {
      profile.positions.push_back(breaks[i] + H0 * std::expm1(g * k) / g);
      profile.count.push_back(c0 + k);
    }
    if (xl > 0 && xl < len) {
      profile.positions.push_back(breaks[i] + xl);
      profile.count.push_back(c0 + cl);
    }
    if (xr > xl && xr < len) {
      profile.positions.push_back(breaks[i] + xr);
      profile.count.push_back(c0 + all - cr);
    }
    for (int k = static_cast<int>(std::ceil(cr)) - 1; k >= 1; --k) {
      profile.positions.push_back(breaks[i + 1] - H1 * std::expm1(g * k) / g);
      profile.count.push_back(c0 + all - k);
    }
    profile.positions.push_back(breaks[i + 1]);
    profile.count.push_back(c0 + all);
    profile.anchors.push_back(profile.positions.size() - 1);
  }
  return profile;
}

GridCountProfile genericPathCountProfile(const GeometricPath& path, const Bound& I,
                                         int intervalsPerSegment, int minIntervals,
                                         int maxIntervals) {
  const Vector S = Vector::LinSpaced(kGridSamples + 1, I[0], I[1]);
  Vectors dq;
  path.evalInto(S, 1, dq);
  Vector peak = Vector::Zero(path.dof());
  for (const Vector& d : dq) peak = peak.cwiseMax(d.cwiseAbs());
  const value_type moving = vegam::detail::kNegligibleMotion * peak.maxCoeff();
  value_type turns = 0;
  for (Eigen::Index i = 0; i + 1 < S.size(); ++i) {
    value_type turn = 0;
    for (Eigen::Index j = 0; j < peak.size(); ++j)
      if (peak[j] > moving) turn = std::max(turn, std::abs(dq[i + 1][j] - dq[i][j]) / peak[j]);
    if (std::isfinite(turn)) turns += turn;
  }
  const value_type count = std::min<value_type>(
      std::max<value_type>(intervalsPerSegment * (1 + turns), minIntervals), maxIntervals);
  return {{I[0], I[1]}, {0.0, count}, {0, 1}};
}

}  // namespace

Vector Toppra3Core::proposeGridpoints(const GeometricPath& path, int intervalsPerSegment,
                                      int minIntervals, int maxIntervals) {
  if (intervalsPerSegment < 1 || minIntervals < 1 || maxIntervals < minIntervals)
    throw std::invalid_argument(
        "proposeGridpoints: intervalsPerSegment and minIntervals must be at least 1, "
        "and maxIntervals at least minIntervals.");
  const Bound I = path.pathInterval();
  const auto* pp = dynamic_cast<const PiecewisePolyPath*>(&path);
  const GridCountProfile profile =
      pp ? piecewisePolyCountProfile(*pp, I, intervalsPerSegment, minIntervals, maxIntervals)
         : genericPathCountProfile(path, I, intervalsPerSegment, minIntervals, maxIntervals);
  const auto& positions = profile.positions;
  const auto& count = profile.count;
  const auto& anchors = profile.anchors;
  // Place gridpoints at equal increments of cumulative interval count between
  // anchor breakpoints separated by at least 0.5 intervals; closer breakpoints
  // are merged later by refineGridpoints().
  std::vector<value_type> gridpoints{I[0]};
  std::size_t a0 = 0;
  for (std::size_t n = 1; n < anchors.size(); ++n) {
    const std::size_t a1 = anchors[n];
    const bool last = n + 1 == anchors.size();
    const value_type span = count[a1] - count[a0];
    if (span < 0.5 && !last) continue;
    if (span < 0.5 && gridpoints.size() > 1) {
      // The end of the path takes the place of a breakpoint that close to
      // it.
      gridpoints.back() = I[1];
      break;
    }
    const long intervals = std::max(1L, std::lround(span));
    std::size_t i = a0;
    for (long k = 1; k < intervals; ++k) {
      const value_type target = count[a0] + span * k / intervals;
      while (i + 1 < a1 && count[i + 1] < target) ++i;
      const value_type w = (target - count[i]) / (count[i + 1] - count[i]);
      const value_type point =
          positions[i] + std::min(std::max(w, 0.0), 1.0) * (positions[i + 1] - positions[i]);
      if (point > gridpoints.back() && point < positions[a1]) gridpoints.push_back(point);
    }
    gridpoints.push_back(positions[a1]);
    a0 = a1;
  }
  return Eigen::Map<const Vector>(gridpoints.data(), gridpoints.size());
}

std::vector<Eigen::Index> Toppra3Core::liftedVelocityStops() const {
  // Only revisit a lifted stop if the final speed is still below 10% of
  // both neighbors. An ordinary slow turn does not need another jerk solve.
  const Vector& x = m_data.path_velocities_squared;
  std::vector<Eigen::Index> stops;
  for (Eigen::Index k : m_liftedStops)
    if (x[k] < 0.01 * std::min(x[k - 1], x[k + 1])) stops.push_back(k);
  return stops;
}

Vector Toppra3Core::refineForwardGrid() const {
  // Smoothing a polyline can insert extra spline knots inside the requested
  // grid. Bisecting the original cells can then land on knots already in the
  // solve, repeating the entire jerk optimization with little new resolution.
  if (!hasThirdOrderConstraints()) return {};
  const auto* pp = dynamic_cast<const PiecewisePolyPath*>(m_path.get());
  if (!pp) return {};
  const auto& knots = pp->breakpoints();
  const auto n = static_cast<Eigen::Index>(knots.size());
  if (n <= m_baseGrid.size() || n > m_activeGrid.size()) return {};
  const auto stops = findVelocityDips(ToppraCore::velocityDipThreshold());
  if (stops.empty()) return {};
  // Only use the knots as the refinement grid if they preserve every input
  // point and none was skipped when merging closely spaced breakpoints.
  if (!std::includes(knots.begin(), knots.end(), m_baseGrid.data(),
                     m_baseGrid.data() + m_baseGrid.size()))
    return {};
  const Eigen::Map<const Vector> grid(knots.data(), n);
  // refineGridpoints adds the same number of geometric samples at each end.
  const Eigen::Index offset = (m_activeGrid.size() - n) / 2;
  if (m_activeGrid.segment(offset + 1, n - 2) != grid.segment(1, n - 2)) return {};

  // A hard stop in the cheap forward pass predicts a poorly resolved turn.
  // Split its jerk neighborhood before running the first third-order solve.
  std::vector<char> marked;
  const Eigen::Index radius = std::max(1, m_tuning.jerk_window);
  for (Eigen::Index k : stops) {
    const Eigen::Index i = k - offset;
    if (i <= 0 || i >= n - 1 || m_data.controllable_sets(k, 1) <= 0) continue;
    if (marked.empty()) marked.assign(n - 1, 0);
    std::fill(marked.begin() + std::max<Eigen::Index>(0, i - radius),
              marked.begin() + std::min(n - 1, i + radius), 1);
  }
  if (marked.empty()) return {};
  return bisectGrid(grid, std::move(marked));
}

Vector Toppra3Core::refineGridpoints(const Vector& input) const {
  // Merge piecewise polynomial breakpoints into the grid (snapping nearby
  // interior gridpoints within kBreakpointSpacing to avoid sliver intervals),
  // then refine the first and last intervals geometrically.
  Vector g = input;
  if (const auto* pp = dynamic_cast<const PiecewisePolyPath*>(m_path.get())) {
    const auto& breaks = pp->breakpoints();
    std::vector<value_type> merged;
    merged.reserve(g.size() + breaks.size());
    merged.push_back(g[0]);
    std::size_t b = 0;
    bool movable = false;  // the last point is an interior input gridpoint
    for (Eigen::Index i = 1; i < g.size(); ++i) {
      value_type next = g[i];
      bool nextMovable = i + 1 < g.size();
      const value_type tol = kBreakpointSpacing * (g[i] - g[i - 1]);
      while (b < breaks.size() && breaks[b] < g[i]) {
        const value_type point = breaks[b++];
        if (point - merged.back() <= tol) {
          if (movable && point > merged.back() &&
              (merged.size() < 2 || point - merged[merged.size() - 2] > tol)) {
            merged.back() = point;
            movable = false;
          }
        } else if (next - point <= tol) {
          if (nextMovable) {
            next = point;
            nextMovable = false;
          }
        } else {
          merged.push_back(point);
          movable = false;
        }
      }
      merged.push_back(next);
      movable = nextMovable;
    }
    g = Eigen::Map<const Vector>(merged.data(), merged.size());
  }
  const int L = m_endpointRefinement;
  const Eigen::Index n = g.size();
  if (L == 0 || n < 2) return g;
  const value_type d0 = g[1] - g[0], d1 = g[n - 1] - g[n - 2];
  std::vector<value_type> out;
  out.reserve(n + 2 * L);
  out.push_back(g[0]);
  auto appendInterior = [&](value_type point) {
    // With a single input interval, both refinements include its midpoint.
    // Very small endpoint offsets can also round to an existing point.
    if (point > out.back() && point < g[n - 1]) out.push_back(point);
  };
  for (int l = L; l > 0; --l) appendInterior(g[0] + std::ldexp(d0, -l));
  for (Eigen::Index i = 1; i + 1 < n; ++i) appendInterior(g[i]);
  for (int l = 1; l <= L; ++l) appendInterior(g[n - 1] - std::ldexp(d1, -l));
  out.push_back(g[n - 1]);
  return Eigen::Map<const Vector>(out.data(), out.size());
}

}  // namespace algorithm
}  // namespace vegam
