#include "algorithm/toppra3_core.hpp"

#include "tolerances.hpp"
#include "toppra3_types.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vegam/geometric_path/piecewise_poly_path.hpp>

namespace vegam {
namespace algorithm {
namespace {
constexpr int kGridSamples = 1000;
constexpr value_type kLn2 = 0.69314718055994531;
constexpr value_type kGridGrading = kLn2;  // adjacent intervals differ by at most exp(kLn2) = 2x
constexpr int kTurnSamples = 4;
constexpr value_type kBreakpointSpacing = 0.2;
constexpr value_type kTurnNoiseFloor = 1e-6;
constexpr value_type kStraightPolyTol = 1e-9;
constexpr value_type kMinBlendIntervals = 8.0;
constexpr value_type kJerkJumpErrorTol = 1e-4;
constexpr value_type kTurnScaleFraction = 2.0 / 3.0;
constexpr value_type kRefSpeedQuantile = 0.90;
constexpr value_type kActiveSpeedFraction = 1e-3;
constexpr value_type kJumpGradingFactor = 0.5;
constexpr value_type kMinJumpGradeFraction = 5e-4;

struct GridCountProfile {
  std::vector<value_type> positions;
  std::vector<value_type> count;
  std::vector<std::size_t> anchors;
  std::vector<char> anchorRequired;
};

PolyAnalysis analyzePiecewisePoly(const PiecewisePolyPath& pp, const Bound& I, bool fullAnalysis) {
  PolyAnalysis pa;
  pa.breaks.push_back(I[0]);
  for (value_type b : pp.breakpoints())
    if (b > pa.breaks.back() && b < I[1]) pa.breaks.push_back(b);
  pa.breaks.push_back(I[1]);
  const std::size_t segments = pa.breaks.size() - 1;
  const value_type length = I[1] - I[0];

  // Measure how much each segment turns the path: largest change of q' relative
  // to the largest |q'| of each moving joint, from kTurnSamples intervals per segment.
  Vector S(kTurnSamples * segments + 1);
  for (std::size_t i = 0; i < segments; ++i)
    for (int k = 0; k < kTurnSamples; ++k)
      S[kTurnSamples * i + k] = pa.breaks[i] + (pa.breaks[i + 1] - pa.breaks[i]) * k / kTurnSamples;
  S[S.size() - 1] = I[1];
  Vectors dq;
  pp.evalInto(S, 1, dq);
  Vector peak = Vector::Zero(pp.dof());
  for (const Vector& d : dq) peak = peak.cwiseMax(d.cwiseAbs());
  pa.peakDqMax = peak.maxCoeff();
  const value_type moving = vegam::detail::kNegligibleMotion * pa.peakDqMax;

  std::vector<Vector> segPeak(segments, Vector::Zero(pp.dof()));
  for (std::size_t i = 0; i < segments; ++i) {
    for (int k = 0; k <= kTurnSamples; ++k)
      segPeak[i] = segPeak[i].cwiseMax(dq[kTurnSamples * i + k].cwiseAbs());
  }

  // Robust per-joint reference speed: length-weighted quantile over active
  // sub-intervals so a localized Runge spike from closely spaced waypoints
  // cannot deflate turning estimates elsewhere, while joints that move only
  // briefly keep their true active speed scale.
  Vector ref = Vector::Zero(pp.dof());
  const std::size_t numSub = kTurnSamples * segments;
  std::vector<std::pair<value_type, value_type>> active;
  active.reserve(numSub);
  for (Eigen::Index j = 0; j < peak.size(); ++j) {
    value_type weightedSum = 0.0;
    for (std::size_t i = 0; i < segments; ++i) {
      const value_type w = (pa.breaks[i + 1] - pa.breaks[i]) / kTurnSamples;
      for (int k = 0; k < kTurnSamples; ++k) {
        const std::size_t idx = kTurnSamples * i + k;
        const value_type v = 0.5 * (std::abs(dq[idx][j]) + std::abs(dq[idx + 1][j]));
        weightedSum += w * v;
      }
    }
    const value_type meanSpeed = length > 0 ? weightedSum / length : 0.0;
    const value_type activeFloor = kActiveSpeedFraction * meanSpeed;
    active.clear();
    value_type activeWeight = 0.0;
    for (std::size_t i = 0; i < segments; ++i) {
      const value_type w = (pa.breaks[i + 1] - pa.breaks[i]) / kTurnSamples;
      for (int k = 0; k < kTurnSamples; ++k) {
        const std::size_t idx = kTurnSamples * i + k;
        const value_type v = 0.5 * (std::abs(dq[idx][j]) + std::abs(dq[idx + 1][j]));
        if (v > activeFloor) {
          active.emplace_back(v, w);
          activeWeight += w;
        }
      }
    }
    if (active.empty() || activeWeight <= 0.0) {
      ref[j] = peak[j];
    } else {
      std::sort(active.begin(), active.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
      const value_type target = kRefSpeedQuantile * activeWeight;
      value_type acc = 0.0;
      ref[j] = active.back().first;
      for (const auto& [v, w] : active) {
        acc += w;
        if (acc >= target) {
          ref[j] = v;
          break;
        }
      }
    }
  }
  pa.refDqMax = ref.maxCoeff();
  const value_type qSpan = std::max<value_type>(pa.refDqMax * length, 1e-12);

  pa.turn.assign(segments, 0.0);
  pa.isCurved.assign(segments, 0);
  for (std::size_t i = 0; i < segments; ++i) {
    Vector change = Vector::Zero(pp.dof());
    for (int k = 0; k < kTurnSamples; ++k)
      change += (dq[kTurnSamples * i + k + 1] - dq[kTurnSamples * i + k]).cwiseAbs();
    for (Eigen::Index j = 0; j < peak.size(); ++j) {
      const value_type denom = std::max(segPeak[i][j], ref[j]);
      if (denom > moving) pa.turn[i] = std::max(pa.turn[i], change[j] / denom);
    }
    if (!std::isfinite(pa.turn[i])) pa.turn[i] = 0;

    bool curved = pa.turn[i] > kTurnNoiseFloor;
    if (!curved && i < pp.numSegments()) {
      const auto coef = pp.segmentCoefficients(i);
      const value_type segLen = pa.breaks[i + 1] - pa.breaks[i];
      const Eigen::Index deg = coef.rows() - 1;
      for (Eigen::Index r = 0; r + 1 < deg; ++r) {
        if (coef.row(r).cwiseAbs().maxCoeff() * std::pow(segLen, deg - r) >
            kStraightPolyTol * qSpan) {
          curved = true;
          break;
        }
      }
    }
    pa.isCurved[i] = curved;
  }
  if (!fullAnalysis) return pa;

  // Include normalized q' jumps at interior breakpoints (e.g. polyline corners)
  // so sharp corners between straight segments receive turning resolution while
  // collinear multi-segment lines stay at turn = 0.
  pa.hasDerivJump.assign(segments + 1, 0);
  if (segments > 1 && pa.peakDqMax > 0) {
    Vector sL(segments), sR(segments);
    for (std::size_t i = 0; i < segments; ++i) {
      const value_type h = pa.breaks[i + 1] - pa.breaks[i];
      sL[i] = pa.breaks[i] + vegam::detail::kOneSidedOffset * h;
      sR[i] = pa.breaks[i + 1] - vegam::detail::kOneSidedOffset * h;
    }
    Vectors dqL, dqR;
    pp.evalInto(sL, 1, dqL);
    pp.evalInto(sR, 1, dqR);
    for (std::size_t i = 1; i < segments; ++i) {
      value_type jump = 0;
      for (Eigen::Index j = 0; j < peak.size(); ++j) {
        const value_type denom = std::max({segPeak[i - 1][j], segPeak[i][j], ref[j]});
        if (denom > moving) jump = std::max(jump, std::abs(dqL[i][j] - dqR[i - 1][j]) / denom);
      }
      if (std::isfinite(jump) && jump > kTurnNoiseFloor) {
        pa.hasDerivJump[i] = 1;
        pa.turn[i - 1] += jump;
        pa.turn[i] += jump;
      }
    }
  }

  // Classify localized blends (smooth curved segments bordering a straight
  // segment, without q' jumps at either end) so tight corner blends receive
  // dedicated resolution without misclassifying C0 polyline corners.
  pa.isBlend.assign(segments, 0);
  if (pp.degree() > 1) {
    for (std::size_t i = 0; i < segments; ++i) {
      if (!pa.isCurved[i] || pa.hasDerivJump[i] || pa.hasDerivJump[i + 1]) continue;
      const bool leftStraight = (i == 0) ? (segments > 1 && !pa.isCurved[1]) : !pa.isCurved[i - 1];
      const bool rightStraight =
          (i + 1 == segments) ? (segments > 1 && !pa.isCurved[segments - 2]) : !pa.isCurved[i + 1];
      if (leftStraight || rightStraight) pa.isBlend[i] = 1;
    }
  }

  pa.ddqJumpMax.assign(segments + 1, 0.0);
  pa.dddqJumpMax.assign(segments + 1, 0.0);
  if (segments > 1) {
    Vector sL(segments), sR(segments);
    for (std::size_t i = 0; i < segments; ++i) {
      const value_type h = pa.breaks[i + 1] - pa.breaks[i];
      sL[i] = pa.breaks[i] + vegam::detail::kOneSidedOffset * h;
      sR[i] = pa.breaks[i + 1] - vegam::detail::kOneSidedOffset * h;
    }
    Vectors q2L, q2R, q3L, q3R;
    pp.evalInto(sL, 2, q2L);
    pp.evalInto(sR, 2, q2R);
    pp.evalInto(sL, 3, q3L);
    pp.evalInto(sR, 3, q3R);
    for (std::size_t i = 1; i < segments; ++i) {
      pa.ddqJumpMax[i] = (q2L[i] - q2R[i - 1]).cwiseAbs().maxCoeff();
      pa.dddqJumpMax[i] = (q3L[i] - q3R[i - 1]).cwiseAbs().maxCoeff();
    }
  }
  return pa;
}

GridCountProfile piecewisePolyCountProfile(const PolyAnalysis& pa, const Bound& I,
                                           int intervalsPerSegment, int minIntervals,
                                           int maxIntervals) {
  const auto& breaks = pa.breaks;
  const std::size_t segments = breaks.size() - 1;
  const value_type length = I[1] - I[0];
  const value_type segCap = std::max<value_type>(1, intervalsPerSegment);
  const value_type turnScale = kTurnScaleFraction * segCap;
  const value_type blendFloor = std::min<value_type>(kMinBlendIntervals, segCap);
  const value_type baseTotal = static_cast<value_type>(minIntervals);

  // Assign interval counts per segment:
  //  - straight segments receive their length share of minIntervals (plus any
  //    turning induced by sharp q' corners at adjacent breakpoints)
  //  - smooth spline segments receive max(length share, turn * turnScale)
  //  - isolated blends bordering straight segments also receive at least blendFloor
  // All counts are capped at intervalsPerSegment (or blendFloor). This avoids a
  // fixed 400-interval density floor on multi-knot smooth splines while keeping
  // full resolution on random splines, polyline corners, and tight blends.
  std::vector<value_type> intervals(segments);
  auto assign = [&](value_type scale) {
    value_type sum = 0;
    for (std::size_t i = 0; i < segments; ++i) {
      const value_type lenShare = (breaks[i + 1] - breaks[i]) / length;
      value_type count = baseTotal * lenShare;
      if (pa.isBlend[i]) {
        count = std::max({count, blendFloor, turnScale * pa.turn[i]});
      } else if (pa.isCurved[i] || pa.turn[i] > kTurnNoiseFloor) {
        count = std::max(count, turnScale * pa.turn[i]);
      }
      count = std::min<value_type>(count, std::max(segCap, blendFloor));
      intervals[i] = std::max<value_type>(1e-4, count * scale);
      sum += intervals[i];
    }
    return sum;
  };
  const value_type total = assign(1.0);
  if (maxIntervals > 0 && total > maxIntervals) {
    assign(maxIntervals / total);
  } else if (total < baseTotal && total > 0) {
    assign(baseTotal / total);
  }

  // Graded spacing at breakpoints so neighboring intervals differ by at most 2x.
  std::vector<value_type> h(segments), H(segments + 1);
  for (std::size_t i = 0; i < segments; ++i) h[i] = (breaks[i + 1] - breaks[i]) / intervals[i];
  H[0] = h[0];
  H[segments] = h[segments - 1];
  const value_type minJumpH = kMinJumpGradeFraction * length;
  for (std::size_t i = 1; i < segments; ++i) {
    H[i] = std::min(h[i - 1], h[i]);
    if (pa.refDqMax > 0) {
      if (pa.dddqJumpMax[i] > 0) {
        const value_type hJump = kJumpGradingFactor * std::sqrt(pa.refDqMax / pa.dddqJumpMax[i]);
        H[i] = std::min(H[i], std::max(hJump, minJumpH));
      }
      if (pa.ddqJumpMax[i] > 0) {
        const value_type hJump = kJumpGradingFactor * (pa.refDqMax / pa.ddqJumpMax[i]);
        H[i] = std::min(H[i], std::max(hJump, minJumpH));
      }
    }
  }
  const value_type g = kGridGrading;
  for (std::size_t i = 0; i < segments; ++i)
    H[i + 1] = std::min(H[i + 1], H[i] + g * (breaks[i + 1] - breaks[i]));
  for (std::size_t i = segments; i-- > 0;)
    H[i] = std::min(H[i], H[i + 1] + g * (breaks[i + 1] - breaks[i]));

  GridCountProfile profile;
  profile.positions.push_back(I[0]);
  profile.count.push_back(0.0);
  profile.anchors.push_back(0);
  profile.anchorRequired.push_back(1);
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
    bool required = (i + 1 == segments);
    if (!required) {
      if (pa.isCurved[i] != pa.isCurved[i + 1] || pa.hasDerivJump[i + 1]) {
        required = true;
      } else if (pa.refDqMax > 0) {
        const value_type hLoc = std::max(h[i], h[i + 1]);
        required = pa.ddqJumpMax[i + 1] * hLoc > kJerkJumpErrorTol * pa.refDqMax ||
                   pa.dddqJumpMax[i + 1] * hLoc * hLoc > kJerkJumpErrorTol * pa.refDqMax;
      }
    }
    profile.anchorRequired.push_back(required);
  }
  if (maxIntervals > 0 && !profile.count.empty() && profile.count.back() > maxIntervals) {
    const value_type scale = static_cast<value_type>(maxIntervals) / profile.count.back();
    for (value_type& c : profile.count) c *= scale;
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
  value_type count = std::max<value_type>(intervalsPerSegment * (1 + turns), minIntervals);
  if (maxIntervals > 0) count = std::min<value_type>(count, maxIntervals);
  return {{I[0], I[1]}, {0.0, count}, {0, 1}, {1, 1}};
}

Vector gridpointsFromProfile(const GridCountProfile& profile, const Bound& I) {
  const auto& positions = profile.positions;
  const auto& count = profile.count;
  const auto& anchors = profile.anchors;
  const auto& required = profile.anchorRequired;
  // Place gridpoints at equal increments of cumulative interval count between
  // required anchor breakpoints separated by at least 0.5 intervals; closer
  // required breakpoints are merged later by refineGridpoints().
  std::vector<value_type> gridpoints{I[0]};
  std::size_t a0 = 0;
  for (std::size_t n = 1; n < anchors.size(); ++n) {
    const bool last = n + 1 == anchors.size();
    if (!last && !required[n]) continue;
    const std::size_t a1 = anchors[n];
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

}  // namespace

std::vector<char> classifyCurvedSegments(const PiecewisePolyPath& path) {
  return analyzePiecewisePoly(path, path.pathInterval(), false).isCurved;
}

Vector Toppra3Core::proposeGridpoints(const GeometricPath& path, int intervalsPerSegment,
                                      int minIntervals, int maxIntervals) {
  if (intervalsPerSegment < 1 || minIntervals < 1 || maxIntervals < 0 ||
      (maxIntervals > 0 && maxIntervals < minIntervals))
    throw std::invalid_argument(
        "proposeGridpoints: intervalsPerSegment and minIntervals must be at least 1, "
        "and maxIntervals must be 0 (uncapped) or at least minIntervals.");
  const Bound I = path.pathInterval();
  const auto* pp = dynamic_cast<const PiecewisePolyPath*>(&path);
  const GridCountProfile profile =
      pp ? piecewisePolyCountProfile(analyzePiecewisePoly(*pp, I, true), I, intervalsPerSegment,
                                     minIntervals, maxIntervals)
         : genericPathCountProfile(path, I, intervalsPerSegment, minIntervals, maxIntervals);
  return gridpointsFromProfile(profile, I);
}

Vector Toppra3Core::defaultGridpoints() const {
  const auto* pp = dynamic_cast<const PiecewisePolyPath*>(m_path.get());
  if (!pp) return proposeGridpoints(*m_path);
  const Bound I = m_path->pathInterval();
  if (!m_polyAnalysis || m_polyAnalysis->path != pp ||
      m_polyAnalysis->owner.lock().get() != m_path.get()) {
    m_polyAnalysis = std::make_unique<PolyAnalysis>(analyzePiecewisePoly(*pp, I, true));
    m_polyAnalysis->owner = m_path;
    m_polyAnalysis->path = pp;
  }
  return gridpointsFromProfile(piecewisePolyCountProfile(*m_polyAnalysis, I, 15, 40, 0), I);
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
  const Eigen::Index offset = m_endpointRefinement;
  if (m_activeGrid.size() != n + 2 * offset) return {};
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
  // skipping smooth interior spline knots whose third-derivative jump error
  // is negligible relative to the local grid spacing (unless general third-order
  // constraints require exact breakpoint alignment), then refine the first and
  // last intervals geometrically.
  Vector g = input;
  // Filter only when the piecewise polynomial is C2 and has no general
  // third-order constraints: lower-order paths (e.g. piecewise linear) and
  // smoothed corners keep all breakpoints so refineForwardGrid() and exact
  // discontinuity alignment remain intact.
  if (const auto* pp = dynamic_cast<const PiecewisePolyPath*>(m_path.get())) {
    const auto& breaks = pp->breakpoints();
    std::vector<char> keepBreak;
    bool filterSmooth = hasThirdOrderConstraints() && m_generalThirdOrderConstraints.empty() &&
                        breaks.size() >= 3 && pp->numSegments() >= 2;
    if (filterSmooth) {
      // Only skip redundant smooth knots when the requested grid is already
      // coarser than the spline knot spacing (and not a superset of m_baseGrid
      // used by refineForwardGrid() on smoothed corners).
      const auto& knots = pp->breakpoints();
      const bool supersetOfKnots = knots.size() > static_cast<std::size_t>(m_baseGrid.size()) &&
                                   std::includes(knots.begin(), knots.end(), m_baseGrid.data(),
                                                 m_baseGrid.data() + m_baseGrid.size());
      if (supersetOfKnots) {
        filterSmooth = false;
      } else {
        if (!m_polyAnalysis || m_polyAnalysis->path != pp ||
            m_polyAnalysis->owner.lock().get() != m_path.get()) {
          m_polyAnalysis = std::make_unique<PolyAnalysis>(
              analyzePiecewisePoly(*pp, m_path->pathInterval(), true));
          m_polyAnalysis->owner = m_path;
          m_polyAnalysis->path = pp;
        }
        const PolyAnalysis& pa = *m_polyAnalysis;
        keepBreak.assign(breaks.size(), 0);
        const std::size_t nInt = pa.breaks.size();
        std::size_t bi = 0;
        for (std::size_t k = 1; k + 1 < nInt; ++k) {
          while (bi < breaks.size() && breaks[bi] < pa.breaks[k]) ++bi;
          if (bi >= breaks.size()) break;
          if (pa.isCurved[k - 1] != pa.isCurved[k] || pa.hasDerivJump[k]) {
            keepBreak[bi] = 1;
          } else if (pa.refDqMax > 0) {
            const auto it = std::lower_bound(g.data(), g.data() + g.size(), pa.breaks[k]);
            const Eigen::Index idx = std::clamp<Eigen::Index>(it - g.data(), 1, g.size() - 1);
            const value_type hLoc = g[idx] - g[idx - 1];
            if (pa.ddqJumpMax[k] * hLoc > kJerkJumpErrorTol * pa.refDqMax ||
                pa.dddqJumpMax[k] * hLoc * hLoc > kJerkJumpErrorTol * pa.refDqMax)
              keepBreak[bi] = 1;
          }
        }
      }
    }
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
        const value_type point = breaks[b];
        const bool keep = !filterSmooth || keepBreak[b];
        ++b;
        if (!keep) continue;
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
  const Eigen::Index n = g.size();
  if (m_endpointRefinement > 0 && n >= 2) {
    const value_type d0 = g[1] - g[0], d1 = g[n - 1] - g[n - 2];
    std::vector<value_type> out;
    out.reserve(n + 2 * m_endpointRefinement);
    out.push_back(g[0]);
    auto appendInterior = [&](value_type point) {
      // With a single input interval, both refinements include its midpoint.
      // Very small endpoint offsets can also round to an existing point.
      if (point > out.back() && point < g[n - 1]) out.push_back(point);
    };
    for (int l = m_endpointRefinement; l > 0; --l) appendInterior(g[0] + std::ldexp(d0, -l));
    for (Eigen::Index i = 1; i + 1 < n; ++i) appendInterior(g[i]);
    for (int l = 1; l <= m_endpointRefinement; ++l) appendInterior(g[n - 1] - std::ldexp(d1, -l));
    out.push_back(g[n - 1]);
    g = Eigen::Map<const Vector>(out.data(), out.size());
  }
  // Snap any interior gridpoint landing inside OutputSamples::breakpointKinks'
  // 1e-6 * h endpoint exclusion zone of a polynomial breakpoint (including
  // filtered smooth knots or endpoint-refined points) onto the exact breakpoint
  // so exact-knot evaluations never mix left q''' with right s''' across a ULP.
  if (const auto* pp = dynamic_cast<const PiecewisePolyPath*>(m_path.get())) {
    const auto& breaks = pp->breakpoints();
    std::size_t bi = 0;
    for (Eigen::Index i = 1; i + 1 < g.size(); ++i) {
      const value_type snapL = 1e-6 * (g[i] - g[i - 1]);
      const value_type snapR = 1e-6 * (g[i + 1] - g[i]);
      while (bi < breaks.size() && breaks[bi] < g[i] - snapL) ++bi;
      if (bi < breaks.size() && breaks[bi] <= g[i] + snapR && breaks[bi] > g[i - 1] &&
          breaks[bi] < g[i + 1]) {
        g[i] = breaks[bi];
      }
    }
  }
  return g;
}

}  // namespace algorithm
}  // namespace vegam
