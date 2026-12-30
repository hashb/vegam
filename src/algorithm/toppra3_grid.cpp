#include "algorithm/toppra3_core.hpp"

#include "tolerances.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vegam/geometric_path/piecewise_poly_path.hpp>

namespace vegam {
namespace algorithm {
namespace {
constexpr int kGridSamples = 1000, kTurnSamples = 4;
constexpr value_type kGridGrading = 0.69314718055994531;  // ln(2): adjacent intervals differ <= 2x
constexpr value_type kBreakpointSpacing = 0.2, kTurnNoiseFloor = 1e-6, kStraightPolyTol = 1e-9;
constexpr value_type kMinBlendIntervals = 8.0, kJerkJumpErrorTol = 1e-4,
                     kTurnScaleFraction = 2.0 / 3.0;
constexpr value_type kRefSpeedQuantile = 0.90, kActiveSpeedFraction = 1e-3;
constexpr value_type kJumpGradingFactor = 0.5, kMinJumpGradeFraction = 5e-4;

struct GridCountProfile {
  std::vector<value_type> positions, count;
  std::vector<std::size_t> anchors;
  std::vector<char> anchorRequired;
};

struct PolyAnalysis {
  std::vector<value_type> breaks, turn, ddqJumpMax, dddqJumpMax;
  std::vector<char> isCurved, isBlend, hasDerivJump;
  value_type peakDqMax = 0.0, refDqMax = 0.0;

  bool requiresBreakpoint(std::size_t k, value_type hLoc) const {
    return isCurved[k - 1] != isCurved[k] || hasDerivJump[k] ||
           (refDqMax > 0 && (ddqJumpMax[k] * hLoc > kJerkJumpErrorTol * refDqMax ||
                             dddqJumpMax[k] * hLoc * hLoc > kJerkJumpErrorTol * refDqMax));
  }
};

PolyAnalysis analyzePiecewisePoly(const PiecewisePolyPath& pp, const Bound& I, bool fullAnalysis) {
  PolyAnalysis pa;
  pa.breaks.push_back(I[0]);
  for (value_type b : pp.breakpoints())
    if (b > pa.breaks.back() && b < I[1]) pa.breaks.push_back(b);
  pa.breaks.push_back(I[1]);
  const std::size_t segments = pa.breaks.size() - 1;
  const value_type length = I[1] - I[0];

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
  for (std::size_t i = 0; i < segments; ++i)
    for (int k = 0; k <= kTurnSamples; ++k)
      segPeak[i] = segPeak[i].cwiseMax(dq[kTurnSamples * i + k].cwiseAbs());

  Vector ref = Vector::Zero(pp.dof());
  std::vector<std::pair<value_type, value_type>> active;
  active.reserve(kTurnSamples * segments);
  for (Eigen::Index j = 0; j < peak.size(); ++j) {
    active.clear();
    value_type weightedSum = 0.0;
    for (std::size_t i = 0; i < segments; ++i) {
      const value_type w = (pa.breaks[i + 1] - pa.breaks[i]) / kTurnSamples;
      for (int k = 0; k < kTurnSamples; ++k) {
        const std::size_t idx = kTurnSamples * i + k;
        const value_type v = 0.5 * (std::abs(dq[idx][j]) + std::abs(dq[idx + 1][j]));
        weightedSum += w * v;
        active.emplace_back(v, w);
      }
    }
    const value_type floor = length > 0 ? kActiveSpeedFraction * (weightedSum / length) : 0.0;
    active.erase(
        std::remove_if(active.begin(), active.end(),
                       [floor](const auto& vw) { return !(vw.first > floor && vw.second > 0); }),
        active.end());
    ref[j] = active.empty() ? peak[j] : vegam::detail::weightedQuantile(active, kRefSpeedQuantile);
  }
  pa.refDqMax = ref.maxCoeff();
  const value_type qSpan = std::max<value_type>(pa.refDqMax * length, 1e-12);

  pa.turn.assign(segments, 0.0);
  pa.isCurved.assign(segments, 0);
  for (std::size_t i = 0; i < segments; ++i) {
    Vector change = Vector::Zero(pp.dof());
    for (int k = 0; k < kTurnSamples; ++k)
      change += (dq[kTurnSamples * i + k + 1] - dq[kTurnSamples * i + k]).cwiseAbs();
    for (Eigen::Index j = 0; j < peak.size(); ++j)
      if (const value_type denom = std::max(segPeak[i][j], ref[j]); denom > moving)
        pa.turn[i] = std::max(pa.turn[i], change[j] / denom);
    if (!std::isfinite(pa.turn[i])) pa.turn[i] = 0;
    bool curved = pa.turn[i] > kTurnNoiseFloor;
    if (!curved && i < pp.numSegments()) {
      const auto coef = pp.segmentCoefficients(i);
      const value_type segLen = pa.breaks[i + 1] - pa.breaks[i];
      const Eigen::Index deg = coef.rows() - 1;
      for (Eigen::Index r = 0; r + 1 < deg && !curved; ++r)
        curved = coef.row(r).cwiseAbs().maxCoeff() * std::pow(segLen, deg - r) >
                 kStraightPolyTol * qSpan;
    }
    pa.isCurved[i] = curved;
  }
  if (!fullAnalysis) return pa;

  pa.hasDerivJump.assign(segments + 1, 0);
  pa.ddqJumpMax.assign(segments + 1, 0.0);
  pa.dddqJumpMax.assign(segments + 1, 0.0);
  if (segments > 1) {
    Vector sL(segments), sR(segments);
    for (std::size_t i = 0; i < segments; ++i) {
      const value_type h = pa.breaks[i + 1] - pa.breaks[i];
      sL[i] = pa.breaks[i] + vegam::detail::kOneSidedOffset * h;
      sR[i] = pa.breaks[i + 1] - vegam::detail::kOneSidedOffset * h;
    }
    if (pa.peakDqMax > 0) {
      Vectors dqL, dqR;
      pp.evalInto(sL, 1, dqL);
      pp.evalInto(sR, 1, dqR);
      for (std::size_t i = 1; i < segments; ++i) {
        value_type jump = 0;
        for (Eigen::Index j = 0; j < peak.size(); ++j)
          if (const value_type denom = std::max({segPeak[i - 1][j], segPeak[i][j], ref[j]});
              denom > moving)
            jump = std::max(jump, std::abs(dqL[i][j] - dqR[i - 1][j]) / denom);
        if (std::isfinite(jump) && jump > kTurnNoiseFloor) {
          pa.hasDerivJump[i] = 1;
          pa.turn[i - 1] += jump;
          pa.turn[i] += jump;
        }
      }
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
  pa.isBlend.assign(segments, 0);
  for (std::size_t i = 0; i < segments; ++i) {
    if (!pa.isCurved[i]) continue;
    const bool leftS = (i == 0) ? (segments > 1 && !pa.isCurved[1]) : !pa.isCurved[i - 1];
    const bool rightS =
        (i + 1 == segments) ? (segments > 1 && !pa.isCurved[segments - 2]) : !pa.isCurved[i + 1];
    if (leftS || rightS) pa.isBlend[i] = 1;
  }
  return pa;
}

GridCountProfile piecewisePolyCountProfile(const PiecewisePolyPath& pp, const Bound& I,
                                           int intervalsPerSegment, int minIntervals,
                                           int maxIntervals) {
  const PolyAnalysis pa = analyzePiecewisePoly(pp, I, true);
  const auto& breaks = pa.breaks;
  const std::size_t segments = breaks.size() - 1;
  const value_type length = I[1] - I[0], segCap = std::max<value_type>(1, intervalsPerSegment);
  const value_type turnScale = kTurnScaleFraction * segCap,
                   blendFloor = std::min<value_type>(kMinBlendIntervals, segCap),
                   baseTotal = static_cast<value_type>(minIntervals);

  std::vector<value_type> intervals(segments);
  auto assign = [&](value_type scale) {
    value_type sum = 0;
    for (std::size_t i = 0; i < segments; ++i) {
      value_type count = baseTotal * (breaks[i + 1] - breaks[i]) / length;
      if (pa.isBlend[i])
        count = std::max({count, blendFloor, turnScale * pa.turn[i]});
      else if (pa.isCurved[i] || pa.turn[i] > kTurnNoiseFloor)
        count = std::max(count, turnScale * pa.turn[i]);
      intervals[i] =
          std::max<value_type>(1e-4, std::min(count, std::max(segCap, blendFloor)) * scale);
      sum += intervals[i];
    }
    return sum;
  };
  const value_type total = assign(1.0);
  if (maxIntervals > 0 && total > maxIntervals)
    assign(maxIntervals / total);
  else if (total < baseTotal && total > 0)
    assign(baseTotal / total);

  std::vector<value_type> h(segments), H(segments + 1);
  for (std::size_t i = 0; i < segments; ++i) h[i] = (breaks[i + 1] - breaks[i]) / intervals[i];
  H[0] = h[0];
  H[segments] = h[segments - 1];
  const value_type minJumpH = kMinJumpGradeFraction * length;
  for (std::size_t i = 1; i < segments; ++i) {
    H[i] = std::min(h[i - 1], h[i]);
    if (pa.refDqMax > 0) {
      if (pa.dddqJumpMax[i] > 0)
        H[i] = std::min(
            H[i],
            std::max(kJumpGradingFactor * std::sqrt(pa.refDqMax / pa.dddqJumpMax[i]), minJumpH));
      if (pa.ddqJumpMax[i] > 0)
        H[i] = std::min(H[i],
                        std::max(kJumpGradingFactor * (pa.refDqMax / pa.ddqJumpMax[i]), minJumpH));
    }
  }
  const value_type g = kGridGrading;
  for (std::size_t i = 0; i < segments; ++i)
    H[i + 1] = std::min(H[i + 1], H[i] + g * (breaks[i + 1] - breaks[i]));
  for (std::size_t i = segments; i-- > 0;)
    H[i] = std::min(H[i], H[i + 1] + g * (breaks[i + 1] - breaks[i]));

  GridCountProfile profile{{I[0]}, {0.0}, {0}, {1}};
  auto pushPt = [&](value_type pos, value_type c) {
    profile.positions.push_back(pos);
    profile.count.push_back(c);
  };
  for (std::size_t i = 0; i < segments; ++i) {
    const value_type len = breaks[i + 1] - breaks[i], H0 = H[i], H1 = H[i + 1];
    const value_type xm = std::clamp(0.5 * (len + (H1 - H0) / g), 0.0, len);
    const value_type xl = std::clamp((h[i] - H0) / g, 0.0, xm);
    const value_type xr = std::clamp(len - (h[i] - H1) / g, xm, len);
    const value_type cl = std::log1p(g * xl / H0) / g, cr = std::log1p(g * (len - xr) / H1) / g;
    const value_type c0 = profile.count.back(), all = cl + (xr - xl) / h[i] + cr;
    for (int k = 1; k < cl; ++k) pushPt(breaks[i] + H0 * std::expm1(g * k) / g, c0 + k);
    if (xl > 0 && xl < len) pushPt(breaks[i] + xl, c0 + cl);
    if (xr > xl && xr < len) pushPt(breaks[i] + xr, c0 + all - cr);
    for (int k = static_cast<int>(std::ceil(cr)) - 1; k >= 1; --k)
      pushPt(breaks[i + 1] - H1 * std::expm1(g * k) / g, c0 + all - k);
    pushPt(breaks[i + 1], c0 + all);
    profile.anchors.push_back(profile.positions.size() - 1);
    profile.anchorRequired.push_back(i + 1 == segments ||
                                     pa.requiresBreakpoint(i + 1, std::max(h[i], h[i + 1])));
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
      pp ? piecewisePolyCountProfile(*pp, I, intervalsPerSegment, minIntervals, maxIntervals)
         : genericPathCountProfile(path, I, intervalsPerSegment, minIntervals, maxIntervals);
  std::vector<value_type> gridpoints{I[0]};
  std::size_t a0 = 0;
  for (std::size_t n = 1; n < profile.anchors.size(); ++n) {
    const bool last = n + 1 == profile.anchors.size();
    if (!last && !profile.anchorRequired[n]) continue;
    const std::size_t a1 = profile.anchors[n];
    const value_type span = profile.count[a1] - profile.count[a0];
    if (span < 0.5 && !last) continue;
    if (span < 0.5 && gridpoints.size() > 1) {
      gridpoints.back() = I[1];
      break;
    }
    const long intervals = std::max(1L, std::lround(span));
    std::size_t i = a0;
    for (long k = 1; k < intervals; ++k) {
      const value_type target = profile.count[a0] + span * k / intervals;
      while (i + 1 < a1 && profile.count[i + 1] < target) ++i;
      const value_type w = std::clamp(
          (target - profile.count[i]) / (profile.count[i + 1] - profile.count[i]), 0.0, 1.0);
      const value_type point =
          profile.positions[i] + w * (profile.positions[i + 1] - profile.positions[i]);
      if (point > gridpoints.back() && point < profile.positions[a1]) gridpoints.push_back(point);
    }
    gridpoints.push_back(profile.positions[a1]);
    a0 = a1;
  }
  return Eigen::Map<const Vector>(gridpoints.data(), gridpoints.size());
}

Vector Toppra3Core::refineForwardGrid(bool& countRefinement) const {
  countRefinement = false;
  if (!hasThirdOrderConstraints()) return {};
  const auto stops = findVelocityDips(ToppraCore::velocityDipThreshold());
  if (stops.empty()) return {};
  if (const auto* pp = dynamic_cast<const PiecewisePolyPath*>(m_path.get())) {
    const auto& knots = pp->breakpoints();
    const auto n = static_cast<Eigen::Index>(knots.size());
    const Eigen::Index offset = endpointRefinement();
    if (n > m_baseGrid.size() && m_activeGrid.size() == n + 2 * offset &&
        std::includes(knots.begin(), knots.end(), m_baseGrid.data(),
                      m_baseGrid.data() + m_baseGrid.size())) {
      const Eigen::Map<const Vector> grid(knots.data(), n);
      if (m_activeGrid.segment(offset + 1, n - 2) == grid.segment(1, n - 2)) {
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
        Eigen::Index bisected = 0;
        Vector refined = bisectGrid(grid, std::move(marked), &bisected);
        if (bisected == 0) return {};
        countRefinement = true;
        return refined;
      }
    }
  }
  std::vector<char> marked;
  for (Eigen::Index k : stops) {
    // Finer gridpoints do not help where the limits themselves require a stop.
    if (m_data.controllable_sets(k, 1) <= 0) continue;
    if (marked.empty()) marked.assign(m_N, 0);
    marked[k - 1] = marked[k] = 1;
  }
  if (marked.empty()) return {};
  Eigen::Index bisected = 0;
  Vector refined = adaptBaseGrid(marked, false, &bisected);
  return bisected > 0 ? refined : Vector{};
}

Vector refinePathGridpoints(const GeometricPath& path, const Vector& input, const Vector& baseGrid,
                            const detail::LimitSteps* limitSteps, bool filterSmooth, int ep0,
                            int ep1) {
  Vector g = input;
  if (const auto* pp = dynamic_cast<const PiecewisePolyPath*>(&path)) {
    const auto& breaks = pp->breakpoints();
    std::vector<char> keepBreak, forceBreak;
    bool doFilter = filterSmooth && breaks.size() >= 3 && pp->numSegments() >= 2;
    if (doFilter) {
      if (breaks.size() > static_cast<std::size_t>(baseGrid.size()) &&
          std::includes(breaks.begin(), breaks.end(), baseGrid.data(),
                        baseGrid.data() + baseGrid.size())) {
        doFilter = false;
      } else {
        const PolyAnalysis pa = analyzePiecewisePoly(*pp, path.pathInterval(), true);
        keepBreak.assign(breaks.size(), 0);
        forceBreak.assign(breaks.size(), 0);
        std::size_t bi = 0;
        for (std::size_t k = 1; k + 1 < pa.breaks.size(); ++k) {
          while (bi < breaks.size() && breaks[bi] < pa.breaks[k]) ++bi;
          if (bi >= breaks.size()) break;
          const auto it = std::lower_bound(g.data(), g.data() + g.size(), pa.breaks[k]);
          const Eigen::Index idx = std::clamp<Eigen::Index>(it - g.data(), 1, g.size() - 1);
          const value_type hLoc = g[idx] - g[idx - 1];
          if (pa.requiresBreakpoint(k, hLoc)) {
            keepBreak[bi] = 1;
            const value_type segMin =
                std::min(pa.breaks[k] - pa.breaks[k - 1], pa.breaks[k + 1] - pa.breaks[k]);
            if (pa.isCurved[k - 1] && pa.isCurved[k] && segMin > 5e-3 * hLoc && pa.refDqMax > 0 &&
                pa.dddqJumpMax[k] * hLoc * hLoc > 0.05 * pa.refDqMax)
              forceBreak[bi] = 1;
          }
        }
      }
    }
    std::vector<value_type> merged{g[0]};
    merged.reserve(static_cast<std::size_t>(g.size()) + breaks.size());
    const value_type minGap = 1e-9 * (g[g.size() - 1] - g[0]);
    std::size_t b = 0;
    bool movable = false;
    for (Eigen::Index i = 1; i < g.size(); ++i) {
      value_type next = g[i];
      bool nextMovable = i + 1 < g.size() && !(limitSteps && limitSteps->isStep(next));
      const value_type tol = kBreakpointSpacing * (g[i] - g[i - 1]);
      while (b < breaks.size() && breaks[b] < g[i]) {
        const value_type point = breaks[b];
        const bool keep = !doFilter || keepBreak[b];
        const bool force = doFilter && forceBreak[b];
        ++b;
        if (!keep) continue;
        if (point <= merged.back() + minGap) {
          movable = false;
          continue;
        }
        if (point - merged.back() <= tol) {
          if (movable && (merged.size() < 2 || point - merged[merged.size() - 2] > tol)) {
            merged.back() = point;
            movable = false;
          } else if (force) {
            merged.push_back(point);
            movable = false;
          }
        } else if (next - point <= tol) {
          if (nextMovable) {
            next = point;
            nextMovable = false;
          } else if (force && next - point > minGap) {
            merged.push_back(point);
            movable = false;
          }
        } else {
          merged.push_back(point);
          movable = false;
        }
      }
      if (next - merged.back() > minGap || i + 1 == g.size()) {
        merged.push_back(next);
        movable = nextMovable;
      }
    }
    g = Eigen::Map<const Vector>(merged.data(), static_cast<Eigen::Index>(merged.size()));
  }
  const Eigen::Index n = g.size();
  if ((ep0 > 0 || ep1 > 0) && n >= 2) {
    const value_type d0 = g[1] - g[0], d1 = g[n - 1] - g[n - 2];
    std::vector<value_type> out{g[0]};
    out.reserve(static_cast<std::size_t>(n + ep0 + ep1));
    auto appendInterior = [&](value_type pt) {
      if (pt > out.back() && pt < g[n - 1]) out.push_back(pt);
    };
    for (int l = ep0; l > 0; --l) appendInterior(g[0] + std::ldexp(d0, -l));
    for (Eigen::Index i = 1; i + 1 < n; ++i) appendInterior(g[i]);
    for (int l = 1; l <= ep1; ++l) appendInterior(g[n - 1] - std::ldexp(d1, -l));
    out.push_back(g[n - 1]);
    g = Eigen::Map<const Vector>(out.data(), static_cast<Eigen::Index>(out.size()));
  }
  if (const auto* pp = dynamic_cast<const PiecewisePolyPath*>(&path)) {
    const auto& breaks = pp->breakpoints();
    std::size_t bi = 0;
    for (Eigen::Index i = 1; i + 1 < g.size(); ++i) {
      if (limitSteps && limitSteps->isStep(g[i])) continue;
      const value_type snapL = 1e-6 * (g[i] - g[i - 1]), snapR = 1e-6 * (g[i + 1] - g[i]);
      while (bi < breaks.size() && breaks[bi] < g[i] - snapL) ++bi;
      if (bi < breaks.size() && breaks[bi] <= g[i] + snapR && breaks[bi] > g[i - 1] &&
          breaks[bi] < g[i + 1])
        g[i] = breaks[bi];
    }
  }
  return g;
}

Vector Toppra3Core::refineGridpoints(const Vector& input) const {
  const int epLevels = endpointRefinement();
  int ep0 = epLevels, ep1 = epLevels;
  if (epLevels > 0 && input.size() >= 2 && curveMode() && hasThirdOrderConstraints() &&
      !m_customEndpointRefinement && epLevels < kEndpointRefinement) {
    const value_type span = input[input.size() - 1] - input[0];
    auto endLevels = [&](value_type s) {
      const Vector dq = m_path->evalSingle(s, 1), ddq = m_path->evalSingle(s, 2);
      return dq.cwiseAbs().maxCoeff() <= 1e-6 * span * ddq.cwiseAbs().maxCoeff()
                 ? kEndpointRefinement
                 : epLevels;
    };
    ep0 = endLevels(input[0]);
    ep1 = endLevels(input[input.size() - 1]);
  }
  const bool filterSmooth = hasThirdOrderConstraints() && m_generalThirdOrderConstraints.empty();
  return refinePathGridpoints(*m_path, input, m_baseGrid, m_limitSteps.get(), filterSmooth, ep0,
                              ep1);
}

}  // namespace algorithm
}  // namespace vegam
