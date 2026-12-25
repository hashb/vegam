// Sampling of the output trajectory for the limit enforcement.
//
// Ideas from intrinsic-core (https://github.com/intrinsic-ai/intrinsic-core):
// checking the sampled output trajectory against the limits.
// No code from intrinsic-core is included.

#include "constraint/limit_ratios.hpp"
#include "constraint/raw_params.hpp"
#include "output_samples.hpp"
#include "parameterizer_internal.hpp"
#include "tolerances.hpp"
#include "tool_curve.hpp"
#include "torque_curve.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <typeinfo>
#include <vegam/constraint/componentwise.hpp>
#include <vegam/constraint/joint_acceleration.hpp>
#include <vegam/constraint/joint_jerk.hpp>
#include <vegam/constraint/joint_velocity.hpp>
#include <vegam/geometric_path/piecewise_poly_path.hpp>
#include <vegam/parameterizer.hpp>
#include <vegam/parameterizer/const_accel.hpp>
#include <vegam/parameterizer/quintic_spline.hpp>

namespace vegam {
namespace detail {

namespace {
constexpr value_type kSamplesPerTurn = 64;
constexpr std::size_t kChunkSize = 512;
constexpr std::size_t kLargeChunkSize = 65536;
// Overshoot safety multiplier above max(a, b, c) for concave-down coarse triples.
// (An exact parabola through 3 uniform points overshoots by at most 1/8 * (max - min).)
constexpr value_type kAdaptiveOvershootShare = 0.5;
// Signed ratio swing above which a 3-point coarse check cannot rule out a degree-4 S-curve
// inflection peak near the limit (e.g. clamped-end deceleration intervals) and must refine.
constexpr value_type kAdaptiveLargeSwing = 0.35;
// Path-position resolution delta = 0.25% of the path interval. For position-dependent limits,
// every interval is subdivided so consecutive path-position gaps stay below 2 * delta (0.5%),
// guaranteeing any slow zone wider than 2 * delta is enforced regardless of grid coarseness.
constexpr value_type kPositionLimitResolution = 0.0025;

int intervalSubdivisions(int M, value_type dt, value_type mean_dt, value_type ds,
                         value_type pathSpan, bool limitsVary) {
  int Mk =
      std::max<int>(M, static_cast<int>(std::min<value_type>(64.0 * M, std::ceil(dt / mean_dt))));
  if (limitsVary && pathSpan > 0 && ds > 0) {
    // On ConstAccel and QuinticSpline, max ds/dt <= 2 * mean ds/dt on an interval,
    // so Mk >= ceil(ds / delta) keeps every consecutive sample gap < 2 * delta.
    const int minForDelta = static_cast<int>(std::ceil(ds / (kPositionLimitResolution * pathSpan)));
    Mk = std::max(Mk, minForDelta);
  }
  return Mk;
}

// Stream built-in componentwise constraints (constant or C++ scale points) in L2-resident chunks;
// give custom or callback-backed constraints large batches to avoid repeated Python round-trips.
std::size_t chunkSizeFor(const LinearConstraintPtrs& constraints) {
  for (const LinearConstraintPtr& c : constraints) {
    const auto* cc = dynamic_cast<const constraint::ComponentwiseConstraint*>(c.get());
    if (cc == nullptr || (cc->isPositionDependent() && !cc->hasScalePoints()))
      return kLargeChunkSize;
  }
  return kChunkSize;
}

// Per-segment turn of q' relative to peak |q'| across moving joints.
std::vector<value_type> segmentTurns(const PiecewisePolyPath& path) {
  const std::vector<value_type>& breaks = path.breakpoints();
  const std::size_t n = breaks.size() - 1;
  Vector positions(2 * n + 1);
  for (std::size_t i = 0; i < n; ++i) {
    positions[2 * i] = breaks[i];
    positions[2 * i + 1] = 0.5 * (breaks[i] + breaks[i + 1]);
  }
  positions[2 * n] = breaks[n];
  const Vectors d = path.eval(positions, 1);
  Vector peak = Vector::Zero(d[0].size());
  for (const Vector& x : d) peak = peak.cwiseMax(x.cwiseAbs());
  const value_type floor = detail::kNegligibleMotion * peak.maxCoeff();
  std::vector<value_type> turn(n, 0);
  for (std::size_t i = 0; i < n; ++i)
    for (Eigen::Index j = 0; j < peak.size(); ++j) {
      if (!(peak[j] > floor)) continue;
      turn[i] = std::max({turn[i], std::abs(d[2 * i + 1][j] - d[2 * i][j]) / peak[j],
                          std::abs(d[2 * i + 2][j] - d[2 * i + 1][j]) / peak[j]});
    }
  return turn;
}

// Bisect s(t) to find the fractional time in interval owner[i] where s(t) == target[i].
void crossingFractions(const Parameterizer& traj, const std::vector<Eigen::Index>& owner,
                       const std::vector<value_type>& target, int bisections,
                       std::vector<value_type>& fraction) {
  const Vector& times = traj.times();
  const Eigen::Index nb = static_cast<Eigen::Index>(owner.size());
  Vector lo = Vector::Zero(nb), hi = Vector::Ones(nb), t(nb), s, sd, sdd, sddd;
  for (int it = 0; it < bisections; ++it) {
    for (Eigen::Index i = 0; i < nb; ++i)
      t[i] = times[owner[i]] + 0.5 * (lo[i] + hi[i]) * (times[owner[i] + 1] - times[owner[i]]);
    traj.evalPathPosition(t, s, sd, sdd, sddd);
    for (Eigen::Index i = 0; i < nb; ++i)
      (s[i] < target[i] ? lo[i] : hi[i]) = 0.5 * (lo[i] + hi[i]);
  }
  fraction.resize(owner.size());
  for (Eigen::Index i = 0; i < nb; ++i)
    fraction[static_cast<std::size_t>(i)] = detail::awayFromEnds(0.5 * (lo[i] + hi[i]));
}

// Maximum component ratio in one column, propagating NaN via `sum` (values are never -inf).
value_type maxColumnRatio(const value_type* each, std::size_t nr, bool& anyNeg) {
  value_type v = each[0], sum = v;
  if (v < 0) anyNeg = true;
  for (std::size_t k = 1; k < nr; ++k) {
    const value_type ek = each[k];
    if (ek < 0) anyNeg = true;
    sum += ek;
    v = ek > v ? ek : v;
  }
  return std::isnan(sum) ? sum : v;
}

}  // namespace

void OutputSamples::findBreakpointKinks(const Parameterizer& traj, const Vector& g,
                                        const GeometricPath& path, bool useSkipMask) {
  m_kinkOwner.clear();
  m_kinkTarget.clear();
  m_kinkFirstPiece.clear();
  m_kinkFractions.clear();
  const auto* pp = dynamic_cast<const PiecewisePolyPath*>(&path);
  if (!pp) return;
  const Eigen::Index N = g.size() - 1;
  const std::vector<value_type>& breaks = pp->breakpoints();
  Eigen::Index k = 0;
  for (std::size_t i = 0; i < breaks.size(); ++i) {
    const value_type b = breaks[i];
    while (k < N && g[k + 1] <= b) ++k;
    if (k >= N) break;
    if (useSkipMask && m_intervalSkipped[static_cast<std::size_t>(k)]) continue;
    const value_type h = g[k + 1] - g[k];
    if (b - g[k] > 1e-6 * h && g[k + 1] - b > 1e-6 * h) {
      if (m_kinkOwner.empty() || m_kinkOwner.back() != k)
        m_kinkFirstPiece.push_back(static_cast<Eigen::Index>(i) - 1);
      m_kinkOwner.push_back(k);
      m_kinkTarget.push_back(b);
    }
  }
  if (m_kinkOwner.empty()) return;
  crossingFractions(traj, m_kinkOwner, m_kinkTarget, 30, m_kinkFractions);
  if (m_segmentTurn.empty()) m_segmentTurn = segmentTurns(*pp);
}

void OutputSamples::addPieceFractions(const value_type* kinks, std::size_t numKinks,
                                      Eigen::Index firstPiece, int M, int Mk) {
  const int blendCap = std::max(16, M);
  value_type from = 0;
  for (std::size_t i = 0; i <= numKinks; ++i) {
    const value_type to = i < numKinks ? kinks[i] : 1;
    const std::size_t piece = static_cast<std::size_t>(firstPiece) + i;
    const value_type turn = piece < m_segmentTurn.size() ? m_segmentTurn[piece] : 1;
    const int inside =
        std::min<int>(blendCap - 1 - static_cast<int>((to - from) * Mk),
                      static_cast<int>(std::ceil(kSamplesPerTurn * std::min(1.0, turn))));
    for (int m = 1; m <= inside; ++m) m_frac.push_back(from + (to - from) * m / (inside + 1));
    if (i < numKinks) {
      m_frac.push_back(to - detail::kOneSidedOffset);
      m_frac.push_back(to + detail::kOneSidedOffset);
    }
    from = to;
  }
}

void OutputSamples::buildBaseSamples(const Parameterizer& traj, const Vector& gridpoints,
                                     const GeometricPath& path, int samplesPerSegment,
                                     bool useSkipMask, int coarseDivisions) {
  const Vector& times = traj.times();
  const Eigen::Index N = gridpoints.size() - 1;
  const std::size_t uN = static_cast<std::size_t>(N);
  const int M = std::max(1, samplesPerSegment);
  const value_type mean_dt = times[N] / (N * M);
  const value_type pathSpan = gridpoints[N] - gridpoints[0];
  findBreakpointKinks(traj, gridpoints, path, useSkipMask);

  std::vector<value_type>& tv = m_timesScratch;
  std::vector<value_type>& frac = m_frac;
  std::vector<Eigen::Index>& seg = m_seg;
  tv.clear();
  frac.clear();
  seg.clear();
  m_intervalCoarse.assign(uN, 0);
  m_needsRefine.assign(uN, 0);
  m_anyNeedsRefine = false;
  if (!useSkipMask) {
    const std::size_t perSeg =
        static_cast<std::size_t>(coarseDivisions > 0 ? coarseDivisions : M) + 1;
    const std::size_t hint = static_cast<std::size_t>(N) * perSeg + static_cast<std::size_t>(N);
    tv.reserve(hint);
    frac.reserve(hint);
    seg.reserve(hint);
  }

  const std::size_t nKinks = m_kinkOwner.size();
  std::size_t kinkPos = 0, kinkGroup = 0;
  for (Eigen::Index k = 0; k < N; ++k) {
    const std::size_t uk = static_cast<std::size_t>(k);
    if (useSkipMask && m_intervalSkipped[uk]) continue;
    const value_type dt = times[k + 1] - times[k];
    const int Mk = intervalSubdivisions(M, dt, mean_dt, gridpoints[k + 1] - gridpoints[k], pathSpan,
                                        m_limitsVary);
    m_cachedMk[uk] = Mk;
    const bool hasKink = kinkPos < nKinks && m_kinkOwner[kinkPos] == k;
    const std::size_t first = frac.size();
    const bool useCoarse =
        coarseDivisions > 0 && !hasKink && Mk >= 2 * coarseDivisions && Mk <= 2 * M;
    const int divisions = useCoarse ? coarseDivisions : Mk;
    if (useCoarse) m_intervalCoarse[uk] = 1;
    // Sample one-sided limits at interval ends to catch derivative jumps at gridpoints.
    for (int j = 0; j <= divisions; ++j)
      frac.push_back(j == 0          ? detail::kOneSidedOffset
                     : j < divisions ? value_type(j) / divisions
                                     : 1 - detail::kOneSidedOffset);
    if (hasKink) {
      std::size_t kinkEnd = kinkPos + 1;
      while (kinkEnd < nKinks && m_kinkOwner[kinkEnd] == k) ++kinkEnd;
      addPieceFractions(m_kinkFractions.data() + kinkPos, kinkEnd - kinkPos,
                        m_kinkFirstPiece[kinkGroup++], M, Mk);
      kinkPos = kinkEnd;
      std::sort(frac.begin() + static_cast<std::ptrdiff_t>(first), frac.end());
      frac.erase(std::unique(frac.begin() + static_cast<std::ptrdiff_t>(first), frac.end()),
                 frac.end());
    }
    const value_type t0 = times[k];
    for (std::size_t i = first; i < frac.size(); ++i) {
      tv.push_back(t0 + dt * frac[i]);
      seg.push_back(k);
    }
  }
}

void OutputSamples::buildRefinedSamples(const Parameterizer& traj, Eigen::Index N) {
  const Vector& times = traj.times();
  std::vector<value_type>& tv = m_timesScratch;
  std::vector<value_type>& frac = m_frac;
  std::vector<Eigen::Index>& seg = m_seg;
  for (Eigen::Index k = 0; k < N; ++k) {
    const std::size_t uk = static_cast<std::size_t>(k);
    if (!m_needsRefine[uk]) continue;
    const value_type t0 = times[k];
    const value_type dt = times[k + 1] - t0;
    const int Mk = std::max(m_cachedMk[uk], 8);
    for (int j = 0; j <= Mk; ++j) {
      const value_type f = j == 0   ? detail::kOneSidedOffset
                           : j < Mk ? value_type(j) / Mk
                                    : 1 - detail::kOneSidedOffset;
      frac.push_back(f);
      tv.push_back(t0 + dt * f);
      seg.push_back(k);
    }
  }
}

// Fits a parabola through three consecutive smooth samples per bounded
// quantity and queues its vertex when the predicted peak exceeds 1.
class OutputSamples::PeakSearch {
 public:
  PeakSearch(const std::vector<Eigen::Index>& seg, const std::vector<value_type>& frac,
             const Vector& gridTimes, value_type tol, std::size_t begin, std::size_t end,
             std::vector<value_type>& share, std::vector<char>& middle,
             std::vector<value_type>& timesOut, std::vector<value_type>& fractionsOut,
             std::vector<Eigen::Index>& intervalsOut, const std::vector<char>* skipCoarse,
             bool limitsVary)
      : times(timesOut),
        fractions(fractionsOut),
        intervals(intervalsOut),
        m_seg(seg),
        m_frac(frac),
        m_times(gridTimes),
        m_tol(tol),
        m_begin(begin),
        m_end(end),
        m_share(share),
        m_middle(middle),
        m_limitsVary(limitsVary) {
    // Upper bound on a parabola's overshoot above max(a, b, c) as a fraction of
    // (max - min): 1/8 for uniform spacing (padded to 1/7 for safety), 1/3 when
    // adjacent step ratio h1/h0 is in [0.5, 2]. Position-dependent scale functions
    // can form non-smooth V-corners between samples, which can rise up to 1/2 * (max - min).
    const std::size_t len = end > begin ? end - begin : 0;
    m_share.assign(len, -1);
    m_middle.assign(len, 0);
    times.clear();
    fractions.clear();
    intervals.clear();
    auto spacing = [&](std::size_t t) {
      return t > begin && t < end && seg[t - 1] == seg[t] && frac[t] - frac[t - 1] >= 1e-7
                 ? frac[t] - frac[t - 1]
                 : 0.0;
    };
    const value_type equalShare = limitsVary ? 0.5 : 1.0 / 7;
    const value_type unevenShare = limitsVary ? 0.5 : 1.0 / 3;
    for (std::size_t t = begin + 1; t + 1 < end; ++t) {
      if (skipCoarse && (*skipCoarse)[static_cast<std::size_t>(seg[t])]) continue;
      const value_type h0 = spacing(t), h1 = spacing(t + 1);
      if (h0 == 0 || h1 == 0) continue;
      const value_type ratio = h1 / h0;
      const bool equal = std::abs(ratio - 1) <= 1e-6;
      m_share[t - begin] = equal ? equalShare : ratio <= 2 && ratio >= 0.5 ? unevenShare : infty;
      m_middle[t - begin] = equal && spacing(t - 1) > 0 && spacing(t + 2) > 0;
    }
  }

  bool mayPeak(std::size_t t, value_type largest) const {
    return largest * (1 + m_share[t - m_begin]) > 1;
  }

  void find(std::size_t t, const value_type* rm, const value_type* r0, const value_type* rp,
            std::size_t nk) {
    const std::size_t rel = t - m_begin;
    const value_type shareT = m_share[rel];
    const value_type tol = m_tol;
    const value_type least = m_middle[rel] ? 1 / (1 + shareT) : -infty;
    const value_type fracT = m_frac[t];
    const value_type h0 = fracT - m_frac[t - 1], h1 = m_frac[t + 1] - fracT;
    const value_type invSumH = 1.0 / (h0 + h1);
    const bool first = rel < 2 || m_share[rel - 1] < 0;
    const bool last = t + 2 >= m_end || m_share[rel + 1] < 0;
    const value_type loX = first ? -h0 : -0.5 * h0;
    const value_type hiX = last ? h1 : 0.5 * h1;
    const value_type peakFloor = 1 + 0.5 * tol;
    const value_type riseFloor = 0.1 * tol;
    const value_type peakGain = m_limitsVary ? 1.5 : 0.5;
    const Eigen::Index interval = m_seg[t];
    const value_type t0 = m_times[interval];
    const value_type dt = m_times[interval + 1] - t0;
    for (std::size_t k = 0; k < nk; ++k) {
      const value_type b = r0[k];
      if (b <= least) continue;
      const value_type a = rm[k], c = rp[k];
      const value_type top = std::max({a, b, c});
      if (top + shareT * (top - std::min({a, b, c})) <= 1) continue;
      const value_type d0 = (b - a) / h0, d1 = (c - b) / h1;
      if (!(d1 < d0)) continue;
      if (!(a >= 0 && b >= 0 && c >= 0) || !std::isfinite(a + b + c)) continue;
      const value_type curvature = (d1 - d0) * invSumH;
      const value_type slope = (d0 * h1 + d1 * h0) * invSumH;
      const value_type x = -slope / (2 * curvature);
      if (x < loX || x > hiX) continue;
      const value_type peak = b + peakGain * slope * x;
      if (peak <= peakFloor || peak - top <= riseFloor) continue;
      times.push_back(t0 + dt * (fracT + x));
      fractions.push_back(fracT + x);
      intervals.push_back(interval);
      if (m_limitsVary) {
        const value_type step = x <= 0 ? h1 : -h0;
        for (value_type alpha : {0.25, 0.5}) {
          const value_type opp = alpha * step;
          times.push_back(t0 + dt * (fracT + opp));
          fractions.push_back(fracT + opp);
          intervals.push_back(interval);
        }
      }
    }
  }

  std::vector<value_type>& times;
  std::vector<value_type>& fractions;
  std::vector<Eigen::Index>& intervals;

 private:
  const std::vector<Eigen::Index>& m_seg;
  const std::vector<value_type>& m_frac;
  const Vector& m_times;
  value_type m_tol;
  std::size_t m_begin;
  std::size_t m_end;
  std::vector<value_type>& m_share;
  std::vector<char>& m_middle;
  bool m_limitsVary;
};

void OutputSamples::checkAvailability(std::size_t constraint, bool physical) {
  auto& previous = m_physical[constraint];
  if (previous && *previous != physical)
    throw std::invalid_argument(
        "A constraint must provide limit ratios consistently throughout a solve.");
  previous = physical;
}

void OutputSamples::evaluateToolCurves(const Vector& gridpoints, std::size_t first,
                                       std::size_t count) {
  const auto& curves = m_toolCurves->ready();
  const Eigen::Index eCount = static_cast<Eigen::Index>(count);
  for (int q = 0; q < 3; ++q) m_toolValues[q].resize(curves.size());
  const bool third = m_posScratch.sddd.size() == eCount;
  for (std::size_t ci = 0; ci < curves.size(); ++ci) {
    const ToolCurve* curve = curves[ci];
    for (int q = 0; q < 3; ++q) m_toolValues[q][ci].resize(3, eCount);
    for (std::size_t i = 0; i < count; ++i) {
      const Eigen::Index col = static_cast<Eigen::Index>(i), k = m_seg[first + i];
      ToolCurve::V3 v, a, j;
      curve->values(k, m_posScratch.s[col] - gridpoints[k], m_posScratch.sd[col],
                    m_posScratch.sdd[col], third ? m_posScratch.sddd[col] : 0, v, a, j);
      m_toolValues[ToolCurve::kVelocity][ci].col(col) = v;
      m_toolValues[ToolCurve::kAcceleration][ci].col(col) = a;
      m_toolValues[ToolCurve::kJerk][ci].col(col) = j;
    }
  }
}

void OutputSamples::evaluateToolConstraint(std::size_t c, const ToolCurve& curve, std::size_t count,
                                           Matrix& ratios) const {
  const auto& curves = m_toolCurves->ready();
  const std::size_t ci =
      static_cast<std::size_t>(std::find(curves.begin(), curves.end(), &curve) - curves.begin());
  const ToolCurve::Quantity quantity = m_toolCurves->quantity(c);
  const auto& vals = m_toolValues[quantity][ci];
  const Eigen::Index eCount = static_cast<Eigen::Index>(count);
  if (!m_toolCurves->isBox(c)) {
    ratios.resize(1, eCount);
    auto fillNorm = [&](const auto& constraint) {
      for (Eigen::Index col = 0; col < eCount; ++col) {
        const value_type norm = vals.col(col).norm();
        const value_type limit = constraint.limitAt(m_posScratch.s[col]);
        ratios(0, col) = norm == 0 ? 0 : (limit > 0 ? norm / limit : infty);
      }
    };
    if (quantity == ToolCurve::kVelocity)
      fillNorm(*curve.velocity());
    else if (quantity == ToolCurve::kAcceleration)
      fillNorm(*curve.acceleration());
    else
      fillNorm(*curve.jerk());
    return;
  }
  const constraint::ComponentwiseConstraint& box =
      quantity == ToolCurve::kVelocity
          ? static_cast<const constraint::ComponentwiseConstraint&>(*curve.velocityBox())
      : quantity == ToolCurve::kAcceleration
          ? static_cast<const constraint::ComponentwiseConstraint&>(*curve.accelerationBox())
          : static_cast<const constraint::ComponentwiseConstraint&>(*curve.jerkBox());
  const Eigen::Index m = box.count();
  ratios.resize(m, eCount);
  Vector lo(m), hi(m), scales;
  const bool varies = box.isPositionDependent(), scaled = varies && box.isScaled();
  if (!varies)
    box.limitsInto(m_posScratch.s[0], lo, hi);
  else if (scaled)
    box.evalScales(m_posScratch.s.head(eCount), scales);
  bool excl = !varies && ConstraintAccess::limitsExcludeZero(lo, hi);
  for (Eigen::Index col = 0; col < eCount; ++col) {
    if (varies) {
      if (scaled)
        box.writeScaledBounds(scales[col], lo, hi);
      else
        box.limitsInto(m_posScratch.s[col], lo, hi);
      excl = ConstraintAccess::limitsExcludeZero(lo, hi);
    }
    ConstraintAccess::boxRatios(vals.col(col).head(m), lo, hi, excl, ratios.col(col));
  }
}

void OutputSamples::evalConstraintRatios(
    std::size_t c, const LinearConstraint& lc, const Vector& gridpoints, std::size_t first,
    std::size_t count, bool useCurves, const Eigen::Ref<const Matrix>& q,
    const Eigen::Ref<const Matrix>& qd, const Eigen::Ref<const Matrix>& qdd,
    const Eigen::Ref<const Matrix>& qddd, Matrix& ratios) const {
  if (useCurves) {
    if (const ToolCurve* curve = m_toolCurves ? m_toolCurves->find(c) : nullptr) {
      evaluateToolConstraint(c, *curve, count, ratios);
      return;
    }
    if (m_torqueCurve && m_torqueCurve->constraintId() == c) {
      ratios.resize(m_torqueCurve->dof(), static_cast<Eigen::Index>(count));
      for (std::size_t i = 0; i < count; ++i) {
        const Eigen::Index col = static_cast<Eigen::Index>(i), k = m_seg[first + i];
        m_torqueCurve->ratios(k, m_posScratch.s[col] - gridpoints[k], m_posScratch.sd[col],
                              m_posScratch.sdd[col], ratios.col(col).data());
      }
      return;
    }
    if (m_torqueCurve && m_torqueCurve->rateId() == c) {
      const bool third = m_posScratch.sddd.size() == static_cast<Eigen::Index>(count);
      ratios.resize(m_torqueCurve->dof(), static_cast<Eigen::Index>(count));
      for (std::size_t i = 0; i < count; ++i) {
        const Eigen::Index col = static_cast<Eigen::Index>(i), k = m_seg[first + i];
        m_torqueCurve->rateRatios(k, m_posScratch.s[col] - gridpoints[k], m_posScratch.sd[col],
                                  m_posScratch.sdd[col], third ? m_posScratch.sddd[col] : 0,
                                  ratios.col(col).data());
      }
      return;
    }
  }
  lc.limitRatios(m_posScratch.s, q, qd, qdd, qddd, ratios);
}

void OutputSamples::evaluateChunk(const Parameterizer& traj, const Vector& gridpoints,
                                  const LinearConstraintPtrs& constraints, std::size_t first,
                                  std::size_t count, PeakSearch* peaks, bool checkCoarseRefine,
                                  value_type tol) {
  if (count == 0) return;
  const Eigen::Index eCount = static_cast<Eigen::Index>(count);
  reserveChunk(eCount, traj.configSize(), traj.dof());
  auto needed = [&](Matrix& m, unsigned bit) {
    return m.topLeftCorner((m_chunkMask & bit) ? m.rows() : 0, eCount);
  };
  auto qSlice = needed(m_chunkQ, LinearConstraint::kNeedQ);
  auto qdSlice = needed(m_chunkQd, LinearConstraint::kNeedQd);
  auto qddSlice = needed(m_chunkQdd, LinearConstraint::kNeedQdd);
  auto qdddSlice = needed(m_chunkQddd, LinearConstraint::kNeedQddd);

  const Eigen::Map<const Vector> timesMap(m_timesScratch.data() + first, eCount);
  detail::evalDerivativesMasked(traj, timesMap, m_seg.data() + first, m_chunkMask, qSlice, qdSlice,
                                qddSlice, qdddSlice, m_posScratch);
  std::copy_n(m_posScratch.s.data(), eCount, m_s.data() + first);

  if (m_toolCurves) evaluateToolCurves(gridpoints, first, count);

  const value_type refineLimit = 1 + 0.5 * tol;
  const std::size_t nc = constraints.size();
  for (std::size_t c = 0; c < nc; ++c) {
    std::vector<value_type>& r = m_ratio[c];
    Matrix& batch = m_batch;
    evalConstraintRatios(c, *constraints[c], gridpoints, first, count, true, qSlice, qdSlice,
                         qddSlice, qdddSlice, batch);
    if (batch.cols() != eCount || batch.rows() == 0) {
      hasPhysicalRatios(batch, eCount);
      continue;
    }
    const std::size_t nr = static_cast<std::size_t>(batch.rows());
    const Matrix* signedVals = nullptr;
    if (checkCoarseRefine) {
      if ((m_chunkMask & LinearConstraint::kNeedQd) &&
          dynamic_cast<const constraint::JointVelocity*>(constraints[c].get()) != nullptr)
        signedVals = &m_chunkQd;
      else if ((m_chunkMask & LinearConstraint::kNeedQdd) &&
               dynamic_cast<const constraint::JointAcceleration*>(constraints[c].get()) != nullptr)
        signedVals = &m_chunkQdd;
      if (signedVals && static_cast<std::size_t>(signedVals->rows()) != nr) signedVals = nullptr;
    }
    bool anyNeg = false;
    for (std::size_t col = 0; col < count; ++col) {
      const std::size_t t = first + col;
      const value_type* each = batch.col(static_cast<Eigen::Index>(col)).data();
      const value_type v = maxColumnRatio(each, nr, anyNeg);
      r[t] = v;
      // Chunks for base and refined samples are interval-aligned, so any same-interval
      // triple (t-2, t-1, t) lies completely inside this chunk (col >= 2).
      if (col >= 2) {
        const Eigen::Index segId = m_seg[t];
        const std::size_t uSeg = static_cast<std::size_t>(segId);
        if (checkCoarseRefine && m_intervalCoarse[uSeg] && !m_needsRefine[uSeg] &&
            m_seg[t - 2] == segId) {
          // Refine a coarse interval if any component exceeds refineLimit, is nonfinite,
          // reverses sign or swings widely enough for a degree-4 inflection near the limit,
          // or is concave away from zero (2*b > a + c) with overshoot plausibly above limit.
          const value_type rMax3 = std::max({r[t - 2], r[t - 1], v});
          if (!(rMax3 * (1 + 2 * kAdaptiveOvershootShare) <= refineLimit)) {
            if (!signedVals) {
              m_needsRefine[uSeg] = 1;
              m_anyNeedsRefine = true;
            } else {
              const value_type* rm = batch.col(static_cast<Eigen::Index>(col - 2)).data();
              const value_type* r0 = batch.col(static_cast<Eigen::Index>(col - 1)).data();
              const value_type* vm = signedVals->col(static_cast<Eigen::Index>(col - 2)).data();
              const value_type* v0 = signedVals->col(static_cast<Eigen::Index>(col - 1)).data();
              const value_type* vc = signedVals->col(static_cast<Eigen::Index>(col)).data();
              for (std::size_t k = 0; k < nr; ++k) {
                const value_type a = rm[k], b = r0[k], cv = each[k];
                if (!std::isfinite(a + b + cv)) {
                  m_needsRefine[uSeg] = 1;
                  m_anyNeedsRefine = true;
                  break;
                }
                const value_type top = std::max({a, b, cv});
                if (top > refineLimit) {
                  m_needsRefine[uSeg] = 1;
                  m_anyNeedsRefine = true;
                  break;
                }
                const value_type sa = vm[k] < 0 ? -a : a;
                const value_type sb = v0[k] < 0 ? -b : b;
                const value_type sc = vc[k] < 0 ? -cv : cv;
                const value_type sHi = std::max({sa, sb, sc});
                const value_type sLo = std::min({sa, sb, sc});
                const value_type sSpan = sHi - sLo;
                const bool signFlip = sLo < 0 && sHi > 0;
                if ((signFlip || sSpan > kAdaptiveLargeSwing || 2 * b > a + cv) &&
                    top + kAdaptiveOvershootShare * sSpan > refineLimit) {
                  m_needsRefine[uSeg] = 1;
                  m_anyNeedsRefine = true;
                  break;
                }
              }
            }
          }
        } else if (peaks && peaks->mayPeak(t - 1, std::max({r[t - 2], r[t - 1], v}))) {
          peaks->find(t - 1, batch.col(static_cast<Eigen::Index>(col - 2)).data(),
                      batch.col(static_cast<Eigen::Index>(col - 1)).data(), each, nr);
        }
      }
    }
    const bool physical = anyNeg ? hasPhysicalRatios(batch, eCount) : true;
    checkAvailability(c, physical);
    if (!physical)
      std::fill(r.begin() + static_cast<std::ptrdiff_t>(first),
                r.begin() + static_cast<std::ptrdiff_t>(first + count), -1.0);
  }
}

void OutputSamples::sample(const Parameterizer& traj, const Vector& gridpoints,
                           const GeometricPath& path, const LinearConstraintPtrs& constraints,
                           const LimitEnforcementOptions& options, const ToolCurves* toolCurves,
                           const TorqueCurve* torqueCurve, bool limitsVary, bool incremental,
                           bool allowAdaptive) {
  unsigned mask = 0;
  for (const LinearConstraintPtr& c : constraints)
    mask |= c->requiredDerivatives() & LinearConstraint::kNeedAllDerivatives;
  m_derivMask = mask;

  const Eigen::Index N = gridpoints.size() - 1;
  const std::size_t uN = static_cast<std::size_t>(N);
  const std::size_t nc = constraints.size();
  ParamKind kind = ParamKind::Other;
  const parameterizer::QuinticSpline* spline = nullptr;
  if (typeid(traj) == typeid(parameterizer::ConstAccel)) {
    kind = ParamKind::ConstAccel;
  } else if (typeid(traj) == typeid(parameterizer::QuinticSpline)) {
    kind = ParamKind::QuinticSpline;
    spline = static_cast<const parameterizer::QuinticSpline*>(&traj);
  }

  // The curves need the grid intervals of the samples.
  const bool curvesUsable = toolCurves && !toolCurves->ready().empty() &&
                            kind != ParamKind::Other && toolCurves->onGrid(gridpoints);
  m_toolCurves = curvesUsable ? toolCurves : nullptr;
  m_torqueCurve = torqueCurve && kind != ParamKind::Other && torqueCurve->onGrid(gridpoints)
                      ? torqueCurve
                      : nullptr;
  m_chunkMask = mask;
  if (m_toolCurves || m_torqueCurve) {
    m_chunkMask = 0;
    for (std::size_t c = 0; c < nc; ++c) {
      const bool tool = m_toolCurves && m_toolCurves->find(c);
      const bool rate = m_torqueCurve && m_torqueCurve->rateId() == c;
      if (m_torqueCurve && m_torqueCurve->constraintId() == c)
        m_chunkMask |= LinearConstraint::kNeedQdd;  // for the path acceleration
      else if (rate || (tool && constraints[c]->order() == 3))
        m_chunkMask |= LinearConstraint::kNeedQddd;  // for the path jerk
      else if (!tool)
        m_chunkMask |=
            constraints[c]->requiredDerivatives() & LinearConstraint::kNeedAllDerivatives;
    }
  }

  const auto* pp = typeid(path) == typeid(PiecewisePolyPath)
                       ? static_cast<const PiecewisePolyPath*>(&path)
                       : nullptr;
  const bool cubicPolyPath = pp != nullptr && pp->degree() <= 3;
  m_limitsVary = limitsVary;
  const bool allJointKinematics =
      std::all_of(constraints.begin(), constraints.end(), [](const LinearConstraintPtr& c) {
        return dynamic_cast<const constraint::JointVelocity*>(c.get()) != nullptr ||
               dynamic_cast<const constraint::JointAcceleration*>(c.get()) != nullptr;
      });

  const bool allJointLimits =
      std::all_of(constraints.begin(), constraints.end(), [](const LinearConstraintPtr& c) {
        return dynamic_cast<const constraint::JointVelocity*>(c.get()) != nullptr ||
               dynamic_cast<const constraint::JointAcceleration*>(c.get()) != nullptr ||
               dynamic_cast<const constraint::JointJerk*>(c.get()) != nullptr;
      });

  // Keep at least 16 base samples per segment on higher-degree or custom paths, strict
  // tolerances (< 5e-4), and position-dependent QuinticSpline solves; use at least 8 on
  // constant built-in joint-limit cubic QuinticSpline, 10 on other constant-limit cubic
  // QuinticSpline, and let ConstAccel on cubic PiecewisePolyPath use the default 4 samples per
  // segment (with parabolic peak search and per-interval delta = 0.25% path-position spacing
  // when limits vary with s).
  const int M = (!cubicPolyPath || options.tolerance < 5e-4 ||
                 (kind == ParamKind::QuinticSpline && limitsVary))
                    ? std::max(16, options.samples_per_segment)
                    : (kind == ParamKind::QuinticSpline
                           ? std::max(allJointLimits ? 8 : 10, options.samples_per_segment)
                           : std::max(1, options.samples_per_segment));

  // Use coarse-to-fine adaptive sampling only on ConstAccel over cubic (degree <= 3)
  // PiecewisePolyPath with constant joint velocity/acceleration limits, default density, and no
  // static/rest-excluding terms.
  const bool strictMode = options.samples_per_segment > 4 || options.tolerance < 5e-4;
  const int coarseDivisions = (allowAdaptive && !strictMode && !limitsVary && cubicPolyPath &&
                               allJointKinematics && kind == ParamKind::ConstAccel && N >= 40)
                                  ? 2
                                  : 0;

  const Vector& vs = traj.pathVelocities();
  const Vector* as = spline ? &spline->pathAccelerations() : nullptr;
  const bool canReuse = incremental && m_intervalCacheValid && kind != ParamKind::Other &&
                        kind == m_cachedKind && N == m_cachedN && nc == m_cachedNc &&
                        M == m_cachedSamplesPerSeg && coarseDivisions == m_cachedCoarseDivisions &&
                        limitsVary == m_cachedLimitsVary && options.tolerance == m_cachedTol &&
                        vs.size() == N + 1 && m_cachedVs.size() == N + 1 &&
                        (!as || (as->size() == N + 1 && m_cachedAs.size() == N + 1));

  m_intervalSkipped.assign(uN, 0);
  bool anySkipped = false;
  if (canReuse) {
    const Vector& times = traj.times();
    const value_type mean_dt = times[N] / (N * M);
    const value_type pathSpan = gridpoints[N] - gridpoints[0];
    for (Eigen::Index k = 0; k < N; ++k) {
      const std::size_t uk = static_cast<std::size_t>(k);
      if (!m_intervalClean[uk]) continue;
      if (vs[k] != m_cachedVs[k] || vs[k + 1] != m_cachedVs[k + 1]) continue;
      if (as && ((*as)[k] != m_cachedAs[k] || (*as)[k + 1] != m_cachedAs[k + 1])) continue;
      const int Mk = intervalSubdivisions(M, times[k + 1] - times[k], mean_dt,
                                          gridpoints[k + 1] - gridpoints[k], pathSpan, limitsVary);
      if (Mk != m_cachedMk[uk]) continue;
      m_intervalSkipped[uk] = 1;
      anySkipped = true;
    }
  } else {
    m_cachedMk.assign(uN, 0);
    m_intervalClean.assign(uN, 0);
    m_cachedMaxRatio.resize(nc);
    m_cachedWorstPos.resize(nc);
    for (std::size_t c = 0; c < nc; ++c) {
      m_cachedMaxRatio[c].assign(uN, -1.0);
      m_cachedWorstPos[c].assign(uN, 0.0);
    }
  }
  m_isPartial = anySkipped;

  buildBaseSamples(traj, gridpoints, path, M, anySkipped, coarseDivisions);
  const std::size_t n0 = m_timesScratch.size();
  m_count = static_cast<Eigen::Index>(n0);
  m_s.resize(n0);
  m_ratio.resize(nc);
  for (auto& r : m_ratio) r.assign(n0, -1.0);

  const std::size_t chunkSize = chunkSizeFor(constraints);

  auto appendAndEvalPeaks = [&](PeakSearch& peaks) {
    if (peaks.times.empty()) return;
    const std::size_t peakStart = m_timesScratch.size();
    const std::size_t nPeaks = peaks.times.size();
    m_timesScratch.insert(m_timesScratch.end(), peaks.times.begin(), peaks.times.end());
    m_frac.insert(m_frac.end(), peaks.fractions.begin(), peaks.fractions.end());
    m_seg.insert(m_seg.end(), peaks.intervals.begin(), peaks.intervals.end());
    const std::size_t total = peakStart + nPeaks;
    m_count = static_cast<Eigen::Index>(total);
    m_s.resize(total);
    for (auto& r : m_ratio) r.resize(total, -1.0);
    for (std::size_t chunkStart = peakStart; chunkStart < total; chunkStart += chunkSize) {
      const std::size_t chunkEnd = std::min(total, chunkStart + chunkSize);
      evaluateChunk(traj, gridpoints, constraints, chunkStart, chunkEnd - chunkStart, nullptr,
                    false, options.tolerance);
    }
  };

  auto evalAligned = [&](std::size_t rangeStart, std::size_t rangeEnd, PeakSearch& peaks,
                         bool checkCoarse) {
    for (std::size_t chunkStart = rangeStart; chunkStart < rangeEnd;) {
      std::size_t chunkEnd = std::min(rangeEnd, chunkStart + chunkSize);
      while (chunkEnd < rangeEnd && m_seg[chunkEnd] == m_seg[chunkEnd - 1]) ++chunkEnd;
      if (rangeEnd - chunkEnd < chunkSize / 4) chunkEnd = rangeEnd;
      evaluateChunk(traj, gridpoints, constraints, chunkStart, chunkEnd - chunkStart, &peaks,
                    checkCoarse, options.tolerance);
      chunkStart = chunkEnd;
    }
    appendAndEvalPeaks(peaks);
  };

  if (n0 > 0) {
    PeakSearch peaks(m_seg, m_frac, traj.times(), options.tolerance, 0, n0, m_peakShare,
                     m_peakMiddle, m_peakTimes, m_peakFractions, m_peakIntervals,
                     coarseDivisions > 0 ? &m_intervalCoarse : nullptr, m_limitsVary);
    evalAligned(0, n0, peaks, coarseDivisions > 0);

    // Stage 2: refine only the coarse intervals whose components came close to or exceeded 1.
    if (m_anyNeedsRefine) {
      const std::size_t refStart = m_timesScratch.size();
      buildRefinedSamples(traj, N);
      const std::size_t refEnd = m_timesScratch.size();
      m_count = static_cast<Eigen::Index>(refEnd);
      m_s.resize(refEnd);
      for (auto& r : m_ratio) r.resize(refEnd, -1.0);
      PeakSearch refPeaks(m_seg, m_frac, traj.times(), options.tolerance, refStart, refEnd,
                          m_peakShare, m_peakMiddle, m_peakTimes, m_peakFractions, m_peakIntervals,
                          nullptr, m_limitsVary);
      evalAligned(refStart, refEnd, refPeaks, false);
    }
  }

  // Update per-interval cache for every evaluated (non-skipped) interval.
  if (kind != ParamKind::Other && vs.size() == N + 1 && (!as || as->size() == N + 1)) {
    const value_type limit = 1 + options.tolerance;
    for (std::size_t uk = 0; uk < uN; ++uk) {
      if (m_intervalSkipped[uk]) continue;
      m_intervalClean[uk] = 1;
      for (std::size_t c = 0; c < nc; ++c) {
        m_cachedMaxRatio[c][uk] = -1.0;
        m_cachedWorstPos[c][uk] = 0.0;
      }
    }
    const std::size_t total = static_cast<std::size_t>(m_count);
    for (std::size_t t = 0; t < total; ++t) {
      const std::size_t uk = static_cast<std::size_t>(m_seg[t]);
      for (std::size_t c = 0; c < nc; ++c) {
        const value_type r = m_ratio[c][t];
        if (std::isnan(r)) {
          m_intervalClean[uk] = 0;
          m_cachedMaxRatio[c][uk] = r;
          m_cachedWorstPos[c][uk] = m_s[t];
        } else if (r >= 0) {
          if (r > limit) m_intervalClean[uk] = 0;
          if (r > m_cachedMaxRatio[c][uk]) {
            m_cachedMaxRatio[c][uk] = r;
            m_cachedWorstPos[c][uk] = m_s[t];
          }
        }
      }
    }
    m_cachedVs = vs;
    if (as) m_cachedAs = *as;
    m_cachedKind = kind;
    m_cachedN = N;
    m_cachedNc = nc;
    m_cachedSamplesPerSeg = M;
    m_cachedCoarseDivisions = coarseDivisions;
    m_cachedLimitsVary = limitsVary;
    m_cachedTol = options.tolerance;
    m_intervalCacheValid = true;
  } else {
    m_intervalCacheValid = false;
  }
}

OutputSamples::Derivatives OutputSamples::load(const Parameterizer& traj, Eigen::Index t) {
  const std::size_t idx = static_cast<std::size_t>(t);
  m_oneQ.resize((m_derivMask & LinearConstraint::kNeedQ) ? traj.configSize() : 0);
  m_oneQd.resize((m_derivMask & LinearConstraint::kNeedQd) ? traj.dof() : 0);
  m_oneQdd.resize((m_derivMask & LinearConstraint::kNeedQdd) ? traj.dof() : 0);
  m_oneQddd.resize((m_derivMask & LinearConstraint::kNeedQddd) ? traj.dof() : 0);
  detail::evalDerivativesSingleInInterval(traj, m_timesScratch[idx], m_seg[idx], m_derivMask,
                                          m_oneQ, m_oneQd, m_oneQdd, m_oneQddd);
  return {m_oneQ, m_oneQd, m_oneQdd, m_oneQddd};
}

const std::vector<std::vector<value_type>>& OutputSamples::evaluateStretched(
    const Parameterizer& traj, const LinearConstraintPtrs& constraints, value_type c1) {
  const std::size_t nc = constraints.size();
  const std::size_t total = static_cast<std::size_t>(m_count);
  m_stretchedRatio.resize(nc);
  for (std::size_t c = 0; c < nc; ++c) m_stretchedRatio[c].assign(total, -1.0);
  if (total == 0) return m_stretchedRatio;

  const std::size_t chunkSize = chunkSizeFor(constraints);
  const value_type c2 = c1 * c1, c3 = c2 * c1;
  const Vector& gridpoints = traj.gridpoints();
  const bool useCurves = (m_toolCurves || m_torqueCurve) && gridpoints.size() >= 2;
  const unsigned mask = useCurves ? m_chunkMask : m_derivMask;
  auto needed = [&](Matrix& m, unsigned bit, Eigen::Index cols) {
    return m.topLeftCorner((mask & bit) ? m.rows() : 0, cols);
  };
  for (std::size_t chunkStart = 0; chunkStart < total; chunkStart += chunkSize) {
    const std::size_t chunkEnd = std::min(total, chunkStart + chunkSize);
    const std::size_t count = chunkEnd - chunkStart;
    const Eigen::Index eCount = static_cast<Eigen::Index>(count);
    reserveChunk(eCount, traj.configSize(), traj.dof());
    auto qSlice = needed(m_chunkQ, LinearConstraint::kNeedQ, eCount);
    auto qdSlice = needed(m_chunkQd, LinearConstraint::kNeedQd, eCount);
    auto qddSlice = needed(m_chunkQdd, LinearConstraint::kNeedQdd, eCount);
    auto qdddSlice = needed(m_chunkQddd, LinearConstraint::kNeedQddd, eCount);

    const Eigen::Map<const Vector> timesMap(m_timesScratch.data() + chunkStart, eCount);
    detail::evalDerivativesMasked(traj, timesMap, m_seg.data() + chunkStart, mask, qSlice, qdSlice,
                                  qddSlice, qdddSlice, m_posScratch);
    if (qdSlice.rows() > 0) qdSlice *= c1;
    if (qddSlice.rows() > 0) qddSlice *= c2;
    if (qdddSlice.rows() > 0) qdddSlice *= c3;
    if (useCurves) {
      m_posScratch.sd *= c1;
      m_posScratch.sdd *= c2;
      if (m_posScratch.sddd.size() == eCount) m_posScratch.sddd *= c3;
      if (m_toolCurves) evaluateToolCurves(gridpoints, chunkStart, count);
    }

    for (std::size_t c = 0; c < nc; ++c) {
      if (m_ratio[c][chunkStart] < 0) continue;
      Matrix& batch = m_batch;
      evalConstraintRatios(c, *constraints[c], gridpoints, chunkStart, count, useCurves, qSlice,
                           qdSlice, qddSlice, qdddSlice, batch);
      const bool physical = hasPhysicalRatios(batch, eCount);
      checkAvailability(c, physical);
      if (!physical) continue;
      const std::size_t nr = static_cast<std::size_t>(batch.rows());
      std::vector<value_type>& out = m_stretchedRatio[c];
      bool unusedNeg = false;
      for (std::size_t col = 0; col < count; ++col)
        out[chunkStart + col] =
            maxColumnRatio(batch.col(static_cast<Eigen::Index>(col)).data(), nr, unusedNeg);
    }
  }
  return m_stretchedRatio;
}

void OutputSamples::reserveChunk(Eigen::Index count, Eigen::Index configSize, Eigen::Index dof) {
  const Eigen::Index rq = (m_derivMask & LinearConstraint::kNeedQ) ? configSize : 0;
  const Eigen::Index rqd = (m_derivMask & LinearConstraint::kNeedQd) ? dof : 0;
  const Eigen::Index rqdd = (m_derivMask & LinearConstraint::kNeedQdd) ? dof : 0;
  const Eigen::Index rqddd = (m_derivMask & LinearConstraint::kNeedQddd) ? dof : 0;
  if (m_chunkQ.rows() != rq || m_chunkQd.rows() != rqd || m_chunkQdd.rows() != rqdd ||
      m_chunkQddd.rows() != rqddd || m_chunkQ.cols() < count) {
    const Eigen::Index cols = std::max(count, std::max<Eigen::Index>(m_chunkQ.cols(), 512));
    m_chunkQ.resize(rq, cols);
    m_chunkQd.resize(rqd, cols);
    m_chunkQdd.resize(rqdd, cols);
    m_chunkQddd.resize(rqddd, cols);
  }
}

}  // namespace detail
}  // namespace vegam
