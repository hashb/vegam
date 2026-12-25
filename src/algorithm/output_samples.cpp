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

// Stream native C++ constraints (constant/stepped curves or C++ scale points) in L2-resident
// chunks; give custom or callback-backed constraints large batches to avoid Python round-trips.
std::size_t chunkSizeFor(const LinearConstraintPtrs& constraints, const ToolCurves* toolCurves,
                         const TorqueCurve* torqueCurve) {
  for (std::size_t i = 0; i < constraints.size(); ++i) {
    if (torqueCurve && (torqueCurve->constraintId() == i || torqueCurve->rateId() == i)) continue;
    if (const ToolCurve* tc = toolCurves ? toolCurves->find(i) : nullptr) {
      const auto qty = toolCurves->quantity(i);
      const bool fastTool = toolCurves->isBox(i)
                                ? (tc->hasCachedBox(qty) || tc->box(qty)->hasScalePoints())
                                : tc->hasCachedNorm(qty);
      if (fastTool) continue;
    }
    const auto* cc = dynamic_cast<const constraint::ComponentwiseConstraint*>(constraints[i].get());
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
                                     bool useSkipMask) {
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
  if (!useSkipMask) {
    const std::size_t hint = uN * (static_cast<std::size_t>(M) + 2);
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
    for (int j = 0; j <= Mk; ++j)
      frac.push_back(j == 0   ? detail::kOneSidedOffset
                     : j < Mk ? value_type(j) / Mk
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

// Fits a parabola through three consecutive smooth samples per bounded
// quantity and queues its vertex when the predicted peak exceeds 1.
class OutputSamples::PeakSearch {
 public:
  PeakSearch(const std::vector<Eigen::Index>& seg, const std::vector<value_type>& frac,
             const Vector& gridTimes, value_type tol, std::size_t begin, std::size_t end,
             std::vector<value_type>& share, std::vector<char>& middle,
             std::vector<value_type>& timesOut, std::vector<value_type>& fractionsOut,
             std::vector<Eigen::Index>& intervalsOut, bool limitsVary)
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
    const value_type equalShare = limitsVary ? 0.5 : 1.0 / 6;
    const value_type unevenShare = limitsVary ? 0.5 : 1.0 / 3;
    for (std::size_t t = begin + 1; t + 1 < end; ++t) {
      const value_type h0 = spacing(t), h1 = spacing(t + 1);
      if (h0 == 0 || h1 == 0) continue;
      const value_type ratio = h1 / h0;
      const bool equal = std::abs(ratio - 1) <= 1e-6;
      m_share[t - begin] = equal ? equalShare : ratio <= 2 && ratio >= 0.5 ? unevenShare : infty;
      m_middle[t - begin] = equal && spacing(t - 1) > 0 && spacing(t + 2) > 0;
    }
  }

  bool mayPeak(std::size_t t, value_type mid, value_type largest) const {
    const std::size_t rel = t - m_begin;
    const value_type shareT = m_share[rel];
    return (m_middle[rel] ? mid : largest) * (1 + shareT) > 1;
  }

  void find(std::size_t t, const value_type* rm, const value_type* r0, const value_type* rp,
            std::size_t nk) {
    const std::size_t rel = t - m_begin;
    const value_type shareT = m_share[rel], fracT = m_frac[t], h0 = fracT - m_frac[t - 1];
    const bool eqMid = m_middle[rel] != 0;
    const value_type least = eqMid ? 1 / (1 + shareT) : -infty;
    const value_type h1 = eqMid ? h0 : m_frac[t + 1] - fracT, invSumH = eqMid ? 0 : 1.0 / (h0 + h1);
    const value_type loX = (rel < 2 || m_share[rel - 1] < 0) ? -h0 : -0.5 * h0;
    const value_type hiX = (t + 2 >= m_end || m_share[rel + 1] < 0) ? h1 : 0.5 * h1;
    const value_type peakFloor = 1 + 0.5 * m_tol, riseFloor = 0.1 * m_tol;
    const value_type peakGain = m_limitsVary ? 1.5 : 0.75;
    for (std::size_t k = 0; k < nk; ++k) {
      const value_type b = r0[k];
      if (eqMid && b <= least) continue;
      const value_type a = rm[k], c = rp[k], top = std::max({a, b, c});
      if (top + shareT * (top - std::min({a, b, c})) <= 1) continue;
      if (!(a >= 0 && b >= 0 && c >= 0) || !std::isfinite(a + b + c)) continue;
      value_type x, slope;
      if (eqMid) {
        const value_type denom = 2 * b - a - c, ca = c - a;
        if (!(denom > 0) || std::abs(ca) > denom) continue;
        x = 0.5 * h0 * (ca / denom);
        slope = 0.5 * ca / h0;
      } else {
        const value_type d0 = (b - a) / h0, d1 = (c - b) / h1;
        if (!(d1 < d0)) continue;
        const value_type curv = (d1 - d0) * invSumH;
        slope = (d0 * h1 + d1 * h0) * invSumH;
        x = -slope / (2 * curv);
        if (x < loX || x > hiX) continue;
      }
      const value_type peak = b + peakGain * slope * x;
      if (!(peak > peakFloor && (peak - top > riseFloor || (top <= 1 + m_tol && peak > 1 + m_tol))))
        continue;
      const Eigen::Index interval = m_seg[t];
      const value_type t0 = m_times[interval], dt = m_times[interval + 1] - t0;
      auto push = [&](value_type dx) {
        times.push_back(t0 + dt * (fracT + dx));
        fractions.push_back(fracT + dx);
        intervals.push_back(interval);
      };
      push(x);
      if (m_limitsVary) {
        const value_type step = x <= 0 ? h1 : -h0;
        push(0.25 * step);
        push(0.5 * step);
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
    const bool needVel = curve->hasVelocity(), needAcc = curve->hasAcceleration(),
               needJrk = curve->hasJerk();
    if (needVel) m_toolValues[ToolCurve::kVelocity][ci].resize(3, eCount);
    if (needAcc) m_toolValues[ToolCurve::kAcceleration][ci].resize(3, eCount);
    if (needJrk) m_toolValues[ToolCurve::kJerk][ci].resize(3, eCount);
    for (std::size_t i = 0; i < count; ++i) {
      const Eigen::Index col = static_cast<Eigen::Index>(i), k = m_seg[first + i];
      ToolCurve::V3 v, a, j;
      curve->values(k, m_posScratch.s[col] - gridpoints[k], m_posScratch.sd[col],
                    m_posScratch.sdd[col], third ? m_posScratch.sddd[col] : 0, v, a, j);
      if (needVel) m_toolValues[ToolCurve::kVelocity][ci].col(col) = v;
      if (needAcc) m_toolValues[ToolCurve::kAcceleration][ci].col(col) = a;
      if (needJrk) m_toolValues[ToolCurve::kJerk][ci].col(col) = j;
    }
  }
}

void OutputSamples::evaluateToolConstraint(std::size_t c, const ToolCurve& curve, std::size_t first,
                                           std::size_t count, Matrix& ratios) const {
  const ToolCurve::Quantity quantity = m_toolCurves->quantity(c);
  const auto& vals = m_toolValues[quantity][m_toolCurves->curveIndex(c)];
  const Eigen::Index eCount = static_cast<Eigen::Index>(count);
  if (!m_toolCurves->isBox(c)) {
    ratios.resize(1, eCount);
    const bool cached = curve.hasCachedNorm(quantity);
    for (Eigen::Index col = 0; col < eCount; ++col) {
      const value_type norm = vals.col(col).norm();
      const value_type limit =
          cached ? curve.cachedNormLimit(quantity, m_seg[first + static_cast<std::size_t>(col)])
                 : curve.normLimitAt(quantity, m_posScratch.s[col]);
      ratios(0, col) = norm == 0 ? 0 : (limit > 0 ? norm / limit : infty);
    }
    return;
  }
  const constraint::ComponentwiseConstraint& box = *curve.box(quantity);
  const Eigen::Index m = box.count();
  if (!curve.hasFastBoxRecip(quantity)) {
    ConstraintAccess::ratiosOf(box, m_posScratch.s.head(eCount), vals.topRows(m), ratios);
    return;
  }
  ratios.resize(m, eCount);
  for (Eigen::Index col = 0; col < eCount; ++col) {
    const ToolCurve::BoxLimit& e =
        curve.cachedBoxLimit(quantity, m_seg[first + static_cast<std::size_t>(col)]);
    const value_type* vcol = vals.col(col).data();
    value_type* rcol = ratios.col(col).data();
    for (Eigen::Index j = 0; j < m; ++j) {
      const value_type v = vcol[j];
      rcol[j] = v > 0 ? v * e.invHi[j] : (v < 0 ? v * e.invLo[j] : v);
    }
  }
}

void OutputSamples::evaluateTorqueCurve(const Vector& gridpoints, std::size_t first,
                                        std::size_t count) {
  const Eigen::Index eCount = static_cast<Eigen::Index>(count), dof = m_torqueCurve->dof();
  const bool needTorque = m_torqueCurve->hasTorque();
  const bool needRate = m_torqueCurve->hasRate();
  const bool third = needRate && m_posScratch.sddd.size() == eCount;
  if (needTorque) m_torqueRatios.resize(dof, eCount);
  if (needRate) m_torqueRateRatios.resize(dof, eCount);
  for (std::size_t i = 0; i < count; ++i) {
    const Eigen::Index col = static_cast<Eigen::Index>(i), k = m_seg[first + i];
    const value_type u = m_posScratch.s[col] - gridpoints[k];
    m_torqueCurve->evalRatios(k, u, m_posScratch.sd[col], m_posScratch.sdd[col],
                              third ? m_posScratch.sddd[col] : 0,
                              needTorque ? m_torqueRatios.col(col).data() : nullptr,
                              needRate ? m_torqueRateRatios.col(col).data() : nullptr);
  }
}

void OutputSamples::evalChunkDerivatives(const Parameterizer& traj, const Vector& gridpoints,
                                         std::size_t first, std::size_t count, unsigned mask,
                                         value_type c1, bool useCurves) {
  const Eigen::Index eCount = static_cast<Eigen::Index>(count);
  reserveChunk(eCount, traj.configSize(), traj.dof(), mask);
  auto slice = [&](Matrix& m, unsigned bit) {
    return m.topLeftCorner((mask & bit) ? m.rows() : 0, eCount);
  };
  auto q = slice(m_chunkQ, LinearConstraint::kNeedQ);
  auto qd = slice(m_chunkQd, LinearConstraint::kNeedQd);
  auto qdd = slice(m_chunkQdd, LinearConstraint::kNeedQdd);
  auto qddd = slice(m_chunkQddd, LinearConstraint::kNeedQddd);
  const Eigen::Map<const Vector> timesMap(m_timesScratch.data() + first, eCount);
  detail::evalDerivativesMasked(traj, timesMap, m_seg.data() + first, mask, q, qd, qdd, qddd,
                                m_posScratch, useCurves && m_needSddd);
  if (c1 != 1) {
    const value_type c2 = c1 * c1, c3 = c2 * c1;
    if (qd.rows() > 0) qd *= c1;
    if (qdd.rows() > 0) qdd *= c2;
    if (qddd.rows() > 0) qddd *= c3;
    if (useCurves) {
      m_posScratch.sd *= c1;
      m_posScratch.sdd *= c2;
      if (m_posScratch.sddd.size() == eCount) m_posScratch.sddd *= c3;
    }
  }
  if (useCurves && m_toolCurves) evaluateToolCurves(gridpoints, first, count);
  if (useCurves && m_torqueCurve) evaluateTorqueCurve(gridpoints, first, count);
}

const Matrix& OutputSamples::evalConstraintRatios(std::size_t c, const LinearConstraint& lc,
                                                  std::size_t first, std::size_t count,
                                                  unsigned mask, bool useCurves,
                                                  Matrix& ratios) const {
  const Eigen::Index eCount = static_cast<Eigen::Index>(count);
  if (useCurves) {
    if (const ToolCurve* curve = m_toolCurves ? m_toolCurves->find(c) : nullptr) {
      evaluateToolConstraint(c, *curve, first, count, ratios);
      return ratios;
    }
    if (m_torqueCurve) {
      if (m_torqueCurve->constraintId() == c) return m_torqueRatios;
      if (m_torqueCurve->rateId() == c) return m_torqueRateRatios;
    }
  }
  auto slice = [&](const Matrix& m, unsigned bit) {
    return m.topLeftCorner((mask & bit) ? m.rows() : 0, eCount);
  };
  lc.limitRatios(m_posScratch.s, slice(m_chunkQ, LinearConstraint::kNeedQ),
                 slice(m_chunkQd, LinearConstraint::kNeedQd),
                 slice(m_chunkQdd, LinearConstraint::kNeedQdd),
                 slice(m_chunkQddd, LinearConstraint::kNeedQddd), ratios);
  return ratios;
}

void OutputSamples::evaluateChunk(const Parameterizer& traj, const Vector& gridpoints,
                                  const LinearConstraintPtrs& constraints, std::size_t first,
                                  std::size_t count, PeakSearch* peaks) {
  if (count == 0) return;
  const Eigen::Index eCount = static_cast<Eigen::Index>(count);
  evalChunkDerivatives(traj, gridpoints, first, count, m_chunkMask, 1, true);
  std::copy_n(m_posScratch.s.data(), eCount, m_s.data() + first);

  const std::size_t nc = constraints.size();
  for (std::size_t c = 0; c < nc; ++c) {
    std::vector<value_type>& r = m_ratio[c];
    const Matrix& batch =
        evalConstraintRatios(c, *constraints[c], first, count, m_chunkMask, true, m_batch);
    if (batch.cols() != eCount || batch.rows() == 0) {
      hasPhysicalRatios(batch, eCount);
      std::fill(r.begin() + static_cast<std::ptrdiff_t>(first),
                r.begin() + static_cast<std::ptrdiff_t>(first + count), -1.0);
      continue;
    }
    const std::size_t nr = static_cast<std::size_t>(batch.rows());
    bool anyNeg = false;
    const value_type* base = batch.data();
    for (std::size_t col = 0; col < count; ++col) {
      const std::size_t t = first + col;
      const value_type* each = base + col * nr;
      const value_type v = nr == 1 ? (each[0] < 0 ? (anyNeg = true, each[0]) : each[0])
                                   : maxColumnRatio(each, nr, anyNeg);
      r[t] = v;
      if (col >= 2 && peaks && peaks->mayPeak(t - 1, r[t - 1], std::max({r[t - 2], r[t - 1], v})))
        peaks->find(t - 1, each - 2 * nr, each - nr, each, nr);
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
                           const TorqueCurve* torqueCurve, bool limitsVary, bool incremental) {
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
  m_needSddd = false;
  if (m_toolCurves || m_torqueCurve) {
    m_chunkMask = 0;
    for (std::size_t c = 0; c < nc; ++c) {
      const bool tool = m_toolCurves && m_toolCurves->find(c);
      const bool torque = m_torqueCurve && m_torqueCurve->constraintId() == c;
      const bool rate = m_torqueCurve && m_torqueCurve->rateId() == c;
      if (rate || (tool && constraints[c]->order() == 3))
        m_needSddd = true;
      else if (!tool && !torque)
        m_chunkMask |=
            constraints[c]->requiredDerivatives() & LinearConstraint::kNeedAllDerivatives;
    }
  }

  const auto* pp = typeid(path) == typeid(PiecewisePolyPath)
                       ? static_cast<const PiecewisePolyPath*>(&path)
                       : nullptr;
  const bool cubicPolyPath = pp != nullptr && pp->degree() <= 3;
  m_limitsVary = limitsVary;

  const int M = (!cubicPolyPath || options.tolerance < 5e-4 ||
                 (kind == ParamKind::QuinticSpline && limitsVary))
                    ? std::max(16, options.samples_per_segment)
                    : (kind == ParamKind::QuinticSpline ? std::max(10, options.samples_per_segment)
                                                        : std::max(1, options.samples_per_segment));

  const Vector& vs = traj.pathVelocities();
  const Vector* as = spline ? &spline->pathAccelerations() : nullptr;
  const bool canReuse =
      incremental && m_intervalCacheValid && kind != ParamKind::Other && kind == m_cachedKind &&
      N == m_cachedN && nc == m_cachedNc && M == m_cachedSamplesPerSeg &&
      limitsVary == m_cachedLimitsVary && options.tolerance == m_cachedTol && vs.size() == N + 1 &&
      m_cachedVs.size() == N + 1 && (!as || (as->size() == N + 1 && m_cachedAs.size() == N + 1));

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

  buildBaseSamples(traj, gridpoints, path, M, anySkipped);
  const std::size_t n0 = m_timesScratch.size();
  m_ratio.resize(nc);
  auto resizeSamples = [&](std::size_t total) {
    m_count = static_cast<Eigen::Index>(total);
    m_s.resize(total);
    for (auto& r : m_ratio) r.resize(total);
  };
  resizeSamples(n0);

  const std::size_t chunkSize = chunkSizeFor(constraints, m_toolCurves, m_torqueCurve);
  if (n0 > 0) {
    PeakSearch peaks(m_seg, m_frac, traj.times(), options.tolerance, 0, n0, m_peakShare,
                     m_peakMiddle, m_peakTimes, m_peakFractions, m_peakIntervals, m_limitsVary);
    for (std::size_t chunkStart = 0; chunkStart < n0;) {
      std::size_t chunkEnd = std::min(n0, chunkStart + chunkSize);
      while (chunkEnd < n0 && m_seg[chunkEnd] == m_seg[chunkEnd - 1]) ++chunkEnd;
      if (n0 - chunkEnd < chunkSize / 4) chunkEnd = n0;
      evaluateChunk(traj, gridpoints, constraints, chunkStart, chunkEnd - chunkStart, &peaks);
      chunkStart = chunkEnd;
    }
    if (!peaks.times.empty()) {
      const std::size_t peakStart = m_timesScratch.size(), total = peakStart + peaks.times.size();
      m_timesScratch.insert(m_timesScratch.end(), peaks.times.begin(), peaks.times.end());
      m_frac.insert(m_frac.end(), peaks.fractions.begin(), peaks.fractions.end());
      m_seg.insert(m_seg.end(), peaks.intervals.begin(), peaks.intervals.end());
      resizeSamples(total);
      for (std::size_t s = peakStart; s < total; s += chunkSize)
        evaluateChunk(traj, gridpoints, constraints, s, std::min(total, s + chunkSize) - s,
                      nullptr);
    }
  }

  // Update per-interval cache for every evaluated (non-skipped) interval.
  if (kind != ParamKind::Other && vs.size() == N + 1 && (!as || as->size() == N + 1)) {
    const value_type limit = 1 + options.tolerance;
    for (std::size_t uk = 0; uk < uN; ++uk)
      if (!m_intervalSkipped[uk]) m_intervalClean[uk] = 1;
    const std::size_t total = static_cast<std::size_t>(m_count);
    const Eigen::Index* segd = m_seg.data();
    const value_type* sd = m_s.data();
    char* clean = m_intervalClean.data();
    for (std::size_t c = 0; c < nc; ++c) {
      value_type* maxC = m_cachedMaxRatio[c].data();
      value_type* posC = m_cachedWorstPos[c].data();
      for (std::size_t uk = 0; uk < uN; ++uk) {
        if (!m_intervalSkipped[uk]) {
          maxC[uk] = -1.0;
          posC[uk] = 0.0;
        }
      }
      const value_type* rc = m_ratio[c].data();
      for (std::size_t t = 0; t < total; ++t) {
        const std::size_t uk = static_cast<std::size_t>(segd[t]);
        const value_type r = rc[t];
        if (std::isnan(r)) {
          clean[uk] = 0;
          maxC[uk] = r;
          posC[uk] = sd[t];
        } else if (r >= 0) {
          if (r > limit) clean[uk] = 0;
          if (r > maxC[uk]) {
            maxC[uk] = r;
            posC[uk] = sd[t];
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

  const std::size_t chunkSize = chunkSizeFor(constraints, m_toolCurves, m_torqueCurve);
  const Vector& gridpoints = traj.gridpoints();
  const bool useCurves = (m_toolCurves || m_torqueCurve) && gridpoints.size() >= 2;
  const unsigned mask = useCurves ? m_chunkMask : m_derivMask;
  for (std::size_t chunkStart = 0; chunkStart < total; chunkStart += chunkSize) {
    const std::size_t count = std::min(total, chunkStart + chunkSize) - chunkStart;
    const Eigen::Index eCount = static_cast<Eigen::Index>(count);
    evalChunkDerivatives(traj, gridpoints, chunkStart, count, mask, c1, useCurves);
    for (std::size_t c = 0; c < nc; ++c) {
      if (m_ratio[c][chunkStart] < 0) continue;
      const Matrix& batch =
          evalConstraintRatios(c, *constraints[c], chunkStart, count, mask, useCurves, m_batch);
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

void OutputSamples::reserveChunk(Eigen::Index count, Eigen::Index configSize, Eigen::Index dof,
                                 unsigned mask) {
  const Eigen::Index rq = (mask & LinearConstraint::kNeedQ) ? configSize : 0;
  const Eigen::Index rqd = (mask & LinearConstraint::kNeedQd) ? dof : 0;
  const Eigen::Index rqdd = (mask & LinearConstraint::kNeedQdd) ? dof : 0;
  const Eigen::Index rqddd = (mask & LinearConstraint::kNeedQddd) ? dof : 0;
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
