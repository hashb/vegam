// Sampling of the output trajectory for the limit enforcement.
//
// Ideas from intrinsic-core (https://github.com/intrinsic-ai/intrinsic-core):
// checking the sampled output trajectory against the limits.
// No code from intrinsic-core is included.

#include "constraint/limit_ratios.hpp"
#include "output_samples.hpp"
#include "parameterizer_internal.hpp"
#include "tolerances.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vegam/geometric_path/piecewise_poly_path.hpp>
#include <vegam/parameterizer.hpp>

namespace vegam {
namespace detail {

namespace {
constexpr value_type kSamplesPerTurn = 64;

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
std::vector<value_type> crossingFractions(const Parameterizer& traj,
                                          const std::vector<Eigen::Index>& owner,
                                          const std::vector<value_type>& target, int bisections) {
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
  std::vector<value_type> fraction(owner.size());
  for (Eigen::Index i = 0; i < nb; ++i) fraction[i] = 0.5 * (lo[i] + hi[i]);
  return fraction;
}

}  // namespace

void OutputSamples::breakpointKinks(const Parameterizer& traj, const Vector& g,
                                    const GeometricPath& path,
                                    std::vector<std::vector<value_type>>& kinks,
                                    std::vector<Eigen::Index>& firstPiece) {
  const Eigen::Index N = g.size() - 1;
  kinks.assign(N, {});
  firstPiece.assign(N, 0);
  const auto* pp = dynamic_cast<const PiecewisePolyPath*>(&path);
  if (!pp) return;
  const std::vector<value_type>& breaks = pp->breakpoints();
  std::vector<Eigen::Index> owner;
  std::vector<value_type> target;
  Eigen::Index k = 0;
  for (std::size_t i = 0; i < breaks.size(); ++i) {
    const value_type b = breaks[i];
    while (k < N && g[k + 1] <= b) ++k;
    if (k >= N) break;
    const value_type h = g[k + 1] - g[k];
    if (b - g[k] > 1e-6 * h && g[k + 1] - b > 1e-6 * h) {
      if (owner.empty() || owner.back() != k) firstPiece[k] = static_cast<Eigen::Index>(i) - 1;
      owner.push_back(k);
      target.push_back(b);
    }
  }
  if (owner.empty()) return;
  const std::vector<value_type> fraction = crossingFractions(traj, owner, target, 30);
  for (std::size_t i = 0; i < owner.size(); ++i)
    kinks[owner[i]].push_back(detail::awayFromEnds(fraction[i]));
  if (m_segmentTurn.empty()) m_segmentTurn = segmentTurns(*pp);
}

void OutputSamples::addPieceFractions(const std::vector<value_type>& kinks, Eigen::Index firstPiece,
                                      int M, int Mk) {
  value_type from = 0;
  for (std::size_t i = 0; i <= kinks.size(); ++i) {
    const value_type to = i < kinks.size() ? kinks[i] : 1;
    const std::size_t piece = static_cast<std::size_t>(firstPiece) + i;
    const value_type turn = piece < m_segmentTurn.size() ? m_segmentTurn[piece] : 1;
    const int inside =
        std::min<int>(M - 1 - static_cast<int>((to - from) * Mk),
                      static_cast<int>(std::ceil(kSamplesPerTurn * std::min(1.0, turn))));
    for (int m = 1; m <= inside; ++m) m_frac.push_back(from + (to - from) * m / (inside + 1));
    if (i < kinks.size()) {
      m_frac.push_back(to - detail::kOneSidedOffset);
      m_frac.push_back(to + detail::kOneSidedOffset);
    }
    from = to;
  }
}

Vector OutputSamples::baseTimes(const Parameterizer& traj, const Vector& gridpoints,
                                const GeometricPath& path, int samplesPerSegment) {
  const Vector& times = traj.times();
  const Eigen::Index N = gridpoints.size() - 1;
  const int M = std::max(1, samplesPerSegment);
  const value_type mean_dt = times[N] / (N * M);
  std::vector<std::vector<value_type>> kinks;
  std::vector<Eigen::Index> firstPiece;
  breakpointKinks(traj, gridpoints, path, kinks, firstPiece);

  std::vector<value_type>& tv = m_timesScratch;
  std::vector<value_type>& frac = m_frac;
  std::vector<Eigen::Index>& seg = m_seg;
  tv.clear();
  frac.clear();
  seg.clear();
  tv.reserve(2 * N * (M + 1));
  frac.reserve(2 * N * (M + 1));
  seg.reserve(2 * N * (M + 1));
  for (Eigen::Index k = 0; k < N; ++k) {
    const value_type dt = times[k + 1] - times[k];
    const int Mk =
        std::max<int>(M, static_cast<int>(std::min<value_type>(64.0 * M, std::ceil(dt / mean_dt))));
    const std::size_t first = frac.size();
    // Sample one-sided limits at interval ends to catch derivative jumps at gridpoints.
    for (int j = 0; j <= Mk; ++j)
      frac.push_back(j == 0   ? detail::kOneSidedOffset
                     : j < Mk ? value_type(j) / Mk
                              : 1 - detail::kOneSidedOffset);
    if (!kinks[k].empty()) {
      addPieceFractions(kinks[k], firstPiece[k], M, Mk);
      std::sort(frac.begin() + first, frac.end());
      frac.erase(std::unique(frac.begin() + first, frac.end()), frac.end());
    }
    for (std::size_t i = first; i < frac.size(); ++i) {
      tv.push_back(times[k] + dt * frac[i]);
      seg.push_back(k);
    }
  }
  return Eigen::Map<const Vector>(tv.data(), tv.size());
}

void OutputSamples::append(const Parameterizer& traj, const Vector& times) {
  const Eigen::Index first = m_count, count = times.size();
  reserve(first + count, traj.configSize(), traj.dof());
  detail::evalDerivativesMasked(traj, times, m_derivMask, m_q.middleCols(first, count),
                                m_qd.middleCols(first, count), m_qdd.middleCols(first, count),
                                m_qddd.middleCols(first, count), &m_positionsScratch);
  m_count += count;
  m_s.resize(m_count);
  std::copy_n(m_positionsScratch.data(), count, m_s.begin() + first);
}

// Fits a parabola through three consecutive smooth samples per bounded
// quantity and queues its vertex when the predicted peak exceeds 1.
class OutputSamples::PeakSearch {
 public:
  PeakSearch(const std::vector<Eigen::Index>& seg, const std::vector<value_type>& frac,
             const Vector& gridTimes, value_type tol, std::vector<value_type>& share,
             std::vector<char>& middle, std::vector<value_type>& timesOut,
             std::vector<value_type>& fractionsOut, std::vector<Eigen::Index>& intervalsOut)
      : times(timesOut),
        fractions(fractionsOut),
        intervals(intervalsOut),
        m_seg(seg),
        m_frac(frac),
        m_times(gridTimes),
        m_tol(tol),
        m_n0(frac.size()),
        m_share(share),
        m_middle(middle) {
    // Upper bound on a parabola's overshoot above max(a, b, c) as a fraction of
    // (max - min): 1/8 for uniform spacing (padded to 1/7 for safety), 1/3 when
    // adjacent step ratio h1/h0 is in [0.5, 2]. Used to skip triples far below 1.
    const std::size_t n0 = m_n0;
    m_share.assign(n0, -1);
    m_middle.assign(n0, 0);
    times.clear();
    fractions.clear();
    intervals.clear();
    auto spacing = [&](std::size_t t) {
      return t >= 1 && t < n0 && seg[t - 1] == seg[t] && frac[t] - frac[t - 1] >= 1e-7
                 ? frac[t] - frac[t - 1]
                 : 0.0;
    };
    for (std::size_t t = 1; t + 1 < n0; ++t) {
      const value_type h0 = spacing(t), h1 = spacing(t + 1);
      if (h0 == 0 || h1 == 0) continue;
      const value_type ratio = h1 / h0;
      const bool equal = std::abs(ratio - 1) <= 1e-6;
      m_share[t] = equal ? 1.0 / 7 : ratio <= 2 && ratio >= 0.5 ? 1.0 / 3 : infty;
      m_middle[t] = equal && spacing(t - 1) > 0 && spacing(t + 2) > 0;
    }
  }

  bool mayPeak(std::size_t t, value_type largest) const { return largest * (1 + m_share[t]) > 1; }

  void find(std::size_t t, const value_type* rm, const value_type* r0, const value_type* rp,
            std::size_t nk) {
    const value_type shareT = m_share[t];
    const value_type tol = m_tol;
    const value_type least = m_middle[t] ? 1 / (1 + shareT) : -infty;
    const value_type fracT = m_frac[t];
    const value_type h0 = fracT - m_frac[t - 1], h1 = m_frac[t + 1] - fracT;
    const value_type invSumH = 1.0 / (h0 + h1);
    const bool first = t < 2 || m_share[t - 1] < 0, last = t + 2 >= m_n0 || m_share[t + 1] < 0;
    const value_type loX = first ? -h0 : -0.5 * h0;
    const value_type hiX = last ? h1 : 0.5 * h1;
    const value_type peakFloor = 1 + 0.5 * tol;
    const value_type riseFloor = 0.1 * tol;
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
      const value_type peak = b + 0.5 * slope * x;
      if (peak <= peakFloor || peak - top <= riseFloor) continue;
      times.push_back(t0 + dt * (fracT + x));
      fractions.push_back(fracT + x);
      intervals.push_back(interval);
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
  std::size_t m_n0;
  std::vector<value_type>& m_share;
  std::vector<char>& m_middle;
};

void OutputSamples::checkAvailability(std::size_t constraint, bool physical) {
  auto& previous = m_physical[constraint];
  if (previous && *previous != physical)
    throw std::invalid_argument(
        "A constraint must provide limit ratios consistently throughout a solve.");
  previous = physical;
}

void OutputSamples::evaluateRatios(const LinearConstraintPtrs& constraints, std::size_t first,
                                   PeakSearch* peaks) {
  const std::size_t nc = constraints.size();
  const std::size_t n = static_cast<std::size_t>(m_count);
  const Eigen::Index e0 = static_cast<Eigen::Index>(first);
  const Eigen::Index count = n > first ? static_cast<Eigen::Index>(n - first) : 0;
  for (std::size_t c = 0; c < nc; ++c) {
    std::vector<value_type>& r = m_ratio[c];
    r.resize(n, -1);
    if (count == 0) continue;
    Matrix& batch = m_batch;
    constraints[c]->limitRatios(Eigen::Map<const Vector>(m_s.data() + first, count),
                                m_q.middleCols(e0, count), m_qd.middleCols(e0, count),
                                m_qdd.middleCols(e0, count), m_qddd.middleCols(e0, count), batch);
    if (batch.cols() != count || batch.rows() == 0) {
      hasPhysicalRatios(batch, count);
      continue;
    }
    const std::size_t nr = static_cast<std::size_t>(batch.rows());
    bool anyNeg = false;
    for (std::size_t t = first; t < n; ++t) {
      const Eigen::Index col = static_cast<Eigen::Index>(t) - e0;
      const value_type* each = batch.col(col).data();
      // Propagate NaN via `sum` (elements are never -inf).
      value_type v = each[0], sum = v;
      if (each[0] < 0) anyNeg = true;
      for (std::size_t k = 1; k < nr; ++k) {
        const value_type ek = each[k];
        if (ek < 0) anyNeg = true;
        sum += ek;
        v = ek > v ? ek : v;
      }
      if (std::isnan(sum)) v = sum;
      r[t] = v;
      if (peaks && t >= first + 2 && peaks->mayPeak(t - 1, std::max({r[t - 2], r[t - 1], v})))
        peaks->find(t - 1, batch.col(col - 2).data(), batch.col(col - 1).data(), each, nr);
    }
    const bool physical = anyNeg ? hasPhysicalRatios(batch, count) : true;
    checkAvailability(c, physical);
    if (!physical) std::fill(r.begin() + static_cast<std::ptrdiff_t>(first), r.end(), -1.0);
  }
}

void OutputSamples::sample(const Parameterizer& traj, const Vector& gridpoints,
                           const GeometricPath& path, const LinearConstraintPtrs& constraints,
                           const LimitEnforcementOptions& options) {
  unsigned mask = 0;
  for (const LinearConstraintPtr& c : constraints)
    mask |= c->requiredDerivatives() & LinearConstraint::kNeedAllDerivatives;
  m_derivMask = mask;
  m_count = 0;
  append(traj, baseTimes(traj, gridpoints, path, options.samples_per_segment));
  const std::size_t n0 = m_frac.size();
  PeakSearch peaks(m_seg, m_frac, traj.times(), options.tolerance, m_peakShare, m_peakMiddle,
                   m_peakTimes, m_peakFractions, m_peakIntervals);

  m_ratio.resize(constraints.size());
  for (auto& r : m_ratio) r.clear();
  evaluateRatios(constraints, 0, &peaks);
  if (!peaks.times.empty()) {
    const Vector pts = Eigen::Map<const Vector>(peaks.times.data(), peaks.times.size());
    m_frac.insert(m_frac.end(), peaks.fractions.begin(), peaks.fractions.end());
    m_seg.insert(m_seg.end(), peaks.intervals.begin(), peaks.intervals.end());
    append(traj, pts);
    evaluateRatios(constraints, n0, nullptr);
  }
}

void OutputSamples::reserve(Eigen::Index n, Eigen::Index configSize, Eigen::Index dof) {
  const Eigen::Index rq = (m_derivMask & LinearConstraint::kNeedQ) ? configSize : 0;
  const Eigen::Index rqd = (m_derivMask & LinearConstraint::kNeedQd) ? dof : 0;
  const Eigen::Index rqdd = (m_derivMask & LinearConstraint::kNeedQdd) ? dof : 0;
  const Eigen::Index rqddd = (m_derivMask & LinearConstraint::kNeedQddd) ? dof : 0;
  if (m_q.rows() != rq || m_qd.rows() != rqd || m_qdd.rows() != rqdd || m_qddd.rows() != rqddd) {
    m_q.resize(rq, 0);
    m_qd.resize(rqd, 0);
    m_qdd.resize(rqdd, 0);
    m_qddd.resize(rqddd, 0);
    m_count = 0;
  }
  if (m_q.cols() >= n) return;
  const Eigen::Index cols = std::max(n, m_q.cols() + m_q.cols() / 2);
  for (Matrix* m : {&m_q, &m_qd, &m_qdd, &m_qddd}) {
    if (m->rows() == 0) {
      m->resize(0, cols);
      continue;
    }
    Matrix grown(m->rows(), cols);
    grown.leftCols(m_count) = m->leftCols(m_count);
    m->swap(grown);
  }
}

}  // namespace detail
}  // namespace vegam
