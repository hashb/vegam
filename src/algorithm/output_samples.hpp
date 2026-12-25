#ifndef VEGAM_ALGORITHM_OUTPUT_SAMPLES_HPP
#define VEGAM_ALGORITHM_OUTPUT_SAMPLES_HPP

#include <cmath>
#include <optional>
#include <vector>
#include <vegam/algorithm.hpp>

#include "parameterizer_internal.hpp"

namespace vegam {
namespace detail {

class ToolCurve;
class ToolCurves;
class TorqueCurve;

// Reusable sample buffers for continuous-output limit enforcement.
// Trajectory derivatives and per-component constraint ratios are evaluated in
// cache-resident chunks so fresh solves avoid large allocations and page faults.
// On subsequent enforcement iterations of the same grid (incremental = true),
// intervals whose endpoint velocities (and accelerations for QuinticSpline) did
// not change and were previously clean reuse their cached per-interval summary.
// Tool norm constraints covered by a curve in `toolCurves`, and the joint torque constraint of
// `torqueCurve`, are evaluated from the curves. `limitsVary` tells whether limits can change inside
// the intervals, which takes more samples.
class OutputSamples {
 public:
  void sample(const Parameterizer& traj, const Vector& gridpoints, const GeometricPath& path,
              const LinearConstraintPtrs& constraints, const LimitEnforcementOptions& options,
              const ToolCurves* toolCurves, const TorqueCurve* torqueCurve, bool limitsVary,
              bool incremental = false);

  void pathChanged() {
    m_segmentTurn.clear();
    invalidateCache();
  }
  void beginSolve(std::size_t count) {
    m_physical.assign(count, std::nullopt);
    invalidateCache();
  }
  void checkAvailability(std::size_t constraint, bool physical);
  bool hasPhysical(std::size_t constraint) const {
    return constraint < m_physical.size() ? m_physical[constraint].value_or(true) : true;
  }

  Eigen::Index count() const { return m_count; }
  unsigned derivMask() const { return m_derivMask; }
  bool isPartial() const { return m_isPartial; }
  bool intervalSkipped(Eigen::Index k) const {
    return m_intervalSkipped[static_cast<std::size_t>(k)] != 0;
  }
  value_type cachedMaxRatio(std::size_t c, Eigen::Index k) const {
    return m_cachedMaxRatio[c][static_cast<std::size_t>(k)];
  }
  value_type cachedWorstPos(std::size_t c, Eigen::Index k) const {
    return m_cachedWorstPos[c][static_cast<std::size_t>(k)];
  }
  void noteExactRatio(std::size_t c, Eigen::Index k, value_type r, value_type pos,
                      value_type limit) {
    if (!m_intervalCacheValid) return;
    const std::size_t uk = static_cast<std::size_t>(k);
    if (std::isnan(r) || r > limit) m_intervalClean[uk] = 0;
    if (std::isnan(r) || r > m_cachedMaxRatio[c][uk]) {
      m_cachedMaxRatio[c][uk] = r;
      m_cachedWorstPos[c][uk] = pos;
    }
  }

  value_type position(Eigen::Index t) const { return m_s[static_cast<std::size_t>(t)]; }
  value_type time(Eigen::Index t) const { return m_timesScratch[static_cast<std::size_t>(t)]; }
  Eigen::Index interval(Eigen::Index t) const { return m_seg[static_cast<std::size_t>(t)]; }
  value_type fraction(Eigen::Index t) const { return m_frac[static_cast<std::size_t>(t)]; }
  value_type ratio(std::size_t c, Eigen::Index t) const {
    return m_ratio[c][static_cast<std::size_t>(t)];
  }

  struct Derivatives {
    const Vector &q, &qd, &qdd, &qddd;
  };
  // Evaluate derivatives at sample `t` into reusable buffers on demand (used only for
  // constraints with a static part). Consume before the next load() overwrites them.
  Derivatives load(const Parameterizer& traj, Eigen::Index t);

  // Evaluate max limit ratios across all sampled points when time is stretched by 1 / c1
  // (scaling qd by c1, qdd by c1^2, qddd by c1^3). Reuses the chunk scratch buffers.
  const std::vector<std::vector<value_type>>& evaluateStretched(
      const Parameterizer& traj, const LinearConstraintPtrs& constraints, value_type c1);

 private:
  enum class ParamKind { Other, ConstAccel, QuinticSpline };

  void invalidateCache() {
    m_intervalCacheValid = false;
    m_isPartial = false;
  }
  void buildBaseSamples(const Parameterizer& traj, const Vector& gridpoints,
                        const GeometricPath& path, int samplesPerSegment, bool useSkipMask);
  void findBreakpointKinks(const Parameterizer& traj, const Vector& gridpoints,
                           const GeometricPath& path, bool useSkipMask);
  void addPieceFractions(const value_type* kinks, std::size_t numKinks, Eigen::Index firstPiece,
                         int M, int Mk);
  class PeakSearch;
  void evaluateChunk(const Parameterizer& traj, const Vector& gridpoints,
                     const LinearConstraintPtrs& constraints, std::size_t first, std::size_t count,
                     unsigned mask, value_type c1, bool useCurves,
                     std::vector<std::vector<value_type>>& dst, bool skipNonPhysical,
                     PeakSearch* peaks);
  void reserveChunk(Eigen::Index count, Eigen::Index configSize, Eigen::Index dof, unsigned mask);
  void evalChunkDerivatives(const Parameterizer& traj, const Vector& gridpoints, std::size_t first,
                            std::size_t count, unsigned mask, value_type c1, bool useCurves);
  // Tool and torque values of the samples in m_posScratch, starting at sample `first`.
  void evaluateToolCurves(const Vector& gridpoints, std::size_t first, std::size_t count);
  void evaluateTorqueCurve(const Vector& gridpoints, std::size_t first, std::size_t count);
  void evaluateToolConstraint(std::size_t c, const ToolCurve& curve, std::size_t first,
                              std::size_t count, Matrix& ratios) const;
  const Matrix& evalConstraintRatios(std::size_t c, const LinearConstraint& lc, std::size_t first,
                                     std::size_t count, unsigned mask, bool useCurves,
                                     Matrix& ratios) const;

  Matrix m_chunkQ, m_chunkQd, m_chunkQdd, m_chunkQddd;
  Eigen::Index m_count = 0;
  unsigned m_derivMask = LinearConstraint::kNeedAllDerivatives;
  std::vector<Eigen::Index> m_seg;
  std::vector<value_type> m_frac;
  std::vector<value_type> m_s;
  std::vector<value_type> m_segmentTurn;
  std::vector<std::vector<value_type>> m_ratio;
  std::vector<std::vector<value_type>> m_stretchedRatio;
  std::vector<std::optional<bool>> m_physical;
  Vector m_oneQ, m_oneQd, m_oneQdd, m_oneQddd;
  PathPositionScratch m_posScratch;
  std::vector<value_type> m_timesScratch;
  std::vector<Eigen::Index> m_kinkOwner, m_kinkFirstPiece;
  std::vector<value_type> m_kinkTarget, m_kinkFractions;
  std::vector<value_type> m_peakShare, m_peakThresh, m_peakTimes, m_peakFractions;
  std::vector<char> m_peakMiddle;
  std::vector<Eigen::Index> m_peakIntervals;
  Matrix m_batch, m_toolBatch;  // limit ratios of one constraint for one chunk

  // Tool curves of the current sample() call (null: none usable), the derivatives that the
  // constraints without a curve need, and per-curve cached tool (v, a, j) values for one chunk.
  const ToolCurves* m_toolCurves = nullptr;
  const TorqueCurve* m_torqueCurve = nullptr;
  Matrix m_torqueRatios, m_torqueRateRatios;
  unsigned m_chunkMask = LinearConstraint::kNeedAllDerivatives;
  bool m_needSddd = false;
  std::vector<Eigen::Matrix<value_type, 3, Eigen::Dynamic>> m_toolValues[3];

  bool m_limitsVary = false;

  // Per-interval incremental check cache.
  bool m_intervalCacheValid = false;
  bool m_isPartial = false;
  ParamKind m_cachedKind = ParamKind::Other;
  Eigen::Index m_cachedN = 0;
  std::size_t m_cachedNc = 0;
  int m_cachedSamplesPerSeg = 0;
  bool m_cachedLimitsVary = false;
  value_type m_cachedTol = 0;
  Vector m_cachedVs, m_cachedAs;
  std::vector<int> m_cachedMk;
  std::vector<char> m_intervalClean;
  std::vector<char> m_intervalSkipped;
  std::vector<std::vector<value_type>> m_cachedMaxRatio;
  std::vector<std::vector<value_type>> m_cachedWorstPos;
};

}  // namespace detail
}  // namespace vegam

#endif  // VEGAM_ALGORITHM_OUTPUT_SAMPLES_HPP
