#ifndef VEGAM_ALGORITHM_OUTPUT_SAMPLES_HPP
#define VEGAM_ALGORITHM_OUTPUT_SAMPLES_HPP

#include <optional>
#include <vector>
#include <vegam/algorithm.hpp>

namespace vegam {
namespace detail {

// Reusable sample buffers for continuous-output limit enforcement.
// Buffers grow monotonically across calls to avoid repeated page-fault overhead.
class OutputSamples {
 public:
  void sample(const Parameterizer& traj, const Vector& gridpoints, const GeometricPath& path,
              const LinearConstraintPtrs& constraints, const LimitEnforcementOptions& options);

  void pathChanged() { m_segmentTurn.clear(); }
  void beginSolve(std::size_t count) { m_physical.assign(count, std::nullopt); }
  void checkAvailability(std::size_t constraint, bool physical);

  Eigen::Index count() const { return m_count; }
  value_type position(Eigen::Index t) const { return m_s[static_cast<std::size_t>(t)]; }
  Eigen::Index interval(Eigen::Index t) const { return m_seg[static_cast<std::size_t>(t)]; }
  value_type fraction(Eigen::Index t) const { return m_frac[static_cast<std::size_t>(t)]; }
  value_type ratio(std::size_t c, Eigen::Index t) const {
    return m_ratio[c][static_cast<std::size_t>(t)];
  }
  const Matrix& q() const { return m_q; }
  const Matrix& qd() const { return m_qd; }
  const Matrix& qdd() const { return m_qdd; }
  const Matrix& qddd() const { return m_qddd; }

  struct Derivatives {
    const Vector &q, &qd, &qdd, &qddd;
  };
  // The returned references point to reusable buffers. Consume them before
  // the next load() on this sampler overwrites the four vectors.
  Derivatives load(Eigen::Index t) {
    if (m_q.rows() > 0)
      m_oneQ = m_q.col(t);
    else
      m_oneQ.resize(0);
    if (m_qd.rows() > 0)
      m_oneQd = m_qd.col(t);
    else
      m_oneQd.resize(0);
    if (m_qdd.rows() > 0)
      m_oneQdd = m_qdd.col(t);
    else
      m_oneQdd.resize(0);
    if (m_qddd.rows() > 0)
      m_oneQddd = m_qddd.col(t);
    else
      m_oneQddd.resize(0);
    return {m_oneQ, m_oneQd, m_oneQdd, m_oneQddd};
  }

 private:
  Vector baseTimes(const Parameterizer& traj, const Vector& gridpoints, const GeometricPath& path,
                   int samplesPerSegment);
  void breakpointKinks(const Parameterizer& traj, const Vector& gridpoints,
                       const GeometricPath& path, std::vector<std::vector<value_type>>& kinks,
                       std::vector<Eigen::Index>& firstPiece);
  void addPieceFractions(const std::vector<value_type>& kinks, Eigen::Index firstPiece, int M,
                         int Mk);
  void append(const Parameterizer& traj, const Vector& times);
  class PeakSearch;
  void evaluateRatios(const LinearConstraintPtrs& constraints, std::size_t first,
                      PeakSearch* peaks);
  void reserve(Eigen::Index n, Eigen::Index configSize, Eigen::Index dof);

  Matrix m_q, m_qd, m_qdd, m_qddd;
  Eigen::Index m_count = 0;
  unsigned m_derivMask = LinearConstraint::kNeedAllDerivatives;
  std::vector<Eigen::Index> m_seg;
  std::vector<value_type> m_frac;
  std::vector<value_type> m_s;
  std::vector<value_type> m_segmentTurn;
  std::vector<std::vector<value_type>> m_ratio;
  std::vector<std::optional<bool>> m_physical;
  Vector m_oneQ, m_oneQd, m_oneQdd, m_oneQddd;
  Vector m_positionsScratch;
  std::vector<value_type> m_timesScratch;
  std::vector<value_type> m_peakShare, m_peakTimes, m_peakFractions;
  std::vector<char> m_peakMiddle;
  std::vector<Eigen::Index> m_peakIntervals;
  Matrix m_batch;  // limit ratios of one constraint
};

}  // namespace detail
}  // namespace vegam

#endif  // VEGAM_ALGORITHM_OUTPUT_SAMPLES_HPP
