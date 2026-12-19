#ifndef VEGAM_SRC_CONSTRAINT_LIMIT_RATIOS_HPP
#define VEGAM_SRC_CONSTRAINT_LIMIT_RATIOS_HPP

#include <stdexcept>
#include <vegam/constraint.hpp>
#include <vegam/vegam.hpp>

namespace vegam {
namespace detail {

inline void checkSampleCounts(Eigen::Index samples, const Eigen::Ref<const Matrix>& q,
                              const Eigen::Ref<const Matrix>& qd,
                              const Eigen::Ref<const Matrix>& qdd,
                              const Eigen::Ref<const Matrix>& qddd) {
  if (q.cols() != samples || qd.cols() != samples || qdd.cols() != samples ||
      qddd.cols() != samples)
    throw std::invalid_argument("Limit ratios: sample counts of s, q, qd, qdd, qddd must match.");
}

/// Largest limit ratio of `constraint` at one sample (NaN if any ratio is NaN; negative if
/// the constraint has no limit ratios). `ratios` is scratch storage.
value_type maxLimitRatioAt(const LinearConstraint& constraint, value_type s, const Vector& q,
                           const Vector& qd, const Vector& qdd, const Vector& qddd, Matrix& ratios);

// Each column is a sample. Constraints without physical limit ratios (e.g., LinearConstraint's
// default) return a 1 x samples matrix of negative sentinels (-1). Reject mixed-sign matrices so
// a partial override cannot silently hide violations.
template <typename Derived>
bool hasPhysicalRatios(const Eigen::MatrixBase<Derived>& ratios, Eigen::Index samples) {
  if (ratios.cols() != samples || ratios.rows() == 0)
    throw std::invalid_argument("Expected at least one limit ratio per sample.");
  if (!(ratios.array() < 0).any()) return true;
  if (ratios.rows() == 1 && (ratios.array() < 0).all()) return false;
  throw std::invalid_argument(
      "Limit ratios must be nonnegative or consistently unavailable for all samples.");
}

}  // namespace detail
}  // namespace vegam

#endif  // VEGAM_SRC_CONSTRAINT_LIMIT_RATIOS_HPP
