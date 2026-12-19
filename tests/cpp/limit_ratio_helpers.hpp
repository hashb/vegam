#ifndef VEGAM_TESTS_LIMIT_RATIO_HELPERS_HPP
#define VEGAM_TESTS_LIMIT_RATIO_HELPERS_HPP

#include <vegam/constraint.hpp>

#include "constraint/limit_ratios.hpp"

namespace vegam {

/// Limit ratios of `c` at one sample (a column of LinearConstraint::limitRatios).
inline Vector sampleRatios(const LinearConstraint& c, value_type s, const Vector& q,
                           const Vector& qd, const Vector& qdd, const Vector& qddd) {
  Matrix ratios;
  c.limitRatios(Eigen::Map<const Vector>(&s, 1), q, qd, qdd, qddd, ratios);
  return ratios.col(0);
}

/// Largest limit ratio of `c` at one sample, as the solvers check it.
inline value_type limitRatio(const LinearConstraint& c, value_type s, const Vector& q,
                             const Vector& qd, const Vector& qdd, const Vector& qddd) {
  Matrix scratch;
  return detail::maxLimitRatioAt(c, s, q, qd, qdd, qddd, scratch);
}

}  // namespace vegam

#endif  // VEGAM_TESTS_LIMIT_RATIO_HELPERS_HPP
