// Shared limit-validation and box-matrix helpers for joint and tool constraints.
#ifndef VEGAM_SRC_CONSTRAINT_BOUNDS_HELPERS_HPP
#define VEGAM_SRC_CONSTRAINT_BOUNDS_HELPERS_HPP

#include <stdexcept>
#include <string>
#include <vegam/vegam.hpp>

namespace vegam {
namespace constraint {

// Replace IEEE 754 negative zero (-0.0) with +0.0 so negated symmetric limits print cleanly.
inline void normalizeSignedZero(Vector& v) {
  for (Eigen::Index i = 0; i < v.size(); ++i)
    if (v[i] == 0) v[i] = 0;
}

inline void checkDof(Eigen::Index expected, Eigen::Index actual, const char* name) {
  if (actual != expected)
    throw std::invalid_argument(std::string(name) + ": dof mismatch, expected " +
                                std::to_string(expected) + ", got " + std::to_string(actual) + ".");
}

inline void checkOrderedLimits(const Vector& lower, const Vector& upper, Eigen::Index expectedDof,
                               const char* quantity) {
  checkDof(lower.size(), upper.size(), quantity);
  if (expectedDof >= 0) checkDof(expectedDof, lower.size(), quantity);
  if (lower.hasNaN() || upper.hasNaN() || (lower.array() > upper.array()).any() ||
      (lower.array() == infty).any() || (upper.array() == -infty).any())
    throw std::invalid_argument("Bad " + std::string(quantity) +
                                " limits: need lower <= upper (infinite for no limit).");
}

// Fill (2n x n) box matrix [I_n; -I_n].
inline void fillBoxConstraintMatrix(Matrix& F, Eigen::Index n) {
  F.topRows(n).setIdentity();
  F.bottomRows(n).setZero();
  F.bottomRows(n).diagonal().setConstant(-1);
}

}  // namespace constraint
}  // namespace vegam

#endif  // VEGAM_SRC_CONSTRAINT_BOUNDS_HELPERS_HPP
