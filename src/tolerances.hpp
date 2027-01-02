// Tolerances shared by the implementation (not part of the public API).
#ifndef VEGAM_SRC_TOLERANCES_HPP
#define VEGAM_SRC_TOLERANCES_HPP

#include <algorithm>
#include <vegam/vegam.hpp>

namespace vegam {
namespace detail {

/// Relative tolerance on the ends of the path interval (gridpoints).
constexpr value_type kNearlyZero = 1e-8;
/// Relative and absolute (in units of the typical squared path velocity)
/// tolerances of the velocity bounds.
constexpr value_type kRelTol = 1e-6;
constexpr value_type kAbsTol = 1e-8;

constexpr value_type kRelativeZero = 1e-12;
constexpr value_type kFeasibilitySlack = 1e-9;
constexpr value_type kNegligibleMotion = 1e-9;

// Fractional offset inward from interval endpoints for one-sided derivative sampling.
constexpr value_type kOneSidedOffset = 1e-9;

inline value_type insideInterval(value_type pos, value_type length) {
  return std::min(std::max(pos, kOneSidedOffset * length), (1 - kOneSidedOffset) * length);
}

inline value_type awayFromEnds(value_type fraction) {
  return std::min(1 - 2 * kOneSidedOffset, std::max(2 * kOneSidedOffset, fraction));
}

// Limit-check results: violated at all, or by more than kSignificantViolation.
constexpr char kViolated = 1;
constexpr char kViolatedSignificantly = 2;
constexpr value_type kSignificantViolation = 1.01;

/// Smallest tolerance of the limits of a motion between moving ends. A given state can leave just
/// one motion, which a grid only approximates.
constexpr value_type kMovingEndTolerance = 1e-3;

/// Largest jump of a path or its derivatives that counts as continuous.
constexpr value_type kPathJumpTolerance = 1e-6;

}  // namespace detail
}  // namespace vegam

#endif  // VEGAM_SRC_TOLERANCES_HPP
