// Shared cycle-time quantization used by PathParameterizationAlgorithm and Parameterizer.
#ifndef VEGAM_SRC_CYCLE_QUANTIZE_HPP
#define VEGAM_SRC_CYCLE_QUANTIZE_HPP

#include <algorithm>
#include <cmath>
#include <vegam/vegam.hpp>

namespace vegam {
namespace detail {

struct QuantizedCycle {
  value_type steps;
  bool aligned;
};

/// Quantizes `ratio = duration / dt` to a whole number of cycles (>= 1).
/// Values within 1e-9 relative tolerance of an integer count are treated as
/// already aligned (an absolute tolerance on `ratio` would fall below 1 ulp
/// past ~4000 cycles).
inline QuantizedCycle quantizeCycleSteps(value_type ratio) {
  const value_type rounded = std::round(ratio);
  const bool aligned =
      rounded >= 1.0 && std::abs(ratio - rounded) <= 1e-9 * std::max<value_type>(1.0, ratio);
  return {aligned ? rounded : std::max<value_type>(1.0, std::ceil(ratio)), aligned};
}

}  // namespace detail
}  // namespace vegam

#endif  // VEGAM_SRC_CYCLE_QUANTIZE_HPP
