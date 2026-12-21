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
/// Values within `max(1e-9, 1e-12 * ratio)` ticks of an integer count are treated
/// as already aligned: well below 1e-6 ticks up to 1e6 cycles while staying far
/// above 1 ulp.
inline QuantizedCycle quantizeCycleSteps(value_type ratio) {
  const value_type rounded = std::round(ratio);
  const value_type tol = std::max<value_type>(1e-9, 1e-12 * ratio);
  const bool aligned = rounded >= 1.0 && std::abs(ratio - rounded) <= tol;
  return {aligned ? rounded : std::max<value_type>(1.0, std::ceil(ratio)), aligned};
}

}  // namespace detail
}  // namespace vegam

#endif  // VEGAM_SRC_CYCLE_QUANTIZE_HPP
