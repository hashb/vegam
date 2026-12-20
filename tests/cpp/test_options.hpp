#ifndef VEGAM_TESTS_TEST_OPTIONS_HPP
#define VEGAM_TESTS_TEST_OPTIONS_HPP

#include <vegam/algorithm.hpp>

namespace vegam {

/// PlanOptions with `n` uniform grid intervals and everything else default.
inline PlanOptions withIntervals(int n) {
  PlanOptions options;
  options.intervals = n;
  return options;
}

/// Status of a rest-to-rest computation by `algorithm` (for one-line checks of invalid input).
inline ReturnCode solve(PathParameterizationAlgorithm&& algorithm) {
  return algorithm.computePathParameterization();
}

}  // namespace vegam

#endif  // VEGAM_TESTS_TEST_OPTIONS_HPP
