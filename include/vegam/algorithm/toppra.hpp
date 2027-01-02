// Portions of this file (the TOPPRA algorithm class) are derived from toppra
// (https://github.com/hungpham2511/toppra).
// Copyright (c) 2017 Hung Pham, MIT License; the license text is in the NOTICE
// file at the root of this repository.
// Modified for vegam.

#ifndef VEGAM_ALGORITHM_TOPPRA_HPP
#define VEGAM_ALGORITHM_TOPPRA_HPP

#include <vegam/algorithm.hpp>

namespace vegam {
namespace algorithm {

/// Time-optimal path parameterization based on reachability analysis (TOPP-RA)
/// for second-order constraints (Pham & Pham, IEEE TRO 2018).
/// Default output: parameterizer::ConstAccel.
class VEGAM_EXPORT TOPPRA : public PathParameterizationAlgorithm {
 public:
  /// Ignores `options.algorithm` and `options.toppra3`. Computations return
  /// ERR_INVALID_INPUT if any constraint has order > 2 (use TOPPRA3) or the input is invalid.
  TOPPRA(const GeometricPathPtr& path, LinearConstraintPtrs constraints,
         const PlanOptions& options = PlanOptions());
  /// Starts and ends with the given states instead of at rest, see plan().
  TOPPRA(const GeometricPathPtr& path, LinearConstraintPtrs constraints, const PathState& start,
         const PathState& end, const PlanOptions& options = PlanOptions());
};

}  // namespace algorithm
}  // namespace vegam

#endif
