#ifndef VEGAM_ALGORITHM_TOPPRA3_HPP
#define VEGAM_ALGORITHM_TOPPRA3_HPP

#include <vegam/algorithm.hpp>

namespace vegam {
namespace algorithm {

/// Jerk-limited time-optimal path parameterization (TOPPRA3).
///
/// TOPP-RA computes the initial squared path velocities x_k; banded sequential linear
/// programming then jointly optimizes x_k and path accelerations a_k at every gridpoint.
/// Default output: parameterizer::QuinticSpline.
class TOPPRA3 : public PathParameterizationAlgorithm {
 public:
  /// Accepts second- and third-order constraints. Ignores `options.algorithm`.
  TOPPRA3(const GeometricPathPtr& path, LinearConstraintPtrs constraints,
          const PlanOptions& options = PlanOptions());
};

}  // namespace algorithm
}  // namespace vegam

#endif
