#ifndef VEGAM_ALGORITHM_TOPPRA3_HPP
#define VEGAM_ALGORITHM_TOPPRA3_HPP

#include <vegam/algorithm.hpp>

namespace vegam {
namespace algorithm {

/// Jerk-limited time-optimal path parameterization (TOPPRA3).
///
/// Directly optimizes QuinticSpline nodal path velocities and accelerations via a banded
/// nonlinear primal-dual interior-point solver (with native smooth Euclidean norm constraints),
/// inspired by Chen & Ding, arXiv:2612.21150, 2026.
/// Default output: parameterizer::QuinticSpline.
class VEGAM_EXPORT TOPPRA3 : public PathParameterizationAlgorithm {
 public:
  /// Accepts second- and third-order constraints. Ignores `options.algorithm`.
  TOPPRA3(const GeometricPathPtr& path, LinearConstraintPtrs constraints,
          const PlanOptions& options = PlanOptions());
  /// Starts and ends with the given states instead of at rest, see plan().
  TOPPRA3(const GeometricPathPtr& path, LinearConstraintPtrs constraints, const PathState& start,
          const PathState& end, const PlanOptions& options = PlanOptions());
};

}  // namespace algorithm
}  // namespace vegam

#endif
