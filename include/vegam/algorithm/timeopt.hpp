#ifndef VEGAM_ALGORITHM_TIMEOPT_HPP
#define VEGAM_ALGORITHM_TIMEOPT_HPP

#include <vegam/algorithm.hpp>

namespace vegam {
namespace algorithm {

/// Fixed-path timing optimizer using a clamped cubic B-spline representation of squared
/// path speed and a banded primal-dual predictor-corrector interior-point solver
/// (Sundaralingam et al., "cuRoboV2-Fast", arXiv:2611.06913).
///
/// Accepts second- and third-order constraints (joint velocity, acceleration, jerk,
/// torque, torque rate, tool constraints, and custom linear constraints).
/// Default output: parameterizer::QuinticSpline.
class TimeOpt : public PathParameterizationAlgorithm {
 public:
  /// Accepts second- and third-order constraints. Ignores `options.algorithm` and
  /// `options.toppra3`.
  TimeOpt(const GeometricPathPtr& path, LinearConstraintPtrs constraints,
          const PlanOptions& options = PlanOptions());
};

}  // namespace algorithm
}  // namespace vegam

#endif  // VEGAM_ALGORITHM_TIMEOPT_HPP
