#ifndef VEGAM_VEGAM_HPP
#define VEGAM_VEGAM_HPP

#include <limits>
#include <memory>
#include <vector>

#include <Eigen/Core>

#include <vegam/export.hpp>
#include <vegam/log.hpp>

namespace vegam {

using value_type = double;  ///< Floating-point type of all computations.
/// Positive infinity, for unbounded limits.
constexpr value_type infty = std::numeric_limits<value_type>::infinity();

using Vector = Eigen::Matrix<value_type, Eigen::Dynamic, 1>;  ///< Dynamic-size column vector.
using Matrix = Eigen::Matrix<value_type, Eigen::Dynamic, Eigen::Dynamic>;  ///< Dynamic matrix.

using Vectors = std::vector<Vector>;   ///< Sequence of vectors (one per sample).
using Matrices = std::vector<Matrix>;  ///< Sequence of matrices (one per sample).

/// [lower, upper] bound of a scalar variable.
using Bound = Eigen::Matrix<value_type, 1, 2>;
using Bounds = std::vector<Bound>;  ///< Sequence of bounds (one per gridpoint).

class LinearConstraint;
using LinearConstraintPtr = std::shared_ptr<const LinearConstraint>;  ///< Shared constraint.
using LinearConstraintPtrs = std::vector<LinearConstraintPtr>;        ///< Constraints of a problem.
namespace constraint {
class JointVelocity;
class JointAcceleration;
class JointTorque;
class JointTorqueRate;
class JointJerk;
class ToolVelocity;
class ToolAcceleration;
class ToolJerk;
class ToolVelocityNorm;
class ToolAccelerationNorm;
class ToolJerkNorm;
}  // namespace constraint

class GeometricPath;
using GeometricPathPtr = std::shared_ptr<GeometricPath>;  ///< Shared path.

class PiecewisePolyPath;
using PiecewisePolyPathPtr =
    std::shared_ptr<PiecewisePolyPath>;  ///< Shared piecewise polynomial path.

class Parameterizer;
using ParameterizerPtr = std::shared_ptr<Parameterizer>;  ///< Shared trajectory.

class PathParameterizationAlgorithm;
/// Shared algorithm.
using PathParameterizationAlgorithmPtr = std::shared_ptr<PathParameterizationAlgorithm>;

}  // namespace vegam

#endif  // VEGAM_VEGAM_HPP
