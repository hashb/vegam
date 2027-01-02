#ifndef VEGAM_GEOMETRIC_PATH_SMOOTHING_HPP
#define VEGAM_GEOMETRIC_PATH_SMOOTHING_HPP

#include <vegam/geometric_path.hpp>
#include <vegam/geometric_path/piecewise_poly_path.hpp>
#include <vegam/vegam.hpp>

namespace vegam {

/// Options of smoothPath().
struct PathSmoothingOptions {
  int samples = 0;               ///< Uniform intervals if no samples given (0 = auto).
  int max_iterations = 100;      ///< Maximum number of projected Newton iterations.
  value_type tolerance = 1e-10;  ///< Convergence tolerance of the solver.
  Vector lower_bound{};          ///< Optional per-joint lower position bounds (empty or size dof).
  Vector upper_bound{};          ///< Optional per-joint upper position bounds (empty or size dof).

  [[nodiscard]] PathSmoothingOptions withSamples(int value) const& {
    PathSmoothingOptions copy(*this);
    copy.samples = value;
    return copy;
  }
  [[nodiscard]] PathSmoothingOptions withSamples(int value) && {
    samples = value;
    return std::move(*this);
  }
  [[nodiscard]] PathSmoothingOptions withMaxIterations(int value) const& {
    PathSmoothingOptions copy(*this);
    copy.max_iterations = value;
    return copy;
  }
  [[nodiscard]] PathSmoothingOptions withMaxIterations(int value) && {
    max_iterations = value;
    return std::move(*this);
  }
  [[nodiscard]] PathSmoothingOptions withTolerance(value_type value) const& {
    PathSmoothingOptions copy(*this);
    copy.tolerance = value;
    return copy;
  }
  [[nodiscard]] PathSmoothingOptions withTolerance(value_type value) && {
    tolerance = value;
    return std::move(*this);
  }
  [[nodiscard]] PathSmoothingOptions withLowerBound(Vector value) const& {
    PathSmoothingOptions copy(*this);
    copy.lower_bound = std::move(value);
    return copy;
  }
  [[nodiscard]] PathSmoothingOptions withLowerBound(Vector value) && {
    lower_bound = std::move(value);
    return std::move(*this);
  }
  [[nodiscard]] PathSmoothingOptions withUpperBound(Vector value) const& {
    PathSmoothingOptions copy(*this);
    copy.upper_bound = std::move(value);
    return copy;
  }
  [[nodiscard]] PathSmoothingOptions withUpperBound(Vector value) && {
    upper_bound = std::move(value);
    return std::move(*this);
  }

  bool operator==(const PathSmoothingOptions& other) const {
    return samples == other.samples && max_iterations == other.max_iterations &&
           tolerance == other.tolerance && lower_bound.size() == other.lower_bound.size() &&
           (lower_bound.size() == 0 || lower_bound == other.lower_bound) &&
           upper_bound.size() == other.upper_bound.size() &&
           (upper_bound.size() == 0 || upper_bound == other.upper_bound);
  }
  bool operator!=(const PathSmoothingOptions& other) const { return !(*this == other); }
};

/// Smooth a vector-space path within a finite, non-negative per-joint deviation tube
/// `tolerance` (`0` holds a joint exact; `inf` is rejected), preserving endpoints, end
/// tangents, and optional position bounds. Degree <= 3 piecewise polynomial inputs with
/// q' or q'' jumps are resampled onto a C2 baseline first.
VEGAM_EXPORT GeometricPathPtr smoothPath(const GeometricPathPtr& path, const Vector& tolerance,
                                         const Vector& samples = Vector(),
                                         const PathSmoothingOptions& options = {});
/// Same tube `tolerance` for every joint.
VEGAM_EXPORT GeometricPathPtr smoothPath(const GeometricPathPtr& path, value_type tolerance,
                                         const Vector& samples = Vector(),
                                         const PathSmoothingOptions& options = {});
/// Overload preserving the PiecewisePolyPath return type (e.g., to call bounds()).
VEGAM_EXPORT PiecewisePolyPathPtr smoothPath(const PiecewisePolyPathPtr& path,
                                             const Vector& tolerance,
                                             const Vector& samples = Vector(),
                                             const PathSmoothingOptions& options = {});
/// Same tube `tolerance` for every joint, preserving PiecewisePolyPathPtr.
VEGAM_EXPORT PiecewisePolyPathPtr smoothPath(const PiecewisePolyPathPtr& path, value_type tolerance,
                                             const Vector& samples = Vector(),
                                             const PathSmoothingOptions& options = {});

}  // namespace vegam

#endif
