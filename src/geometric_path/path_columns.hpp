#ifndef VEGAM_SRC_GEOMETRIC_PATH_PATH_COLUMNS_HPP
#define VEGAM_SRC_GEOMETRIC_PATH_PATH_COLUMNS_HPP

#include <vegam/geometric_path/piecewise_poly_path.hpp>

namespace vegam {
namespace detail {

/// The PiecewisePolyPath factories on waypoints stored as the columns of a matrix (for the
/// language bindings, which pass arrays).
struct PathColumns {
  /// PiecewisePolyPath::cubicSpline with explicit path positions.
  static PiecewisePolyPathPtr cubicSpline(const Eigen::Ref<const Matrix> &waypoints,
                                          const Eigen::Ref<const Vector> &pathPositions,
                                          BoundaryCondFull bc);
  /// PiecewisePolyPath::cubicSpline with chord-length path positions.
  static PiecewisePolyPathPtr cubicSpline(const Eigen::Ref<const Matrix> &waypoints,
                                          BoundaryCondFull bc);
  static PiecewisePolyPathPtr blendedWaypoints(const Eigen::Ref<const Matrix> &waypoints,
                                               const Vector &tolerance,
                                               const BlendedWaypointsOptions &options);
};

/// Copies of the segment coefficients of `path` (PiecewisePolyPath::segmentCoefficients).
Matrices segmentMatrices(const PiecewisePolyPath &path);

}  // namespace detail
}  // namespace vegam

#endif  // VEGAM_SRC_GEOMETRIC_PATH_PATH_COLUMNS_HPP
