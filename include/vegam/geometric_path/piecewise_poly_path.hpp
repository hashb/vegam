// Portions of this file (PiecewisePolyPath and its boundary conditions) are
// derived from toppra (https://github.com/hungpham2511/toppra).
// Copyright (c) 2017 Hung Pham, MIT License; the license text is in the NOTICE
// file at the root of this repository.
// Modified for vegam.

#ifndef VEGAM_GEOMETRIC_PATH_PIECEWISE_POLY_PATH_HPP
#define VEGAM_GEOMETRIC_PATH_PIECEWISE_POLY_PATH_HPP

#include <array>
#include <istream>
#include <ostream>
#include <string>
#include <utility>
#include <vegam/geometric_path.hpp>
#include <vegam/vegam.hpp>

namespace vegam {

/// Cubic spline boundary condition ("not-a-knot", "clamped", "natural", or manual order 1/2).
struct VEGAM_EXPORT BoundaryCond {
  /// Kind of boundary condition.
  enum Type {
    NotAKnot,  ///< Same third derivative on both sides of the second knot (the default).
    Clamped,   ///< Zero first derivative.
    Natural,   ///< Zero second derivative.
    Manual,    ///< Given values of the derivative of `order` 1 or 2.
  };

  BoundaryCond() = default;  ///< Not-a-knot.
  BoundaryCond(Type type_);  ///< A condition of the given type (not Manual).
  /// Manual: the derivative of order `order_` (1 or 2) takes `values_` (size dof).
  BoundaryCond(int order_, const std::vector<value_type> &values_);
  /// Manual: the derivative of order `order_` (1 or 2) takes `values_` (size dof).
  BoundaryCond(int order_, const Vector &values_);
  /// "not-a-knot", "clamped" or "natural".
  BoundaryCond(const std::string &type_);
  /// "not-a-knot", "clamped" or "natural".
  BoundaryCond(const char *type_);

  bool operator==(const BoundaryCond &other) const {
    return type == other.type && order == other.order && values.size() == other.values.size() &&
           (values.size() == 0 || values == other.values);
  }
  bool operator!=(const BoundaryCond &other) const { return !(*this == other); }

  Type type = NotAKnot;  ///< Kind of condition.
  int order = 0;         ///< Order of the derivative given (Manual only).
  Vector values;         ///< Values of that derivative, per joint (Manual only).
};

/// Boundary conditions at the start and at the end of a spline.
using BoundaryCondFull = std::array<BoundaryCond, 2>;

/// Options for PiecewisePolyPath::blendedWaypoints.
struct BlendedWaypointsOptions {
  Vector lower_bound{};  ///< Optional per-joint lower position bounds (empty or size dof).
  Vector upper_bound{};  ///< Optional per-joint upper position bounds (empty or size dof).
  /// Collapse interior collinear corners within this distance (0 keeps all non-duplicates).
  value_type collinear_tolerance = 1e-6;
  /// Collapse consecutive waypoints within this fraction of total path length, capped by the
  /// minimum blend tolerance (0 collapses only within 1e-12 of total path length).
  value_type duplicate_tolerance = 1e-6;

  [[nodiscard]] BlendedWaypointsOptions withLowerBound(Vector value) const & {
    BlendedWaypointsOptions copy(*this);
    copy.lower_bound = std::move(value);
    return copy;
  }
  [[nodiscard]] BlendedWaypointsOptions withLowerBound(Vector value) && {
    lower_bound = std::move(value);
    return std::move(*this);
  }
  [[nodiscard]] BlendedWaypointsOptions withUpperBound(Vector value) const & {
    BlendedWaypointsOptions copy(*this);
    copy.upper_bound = std::move(value);
    return copy;
  }
  [[nodiscard]] BlendedWaypointsOptions withUpperBound(Vector value) && {
    upper_bound = std::move(value);
    return std::move(*this);
  }
  [[nodiscard]] BlendedWaypointsOptions withCollinearTolerance(value_type value) const & {
    BlendedWaypointsOptions copy(*this);
    copy.collinear_tolerance = value;
    return copy;
  }
  [[nodiscard]] BlendedWaypointsOptions withCollinearTolerance(value_type value) && {
    collinear_tolerance = value;
    return std::move(*this);
  }
  [[nodiscard]] BlendedWaypointsOptions withDuplicateTolerance(value_type value) const & {
    BlendedWaypointsOptions copy(*this);
    copy.duplicate_tolerance = value;
    return copy;
  }
  [[nodiscard]] BlendedWaypointsOptions withDuplicateTolerance(value_type value) && {
    duplicate_tolerance = value;
    return std::move(*this);
  }

  bool operator==(const BlendedWaypointsOptions &other) const {
    return collinear_tolerance == other.collinear_tolerance &&
           duplicate_tolerance == other.duplicate_tolerance &&
           lower_bound.size() == other.lower_bound.size() &&
           (lower_bound.size() == 0 || lower_bound == other.lower_bound) &&
           upper_bound.size() == other.upper_bound.size() &&
           (upper_bound.size() == 0 || upper_bound == other.upper_bound);
  }
  bool operator!=(const BlendedWaypointsOptions &other) const { return !(*this == other); }
};

/// Remove consecutive duplicate and near-duplicate waypoints before path construction.
///
/// A waypoint duplicates the start of its run when every joint lies within `tolerance`
/// (scalar or per-joint; non-negative, 0 removes exact repeats only). Each run collapses
/// to its first waypoint, except the final run which keeps the last waypoint to preserve
/// the goal configuration. If `indices` is non-null, it receives the kept indices.
VEGAM_EXPORT Vectors removeDuplicateWaypoints(const Vectors &waypoints, const Vector &tolerance,
                                              std::vector<std::size_t> *indices = nullptr);
/// Same tolerance for every joint.
VEGAM_EXPORT Vectors removeDuplicateWaypoints(const Vectors &waypoints, value_type tolerance = 0,
                                              std::vector<std::size_t> *indices = nullptr);

namespace detail {
struct PathColumns;
/// Indices of the waypoints kept by removeDuplicateWaypoints (columns of `waypoints`).
std::vector<std::size_t> uniqueWaypointIndices(const Eigen::Ref<const Matrix> &waypoints,
                                               const Vector &tolerance);
}  // namespace detail

/// Piecewise polynomial path (scipy PPoly ordering: row `k` is `(s - breakpoints[i])^(deg - k)`).
class VEGAM_EXPORT PiecewisePolyPath : public GeometricPath {
 public:
  /// From the coefficients of each segment (rows in scipy PPoly order, one column per joint)
  /// and the breakpoints (one more than segments, increasing), with optional (possibly
  /// coincident) path positions of the waypoints, returned by waypointPositions().
  PiecewisePolyPath(const Matrices &coefficients, std::vector<value_type> breakpoints,
                    Vector waypointPositions = Vector());

  /// From contiguous segment coefficients (numSegments * (degree + 1) * dof values,
  /// each segment stored column-major with (degree + 1) rows and `dof` columns)
  /// and breakpoints (numSegments + 1, strictly increasing).
  PiecewisePolyPath(std::vector<value_type> flatCoefficients, int degree, int dof,
                    std::vector<value_type> breakpoints);

  /// Derivative of order `order` at `pos`. Positions outside `pathInterval()` clamp to the
  /// nearest endpoint for order 0 and return zero for orders >= 1.
  Vector evalSingle(value_type pos, int order = 0) const override;
  Vectors eval(const Vector &positions, int order = 0) const override;
  void evalInto(value_type pos, int order, Eigen::Ref<Vector> out) const override;
  void evalInto(const Vector &positions, int order, Vectors &out) const override;
  void evalColumns(const Vector &positions, int order, Eigen::Ref<Matrix> out) const override;

  Bound pathInterval() const override;
  /// Write the coefficients, breakpoints, and optional waypoint positions as text, read back by
  /// deserialize(). Restores the stream's locale and precision.
  void serialize(std::ostream &os) const;
  /// Read a path written by serialize() (also accepts legacy output without waypoint positions).
  static PiecewisePolyPathPtr deserialize(std::istream &is);

  /// Largest relative jump of derivative `order` across breakpoints (0 when continuous).
  value_type derivativeJump(int order, value_type *where = nullptr) const;

  /// Exact attained per-joint `(lower, upper)` position range over pathInterval(), computed
  /// analytically per segment (not sampled; each vector has size dof).
  [[nodiscard]] std::pair<Vector, Vector> bounds() const;

  /// Sub-path over [s0, s1] keeping the same parameterization and interior breakpoints.
  PiecewisePolyPathPtr segment(value_type s0, value_type s1) const;

  std::size_t numSegments() const { return m_numSegments; }  ///< Number of polynomial segments.
  /// Coefficients of segment `seg` < numSegments(): (degree + 1) x dof, rows in scipy PPoly
  /// order. A view into the path.
  Eigen::Map<const Matrix> segmentCoefficients(std::size_t seg) const {
    return Eigen::Map<const Matrix>(m_coeffsFlat.data() + seg * m_segStride, m_degree + 1, m_dof);
  }
  /// Path positions of the segment ends (one more than segments).
  const std::vector<value_type> &breakpoints() const { return m_breakpoints; }
  /// Path positions `s` of the input waypoints (populated by cubicSpline, cubicHermiteSpline,
  /// and blendedWaypoints, or passed to the coefficient constructor; empty otherwise).
  const Vector &waypointPositions() const { return m_waypointPositions; }
  int degree() const { return m_degree; }  ///< Polynomial degree of the segments.

  /// C1 cubic Hermite spline through `waypoints` with `derivatives` dq/ds at `pathPositions`.
  static PiecewisePolyPathPtr cubicHermiteSpline(const Vectors &waypoints,
                                                 const Vectors &derivatives,
                                                 const Vector &pathPositions);

  /// Straight-line segments through `waypoints` with C2 corner blends bounded by per-joint
  /// `tolerance` (strictly positive, size 1 for every joint or size dof; `inf` limits blends
  /// by segment lengths only). Parameterized by polyline arc length; waypoint positions are
  /// stored in `waypointPositions()`.
  static PiecewisePolyPathPtr blendedWaypoints(const Vectors &waypoints, const Vector &tolerance,
                                               const BlendedWaypointsOptions &options = {});
  /// Same tolerance for every joint.
  static PiecewisePolyPathPtr blendedWaypoints(const Vectors &waypoints, value_type tolerance,
                                               const BlendedWaypointsOptions &options = {});

  /// C2 cubic spline through `waypoints` at the increasing `pathPositions`, with boundary
  /// conditions at the start and at the end (`{bc, bc}` for the same at both).
  ///
  /// Empty `pathPositions` (the default) gives chord-length path positions normalized to
  /// [0, 1]. Consecutive waypoints closer than 1e-6 of the path length would then get
  /// coincident knots: the spline goes through one of them, and they share a position in
  /// waypointPositions(). Uniform on [0, 1] (a constant path) if all waypoints coincide.
  static PiecewisePolyPathPtr cubicSpline(const Vectors &waypoints,
                                          const Vector &pathPositions = Vector(),
                                          BoundaryCondFull bc = {});

 protected:
  // Matrix-column variants of the path factories (used by the Python bindings).
  friend struct detail::PathColumns;

  void initialize();
  void setWaypointPositions(Vector waypointPositions);
  std::size_t findSegmentIndex(value_type pos) const;
  template <typename F>
  void forEachPosition(const Vector &positions, F &&f) const;
  void evalSegment(std::size_t seg, value_type pos, int order, Eigen::Ref<Vector> out) const;

  std::vector<value_type> m_coeffsFlat;
  std::size_t m_numSegments = 0;
  std::size_t m_segStride = 0;
  std::vector<value_type> m_breakpoints;
  Vector m_waypointPositions;
  int m_degree = 0;
};

}  // namespace vegam

#endif  // VEGAM_GEOMETRIC_PATH_PIECEWISE_POLY_PATH_HPP
