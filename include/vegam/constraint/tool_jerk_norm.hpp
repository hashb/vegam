#ifndef VEGAM_CONSTRAINT_TOOL_JERK_NORM_HPP
#define VEGAM_CONSTRAINT_TOOL_JERK_NORM_HPP

#include <functional>
#include <optional>
#include <vector>
#include <vegam/constraint.hpp>
#include <vegam/constraint/limit_functions.hpp>

namespace vegam {
namespace detail {
class ToolCurves;
}  // namespace detail

namespace constraint {

/// Euclidean norm tool jerk constraint: `|j(q, qd, qdd, qddd)|_2 <= limit(s)` on selected `axes`
/// (requires TOPPRA3). Approximated conservatively by an inscribed 2D/3D polytope with
/// `directions` faces (even, >= 6; see docs/design.md).
class VEGAM_EXPORT ToolJerkNorm : public LinearConstraint {
 public:
  bool isPositionDependent() const override { return static_cast<bool>(m_limitFn); }

  /// Tool quantity as a function of the joint state.
  using Kinematics = std::function<Vector(const Vector& q, const Vector& qd, const Vector& qdd,
                                          const Vector& qddd)>;
  /// Indices of the selected tool components.
  using Axes = std::vector<Eigen::Index>;

  /// Constant `limit`.
  ToolJerkNorm(Kinematics toolJerk, value_type limit, Axes axes = Axes(), int directions = 32);
  /// Limit `limitFn(s)` that varies with the path position s (see also scaledLimit()).
  ToolJerkNorm(Kinematics toolJerk, ScalarLimitFn limitFn, Axes axes = Axes(), int directions = 32);
  /// Limit at path position s.
  value_type limitAt(value_type s) const;

  int order() const override { return 3; }
  Eigen::Index nbThirdOrderRows() const override { return m_directions; }

  /// Constant limit (unset when it varies with s).
  std::optional<value_type> limit() const {
    if (m_limitFn) return std::nullopt;
    return m_limit;
  }
  /// Selected components (empty = all).
  const Axes& axes() const { return m_axes; }
  /// Number of faces of the polytope approximating the norm ball.
  int directions() const { return m_directions; }

  /// The tool jerk function at (q, qd, qdd, qddd).
  Vector toolJerk(const Vector& q, const Vector& qd, const Vector& qdd, const Vector& qddd) const;

  void computeThirdOrderParams(value_type s, const Vector& q, const Vector& dq, const Vector& ddq,
                               const Vector& dddq, Vector& Fa, Vector& Fb, Vector& Fc, Vector& Fe,
                               Vector& Fd, Vector& G) const override;

  void computeThirdOrderIntervalParams(const GeometricPath& path, const Vector& gridpoints,
                                       const Vectors& q, const Vectors& dq, const Vectors& ddq,
                                       const Vectors& dddqStart, const Vectors& dddqEnd,
                                       Vectors& Fa, Vectors& Fb, Vectors& Fc, Vectors& Fe,
                                       Vectors& Fd, Vectors& G) const override;

  using LinearConstraint::limitRatios;
  void limitRatios(const Eigen::Ref<const Vector>& s, const Eigen::Ref<const Matrix>& q,
                   const Eigen::Ref<const Matrix>& qd, const Eigen::Ref<const Matrix>& qdd,
                   const Eigen::Ref<const Matrix>& qddd, Matrix& ratios) const override;

  std::ostream& print(std::ostream& os) const override;

 protected:
  void computeParamsImpl(const GeometricPath&, const Vector&, Vectors&, Vectors&, Vectors&,
                         Matrices&, Vectors&, Bounds&, Bounds&) const override {}

  Kinematics m_toolJerk;
  value_type m_limit;
  ScalarLimitFn m_limitFn;
  Axes m_axes;
  int m_directions;
  // Precomputed 3D inscribed polyhedron: K unit normals (K x 3) and face
  // distance `m_rho3D` such that {y : m_normals3D * y <= m_rho3D} is inscribed
  // in the unit sphere with vertices at (+1, 0, 0) and (-1, 0, 0).
  Matrix m_normals3D;
  value_type m_rho3D = 1;

 private:
  friend class vegam::detail::ToolCurves;  // The solvers share the polyhedron.
};

}  // namespace constraint
}  // namespace vegam

#endif
