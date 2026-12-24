// Interpolated tool motion along the path for the tool norm constraints.
//
// With p(s) the tool position (or, for angular quantities, the integral of the angular velocity)
// at path position s, the tool quantities of any motion s(t) are
//   velocity      p' sd
//   acceleration  p' sdd + p'' sd^2
//   jerk          p' sddd + 3 p'' sd sdd + p''' sd^3.
// ToolCurve calls the kinematics functions of the constraints a few times per grid interval,
// interpolates p' in between and evaluates every other sample from the interpolant. Each piece of
// the interpolant is checked against one more call and split where it is not accurate enough.
#ifndef VEGAM_SRC_ALGORITHM_TOOL_CURVE_HPP
#define VEGAM_SRC_ALGORITHM_TOOL_CURVE_HPP

#include <Eigen/Core>
#include <memory>
#include <vector>
#include <vegam/constraint/tool_acceleration_norm.hpp>
#include <vegam/constraint/tool_jerk_norm.hpp>
#include <vegam/constraint/tool_velocity_norm.hpp>
#include <vegam/geometric_path/piecewise_poly_path.hpp>

namespace vegam {
namespace detail {

// Faces {y : normals * y <= radius} of a polytope inscribed in the unit ball, with vertices at +-e1.
struct NormFaces {
  Eigen::Matrix<value_type, Eigen::Dynamic, 3> normals;
  value_type radius = 1;
};

// The tool speed, acceleration and jerk limits on the same `axes`, as one curve.
class ToolCurve {
 public:
  using V3 = Eigen::Vector3d;
  struct Point {
    V3 d1, d2, d3, d4;  // p', p'', p''', p''''
  };
  enum Quantity { kVelocity = 0, kAcceleration = 1, kJerk = 2 };

  const constraint::ToolVelocityNorm* velocity() const { return m_velocity; }
  const constraint::ToolAccelerationNorm* acceleration() const { return m_acceleration; }
  const constraint::ToolJerkNorm* jerk() const { return m_jerk; }
  // Index of the constraint on `quantity` in the constraint list (only valid if present).
  std::size_t constraintId(Quantity quantity) const { return m_id[quantity]; }

  // Unit normal of the plane that contains the curve in interval k, or zero if there is none.
  const V3& planeNormal(Eigen::Index k) const { return m_normal[static_cast<std::size_t>(k)]; }
  // Polytopes of the acceleration and jerk rows. The coarse ones have fewer faces.
  const NormFaces& accelerationFaces(bool coarse) const;
  const NormFaces& jerkFaces(bool planar, bool coarse) const;

  // p' and p'' at gridpoint i (p'' of the interval that starts there).
  const V3& d1(Eigen::Index i) const { return m_nodes[static_cast<std::size_t>(i)].d1; }
  const V3& d2(Eigen::Index i) const { return m_nodes[static_cast<std::size_t>(i)].d2[kAfter]; }
  // Whether p'' jumps at gridpoint i.
  bool jumpsAt(Eigen::Index i) const {
    const Node& node = m_nodes[static_cast<std::size_t>(i)];
    return node.d2[kBefore] != node.d2[kAfter];
  }

  // Derivatives at distance u from the start of interval k.
  void eval(Eigen::Index k, value_type u, Point& p) const {
    const V3* c = locate(k, u);
    evalPiece(c, u, p);
  }

  // Norms of the tool velocity, acceleration and jerk, indexed by Quantity, at distance u from the
  // start of interval k. Without an acceleration constraint only the velocity is accurate.
  void norms(Eigen::Index k, value_type u, value_type sd, value_type sdd, value_type sddd,
             value_type* out) const;

 private:
  friend class ToolCurves;
  static constexpr std::size_t kCoefs = 6;
  enum Side { kBefore = 0, kAfter = 1 };
  // Values at a path position. p'' and p''' are one-sided, as the path may only be smooth between
  // its breakpoints.
  struct Node {
    V3 d1, d2[2], d3[2];
  };
  // Interpolant of p' from distance `offset` of the start of its interval, in powers of the
  // distance from there.
  struct Piece {
    value_type offset;
    V3 c[kCoefs];
  };

  bool add(const LinearConstraint& constraint, std::size_t id);
  bool usable() const;
  // Moves the curve to a new grid, keeping the intervals that it already has. False if the
  // constraints do not describe one curve.
  bool setGrid(const PiecewisePolyPath& path, const Vector& grid);
  bool addPieces(const PiecewisePolyPath& path, value_type origin, value_type s0, value_type s1,
                 const Node& n0, const Node& n1, int splits);
  bool evaluateNode(const PiecewisePolyPath& path, value_type s, value_type hBefore,
                    value_type hAfter, Node& out);
  bool matches(const PiecewisePolyPath& path, const Piece& piece, value_type start, value_type u,
               value_type h);
  void findPlane(std::size_t k, value_type h);
  bool restsWithoutMotion(const PiecewisePolyPath& path);
  // The kinematics functions. False if they do not all return the same number of components, at
  // most three.
  bool callVelocity(const Vector& q, const Vector& dq, V3& out);
  bool callAcceleration(const Vector& q, const Vector& dq, const Vector& ddq, V3& out);
  bool callJerk(const Vector& q, const Vector& dq, const Vector& ddq, const Vector& dddq, V3& out);
  bool read(const Vector& v, V3& out);

  static void evalPiece(const V3* c, value_type u, Point& p) {
    p.d1 = c[0] + u * (c[1] + u * (c[2] + u * (c[3] + u * (c[4] + u * c[5]))));
    p.d2 = c[1] + u * (2 * c[2] + u * (3 * c[3] + u * (4 * c[4] + (5 * u) * c[5])));
    p.d3 = 2 * c[2] + u * (6 * c[3] + u * (12 * c[4] + (20 * u) * c[5]));
    p.d4 = 6 * c[3] + u * (24 * c[4] + (60 * u) * c[5]);
  }

  // The coefficients of the piece of interval k at distance u, which becomes the distance from the
  // start of the piece.
  const V3* locate(Eigen::Index k, value_type& u) const {
    const std::size_t end = m_firstPiece[static_cast<std::size_t>(k) + 1];
    std::size_t p = m_firstPiece[static_cast<std::size_t>(k)];
    while (p + 1 < end && u >= m_pieces[p + 1].offset) ++p;
    u -= m_pieces[p].offset;
    return m_pieces[p].c;
  }

  const constraint::ToolVelocityNorm* m_velocity = nullptr;
  const constraint::ToolAccelerationNorm* m_acceleration = nullptr;
  const constraint::ToolJerkNorm* m_jerk = nullptr;
  std::size_t m_id[3] = {0, 0, 0};
  NormFaces m_accelerationFaces, m_jerkFaces, m_planarJerkFaces;
  bool m_ready = false;
  Eigen::Index m_components = 0;  // returned by the functions, 0 before the first call
  Vector m_grid;
  std::vector<Node> m_nodes;                // at the gridpoints
  std::vector<Piece> m_pieces;              // in order
  std::vector<std::size_t> m_firstPiece;    // of each interval, then the number of pieces
  std::vector<V3> m_normal;                 // per interval (with a jerk constraint)
  Vector m_q, m_dq, m_ddq, m_dddq, m_side;  // scratch
};

// The tool curves of a constraint list. Constraints that no ready curve covers have to be
// evaluated through their own functions.
class ToolCurves {
 public:
  // Null if no constraint can use a curve. The constraints and the path have to outlive the curves.
  static std::unique_ptr<ToolCurves> create(const LinearConstraintPtrs& constraints,
                                            const GeometricPath& path);
  void setGrid(const Vector& grid);
  bool onGrid(const Vector& grid) const { return grid.size() == m_grid.size() && grid == m_grid; }

  // The ready curves.
  const std::vector<const ToolCurve*>& ready() const { return m_ready; }
  // The ready curve that covers constraint `id`, or null.
  const ToolCurve* find(std::size_t id) const { return m_curveOf[id]; }
  ToolCurve::Quantity quantity(std::size_t id) const { return m_quantityOf[id]; }

 private:
  const PiecewisePolyPath* m_path = nullptr;
  Vector m_grid;
  std::vector<ToolCurve> m_curves;
  std::vector<const ToolCurve*> m_ready, m_curveOf;
  std::vector<ToolCurve::Quantity> m_quantityOf;
};

}  // namespace detail
}  // namespace vegam

#endif  // VEGAM_SRC_ALGORITHM_TOOL_CURVE_HPP
