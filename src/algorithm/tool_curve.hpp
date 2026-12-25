// Interpolated tool motion along the path for the tool norm and componentwise tool constraints.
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
#include <vegam/constraint/tool_acceleration.hpp>
#include <vegam/constraint/tool_acceleration_norm.hpp>
#include <vegam/constraint/tool_jerk.hpp>
#include <vegam/constraint/tool_jerk_norm.hpp>
#include <vegam/constraint/tool_velocity.hpp>
#include <vegam/constraint/tool_velocity_norm.hpp>
#include <vegam/geometric_path/piecewise_poly_path.hpp>

#include "algorithm/curve_grid.hpp"

namespace vegam {
namespace detail {

// Faces {y : normals * y <= radius} of a polytope approximating the unit ball.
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
  const constraint::ToolVelocity* velocityBox() const { return m_velocityBox; }
  const constraint::ToolAcceleration* accelerationBox() const { return m_accelerationBox; }
  const constraint::ToolJerk* jerkBox() const { return m_jerkBox; }
  bool hasVelocity() const { return m_velocity || m_velocityBox; }
  bool hasAcceleration() const { return m_acceleration || m_accelerationBox; }
  bool hasJerk() const { return m_jerk || m_jerkBox; }
  // Index of the norm / box constraint on `quantity` in the constraint list (only valid if
  // present).
  std::size_t constraintId(Quantity quantity) const { return m_id[quantity]; }
  std::size_t boxConstraintId(Quantity quantity) const { return m_boxId[quantity]; }
  Eigen::Index components() const { return m_components; }

  // Unit normal of the plane that contains the curve in interval k, or zero if there is none.
  const V3& planeNormal(Eigen::Index k) const { return m_normal[static_cast<std::size_t>(k)]; }
  // Inscribed regular 2D polygon (for single-pass 2nd-order TOPPRA) and unit-sphere inscribed
  // polytopes with a vertex at +e1 (rotated onto W in TOPPRA3 SLP).
  static NormFaces inscribedPolygon(int sides);
  static const NormFaces& unitPolygon2D();
  static const NormFaces& unitPolyhedron3D();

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

  // Tool velocity, acceleration and jerk vectors at distance u from the start of interval k.
  // Without an acceleration constraint only velocity is accurate.
  void values(Eigen::Index k, value_type u, value_type sd, value_type sdd, value_type sddd, V3& vel,
              V3& acc, V3& jrk) const;
  // Norms of the tool velocity, acceleration and jerk, indexed by Quantity.
  void norms(Eigen::Index k, value_type u, value_type sd, value_type sdd, value_type sddd,
             value_type* out) const;

 private:
  friend class ToolCurves;
  static constexpr std::size_t kCoefs = 6;
  enum Side { kBefore = 0, kAfter = 1 };
  struct Node {
    V3 d1, d2[2], d3[2];
  };
  struct Piece {
    value_type start;
    V3 c[kCoefs];
  };

  bool add(const LinearConstraint& constraint, std::size_t id);
  bool usable() const;
  bool setGrid(const PiecewisePolyPath& path, const Vector& grid);
  bool addPieces(const PiecewisePolyPath& path, value_type s0, value_type s1, const Node& n0,
                 const Node& n1, int splits);
  bool evaluateNode(const PiecewisePolyPath& path, value_type s, value_type hBefore,
                    value_type hAfter, Node& out);
  bool matches(const PiecewisePolyPath& path, const Piece& piece, value_type start, value_type u,
               value_type h);
  void findPlane(std::size_t k, value_type h);
  bool restsWithoutMotion(const PiecewisePolyPath& path);
  bool callVelocity(const Vector& q, const Vector& dq, V3& out);
  bool callAcceleration(const Vector& q, const Vector& dq, const Vector& ddq, V3& out);
  bool callJerk(const Vector& q, const Vector& dq, const Vector& ddq, const Vector& dddq, V3& out);
  bool read(const Vector& v, V3& out);
  value_type limitScaleAt(Quantity quantity, value_type s) const;

  static void evalPiece(const V3* c, value_type u, Point& p) {
    p.d1 = c[0] + u * (c[1] + u * (c[2] + u * (c[3] + u * (c[4] + u * c[5]))));
    p.d2 = c[1] + u * (2 * c[2] + u * (3 * c[3] + u * (4 * c[4] + (5 * u) * c[5])));
    p.d3 = 2 * c[2] + u * (6 * c[3] + u * (12 * c[4] + (20 * u) * c[5]));
    p.d4 = 6 * c[3] + u * (24 * c[4] + (60 * u) * c[5]);
  }

  const V3* locate(Eigen::Index k, value_type& u) const {
    const std::size_t p = locateCurvePiece(
        m_grid, m_firstPiece, m_pieces.size(), [&](std::size_t idx) { return m_pieces[idx].start; },
        k, u);
    return m_pieces[p].c;
  }

  const constraint::ToolVelocityNorm* m_velocity = nullptr;
  const constraint::ToolAccelerationNorm* m_acceleration = nullptr;
  const constraint::ToolJerkNorm* m_jerk = nullptr;
  const constraint::ToolVelocity* m_velocityBox = nullptr;
  const constraint::ToolAcceleration* m_accelerationBox = nullptr;
  const constraint::ToolJerk* m_jerkBox = nullptr;
  std::size_t m_id[3] = {0, 0, 0};
  std::size_t m_boxId[3] = {0, 0, 0};
  std::vector<Eigen::Index> m_axes;
  bool m_hasAxes = false;
  bool m_ready = false;
  Eigen::Index m_components = 0;  // returned by the functions, 0 before the first call
  Vector m_grid;
  std::vector<Node> m_nodes;
  std::vector<Piece> m_pieces;
  std::vector<std::size_t> m_firstPiece;
  std::vector<V3> m_normal;                 // per interval (with a jerk norm constraint)
  Vector m_q, m_dq, m_ddq, m_dddq, m_side;  // scratch
};

// The tool curves of a constraint list. Constraints that no ready curve covers have to be
// evaluated through their own functions.
class ToolCurves {
 public:
  static std::unique_ptr<ToolCurves> create(const LinearConstraintPtrs& constraints,
                                            const GeometricPath& path);
  void setGrid(const Vector& grid);
  bool onGrid(const Vector& grid) const { return grid.size() == m_grid.size() && grid == m_grid; }

  const std::vector<const ToolCurve*>& ready() const { return m_ready; }
  const ToolCurve* find(std::size_t id) const { return m_curveOf[id]; }
  std::size_t curveIndex(std::size_t id) const { return m_curveIdxOf[id]; }
  ToolCurve::Quantity quantity(std::size_t id) const { return m_quantityOf[id]; }
  bool isBox(std::size_t id) const { return m_isBox[id] != 0; }

 private:
  const PiecewisePolyPath* m_path = nullptr;
  Vector m_grid;
  std::vector<ToolCurve> m_curves;
  std::vector<const ToolCurve*> m_ready, m_curveOf;
  std::vector<std::size_t> m_curveIdxOf;
  std::vector<ToolCurve::Quantity> m_quantityOf;
  std::vector<char> m_isBox;
};

}  // namespace detail
}  // namespace vegam

#endif  // VEGAM_SRC_ALGORITHM_TOOL_CURVE_HPP
