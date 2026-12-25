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

class LimitSteps;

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

  const constraint::ToolVelocityNorm* velocity() const {
    return static_cast<const constraint::ToolVelocityNorm*>(m_norm[kVelocity]);
  }
  const constraint::ToolAccelerationNorm* acceleration() const {
    return static_cast<const constraint::ToolAccelerationNorm*>(m_norm[kAcceleration]);
  }
  const constraint::ToolJerkNorm* jerk() const {
    return static_cast<const constraint::ToolJerkNorm*>(m_norm[kJerk]);
  }
  const constraint::ToolVelocity* velocityBox() const {
    return static_cast<const constraint::ToolVelocity*>(m_box[kVelocity]);
  }
  const constraint::ToolAcceleration* accelerationBox() const {
    return static_cast<const constraint::ToolAcceleration*>(m_box[kAcceleration]);
  }
  const constraint::ToolJerk* jerkBox() const {
    return static_cast<const constraint::ToolJerk*>(m_box[kJerk]);
  }
  const constraint::ComponentwiseConstraint* box(Quantity q) const { return m_box[q]; }
  bool hasVelocity() const { return m_norm[kVelocity] || m_box[kVelocity]; }
  bool hasAcceleration() const { return m_norm[kAcceleration] || m_box[kAcceleration]; }
  bool hasJerk() const { return m_norm[kJerk] || m_box[kJerk]; }
  std::size_t constraintId(Quantity q) const { return m_id[q]; }
  std::size_t boxConstraintId(Quantity q) const { return m_boxId[q]; }
  Eigen::Index components() const { return m_components; }
  value_type normLimitAt(Quantity q, value_type s) const;

  struct BoxLimit {
    V3 lo, hi, invLo, invHi;
  };
  bool hasCachedNorm(Quantity q) const { return !m_normCache[q].empty(); }
  value_type cachedNormLimit(Quantity q, Eigen::Index k) const {
    const auto& v = m_normCache[q];
    return v[v.size() == 1 ? 0 : static_cast<std::size_t>(k)];
  }
  bool hasCachedBox(Quantity q) const { return !m_boxCache[q].empty(); }
  bool hasFastBoxRecip(Quantity q) const { return m_boxFastRecip[q]; }
  const BoxLimit& cachedBoxLimit(Quantity q, Eigen::Index k) const {
    const auto& v = m_boxCache[q];
    return v[v.size() == 1 ? 0 : static_cast<std::size_t>(k)];
  }

  const V3& planeNormal(Eigen::Index k) const { return m_normal[static_cast<std::size_t>(k)]; }
  static NormFaces inscribedPolygon(int sides);
  static const NormFaces& unitPolygon2D();
  static const NormFaces& unitPolyhedron3D();

  const V3& d1(Eigen::Index i) const { return m_nodes[static_cast<std::size_t>(i)].d1; }
  const V3& d2(Eigen::Index i) const { return m_nodes[static_cast<std::size_t>(i)].d2[kAfter]; }
  bool jumpsAt(Eigen::Index i) const {
    const Node& node = m_nodes[static_cast<std::size_t>(i)];
    return node.d2[kBefore] != node.d2[kAfter];
  }

  void eval(Eigen::Index k, value_type u, Point& p) const { evalPiece(locate(k, u), u, p); }
  void evalStart(Eigen::Index k, Point& p) const {
    const Node& n = m_nodes[static_cast<std::size_t>(k)];
    p.d1 = n.d1;
    p.d2 = n.d2[kAfter];
    p.d3 = n.d3[kAfter];
    p.d4.setZero();
  }
  void evalEnd(Eigen::Index k, Point& p) const {
    const Node& n = m_nodes[static_cast<std::size_t>(k) + 1];
    p.d1 = n.d1;
    p.d2 = n.d2[kBefore];
    p.d3 = n.d3[kBefore];
    p.d4.setZero();
  }
  void evalAt(Eigen::Index k, value_type theta, value_type u, Point& p) const {
    if (theta <= 0)
      evalStart(k, p);
    else if (theta >= 1)
      evalEnd(k, p);
    else
      eval(k, u, p);
  }
  void values(Eigen::Index k, value_type u, value_type sd, value_type sdd, value_type sddd, V3& vel,
              V3& acc, V3& jrk) const;
  void valuesAt(const Point& p, value_type sd, value_type sdd, value_type sddd, V3& vel, V3& acc,
                V3& jrk) const {
    const value_type sd2 = sd * sd;
    vel = p.d1 * sd;
    acc = p.d1 * sdd + p.d2 * sd2;
    jrk = p.d1 * sddd + p.d2 * (3 * sd * sdd) + p.d3 * (sd2 * sd);
  }
  void norms(Eigen::Index k, value_type u, value_type sd, value_type sdd, value_type sddd,
             value_type* out) const {
    V3 v, a, j;
    values(k, u, sd, sdd, sddd, v, a, j);
    out[kVelocity] = v.norm();
    out[kAcceleration] = a.norm();
    out[kJerk] = j.norm();
  }

 private:
  friend class ToolCurves;
  struct Probe {
    static constexpr int kMax = 3;
    Vector q[kMax], dq[kMax], zero;
    int count = 0;
  };
  static constexpr std::size_t kCoefs = 6;
  enum Side { kBefore = 0, kAfter = 1 };
  struct Node {
    V3 d1, d2[2], d3[2];
  };
  struct Piece {
    value_type start;
    V3 c[kCoefs];
  };

  bool add(const LinearConstraint& constraint, std::size_t id, const Probe& probe);
  bool usable() const { return hasAcceleration() || (hasVelocity() && !hasJerk()); }
  bool setGrid(const PiecewisePolyPath& path, const Vector& grid, const LimitSteps* steps);
  void updateIntervalLimits(const Vector& grid, const LimitSteps* steps);
  bool addPieces(const PiecewisePolyPath& path, value_type s0, value_type s1, const Node& n0,
                 const Node& n1, int splits);
  bool evaluateNode(const PiecewisePolyPath& path, value_type s, value_type hBefore,
                    value_type hAfter, Node& out);
  bool matches(const PiecewisePolyPath& path, const Piece& piece, value_type start, value_type u,
               value_type h);
  void findPlane(std::size_t k, value_type h);
  bool restsWithoutMotion(const PiecewisePolyPath& path);
  Vector evalRaw(Quantity q, bool isBox, const Vector& pos, const Vector& dq, const Vector& ddq,
                 const Vector& dddq) const;
  bool callVelocity(const Vector& q, const Vector& dq, V3& out);
  bool callAcceleration(const Vector& q, const Vector& dq, const Vector& ddq, V3& out);
  bool callJerk(const Vector& q, const Vector& dq, const Vector& ddq, const Vector& dddq, V3& out);
  bool read(const Vector& v, V3& out);
  value_type limitScaleAt(Quantity quantity, value_type s) const;

  static void evalPiece(const V3* c, value_type u, Point& p, bool needD4 = true) {
    p.d1 = c[0] + u * (c[1] + u * (c[2] + u * (c[3] + u * (c[4] + u * c[5]))));
    p.d2 = c[1] + u * (2 * c[2] + u * (3 * c[3] + u * (4 * c[4] + (5 * u) * c[5])));
    p.d3 = 2 * c[2] + u * (6 * c[3] + u * (12 * c[4] + (20 * u) * c[5]));
    if (needD4) p.d4 = 6 * c[3] + u * (24 * c[4] + (60 * u) * c[5]);
  }

  const V3* locate(Eigen::Index k, value_type& u) const {
    if (m_singlePiece) return m_pieces[static_cast<std::size_t>(k)].c;
    return m_pieces[locateCurvePiece(
                        m_grid, m_firstPiece, m_pieces.size(),
                        [&](std::size_t idx) { return m_pieces[idx].start; }, k, u)]
        .c;
  }

  const LinearConstraint* m_norm[3] = {};
  const constraint::ComponentwiseConstraint* m_box[3] = {};
  std::size_t m_id[3] = {}, m_boxId[3] = {};
  std::vector<Eigen::Index> m_axes;
  bool m_hasAxes = false, m_hasProbe = false, m_ready = false, m_singlePiece = false;
  Eigen::Index m_probeSize = 0, m_components = 0;
  V3 m_probeVel[Probe::kMax] = {V3::Zero(), V3::Zero(), V3::Zero()};
  Vector m_grid;
  std::vector<Node> m_nodes;
  std::vector<Piece> m_pieces;
  std::vector<std::size_t> m_firstPiece;
  std::vector<V3> m_normal;
  std::vector<value_type> m_normCache[3];
  std::vector<BoxLimit> m_boxCache[3];
  bool m_boxFastRecip[3] = {};
  Vector m_q, m_dq, m_ddq, m_dddq, m_side;
};

// The tool curves of a constraint list. Constraints that no ready curve covers have to be
// evaluated through their own functions.
class ToolCurves {
 public:
  static std::unique_ptr<ToolCurves> create(const LinearConstraintPtrs& constraints,
                                            const GeometricPath& path,
                                            const LimitSteps* steps = nullptr);
  void setGrid(const Vector& grid);
  bool onGrid(const Vector& grid) const { return grid.size() == m_grid.size() && grid == m_grid; }

  const std::vector<const ToolCurve*>& ready() const { return m_ready; }
  const ToolCurve* find(std::size_t id) const { return m_bindings[id].curve; }
  std::size_t curveIndex(std::size_t id) const { return m_bindings[id].index; }
  ToolCurve::Quantity quantity(std::size_t id) const { return m_bindings[id].quantity; }
  bool isBox(std::size_t id) const { return m_bindings[id].isBox; }

 private:
  struct Binding {
    const ToolCurve* curve = nullptr;
    std::size_t index = 0;
    ToolCurve::Quantity quantity = ToolCurve::kVelocity;
    bool isBox = false;
  };
  const PiecewisePolyPath* m_path = nullptr;
  const LimitSteps* m_steps = nullptr;
  Vector m_grid;
  std::vector<ToolCurve> m_curves;
  std::vector<const ToolCurve*> m_ready;
  std::vector<Binding> m_bindings;
};

}  // namespace detail
}  // namespace vegam

#endif  // VEGAM_SRC_ALGORITHM_TOOL_CURVE_HPP
