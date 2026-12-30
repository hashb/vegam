// Interpolated tool motion along the path for tool norm and componentwise tool constraints:
//   vel = p' sd,  acc = p' sdd + p'' sd^2,  jrk = p' sddd + 3 p'' sd sdd + p''' sd^3.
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

struct NormFaces {
  Eigen::Matrix<value_type, Eigen::Dynamic, 3> normals;
  value_type radius = 1;
};

bool isToolConstraint(const LinearConstraint& c) noexcept;

class ToolCurve {
 public:
  using V3 = Eigen::Vector3d;
  struct Point {
    V3 d1, d2, d3;
  };
  enum Quantity { kVelocity = 0, kAcceleration = 1, kJerk = 2 };
  struct BoxLimit {
    V3 lo = V3::Zero(), hi = V3::Zero(), invLo = V3::Zero(), invHi = V3::Zero();
    unsigned hiMask = 0, loMask = 0;
    bool infeasible = false;
    bool fill(const constraint::ComponentwiseConstraint& box, value_type s);
  };

  const constraint::ToolVelocityNorm* velocity() const {
    return static_cast<const constraint::ToolVelocityNorm*>(m_norm[kVelocity]);
  }
  const constraint::ToolAccelerationNorm* acceleration() const {
    return static_cast<const constraint::ToolAccelerationNorm*>(m_norm[kAcceleration]);
  }
  const constraint::ToolJerkNorm* jerk() const {
    return static_cast<const constraint::ToolJerkNorm*>(m_norm[kJerk]);
  }
  const constraint::ComponentwiseConstraint* box(Quantity q) const { return m_box[q]; }
  bool hasVelocity() const { return m_norm[kVelocity] || m_box[kVelocity]; }
  bool hasAcceleration() const { return m_norm[kAcceleration] || m_box[kAcceleration]; }
  bool hasJerk() const { return m_norm[kJerk] || m_box[kJerk]; }
  std::size_t constraintId(Quantity q) const { return m_id[q]; }
  std::size_t boxConstraintId(Quantity q) const { return m_boxId[q]; }
  value_type normLimitAt(Quantity q, value_type s) const;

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

  static NormFaces inscribedPolygon(int sides);

  const V3& d1(Eigen::Index i) const { return m_nodes[static_cast<std::size_t>(i)].d1; }
  const V3& d2(Eigen::Index i) const { return m_nodes[static_cast<std::size_t>(i)].d2[kAfter]; }
  bool jumpsAt(Eigen::Index i) const {
    const Node& n = m_nodes[static_cast<std::size_t>(i)];
    return n.d2[kBefore] != n.d2[kAfter];
  }

  void eval(Eigen::Index k, value_type u, Point& p) const {
    const auto loc = m_curve.locate(k, u);
    evalPiece(loc.piece->c, loc.u, p);
  }
  void evalAt(Eigen::Index k, value_type theta, value_type u, Point& p) const {
    if (theta <= 0 || theta >= 1) {
      const Node& n = m_nodes[static_cast<std::size_t>(k) + (theta >= 1 ? 1u : 0u)];
      const Side side = theta >= 1 ? kBefore : kAfter;
      p = {n.d1, n.d2[side], n.d3[side]};
    } else {
      eval(k, u, p);
    }
  }
  void values(Eigen::Index k, value_type u, value_type sd, value_type sdd, value_type sddd, V3& vel,
              V3& acc, V3& jrk) const {
    Point p;
    const auto loc = m_curve.locate(k, u);
    evalPiece(loc.piece->c, loc.u, p);
    valuesAt(p, sd, sdd, sddd, vel, acc, jrk);
  }
  void valuesBatch(const Eigen::Index* segs, const value_type* s, const value_type* gridpoints,
                   const value_type* sd, const value_type* sdd, const value_type* sddd,
                   std::size_t count, Eigen::Matrix3Xd* velOut, Eigen::Matrix3Xd* accOut,
                   Eigen::Matrix3Xd* jrkOut) const {
    const bool needV = velOut != nullptr, needA = accOut != nullptr, needJ = jrkOut != nullptr;
    if (m_curve.singlePiece) {
      for (std::size_t i = 0; i < count;) {
        const Eigen::Index k = segs[i];
        const Piece& piece = m_curve.pieces[m_curve.firstPiece[static_cast<std::size_t>(k)]];
        const value_type pStart = piece.start;
        const V3* c = piece.c;
        do {
          Point p;
          evalPiece(c, s[i] - pStart, p);
          V3 v, a, j;
          valuesAt(p, sd[i], sdd[i], sddd ? sddd[i] : 0.0, v, a, j);
          const Eigen::Index col = static_cast<Eigen::Index>(i);
          if (needV) velOut->col(col) = v;
          if (needA) accOut->col(col) = a;
          if (needJ) jrkOut->col(col) = j;
          ++i;
        } while (i < count && segs[i] == k);
      }
      return;
    }
    for (std::size_t i = 0; i < count; ++i) {
      const Eigen::Index col = static_cast<Eigen::Index>(i), k = segs[i];
      V3 v, a, j;
      values(k, s[i] - gridpoints[k], sd[i], sdd[i], sddd ? sddd[i] : 0.0, v, a, j);
      if (needV) velOut->col(col) = v;
      if (needA) accOut->col(col) = a;
      if (needJ) jrkOut->col(col) = j;
    }
  }
  static void valuesAt(const Point& p, value_type sd, value_type sdd, value_type sddd, V3& vel,
                       V3& acc, V3& jrk) {
    const value_type sd2 = sd * sd;
    vel = p.d1 * sd;
    acc = p.d1 * sdd + p.d2 * sd2;
    jrk = p.d1 * sddd + p.d2 * (3 * sd * sdd) + p.d3 * (sd2 * sd);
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
  bool usable() const { return hasVelocity() || hasAcceleration() || hasJerk(); }
  bool build(const PiecewisePolyPath& path, const LimitSteps* steps);
  bool setGrid(const PiecewisePolyPath& path, const Vector& grid, const LimitSteps* steps);
  void updateIntervalLimits(const Vector& grid, const LimitSteps* steps);
  bool addPieces(const PiecewisePolyPath& path, value_type s0, value_type s1, const Node& n0,
                 const Node& n1, int splits, std::size_t maxPieces, const V3* midVel = nullptr);
  bool evaluateNode(const PiecewisePolyPath& path, value_type s, value_type hBefore,
                    value_type hAfter, Node& out);
  bool matches(const PiecewisePolyPath& path, const Piece& piece, value_type start, value_type u,
               value_type h, Node* midOut = nullptr, unsigned* midGot = nullptr);
  bool restsWithoutMotion(const PiecewisePolyPath& path);
  Vector evalRaw(Quantity q, bool isBox, const Vector& pos, const Vector& dq, const Vector& ddq,
                 const Vector& dddq) const;
  bool callVel(const Vector& q, const Vector& dq, V3& out);
  bool callAcc(const Vector& q, const Vector& dq, const Vector& ddq, V3& out) {
    return readVec(evalRaw(kAcceleration, !acceleration(), q, dq, ddq, ddq), out);
  }
  bool callAccFromJrk(const Vector& q, const Vector& dq, const Vector& ddq, const Vector& dddq,
                      const V3& jrkVal, V3& out);
  bool callJrk(const Vector& q, const Vector& dq, const Vector& ddq, const Vector& dddq, V3& out) {
    return readVec(evalRaw(kJerk, !jerk(), q, dq, ddq, dddq), out);
  }
  bool readVec(const Vector& v, V3& out);
  value_type limitScaleAt(Quantity quantity, value_type s) const;

  static void evalPiece(const V3* c, value_type u, Point& p) {
    p.d1 = c[0] + u * (c[1] + u * (c[2] + u * (c[3] + u * (c[4] + u * c[5]))));
    p.d2 = c[1] + u * (2 * c[2] + u * (3 * c[3] + u * (4 * c[4] + (5 * u) * c[5])));
    p.d3 = 2 * c[2] + u * (6 * c[3] + u * (12 * c[4] + (20 * u) * c[5]));
  }

  const LinearConstraint* m_norm[3] = {};
  const constraint::ComponentwiseConstraint* m_box[3] = {};
  std::size_t m_id[3] = {}, m_boxId[3] = {};
  std::vector<Eigen::Index> m_axes;
  bool m_hasAxes = false, m_hasProbe = false, m_ready = false, m_built = false, m_rejected = false;
  Eigen::Index m_probeSize = 0, m_components = 0;
  V3 m_probeVel[Probe::kMax] = {V3::Zero(), V3::Zero(), V3::Zero()};
  PiecewiseCurve<Piece> m_curve;
  std::vector<Node> m_nodes;
  std::vector<value_type> m_normCache[3];
  std::vector<BoxLimit> m_boxCache[3];
  bool m_boxFastRecip[3] = {};
  Vector m_q, m_dq, m_ddq, m_dddq, m_side, m_zero, m_qddScratch, m_qdddScratch;
};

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
