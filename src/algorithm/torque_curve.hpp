// Interpolated joint torques along the path for the JointTorque constraint.
//
// The torques of any motion s(t) along the path are
//   tau = a(s) sdd + b(s) sd^2 + c(s)
// with a = M(q) q', b = M(q) q'' + C(q, q') q' and c = g(q). TorqueCurve calls the inverse dynamics
// at the gridpoints and once more inside each interval, interpolates a, b and c in between and
// evaluates every other sample from the interpolant. Each piece of the interpolant is checked
// against one more call and split where it is not accurate enough.
#ifndef VEGAM_SRC_ALGORITHM_TORQUE_CURVE_HPP
#define VEGAM_SRC_ALGORITHM_TORQUE_CURVE_HPP

#include <Eigen/Core>
#include <memory>
#include <vector>
#include <vegam/constraint/joint_torque.hpp>
#include <vegam/constraint/joint_velocity.hpp>
#include <vegam/geometric_path/piecewise_poly_path.hpp>

namespace vegam {
namespace detail {

class TorqueCurve {
 public:
  static constexpr int kMaxDof = 8;
  // One value per joint, padded with zeros to a fixed size that the compiler vectorizes.
  using Joints = Eigen::Array<value_type, kMaxDof, 1>;
  struct Coefficients {
    Joints a, b, c;
  };

  // Null if the constraints cannot use a curve: it needs exactly one JointTorque, with constant
  // limits on both sides of zero and at most kMaxDof joints, and a PiecewisePolyPath. The
  // constraints and the path have to outlive the curve.
  static std::unique_ptr<TorqueCurve> create(const LinearConstraintPtrs& constraints,
                                             const GeometricPath& path);

  // Moves the curve to a new grid, keeping the intervals that it already has.
  void setGrid(const Vector& grid);
  // Whether the curve can be used. If not, the constraint has to call the inverse dynamics.
  bool ready() const { return m_ready; }
  bool onGrid(const Vector& grid) const {
    return m_ready && grid.size() == m_grid.size() && grid == m_grid;
  }

  const constraint::JointTorque& constraint() const { return *m_torque; }
  // Index of the constraint in the constraint list.
  std::size_t constraintId() const { return m_id; }
  Eigen::Index dof() const { return m_dof; }
  // Torque limits. Unlimited joints have very large ones, to keep the arithmetic finite.
  const Joints& lower() const { return m_lower; }
  const Joints& upper() const { return m_upper; }

  // a, b and c at gridpoint i (b of the interval that starts there).
  const Joints& a(Eigen::Index i) const { return m_nodes[static_cast<std::size_t>(i)].a; }
  const Joints& b(Eigen::Index i) const { return m_nodes[static_cast<std::size_t>(i)].b[kAfter]; }
  const Joints& c(Eigen::Index i) const { return m_nodes[static_cast<std::size_t>(i)].c; }
  // Coefficients and their slopes along the path at distance u from the start of interval k.
  void eval(Eigen::Index k, value_type u, Coefficients& value, Coefficients& slope) const;
  // Limit ratio of each joint at distance u from the start of interval k (dof() values).
  void ratios(Eigen::Index k, value_type u, value_type sd, value_type sdd, value_type* out) const;

 private:
  enum Side { kBefore = 0, kAfter = 1 };
  // Values at a path position. b is one-sided, as q'' can jump at the breakpoints of the path.
  struct Node {
    Joints a, b[2], c;
  };
  // Interpolant from distance `offset` of the start of its interval, in powers of the distance
  // from there.
  struct Piece {
    value_type offset;
    Coefficients k[3];
  };

  TorqueCurve() = default;
  bool rebuild(const Vector& grid);
  bool addPieces(value_type origin, value_type s0, value_type s1, const Node& n0, const Node& n1,
                 value_type maxX, int splits);
  bool matches(const Piece& piece, value_type start, value_type u, value_type sdd, value_type x);
  bool evaluateNode(value_type s, value_type hBefore, value_type hAfter, Node& out);
  void evaluatePath(value_type s);
  // The inverse dynamics. False if the torques are not finite or have the wrong size.
  bool call(const Vector& q, const Vector& qd, const Vector& qdd, Joints& out);
  const Piece& locate(Eigen::Index k, value_type& u) const;

  const constraint::JointTorque* m_torque = nullptr;
  std::vector<const constraint::JointVelocity*> m_velocities;
  const PiecewisePolyPath* m_path = nullptr;
  std::size_t m_id = 0;
  Eigen::Index m_dof = 0;
  Joints m_lower, m_upper, m_invLower, m_invUpper;
  bool m_ready = false, m_rejected = false;
  Vector m_grid;
  std::vector<Node> m_nodes;              // at the gridpoints
  std::vector<Piece> m_pieces;            // in order
  std::vector<std::size_t> m_firstPiece;  // of each interval, then the number of pieces
  Vector m_q, m_dq, m_ddq, m_side, m_zero, m_qd, m_qdd;  // scratch
  Vector m_tau, m_velocityLower, m_velocityUpper;        // scratch
};

}  // namespace detail
}  // namespace vegam

#endif  // VEGAM_SRC_ALGORITHM_TORQUE_CURVE_HPP
