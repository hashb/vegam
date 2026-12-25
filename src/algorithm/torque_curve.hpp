// Interpolated joint torques along the path for the JointTorque and JointTorqueRate constraints.
//
// The torques of any motion s(t) along the path are
//   tau = a(s) sdd + b(s) sd^2 + c(s)
// with a = M(q) q', b = M(q) q'' + C(q, q') q' and c = g(q), and their time derivative is
//   d(tau)/dt = a sddd + (a' + 2 b) sd sdd + b' sd^3 + c' sd.
// TorqueCurve calls the inverse dynamics at the gridpoints and at a few positions inside each
// interval, interpolates a, b and c in between and evaluates every other sample from the
// interpolant. It is quadratic for the torques alone. The rate needs derivatives of the interpolant,
// which is then quartic. Each piece is checked against more calls and split where it is not accurate
// enough.
#ifndef VEGAM_SRC_ALGORITHM_TORQUE_CURVE_HPP
#define VEGAM_SRC_ALGORITHM_TORQUE_CURVE_HPP

#include <Eigen/Core>
#include <memory>
#include <vector>
#include <vegam/constraint/joint_acceleration.hpp>
#include <vegam/constraint/joint_jerk.hpp>
#include <vegam/constraint/joint_torque.hpp>
#include <vegam/constraint/joint_torque_rate.hpp>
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

  // d(tau)/dt = a sddd + p sd sdd + q sd^3 + r sd with p = a' + 2 b, q = b' and r = c'.
  struct RateCoefficients {
    Joints a, p, q, r;
    Joints at(value_type sd, value_type sdd, value_type sddd) const {
      return a * sddd + p * (sd * sdd) + q * (sd * sd * sd) + r * sd;
    }
  };

  // Null if the constraints cannot use a curve. It needs a PiecewisePolyPath with at most kMaxDof
  // joints. It covers a JointTorque and a JointTorqueRate if there is exactly one of that type, with
  // constant limits on both sides of zero. A JointTorqueRate with an InverseDynamicsDot also needs
  // the JointTorque, for its inverse dynamics. The constraints and the path have to outlive the
  // curve.
  static std::unique_ptr<TorqueCurve> create(const LinearConstraintPtrs& constraints,
                                             const GeometricPath& path);

  // Moves the curve to a new grid, keeping the intervals that it already has.
  void setGrid(const Vector& grid);
  // Whether the curve can be used. If not, the constraints have to call the inverse dynamics.
  bool ready() const { return m_ready; }
  bool onGrid(const Vector& grid) const {
    return m_ready && grid.size() == m_grid.size() && grid == m_grid;
  }

  // Which constraints the curve covers. setGrid() drops the rate if only the torques are accurate.
  bool hasTorque() const { return m_torque; }
  bool hasRate() const { return m_rate; }
  // Indices of the constraints in the constraint list, or kNone.
  static constexpr std::size_t kNone = static_cast<std::size_t>(-1);
  std::size_t constraintId() const { return m_id; }
  std::size_t rateId() const { return m_rateId; }
  const constraint::JointTorque& constraint() const { return *m_torque; }
  Eigen::Index dof() const { return m_dof; }
  // Torque limits. Unlimited joints have very large ones, to keep the arithmetic finite.
  const Joints& lower() const { return m_lower; }
  const Joints& upper() const { return m_upper; }
  // The same for the torque rate.
  const Joints& rateLower() const { return m_rateLower; }
  const Joints& rateUpper() const { return m_rateUpper; }

  // a, b and c at gridpoint i (b of the interval that starts there).
  const Joints& a(Eigen::Index i) const { return m_nodes[static_cast<std::size_t>(i)].a; }
  const Joints& b(Eigen::Index i) const { return m_nodes[static_cast<std::size_t>(i)].b[kAfter]; }
  const Joints& c(Eigen::Index i) const { return m_nodes[static_cast<std::size_t>(i)].c; }
  // Coefficients and their slopes along the path at distance u from the start of interval k.
  void eval(Eigen::Index k, value_type u, Coefficients& value, Coefficients& slope) const;
  // Limit ratio of each joint at distance u from the start of interval k (dof() values).
  void ratios(Eigen::Index k, value_type u, value_type sd, value_type sdd, value_type* out) const;
  // The same two for the torque rate. Only with hasRate().
  void evalRate(Eigen::Index k, value_type u, RateCoefficients& value,
                RateCoefficients& slope) const;
  void rateRatios(Eigen::Index k, value_type u, value_type sd, value_type sdd, value_type sddd,
                  value_type* out) const;

 private:
  enum Side { kBefore = 0, kAfter = 1 };
  // Values at a path position. b is one-sided, as q'' can jump at the breakpoints of the path.
  struct Node {
    Joints a, b[2], c;
  };
  // Terms of the interpolant, in powers of the distance from the start of its piece.
  static constexpr std::size_t kQuadraticTerms = 3, kQuarticTerms = 5;
  std::size_t termCount() const { return m_rate ? kQuarticTerms : kQuadraticTerms; }

  TorqueCurve() = default;
  void dropTorque();
  void dropRate();
  bool rebuild(const Vector& grid);
  bool addPieces(value_type origin, value_type s0, value_type s1, const Node& n0, const Node& n1,
                 value_type maxX, int splits, const Node* middle = nullptr);
  bool matches(const Coefficients* terms, value_type start, value_type u, value_type sdd,
               value_type x, value_type xScale = 1);
  bool matchesRate(const Coefficients* terms, value_type start, value_type u, value_type h,
                   value_type sdd, value_type x, const Joints& aSize, const Joints& bSize,
                   const Joints& cSize);
  template <class Constraints>
  value_type largestWithin(const Constraints& constraints, value_type s, const Vector& direction);
  Joints torques(const Coefficients* terms, value_type u, value_type sdd, value_type x) const;
  static void rateCoefficients(const Coefficients* terms, value_type u, RateCoefficients& value,
                               RateCoefficients* slope);
  bool evaluateNode(value_type s, value_type hBefore, value_type hAfter, Node& out);
  void evaluatePath(value_type s);
  // The inverse dynamics. False if the torques are not finite or have the wrong size.
  bool call(const Vector& q, const Vector& qd, const Vector& qdd, Joints& out);
  const Coefficients* locate(Eigen::Index k, value_type& u) const;

  const constraint::JointTorque* m_torque = nullptr;
  const constraint::JointTorqueRate* m_rate = nullptr;
  std::size_t m_id = kNone, m_rateId = kNone;
  // The other joint limits, for the motions of the checks.
  std::vector<const constraint::JointVelocity*> m_velocities;
  std::vector<const constraint::JointAcceleration*> m_accelerations;
  std::vector<const constraint::JointJerk*> m_jerks;
  const PiecewisePolyPath* m_path = nullptr;
  Eigen::Index m_dof = 0;
  Joints m_lower, m_upper, m_invLower, m_invUpper, m_range;
  Joints m_rateLower, m_rateUpper, m_invRateLower, m_invRateUpper, m_rateRange;
  bool m_ready = false, m_rejected = false;
  Vector m_grid;
  std::vector<Node> m_nodes;              // at the gridpoints
  std::vector<value_type> m_offsets;      // of each piece from the start of its interval, in order
  std::vector<Coefficients> m_terms;      // termCount() for each piece
  std::vector<std::size_t> m_firstPiece;  // of each interval, then the number of pieces
  Vector m_q, m_dq, m_ddq, m_dddq, m_side, m_zero, m_qd, m_qdd, m_qddd;  // scratch
  Vector m_tau, m_tauDot, m_limitLower, m_limitUpper;                    // scratch
};

}  // namespace detail
}  // namespace vegam

#endif  // VEGAM_SRC_ALGORITHM_TORQUE_CURVE_HPP
