// Interpolated joint torques along the path for JointTorque and JointTorqueRate:
//   tau       = a(s) sdd + b(s) sd^2 + c(s)
//   d(tau)/dt = a sddd + (a' + 2 b) sd sdd + b' sd^3 + c' sd.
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

#include "algorithm/curve_grid.hpp"

namespace vegam {
namespace detail {

class LimitSteps;

class TorqueCurve {
 public:
  static constexpr int kMaxDof = 8;
  static constexpr std::size_t kTerms = 5;
  static constexpr std::size_t kNone = static_cast<std::size_t>(-1);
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

  static std::unique_ptr<TorqueCurve> create(const LinearConstraintPtrs& constraints,
                                             const GeometricPath& path,
                                             const LimitSteps* steps = nullptr);

  void setGrid(const Vector& grid);
  bool ready() const { return m_ready; }
  bool onGrid(const Vector& grid) const { return m_ready && m_curve.onGrid(grid); }

  bool hasTorque() const { return m_torque; }
  bool hasRate() const { return m_rate; }
  std::size_t constraintId() const { return m_id; }
  std::size_t rateId() const { return m_rateId; }
  const constraint::JointTorque& constraint() const { return *m_torque; }
  Eigen::Index dof() const { return m_dof; }
  const Joints& lower(Eigen::Index k) const { return m_limits.at(k).lower; }
  const Joints& upper(Eigen::Index k) const { return m_limits.at(k).upper; }
  unsigned lowerMask(Eigen::Index k) const { return m_limits.at(k).loMask; }
  unsigned upperMask(Eigen::Index k) const { return m_limits.at(k).hiMask; }
  const Joints& rateLower(Eigen::Index k) const { return m_rateLimits.at(k).lower; }
  const Joints& rateUpper(Eigen::Index k) const { return m_rateLimits.at(k).upper; }
  const Joints& rateInvLower(Eigen::Index k) const { return m_rateLimits.at(k).invLower; }
  const Joints& rateInvUpper(Eigen::Index k) const { return m_rateLimits.at(k).invUpper; }
  unsigned rateLowerMask(Eigen::Index k) const { return m_rateLimits.at(k).loMask; }
  unsigned rateUpperMask(Eigen::Index k) const { return m_rateLimits.at(k).hiMask; }

  const Joints& a(Eigen::Index i) const { return m_nodes[static_cast<std::size_t>(i)].a; }
  const Joints& b(Eigen::Index i) const { return m_nodes[static_cast<std::size_t>(i)].b[kAfter]; }
  const Joints& c(Eigen::Index i) const { return m_nodes[static_cast<std::size_t>(i)].c; }
  const RateCoefficients& rateStart(Eigen::Index k) const {
    return m_rateStart[static_cast<std::size_t>(k)];
  }
  const RateCoefficients& rateEnd(Eigen::Index k) const {
    return m_rateEnd[static_cast<std::size_t>(k)];
  }
  void eval(Eigen::Index k, value_type u, Coefficients& value, Coefficients* slope = nullptr) const;
  void evalRate(Eigen::Index k, value_type u, RateCoefficients& value,
                RateCoefficients* slope = nullptr) const;
  void evalRatios(Eigen::Index k, value_type u, value_type sd, value_type sdd, value_type sddd,
                  value_type* torqueOut, value_type* rateOut) const;
  void rateRatios(Eigen::Index k, value_type u, value_type sd, value_type sdd, value_type sddd,
                  value_type* out) const {
    evalRatios(k, u, sd, sdd, sddd, nullptr, out);
  }

 private:
  enum Side { kBefore = 0, kAfter = 1 };
  struct Node {
    Joints a, b[2], c;
  };
  struct Piece {
    value_type start;
    Coefficients c[kTerms];
  };
  struct Limits {
    Joints lower, upper, invLower, invUpper, range, span;
    unsigned loMask = 0, hiMask = 0;
  };
  struct IntervalLimits {
    std::vector<Limits> each;
    const Limits& at(Eigen::Index k) const {
      return each[each.size() == 1 ? 0 : static_cast<std::size_t>(k)];
    }
  };

  TorqueCurve() = default;
  template <class Constraint>
  static bool limitsAt(const Constraint& constraint, value_type s, Limits& out);
  template <class Constraint>
  bool usable(const Constraint* constraint, std::size_t id, IntervalLimits& limits) const;
  bool rebuild(const Vector& grid);
  bool addPieces(value_type s0, value_type s1, const Node& n0, const Node& n1, value_type maxX,
                 int splits, const Node* middle = nullptr);
  bool matches(const Coefficients* terms, value_type start, value_type u, value_type sdd,
               value_type x, value_type xScale = 1);
  bool matchesRate(const Coefficients* terms, value_type start, value_type u, value_type h,
                   value_type sdd, value_type x, const Joints& aSize, const Joints& bSize,
                   const Joints& cSize);
  template <class Constraints>
  value_type largestWithin(const Constraints& constraints, value_type s, const Vector& direction);
  static void rateCoefficients(const Coefficients* terms, value_type u, RateCoefficients& value,
                               RateCoefficients* slope);
  bool evaluateNode(value_type s, value_type hBefore, value_type hAfter, Node& out);
  bool call(const Vector& q, const Vector& qd, const Vector& qdd, Joints& out);

  const constraint::JointTorque* m_torque = nullptr;
  const constraint::JointTorqueRate* m_rate = nullptr;
  std::size_t m_id = kNone, m_rateId = kNone;
  std::vector<const constraint::JointVelocity*> m_velocities;
  std::vector<const constraint::JointAcceleration*> m_accelerations;
  std::vector<const constraint::JointJerk*> m_jerks;
  const PiecewisePolyPath* m_path = nullptr;
  Eigen::Index m_dof = 0;
  const LimitSteps* m_steps = nullptr;
  IntervalLimits m_limits, m_rateLimits;
  Joints m_range, m_span, m_rateRange;
  bool m_ready = false, m_rejected = false;
  PiecewiseCurve<Piece> m_curve;
  std::vector<Node> m_nodes;
  std::vector<char> m_nodeExact;
  std::vector<RateCoefficients> m_rateStart, m_rateEnd;
  Vector m_q, m_dq, m_ddq, m_dddq, m_side, m_zero, m_qd, m_qdd, m_qddd;
  Vector m_tau, m_tauDot, m_limitLower, m_limitUpper;
};

}  // namespace detail
}  // namespace vegam

#endif  // VEGAM_SRC_ALGORITHM_TORQUE_CURVE_HPP
