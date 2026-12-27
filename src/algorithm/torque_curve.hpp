// Interpolated joint torques along the path for JointTorque and JointTorqueRate:
//   tau       = a(s) sdd + b(s) sd^2 + c(s)
//   d(tau)/dt = a sddd + (a' + 2 b) sd sdd + b' sd^3 + c' sd.
#ifndef VEGAM_SRC_ALGORITHM_TORQUE_CURVE_HPP
#define VEGAM_SRC_ALGORITHM_TORQUE_CURVE_HPP

#include <Eigen/Core>
#include <algorithm>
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
  static constexpr int kBlockSize = 8;
  static constexpr std::size_t kTerms = 5;
  static constexpr std::size_t kNone = static_cast<std::size_t>(-1);
  using Joints = Eigen::Array<value_type, kBlockSize, 1>;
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
  struct LimitBlock {
    Joints lower, upper, invLower, invUpper, range, span;
    unsigned loMask = 0, hiMask = 0;
  };
  struct PieceBlock {
    Coefficients c[kTerms];
  };
  struct Piece {
    value_type start = 0;
    std::size_t blockOffset = 0;
  };
  using Location = PiecewiseCurve<Piece>::Located;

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
  std::size_t numBlocks() const { return m_blocks; }
  Eigen::Index blockCount(std::size_t blk) const {
    return std::min<Eigen::Index>(kBlockSize, m_dof - static_cast<Eigen::Index>(blk) * kBlockSize);
  }
  const LimitBlock& limits(Eigen::Index k, std::size_t blk = 0) const {
    return m_limits.at(k, blk);
  }
  const LimitBlock& rateLimits(Eigen::Index k, std::size_t blk = 0) const {
    return m_rateLimits.at(k, blk);
  }

  const Joints& a(Eigen::Index i, std::size_t blk = 0) const {
    return m_nodes[static_cast<std::size_t>(i) * m_blocks + blk].a;
  }
  const Joints& b(Eigen::Index i, std::size_t blk = 0) const {
    return m_nodes[static_cast<std::size_t>(i) * m_blocks + blk].b[kAfter];
  }
  const Joints& c(Eigen::Index i, std::size_t blk = 0) const {
    return m_nodes[static_cast<std::size_t>(i) * m_blocks + blk].c;
  }
  const RateCoefficients& rateStart(Eigen::Index k, std::size_t blk = 0) const {
    return m_rateStart[static_cast<std::size_t>(k) * m_blocks + blk];
  }
  const RateCoefficients& rateEnd(Eigen::Index k, std::size_t blk = 0) const {
    return m_rateEnd[static_cast<std::size_t>(k) * m_blocks + blk];
  }
  Location locate(Eigen::Index k, value_type u) const { return m_curve.locate(k, u); }
  void evalBlock(Location loc, std::size_t blk, Coefficients* value, Coefficients* slope,
                 RateCoefficients* rate = nullptr, RateCoefficients* rateSlope = nullptr) const {
    evalTerms(pieceTerms(*loc.piece, blk), loc.u, value, slope, rate, rateSlope);
  }
  void evalRatios(Eigen::Index k, value_type u, value_type sd, value_type sdd, value_type sddd,
                  value_type* torqueOut, value_type* rateOut) const;
  void evalRatiosBatch(const Eigen::Index* segs, const value_type* s, const value_type* gridpoints,
                       const value_type* sd, const value_type* sdd, const value_type* sddd,
                       std::size_t count, value_type* torqueOut, value_type* rateOut) const;

 private:
  enum Side { kBefore = 0, kAfter = 1 };
  struct NodeBlock {
    Joints a, b[2], c;
  };
  using Node = std::vector<NodeBlock>;
  struct IntervalLimits {
    std::vector<LimitBlock> each;
    std::size_t blocks = 1;
    std::size_t base(Eigen::Index k) const {
      return each.size() == blocks ? 0 : static_cast<std::size_t>(k) * blocks;
    }
    const LimitBlock& at(Eigen::Index k, std::size_t blk) const { return each[base(k) + blk]; }
  };

  TorqueCurve() = default;
  const Coefficients* pieceTerms(const Piece& p, std::size_t blk) const {
    return m_pieceBlocks[p.blockOffset + blk].c;
  }
  template <class Constraint>
  bool limitsAt(const Constraint& constraint, value_type s, LimitBlock* out) const;
  template <class Constraint>
  bool usable(const Constraint* constraint, std::size_t id, IntervalLimits& limits) const;
  bool build();
  void mapToGrid(const Vector& grid);
  bool addPieces(value_type s0, value_type s1, const Node& n0, const Node& n1, value_type maxX,
                 int splits, std::size_t maxPieces, const Node* middle = nullptr);
  bool matches(const Piece& piece, value_type start, value_type u, value_type sdd, value_type x,
               value_type xScale = 1);
  bool matchesRate(const Piece& piece, value_type start, value_type u, value_type h, value_type sdd,
                   value_type x);
  template <class Constraints>
  value_type largestWithin(const Constraints& constraints, value_type s, const Vector& direction);
  static void evalField(const Coefficients* t, value_type u, Joints Coefficients::*x, Joints* val,
                        Joints* d1 = nullptr, Joints* d2 = nullptr) {
    const auto &k0 = t[0].*x, &k1 = t[1].*x, &k2 = t[2].*x, &k3 = t[3].*x, &k4 = t[4].*x;
    if (val) *val = k0 + u * (k1 + u * (k2 + u * (k3 + u * k4)));
    if (d1) *d1 = k1 + u * (2 * k2 + u * (3 * k3 + (4 * u) * k4));
    if (d2) *d2 = 2 * k2 + u * (6 * k3 + (12 * u) * k4);
  }
  static void evalTerms(const Coefficients* terms, value_type u, Coefficients* value,
                        Coefficients* slope, RateCoefficients* rate, RateCoefficients* rateSlope) {
    Joints a, da, dda, b, db, c, dc;
    evalField(terms, u, &Coefficients::a, (value || rate) ? &a : nullptr,
              (slope || rate || rateSlope) ? &da : nullptr, rateSlope ? &dda : nullptr);
    evalField(terms, u, &Coefficients::b, (value || rate) ? &b : nullptr,
              (slope || rate || rateSlope) ? &db : nullptr, rateSlope ? &rateSlope->q : nullptr);
    evalField(terms, u, &Coefficients::c, value ? &c : nullptr,
              (slope || rate || rateSlope) ? &dc : nullptr, rateSlope ? &rateSlope->r : nullptr);
    if (value) *value = {a, b, c};
    if (slope) *slope = {da, db, dc};
    if (rate) *rate = {a, da + 2 * b, db, dc};
    if (rateSlope) {
      rateSlope->a = da;
      rateSlope->p = dda + 2 * db;
    }
  }
  bool evalTau(const Vector& q, const Vector& qd, const Vector& qdd);
  bool evaluateNode(value_type s, value_type hBefore, value_type hAfter, Node& out);

  const constraint::JointTorque* m_torque = nullptr;
  const constraint::JointTorqueRate* m_rate = nullptr;
  std::size_t m_id = kNone, m_rateId = kNone, m_blocks = 0;
  std::vector<const constraint::JointVelocity*> m_velocities;
  std::vector<const constraint::JointAcceleration*> m_accelerations;
  std::vector<const constraint::JointJerk*> m_jerks;
  const PiecewisePolyPath* m_path = nullptr;
  Eigen::Index m_dof = 0;
  const LimitSteps* m_steps = nullptr;
  IntervalLimits m_limits, m_rateLimits;
  std::vector<Joints> m_range, m_span, m_rateRange;
  std::vector<Coefficients> m_coefSize;
  std::vector<RateCoefficients> m_rateEvalBuf;
  bool m_ready = false, m_built = false, m_rejected = false;
  PiecewiseCurve<Piece> m_curve;
  std::vector<PieceBlock> m_pieceBlocks;
  std::vector<NodeBlock> m_nodes;
  std::vector<RateCoefficients> m_rateStart, m_rateEnd;
  Vector m_q, m_dq, m_ddq, m_dddq, m_side, m_zero, m_qd, m_qdd, m_qddd, m_tau, m_tauDot;
  mutable Vector m_limitLower, m_limitUpper;
};

}  // namespace detail
}  // namespace vegam

#endif  // VEGAM_SRC_ALGORITHM_TORQUE_CURVE_HPP
