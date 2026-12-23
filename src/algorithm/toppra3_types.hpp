#ifndef VEGAM_SRC_ALGORITHM_TOPPRA3_TYPES_HPP
#define VEGAM_SRC_ALGORITHM_TOPPRA3_TYPES_HPP

#include "algorithm/toppra3_core.hpp"
#include "hard_constraint_rows.hpp"

namespace vegam {
namespace algorithm {

// Cubic Hermite basis coefficients at time fraction `theta` of interval duration T:
//   sd   = cv0 v0 + cv1 v1 + T (ca0 a0 + ca1 a1),
//   sdd  = cd dv + cb0 a0 + cb1 a1,
//   sddd = (ce dv + cf0 a0 + cf1 a1) / T,
//   s    = s_k + T (sv0 v0 + sv1 v1) + T^2 (sa0 a0 + sa1 a1).
struct Toppra3Core::ProfilePoint {
  value_type theta;
  value_type cv0, cv1, ca0, ca1, cd, cb0, cb1, ce, cf0, cf1, sv0, sv1, sa0, sa1;
};

// Index 2*k is start of interval k (s_k+), 2*k+1 is end (s_{k+1}-).
struct Toppra3Core::ThirdOrderConstraintParams {
  std::size_t cid;
  Vectors Fa, Fb, Fc, Fe, Fd, G;
};

struct Toppra3Core::VelocityHullEntry {
  value_type w0, w1;
};

struct Toppra3Core::PathDerivatives {
  const Vector &dq, &ddq, &dddq;
};

struct Toppra3Core::ThirdOrderRow {
  value_type Fa, Fb, Fc, Fe;
  value_type dFa, dFb, dFc, dFe;
  value_type R, dR, scale;
};

struct Toppra3Core::SubproblemParams {
  value_type rho = 0.5;
  value_type relax = 1.0;
  value_type aFloor = 0.0;
  value_type interiorKeep = 1.0;
  bool elastic = false;
  value_type lpTolerance = 1e-9;
};

struct Toppra3Core::InteriorConstraintEval {
  std::size_t paramIdx = 0;
  bool directJointAccel = false;
  bool constantF = true;
  std::vector<char> straightScalar;
  Vector straightSddLo, straightSddHi;
  Vectors Fa, Fb, Fc, G;
};

struct Toppra3Core::InteriorCache {
  bool valid = false;
  bool constraintsValid = false;
  bool hasNonDirect = false;
  Vector s;
  Vectors dq, ddq, dddq;
  std::vector<InteriorConstraintEval> evals;
  Vector sScratch;
  std::vector<Eigen::Index> changedIdx;
  Vector sChanged;
  Vectors dqChanged, ddqChanged, dddqChanged;
  Vectors aScratch, bScratch, cScratch, gScratch;
  Matrices FScratch;
  Bounds uScratch, xScratch;
  vegam::algorithm::detail::HardConstraintRows hardRows;
};

// cx * x_k + ca * a_k <= rhs
struct Toppra3Core::KnotRow {
  value_type cx, ca, rhs, scale;
  Eigen::Index k;
};

struct Toppra3Core::ElasticRow {
  Eigen::Index start;
  int width;
  value_type coef[4];
  value_type rhs;
  value_type invRowScale;
  bool alwaysViolated;
};

struct PolyAnalysis {
  std::weak_ptr<const GeometricPath> owner;
  const PiecewisePolyPath* path = nullptr;
  std::vector<value_type> breaks;
  std::vector<value_type> turn;
  std::vector<char> isCurved;
  std::vector<char> isBlend;  // curved segment adjacent to a straight segment
  std::vector<char> hasDerivJump;
  value_type peakDqMax = 0.0;
  value_type refDqMax = 0.0;
  std::vector<value_type> ddqJumpMax;
  std::vector<value_type> dddqJumpMax;
};

}  // namespace algorithm
}  // namespace vegam

#endif  // VEGAM_SRC_ALGORITHM_TOPPRA3_TYPES_HPP
