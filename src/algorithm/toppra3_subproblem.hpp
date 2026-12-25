// The linearized model of one subproblem (toppra3_model.cpp, toppra3_tool_rows.cpp).
#ifndef VEGAM_SRC_ALGORITHM_TOPPRA3_SUBPROBLEM_HPP
#define VEGAM_SRC_ALGORITHM_TOPPRA3_SUBPROBLEM_HPP

#include <Eigen/Core>
#include <array>
#include <cmath>

#include "algorithm/hard_constraint_rows.hpp"
#include "algorithm/toppra3_types.hpp"
#include "tolerances.hpp"

namespace vegam {
namespace algorithm {

struct Toppra3Core::Subproblem {
  const Vector& xbar;
  const Vector& abar;
  SubproblemParams params;
  bool relaxOthers = false;
  Eigen::Index N = 0, ncols = 0;
  detail::HardConstraintRows* hardRows = nullptr;
  bool infeasible = false;
  value_type wj = 0, wa = 0;
  Eigen::Index fastStart = -1;
  bool fastActive = false;
  std::array<value_type, 4> fastScale{};

  value_type value(Eigen::Index g) const { return (g % 2 == 0) ? xbar[g / 2] : abar[g / 2]; }

  // Normalize and insert an already-screened 4-column row `c . z <= rhs` with box-center slack
  // `midSlack = rhs - c . mid`.
  void emitFastNormalized(const std::array<value_type, 4>& c, value_type rhs, value_type midSlack,
                          bool localResolve) {
    const std::array<value_type, 4> s{c[0] * fastScale[0], c[1] * fastScale[1], c[2] * fastScale[2],
                                      c[3] * fastScale[3]};
    int axis = 0;
    for (int i = 1; i < 4; ++i)
      if (std::abs(s[i]) > std::abs(s[axis])) axis = i;
    const value_type maxabs = std::abs(s[axis]);
    if (maxabs == 0) {
      if (!localResolve && rhs < -detail::kFeasibilitySlack * std::abs(rhs)) infeasible = true;
      return;
    }
    const value_type inv = 1.0 / maxabs;
    hardRows->addNormalized(fastStart, {s[0] * inv, s[1] * inv, s[2] * inv, s[3] * inv}, rhs * inv,
                            midSlack * inv, 2 * axis + (s[axis] < 0));
  }
};

struct Toppra3Core::IntervalModel {
  value_type D;
  value_type v0, v1;
  value_type a0, a1;
  value_type vfloor0, vfloor1;
  value_type T;
  std::array<value_type, 4> g, zbar, dzMid, dzHalf;
  value_type c0;
  value_type dvbar;
  std::array<value_type, 4> ddv;
};

inline void Toppra3Core::emitPreScreenedRow(Subproblem& sp, Eigen::Index k,
                                            const std::array<value_type, 4>& row, value_type rhs,
                                            value_type midSlack, value_type rowScale) {
  if (sp.fastActive)
    sp.emitFastNormalized(row, rhs, midSlack, m_localResolve);
  else
    addSubproblemRow(sp, 2 * k, row, rhs, rowScale);
}

inline void Toppra3Core::emitScreenedRow(Subproblem& sp, Eigen::Index k, const IntervalModel& m,
                                         const std::array<value_type, 4>& row, value_type excess,
                                         value_type slack, value_type rowScale) {
  const value_type midVal = excess + row[0] * m.dzMid[0] + row[1] * m.dzMid[1] +
                            row[2] * m.dzMid[2] + row[3] * m.dzMid[3];
  const value_type halfVal = std::abs(row[0]) * m.dzHalf[0] + std::abs(row[1]) * m.dzHalf[1] +
                             std::abs(row[2]) * m.dzHalf[2] + std::abs(row[3]) * m.dzHalf[3];
  if (midVal + halfVal <= slack) return;
  const value_type rhs = slack - excess + row[0] * m.zbar[0] + row[1] * m.zbar[1] +
                         row[2] * m.zbar[2] + row[3] * m.zbar[3];
  emitPreScreenedRow(sp, k, row, rhs, slack - midVal, rowScale);
}

struct Toppra3Core::SampleModel {
  const ProfilePoint& point;
  PathDerivatives q;
  bool interior;
  Eigen::Index interiorIdx;
  value_type sd, sdd, Nbar;
  std::array<value_type, 4> dsd, dsdd, dN, ds;
  value_type pos;
};

// |W + M dz| <= R + g . dz in the interval variables dz = z - zbar. The rows of `frame` are the axes
// of the polytope. `keep` > 0 allows that share of the current violation of each face.
struct Toppra3Core::NormRow {
  Eigen::Vector3d W;
  std::array<Eigen::Vector3d, 4> M;
  value_type R = 0;
  std::array<value_type, 4> g{};
  Eigen::Matrix3d frame;
  value_type keep = 0;
};

}  // namespace algorithm
}  // namespace vegam

#endif  // VEGAM_SRC_ALGORITHM_TOPPRA3_SUBPROBLEM_HPP
