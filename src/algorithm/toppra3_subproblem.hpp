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
  value_type T, Tmid, Tmin;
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

// Two-sided trust-region screening for up to 8 vectorized joints at once:
//   sign * (H + d . dz) <= rhs + r . dz  (sign = +1 for upper, -1 for lower).
template <class Emit>
inline void screenTwoSidedBlock(Eigen::Index count, const Eigen::Array<value_type, 8, 1>& midH,
                                const std::array<Eigen::Array<value_type, 8, 1>, 4>& d,
                                const Eigen::Array<value_type, 8, 1>& limMidHi,
                                const Eigen::Array<value_type, 8, 1>& limMidLo,
                                const std::array<Eigen::Array<value_type, 8, 1>, 4>& rHi,
                                const std::array<Eigen::Array<value_type, 8, 1>, 4>& rLo,
                                const std::array<value_type, 4>& dzHalf, unsigned hiMask,
                                unsigned loMask, Emit&& emit) {
  using Arr = Eigen::Array<value_type, 8, 1>;
  const Arr midHi = midH - limMidHi, midLo = -midH - limMidLo;
  Arr halfHi = Arr::Zero(), halfLo = Arr::Zero();
  for (int w = 0; w < 4; ++w) {
    halfHi += (d[w] - rHi[w]).abs() * dzHalf[w];
    halfLo += (-d[w] - rLo[w]).abs() * dzHalf[w];
  }
  const Arr hiReach = midHi + halfHi, loReach = midLo + halfLo;
  if (!((hiReach > 0) || (loReach > 0)).any()) return;
  for (Eigen::Index j = 0; j < count; ++j) {
    if ((hiMask & (1u << j)) && hiReach[j] > 0) emit(j, 1.0, midHi[j], hiReach[j]);
    if ((loMask & (1u << j)) && loReach[j] > 0) emit(j, -1.0, midLo[j], loReach[j]);
  }
}

}  // namespace algorithm
}  // namespace vegam

#endif  // VEGAM_SRC_ALGORITHM_TOPPRA3_SUBPROBLEM_HPP
