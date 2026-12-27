// Linearized subproblem model and register-resident box-row screening for TOPPRA3.
#ifndef VEGAM_SRC_ALGORITHM_TOPPRA3_SUBPROBLEM_HPP
#define VEGAM_SRC_ALGORITHM_TOPPRA3_SUBPROBLEM_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include "algorithm/hard_constraint_rows.hpp"
#include "algorithm/toppra3_types.hpp"
#include "tolerances.hpp"

namespace vegam {
namespace algorithm {

struct Toppra3Core::IntervalModel {
  value_type D, v0, v1, a0, a1, vfloor0, vfloor1, T, Tmid, Tmin, c0, dvbar;
  std::array<value_type, 4> g, zbar, dzMid, dzHalf, ddv, scale;
};

struct Toppra3Core::SampleModel {
  const ProfilePoint& point;
  PathDerivatives q;
  bool interior;
  Eigen::Index interiorIdx;
  value_type sd, sdd, Nbar;
  std::array<value_type, 4> dsd, dsdd, dN, ds;
  value_type pos, dsMid, dsHalf;
};

struct Toppra3Core::Subproblem {
  Toppra3Core* core = nullptr;
  const Vector& xbar;
  const Vector& abar;
  SubproblemParams params;
  bool relaxOthers = false;
  Eigen::Index N = 0, ncols = 0;
  detail::HardConstraintRows* hardRows = nullptr;
  bool infeasible = false;
  value_type wj = 0, wa = 0;
  bool fastActive = false;

  value_type value(Eigen::Index g) const { return (g % 2 == 0) ? xbar[g / 2] : abar[g / 2]; }

  static value_type dot4(const std::array<value_type, 4>& a, const std::array<value_type, 4>& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  }

  static value_type absDot4(const std::array<value_type, 4>& a,
                            const std::array<value_type, 4>& b) {
    return std::abs(a[0]) * b[0] + std::abs(a[1]) * b[1] + std::abs(a[2]) * b[2] +
           std::abs(a[3]) * b[3];
  }

  void emitFastNormalized(const std::array<value_type, 4>& s, value_type midSlack,
                          value_type rowScale) {
    int axis;
    value_type maxabs;
    detail::HardConstraintRows::dominantAxis(s, axis, maxabs);
    if (maxabs == 0) {
      if (!core->m_localResolve &&
          midSlack < -detail::kFeasibilitySlack * std::max<value_type>(1.0, rowScale))
        infeasible = true;
      return;
    }
    hardRows->addPreNormalized(s, midSlack, maxabs, 2 * axis + (s[axis] < 0));
  }

  void emitPreScreened(Eigen::Index k, const IntervalModel& m, const std::array<value_type, 4>& row,
                       value_type excess, value_type slack, value_type midSlack,
                       value_type rowScale) {
    if (fastActive) {
      emitFastNormalized(row, midSlack, rowScale);
      return;
    }
    value_type rhs = slack - excess;
    for (int w = 0; w < 4; ++w) rhs += row[w] * m.zbar[w];
    core->addSubproblemRow(*this, 2 * k, row, rhs, rowScale);
  }

  void emitScreened(Eigen::Index k, const IntervalModel& m, const std::array<value_type, 4>& row,
                    value_type excess, value_type slack, value_type rowScale) {
    const value_type midVal = excess + dot4(row, m.dzMid);
    if (fastActive && slack == 0) {
      emitScreenedFast(row, m, midVal, rowScale);
      return;
    }
    const value_type halfVal = absDot4(row, m.dzHalf);
    if (midVal + halfVal <= slack) return;
    emitPreScreened(k, m, row, excess, slack, slack - midVal, rowScale);
  }

  // Screen and emit one side (sign in {+1, -1}) of a 2nd-order box constraint:
  //   sign * H <= room + dRoom * ds, with head = G - sign * C.
  void emitBox2ndSide(Eigen::Index k, const SampleModel& s, const IntervalModel& m, value_type sign,
                      value_type H, const std::array<value_type, 4>& d, value_type midH,
                      value_type halfH, value_type G, value_type C, value_type dC, value_type dG,
                      value_type scale, value_type scaleSlope, value_type tight) {
    const value_type head = G - sign * C;
    const value_type room = head > 0 ? tight * scale * head : head;
    const value_type dHead = dG - sign * dC;
    const value_type dRoom = (dHead != 0 || scaleSlope != 0)
                                 ? (head > 0 ? tight * (scale * dHead + scaleSlope * head) : dHead)
                                 : 0.0;
    const value_type smid = sign * midH, limMid = room + dRoom * s.dsMid;
    if (smid + halfH <= limMid - std::abs(dRoom) * s.dsHalf) return;
    std::array<value_type, 4> row;
    for (int w = 0; w < 4; ++w) row[w] = sign * d[w] - dRoom * s.ds[w];
    const value_type midVal = smid - limMid;
    const value_type halfVal = dRoom == 0 ? halfH : absDot4(row, m.dzHalf);
    if (dRoom != 0 && midVal + halfVal <= 0) return;
    const value_type rowScale = G > 0 ? scale * G : std::max<value_type>(std::abs(scale * G), 1);
    const value_type excess = sign * H - room;
    const value_type slack =
        relaxOthers ? std::max({0.0, params.interiorKeep * excess, (params.relax - 1) * rowScale})
                    : 0.0;
    if (midVal + halfVal <= slack) return;
    emitPreScreened(k, m, row, excess, slack, slack - midVal, rowScale);
  }

  void emitScreenedFast(const std::array<value_type, 4>& row, const IntervalModel& m,
                        value_type midVal, value_type rowScale) {
    const value_type a0 = std::abs(row[0]), a1 = std::abs(row[1]), a2 = std::abs(row[2]),
                     a3 = std::abs(row[3]);
    if (midVal + a0 * m.dzHalf[0] + a1 * m.dzHalf[1] + a2 * m.dzHalf[2] + a3 * m.dzHalf[3] <= 0)
      return;
    const bool p01 = a1 > a0, p23 = a3 > a2;
    const value_type m01 = p01 ? a1 : a0, m23 = p23 ? a3 : a2;
    const int axis = m23 > m01 ? (p23 ? 3 : 2) : (p01 ? 1 : 0);
    const value_type maxabs = m23 > m01 ? m23 : m01;
    if (maxabs == 0) {
      if (!core->m_localResolve &&
          -midVal < -detail::kFeasibilitySlack * std::max<value_type>(1.0, rowScale))
        infeasible = true;
      return;
    }
    hardRows->addPreNormalized(row, -midVal, maxabs, 2 * axis + (row[axis] < 0));
  }

  // Screen and emit one side (sign in {+1, -1}) of a 3rd-order box constraint:
  //   sign * H <= T * (room + dRoom * ds).
  void emitBox3rdSide(Eigen::Index k, const SampleModel& s, const IntervalModel& m, value_type sign,
                      value_type H, const std::array<value_type, 4>& d, value_type midH,
                      value_type room, value_type rowScaleBase, value_type dRoom = 0.0) {
    const bool hasSlope = dRoom != 0;
    const value_type tdRoom = hasSlope ? m.T * dRoom : 0.0;
    const value_type midVal = sign * midH - room * m.Tmid - (hasSlope ? tdRoom * s.dsMid : 0.0);
    std::array<value_type, 4> row;
    if (!hasSlope) {
      for (int w = 0; w < 4; ++w) row[w] = sign * d[w] - room * m.g[w];
    } else {
      for (int w = 0; w < 4; ++w) row[w] = sign * d[w] - room * m.g[w] - tdRoom * s.ds[w];
    }
    if (fastActive) {
      emitScreenedFast(row, m, midVal, std::max(std::abs(room), rowScaleBase) * m.T);
      return;
    }
    const value_type halfVal = absDot4(row, m.dzHalf);
    if (midVal + halfVal <= 0) return;
    emitPreScreened(k, m, row, sign * H - m.T * room, 0.0, -midVal,
                    std::max(std::abs(room), rowScaleBase) * m.T);
  }
};

// Evaluate one side of a box violation consistently across joint, torque, and tool limits.
inline value_type evalBoxSideViolation(value_type signedVal, value_type G, value_type signedStatic,
                                       value_type scale, value_type tight, bool thirdOrder) {
  if (std::isnan(G)) return infty;
  if (std::isinf(G)) return G < 0 ? infty : -infty;
  if (!std::isfinite(signedVal)) return infty;
  const value_type head = G - signedStatic;
  const value_type room = head > 0 ? tight * scale * head : head;
  if (signedVal <= room) return 0;
  const value_type rScale =
      thirdOrder ? (room > 0 ? room : std::max<value_type>(std::abs(G), 1.0))
                 : (G > 0 ? std::max(scale * G, std::numeric_limits<value_type>::min())
                          : std::max<value_type>(std::abs(scale * G), 1.0));
  return (signedVal - room) / rScale;
}

}  // namespace algorithm
}  // namespace vegam

#endif  // VEGAM_SRC_ALGORITHM_TOPPRA3_SUBPROBLEM_HPP
