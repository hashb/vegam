// Linearized subproblem model and unified 8-wide SIMD box-row screening for TOPPRA3.
#ifndef VEGAM_SRC_ALGORITHM_TOPPRA3_SUBPROBLEM_HPP
#define VEGAM_SRC_ALGORITHM_TOPPRA3_SUBPROBLEM_HPP

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include "algorithm/hard_constraint_rows.hpp"
#include "algorithm/toppra3_types.hpp"
#include "tolerances.hpp"

namespace vegam {
namespace algorithm {

using Arr8 = Eigen::Array<value_type, 8, 1>;

struct Toppra3Core::IntervalModel {
  value_type D, v0, v1, a0, a1, vfloor0, vfloor1, T, Tmid, Tmin, c0, dvbar;
  std::array<value_type, 4> g, zbar, dzMid, dzHalf, ddv;
};

struct Toppra3Core::SampleModel {
  const ProfilePoint& point;
  PathDerivatives q;
  bool interior;
  Eigen::Index interiorIdx;
  value_type sd, sdd, Nbar;
  std::array<value_type, 4> dsd, dsdd, dN, ds;
  value_type pos;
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
  Eigen::Index fastStart = -1;
  bool fastActive = false;
  std::array<value_type, 4> fastScale{};

  value_type value(Eigen::Index g) const { return (g % 2 == 0) ? xbar[g / 2] : abar[g / 2]; }

  void emitFastNormalized(const std::array<value_type, 4>& c, value_type rhs, value_type midSlack) {
    const std::array<value_type, 4> s{c[0] * fastScale[0], c[1] * fastScale[1], c[2] * fastScale[2],
                                      c[3] * fastScale[3]};
    int axis = 0;
    for (int i = 1; i < 4; ++i)
      if (std::abs(s[i]) > std::abs(s[axis])) axis = i;
    const value_type maxabs = std::abs(s[axis]);
    if (maxabs == 0) {
      if (!core->m_localResolve && rhs < -detail::kFeasibilitySlack * std::abs(rhs))
        infeasible = true;
      return;
    }
    const value_type inv = 1.0 / maxabs;
    hardRows->addNormalized(fastStart, {s[0] * inv, s[1] * inv, s[2] * inv, s[3] * inv}, rhs * inv,
                            midSlack * inv, 2 * axis + (s[axis] < 0));
  }

  void emitPreScreened(Eigen::Index k, const std::array<value_type, 4>& row, value_type rhs,
                       value_type midSlack, value_type rowScale) {
    if (fastActive)
      emitFastNormalized(row, rhs, midSlack);
    else
      core->addSubproblemRow(*this, 2 * k, row, rhs, rowScale);
  }

  void emitScreened(Eigen::Index k, const IntervalModel& m, const std::array<value_type, 4>& row,
                    value_type excess, value_type slack, value_type rowScale) {
    value_type midVal = excess, halfVal = 0;
    for (int w = 0; w < 4; ++w) {
      midVal += row[w] * m.dzMid[w];
      halfVal += std::abs(row[w]) * m.dzHalf[w];
    }
    if (midVal + halfVal <= slack) return;
    value_type rhs = slack - excess;
    for (int w = 0; w < 4; ++w) rhs += row[w] * m.zbar[w];
    emitPreScreened(k, row, rhs, slack - midVal, rowScale);
  }

  // Unified 8-wide screening and row emission for 2nd- and 3rd-order two-sided box constraints.
  template <class SlackAndScale>
  void emitBoxBlock(Eigen::Index k, const IntervalModel& m, Eigen::Index count, const Arr8& H,
                    const std::array<Arr8, 4>& d, const Arr8& limHi, const Arr8& limLo,
                    const Arr8& limMidHi, const Arr8& limMidLo, const std::array<Arr8, 4>& rHi,
                    const std::array<Arr8, 4>& rLo, unsigned hiMask, unsigned loMask,
                    SlackAndScale&& slackAndScale) {
    Arr8 midH = H, halfHi = Arr8::Zero(), halfLo = Arr8::Zero();
    for (int w = 0; w < 4; ++w) {
      midH += d[w] * m.dzMid[w];
      halfHi += (d[w] - rHi[w]).abs() * m.dzHalf[w];
      halfLo += (-d[w] - rLo[w]).abs() * m.dzHalf[w];
    }
    const Arr8 midHi = midH - limMidHi, midLo = -midH - limMidLo;
    const Arr8 hiReach = midHi + halfHi, loReach = midLo + halfLo;
    if (!((hiReach > 0) || (loReach > 0)).any()) return;
    auto emit = [&](Eigen::Index j, value_type sign, value_type midVal, value_type reach,
                    value_type lim, const std::array<Arr8, 4>& rSide) {
      const value_type excess = sign * H[j] - lim;
      value_type slack = 0, rowScale = 1;
      slackAndScale(j, sign, excess, slack, rowScale);
      if (reach <= slack) return;
      std::array<value_type, 4> row;
      value_type dot = 0;
      for (int w = 0; w < 4; ++w) {
        const value_type rw = sign * d[w][j] - rSide[w][j];
        row[w] = rw;
        dot += rw * m.zbar[w];
      }
      emitPreScreened(k, row, slack - excess + dot, slack - midVal, rowScale);
    };
    for (Eigen::Index j = 0; j < count; ++j) {
      if ((hiMask & (1u << j)) && hiReach[j] > 0) emit(j, 1.0, midHi[j], hiReach[j], limHi[j], rHi);
      if ((loMask & (1u << j)) && loReach[j] > 0)
        emit(j, -1.0, midLo[j], loReach[j], limLo[j], rLo);
    }
  }

  template <bool HasStatic>
  void emitBox2nd(Eigen::Index k, const SampleModel& s, const IntervalModel& m, Eigen::Index count,
                  const Arr8& A, const Arr8& B, const Arr8& C, const Arr8& dA, const Arr8& dB,
                  const Arr8& dC, const Arr8& hi, const Arr8& lo, unsigned hiMask, unsigned loMask,
                  value_type scale, value_type scaleSlope, value_type tight) {
    if (!(hiMask | loMask)) return;
    const Arr8 moving = A * s.sdd + B * (s.sd * s.sd), along = dA * s.sdd + dB * (s.sd * s.sd);
    std::array<Arr8, 4> d, rUp, rLo;
    for (int w = 0; w < 4; ++w) d[w] = A * s.dsdd[w] + B * (2 * s.sd * s.dsd[w]) + along * s.ds[w];
    const Arr8 headUp = HasStatic ? Arr8(hi - C) : hi, headLo = HasStatic ? Arr8(lo + C) : lo;
    const Arr8 roomUp = (headUp > 0).select(tight * scale * headUp, headUp);
    const Arr8 roomLo = (headLo > 0).select(tight * scale * headLo, headLo);
    const bool vary = HasStatic || scaleSlope != 0;
    Arr8 dRoomUp = Arr8::Zero(), dRoomLo = Arr8::Zero(), limMidUp = roomUp, limMidLo = roomLo;
    if (vary) {
      const Arr8 dU = HasStatic ? Arr8(-dC) : Arr8::Zero(), dL = HasStatic ? dC : Arr8::Zero();
      dRoomUp = (headUp > 0).select(tight * (scale * dU + scaleSlope * headUp), dU);
      dRoomLo = (headLo > 0).select(tight * (scale * dL + scaleSlope * headLo), dL);
    }
    for (int w = 0; w < 4; ++w) {
      rUp[w] = vary ? Arr8(dRoomUp * s.ds[w]) : Arr8::Zero();
      rLo[w] = vary ? Arr8(dRoomLo * s.ds[w]) : Arr8::Zero();
      if (vary) {
        limMidUp += rUp[w] * m.dzMid[w];
        limMidLo += rLo[w] * m.dzMid[w];
      }
    }
    emitBoxBlock(
        k, m, count, moving, d, roomUp, roomLo, limMidUp, limMidLo, rUp, rLo, hiMask, loMask,
        [&](Eigen::Index j, value_type sign, value_type excess, value_type& slack,
            value_type& rowScale) {
          const value_type G = sign > 0 ? hi[j] : lo[j];
          rowScale = G > 0 ? scale * G : std::max<value_type>(std::abs(scale * G), 1);
          slack = relaxOthers
                      ? std::max({0.0, params.interiorKeep * excess, (params.relax - 1) * rowScale})
                      : 0.0;
        });
  }

  void emitBox3rd(Eigen::Index k, const SampleModel& s, const IntervalModel& m, Eigen::Index count,
                  const Arr8& H, const std::array<Arr8, 4>& d, const Arr8& roomHi,
                  const Arr8& roomLo, const Arr8& scHi, const Arr8& scLo, const Arr8* dRoomHi,
                  const Arr8* dRoomLo, unsigned hiMask, unsigned loMask) {
    std::array<Arr8, 4> rHi, rLo;
    Arr8 limMidHi = dRoomHi ? Arr8(m.T * roomHi) : Arr8(roomHi * m.Tmid);
    Arr8 limMidLo = dRoomLo ? Arr8(m.T * roomLo) : Arr8(roomLo * m.Tmid);
    for (int w = 0; w < 4; ++w) {
      rHi[w] =
          dRoomHi ? Arr8(roomHi * m.g[w] + (m.T * s.ds[w]) * (*dRoomHi)) : Arr8(roomHi * m.g[w]);
      rLo[w] =
          dRoomLo ? Arr8(roomLo * m.g[w] + (m.T * s.ds[w]) * (*dRoomLo)) : Arr8(roomLo * m.g[w]);
      if (dRoomHi) limMidHi += rHi[w] * m.dzMid[w];
      if (dRoomLo) limMidLo += rLo[w] * m.dzMid[w];
    }
    emitBoxBlock(
        k, m, count, H, d, m.T * roomHi, m.T * roomLo, limMidHi, limMidLo, rHi, rLo, hiMask, loMask,
        [&](Eigen::Index j, value_type sign, value_type, value_type& slack, value_type& rowScale) {
          slack = 0;
          rowScale =
              std::max(std::abs(sign > 0 ? roomHi[j] : roomLo[j]), sign > 0 ? scHi[j] : scLo[j]) *
              m.T;
        });
  }
};

struct BoxBounds8 {
  Arr8 hi = Arr8::Zero(), lo = Arr8::Zero();
  unsigned hiMask = 0, loMask = 0;
  bool infeasible = false;
  void set(Eigen::Index i, value_type upper, value_type negLower) {
    auto add = [&](value_type v, Arr8& dst, unsigned& mask) {
      if (std::isinf(v)) {
        if (v < 0) infeasible = true;
      } else {
        dst[i] = v;
        mask |= (1u << i);
      }
    };
    add(upper, hi, hiMask);
    add(negLower, lo, loMask);
  }
};

inline value_type evalBox2ndViolation(Eigen::Index count, const Arr8& moving, const Arr8& C,
                                      const BoxBounds8& lim, value_type scale, value_type tight) {
  if (lim.infeasible) return infty;
  value_type worst = -infty;
  constexpr value_type least = std::numeric_limits<value_type>::min();
  for (Eigen::Index j = 0; j < count; ++j)
    for (const value_type sign : {1.0, -1.0}) {
      if (!((sign > 0 ? lim.hiMask : lim.loMask) & (1u << j))) continue;
      const value_type G = sign > 0 ? lim.hi[j] : lim.lo[j], head = G - sign * C[j];
      const value_type room = head > 0 ? tight * scale * head : head;
      const value_type rScale =
          G > 0 ? std::max(scale * G, least) : std::max<value_type>(std::abs(scale * G), 1.0);
      worst = std::max(worst, (sign * moving[j] - room) / rScale);
    }
  return worst;
}

}  // namespace algorithm
}  // namespace vegam

#endif  // VEGAM_SRC_ALGORITHM_TOPPRA3_SUBPROBLEM_HPP
