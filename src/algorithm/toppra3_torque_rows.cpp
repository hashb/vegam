// Joint torque limits between the gridpoints in the TOPPRA3 model, from the torque curve. The rows
// of all joints are linearized at the exact position of each sample at once, and most of them are
// dropped because no point of the trust region reaches the limit.
#include "algorithm/toppra3_core.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <limits>

#include "algorithm/toppra3_subproblem.hpp"
#include "algorithm/torque_curve.hpp"
#include "tolerances.hpp"

namespace vegam {
namespace algorithm {

using vegam::detail::TorqueCurve;
using Joints = TorqueCurve::Joints;

const TorqueCurve* Toppra3Core::torqueCurve() const {
  return m_torqueCurve && m_torqueCurve->ready() && hasThirdOrderConstraints() ? m_torqueCurve.get()
                                                                               : nullptr;
}

bool Toppra3Core::onTorqueCurve(std::size_t cid) const {
  const TorqueCurve* curve = torqueCurve();
  return curve && curve->constraintId() == cid;
}

void Toppra3Core::addTorqueRows(Subproblem& sp, Eigen::Index k, const SampleModel& s,
                                const IntervalModel& m) {
  const TorqueCurve& curve = *torqueCurve();
  const value_type u = vegam::detail::insideInterval(s.pos, m.D), sd = s.sd, sdd = s.sdd;
  TorqueCurve::Coefficients f, df;
  curve.eval(k, u, f, df);
  const value_type k0 = limitScale(curve.constraintId(), k),
                   k1 = limitScale(curve.constraintId(), k + 1), slope = (k1 - k0) / m.D,
                   scale = k0 + u * slope, tight = 1 - kFeasibilityTolerance;

  // tau = moving + c, and its derivatives with respect to the interval variables without those
  // of c and of the limits.
  const Joints moving = f.a * sdd + f.b * (sd * sd), along = df.a * sdd + df.b * (sd * sd);
  std::array<Joints, 4> d;
  std::array<value_type, 4> mid, half;  // center and half width of the trust region around zbar
  for (int w = 0; w < 4; ++w) {
    if (sp.fastActive) {
      mid[w] = sp.fastMid[w] - m.zbar[w];
      half[w] = sp.fastHalf[w];
    } else {
      const Eigen::Index col = m_colOf[2 * k + w];
      mid[w] = col < 0 ? 0 : 0.5 * (m_lb[col] + m_ub[col]) - m.zbar[w];
      half[w] = col < 0 ? 0 : 0.5 * (m_ub[col] - m_lb[col]);
    }
    d[w] = f.a * s.dsdd[w] + f.b * (2 * sd * s.dsd[w]) + along * s.ds[w];
  }
  for (const value_type sign : {1.0, -1.0}) {
    // sign * moving <= room, where only a positive headroom is scaled (see tightenedHeadroom).
    const Joints limit = sign > 0 ? curve.upper() : Joints(-curve.lower());
    const Joints headroom = limit - sign * f.c, dHeadroom = -sign * df.c;
    const Joints room = (headroom > 0).select(tight * scale * headroom, headroom);
    const Joints dRoom =
        (headroom > 0).select(tight * (scale * dHeadroom + slope * headroom), dHeadroom);
    const Joints excess = sign * moving - room;
    std::array<Joints, 4> e;
    Joints largest = excess;
    for (int w = 0; w < 4; ++w) {
      e[w] = sign * d[w] - dRoom * s.ds[w];
      largest += e[w] * mid[w] + e[w].abs() * half[w];
    }
    if (!(largest > 0).any()) continue;
    for (Eigen::Index j = 0; j < curve.dof(); ++j) {
      if (!(largest[j] > 0)) continue;
      const value_type rowScale = scale * limit[j];
      value_type rhs = -excess[j];
      if (sp.relaxOthers)
        rhs +=
            std::max({0.0, sp.params.interiorKeep * excess[j], (sp.params.relax - 1) * rowScale});
      std::array<value_type, 4> row;
      for (int w = 0; w < 4; ++w) {
        row[w] = e[w][j];
        rhs += row[w] * m.zbar[w];
      }
      addSubproblemRow(sp, 2 * k, row, rhs, rowScale);
    }
  }
}

value_type Toppra3Core::torqueViolation(Eigen::Index k, value_type pos, value_type sd,
                                        value_type sdd) const {
  const TorqueCurve& curve = *torqueCurve();
  const value_type D = m_deltas[k], u = vegam::detail::insideInterval(pos, D);
  TorqueCurve::Coefficients f, df;
  curve.eval(k, u, f, df);
  const value_type k0 = limitScale(curve.constraintId(), k),
                   k1 = limitScale(curve.constraintId(), k + 1), scale = k0 + u / D * (k1 - k0),
                   tight = 1 - kFeasibilityTolerance;
  const Joints moving = f.a * sdd + f.b * (sd * sd);
  constexpr value_type least = std::numeric_limits<value_type>::min();
  value_type worst = -infty;
  for (const value_type sign : {1.0, -1.0}) {
    const Joints limit = sign > 0 ? curve.upper() : Joints(-curve.lower());
    const Joints headroom = limit - sign * f.c;
    const Joints room = (headroom > 0).select(tight * scale * headroom, headroom);
    worst = std::max(worst, ((sign * moving - room) / (scale * limit).max(least)).maxCoeff());
  }
  return worst;
}

}  // namespace algorithm
}  // namespace vegam
