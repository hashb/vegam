// Joint torque limits between the gridpoints and torque rate limits in the TOPPRA3 model, from the
// torque curve. The rows of all joints are linearized at the exact position of each sample at once,
// and most of them are dropped because no point of the trust region reaches the limit.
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
  return curve && curve->hasTorque() && curve->constraintId() == cid;
}

bool Toppra3Core::onTorqueRate(std::size_t cid) const {
  const TorqueCurve* curve = torqueCurve();
  return curve && curve->hasRate() && curve->rateId() == cid;
}

void Toppra3Core::addTorqueRows(Subproblem& sp, Eigen::Index k, const SampleModel& s,
                                const IntervalModel& m) {
  const TorqueCurve& curve = *torqueCurve();
  const value_type u = vegam::detail::insideInterval(s.pos, m.D), sd = s.sd, sdd = s.sdd;
  TorqueCurve::Coefficients f, df;
  curve.eval(k, u, f, df);
  const value_type k0 = limitScale(curve.constraintId(), k),
                   k1 = limitScale(curve.constraintId(), k + 1), slope = (k1 - k0) / m.D,
                   scale = k0 + u * slope, tight = 1 - modelMargin();

  const Joints moving = f.a * sdd + f.b * (sd * sd), along = df.a * sdd + df.b * (sd * sd);
  std::array<Joints, 4> d;
  for (int w = 0; w < 4; ++w) d[w] = f.a * s.dsdd[w] + f.b * (2 * sd * s.dsd[w]) + along * s.ds[w];
  const Joints upper = curve.upper(k), negLower = -curve.lower(k);
  const Joints headUp = upper - f.c, headLo = negLower + f.c;
  const Joints roomUp = (headUp > 0).select(tight * scale * headUp, headUp);
  const Joints roomLo = (headLo > 0).select(tight * scale * headLo, headLo);
  const Joints dRoomUp = (headUp > 0).select(tight * (scale * (-df.c) + slope * headUp), -df.c);
  const Joints dRoomLo = (headLo > 0).select(tight * (scale * df.c + slope * headLo), df.c);
  Joints midH = moving;
  std::array<Joints, 4> rUp, rLo;
  for (int w = 0; w < 4; ++w) {
    midH += d[w] * m.dzMid[w];
    rUp[w] = dRoomUp * s.ds[w];
    rLo[w] = dRoomLo * s.ds[w];
  }
  const Joints limMidUp = roomUp + rUp[0] * m.dzMid[0] + rUp[1] * m.dzMid[1] + rUp[2] * m.dzMid[2] +
                          rUp[3] * m.dzMid[3];
  const Joints limMidLo = roomLo + rLo[0] * m.dzMid[0] + rLo[1] * m.dzMid[1] + rLo[2] * m.dzMid[2] +
                          rLo[3] * m.dzMid[3];
  const Eigen::Index dof = curve.dof();
  const unsigned allMask = (1u << dof) - 1u;
  screenTwoSidedBlock(
      dof, midH, d, limMidUp, limMidLo, rUp, rLo, m.dzHalf, allMask, allMask,
      [&](Eigen::Index j, value_type sign, value_type midVal, value_type largest) {
        const value_type limit = sign > 0 ? upper[j] : negLower[j];
        const value_type room = sign > 0 ? roomUp[j] : roomLo[j];
        const value_type dRoom = sign > 0 ? dRoomUp[j] : dRoomLo[j];
        const value_type excess = sign * moving[j] - room, rowScale = scale * limit;
        const value_type slack =
            sp.relaxOthers
                ? std::max({0.0, sp.params.interiorKeep * excess, (sp.params.relax - 1) * rowScale})
                : 0.0;
        if (largest <= slack) return;
        std::array<value_type, 4> row;
        value_type dot = 0;
        for (int w = 0; w < 4; ++w) {
          const value_type rw = sign * d[w][j] - dRoom * s.ds[w];
          row[w] = rw;
          dot += rw * m.zbar[w];
        }
        emitPreScreenedRow(sp, k, row, slack - excess + dot, slack - midVal, rowScale);
      });
}

value_type Toppra3Core::torqueViolation(Eigen::Index k, value_type pos, value_type sd,
                                        value_type sdd) const {
  const TorqueCurve& curve = *torqueCurve();
  const value_type D = m_deltas[k], u = vegam::detail::insideInterval(pos, D);
  TorqueCurve::Coefficients f;
  curve.eval(k, u, f);
  const value_type k0 = limitScale(curve.constraintId(), k),
                   k1 = limitScale(curve.constraintId(), k + 1), scale = k0 + u / D * (k1 - k0),
                   tight = 1 - modelMargin();
  const Joints moving = f.a * sdd + f.b * (sd * sd);
  constexpr value_type least = std::numeric_limits<value_type>::min();
  value_type worst = -infty;
  for (const value_type sign : {1.0, -1.0}) {
    const Joints limit = sign > 0 ? curve.upper(k) : Joints(-curve.lower(k));
    const Joints headroom = limit - sign * f.c;
    const Joints room = (headroom > 0).select(tight * scale * headroom, headroom);
    worst = std::max(worst, ((sign * moving - room) / (scale * limit).max(least)).maxCoeff());
  }
  return worst;
}

void Toppra3Core::torqueRateParams(ThirdOrderConstraintParams& p) const {
  const TorqueCurve& curve = *torqueCurve();
  const Eigen::Index dof = curve.dof();
  const std::size_t n2 = 2 * static_cast<std::size_t>(m_N);
  for (Vectors* v : {&p.Fa, &p.Fb, &p.Fc, &p.Fd, &p.Fe, &p.G}) v->assign(n2, Vector::Zero(2 * dof));
  for (std::size_t i = 0; i < n2; ++i) {
    const Eigen::Index k = static_cast<Eigen::Index>(i / 2);
    const TorqueCurve::RateCoefficients& f = (i % 2) ? curve.rateEnd(k) : curve.rateStart(k);
    auto put = [&](Vector& v, const Joints& x) {
      v << x.head(dof).matrix(), -x.head(dof).matrix();
    };
    put(p.Fa[i], f.a);
    put(p.Fb[i], f.p);
    put(p.Fc[i], f.q);
    put(p.Fe[i], f.r);
    p.G[i] << curve.rateUpper(k).head(dof).matrix(), -curve.rateLower(k).head(dof).matrix();
  }
}

void Toppra3Core::addTorqueRateRows(Subproblem& sp, Eigen::Index k, const SampleModel& s,
                                    const IntervalModel& m) {
  const TorqueCurve& curve = *torqueCurve();
  const value_type D = m.D, T = m.T, sd = s.sd, sdd = s.sdd, sd2 = sd * sd;
  const value_type theta = s.point.theta;
  TorqueCurve::RateCoefficients fBuf, df;
  const TorqueCurve::RateCoefficients* fp;
  value_type u;
  if (theta <= 0) {
    u = 0;
    fp = &curve.rateStart(k);
  } else if (theta >= 1) {
    u = D;
    fp = &curve.rateEnd(k);
  } else {
    u = vegam::detail::insideInterval(s.pos, D);
    curve.evalRate(k, u, fBuf, &df);
    fp = &fBuf;
  }
  const TorqueCurve::RateCoefficients& f = *fp;
  const value_type k0 = limitScale(curve.rateId(), k), k1 = limitScale(curve.rateId(), k + 1),
                   slope = (k1 - k0) / D, scale = k0 + u * slope,
                   tight = sp.params.relax * (1 - modelMargin());
  const Joints P = f.p * (sd * sdd) + f.q * (sd2 * sd) + f.r * sd;
  const Joints dPdsd = f.p * sdd + f.q * (3 * sd2) + f.r, dPdsdd = f.p * sd;
  const Joints H = f.a * s.Nbar + T * P;
  std::array<Joints, 4> d;
  value_type rScalar[4], limMid;
  const value_type Tts = T * tight * scale;
  if (s.interior) {
    const Joints along = df.a * s.Nbar + T * (df.p * (sd * sdd) + df.q * (sd2 * sd) + df.r * sd);
    value_type rMid = 0;
    for (int w = 0; w < 4; ++w) {
      d[w] = f.a * s.dN[w] + P * m.g[w] + dPdsd * (T * s.dsd[w]) + dPdsdd * (T * s.dsdd[w]) +
             along * s.ds[w];
      const value_type rw = tight * (scale * m.g[w] + T * slope * s.ds[w]);
      rScalar[w] = rw;
      rMid += rw * m.dzMid[w];
    }
    limMid = Tts + rMid;
  } else {
    const value_type ts = tight * scale;
    for (int w = 0; w < 4; ++w) {
      d[w] = f.a * s.dN[w] + P * m.g[w];
      rScalar[w] = ts * m.g[w];
    }
    const int iw = theta <= 0 ? 0 : 2;
    d[iw] += dPdsd * (T * s.dsd[iw]);
    d[iw + 1] += dPdsdd * T;
    limMid = ts * m.Tmid;
  }
  Joints midH = H;
  for (int w = 0; w < 4; ++w) midH += d[w] * m.dzMid[w];
  const Joints& upper = curve.rateUpper(k);
  const Joints negLower = -curve.rateLower(k);
  std::array<Joints, 4> rHi, rLo;
  for (int w = 0; w < 4; ++w) {
    rHi[w] = rScalar[w] * upper;
    rLo[w] = rScalar[w] * negLower;
  }
  const Eigen::Index dof = curve.dof();
  const unsigned allMask = (1u << dof) - 1u;
  screenTwoSidedBlock(dof, midH, d, limMid * upper, limMid * negLower, rHi, rLo, m.dzHalf, allMask,
                      allMask, [&](Eigen::Index j, value_type sign, value_type midVal, value_type) {
                        const value_type limit = sign > 0 ? upper[j] : negLower[j];
                        std::array<value_type, 4> row;
                        value_type dot = 0;
                        for (int w = 0; w < 4; ++w) {
                          const value_type rw = sign * d[w][j] - rScalar[w] * limit;
                          row[w] = rw;
                          dot += rw * m.zbar[w];
                        }
                        emitPreScreenedRow(sp, k, row, dot - (sign * H[j] - Tts * limit), -midVal,
                                           T * scale * limit);
                      });
}

value_type Toppra3Core::torqueRateViolation(Eigen::Index k, value_type theta, value_type pos,
                                            value_type sd, value_type sdd, value_type sddd) const {
  const TorqueCurve& curve = *torqueCurve();
  const value_type D = m_deltas[k];
  const value_type k0 = limitScale(curve.rateId(), k), k1 = limitScale(curve.rateId(), k + 1);
  if (theta <= 0 || theta >= 1) {
    const TorqueCurve::RateCoefficients& f = theta <= 0 ? curve.rateStart(k) : curve.rateEnd(k);
    const Joints rate = f.at(sd, sdd, sddd);
    const Joints ratio = (rate / curve.rateUpper(k)).max(rate / curve.rateLower(k));
    return ratio.head(curve.dof()).maxCoeff() / (theta <= 0 ? k0 : k1) - (1 - modelMargin());
  }
  const value_type u = vegam::detail::insideInterval(pos, D);
  Eigen::Array<value_type, TorqueCurve::kMaxDof, 1> ratios;
  curve.rateRatios(k, u, sd, sdd, sddd, ratios.data());
  return ratios.head(curve.dof()).maxCoeff() / (k0 + u / D * (k1 - k0)) - (1 - modelMargin());
}

}  // namespace algorithm
}  // namespace vegam
