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

namespace {
template <class Emit>
void screenJointSide(Eigen::Index dof, const Joints& excess, const std::array<Joints, 4>& e,
                     const std::array<value_type, 4>& mid, const std::array<value_type, 4>& half,
                     const std::array<value_type, 4>& zbar, Emit&& emit) {
  Joints midVal = excess, halfVal = Joints::Zero();
  for (int w = 0; w < 4; ++w) {
    midVal += e[w] * mid[w];
    halfVal += e[w].abs() * half[w];
  }
  const Joints largest = midVal + halfVal;
  if (!(largest > 0).any()) return;
  for (Eigen::Index j = 0; j < dof; ++j) {
    if (!(largest[j] > 0)) continue;
    std::array<value_type, 4> row;
    value_type dot = 0;
    for (int w = 0; w < 4; ++w) {
      row[w] = e[w][j];
      dot += row[w] * zbar[w];
    }
    emit(j, row, dot, midVal[j], largest[j]);
  }
}
}  // namespace

void Toppra3Core::addTorqueRows(Subproblem& sp, Eigen::Index k, const SampleModel& s,
                                const IntervalModel& m) {
  const TorqueCurve& curve = *torqueCurve();
  const value_type u = vegam::detail::insideInterval(s.pos, m.D), sd = s.sd, sdd = s.sdd;
  TorqueCurve::Coefficients f, df;
  curve.eval(k, u, f, df);
  const value_type k0 = limitScale(curve.constraintId(), k),
                   k1 = limitScale(curve.constraintId(), k + 1), slope = (k1 - k0) / m.D,
                   scale = k0 + u * slope, tight = 1 - kFeasibilityTolerance;

  const Joints moving = f.a * sdd + f.b * (sd * sd), along = df.a * sdd + df.b * (sd * sd);
  std::array<Joints, 4> d;
  for (int w = 0; w < 4; ++w) d[w] = f.a * s.dsdd[w] + f.b * (2 * sd * s.dsd[w]) + along * s.ds[w];
  for (const value_type sign : {1.0, -1.0}) {
    const Joints limit = sign > 0 ? curve.upper(k) : Joints(-curve.lower(k));
    const Joints headroom = limit - sign * f.c, dHeadroom = -sign * df.c;
    const Joints room = (headroom > 0).select(tight * scale * headroom, headroom);
    const Joints dRoom =
        (headroom > 0).select(tight * (scale * dHeadroom + slope * headroom), dHeadroom);
    const Joints excess = sign * moving - room;
    std::array<Joints, 4> e;
    for (int w = 0; w < 4; ++w) e[w] = sign * d[w] - dRoom * s.ds[w];
    screenJointSide(
        curve.dof(), excess, e, m.dzMid, m.dzHalf, m.zbar,
        [&](Eigen::Index j, const std::array<value_type, 4>& row, value_type dot, value_type midVal,
            value_type largest) {
          const value_type rowScale = scale * limit[j];
          const value_type slack = sp.relaxOthers
                                       ? std::max({0.0, sp.params.interiorKeep * excess[j],
                                                   (sp.params.relax - 1) * rowScale})
                                       : 0.0;
          if (largest <= slack) return;
          emitPreScreenedRow(sp, k, row, slack - excess[j] + dot, slack - midVal, rowScale);
        });
  }
}

value_type Toppra3Core::torqueViolation(Eigen::Index k, value_type pos, value_type sd,
                                        value_type sdd) const {
  const TorqueCurve& curve = *torqueCurve();
  const value_type D = m_deltas[k], u = vegam::detail::insideInterval(pos, D);
  TorqueCurve::Coefficients f;
  curve.eval(k, u, f);
  const value_type k0 = limitScale(curve.constraintId(), k),
                   k1 = limitScale(curve.constraintId(), k + 1), scale = k0 + u / D * (k1 - k0),
                   tight = 1 - kFeasibilityTolerance;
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
    TorqueCurve::RateCoefficients f;
    curve.evalRate(k, i % 2 ? m_deltas[k] : 0, f);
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
  const value_type u = theta <= 0 ? 0 : theta >= 1 ? D : vegam::detail::insideInterval(s.pos, D);
  TorqueCurve::RateCoefficients f, df;
  curve.evalRate(k, u, f, s.interior ? &df : nullptr);
  const value_type k0 = limitScale(curve.rateId(), k), k1 = limitScale(curve.rateId(), k + 1),
                   slope = (k1 - k0) / D, scale = k0 + u * slope,
                   tight = sp.params.relax * (1 - kFeasibilityTolerance);
  const Joints P = f.p * (sd * sdd) + f.q * (sd2 * sd) + f.r * sd;
  const Joints dPdsd = f.p * sdd + f.q * (3 * sd2) + f.r, dPdsdd = f.p * sd;
  const Joints H = f.a * s.Nbar + T * P;
  const Joints along =
      s.interior ? Joints(df.a * s.Nbar + T * (df.p * (sd * sdd) + df.q * (sd2 * sd) + df.r * sd))
                 : Joints::Zero();
  std::array<Joints, 4> d;
  for (int w = 0; w < 4; ++w) {
    d[w] = f.a * s.dN[w] + P * m.g[w] + dPdsd * (T * s.dsd[w]) + dPdsdd * (T * s.dsdd[w]);
    if (s.interior) d[w] += along * s.ds[w];
  }
  for (const value_type sign : {1.0, -1.0}) {
    const Joints limit = sign > 0 ? curve.rateUpper(k) : Joints(-curve.rateLower(k));
    const Joints excess = sign * H - (T * tight * scale) * limit;
    std::array<Joints, 4> e;
    for (int w = 0; w < 4; ++w)
      e[w] =
          sign * d[w] - (tight * (scale * m.g[w] + (s.interior ? T * slope * s.ds[w] : 0))) * limit;
    screenJointSide(curve.dof(), excess, e, m.dzMid, m.dzHalf, m.zbar,
                    [&](Eigen::Index j, const std::array<value_type, 4>& row, value_type dot,
                        value_type midVal, value_type) {
                      emitPreScreenedRow(sp, k, row, dot - excess[j], -midVal,
                                         T * scale * limit[j]);
                    });
  }
}

value_type Toppra3Core::torqueRateViolation(Eigen::Index k, value_type theta, value_type pos,
                                            value_type sd, value_type sdd, value_type sddd) const {
  const TorqueCurve& curve = *torqueCurve();
  const value_type D = m_deltas[k];
  const value_type u = theta <= 0 ? 0 : theta >= 1 ? D : vegam::detail::insideInterval(pos, D);
  Eigen::Array<value_type, TorqueCurve::kMaxDof, 1> ratios;
  curve.rateRatios(k, u, sd, sdd, sddd, ratios.data());
  const value_type k0 = limitScale(curve.rateId(), k), k1 = limitScale(curve.rateId(), k + 1);
  return ratios.head(curve.dof()).maxCoeff() / (k0 + u / D * (k1 - k0)) -
         (1 - kFeasibilityTolerance);
}

}  // namespace algorithm
}  // namespace vegam
