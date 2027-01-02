// Portions of this file (the ConstAccel parameterizer) are derived from toppra
// (https://github.com/hungpham2511/toppra).
// Copyright (c) 2017 Hung Pham, MIT License; the license text is in the NOTICE
// file at the root of this repository.
// Modified for vegam.

#include <vegam/parameterizer/const_accel.hpp>

#include "parameterizer_internal.hpp"

#include <algorithm>

namespace vegam {
namespace parameterizer {

ConstAccel::ConstAccel(GeometricPathPtr path, const Vector& gridpoints, const Vector& vs)
    : Parameterizer(std::move(path), gridpoints, vs) {
  const Eigen::Index N = m_gridpoints.size() - 1;
  m_ts.resize(N + 1);
  m_us.resize(N);
  m_ts[0] = 0;
  for (Eigen::Index i = 0; i < N; ++i) {
    const value_type ds = m_gridpoints[i + 1] - m_gridpoints[i];
    const value_type x0 = m_vs[i] * m_vs[i], x1 = m_vs[i + 1] * m_vs[i + 1];
    m_us[i] = (x1 - x0) / (2 * ds);
    m_ts[i + 1] = m_ts[i] + 2 * ds / (m_vs[i] + m_vs[i + 1]);
  }
}

ConstAccel ConstAccel::fromSquaredVelocities(GeometricPathPtr path, const Vector& gridpoints,
                                             const Vector& vsquared) {
  return ConstAccel(std::move(path), gridpoints, velocitiesFromSquared(vsquared));
}

void ConstAccel::evalPathPositionImpl(const Vector& times, Vector& s, Vector& sd, Vector& sdd,
                                      Vector& sddd) const {
  const Eigen::Index n = times.size();
  s.resize(n);
  sd.resize(n);
  sdd.resize(n);
  sddd.setZero(n);
  const Eigen::Index last = m_ts.size() - 2;
  Eigen::Index k = 0;
  for (Eigen::Index j = 0; j < n; ++j) {
    const value_type t = times[j];
    if (j == 0 || !(t >= times[j - 1])) {
      k = findInterval(t);
    } else {
      while (k < last && t >= m_ts[k + 1]) ++k;
    }
    evalInInterval(k, t, s[j], sd[j], sdd[j]);
  }
}

void ConstAccel::evalPathPositionSingleImpl(value_type time, value_type& s, value_type& sd,
                                            value_type& sdd, value_type& sddd) const {
  evalInInterval(findInterval(time), time, s, sd, sdd);
  sddd = 0.0;
}

void ConstAccel::evalInInterval(Eigen::Index k, value_type t, value_type& s, value_type& sd,
                                value_type& sdd) const {
  const value_type dur = m_ts[m_ts.size() - 1];
  const value_type tol = detail::endpointTimeTolerance(dur);
  if (t < -tol || t > dur + tol) {
    s = m_gridpoints[t < 0 ? 0 : m_gridpoints.size() - 1];
    sd = sdd = 0;
    return;
  }
  if (t < 0)
    t = 0;
  else if (t > dur)
    t = dur;
  sdd = m_us[k];
  // At the final gridpoint, roundoff pushing s past the path interval would make the path
  // zero its derivatives; snap to the exact endpoint.
  if (t == m_ts[k + 1]) {
    s = m_gridpoints[k + 1];
    sd = m_vs[k + 1];
    return;
  }
  const value_type tau = t - m_ts[k];
  s = std::clamp(m_gridpoints[k] + m_vs[k] * tau + 0.5 * m_us[k] * tau * tau, m_gridpoints[k],
                 m_gridpoints[k + 1]);
  sd = m_vs[k] + m_us[k] * tau;
}

}  // namespace parameterizer

void detail::ParameterizerAccess::evalConstAccel(const parameterizer::ConstAccel& ca,
                                                 const Eigen::Ref<const Vector>& times,
                                                 const Eigen::Index* intervals, bool needSddd,
                                                 PathPositionScratch& scratch) {
  const Eigen::Index n = times.size();
  scratch.s.resize(n);
  scratch.sd.resize(n);
  scratch.sdd.resize(n);
  if (needSddd) scratch.sddd.setZero(n);
  value_type* const s = scratch.s.data();
  value_type* const sd = scratch.sd.data();
  value_type* const sdd = scratch.sdd.data();
  for (Eigen::Index j = 0; j < n; ++j)
    ca.evalInInterval(intervals[j], times[j], s[j], sd[j], sdd[j]);
}

void detail::ParameterizerAccess::evalConstAccelSingle(const parameterizer::ConstAccel& ca,
                                                       value_type time, Eigen::Index interval,
                                                       value_type& s, value_type& sd,
                                                       value_type& sdd, value_type& sddd) {
  ca.evalInInterval(interval, time, s, sd, sdd);
  sddd = 0.0;
}

}  // namespace vegam
