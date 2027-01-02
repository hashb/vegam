#include <vegam/parameterizer/cubic_spline.hpp>

#include "parameterizer_internal.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace vegam {
namespace parameterizer {
namespace {

Vector breakpointGrid(const PiecewisePolyPathPtr& path) {
  if (!path) throw std::invalid_argument("CubicSpline: null path.");
  if (path->degree() != 3) throw std::invalid_argument("CubicSpline: path must have degree 3.");
  const auto& breaks = path->breakpoints();
  if (breaks.size() < 2 || !(breaks.back() > breaks.front()))
    throw std::invalid_argument("CubicSpline: path must have positive length.");
  return Eigen::Map<const Vector>(breaks.data(), static_cast<Eigen::Index>(breaks.size()));
}

value_type resolveRate(const PiecewisePolyPathPtr& path, value_type duration) {
  if (!path) throw std::invalid_argument("CubicSpline: null path.");
  if (!std::isfinite(duration) || duration < 0)
    throw std::invalid_argument("CubicSpline: duration must be finite and not negative.");
  const value_type length = path->length();
  if (!(length > 0)) throw std::invalid_argument("CubicSpline: path must have positive length.");
  const value_type rate = duration > 0 ? (length / duration) : value_type(1);
  if (!(rate > 0) || !std::isfinite(rate))
    throw std::invalid_argument(
        "CubicSpline: path length and duration ratio must be finite and positive.");
  return rate;
}

Vector constantRateGrid(const PiecewisePolyPathPtr& path, value_type duration) {
  if (!path) throw std::invalid_argument("CubicSpline: null path.");
  return Vector::Constant(static_cast<Eigen::Index>(path->breakpoints().size()),
                          resolveRate(path, duration));
}

}  // namespace

CubicSpline::CubicSpline(const PiecewisePolyPathPtr& path, value_type duration)
    : Parameterizer(path, breakpointGrid(path), constantRateGrid(path, duration)),
      m_s0(m_gridpoints[0]),
      m_s1(m_gridpoints[m_gridpoints.size() - 1]),
      m_duration(duration > 0 ? duration : (m_s1 - m_s0)),
      m_rate((m_s1 - m_s0) / m_duration) {
  const Eigen::Index n = m_gridpoints.size();
  m_ts.resize(n);
  m_ts[0] = 0;
  for (Eigen::Index i = 1; i + 1 < n; ++i) m_ts[i] = (m_gridpoints[i] - m_s0) / m_rate;
  m_ts[n - 1] = m_duration;
}

void CubicSpline::evalInInterval(Eigen::Index k, value_type t, value_type& s, value_type& sd,
                                 value_type& sdd, value_type& sddd) const {
  const value_type tol = detail::endpointTimeTolerance(m_duration);
  if (t < -tol || t > m_duration + tol) {
    s = (t < 0) ? m_s0 : m_s1;
    sd = sdd = sddd = 0;
    return;
  }
  if (t < 0)
    t = 0;
  else if (t > m_duration)
    t = m_duration;
  if (t == m_ts[k + 1]) {
    s = m_gridpoints[k + 1];
    sd = m_rate;
    sdd = sddd = 0;
    return;
  }
  const value_type tau = t - m_ts[k];
  s = std::clamp(m_gridpoints[k] + m_rate * tau, m_gridpoints[k], m_gridpoints[k + 1]);
  sd = m_rate;
  sdd = sddd = 0;
}

void CubicSpline::evalPathPositionImpl(const Vector& times, Vector& s, Vector& sd, Vector& sdd,
                                       Vector& sddd) const {
  const Eigen::Index n = times.size();
  s.resize(n);
  sd.resize(n);
  sdd.resize(n);
  sddd.resize(n);
  const Eigen::Index last = m_ts.size() - 2;
  Eigen::Index k = 0;
  for (Eigen::Index j = 0; j < n; ++j) {
    const value_type t = times[j];
    if (j == 0 || !(t >= times[j - 1])) {
      k = findInterval(t);
    } else {
      while (k < last && t >= m_ts[k + 1]) ++k;
    }
    evalInInterval(k, t, s[j], sd[j], sdd[j], sddd[j]);
  }
}

void CubicSpline::evalPathPositionSingleImpl(value_type t, value_type& s, value_type& sd,
                                             value_type& sdd, value_type& sddd) const {
  evalInInterval(findInterval(t), t, s, sd, sdd, sddd);
}

value_type CubicSpline::timeAtPathPositionImpl(value_type s) const {
  const value_type margin = 1e-9 * (m_s1 - m_s0);
  if (!std::isfinite(s) || s < m_s0 - margin || s > m_s1 + margin)
    throw std::invalid_argument(
        "timeAtPathPosition: the path position must be finite and within the path interval.");
  return std::clamp((s - m_s0) / m_rate, value_type(0), m_duration);
}

}  // namespace parameterizer

void detail::ParameterizerAccess::evalCubic(const parameterizer::CubicSpline& cs,
                                            const Eigen::Ref<const Vector>& times,
                                            const Eigen::Index* intervals, bool needSddd,
                                            PathPositionScratch& scratch) {
  const Eigen::Index n = times.size();
  scratch.s.resize(n);
  scratch.sd.resize(n);
  scratch.sdd.setZero(n);
  if (needSddd) scratch.sddd.setZero(n);
  value_type* const s = scratch.s.data();
  value_type* const sd = scratch.sd.data();
  value_type sdd = 0, sddd = 0;
  for (Eigen::Index j = 0; j < n; ++j)
    cs.evalInInterval(intervals[j], times[j], s[j], sd[j], sdd, sddd);
}

void detail::ParameterizerAccess::evalCubicSingle(const parameterizer::CubicSpline& cs,
                                                  value_type time, Eigen::Index interval,
                                                  value_type& s, value_type& sd, value_type& sdd,
                                                  value_type& sddd) {
  cs.evalInInterval(interval, time, s, sd, sdd, sddd);
}

}  // namespace vegam
