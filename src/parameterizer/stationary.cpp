#include <vegam/parameterizer/stationary.hpp>

#include <cmath>
#include <stdexcept>

namespace vegam {
namespace parameterizer {

namespace {
Vector endpoints(const GeometricPathPtr& path) {
  if (!path) throw std::invalid_argument("Parameterizer: null path.");
  const Bound I = path->pathInterval();
  Vector g(2);
  g << I[0], I[1];
  return g;
}
}  // namespace

Stationary::Stationary(const GeometricPathPtr& path, value_type duration)
    : Parameterizer(path, endpoints(path), Vector::Zero(2)) {
  if (!std::isfinite(duration) || duration < 0)
    throw std::invalid_argument("Stationary: the duration must be finite and not negative.");
  m_ts.resize(2);
  m_ts << 0, duration;
}

value_type Stationary::timeAtPathPositionImpl(value_type s) const {
  const value_type margin = 1e-9 * (m_gridpoints[1] - m_gridpoints[0]);
  if (!std::isfinite(s) || s < m_gridpoints[0] - margin || s > m_gridpoints[1] + margin)
    throw std::invalid_argument(
        "timeAtPathPosition: the path position must be finite and within the path interval.");
  return 0;
}

void Stationary::evalPathPositionImpl(const Vector& times, Vector& s, Vector& sd, Vector& sdd,
                                      Vector& sddd) const {
  s.setConstant(times.size(), m_gridpoints[0]);
  sd.setZero(times.size());
  sdd.setZero(times.size());
  sddd.setZero(times.size());
}

void Stationary::evalPathPositionSingleImpl(value_type, value_type& s, value_type& sd,
                                            value_type& sdd, value_type& sddd) const {
  s = m_gridpoints[0];
  sd = sdd = sddd = 0;
}

}  // namespace parameterizer
}  // namespace vegam
