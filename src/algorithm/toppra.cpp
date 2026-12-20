#include "algorithm/toppra_core.hpp"

#include "tolerances.hpp"

#include <algorithm>
#include <vegam/parameterizer/const_accel.hpp>
#include <vegam/parameterizer/quintic_spline.hpp>

namespace vegam {
namespace algorithm {

ToppraCore::ToppraCore(const GeometricPathPtr& path, LinearConstraintPtrs constraints)
    : ToppraCore(path, std::move(constraints), false) {}

ToppraCore::ToppraCore(const GeometricPathPtr& path, LinearConstraintPtrs constraints,
                       bool allowThirdOrder)
    : AlgorithmCore(path, std::move(constraints)) {
  if (!allowThirdOrder && m_inputError.empty())
    for (const LinearConstraintPtr& c : m_constraints)
      if (c->order() > 2) {
        m_inputError =
            "TOPPRA only handles second-order constraints. Use TOPPRA3 for "
            "jerk constraints.";
        return;
      }
}

ReturnCode ToppraCore::computeForwardPass() {
  const Matrix& K = m_data.controllable_sets;
  Vector& x = m_data.path_velocities_squared;
  m_failedStage = -1;
  m_startVelocityInfeasible = false;
  if (K(0, 0) > detail::kAbsTol * m_xScale) {
    m_startVelocityInfeasible = true;
    m_data.failure_position = m_data.gridpoints[0];
    m_messages << "Zero start velocity violates the velocity bounds at the "
                  "start of the path.\n";
    return ReturnCode::ERR_FAIL_FORWARD_PASS;
  }
  x[0] = 0;
  for (Eigen::Index i = 0; i < m_N; ++i) {
    value_type u;
    if (!forwardStep(i, x[i], K(i + 1, 0), K(i + 1, 1), u)) {
      m_failedStage = i;
      m_data.failure_position = m_data.gridpoints[i];
      m_messages << "Forward pass failed at gridpoint " << i << " (x = " << x[i] << ").\n";
      return ReturnCode::ERR_FAIL_FORWARD_PASS;
    }
    x[i + 1] = std::min(K(i + 1, 1), std::max(K(i + 1, 0), x[i] + 2 * m_deltas[i] * u));
  }
  return ReturnCode::OK;
}

ParameterizerPtr ToppraCore::makeParameterizer() const {
  if (m_data.stationary) return makeStationaryParameterizer();
  const Vector vs = m_data.pathVelocities();
  switch (m_outputType) {
    case OutputType::QuinticSpline:
      return std::make_shared<parameterizer::QuinticSpline>(m_path, m_data.gridpoints, vs, true);
    default:
      return std::make_shared<parameterizer::ConstAccel>(m_path, m_data.gridpoints, vs);
  }
}

value_type ToppraCore::currentDuration() const {
  if (m_data.stationary) return m_stationaryDuration;
  if (m_outputType == OutputType::QuinticSpline) return makeParameterizer()->duration();
  const Vector& g = m_data.gridpoints;
  const Vector& x = m_data.path_velocities_squared;
  value_type total = 0;
  value_type v0 = std::sqrt(std::max(x[0], value_type(0)));
  for (Eigen::Index i = 0; i + 1 < g.size(); ++i) {
    const value_type v1 = std::sqrt(std::max(x[i + 1], value_type(0)));
    total += 2 * (g[i + 1] - g[i]) / (v0 + v1);
    v0 = v1;
  }
  return total;
}

}  // namespace algorithm
}  // namespace vegam
