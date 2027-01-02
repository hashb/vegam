// Paths that start or end in motion: the start and end states of plan().

#include "algorithm/core.hpp"
#include "constraint/limit_ratios.hpp"
#include "exact_type.hpp"
#include "tolerances.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vegam/constraint/joint_acceleration.hpp>
#include <vegam/constraint/joint_torque.hpp>
#include <vegam/constraint/joint_velocity.hpp>
#include <vegam/geometric_path/piecewise_poly_path.hpp>

namespace vegam {
namespace {

// Largest relative excess of a limit that is accepted in a given state. States of an earlier
// trajectory lie on a limit, give or take its tolerance.
constexpr value_type kEndStateTolerance = 2 * detail::kMovingEndTolerance;
// Largest share of the tolerance to use from the start on.
constexpr value_type kLargestRaise = 0.8 * detail::kMovingEndTolerance;

// The part of a custom path between two path positions.
class PathPiece final : public GeometricPath {
 public:
  PathPiece(GeometricPathPtr path, value_type start, value_type end)
      : GeometricPath(path->configSize(), path->dof()), m_path(std::move(path)) {
    m_interval << start, end;
  }
  Vector evalSingle(value_type pos, int order) const override {
    return m_path->evalSingle(pos, order);
  }
  Vectors eval(const Vector& positions, int order) const override {
    return m_path->eval(positions, order);
  }
  void evalInto(value_type pos, int order, Eigen::Ref<Vector> out) const override {
    m_path->evalInto(pos, order, out);
  }
  void evalInto(const Vector& positions, int order, Vectors& out) const override {
    m_path->evalInto(positions, order, out);
  }
  void evalColumns(const Vector& positions, int order, Eigen::Ref<Matrix> out) const override {
    m_path->evalColumns(positions, order, out);
  }
  Bound pathInterval() const override { return m_interval; }
  bool isConstant() const override { return m_path->isConstant(); }

 private:
  GeometricPathPtr m_path;
  Bound m_interval;
};

// What the limits of a constraint apply to, for messages.
std::string limitName(const LinearConstraint& constraint, std::size_t index, Eigen::Index row,
                      Eigen::Index rows) {
  const char* quantity = nullptr;
  if (const auto* v = detail::exactCast<constraint::JointVelocity>(constraint))
    quantity = v->dof() == rows ? "velocity" : nullptr;
  else if (const auto* a = detail::exactCast<constraint::JointAcceleration>(constraint))
    quantity = a->dof() == rows ? "acceleration" : nullptr;
  else if (const auto* t = dynamic_cast<const constraint::JointTorque*>(&constraint))
    quantity = t->dof() == rows ? "torque" : nullptr;
  if (quantity) return std::string("the ") + quantity + " limit of joint " + std::to_string(row);
  return "the limit of constraint " + std::to_string(index);
}

}  // namespace

void detail::AlgorithmCore::setEndStates(const PathState& start, const PathState& end) {
  const Bound I = m_path->pathInterval();
  const value_type tol = detail::kNegligibleMotion * (I[1] - I[0]);
  Bound piece = I;
  for (const int e : {0, 1}) {
    const PathState& state = e == 0 ? start : end;
    const std::string name = e == 0 ? "The start state" : "The end state";
    if (!std::isfinite(state.velocity) || state.velocity < 0)
      throw std::invalid_argument(name + ": the path velocity must be finite and not negative.");
    if (!std::isfinite(state.acceleration))
      throw std::invalid_argument(name + ": the path acceleration must be finite.");
    if (!state.position) continue;
    const value_type s = *state.position;
    if (!std::isfinite(s) || s < I[0] - tol || s > I[1] + tol) {
      std::ostringstream msg;
      msg << name << ": the path position " << s << " is not on the path, which goes from " << I[0]
          << " to " << I[1] << ".";
      throw std::invalid_argument(msg.str());
    }
    if (std::abs(s - I[e]) > tol) piece[e] = s;
  }
  if (!(piece[1] - piece[0] > tol) && I[1] > I[0]) {
    std::ostringstream msg;
    msg << "The start position " << piece[0] << " must be before the end position " << piece[1]
        << ".";
    throw std::invalid_argument(msg.str());
  }
  if (piece[0] != I[0] || piece[1] != I[1]) {
    if (const auto* pp = dynamic_cast<const PiecewisePolyPath*>(m_path.get()))
      m_path = pp->segment(piece[0], piece[1]);
    else
      m_path = std::make_shared<PathPiece>(m_path, piece[0], piece[1]);
  }
  m_start = start;
  m_end = end;
  // Without a velocity, an acceleration against the motion is that of a stop before the start, or
  // of a departure after the end: the state is at rest.
  if (start.velocity == 0) m_start.acceleration = std::max(start.acceleration, 0.0);
  if (end.velocity == 0) m_end.acceleration = std::min(end.acceleration, 0.0);
}

void detail::AlgorithmCore::checkEndStates() {
  m_looseNearEnds = false;
  m_endRatio = {1, 1};
  const Vector none = Vector::Zero(m_path->dof());
  Matrix ratios;
  for (const int e : {0, 1}) {
    const PathState& state = e == 0 ? m_start : m_end;
    if (!isMoving(state)) continue;
    const Eigen::Index i = e == 0 ? 0 : m_N;
    const value_type s = m_data.gridpoints[i], v = state.velocity;
    const std::optional<value_type> a = fixedEndAcceleration(e);
    const Vector q = m_path->evalSingle(s), qd = v * m_dq[static_cast<std::size_t>(i)],
                 qdd = a ? Vector(*a * m_dq[static_cast<std::size_t>(i)] +
                                  v * v * m_ddq[static_cast<std::size_t>(i)])
                         : none;
    value_type worst = 1;
    std::string limit;
    for (std::size_t c = 0; c < m_constraints.size(); ++c) {
      // The solver chooses the jerk, and with ConstAccel output the acceleration.
      if (m_constraints[c]->order() > 2 || (!a && !isPureXBound(c))) continue;
      m_constraints[c]->limitRatios(Eigen::Map<const Vector>(&s, 1), q, qd, qdd, none, ratios);
      if (!detail::hasPhysicalRatios(ratios, 1)) continue;
      for (Eigen::Index r = 0; r < ratios.rows(); ++r) {
        if (std::isnan(ratios(r, 0)))
          throw std::runtime_error(
              "A constraint returned a limit ratio that is not a number at the " +
              std::string(e == 0 ? "start" : "end") + " state.");
        if (!(ratios(r, 0) > worst)) continue;
        worst = ratios(r, 0);
        limit = limitName(*m_constraints[c], c, r, ratios.rows());
      }
    }
    if (worst > 1 + std::max(m_enforcement.tolerance, kEndStateTolerance)) {
      m_data.failure_position = s;
      std::ostringstream msg;
      msg << "The " << (e == 0 ? "start" : "end") << " state is outside the limits: it is " << worst
          << " times " << limit << ".";
      throw std::invalid_argument(msg.str());
    }
    m_endRatio[static_cast<std::size_t>(e)] = worst;
    m_settleDistance[static_cast<std::size_t>(e)] = settleDistance(e);
  }
}

value_type detail::AlgorithmCore::settleDistance(int end) const {
  const std::size_t i = end == 0 ? 0 : static_cast<std::size_t>(m_N), e = end == 0 ? 0 : 1;
  const PathState& state = end == 0 ? m_start : m_end;
  const value_type s = m_data.gridpoints[static_cast<Eigen::Index>(i)];
  const Vector q = m_path->evalSingle(s), none = Vector::Zero(m_path->dof());
  // Largest path acceleration and path jerk at rest.
  value_type acceleration = m_endAccelerationScale[e], jerk = infty;
  Matrix rest, unit;
  for (const LinearConstraintPtr& c : m_constraints) {
    const bool third = c->order() == 3;
    const Eigen::Map<const Vector> at(&s, 1);
    c->limitRatios(at, q, none, none, none, rest);
    if (!detail::hasPhysicalRatios(rest, 1)) continue;
    c->limitRatios(at, q, none, third ? none : m_dq[i], third ? m_dq[i] : none, unit);
    const value_type slope = (unit - rest).cwiseAbs().maxCoeff();
    if (!(slope > 0) || !std::isfinite(slope)) continue;
    value_type& largest = third ? jerk : acceleration;
    largest = std::min(largest, 1 / slope);
  }
  // About twice the distance to stop, and to bring the acceleration to zero.
  const value_type v = state.velocity, L = m_path->length();
  value_type distance = v * v / acceleration;
  if (std::isfinite(jerk))
    distance += 2 * v * std::min(acceleration, v * jerk / acceleration) / jerk +
                std::pow(std::abs(state.acceleration), 3) / (jerk * jerk);
  if (!std::isfinite(distance)) return L;
  // Without a velocity or a jerk limit, the acceleration can change at once.
  return std::max(distance, m_deltas[end == 0 ? 0 : m_N - 1]);
}

value_type detail::AlgorithmCore::endTolerance() const {
  const value_type given = std::max(m_endRatio[0], m_endRatio[1]) - 1;
  value_type tolerance = m_enforcement.tolerance;
  if (given > 0) tolerance = std::max(tolerance, given + 1e-6);
  if (m_looseNearEnds) tolerance = std::max(tolerance, detail::kMovingEndTolerance);
  return tolerance;
}

bool detail::AlgorithmCore::acceptMovingEndTolerance() {
  if (!hasMovingEnd() || m_looseNearEnds ||
      !(m_data.max_limit_ratio.value_or(infty) <= 1 + detail::kMovingEndTolerance))
    return false;
  m_looseNearEnds = true;
  m_data.limits_satisfied =
      checkAndTightenLimits(*sampleOutput(), false) <= 1 + m_enforcement.tolerance;
  return m_data.limits_satisfied;
}

void detail::AlgorithmCore::boundEndAccelerations() {
  // The output goes from the given acceleration to that of the next interval. With a mean halfway
  // between the two it does not overshoot the limits.
  for (const int e : {0, 1}) {
    const std::optional<value_type> given = fixedEndAcceleration(e);
    if (!given || !isMoving(e == 0 ? m_start : m_end)) continue;
    const value_type a = *given;
    const Eigen::Index i = e == 0 ? 0 : m_N, k = e == 0 ? 0 : m_N - 1;
    const std::size_t ui = static_cast<std::size_t>(i);
    const value_type x = e == 0 ? startX() : endX();
    Bound reach = m_uBounds[ui];
    for (Eigen::Index r = 0; r < m_stageNbRows[ui]; ++r) {
      const auto row = m_stageRows.row(m_stageRowOffset[ui] + r);
      const value_type u = (row[2] - row[1] * x) / row[0];
      if (row[0] > 0 && std::isfinite(u)) reach[1] = std::min(reach[1], u);
      if (row[0] < 0 && std::isfinite(u)) reach[0] = std::max(reach[0], u);
    }
    Bound& ub = m_uBounds[static_cast<std::size_t>(k)];
    ub[0] = std::max(ub[0], 0.5 * (a + std::min(reach[0], a)));
    ub[1] = std::min(ub[1], 0.5 * (a + std::max(reach[1], a)));
  }
}

void detail::AlgorithmCore::initLimitScales() {
  for (std::size_t c = 0; c < m_limitScale.size(); ++c) initLimitScale(c, m_limitScale[c]);
  m_raiseNearEnds = {0, 0};
  if (!hasMovingEnd()) return;
  // A given state can lie on a limit. The limits there must not start out tightened, and those
  // nearby only as fast as the motion can follow.
  const Vector& g = m_data.gridpoints;
  Vector lowest = Vector::Zero(g.size());
  for (const int e : {0, 1}) {
    const PathState& state = e == 0 ? m_start : m_end;
    if (!isMoving(state)) continue;
    const Eigen::Index i = e == 0 ? 0 : m_N;
    const value_type peak = m_endRatio[static_cast<std::size_t>(e)];
    lowest = lowest.cwiseMax(
        (peak - (g.array() - g[i]).abs() / m_settleDistance[static_cast<std::size_t>(e)]).matrix());
  }
  for (Vector& scale : m_limitScale) scale = scale.cwiseMax(lowest);
}

value_type detail::AlgorithmCore::endRelief(value_type s) const {
  if (!hasMovingEnd()) return 0;
  value_type relief = 0;
  for (const int e : {0, 1})
    if (const value_type d = m_settleDistance[static_cast<std::size_t>(e)];
        d > 0 && isMoving(e == 0 ? m_start : m_end))
      relief = std::max(relief, 1 - std::abs(s - m_data.gridpoints[e == 0 ? 0 : m_N]) / d);
  return relief;
}

bool detail::AlgorithmCore::tightenedTooMuch(ReturnCode rc) const {
  return hasMovingEnd() &&
         (rc == ReturnCode::ERR_FAIL_CONTROLLABLE || rc == ReturnCode::ERR_FAIL_FORWARD_PASS ||
          rc == ReturnCode::ERR_FAIL_JERK_REFINEMENT) &&
         std::any_of(m_limitScale.begin(), m_limitScale.end(),
                     [](const Vector& scale) { return scale.minCoeff() < 1; });
}

bool detail::AlgorithmCore::excludesStart(ReturnCode rc) const {
  return isMoving(m_start) && (rc == ReturnCode::OK || rc == ReturnCode::ERR_FAIL_FORWARD_PASS) &&
         (m_seedExcludedStart || (m_data.controllable_sets.rows() == m_N + 1 &&
                                  startX() > m_data.controllable_sets(0, 1) * (1 + 1e-9)));
}

bool detail::AlgorithmCore::excludesEnd(ReturnCode rc) const {
  return isMoving(m_end) && rc == ReturnCode::ERR_FAIL_CONTROLLABLE && m_data.failure_position &&
         *m_data.failure_position >= m_data.gridpoints[m_N] - m_settleDistance[1];
}

bool detail::AlgorithmCore::allowToleranceNear(int end) {
  const std::size_t e = static_cast<std::size_t>(end);
  value_type& raise = m_raiseNearEnds[e];
  if (raise >= kLargestRaise) return false;
  // The grid is slightly conservative, so a state on the edge of what the limits allow can lie
  // outside of what it can reach. The interval next to it would have to make up for all of it. Use
  // as little of the tolerance as needed instead, over the distance to stop. Then the next start, a
  // little later in the new motion, needs less.
  const Vector& g = m_data.gridpoints;
  const value_type share = 0.8 * endTolerance();
  if (!(share > 0)) return false;
  const value_type initial = std::max(0.125 * share, 0.01 * kLargestRaise);
  raise = std::min(raise > 0 ? 2 * raise : initial, kLargestRaise);
  if (raise > share) m_looseNearEnds = true;
  const Vector raised =
      1 + raise * (1 - (g.array() - g[end == 0 ? 0 : m_N]).abs() / (0.5 * m_settleDistance[e]));
  for (Vector& scale : m_limitScale)
    scale = (raised.array() > 1).select(scale.cwiseMax(raised), scale);
  m_stagesCompiled = false;
  return true;
}

void detail::AlgorithmCore::loosenLimitScales(value_type fraction) {
  for (Vector& scale : m_limitScale) scale = scale.array() + fraction * (1 - scale.array()).max(0);
  m_stagesCompiled = false;
}

}  // namespace vegam
