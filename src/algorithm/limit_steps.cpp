// Finds the path positions where limits jump, and makes them gridpoints.
//
// find() sorts the limits of each constraint into constant, constant between steps, and
// continuous:
//   - Scale points are read directly: a position that appears twice with different factors is a
//     step, and different factors at two neighboring positions are a ramp.
//   - Limit functions are sampled at kSamples positions. Where two neighboring samples differ,
//     search() bisects down to the last floating point number before the change. If it meets a
//     third value on the way, the limits are continuous. A zone that lies between two samples
//     goes unnoticed here; the output verification has its own resolution.
//   - Custom constraints, subclasses, and functions that throw count as continuous.
//
// addTo() then puts a gridpoint at every step: it moves the nearest one there if it is within
// kMoveWithin of the interval and free to move, and inserts one otherwise. Steps within
// kSkipWithin of a gridpoint that cannot move are skipped, to avoid sliver intervals.
// A gridpoint on a step has a limit on each side, and the solvers use the tighter one.
#include "algorithm/limit_steps.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <vegam/constraint/joint_acceleration.hpp>
#include <vegam/constraint/joint_jerk.hpp>
#include <vegam/constraint/joint_torque.hpp>
#include <vegam/constraint/joint_torque_rate.hpp>
#include <vegam/constraint/joint_velocity.hpp>
#include <vegam/constraint/tool_acceleration.hpp>
#include <vegam/constraint/tool_acceleration_norm.hpp>
#include <vegam/constraint/tool_jerk.hpp>
#include <vegam/constraint/tool_jerk_norm.hpp>
#include <vegam/constraint/tool_velocity.hpp>
#include <vegam/constraint/tool_velocity_norm.hpp>
#include <vegam/geometric_path/piecewise_poly_path.hpp>

#include "constraint/raw_params.hpp"
#include "exact_type.hpp"
#include "tolerances.hpp"

namespace vegam {
namespace detail {

namespace {
constexpr Eigen::Index kSamples = 1001;
constexpr value_type kMoveWithin = 0.3, kSkipWithin = 0.02, kSamePosition = 0.1 * kOneSidedOffset;

bool sameScalar(value_type a, value_type b) {
  return a == b || std::abs(a - b) <= 1e-12 * std::min(std::abs(a), std::abs(b));
}

template <class A, class B>
bool sameLimits(const A& a, const B& b) {
  for (Eigen::Index j = 0; j < a.size(); ++j)
    if (!sameScalar(a[j], b[j])) return false;
  return true;
}

template <class A, class B>
void compareBoxStep(const A& before, const B& after, bool& tighterBefore, bool& bothSides) {
  const Eigen::Index n = before.size() / 2;
  bool anyBefore = false, anyAfter = false;
  for (Eigen::Index j = 0; j < n; ++j) {
    if (!sameScalar(before[j], after[j])) (before[j] > after[j] ? anyBefore : anyAfter) = true;
    if (!sameScalar(before[n + j], after[n + j]))
      (before[n + j] < after[n + j] ? anyBefore : anyAfter) = true;
  }
  bothSides = anyBefore && anyAfter;
  tighterBefore = anyBefore;
}

const constraint::ComponentwiseConstraint* asComponentwise(const LinearConstraint& c) {
  using namespace constraint;
  if (isAnyExactType<JointVelocity, JointAcceleration, JointJerk, ToolVelocity, ToolAcceleration,
                     ToolJerk>(c))
    return static_cast<const ComponentwiseConstraint*>(&c);
  if (const auto* t = dynamic_cast<const JointTorque*>(&c)) return t;
  return dynamic_cast<const JointTorqueRate*>(&c);
}
}  // namespace

LimitSteps::LimitSteps(const LinearConstraintPtrs& constraints, const GeometricPath& path) {
  const Bound interval = path.pathInterval();
  m_start = interval[0];
  m_end = interval[1];
  m_limits.resize(constraints.size());
  for (std::size_t c = 0; c < constraints.size(); ++c) {
    if (!constraints[c]->isPositionDependent()) continue;
    try {
      m_limits[c] = find(*constraints[c]);
    } catch (const std::exception&) {
      m_limits[c] = {Kind::kContinuous, {}};
    }
    m_anyContinuous = m_anyContinuous || m_limits[c].kind == Kind::kContinuous;
    const std::size_t known = m_positions.size();
    for (const Step& step : m_limits[c].steps)
      if (!std::binary_search(m_positions.begin(),
                              m_positions.begin() + static_cast<std::ptrdiff_t>(known),
                              step.position))
        m_positions.push_back(step.position);
    std::sort(m_positions.begin(), m_positions.end());
  }
  if (const auto* pp = dynamic_cast<const PiecewisePolyPath*>(&path))
    m_breakpoints = pp->breakpoints();
}

LimitSteps::Limits LimitSteps::find(const LinearConstraint& constraint) const {
  Limits out;
  auto finish = [](Limits& l) {
    if (l.kind == Kind::kConstant && !l.steps.empty()) l.kind = Kind::kSteps;
    return l;
  };
  if (const auto* box = asComponentwise(constraint)) {
    const Eigen::Index n = box->count();
    if (ConstraintAccess::hasScalePoints(*box)) {
      const Vector& at = ConstraintAccess::scalePositions(*box);
      const Vector& factor = ConstraintAccess::scaleFactors(*box);
      Vector before(2 * n), after(2 * n);
      for (Eigen::Index i = 0; i < at.size();) {
        Eigen::Index last = i;
        while (last + 1 < at.size() && at[last + 1] == at[i]) ++last;
        if (factor[last] != factor[i] && at[i] > m_start && at[i] < m_end) {
          ConstraintAccess::writeScaledBounds(*box, factor[i], before.head(n), before.tail(n));
          ConstraintAccess::writeScaledBounds(*box, factor[last], after.head(n), after.tail(n));
          bool tighterBefore = false, bothSides = false;
          compareBoxStep(before, after, tighterBefore, bothSides);
          out.steps.push_back({at[i], tighterBefore, bothSides});
        }
        i = last + 1;
        if (i < at.size() && factor[i] != factor[last] && at[i] > m_start && at[last] < m_end)
          out.kind = Kind::kContinuous;
      }
      return finish(out);
    }
    const Vector s = Vector::LinSpaced(kSamples, m_start, m_end);
    bool searchScales = false;
    if (ConstraintAccess::isScaled(*box)) {
      Vector lo(n), hi(n);
      ConstraintAccess::writeScaledBounds(*box, 1, lo, hi);
      searchScales = !(lo.array() > 0).any() && !(hi.array() < 0).any();
    }
    if (searchScales) {
      Vector scales, pos(1), scale(1);
      ConstraintAccess::evalScales(*box, s, scales);
      out = search(s, scales.transpose(), [&](value_type at) -> const Vector& {
        pos[0] = at;
        ConstraintAccess::evalScales(*box, pos, scale);
        return scale;
      });
    } else {
      Vector limits(2 * n);
      auto limitsAt = [&](value_type at) -> const Vector& {
        box->limitsInto(at, limits.head(n), limits.tail(n));
        return limits;
      };
      Matrix samples(2 * n, kSamples);
      for (Eigen::Index i = 0; i < kSamples; ++i) samples.col(i) = limitsAt(s[i]);
      out = search(s, samples, limitsAt, true);
    }
    return finish(out);
  }
  out.kind = Kind::kContinuous;
  auto searchNorm = [&](const auto* norm) {
    if (!norm) return;
    const Vector s = Vector::LinSpaced(kSamples, m_start, m_end);
    Eigen::Matrix<value_type, 1, 1> limit;
    Matrix samples(1, kSamples);
    for (Eigen::Index i = 0; i < kSamples; ++i) samples(0, i) = norm->limitAt(s[i]);
    out = search(s, samples, [&](value_type at) -> const Eigen::Matrix<value_type, 1, 1>& {
      limit(0, 0) = norm->limitAt(at);
      return limit;
    });
  };
  searchNorm(exactCast<constraint::ToolVelocityNorm>(constraint));
  searchNorm(exactCast<constraint::ToolAccelerationNorm>(constraint));
  searchNorm(exactCast<constraint::ToolJerkNorm>(constraint));
  return finish(out);
}

template <class LimitAt>
LimitSteps::Limits LimitSteps::search(const Vector& s, const Matrix& samples,
                                      const LimitAt& limitAt, bool boxLimits) const {
  Limits out;
  for (Eigen::Index i = 0; i + 1 < kSamples; ++i) {
    const auto before = samples.col(i), after = samples.col(i + 1);
    if (sameLimits(before, after)) continue;
    value_type lo = s[i], hi = s[i + 1];
    for (auto known = std::upper_bound(m_positions.begin(), m_positions.end(), lo);
         known != m_positions.end() && *known <= s[i + 1]; ++known) {
      if (!sameLimits(limitAt(*known), after)) continue;
      const value_type previous = std::nextafter(*known, m_start);
      if (previous < lo || !sameLimits(limitAt(previous), before)) continue;
      lo = previous;
      hi = *known;
      break;
    }
    while (true) {
      const value_type middle = lo + 0.5 * (hi - lo);
      if (!(middle > lo && middle < hi)) break;
      const auto& limit = limitAt(middle);
      if (sameLimits(limit, before))
        lo = middle;
      else if (sameLimits(limit, after))
        hi = middle;
      else
        return {Kind::kContinuous, {}};
    }
    if (hi > m_start && hi < m_end) {
      bool tighterBefore = before[0] < after[0], bothSides = false;
      if (boxLimits) compareBoxStep(before, after, tighterBefore, bothSides);
      out.steps.push_back({hi, tighterBefore, bothSides});
    }
  }
  return out;
}

bool LimitSteps::isStep(value_type s) const {
  return std::binary_search(m_positions.begin(), m_positions.end(), s);
}

Vector LimitSteps::addTo(const Vector& grid) const {
  if (m_positions.empty()) return grid;
  std::vector<value_type> out(grid.data(), grid.data() + grid.size());
  auto fixed = [&](std::size_t i) {
    return i == 0 || i + 1 == out.size() || isStep(out[i]) ||
           std::binary_search(m_breakpoints.begin(), m_breakpoints.end(), out[i]);
  };
  for (const value_type step : m_positions) {
    const std::size_t next =
        static_cast<std::size_t>(std::lower_bound(out.begin(), out.end(), step) - out.begin());
    if (next == 0 || next == out.size() || out[next] == step) continue;
    const value_type length = out[next] - out[next - 1];
    const std::size_t nearest = out[next] - step < step - out[next - 1] ? next : next - 1;
    const value_type distance = std::abs(out[nearest] - step);
    if (distance < kMoveWithin * length && !fixed(nearest))
      out[nearest] = step;
    else if (distance >= kSkipWithin * length)
      out.insert(out.begin() + static_cast<std::ptrdiff_t>(next), step);
  }
  return Eigen::Map<const Vector>(out.data(), static_cast<Eigen::Index>(out.size()));
}

void LimitSteps::setGrid(const Vector& grid) {
  m_grid = grid;
  m_stepsAt.assign(static_cast<std::size_t>(grid.size()), 0);
  m_onGrid = true;
  Eigen::Index i = 1;
  for (const value_type step : m_positions) {
    while (i + 2 < grid.size() && 0.5 * (grid[i] + grid[i + 1]) < step) ++i;
    if (i + 1 < grid.size() && isAt(i, step))
      m_stepsAt[static_cast<std::size_t>(i)] = 1;
    else
      m_onGrid = false;
  }
}

value_type LimitSteps::before(Eigen::Index i) const {
  return m_grid[i] - kOneSidedOffset * (m_grid[i] - m_grid[i - 1]);
}

value_type LimitSteps::after(Eigen::Index i) const {
  return m_grid[i] + kOneSidedOffset * (m_grid[i + 1] - m_grid[i]);
}

template <class F>
void LimitSteps::forEachGridStep(std::size_t constraint, F&& f) const {
  Eigen::Index i = 1;
  for (const Step& step : m_limits[constraint].steps) {
    while (i + 2 < m_grid.size() && 0.5 * (m_grid[i] + m_grid[i + 1]) < step.position) ++i;
    if (i + 1 < m_grid.size() && stepsAt(i) && isAt(i, step.position)) f(i, step);
  }
}

std::vector<LimitSteps::GridStep> LimitSteps::gridSteps(std::size_t constraint) const {
  std::vector<GridStep> out;
  forEachGridStep(constraint, [&](Eigen::Index i, const Step& s) {
    out.push_back({i, s.tighterBefore, s.bothSides});
  });
  return out;
}

std::vector<Eigen::Index> LimitSteps::mixedGridSteps(std::size_t constraint) const {
  std::vector<Eigen::Index> out;
  forEachGridStep(constraint, [&](Eigen::Index i, const Step& s) {
    if (s.bothSides) out.push_back(i);
  });
  return out;
}

Vector LimitSteps::tighterSides(std::size_t constraint) const {
  Vector out = m_grid;
  forEachGridStep(constraint, [&](Eigen::Index i, const Step& s) {
    out[i] = s.tighterBefore ? before(i) : after(i);
  });
  return out;
}

bool LimitSteps::isAt(Eigen::Index i, value_type s) const {
  return std::abs(m_grid[i] - s) <=
         kSamePosition * std::min(m_grid[i] - m_grid[i - 1], m_grid[i + 1] - m_grid[i]);
}

std::vector<value_type> LimitSteps::zones(std::size_t constraint) const {
  std::vector<value_type> out;
  value_type from = m_start;
  for (const Step& step : m_limits[constraint].steps) {
    out.push_back(0.5 * (from + step.position));
    from = step.position;
  }
  out.push_back(0.5 * (from + m_end));
  return out;
}

}  // namespace detail
}  // namespace vegam
