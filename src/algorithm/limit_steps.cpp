#include "algorithm/limit_steps.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <typeinfo>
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

#include "tolerances.hpp"

namespace vegam {
namespace detail {

namespace {

// Samples of a limit function. The limit check has to enforce zones wider than 0.5% of the path. Find
// those down to 0.1%, because a zone that is missed here gets no samples of its own in the check.
constexpr Eigen::Index kSamples = 1001;
// Shares of the grid interval around a step: gridpoints within the first are moved to the step, and
// the step is skipped if a point that cannot move is within the second.
constexpr value_type kMoveWithin = 0.3;
constexpr value_type kSkipWithin = 0.02;
// Largest distance of a step from its gridpoint, relative to the intervals. The samples next to a
// gridpoint are kOneSidedOffset away.
constexpr value_type kSamePosition = 0.1 * kOneSidedOffset;

template <class Constraint>
const Constraint* exactly(const LinearConstraint& c) {
  return typeid(c) == typeid(Constraint) ? static_cast<const Constraint*>(&c) : nullptr;
}

// Interpolated scale points can give slightly different values for the same factor.
template <class A, class B>
bool sameLimits(const A& a, const B& b) {
  constexpr value_type kRounding = 1e-12;
  for (Eigen::Index j = 0; j < a.size(); ++j)
    if (a[j] != b[j] &&
        !(std::abs(a[j] - b[j]) <= kRounding * std::min(std::abs(a[j]), std::abs(b[j]))))
      return false;
  return true;
}

// Null unless the limits of a constraint are those of the ComponentwiseConstraint. A derived class
// can override anything.
const constraint::ComponentwiseConstraint* asComponentwise(const LinearConstraint& c) {
  const constraint::ComponentwiseConstraint* out = nullptr;
  auto accept = [&](const auto* typed) {
    if (typed) out = typed;
  };
  accept(exactly<constraint::JointVelocity>(c));
  accept(exactly<constraint::JointAcceleration>(c));
  accept(exactly<constraint::JointJerk>(c));
  accept(exactly<constraint::JointTorque>(c));
  accept(exactly<constraint::JointTorqueRate>(c));
  accept(exactly<constraint::ToolVelocity>(c));
  accept(exactly<constraint::ToolAcceleration>(c));
  accept(exactly<constraint::ToolJerk>(c));
  return out;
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
      // The solver reports the error if it needs a limit there.
      m_limits[c].kind = Kind::kContinuous;
      m_limits[c].steps.clear();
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
  if (const auto* box = asComponentwise(constraint)) {
    if (box->hasScalePoints()) {
      const Vector &at = box->scalePositions(), &factor = box->scaleFactors();
      for (Eigen::Index i = 0; i < at.size();) {
        Eigen::Index last = i;  // of the points at the same position
        while (last + 1 < at.size() && at[last + 1] == at[i]) ++last;
        if (factor[last] != factor[i] && at[i] > m_start && at[i] < m_end)
          out.steps.push_back({at[i], factor[i] < factor[last]});
        i = last + 1;
        if (i < at.size() && factor[i] != factor[last] && at[i] > m_start && at[last] < m_end)
          out.kind = Kind::kContinuous;
      }
    } else {
      const Vector s = Vector::LinSpaced(kSamples, m_start, m_end);
      if (box->isScaled()) {
        Vector scales;
        box->evalScales(s, scales);
        Vector position(1), scale(1);
        out = search(scales.transpose(), [&](value_type at) -> const Vector& {
          position[0] = at;
          box->evalScales(position, scale);
          return scale;
        });
      } else {
        const Eigen::Index n = box->count();
        Vector limits(2 * n);
        auto limitsAt = [&](value_type at) -> const Vector& {
          box->limitsInto(at, limits.head(n), limits.tail(n));
          return limits;
        };
        Matrix samples(2 * n, kSamples);
        for (Eigen::Index i = 0; i < kSamples; ++i) samples.col(i) = limitsAt(s[i]);
        out = search(samples, limitsAt);
      }
    }
  } else {
    out.kind = Kind::kContinuous;
    auto searchNorm = [&](const auto* norm) {
      if (!norm) return;
      Vector limit(1);
      auto limitAt = [&](value_type at) -> const Vector& {
        limit[0] = norm->limitAt(at);
        return limit;
      };
      const Vector s = Vector::LinSpaced(kSamples, m_start, m_end);
      Matrix samples(1, kSamples);
      for (Eigen::Index i = 0; i < kSamples; ++i) samples.col(i) = limitAt(s[i]);
      out = search(samples, limitAt);
    };
    searchNorm(exactly<constraint::ToolVelocityNorm>(constraint));
    searchNorm(exactly<constraint::ToolAccelerationNorm>(constraint));
    searchNorm(exactly<constraint::ToolJerkNorm>(constraint));
  }
  if (out.kind == Kind::kConstant && !out.steps.empty()) out.kind = Kind::kSteps;
  return out;
}

// Finds the steps between samples that differ. `samples` has the limits at kSamples evenly spaced
// path positions, and `limitAt` returns them at any other one.
template <class LimitAt>
LimitSteps::Limits LimitSteps::search(const Matrix& samples, const LimitAt& limitAt) const {
  Limits out;
  const Vector s = Vector::LinSpaced(kSamples, m_start, m_end);
  Vector limit;
  for (Eigen::Index i = 0; i + 1 < kSamples; ++i) {
    const auto before = samples.col(i), after = samples.col(i + 1);
    if (sameLimits(before, after)) continue;
    value_type lo = s[i], hi = s[i + 1];
    // Most constraints share their steps. Try the known ones first.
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
      limit = limitAt(middle);
      if (sameLimits(limit, before)) {
        lo = middle;
      } else if (sameLimits(limit, after)) {
        hi = middle;
      } else {
        out.kind = Kind::kContinuous;
        out.steps.clear();
        return out;
      }
    }
    if (hi > m_start && hi < m_end)
      out.steps.push_back({hi, (before.array().abs() < after.array().abs()).any()});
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

std::vector<LimitSteps::GridStep> LimitSteps::gridSteps(std::size_t constraint) const {
  std::vector<GridStep> out;
  Eigen::Index i = 1;
  for (const Step& step : m_limits[constraint].steps) {
    while (i + 2 < m_grid.size() && 0.5 * (m_grid[i] + m_grid[i + 1]) < step.position) ++i;
    if (stepsAt(i) && isAt(i, step.position)) out.push_back({i, step.tighterBefore});
  }
  return out;
}

Vector LimitSteps::tighterSides(std::size_t constraint) const {
  Vector out = m_grid;
  for (const GridStep& step : gridSteps(constraint)) {
    const Eigen::Index i = step.gridpoint;
    out[i] += step.tighterBefore ? -kOneSidedOffset * (m_grid[i] - m_grid[i - 1])
                                 : kOneSidedOffset * (m_grid[i + 1] - m_grid[i]);
  }
  return out;
}

// Whether interior gridpoint i is a step at path position s.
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
