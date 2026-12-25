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
bool sameScalar(value_type a, value_type b) {
  constexpr value_type kRounding = 1e-12;
  return a == b || std::abs(a - b) <= kRounding * std::min(std::abs(a), std::abs(b));
}

template <class A, class B>
bool sameLimits(const A& a, const B& b) {
  for (Eigen::Index j = 0; j < a.size(); ++j)
    if (!sameScalar(a[j], b[j])) return false;
  return true;
}

// Compares box limits [lower; upper] on the two sides of a step. Sets tighterBefore if any bound
// is tighter before the step, and bothSides if different bounds tighten on opposite sides.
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

void compareScaleStep(const constraint::ComponentwiseConstraint& box, value_type f0, value_type f1,
                      bool& tighterBefore, bool& bothSides) {
  const Eigen::Index n = box.count();
  Vector before(2 * n), after(2 * n);
  box.writeScaledBounds(f0, before.head(n), before.tail(n));
  box.writeScaledBounds(f1, after.head(n), after.tail(n));
  compareBoxStep(before, after, tighterBefore, bothSides);
}

// Null unless the limits of a constraint are those of the ComponentwiseConstraint. A derived class
// can override anything.
template <class... Constraints>
const constraint::ComponentwiseConstraint* asComponentwiseOf(const LinearConstraint& c) {
  const constraint::ComponentwiseConstraint* out = nullptr;
  ((out = out ? out : exactly<Constraints>(c)), ...);
  return out;
}

const constraint::ComponentwiseConstraint* asComponentwise(const LinearConstraint& c) {
  return asComponentwiseOf<constraint::JointVelocity, constraint::JointAcceleration,
                           constraint::JointJerk, constraint::JointTorque,
                           constraint::JointTorqueRate, constraint::ToolVelocity,
                           constraint::ToolAcceleration, constraint::ToolJerk>(c);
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
        if (factor[last] != factor[i] && at[i] > m_start && at[i] < m_end) {
          bool tighterBefore = false, bothSides = false;
          compareScaleStep(*box, factor[i], factor[last], tighterBefore, bothSides);
          out.steps.push_back({at[i], tighterBefore, bothSides});
        }
        i = last + 1;
        if (i < at.size() && factor[i] != factor[last] && at[i] > m_start && at[last] < m_end)
          out.kind = Kind::kContinuous;
      }
    } else {
      const Vector s = Vector::LinSpaced(kSamples, m_start, m_end);
      bool searchScales = false;
      if (box->isScaled()) {
        Vector lo(box->count()), hi(box->count());
        box->writeScaledBounds(1, lo, hi);
        searchScales = !(lo.array() > 0).any() && !(hi.array() < 0).any();
      }
      if (searchScales) {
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
        out = search(samples, limitsAt, /*boxLimits=*/true);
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
LimitSteps::Limits LimitSteps::search(const Matrix& samples, const LimitAt& limitAt,
                                      bool boxLimits) const {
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
    if (hi > m_start && hi < m_end) {
      bool tighterBefore = false, bothSides = false;
      if (boxLimits)
        compareBoxStep(before, after, tighterBefore, bothSides);
      else
        tighterBefore = before[0] < after[0];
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

std::vector<LimitSteps::GridStep> LimitSteps::gridSteps(std::size_t constraint) const {
  std::vector<GridStep> out;
  Eigen::Index i = 1;
  for (const Step& step : m_limits[constraint].steps) {
    while (i + 2 < m_grid.size() && 0.5 * (m_grid[i] + m_grid[i + 1]) < step.position) ++i;
    if (stepsAt(i) && isAt(i, step.position))
      out.push_back({i, step.tighterBefore, step.bothSides});
  }
  return out;
}

std::vector<Eigen::Index> LimitSteps::mixedGridSteps(std::size_t constraint) const {
  std::vector<Eigen::Index> out;
  for (const GridStep& step : gridSteps(constraint))
    if (step.bothSides) out.push_back(step.gridpoint);
  return out;
}

Vector LimitSteps::tighterSides(std::size_t constraint) const {
  Vector out = m_grid;
  for (const GridStep& step : gridSteps(constraint))
    out[step.gridpoint] = step.tighterBefore ? before(step.gridpoint) : after(step.gridpoint);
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
