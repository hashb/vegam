// Path positions where limits jump, e.g. at the edges of a slow zone.
//
// Limits that are constant between steps are as cheap to plan with as constant ones if every step
// is a gridpoint: each grid interval then has one limit, and the gridpoint gets the tighter side.
#ifndef VEGAM_SRC_ALGORITHM_LIMIT_STEPS_HPP
#define VEGAM_SRC_ALGORITHM_LIMIT_STEPS_HPP

#include <vector>
#include <vegam/constraint.hpp>
#include <vegam/geometric_path.hpp>

namespace vegam {
namespace detail {

class LimitSteps {
 public:
  LimitSteps() = default;
  // Reads the scale points of the built-in constraints, and samples their limit functions finely
  // enough to find every zone that the limit check has to enforce.
  LimitSteps(const LinearConstraintPtrs& constraints, const GeometricPath& path);

  // Whether some limit changes along the path other than in steps, or may do so.
  bool anyContinuous() const { return m_anyContinuous; }
  // Whether the limits of a constraint are constant between its steps.
  bool onlySteps(std::size_t constraint) const {
    return m_limits[constraint].kind != Kind::kContinuous;
  }
  bool isStep(value_type s) const;
  // Makes each step a gridpoint: moves a gridpoint that is close to it, or adds one. Skips steps
  // that are too close to another step, a path breakpoint or an end of the path.
  Vector addTo(const Vector& grid) const;

  // The other functions refer to this grid.
  void setGrid(const Vector& grid);
  // Whether the limits of a constraint, or of all of them, are constant inside each interval.
  bool constantInIntervals(std::size_t constraint) const {
    return m_limits[constraint].kind == Kind::kConstant ||
           (m_limits[constraint].kind == Kind::kSteps && m_onGrid);
  }
  bool constantInIntervals() const { return !m_anyContinuous && m_onGrid; }
  // Whether some limits step at gridpoint i.
  bool stepsAt(Eigen::Index i) const { return m_stepsAt[static_cast<std::size_t>(i)]; }
  // The steps of a constraint that are gridpoints.
  struct GridStep {
    Eigen::Index gridpoint;
    bool tighterBefore;
    bool bothSides = false;  // different bounds tighten on opposite sides of the step
  };
  std::vector<GridStep> gridSteps(std::size_t constraint) const;
  // Gridpoints where a constraint tightens some bounds before the step and others after.
  std::vector<Eigen::Index> mixedGridSteps(std::size_t constraint) const;
  // Path positions just before and just after interior gridpoint i.
  value_type before(Eigen::Index i) const;
  value_type after(Eigen::Index i) const;
  // The gridpoints, moved slightly to the side with the tighter limits where they step.
  Vector tighterSides(std::size_t constraint) const;
  // One path position in each part of the path between the steps of a constraint.
  std::vector<value_type> zones(std::size_t constraint) const;

 private:
  enum class Kind { kConstant, kSteps, kContinuous };
  struct Step {
    value_type position;
    bool tighterBefore;
    bool bothSides = false;
  };
  struct Limits {
    Kind kind = Kind::kConstant;
    std::vector<Step> steps;  // in order
  };
  bool isAt(Eigen::Index i, value_type s) const;
  Limits find(const LinearConstraint& constraint) const;
  template <class LimitAt>
  Limits search(const Vector& s, const Matrix& samples, const LimitAt& limitAt,
                bool boxLimits = false) const;

  std::vector<Limits> m_limits;         // of each constraint
  std::vector<value_type> m_positions;  // of all steps, in order
  std::vector<value_type> m_breakpoints;
  value_type m_start = 0, m_end = 0;
  bool m_anyContinuous = false;
  Vector m_grid;
  std::vector<char> m_stepsAt;  // of each gridpoint
  bool m_onGrid = true;
};

}  // namespace detail
}  // namespace vegam

#endif  // VEGAM_SRC_ALGORITHM_LIMIT_STEPS_HPP
