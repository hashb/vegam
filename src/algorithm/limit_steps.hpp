// Path positions where limits jump (e.g. slow-zone edges). Making every step a gridpoint
// keeps each interval's limits constant so stepped limits plan as cheaply as constant ones.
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
  LimitSteps(const LinearConstraintPtrs& constraints, const GeometricPath& path);

  bool anyContinuous() const { return m_anyContinuous; }
  bool onlySteps(std::size_t constraint) const {
    return m_limits[constraint].kind != Kind::kContinuous;
  }
  bool isStep(value_type s) const;
  const std::vector<value_type>& positions() const { return m_positions; }
  Vector addTo(const Vector& grid) const;

  void setGrid(const Vector& grid);
  bool constantInIntervals(std::size_t constraint) const {
    return m_limits[constraint].kind == Kind::kConstant ||
           (m_limits[constraint].kind == Kind::kSteps && m_onGrid);
  }
  bool constantInIntervals() const { return !m_anyContinuous && m_onGrid; }
  bool stepsAt(Eigen::Index i) const { return m_stepsAt[static_cast<std::size_t>(i)]; }

  struct GridStep {
    Eigen::Index gridpoint;
    bool tighterBefore;
    bool bothSides = false;
  };
  std::vector<GridStep> gridSteps(std::size_t constraint) const;
  std::vector<Eigen::Index> mixedGridSteps(std::size_t constraint) const;
  value_type before(Eigen::Index i) const;
  value_type after(Eigen::Index i) const;
  Vector tighterSides(std::size_t constraint) const;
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
    std::vector<Step> steps;
  };
  bool isAt(Eigen::Index i, value_type s) const;
  template <class F>
  void forEachGridStep(std::size_t constraint, F&& f) const;
  Limits find(const LinearConstraint& constraint) const;
  template <class LimitAt>
  Limits search(const Vector& s, const Matrix& samples, const LimitAt& limitAt,
                bool boxLimits = false) const;

  std::vector<Limits> m_limits;
  std::vector<value_type> m_positions;
  std::vector<value_type> m_breakpoints;
  value_type m_start = 0, m_end = 0;
  bool m_anyContinuous = false;
  Vector m_grid;
  std::vector<char> m_stepsAt;
  bool m_onGrid = true;
};

}  // namespace detail
}  // namespace vegam

#endif  // VEGAM_SRC_ALGORITHM_LIMIT_STEPS_HPP
