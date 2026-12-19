// Helpers shared by the tool (Cartesian) constraints: axis selection and
// validation of the limits.
#ifndef VEGAM_SRC_CONSTRAINT_TOOL_AXES_HPP
#define VEGAM_SRC_CONSTRAINT_TOOL_AXES_HPP

#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <vegam/vegam.hpp>

namespace vegam {
namespace constraint {

inline void checkDuplicateToolAxes(const std::string& prefix,
                                   const std::vector<Eigen::Index>& axes) {
  for (std::size_t i = 0; i < axes.size(); ++i) {
    if (axes[i] < 0) throw std::invalid_argument(prefix + "negative axis index.");
    for (std::size_t j = i + 1; j < axes.size(); ++j)
      if (axes[i] == axes[j]) throw std::invalid_argument(prefix + "duplicate axis index.");
  }
}

inline void checkToolAxes(const char* name, Eigen::Index count,
                          const std::vector<Eigen::Index>& axes) {
  const std::string prefix = std::string(name) + ": ";
  if (!axes.empty() && static_cast<Eigen::Index>(axes.size()) != count)
    throw std::invalid_argument(prefix + "the limits must have one entry per constrained axis.");
  checkDuplicateToolAxes(prefix, axes);
}

inline void checkToolNormLimit(const char* name, const char* quantity, value_type limit,
                               const std::vector<Eigen::Index>& axes) {
  const std::string prefix = std::string(name) + ": ";
  // NaN fails the comparison; an infinite limit means no limit.
  if (!(limit >= 0))
    throw std::invalid_argument(prefix + "the " + quantity +
                                " limit must be a non-negative number.");
  checkDuplicateToolAxes(prefix, axes);
}

/// Components of the tool quantity `v` on the constrained axes (all of them
/// when `axes` is empty), checked against the number of limits (not checked
/// when negative).
inline Vector selectToolAxes(const char* name, const Vector& v,
                             const std::vector<Eigen::Index>& axes, Eigen::Index nlimits) {
  if (!v.allFinite())
    throw std::invalid_argument(std::string(name) +
                                ": the kinematics function returned values that "
                                "are not finite.");
  if (axes.empty()) {
    if (nlimits >= 0 && v.size() != nlimits)
      throw std::invalid_argument(std::string(name) + ": the kinematics function returned " +
                                  std::to_string(v.size()) + " components but there are " +
                                  std::to_string(nlimits) +
                                  " limits (set `axes` to constrain a subset).");
    if (v.size() == 0)
      throw std::invalid_argument(std::string(name) +
                                  ": the kinematics function returned an empty vector.");
    return v;
  }
  Vector out(axes.size());
  for (std::size_t k = 0; k < axes.size(); ++k) {
    if (axes[k] >= v.size())
      throw std::invalid_argument(std::string(name) + ": axis " + std::to_string(axes[k]) +
                                  " is out of range of the " + std::to_string(v.size()) +
                                  " components returned by the kinematics function.");
    out[k] = v[axes[k]];
  }
  return out;
}

inline void printToolAxes(std::ostream& os, const std::vector<Eigen::Index>& axes) {
  os << "    Axes: ";
  if (axes.empty()) {
    os << "all";
  } else {
    for (std::size_t k = 0; k < axes.size(); ++k) os << (k ? ", " : "") << axes[k];
  }
  os << "\n";
}

}  // namespace constraint
}  // namespace vegam

#endif
