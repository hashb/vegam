#pragma once

#include <cstddef>
#include <vector>

namespace vegam::detail::zuegig {

struct WaypointsSectionLimits;

//! Starting points of the optimizer for motions that do not start and end at rest.
/*!
 * Stretching the time of a motion until it fulfills its limits also changes the states at its ends,
 * so it only works between two states at rest. Here, the speed along the path is ramped from both
 * ends to a common speed in between, which gives the time at every waypoint. The states are those
 * of the motion with the least jerk at these times.
 */
class WaypointsStart {
 public:
  //! The arguments are the same as for WaypointsExact::set_problem(), and need to stay valid
  void set_problem(size_t sections, size_t dofs, const double* pos,
                   const WaypointsSectionLimits* limits, const double* v, const double* a);

  //! Follow the path from the exact states at both ends, slower where the limits would be violated.
  //! Writes rows 1..S-1 of v and a, and h. The result can violate the limits.
  void follow_path(double* v, double* a, double* h);

  //! Follow the path at the full speed divided by the slow-down. At both ends, only the part of the
  //! velocity along the path is used, so that the first and last section need another duration for
  //! the exact states.
  void follow_path_at(double slow_down, double* v, double* a, double* h);

 private:
  size_t S{0}, D{0};
  const double* pos_{nullptr};
  const WaypointsSectionLimits* limits_{nullptr};
  const double* v_{nullptr};
  const double* a_{nullptr};

  // Along the path: the length of a section is its duration at full speed, measured by the norm
  // over all DoFs
  std::vector<double> length_;
  double total_{0.0}, v_max_{0.0}, a_max_{0.0}, j_max_{0.0};
  double v0_{0.0}, v1_{0.0}, a0_{0.0},
      a1_{0.0};  // states at the ends, both towards the inner waypoints
  bool start_moves_{false}, end_moves_{false};

  std::vector<double> factor_, coupling_, slow_down_, best_v_, best_a_, best_h_;

  double component_along(size_t section, const double* x) const;
  void ramp_durations(double speed, double a0, double a1, double* h) const;
  void minimum_jerk_states(double* v, double* a, const double* h);
  double section_slow_down(size_t section, const double* v, const double* a, double h) const;
};

}  // namespace vegam::detail::zuegig
