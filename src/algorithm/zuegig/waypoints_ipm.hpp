#pragma once

#include <cstddef>
#include <functional>
#include <memory>

namespace vegam::detail::zuegig {

struct WaypointsSectionLimits;

struct WaypointsIpmResult {
  bool ok{false};
  double duration{0.0};
  int iterations{0};
};

//! Writes the starting point of an attempt (0 or 1) for moving ends to rows 1..S-1 of v and a, and to h. Returns false if
//! there is none. It can violate the limits.
using WaypointsIpmStart = std::function<bool(int attempt, double* v, double* a, double* h)>;

//! Joint interior-point optimizer over all waypoint velocities and accelerations and all section durations.
/*!
 * Minimizes the sum of the section durations h_k. Within a section every joint moves with a small fixed number of
 * constant-jerk pieces of equal duration, so that velocity, acceleration and jerk are smooth functions of the states
 * (v, a) at both waypoints, of h_k, and of a few section-local accelerations. The Newton system is block tridiagonal
 * in the waypoints with blocks of size 2 * dofs, so an iteration is linear in the number of waypoints.
 */
class WaypointsIpm {
 public:
  WaypointsIpm();
  ~WaypointsIpm();

  //! pos: (S+1) x D, limits: S x D, states (v, a): (S+1) x D with fixed first and last rows. Rows 1..S-1 are outputs.
  //! tie_break: weight of a secondary cost on accelerations and velocity changes, relative to the duration. It
  //! determines the motion of joints that do not limit the duration. Larger values give shorter paths, but longer
  //! durations.
  //! moving_start: required unless the motion starts and ends at rest
  WaypointsIpmResult solve(size_t sections, size_t dofs, const double* pos,
                           const WaypointsSectionLimits* limits, double* v, double* a, double* h,
                           double tie_break, const WaypointsIpmStart& moving_start = {});

  //! Jerks of the equally long pieces of the last solution in one section, for the given boundary states.
  //! Returns the number of pieces, or zero if there are more than seven of them.
  int section_jerks(size_t section, size_t dof, double dp, double v0, double a0, double v1,
                    double a1, double h, double* jerk) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vegam::detail::zuegig
