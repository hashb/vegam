#pragma once

#include <cstddef>
#include <memory>

namespace zuegig::detail {

struct WaypointsSectionLimits;

//! Tuning of the joint waypoint optimizer. The defaults suit all problem sizes.
struct WaypointsIpmOptions {
    int max_iterations {60};
    double relative_gap {3e-4};
    //! Weight of a secondary cost on accelerations and velocity changes, relative to the duration. It determines the
    //! motion of joints that do not limit the duration. Larger values give shorter paths, but longer durations.
    double tie_break {2e-3};
    bool verbose {false};
};

struct WaypointsIpmResult {
    bool ok {false};
    double duration {0.0};
    int iterations {0};
};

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
    WaypointsIpmResult solve(size_t sections, size_t dofs, const double* pos, const WaypointsSectionLimits* limits, double* v, double* a, double* h, const WaypointsIpmOptions& options = {});

    //! Jerks of the equally long pieces of the last solution in one section, for the given boundary states.
    //! Returns the number of pieces, or zero if there are more than seven of them.
    int section_jerks(size_t section, size_t dof, double dp, double v0, double a0, double v1, double a1, double h, double* jerk) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace zuegig::detail
