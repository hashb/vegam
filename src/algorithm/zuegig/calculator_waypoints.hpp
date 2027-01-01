#pragma once

#include <cstddef>
#include <limits>
#include <vector>

#include "profile.hpp"
#include "result.hpp"


namespace vegam::detail::zuegig {

struct WaypointsSectionLimits {
    double v_min, v_max;
    double a_min, a_max;
    double j_max;
    double p_min, p_max;
};

//! Motion through all waypoints from rest to rest. All limits have to be finite and to include zero, except for the
//! position limits, which are the same for all sections and include all waypoints.
struct WaypointsProblem {
    size_t num_dofs {0};
    std::vector<double> positions;              //!< waypoints x DoFs, including the first and last waypoint
    std::vector<WaypointsSectionLimits> limits; //!< sections x DoFs
    bool has_pos_limits {false};
    double max_path_deviation {std::numeric_limits<double>::infinity()};
    double duplicate_tolerance {1e-8};
    size_t global_steps {96};
    size_t local_steps {16};
    size_t smoothing_steps {0};
};

struct WaypointsSolution {
    Result status {Result::ErrorExecutionTimeCalculation};
    //! Sections with a motion. The others are between duplicate waypoints and have no duration.
    std::vector<size_t> sections;
    std::vector<Profile> profiles;        //!< moving sections x DoFs
    std::vector<double> cumulative_times; //!< end time of each moving section
};

WaypointsSolution solve_waypoints(const WaypointsProblem& problem);

} // namespace vegam::detail::zuegig
