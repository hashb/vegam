#pragma once

#include <cstddef>
#include <cstdint>

#include "profile.hpp"
#include "result.hpp"


namespace zuegig {

enum class Synchronization {
    Time,
    TimeIfNecessary,
    Phase,
    None,
};

namespace detail {

struct WaypointsSectionLimits {
    double v_min, v_max;
    double a_min, a_max;
    double j_max;
    double p_min, p_max;
};

struct WaypointsSolverCore;

WaypointsSolverCore* create_waypoints_solver_core(size_t dofs, size_t max_waypoints);
WaypointsSolverCore* clone_waypoints_solver_core(const WaypointsSolverCore* src);
void destroy_waypoints_solver_core(WaypointsSolverCore* ptr) noexcept;

struct WaypointsCoreBuffers {
    double* pos;
    double* p0_orig;
    double* v0_orig;
    double* a0_orig;
    double* target_v;
    double* target_a;
    uint8_t* is_enabled;
    WaypointsSectionLimits* lims;
    double* min_dur;
    double* dev_lim;
};

WaypointsCoreBuffers prepare_waypoints_solver_core(WaypointsSolverCore* core, size_t dofs,
                                                   size_t num_waypoints);

struct WaypointsSolveOptions {
    size_t num_dofs {0};
    size_t num_waypoints {0};
    Synchronization synchronization {Synchronization::Time};
    bool has_interrupt_duration {false};
    double interrupt_duration_us {0.0};
    bool has_pos_limits {false};
    bool has_path_dev_limit {false};
    bool try_resume {false};
    double duplicate_waypoint_threshold {1e-8};
    size_t number_global_steps {96};
    size_t number_local_steps {16};
    size_t number_smoothing_steps {0};
};

struct WaypointsSolveResult {
    Result status {Result::Error};
    double duration {0.0};
    const Profile* profiles {nullptr};
    const double* cumulative_times {nullptr};
    const double* indep_min_dur {nullptr};
    const char* error_msg {nullptr};
};

WaypointsSolveResult run_waypoints_solver_core(WaypointsSolverCore* core,
                                               const WaypointsSolveOptions& opt,
                                               bool& was_interrupted);

} // namespace detail
} // namespace zuegig
