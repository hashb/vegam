#pragma once

#include <array>
#include <cmath>
#include <cstddef>

#include "utils.hpp"


namespace zuegig {

//! Calculates (pre- or post-) profile to get current or final state below the limits
class BrakeProfile {
    static constexpr double eps {2.2e-14};

    void acceleration_brake(double v0, double a0, double vMax, double vMin, double aMax, double aMin, double jMax);
    void velocity_brake(double v0, double a0, double vMax, double vMin, double aMax, double aMin, double jMax);

public:
    //! Overall duration
    double duration {0.0};

    //! Profile information for a two-step profile
    std::array<double, 2> t {0.0, 0.0}, j {0.0, 0.0}, a {0.0, 0.0}, v {0.0, 0.0}, p {0.0, 0.0};

    BrakeProfile() = default;

    //! Calculate brake trajectory for third-order position interface
    void get_position_brake_trajectory(double v0, double a0, double vMax, double vMin, double aMax, double aMin, double jMax);

    //! Calculate brake trajectory for second-order position interface
    void get_second_order_position_brake_trajectory(double v0, double vMax, double vMin, double aMax, double aMin);

    //! Calculate brake trajectory for third-order velocity interface
    void get_velocity_brake_trajectory(double a0, double aMax, double aMin, double jMax);

    //! Calculate brake trajectory for second-order velocity interface
    void get_second_order_velocity_brake_trajectory();

    //! Finalize third-order braking by integrating along kinematic state
    void finalize(double& ps, double& vs, double& as) {
        if (t[0] <= 0.0 && t[1] <= 0.0) {
            duration = 0.0;
            return;
        }

        duration = t[0];
        p[0] = ps;
        v[0] = vs;
        a[0] = as;
        std::tie(ps, vs, as) = integrate(t[0], ps, vs, as, j[0]);

        if (t[1] > 0.0) {
            duration += t[1];
            p[1] = ps;
            v[1] = vs;
            a[1] = as;
            std::tie(ps, vs, as) = integrate(t[1], ps, vs, as, j[1]);
        }
    }

    //! Finalize second-order braking by integrating along kinematic state
    void finalize_second_order(double& ps, double& vs, double& as) {
        if (t[0] <= 0.0) {
            duration = 0.0;
            return;
        }

        duration = t[0];
        p[0] = ps;
        v[0] = vs;
        std::tie(ps, vs, as) = integrate(t[0], ps, vs, a[0], 0.0);
    }

    //! Scale brake profile in position and time
    void scale(double position_scale, double time_scale) {
        if (duration <= 0.0) {
            return;
        }
        const double inv_t = 1.0 / time_scale;
        const double v_scale = position_scale * inv_t;
        const double a_scale = v_scale * inv_t;
        const double j_scale = a_scale * inv_t;
        duration *= time_scale;
        for (size_t i = 0; i < 2; ++i) {
            t[i] *= time_scale;
            p[i] *= position_scale;
            v[i] *= v_scale;
            a[i] *= a_scale;
            j[i] *= j_scale;
        }
    }
};

} // namespace zuegig
