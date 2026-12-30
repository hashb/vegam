#pragma once

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <string>

#include "brake.hpp"
#include "roots.hpp"
#include "utils.hpp"


namespace zuegig {

//! Information about the extrema values
struct Bound {
    //! The minimum value / lower bound
    double min {std::numeric_limits<double>::infinity()};

    //! The maximum value / upper bound
    double max {-std::numeric_limits<double>::infinity()};

    //! Time when the minimum value is reached
    double t_min {0.0};

    //! Time when the maximum value is reached
    double t_max {0.0};

    Bound() = default;
    explicit Bound(double init): min(init), max(init), t_min(0.0), t_max(0.0) { }
};


//! @brief A single-dof kinematic profile with position, velocity, acceleration and jerk
//!
//! The class members are only available in the Zuegig Community Version.
class Profile {
    constexpr static double v_eps {1e-12};
    constexpr static double a_eps {1e-12};
    constexpr static double j_eps {1e-12};

    constexpr static double p_precision {1e-8};
    constexpr static double v_precision {1e-8};
    constexpr static double a_precision {1e-10};
    constexpr static double t_precision {1e-12};

    constexpr static double t_max {1e12};

public:
    std::array<double, 7> t {}, t_sum {}, j {};
    std::array<double, 8> a {}, v {}, p {};

    //! Brake sub-profiles
    BrakeProfile brake, accel;

    //! Target (final) kinematic state
    double pf {0.0}, vf {0.0}, af {0.0};

    enum class ReachedLimits { ACC0_ACC1_VEL, VEL, ACC0, ACC1, ACC0_ACC1, ACC0_VEL, ACC1_VEL, NONE } limits {ReachedLimits::NONE};
    enum class Direction { UP, DOWN } direction {Direction::UP};
    enum class ControlSigns { UDDU, UDUD } control_signs {ControlSigns::UDDU};


    // For third-order velocity interface
    template<ControlSigns control_signs, ReachedLimits limits>
    bool check_for_velocity(double jf, double aMax, double aMin) {
        if (!std::isfinite(jf) || !(t[0] >= 0.0)) {
            return false;
        }

        t_sum[0] = t[0];
        for (size_t i = 0; i < 6; ++i) {
            if (!(t[i+1] >= 0.0)) {
                return false;
            }

            t_sum[i+1] = t_sum[i] + t[i+1];
        }

        if constexpr (limits == ReachedLimits::ACC0) {
            if (t[1] < std::numeric_limits<double>::epsilon()) {
                return false;
            }
        }

        if (t_sum.back() > t_max) { // For numerical reasons, is that needed?
            return false;
        }

        if constexpr (control_signs == ControlSigns::UDDU) {
            j = {(t[0] > 0 ? jf : 0), 0, (t[2] > 0 ? -jf : 0), 0, (t[4] > 0 ? -jf : 0), 0, (t[6] > 0 ? jf : 0)};
        } else {
            j = {(t[0] > 0 ? jf : 0), 0, (t[2] > 0 ? -jf : 0), 0, (t[4] > 0 ? jf : 0), 0, (t[6] > 0 ? -jf : 0)};
        }

        for (size_t i = 0; i < 7; ++i) {
            a[i+1] = a[i] + t[i] * j[i];
            v[i+1] = v[i] + t[i] * (a[i] + t[i] * j[i] / 2);
            p[i+1] = p[i] + t[i] * (v[i] + t[i] * (a[i] / 2 + t[i] * j[i] / 6));
        }

        this->control_signs = control_signs;
        this->limits = limits;
        pf = p.back();

        direction = (aMax > 0) ? Profile::Direction::UP : Profile::Direction::DOWN;
        const double aUppLim = (direction == Profile::Direction::UP ? aMax : aMin) + a_eps;
        const double aLowLim = (direction == Profile::Direction::UP ? aMin : aMax) - a_eps;

        // Velocity limit can be broken in the beginning if both initial velocity and acceleration are too high
        // std::cout << std::setprecision(15) << "target: " << std::abs(p.back() - pf) << " " << std::abs(v.back() - vf) << " " << std::abs(a.back() - af) << " T: " << t_sum.back() << " " << to_string() << std::endl;
        return std::abs(v.back() - vf) < v_precision && std::abs(a.back() - af) < a_precision
            && a[1] >= aLowLim && a[3] >= aLowLim && a[5] >= aLowLim
            && a[1] <= aUppLim && a[3] <= aUppLim && a[5] <= aUppLim;
    }

    template<ControlSigns control_signs, ReachedLimits limits>
    inline bool check_for_velocity_with_timing(double, double jf, double aMax, double aMin) {
        // Time doesn't need to be checked as every profile has a: tf - ... equation
        return check_for_velocity<control_signs, limits>(jf, aMax, aMin); // && (std::abs(t_sum.back() - tf) < t_precision);
    }

    template<ControlSigns control_signs, ReachedLimits limits>
    inline bool check_for_velocity_with_timing(double tf, double jf, double aMax, double aMin, double jMax) {
        return (std::abs(jf) < std::abs(jMax) + j_eps) && check_for_velocity_with_timing<control_signs, limits>(tf, jf, aMax, aMin);
    }

    inline void set_boundary_for_velocity(double p0_new, double v0_new, double a0_new, double vf_new, double af_new) {
        a[0] = a0_new;
        v[0] = v0_new;
        p[0] = p0_new;
        af = af_new;
        vf = vf_new;
        pf = p0_new;
    }


    // For second-order velocity interface
    template<ControlSigns control_signs, ReachedLimits limits>
    bool check_for_second_order_velocity(double aUp) {
        // ReachedLimits::ACC0
        if (!std::isfinite(aUp) || !(t[1] >= 0.0)) {
            return false;
        }

        t_sum = {0, t[1], t[1], t[1], t[1], t[1], t[1]};
        if (t_sum.back() > t_max) { // For numerical reasons, is that needed?
            return false;
        }

        j = {0, 0, 0, 0, 0, 0, 0};
        a = {0, (t[1] > 0) ? aUp : 0, 0, 0, 0, 0, 0, af};
        for (size_t i = 0; i < 7; ++i) {
            v[i+1] = v[i] + t[i] * a[i];
            p[i+1] = p[i] + t[i] * (v[i] + t[i] * a[i] / 2);
        }

        this->control_signs = control_signs;
        this->limits = limits;
        pf = p.back();

        direction = (aUp > 0) ? Profile::Direction::UP : Profile::Direction::DOWN;

        // Velocity limit can be broken in the beginning if both initial velocity and acceleration are too high
        // std::cout << std::setprecision(15) << "target: " << std::abs(p.back() - pf) << " " << std::abs(v.back() - vf) << " " << std::abs(a.back() - af) << " T: " << t_sum.back() << " " << to_string() << std::endl;
        return std::abs(v.back() - vf) < v_precision;
    }

    template<ControlSigns control_signs, ReachedLimits limits>
    inline bool check_for_second_order_velocity_with_timing(double, double aUp) {
        // Time doesn't need to be checked as every profile has a: tf - ... equation
        return check_for_second_order_velocity<control_signs, limits>(aUp); // && (std::abs(t_sum.back() - tf) < t_precision);
    }

    template<ControlSigns control_signs, ReachedLimits limits>
    inline bool check_for_second_order_velocity_with_timing(double tf, double aUp, double aMax, double aMin) {
        return (aMin - a_eps < aUp) && (aUp < aMax + a_eps) && check_for_second_order_velocity_with_timing<control_signs, limits>(tf, aUp);
    }


    // For third-order position interface
    template<ControlSigns control_signs, ReachedLimits limits, bool set_limits = false>
    bool check(double jf, double vMax, double vMin, double aMax, double aMin) {
        if (!std::isfinite(jf) || !(t[0] >= 0.0)) {
            return false;
        }

        t_sum[0] = t[0];
        for (size_t i = 0; i < 6; ++i) {
            if (!(t[i+1] >= 0.0)) {
                return false;
            }

            t_sum[i+1] = t_sum[i] + t[i+1];
        }

        if constexpr (limits == ReachedLimits::ACC0_ACC1_VEL || limits == ReachedLimits::ACC0_VEL || limits == ReachedLimits::ACC1_VEL || limits == ReachedLimits::VEL) {
            if (t[3] < std::numeric_limits<double>::epsilon()) {
                return false;
            }
        }

        if constexpr (limits == ReachedLimits::ACC0 || limits == ReachedLimits::ACC0_ACC1) {
            if (t[1] < std::numeric_limits<double>::epsilon()) {
                return false;
            }
        }

        if constexpr (limits == ReachedLimits::ACC1 || limits == ReachedLimits::ACC0_ACC1) {
            if (t[5] < std::numeric_limits<double>::epsilon()) {
                return false;
            }
        }

        if (t_sum.back() > t_max) { // For numerical reasons, is that needed?
            return false;
        }

        if constexpr (control_signs == ControlSigns::UDDU) {
            j = {(t[0] > 0 ? jf : 0), 0, (t[2] > 0 ? -jf : 0), 0, (t[4] > 0 ? -jf : 0), 0, (t[6] > 0 ? jf : 0)};
        } else {
            j = {(t[0] > 0 ? jf : 0), 0, (t[2] > 0 ? -jf : 0), 0, (t[4] > 0 ? jf : 0), 0, (t[6] > 0 ? -jf : 0)};
        }

        direction = (vMax > 0) ? Profile::Direction::UP : Profile::Direction::DOWN;
        const double vUppLim = (direction == Profile::Direction::UP ? vMax : vMin) + v_eps;
        const double vLowLim = (direction == Profile::Direction::UP ? vMin : vMax) - v_eps;

        for (size_t i = 0; i < 7; ++i) {
            a[i+1] = a[i] + t[i] * j[i];
            v[i+1] = v[i] + t[i] * (a[i] + t[i] * j[i] / 2);
            p[i+1] = p[i] + t[i] * (v[i] + t[i] * (a[i] / 2 + t[i] * j[i] / 6));

            if constexpr (limits == ReachedLimits::ACC0_ACC1_VEL || limits == ReachedLimits::ACC0_ACC1 || limits == ReachedLimits::ACC0_VEL || limits == ReachedLimits::ACC1_VEL || limits == ReachedLimits::VEL) {
                if (i == 2) {
                    const double a_snap_tol = 1e-7 * std::max(1.0, std::max(std::abs(aMax), std::abs(aMin)));
                    if (std::abs(a[3]) > a_snap_tol) {
                        return false;
                    }
                    a[3] = 0.0;
                }
            }

            if constexpr (set_limits) {
                if constexpr (limits == ReachedLimits::ACC1) {
                    if (i == 2) {
                        a[3] = aMin;
                    }
                }

                if constexpr (limits == ReachedLimits::ACC0_ACC1) {
                    if (i == 0) {
                        a[1] = aMax;
                    }

                    if (i == 4) {
                        a[5] = aMin;
                    }
                }
            }

            const bool check_v_ext = (i > 1) || (v[0] <= vUppLim && v[0] >= vLowLim);
            if (check_v_ext && j[i] != 0.0 && a[i+1] * a[i] < -std::numeric_limits<double>::epsilon()) {
                const double v_a_zero = v[i] - (a[i] * a[i]) / (2 * j[i]);
                if (v_a_zero > vUppLim || v_a_zero < vLowLim) {
                    return false;
                }
            }
        }

        this->control_signs = control_signs;
        this->limits = limits;

        const double aUppLim = (direction == Profile::Direction::UP ? aMax : aMin) + a_eps;
        const double aLowLim = (direction == Profile::Direction::UP ? aMin : aMax) - a_eps;

        // Velocity limit can be broken in the beginning if both initial velocity and acceleration are too high
        // std::cout << std::setprecision(16) << "target: " << std::abs(p.back() - pf) << " " << std::abs(v.back() - vf) << " " << std::abs(a.back() - af) << " T: " << t_sum.back() << " " << to_string() << std::endl;
        return std::abs(p.back() - pf) < p_precision && std::abs(v.back() - vf) < v_precision && std::abs(a.back() - af) < a_precision
            && a[1] >= aLowLim && a[3] >= aLowLim && a[5] >= aLowLim
            && a[1] <= aUppLim && a[3] <= aUppLim && a[5] <= aUppLim
            && v[3] <= vUppLim && v[4] <= vUppLim && v[5] <= vUppLim && v[6] <= vUppLim
            && v[3] >= vLowLim && v[4] >= vLowLim && v[5] >= vLowLim && v[6] >= vLowLim;
    }

    template<ControlSigns control_signs, ReachedLimits limits>
    inline bool check_with_timing(double, double jf, double vMax, double vMin, double aMax, double aMin) {
        // Time doesn't need to be checked as every profile has a: tf - ... equation
        return check<control_signs, limits>(jf, vMax, vMin, aMax, aMin); // && (std::abs(t_sum.back() - tf) < t_precision);
    }

    template<ControlSigns control_signs, ReachedLimits limits>
    inline bool check_with_timing(double tf, double jf, double vMax, double vMin, double aMax, double aMin, double jMax) {
        return (std::abs(jf) < std::abs(jMax) + j_eps) && check_with_timing<control_signs, limits>(tf, jf, vMax, vMin, aMax, aMin);
    }

    inline void set_boundary(const Profile& profile) {
        a[0] = profile.a[0];
        v[0] = profile.v[0];
        p[0] = profile.p[0];
        af = profile.af;
        vf = profile.vf;
        pf = profile.pf;
        brake = profile.brake;
        accel = profile.accel;
    }

    inline void set_boundary(double p0_new, double v0_new, double a0_new, double pf_new, double vf_new, double af_new) {
        a[0] = a0_new;
        v[0] = v0_new;
        p[0] = p0_new;
        af = af_new;
        vf = vf_new;
        pf = pf_new;
    }


    // For second-order position interface
    template<ControlSigns control_signs, ReachedLimits limits>
    bool check_for_second_order(double aUp, double aDown, double vMax, double vMin) {
        if (!std::isfinite(aUp) || !std::isfinite(aDown) || !(t[0] >= 0.0)) {
            return false;
        }

        t_sum[0] = t[0];
        for (size_t i = 0; i < 6; ++i) {
            if (!(t[i+1] >= 0.0)) {
                return false;
            }

            t_sum[i+1] = t_sum[i] + t[i+1];
        }

        if (t_sum.back() > t_max) { // For numerical reasons, is that needed?
            return false;
        }

        j = {0, 0, 0, 0, 0, 0, 0};
        if constexpr (control_signs == ControlSigns::UDDU) {
            a = {(t[0] > 0 ? aUp : 0), 0, (t[2] > 0 ? aDown : 0), 0, (t[4] > 0 ? aDown : 0), 0, (t[6] > 0 ? aUp : 0), af};
        } else {
            a = {(t[0] > 0 ? aUp : 0), 0, (t[2] > 0 ? aDown : 0), 0, (t[4] > 0 ? aUp : 0), 0, (t[6] > 0 ? aDown : 0), af};
        }

        direction = (vMax > 0) ? Profile::Direction::UP : Profile::Direction::DOWN;
        const double vUppLim = (direction == Profile::Direction::UP ? vMax : vMin) + v_eps;
        const double vLowLim = (direction == Profile::Direction::UP ? vMin : vMax) - v_eps;

        for (size_t i = 0; i < 7; ++i) {
            v[i+1] = v[i] + t[i] * a[i];
            p[i+1] = p[i] + t[i] * (v[i] + t[i] * a[i] / 2);
        }

        this->control_signs = control_signs;
        this->limits = limits;

        // Velocity limit can be broken in the beginning if both initial velocity and acceleration are too high
        // std::cout << std::setprecision(16) << "target: " << std::abs(p.back() - pf) << " " << std::abs(v.back() - vf) << " " << std::abs(a.back() - af) << " T: " << t_sum.back() << " " << to_string() << std::endl;
        return std::abs(p.back() - pf) < p_precision && std::abs(v.back() - vf) < v_precision
            && v[2] <= vUppLim && v[3] <= vUppLim && v[4] <= vUppLim && v[5] <= vUppLim && v[6] <= vUppLim
            && v[2] >= vLowLim && v[3] >= vLowLim && v[4] >= vLowLim && v[5] >= vLowLim && v[6] >= vLowLim;
    }

    template<ControlSigns control_signs, ReachedLimits limits>
    inline bool check_for_second_order_with_timing(double, double aUp, double aDown, double vMax, double vMin) {
        // Time doesn't need to be checked as every profile has a: tf - ... equation
        return check_for_second_order<control_signs, limits>(aUp, aDown, vMax, vMin); // && (std::abs(t_sum.back() - tf) < t_precision);
    }

    template<ControlSigns control_signs, ReachedLimits limits>
    inline bool check_for_second_order_with_timing(double tf, double aUp, double aDown, double vMax, double vMin, double aMax, double aMin) {
        return (aMin - a_eps < aUp) && (aUp < aMax + a_eps) && (aMin - a_eps < aDown) && (aDown < aMax + a_eps) && check_for_second_order_with_timing<control_signs, limits>(tf, aUp, aDown, vMax, vMin);
    }


    // For first-order position interface
    template<ControlSigns control_signs, ReachedLimits limits>
    bool check_for_first_order(double vUp) {
        // ReachedLimits::VEL
        if (!std::isfinite(vUp) || !(t[3] >= 0.0)) {
            return false;
        }

        t_sum = {0, 0, 0, t[3], t[3], t[3], t[3]};
        if (t_sum.back() > t_max) { // For numerical reasons, is that needed?
            return false;
        }

        j = {0, 0, 0, 0, 0, 0, 0};
        a = {0, 0, 0, 0, 0, 0, 0, af};
        v = {0, 0, 0, t[3] > 0 ? vUp : 0, 0, 0, 0, vf};
        for (size_t i = 0; i < 7; ++i) {
            p[i+1] = p[i] + t[i] * (v[i] + t[i] * a[i] / 2);
        }

        this->control_signs = control_signs;
        this->limits = limits;

        direction = (vUp > 0) ? Profile::Direction::UP : Profile::Direction::DOWN;

        return std::abs(p.back() - pf) < p_precision;
    }

    template<ControlSigns control_signs, ReachedLimits limits>
    inline bool check_for_first_order_with_timing(double, double vUp) {
        // Time doesn't need to be checked as every profile has a: tf - ... equation
        return check_for_first_order<control_signs, limits>(vUp); // && (std::abs(t_sum.back() - tf) < t_precision);
    }

    template<ControlSigns control_signs, ReachedLimits limits>
    inline bool check_for_first_order_with_timing(double tf, double vUp, double vMax, double vMin) {
        return (vMin - v_eps < vUp) && (vUp < vMax + v_eps) && check_for_first_order_with_timing<control_signs, limits>(tf, vUp);
    }



    // Secondary features
    static void check_position_extremum(double t_ext, double t_sum, double t, double p, double v, double a, double j, Bound& ext) {
        if (0 < t_ext && t_ext < t) {
            double p_ext, a_ext;
            std::tie(p_ext, std::ignore, a_ext) = integrate(t_ext, p, v, a, j);
            if (a_ext > 0 && p_ext < ext.min) {
                ext.min = p_ext;
                ext.t_min = t_sum + t_ext;
            } else if (a_ext < 0 && p_ext > ext.max) {
                ext.max = p_ext;
                ext.t_max = t_sum + t_ext;
            }
        }
    }

    static void check_step_for_position_extremum(double t_sum, double t, double p, double v, double a, double j, Bound& ext) {
        if (p < ext.min) {
            ext.min = p;
            ext.t_min = t_sum;
        }
        if (p > ext.max) {
            ext.max = p;
            ext.t_max = t_sum;
        }

        if (j != 0) {
            const double D = a * a - 2 * j * v;
            const double d_eps = std::numeric_limits<double>::epsilon() * std::max(1.0, a * a);
            if (std::abs(D) <= d_eps) {
                check_position_extremum(-a / j, t_sum, t, p, v, a, j, ext);

            } else if (D > 0.0) {
                const double D_sqrt = std::sqrt(D);
                const double q = -a - std::copysign(D_sqrt, a);
                if (std::abs(q) > std::numeric_limits<double>::epsilon()) {
                    check_position_extremum(q / j, t_sum, t, p, v, a, j, ext);
                    check_position_extremum((2 * v) / q, t_sum, t, p, v, a, j, ext);
                } else {
                    check_position_extremum((-a - D_sqrt) / j, t_sum, t, p, v, a, j, ext);
                    check_position_extremum((-a + D_sqrt) / j, t_sum, t, p, v, a, j, ext);
                }
            }
        } else if (a != 0) {
            check_position_extremum(-v / a, t_sum, t, p, v, a, 0.0, ext);
        }
    }

    Bound get_position_extrema() const {
        Bound extrema;
        extrema.min = std::numeric_limits<double>::infinity();
        extrema.max = -std::numeric_limits<double>::infinity();
        extrema.t_min = 0.0;
        extrema.t_max = 0.0;

        if (brake.duration > 0.0) {
            if (brake.t[0] > 0.0) {
                check_step_for_position_extremum(0.0, brake.t[0], brake.p[0], brake.v[0], brake.a[0], brake.j[0], extrema);
            }
            if (brake.t[1] > 0.0) {
                check_step_for_position_extremum(brake.t[0], brake.t[1], brake.p[1], brake.v[1], brake.a[1], brake.j[1], extrema);
            }
        }

        double t_current_sum {0.0};
        for (size_t i = 0; i < 7; ++i) {
            if (i > 0) {
                t_current_sum = t_sum[i - 1];
            }
            check_step_for_position_extremum(t_current_sum + brake.duration, t[i], p[i], v[i], a[i], j[i], extrema);
        }

        if (pf < extrema.min) {
            extrema.min = pf;
            extrema.t_min = t_sum.back() + brake.duration;
        }
        if (pf > extrema.max) {
            extrema.max = pf;
            extrema.t_max = t_sum.back() + brake.duration;
        }

        return extrema;
    }

    static void check_step_for_velocity_extremum(double t_sum, double t, double v, double a, double j, Bound& ext) {
        if (v < ext.min) {
            ext.min = v;
            ext.t_min = t_sum;
        }
        if (v > ext.max) {
            ext.max = v;
            ext.t_max = t_sum;
        }

        if (j != 0.0 && t > 0.0) {
            const double t_ext = -a / j;
            if (0.0 < t_ext && t_ext < t) {
                const double v_ext = v + t_ext * (a + 0.5 * j * t_ext);
                if (v_ext < ext.min) {
                    ext.min = v_ext;
                    ext.t_min = t_sum + t_ext;
                }
                if (v_ext > ext.max) {
                    ext.max = v_ext;
                    ext.t_max = t_sum + t_ext;
                }
            }
        }
    }

    Bound get_velocity_extrema() const {
        Bound extrema;
        extrema.min = std::numeric_limits<double>::infinity();
        extrema.max = -std::numeric_limits<double>::infinity();
        extrema.t_min = 0.0;
        extrema.t_max = 0.0;

        if (brake.duration > 0.0) {
            if (brake.t[0] > 0.0) {
                check_step_for_velocity_extremum(0.0, brake.t[0], brake.v[0], brake.a[0], brake.j[0], extrema);
            }
            if (brake.t[1] > 0.0) {
                check_step_for_velocity_extremum(brake.t[0], brake.t[1], brake.v[1], brake.a[1], brake.j[1], extrema);
            }
        }

        double t_current_sum {0.0};
        for (size_t i = 0; i < 7; ++i) {
            if (i > 0) {
                t_current_sum = t_sum[i - 1];
            }
            check_step_for_velocity_extremum(t_current_sum + brake.duration, t[i], v[i], a[i], j[i], extrema);
        }

        if (vf < extrema.min) {
            extrema.min = vf;
            extrema.t_min = t_sum.back() + brake.duration;
        }
        if (vf > extrema.max) {
            extrema.max = vf;
            extrema.t_max = t_sum.back() + brake.duration;
        }

        return extrema;
    }

    bool get_first_state_at_position(double pt, double& time, double time_after=0.0) const {
        double t_cum = 0.0;
        const double p_tol = 16 * DBL_EPSILON * std::max(1.0, std::abs(pt));

        auto check_phase = [&](double dt, double p0, double v0, double a0, double j0) -> bool {
            if (dt <= 0.0) {
                return false;
            }
            const double t_end = t_cum + dt;
            if (t_end >= time_after) {
                const double local_start = std::max(0.0, time_after - t_cum);
                const double p_start = std::get<0>(integrate(local_start, p0, v0, a0, j0));
                if (std::abs(p_start - pt) <= p_tol) {
                    time = t_cum + local_start;
                    return true;
                }
                const double dt_tol = 16 * DBL_EPSILON * std::max(1.0, dt);
                for (const double _t: roots::solve_cubic(j0/6, a0/2, v0, p0 - pt)) {
                    if (local_start - dt_tol <= _t && _t <= dt + dt_tol) {
                        time = t_cum + std::clamp(_t, local_start, dt);
                        return true;
                    }
                }
            }
            t_cum = t_end;
            return false;
        };

        if (brake.duration > 0.0) {
            if (brake.t[0] > 0.0) {
                if (check_phase(brake.t[0], brake.p[0], brake.v[0], brake.a[0], brake.j[0])) {
                    return true;
                }
            }
            if (brake.t[1] > 0.0) {
                if (check_phase(brake.t[1], brake.p[1], brake.v[1], brake.a[1], brake.j[1])) {
                    return true;
                }
            }
        }

        for (size_t i = 0; i < 7; ++i) {
            if (check_phase(t[i], p[i], v[i], a[i], j[i])) {
                return true;
            }
        }

        const double t_end = t_sum.back() + brake.duration;
        if (std::abs(pf - pt) < 1e-9 * std::max(1.0, std::abs(pt)) && t_end >= time_after) {
            time = t_end;
            return true;
        }

        return false;
    }

    bool get_first_state_at_velocity(double vt, double& time, double time_after=0.0) const {
        double t_cum = 0.0;
        const double v_tol = 16 * DBL_EPSILON * std::max(1.0, std::abs(vt));

        auto check_phase = [&](double dt, double v0, double a0, double j0) -> bool {
            if (dt <= 0.0) {
                return false;
            }
            const double t_end = t_cum + dt;
            if (t_end >= time_after) {
                const double local_start = std::max(0.0, time_after - t_cum);
                const double v_start = v0 + local_start * (a0 + 0.5 * j0 * local_start);
                if (std::abs(v_start - vt) <= v_tol) {
                    time = t_cum + local_start;
                    return true;
                }
                const double dt_tol = 16 * DBL_EPSILON * std::max(1.0, dt);
                for (const double _t: roots::solve_cubic(0.0, 0.5 * j0, a0, v0 - vt)) {
                    if (local_start - dt_tol <= _t && _t <= dt + dt_tol) {
                        time = t_cum + std::clamp(_t, local_start, dt);
                        return true;
                    }
                }
            }
            t_cum = t_end;
            return false;
        };

        if (brake.duration > 0.0) {
            if (brake.t[0] > 0.0) {
                if (check_phase(brake.t[0], brake.v[0], brake.a[0], brake.j[0])) {
                    return true;
                }
            }
            if (brake.t[1] > 0.0) {
                if (check_phase(brake.t[1], brake.v[1], brake.a[1], brake.j[1])) {
                    return true;
                }
            }
        }

        for (size_t i = 0; i < 7; ++i) {
            if (check_phase(t[i], v[i], a[i], j[i])) {
                return true;
            }
        }

        const double t_end = t_sum.back() + brake.duration;
        if (std::abs(vf - vt) < 1e-9 * std::max(1.0, std::abs(vt)) && t_end >= time_after) {
            time = t_end;
            return true;
        }

        return false;
    }

    //! Scale profile in position and time
    void scale(double position_scale, double time_scale) {
        const double inv_t = 1.0 / time_scale;
        const double v_scale = position_scale * inv_t;
        const double a_scale = v_scale * inv_t;
        const double j_scale = a_scale * inv_t;

        for (size_t i = 0; i < 7; ++i) {
            t[i] *= time_scale;
            t_sum[i] *= time_scale;
            j[i] *= j_scale;
        }
        for (size_t i = 0; i < 8; ++i) {
            p[i] *= position_scale;
            v[i] *= v_scale;
            a[i] *= a_scale;
        }
        pf *= position_scale;
        vf *= v_scale;
        af *= a_scale;
        brake.scale(position_scale, time_scale);
        accel.scale(position_scale, time_scale);
    }

    std::string to_string() const {
        std::string result;
        switch (direction) {
            case Direction::UP: result += "UP_"; break;
            case Direction::DOWN: result += "DOWN_"; break;
        }
        switch (limits) {
            case ReachedLimits::ACC0_ACC1_VEL: result += "ACC0_ACC1_VEL"; break;
            case ReachedLimits::VEL: result += "VEL"; break;
            case ReachedLimits::ACC0: result += "ACC0"; break;
            case ReachedLimits::ACC1: result += "ACC1"; break;
            case ReachedLimits::ACC0_ACC1: result += "ACC0_ACC1"; break;
            case ReachedLimits::ACC0_VEL: result += "ACC0_VEL"; break;
            case ReachedLimits::ACC1_VEL: result += "ACC1_VEL"; break;
            case ReachedLimits::NONE: result += "NONE"; break;
        }
        switch (control_signs) {
            case ControlSigns::UDDU: result += "_UDDU"; break;
            case ControlSigns::UDUD: result += "_UDUD"; break;
        }
        return result;
    }
};

} // namespace zuegig
