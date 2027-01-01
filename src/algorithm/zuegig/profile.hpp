#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>

#include "utils.hpp"


namespace vegam::detail::zuegig {

//! Information about the extrema values
struct Bound {
    //! The minimum value / lower bound
    double min {std::numeric_limits<double>::infinity()};

    //! The maximum value / upper bound
    double max {-std::numeric_limits<double>::infinity()};
};


//! A single-dof kinematic profile with position, velocity, acceleration and jerk
class Profile {
    // Tolerances from Ruckig: eps for the limits, precision for the final state. They are absolute.
    // Time is in a unit in which the limits are of the order of 1 (see waypoints_calculator.cpp),
    // positions are in the unit of the caller.
    constexpr static double v_eps {1e-12};
    constexpr static double a_eps {1e-12};
    constexpr static double j_eps {1e-12};

    constexpr static double p_precision {1e-8};
    constexpr static double v_precision {1e-8};
    constexpr static double a_precision {1e-10};

    // Longest valid duration, also from Ruckig
    constexpr static double t_max {1e12};

public:
    std::array<double, 7> t {}, t_sum {}, j {};
    std::array<double, 8> a {}, v {}, p {};

    //! Target (final) kinematic state
    double pf {0.0}, vf {0.0}, af {0.0};

    enum class ReachedLimits { ACC0_ACC1_VEL, VEL, ACC0, ACC1, ACC0_ACC1, ACC0_VEL, ACC1_VEL, NONE };
    enum class Direction { UP, DOWN } direction {Direction::UP};
    enum class ControlSigns { UDDU, UDUD } control_signs {ControlSigns::UDDU};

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

        if (t_sum.back() > t_max) {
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

        const double aUppLim = (direction == Profile::Direction::UP ? aMax : aMin) + a_eps;
        const double aLowLim = (direction == Profile::Direction::UP ? aMin : aMax) - a_eps;

        return std::abs(p.back() - pf) < p_precision && std::abs(v.back() - vf) < v_precision && std::abs(a.back() - af) < a_precision
            && a[1] >= aLowLim && a[3] >= aLowLim && a[5] >= aLowLim
            && a[1] <= aUppLim && a[3] <= aUppLim && a[5] <= aUppLim
            && v[3] <= vUppLim && v[4] <= vUppLim && v[5] <= vUppLim && v[6] <= vUppLim
            && v[3] >= vLowLim && v[4] >= vLowLim && v[5] >= vLowLim && v[6] >= vLowLim;
    }

    template<ControlSigns control_signs, ReachedLimits limits>
    inline bool check_with_timing(double, double jf, double vMax, double vMin, double aMax, double aMin) {
        // Time doesn't need to be checked as every profile has a: tf - ... equation
        return check<control_signs, limits>(jf, vMax, vMin, aMax, aMin);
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
    }

    inline void set_boundary(double p0_new, double v0_new, double a0_new, double pf_new, double vf_new, double af_new) {
        a[0] = a0_new;
        v[0] = v0_new;
        p[0] = p0_new;
        af = af_new;
        vf = vf_new;
        pf = pf_new;
    }

    static void check_position_extremum(double t_ext, double t, double p, double v, double a, double j, Bound& ext) {
        if (0 < t_ext && t_ext < t) {
            double p_ext, a_ext;
            std::tie(p_ext, std::ignore, a_ext) = integrate(t_ext, p, v, a, j);
            if (a_ext > 0) {
                ext.min = std::min(ext.min, p_ext);
            } else if (a_ext < 0) {
                ext.max = std::max(ext.max, p_ext);
            }
        }
    }

    static void check_step_for_position_extremum(double t, double p, double v, double a, double j, Bound& ext) {
        ext.min = std::min(ext.min, p);
        ext.max = std::max(ext.max, p);

        if (j != 0) {
            const double D = a * a - 2 * j * v;
            const double d_eps = std::numeric_limits<double>::epsilon() * std::max(1.0, a * a);
            if (std::abs(D) <= d_eps) {
                check_position_extremum(-a / j, t, p, v, a, j, ext);

            } else if (D > 0.0) {
                const double D_sqrt = std::sqrt(D);
                const double q = -a - std::copysign(D_sqrt, a);
                if (std::abs(q) > std::numeric_limits<double>::epsilon()) {
                    check_position_extremum(q / j, t, p, v, a, j, ext);
                    check_position_extremum((2 * v) / q, t, p, v, a, j, ext);
                } else {
                    check_position_extremum((-a - D_sqrt) / j, t, p, v, a, j, ext);
                    check_position_extremum((-a + D_sqrt) / j, t, p, v, a, j, ext);
                }
            }
        } else if (a != 0) {
            check_position_extremum(-v / a, t, p, v, a, 0.0, ext);
        }
    }

    Bound get_position_extrema() const {
        Bound extrema;
        for (size_t i = 0; i < 7; ++i) {
            check_step_for_position_extremum(t[i], p[i], v[i], a[i], j[i], extrema);
        }
        extrema.min = std::min(extrema.min, pf);
        extrema.max = std::max(extrema.max, pf);
        return extrema;
    }
};

} // namespace vegam::detail::zuegig
