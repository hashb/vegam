#include "calculator_waypoints.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>
#include <vector>

#include "block.hpp"
#include "brake.hpp"
#include "position.hpp"
#include "profile.hpp"
#include "utils.hpp"


namespace zuegig::detail {

struct WaypointsSolverCore {
    using SectionLimits = WaypointsSectionLimits;

    static constexpr double kEps {std::numeric_limits<double>::epsilon()};
    static constexpr double kInf {std::numeric_limits<double>::infinity()};
    static constexpr double kLimitMargin {1e-9};
    static constexpr double kDurTieTol {1e-12};
    static constexpr size_t kMaxStates1D {11};
    static constexpr size_t kMaxJointStates {5};
    static constexpr double kMaxValidDuration {1e12};

    struct WaypointBounds {
        double v_min, v_max;
        double a_min, a_max;
        double v_min_prev, v_max_prev, j_prev;
        double v_min_next, v_max_next, j_next;
    };

    struct Interval {
        double left, right;
    };

    struct Range {
        double lo, hi;
    };

    //! Compact 40-byte timing summary of a Zuegig Block (avoids copying 3 full Profile structs in DP hot loops)
    struct LightBlock {
        double t_min {0.0};
        double a_l {0.0}, a_r {0.0};
        double b_l {0.0}, b_r {0.0};

        inline bool has_a() const { return a_l < a_r; }
        inline bool has_b() const { return b_l < b_r; }

        inline bool is_blocked(double t) const {
            return (t < t_min) || (a_l < t && t < a_r) || (b_l < t && t < b_r);
        }

        static inline LightBlock from_block(const Block& blk) {
            LightBlock lb;
            lb.t_min = blk.t_min;
            if (blk.a && blk.a->left < blk.a->right) {
                lb.a_l = blk.a->left;
                lb.a_r = blk.a->right;
            }
            if (blk.b && blk.b->left < blk.b->right) {
                lb.b_l = blk.b->left;
                lb.b_r = blk.b->right;
            }
            return lb;
        }
    };

    static inline bool lex_better(double d_a, double t_a, double d_b, double t_b) {
        const double tol = kDurTieTol * std::max({1.0, std::abs(d_a), std::abs(d_b)});
        if (d_a < d_b - tol) {
            return true;
        }
        if (d_a > d_b + tol) {
            return false;
        }
        const double tie_tol = 1e-13 * std::max({1.0, std::abs(t_a), std::abs(t_b)});
        return t_a < t_b - tie_tol;
    }

    static inline double v_at_a_zero(double v, double a, double j) {
        return v + (a * a) / (2.0 * j);
    }

    static inline bool is_state_feasible(double v, double a, const SectionLimits& lim, double tol_rel = 1e-9) {
        const double v_tol = tol_rel * std::max(1.0, std::max(std::abs(lim.v_min), std::abs(lim.v_max)));
        const double a_tol = tol_rel * std::max(1.0, std::max(std::abs(lim.a_min), std::abs(lim.a_max)));
        if (a > lim.a_max + a_tol || a < lim.a_min - a_tol) {
            return false;
        }
        if (v > lim.v_max + v_tol || v < lim.v_min - v_tol) {
            return false;
        }
        if (a > 0.0 && v_at_a_zero(v, a, lim.j_max) > lim.v_max + v_tol) {
            return false;
        }
        if (a < 0.0 && v_at_a_zero(v, a, -lim.j_max) < lim.v_min - v_tol) {
            return false;
        }
        return true;
    }

    static inline Range accel_interval_at_v(double v, const WaypointBounds& b) {
        constexpr double s = 1.0 - kLimitMargin;
        double a_hi = b.a_max * s;
        double a_lo = b.a_min * s;

        const double dv_hi_next = std::max(0.0, b.v_max_next - v);
        const double dv_lo_prev = std::max(0.0, v - b.v_min_prev);
        const double dv_hi_prev = std::max(0.0, b.v_max_prev - v);
        const double dv_lo_next = std::max(0.0, v - b.v_min_next);

        a_hi = std::min(a_hi, std::sqrt(2.0 * b.j_next * dv_hi_next) * s);
        a_hi = std::min(a_hi, std::sqrt(2.0 * b.j_prev * dv_lo_prev) * s);
        a_lo = std::max(a_lo, -std::sqrt(2.0 * b.j_prev * dv_hi_prev) * s);
        a_lo = std::max(a_lo, -std::sqrt(2.0 * b.j_next * dv_lo_next) * s);

        if (a_lo > a_hi) {
            return {0.0, 0.0};
        }
        return {a_lo, a_hi};
    }

    static inline void project_state(double& v, double& a, const WaypointBounds& b) {
        constexpr double s = 1.0 - kLimitMargin;
        v = std::clamp(v, b.v_min * s, b.v_max * s);
        const auto [a_lo, a_hi] = accel_interval_at_v(v, b);
        a = std::clamp(a, a_lo, a_hi);
    }

    static inline double push_unique(double* vals, size_t& count, size_t max_count, double x, double tol) {
        for (size_t i = 0; i < count; ++i) {
            if (std::abs(vals[i] - x) <= tol) {
                return vals[i];
            }
        }
        if (count < max_count) {
            vals[count++] = x;
        }
        return x;
    }

    static inline void push_unique_state(double* vs, double* as, size_t& count, size_t max_count, double v, double a, double v_tol, double a_tol) {
        for (size_t i = 0; i < count; ++i) {
            if (std::abs(vs[i] - v) <= v_tol && std::abs(as[i] - a) <= a_tol) {
                return;
            }
        }
        if (count < max_count) {
            vs[count] = v;
            as[count] = a;
            ++count;
        }
    }

    //! Provably admissible closed-form lower bound on third-order minimum time (excluding brake duration)
    static inline double lower_bound_1d(double dp, double v0, double a0, double v1, double a1, const SectionLimits& lim) {
        double t_lb = std::abs(a1 - a0) / lim.j_max;

        if (v1 > v0) {
            t_lb = std::max(t_lb, (v1 - v0) / lim.a_max);
        } else if (v1 < v0) {
            t_lb = std::max(t_lb, (v1 - v0) / lim.a_min);
        }

        if (dp != 0.0) {
            const bool pos = dp > 0.0;
            const double d_abs = pos ? dp : -dp;
            const double w0 = pos ? v0 : -v0;
            const double w1 = pos ? v1 : -v1;
            const double ap = pos ? lim.a_max : -lim.a_min;
            const double an = pos ? -lim.a_min : lim.a_max;
            const double vm = pos ? lim.v_max : -lim.v_min;
            t_lb = std::max(t_lb, d_abs / vm);
            const double neg0 = (w0 < 0.0) ? -w0 : 0.0;
            const double neg1 = (w1 < 0.0) ? -w1 : 0.0;
            const double u0 = (w0 > 0.0) ? w0 : 0.0;
            const double u1 = (w1 > 0.0) ? w1 : 0.0;
            const double t_pre = neg0 / ap + neg1 / an;
            const double d_eff = d_abs + (neg0 * neg0) / (2.0 * ap) + (neg1 * neg1) / (2.0 * an);
            if (d_eff >= (u0 * u0 - u1 * u1) / (2.0 * an)) {
                const double vp2 = (2.0 * ap * an * d_eff + an * u0 * u0 + ap * u1 * u1) / (ap + an);
                if (vp2 > 0.0) {
                    const double vp = std::sqrt(vp2);
                    if (vp >= u0 && vp >= u1) {
                        double t2;
                        if (vp <= vm) {
                            t2 = t_pre + (vp - u0) / ap + (vp - u1) / an;
                        } else {
                            const double d_acc = (vm * vm - u0 * u0) / (2.0 * ap);
                            const double d_dec = (vm * vm - u1 * u1) / (2.0 * an);
                            t2 = t_pre + (vm - u0) / ap + (vm - u1) / an + std::max(0.0, d_eff - d_acc - d_dec) / vm;
                        }
                        t_lb = std::max(t_lb, t2);
                    }
                }
            }
        }

        // Conservative rounding margin to guarantee zero false pruning
        return std::max(0.0, t_lb * (1.0 - 1e-8) - 1e-11);
    }

    static inline double next_unblocked_single(double t0, const LightBlock& blk) {
        double t = t0;
        for (int iter = 0; iter < 3; ++iter) {
            bool moved = false;
            if (blk.a_l < t && t < blk.a_r) {
                t = blk.a_r;
                moved = true;
            }
            if (blk.b_l < t && t < blk.b_r) {
                t = blk.b_r;
                moved = true;
            }
            if (!moved) {
                break;
            }
        }
        return t;
    }

    static inline double next_unblocked_with_list(double t0, const LightBlock& blk, const Interval* ivs, size_t n_ivs) {
        double t = t0;
        for (size_t pass = 0; pass <= n_ivs + 2; ++pass) {
            bool moved = false;
            if (blk.a_l < t && t < blk.a_r) {
                t = blk.a_r;
                moved = true;
            }
            if (blk.b_l < t && t < blk.b_r) {
                t = blk.b_r;
                moved = true;
            }
            for (size_t i = 0; i < n_ivs; ++i) {
                if (ivs[i].left >= t) {
                    break;
                }
                if (t < ivs[i].right) {
                    t = ivs[i].right;
                    moved = true;
                }
            }
            if (!moved) {
                break;
            }
        }
        return t;
    }

    static inline double next_unblocked_list_only(double t0, const Interval* ivs, size_t n_ivs) {
        double t = t0;
        for (size_t i = 0; i < n_ivs; ++i) {
            if (ivs[i].left >= t) {
                break;
            }
            if (t < ivs[i].right) {
                t = ivs[i].right;
            }
        }
        return t;
    }

    static inline double reachable_speed_pos(double dp, const SectionLimits& lim) {
        if (dp <= 0.0) {
            return 0.0;
        }
        const double v_acc = std::sqrt(2.0 * lim.a_max * dp);
        const double v_jerk = std::cbrt(lim.j_max * dp * dp);
        return std::min({lim.v_max, v_acc, v_jerk});
    }

    static inline double reachable_speed_neg(double dp, const SectionLimits& lim) {
        if (dp >= 0.0) {
            return 0.0;
        }
        const double ndp = -dp;
        const double v_acc = std::sqrt(2.0 * (-lim.a_min) * ndp);
        const double v_jerk = std::cbrt(lim.j_max * ndp * ndp);
        return -std::min({-lim.v_min, v_acc, v_jerk});
    }

    static inline double reachable_speed_run_pos(double dist, double v_cap, double a_lim, double j_lim) {
        if (dist <= 0.0) {
            return 0.0;
        }
        const double v_acc = std::sqrt(2.0 * a_lim * dist);
        const double v_jerk = std::cbrt(j_lim * dist * dist);
        return std::min({v_cap, v_acc, v_jerk});
    }

    static inline double reachable_speed_run_neg(double dist, double v_cap_neg, double a_lim_pos, double j_lim) {
        if (dist <= 0.0) {
            return 0.0;
        }
        const double v_acc = std::sqrt(2.0 * a_lim_pos * dist);
        const double v_jerk = std::cbrt(j_lim * dist * dist);
        return -std::min({-v_cap_neg, v_acc, v_jerk});
    }

    // Preallocated workspace (zero heap churn in hot loops)
    size_t max_waypoints_cap_ {0};
    size_t num_dofs_ {0};
    bool has_pos_limits_ {false};
    bool has_path_dev_limit_ {false};
    size_t number_smoothing_steps_ {0};

    std::vector<SectionLimits> limits_;        // [S * D]
    std::vector<double> pos_;                  // [(S + 1) * D]
    std::vector<WaypointBounds> wp_bounds_;    // [(N + 2) * D]
    std::vector<double> min_dur_;              // [S]
    std::vector<double> dev_lim_;              // [S]
    std::vector<size_t> enabled_dofs_;         // [<= D]
    std::vector<uint8_t> is_enabled_;          // [D]

    std::vector<BrakeProfile> brake_profiles_; // [D]
    std::vector<double> p0_orig_, v0_orig_, a0_orig_;
    std::vector<double> target_v_, target_a_;  // [D]
    std::vector<double> pb_, vb_, ab_;         // [D] post-brake initial state

    // Cumulative monotonic-run distances per (waypoint, dof)
    std::vector<double> run_prev_, run_next_;  // [(N + 2) * D]

    // Coupled C2 spline seed & Stage-3 collocation scratch (zero alloc in calculate!)
    std::vector<double> seed_h_;               // [S]
    std::vector<double> seed_h_best_;          // [S]
    std::vector<double> seed_ratio_;           // [S]
    std::vector<double> trid_sub_, trid_diag_, trid_sup_, trid_rhs_; // [N]
    std::vector<double> seed_v_, seed_a_;      // [(N + 2) * D]
    std::vector<double> spl_v1_, spl_a1_;      // [(N + 2) * D]
    std::vector<double> spl_v2_, spl_a2_;      // [(N + 2) * D]
    std::vector<double> spl_m0_, spl_mS_;      // [D]

    // Arc-length 3rd-order forward-backward kinematic seed scratch
    std::vector<double> seed_save_v_, seed_save_a_;   // [NP2 * D]
    std::vector<LightBlock> seed_save_blocks_;        // [S * D]
    std::vector<double> seed_save_tsync_;             // [S]
    std::vector<double> arc_ds_;               // [S]
    std::vector<double> arc_u_;                // [S * D]
    std::vector<double> arc_v_seg_;            // [S]
    std::vector<double> arc_a_pos_;            // [S]
    std::vector<double> arc_a_neg_;            // [S]
    std::vector<double> arc_j_;                // [S]
    std::vector<double> arc_qp_;               // [NP2 * D]
    std::vector<double> arc_qpp_;              // [NP2 * D]
    std::vector<double> arc_vcap_;             // [NP2]
    std::vector<double> arc_vcap_sub_;         // [NP2]
    std::vector<double> arc_vcap_eff_;         // [NP2]
    std::vector<double> arc_vfwd_;             // [NP2]
    std::vector<double> arc_afwd_;             // [NP2]
    std::vector<double> arc_vbwd_;             // [NP2]
    std::vector<double> arc_abwd_;             // [NP2]
    std::vector<double> arc_tfwd_;             // [S]
    std::vector<double> arc_tbwd_;             // [S]
    std::vector<uint8_t> arc_is_corner_;       // [NP2]

    // Exact 1D monotonic-run profile samples for Stage 1
    std::vector<double> run_prof_v_;           // [NP2]
    std::vector<double> run_prof_a_;           // [NP2]
    std::vector<uint8_t> run_prof_valid_;      // [NP2]

    // Incumbent trajectory states: [k * D + d], k = 0..N+1
    std::vector<double> cur_v_, cur_a_;
    std::vector<double> one_d_v_, one_d_a_;
    std::vector<LightBlock> blocks_;           // [S * D]
    std::vector<double> t_sync_;               // [S]

    // Candidate scratch buffers for Stage 1 / Stage 2
    std::vector<double> dp_v_, dp_a_;          // [(N + 2) * kMaxStates1D]
    std::vector<size_t> dp_count_;             // [N + 2]
    std::vector<double> dp_val_dur_;           // [(N + 2) * kMaxStates1D]
    std::vector<double> dp_val_tie_;           // [(N + 2) * kMaxStates1D]
    std::vector<size_t> dp_next_;              // [(N + 2) * kMaxStates1D]
    std::vector<size_t> dp_path_;              // [N + 2]
    std::vector<double> trial_v_, trial_a_;    // [N + 2]
    std::vector<LightBlock> trial_blocks_;     // [S]
    std::vector<double> trial_t_sync_;         // [S]

    // Other-axes envelope scratch for Stage 2
    std::vector<double> t_other_min_;          // [S]
    std::vector<double> sec_hr_;               // [S] per-section headroom for active-waypoint pruning
    std::vector<uint8_t> dof_tight_sec_;       // [S] whether excluded DoF is tight in section k
    std::vector<Interval> other_iv_;           // [S * 2 * D]
    std::vector<Interval> raw_iv_;             // [2 * D]
    std::vector<size_t> other_iv_count_;       // [S]
    std::vector<double> dof_headroom_;         // [D]
    std::vector<uint8_t> dof_is_tight_;        // [D]
    std::vector<size_t> dof_order_;            // [D]
    std::vector<Block> sec_full_blocks_;       // [D] preallocated for Stage 4 realization
    std::vector<double> drift_p_, drift_v_, drift_a_; // [D] preallocated for disabled DoFs

    // Joint multi-axis DP scratch for Stage 3
    std::vector<double> j_v_, j_a_;            // [(N + 2) * kMaxJointStates * D]
    std::vector<size_t> j_count_;              // [N + 2]
    std::vector<LightBlock> j_blocks_tmp_;     // [D]
    std::vector<LightBlock> j_cur_blocks_;     // [S * D]
    std::vector<double> j_cur_v_, j_cur_a_;    // [(N + 2) * D]
    std::vector<double> j_cur_tsync_;          // [S]

    // Collinear Phase-sync scratch
    std::vector<double> phase_u_;              // [D]
    std::vector<double> phase_s_;              // [N + 2]
    std::vector<SectionLimits> phase_lims_;    // [S]
    std::vector<WaypointBounds> phase_bounds_; // [N + 2]
    std::vector<double> phase_sv_, phase_sa_;  // [N + 2]
    std::vector<double> phase_rprev_, phase_rnext_; // [N + 2]
    std::vector<double> phase_new_ctrl_;       // [D]

    // Path deviation / positional-limit verification scratch
    mutable std::vector<double> dev_eval_p_;   // [D]
    std::vector<double> dev_times_;            // switch + sample timestamps
    std::vector<double> dev_vals_;             // cached deviation values at dev_times_
    std::vector<uint8_t> force_phase_sec_;     // [S]
    std::vector<double> sv_l_, sa_l_, sv_r_, sa_r_; // [D] preallocated bisection save buffers
    std::vector<double> phase_sec_u_;          // [D] collinear unit vector for single section

    // Duplicate-waypoint collapsing scratch (zero heap alloc in solve!)
    std::vector<size_t> dup_kept_;             // [<= S + 1]
    std::vector<size_t> dup_run_of_;           // [S + 1]
    std::vector<size_t> dup_bridge_sec_;       // [<= S]
    std::vector<double> dup_orig_pos_;         // [(S + 1) * D]
    std::vector<SectionLimits> dup_orig_lims_; // [S * D]
    std::vector<double> dup_orig_min_dur_;     // [S]
    std::vector<double> dup_orig_dev_lim_;     // [S]
    std::vector<Profile> dup_red_profiles_;    // [S * D]
    std::vector<double> dup_red_cum_times_;    // [S]
    std::vector<double> dup_knot_p_, dup_knot_v_, dup_knot_a_; // [D]

    // Flat output buffers (preallocated, zero heap churn)
    std::vector<Profile> out_profiles_;        // [S * D]
    std::vector<double> out_cum_times_;        // [S]

    // Reusable scratch Profile & Block (kept hot in L1)
    Profile scratch_profile_;
    Block scratch_block_;

    inline SectionLimits& lim_at(size_t k, size_t d) { return limits_[k * num_dofs_ + d]; }
    inline const SectionLimits& lim_at(size_t k, size_t d) const { return limits_[k * num_dofs_ + d]; }
    inline double& pos_at(size_t k, size_t d) { return pos_[k * num_dofs_ + d]; }
    inline const double& pos_at(size_t k, size_t d) const { return pos_[k * num_dofs_ + d]; }
    inline WaypointBounds& bnd_at(size_t k, size_t d) { return wp_bounds_[k * num_dofs_ + d]; }
    inline const WaypointBounds& bnd_at(size_t k, size_t d) const { return wp_bounds_[k * num_dofs_ + d]; }
    inline double& cv(size_t k, size_t d) { return cur_v_[k * num_dofs_ + d]; }
    inline double& ca(size_t k, size_t d) { return cur_a_[k * num_dofs_ + d]; }
    inline LightBlock& blk_at(size_t k, size_t d) { return blocks_[k * num_dofs_ + d]; }
    inline const LightBlock& blk_at(size_t k, size_t d) const { return blocks_[k * num_dofs_ + d]; }
    inline double& jv(size_t k, size_t m, size_t d) { return j_v_[(k * kMaxJointStates + m) * num_dofs_ + d]; }
    inline double& ja(size_t k, size_t m, size_t d) { return j_a_[(k * kMaxJointStates + m) * num_dofs_ + d]; }
    inline Profile& prof_at(size_t k, size_t d) { return out_profiles_[k * num_dofs_ + d]; }
    inline const Profile& prof_at(size_t k, size_t d) const { return out_profiles_[k * num_dofs_ + d]; }

    void ensure_capacity(size_t dofs, size_t max_wp) {
        if (dofs == num_dofs_ && max_wp <= max_waypoints_cap_ && !limits_.empty()) {
            return;
        }
        num_dofs_ = dofs;
        max_waypoints_cap_ = std::max(max_waypoints_cap_, max_wp);
        const size_t N = max_waypoints_cap_;
        const size_t S = N + 1;
        const size_t NP2 = N + 2;

        limits_.resize(S * dofs);
        pos_.resize((S + 1) * dofs);
        wp_bounds_.resize(NP2 * dofs);
        min_dur_.resize(S);
        dev_lim_.resize(S);
        enabled_dofs_.reserve(dofs);
        is_enabled_.resize(dofs);

        brake_profiles_.resize(dofs);
        p0_orig_.resize(dofs);
        v0_orig_.resize(dofs);
        a0_orig_.resize(dofs);
        target_v_.resize(dofs);
        target_a_.resize(dofs);
        pb_.resize(dofs);
        vb_.resize(dofs);
        ab_.resize(dofs);

        run_prev_.resize(NP2 * dofs);
        run_next_.resize(NP2 * dofs);

        seed_h_.resize(S);
        seed_h_best_.resize(S);
        seed_ratio_.resize(S);
        trid_sub_.resize(std::max<size_t>(1, N));
        trid_diag_.resize(std::max<size_t>(1, N));
        trid_sup_.resize(std::max<size_t>(1, N));
        trid_rhs_.resize(std::max<size_t>(1, N));
        seed_v_.resize(NP2 * dofs);
        seed_a_.resize(NP2 * dofs);
        spl_v1_.resize(NP2 * dofs);
        spl_a1_.resize(NP2 * dofs);
        spl_v2_.resize(NP2 * dofs);
        spl_a2_.resize(NP2 * dofs);
        spl_m0_.resize(dofs);
        spl_mS_.resize(dofs);

        seed_save_v_.resize(NP2 * dofs);
        seed_save_a_.resize(NP2 * dofs);
        seed_save_blocks_.resize(S * dofs);
        seed_save_tsync_.resize(S);
        arc_ds_.resize(S);
        arc_u_.resize(S * dofs);
        arc_v_seg_.resize(S);
        arc_a_pos_.resize(S);
        arc_a_neg_.resize(S);
        arc_j_.resize(S);
        arc_qp_.resize(NP2 * dofs);
        arc_qpp_.resize(NP2 * dofs);
        arc_vcap_.resize(NP2);
        arc_vcap_sub_.resize(NP2);
        arc_vcap_eff_.resize(NP2);
        arc_vfwd_.resize(NP2);
        arc_afwd_.resize(NP2);
        arc_vbwd_.resize(NP2);
        arc_abwd_.resize(NP2);
        arc_tfwd_.resize(S);
        arc_tbwd_.resize(S);
        arc_is_corner_.resize(NP2);

        run_prof_v_.resize(NP2);
        run_prof_a_.resize(NP2);
        run_prof_valid_.resize(NP2);

        cur_v_.resize(NP2 * dofs);
        cur_a_.resize(NP2 * dofs);
        one_d_v_.resize(NP2 * dofs);
        one_d_a_.resize(NP2 * dofs);
        blocks_.resize(S * dofs);
        t_sync_.resize(S);

        dp_v_.resize(NP2 * kMaxStates1D);
        dp_a_.resize(NP2 * kMaxStates1D);
        dp_count_.resize(NP2);
        dp_val_dur_.resize(NP2 * kMaxStates1D);
        dp_val_tie_.resize(NP2 * kMaxStates1D);
        dp_next_.resize(NP2 * kMaxStates1D);
        dp_path_.resize(NP2);
        trial_v_.resize(NP2);
        trial_a_.resize(NP2);
        trial_blocks_.resize(S);
        trial_t_sync_.resize(S);

        t_other_min_.resize(S);
        sec_hr_.resize(S);
        dof_tight_sec_.resize(S);
        other_iv_.resize(S * 2 * dofs);
        raw_iv_.resize(2 * dofs);
        other_iv_count_.resize(S);
        dof_headroom_.resize(dofs);
        dof_is_tight_.resize(dofs);
        dof_order_.resize(dofs);
        sec_full_blocks_.resize(dofs);
        drift_p_.resize(dofs);
        drift_v_.resize(dofs);
        drift_a_.resize(dofs);

        j_v_.resize(NP2 * kMaxJointStates * dofs);
        j_a_.resize(NP2 * kMaxJointStates * dofs);
        j_count_.resize(NP2);
        j_blocks_tmp_.resize(dofs);
        j_cur_blocks_.resize(S * dofs);
        j_cur_v_.resize(NP2 * dofs);
        j_cur_a_.resize(NP2 * dofs);
        j_cur_tsync_.resize(S);

        phase_u_.resize(dofs);
        phase_s_.resize(NP2);
        phase_lims_.resize(S);
        phase_bounds_.resize(NP2);
        phase_sv_.resize(NP2);
        phase_sa_.resize(NP2);
        phase_rprev_.resize(NP2);
        phase_rnext_.resize(NP2);
        phase_new_ctrl_.resize(dofs);

        dev_eval_p_.resize(dofs);
        dev_times_.reserve(32 + 9 * dofs);
        dev_vals_.reserve(32 + 9 * dofs);
        force_phase_sec_.resize(S);
        sv_l_.resize(dofs);
        sa_l_.resize(dofs);
        sv_r_.resize(dofs);
        sa_r_.resize(dofs);
        phase_sec_u_.resize(dofs);

        dup_kept_.reserve(S + 1);
        dup_run_of_.resize(S + 1);
        dup_bridge_sec_.reserve(S);
        dup_orig_pos_.resize((S + 1) * dofs);
        dup_orig_lims_.resize(S * dofs);
        dup_orig_min_dur_.resize(S);
        dup_orig_dev_lim_.resize(S);
        dup_red_profiles_.resize(S * dofs);
        dup_red_cum_times_.resize(S);
        dup_knot_p_.resize(dofs);
        dup_knot_v_.resize(dofs);
        dup_knot_a_.resize(dofs);

        out_profiles_.resize(S * dofs);
        out_cum_times_.resize(S);
    }

    inline bool check_profile_pos_limits(const Profile& prof, const SectionLimits& lim) const {
        if (!std::isfinite(lim.p_min) && !std::isfinite(lim.p_max)) {
            return true;
        }
        const Bound ext = prof.get_position_extrema();
        const double tol = 1e-7 * std::max({1.0, std::isfinite(lim.p_min) ? std::abs(lim.p_min) : 0.0, std::isfinite(lim.p_max) ? std::abs(lim.p_max) : 0.0});
        if (std::isfinite(lim.p_min) && ext.min < lim.p_min - tol) {
            return false;
        }
        if (std::isfinite(lim.p_max) && ext.max > lim.p_max + tol) {
            return false;
        }
        return true;
    }

    inline bool compute_block_1d(size_t k, size_t d, double v0, double a0, double v1, double a1, LightBlock& out_blk, bool enforce_pos_lim = true) {
        const auto& lim = lim_at(k, d);
        const double p0 = (k == 0) ? pb_[d] : pos_at(k, d);
        const double p1 = pos_at(k + 1, d);
        if (k == 0) {
            scratch_profile_.brake = brake_profiles_[d];
        } else {
            scratch_profile_.brake.duration = 0.0;
        }
        scratch_profile_.set_boundary(p0, v0, a0, p1, v1, a1);

        PositionThirdOrderStep1 step1 {p0, v0, a0, p1, v1, a1, lim.v_max, lim.v_min, lim.a_max, lim.a_min, lim.j_max};
        if (!step1.get_profile(scratch_profile_, scratch_block_)) {
            return false;
        }
        if (!std::isfinite(scratch_block_.t_min) || scratch_block_.t_min < 0.0 || scratch_block_.t_min > kMaxValidDuration) {
            return false;
        }
        if (has_pos_limits_ && enforce_pos_lim && !check_profile_pos_limits(scratch_block_.p_min, lim)) {
            return false;
        }
        out_blk = LightBlock::from_block(scratch_block_);
        return true;
    }

    inline bool compute_full_block_1d(size_t k, size_t d, double v0, double a0, double v1, double a1, Block& out_blk) {
        const auto& lim = lim_at(k, d);
        const double p0 = (k == 0) ? pb_[d] : pos_at(k, d);
        const double p1 = pos_at(k + 1, d);
        if (k == 0) {
            scratch_profile_.brake = brake_profiles_[d];
        } else {
            scratch_profile_.brake.duration = 0.0;
        }
        scratch_profile_.set_boundary(p0, v0, a0, p1, v1, a1);

        PositionThirdOrderStep1 step1 {p0, v0, a0, p1, v1, a1, lim.v_max, lim.v_min, lim.a_max, lim.a_min, lim.j_max};
        if (!step1.get_profile(scratch_profile_, out_blk)) {
            return false;
        }
        if (!std::isfinite(out_blk.t_min) || out_blk.t_min < 0.0 || out_blk.t_min > kMaxValidDuration) {
            return false;
        }
        return true;
    }

    inline bool compute_block_scalar(double dp, double v0, double a0, double v1, double a1, const SectionLimits& lim, LightBlock& out_blk) {
        scratch_profile_.brake.duration = 0.0;
        scratch_profile_.set_boundary(0.0, v0, a0, dp, v1, a1);

        PositionThirdOrderStep1 step1 {0.0, v0, a0, dp, v1, a1, lim.v_max, lim.v_min, lim.a_max, lim.a_min, lim.j_max};
        if (!step1.get_profile(scratch_profile_, scratch_block_)) {
            return false;
        }
        if (!std::isfinite(scratch_block_.t_min) || scratch_block_.t_min < 0.0 || scratch_block_.t_min > kMaxValidDuration) {
            return false;
        }
        out_blk = LightBlock::from_block(scratch_block_);
        return true;
    }

    inline bool compute_initial_brake(size_t d) {
        const auto& lim = lim_at(0, d);
        auto& brk = brake_profiles_[d];
        brk.get_position_brake_trajectory(v0_orig_[d], a0_orig_[d], lim.v_max, lim.v_min, lim.a_max, lim.a_min, lim.j_max);
        double ps = p0_orig_[d];
        double vs = v0_orig_[d];
        double as = a0_orig_[d];
        brk.finalize(ps, vs, as);

        const BrakeProfile orig_brk = brk;
        const double orig_ps = ps, orig_vs = vs, orig_as = as;

        if (!std::isfinite(ps) || !std::isfinite(vs) || !std::isfinite(as) || !std::isfinite(brk.duration) || brk.duration < 0.0) {
            brk.t = {0.0, 0.0};
            brk.j = {0.0, 0.0};
            brk.duration = 0.0;
            ps = p0_orig_[d];
            vs = v0_orig_[d];
            as = a0_orig_[d];

            auto try_safe_brake = [&](double j_sign, double a_target, double v_target, bool stop_at_v) -> bool {
                const double j0 = j_sign * lim.j_max;
                double t0 = (a_target - as) / j0;
                if (t0 < 0.0) {
                    t0 = 0.0;
                }
                if (stop_at_v) {
                    const double disc = as * as + 2.0 * j0 * (v_target - vs);
                    if (disc >= 0.0) {
                        const double t_hit = (-as + j_sign * std::sqrt(disc)) / j0;
                        if (t_hit >= 0.0 && t_hit < t0) {
                            t0 = t_hit;
                        }
                    }
                }
                double p1 = ps, v1 = vs, a1 = as;
                if (t0 > 0.0) {
                    std::tie(p1, v1, a1) = integrate(t0, ps, vs, as, j0);
                }
                double t1 = 0.0;
                if (std::abs(a1) > 0.0) {
                    if (v1 > lim.v_max && a1 < 0.0) {
                        t1 = (lim.v_max - v1) / a1;
                    } else if (v1 < lim.v_min && a1 > 0.0) {
                        t1 = (lim.v_min - v1) / a1;
                    }
                    if (t1 < 0.0 || !std::isfinite(t1)) {
                        t1 = 0.0;
                    }
                }
                double p2 = p1, v2 = v1, a2 = a1;
                if (t1 > 0.0) {
                    std::tie(p2, v2, a2) = integrate(t1, p1, v1, a1, 0.0);
                }
                if (std::isfinite(p2) && std::isfinite(v2) && std::isfinite(a2) && is_state_feasible(v2, a2, lim, 1e-6)) {
                    brk.t = {t0, t1};
                    brk.j = {j0, 0.0};
                    double pt = p0_orig_[d], vt = v0_orig_[d], at = a0_orig_[d];
                    brk.finalize(pt, vt, at);
                    ps = pt; vs = vt; as = at;
                    return true;
                }
                return false;
            };

            bool ok = false;
            if (as > lim.a_max) {
                ok = try_safe_brake(-1.0, 0.0, lim.v_max, false) || try_safe_brake(-1.0, lim.a_min, lim.v_max, false);
            } else if (as < lim.a_min) {
                ok = try_safe_brake(1.0, 0.0, lim.v_min, false) || try_safe_brake(1.0, lim.a_max, lim.v_min, false);
            } else if (vs > lim.v_max || (as > 0.0 && v_at_a_zero(vs, as, lim.j_max) > lim.v_max)) {
                ok = try_safe_brake(-1.0, lim.a_min, lim.v_max, false) || try_safe_brake(-1.0, 0.0, lim.v_max, false);
            } else if (vs < lim.v_min || (as < 0.0 && v_at_a_zero(vs, as, -lim.j_max) < lim.v_min)) {
                ok = try_safe_brake(1.0, lim.a_max, lim.v_min, false) || try_safe_brake(1.0, 0.0, lim.v_min, false);
            }
            if (!ok) {
                brk = orig_brk;
                ps = orig_ps; vs = orig_vs; as = orig_as;
                if (!std::isfinite(ps) || !std::isfinite(vs) || !std::isfinite(as)) {
                    return false;
                }
            }
        }

        pb_[d] = ps;
        vb_[d] = vs;
        ab_[d] = as;
        return true;
    }

    void compute_monotonic_runs(size_t N) {
        const size_t S = N + 1;
        for (size_t d : enabled_dofs_) {
            run_prev_[d] = 0.0;
            double acc_dist = 0.0;
            int prev_sign = 0;
            for (size_t k = 1; k <= N; ++k) {
                const double p_prev = (k == 1) ? pb_[d] : pos_at(k - 1, d);
                const double dp = pos_at(k, d) - p_prev;
                const int sgn = (dp > 1e-14) ? 1 : ((dp < -1e-14) ? -1 : 0);
                if (sgn == 0) {
                    acc_dist = 0.0;
                    prev_sign = 0;
                } else if (sgn == prev_sign) {
                    acc_dist += std::abs(dp);
                } else {
                    acc_dist = std::abs(dp);
                    if (k == 1) {
                        const auto& l0 = lim_at(0, d);
                        if (sgn > 0 && vb_[d] > 0.0) {
                            acc_dist += (vb_[d] * vb_[d]) / (2.0 * l0.a_max);
                        } else if (sgn < 0 && vb_[d] < 0.0) {
                            acc_dist += (vb_[d] * vb_[d]) / (2.0 * (-l0.a_min));
                        }
                    }
                    prev_sign = sgn;
                }
                run_prev_[k * num_dofs_ + d] = acc_dist;
            }

            run_next_[S * num_dofs_ + d] = 0.0;
            acc_dist = 0.0;
            prev_sign = 0;
            for (size_t k = N; k >= 1; --k) {
                const double dp = pos_at(k + 1, d) - pos_at(k, d);
                const int sgn = (dp > 1e-14) ? 1 : ((dp < -1e-14) ? -1 : 0);
                if (sgn == 0) {
                    acc_dist = 0.0;
                    prev_sign = 0;
                } else if (sgn == prev_sign) {
                    acc_dist += std::abs(dp);
                } else {
                    acc_dist = std::abs(dp);
                    if (k == N) {
                        const auto& ln = lim_at(N, d);
                        const double vf = cv(S, d);
                        if (sgn > 0 && vf > 0.0) {
                            acc_dist += (vf * vf) / (2.0 * (-ln.a_min));
                        } else if (sgn < 0 && vf < 0.0) {
                            acc_dist += (vf * vf) / (2.0 * ln.a_max);
                        }
                    }
                    prev_sign = sgn;
                }
                run_next_[k * num_dofs_ + d] = acc_dist;
            }
        }
    }

    void solve_subchain_c2_spline_dof(size_t c0, size_t c1, size_t d, size_t S_total,
                                      const double* h, double* out_v, double* out_a,
                                      double& out_m0, double& out_mS) {
        const size_t sub_S = c1 - c0;
        const size_t sub_N = sub_S - 1;
        const size_t D = num_dofs_;
        const double p0 = (c0 == 0) ? pb_[d] : pos_at(c0, d);
        const double v0 = (c0 == 0) ? vb_[d] : 0.0;
        const double a0 = (c0 == 0) ? ab_[d] : 0.0;
        const double vS = (c1 == S_total) ? cv(S_total, d) : 0.0;
        const double aS = (c1 == S_total) ? ca(S_total, d) : 0.0;

        out_v[c0 * D + d] = v0;
        out_a[c0 * D + d] = a0;
        out_v[c1 * D + d] = vS;
        out_a[c1 * D + d] = aS;

        if (sub_N == 0) {
            out_m0 = 0.5 * (a0 + aS);
            out_mS = out_m0;
            return;
        }

        if (sub_N == 1) {
            const double h0 = h[c0];
            const double h1 = h[c0 + 1];
            const double p1 = pos_at(c0 + 1, d);
            const double p2 = pos_at(c0 + 2, d);
            const double lhs = (h0 + h1) / 6.0;
            const double rhs = 2.0 * (p2 - p1) / h1 - 2.0 * (p1 - p0) / h0
                + v0 - vS + (h0 / 6.0) * a0 + (h1 / 6.0) * aS;
            const double a1 = (lhs > 1e-30) ? (rhs / lhs) : 0.0;
            out_a[(c0 + 1) * D + d] = a1;
            out_v[(c0 + 1) * D + d] = 2.0 * (p1 - p0) / h0 - v0 - (h0 / 6.0) * a0 + (h0 / 6.0) * a1;
        } else {
            trid_sub_[0] = 0.0;
            trid_diag_[0] = h[c0] / 6.0 + h[c0 + 1] / 3.0;
            trid_sup_[0] = h[c0 + 1] / 6.0;
            trid_rhs_[0] = (pos_at(c0 + 2, d) - pos_at(c0 + 1, d)) / h[c0 + 1]
                - 2.0 * (pos_at(c0 + 1, d) - p0) / h[c0]
                + v0 + (h[c0] / 6.0) * a0;

            for (size_t i = 1; i + 1 < sub_N; ++i) {
                const size_t k = c0 + i + 1;
                trid_sub_[i] = h[k - 1] / 6.0;
                trid_diag_[i] = (h[k - 1] + h[k]) / 3.0;
                trid_sup_[i] = h[k] / 6.0;
                trid_rhs_[i] = (pos_at(k + 1, d) - pos_at(k, d)) / h[k]
                    - (pos_at(k, d) - pos_at(k - 1, d)) / h[k - 1];
            }

            trid_sub_[sub_N - 1] = h[c1 - 2] / 6.0;
            trid_diag_[sub_N - 1] = h[c1 - 2] / 3.0 + h[c1 - 1] / 6.0;
            trid_sup_[sub_N - 1] = 0.0;
            trid_rhs_[sub_N - 1] = 2.0 * (pos_at(c1, d) - pos_at(c1 - 1, d)) / h[c1 - 1]
                - (pos_at(c1 - 1, d) - pos_at(c1 - 2, d)) / h[c1 - 2]
                - vS + (h[c1 - 1] / 6.0) * aS;

            for (size_t i = 1; i < sub_N; ++i) {
                const double w = trid_sub_[i] / trid_diag_[i - 1];
                trid_diag_[i] -= w * trid_sup_[i - 1];
                trid_rhs_[i] -= w * trid_rhs_[i - 1];
            }
            out_a[(c0 + sub_N) * D + d] = trid_rhs_[sub_N - 1] / trid_diag_[sub_N - 1];
            for (size_t i = sub_N - 1; i-- > 0;) {
                out_a[(c0 + i + 1) * D + d] = (trid_rhs_[i] - trid_sup_[i] * out_a[(c0 + i + 2) * D + d]) / trid_diag_[i];
            }
            out_v[(c0 + 1) * D + d] = 2.0 * (pos_at(c0 + 1, d) - p0) / h[c0]
                - v0 - (h[c0] / 6.0) * a0 + (h[c0] / 6.0) * out_a[(c0 + 1) * D + d];
            for (size_t k = 2; k < sub_S; ++k) {
                const size_t idx = c0 + k;
                out_v[idx * D + d] = (pos_at(idx, d) - pos_at(idx - 1, d)) / h[idx - 1]
                    + (h[idx - 1] / 6.0) * (out_a[(idx - 1) * D + d] + 2.0 * out_a[idx * D + d]);
            }
        }

        const double h0 = h[c0];
        const double hS = h[c1 - 1];
        out_m0 = (4.0 / (h0 * h0)) * (pos_at(c0 + 1, d) - p0 - h0 * v0)
            - (5.0 / 6.0) * a0 - (1.0 / 6.0) * out_a[(c0 + 1) * D + d];
        out_mS = (4.0 / (hS * hS)) * (hS * vS - (pos_at(c1, d) - pos_at(c1 - 1, d)))
            - (5.0 / 6.0) * aS - (1.0 / 6.0) * out_a[(c1 - 1) * D + d];
    }

    double eval_c2_spline_ratios(size_t c0, size_t c1, double margin,
                                 double h_cap_first, double h_cap_last, bool cap_ends) {
        const size_t D = num_dofs_;
        double max_r = 0.0;
        for (size_t k = c0; k < c1; ++k) {
            const double hk = seed_h_[k];
            double rk = 0.0;
            for (size_t d : enabled_dofs_) {
                const auto& lim = lim_at(k, d);
                const double vmax = margin * lim.v_max;
                const double vmin = margin * lim.v_min;
                const double amax = margin * lim.a_max;
                const double amin = margin * lim.a_min;
                const double jmax = margin * lim.j_max;

                auto check_v = [&](double vk) {
                    if (vk > 0.0) {
                        rk = std::max(rk, vk / vmax);
                    } else if (vk < 0.0) {
                        rk = std::max(rk, vk / vmin);
                    }
                };
                auto check_a = [&](double ak) {
                    if (ak > 0.0) {
                        rk = std::max(rk, std::sqrt(ak / amax));
                    } else if (ak < 0.0) {
                        rk = std::max(rk, std::sqrt(ak / amin));
                    }
                };
                auto check_vaz = [&](double vk, double ak) {
                    const double vaz = vk + ak * std::abs(ak) / (2.0 * lim.j_max);
                    if (vaz > vmax) {
                        rk = std::max(rk, vaz / vmax);
                    } else if (vaz < vmin) {
                        rk = std::max(rk, vaz / vmin);
                    }
                };

                const double v_l = seed_v_[k * D + d];
                const double a_l = seed_a_[k * D + d];
                const double v_r = seed_v_[(k + 1) * D + d];
                const double a_r = seed_a_[(k + 1) * D + d];

                if (k == c0) {
                    const double d2 = 0.5 * hk;
                    const double m0 = spl_m0_[d];
                    const double j1 = (m0 - a_l) / d2;
                    const double j2 = (a_r - m0) / d2;
                    rk = std::max(rk, std::cbrt(std::max(std::abs(j1), std::abs(j2)) / jmax));
                    check_a(m0);
                    check_v(v_l + 0.5 * d2 * (a_l + m0));
                } else if (k + 1 == c1) {
                    const double d2 = 0.5 * hk;
                    const double mS = spl_mS_[d];
                    const double j1 = (mS - a_l) / d2;
                    const double j2 = (a_r - mS) / d2;
                    rk = std::max(rk, std::cbrt(std::max(std::abs(j1), std::abs(j2)) / jmax));
                    check_a(mS);
                    check_v(v_l + 0.5 * d2 * (a_l + mS));
                } else {
                    const double jk = (a_r - a_l) / hk;
                    rk = std::max(rk, std::cbrt(std::abs(jk) / jmax));
                    if (a_l * a_r < 0.0 && std::abs(jk) > 1e-14) {
                        const double t_ext = -a_l / jk;
                        if (t_ext > 0.0 && t_ext < hk) {
                            check_v(v_l + a_l * t_ext + 0.5 * jk * t_ext * t_ext);
                        }
                    }
                }

                if (k > c0) {
                    check_v(v_l);
                    check_a(a_l);
                    check_vaz(v_l, a_l);
                }
                if (k + 1 < c1) {
                    check_v(v_r);
                    check_a(a_r);
                    check_vaz(v_r, a_r);
                }
            }
            seed_ratio_[k] = rk;
            if (!cap_ends || (k > c0 && k + 1 < c1)
                || (k == c0 && seed_h_[c0] < h_cap_first)
                || (k + 1 == c1 && seed_h_[c1 - 1] < h_cap_last)) {
                max_r = std::max(max_r, rk);
            }
        }
        return max_r;
    }

    bool build_coupled_kinematic_seed(size_t N) {
        const size_t S = N + 1;
        const size_t D = num_dofs_;

        double max_brake_dur = 0.0;
        for (size_t d : enabled_dofs_) {
            max_brake_dur = std::max(max_brake_dur, brake_profiles_[d].duration);
        }

        double h_cap_first = 0.0;
        double h_cap_last = 0.0;
        for (size_t k = 0; k < S; ++k) {
            double hmin = (k == 0) ? std::max(0.0, min_dur_[0] - max_brake_dur) : min_dur_[k];
            for (size_t d : enabled_dofs_) {
                const auto& lim = lim_at(k, d);
                const double p_prev = (k == 0) ? pb_[d] : pos_at(k, d);
                const double dp = pos_at(k + 1, d) - p_prev;
                if (dp > 0.0) {
                    hmin = std::max(hmin, dp / lim.v_max);
                } else if (dp < 0.0) {
                    hmin = std::max(hmin, (-dp) / (-lim.v_min));
                }
                if (std::abs(dp) > 1e-14) {
                    hmin = std::max(hmin, 0.25 * std::cbrt(std::abs(dp) / lim.j_max));
                }
                if (k == 0) {
                    const double lb0 = lower_bound_1d(dp, vb_[d], ab_[d], 0.0, 0.0, lim);
                    h_cap_first = std::max(h_cap_first, lb0 + 2.0 * std::abs(vb_[d]) / std::min(lim.a_max, -lim.a_min));
                }
                if (k + 1 == S) {
                    const double lbS = lower_bound_1d(dp, 0.0, 0.0, cv(S, d), ca(S, d), lim);
                    h_cap_last = std::max(h_cap_last, lbS + 2.0 * std::abs(cv(S, d)) / std::min(lim.a_max, -lim.a_min));
                }
            }
            seed_h_[k] = std::max(hmin, 1e-5);
        }
        h_cap_first = std::max({h_cap_first * 3.0, seed_h_[0] * 4.0, 0.5});
        h_cap_last = std::max({h_cap_last * 3.0, seed_h_[S - 1] * 4.0, 0.5});

        auto eval_spline_ratios = [&]() -> double {
            for (size_t d : enabled_dofs_) {
                solve_subchain_c2_spline_dof(0, S, d, S, seed_h_.data(), seed_v_.data(), seed_a_.data(), spl_m0_[d], spl_mS_[d]);
            }
            return eval_c2_spline_ratios(0, S, 0.992, h_cap_first, h_cap_last, true);
        };

        constexpr int kMaxIter = 16;
        for (int it = 0; it < kMaxIter; ++it) {
            const double max_r = eval_spline_ratios();
            if (it >= 6 && max_r <= 1.0) {
                break;
            }
            for (size_t k = 0; k < S; ++k) {
                double r_s = seed_ratio_[k];
                if (k > 0 && k + 1 < S) {
                    r_s = 0.25 * seed_ratio_[k - 1] + 0.5 * seed_ratio_[k] + 0.25 * seed_ratio_[k + 1];
                } else if (k > 0) {
                    r_s = 0.3 * seed_ratio_[k - 1] + 0.7 * seed_ratio_[k];
                } else if (k + 1 < S) {
                    r_s = 0.7 * seed_ratio_[k] + 0.3 * seed_ratio_[k + 1];
                }

                double factor;
                if (it < 6) {
                    factor = std::clamp(std::pow(std::max(r_s, 0.25), 0.72), 0.72, 2.2);
                } else {
                    const double r_hi = std::max(seed_ratio_[k], 0.5 * (seed_ratio_[k] + r_s));
                    factor = (r_hi > 1.0) ? std::min(1.8, r_hi * 1.01) : 1.0;
                }
                const double h_floor = (k == 0) ? std::max(1e-5, min_dur_[0] - max_brake_dur) : std::max(1e-5, min_dur_[k]);
                double h_new = std::max(h_floor, seed_h_[k] * factor);
                if (k == 0) {
                    h_new = std::min(h_new, h_cap_first);
                } else if (k + 1 == S) {
                    h_new = std::min(h_new, h_cap_last);
                }
                seed_h_[k] = h_new;
            }
        }
        eval_spline_ratios();

        for (size_t k = 1; k <= N; ++k) {
            double dev_scale = 1.0;
            if (has_path_dev_limit_) {
                const double dlim = std::min(dev_lim_[k - 1], dev_lim_[k]);
                if (std::isfinite(dlim)) {
                    double l2_l = 0.0, l2_r = 0.0, dot_lr = 0.0;
                    for (size_t d : enabled_dofs_) {
                        const double p_prev = (k == 1) ? p0_orig_[d] : pos_at(k - 1, d);
                        const double dl = pos_at(k, d) - p_prev;
                        const double dr = pos_at(k + 1, d) - pos_at(k, d);
                        l2_l += dl * dl;
                        l2_r += dr * dr;
                        dot_lr += dl * dr;
                    }
                    const double len_l = std::sqrt(l2_l);
                    const double len_r = std::sqrt(l2_r);
                    const bool non_collinear = (len_l > 1e-12 && len_r > 1e-12 && dot_lr < (1.0 - 1e-10) * len_l * len_r);
                    if (dlim == 0.0 && non_collinear) {
                        dev_scale = 0.0;
                    } else if (dlim > 0.0 && len_l > 1e-12 && len_r > 1e-12) {
                        double dot_vl = 0.0, dot_vr = 0.0;
                        for (size_t d : enabled_dofs_) {
                            const double p_prev = (k == 1) ? p0_orig_[d] : pos_at(k - 1, d);
                            const double vk = seed_v_[k * D + d];
                            dot_vl += vk * (pos_at(k, d) - p_prev);
                            dot_vr += vk * (pos_at(k + 1, d) - pos_at(k, d));
                        }
                        double vp_l2 = 0.0, vp_r2 = 0.0;
                        double a_eff = kInf;
                        for (size_t d : enabled_dofs_) {
                            const double p_prev = (k == 1) ? p0_orig_[d] : pos_at(k - 1, d);
                            const double ul = (pos_at(k, d) - p_prev) / len_l;
                            const double ur = (pos_at(k + 1, d) - pos_at(k, d)) / len_r;
                            const double vk = seed_v_[k * D + d];
                            const double cl = vk - (dot_vl / len_l) * ul;
                            const double cr = vk - (dot_vr / len_r) * ur;
                            vp_l2 += cl * cl;
                            vp_r2 += cr * cr;
                            const auto& b = bnd_at(k, d);
                            a_eff = std::min(a_eff, std::min(b.a_max, -b.a_min));
                        }
                        const double vp = std::sqrt(std::max(vp_l2, vp_r2));
                        if (vp > 1e-12 && std::isfinite(a_eff) && a_eff > 0.0) {
                            dev_scale = std::min(1.0, std::sqrt(2.0 * a_eff * dlim) / vp);
                        }
                    }
                }
            }
            const double dev_scale2 = dev_scale * dev_scale;
            for (size_t d : enabled_dofs_) {
                double v = dev_scale * seed_v_[k * D + d];
                double a = dev_scale2 * seed_a_[k * D + d];
                project_state(v, a, bnd_at(k, d));
                seed_v_[k * D + d] = v;
                seed_a_[k * D + d] = a;
            }
        }
        return true;
    }

    static inline double advance_3rd_order_step(double v0, double a0, double ds, double v_lim, double a_lim, double j_lim, double& v1, double& a1) {
        if (v_lim <= 0.0 || a_lim <= 0.0 || j_lim <= 0.0 || ds <= 0.0) {
            v1 = 0.0;
            a1 = 0.0;
            return 0.0;
        }
        if (v0 >= v_lim) {
            v1 = v_lim;
            a1 = 0.0;
            return ds / v_lim;
        }
        a0 = std::max(0.0, std::min({a0, a_lim, std::sqrt(std::max(0.0, 2.0 * j_lim * (v_lim - v0)))}));
        const double a_peak = std::min(a_lim, std::sqrt(std::max(0.0, j_lim * (v_lim - v0) + 0.5 * a0 * a0)));
        const double t1 = std::max(0.0, (a_peak - a0) / j_lim);
        const double t3 = std::max(0.0, a_peak / j_lim);
        const double dv1 = a0 * t1 + 0.5 * j_lim * t1 * t1;
        const double dv3 = 0.5 * j_lim * t3 * t3;
        const double t2 = (a_peak > 1e-12) ? std::max(0.0, (v_lim - v0 - dv1 - dv3) / a_peak) : 0.0;

        const std::array<double, 3> ts {t1, t2, t3};
        const std::array<double, 3> js {j_lim, 0.0, -j_lim};
        double rem = ds;
        double v = v0;
        double a = a0;
        double t_el = 0.0;
        for (size_t ph = 0; ph < 3; ++ph) {
            const double T = ts[ph];
            if (T <= 0.0) {
                continue;
            }
            const double j = js[ph];
            const double dp_ph = T * (v + T * (0.5 * a + (j / 6.0) * T));
            if (rem <= dp_ph) {
                double lo = 0.0;
                double hi = T;
                for (int bi = 0; bi < 40; ++bi) {
                    const double mid = 0.5 * (lo + hi);
                    const double dp_m = mid * (v + mid * (0.5 * a + (j / 6.0) * mid));
                    if (dp_m < rem) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                const double t = 0.5 * (lo + hi);
                v1 = std::min(v_lim, v + a * t + 0.5 * j * t * t);
                a1 = std::max(0.0, a + j * t);
                return t_el + t;
            }
            rem -= dp_ph;
            t_el += T;
            v = v + a * T + 0.5 * j * T * T;
            a = std::max(0.0, a + j * T);
        }
        v1 = v_lim;
        a1 = 0.0;
        return t_el + rem / v_lim;
    }

    bool build_arc_length_seed(size_t N) {
        if (N < 2) {
            return false;
        }
        const size_t S = N + 1;
        const size_t D = num_dofs_;
        constexpr double s = 0.99;

        for (size_t k = 0; k < S; ++k) {
            double ds2 = 0.0;
            for (size_t d : enabled_dofs_) {
                const double p_prev = (k == 0) ? pb_[d] : pos_at(k, d);
                const double dp = pos_at(k + 1, d) - p_prev;
                ds2 += dp * dp;
            }
            const double ds = std::sqrt(ds2);
            arc_ds_[k] = ds;
            if (ds <= 1e-12) {
                for (size_t d : enabled_dofs_) {
                    arc_u_[k * D + d] = 0.0;
                }
                arc_v_seg_[k] = 0.0;
                arc_a_pos_[k] = 0.0;
                arc_a_neg_[k] = 0.0;
                arc_j_[k] = 0.0;
                continue;
            }

            double v_seg = kInf;
            double a_pos = kInf;
            double a_neg = kInf;
            double j_seg = kInf;
            for (size_t d : enabled_dofs_) {
                const double p_prev = (k == 0) ? pb_[d] : pos_at(k, d);
                const double u_d = (pos_at(k + 1, d) - p_prev) / ds;
                arc_u_[k * D + d] = u_d;
                const auto& lim = lim_at(k, d);
                const double au = std::abs(u_d);
                if (au > 1e-12) {
                    if (u_d > 0.0) {
                        v_seg = std::min(v_seg, s * lim.v_max / u_d);
                        a_pos = std::min(a_pos, s * lim.a_max / u_d);
                        a_neg = std::min(a_neg, s * (-lim.a_min) / u_d);
                    } else {
                        v_seg = std::min(v_seg, s * lim.v_min / u_d);
                        a_pos = std::min(a_pos, s * lim.a_min / u_d);
                        a_neg = std::min(a_neg, s * (-lim.a_max) / u_d);
                    }
                    j_seg = std::min(j_seg, s * lim.j_max / au);
                }
            }
            if (min_dur_[k] > 0.0) {
                v_seg = std::min(v_seg, ds / min_dur_[k]);
            }
            arc_v_seg_[k] = std::isfinite(v_seg) ? std::max(0.0, v_seg) : 0.0;
            arc_a_pos_[k] = std::isfinite(a_pos) ? std::max(0.0, a_pos) : 0.0;
            arc_a_neg_[k] = std::isfinite(a_neg) ? std::max(0.0, a_neg) : 0.0;
            arc_j_[k] = std::isfinite(j_seg) ? std::max(0.0, j_seg) : 0.0;
        }

        arc_is_corner_[0] = 1;
        arc_is_corner_[S] = 1;
        for (size_t k = 1; k <= N; ++k) {
            const double ds_l = arc_ds_[k - 1];
            const double ds_r = arc_ds_[k];
            if (ds_l <= 1e-12 || ds_r <= 1e-12) {
                arc_is_corner_[k] = 1;
                arc_vcap_[k] = 0.0;
                for (size_t d : enabled_dofs_) {
                    arc_qp_[k * D + d] = 0.0;
                    arc_qpp_[k * D + d] = 0.0;
                }
                continue;
            }
            const double inv_sum = 1.0 / (ds_l + ds_r);
            double cos_turn = 0.0;
            for (size_t d : enabled_dofs_) {
                const double ul = arc_u_[(k - 1) * D + d];
                const double ur = arc_u_[k * D + d];
                arc_qp_[k * D + d] = (ds_r * ul + ds_l * ur) * inv_sum;
                arc_qpp_[k * D + d] = 2.0 * (ur - ul) * inv_sum;
                cos_turn += ul * ur;
            }
            const bool zero_dev_corner = has_path_dev_limit_
                && (dev_lim_[k - 1] == 0.0 || dev_lim_[k] == 0.0)
                && cos_turn < 1.0 - 1e-10;
            bool straddled_corner = false;
            if (cos_turn < 0.9) {
                if (k >= 2 && arc_ds_[k - 2] > 1e-12) {
                    double dot2 = 0.0;
                    for (size_t d : enabled_dofs_) {
                        dot2 += arc_u_[(k - 2) * D + d] * arc_u_[k * D + d];
                    }
                    if (dot2 <= 0.35) {
                        straddled_corner = true;
                    }
                }
                if (!straddled_corner && k + 1 < S && arc_ds_[k + 1] > 1e-12) {
                    double dot2 = 0.0;
                    for (size_t d : enabled_dofs_) {
                        dot2 += arc_u_[(k - 1) * D + d] * arc_u_[(k + 1) * D + d];
                    }
                    if (dot2 <= 0.35) {
                        straddled_corner = true;
                    }
                }
            }
            if (cos_turn <= 0.5 || zero_dev_corner || straddled_corner) {
                arc_is_corner_[k] = 1;
                arc_vcap_[k] = 0.0;
                continue;
            }

            arc_is_corner_[k] = 0;
            double vcap = std::min(arc_v_seg_[k - 1], arc_v_seg_[k]);
            for (size_t d : enabled_dofs_) {
                const auto& b = bnd_at(k, d);
                const double qpd = arc_qp_[k * D + d];
                if (qpd > 1e-12) {
                    vcap = std::min(vcap, s * b.v_max / qpd);
                } else if (qpd < -1e-12) {
                    vcap = std::min(vcap, s * b.v_min / qpd);
                }
                const double qppd = arc_qpp_[k * D + d];
                if (std::abs(qppd) > 1e-12) {
                    const double a_eff = (qppd > 0.0) ? b.a_max : -b.a_min;
                    vcap = std::min(vcap, std::sqrt(std::max(0.0, 0.95 * a_eff / std::abs(qppd))));
                }
            }

            if (has_path_dev_limit_) {
                const double dlim = std::min(dev_lim_[k - 1], dev_lim_[k]);
                if (std::isfinite(dlim)) {
                    if (dlim <= 0.0 && cos_turn < 1.0 - 1e-10) {
                        vcap = 0.0;
                    } else if (dlim > 0.0) {
                        double dot_ql = 0.0;
                        double dot_qr = 0.0;
                        double a_eff = kInf;
                        for (size_t d : enabled_dofs_) {
                            const double qpd = arc_qp_[k * D + d];
                            dot_ql += qpd * arc_u_[(k - 1) * D + d];
                            dot_qr += qpd * arc_u_[k * D + d];
                            const auto& b = bnd_at(k, d);
                            a_eff = std::min(a_eff, std::min(b.a_max, -b.a_min));
                        }
                        double vp_l2 = 0.0;
                        double vp_r2 = 0.0;
                        for (size_t d : enabled_dofs_) {
                            const double qpd = arc_qp_[k * D + d];
                            const double cl = qpd - dot_ql * arc_u_[(k - 1) * D + d];
                            const double cr = qpd - dot_qr * arc_u_[k * D + d];
                            vp_l2 += cl * cl;
                            vp_r2 += cr * cr;
                        }
                        const double vp_perp = std::sqrt(std::max(vp_l2, vp_r2));
                        if (std::isfinite(a_eff) && a_eff > 0.0) {
                            if (vp_perp > 1e-12) {
                                vcap = std::min(vcap, std::sqrt(2.0 * a_eff * dlim) / vp_perp);
                            }
                            if (1.0 - cos_turn > 1e-12) {
                                vcap = std::min(vcap, std::sqrt(2.0 * a_eff * dlim / (1.0 - cos_turn)));
                            }
                        }
                    }
                }
            }

            arc_vcap_[k] = std::max(0.0, vcap);
        }

        double v_start_proj = 0.0;
        double a_start_proj = 0.0;
        if (arc_ds_[0] > 1e-12) {
            for (size_t d : enabled_dofs_) {
                v_start_proj += vb_[d] * arc_u_[d];
                a_start_proj += ab_[d] * arc_u_[d];
            }
        }
        double v_end_proj = 0.0;
        double a_end_proj = 0.0;
        if (arc_ds_[S - 1] > 1e-12) {
            for (size_t d : enabled_dofs_) {
                v_end_proj += cv(S, d) * arc_u_[(S - 1) * D + d];
                a_end_proj += ca(S, d) * arc_u_[(S - 1) * D + d];
            }
        }
        arc_vcap_[0] = std::clamp(v_start_proj, 0.0, arc_v_seg_[0]);
        arc_vcap_[S] = std::clamp(v_end_proj, 0.0, arc_v_seg_[S - 1]);

        bool has_finite_dev = false;
        if (has_path_dev_limit_) {
            for (size_t k = 0; k < S; ++k) {
                if (std::isfinite(dev_lim_[k])) {
                    has_finite_dev = true;
                    break;
                }
            }
        }
        const int max_dev_iters = has_finite_dev ? 4 : 1;
        double max_brake_dur = 0.0;
        for (size_t d : enabled_dofs_) {
            max_brake_dur = std::max(max_brake_dur, brake_profiles_[d].duration);
        }

        auto run_fwd_bwd_subchain = [&](size_t c0, size_t c1, const double* vc) {
            arc_vfwd_[c0] = vc[c0];
            arc_afwd_[c0] = (c0 == 0) ? std::clamp(a_start_proj, 0.0, arc_a_pos_[0]) : 0.0;
            for (size_t k = c0; k < c1; ++k) {
                if (arc_ds_[k] <= 1e-12) {
                    arc_vfwd_[k + 1] = 0.0;
                    arc_afwd_[k + 1] = 0.0;
                    arc_tfwd_[k] = 0.0;
                    continue;
                }
                const double v_ceil = (vc[k + 1] > 0.0) ? std::min(arc_v_seg_[k], vc[k + 1]) : arc_v_seg_[k];
                double v_next = 0.0;
                double a_next = 0.0;
                arc_tfwd_[k] = advance_3rd_order_step(arc_vfwd_[k], arc_afwd_[k], arc_ds_[k], v_ceil, arc_a_pos_[k], arc_j_[k], v_next, a_next);
                if (v_next > vc[k + 1]) {
                    v_next = vc[k + 1];
                    a_next = 0.0;
                }
                arc_vfwd_[k + 1] = v_next;
                arc_afwd_[k + 1] = a_next;
            }

            arc_vbwd_[c1] = vc[c1];
            arc_abwd_[c1] = (c1 == S) ? std::clamp(-a_end_proj, 0.0, arc_a_neg_[S - 1]) : 0.0;
            for (size_t k = c1; k-- > c0;) {
                if (arc_ds_[k] <= 1e-12) {
                    arc_vbwd_[k] = 0.0;
                    arc_abwd_[k] = 0.0;
                    arc_tbwd_[k] = 0.0;
                    continue;
                }
                const double v_ceil = (vc[k] > 0.0) ? std::min(arc_v_seg_[k], vc[k]) : arc_v_seg_[k];
                double v_prev = 0.0;
                double a_prev = 0.0;
                arc_tbwd_[k] = advance_3rd_order_step(arc_vbwd_[k + 1], arc_abwd_[k + 1], arc_ds_[k], v_ceil, arc_a_neg_[k], arc_j_[k], v_prev, a_prev);
                if (v_prev > vc[k]) {
                    v_prev = vc[k];
                    a_prev = 0.0;
                }
                arc_vbwd_[k] = v_prev;
                arc_abwd_[k] = a_prev;
            }
        };

        auto smooth_peaks_subchain = [&](size_t c0, size_t c1) {
            for (size_t m = c0; m <= c1; ++m) {
                arc_vcap_eff_[m] = arc_vcap_sub_[m];
            }
            bool last_changed = false;
            for (int pass = 0; pass < 3; ++pass) {
                run_fwd_bwd_subchain(c0, c1, arc_vcap_eff_.data());
                bool changed = false;
                for (size_t k = c0; k < c1; ++k) {
                    if (arc_vfwd_[k] <= arc_vbwd_[k] + 1e-9 && arc_vfwd_[k + 1] >= arc_vbwd_[k + 1] - 1e-9) {
                        if (std::max(arc_afwd_[k], arc_afwd_[k + 1]) > 1e-3 && std::max(arc_abwd_[k], arc_abwd_[k + 1]) > 1e-3) {
                            size_t l = k;
                            while (l > c0 && arc_vfwd_[l - 1] <= arc_vbwd_[l - 1] + 1e-9
                                   && (arc_afwd_[l] > 1e-6 || arc_vfwd_[l - 1] < arc_vfwd_[l] - 1e-9)) {
                                --l;
                                if (arc_afwd_[l] <= 1e-9) {
                                    break;
                                }
                            }
                            size_t r = k + 1;
                            while (r < c1 && arc_vbwd_[r + 1] <= arc_vfwd_[r + 1] + 1e-9
                                   && (arc_abwd_[r] > 1e-6 || arc_vbwd_[r + 1] < arc_vbwd_[r] - 1e-9)) {
                                ++r;
                                if (arc_abwd_[r] <= 1e-9) {
                                    break;
                                }
                            }
                            double v_lo = std::max(arc_vfwd_[l], arc_vbwd_[r]);
                            double v_hi = std::max(std::min(arc_vfwd_[k], arc_vbwd_[k]), std::min(arc_vfwd_[k + 1], arc_vbwd_[k + 1]));
                            if (v_hi <= v_lo + 1e-6 || r <= l + 1) {
                                continue;
                            }
                            for (int bi = 0; bi < 14; ++bi) {
                                const double vm = 0.5 * (v_lo + v_hi);
                                double vf = arc_vfwd_[l];
                                double af = (l == 0) ? std::clamp(a_start_proj, 0.0, arc_a_pos_[0]) : 0.0;
                                size_t idx_f = r;
                                for (size_t m = l; m < r; ++m) {
                                    if (arc_ds_[m] <= 1e-12) {
                                        vf = 0.0;
                                        af = 0.0;
                                        continue;
                                    }
                                    const double vk1 = std::min(arc_vcap_eff_[m + 1], vm);
                                    const double v_ceil = (vk1 > 0.0) ? std::min(arc_v_seg_[m], vk1) : std::min(arc_v_seg_[m], vm);
                                    double vn = 0.0;
                                    double an = 0.0;
                                    advance_3rd_order_step(vf, af, arc_ds_[m], v_ceil, arc_a_pos_[m], arc_j_[m], vn, an);
                                    if (vn > vk1) {
                                        vn = vk1;
                                        an = 0.0;
                                    }
                                    vf = vn;
                                    af = an;
                                    if (vf >= vm - 1e-7 && af <= 1e-6) {
                                        idx_f = m + 1;
                                        break;
                                    }
                                }
                                double vb = arc_vbwd_[r];
                                double ab = (r == S) ? std::clamp(-a_end_proj, 0.0, arc_a_neg_[S - 1]) : 0.0;
                                size_t idx_b = l;
                                for (size_t m = r; m-- > l;) {
                                    if (arc_ds_[m] <= 1e-12) {
                                        vb = 0.0;
                                        ab = 0.0;
                                        continue;
                                    }
                                    const double vk0 = std::min(arc_vcap_eff_[m], vm);
                                    const double v_ceil = (vk0 > 0.0) ? std::min(arc_v_seg_[m], vk0) : std::min(arc_v_seg_[m], vm);
                                    double vp = 0.0;
                                    double ap = 0.0;
                                    advance_3rd_order_step(vb, ab, arc_ds_[m], v_ceil, arc_a_neg_[m], arc_j_[m], vp, ap);
                                    if (vp > vk0) {
                                        vp = vk0;
                                        ap = 0.0;
                                    }
                                    vb = vp;
                                    ab = ap;
                                    if (vb >= vm - 1e-7 && ab <= 1e-6) {
                                        idx_b = m;
                                        break;
                                    }
                                }
                                if (idx_f <= idx_b) {
                                    v_lo = vm;
                                } else {
                                    v_hi = vm;
                                }
                            }
                            for (size_t m = l + 1; m < r; ++m) {
                                if (v_lo < arc_vcap_eff_[m] - 1e-5) {
                                    arc_vcap_eff_[m] = v_lo;
                                    changed = true;
                                }
                            }
                        }
                    }
                }
                last_changed = changed;
                if (!changed) {
                    break;
                }
            }
            if (last_changed) {
                run_fwd_bwd_subchain(c0, c1, arc_vcap_eff_.data());
            }
        };

        for (int dev_iter = 0; dev_iter < max_dev_iters; ++dev_iter) {

            // Solve exact C2 cubic spline per smooth subchain [c0, c1] with local relaxation + uniform ratio scaling
            auto eval_subchain_ratios = [&](size_t c0, size_t c1) -> double {
                return eval_c2_spline_ratios(c0, c1, s, 0.0, 0.0, false);
            };

            auto check_subchain_rev = [&](size_t sc0, size_t sc1) -> bool {
                for (size_t k = sc0 + 1; k < sc1; ++k) {
                    if (arc_ds_[k - 1] > 1e-9 && arc_ds_[k] > 1e-9) {
                        double cos_lr = 0.0;
                        for (size_t d : enabled_dofs_) {
                            cos_lr += arc_u_[(k - 1) * D + d] * arc_u_[k * D + d];
                        }
                        if (cos_lr <= 0.85) {
                            continue;
                        }
                        double dot_l = 0.0;
                        double dot_r = 0.0;
                        for (size_t d : enabled_dofs_) {
                            const double vk = seed_v_[k * D + d];
                            dot_l += vk * arc_u_[(k - 1) * D + d];
                            dot_r += vk * arc_u_[k * D + d];
                        }
                        if (dot_l < -1e-6 || dot_r < -1e-6) {
                            return true;
                        }
                    }
                }
                return false;
            };

            auto eval_seg_hermite_dev = [&](size_t k) -> double {
                const double hk = seed_h_[k];
                const double ds = arc_ds_[k];
                double worst_dist = 0.0;
                for (double u : {0.25, 0.5, 0.75}) {
                    const double h00 = (2.0 * u - 3.0) * u * u + 1.0;
                    const double h10 = ((u - 2.0) * u + 1.0) * u * hk;
                    const double h01 = (-2.0 * u + 3.0) * u * u;
                    const double h11 = (u - 1.0) * u * u * hk;
                    double proj = 0.0;
                    if (ds > 1e-12) {
                        for (size_t d : enabled_dofs_) {
                            const double p0 = (k == 0) ? pb_[d] : pos_at(k, d);
                            const double p1 = pos_at(k + 1, d);
                            const double pu = h00 * p0 + h10 * seed_v_[k * D + d] + h01 * p1 + h11 * seed_v_[(k + 1) * D + d];
                            proj += (pu - p0) * arc_u_[k * D + d];
                        }
                    }
                    const double t_seg = (ds > 1e-12) ? std::clamp(proj / ds, 0.0, 1.0) : 0.0;
                    double dist2 = 0.0;
                    for (size_t d : enabled_dofs_) {
                        const double p0 = (k == 0) ? pb_[d] : pos_at(k, d);
                        const double p1 = pos_at(k + 1, d);
                        const double pu = h00 * p0 + h10 * seed_v_[k * D + d] + h01 * p1 + h11 * seed_v_[(k + 1) * D + d];
                        const double ps = p0 + t_seg * (p1 - p0);
                        const double diff = pu - ps;
                        dist2 += diff * diff;
                    }
                    worst_dist = std::max(worst_dist, std::sqrt(dist2));
                }
                return worst_dist;
            };

            auto try_uniform_h_candidate = [&](size_t sc0, size_t sc1, double ref_dur, bool ref_has_rev) -> bool {
                for (size_t k = sc0; k < sc1; ++k) {
                    seed_h_best_[k] = seed_h_[k];
                }
                double h_u = std::max(ref_dur / static_cast<double>(sc1 - sc0), 1e-4);
                double r_u = 0.0;
                bool unif_valid = true;
                bool need_final_solve = false;
                for (int ui = 0; ui < 4; ++ui) {
                    for (size_t k = sc0; k < sc1; ++k) {
                        seed_h_[k] = h_u;
                    }
                    for (size_t d : enabled_dofs_) {
                        solve_subchain_c2_spline_dof(sc0, sc1, d, S, seed_h_.data(), seed_v_.data(), seed_a_.data(), spl_m0_[d], spl_mS_[d]);
                    }
                    r_u = eval_subchain_ratios(sc0, sc1);
                    need_final_solve = false;
                    if (!std::isfinite(r_u) || r_u <= 1e-6) {
                        unif_valid = false;
                        break;
                    }
                    if (r_u >= 0.99 && r_u <= 1.005) {
                        break;
                    }
                    h_u = std::max(h_u * std::clamp(r_u, 0.25, 2.5), 1e-5);
                    need_final_solve = true;
                }
                if (unif_valid && need_final_solve) {
                    for (size_t k = sc0; k < sc1; ++k) {
                        seed_h_[k] = h_u;
                    }
                    for (size_t d : enabled_dofs_) {
                        solve_subchain_c2_spline_dof(sc0, sc1, d, S, seed_h_.data(), seed_v_.data(), seed_a_.data(), spl_m0_[d], spl_mS_[d]);
                    }
                    r_u = eval_subchain_ratios(sc0, sc1);
                }
                if (unif_valid && std::isfinite(r_u) && r_u > 1.0) {
                    h_u *= r_u;
                    for (size_t k = sc0; k < sc1; ++k) {
                        seed_h_[k] = h_u;
                    }
                    for (size_t d : enabled_dofs_) {
                        solve_subchain_c2_spline_dof(sc0, sc1, d, S, seed_h_.data(), seed_v_.data(), seed_a_.data(), spl_m0_[d], spl_mS_[d]);
                    }
                    r_u = eval_subchain_ratios(sc0, sc1);
                }
                const bool has_rev_u = check_subchain_rev(sc0, sc1);
                bool unif_dev_ok = true;
                if (unif_valid && has_finite_dev) {
                    for (size_t k = sc0; k < sc1; ++k) {
                        const double dlim = dev_lim_[k];
                        if (std::isfinite(dlim) && eval_seg_hermite_dev(k) > 0.92 * dlim) {
                            unif_dev_ok = false;
                            break;
                        }
                    }
                }
                const double unif_dur = static_cast<double>(sc1 - sc0) * h_u;
                return unif_valid && std::isfinite(r_u) && r_u <= 1.01
                    && !has_rev_u && unif_dev_ok && (ref_has_rev || unif_dur < ref_dur);
            };

            size_t c0 = 0;
            bool any_dev_viol = false;
            bool had_interior_corner = false;
            while (c0 < S) {
                size_t c1 = c0 + 1;
                while (c1 < S && !arc_is_corner_[c1]) {
                    ++c1;
                }
                if (c1 < S) {
                    had_interior_corner = true;
                }
                for (size_t m = c0; m <= c1; ++m) {
                    arc_vcap_sub_[m] = arc_vcap_[m];
                }
                double best_score = kInf;
                double best_max_r = kInf;
                bool best_has_rev = true;
                int best_fb = 0;
                int last_fb = 0;
                for (int fb = 0; fb < 6; ++fb) {
                    last_fb = fb;
                    smooth_peaks_subchain(c0, c1);
                    for (size_t k = c0; k < c1; ++k) {
                        const double s0 = std::min(arc_vfwd_[k], arc_vbwd_[k]);
                        const double s1 = std::min(arc_vfwd_[k + 1], arc_vbwd_[k + 1]);
                        const bool fwd_exact = arc_vfwd_[k] <= arc_vbwd_[k] + 1e-9
                            && arc_vfwd_[k + 1] <= arc_vbwd_[k + 1] + 1e-9
                            && (arc_vcap_eff_[k + 1] <= 0.0 || arc_vfwd_[k] <= arc_vcap_eff_[k + 1] + 1e-9);
                        const bool bwd_exact = arc_vbwd_[k] <= arc_vfwd_[k] + 1e-9
                            && arc_vbwd_[k + 1] <= arc_vfwd_[k + 1] + 1e-9
                            && (arc_vcap_eff_[k] <= 0.0 || arc_vbwd_[k + 1] <= arc_vcap_eff_[k] + 1e-9);
                        double hk = 0.0;
                        if (fwd_exact && arc_tfwd_[k] > 1e-9) {
                            hk = arc_tfwd_[k];
                        } else if (bwd_exact && arc_tbwd_[k] > 1e-9) {
                            hk = arc_tbwd_[k];
                        } else if (s0 > 1e-9 && s1 > 1e-9) {
                            hk = 2.0 * arc_ds_[k] / (s0 + s1);
                        } else if (s0 <= 1e-9 && s1 > 1e-9) {
                            hk = std::max(arc_tfwd_[k], 2.0 * arc_ds_[k] / s1);
                        } else if (s0 > 1e-9 && s1 <= 1e-9) {
                            hk = std::max(arc_tbwd_[k], 2.0 * arc_ds_[k] / s0);
                        } else {
                            hk = std::max(arc_tfwd_[k], arc_tbwd_[k]);
                        }
                        const double h_floor = (k == 0) ? std::max(1e-5, min_dur_[0] - max_brake_dur) : std::max(1e-5, min_dur_[k]);
                        seed_h_[k] = std::max(hk, h_floor);
                    }
                    for (size_t d : enabled_dofs_) {
                        solve_subchain_c2_spline_dof(c0, c1, d, S, seed_h_.data(), seed_v_.data(), seed_a_.data(), spl_m0_[d], spl_mS_[d]);
                    }
                    const double cur_r = eval_subchain_ratios(c0, c1);
                    double cur_sum = 0.0;
                    for (size_t k = c0; k < c1; ++k) {
                        cur_sum += seed_h_[k];
                    }
                    bool has_rev = false;
                    for (size_t k = c0 + 1; k < c1 && !has_rev; ++k) {
                        if (arc_ds_[k - 1] > 1e-9 && arc_ds_[k] > 1e-9) {
                            double dot_l = 0.0;
                            double dot_r = 0.0;
                            for (size_t d : enabled_dofs_) {
                                const double vk = seed_v_[k * D + d];
                                dot_l += vk * arc_u_[(k - 1) * D + d];
                                dot_r += vk * arc_u_[k * D + d];
                            }
                            if (dot_l < -1e-6 || dot_r < -1e-6) {
                                has_rev = true;
                            }
                        }
                    }
                    const double cur_score = cur_sum * std::max(1.0, cur_r);
                    if (fb == 0 || (!has_rev && best_has_rev) || (has_rev == best_has_rev && cur_score < best_score)) {
                        best_score = cur_score;
                        best_max_r = cur_r;
                        best_has_rev = has_rev;
                        best_fb = fb;
                        for (size_t k = c0; k < c1; ++k) {
                            seed_h_best_[k] = seed_h_[k];
                        }
                    }
                    if ((cur_r <= 1.03 && !has_rev) || (c1 - c0) < 3 || fb == 5) {
                        break;
                    }
                    bool changed = false;
                    for (size_t k = c0; k < c1; ++k) {
                        if (seed_ratio_[k] > 1.02) {
                            const double fac = 1.0 / std::min(1.8, std::pow(seed_ratio_[k], 0.85));
                            for (size_t w : {k, k + 1}) {
                                if (w > c0 && w < c1) {
                                    const double s_w = std::min(arc_vfwd_[w], arc_vbwd_[w]);
                                    if (s_w > 1e-6) {
                                        const double nv = s_w * fac;
                                        if (nv < arc_vcap_sub_[w] - 1e-6) {
                                            arc_vcap_sub_[w] = nv;
                                            changed = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (!changed) {
                        break;
                    }
                }
                if (last_fb != best_fb) {
                    for (size_t k = c0; k < c1; ++k) {
                        seed_h_[k] = seed_h_best_[k];
                    }
                    for (size_t d : enabled_dofs_) {
                        solve_subchain_c2_spline_dof(c0, c1, d, S, seed_h_.data(), seed_v_.data(), seed_a_.data(), spl_m0_[d], spl_mS_[d]);
                    }
                }
                const double max_r = best_max_r;

                bool rest_start = (c0 > 0);
                if (!rest_start) {
                    rest_start = true;
                    for (size_t d : enabled_dofs_) {
                        if (std::abs(vb_[d]) > 1e-12 || std::abs(ab_[d]) > 1e-12) {
                            rest_start = false;
                            break;
                        }
                    }
                }
                bool rest_end = (c1 < S);
                if (!rest_end) {
                    rest_end = true;
                    for (size_t d : enabled_dofs_) {
                        if (std::abs(cv(S, d)) > 1e-12 || std::abs(ca(S, d)) > 1e-12) {
                            rest_end = false;
                            break;
                        }
                    }
                }
                bool has_min_dur = false;
                for (size_t k = c0; k < c1; ++k) {
                    if (min_dur_[k] > 0.0) {
                        has_min_dur = true;
                        break;
                    }
                }

                if (max_r > 1.0 && std::isfinite(max_r)) {
                    for (size_t k = c0; k < c1; ++k) {
                        seed_h_[k] *= max_r;
                    }
                    for (size_t d : enabled_dofs_) {
                        solve_subchain_c2_spline_dof(c0, c1, d, S, seed_h_.data(), seed_v_.data(), seed_a_.data(), spl_m0_[d], spl_mS_[d]);
                    }
                } else if (max_r > 0.1 && max_r < 0.99 && std::isfinite(max_r)) {
                    if (rest_start && rest_end && !has_min_dur) {
                        for (size_t k = c0; k < c1; ++k) {
                            seed_h_[k] = std::max(seed_h_[k] * max_r, 1e-5);
                        }
                        for (size_t d : enabled_dofs_) {
                            solve_subchain_c2_spline_dof(c0, c1, d, S, seed_h_.data(), seed_v_.data(), seed_a_.data(), spl_m0_[d], spl_mS_[d]);
                        }
                        const double new_r = eval_subchain_ratios(c0, c1);
                        if (new_r > 1.0 && std::isfinite(new_r)) {
                            for (size_t k = c0; k < c1; ++k) {
                                seed_h_[k] *= new_r;
                            }
                            for (size_t d : enabled_dofs_) {
                                solve_subchain_c2_spline_dof(c0, c1, d, S, seed_h_.data(), seed_v_.data(), seed_a_.data(), spl_m0_[d], spl_mS_[d]);
                            }
                        }
                    }
                }

                if ((c1 - c0) >= 3 && rest_start && rest_end && !has_min_dur && dev_iter == 0) {
                    double arc_dur = 0.0;
                    for (size_t k = c0; k < c1; ++k) {
                        arc_dur += seed_h_[k];
                    }
                    const bool arc_has_rev = check_subchain_rev(c0, c1);
                    if (!try_uniform_h_candidate(c0, c1, arc_dur, arc_has_rev)) {
                        for (size_t k = c0; k < c1; ++k) {
                            seed_h_[k] = seed_h_best_[k];
                        }
                        for (size_t d : enabled_dofs_) {
                            solve_subchain_c2_spline_dof(c0, c1, d, S, seed_h_.data(), seed_v_.data(), seed_a_.data(), spl_m0_[d], spl_mS_[d]);
                        }
                    }
                }

                if (has_finite_dev && dev_iter + 1 < max_dev_iters) {
                    for (size_t k = c0; k < c1; ++k) {
                        const double dlim = dev_lim_[k];
                        if (!std::isfinite(dlim)) {
                            continue;
                        }
                        const double worst_dist = eval_seg_hermite_dev(k);
                        if (worst_dist > 0.92 * dlim) {
                            any_dev_viol = true;
                            const double scale_v = (dlim > 0.0) ? std::min(0.65, 0.8 * std::sqrt(dlim / worst_dist)) : 0.0;
                            for (size_t wk : {k, k + 1}) {
                                if (wk < 1 || wk > N || arc_is_corner_[wk]) {
                                    continue;
                                }
                                const double v_ref = std::min(arc_v_seg_[wk - 1], arc_v_seg_[wk]);
                                const double v_new = arc_vcap_[wk] * scale_v;
                                if (dev_iter == max_dev_iters - 2 || v_new < 0.05 * v_ref) {
                                    arc_is_corner_[wk] = 1;
                                    arc_vcap_[wk] = 0.0;
                                } else {
                                    arc_vcap_[wk] = v_new;
                                }
                            }
                        }
                    }
                }
                c0 = c1;
            }
            if (dev_iter == 0 && had_interior_corner && S >= 3) {
                bool rest_start_all = true;
                bool rest_end_all = true;
                for (size_t d : enabled_dofs_) {
                    if (std::abs(vb_[d]) > 1e-12 || std::abs(ab_[d]) > 1e-12) {
                        rest_start_all = false;
                    }
                    if (std::abs(cv(S, d)) > 1e-12 || std::abs(ca(S, d)) > 1e-12) {
                        rest_end_all = false;
                    }
                }
                bool has_min_dur_all = false;
                for (size_t k = 0; k < S; ++k) {
                    if (min_dur_[k] > 0.0) {
                        has_min_dur_all = true;
                        break;
                    }
                }
                if (rest_start_all && rest_end_all && !has_min_dur_all) {
                    double split_dur = 0.0;
                    for (size_t k = 0; k < S; ++k) {
                        split_dur += seed_h_[k];
                    }
                    if (try_uniform_h_candidate(0, S, split_dur, false)) {
                        any_dev_viol = false;
                    } else {
                        for (size_t k = 0; k < S; ++k) {
                            seed_h_[k] = seed_h_best_[k];
                        }
                        size_t sc0 = 0;
                        while (sc0 < S) {
                            size_t sc1 = sc0 + 1;
                            while (sc1 < S && !arc_is_corner_[sc1]) {
                                ++sc1;
                            }
                            for (size_t d : enabled_dofs_) {
                                solve_subchain_c2_spline_dof(sc0, sc1, d, S, seed_h_.data(), seed_v_.data(), seed_a_.data(), spl_m0_[d], spl_mS_[d]);
                            }
                            sc0 = sc1;
                        }
                    }
                }
            }
            if (!any_dev_viol) {
                break;
            }
        }

        for (size_t k = 1; k <= N; ++k) {
            for (size_t d : enabled_dofs_) {
                double v = seed_v_[k * D + d];
                double a = seed_a_[k * D + d];
                project_state(v, a, bnd_at(k, d));
                seed_v_[k * D + d] = v;
                seed_a_[k * D + d] = a;
            }
        }
        return true;
    }

    inline bool has_blocked_jump(size_t k) const {
        double t_floor = min_dur_[k];
        for (size_t d : enabled_dofs_) {
            t_floor = std::max(t_floor, blk_at(k, d).t_min);
        }
        return t_floor > 1e-6 && t_sync_[k] > std::max(1.5 * t_floor, t_floor + 0.015);
    }

    bool has_smooth_section_reversal(size_t k, size_t S, double t_sec) const {
        if (k == 0 || k + 1 >= S || !(t_sec > 1e-12)) {
            return false;
        }
        double lp2 = 0.0, ls2 = 0.0, ln2 = 0.0, dot_l = 0.0, dot_r = 0.0;
        for (size_t d : enabled_dofs_) {
            const double prev_d = pos_at(k, d) - pos_at(k - 1, d);
            const double seg_d = pos_at(k + 1, d) - pos_at(k, d);
            const double next_d = pos_at(k + 2, d) - pos_at(k + 1, d);
            lp2 += prev_d * prev_d;
            ls2 += seg_d * seg_d;
            ln2 += next_d * next_d;
            dot_l += prev_d * seg_d;
            dot_r += seg_d * next_d;
        }
        if (ls2 <= 1e-8 || lp2 <= 1e-18 || ln2 <= 1e-18
            || dot_l <= 0.85 * std::sqrt(lp2 * ls2)
            || dot_r <= 0.85 * std::sqrt(ls2 * ln2)) {
            return false;
        }
        const double ls = std::sqrt(ls2);
        const double v_tol = std::max(0.04 * (ls / t_sec), 5e-4);
        for (int j = 1; j < 12; ++j) {
            const double t_eval = t_sec * (static_cast<double>(j) / 12.0);
            double v_dot_seg = 0.0;
            for (size_t d : enabled_dofs_) {
                const Profile& p = prof_at(k, d);
                double vd = p.vf;
                for (size_t i = 0; i < 7; ++i) {
                    if (t_eval <= p.t_sum[i]) {
                        const double t_prev = (i == 0) ? 0.0 : p.t_sum[i - 1];
                        const double dt = std::clamp(t_eval - t_prev, 0.0, p.t[i]);
                        vd = p.v[i] + dt * (p.a[i] + 0.5 * dt * p.j[i]);
                        break;
                    }
                }
                v_dot_seg += vd * (pos_at(k + 1, d) - pos_at(k, d));
            }
            if (v_dot_seg / ls < -v_tol) {
                return true;
            }
        }
        return false;
    }

    void clean_seed_spikes(size_t N, double& total_dur) {
        const size_t S = N + 1;
        const size_t D = num_dofs_;
        for (size_t k = 0; k < S; ++k) {
            bool spike = has_blocked_jump(k);
            double max_ref = min_dur_[k];
            if (!spike) {
                for (size_t d : enabled_dofs_) {
                    const auto& lim = lim_at(k, d);
                    const double p0 = (k == 0) ? pb_[d] : pos_at(k, d);
                    const double dp = pos_at(k + 1, d) - p0;
                    const double brk_d = (k == 0) ? brake_profiles_[d].duration : 0.0;
                    const double v_s = (k == 0) ? vb_[d] : 0.0;
                    const double a_s = (k == 0) ? ab_[d] : 0.0;
                    const double v_e = (k + 1 == S) ? cv(S, d) : 0.0;
                    const double a_e = (k + 1 == S) ? ca(S, d) : 0.0;
                    const double lb_rr = brk_d + lower_bound_1d(dp, v_s, a_s, v_e, a_e, lim);
                    const double t_j_rr = (std::abs(dp) > 1e-14)
                        ? (brk_d + 2.2 * std::cbrt(std::abs(dp) / lim.j_max))
                        : brk_d;
                    const double ref = std::max({min_dur_[k], lb_rr * 1.5, t_j_rr * 1.5, 0.015});
                    max_ref = std::max(max_ref, ref);
                    if (blk_at(k, d).t_min > ref) {
                        spike = true;
                        break;
                    }
                }
                if (!spike && t_sync_[k] > max_ref) {
                    spike = true;
                }
            }
            if (!spike) {
                continue;
            }
            const size_t w_lo = (k >= 1) ? k : 1;
            const size_t w_hi = (k + 1 <= N) ? (k + 1) : N;
            const size_t s_lo = (w_lo > 0) ? (w_lo - 1) : 0;
            const size_t s_hi = std::min(S, w_hi + 1);

            double old_span = 0.0;
            for (size_t s = s_lo; s < s_hi; ++s) {
                old_span += t_sync_[s];
            }

            for (size_t wk = w_lo; wk <= w_hi; ++wk) {
                for (size_t d : enabled_dofs_) {
                    j_cur_v_[wk * D + d] = cv(wk, d);
                    j_cur_a_[wk * D + d] = ca(wk, d);
                    cv(wk, d) = 0.0;
                    ca(wk, d) = 0.0;
                }
            }
            double new_span = 0.0;
            bool ok = true;
            for (size_t s = s_lo; s < s_hi && ok; ++s) {
                for (size_t d : enabled_dofs_) {
                    if (!compute_block_1d(s, d, cv(s, d), ca(s, d), cv(s + 1, d), ca(s + 1, d), j_cur_blocks_[s * D + d])) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    j_cur_tsync_[s] = synchronize_section_exact(s, &j_cur_blocks_[s * D], 1);
                    new_span += j_cur_tsync_[s];
                }
            }
            if (ok && new_span < old_span) {
                for (size_t s = s_lo; s < s_hi; ++s) {
                    for (size_t d : enabled_dofs_) {
                        blk_at(s, d) = j_cur_blocks_[s * D + d];
                    }
                    t_sync_[s] = j_cur_tsync_[s];
                }
                total_dur += (new_span - old_span);
            } else {
                for (size_t wk = w_lo; wk <= w_hi; ++wk) {
                    for (size_t d : enabled_dofs_) {
                        cv(wk, d) = j_cur_v_[wk * D + d];
                        ca(wk, d) = j_cur_a_[wk * D + d];
                    }
                }
            }
        }
    }

    inline double synchronize_section_exact(size_t k, const LightBlock* sec_blocks, size_t stride = 1, double t_floor = 0.0) const {
        double t = std::max(min_dur_[k], t_floor);
        for (size_t d : enabled_dofs_) {
            t = std::max(t, sec_blocks[d * stride].t_min);
        }
        const size_t max_iters = 2 * enabled_dofs_.size() + 2;
        for (size_t iter = 0; iter < max_iters; ++iter) {
            bool moved = false;
            for (size_t d : enabled_dofs_) {
                const LightBlock& b = sec_blocks[d * stride];
                if (b.a_l < t && t < b.a_r) {
                    t = b.a_r;
                    moved = true;
                }
                if (b.b_l < t && t < b.b_r) {
                    t = b.b_r;
                    moved = true;
                }
            }
            if (!moved) {
                break;
            }
        }
        return t;
    }

    inline double synchronize_section_from_incumbent(size_t k) const {
        return synchronize_section_exact(k, &blocks_[k * num_dofs_], 1);
    }

    void scan_dof_headroom_fast(size_t S) {
        for (size_t d : enabled_dofs_) {
            dof_headroom_[d] = 0.0;
            dof_is_tight_[d] = 0;
        }
        for (size_t k = 0; k < S; ++k) {
            const double ts = t_sync_[k];
            const double tol = 1e-11 * std::max(1.0, ts);

            double top1 = min_dur_[k];
            double top2 = min_dur_[k];
            size_t top1_dof = num_dofs_;
            size_t tight_cnt = (min_dur_[k] >= ts - tol) ? 1 : 0;

            for (size_t d : enabled_dofs_) {
                const LightBlock& b = blk_at(k, d);
                double eff = b.t_min;
                if (b.has_a() && std::abs(b.a_r - ts) <= tol) {
                    eff = std::max(eff, b.a_r);
                }
                if (b.has_b() && std::abs(b.b_r - ts) <= tol) {
                    eff = std::max(eff, b.b_r);
                }
                if (eff >= ts - tol) {
                    dof_is_tight_[d] = 1;
                    ++tight_cnt;
                }
                if (eff > top1) {
                    top2 = top1;
                    top1 = eff;
                    top1_dof = d;
                } else if (eff > top2) {
                    top2 = eff;
                }
            }
            if (tight_cnt == 1 && top1_dof < num_dofs_) {
                const double hr = std::max(0.0, ts - top2);
                if (hr > dof_headroom_[top1_dof]) {
                    dof_headroom_[top1_dof] = hr;
                }
            } else if (tight_cnt >= 1) {
                for (size_t d : enabled_dofs_) {
                    if (dof_is_tight_[d] && dof_headroom_[d] == 0.0) {
                        dof_headroom_[d] = 1e-15;
                    }
                }
            }
        }
    }

    double build_other_envelope(size_t S, size_t exclude_d, bool skip_non_tight_intervals = false) {
        double max_headroom = 0.0;
        const size_t stride_iv = 2 * num_dofs_;

        if (skip_non_tight_intervals) {
            for (size_t k = 0; k < S; ++k) {
                const double ts = t_sync_[k];
                const double tol = 1e-11 * std::max(1.0, ts);
                const LightBlock& bx = blk_at(k, exclude_d);
                const bool tight = (bx.t_min >= ts - tol)
                    || (bx.has_a() && std::abs(bx.a_r - ts) <= tol)
                    || (bx.has_b() && std::abs(bx.b_r - ts) <= tol);
                dof_tight_sec_[k] = tight ? 1 : 0;
            }
        }

        for (size_t k = 0; k < S; ++k) {
            if (skip_non_tight_intervals && !dof_tight_sec_[k]) {
                const bool adj_tight = (k > 0 && dof_tight_sec_[k - 1]) || (k + 1 < S && dof_tight_sec_[k + 1]);
                if (!adj_tight) {
                    t_other_min_[k] = t_sync_[k];
                    other_iv_count_[k] = 0;
                    sec_hr_[k] = 0.0;
                    continue;
                }
            }

            double t_o = min_dur_[k];
            size_t n_raw = 0;
            for (size_t d : enabled_dofs_) {
                if (d == exclude_d) {
                    continue;
                }
                const LightBlock& b = blk_at(k, d);
                if (b.t_min > t_o) {
                    t_o = b.t_min;
                }
                if (b.a_l < b.a_r) {
                    raw_iv_[n_raw++] = {b.a_l, b.a_r};
                }
                if (b.b_l < b.b_r) {
                    raw_iv_[n_raw++] = {b.b_l, b.b_r};
                }
            }

            Interval* dst = &other_iv_[k * stride_iv];
            size_t n_merged = 0;
            if (n_raw > 0) {
                if (n_raw > 1) {
                    std::sort(raw_iv_.begin(), raw_iv_.begin() + static_cast<std::ptrdiff_t>(n_raw),
                        [](const Interval& x, const Interval& y) { return x.left < y.left; });
                }
                for (size_t i = 0; i < n_raw; ++i) {
                    if (raw_iv_[i].right <= t_o) {
                        continue;
                    }
                    const double l = raw_iv_[i].left;
                    const double r = raw_iv_[i].right;
                    if (n_merged > 0 && l <= dst[n_merged - 1].right) {
                        dst[n_merged - 1].right = std::max(dst[n_merged - 1].right, r);
                    } else {
                        dst[n_merged++] = {l, r};
                    }
                }
            }
            t_other_min_[k] = t_o;
            other_iv_count_[k] = n_merged;
            const double t_other_unblocked = next_unblocked_list_only(t_o, dst, n_merged);
            const double hr = t_sync_[k] - t_other_unblocked;
            sec_hr_[k] = hr;
            if (hr > max_headroom) {
                max_headroom = hr;
            }
        }
        return max_headroom;
    }

    Range active_scale(size_t k, size_t d, size_t S) const {
        const auto& b = bnd_at(k, d);
        const auto& lp = lim_at(k - 1, d);
        const auto& ln = lim_at(k, d);
        const double dp_l = pos_at(k, d) - ((k == 1) ? pb_[d] : pos_at(k - 1, d));
        const double dp_r = pos_at(k + 1, d) - pos_at(k, d);

        double vp = std::max(reachable_speed_pos(dp_l, lp), reachable_speed_pos(dp_r, ln));
        double vn = std::min(reachable_speed_neg(dp_l, lp), reachable_speed_neg(dp_r, ln));

        if (dp_l >= 0.0 && dp_r >= 0.0) {
            const double r_dist = std::min(run_prev_[k * num_dofs_ + d], run_next_[k * num_dofs_ + d]);
            const double v_run = reachable_speed_run_pos(r_dist, b.v_max, std::min(lp.a_max, -ln.a_min), std::min(lp.j_max, ln.j_max));
            vp = std::max(vp, v_run);
        } else if (dp_l <= 0.0 && dp_r <= 0.0) {
            const double r_dist = std::min(run_prev_[k * num_dofs_ + d], run_next_[k * num_dofs_ + d]);
            const double v_run = reachable_speed_run_neg(r_dist, b.v_min, std::min(-lp.a_min, ln.a_max), std::min(lp.j_max, ln.j_max));
            vn = std::min(vn, v_run);
        }

        if (k == 1) {
            vp = std::max(vp, vb_[d]);
            vn = std::min(vn, vb_[d]);
        }
        if (k + 1 == S) {
            vp = std::max(vp, cur_v_[(k + 1) * num_dofs_ + d]);
            vn = std::min(vn, cur_v_[(k + 1) * num_dofs_ + d]);
        }
        const double v_span = std::max({std::abs(vp), std::abs(vn), std::abs(cur_v_[k * num_dofs_ + d])});
        const double v_lim_span = 0.5 * (b.v_max - b.v_min);
        const double v_scale = (v_span > 1e-12) ? std::min(v_lim_span, v_span) : v_lim_span;
        const double a_scale = 0.5 * (b.a_max - b.a_min);
        return {v_scale, a_scale};
    }

    template <typename GetPos, typename GetLim, typename GetBnd>
    void sample_monotonic_run_profiles(size_t N, GetPos&& get_pos, GetLim&& get_lim, GetBnd&& get_bnd,
                                       double v_start0, double a_start0, double v_endS, double a_endS,
                                       bool skip_start_if_brake) {
        const size_t S = N + 1;
        std::fill_n(run_prof_valid_.begin(), S + 1, static_cast<uint8_t>(0));

        size_t k_start = 0;
        while (k_start < S) {
            const double p_s = get_pos(k_start);
            const double dp0 = get_pos(k_start + 1) - p_s;
            const int sgn = (dp0 > 1e-14) ? 1 : ((dp0 < -1e-14) ? -1 : 0);
            if (sgn == 0) {
                ++k_start;
                continue;
            }

            size_t k_end = k_start + 1;
            while (k_end < S) {
                const double dpk = get_pos(k_end + 1) - get_pos(k_end);
                const int sgn_k = (dpk > 1e-14) ? 1 : ((dpk < -1e-14) ? -1 : 0);
                if (sgn_k != sgn) {
                    break;
                }
                ++k_end;
            }

            if (k_end - k_start >= 2 && !(k_start == 0 && skip_start_if_brake)) {
                SectionLimits env = get_lim(k_start);
                for (size_t k = k_start + 1; k < k_end; ++k) {
                    const auto& lk = get_lim(k);
                    env.v_min = std::max(env.v_min, lk.v_min);
                    env.v_max = std::min(env.v_max, lk.v_max);
                    env.a_min = std::max(env.a_min, lk.a_min);
                    env.a_max = std::min(env.a_max, lk.a_max);
                    env.j_max = std::min(env.j_max, lk.j_max);
                }

                const double v_start = (k_start == 0) ? v_start0 : 0.0;
                const double a_start = (k_start == 0) ? a_start0 : 0.0;
                const double v_end = (k_end == S) ? v_endS : 0.0;
                const double a_end = (k_end == S) ? a_endS : 0.0;
                const double p_end = get_pos(k_end);

                if (env.v_min < 0.0 && env.v_max > 0.0 && env.a_min < 0.0 && env.a_max > 0.0 && env.j_max > 0.0
                    && v_start * sgn >= -1e-12 && v_end * sgn >= -1e-12) {
                    constexpr double kMargin = 0.998;
                    env.v_min *= kMargin;
                    env.v_max *= kMargin;
                    env.a_min *= kMargin;
                    env.a_max *= kMargin;
                    env.j_max *= kMargin;
                    scratch_profile_.brake.duration = 0.0;
                    scratch_profile_.set_boundary(p_s, v_start, a_start, p_end, v_end, a_end);
                    PositionThirdOrderStep1 step1 {p_s, v_start, a_start, p_end, v_end, a_end,
                                                    env.v_max, env.v_min, env.a_max, env.a_min, env.j_max};
                    if (step1.get_profile(scratch_profile_, scratch_block_)
                        && std::isfinite(scratch_block_.t_min)
                        && scratch_block_.t_min > 0.0
                        && scratch_block_.t_min <= kMaxValidDuration) {
                        const Profile& prof = scratch_block_.p_min;
                        const double p_tol = 1e-12 * std::max(1.0, std::abs(p_end - p_s));
                        bool monotone = true;
                        for (size_t i = 0; i < 7; ++i) {
                            if ((prof.p[i + 1] - prof.p[i]) * sgn < -p_tol) {
                                monotone = false;
                                break;
                            }
                        }
                        if (monotone) {
                            size_t ph = 0;
                            for (size_t k = k_start + 1; k < k_end; ++k) {
                                const double target_p = get_pos(k);
                                while (ph < 7 && (prof.t[ph] <= 0.0 || (prof.p[ph + 1] - target_p) * sgn < -p_tol)) {
                                    ++ph;
                                }
                                if (ph >= 7) {
                                    break;
                                }
                                double lo = 0.0;
                                double hi = prof.t[ph];
                                for (int bi = 0; bi < 45; ++bi) {
                                    const double mid = 0.5 * (lo + hi);
                                    const auto [pm, vm, am] = integrate(mid, prof.p[ph], prof.v[ph], prof.a[ph], prof.j[ph]);
                                    (void)vm;
                                    (void)am;
                                    if ((pm - target_p) * sgn < 0.0) {
                                        lo = mid;
                                    } else {
                                        hi = mid;
                                    }
                                }
                                const auto [pk, vk, ak] = integrate(0.5 * (lo + hi), prof.p[ph], prof.v[ph], prof.a[ph], prof.j[ph]);
                                (void)pk;
                                double v = vk;
                                double a = ak;
                                project_state(v, a, get_bnd(k));
                                run_prof_v_[k] = v;
                                run_prof_a_[k] = a;
                                run_prof_valid_[k] = 1;
                            }
                        }
                    }
                }
            }

            k_start = k_end;
        }
    }

    void compute_monotonic_run_profile_1d(size_t N, size_t d) {
        const size_t S = N + 1;
        sample_monotonic_run_profiles(
            N,
            [&](size_t k) { return (k == 0) ? pb_[d] : pos_at(k, d); },
            [&](size_t k) -> const SectionLimits& { return lim_at(k, d); },
            [&](size_t k) -> const WaypointBounds& { return bnd_at(k, d); },
            vb_[d], ab_[d], cv(S, d), ca(S, d), brake_profiles_[d].duration > 0.0);
    }

    void build_global_lattice_1d(size_t N, size_t d, bool rich, bool include_incumbent) {
        const size_t S = N + 1;
        compute_monotonic_run_profile_1d(N, d);

        dp_v_[0] = vb_[d];
        dp_a_[0] = ab_[d];
        dp_count_[0] = 1;
        dp_v_[S * kMaxStates1D] = cv(S, d);
        dp_a_[S * kMaxStates1D] = ca(S, d);
        dp_count_[S] = 1;

        const size_t cap_global = rich ? kMaxStates1D : std::min<size_t>(kMaxStates1D, 8);

        for (size_t k = 1; k <= N; ++k) {
            double* vs = &dp_v_[k * kMaxStates1D];
            double* as = &dp_a_[k * kMaxStates1D];
            size_t cnt = 0;

            const auto& b = bnd_at(k, d);
            const auto& lp = lim_at(k - 1, d);
            const auto& ln = lim_at(k, d);
            const double dp_l = pos_at(k, d) - ((k == 1) ? pb_[d] : pos_at(k - 1, d));
            const double dp_r = pos_at(k + 1, d) - pos_at(k, d);

            constexpr double s = 1.0 - kLimitMargin;
            const double v_hi_cap = b.v_max * s;
            const double v_lo_cap = b.v_min * s;
            const double v_tol = 1e-9 * std::max(1.0, b.v_max - b.v_min);
            const double a_tol = 1e-9 * std::max(1.0, b.a_max - b.a_min);

            if (include_incumbent) {
                push_unique_state(vs, as, cnt, cap_global, cv(k, d), ca(k, d), v_tol, a_tol);
            }
            push_unique_state(vs, as, cnt, cap_global, 0.0, 0.0, v_tol, a_tol);
            if (run_prof_valid_[k]) {
                push_unique_state(vs, as, cnt, cap_global, run_prof_v_[k], run_prof_a_[k], v_tol, a_tol);
            }

            const double rp_l = reachable_speed_pos(dp_l, lp);
            const double rp_r = reachable_speed_pos(dp_r, ln);
            const double rn_l = reachable_speed_neg(dp_l, lp);
            const double rn_r = reachable_speed_neg(dp_r, ln);

            double v_cands[6];
            size_t n_vc = 0;
            int run_accel_dir = 0;

            if (dp_l >= 0.0 && dp_r >= 0.0) {
                const double r_prev = run_prev_[k * num_dofs_ + d];
                const double r_next = run_next_[k * num_dofs_ + d];
                const double v_run_prev = reachable_speed_run_pos(r_prev, v_hi_cap, lp.a_max, lp.j_max);
                const double v_run_next = reachable_speed_run_pos(r_next, v_hi_cap, -ln.a_min, ln.j_max);
                const double v_run = std::clamp(std::min(v_run_prev, v_run_next), v_lo_cap, v_hi_cap);
                const double v_seg = std::clamp(std::min(rp_l, rp_r), v_lo_cap, v_hi_cap);
                run_accel_dir = (v_run_prev < v_run_next - v_tol) ? 1 : ((v_run_next < v_run_prev - v_tol) ? -1 : 0);

                if (v_run > v_tol) {
                    push_unique(v_cands, n_vc, 6, v_run, v_tol);
                    push_unique(v_cands, n_vc, 6, 0.55 * v_run, v_tol);
                }
                if (v_seg > v_tol && std::abs(v_seg - v_run) > 0.15 * std::max(v_run, v_tol)) {
                    push_unique(v_cands, n_vc, 6, v_seg, v_tol);
                }
                if (rich) {
                    const double v_max_r = std::clamp(std::max(rp_l, rp_r), v_lo_cap, v_hi_cap);
                    push_unique(v_cands, n_vc, 6, v_max_r, v_tol);
                    if (v_hi_cap > v_run + v_tol) {
                        push_unique(v_cands, n_vc, 6, v_hi_cap, v_tol);
                    }
                }
            } else if (dp_l <= 0.0 && dp_r <= 0.0) {
                const double r_prev = run_prev_[k * num_dofs_ + d];
                const double r_next = run_next_[k * num_dofs_ + d];
                const double v_run_prev = reachable_speed_run_neg(r_prev, v_lo_cap, -lp.a_min, lp.j_max);
                const double v_run_next = reachable_speed_run_neg(r_next, v_lo_cap, ln.a_max, ln.j_max);
                const double v_run = std::clamp(std::max(v_run_prev, v_run_next), v_lo_cap, v_hi_cap);
                const double v_seg = std::clamp(std::max(rn_l, rn_r), v_lo_cap, v_hi_cap);
                run_accel_dir = (v_run_prev > v_run_next + v_tol) ? -1 : ((v_run_next > v_run_prev + v_tol) ? 1 : 0);

                if (v_run < -v_tol) {
                    push_unique(v_cands, n_vc, 6, v_run, v_tol);
                    push_unique(v_cands, n_vc, 6, 0.55 * v_run, v_tol);
                }
                if (v_seg < -v_tol && std::abs(v_seg - v_run) > 0.15 * std::max(-v_run, v_tol)) {
                    push_unique(v_cands, n_vc, 6, v_seg, v_tol);
                }
                if (rich) {
                    const double v_max_r = std::clamp(std::min(rn_l, rn_r), v_lo_cap, v_hi_cap);
                    push_unique(v_cands, n_vc, 6, v_max_r, v_tol);
                    if (v_lo_cap < v_run - v_tol) {
                        push_unique(v_cands, n_vc, 6, v_lo_cap, v_tol);
                    }
                }
            } else {
                const auto [a_lo0, a_hi0] = accel_interval_at_v(0.0, b);
                push_unique_state(vs, as, cnt, cap_global, 0.0, a_lo0, v_tol, a_tol);
                push_unique_state(vs, as, cnt, cap_global, 0.0, a_hi0, v_tol, a_tol);
                if (dp_l > 0.0 && dp_r < 0.0) {
                    push_unique(v_cands, n_vc, 6, std::clamp(0.15 * rp_l, v_lo_cap, v_hi_cap), v_tol);
                    push_unique(v_cands, n_vc, 6, std::clamp(0.15 * rn_r, v_lo_cap, v_hi_cap), v_tol);
                } else {
                    push_unique(v_cands, n_vc, 6, std::clamp(0.15 * rn_l, v_lo_cap, v_hi_cap), v_tol);
                    push_unique(v_cands, n_vc, 6, std::clamp(0.15 * rp_r, v_lo_cap, v_hi_cap), v_tol);
                }
            }

            if (k == 1 && std::abs(vb_[d]) > v_tol) {
                push_unique(v_cands, n_vc, 6, std::clamp(vb_[d], v_lo_cap, v_hi_cap), v_tol);
            }
            if (k == N && std::abs(cv(S, d)) > v_tol) {
                push_unique(v_cands, n_vc, 6, std::clamp(cv(S, d), v_lo_cap, v_hi_cap), v_tol);
            }

            for (size_t i = 0; i < n_vc && cnt < cap_global; ++i) {
                double v = v_cands[i];
                double a = 0.0;
                project_state(v, a, b);
                push_unique_state(vs, as, cnt, cap_global, v, a, v_tol, a_tol);
                if (i == 0 || rich) {
                    const auto [a_lo, a_hi] = accel_interval_at_v(v, b);
                    if (run_accel_dir != 0) {
                        push_unique_state(vs, as, cnt, cap_global, v, run_accel_dir > 0 ? a_hi : a_lo, v_tol, a_tol);
                    } else if (rich) {
                        push_unique_state(vs, as, cnt, cap_global, v, dp_r >= dp_l ? a_hi : a_lo, v_tol, a_tol);
                    }
                }
            }

            if (cnt + 2 <= cap_global) {
                const auto [a_lo0, a_hi0] = accel_interval_at_v(0.0, b);
                push_unique_state(vs, as, cnt, cap_global, 0.0, a_lo0, v_tol, a_tol);
                push_unique_state(vs, as, cnt, cap_global, 0.0, a_hi0, v_tol, a_tol);
            }

            dp_count_[k] = cnt;
        }
    }

    void build_local_lattice_1d(size_t N, size_t d, const double* center_v, const double* center_a, size_t stride, double rel_rad, int mode, bool use_active_mask = false, double hr_tol = 0.0) {
        const size_t S = N + 1;
        dp_v_[0] = vb_[d];
        dp_a_[0] = ab_[d];
        dp_count_[0] = 1;
        dp_v_[S * kMaxStates1D] = center_v[S * stride];
        dp_a_[S * kMaxStates1D] = center_a[S * stride];
        dp_count_[S] = 1;

        for (size_t k = 1; k <= N; ++k) {
            double* vs = &dp_v_[k * kMaxStates1D];
            double* as = &dp_a_[k * kMaxStates1D];
            size_t cnt = 0;

            const double vc = center_v[k * stride];
            const double ac = center_a[k * stride];

            vs[cnt] = vc;
            as[cnt] = ac;
            ++cnt;

            if (use_active_mask && sec_hr_[k - 1] <= hr_tol && sec_hr_[k] <= hr_tol) {
                dp_count_[k] = 1;
                continue;
            }

            const auto& b = bnd_at(k, d);
            const double v_tol = 1e-10 * std::max(1.0, b.v_max - b.v_min);
            const double a_tol = 1e-10 * std::max(1.0, b.a_max - b.a_min);

            const auto [v_sc, a_sc] = active_scale(k, d, S);
            const double dv = std::max(rel_rad * v_sc, 1e-9 * (b.v_max - b.v_min));
            const double da = std::max(rel_rad * a_sc, 1e-9 * (b.a_max - b.a_min));

            const size_t cap = (mode == 2) ? std::min<size_t>(kMaxStates1D, 7) : kMaxStates1D;
            auto add = [&](double v, double a) {
                project_state(v, a, b);
                push_unique_state(vs, as, cnt, cap, v, a, v_tol, a_tol);
            };

            if (mode == 1) {
                add(vc + dv, ac + da);
                add(vc + dv, ac - da);
                add(vc - dv, ac + da);
                add(vc - dv, ac - da);
            } else {
                add(vc + dv, ac);
                add(vc - dv, ac);
                add(vc, ac + da);
                add(vc, ac - da);
                if (mode == 3) {
                    add(vc + dv, ac + da);
                    add(vc + dv, ac - da);
                    add(vc - dv, ac + da);
                    add(vc - dv, ac - da);
                } else if (mode == 2) {
                    add(0.0, 0.0);
                    add(vc, 0.0);
                }
            }

            dp_count_[k] = cnt;
        }
    }

    bool solve_bellman_1d(size_t N, size_t d, bool coupled, double& out_dur, double& out_tie, bool& out_moved, bool reuse_incumbent_00 = true) {
        const size_t S = N + 1;
        const size_t stride_iv = 2 * num_dofs_;
        dp_val_dur_[S * kMaxStates1D] = 0.0;
        dp_val_tie_[S * kMaxStates1D] = 0.0;

        for (size_t k = S; k-- > 0;) {
            const size_t mk = dp_count_[k];
            const size_t mk1 = dp_count_[k + 1];
            const double* v_k = &dp_v_[k * kMaxStates1D];
            const double* a_k = &dp_a_[k * kMaxStates1D];
            const double* v_k1 = &dp_v_[(k + 1) * kMaxStates1D];
            const double* a_k1 = &dp_a_[(k + 1) * kMaxStates1D];
            const auto& lim = lim_at(k, d);
            const double p0 = (k == 0) ? pb_[d] : pos_at(k, d);
            const double dp = pos_at(k + 1, d) - p0;
            const double brk_d = (k == 0) ? brake_profiles_[d].duration : 0.0;
            const double floor_k = coupled ? t_other_min_[k] : min_dur_[k];
            const Interval* ivs = coupled ? &other_iv_[k * stride_iv] : nullptr;
            const size_t n_ivs = coupled ? other_iv_count_[k] : 0;
            const double floor_unblk = coupled ? next_unblocked_list_only(floor_k, ivs, n_ivs) : floor_k;

            if (coupled && mk == 1 && mk1 == 1 && reuse_incumbent_00) {
                const LightBlock& blk = blk_at(k, d);
                const double c_dur = next_unblocked_with_list(std::max(floor_k, blk.t_min), blk, ivs, n_ivs);
                dp_val_dur_[k * kMaxStates1D] = c_dur + dp_val_dur_[(k + 1) * kMaxStates1D];
                dp_val_tie_[k * kMaxStates1D] = blk.t_min + dp_val_tie_[(k + 1) * kMaxStates1D];
                dp_next_[k * kMaxStates1D] = 0;
                continue;
            }

            for (size_t i = 0; i < mk; ++i) {
                double best_d = kInf;
                double best_t = kInf;
                size_t best_j = 0;

                for (size_t j = 0; j < mk1; ++j) {
                    const double next_d = dp_val_dur_[(k + 1) * kMaxStates1D + j];
                    if (!std::isfinite(next_d)) {
                        continue;
                    }
                    const double next_t = dp_val_tie_[(k + 1) * kMaxStates1D + j];

                    if (std::isfinite(best_d)) {
                        if (floor_unblk + next_d > best_d + kDurTieTol * std::max({1.0, best_d, floor_unblk + next_d})) {
                            continue;
                        }
                        const double lb_edge = brk_d + lower_bound_1d(dp, v_k[i], a_k[i], v_k1[j], a_k1[j], lim);
                        const double lb_cost = std::max(floor_unblk, lb_edge);
                        if (lb_cost + next_d > best_d + kDurTieTol * std::max({1.0, best_d, lb_cost + next_d})) {
                            continue;
                        }
                        if (std::abs((lb_cost + next_d) - best_d) <= kDurTieTol * std::max(1.0, best_d)
                            && (lb_edge + next_t) > best_t + 1e-13 * std::max(1.0, best_t)) {
                            continue;
                        }
                    }

                    LightBlock blk;
                    if (reuse_incumbent_00 && i == 0 && j == 0) {
                        blk = blk_at(k, d);
                    } else if (!compute_block_1d(k, d, v_k[i], a_k[i], v_k1[j], a_k1[j], blk)) {
                        continue;
                    }

                    const double t_raw = std::max(floor_k, blk.t_min);
                    const double c_dur = coupled
                        ? next_unblocked_with_list(t_raw, blk, ivs, n_ivs)
                        : next_unblocked_single(t_raw, blk);
                    const double cand_d = c_dur + next_d;
                    const double cand_t = blk.t_min + next_t;

                    if (!std::isfinite(best_d) || lex_better(cand_d, cand_t, best_d, best_t)) {
                        best_d = cand_d;
                        best_t = cand_t;
                        best_j = j;
                    }
                }

                dp_val_dur_[k * kMaxStates1D + i] = best_d;
                dp_val_tie_[k * kMaxStates1D + i] = best_t;
                dp_next_[k * kMaxStates1D + i] = best_j;
            }
        }

        out_dur = dp_val_dur_[0];
        out_tie = dp_val_tie_[0];
        if (!std::isfinite(out_dur)) {
            out_moved = false;
            return false;
        }

        out_moved = false;
        dp_path_[0] = 0;
        trial_v_[0] = dp_v_[0];
        trial_a_[0] = dp_a_[0];
        for (size_t k = 0; k < S; ++k) {
            const size_t idx_next = dp_next_[k * kMaxStates1D + dp_path_[k]];
            dp_path_[k + 1] = idx_next;
            trial_v_[k + 1] = dp_v_[(k + 1) * kMaxStates1D + idx_next];
            trial_a_[k + 1] = dp_a_[(k + 1) * kMaxStates1D + idx_next];
            if (k + 1 <= N && idx_next != 0) {
                out_moved = true;
            }
        }
        return true;
    }

    double evaluate_incumbent_all(size_t S, bool enforce_pos_lim = true) {
        double total = 0.0;
        for (size_t k = 0; k < S; ++k) {
            for (size_t d : enabled_dofs_) {
                if (!compute_block_1d(k, d, cv(k, d), ca(k, d), cv(k + 1, d), ca(k + 1, d), blk_at(k, d), enforce_pos_lim)) {
                    return kInf;
                }
            }
            const double tk = synchronize_section_from_incumbent(k);
            t_sync_[k] = tk;
            total += tk;
        }
        return total;
    }

    bool detect_collinearity(size_t S) {
        bool found_dir = false;
        double ref_len = 0.0;

        auto consider_vec = [&](const double* vec_p, const double* vec_prev) {
            double n2 = 0.0;
            for (size_t d : enabled_dofs_) {
                const double comp = vec_prev ? (vec_p[d] - vec_prev[d]) : vec_p[d];
                n2 += comp * comp;
            }
            const double n = std::sqrt(n2);
            if (n > ref_len) {
                ref_len = n;
                found_dir = true;
                for (size_t d : enabled_dofs_) {
                    phase_u_[d] = (vec_prev ? (vec_p[d] - vec_prev[d]) : vec_p[d]) / n;
                }
            }
        };

        for (size_t k = 0; k < S; ++k) {
            const double* p_prev = (k == 0) ? pb_.data() : &pos_[k * num_dofs_];
            const double* p_curr = &pos_[(k + 1) * num_dofs_];
            consider_vec(p_curr, p_prev);
        }
        consider_vec(vb_.data(), nullptr);
        consider_vec(ab_.data(), nullptr);
        consider_vec(&cur_v_[S * num_dofs_], nullptr);
        consider_vec(&cur_a_[S * num_dofs_], nullptr);

        if (!found_dir || ref_len <= 1e-12) {
            return false;
        }

        double p_scale = 1.0, v_scale = 1.0, a_scale = 1.0;
        for (size_t k = 0; k < S; ++k) {
            for (size_t d : enabled_dofs_) {
                const double p_prev = (k == 0) ? pb_[d] : pos_at(k, d);
                p_scale = std::max(p_scale, std::abs(pos_at(k + 1, d) - p_prev));
            }
        }
        for (size_t d : enabled_dofs_) {
            v_scale = std::max({v_scale, std::abs(vb_[d]), std::abs(cv(S, d))});
            a_scale = std::max({a_scale, std::abs(ab_[d]), std::abs(ca(S, d))});
        }

        auto check_col = [&](auto get_comp, double tol) -> bool {
            double proj = 0.0;
            for (size_t d : enabled_dofs_) {
                proj += get_comp(d) * phase_u_[d];
            }
            for (size_t d : enabled_dofs_) {
                if (std::abs(get_comp(d) - proj * phase_u_[d]) > tol) {
                    return false;
                }
            }
            return true;
        };

        for (size_t d : enabled_dofs_) {
            if (brake_profiles_[d].duration > 0.0) {
                return false;
            }
        }

        for (size_t k = 0; k < S; ++k) {
            if (!check_col([&](size_t d) {
                const double p_prev = (k == 0) ? pb_[d] : pos_at(k, d);
                return pos_at(k + 1, d) - p_prev;
            }, 1e-11 * p_scale)) {
                return false;
            }
        }
        if (!check_col([&](size_t d) { return vb_[d]; }, 1e-11 * v_scale)) return false;
        if (!check_col([&](size_t d) { return ab_[d]; }, 1e-11 * a_scale)) return false;
        if (!check_col([&](size_t d) { return cv(S, d); }, 1e-11 * v_scale)) return false;
        if (!check_col([&](size_t d) { return ca(S, d); }, 1e-11 * a_scale)) return false;
        return true;
    }

    bool solve_collinear_phase_dp(size_t N, double& out_total_dur) {
        const size_t S = N + 1;
        phase_s_[0] = 0.0;
        double s_v0 = 0.0, s_a0 = 0.0, s_vf = 0.0, s_af = 0.0;
        for (size_t d : enabled_dofs_) {
            s_v0 += vb_[d] * phase_u_[d];
            s_a0 += ab_[d] * phase_u_[d];
            s_vf += cv(S, d) * phase_u_[d];
            s_af += ca(S, d) * phase_u_[d];
        }
        for (size_t k = 0; k < S; ++k) {
            double ds = 0.0;
            for (size_t d : enabled_dofs_) {
                const double p_prev = (k == 0) ? pb_[d] : pos_at(k, d);
                ds += (pos_at(k + 1, d) - p_prev) * phase_u_[d];
            }
            phase_s_[k + 1] = phase_s_[k] + ds;

            SectionLimits sl {-kInf, kInf, -kInf, kInf, kInf, -kInf, kInf};
            for (size_t d : enabled_dofs_) {
                const double u = phase_u_[d];
                if (std::abs(u) <= 1e-14) {
                    continue;
                }
                const auto& l = lim_at(k, d);
                if (u > 0.0) {
                    sl.v_max = std::min(sl.v_max, l.v_max / u);
                    sl.v_min = std::max(sl.v_min, l.v_min / u);
                    sl.a_max = std::min(sl.a_max, l.a_max / u);
                    sl.a_min = std::max(sl.a_min, l.a_min / u);
                } else {
                    sl.v_max = std::min(sl.v_max, l.v_min / u);
                    sl.v_min = std::max(sl.v_min, l.v_max / u);
                    sl.a_max = std::min(sl.a_max, l.a_min / u);
                    sl.a_min = std::max(sl.a_min, l.a_max / u);
                }
                sl.j_max = std::min(sl.j_max, l.j_max / std::abs(u));
            }
            if (!std::isfinite(sl.v_max) || !std::isfinite(sl.v_min) || sl.v_max <= 0.0 || sl.v_min >= 0.0) {
                return false;
            }
            phase_lims_[k] = sl;
        }

        for (size_t k = 1; k <= N; ++k) {
            const auto& lp = phase_lims_[k - 1];
            const auto& ln = phase_lims_[k];
            phase_bounds_[k] = {
                std::max(lp.v_min, ln.v_min), std::min(lp.v_max, ln.v_max),
                std::max(lp.a_min, ln.a_min), std::min(lp.a_max, ln.a_max),
                lp.v_min, lp.v_max, lp.j_max,
                ln.v_min, ln.v_max, ln.j_max
            };
        }

        std::fill_n(phase_rprev_.begin(), N + 2, 0.0);
        std::fill_n(phase_rnext_.begin(), N + 2, 0.0);
        {
            double acc = 0.0; int psgn = 0;
            for (size_t k = 1; k <= N; ++k) {
                const double ds = phase_s_[k] - phase_s_[k - 1];
                const int sgn = (ds > 1e-14) ? 1 : ((ds < -1e-14) ? -1 : 0);
                acc = (sgn == 0) ? 0.0 : ((sgn == psgn) ? (acc + std::abs(ds)) : std::abs(ds));
                psgn = sgn;
                phase_rprev_[k] = acc;
            }
            acc = 0.0; psgn = 0;
            for (size_t k = N; k >= 1; --k) {
                const double ds = phase_s_[k + 1] - phase_s_[k];
                const int sgn = (ds > 1e-14) ? 1 : ((ds < -1e-14) ? -1 : 0);
                acc = (sgn == 0) ? 0.0 : ((sgn == psgn) ? (acc + std::abs(ds)) : std::abs(ds));
                psgn = sgn;
                phase_rnext_[k] = acc;
            }
        }

        // Exact monotonic-run profile sampling in scalar path coordinate s
        sample_monotonic_run_profiles(
            N,
            [&](size_t k) { return phase_s_[k]; },
            [&](size_t k) -> const SectionLimits& { return phase_lims_[k]; },
            [&](size_t k) -> const WaypointBounds& { return phase_bounds_[k]; },
            s_v0, s_a0, s_vf, s_af, false);

        auto run_scalar_dp = [&](bool local, double rad) -> bool {
            dp_v_[0] = s_v0; dp_a_[0] = s_a0; dp_count_[0] = 1;
            dp_v_[S * kMaxStates1D] = s_vf; dp_a_[S * kMaxStates1D] = s_af; dp_count_[S] = 1;

            for (size_t k = 1; k <= N; ++k) {
                double* vs = &dp_v_[k * kMaxStates1D];
                double* as = &dp_a_[k * kMaxStates1D];
                size_t cnt = 0;
                const auto& b = phase_bounds_[k];
                const auto& lp = phase_lims_[k - 1];
                const auto& ln = phase_lims_[k];
                const double ds_l = phase_s_[k] - phase_s_[k - 1];
                const double ds_r = phase_s_[k + 1] - phase_s_[k];
                const double v_tol = 1e-10 * std::max(1.0, b.v_max - b.v_min);
                const double a_tol = 1e-10 * std::max(1.0, b.a_max - b.a_min);

                if (!local) {
                    push_unique_state(vs, as, cnt, kMaxStates1D, 0.0, 0.0, v_tol, a_tol);
                    if (run_prof_valid_[k]) {
                        push_unique_state(vs, as, cnt, kMaxStates1D, run_prof_v_[k], run_prof_a_[k], v_tol, a_tol);
                    }
                    double v_cands[6]; size_t n_vc = 0;
                    int run_accel_dir = 0;
                    if (ds_l >= 0.0 && ds_r >= 0.0) {
                        const double v_run_prev = reachable_speed_run_pos(phase_rprev_[k], b.v_max, lp.a_max, lp.j_max);
                        const double v_run_next = reachable_speed_run_pos(phase_rnext_[k], b.v_max, -ln.a_min, ln.j_max);
                        const double vr = std::min(v_run_prev, v_run_next);
                        run_accel_dir = (v_run_prev < v_run_next - v_tol) ? 1 : ((v_run_next < v_run_prev - v_tol) ? -1 : 0);
                        push_unique(v_cands, n_vc, 6, 0.5 * vr, v_tol);
                        push_unique(v_cands, n_vc, 6, vr, v_tol);
                        push_unique(v_cands, n_vc, 6, b.v_max * (1.0 - kLimitMargin), v_tol);
                    } else if (ds_l <= 0.0 && ds_r <= 0.0) {
                        const double v_run_prev = reachable_speed_run_neg(phase_rprev_[k], b.v_min, -lp.a_min, lp.j_max);
                        const double v_run_next = reachable_speed_run_neg(phase_rnext_[k], b.v_min, ln.a_max, ln.j_max);
                        const double vr = std::max(v_run_prev, v_run_next);
                        run_accel_dir = (v_run_prev > v_run_next + v_tol) ? -1 : ((v_run_next > v_run_prev + v_tol) ? 1 : 0);
                        push_unique(v_cands, n_vc, 6, 0.5 * vr, v_tol);
                        push_unique(v_cands, n_vc, 6, vr, v_tol);
                        push_unique(v_cands, n_vc, 6, b.v_min * (1.0 - kLimitMargin), v_tol);
                    } else {
                        const auto [alo, ahi] = accel_interval_at_v(0.0, b);
                        push_unique_state(vs, as, cnt, kMaxStates1D, 0.0, alo, v_tol, a_tol);
                        push_unique_state(vs, as, cnt, kMaxStates1D, 0.0, ahi, v_tol, a_tol);
                    }
                    for (size_t i = 0; i < n_vc; ++i) {
                        double v = v_cands[i], a = 0.0;
                        project_state(v, a, b);
                        push_unique_state(vs, as, cnt, kMaxStates1D, v, a, v_tol, a_tol);
                        const auto [alo, ahi] = accel_interval_at_v(v, b);
                        if (run_accel_dir >= 0) {
                            push_unique_state(vs, as, cnt, kMaxStates1D, v, ahi, v_tol, a_tol);
                        }
                        if (run_accel_dir <= 0) {
                            push_unique_state(vs, as, cnt, kMaxStates1D, v, alo, v_tol, a_tol);
                        }
                    }
                } else {
                    const double vc = phase_sv_[k];
                    const double ac = phase_sa_[k];
                    vs[cnt] = vc; as[cnt] = ac; ++cnt;
                    const double dv = rad * 0.5 * (b.v_max - b.v_min);
                    const double da = rad * 0.5 * (b.a_max - b.a_min);
                    auto add = [&](double v, double a) {
                        project_state(v, a, b);
                        push_unique_state(vs, as, cnt, kMaxStates1D, v, a, v_tol, a_tol);
                    };
                    add(vc + dv, ac); add(vc - dv, ac);
                    add(vc, ac + da); add(vc, ac - da);
                    add(vc + dv, ac + da); add(vc + dv, ac - da);
                    add(vc - dv, ac + da); add(vc - dv, ac - da);
                }
                dp_count_[k] = cnt;
            }

            dp_val_dur_[S * kMaxStates1D] = 0.0;
            for (size_t k = S; k-- > 0;) {
                const size_t mk = dp_count_[k];
                const size_t mk1 = dp_count_[k + 1];
                const double ds = phase_s_[k + 1] - phase_s_[k];
                const auto& lim = phase_lims_[k];
                for (size_t i = 0; i < mk; ++i) {
                    double best = kInf;
                    size_t best_j = 0;
                    for (size_t j = 0; j < mk1; ++j) {
                        const double nd = dp_val_dur_[(k + 1) * kMaxStates1D + j];
                        if (!std::isfinite(nd)) continue;
                        if (std::isfinite(best)) {
                            const double lb = std::max(min_dur_[k], lower_bound_1d(ds, dp_v_[k * kMaxStates1D + i], dp_a_[k * kMaxStates1D + i],
                                                                                   dp_v_[(k + 1) * kMaxStates1D + j], dp_a_[(k + 1) * kMaxStates1D + j], lim));
                            if (lb + nd >= best) continue;
                        }
                        LightBlock blk;
                        if (!compute_block_scalar(ds, dp_v_[k * kMaxStates1D + i], dp_a_[k * kMaxStates1D + i],
                                                  dp_v_[(k + 1) * kMaxStates1D + j], dp_a_[(k + 1) * kMaxStates1D + j], lim, blk)) {
                            continue;
                        }
                        const double c = next_unblocked_single(std::max(min_dur_[k], blk.t_min), blk);
                        if (c + nd < best) {
                            best = c + nd;
                            best_j = j;
                        }
                    }
                    dp_val_dur_[k * kMaxStates1D + i] = best;
                    dp_next_[k * kMaxStates1D + i] = best_j;
                }
            }
            if (!std::isfinite(dp_val_dur_[0])) {
                return false;
            }
            dp_path_[0] = 0;
            phase_sv_[0] = s_v0; phase_sa_[0] = s_a0;
            for (size_t k = 0; k < S; ++k) {
                const size_t j = dp_next_[k * kMaxStates1D + dp_path_[k]];
                dp_path_[k + 1] = j;
                phase_sv_[k + 1] = dp_v_[(k + 1) * kMaxStates1D + j];
                phase_sa_[k + 1] = dp_a_[(k + 1) * kMaxStates1D + j];
            }
            return true;
        };

        if (!run_scalar_dp(false, 1.0)) {
            return false;
        }
        for (double rad : {0.4, 0.16, 0.06}) {
            run_scalar_dp(true, rad);
        }

        for (size_t k = 1; k <= N; ++k) {
            for (size_t d : enabled_dofs_) {
                double v = phase_sv_[k] * phase_u_[d];
                double a = phase_sa_[k] * phase_u_[d];
                project_state(v, a, bnd_at(k, d));
                j_cur_v_[k * num_dofs_ + d] = v;
                j_cur_a_[k * num_dofs_ + d] = a;
            }
        }
        for (size_t d : enabled_dofs_) {
            j_cur_v_[d] = vb_[d];
            j_cur_a_[d] = ab_[d];
            j_cur_v_[S * num_dofs_ + d] = cv(S, d);
            j_cur_a_[S * num_dofs_ + d] = ca(S, d);
        }
        double total = 0.0;
        for (size_t k = 0; k < S; ++k) {
            for (size_t d : enabled_dofs_) {
                if (!compute_block_1d(k, d, j_cur_v_[k * num_dofs_ + d], j_cur_a_[k * num_dofs_ + d],
                                      j_cur_v_[(k + 1) * num_dofs_ + d], j_cur_a_[(k + 1) * num_dofs_ + d],
                                      j_cur_blocks_[k * num_dofs_ + d])) {
                    return false;
                }
            }
            const double tk = synchronize_section_exact(k, &j_cur_blocks_[k * num_dofs_], 1);
            j_cur_tsync_[k] = tk;
            total += tk;
        }
        out_total_dur = total;
        return std::isfinite(total);
    }

    bool run_joint_bellman_sweep(size_t N, double step_rad, bool include_1d_blend, double& total_dur) {
        const size_t S = N + 1;
        const size_t D = num_dofs_;
        j_count_[0] = 1;
        j_count_[S] = 1;
        for (size_t d : enabled_dofs_) {
            jv(0, 0, d) = vb_[d];
            ja(0, 0, d) = ab_[d];
            jv(S, 0, d) = cv(S, d);
            ja(S, 0, d) = ca(S, d);
        }

        double max_brake_dur = 0.0;
        for (size_t d : enabled_dofs_) {
            max_brake_dur = std::max(max_brake_dur, brake_profiles_[d].duration);
        }
        auto solve_spl_for_scale = [&](double gamma, std::vector<double>& out_v, std::vector<double>& out_a) {
            for (size_t k = 0; k < S; ++k) {
                const double t_post = (k == 0) ? std::max(1e-5, t_sync_[0] - max_brake_dur) : std::max(1e-5, t_sync_[k]);
                const double h_floor = (k == 0) ? std::max(1e-5, min_dur_[0] - max_brake_dur) : std::max(1e-5, min_dur_[k]);
                seed_h_[k] = std::max(h_floor, gamma * t_post);
            }
            double m0 = 0.0, mS = 0.0;
            for (size_t d : enabled_dofs_) {
                solve_subchain_c2_spline_dof(0, S, d, S, seed_h_.data(), out_v.data(), out_a.data(), m0, mS);
            }
        };

        const double g_fast = std::clamp(1.0 - step_rad, 0.55, 0.96);
        const double g_mid = std::clamp(1.0 - 0.5 * step_rad, 0.72, 0.98);
        solve_spl_for_scale(g_fast, spl_v1_, spl_a1_);
        solve_spl_for_scale(g_mid, spl_v2_, spl_a2_);

        for (size_t k = 1; k <= N; ++k) {
            size_t cnt = 0;
            auto push_joint = [&](auto fill_fn) {
                if (cnt >= kMaxJointStates) {
                    return;
                }
                for (size_t d : enabled_dofs_) {
                    double v = 0.0, a = 0.0;
                    fill_fn(d, v, a);
                    project_state(v, a, bnd_at(k, d));
                    jv(k, cnt, d) = v;
                    ja(k, cnt, d) = a;
                }
                if (cnt > 0) {
                    bool dup = false;
                    for (size_t prev = 0; prev < cnt; ++prev) {
                        bool same = true;
                        for (size_t d : enabled_dofs_) {
                            const auto& b = bnd_at(k, d);
                            if (std::abs(jv(k, cnt, d) - jv(k, prev, d)) > 1e-10 * std::max(1.0, b.v_max - b.v_min)
                                || std::abs(ja(k, cnt, d) - ja(k, prev, d)) > 1e-10 * std::max(1.0, b.a_max - b.a_min)) {
                                same = false;
                                break;
                            }
                        }
                        if (same) {
                            dup = true;
                            break;
                        }
                    }
                    if (dup) {
                        return;
                    }
                }
                ++cnt;
            };

            for (size_t d : enabled_dofs_) {
                jv(k, 0, d) = cv(k, d);
                ja(k, 0, d) = ca(k, d);
            }
            cnt = 1;

            push_joint([&](size_t d, double& v, double& a) {
                v = spl_v1_[k * D + d];
                a = spl_a1_[k * D + d];
            });

            push_joint([&](size_t d, double& v, double& a) {
                v = spl_v2_[k * D + d];
                a = spl_a2_[k * D + d];
            });

            const double s_up = 1.0 + step_rad;
            const double s_up2 = s_up * s_up;
            push_joint([&](size_t d, double& v, double& a) {
                v = s_up * cv(k, d);
                a = s_up2 * ca(k, d);
            });

            if (include_1d_blend) {
                push_joint([&](size_t d, double& v, double& a) {
                    v = 0.5 * (cv(k, d) + one_d_v_[k * D + d]);
                    a = 0.5 * (ca(k, d) + one_d_a_[k * D + d]);
                });
            } else {
                const double s_down = std::max(0.0, 1.0 - step_rad);
                const double s_down2 = s_down * s_down;
                push_joint([&](size_t d, double& v, double& a) {
                    v = s_down * cv(k, d);
                    a = s_down2 * ca(k, d);
                });
            }

            j_count_[k] = cnt;
        }

        dp_val_dur_[S * kMaxStates1D] = 0.0;
        dp_val_tie_[S * kMaxStates1D] = 0.0;

        for (size_t k = S; k-- > 0;) {
            const size_t mk = j_count_[k];
            const size_t mk1 = j_count_[k + 1];
            const double floor_k = min_dur_[k];

            const size_t E = enabled_dofs_.size();
            for (size_t ei = 0; ei < E; ++ei) {
                dof_order_[ei] = enabled_dofs_[ei];
            }
            if (E > 1) {
                std::sort(dof_order_.begin(), dof_order_.begin() + static_cast<std::ptrdiff_t>(E),
                    [&](size_t a, size_t b) { return blk_at(k, a).t_min > blk_at(k, b).t_min; });
            }

            for (size_t i = 0; i < mk; ++i) {
                double best_d = kInf;
                double best_t = kInf;
                size_t best_j = 0;

                for (size_t j = 0; j < mk1; ++j) {
                    const double next_d = dp_val_dur_[(k + 1) * kMaxStates1D + j];
                    if (!std::isfinite(next_d)) {
                        continue;
                    }
                    const double next_t = dp_val_tie_[(k + 1) * kMaxStates1D + j];

                    const bool has_best = std::isfinite(best_d);
                    if (has_best && floor_k + next_d > best_d + kDurTieTol * std::max({1.0, best_d, floor_k + next_d})) {
                        continue;
                    }
                    bool pruned = false;
                    if (has_best && !(i == 0 && j == 0)) {
                        for (size_t ei = 0; ei < E; ++ei) {
                            const size_t d = dof_order_[ei];
                            const double p0 = (k == 0) ? pb_[d] : pos_at(k, d);
                            const double dp = pos_at(k + 1, d) - p0;
                            const double brk_d = (k == 0) ? brake_profiles_[d].duration : 0.0;
                            const double lb_d = brk_d + lower_bound_1d(dp, jv(k, i, d), ja(k, i, d), jv(k + 1, j, d), ja(k + 1, j, d), lim_at(k, d));
                            if (lb_d + next_d > best_d + kDurTieTol * std::max({1.0, best_d, lb_d + next_d})) {
                                pruned = true;
                                break;
                            }
                        }
                    }
                    if (pruned) {
                        continue;
                    }

                    bool ok = true;
                    double t_max = floor_k;
                    double t_sum_indep = 0.0;
                    for (size_t ei = 0; ei < E; ++ei) {
                        const size_t d = dof_order_[ei];
                        LightBlock& b = j_blocks_tmp_[d];
                        if (i == 0 && j == 0) {
                            b = blk_at(k, d);
                        } else if (!compute_block_1d(k, d, jv(k, i, d), ja(k, i, d), jv(k + 1, j, d), ja(k + 1, j, d), b)) {
                            ok = false;
                            break;
                        }
                        t_sum_indep += b.t_min;
                        if (b.t_min > t_max) {
                            t_max = b.t_min;
                        }
                        if (std::isfinite(best_d) && t_max + next_d > best_d + kDurTieTol * std::max({1.0, best_d, t_max + next_d})) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok) {
                        continue;
                    }

                    const double c_dur = synchronize_section_exact(k, j_blocks_tmp_.data(), 1);
                    const double cand_d = c_dur + next_d;
                    const double cand_t = t_sum_indep + next_t;
                    if (!std::isfinite(best_d) || lex_better(cand_d, cand_t, best_d, best_t)) {
                        best_d = cand_d;
                        best_t = cand_t;
                        best_j = j;
                    }
                }

                dp_val_dur_[k * kMaxStates1D + i] = best_d;
                dp_val_tie_[k * kMaxStates1D + i] = best_t;
                dp_next_[k * kMaxStates1D + i] = best_j;
            }
        }

        const double new_dur = dp_val_dur_[0];
        if (!std::isfinite(new_dur) || new_dur >= total_dur - 1e-10 * std::max(1.0, total_dur)) {
            return false;
        }

        dp_path_[0] = 0;
        bool moved = false;
        for (size_t d : enabled_dofs_) {
            j_cur_v_[d] = vb_[d];
            j_cur_a_[d] = ab_[d];
            j_cur_v_[S * num_dofs_ + d] = cv(S, d);
            j_cur_a_[S * num_dofs_ + d] = ca(S, d);
        }
        for (size_t k = 0; k < S; ++k) {
            const size_t j = dp_next_[k * kMaxStates1D + dp_path_[k]];
            dp_path_[k + 1] = j;
            if (k + 1 <= N) {
                if (j != 0) {
                    moved = true;
                }
                for (size_t d : enabled_dofs_) {
                    j_cur_v_[(k + 1) * num_dofs_ + d] = jv(k + 1, j, d);
                    j_cur_a_[(k + 1) * num_dofs_ + d] = ja(k + 1, j, d);
                }
            }
        }
        if (!moved) {
            return false;
        }

        double verified_dur = 0.0;
        for (size_t k = 0; k < S; ++k) {
            const bool unchanged = (dp_path_[k] == 0 && dp_path_[k + 1] == 0);
            if (unchanged) {
                for (size_t d : enabled_dofs_) {
                    j_cur_blocks_[k * num_dofs_ + d] = blk_at(k, d);
                }
                j_cur_tsync_[k] = t_sync_[k];
                verified_dur += t_sync_[k];
                continue;
            }
            for (size_t d : enabled_dofs_) {
                if (!compute_block_1d(k, d, j_cur_v_[k * num_dofs_ + d], j_cur_a_[k * num_dofs_ + d],
                                      j_cur_v_[(k + 1) * num_dofs_ + d], j_cur_a_[(k + 1) * num_dofs_ + d],
                                      j_cur_blocks_[k * num_dofs_ + d])) {
                    return false;
                }
            }
            const double tk = synchronize_section_exact(k, &j_cur_blocks_[k * num_dofs_], 1);
            if (N >= 16 && t_sync_[k] > 1e-6 && tk > std::max(2.0 * t_sync_[k], 0.02)) {
                return false;
            }
            if (!has_blocked_jump(k)) {
                double cand_t_floor = min_dur_[k];
                for (size_t d : enabled_dofs_) {
                    cand_t_floor = std::max(cand_t_floor, j_cur_blocks_[k * num_dofs_ + d].t_min);
                }
                if (cand_t_floor > 1e-6 && tk > std::max(1.5 * cand_t_floor, cand_t_floor + 0.015)) {
                    return false;
                }
            }
            j_cur_tsync_[k] = tk;
            verified_dur += tk;
        }
        if (std::isfinite(verified_dur) && verified_dur < total_dur) {
            for (size_t k = 1; k <= N; ++k) {
                for (size_t d : enabled_dofs_) {
                    cv(k, d) = j_cur_v_[k * num_dofs_ + d];
                    ca(k, d) = j_cur_a_[k * num_dofs_ + d];
                }
            }
            std::copy_n(j_cur_blocks_.begin(), S * num_dofs_, blocks_.begin());
            std::copy_n(j_cur_tsync_.begin(), S, t_sync_.begin());
            total_dur = verified_dur;
            return true;
        }
        return false;
    }

    std::vector<double> polish_dev_;
    std::vector<double> polish_rad_;
    std::vector<LightBlock> polish_blk_l_, polish_blk_r_, polish_blk_tmp_;

    //! Stage 3.2: per-waypoint coordinate polish (adaptive local refinement of the (v, a) states).
    //! Adaptive pattern search on each (waypoint, DoF) state (v, a): a (2G+1)^2 neighbourhood is scored
    //! exactly on the two adjacent sections (synchronized time incl. blocked intervals), with admissible
    //! closed-form pruning. The best strictly improving candidate is realized and accepted only if it
    //! neither exceeds the incumbent's realized max path-deviation envelope (gains never come from corner
    //! cutting) nor introduces a velocity reversal on a smooth section. Each (waypoint, DoF) keeps its own
    //! radius: kept after a boundary move, shrunk after an interior move, halved after a failure, and
    //! re-opened when a neighbour moves. Sweeps alternate direction; total work is capped by `max_sweeps`.
    void polish_waypoint_states(size_t N, Synchronization sync, size_t max_sweeps, double& total_dur) {
        const size_t S = N + 1;
        const size_t D = num_dofs_;
        if (N == 0 || max_sweeps == 0 || enabled_dofs_.empty()) {
            return;
        }

        // Realize the incumbent once to obtain the per-section deviation reference.
        polish_dev_.assign(S, 0.0);
        double dev_env = 0.0;
        for (size_t k = 0; k < S; ++k) {
            size_t fd = 0;
            const double ts = realize_single_section(k, sync, fd);
            if (ts < 0.0) {
                return;
            }
            polish_dev_[k] = eval_section_max_deviation(k, ts);
            dev_env = std::max(dev_env, polish_dev_[k]);
        }
        total_dur = 0.0;
        for (size_t k = 0; k < S; ++k) {
            total_dur += t_sync_[k];
        }

        auto dev_cap = [&](size_t k) {
            double cap = dev_env;
            if (std::isfinite(dev_lim_[k])) {
                cap = std::min(cap, dev_lim_[k]);
            }
            return std::max(cap, polish_dev_[k]) * (1.0 + 1e-9) + 1e-12;
        };

        polish_blk_l_.resize(D);
        polish_blk_r_.resize(D);
        polish_blk_tmp_.resize(D);

        constexpr int kGrid = 2;                 // (2*kGrid+1)^2 - 1 candidates per (waypoint, DoF)
        constexpr double kRadV = 0.08;           // initial radius, fraction of half the velocity range
        constexpr double kRadA = 0.25;           // initial radius, fraction of half the acceleration range
        constexpr double kShrinkInterior = 0.6;
        constexpr double kShrinkFail = 0.5;
        constexpr double kMinRad = 0.06;
        constexpr double kReopenRad = 0.25;
        constexpr size_t kMaxCands = 3;

        struct Cand {
            double gain, v, a;
            bool boundary;
        };
        std::array<Cand, kMaxCands> cands {};

        polish_rad_.assign((N + 2) * D, 1.0);
        auto rad_at = [&](size_t k, size_t d) -> double& { return polish_rad_[k * D + d]; };

        // Synchronized section time with DoF d removed (lower bound for any move of d alone).
        auto t_without = [&](size_t s, size_t d) {
            for (size_t e : enabled_dofs_) {
                polish_blk_tmp_[e] = (e == d) ? LightBlock {} : blk_at(s, e);
            }
            return synchronize_section_exact(s, polish_blk_tmp_.data(), 1);
        };

        // Returns true if the (k, d) state moved.
        auto polish_one = [&](size_t k, size_t d) -> bool {
            double& rad = rad_at(k, d);
            const double old_l = t_sync_[k - 1];
            const double old_r = t_sync_[k];
            const double old_pair = old_l + old_r;
            const double tol = 1e-9 * std::max(1.0, old_pair);
            const double lb_l = t_without(k - 1, d);
            const double lb_r = t_without(k, d);
            if (lb_l >= old_l - tol && lb_r >= old_r - tol) {
                rad = 0.0;  // d is not limiting either section; re-opened if a neighbour moves
                return false;
            }

            const auto& b = bnd_at(k, d);
            const double half_v = 0.5 * (b.v_max - b.v_min);
            const double half_a = 0.5 * (b.a_max - b.a_min);
            if (!std::isfinite(half_v) || !std::isfinite(half_a) || half_v <= 0.0) {
                rad = 0.0;
                return false;
            }
            const double step_v = kRadV * rad * half_v / kGrid;
            const double step_a = kRadA * rad * half_a / kGrid;
            const double v0 = cv(k, d);
            const double a0 = ca(k, d);

            const auto& lim_l = lim_at(k - 1, d);
            const auto& lim_r = lim_at(k, d);
            const double brk_l = (k == 1) ? brake_profiles_[d].duration : 0.0;
            const double dp_l = pos_at(k, d) - ((k == 1) ? pb_[d] : pos_at(k - 1, d));
            const double dp_r = pos_at(k + 1, d) - pos_at(k, d);

            for (size_t e : enabled_dofs_) {
                polish_blk_l_[e] = blk_at(k - 1, e);
                polish_blk_r_[e] = blk_at(k, e);
            }

            size_t n_c = 0;
            double worst_kept = tol;
            for (int iv = -kGrid; iv <= kGrid; ++iv) {
                for (int ia = -kGrid; ia <= kGrid; ++ia) {
                    if (iv == 0 && ia == 0) {
                        continue;
                    }
                    double v = v0 + iv * step_v;
                    double a = a0 + ia * step_a;
                    project_state(v, a, b);
                    if (v == v0 && a == a0) {
                        continue;
                    }
                    // Admissible closed-form pruning before the exact profile computations.
                    const double lbd_l = brk_l + lower_bound_1d(dp_l, cv(k - 1, d), ca(k - 1, d), v, a, lim_l);
                    const double lbd_r = lower_bound_1d(dp_r, v, a, cv(k + 1, d), ca(k + 1, d), lim_r);
                    if (old_pair - (std::max(lb_l, lbd_l) + std::max(lb_r, lbd_r)) <= worst_kept) {
                        continue;
                    }
                    if (!compute_block_1d(k - 1, d, cv(k - 1, d), ca(k - 1, d), v, a, polish_blk_l_[d])) {
                        continue;
                    }
                    const double tl = synchronize_section_exact(k - 1, polish_blk_l_.data(), 1);
                    if (old_pair - (tl + std::max(lb_r, lbd_r)) <= worst_kept) {
                        continue;
                    }
                    if (!compute_block_1d(k, d, v, a, cv(k + 1, d), ca(k + 1, d), polish_blk_r_[d])) {
                        continue;
                    }
                    const double tr = synchronize_section_exact(k, polish_blk_r_.data(), 1);
                    const double gain = old_pair - (tl + tr);
                    if (gain <= worst_kept) {
                        continue;
                    }
                    size_t pos = std::min(n_c, kMaxCands - 1);
                    if (n_c < kMaxCands) {
                        ++n_c;
                    }
                    cands[pos] = {gain, v, a, std::max(std::abs(iv), std::abs(ia)) == kGrid};
                    while (pos > 0 && cands[pos].gain > cands[pos - 1].gain) {
                        std::swap(cands[pos], cands[pos - 1]);
                        --pos;
                    }
                    if (n_c == kMaxCands) {
                        worst_kept = std::max(tol, cands[kMaxCands - 1].gain);
                    }
                }
            }

            if (n_c == 0) {
                rad *= kShrinkFail;
                return false;
            }

            const LightBlock save_bl = blk_at(k - 1, d);
            const LightBlock save_br = blk_at(k, d);
            const bool rev_l_before = has_smooth_section_reversal(k - 1, S, old_l);
            const bool rev_r_before = has_smooth_section_reversal(k, S, old_r);
            for (size_t ci = 0; ci < n_c; ++ci) {
                const Cand& c = cands[ci];
                cv(k, d) = c.v;
                ca(k, d) = c.a;
                bool ok = compute_block_1d(k - 1, d, cv(k - 1, d), ca(k - 1, d), c.v, c.a, blk_at(k - 1, d))
                    && compute_block_1d(k, d, c.v, c.a, cv(k + 1, d), ca(k + 1, d), blk_at(k, d));
                if (ok) {
                    t_sync_[k - 1] = synchronize_section_from_incumbent(k - 1);
                    t_sync_[k] = synchronize_section_from_incumbent(k);
                    size_t fd = 0;
                    const double rl = realize_single_section(k - 1, sync, fd);
                    const double rr = (rl >= 0.0) ? realize_single_section(k, sync, fd) : -1.0;
                    ok = rl >= 0.0 && rr >= 0.0 && old_pair - (rl + rr) > tol;
                    if (ok) {
                        const double dl = eval_section_max_deviation(k - 1, rl);
                        const double dr = eval_section_max_deviation(k, rr);
                        ok = dl <= dev_cap(k - 1) && dr <= dev_cap(k)
                            && (rev_l_before || !has_smooth_section_reversal(k - 1, S, rl))
                            && (rev_r_before || !has_smooth_section_reversal(k, S, rr));
                        if (ok) {
                            polish_dev_[k - 1] = dl;
                            polish_dev_[k] = dr;
                            total_dur -= old_pair - (rl + rr);
                            if (!c.boundary) {
                                rad *= kShrinkInterior;
                            }
                            return true;
                        }
                    }
                }
                cv(k, d) = v0;
                ca(k, d) = a0;
                blk_at(k - 1, d) = save_bl;
                blk_at(k, d) = save_br;
                t_sync_[k - 1] = old_l;
                t_sync_[k] = old_r;
            }
            // Keep the incumbent's realized profiles valid for subsequent reversal/deviation checks.
            size_t fd = 0;
            realize_single_section(k - 1, sync, fd);
            realize_single_section(k, sync, fd);
            t_sync_[k - 1] = old_l;
            t_sync_[k] = old_r;
            rad *= kShrinkFail;
            return false;
        };

        for (size_t sweep = 0; sweep < max_sweeps; ++sweep) {
            bool any_active = false;
            for (size_t i = 1; i <= N; ++i) {
                const size_t k = (sweep % 2 == 0) ? i : (N + 1 - i);
                if (force_phase_sec_[k - 1] != 0 || force_phase_sec_[k] != 0) {
                    continue;
                }
                bool moved_k = false;
                for (size_t d : enabled_dofs_) {
                    if (rad_at(k, d) < kMinRad) {
                        continue;
                    }
                    any_active = true;
                    moved_k = polish_one(k, d) || moved_k;
                }
                if (moved_k) {
                    // Neighbouring sections changed: re-open the adjacent waypoints.
                    for (size_t kn : {k - 1, k + 1}) {
                        if (kn >= 1 && kn <= N) {
                            for (size_t d : enabled_dofs_) {
                                rad_at(kn, d) = std::max(rad_at(kn, d), kReopenRad);
                            }
                        }
                    }
                }
            }
            if (!any_active) {
                break;
            }
        }

        total_dur = 0.0;
        for (size_t k = 0; k < S; ++k) {
            total_dur += t_sync_[k];
        }
    }

    void smooth_slack_axes(size_t N, size_t max_passes) {
        if (enabled_dofs_.size() <= 1 || max_passes == 0) {
            return;
        }
        for (size_t pass = 0; pass < max_passes; ++pass) {
            bool any_changed = false;
            for (size_t k = 1; k <= N; ++k) {
                const double tl = t_sync_[k - 1];
                const double tr = t_sync_[k];
                if (tl <= 1e-9 || tr <= 1e-9) {
                    continue;
                }
                const double t_sum = tl + tr;
                const double tol_l = 1e-6 * std::max(1.0, tl);
                const double tol_r = 1e-6 * std::max(1.0, tr);

                for (size_t d : enabled_dofs_) {
                    const LightBlock& bl_cur = blk_at(k - 1, d);
                    const LightBlock& br_cur = blk_at(k, d);
                    if (bl_cur.t_min >= tl - tol_l || br_cur.t_min >= tr - tol_r) {
                        continue;
                    }
                    if ((bl_cur.has_a() && std::abs(bl_cur.a_r - tl) <= tol_l)
                        || (bl_cur.has_b() && std::abs(bl_cur.b_r - tl) <= tol_l)
                        || (br_cur.has_a() && std::abs(br_cur.a_r - tr) <= tol_r)
                        || (br_cur.has_b() && std::abs(br_cur.b_r - tr) <= tol_r)) {
                        continue;
                    }

                    const double p_prev = (k == 1) ? pb_[d] : pos_at(k - 1, d);
                    const double dp_l = pos_at(k, d) - p_prev;
                    const double dp_r = pos_at(k + 1, d) - pos_at(k, d);
                    const double vl = dp_l / tl;
                    const double vr = dp_r / tr;

                    double v_tgt = 0.0;
                    double a_tgt = 0.0;
                    if (dp_l * dp_r > 0.0) {
                        v_tgt = (tr * vl + tl * vr) / t_sum;
                        a_tgt = 2.0 * (vr - vl) / t_sum;
                    } else {
                        v_tgt = 0.0;
                        a_tgt = 0.5 * (2.0 * (vr - vl) / t_sum);
                    }
                    project_state(v_tgt, a_tgt, bnd_at(k, d));

                    const auto& b = bnd_at(k, d);
                    const double dv_diff = std::abs(v_tgt - cv(k, d));
                    const double da_diff = std::abs(a_tgt - ca(k, d));
                    if (dv_diff <= 0.02 * (b.v_max - b.v_min) && da_diff <= 0.05 * (b.a_max - b.a_min)) {
                        continue;
                    }

                    const double alphas[2] = {1.0, 0.5};
                    const size_t n_try = (pass > 0 || number_smoothing_steps_ > 0) ? 2 : 1;
                    for (size_t ai = 0; ai < n_try; ++ai) {
                        double vn = cv(k, d) + alphas[ai] * (v_tgt - cv(k, d));
                        double an = ca(k, d) + alphas[ai] * (a_tgt - ca(k, d));
                        project_state(vn, an, b);

                        LightBlock bl_new, br_new;
                        if (!compute_block_1d(k - 1, d, cv(k - 1, d), ca(k - 1, d), vn, an, bl_new)) {
                            continue;
                        }
                        if (bl_new.is_blocked(tl)) {
                            continue;
                        }
                        if (!compute_block_1d(k, d, vn, an, cv(k + 1, d), ca(k + 1, d), br_new)) {
                            continue;
                        }
                        if (br_new.is_blocked(tr)) {
                            continue;
                        }
                        cv(k, d) = vn;
                        ca(k, d) = an;
                        blk_at(k - 1, d) = bl_new;
                        blk_at(k, d) = br_new;
                        any_changed = true;
                        break;
                    }
                }
            }
            if (!any_changed) {
                break;
            }
        }
    }

    static inline double eval_profile_pos(const Profile& p, bool is_sec0, double t_loc) {
        double td = t_loc;
        if (is_sec0 && p.brake.duration > 0.0) {
            if (td < p.brake.duration) {
                const size_t idx = (td < p.brake.t[0]) ? 0 : 1;
                if (idx > 0) {
                    td -= p.brake.t[0];
                }
                return std::get<0>(integrate(td, p.brake.p[idx], p.brake.v[idx], p.brake.a[idx], p.brake.j[idx]));
            }
            td -= p.brake.duration;
        }
        if (td >= p.t_sum.back()) {
            return std::get<0>(integrate(td - p.t_sum.back(), p.p.back(), p.v.back(), p.a.back(), 0.0));
        }
        const auto it = std::upper_bound(p.t_sum.begin(), p.t_sum.end(), td);
        const size_t idx = static_cast<size_t>(std::distance(p.t_sum.begin(), it));
        if (idx > 0) {
            td -= p.t_sum[idx - 1];
        }
        return std::get<0>(integrate(td, p.p[idx], p.v[idx], p.a[idx], p.j[idx]));
    }

    double eval_point_deviation(size_t k, double t_loc, double seg_norm2) const {
        const bool is_sec0 = (k == 0);
        double dot = 0.0;
        for (size_t d : enabled_dofs_) {
            const double p_start = is_sec0 ? p0_orig_[d] : pos_at(k, d);
            const double p_end = pos_at(k + 1, d);
            const double p_val = eval_profile_pos(prof_at(k, d), is_sec0, t_loc);
            dev_eval_p_[d] = p_val - p_start;
            dot += (p_val - p_start) * (p_end - p_start);
        }
        const double alpha = (seg_norm2 > 1e-24) ? std::clamp(dot / seg_norm2, 0.0, 1.0) : 0.0;
        double dist2 = 0.0;
        for (size_t d : enabled_dofs_) {
            const double p_start = is_sec0 ? p0_orig_[d] : pos_at(k, d);
            const double p_end = pos_at(k + 1, d);
            const double diff = dev_eval_p_[d] - alpha * (p_end - p_start);
            dist2 += diff * diff;
        }
        return std::sqrt(dist2);
    }

    double eval_section_max_deviation(size_t k, double t_sec) {
        if (t_sec <= 0.0 || enabled_dofs_.empty()) {
            return 0.0;
        }
        const bool is_sec0 = (k == 0);
        double seg_norm2 = 0.0;
        for (size_t d : enabled_dofs_) {
            const double p_start = is_sec0 ? p0_orig_[d] : pos_at(k, d);
            const double dp = pos_at(k + 1, d) - p_start;
            seg_norm2 += dp * dp;
        }

        dev_times_.clear();
        constexpr size_t kUniform = 24;
        for (size_t s = 0; s <= kUniform; ++s) {
            dev_times_.push_back(t_sec * (static_cast<double>(s) / static_cast<double>(kUniform)));
        }
        for (size_t d : enabled_dofs_) {
            const Profile& p = prof_at(k, d);
            const double tb = is_sec0 ? p.brake.duration : 0.0;
            if (is_sec0 && p.brake.t[0] > 0.0 && p.brake.t[0] < t_sec) {
                dev_times_.push_back(p.brake.t[0]);
            }
            if (tb > 0.0 && tb < t_sec) {
                dev_times_.push_back(tb);
            }
            for (size_t m = 0; m < 7; ++m) {
                const double ts = tb + p.t_sum[m];
                if (ts > 0.0 && ts < t_sec) {
                    dev_times_.push_back(ts);
                }
            }
        }
        std::sort(dev_times_.begin(), dev_times_.end());

        const size_t nt = dev_times_.size();
        dev_vals_.resize(nt);
        double max_dev = 0.0;
        for (size_t i = 0; i < nt; ++i) {
            const double dev = eval_point_deviation(k, dev_times_[i], seg_norm2);
            dev_vals_[i] = dev;
            if (dev > max_dev) {
                max_dev = dev;
            }
        }

        std::array<size_t, 3> peaks {0, 0, 0};
        std::array<double, 3> peak_vals {-1.0, -1.0, -1.0};
        for (size_t i = 0; i < nt; ++i) {
            const bool is_local_max = (i == 0 || dev_vals_[i] >= dev_vals_[i - 1])
                && (i + 1 == nt || dev_vals_[i] >= dev_vals_[i + 1]);
            if (!is_local_max) continue;
            for (size_t slot = 0; slot < 3; ++slot) {
                if (dev_vals_[i] > peak_vals[slot]) {
                    for (size_t sh = 2; sh > slot; --sh) {
                        peak_vals[sh] = peak_vals[sh - 1];
                        peaks[sh] = peaks[sh - 1];
                    }
                    peak_vals[slot] = dev_vals_[i];
                    peaks[slot] = i;
                    break;
                }
            }
        }

        for (size_t slot = 0; slot < 3; ++slot) {
            if (peak_vals[slot] < 0.0) break;
            const size_t best_idx = peaks[slot];
            double lo = (best_idx > 0) ? dev_times_[best_idx - 1] : 0.0;
            double hi = (best_idx + 1 < nt) ? dev_times_[best_idx + 1] : t_sec;
            if (hi - lo > 1e-12 * std::max(1.0, t_sec)) {
                constexpr double kInvPhi = 0.6180339887498949;
                double c = hi - kInvPhi * (hi - lo);
                double d = lo + kInvPhi * (hi - lo);
                double fc = eval_point_deviation(k, c, seg_norm2);
                double fd = eval_point_deviation(k, d, seg_norm2);
                max_dev = std::max({max_dev, fc, fd});
                for (int iter = 0; iter < 12; ++iter) {
                    if (fc < fd) {
                        lo = c;
                        c = d;
                        fc = fd;
                        d = lo + kInvPhi * (hi - lo);
                        fd = eval_point_deviation(k, d, seg_norm2);
                        max_dev = std::max(max_dev, fd);
                    } else {
                        hi = d;
                        d = c;
                        fd = fc;
                        c = hi - kInvPhi * (hi - lo);
                        fc = eval_point_deviation(k, c, seg_norm2);
                        max_dev = std::max(max_dev, fc);
                    }
                }
            }
        }
        return max_dev;
    }

    bool try_realize_phase_section(size_t k, double& t_sec, const Block* sec_full_blocks) {
        if (k == 0) {
            for (size_t d : enabled_dofs_) {
                if (brake_profiles_[d].duration > 0.0) {
                    return false;
                }
            }
        }

        auto get_val = [&](size_t d, int kind) -> double {
            const double p0 = (k == 0) ? pb_[d] : pos_at(k, d);
            switch (kind) {
                case 0: return pos_at(k + 1, d) - p0;
                case 1: return cv(k, d);
                case 2: return ca(k, d);
                case 3: return cv(k + 1, d);
                default: return ca(k + 1, d);
            }
        };

        std::optional<size_t> scale_dof;
        int scale_kind = -1;
        double max_abs_val = 0.0;
        for (size_t d : enabled_dofs_) {
            for (int kind = 0; kind < 5; ++kind) {
                const double av = std::abs(get_val(d, kind));
                if (av > max_abs_val && av > kEps) {
                    max_abs_val = av;
                    scale_dof = d;
                    scale_kind = kind;
                }
            }
        }
        if (!scale_dof) {
            return false;
        }
        const size_t sd = *scale_dof;
        const double scale = get_val(sd, scale_kind);
        const double r0 = get_val(sd, 0) / scale;
        const double r1 = get_val(sd, 1) / scale;
        const double r2 = get_val(sd, 2) / scale;
        const double r3 = get_val(sd, 3) / scale;
        const double r4 = get_val(sd, 4) / scale;

        for (size_t d : enabled_dofs_) {
            const double cs = get_val(d, scale_kind);
            if (std::abs(get_val(d, 0) - r0 * cs) > 1e-11 * std::max(1.0, std::abs(get_val(d, 0)))
                || std::abs(get_val(d, 1) - r1 * cs) > 1e-11 * std::max(1.0, std::abs(get_val(d, 1)))
                || std::abs(get_val(d, 2) - r2 * cs) > 1e-11 * std::max(1.0, std::abs(get_val(d, 2)))
                || std::abs(get_val(d, 3) - r3 * cs) > 1e-11 * std::max(1.0, std::abs(get_val(d, 3)))
                || std::abs(get_val(d, 4) - r4 * cs) > 1e-11 * std::max(1.0, std::abs(get_val(d, 4)))) {
                return false;
            }
        }

        std::optional<size_t> limiting_dof;
        const double match_tol = 16.0 * kEps * std::max(1.0, t_sec);
        Profile lim_prof;
        double ctrl_lim = 0.0;
        for (size_t d : enabled_dofs_) {
            const Block& b = sec_full_blocks[d];
            if (std::abs(t_sec - b.t_min) <= match_tol) {
                limiting_dof = d;
                lim_prof = b.p_min;
                ctrl_lim = (lim_prof.direction == Profile::Direction::UP) ? lim_at(k, d).j_max : -lim_at(k, d).j_max;
                break;
            }
            if (b.a && std::abs(t_sec - b.a->right) <= match_tol) {
                limiting_dof = d;
                lim_prof = b.a->profile;
                ctrl_lim = (lim_prof.direction == Profile::Direction::UP) ? lim_at(k, d).j_max : -lim_at(k, d).j_max;
                break;
            }
            if (b.b && std::abs(t_sec - b.b->right) <= match_tol) {
                limiting_dof = d;
                lim_prof = b.b->profile;
                ctrl_lim = (lim_prof.direction == Profile::Direction::UP) ? lim_at(k, d).j_max : -lim_at(k, d).j_max;
                break;
            }
        }

        if (limiting_dof) {
            const size_t ld = *limiting_dof;
            const double scale_lim = get_val(ld, scale_kind);
            if (std::abs(scale_lim) > kEps) {
                bool all_ok = true;
                for (size_t d : enabled_dofs_) {
                    phase_new_ctrl_[d] = ctrl_lim * get_val(d, scale_kind) / scale_lim;
                }
                for (size_t d : enabled_dofs_) {
                    if (d == ld) continue;
                    const auto& lim = lim_at(k, d);
                    const double p0 = (k == 0) ? pb_[d] : pos_at(k, d);
                    Profile p;
                    p.brake.duration = 0.0;
                    p.set_boundary(p0, cv(k, d), ca(k, d), pos_at(k + 1, d), cv(k + 1, d), ca(k + 1, d));
                    p.t = lim_prof.t;
                    p.control_signs = lim_prof.control_signs;
                    bool ok = (p.control_signs == Profile::ControlSigns::UDDU)
                        ? p.check_with_timing<Profile::ControlSigns::UDDU, Profile::ReachedLimits::NONE>(
                            t_sec, phase_new_ctrl_[d], lim.v_max, lim.v_min, lim.a_max, lim.a_min, lim.j_max)
                        : p.check_with_timing<Profile::ControlSigns::UDUD, Profile::ReachedLimits::NONE>(
                            t_sec, phase_new_ctrl_[d], lim.v_max, lim.v_min, lim.a_max, lim.a_min, lim.j_max);
                    if (!ok) {
                        all_ok = false;
                        break;
                    }
                    p.limits = lim_prof.limits;
                    prof_at(k, d) = p;
                }
                if (all_ok) {
                    prof_at(k, ld) = lim_prof;
                    return true;
                }
            }
        }

        double norm2 = 0.0;
        for (size_t d : enabled_dofs_) {
            const double c = get_val(d, scale_kind);
            norm2 += c * c;
        }
        const double norm = std::sqrt(norm2);
        if (norm <= kEps) {
            return false;
        }
        for (size_t d : enabled_dofs_) {
            phase_sec_u_[d] = get_val(d, scale_kind) / norm;
        }
        double ds = 0.0, sv0 = 0.0, sa0 = 0.0, sv1 = 0.0, sa1 = 0.0;
        SectionLimits sl {-kInf, kInf, -kInf, kInf, kInf, -kInf, kInf};
        for (size_t d : enabled_dofs_) {
            const double u = phase_sec_u_[d];
            ds += get_val(d, 0) * u;
            sv0 += get_val(d, 1) * u;
            sa0 += get_val(d, 2) * u;
            sv1 += get_val(d, 3) * u;
            sa1 += get_val(d, 4) * u;
            if (std::abs(u) <= 1e-14) continue;
            const auto& l = lim_at(k, d);
            if (u > 0.0) {
                sl.v_max = std::min(sl.v_max, l.v_max / u);
                sl.v_min = std::max(sl.v_min, l.v_min / u);
                sl.a_max = std::min(sl.a_max, l.a_max / u);
                sl.a_min = std::max(sl.a_min, l.a_min / u);
            } else {
                sl.v_max = std::min(sl.v_max, l.v_min / u);
                sl.v_min = std::max(sl.v_min, l.v_max / u);
                sl.a_max = std::min(sl.a_max, l.a_min / u);
                sl.a_min = std::max(sl.a_min, l.a_max / u);
            }
            sl.j_max = std::min(sl.j_max, l.j_max / std::abs(u));
        }
        if (!std::isfinite(sl.v_max) || !std::isfinite(sl.v_min) || !std::isfinite(sl.a_max) || !std::isfinite(sl.a_min) || !std::isfinite(sl.j_max) || sl.j_max <= 0.0) {
            return false;
        }

        Profile sp;
        sp.brake.duration = 0.0;
        sp.set_boundary(0.0, sv0, sa0, ds, sv1, sa1);
        double t_use = t_sec;
        PositionThirdOrderStep2 step2 {t_use, 0.0, sv0, sa0, ds, sv1, sa1, sl.v_max, sl.v_min, sl.a_max, sl.a_min, sl.j_max};
        bool got_sp = step2.get_profile(sp);

        if (!got_sp && force_phase_sec_[k] != 0) {
            Profile sp_in = sp;
            Block blk_s;
            PositionThirdOrderStep1 step1 {0.0, sv0, sa0, ds, sv1, sa1, sl.v_max, sl.v_min, sl.a_max, sl.a_min, sl.j_max};
            if (step1.get_profile(sp_in, blk_s) && std::isfinite(blk_s.t_min) && blk_s.t_min <= kMaxValidDuration) {
                double t_col = std::max({t_sec, min_dur_[k], blk_s.t_min});
                for (int iter = 0; iter < 4; ++iter) {
                    if (blk_s.a && blk_s.a->left < t_col && t_col < blk_s.a->right) {
                        t_col = blk_s.a->right;
                    } else if (blk_s.b && blk_s.b->left < t_col && t_col < blk_s.b->right) {
                        t_col = blk_s.b->right;
                    } else {
                        break;
                    }
                }
                if (std::isfinite(t_col) && t_col <= kMaxValidDuration && !blk_s.is_blocked(t_col)) {
                    const double col_tol = 16.0 * kEps * std::max(1.0, t_col);
                    if (std::abs(t_col - blk_s.t_min) <= col_tol) {
                        sp = blk_s.p_min;
                        t_use = blk_s.t_min;
                        got_sp = true;
                    } else if (blk_s.a && std::abs(t_col - blk_s.a->right) <= col_tol) {
                        sp = blk_s.a->profile;
                        t_use = blk_s.a->right;
                        got_sp = true;
                    } else if (blk_s.b && std::abs(t_col - blk_s.b->right) <= col_tol) {
                        sp = blk_s.b->profile;
                        t_use = blk_s.b->right;
                        got_sp = true;
                    } else {
                        sp = sp_in;
                        PositionThirdOrderStep2 step2_col {t_col, 0.0, sv0, sa0, ds, sv1, sa1, sl.v_max, sl.v_min, sl.a_max, sl.a_min, sl.j_max};
                        if (step2_col.get_profile(sp)) {
                            t_use = t_col;
                            got_sp = true;
                        }
                    }
                }
            }
        }
        if (!got_sp) {
            return false;
        }

        double s_jf = 0.0;
        for (size_t m = 0; m < 7; ++m) {
            if (sp.t[m] > 0.0 && std::abs(sp.j[m]) > 0.0) {
                double sgn = 1.0;
                if (m == 2 || (m == 4 && sp.control_signs == Profile::ControlSigns::UDDU) || (m == 6 && sp.control_signs == Profile::ControlSigns::UDUD)) {
                    sgn = -1.0;
                }
                s_jf = sgn * sp.j[m];
                break;
            }
        }

        for (size_t d : enabled_dofs_) {
            const auto& lim = lim_at(k, d);
            const double p0 = (k == 0) ? pb_[d] : pos_at(k, d);
            Profile p;
            p.brake.duration = 0.0;
            p.set_boundary(p0, cv(k, d), ca(k, d), pos_at(k + 1, d), cv(k + 1, d), ca(k + 1, d));
            p.t = sp.t;
            p.control_signs = sp.control_signs;
            const double jf_d = s_jf * phase_sec_u_[d];
            bool ok = (p.control_signs == Profile::ControlSigns::UDDU)
                ? p.check_with_timing<Profile::ControlSigns::UDDU, Profile::ReachedLimits::NONE>(
                    t_use, jf_d, lim.v_max, lim.v_min, lim.a_max, lim.a_min, lim.j_max)
                : p.check_with_timing<Profile::ControlSigns::UDUD, Profile::ReachedLimits::NONE>(
                    t_use, jf_d, lim.v_max, lim.v_min, lim.a_max, lim.a_min, lim.j_max);
            if (!ok) {
                return false;
            }
            p.limits = sp.limits;
            prof_at(k, d) = p;
        }
        t_sec = t_use;
        t_sync_[k] = t_use;
        return true;
    }

    double realize_single_section(size_t k, Synchronization sync, size_t& fail_dof) {
        double t_sec = t_sync_[k];
        if (!std::isfinite(t_sec) || t_sec < 0.0) {
            fail_dof = enabled_dofs_.empty() ? 0 : enabled_dofs_[0];
            return -1.0;
        }

        for (size_t d : enabled_dofs_) {
            if (!compute_full_block_1d(k, d, cv(k, d), ca(k, d), cv(k + 1, d), ca(k + 1, d), sec_full_blocks_[d])) {
                fail_dof = d;
                return -1.0;
            }
        }

        if (t_sec == 0.0) {
            for (size_t d : enabled_dofs_) {
                prof_at(k, d) = sec_full_blocks_[d].p_min;
            }
            return 0.0;
        }

        const bool want_phase = (sync == Synchronization::Phase || force_phase_sec_[k] != 0) && enabled_dofs_.size() > 1;
        bool phase_done = false;
        if (want_phase) {
            phase_done = try_realize_phase_section(k, t_sec, sec_full_blocks_.data());
        }

        if (!phase_done) {
            bool section_ok = false;
            double t_try = t_sec;
            size_t last_fail_d = enabled_dofs_[0];
            for (int retry = 0; retry < 18; ++retry) {
                bool all_ok = true;
                double t_bump = -1.0;
                for (size_t d : enabled_dofs_) {
                    const Block& blk = sec_full_blocks_[d];
                    Profile& p = prof_at(k, d);
                    const double p0 = (k == 0) ? pb_[d] : pos_at(k, d);
                    const double p1 = pos_at(k + 1, d);
                    const double v0 = cv(k, d);
                    const double a0 = ca(k, d);
                    const double v1 = cv(k + 1, d);
                    const double a1 = ca(k + 1, d);
                    const auto& lim = lim_at(k, d);
                    const double brk_d = (k == 0) ? brake_profiles_[d].duration : 0.0;
                    const double match_tol = 16.0 * kEps * std::max(1.0, t_try);

                    if (std::abs(t_try - blk.t_min) <= match_tol) {
                        p = blk.p_min;
                        continue;
                    }
                    if (blk.a && std::abs(t_try - blk.a->right) <= match_tol) {
                        p = blk.a->profile;
                        continue;
                    }
                    if (blk.b && std::abs(t_try - blk.b->right) <= match_tol) {
                        p = blk.b->profile;
                        continue;
                    }

                    double t_prof = t_try - brk_d;
                    if (t_prof < 0.0 && t_prof >= -match_tol) {
                        t_prof = 0.0;
                    }
                    if (t_prof >= 0.0 && p0 == p1 && v0 == 0.0 && a0 == 0.0 && v1 == 0.0 && a1 == 0.0) {
                        if (k == 0) {
                            p.brake = brake_profiles_[d];
                        } else {
                            p.brake.duration = 0.0;
                        }
                        p.t = {0.0, 0.0, 0.0, t_prof, 0.0, 0.0, 0.0};
                        p.t_sum = {0.0, 0.0, 0.0, t_prof, t_prof, t_prof, t_prof};
                        p.j = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                        p.p.fill(p0);
                        p.v.fill(0.0);
                        p.a.fill(0.0);
                        p.pf = p1; p.vf = 0.0; p.af = 0.0;
                        continue;
                    }

                    if (k == 0) {
                        p.brake = brake_profiles_[d];
                    } else {
                        p.brake.duration = 0.0;
                    }
                    p.set_boundary(p0, v0, a0, p1, v1, a1);

                    bool ok = false;
                    if (t_prof >= 0.0) {
                        PositionThirdOrderStep2 step2 {t_prof, p0, v0, a0, p1, v1, a1, lim.v_max, lim.v_min, lim.a_max, lim.a_min, lim.j_max};
                        ok = step2.get_profile(p);
                    }
                    if (!ok) {
                        const double loose_tol = 1e-9 * std::max(1.0, t_try);
                        if (std::abs(t_try - blk.t_min) <= loose_tol) {
                            p = blk.p_min;
                            ok = true;
                        } else if (blk.a && std::abs(t_try - blk.a->right) <= loose_tol) {
                            p = blk.a->profile;
                            ok = true;
                        } else if (blk.b && std::abs(t_try - blk.b->right) <= loose_tol) {
                            p = blk.b->profile;
                            ok = true;
                        }
                    }
                    if (!ok) {
                        all_ok = false;
                        last_fail_d = d;
                        if (blk.a && blk.a->right > t_try + kEps * std::max(1.0, t_try)) {
                            t_bump = (t_bump < 0.0) ? blk.a->right : std::min(t_bump, blk.a->right);
                        } else if (blk.b && blk.b->right > t_try + kEps * std::max(1.0, t_try)) {
                            t_bump = (t_bump < 0.0) ? blk.b->right : std::min(t_bump, blk.b->right);
                        }
                    }
                }
                if (all_ok) {
                    t_sec = t_try;
                    t_sync_[k] = t_try;
                    section_ok = true;
                    break;
                }
                if (t_bump > t_try && t_bump <= kMaxValidDuration) {
                    t_try = synchronize_section_exact(k, &blocks_[k * num_dofs_], 1, t_bump);
                } else {
                    static constexpr double kNudge[12] {1e-6, 1e-4, 1e-3, 1e-2, 0.05, 0.15, 0.35, 0.75, 1.5, 3.0, 6.0, 12.0};
                    const double nf = kNudge[std::min(retry, 11)];
                    const double next_t = synchronize_section_exact(k, &blocks_[k * num_dofs_], 1, t_try * (1.0 + nf) + 1e-9);
                    if (!std::isfinite(next_t) || next_t > kMaxValidDuration) {
                        break;
                    }
                    t_try = next_t;
                }
            }
            if (!section_ok) {
                fail_dof = last_fail_d;
                return -1.0;
            }
        }
        return t_sec;
    }

    bool realize_trajectory(size_t S, Synchronization sync, double& out_total_dur, size_t& fail_sec, size_t& fail_dof) {
        double t_cum = 0.0;
        fail_sec = 0;
        fail_dof = 0;
        for (size_t d = 0; d < num_dofs_; ++d) {
            drift_p_[d] = p0_orig_[d];
            drift_v_[d] = v0_orig_[d];
            drift_a_[d] = a0_orig_[d];
        }

        for (size_t k = 0; k < S; ++k) {
            const double t_sec = realize_single_section(k, sync, fail_dof);
            if (t_sec < 0.0) {
                fail_sec = k;
                return false;
            }

            for (size_t d = 0; d < num_dofs_; ++d) {
                if (is_enabled_[d]) {
                    continue;
                }
                Profile& p = prof_at(k, d);
                p.brake.duration = 0.0;
                p.t = {t_sec, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                p.t_sum = {t_sec, t_sec, t_sec, t_sec, t_sec, t_sec, t_sec};
                p.j = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                p.p[0] = drift_p_[d];
                p.v[0] = drift_v_[d];
                p.a[0] = drift_a_[d];
                const auto [p1, v1, a1] = integrate(t_sec, drift_p_[d], drift_v_[d], drift_a_[d], 0.0);
                for (size_t i = 1; i < 8; ++i) {
                    p.p[i] = p1;
                    p.v[i] = v1;
                    p.a[i] = a1;
                }
                p.pf = p1;
                p.vf = v1;
                p.af = a1;
                drift_p_[d] = p1;
                drift_v_[d] = v1;
                drift_a_[d] = a1;
            }

            t_cum += t_sec;
            out_cum_times_[k] = t_cum;
        }

        out_total_dur = t_cum;
        return std::isfinite(t_cum);
    }

    bool recompute_section_range(size_t k_lo, size_t k_hi) {
        for (size_t k = k_lo; k < k_hi; ++k) {
            for (size_t d : enabled_dofs_) {
                if (!compute_block_1d(k, d, cv(k, d), ca(k, d), cv(k + 1, d), ca(k + 1, d), blk_at(k, d), false)) {
                    return false;
                }
            }
            t_sync_[k] = synchronize_section_from_incumbent(k);
        }
        return true;
    }

    template<typename SectionOkFn>
    bool cleanup_reversals_and_blocked_jumps(size_t N, Synchronization sync, double& final_dur, SectionOkFn&& section_ok) {
        const size_t S = N + 1;
        for (int clean_pass = 0; clean_pass < 6; ++clean_pass) {
            bool any_cleaned = false;
            for (size_t k = S; k-- > 0;) {
                const bool is_jump = has_blocked_jump(k);
                const bool is_rev = has_smooth_section_reversal(k, S, t_sync_[k]);
                if (!is_jump && !is_rev) {
                    continue;
                }
                const bool has_left = (k >= 1);
                const bool has_right = (k + 1 <= N);
                if (!has_left && !has_right) {
                    continue;
                }
                if (has_left) {
                    for (size_t d : enabled_dofs_) { sv_l_[d] = cv(k, d); sa_l_[d] = ca(k, d); }
                }
                if (has_right) {
                    for (size_t d : enabled_dofs_) { sv_r_[d] = cv(k + 1, d); sa_r_[d] = ca(k + 1, d); }
                }
                const size_t k_lo = has_left ? (k - 1) : 0;
                const size_t k_hi = std::min(S, k + 2);
                double old_span = 0.0;
                for (size_t j = k_lo; j < k_hi; ++j) {
                    old_span += t_sync_[j];
                }
                auto restore_saved = [&]() {
                    if (has_left) {
                        for (size_t d : enabled_dofs_) { cv(k, d) = sv_l_[d]; ca(k, d) = sa_l_[d]; }
                    }
                    if (has_right) {
                        for (size_t d : enabled_dofs_) { cv(k + 1, d) = sv_r_[d]; ca(k + 1, d) = sa_r_[d]; }
                    }
                    recompute_section_range(k_lo, k_hi);
                    for (size_t j = k_lo; j < k_hi; ++j) {
                        size_t fd_j = 0;
                        realize_single_section(j, sync, fd_j);
                    }
                };
                auto test_gamma = [&](double gamma) -> bool {
                    const double g2 = gamma * gamma;
                    if (has_left) {
                        for (size_t d : enabled_dofs_) {
                            double v = gamma * sv_l_[d];
                            double a = g2 * sa_l_[d];
                            project_state(v, a, bnd_at(k, d));
                            cv(k, d) = v;
                            ca(k, d) = a;
                        }
                    }
                    if (has_right) {
                        for (size_t d : enabled_dofs_) {
                            double v = gamma * sv_r_[d];
                            double a = g2 * sa_r_[d];
                            project_state(v, a, bnd_at(k + 1, d));
                            cv(k + 1, d) = v;
                            ca(k + 1, d) = a;
                        }
                    }
                    if (!recompute_section_range(k_lo, k_hi)) {
                        return false;
                    }
                    double new_span = 0.0;
                    for (size_t j = k_lo; j < k_hi; ++j) {
                        size_t fd_j = 0;
                        const double tj = realize_single_section(j, sync, fd_j);
                        if (tj < 0.0 || !section_ok(j, tj)) {
                            return false;
                        }
                        if (j == k && (has_blocked_jump(k) || has_smooth_section_reversal(k, S, tj))) {
                            return false;
                        }
                        if (!is_rev && has_blocked_jump(j)) {
                            return false;
                        }
                        new_span += tj;
                    }
                    return is_rev || (new_span <= old_span + 0.05);
                };
                if (test_gamma(0.0)) {
                    double lo = 0.0;
                    double hi = 1.0;
                    for (int bi = 0; bi < 8; ++bi) {
                        const double mid = 0.5 * (lo + hi);
                        if (test_gamma(mid)) {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    test_gamma(lo);
                    any_cleaned = true;
                } else {
                    restore_saved();
                }
            }
            if (!any_cleaned) {
                break;
            }
            size_t fs = 0, fd = 0;
            if (!realize_trajectory(S, sync, final_dur, fs, fd)) {
                return false;
            }
        }
        return true;
    }

    //! Verify and enforce positional and path-deviation constraints on the realized trajectory.
    bool enforce_path_and_position_constraints(size_t N, Synchronization sync, double& final_dur) {
        const size_t S = N + 1;

        auto section_ok_base = [&](size_t k, double t_sec) -> bool {
            if (has_pos_limits_) {
                for (size_t d : enabled_dofs_) {
                    const auto& lim = lim_at(k, d);
                    if (!std::isfinite(lim.p_min) && !std::isfinite(lim.p_max)) {
                        continue;
                    }
                    const Profile& prof = prof_at(k, d);
                    Bound ext = prof.get_position_extrema();
                    const double t_act = ((k == 0) ? prof.brake.duration : 0.0) + prof.t_sum.back();
                    if (t_sec > t_act) {
                        const double dt = t_sec - t_act;
                        Profile::check_step_for_position_extremum(t_act, dt, prof.p.back(), prof.v.back(), prof.a.back(), 0.0, ext);
                        const double pe = std::get<0>(integrate(dt, prof.p.back(), prof.v.back(), prof.a.back(), 0.0));
                        ext.min = std::min(ext.min, pe);
                        ext.max = std::max(ext.max, pe);
                    }
                    const double tol = 1e-7 * std::max({1.0, std::isfinite(lim.p_min) ? std::abs(lim.p_min) : 0.0, std::isfinite(lim.p_max) ? std::abs(lim.p_max) : 0.0});
                    if ((std::isfinite(lim.p_min) && ext.min < lim.p_min - tol)
                        || (std::isfinite(lim.p_max) && ext.max > lim.p_max + tol)) {
                        return false;
                    }
                }
            }
            if (has_path_dev_limit_ && std::isfinite(dev_lim_[k])) {
                const double tol = 1e-6 * std::max(1.0, dev_lim_[k]);
                const double dev = eval_section_max_deviation(k, t_sec);
                if (dev > dev_lim_[k] + tol) {
                    return false;
                }
            }
            return true;
        };

        auto section_ok_full = [&](size_t k, double t_sec) -> bool {
            return section_ok_base(k, t_sec) && !has_smooth_section_reversal(k, S, t_sec);
        };

        bool all_base_compliant = true;
        bool all_full_compliant = true;
        for (size_t k = 0; k < S; ++k) {
            const double t_sec = out_cum_times_[k] - ((k > 0) ? out_cum_times_[k - 1] : 0.0);
            if (!section_ok_base(k, t_sec)) {
                all_base_compliant = false;
                all_full_compliant = false;
                break;
            }
            if (has_smooth_section_reversal(k, S, t_sec)) {
                all_full_compliant = false;
            }
        }
        if (all_full_compliant) {
            return cleanup_reversals_and_blocked_jumps(N, sync, final_dur, section_ok_base);
        }

        if (!all_base_compliant && N > 0 && has_path_dev_limit_ && enabled_dofs_.size() > 1 && detect_collinearity(S)) {
            double col_dp_dur = kInf;
            if (solve_collinear_phase_dp(N, col_dp_dur)) {
                const size_t D = num_dofs_;
                std::copy_n(cur_v_.begin(), (N + 2) * D, one_d_v_.begin());
                std::copy_n(cur_a_.begin(), (N + 2) * D, one_d_a_.begin());
                for (size_t k = 1; k <= N; ++k) {
                    for (size_t d : enabled_dofs_) {
                        cv(k, d) = j_cur_v_[k * D + d];
                        ca(k, d) = j_cur_a_[k * D + d];
                    }
                }
                std::copy_n(j_cur_blocks_.begin(), S * D, blocks_.begin());
                std::copy_n(j_cur_tsync_.begin(), S, t_sync_.begin());
                for (size_t k = 0; k < S; ++k) {
                    force_phase_sec_[k] = 1;
                }
                double col_realized_dur = 0.0;
                size_t fs = 0, fd = 0;
                bool col_ok = realize_trajectory(S, Synchronization::Phase, col_realized_dur, fs, fd);
                if (col_ok) {
                    for (size_t k = 0; k < S; ++k) {
                        const double t_sec = out_cum_times_[k] - ((k > 0) ? out_cum_times_[k - 1] : 0.0);
                        if (!section_ok_full(k, t_sec)) {
                            col_ok = false;
                            break;
                        }
                    }
                }
                if (col_ok) {
                    final_dur = col_realized_dur;
                    return true;
                }
                std::copy_n(one_d_v_.begin(), (N + 2) * D, cur_v_.begin());
                std::copy_n(one_d_a_.begin(), (N + 2) * D, cur_a_.begin());
                for (size_t k = 0; k < S; ++k) {
                    force_phase_sec_[k] = (std::isfinite(dev_lim_[k]) && dev_lim_[k] == 0.0) ? 1 : 0;
                }
                recompute_section_range(0, S);
                realize_trajectory(S, sync, final_dur, fs, fd);
            }
        }

        for (int pass = 0; pass < 12; ++pass) {
            bool any_viol = false;
            for (size_t idx = 0; idx < S; ++idx) {
                const size_t k = (pass & 1) ? (S - 1 - idx) : idx;
                if (section_ok_full(k, t_sync_[k])) {
                    continue;
                }
                any_viol = true;

                if (has_path_dev_limit_ && !force_phase_sec_[k] && !section_ok_base(k, t_sync_[k])) {
                    force_phase_sec_[k] = 1;
                    size_t fd = 0;
                    const double t_new = realize_single_section(k, sync, fd);
                    if (t_new >= 0.0 && section_ok_full(k, t_new)) {
                        continue;
                    }
                }

                const bool has_left = (k >= 1);
                const bool has_right = (k + 1 <= N);
                if (!has_left && !has_right) {
                    continue;
                }

                if (has_left) {
                    for (size_t d : enabled_dofs_) { sv_l_[d] = cv(k, d); sa_l_[d] = ca(k, d); }
                }
                if (has_right) {
                    for (size_t d : enabled_dofs_) { sv_r_[d] = cv(k + 1, d); sa_r_[d] = ca(k + 1, d); }
                }

                const size_t k_lo = has_left ? (k - 1) : 0;
                const size_t k_hi = std::min(S, k + 2);

                auto apply_gamma = [&](double gamma, double* out_dev = nullptr) -> bool {
                    const double g2 = gamma * gamma;
                    if (has_left) {
                        for (size_t d : enabled_dofs_) {
                            double v = gamma * sv_l_[d];
                            double a = g2 * sa_l_[d];
                            project_state(v, a, bnd_at(k, d));
                            cv(k, d) = v;
                            ca(k, d) = a;
                        }
                    }
                    if (has_right) {
                        for (size_t d : enabled_dofs_) {
                            double v = gamma * sv_r_[d];
                            double a = g2 * sa_r_[d];
                            project_state(v, a, bnd_at(k + 1, d));
                            cv(k + 1, d) = v;
                            ca(k + 1, d) = a;
                        }
                    }
                    if (!recompute_section_range(k_lo, k_hi)) {
                        return false;
                    }
                    size_t fd = 0;
                    const double t_k = realize_single_section(k, sync, fd);
                    if (t_k < 0.0) {
                        return false;
                    }
                    if (out_dev && has_path_dev_limit_ && std::isfinite(dev_lim_[k])) {
                        *out_dev = eval_section_max_deviation(k, t_k);
                    }
                    return section_ok_full(k, t_k);
                };

                double dev0 = kInf;
                bool zero_ok = apply_gamma(0.0, &dev0);
                if (!zero_ok && has_path_dev_limit_ && !force_phase_sec_[k]) {
                    force_phase_sec_[k] = 1;
                    zero_ok = apply_gamma(0.0, &dev0);
                }
                if (zero_ok) {
                    double lo = 0.0;
                    double hi = 1.0;
                    for (int bi = 0; bi < 10; ++bi) {
                        const double mid = 0.5 * (lo + hi);
                        if (apply_gamma(mid)) {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    apply_gamma(lo);
                } else {
                    double best_g = 0.0;
                    double best_dev = dev0;
                    bool found_feas = false;
                    for (double g : {0.25, 0.5, 0.75, 1.0}) {
                        double dg = kInf;
                        if (apply_gamma(g, &dg)) {
                            best_g = g;
                            found_feas = true;
                            break;
                        }
                        if (dg < best_dev) {
                            best_dev = dg;
                            best_g = g;
                        }
                    }
                    if (found_feas) {
                        double lo = best_g;
                        double hi = 1.0;
                        for (int bi = 0; bi < 8; ++bi) {
                            const double mid = 0.5 * (lo + hi);
                            if (apply_gamma(mid)) {
                                lo = mid;
                            } else {
                                hi = mid;
                            }
                        }
                        apply_gamma(lo);
                    } else {
                        apply_gamma(best_g);
                    }
                }
                if (k > 0) {
                    size_t fd_prev = 0;
                    realize_single_section(k - 1, sync, fd_prev);
                }
                if (k + 1 < S) {
                    size_t fd_next = 0;
                    realize_single_section(k + 1, sync, fd_next);
                }
            }

            size_t fs = 0, fd = 0;
            if (!realize_trajectory(S, sync, final_dur, fs, fd)) {
                return false;
            }
            if (!any_viol) {
                return cleanup_reversals_and_blocked_jumps(N, sync, final_dur, section_ok_base);
            }
        }

        // Bounded zero-relaxation fallback if bisection passes did not fully propagate
        for (size_t iter = 0; iter < S + 2; ++iter) {
            bool any_viol = false;
            bool any_changed = false;
            for (size_t k = 0; k < S; ++k) {
                if (section_ok_full(k, t_sync_[k])) {
                    continue;
                }
                any_viol = true;
                if (has_path_dev_limit_ && !force_phase_sec_[k] && !section_ok_base(k, t_sync_[k])) {
                    force_phase_sec_[k] = 1;
                    any_changed = true;
                }
                for (size_t wk : {k, k + 1}) {
                    if (wk >= 1 && wk <= N) {
                        for (size_t d : enabled_dofs_) {
                            if (cv(wk, d) != 0.0 || ca(wk, d) != 0.0) {
                                cv(wk, d) = 0.0;
                                ca(wk, d) = 0.0;
                                any_changed = true;
                            }
                        }
                    }
                }
                const size_t k_lo = (k > 0) ? (k - 1) : 0;
                const size_t k_hi = std::min(S, k + 2);
                if (!recompute_section_range(k_lo, k_hi)) {
                    return false;
                }
                for (size_t j = k_lo; j < k_hi; ++j) {
                    size_t fd_j = 0;
                    realize_single_section(j, sync, fd_j);
                }
            }
            if (!any_viol) {
                return cleanup_reversals_and_blocked_jumps(N, sync, final_dur, section_ok_base);
            }
            if (!any_changed) {
                break;
            }
            size_t fs = 0, fd = 0;
            if (!realize_trajectory(S, sync, final_dur, fs, fd)) {
                return false;
            }
        }

        for (size_t k = 0; k < S; ++k) {
            if (!section_ok_base(k, t_sync_[k])) {
                return false;
            }
        }
        return cleanup_reversals_and_blocked_jumps(N, sync, final_dur, section_ok_base);
    }

    WaypointsSolveResult solve(const WaypointsSolveOptions& opt) {
        const size_t D = opt.num_dofs;
        const size_t orig_N = opt.num_waypoints;
        const size_t orig_S = orig_N + 1;
        size_t N = orig_N;
        size_t S = orig_S;

        has_pos_limits_ = opt.has_pos_limits;
        has_path_dev_limit_ = opt.has_path_dev_limit;
        number_smoothing_steps_ = opt.number_smoothing_steps;

        enabled_dofs_.clear();
        for (size_t d = 0; d < D; ++d) {
            if (is_enabled_[d]) {
                enabled_dofs_.push_back(d);
            }
        }

        // Edge case: all DoFs disabled -> pure constant-acceleration drift
        if (enabled_dofs_.empty()) {
            for (size_t k = 0; k < orig_S; ++k) {
                t_sync_[k] = min_dur_[k];
            }
            double realized_dur = 0.0;
            size_t fs = 0, fd = 0;
            if (!realize_trajectory(orig_S, opt.synchronization, realized_dur, fs, fd)) {
                return {Result::ErrorExecutionTimeCalculation, 0.0, nullptr, nullptr};
            }
            return {Result::Working, realized_dur, out_profiles_.data(), out_cum_times_.data()};
        }

        // Compute exact initial pre-braking for original section 0
        bool any_init_brake = false;
        for (size_t d : enabled_dofs_) {
            if (!compute_initial_brake(d)) {
                return {Result::ErrorExecutionTimeCalculation, 0.0, nullptr, nullptr};
            }
            if (brake_profiles_[d].duration > 0.0) {
                any_init_brake = true;
            }
        }

        auto fill_zero_profile = [](Profile& p, double pv, double vv, double av) {
            p.brake.duration = 0.0;
            p.t.fill(0.0);
            p.t_sum.fill(0.0);
            p.j.fill(0.0);
            p.p.fill(pv);
            p.v.fill(vv);
            p.a.fill(av);
            p.pf = pv;
            p.vf = vv;
            p.af = av;
        };

        auto within_tol = [&](size_t a, size_t b, double tol) -> bool {
            for (size_t d : enabled_dofs_) {
                if (std::abs(pos_at(b, d) - pos_at(a, d)) > tol) {
                    return false;
                }
            }
            return true;
        };

        auto state_in_section_box = [&](double v, double a, const SectionLimits& lim) -> bool {
            constexpr double kTol = 1e-12;
            if (v < lim.v_min - kTol || v > lim.v_max + kTol) return false;
            if (a < lim.a_min - kTol || a > lim.a_max + kTol) return false;
            if (lim.j_max > 0.0 && std::isfinite(lim.j_max)) {
                if (a > 0.0 && v + (a * a) / (2.0 * lim.j_max) > lim.v_max + kTol) return false;
                if (a < 0.0 && v - (a * a) / (2.0 * lim.j_max) < lim.v_min - kTol) return false;
            } else if (lim.j_max == 0.0 && a != 0.0) {
                return false;
            }
            return true;
        };

        auto pos_in_section_box = [&](size_t vert, size_t sec) -> bool {
            if (!has_pos_limits_) return true;
            constexpr double kTol = 1e-12;
            for (size_t d : enabled_dofs_) {
                const auto& lim = lim_at(sec, d);
                const double p = pos_at(vert, d);
                if (std::isfinite(lim.p_min) && p < lim.p_min - kTol) return false;
                if (std::isfinite(lim.p_max) && p > lim.p_max + kTol) return false;
            }
            return true;
        };

        auto eff_sec_tol = [&](size_t sec) -> double {
            double t = opt.duplicate_waypoint_threshold;
            if (std::isfinite(dev_lim_[sec])) {
                t = std::min(t, dev_lim_[sec]);
            }
            return t;
        };

        // Anti-chaining duplicate-waypoint run detection across vertices 0..orig_S
        dup_kept_.clear();
        dup_kept_.push_back(0);
        dup_run_of_[0] = 0;

        for (size_t i = 1; i < orig_S; ++i) {
            const size_t rep = dup_kept_.back();
            const double tol = eff_sec_tol(i - 1);
            bool can_merge = (min_dur_[i - 1] <= 0.0) && within_tol(rep, i, tol);
            if (can_merge && rep == 0) {
                if (any_init_brake) {
                    can_merge = false;
                } else {
                    for (size_t d : enabled_dofs_) {
                        if (!state_in_section_box(v0_orig_[d], a0_orig_[d], lim_at(i, d))) {
                            can_merge = false;
                            break;
                        }
                    }
                }
            }
            if (can_merge && has_pos_limits_ && !pos_in_section_box(rep, i)) {
                can_merge = false;
            }
            if (!can_merge) {
                dup_kept_.push_back(i);
            }
            dup_run_of_[i] = dup_kept_.size() - 1;
        }

        // Final vertex (target_position)
        {
            const size_t last = orig_S;
            const size_t rep = dup_kept_.back();
            const double tol_last = eff_sec_tol(orig_S - 1);
            const bool merge_last = (min_dur_[orig_S - 1] <= 0.0) && within_tol(rep, last, tol_last);

            if (merge_last && dup_kept_.size() == 1) {
                bool exact_identity = !any_init_brake;
                for (size_t d : enabled_dofs_) {
                    if (!exact_identity) break;
                    if (pos_at(last, d) != pos_at(0, d) || v0_orig_[d] != target_v_[d] || a0_orig_[d] != target_a_[d]) {
                        exact_identity = false;
                    }
                }
                if (exact_identity) {
                    for (size_t k = 0; k < orig_S; ++k) {
                        for (size_t d = 0; d < D; ++d) {
                            fill_zero_profile(out_profiles_[k * D + d], p0_orig_[d], v0_orig_[d], a0_orig_[d]);
                        }
                        out_cum_times_[k] = 0.0;
                    }
                    return {Result::Working, 0.0, out_profiles_.data(), out_cum_times_.data()};
                }
                dup_kept_.push_back(last);
                dup_run_of_[last] = 1;
            } else if (merge_last) {
                auto can_replace_last = [&](size_t run_start, size_t in_sec, double tol) -> bool {
                    for (size_t j = run_start; j < orig_S; ++j) {
                        if (!within_tol(j, last, tol)) {
                            return false;
                        }
                    }
                    for (size_t d : enabled_dofs_) {
                        if (!state_in_section_box(target_v_[d], target_a_[d], lim_at(in_sec, d))) {
                            return false;
                        }
                    }
                    return pos_in_section_box(last, in_sec);
                };

                const size_t r_last = dup_kept_.back();
                if (can_replace_last(r_last, r_last - 1, tol_last)) {
                    dup_kept_.back() = last;
                    dup_run_of_[last] = dup_kept_.size() - 1;

                    while (dup_kept_.size() > 2) {
                        const size_t r_cur_last = dup_kept_[dup_kept_.size() - 1];
                        const size_t r_prev = dup_kept_[dup_kept_.size() - 2];
                        // r_prev is the start of the preceding run; find the bridge into the last run
                        size_t bridge_in = r_prev;
                        while (bridge_in + 1 < orig_S && dup_run_of_[bridge_in] == dup_run_of_[bridge_in + 1]) {
                            ++bridge_in;
                        }
                        const double merge_tol = std::min(tol_last, eff_sec_tol(bridge_in));
                        if (min_dur_[bridge_in] <= 0.0 && can_replace_last(r_prev, r_prev - 1, merge_tol)) {
                            dup_kept_.pop_back();
                            dup_kept_.back() = r_cur_last;
                            const size_t new_run = dup_kept_.size() - 1;
                            for (size_t j = r_prev; j <= orig_S; ++j) {
                                dup_run_of_[j] = new_run;
                            }
                        } else {
                            break;
                        }
                    }
                } else {
                    dup_kept_.push_back(last);
                    dup_run_of_[last] = dup_kept_.size() - 1;
                }
            } else {
                dup_kept_.push_back(last);
                dup_run_of_[last] = dup_kept_.size() - 1;
            }
        }

        const size_t K = dup_kept_.size() - 1;
        const bool collapsed = (K < orig_S);

        if (collapsed) {
            dup_bridge_sec_.clear();
            for (size_t k = 0; k < orig_S; ++k) {
                if (dup_run_of_[k] != dup_run_of_[k + 1]) {
                    dup_bridge_sec_.push_back(k);
                }
            }
            std::copy_n(pos_.begin(), (orig_S + 1) * D, dup_orig_pos_.begin());
            std::copy_n(limits_.begin(), orig_S * D, dup_orig_lims_.begin());
            std::copy_n(min_dur_.begin(), orig_S, dup_orig_min_dur_.begin());
            std::copy_n(dev_lim_.begin(), orig_S, dup_orig_dev_lim_.begin());

            for (size_t m = 0; m <= K; ++m) {
                const size_t src_v = dup_kept_[m];
                std::copy_n(&dup_orig_pos_[src_v * D], D, &pos_[m * D]);
            }
            for (size_t m = 0; m < K; ++m) {
                const size_t src_k = dup_bridge_sec_[m];
                std::copy_n(&dup_orig_lims_[src_k * D], D, &limits_[m * D]);
                min_dur_[m] = dup_orig_min_dur_[src_k];
                dev_lim_[m] = dup_orig_dev_lim_[src_k];
            }

            N = K - 1;
            S = K;

            if (dup_bridge_sec_[0] != 0) {
                for (size_t d : enabled_dofs_) {
                    if (!compute_initial_brake(d)) {
                        return {Result::ErrorExecutionTimeCalculation, 0.0, nullptr, nullptr};
                    }
                }
            }
        }

        auto unpack_results = [&]() {
            if (!collapsed) return;
            std::copy_n(out_profiles_.begin(), K * D, dup_red_profiles_.begin());
            std::copy_n(out_cum_times_.begin(), K, dup_red_cum_times_.begin());
            for (size_t d = 0; d < D; ++d) {
                dup_knot_p_[d] = p0_orig_[d];
                dup_knot_v_[d] = v0_orig_[d];
                dup_knot_a_[d] = a0_orig_[d];
            }
            size_t active_m = 0;
            double t_cum = 0.0;
            for (size_t k = 0; k < orig_S; ++k) {
                if (active_m < K && dup_bridge_sec_[active_m] == k) {
                    for (size_t d = 0; d < D; ++d) {
                        out_profiles_[k * D + d] = dup_red_profiles_[active_m * D + d];
                        dup_knot_p_[d] = out_profiles_[k * D + d].p.back();
                        dup_knot_v_[d] = out_profiles_[k * D + d].v.back();
                        dup_knot_a_[d] = out_profiles_[k * D + d].a.back();
                    }
                    t_cum = dup_red_cum_times_[active_m];
                    out_cum_times_[k] = t_cum;
                    ++active_m;
                } else {
                    for (size_t d = 0; d < D; ++d) {
                        fill_zero_profile(out_profiles_[k * D + d], dup_knot_p_[d], dup_knot_v_[d], dup_knot_a_[d]);
                    }
                    out_cum_times_[k] = t_cum;
                }
            }
        };

        for (size_t d = 0; d < D; ++d) {
            cv(S, d) = target_v_[d];
            ca(S, d) = target_a_[d];
            one_d_v_[S * D + d] = target_v_[d];
            one_d_a_[S * D + d] = target_a_[d];
        }
        for (size_t d : enabled_dofs_) {
            cv(0, d) = vb_[d];
            ca(0, d) = ab_[d];
            one_d_v_[d] = vb_[d];
            one_d_a_[d] = ab_[d];
        }

        for (size_t k = 0; k < S; ++k) {
            force_phase_sec_[k] = (std::isfinite(dev_lim_[k]) && dev_lim_[k] == 0.0) ? 1 : 0;
        }

        // Single active section after collapsing all intermediate waypoints (N == 0)
        if (N == 0) {
            for (size_t d : enabled_dofs_) {
                if (!compute_block_1d(0, d, vb_[d], ab_[d], target_v_[d], target_a_[d], blk_at(0, d), false)) {
                    return {Result::ErrorExecutionTimeCalculation, 0.0, nullptr, nullptr};
                }
            }
            t_sync_[0] = synchronize_section_from_incumbent(0);
            double final_dur = 0.0;
            size_t fail_sec = 0, fail_dof = 0;
            if (!realize_trajectory(1, opt.synchronization, final_dur, fail_sec, fail_dof)) {
                return {Result::ErrorSynchronizationCalculation, 0.0, nullptr, nullptr};
            }
            if (has_pos_limits_ || has_path_dev_limit_) {
                if (!enforce_path_and_position_constraints(0, opt.synchronization, final_dur)) {
                    unpack_results();
                    return {Result::ErrorPositionalLimits, final_dur, out_profiles_.data(), out_cum_times_.data()};
                }
            }
            unpack_results();
            return {Result::Working, final_dur, out_profiles_.data(), out_cum_times_.data()};
        }

        // Precompute exact intersection admissibility bounds F_{k,d} at every internal waypoint k=1..N
        for (size_t k = 1; k <= N; ++k) {
            bool lock_zero_corner = false;
            if (has_path_dev_limit_ && (dev_lim_[k - 1] == 0.0 || dev_lim_[k] == 0.0) && enabled_dofs_.size() > 1) {
                double l2_l = 0.0, l2_r = 0.0, dot_lr = 0.0;
                for (size_t d : enabled_dofs_) {
                    const double p_prev = (k == 1) ? p0_orig_[d] : pos_at(k - 1, d);
                    const double dl = pos_at(k, d) - p_prev;
                    const double dr = pos_at(k + 1, d) - pos_at(k, d);
                    l2_l += dl * dl;
                    l2_r += dr * dr;
                    dot_lr += dl * dr;
                }
                const double len_l = std::sqrt(l2_l);
                const double len_r = std::sqrt(l2_r);
                if (len_l > 1e-12 && len_r > 1e-12 && dot_lr < (1.0 - 1e-10) * len_l * len_r) {
                    lock_zero_corner = true;
                }
            }
            for (size_t d : enabled_dofs_) {
                const auto& lp = lim_at(k - 1, d);
                const auto& ln = lim_at(k, d);
                if (lock_zero_corner) {
                    bnd_at(k, d) = {
                        0.0, 0.0,
                        0.0, 0.0,
                        lp.v_min, lp.v_max, lp.j_max,
                        ln.v_min, ln.v_max, ln.j_max
                    };
                    continue;
                }
                double v_lo = std::max(lp.v_min, ln.v_min);
                double v_hi = std::min(lp.v_max, ln.v_max);
                double a_lo = std::max(lp.a_min, ln.a_min);
                double a_hi = std::min(lp.a_max, ln.a_max);

                if (collapsed) {
                    for (size_t ok = dup_bridge_sec_[k - 1] + 1; ok < dup_bridge_sec_[k]; ++ok) {
                        const auto& lk = dup_orig_lims_[ok * D + d];
                        const double nv_lo = std::max(v_lo, lk.v_min);
                        const double nv_hi = std::min(v_hi, lk.v_max);
                        const double na_lo = std::max(a_lo, lk.a_min);
                        const double na_hi = std::min(a_hi, lk.a_max);
                        if (nv_lo <= nv_hi && na_lo <= na_hi) {
                            v_lo = nv_lo;
                            v_hi = nv_hi;
                            a_lo = na_lo;
                            a_hi = na_hi;
                        }
                    }
                }

                if (has_pos_limits_) {
                    const double pk = pos_at(k, d);
                    if (std::isfinite(ln.p_max)) {
                        v_hi = std::min(v_hi, std::sqrt(std::max(0.0, 2.0 * (-ln.a_min) * std::max(0.0, ln.p_max - pk))));
                    }
                    if (std::isfinite(lp.p_min)) {
                        v_hi = std::min(v_hi, std::sqrt(std::max(0.0, 2.0 * lp.a_max * std::max(0.0, pk - lp.p_min))));
                    }
                    if (std::isfinite(ln.p_min)) {
                        v_lo = std::max(v_lo, -std::sqrt(std::max(0.0, 2.0 * ln.a_max * std::max(0.0, pk - ln.p_min))));
                    }
                    if (std::isfinite(lp.p_max)) {
                        v_lo = std::max(v_lo, -std::sqrt(std::max(0.0, 2.0 * (-lp.a_min) * std::max(0.0, lp.p_max - pk))));
                    }
                }

                bnd_at(k, d) = {
                    v_lo, v_hi,
                    a_lo, a_hi,
                    lp.v_min, lp.v_max, lp.j_max,
                    ln.v_min, ln.v_max, ln.j_max
                };
            }
        }

        compute_monotonic_runs(N);

        double total_dur = kInf;

        // STAGE 0.5: Fast O(N*D) Coupled Multi-Axis Seed (C2 spline vs 3rd-order arc-length)
        if (build_coupled_kinematic_seed(N)) {
            for (size_t k = 1; k <= N; ++k) {
                for (size_t d : enabled_dofs_) {
                    cv(k, d) = seed_v_[k * D + d];
                    ca(k, d) = seed_a_[k * D + d];
                    one_d_v_[k * D + d] = cv(k, d);
                    one_d_a_[k * D + d] = ca(k, d);
                }
            }
            total_dur = evaluate_incumbent_all(S, true);
        }
        if (std::isfinite(total_dur)) {
            clean_seed_spikes(N, total_dur);
        }

        if (N >= 2 && build_arc_length_seed(N)) {
            const bool had_spline = std::isfinite(total_dur);
            if (had_spline) {
                std::copy_n(cur_v_.begin(), (N + 2) * D, seed_save_v_.begin());
                std::copy_n(cur_a_.begin(), (N + 2) * D, seed_save_a_.begin());
                std::copy_n(blocks_.begin(), S * D, seed_save_blocks_.begin());
                std::copy_n(t_sync_.begin(), S, seed_save_tsync_.begin());
            }
            for (size_t k = 1; k <= N; ++k) {
                for (size_t d : enabled_dofs_) {
                    cv(k, d) = seed_v_[k * D + d];
                    ca(k, d) = seed_a_[k * D + d];
                }
            }
            double arc_dur = evaluate_incumbent_all(S, true);
            if (std::isfinite(arc_dur)) {
                clean_seed_spikes(N, arc_dur);
            }
            if (std::isfinite(arc_dur) && arc_dur < total_dur) {
                total_dur = arc_dur;
                for (size_t k = 1; k <= N; ++k) {
                    for (size_t d : enabled_dofs_) {
                        one_d_v_[k * D + d] = cv(k, d);
                        one_d_a_[k * D + d] = ca(k, d);
                    }
                }
            } else if (had_spline) {
                std::copy_n(seed_save_v_.begin(), (N + 2) * D, cur_v_.begin());
                std::copy_n(seed_save_a_.begin(), (N + 2) * D, cur_a_.begin());
                std::copy_n(seed_save_blocks_.begin(), S * D, blocks_.begin());
                std::copy_n(seed_save_tsync_.begin(), S, t_sync_.begin());
            }
        }

        if (!std::isfinite(total_dur)) {
            for (size_t k = 1; k <= N; ++k) {
                for (size_t d : enabled_dofs_) {
                    cv(k, d) = 0.0;
                    ca(k, d) = 0.0;
                    one_d_v_[k * D + d] = 0.0;
                    one_d_a_[k * D + d] = 0.0;
                }
            }
            total_dur = evaluate_incumbent_all(S, false);
            if (!std::isfinite(total_dur)) {
                return {Result::ErrorExecutionTimeCalculation, 0.0, nullptr, nullptr};
            }
        }

        const bool has_stage05_seed = std::isfinite(total_dur);
        const double stage05_dur = total_dur;
        if (has_stage05_seed) {
            std::copy_n(cur_v_.begin(), (N + 2) * D, seed_save_v_.begin());
            std::copy_n(cur_a_.begin(), (N + 2) * D, seed_save_a_.begin());
            std::copy_n(blocks_.begin(), S * D, seed_save_blocks_.begin());
            std::copy_n(t_sync_.begin(), S, seed_save_tsync_.begin());
        }

        // Stage 0b: Collinear Phase-sync fast path
        bool all_zero_dev = has_path_dev_limit_;
        for (size_t k = 0; k < S && all_zero_dev; ++k) {
            if (!(dev_lim_[k] == 0.0)) {
                all_zero_dev = false;
            }
        }
        bool locked_collinear_phase = false;
        if (enabled_dofs_.size() > 1 && detect_collinearity(S)) {
            double phase_dur = kInf;
            if (solve_collinear_phase_dp(N, phase_dur)
                && (all_zero_dev || opt.synchronization == Synchronization::Phase || phase_dur <= total_dur + 1e-9 * std::max(1.0, total_dur))) {
                for (size_t k = 1; k <= N; ++k) {
                    for (size_t d : enabled_dofs_) {
                        cv(k, d) = j_cur_v_[k * D + d];
                        ca(k, d) = j_cur_a_[k * D + d];
                        one_d_v_[k * D + d] = cv(k, d);
                        one_d_a_[k * D + d] = ca(k, d);
                    }
                }
                std::copy_n(j_cur_blocks_.begin(), S * D, blocks_.begin());
                std::copy_n(j_cur_tsync_.begin(), S, t_sync_.begin());
                total_dur = phase_dur;

                bool all_nonneg = true;
                bool all_nonpos = true;
                for (size_t k = 0; k < S; ++k) {
                    const double ds = phase_s_[k + 1] - phase_s_[k];
                    if (ds < -1e-12) {
                        all_nonneg = false;
                    }
                    if (ds > 1e-12) {
                        all_nonpos = false;
                    }
                }
                if (all_zero_dev || opt.synchronization == Synchronization::Phase || all_nonneg || all_nonpos) {
                    locked_collinear_phase = true;
                    for (size_t k = 0; k < S; ++k) {
                        force_phase_sec_[k] = 1;
                    }
                }
            }
        }

        // STAGE 1: Per-DoF Exact 2D (v, a) Global Bellman DP
        bool has_stage1 = false;
        if (!locked_collinear_phase && opt.number_global_steps > 0) {
            const bool is_1d = (enabled_dofs_.size() == 1);
            const bool rich_global = is_1d || (opt.number_global_steps > 128);
            bool all_1d_ok = true;
            size_t completed_dofs = 0;

            for (size_t d : enabled_dofs_) {
                build_global_lattice_1d(N, d, rich_global, true);
                double d_dur = kInf, d_tie = kInf;
                bool moved = false;
                if (!solve_bellman_1d(N, d, false, d_dur, d_tie, moved, true)) {
                    all_1d_ok = false;
                    continue;
                }
                for (size_t k = 1; k <= N; ++k) {
                    one_d_v_[k * D + d] = trial_v_[k];
                    one_d_a_[k * D + d] = trial_a_[k];
                }
                ++completed_dofs;

                if (is_1d) {
                    const std::array<double, 4> z_rads {0.45, 0.16, 0.07, 0.025};
                    for (size_t zi = 0; zi < z_rads.size(); ++zi) {
                        const int mode = (zi == 0) ? 2 : 3;
                        build_local_lattice_1d(N, d, &one_d_v_[d], &one_d_a_[d], D, z_rads[zi], mode);
                        double z_dur = kInf, z_tie = kInf;
                        bool z_moved = false;
                        if (solve_bellman_1d(N, d, false, z_dur, z_tie, z_moved, false) && z_moved && z_dur < d_dur) {
                            d_dur = z_dur;
                            for (size_t k = 1; k <= N; ++k) {
                                one_d_v_[k * D + d] = trial_v_[k];
                                one_d_a_[k * D + d] = trial_a_[k];
                            }
                        }
                    }
                }
            }

            if (completed_dofs > 0 && all_1d_ok) {
                has_stage1 = true;
                double stage1_sync_dur = 0.0;
                bool feas = true;
                for (size_t k = 0; k < S && feas; ++k) {
                    for (size_t d : enabled_dofs_) {
                        if (!compute_block_1d(k, d, one_d_v_[k * D + d], one_d_a_[k * D + d],
                                              one_d_v_[(k + 1) * D + d], one_d_a_[(k + 1) * D + d],
                                              j_cur_blocks_[k * D + d])) {
                            feas = false;
                            break;
                        }
                    }
                    if (feas) {
                        const double tk = synchronize_section_exact(k, &j_cur_blocks_[k * D], 1);
                        j_cur_tsync_[k] = tk;
                        stage1_sync_dur += tk;
                    }
                }
                if (feas && stage1_sync_dur < total_dur) {
                    for (size_t k = 1; k <= N; ++k) {
                        for (size_t d : enabled_dofs_) {
                            cv(k, d) = one_d_v_[k * D + d];
                            ca(k, d) = one_d_a_[k * D + d];
                        }
                    }
                    std::copy_n(j_cur_blocks_.begin(), S * D, blocks_.begin());
                    std::copy_n(j_cur_tsync_.begin(), S, t_sync_.begin());
                    total_dur = stage1_sync_dur;
                }
            }
        }

        // STAGE 2 & 3: Joint Multi-Axis Tie-Breaking + Coarse-to-Fine Coupled Sweeps
        static constexpr std::array<double, 3> kUpfrontRad {0.28, 0.18, 0.12};
        static constexpr std::array<double, 5> kZoomRadii {0.75, 0.35, 0.15, 0.06, 0.025};
        const size_t max_zooms = (opt.number_local_steps <= 4) ? 2 : ((opt.number_local_steps <= 8) ? 3 : kZoomRadii.size());

        if (!locked_collinear_phase && enabled_dofs_.size() > 1 && opt.number_local_steps > 0) {
            bool joint_helped = false;
            for (size_t j_it = 0; j_it < kUpfrontRad.size(); ++j_it) {
                const double before_j = total_dur;
                const bool j_ok = run_joint_bellman_sweep(N, kUpfrontRad[j_it], (j_it == 0) && has_stage1, total_dur);
                const double rel_gain = (before_j - total_dur) / std::max(1.0, before_j);
                if (j_ok && rel_gain > 1e-3) {
                    joint_helped = true;
                }
                if (!j_ok || rel_gain <= 8e-3) {
                    break;
                }
            }

            const size_t extra_sweeps = (opt.number_local_steps >= 64) ? 1 : 0;
            const std::array<size_t, 5> max_sweeps {2 + extra_sweeps, 1 + extra_sweeps, 1 + extra_sweeps, 1, 1};

            for (size_t z = 0; z < max_zooms; ++z) {
                const double rad = kZoomRadii[z];
                const double zoom_start_dur = total_dur;
                const size_t E = enabled_dofs_.size();

                auto try_improve_dof_1d = [&](size_t d, int mode) -> bool {
                    if (!dof_is_tight_[d]) {
                        return false;
                    }
                    const double hr_tol = kDurTieTol * std::max(1.0, total_dur);
                    const double headroom = build_other_envelope(S, d, z >= 1);
                    if (headroom <= hr_tol) {
                        return false;
                    }

                    build_local_lattice_1d(N, d, &cur_v_[d], &cur_a_[d], D, rad, mode, z >= 1, hr_tol);

                    double new_d_dur = kInf, new_d_tie = kInf;
                    bool moved = false;
                    if (!solve_bellman_1d(N, d, true, new_d_dur, new_d_tie, moved, true) || !moved) {
                        return false;
                    }

                    double cand_total = 0.0;
                    for (size_t k = 0; k < S; ++k) {
                        if (dp_path_[k] == 0 && dp_path_[k + 1] == 0) {
                            trial_blocks_[k] = blk_at(k, d);
                            trial_t_sync_[k] = t_sync_[k];
                            cand_total += t_sync_[k];
                            continue;
                        }
                        if (!compute_block_1d(k, d, trial_v_[k], trial_a_[k], trial_v_[k + 1], trial_a_[k + 1], trial_blocks_[k])) {
                            return false;
                        }
                        const double cand_t_floor = std::max(t_other_min_[k], trial_blocks_[k].t_min);
                        const double tk = next_unblocked_with_list(
                            cand_t_floor,
                            trial_blocks_[k],
                            &other_iv_[k * (2 * D)],
                            other_iv_count_[k]
                        );
                        if (N >= 16 && t_sync_[k] > 1e-6 && tk > std::max(2.0 * t_sync_[k], 0.02)) {
                            return false;
                        }
                        if (!has_blocked_jump(k) && cand_t_floor > 1e-6 && tk > std::max(1.5 * cand_t_floor, cand_t_floor + 0.015)) {
                            return false;
                        }
                        trial_t_sync_[k] = tk;
                        cand_total += tk;
                    }
                    if (cand_total < total_dur - 1e-12 * std::max(1.0, total_dur)) {
                        const double prev_total = total_dur;
                        for (size_t k = 1; k <= N; ++k) {
                            cv(k, d) = trial_v_[k];
                            ca(k, d) = trial_a_[k];
                        }
                        for (size_t k = 0; k < S; ++k) {
                            blk_at(k, d) = trial_blocks_[k];
                            t_sync_[k] = trial_t_sync_[k];
                        }
                        total_dur = cand_total;
                        return prev_total - cand_total > 1e-6 * std::max(1.0, prev_total);
                    }
                    return false;
                };

                for (size_t sw = 0; sw < max_sweeps[z]; ++sw) {
                    bool any_improved = false;

                    scan_dof_headroom_fast(S);
                    for (size_t ei = 0; ei < E; ++ei) {
                        dof_order_[ei] = enabled_dofs_[ei];
                    }
                    std::sort(dof_order_.begin(), dof_order_.begin() + static_cast<std::ptrdiff_t>(E),
                        [&](size_t a, size_t b) { return dof_headroom_[a] > dof_headroom_[b]; });

                    const int mode = (z == 0 && sw == 0) ? 2 : 0;
                    for (size_t ei = 0; ei < E; ++ei) {
                        if (try_improve_dof_1d(dof_order_[ei], mode)) {
                            any_improved = true;
                        }
                    }

                    if (!any_improved && z <= 1) {
                        for (size_t ei = 0; ei < E; ++ei) {
                            if (try_improve_dof_1d(dof_order_[ei], 1)) {
                                any_improved = true;
                            }
                        }
                    }

                    if (!any_improved) {
                        break;
                    }
                }

                if ((z == 0 && (joint_helped || N >= 8)) || (z <= 2 && joint_helped)) {
                    const double before_j = total_dur;
                    const bool j_ok = run_joint_bellman_sweep(N, std::min(rad, 0.25), false, total_dur);
                    joint_helped = j_ok && (before_j - total_dur > 1e-3 * std::max(1.0, before_j));
                }

                if (z >= 2 && (zoom_start_dur - total_dur) <= 3e-4 * std::max(1.0, zoom_start_dur)) {
                    break;
                }
            }
        }

        // Stage 3.2: Per-waypoint coordinate polish (dense (v, a) neighbourhoods, deviation envelope)
        if (!locked_collinear_phase && opt.synchronization == Synchronization::Time && opt.number_local_steps > 0) {
            const size_t polish_sweeps = std::clamp<size_t>(2 * opt.number_local_steps, 8, 64);
            polish_waypoint_states(N, opt.synchronization, polish_sweeps, total_dur);
        }

        // Stage 3.5: Zero-duration-cost slack-axis smoothing
        if (!locked_collinear_phase) {
            const size_t smooth_passes = 1 + std::min<size_t>(opt.number_smoothing_steps / 8, 8);
            smooth_slack_axes(N, smooth_passes);
        }

        // STAGE 4: Exact Synchronized Realization (with Stage 0.5 fallback on cascade/failure)
        auto run_stage4 = [&](double& out_dur, bool& out_pos_ok) -> bool {
            out_dur = 0.0;
            out_pos_ok = true;
            size_t fail_sec = 0, fail_dof = 0;
            bool realized = realize_trajectory(S, opt.synchronization, out_dur, fail_sec, fail_dof);
            if (!realized) {
                const size_t max_relax = 2 * S + 4;
                for (size_t relax_iter = 0; relax_iter < max_relax && !realized; ++relax_iter) {
                    bool changed = false;
                    for (size_t wk : {fail_sec, fail_sec + 1}) {
                        if (wk >= 1 && wk <= N && (cv(wk, fail_dof) != 0.0 || ca(wk, fail_dof) != 0.0)) {
                            cv(wk, fail_dof) = 0.0;
                            ca(wk, fail_dof) = 0.0;
                            changed = true;
                        }
                    }
                    if (!changed) {
                        for (size_t wk : {fail_sec, fail_sec + 1}) {
                            if (wk >= 1 && wk <= N) {
                                for (size_t d : enabled_dofs_) {
                                    if (cv(wk, d) != 0.0 || ca(wk, d) != 0.0) {
                                        cv(wk, d) = 0.0;
                                        ca(wk, d) = 0.0;
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                    if (!changed) {
                        break;
                    }
                    const size_t k_lo = (fail_sec > 0) ? (fail_sec - 1) : 0;
                    const size_t k_hi = std::min(S, fail_sec + 2);
                    bool blk_ok = true;
                    for (size_t k = k_lo; k < k_hi && blk_ok; ++k) {
                        for (size_t d : enabled_dofs_) {
                            if (!compute_block_1d(k, d, cv(k, d), ca(k, d), cv(k + 1, d), ca(k + 1, d), blk_at(k, d), false)) {
                                blk_ok = false;
                                break;
                            }
                        }
                        if (blk_ok) {
                            t_sync_[k] = synchronize_section_from_incumbent(k);
                        }
                    }
                    if (!blk_ok) {
                        break;
                    }
                    realized = realize_trajectory(S, opt.synchronization, out_dur, fail_sec, fail_dof);
                }
            }
            if (!realized) {
                for (size_t k = 1; k <= N; ++k) {
                    for (size_t d : enabled_dofs_) {
                        cv(k, d) = 0.0;
                        ca(k, d) = 0.0;
                    }
                }
                if (std::isfinite(evaluate_incumbent_all(S, false))) {
                    realized = realize_trajectory(S, Synchronization::Time, out_dur, fail_sec, fail_dof);
                }
            }
            if (!realized) {
                return false;
            }
            if (has_pos_limits_ || has_path_dev_limit_) {
                if (!enforce_path_and_position_constraints(N, opt.synchronization, out_dur)) {
                    out_pos_ok = false;
                    return false;
                }
            } else {
                if (!cleanup_reversals_and_blocked_jumps(N, opt.synchronization, out_dur,
                                                         [](size_t, double) { return true; })) {
                    return false;
                }
            }
            return true;
        };

        double final_dur = 0.0;
        bool main_pos_ok = true;
        bool main_ok = run_stage4(final_dur, main_pos_ok);

        if (has_stage05_seed && !locked_collinear_phase && (!main_ok || final_dur > stage05_dur * 1.005)) {
            if (main_ok) {
                std::copy_n(cur_v_.begin(), (N + 2) * D, j_cur_v_.begin());
                std::copy_n(cur_a_.begin(), (N + 2) * D, j_cur_a_.begin());
                std::copy_n(blocks_.begin(), S * D, j_cur_blocks_.begin());
                std::copy_n(t_sync_.begin(), S, j_cur_tsync_.begin());
            }
            std::copy_n(seed_save_v_.begin(), (N + 2) * D, cur_v_.begin());
            std::copy_n(seed_save_a_.begin(), (N + 2) * D, cur_a_.begin());
            std::copy_n(seed_save_blocks_.begin(), S * D, blocks_.begin());
            std::copy_n(seed_save_tsync_.begin(), S, t_sync_.begin());
            for (size_t k = 0; k < S; ++k) {
                force_phase_sec_[k] = (std::isfinite(dev_lim_[k]) && dev_lim_[k] == 0.0) ? 1 : 0;
            }
            double seed_dur = 0.0;
            bool seed_pos_ok = true;
            const bool seed_ok = run_stage4(seed_dur, seed_pos_ok);
            if (seed_ok && (!main_ok || seed_dur < final_dur)) {
                final_dur = seed_dur;
                main_ok = true;
                main_pos_ok = true;
            } else if (main_ok) {
                std::copy_n(j_cur_v_.begin(), (N + 2) * D, cur_v_.begin());
                std::copy_n(j_cur_a_.begin(), (N + 2) * D, cur_a_.begin());
                std::copy_n(j_cur_blocks_.begin(), S * D, blocks_.begin());
                std::copy_n(j_cur_tsync_.begin(), S, t_sync_.begin());
                for (size_t k = 0; k < S; ++k) {
                    force_phase_sec_[k] = (std::isfinite(dev_lim_[k]) && dev_lim_[k] == 0.0) ? 1 : 0;
                }
                main_ok = run_stage4(final_dur, main_pos_ok);
            } else {
                main_pos_ok = seed_pos_ok;
                final_dur = seed_dur;
            }
        }

        if (!main_ok) {
            if (!main_pos_ok) {
                unpack_results();
                return {Result::ErrorPositionalLimits, final_dur, out_profiles_.data(), out_cum_times_.data()};
            }
            return {Result::ErrorSynchronizationCalculation, 0.0, nullptr, nullptr};
        }

        unpack_results();
        return {Result::Working, final_dur, out_profiles_.data(), out_cum_times_.data()};
    }
};


WaypointsSolverCore* create_waypoints_solver_core(size_t dofs, size_t max_waypoints) {
    auto* core = new WaypointsSolverCore();
    core->ensure_capacity(dofs, max_waypoints);
    return core;
}

void destroy_waypoints_solver_core(WaypointsSolverCore* ptr) noexcept {
    delete ptr;
}

WaypointsCoreBuffers prepare_waypoints_solver_core(WaypointsSolverCore* core, size_t dofs, size_t num_waypoints) {
    core->ensure_capacity(dofs, num_waypoints);
    return {
        core->pos_.data(),
        core->p0_orig_.data(),
        core->v0_orig_.data(),
        core->a0_orig_.data(),
        core->target_v_.data(),
        core->target_a_.data(),
        core->is_enabled_.data(),
        core->limits_.data(),
        core->min_dur_.data(),
        core->dev_lim_.data()
    };
}

WaypointsSolveResult run_waypoints_solver_core(WaypointsSolverCore* core, const WaypointsSolveOptions& opt) {
    return core->solve(opt);
}

} // namespace zuegig::detail
