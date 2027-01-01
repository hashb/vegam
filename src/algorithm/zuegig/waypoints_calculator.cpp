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
#include "position.hpp"
#include "profile.hpp"
#include "utils.hpp"
#include "waypoints_ipm.hpp"


// Minimum-time motion through waypoints, from rest to rest. The unknowns are the velocity and
// acceleration of each joint at each waypoint. Between two waypoints, every joint follows its exact
// time-optimal profile (step 1), stretched to the duration of the slowest joint (step 2). A joint
// can have blocked intervals: durations longer than its minimum that it cannot realize (Block).
//
// WaypointsSolver::solve() works in these stages:
//   1. optimize_joint() optimizes all states and durations at once with an interior-point
//      method (waypoints_ipm.cpp).
//   2. search_bellman() runs if that did not converge, or if its motion got longer when it was
//      realized. It starts from two seeds, searches the states of each joint alone, then refines
//      all joints around the best states so far, with a search radius that shrinks from pass to
//      pass. The shorter motion is kept.
//   3. realize_incumbent() computes the exact profiles of both stages, enforces the position
//      and path deviation limits, and slows down sections with a reversal or a blocked interval.
//
// Time is in the unit that solveZuegig() chooses (characteristicTimeUnit()), in which the limits
// are of the order of 1. So the absolute thresholds on times, velocities and accelerations do not
// depend on the scale of the limits.
//
// The numbers in this file are of two kinds:
//   - Very small ones, up to about 1e-5, are tolerances. They absorb rounding errors, or detect
//     a length, duration or change of zero.
//   - Larger ones are heuristics: search radii, candidate states, margins and iteration counts.
//     They trade duration against run time. Comments explain what the main ones do, but the exact
//     values have no recorded derivation. After a change, compare durations and run the fuzzer with
//     FUZZ_PLANNERS=zuegig (see CONTRIBUTING.md).

namespace vegam::detail::zuegig {

namespace {

struct WaypointsSolver {
    using SectionLimits = WaypointsSectionLimits;

    static constexpr double kEps {std::numeric_limits<double>::epsilon()};
    static constexpr double kInf {std::numeric_limits<double>::infinity()};
    // Relative margin between the waypoint states and their limits
    static constexpr double kLimitMargin {1e-9};
    // Relative difference below which two durations are equal, see lex_better()
    static constexpr double kDurTieTol {1e-12};
    // Candidate states per waypoint in the search of one joint and of all joints. The run time grows
    // with the square.
    static constexpr size_t kMaxStates1D {11};
    static constexpr size_t kMaxJointStates {5};
    // Same as Profile::t_max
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

    //! States at all waypoints with the resulting section blocks and durations
    struct Trajectory {
        std::vector<double> v, a;         // [(N + 2) * D]
        std::vector<LightBlock> blocks;   // [S * D]
        std::vector<double> t_sync;       // [S]
    };

    static inline bool lex_better(double d_a, double t_a, double d_b, double t_b) {
        const double tol = kDurTieTol * std::max({1.0, std::abs(d_a), std::abs(d_b)});
        if (d_a < d_b - tol) {
            return true;
        }
        if (d_a > d_b + tol) {
            return false;
        }
        // Of two equal durations, prefer the one with the smaller sum of the minimum times of the
        // joints
        const double tie_tol = 1e-13 * std::max({1.0, std::abs(t_a), std::abs(t_b)});
        return t_a < t_b - tie_tol;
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

    //! Provably admissible closed-form lower bound on third-order minimum time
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

    //! Speed that can be reached from rest within a distance
    static inline double reachable_speed(double dist, double v_cap, double a_lim, double j_lim) {
        if (dist <= 0.0) {
            return 0.0;
        }
        return std::min({v_cap, std::sqrt(2.0 * a_lim * dist), std::cbrt(j_lim * dist * dist)});
    }

    static inline double reachable_speed_pos(double dp, const SectionLimits& lim) {
        return reachable_speed(dp, lim.v_max, lim.a_max, lim.j_max);
    }

    static inline double reachable_speed_neg(double dp, const SectionLimits& lim) {
        return -reachable_speed(-dp, -lim.v_min, -lim.a_min, lim.j_max);
    }

    // Problem without duplicate waypoints. N: number of internal waypoints, S = N + 1: number of sections, D: number of DoFs
    size_t num_dofs_ {0};
    bool has_pos_limits_ {false};
    bool has_path_dev_limit_ {false};
    double dev_lim_ {kInf};
    size_t smoothing_steps_ {0};
    std::vector<double> pos_;                  // [(N + 2) * D]
    std::vector<SectionLimits> limits_;        // [S * D]
    std::vector<WaypointBounds> wp_bounds_;    // [(N + 2) * D]
    std::vector<double> run_prev_, run_next_;  // [(N + 2) * D] lengths of the adjacent monotonic runs

    Trajectory cur_;   // Incumbent
    Trajectory next_;  // Candidate
    Trajectory seed_;  // Starting point of the Bellman search

    // Realization
    std::vector<Profile> out_profiles_;        // [S * D]
    Trajectory saved_;                         // Sections of save_sections()
    std::vector<Profile> saved_profiles_;
    std::vector<double> out_cum_times_;        // [S]
    std::vector<uint8_t> force_phase_sec_;     // [S] sections to realize as a straight line
    std::vector<Block> sec_full_blocks_;       // [D]
    std::vector<double> sv_l_, sa_l_, sv_r_, sa_r_; // [D] saved states at both ends of a section
    std::vector<double> phase_sec_u_;          // [D] direction of a section
    mutable std::vector<double> dev_eval_p_;   // [D]
    std::vector<double> dev_times_, dev_vals_; // Path deviation samples

    // Best realization so far
    double best_dur_ {kInf};
    std::vector<Profile> best_profiles_;
    std::vector<double> best_cum_times_;

    // Joint optimizer
    WaypointsIpm ipm_;
    std::vector<double> joint_v_, joint_a_;    // [(N + 2) * D]
    std::vector<double> joint_h_;              // [S]
    std::vector<Profile> joint_profiles_;      // [D]
    bool joint_converged_ {false}, use_joint_profiles_ {false};

    // C2 spline seed
    std::vector<double> seed_h_, seed_h_best_, seed_ratio_; // [S]
    std::vector<double> trid_sub_, trid_diag_, trid_sup_, trid_rhs_; // [N]
    std::vector<double> seed_v_, seed_a_;      // [(N + 2) * D]
    std::vector<double> spl_m0_, spl_mS_;      // [D]

    // Third-order forward-backward seed over the arc length
    std::vector<double> arc_ds_, arc_v_seg_, arc_a_pos_, arc_a_neg_, arc_j_, arc_tfwd_, arc_tbwd_; // [S]
    std::vector<double> arc_u_;                // [S * D]
    std::vector<double> arc_qp_, arc_qpp_;     // [D] path tangent and curvature at a waypoint
    std::vector<double> arc_vcap_, arc_vcap_sub_, arc_vcap_eff_, arc_vfwd_, arc_afwd_, arc_vbwd_, arc_abwd_; // [N + 2]
    std::vector<uint8_t> arc_is_corner_;       // [N + 2]

    // Time-optimal profile samples of the monotonic runs
    std::vector<double> run_prof_v_, run_prof_a_; // [N + 2]
    std::vector<uint8_t> run_prof_valid_;      // [N + 2]

    // Dynamic programs: candidate states and values
    std::vector<double> one_d_v_, one_d_a_;    // [(N + 2) * D] result of the search per DoF
    std::vector<double> dp_v_, dp_a_, dp_val_dur_, dp_val_tie_; // [(N + 2) * kMaxStates1D]
    std::vector<size_t> dp_next_;              // [(N + 2) * kMaxStates1D]
    std::vector<size_t> dp_count_, dp_path_;   // [N + 2]
    std::vector<double> trial_v_, trial_a_;    // [N + 2]
    std::vector<LightBlock> trial_blocks_;     // [S]
    std::vector<double> trial_t_sync_;         // [S]

    // Search of one DoF coupled to the others
    std::vector<double> t_other_min_, sec_hr_; // [S]
    std::vector<uint8_t> dof_tight_sec_;       // [S]
    std::vector<Interval> other_iv_;           // [S * 2 * D]
    std::vector<Interval> raw_iv_;             // [2 * D]
    std::vector<size_t> other_iv_count_;       // [S]
    std::vector<double> dof_headroom_;         // [D]
    std::vector<uint8_t> dof_is_tight_;        // [D]
    std::vector<size_t> dof_order_;            // [D]

    // Joint search of all DoFs
    std::vector<double> spl_v1_, spl_a1_, spl_v2_, spl_a2_; // [(N + 2) * D]
    std::vector<double> j_v_, j_a_;            // [(N + 2) * kMaxJointStates * D]
    std::vector<size_t> j_count_;              // [N + 2]
    std::vector<LightBlock> j_blocks_tmp_;     // [D]

    // Scalar search along a line
    std::vector<double> phase_u_;              // [D]
    std::vector<double> phase_s_;              // [N + 2]
    std::vector<SectionLimits> phase_lims_;    // [S]
    std::vector<WaypointBounds> phase_bounds_; // [N + 2]
    std::vector<double> phase_sv_, phase_sa_, phase_rprev_, phase_rnext_; // [N + 2]

    // Reusable scratch Profile & Block (kept hot in L1)
    Profile scratch_profile_;
    Block scratch_block_;

    inline SectionLimits& lim_at(size_t k, size_t d) { return limits_[k * num_dofs_ + d]; }
    inline const SectionLimits& lim_at(size_t k, size_t d) const { return limits_[k * num_dofs_ + d]; }
    inline double& pos_at(size_t k, size_t d) { return pos_[k * num_dofs_ + d]; }
    inline const double& pos_at(size_t k, size_t d) const { return pos_[k * num_dofs_ + d]; }
    inline WaypointBounds& bnd_at(size_t k, size_t d) { return wp_bounds_[k * num_dofs_ + d]; }
    inline const WaypointBounds& bnd_at(size_t k, size_t d) const { return wp_bounds_[k * num_dofs_ + d]; }
    inline double& cv(size_t k, size_t d) { return cur_.v[k * num_dofs_ + d]; }
    inline double& ca(size_t k, size_t d) { return cur_.a[k * num_dofs_ + d]; }
    inline LightBlock& blk_at(size_t k, size_t d) { return cur_.blocks[k * num_dofs_ + d]; }
    inline const LightBlock& blk_at(size_t k, size_t d) const { return cur_.blocks[k * num_dofs_ + d]; }
    inline double& jv(size_t k, size_t m, size_t d) { return j_v_[(k * kMaxJointStates + m) * num_dofs_ + d]; }
    inline double& ja(size_t k, size_t m, size_t d) { return j_a_[(k * kMaxJointStates + m) * num_dofs_ + d]; }
    inline Profile& prof_at(size_t k, size_t d) { return out_profiles_[k * num_dofs_ + d]; }
    inline const Profile& prof_at(size_t k, size_t d) const { return out_profiles_[k * num_dofs_ + d]; }

    void allocate(size_t dofs, size_t N) {
        const size_t D = dofs, S = N + 1, NP2 = N + 2;
        num_dofs_ = dofs;
        const auto resize = [](size_t size, auto&... vectors) { (vectors.resize(size), ...); };
        for (Trajectory* trajectory : {&cur_, &next_, &seed_}) {
            resize(NP2 * D, trajectory->v, trajectory->a);
            trajectory->blocks.resize(S * D);
            trajectory->t_sync.resize(S);
        }
        resize(D, arc_qp_, arc_qpp_, sec_full_blocks_, sv_l_, sa_l_, sv_r_, sa_r_, phase_sec_u_, dev_eval_p_, spl_m0_, spl_mS_,
               dof_headroom_, phase_u_, joint_profiles_, dof_is_tight_, dof_order_, j_blocks_tmp_);
        resize(N, trid_sub_, trid_diag_, trid_sup_, trid_rhs_);
        resize(S, out_cum_times_, joint_h_, seed_h_, seed_h_best_, seed_ratio_, arc_ds_, arc_v_seg_, arc_a_pos_,
               arc_a_neg_, arc_j_, arc_tfwd_, arc_tbwd_, trial_t_sync_, t_other_min_, sec_hr_, force_phase_sec_,
               dof_tight_sec_, trial_blocks_, other_iv_count_, phase_lims_);
        resize(S * D, limits_, out_profiles_, arc_u_);
        resize(NP2, arc_vcap_, arc_vcap_sub_, arc_vcap_eff_, arc_vfwd_, arc_afwd_, arc_vbwd_, arc_abwd_, run_prof_v_,
               run_prof_a_, trial_v_, trial_a_, phase_s_, phase_sv_, phase_sa_, phase_rprev_, phase_rnext_,
               arc_is_corner_, run_prof_valid_, dp_count_, dp_path_, j_count_, phase_bounds_);
        resize(NP2 * D, pos_, run_prev_, run_next_, joint_v_, joint_a_, seed_v_, seed_a_, one_d_v_, one_d_a_, spl_v1_,
               spl_a1_, spl_v2_, spl_a2_, wp_bounds_);
        resize(2 * D, raw_iv_);
        resize(S * 2 * D, other_iv_);
        resize(NP2 * kMaxStates1D, dp_v_, dp_a_, dp_val_dur_, dp_val_tie_, dp_next_);
        resize(NP2 * kMaxJointStates * D, j_v_, j_a_);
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

    //! Extremal profiles and blocked intervals between two states
    inline bool compute_block(double p0, double v0, double a0, double p1, double v1, double a1, const SectionLimits& lim, Block& out_blk) {
        scratch_profile_.set_boundary(p0, v0, a0, p1, v1, a1);
        PositionThirdOrderStep1 step1 {p0, v0, a0, p1, v1, a1, lim.v_max, lim.v_min, lim.a_max, lim.a_min, lim.j_max};
        return step1.get_profile(scratch_profile_, out_blk)
            && std::isfinite(out_blk.t_min) && out_blk.t_min >= 0.0 && out_blk.t_min <= kMaxValidDuration;
    }

    inline bool compute_block_1d(size_t k, size_t d, double v0, double a0, double v1, double a1, LightBlock& out_blk, bool enforce_pos_lim = true) {
        const auto& lim = lim_at(k, d);
        if (!compute_block(pos_at(k, d), v0, a0, pos_at(k + 1, d), v1, a1, lim, scratch_block_)) {
            return false;
        }
        if (has_pos_limits_ && enforce_pos_lim && !check_profile_pos_limits(scratch_block_.p_min, lim)) {
            return false;
        }
        out_blk = LightBlock::from_block(scratch_block_);
        return true;
    }

    //! Lengths of the monotonic runs that end (prev) and start (next) at each internal waypoint
    template <typename GetPos>
    static void compute_monotonic_runs(size_t N, GetPos&& pos, double* prev, double* next, size_t stride) {
        double length = 0.0;
        int last_sign = 0;
        const auto advance = [&](double dp) {
            const int sign = (dp > 1e-14) ? 1 : ((dp < -1e-14) ? -1 : 0);
            length = (sign == 0) ? 0.0 : ((sign == last_sign) ? length + std::abs(dp) : std::abs(dp));
            last_sign = sign;
            return length;
        };
        for (size_t k = 1; k <= N; ++k) {
            prev[k * stride] = advance(pos(k) - pos(k - 1));
        }
        length = 0.0;
        last_sign = 0;
        for (size_t k = N; k >= 1; --k) {
            next[k * stride] = advance(pos(k + 1) - pos(k));
        }
    }

    //! Limits of the scalar motion along the unit direction u in section k
    SectionLimits path_limits(size_t k, const std::vector<double>& u) const {
        SectionLimits sl {-kInf, kInf, -kInf, kInf, kInf, -kInf, kInf};
        for (size_t d = 0; d < num_dofs_; ++d) {
            const double ud = u[d];
            if (std::abs(ud) <= 1e-14) {
                continue;
            }
            const auto& l = lim_at(k, d);
            const bool pos = ud > 0.0;
            sl.v_max = std::min(sl.v_max, (pos ? l.v_max : l.v_min) / ud);
            sl.v_min = std::max(sl.v_min, (pos ? l.v_min : l.v_max) / ud);
            sl.a_max = std::min(sl.a_max, (pos ? l.a_max : l.a_min) / ud);
            sl.a_min = std::max(sl.a_min, (pos ? l.a_min : l.a_max) / ud);
            sl.j_max = std::min(sl.j_max, l.j_max / std::abs(ud));
        }
        return sl;
    }

    //! States of the C2 spline through the waypoints c0..c1 with rest at both ends, for one DoF and section durations h.
    //! The first and last section have two pieces of constant jerk, out_m0 and out_mS are the accelerations in between.
    void solve_subchain_c2_spline_dof(size_t c0, size_t c1, size_t d, const double* h, double* out_v, double* out_a,
                                      double& out_m0, double& out_mS) {
        const size_t sub_S = c1 - c0;
        const size_t sub_N = sub_S - 1;
        const size_t D = num_dofs_;

        out_v[c0 * D + d] = 0.0;
        out_a[c0 * D + d] = 0.0;
        out_v[c1 * D + d] = 0.0;
        out_a[c1 * D + d] = 0.0;

        if (sub_N == 0) {
            out_m0 = 0.0;
            out_mS = 0.0;
            return;
        }

        if (sub_N == 1) {
            const double h0 = h[c0];
            const double h1 = h[c0 + 1];
            const double p0 = pos_at(c0, d);
            const double p1 = pos_at(c0 + 1, d);
            const double p2 = pos_at(c0 + 2, d);
            const double lhs = (h0 + h1) / 6.0;
            const double rhs = 2.0 * (p2 - p1) / h1 - 2.0 * (p1 - p0) / h0;
            const double a1 = (lhs > 1e-30) ? (rhs / lhs) : 0.0;
            out_a[(c0 + 1) * D + d] = a1;
            out_v[(c0 + 1) * D + d] = 2.0 * (p1 - p0) / h0 + (h0 / 6.0) * a1;
        } else {
            trid_sub_[0] = 0.0;
            trid_diag_[0] = h[c0] / 6.0 + h[c0 + 1] / 3.0;
            trid_sup_[0] = h[c0 + 1] / 6.0;
            trid_rhs_[0] = (pos_at(c0 + 2, d) - pos_at(c0 + 1, d)) / h[c0 + 1]
                - 2.0 * (pos_at(c0 + 1, d) - pos_at(c0, d)) / h[c0];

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
                - (pos_at(c1 - 1, d) - pos_at(c1 - 2, d)) / h[c1 - 2];

            for (size_t i = 1; i < sub_N; ++i) {
                const double w = trid_sub_[i] / trid_diag_[i - 1];
                trid_diag_[i] -= w * trid_sup_[i - 1];
                trid_rhs_[i] -= w * trid_rhs_[i - 1];
            }
            out_a[(c0 + sub_N) * D + d] = trid_rhs_[sub_N - 1] / trid_diag_[sub_N - 1];
            for (size_t i = sub_N - 1; i-- > 0;) {
                out_a[(c0 + i + 1) * D + d] = (trid_rhs_[i] - trid_sup_[i] * out_a[(c0 + i + 2) * D + d]) / trid_diag_[i];
            }
            out_v[(c0 + 1) * D + d] = 2.0 * (pos_at(c0 + 1, d) - pos_at(c0, d)) / h[c0]
                + (h[c0] / 6.0) * out_a[(c0 + 1) * D + d];
            for (size_t k = 2; k < sub_S; ++k) {
                const size_t idx = c0 + k;
                out_v[idx * D + d] = (pos_at(idx, d) - pos_at(idx - 1, d)) / h[idx - 1]
                    + (h[idx - 1] / 6.0) * (out_a[(idx - 1) * D + d] + 2.0 * out_a[idx * D + d]);
            }
        }

        const double h0 = h[c0];
        const double hS = h[c1 - 1];
        out_m0 = (4.0 / (h0 * h0)) * (pos_at(c0 + 1, d) - pos_at(c0, d))
            - (1.0 / 6.0) * out_a[(c0 + 1) * D + d];
        out_mS = (4.0 / (hS * hS)) * (pos_at(c1 - 1, d) - pos_at(c1, d))
            - (1.0 / 6.0) * out_a[(c1 - 1) * D + d];
    }

    void solve_seed_spline(size_t c0, size_t c1) {
        for (size_t d = 0; d < num_dofs_; ++d) {
            solve_subchain_c2_spline_dof(c0, c1, d, seed_h_.data(), seed_v_.data(), seed_a_.data(), spl_m0_[d], spl_mS_[d]);
        }
    }

    double eval_c2_spline_ratios(size_t c0, size_t c1, double margin,
                                 double h_cap_first, double h_cap_last, bool cap_ends) {
        const size_t D = num_dofs_;
        double max_r = 0.0;
        for (size_t k = c0; k < c1; ++k) {
            const double hk = seed_h_[k];
            double rk = 0.0;
            for (size_t d = 0; d < num_dofs_; ++d) {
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

    void build_coupled_kinematic_seed(size_t N) {
        const size_t S = N + 1;
        const size_t D = num_dofs_;

        double h_cap_first = 0.0;
        double h_cap_last = 0.0;
        for (size_t k = 0; k < S; ++k) {
            double hmin = 0.0;
            for (size_t d = 0; d < num_dofs_; ++d) {
                const auto& lim = lim_at(k, d);
                const double dp = pos_at(k + 1, d) - pos_at(k, d);
                if (dp > 0.0) {
                    hmin = std::max(hmin, dp / lim.v_max);
                } else if (dp < 0.0) {
                    hmin = std::max(hmin, (-dp) / (-lim.v_min));
                }
                if (std::abs(dp) > 1e-14) {
                    // The waypoints are passed in motion, so start far below the time from rest to rest,
                    // which is cbrt(32 * |dp| / j_max) or about 3.2 * cbrt(|dp| / j_max)
                    hmin = std::max(hmin, 0.25 * std::cbrt(std::abs(dp) / lim.j_max));
                }
                if (k == 0) {
                    h_cap_first = std::max(h_cap_first, lower_bound_1d(dp, 0.0, 0.0, 0.0, 0.0, lim));
                }
                if (k + 1 == S) {
                    h_cap_last = std::max(h_cap_last, lower_bound_1d(dp, 0.0, 0.0, 0.0, 0.0, lim));
                }
            }
            seed_h_[k] = std::max(hmin, 1e-5);
        }
        // The first and the last section start or end at rest. Do not let them grow without bound to
        // fix the limits: cap them at a multiple of their time from rest to rest.
        h_cap_first = std::max({h_cap_first * 3.0, seed_h_[0] * 4.0, 0.5});
        h_cap_last = std::max({h_cap_last * 3.0, seed_h_[S - 1] * 4.0, 0.5});

        auto eval_spline_ratios = [&]() -> double {
            solve_seed_spline(0, S);
            // Aim slightly below the limits
            return eval_c2_spline_ratios(0, S, 0.992, h_cap_first, h_cap_last, true);
        };

        // Scale each duration by the limit ratio of its section. The first 6 iterations use smoothed
        // and damped ratios and can also shorten sections. The others only stretch the sections that
        // exceed a limit.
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
                double h_new = std::max(1e-5, seed_h_[k] * factor);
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
                double l2_l = 0.0, l2_r = 0.0, dot_vl = 0.0, dot_vr = 0.0;
                for (size_t d = 0; d < num_dofs_; ++d) {
                    const double dl = pos_at(k, d) - pos_at(k - 1, d);
                    const double dr = pos_at(k + 1, d) - pos_at(k, d);
                    const double vk = seed_v_[k * D + d];
                    l2_l += dl * dl;
                    l2_r += dr * dr;
                    dot_vl += vk * dl;
                    dot_vr += vk * dr;
                }
                const double len_l = std::sqrt(l2_l);
                const double len_r = std::sqrt(l2_r);
                if (len_l > 1e-12 && len_r > 1e-12) {
                    double vp_l2 = 0.0, vp_r2 = 0.0;
                    double a_eff = kInf;
                    for (size_t d = 0; d < num_dofs_; ++d) {
                        const double ul = (pos_at(k, d) - pos_at(k - 1, d)) / len_l;
                        const double ur = (pos_at(k + 1, d) - pos_at(k, d)) / len_r;
                        const double vk = seed_v_[k * D + d];
                        const double cl = vk - (dot_vl / len_l) * ul;
                        const double cr = vk - (dot_vr / len_r) * ur;
                        vp_l2 += cl * cl;
                        vp_r2 += cr * cr;
                        const auto& b = bnd_at(k, d);
                        a_eff = std::min({a_eff, b.a_max, -b.a_min});
                    }
                    const double vp = std::sqrt(std::max(vp_l2, vp_r2));
                    if (vp > 1e-12) {
                        dev_scale = std::min(1.0, std::sqrt(2.0 * a_eff * dev_lim_) / vp);
                    }
                }
            }
            const double dev_scale2 = dev_scale * dev_scale;
            for (size_t d = 0; d < num_dofs_; ++d) {
                double v = dev_scale * seed_v_[k * D + d];
                double a = dev_scale2 * seed_a_[k * D + d];
                project_state(v, a, bnd_at(k, d));
                seed_v_[k * D + d] = v;
                seed_a_[k * D + d] = a;
            }
        }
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

    void build_arc_length_seed(size_t N) {
        const size_t S = N + 1;
        const size_t D = num_dofs_;
        // Margin to the limits
        constexpr double s = 0.99;

        for (size_t k = 0; k < S; ++k) {
            double ds2 = 0.0;
            for (size_t d = 0; d < num_dofs_; ++d) {
                const double dp = pos_at(k + 1, d) - pos_at(k, d);
                ds2 += dp * dp;
            }
            const double ds = std::sqrt(ds2);
            arc_ds_[k] = ds;
            if (ds <= 1e-12) {
                for (size_t d = 0; d < num_dofs_; ++d) {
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
            for (size_t d = 0; d < num_dofs_; ++d) {
                const double u_d = (pos_at(k + 1, d) - pos_at(k, d)) / ds;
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
            arc_v_seg_[k] = v_seg;
            arc_a_pos_[k] = a_pos;
            arc_a_neg_[k] = a_neg;
            arc_j_[k] = j_seg;
        }

        arc_is_corner_[0] = 1;
        arc_is_corner_[S] = 1;
        for (size_t k = 1; k <= N; ++k) {
            const double ds_l = arc_ds_[k - 1];
            const double ds_r = arc_ds_[k];
            if (ds_l <= 1e-12 || ds_r <= 1e-12) {
                arc_is_corner_[k] = 1;
                arc_vcap_[k] = 0.0;
                continue;
            }
            const double inv_sum = 1.0 / (ds_l + ds_r);
            double cos_turn = 0.0;
            for (size_t d = 0; d < num_dofs_; ++d) {
                const double ul = arc_u_[(k - 1) * D + d];
                const double ur = arc_u_[k * D + d];
                arc_qp_[d] = (ds_r * ul + ds_l * ur) * inv_sum;
                arc_qpp_[d] = 2.0 * (ur - ul) * inv_sum;
                cos_turn += ul * ur;
            }
            bool straddled_corner = false;
            // A turn of 60 degrees or more at a waypoint is a corner, where the seed stops. So is a turn
            // of more than 26 degrees if the direction changes by about 70 degrees or more together with
            // a neighboring waypoint.
            if (cos_turn < 0.9) {
                if (k >= 2 && arc_ds_[k - 2] > 1e-12) {
                    double dot2 = 0.0;
                    for (size_t d = 0; d < num_dofs_; ++d) {
                        dot2 += arc_u_[(k - 2) * D + d] * arc_u_[k * D + d];
                    }
                    if (dot2 <= 0.35) {
                        straddled_corner = true;
                    }
                }
                if (!straddled_corner && k + 1 < S && arc_ds_[k + 1] > 1e-12) {
                    double dot2 = 0.0;
                    for (size_t d = 0; d < num_dofs_; ++d) {
                        dot2 += arc_u_[(k - 1) * D + d] * arc_u_[(k + 1) * D + d];
                    }
                    if (dot2 <= 0.35) {
                        straddled_corner = true;
                    }
                }
            }
            if (cos_turn <= 0.5 || straddled_corner) {
                arc_is_corner_[k] = 1;
                arc_vcap_[k] = 0.0;
                continue;
            }

            arc_is_corner_[k] = 0;
            double vcap = std::min(arc_v_seg_[k - 1], arc_v_seg_[k]);
            for (size_t d = 0; d < num_dofs_; ++d) {
                const auto& b = bnd_at(k, d);
                const double qpd = arc_qp_[d];
                if (qpd > 1e-12) {
                    vcap = std::min(vcap, s * b.v_max / qpd);
                } else if (qpd < -1e-12) {
                    vcap = std::min(vcap, s * b.v_min / qpd);
                }
                const double qppd = arc_qpp_[d];
                if (std::abs(qppd) > 1e-12) {
                    const double a_eff = (qppd > 0.0) ? b.a_max : -b.a_min;
                    // The curvature may use 95% of the acceleration limit, the rest is for changing the speed
                    vcap = std::min(vcap, std::sqrt(std::max(0.0, 0.95 * a_eff / std::abs(qppd))));
                }
            }

            if (has_path_dev_limit_ && dev_lim_ > 0.0) {
                double dot_ql = 0.0;
                double dot_qr = 0.0;
                double a_eff = kInf;
                for (size_t d = 0; d < num_dofs_; ++d) {
                    const double qpd = arc_qp_[d];
                    dot_ql += qpd * arc_u_[(k - 1) * D + d];
                    dot_qr += qpd * arc_u_[k * D + d];
                    const auto& b = bnd_at(k, d);
                    a_eff = std::min({a_eff, b.a_max, -b.a_min});
                }
                double vp_l2 = 0.0;
                double vp_r2 = 0.0;
                for (size_t d = 0; d < num_dofs_; ++d) {
                    const double qpd = arc_qp_[d];
                    const double cl = qpd - dot_ql * arc_u_[(k - 1) * D + d];
                    const double cr = qpd - dot_qr * arc_u_[k * D + d];
                    vp_l2 += cl * cl;
                    vp_r2 += cr * cr;
                }
                const double vp_perp = std::sqrt(std::max(vp_l2, vp_r2));
                if (vp_perp > 1e-12) {
                    vcap = std::min(vcap, std::sqrt(2.0 * a_eff * dev_lim_) / vp_perp);
                }
                if (1.0 - cos_turn > 1e-12) {
                    vcap = std::min(vcap, std::sqrt(2.0 * a_eff * dev_lim_ / (1.0 - cos_turn)));
                }
            }

            arc_vcap_[k] = std::max(0.0, vcap);
        }

        arc_vcap_[0] = 0.0;
        arc_vcap_[S] = 0.0;
        const int max_dev_iters = has_path_dev_limit_ ? 4 : 1;

        auto run_fwd_bwd_subchain = [&](size_t c0, size_t c1, const double* vc) {
            arc_vfwd_[c0] = vc[c0];
            arc_afwd_[c0] = 0.0;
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
            arc_abwd_[c1] = 0.0;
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
                                double af = 0.0;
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
                                double ab = 0.0;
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
                        for (size_t d = 0; d < num_dofs_; ++d) {
                            cos_lr += arc_u_[(k - 1) * D + d] * arc_u_[k * D + d];
                        }
                        if (cos_lr <= 0.85) {
                            continue;
                        }
                        double dot_l = 0.0;
                        double dot_r = 0.0;
                        for (size_t d = 0; d < num_dofs_; ++d) {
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
                        for (size_t d = 0; d < num_dofs_; ++d) {
                            const double p0 = pos_at(k, d);
                            const double p1 = pos_at(k + 1, d);
                            const double pu = h00 * p0 + h10 * seed_v_[k * D + d] + h01 * p1 + h11 * seed_v_[(k + 1) * D + d];
                            proj += (pu - p0) * arc_u_[k * D + d];
                        }
                    }
                    const double t_seg = (ds > 1e-12) ? std::clamp(proj / ds, 0.0, 1.0) : 0.0;
                    double dist2 = 0.0;
                    for (size_t d = 0; d < num_dofs_; ++d) {
                        const double p0 = pos_at(k, d);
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
                    solve_seed_spline(sc0, sc1);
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
                    solve_seed_spline(sc0, sc1);
                    r_u = eval_subchain_ratios(sc0, sc1);
                }
                if (unif_valid && std::isfinite(r_u) && r_u > 1.0) {
                    h_u *= r_u;
                    for (size_t k = sc0; k < sc1; ++k) {
                        seed_h_[k] = h_u;
                    }
                    solve_seed_spline(sc0, sc1);
                    r_u = eval_subchain_ratios(sc0, sc1);
                }
                const bool has_rev_u = check_subchain_rev(sc0, sc1);
                bool unif_dev_ok = true;
                if (unif_valid && has_path_dev_limit_) {
                    for (size_t k = sc0; k < sc1; ++k) {
                        // Margin for the deviation between the few samples of eval_seg_hermite_dev()
                        if (eval_seg_hermite_dev(k) > 0.92 * dev_lim_) {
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
                        seed_h_[k] = std::max(hk, 1e-5);
                    }
                    solve_seed_spline(c0, c1);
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
                            for (size_t d = 0; d < num_dofs_; ++d) {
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
                    solve_seed_spline(c0, c1);
                }
                const double max_r = best_max_r;

                if (max_r > 1.0 && std::isfinite(max_r)) {
                    for (size_t k = c0; k < c1; ++k) {
                        seed_h_[k] *= max_r;
                    }
                    solve_seed_spline(c0, c1);
                } else if (max_r > 0.1 && max_r < 0.99 && std::isfinite(max_r)) {
                    for (size_t k = c0; k < c1; ++k) {
                        seed_h_[k] = std::max(seed_h_[k] * max_r, 1e-5);
                    }
                    solve_seed_spline(c0, c1);
                    const double new_r = eval_subchain_ratios(c0, c1);
                    if (new_r > 1.0 && std::isfinite(new_r)) {
                        for (size_t k = c0; k < c1; ++k) {
                            seed_h_[k] *= new_r;
                        }
                        solve_seed_spline(c0, c1);
                    }
                }

                if ((c1 - c0) >= 3 && dev_iter == 0) {
                    double arc_dur = 0.0;
                    for (size_t k = c0; k < c1; ++k) {
                        arc_dur += seed_h_[k];
                    }
                    const bool arc_has_rev = check_subchain_rev(c0, c1);
                    if (!try_uniform_h_candidate(c0, c1, arc_dur, arc_has_rev)) {
                        for (size_t k = c0; k < c1; ++k) {
                            seed_h_[k] = seed_h_best_[k];
                        }
                        solve_seed_spline(c0, c1);
                    }
                }

                if (dev_iter + 1 < max_dev_iters) {
                    for (size_t k = c0; k < c1; ++k) {
                        const double worst_dist = eval_seg_hermite_dev(k);
                        if (worst_dist > 0.92 * dev_lim_) {
                            any_dev_viol = true;
                            // The deviation grows with the square of the speed. Reduce it a bit more than needed.
                            const double scale_v = std::min(0.65, 0.8 * std::sqrt(dev_lim_ / worst_dist));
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
                        solve_seed_spline(sc0, sc1);
                        sc0 = sc1;
                    }
                }
            }
            if (!any_dev_viol) {
                break;
            }
        }

        for (size_t k = 1; k <= N; ++k) {
            for (size_t d = 0; d < num_dofs_; ++d) {
                double v = seed_v_[k * D + d];
                double a = seed_a_[k * D + d];
                project_state(v, a, bnd_at(k, d));
                seed_v_[k * D + d] = v;
                seed_a_[k * D + d] = a;
            }
        }
    }

    inline bool has_blocked_jump(size_t k) const {
        double t_floor = 0.0;
        for (size_t d = 0; d < num_dofs_; ++d) {
            t_floor = std::max(t_floor, blk_at(k, d).t_min);
        }
        // A section that takes much longer than the slowest joint needs is stretched by a blocked
        // interval. Such sections stand out as a slowdown, or a joint moves back and forth in them. The
        // absolute part ignores very short sections. The same test rejects candidates in the searches
        // below.
        return t_floor > 1e-6 && cur_.t_sync[k] > std::max(1.5 * t_floor, t_floor + 0.015);
    }

    bool has_smooth_section_reversal(size_t k, size_t S, double t_sec) const {
        if (k == 0 || k + 1 >= S || !(t_sec > 1e-12)) {
            return false;
        }
        double lp2 = 0.0, ls2 = 0.0, ln2 = 0.0, dot_l = 0.0, dot_r = 0.0;
        for (size_t d = 0; d < num_dofs_; ++d) {
            const double prev_d = pos_at(k, d) - pos_at(k - 1, d);
            const double seg_d = pos_at(k + 1, d) - pos_at(k, d);
            const double next_d = pos_at(k + 2, d) - pos_at(k + 1, d);
            lp2 += prev_d * prev_d;
            ls2 += seg_d * seg_d;
            ln2 += next_d * next_d;
            dot_l += prev_d * seg_d;
            dot_r += seg_d * next_d;
        }
        // Only check smooth parts of the path, with turns of less than 32 degrees at both ends of the
        // section
        if (ls2 <= 1e-8 || lp2 <= 1e-18 || ln2 <= 1e-18
            || dot_l <= 0.85 * std::sqrt(lp2 * ls2)
            || dot_r <= 0.85 * std::sqrt(ls2 * ln2)) {
            return false;
        }
        const double ls = std::sqrt(ls2);
        // Tolerate slow backward motion, up to 4% of the mean speed
        const double v_tol = std::max(0.04 * (ls / t_sec), 5e-4);
        for (int j = 1; j < 12; ++j) {
            const double t_eval = t_sec * (static_cast<double>(j) / 12.0);
            double v_dot_seg = 0.0;
            for (size_t d = 0; d < num_dofs_; ++d) {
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

    inline double synchronize_section_exact(const LightBlock* sec_blocks, double t_floor = 0.0) const {
        double t = t_floor;
        for (size_t d = 0; d < num_dofs_; ++d) {
            t = std::max(t, sec_blocks[d].t_min);
        }
        const size_t max_iters = 2 * num_dofs_ + 2;
        for (size_t iter = 0; iter < max_iters; ++iter) {
            bool moved = false;
            for (size_t d = 0; d < num_dofs_; ++d) {
                const LightBlock& b = sec_blocks[d];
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
        return synchronize_section_exact(&cur_.blocks[k * num_dofs_]);
    }

    void scan_dof_headroom_fast(size_t S) {
        for (size_t d = 0; d < num_dofs_; ++d) {
            dof_headroom_[d] = 0.0;
            dof_is_tight_[d] = 0;
        }
        for (size_t k = 0; k < S; ++k) {
            const double ts = cur_.t_sync[k];
            const double tol = 1e-11 * std::max(1.0, ts);

            double top1 = 0.0;
            double top2 = 0.0;
            size_t top1_dof = num_dofs_;
            size_t tight_cnt = 0;

            for (size_t d = 0; d < num_dofs_; ++d) {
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
                for (size_t d = 0; d < num_dofs_; ++d) {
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
                const double ts = cur_.t_sync[k];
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
                    t_other_min_[k] = cur_.t_sync[k];
                    other_iv_count_[k] = 0;
                    sec_hr_[k] = 0.0;
                    continue;
                }
            }

            double t_o = 0.0;
            size_t n_raw = 0;
            for (size_t d = 0; d < num_dofs_; ++d) {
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
            const double hr = cur_.t_sync[k] - t_other_unblocked;
            sec_hr_[k] = hr;
            if (hr > max_headroom) {
                max_headroom = hr;
            }
        }
        return max_headroom;
    }

    Range active_scale(size_t k, size_t d) const {
        const auto& b = bnd_at(k, d);
        const auto& lp = lim_at(k - 1, d);
        const auto& ln = lim_at(k, d);
        const double dp_l = pos_at(k, d) - pos_at(k - 1, d);
        const double dp_r = pos_at(k + 1, d) - pos_at(k, d);

        double vp = std::max(reachable_speed_pos(dp_l, lp), reachable_speed_pos(dp_r, ln));
        double vn = std::min(reachable_speed_neg(dp_l, lp), reachable_speed_neg(dp_r, ln));

        if (dp_l >= 0.0 && dp_r >= 0.0) {
            const double r_dist = std::min(run_prev_[k * num_dofs_ + d], run_next_[k * num_dofs_ + d]);
            const double v_run = reachable_speed(r_dist, b.v_max, std::min(lp.a_max, -ln.a_min), std::min(lp.j_max, ln.j_max));
            vp = std::max(vp, v_run);
        } else if (dp_l <= 0.0 && dp_r <= 0.0) {
            const double r_dist = std::min(run_prev_[k * num_dofs_ + d], run_next_[k * num_dofs_ + d]);
            const double v_run = -reachable_speed(r_dist, -b.v_min, std::min(-lp.a_min, ln.a_max), std::min(lp.j_max, ln.j_max));
            vn = std::min(vn, v_run);
        }

        const double v_span = std::max({std::abs(vp), std::abs(vn), std::abs(cur_.v[k * num_dofs_ + d])});
        const double v_lim_span = 0.5 * (b.v_max - b.v_min);
        const double v_scale = (v_span > 1e-12) ? std::min(v_lim_span, v_span) : v_lim_span;
        const double a_scale = 0.5 * (b.a_max - b.a_min);
        return {v_scale, a_scale};
    }

    //! States at the waypoints of the time-optimal profiles from rest to rest over each monotonic run
    template <typename GetPos, typename GetLim, typename GetBnd>
    void sample_monotonic_run_profiles(size_t N, GetPos&& get_pos, GetLim&& get_lim, GetBnd&& get_bnd) {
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

            if (k_end - k_start >= 2) {
                SectionLimits env = get_lim(k_start);
                for (size_t k = k_start + 1; k < k_end; ++k) {
                    const auto& lk = get_lim(k);
                    env.v_min = std::max(env.v_min, lk.v_min);
                    env.v_max = std::min(env.v_max, lk.v_max);
                    env.a_min = std::max(env.a_min, lk.a_min);
                    env.a_max = std::min(env.a_max, lk.a_max);
                    env.j_max = std::min(env.j_max, lk.j_max);
                }

                // Keep the states of the run a little inside the limits
                constexpr double kMargin = 0.998;
                env.v_min *= kMargin;
                env.v_max *= kMargin;
                env.a_min *= kMargin;
                env.a_max *= kMargin;
                env.j_max *= kMargin;
                const double p_end = get_pos(k_end);
                if (compute_block(p_s, 0.0, 0.0, p_end, 0.0, 0.0, env, scratch_block_)) {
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

            k_start = k_end;
        }
    }

    void compute_monotonic_run_profile_1d(size_t N, size_t d) {
        sample_monotonic_run_profiles(
            N,
            [&](size_t k) { return pos_at(k, d); },
            [&](size_t k) -> const SectionLimits& { return lim_at(k, d); },
            [&](size_t k) -> const WaypointBounds& { return bnd_at(k, d); });
    }

    void set_rest_ends_1d(size_t S) {
        for (size_t k : {size_t {0}, S}) {
            dp_v_[k * kMaxStates1D] = 0.0;
            dp_a_[k * kMaxStates1D] = 0.0;
            dp_count_[k] = 1;
        }
    }

    void build_global_lattice_1d(size_t N, size_t d, bool rich) {
        const size_t S = N + 1;
        compute_monotonic_run_profile_1d(N, d);

        set_rest_ends_1d(S);

        const size_t cap_global = rich ? kMaxStates1D : std::min<size_t>(kMaxStates1D, 8);

        for (size_t k = 1; k <= N; ++k) {
            double* vs = &dp_v_[k * kMaxStates1D];
            double* as = &dp_a_[k * kMaxStates1D];
            size_t cnt = 0;

            const auto& b = bnd_at(k, d);
            const auto& lp = lim_at(k - 1, d);
            const auto& ln = lim_at(k, d);
            const double dp_l = pos_at(k, d) - pos_at(k - 1, d);
            const double dp_r = pos_at(k + 1, d) - pos_at(k, d);

            constexpr double s = 1.0 - kLimitMargin;
            const double v_hi_cap = b.v_max * s;
            const double v_lo_cap = b.v_min * s;
            const double v_tol = 1e-9 * std::max(1.0, b.v_max - b.v_min);
            const double a_tol = 1e-9 * std::max(1.0, b.a_max - b.a_min);

            push_unique_state(vs, as, cnt, cap_global, cv(k, d), ca(k, d), v_tol, a_tol);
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
                const double v_run_prev = reachable_speed(r_prev, v_hi_cap, lp.a_max, lp.j_max);
                const double v_run_next = reachable_speed(r_next, v_hi_cap, -ln.a_min, ln.j_max);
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
                const double v_run_prev = -reachable_speed(r_prev, -v_lo_cap, -lp.a_min, lp.j_max);
                const double v_run_next = -reachable_speed(r_next, -v_lo_cap, ln.a_max, ln.j_max);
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
        set_rest_ends_1d(S);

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

            const auto [v_sc, a_sc] = active_scale(k, d);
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

    bool solve_bellman_1d(size_t N, size_t d, bool coupled, double& out_dur, double& out_tie, bool& out_moved, bool reuse_incumbent_00) {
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
            const double dp = pos_at(k + 1, d) - pos_at(k, d);
            const double floor_k = coupled ? t_other_min_[k] : 0.0;
            const Interval* ivs = coupled ? &other_iv_[k * stride_iv] : nullptr;
            const size_t n_ivs = coupled ? other_iv_count_[k] : 0;
            const double floor_unblk = next_unblocked_list_only(floor_k, ivs, n_ivs);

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
                        const double lb_edge = lower_bound_1d(dp, v_k[i], a_k[i], v_k1[j], a_k1[j], lim);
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
                    const double c_dur = next_unblocked_with_list(t_raw, blk, ivs, n_ivs);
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
            for (size_t d = 0; d < num_dofs_; ++d) {
                if (!compute_block_1d(k, d, cv(k, d), ca(k, d), cv(k + 1, d), ca(k + 1, d), blk_at(k, d), enforce_pos_lim)) {
                    return kInf;
                }
            }
            const double tk = synchronize_section_from_incumbent(k);
            cur_.t_sync[k] = tk;
            total += tk;
        }
        return total;
    }

    //! Run the joint optimizer and store its states as the incumbent
    bool solve_joint_ipm(size_t N, double tie_break) {
        const size_t S = N + 1, D = num_dofs_;
        joint_converged_ = false;
        if ((has_path_dev_limit_ && dev_lim_ == 0.0) || (D > 1 && detect_collinearity(S))) {
            return false;
        }
        joint_v_.assign((S + 1) * D, 0.0);
        joint_a_.assign((S + 1) * D, 0.0);
        const auto res = ipm_.solve(S, D, pos_.data(), limits_.data(), joint_v_.data(), joint_a_.data(), joint_h_.data(), tie_break);
        if (!(res.duration > 0.0) || !std::isfinite(res.duration)) {
            return false;
        }
        joint_converged_ = res.ok;
        for (size_t k = 1; k <= N; ++k) {
            for (size_t d = 0; d < D; ++d) {
                double v = joint_v_[k * D + d], a = joint_a_[k * D + d];
                project_state(v, a, bnd_at(k, d));
                cv(k, d) = v;
                ca(k, d) = a;
            }
        }
        return true;
    }

    //! Length of the realized path relative to the polyline through the waypoints
    double path_length_ratio(size_t S) const {
        constexpr int kSamples = 12;
        double length = 0.0, polyline = 0.0;
        for (size_t k = 0; k < S; ++k) {
            const double t_sec = out_cum_times_[k] - ((k > 0) ? out_cum_times_[k - 1] : 0.0);
            double seg2 = 0.0;
            std::array<double, kSamples> step2 {};
            for (size_t d = 0; d < num_dofs_; ++d) {
                const double p0 = pos_at(k, d);
                const double dp = pos_at(k + 1, d) - p0;
                seg2 += dp * dp;
                double prev = p0;
                for (int i = 0; i < kSamples; ++i) {
                    const double p = eval_profile_pos(prof_at(k, d), t_sec * (i + 1) / kSamples);
                    step2[i] += (p - prev) * (p - prev);
                    prev = p;
                }
            }
            polyline += std::sqrt(seg2);
            for (double x : step2) {
                length += std::sqrt(x);
            }
        }
        return (polyline > 0.0) ? length / polyline : 1.0;
    }

    //! Whether all waypoints are on a line. Stores its unit direction in phase_u_.
    bool detect_collinearity(size_t S) {
        const auto delta = [&](size_t k, size_t d) { return pos_at(k + 1, d) - pos_at(k, d); };
        double ref_len = 0.0, p_scale = 1.0;
        for (size_t k = 0; k < S; ++k) {
            double n2 = 0.0;
            for (size_t d = 0; d < num_dofs_; ++d) {
                n2 += delta(k, d) * delta(k, d);
                p_scale = std::max(p_scale, std::abs(delta(k, d)));
            }
            const double n = std::sqrt(n2);
            if (n > ref_len) {
                ref_len = n;
                for (size_t d = 0; d < num_dofs_; ++d) {
                    phase_u_[d] = delta(k, d) / n;
                }
            }
        }
        if (ref_len <= 1e-12) {
            return false;
        }
        for (size_t k = 0; k < S; ++k) {
            double proj = 0.0;
            for (size_t d = 0; d < num_dofs_; ++d) {
                proj += delta(k, d) * phase_u_[d];
            }
            for (size_t d = 0; d < num_dofs_; ++d) {
                if (std::abs(delta(k, d) - proj * phase_u_[d]) > 1e-11 * p_scale) {
                    return false;
                }
            }
        }
        return true;
    }

    bool solve_collinear_phase_dp(size_t N, double& out_total_dur) {
        const size_t S = N + 1;
        phase_s_[0] = 0.0;
        for (size_t k = 0; k < S; ++k) {
            double ds = 0.0;
            for (size_t d = 0; d < num_dofs_; ++d) {
                ds += (pos_at(k + 1, d) - pos_at(k, d)) * phase_u_[d];
            }
            phase_s_[k + 1] = phase_s_[k] + ds;
            phase_lims_[k] = path_limits(k, phase_u_);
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

        compute_monotonic_runs(N, [&](size_t k) { return phase_s_[k]; }, phase_rprev_.data(), phase_rnext_.data(), 1);

        // Exact monotonic-run profile sampling in scalar path coordinate s
        sample_monotonic_run_profiles(
            N,
            [&](size_t k) { return phase_s_[k]; },
            [&](size_t k) -> const SectionLimits& { return phase_lims_[k]; },
            [&](size_t k) -> const WaypointBounds& { return phase_bounds_[k]; });

        auto run_scalar_dp = [&](bool local, double rad) -> bool {
            set_rest_ends_1d(S);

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
                        const double v_run_prev = reachable_speed(phase_rprev_[k], b.v_max, lp.a_max, lp.j_max);
                        const double v_run_next = reachable_speed(phase_rnext_[k], b.v_max, -ln.a_min, ln.j_max);
                        const double vr = std::min(v_run_prev, v_run_next);
                        run_accel_dir = (v_run_prev < v_run_next - v_tol) ? 1 : ((v_run_next < v_run_prev - v_tol) ? -1 : 0);
                        push_unique(v_cands, n_vc, 6, 0.5 * vr, v_tol);
                        push_unique(v_cands, n_vc, 6, vr, v_tol);
                        push_unique(v_cands, n_vc, 6, b.v_max * (1.0 - kLimitMargin), v_tol);
                    } else if (ds_l <= 0.0 && ds_r <= 0.0) {
                        const double v_run_prev = -reachable_speed(phase_rprev_[k], -b.v_min, -lp.a_min, lp.j_max);
                        const double v_run_next = -reachable_speed(phase_rnext_[k], -b.v_min, ln.a_max, ln.j_max);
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
                            const double lb = lower_bound_1d(ds, dp_v_[k * kMaxStates1D + i], dp_a_[k * kMaxStates1D + i],
                                                             dp_v_[(k + 1) * kMaxStates1D + j], dp_a_[(k + 1) * kMaxStates1D + j], lim);
                            if (lb + nd >= best) continue;
                        }
                        if (!compute_block(0.0, dp_v_[k * kMaxStates1D + i], dp_a_[k * kMaxStates1D + i],
                                           ds, dp_v_[(k + 1) * kMaxStates1D + j], dp_a_[(k + 1) * kMaxStates1D + j], lim, scratch_block_)) {
                            continue;
                        }
                        const LightBlock blk = LightBlock::from_block(scratch_block_);
                        const double c = next_unblocked_with_list(blk.t_min, blk, nullptr, 0);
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
            phase_sv_[0] = 0.0; phase_sa_[0] = 0.0;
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
            for (size_t d = 0; d < num_dofs_; ++d) {
                double v = phase_sv_[k] * phase_u_[d];
                double a = phase_sa_[k] * phase_u_[d];
                project_state(v, a, bnd_at(k, d));
                next_.v[k * num_dofs_ + d] = v;
                next_.a[k * num_dofs_ + d] = a;
            }
        }
        for (size_t d = 0; d < num_dofs_; ++d) {
            next_.v[d] = 0.0;
            next_.a[d] = 0.0;
            next_.v[S * num_dofs_ + d] = 0.0;
            next_.a[S * num_dofs_ + d] = 0.0;
        }
        double total = 0.0;
        for (size_t k = 0; k < S; ++k) {
            for (size_t d = 0; d < num_dofs_; ++d) {
                if (!compute_block_1d(k, d, next_.v[k * num_dofs_ + d], next_.a[k * num_dofs_ + d],
                                      next_.v[(k + 1) * num_dofs_ + d], next_.a[(k + 1) * num_dofs_ + d],
                                      next_.blocks[k * num_dofs_ + d])) {
                    return false;
                }
            }
            const double tk = synchronize_section_exact(&next_.blocks[k * num_dofs_]);
            next_.t_sync[k] = tk;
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
        for (size_t d = 0; d < num_dofs_; ++d) {
            jv(0, 0, d) = 0.0;
            ja(0, 0, d) = 0.0;
            jv(S, 0, d) = 0.0;
            ja(S, 0, d) = 0.0;
        }

        auto solve_spl_for_scale = [&](double gamma, std::vector<double>& out_v, std::vector<double>& out_a) {
            for (size_t k = 0; k < S; ++k) {
                seed_h_[k] = std::max(1e-5, gamma * cur_.t_sync[k]);
            }
            double m0 = 0.0, mS = 0.0;
            for (size_t d = 0; d < num_dofs_; ++d) {
                solve_subchain_c2_spline_dof(0, S, d, seed_h_.data(), out_v.data(), out_a.data(), m0, mS);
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
                for (size_t d = 0; d < num_dofs_; ++d) {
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
                        for (size_t d = 0; d < num_dofs_; ++d) {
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

            for (size_t d = 0; d < num_dofs_; ++d) {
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
            const size_t E = num_dofs_;
            for (size_t ei = 0; ei < E; ++ei) {
                dof_order_[ei] = ei;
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
                    if (has_best && next_d > best_d + kDurTieTol * std::max({1.0, best_d, next_d})) {
                        continue;
                    }
                    bool pruned = false;
                    if (has_best && !(i == 0 && j == 0)) {
                        for (size_t ei = 0; ei < E; ++ei) {
                            const size_t d = dof_order_[ei];
                            const double dp = pos_at(k + 1, d) - pos_at(k, d);
                            const double lb_d = lower_bound_1d(dp, jv(k, i, d), ja(k, i, d), jv(k + 1, j, d), ja(k + 1, j, d), lim_at(k, d));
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
                    double t_max = 0.0;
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

                    const double c_dur = synchronize_section_exact(j_blocks_tmp_.data());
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
        for (size_t d = 0; d < num_dofs_; ++d) {
            next_.v[d] = 0.0;
            next_.a[d] = 0.0;
            next_.v[S * num_dofs_ + d] = 0.0;
            next_.a[S * num_dofs_ + d] = 0.0;
        }
        for (size_t k = 0; k < S; ++k) {
            const size_t j = dp_next_[k * kMaxStates1D + dp_path_[k]];
            dp_path_[k + 1] = j;
            if (k + 1 <= N) {
                if (j != 0) {
                    moved = true;
                }
                for (size_t d = 0; d < num_dofs_; ++d) {
                    next_.v[(k + 1) * num_dofs_ + d] = jv(k + 1, j, d);
                    next_.a[(k + 1) * num_dofs_ + d] = ja(k + 1, j, d);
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
                for (size_t d = 0; d < num_dofs_; ++d) {
                    next_.blocks[k * num_dofs_ + d] = blk_at(k, d);
                }
                next_.t_sync[k] = cur_.t_sync[k];
                verified_dur += cur_.t_sync[k];
                continue;
            }
            for (size_t d = 0; d < num_dofs_; ++d) {
                if (!compute_block_1d(k, d, next_.v[k * num_dofs_ + d], next_.a[k * num_dofs_ + d],
                                      next_.v[(k + 1) * num_dofs_ + d], next_.a[(k + 1) * num_dofs_ + d],
                                      next_.blocks[k * num_dofs_ + d])) {
                    return false;
                }
            }
            const double tk = synchronize_section_exact(&next_.blocks[k * num_dofs_]);
            // On dense paths, do not accept one much slower section in exchange for faster ones elsewhere
            if (N >= 16 && cur_.t_sync[k] > 1e-6 && tk > std::max(2.0 * cur_.t_sync[k], 0.02)) {
                return false;
            }
            if (!has_blocked_jump(k)) {
                double cand_t_floor = 0.0;
                for (size_t d = 0; d < num_dofs_; ++d) {
                    cand_t_floor = std::max(cand_t_floor, next_.blocks[k * num_dofs_ + d].t_min);
                }
                if (cand_t_floor > 1e-6 && tk > std::max(1.5 * cand_t_floor, cand_t_floor + 0.015)) {
                    return false;
                }
            }
            next_.t_sync[k] = tk;
            verified_dur += tk;
        }
        if (std::isfinite(verified_dur) && verified_dur < total_dur) {
            for (size_t k = 1; k <= N; ++k) {
                for (size_t d = 0; d < num_dofs_; ++d) {
                    cv(k, d) = next_.v[k * num_dofs_ + d];
                    ca(k, d) = next_.a[k * num_dofs_ + d];
                }
            }
            cur_.blocks = next_.blocks;
            cur_.t_sync = next_.t_sync;
            total_dur = verified_dur;
            return true;
        }
        return false;
    }

    void smooth_slack_axes(size_t N) {
        const size_t max_passes = (num_dofs_ > 1) ? 1 + std::min<size_t>(smoothing_steps_ / 8, 8) : 0;
        for (size_t pass = 0; pass < max_passes; ++pass) {
            bool any_changed = false;
            for (size_t k = 1; k <= N; ++k) {
                const double tl = cur_.t_sync[k - 1];
                const double tr = cur_.t_sync[k];
                if (tl <= 1e-9 || tr <= 1e-9) {
                    continue;
                }
                const double t_sum = tl + tr;
                const double tol_l = 1e-6 * std::max(1.0, tl);
                const double tol_r = 1e-6 * std::max(1.0, tr);

                for (size_t d = 0; d < num_dofs_; ++d) {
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

                    const double p_prev = pos_at(k - 1, d);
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
                    const size_t n_try = (pass > 0 || smoothing_steps_ > 0) ? 2 : 1;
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

    static inline double eval_profile_pos(const Profile& p, double td) {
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
        double dot = 0.0;
        for (size_t d = 0; d < num_dofs_; ++d) {
            const double p_start = pos_at(k, d);
            const double p_end = pos_at(k + 1, d);
            const double p_val = eval_profile_pos(prof_at(k, d), t_loc);
            dev_eval_p_[d] = p_val - p_start;
            dot += (p_val - p_start) * (p_end - p_start);
        }
        const double alpha = (seg_norm2 > 1e-24) ? std::clamp(dot / seg_norm2, 0.0, 1.0) : 0.0;
        double dist2 = 0.0;
        for (size_t d = 0; d < num_dofs_; ++d) {
            const double p_start = pos_at(k, d);
            const double p_end = pos_at(k + 1, d);
            const double diff = dev_eval_p_[d] - alpha * (p_end - p_start);
            dist2 += diff * diff;
        }
        return std::sqrt(dist2);
    }

    double eval_section_max_deviation(size_t k, double t_sec) {
        if (t_sec <= 0.0) {
            return 0.0;
        }
        double seg_norm2 = 0.0, max_dev = 0.0;
        for (size_t d = 0; d < num_dofs_; ++d) {
            const double p_start = pos_at(k, d), p_end = pos_at(k + 1, d);
            seg_norm2 += (p_end - p_start) * (p_end - p_start);
            // The samples below might miss a short overshoot at the ends of the section
            const Bound ext = prof_at(k, d).get_position_extrema();
            max_dev = std::max({max_dev, std::min(p_start, p_end) - ext.min, ext.max - std::max(p_start, p_end)});
        }

        dev_times_.clear();
        // Uniform samples and the turning points of all joints, which the uniform ones can miss. The
        // largest sample is refined with a golden-section search below.
        constexpr size_t kUniform = 24;
        for (size_t s = 0; s <= kUniform; ++s) {
            dev_times_.push_back(t_sec * (static_cast<double>(s) / static_cast<double>(kUniform)));
        }
        for (size_t d = 0; d < num_dofs_; ++d) {
            const Profile& p = prof_at(k, d);
            for (size_t m = 0; m < 7; ++m) {
                const double ts = p.t_sum[m];
                if (ts > 0.0 && ts < t_sec) {
                    dev_times_.push_back(ts);
                }
                // Turning points, since the uniform samples might miss a short overshoot at a waypoint
                const double v = p.v[m], a = p.a[m], j = p.j[m];
                const double disc = a * a - 2.0 * j * v;
                if (disc < 0.0) {
                    continue;
                }
                const double q = -(a + std::copysign(std::sqrt(disc), a));
                for (const double dt : {(j != 0.0) ? q / j : -1.0, (q != 0.0) ? 2.0 * v / q : -1.0}) {
                    const double tt = ts - p.t[m] + dt;
                    if (dt > 0.0 && dt < p.t[m] && tt < t_sec) {
                        dev_times_.push_back(tt);
                    }
                }
            }
        }
        std::sort(dev_times_.begin(), dev_times_.end());

        const size_t nt = dev_times_.size();
        dev_vals_.resize(nt);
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

    //! Profile of a block with the given duration, if it is one of the extremal ones
    static const Profile* find_profile(const Block& b, double t, double tol) {
        if (std::abs(t - b.t_min) <= tol) {
            return &b.p_min;
        }
        if (b.a && std::abs(t - b.a->right) <= tol) {
            return &b.a->profile;
        }
        if (b.b && std::abs(t - b.b->right) <= tol) {
            return &b.b->profile;
        }
        return nullptr;
    }

    //! Realize one DoF of a section with the phase durations of another profile and the given control
    bool realize_with_timing(size_t k, size_t d, const Profile& timing, double jf) {
        const auto& lim = lim_at(k, d);
        Profile p;
        p.set_boundary(pos_at(k, d), cv(k, d), ca(k, d), pos_at(k + 1, d), cv(k + 1, d), ca(k + 1, d));
        p.t = timing.t;
        const double tf = timing.t_sum.back();
        const bool ok = (timing.control_signs == Profile::ControlSigns::UDDU)
            ? p.check_with_timing<Profile::ControlSigns::UDDU, Profile::ReachedLimits::NONE>(tf, jf, lim.v_max, lim.v_min, lim.a_max, lim.a_min, lim.j_max)
            : p.check_with_timing<Profile::ControlSigns::UDUD, Profile::ReachedLimits::NONE>(tf, jf, lim.v_max, lim.v_min, lim.a_max, lim.a_min, lim.j_max);
        if (ok) {
            prof_at(k, d) = p;
        }
        return ok;
    }

    //! Realize a section in which all DoFs move proportionally to each other, so that its path is a straight line
    bool try_realize_phase_section(size_t k, double& t_sec) {
        auto get_val = [&](size_t d, int kind) -> double {
            switch (kind) {
                case 0: return pos_at(k + 1, d) - pos_at(k, d);
                case 1: return cv(k, d);
                case 2: return ca(k, d);
                case 3: return cv(k + 1, d);
                default: return ca(k + 1, d);
            }
        };

        size_t scale_dof = 0;
        int scale_kind = 0;
        for (size_t d = 0; d < num_dofs_; ++d) {
            for (int kind = 0; kind < 5; ++kind) {
                if (std::abs(get_val(d, kind)) > std::abs(get_val(scale_dof, scale_kind))) {
                    scale_dof = d;
                    scale_kind = kind;
                }
            }
        }
        const double scale = get_val(scale_dof, scale_kind);
        if (std::abs(scale) <= kEps) {
            return false;
        }
        for (int kind = 0; kind < 5; ++kind) {
            const double ratio = get_val(scale_dof, kind) / scale;
            for (size_t d = 0; d < num_dofs_; ++d) {
                const double val = get_val(d, kind);
                if (std::abs(val - ratio * get_val(d, scale_kind)) > 1e-11 * std::max(1.0, std::abs(val))) {
                    return false;
                }
            }
        }

        // Scale the profile of the limiting DoF
        for (size_t ld = 0; ld < num_dofs_; ++ld) {
            const Profile* prof = find_profile(sec_full_blocks_[ld], t_sec, 16.0 * kEps * std::max(1.0, t_sec));
            if (!prof) {
                continue;
            }
            const double scale_lim = get_val(ld, scale_kind);
            const double ctrl_lim = (prof->direction == Profile::Direction::UP) ? lim_at(k, ld).j_max : -lim_at(k, ld).j_max;
            bool ok = std::abs(scale_lim) > kEps;
            for (size_t d = 0; ok && d < num_dofs_; ++d) {
                ok = d == ld || realize_with_timing(k, d, *prof, ctrl_lim * get_val(d, scale_kind) / scale_lim);
            }
            if (ok) {
                prof_at(k, ld) = *prof;
                return true;
            }
            break;
        }

        // Otherwise, solve for the scalar motion along the line
        double norm2 = 0.0;
        for (size_t d = 0; d < num_dofs_; ++d) {
            norm2 += get_val(d, scale_kind) * get_val(d, scale_kind);
        }
        for (size_t d = 0; d < num_dofs_; ++d) {
            phase_sec_u_[d] = get_val(d, scale_kind) / std::sqrt(norm2);
        }
        double ds = 0.0, sv0 = 0.0, sa0 = 0.0, sv1 = 0.0, sa1 = 0.0;
        for (size_t d = 0; d < num_dofs_; ++d) {
            const double u = phase_sec_u_[d];
            ds += get_val(d, 0) * u;
            sv0 += get_val(d, 1) * u;
            sa0 += get_val(d, 2) * u;
            sv1 += get_val(d, 3) * u;
            sa1 += get_val(d, 4) * u;
        }
        const SectionLimits sl = path_limits(k, phase_sec_u_);

        Profile sp;
        sp.set_boundary(0.0, sv0, sa0, ds, sv1, sa1);
        double t_use = t_sec;
        const auto solve_step2 = [&](double t) {
            PositionThirdOrderStep2 step2 {t, 0.0, sv0, sa0, ds, sv1, sa1, sl.v_max, sl.v_min, sl.a_max, sl.a_min, sl.j_max};
            return step2.get_profile(sp);
        };
        bool got_sp = solve_step2(t_use);

        if (!got_sp) {
            Block blk_s;
            if (compute_block(0.0, sv0, sa0, ds, sv1, sa1, sl, blk_s)) {
                t_use = next_unblocked_with_list(std::max(t_sec, blk_s.t_min), LightBlock::from_block(blk_s), nullptr, 0);
                const Profile* prof = find_profile(blk_s, t_use, 16.0 * kEps * std::max(1.0, t_use));
                if (prof) {
                    sp = *prof;
                    got_sp = true;
                } else {
                    sp.set_boundary(0.0, sv0, sa0, ds, sv1, sa1);
                    got_sp = solve_step2(t_use);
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

        for (size_t d = 0; d < num_dofs_; ++d) {
            if (!realize_with_timing(k, d, sp, s_jf * phase_sec_u_[d])) {
                return false;
            }
        }
        t_sec = t_use;
        cur_.t_sync[k] = t_use;
        return true;
    }

    double realize_single_section(size_t k) {
        const double t_sec = realize_exact_section(k);
        if (use_joint_profiles_ && (t_sec < 0.0 || t_sec > joint_h_[k] * (1.0 + 1e-9)) && realize_joint_section(k)) {
            return cur_.t_sync[k];
        }
        return t_sec;
    }

    //! Use the profiles of the joint optimizer. They are feasible for its states even if the exact profiles of the DoFs
    //! have no common duration due to numerical issues, e.g. because of blocked intervals next to the minimum duration.
    bool realize_joint_section(size_t k) {
        const size_t D = num_dofs_;
        for (size_t d = 0; d < num_dofs_; ++d) {
            for (size_t i : {k * D + d, (k + 1) * D + d}) {
                if (cur_.v[i] != joint_v_[i] || cur_.a[i] != joint_a_[i]) {
                    return false;
                }
            }
        }
        const double h = joint_h_[k];
        for (size_t d = 0; d < D; ++d) {
            const auto& lim = lim_at(k, d);
            const double p0 = pos_at(k, d);
            const double p1 = pos_at(k + 1, d);
            double jerk[7];
            const int pieces = ipm_.section_jerks(k, d, p1 - p0, cv(k, d), ca(k, d), cv(k + 1, d), ca(k + 1, d), h, jerk);
            if (pieces == 0) {
                return false;
            }
            Profile& p = joint_profiles_[d];
            p.set_boundary(p0, cv(k, d), ca(k, d), p1, cv(k + 1, d), ca(k + 1, d));
            for (int i = 0; i < 7; ++i) {
                p.t[i] = (i < pieces) ? h / pieces : 0.0;
                p.t_sum[i] = (i + 1 < pieces) ? (i + 1) * (h / pieces) : h;
                p.j[i] = (i < pieces) ? std::clamp(jerk[i], -lim.j_max, lim.j_max) : 0.0;
                std::tie(p.p[i + 1], p.v[i + 1], p.a[i + 1]) = integrate(p.t[i], p.p[i], p.v[i], p.a[i], p.j[i]);
            }
            const double tol = 1e-9;
            const double v_tol = tol * (lim.v_max - lim.v_min), a_tol = tol * (lim.a_max - lim.a_min);
            for (int i = 0; i < pieces; ++i) {
                double v_ext = p.v[i + 1];
                if (p.a[i] * p.a[i + 1] < 0.0) {
                    v_ext = p.v[i] - 0.5 * p.a[i] * p.a[i] / p.j[i];
                }
                if (std::abs(jerk[i]) > lim.j_max * (1.0 + tol)
                    || p.a[i + 1] > lim.a_max + a_tol || p.a[i + 1] < lim.a_min - a_tol
                    || p.v[i + 1] > lim.v_max + v_tol || p.v[i + 1] < lim.v_min - v_tol
                    || v_ext > lim.v_max + v_tol || v_ext < lim.v_min - v_tol) {
                    return false;
                }
            }
            if (!(std::abs(p.p[7] - p1) <= tol * std::max(1.0, std::abs(p1 - p0)) && std::abs(p.v[7] - p.vf) <= v_tol && std::abs(p.a[7] - p.af) <= a_tol)
                || !check_profile_pos_limits(p, lim)) {
                return false;
            }
        }
        for (size_t d = 0; d < num_dofs_; ++d) {
            prof_at(k, d) = joint_profiles_[d];
        }
        cur_.t_sync[k] = h;
        return true;
    }

    double realize_exact_section(size_t k) {
        const double t_sync = cur_.t_sync[k];
        for (size_t d = 0; d < num_dofs_; ++d) {
            if (!compute_block(pos_at(k, d), cv(k, d), ca(k, d), pos_at(k + 1, d), cv(k + 1, d), ca(k + 1, d), lim_at(k, d), sec_full_blocks_[d])) {
                return -1.0;
            }
        }

        double t_phase = t_sync;
        if (force_phase_sec_[k] != 0 && num_dofs_ > 1 && try_realize_phase_section(k, t_phase)) {
            return t_phase;
        }

        double t_try = t_sync;
        for (int retry = 0; retry < 18; ++retry) {
            bool all_ok = true;
            double t_bump = kInf;
            for (size_t d = 0; d < num_dofs_; ++d) {
                const Block& blk = sec_full_blocks_[d];
                Profile& p = prof_at(k, d);
                if (const Profile* prof = find_profile(blk, t_try, 16.0 * kEps * std::max(1.0, t_try))) {
                    p = *prof;
                    continue;
                }

                const double p0 = pos_at(k, d);
                const double p1 = pos_at(k + 1, d);
                const double v0 = cv(k, d);
                const double a0 = ca(k, d);
                const double v1 = cv(k + 1, d);
                const double a1 = ca(k + 1, d);
                const auto& lim = lim_at(k, d);
                if (p0 == p1 && v0 == 0.0 && a0 == 0.0 && v1 == 0.0 && a1 == 0.0) {
                    fill_rest_profile(p, p0, t_try);
                    continue;
                }

                p.set_boundary(p0, v0, a0, p1, v1, a1);
                PositionThirdOrderStep2 step2 {t_try, p0, v0, a0, p1, v1, a1, lim.v_max, lim.v_min, lim.a_max, lim.a_min, lim.j_max};
                if (step2.get_profile(p)) {
                    continue;
                }
                if (const Profile* prof = find_profile(blk, t_try, 1e-9 * std::max(1.0, t_try))) {
                    p = *prof;
                    continue;
                }
                all_ok = false;
                const double t_next = t_try + kEps * std::max(1.0, t_try);
                if (blk.a && blk.a->right > t_next) {
                    t_bump = std::min(t_bump, blk.a->right);
                } else if (blk.b && blk.b->right > t_next) {
                    t_bump = std::min(t_bump, blk.b->right);
                }
            }
            if (all_ok) {
                cur_.t_sync[k] = t_try;
                return t_try;
            }
            if (t_bump > kMaxValidDuration) {
                // Step 2 failed for numerical reasons, and no blocked interval tells where the next
                // feasible duration is. Try longer durations, with growing relative steps.
                static constexpr std::array<double, 12> kNudge {1e-6, 1e-4, 1e-3, 1e-2, 0.05, 0.15, 0.35, 0.75, 1.5, 3.0, 6.0, 12.0};
                t_bump = t_try * (1.0 + kNudge[std::min(retry, 11)]) + 1e-9;
            }
            t_try = synchronize_section_exact(&cur_.blocks[k * num_dofs_], t_bump);
            if (t_try > kMaxValidDuration) {
                break;
            }
        }
        return -1.0;
    }

    //! Rest at the given position for the duration t
    static void fill_rest_profile(Profile& p, double pos, double t) {
        p.t = {0.0, 0.0, 0.0, t, 0.0, 0.0, 0.0};
        p.t_sum = {0.0, 0.0, 0.0, t, t, t, t};
        p.j.fill(0.0);
        p.p.fill(pos);
        p.v.fill(0.0);
        p.a.fill(0.0);
        p.pf = pos;
        p.vf = 0.0;
        p.af = 0.0;
    }

    bool realize_trajectory(size_t S, double& out_total_dur, size_t& fail_sec) {
        double t_cum = 0.0;
        for (size_t k = 0; k < S; ++k) {
            const double t_sec = realize_single_section(k);
            if (t_sec < 0.0) {
                fail_sec = k;
                return false;
            }
            t_cum += t_sec;
            out_cum_times_[k] = t_cum;
        }
        out_total_dur = t_cum;
        return true;
    }

    bool recompute_section_range(size_t k_lo, size_t k_hi) {
        for (size_t k = k_lo; k < k_hi; ++k) {
            for (size_t d = 0; d < num_dofs_; ++d) {
                if (!compute_block_1d(k, d, cv(k, d), ca(k, d), cv(k + 1, d), ca(k + 1, d), blk_at(k, d), false)) {
                    return false;
                }
            }
            cur_.t_sync[k] = synchronize_section_from_incumbent(k);
        }
        return true;
    }

    //! Remember the states at both ends of section k for scale_section_states()
    void save_section_states(size_t k) {
        for (size_t d = 0; d < num_dofs_; ++d) {
            sv_l_[d] = cv(k, d);
            sa_l_[d] = ca(k, d);
            sv_r_[d] = cv(k + 1, d);
            sa_r_[d] = ca(k + 1, d);
        }
    }

    //! Remember the states, blocks, durations and profiles of the sections k_lo..k_hi-1 for restore_sections()
    void save_sections(size_t k_lo, size_t k_hi) {
        const auto copy = [](const auto& from, auto& to, size_t first, size_t last) {
            to.assign(from.begin() + static_cast<std::ptrdiff_t>(first), from.begin() + static_cast<std::ptrdiff_t>(last));
        };
        const size_t D = num_dofs_;
        copy(cur_.v, saved_.v, k_lo * D, (k_hi + 1) * D);
        copy(cur_.a, saved_.a, k_lo * D, (k_hi + 1) * D);
        copy(cur_.blocks, saved_.blocks, k_lo * D, k_hi * D);
        copy(cur_.t_sync, saved_.t_sync, k_lo, k_hi);
        copy(out_profiles_, saved_profiles_, k_lo * D, k_hi * D);
    }

    void restore_sections(size_t k_lo) {
        const auto copy = [](const auto& from, auto& to, size_t first) {
            std::copy(from.begin(), from.end(), to.begin() + static_cast<std::ptrdiff_t>(first));
        };
        copy(saved_.v, cur_.v, k_lo * num_dofs_);
        copy(saved_.a, cur_.a, k_lo * num_dofs_);
        copy(saved_.blocks, cur_.blocks, k_lo * num_dofs_);
        copy(saved_.t_sync, cur_.t_sync, k_lo);
        copy(saved_profiles_, out_profiles_, k_lo * num_dofs_);
    }

    //! Slow down the saved states at the internal waypoints of section k, and update the adjacent sections
    bool scale_section_states(size_t k, size_t N, double gamma) {
        const auto scale = [&](size_t wk, const std::vector<double>& saved_v, const std::vector<double>& saved_a) {
            if (wk < 1 || wk > N) {
                return;
            }
            for (size_t d = 0; d < num_dofs_; ++d) {
                double v = gamma * saved_v[d];
                double a = gamma * gamma * saved_a[d];
                project_state(v, a, bnd_at(wk, d));
                cv(wk, d) = v;
                ca(wk, d) = a;
            }
        };
        scale(k, sv_l_, sa_l_);
        scale(k + 1, sv_r_, sa_r_);
        return recompute_section_range((k > 0) ? (k - 1) : 0, std::min(N + 1, k + 2));
    }

    //! Bisect and apply the largest scale in [lo, 1] that passes the test, given that lo does
    template <typename Test>
    static void apply_largest_scale(double lo, int iterations, Test&& test) {
        double hi = 1.0;
        for (int i = 0; i < iterations; ++i) {
            const double mid = 0.5 * (lo + hi);
            (test(mid) ? lo : hi) = mid;
        }
        test(lo);
    }

    template <typename SectionOkFn>
    bool cleanup_reversals_and_blocked_jumps(size_t N, double& final_dur, SectionOkFn&& section_ok) {
        const size_t S = N + 1;
        size_t fail_sec = 0;
        for (int clean_pass = 0; N > 0 && clean_pass < 6; ++clean_pass) {
            bool any_cleaned = false;
            for (size_t k = S; k-- > 0;) {
                const bool is_rev = has_smooth_section_reversal(k, S, cur_.t_sync[k]);
                if (!is_rev && !has_blocked_jump(k)) {
                    continue;
                }
                const size_t k_lo = (k > 0) ? (k - 1) : 0;
                const size_t k_hi = std::min(S, k + 2);
                double old_span = 0.0;
                for (size_t j = k_lo; j < k_hi; ++j) {
                    old_span += cur_.t_sync[j];
                }
                save_section_states(k);
                save_sections(k_lo, k_hi);
                const auto test_gamma = [&](double gamma) -> bool {
                    if (!scale_section_states(k, N, gamma)) {
                        return false;
                    }
                    double new_span = 0.0;
                    for (size_t j = k_lo; j < k_hi; ++j) {
                        const double tj = realize_single_section(j);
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
                    // Removing a slowdown must not cost much time, removing a reversal may
                    return is_rev || (new_span <= old_span + 0.05);
                };
                if (test_gamma(0.0)) {
                    apply_largest_scale(0.0, 8, test_gamma);
                    any_cleaned = true;
                } else {
                    // Solving the sections again could give other durations than the ones in out_cum_times_
                    restore_sections(k_lo);
                }
            }
            if (!any_cleaned) {
                break;
            }
            if (!realize_trajectory(S, final_dur, fail_sec)) {
                return false;
            }
        }
        return true;
    }

    //! Verify and enforce positional and path-deviation constraints on the realized trajectory.
    bool enforce_path_and_position_constraints(size_t N, double& final_dur) {
        const size_t S = N + 1;
        size_t fail_sec = 0;

        const auto section_ok_base = [&](size_t k, double t_sec) -> bool {
            if (has_pos_limits_) {
                for (size_t d = 0; d < num_dofs_; ++d) {
                    if (!check_profile_pos_limits(prof_at(k, d), lim_at(k, d))) {
                        return false;
                    }
                }
            }
            return !has_path_dev_limit_ || eval_section_max_deviation(k, t_sec) <= dev_lim_ + 1e-6 * std::max(1.0, dev_lim_);
        };

        const auto section_ok_full = [&](size_t k, double t_sec) -> bool {
            return section_ok_base(k, t_sec) && !has_smooth_section_reversal(k, S, t_sec);
        };

        bool base_compliant = true;
        bool full_compliant = true;
        for (size_t k = 0; k < S && base_compliant; ++k) {
            base_compliant = section_ok_base(k, cur_.t_sync[k]);
            full_compliant = full_compliant && base_compliant && !has_smooth_section_reversal(k, S, cur_.t_sync[k]);
        }
        if (full_compliant) {
            return cleanup_reversals_and_blocked_jumps(N, final_dur, section_ok_base);
        }

        if (!base_compliant && N > 0 && has_path_dev_limit_ && num_dofs_ > 1 && detect_collinearity(S)) {
            double col_dp_dur = kInf;
            if (solve_collinear_phase_dp(N, col_dp_dur)) {
                std::swap(cur_, next_);
                std::fill_n(force_phase_sec_.begin(), S, static_cast<uint8_t>(1));
                bool col_ok = realize_trajectory(S, final_dur, fail_sec);
                for (size_t k = 0; k < S && col_ok; ++k) {
                    col_ok = section_ok_full(k, cur_.t_sync[k]);
                }
                if (col_ok) {
                    return true;
                }
                std::swap(cur_, next_);
                reset_phase_sections();
                recompute_section_range(0, S);
                realize_trajectory(S, final_dur, fail_sec);
            }
        }

        for (int pass = 0; pass < 12; ++pass) {
            bool any_viol = false;
            for (size_t idx = 0; idx < S; ++idx) {
                const size_t k = (pass & 1) ? (S - 1 - idx) : idx;
                if (section_ok_full(k, cur_.t_sync[k])) {
                    continue;
                }
                any_viol = true;

                if (has_path_dev_limit_ && !force_phase_sec_[k] && !section_ok_base(k, cur_.t_sync[k])) {
                    force_phase_sec_[k] = 1;
                    const double t_new = realize_single_section(k);
                    if (t_new >= 0.0 && section_ok_full(k, t_new)) {
                        continue;
                    }
                }
                if (N == 0) {
                    continue;
                }

                save_section_states(k);
                const auto test_gamma = [&](double gamma) -> bool {
                    if (!scale_section_states(k, N, gamma)) {
                        return false;
                    }
                    const double t_k = realize_single_section(k);
                    return t_k >= 0.0 && section_ok_full(k, t_k);
                };

                bool found = test_gamma(0.0);
                double feasible_scale = 0.0;
                if (!found && has_path_dev_limit_ && !force_phase_sec_[k]) {
                    force_phase_sec_[k] = 1;
                    found = test_gamma(0.0);
                }
                for (double gamma : {0.25, 0.5, 0.75, 1.0}) {
                    if (found) {
                        break;
                    }
                    found = test_gamma(gamma);
                    feasible_scale = gamma;
                }
                if (found) {
                    apply_largest_scale(feasible_scale, 10, test_gamma);
                } else {
                    test_gamma(0.0);
                }
                if (k > 0) {
                    realize_single_section(k - 1);
                }
                if (k + 1 < S) {
                    realize_single_section(k + 1);
                }
            }

            if (!realize_trajectory(S, final_dur, fail_sec)) {
                return false;
            }
            if (!any_viol) {
                return cleanup_reversals_and_blocked_jumps(N, final_dur, section_ok_base);
            }
        }

        // Stop at the waypoints of the remaining violations if the bisection passes did not fully propagate
        for (size_t iter = 0; iter < S + 2; ++iter) {
            bool any_viol = false;
            bool any_changed = false;
            for (size_t k = 0; k < S; ++k) {
                if (section_ok_full(k, cur_.t_sync[k])) {
                    continue;
                }
                any_viol = true;
                if (has_path_dev_limit_ && !force_phase_sec_[k] && !section_ok_base(k, cur_.t_sync[k])) {
                    force_phase_sec_[k] = 1;
                    any_changed = true;
                }
                any_changed |= stop_at_section_ends(k, N);
                const size_t k_lo = (k > 0) ? (k - 1) : 0;
                const size_t k_hi = std::min(S, k + 2);
                if (!recompute_section_range(k_lo, k_hi)) {
                    return false;
                }
                for (size_t j = k_lo; j < k_hi; ++j) {
                    realize_single_section(j);
                }
            }
            if (!any_viol) {
                return cleanup_reversals_and_blocked_jumps(N, final_dur, section_ok_base);
            }
            if (!realize_trajectory(S, final_dur, fail_sec)) {
                return false;
            }
            if (!any_changed) {
                break;
            }
        }

        for (size_t k = 0; k < S; ++k) {
            if (!section_ok_base(k, cur_.t_sync[k])) {
                return false;
            }
        }
        return cleanup_reversals_and_blocked_jumps(N, final_dur, section_ok_base);
    }

    //! Realize only straight lines in all sections if the path must not deviate at all
    void reset_phase_sections() {
        std::fill(force_phase_sec_.begin(), force_phase_sec_.end(), static_cast<uint8_t>(dev_lim_ == 0.0));
    }

    //! Set the states at both ends of a section to rest. Returns whether a state has changed.
    bool stop_at_section_ends(size_t k, size_t N) {
        bool changed = false;
        for (size_t wk : {k, k + 1}) {
            for (size_t d = 0; wk >= 1 && wk <= N && d < num_dofs_; ++d) {
                changed |= cv(wk, d) != 0.0 || ca(wk, d) != 0.0;
                cv(wk, d) = 0.0;
                ca(wk, d) = 0.0;
            }
        }
        return changed;
    }

    //! Merge runs of waypoints within the tolerance. Returns the kept waypoint of each run, and stores the sections between
    //! the runs. The first and last waypoint are always kept, a single one is left if all are the same.
    static std::vector<size_t> merge_duplicates(const WaypointsProblem& problem, std::vector<size_t>& sections) {
        const size_t D = problem.num_dofs, last = problem.positions.size() / D - 1;
        const double tol = std::min(problem.duplicate_tolerance, problem.max_path_deviation);
        const auto within = [&](size_t i, size_t j, double max_distance) {
            for (size_t d = 0; d < D; ++d) {
                if (std::abs(problem.positions[j * D + d] - problem.positions[i * D + d]) > max_distance) {
                    return false;
                }
            }
            return true;
        };

        // All waypoints of a run are close to its first one, so that slow motions are not merged step by step
        std::vector<size_t> kept {0};
        for (size_t i = 1; i < last; ++i) {
            if (!within(kept.back(), i, tol)) {
                kept.push_back(i);
            }
        }
        if (kept.size() == 1 && within(0, last, 0.0)) {
            return kept;
        }
        // The last waypoint replaces the runs which are completely close to it
        size_t last_run = last;
        while (kept.size() > 1) {
            bool close = true;
            for (size_t i = kept.back(); i < last_run && close; ++i) {
                close = within(i, last, tol);
            }
            if (!close) {
                break;
            }
            last_run = kept.back();
            kept.pop_back();
        }
        for (size_t m = 1; m < kept.size(); ++m) {
            sections.push_back(kept[m] - 1);
        }
        sections.push_back(last_run - 1);
        kept.push_back(last);
        return kept;
    }

    //! Admissible velocities and accelerations at the internal waypoints
    void compute_waypoint_bounds(size_t N, const WaypointsProblem& problem, const size_t* sections) {
        const size_t D = num_dofs_;
        for (size_t k = 1; k <= N; ++k) {
            for (size_t d = 0; d < D; ++d) {
                const auto& lp = lim_at(k - 1, d);
                const auto& ln = lim_at(k, d);
                double v_lo = std::max(lp.v_min, ln.v_min), v_hi = std::min(lp.v_max, ln.v_max);
                double a_lo = std::max(lp.a_min, ln.a_min), a_hi = std::min(lp.a_max, ln.a_max);
                // Sections within a run of merged waypoints
                for (size_t i = sections[k - 1] + 1; i < sections[k]; ++i) {
                    const auto& li = problem.limits[i * D + d];
                    v_lo = std::max(v_lo, li.v_min);
                    v_hi = std::min(v_hi, li.v_max);
                    a_lo = std::max(a_lo, li.a_min);
                    a_hi = std::min(a_hi, li.a_max);
                }
                // The speed can be reached from rest and reduced to rest within the position limits
                const double up = lp.p_max - pos_at(k, d), down = pos_at(k, d) - lp.p_min;
                v_hi = std::min({v_hi, std::sqrt(-2.0 * ln.a_min * up), std::sqrt(2.0 * lp.a_max * down)});
                v_lo = std::max({v_lo, -std::sqrt(2.0 * ln.a_max * down), -std::sqrt(-2.0 * lp.a_min * up)});
                // A single DoF without deviation cannot overshoot where it reverses
                if (dev_lim_ == 0.0 && D == 1 && (pos_at(k, d) - pos_at(k - 1, d)) * (pos_at(k + 1, d) - pos_at(k, d)) < 0.0) {
                    v_lo = v_hi = 0.0;
                }
                bnd_at(k, d) = {
                    v_lo, v_hi,
                    a_lo, a_hi,
                    lp.v_min, lp.v_max, lp.j_max,
                    ln.v_min, ln.v_max, ln.j_max
                };
            }
        }
    }

    //! Exact profiles of all sections for the states of the incumbent, within the position and path deviation limits
    bool realize_incumbent(size_t N, double& out_dur, bool& out_pos_ok) {
        const size_t S = N + 1;
        size_t fail_sec = 0;
        out_pos_ok = true;
        bool realized = realize_trajectory(S, out_dur, fail_sec);
        for (size_t i = 0; i < S && !realized; ++i) {
            if (!stop_at_section_ends(fail_sec, N)
                || !recompute_section_range((fail_sec > 0) ? (fail_sec - 1) : 0, std::min(S, fail_sec + 2))) {
                break;
            }
            realized = realize_trajectory(S, out_dur, fail_sec);
        }
        if (!realized) {
            stop_at_all_waypoints();
            if (!recompute_section_range(0, S) || !realize_trajectory(S, out_dur, fail_sec)) {
                return false;
            }
        }
        if (has_pos_limits_ || has_path_dev_limit_) {
            out_pos_ok = enforce_path_and_position_constraints(N, out_dur);
            return out_pos_ok;
        }
        return cleanup_reversals_and_blocked_jumps(N, out_dur, [](size_t, double) { return true; });
    }

    void stop_at_all_waypoints() {
        std::fill(cur_.v.begin(), cur_.v.end(), 0.0);
        std::fill(cur_.a.begin(), cur_.a.end(), 0.0);
    }

    void keep_result(double duration) {
        best_dur_ = duration;
        best_profiles_ = out_profiles_;
        best_cum_times_ = out_cum_times_;
    }

    //! Joint optimization of all waypoint states and section durations, followed by the exact realization. The result is
    //! good if the optimization converged and the realization kept its duration.
    bool run_joint(size_t N, double tie_break, double& out_dur, bool& out_good) {
        const size_t S = N + 1;
        if (!solve_joint_ipm(N, tie_break) || !std::isfinite(evaluate_incumbent_all(S))) {
            return false;
        }
        double planned = 0.0;
        for (size_t k = 0; k < S; ++k) {
            cur_.t_sync[k] = std::min(cur_.t_sync[k], joint_h_[k]);
            planned += cur_.t_sync[k];
        }
        if (smoothing_steps_ > 0) {
            smooth_slack_axes(N);
        }
        joint_v_ = cur_.v;
        joint_a_ = cur_.a;
        bool pos_ok = true;
        reset_phase_sections();
        use_joint_profiles_ = true;
        const bool ok = realize_incumbent(N, out_dur, pos_ok);
        use_joint_profiles_ = false;
        if (!ok) {
            return false;
        }
        for (size_t k = 0; k < S; ++k) {
            if (has_smooth_section_reversal(k, S, cur_.t_sync[k])) {
                return false;
            }
        }
        out_good = joint_converged_ && out_dur <= planned * (1.0 + 1e-3);
        return true;
    }

    //! Joint optimization, returns whether the Bellman search is not needed. If the path takes wide detours between the
    //! waypoints, try to avoid them at a small cost in duration.
    bool optimize_joint(size_t N) {
        // kTieBreak weighs the secondary cost of WaypointsIpm::solve(). The path may be up to 22%
        // longer than the polyline through the waypoints. Otherwise larger weights are tried, which may
        // cost up to 10% in duration. The values are documented in docs/guide/zuegig.md.
        constexpr double kTieBreak = 2e-3, kMaxLengthRatio = 1.22, kMaxDurationRatio = 1.1;
        double duration = kInf;
        bool good = false;
        if (!run_joint(N, kTieBreak, duration, good)) {
            return false;
        }
        keep_result(duration);
        if (path_length_ratio(N + 1) <= kMaxLengthRatio) {
            return good;
        }
        for (double tie_break : {2e-2, 1e-1}) {
            double short_path_duration = kInf;
            bool converged = false;
            if (run_joint(N, tie_break, short_path_duration, converged) && short_path_duration <= kMaxDurationRatio * duration
                && path_length_ratio(N + 1) <= kMaxLengthRatio) {
                keep_result(short_path_duration);
                return true;
            }
        }
        return good;
    }

    //! Coarse-to-fine Bellman search over the waypoint states. Its result is kept if it is shorter than the current one.
    Result search_bellman(size_t N, size_t global_steps, size_t local_steps) {
        const size_t S = N + 1, D = num_dofs_;
        reset_phase_sections();

        // Stage 0: Fast multi-axis seeds, the C2 spline or a third-order profile over the arc length
        build_coupled_kinematic_seed(N);
        cur_.v = seed_v_;
        cur_.a = seed_a_;
        double total_dur = evaluate_incumbent_all(S);
        if (N >= 2) {
            seed_ = cur_;
            build_arc_length_seed(N);
            cur_.v = seed_v_;
            cur_.a = seed_a_;
            const double arc_dur = evaluate_incumbent_all(S);
            if (arc_dur < total_dur) {
                total_dur = arc_dur;
            } else {
                std::swap(cur_, seed_);
            }
        }
        if (!std::isfinite(total_dur)) {
            stop_at_all_waypoints();
            total_dur = evaluate_incumbent_all(S, false);
            if (!std::isfinite(total_dur)) {
                return Result::ErrorExecutionTimeCalculation;
            }
        }
        seed_ = cur_;
        const double seed_dur = total_dur;

        // Stage 0b: Motion along a line with a common profile of all DoFs
        bool on_line = false;
        double line_dur = kInf;
        if (D > 1 && detect_collinearity(S) && solve_collinear_phase_dp(N, line_dur)
            && (dev_lim_ == 0.0 || line_dur <= total_dur + 1e-9 * std::max(1.0, total_dur))) {
            cur_ = next_;
            total_dur = line_dur;
            const auto monotonic = [&](double sign) {
                for (size_t k = 0; k < S; ++k) {
                    if (sign * (phase_s_[k + 1] - phase_s_[k]) < -1e-12) {
                        return false;
                    }
                }
                return true;
            };
            on_line = monotonic(1.0) || monotonic(-1.0);
            if (on_line) {
                std::fill(force_phase_sec_.begin(), force_phase_sec_.end(), static_cast<uint8_t>(1));
            }
        }

        // Stage 1: Global Bellman search over (v, a) per DoF
        bool has_stage1 = false;
        if (!on_line && global_steps > 0) {
            const bool is_1d = (num_dofs_ == 1);
            const bool rich_global = is_1d || (global_steps > 128);
            bool all_1d_ok = true;

            for (size_t d = 0; d < num_dofs_; ++d) {
                build_global_lattice_1d(N, d, rich_global);
                double d_dur = kInf, d_tie = kInf;
                bool moved = false;
                if (!solve_bellman_1d(N, d, false, d_dur, d_tie, moved, true)) {
                    all_1d_ok = false;
                    break;
                }
                for (size_t k = 1; k <= N; ++k) {
                    one_d_v_[k * D + d] = trial_v_[k];
                    one_d_a_[k * D + d] = trial_a_[k];
                }

                if (is_1d) {
                    // Search radii around the best states, relative to the range of speeds and accelerations
                    // in active_scale()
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

            if (all_1d_ok) {
                has_stage1 = true;
                double stage1_sync_dur = 0.0;
                bool feas = true;
                for (size_t k = 0; k < S && feas; ++k) {
                    for (size_t d = 0; d < num_dofs_; ++d) {
                        if (!compute_block_1d(k, d, one_d_v_[k * D + d], one_d_a_[k * D + d],
                                              one_d_v_[(k + 1) * D + d], one_d_a_[(k + 1) * D + d],
                                              next_.blocks[k * D + d])) {
                            feas = false;
                            break;
                        }
                    }
                    if (feas) {
                        const double tk = synchronize_section_exact(&next_.blocks[k * D]);
                        next_.t_sync[k] = tk;
                        stage1_sync_dur += tk;
                    }
                }
                if (feas && stage1_sync_dur < total_dur) {
                    for (size_t k = 1; k <= N; ++k) {
                        for (size_t d = 0; d < num_dofs_; ++d) {
                            cv(k, d) = one_d_v_[k * D + d];
                            ca(k, d) = one_d_a_[k * D + d];
                        }
                    }
                    cur_.blocks = next_.blocks;
                    cur_.t_sync = next_.t_sync;
                    total_dur = stage1_sync_dur;
                }
            }
        }

        // Stage 2 and 3: Joint sweeps of all DoFs, and coarse-to-fine sweeps of single DoFs coupled to the others
        // Search radii around the best states, from coarse to fine. Joint sweeps use them for the
        // change of speed, and sweeps of single DoFs relative to active_scale(). Small budgets skip the
        // finest radii.
        static constexpr std::array<double, 3> kUpfrontRad {0.28, 0.18, 0.12};
        static constexpr std::array<double, 5> kZoomRadii {0.75, 0.35, 0.15, 0.06, 0.025};
        const size_t max_zooms = (local_steps <= 4) ? 2 : ((local_steps <= 8) ? 3 : kZoomRadii.size());

        if (!on_line && num_dofs_ > 1 && local_steps > 0) {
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

            const size_t extra_sweeps = (local_steps >= 64) ? 1 : 0;
            const std::array<size_t, 5> max_sweeps {2 + extra_sweeps, 1 + extra_sweeps, 1 + extra_sweeps, 1, 1};

            for (size_t z = 0; z < max_zooms; ++z) {
                const double rad = kZoomRadii[z];
                const double zoom_start_dur = total_dur;
                const size_t E = num_dofs_;

                auto try_improve_dof_1d = [&](size_t d, int mode) -> bool {
                    if (!dof_is_tight_[d]) {
                        return false;
                    }
                    const double hr_tol = kDurTieTol * std::max(1.0, total_dur);
                    const double headroom = build_other_envelope(S, d, z >= 1);
                    if (headroom <= hr_tol) {
                        return false;
                    }

                    build_local_lattice_1d(N, d, &cur_.v[d], &cur_.a[d], D, rad, mode, z >= 1, hr_tol);

                    double new_d_dur = kInf, new_d_tie = kInf;
                    bool moved = false;
                    if (!solve_bellman_1d(N, d, true, new_d_dur, new_d_tie, moved, true) || !moved) {
                        return false;
                    }

                    double cand_total = 0.0;
                    for (size_t k = 0; k < S; ++k) {
                        if (dp_path_[k] == 0 && dp_path_[k + 1] == 0) {
                            trial_blocks_[k] = blk_at(k, d);
                            trial_t_sync_[k] = cur_.t_sync[k];
                            cand_total += cur_.t_sync[k];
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
                        // On dense paths, do not accept one much slower section in exchange for faster ones
                        // elsewhere
                        if (N >= 16 && cur_.t_sync[k] > 1e-6 && tk > std::max(2.0 * cur_.t_sync[k], 0.02)) {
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
                            cur_.t_sync[k] = trial_t_sync_[k];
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
                        dof_order_[ei] = ei;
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

        // Smooth the DoFs that do not limit the duration
        if (!on_line) {
            smooth_slack_axes(N);
        }

        // Stage 4: Exact synchronized realization. Start from the seed if the refined states lost their advantage.
        double duration = kInf;
        bool pos_ok = true;
        if (realize_incumbent(N, duration, pos_ok) && duration < best_dur_) {
            keep_result(duration);
        }
        if (!on_line && best_dur_ > seed_dur * 1.005) {
            std::swap(cur_, seed_);
            reset_phase_sections();
            if (realize_incumbent(N, duration, pos_ok) && duration < best_dur_) {
                keep_result(duration);
            }
        }
        return pos_ok ? Result::ErrorSynchronizationCalculation : Result::ErrorPositionalLimits;
    }

    //! Solve the motion from rest to rest over the given sections, and append it to the solution
    Result solve(const WaypointsProblem& problem, const size_t* waypoints, const size_t* sections, size_t S, WaypointsSolution& solution) {
        const size_t D = problem.num_dofs, N = S - 1;
        has_pos_limits_ = problem.has_pos_limits;
        dev_lim_ = problem.max_path_deviation;
        has_path_dev_limit_ = std::isfinite(dev_lim_);
        smoothing_steps_ = problem.smoothing_steps;
        allocate(D, N);
        for (size_t k = 0; k <= S; ++k) {
            std::copy_n(&problem.positions[waypoints[k] * D], D, &pos_[k * D]);
        }
        for (size_t k = 0; k < S; ++k) {
            std::copy_n(&problem.limits[sections[k] * D], D, &limits_[k * D]);
        }

        Result status = Result::Working;
        if (N == 0) {
            double duration = 0.0;
            bool pos_ok = true;
            reset_phase_sections();
            if (!std::isfinite(evaluate_incumbent_all(S, false))) {
                status = Result::ErrorExecutionTimeCalculation;
            } else if (realize_incumbent(N, duration, pos_ok)) {
                keep_result(duration);
            } else {
                status = pos_ok ? Result::ErrorSynchronizationCalculation : Result::ErrorPositionalLimits;
            }
        } else {
            compute_waypoint_bounds(N, problem, sections);
            for (size_t d = 0; d < D; ++d) {
                compute_monotonic_runs(N, [&](size_t k) { return pos_at(k, d); }, &run_prev_[d], &run_next_[d], D);
            }
            if (!optimize_joint(N)) {
                status = search_bellman(N, problem.global_steps, problem.local_steps);
            }
        }
        if (!std::isfinite(best_dur_)) {
            return status;
        }
        const double t_start = solution.cumulative_times.empty() ? 0.0 : solution.cumulative_times.back();
        for (const double t : best_cum_times_) {
            solution.cumulative_times.push_back(t_start + t);
        }
        solution.profiles.insert(solution.profiles.end(), best_profiles_.begin(), best_profiles_.end());
        return Result::Working;
    }
};

//! Whether the direction of the path changes at waypoint b, between a and c
bool is_corner(const WaypointsProblem& problem, size_t a, size_t b, size_t c) {
    double l2_l = 0.0, l2_r = 0.0, dot_lr = 0.0;
    for (size_t d = 0; d < problem.num_dofs; ++d) {
        const double p = problem.positions[b * problem.num_dofs + d];
        const double dl = p - problem.positions[a * problem.num_dofs + d];
        const double dr = problem.positions[c * problem.num_dofs + d] - p;
        l2_l += dl * dl;
        l2_r += dr * dr;
        dot_lr += dl * dr;
    }
    // Turns of less than 1.4e-5 rad are rounding errors
    return dot_lr < (1.0 - 1e-10) * std::sqrt(l2_l) * std::sqrt(l2_r);
}

} // namespace

WaypointsSolution solve_waypoints(const WaypointsProblem& problem) {
    WaypointsSolution solution;
    const std::vector<size_t> kept = WaypointsSolver::merge_duplicates(problem, solution.sections);
    // Without deviation, the motion stops at all corners. The straight lines between them are independent.
    const bool split = problem.max_path_deviation == 0.0 && problem.num_dofs > 1;
    solution.status = Result::Working;
    for (size_t first = 0, last = 0; first + 1 < kept.size() && solution.status == Result::Working; first = last) {
        last = split ? first + 1 : kept.size() - 1;
        while (last + 1 < kept.size() && !is_corner(problem, kept[last - 1], kept[last], kept[last + 1])) {
            ++last;
        }
        solution.status = WaypointsSolver {}.solve(problem, &kept[first], &solution.sections[first], last - first, solution);
    }
    return solution;
}

} // namespace vegam::detail::zuegig
