#include "calculator_waypoints.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "block.hpp"
#include "position.hpp"
#include "plateau.hpp"
#include "profile.hpp"
#include "utils.hpp"
#include "waypoints_exact.hpp"
#include "waypoints_start.hpp"

// Minimum-time motion through waypoints, between given states. The unknowns are the velocity and
// acceleration of each joint at each waypoint. Between two waypoints, every joint follows its exact
// time-optimal profile (step 1), stretched to the duration of the slowest joint (step 2). A joint
// can have blocked intervals: durations longer than its minimum that it cannot realize (Block).
//
// WaypointsSolver::solve() works in these stages:
//   1. find_start() guesses the states and durations of a fast motion along the path
//      (waypoints_start.cpp). It does not have to be possible.
//   2. WaypointsExact (waypoints_exact.cpp) optimizes all states and durations at once, based on
//      the exact set of states that a section can connect (reach.hpp).
//   3. realize_incumbent() computes the exact profiles, enforces the position and path deviation
//      limits, and slows down sections with a reversal or a blocked interval.
// Other starts are tried if the result is not good. If the waypoints are dense, the first start is
// the motion through every fourth one, which is planned in the same way. On a straight line,
// solve_line() plans the motion along it as the one of a single DoF.
//
// Time is in the unit that solveZuegig() chooses (characteristicTimeUnit()), in which the limits
// are of the order of 1. So the absolute thresholds on times, velocities and accelerations do not
// depend on the scale of the limits.
//
// The numbers in this file are of two kinds:
//   - Very small ones, up to about 1e-5, are tolerances. They absorb rounding errors, or detect
//     a length, duration or change of zero.
//   - Larger ones are heuristics: margins, weights and iteration counts.
//     They trade duration against run time. Comments explain what the main ones do, but the exact
//     values have no recorded derivation. After a change, compare durations and run the fuzzer with
//     FUZZ_PLANNERS=zuegig (see CONTRIBUTING.md).

namespace vegam::detail::zuegig {

namespace {

struct WaypointsSolver {
  using SectionLimits = WaypointsSectionLimits;

  static constexpr double kEps{std::numeric_limits<double>::epsilon()};
  static constexpr double kInf{std::numeric_limits<double>::infinity()};
  // Relative margin between the waypoint states and their limits
  static constexpr double kLimitMargin{1e-9};
  // Same as Profile::t_max
  static constexpr double kMaxValidDuration{1e12};

  //! Compact 40-byte timing summary of a Zuegig Block (avoids copying 3 full Profile structs)
  struct LightBlock {
    double t_min{0.0};
    double a_l{0.0}, a_r{0.0};
    double b_l{0.0}, b_r{0.0};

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
    std::vector<double> v, a;        // [(N + 2) * D]
    std::vector<LightBlock> blocks;  // [S * D]
    std::vector<double> t_sync;      // [S]
  };

  //! Move a state into the limits of the adjacent sections, and to velocities at which it can also
  //! leave its acceleration
  void project_state(size_t k, size_t d, double& v, double& a) const {
    constexpr double s = 1.0 - kLimitMargin;
    const WaypointsStateBounds& b = bounds_[k * num_dofs_ + d];
    v = std::clamp(v, b.v_min * s, b.v_max * s);
    const auto [a_min, a_max] = acceleration_range(lim_at(k - 1, d), lim_at(k, d), b, v);
    a = std::clamp(a, a_min * s, a_max * s);
  }

  // Problem without duplicate waypoints. N: number of internal waypoints, S = N + 1: number of
  // sections, D: number of DoFs
  size_t num_dofs_{0};
  bool has_pos_limits_{false};
  bool has_path_dev_limit_{false};
  double dev_lim_{kInf};
  size_t smoothing_steps_{0};
  std::vector<double> pos_;                   // [(N + 2) * D]
  std::vector<SectionLimits> limits_;         // [S * D]
  std::vector<SectionLimits> merged_limits_;  // [(N + 2) * D] of the sections without a motion
  std::vector<WaypointsStateBounds> bounds_;  // [(N + 2) * D] of the internal waypoints

  Trajectory cur_;  // Incumbent

  // States at the start and at the end, zero if the motion starts or ends at rest
  std::vector<double> v0_, a0_, v1_, a1_;  // [D]
  bool start_moves_{false}, end_moves_{false};

  // Realization
  std::vector<Profile> out_profiles_;  // [S * D]

  Trajectory saved_;  // Sections of save_sections()
  std::vector<Profile> saved_profiles_;
  std::vector<double> out_cum_times_;              // [S]
  std::vector<uint8_t> straight_;                  // [S] sections to realize as a straight line
  std::vector<Block> sec_full_blocks_;             // [D]
  std::vector<double> sv_l_, sa_l_, sv_r_, sa_r_;  // [D] saved states at both ends of a section
  std::vector<double> line_u_;                     // [D] direction of a line
  mutable std::vector<double> dev_eval_p_;         // [D]
  std::vector<double> dev_times_, dev_vals_;       // Path deviation samples

  // Best realization so far
  double best_dur_{kInf};
  std::vector<Profile> best_profiles_;
  std::vector<double> best_cum_times_;

  // Optimizer
  WaypointsStart path_start_;
  WaypointsExact exact_;
  bool as_planned_{false};  // whether the exact profiles are as fast as the result of the optimizer
  std::vector<double> opt_v_, opt_a_;          // [(N + 2) * D]
  std::vector<double> opt_h_, follow_h_;       // [S]
  std::vector<double> tube_, tube_distances_;  // [S]

  // Reusable scratch Profile & Block (kept hot in L1)
  Profile scratch_profile_;
  Block scratch_block_;

  inline SectionLimits& lim_at(size_t k, size_t d) { return limits_[k * num_dofs_ + d]; }
  inline const SectionLimits& lim_at(size_t k, size_t d) const {
    return limits_[k * num_dofs_ + d];
  }
  inline double& pos_at(size_t k, size_t d) { return pos_[k * num_dofs_ + d]; }
  inline const double& pos_at(size_t k, size_t d) const { return pos_[k * num_dofs_ + d]; }
  inline double& cv(size_t k, size_t d) { return cur_.v[k * num_dofs_ + d]; }
  inline double& ca(size_t k, size_t d) { return cur_.a[k * num_dofs_ + d]; }
  inline LightBlock& blk_at(size_t k, size_t d) { return cur_.blocks[k * num_dofs_ + d]; }
  inline const LightBlock& blk_at(size_t k, size_t d) const {
    return cur_.blocks[k * num_dofs_ + d];
  }
  inline Profile& prof_at(size_t k, size_t d) { return out_profiles_[k * num_dofs_ + d]; }
  inline const Profile& prof_at(size_t k, size_t d) const {
    return out_profiles_[k * num_dofs_ + d];
  }

  void allocate(size_t dofs, size_t N) {
    const size_t D = dofs, S = N + 1, NP2 = N + 2;
    num_dofs_ = dofs;
    const auto resize = [](size_t size, auto&... vectors) { (vectors.resize(size), ...); };
    resize(NP2 * D, pos_, cur_.v, cur_.a, opt_v_, opt_a_, merged_limits_, bounds_);
    resize(S * D, limits_, cur_.blocks, out_profiles_);
    resize(S, cur_.t_sync, out_cum_times_, opt_h_, follow_h_, straight_, tube_, tube_distances_);
    resize(D, sec_full_blocks_, sv_l_, sa_l_, sv_r_, sa_r_, line_u_, dev_eval_p_, v0_, a0_, v1_,
           a1_);
  }

  //! Write the states at the start and at the end to the first and last rows
  void set_end_states(std::vector<double>& v, std::vector<double>& a) const {
    const size_t last = limits_.size();  // S * D
    for (size_t d = 0; d < num_dofs_; ++d) {
      v[d] = v0_[d];
      a[d] = a0_[d];
      v[last + d] = v1_[d];
      a[last + d] = a1_[d];
    }
  }

  inline bool check_profile_pos_limits(const Profile& prof, const SectionLimits& lim) const {
    if (!std::isfinite(lim.p_min) && !std::isfinite(lim.p_max)) {
      return true;
    }
    const Bound ext = prof.get_position_extrema();
    const double tol = 1e-7 * std::max({1.0, std::isfinite(lim.p_min) ? std::abs(lim.p_min) : 0.0,
                                        std::isfinite(lim.p_max) ? std::abs(lim.p_max) : 0.0});
    if (std::isfinite(lim.p_min) && ext.min < lim.p_min - tol) {
      return false;
    }
    if (std::isfinite(lim.p_max) && ext.max > lim.p_max + tol) {
      return false;
    }
    return true;
  }

  //! Extremal profiles and blocked intervals between two states
  inline bool compute_block(double p0, double v0, double a0, double p1, double v1, double a1,
                            const SectionLimits& lim, Block& out_blk) {
    scratch_profile_.set_boundary(p0, v0, a0, p1, v1, a1);
    PositionThirdOrderStep1 step1{p0,        v0,        a0,        p1,        v1,       a1,
                                  lim.v_max, lim.v_min, lim.a_max, lim.a_min, lim.j_max};
    return step1.get_profile(scratch_profile_, out_blk) && std::isfinite(out_blk.t_min) &&
           out_blk.t_min >= 0.0 && out_blk.t_min <= kMaxValidDuration;
  }

  inline bool compute_block_1d(size_t k, size_t d, double v0, double a0, double v1, double a1,
                               LightBlock& out_blk, bool enforce_pos_lim = true) {
    const auto& lim = lim_at(k, d);
    if (!compute_block(pos_at(k, d), v0, a0, pos_at(k + 1, d), v1, a1, lim, scratch_block_)) {
      return false;
    }
    if (has_pos_limits_ && enforce_pos_lim &&
        !check_profile_pos_limits(scratch_block_.p_min, lim)) {
      return false;
    }
    out_blk = LightBlock::from_block(scratch_block_);
    return true;
  }

  //! Limits without an effect
  static constexpr SectionLimits kNoLimits{-kInf, kInf, -kInf, kInf, kInf, -kInf, kInf};

  static void merge_limits(SectionLimits& merged, const SectionLimits& l) {
    merged.v_min = std::max(merged.v_min, l.v_min);
    merged.v_max = std::min(merged.v_max, l.v_max);
    merged.a_min = std::max(merged.a_min, l.a_min);
    merged.a_max = std::min(merged.a_max, l.a_max);
    merged.j_max = std::min(merged.j_max, l.j_max);
    merged.p_min = std::max(merged.p_min, l.p_min);
    merged.p_max = std::min(merged.p_max, l.p_max);
  }

  //! Limits of the scalar motion along the unit direction line_u_ from the first waypoint, for the
  //! limits of the DoFs first..last-1
  SectionLimits line_limits(const SectionLimits* limits, size_t first, size_t last) const {
    SectionLimits out = kNoLimits;
    for (size_t d = first; d < last; ++d) {
      const double u = line_u_[d];
      if (std::abs(u) <= 1e-14) {
        continue;
      }
      const auto& l = limits[d];
      const auto add = [&](double lower, double upper, double& min, double& max) {
        min = std::max(min, (u > 0.0 ? lower : upper) / u);
        max = std::min(max, (u > 0.0 ? upper : lower) / u);
      };
      add(l.v_min, l.v_max, out.v_min, out.v_max);
      add(l.a_min, l.a_max, out.a_min, out.a_max);
      add(l.p_min - pos_[d], l.p_max - pos_[d], out.p_min, out.p_max);
      out.j_max = std::min(out.j_max, l.j_max / std::abs(u));
    }
    return out;
  }
  SectionLimits line_limits(const SectionLimits* limits) const {
    return line_limits(limits, 0, num_dofs_);
  }

  //! Whether the limits on a line are those of a single DoF everywhere. Then no motion away from
  //! the line is faster.
  bool has_single_slowest_dof(size_t S) const {
    const auto same = [](double x, double y) {
      return x == y || std::abs(x - y) <= 1e-12 * std::abs(x);
    };
    const auto is_slowest = [&](size_t d, const SectionLimits* limits) {
      const SectionLimits x = line_limits(limits), y = line_limits(limits, d, d + 1);
      return same(x.v_min, y.v_min) && same(x.v_max, y.v_max) && same(x.a_min, y.a_min) &&
             same(x.a_max, y.a_max) && same(x.j_max, y.j_max) && same(x.p_min, y.p_min) &&
             same(x.p_max, y.p_max);
    };
    for (size_t d = 0; d < num_dofs_; ++d) {
      bool slowest = true;
      for (size_t k = 0; slowest && k < S; ++k) {
        slowest =
            is_slowest(d, &limits_[k * num_dofs_]) && is_slowest(d, &merged_limits_[k * num_dofs_]);
      }
      if (slowest) {
        return true;
      }
    }
    return false;
  }

  inline bool has_blocked_jump(size_t k) const {
    double t_floor = 0.0;
    for (size_t d = 0; d < num_dofs_; ++d) {
      t_floor = std::max(t_floor, blk_at(k, d).t_min);
    }
    // A section that takes much longer than the slowest joint needs is stretched by a blocked
    // interval. Such sections stand out as a slowdown, or a joint moves back and forth in them. The
    // absolute part ignores very short sections.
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
    if (ls2 <= 1e-8 || lp2 <= 1e-18 || ln2 <= 1e-18 ||  //
        dot_l <= 0.85 * std::sqrt(lp2 * ls2) ||         //
        dot_r <= 0.85 * std::sqrt(ls2 * ln2)) {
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

  inline double synchronize_section_exact(const LightBlock* sec_blocks,
                                          double t_floor = 0.0) const {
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

  double evaluate_incumbent_all(size_t S, bool enforce_pos_lim = true) {
    double total = 0.0;
    for (size_t k = 0; k < S; ++k) {
      for (size_t d = 0; d < num_dofs_; ++d) {
        if (!compute_block_1d(k, d, cv(k, d), ca(k, d), cv(k + 1, d), ca(k + 1, d), blk_at(k, d),
                              enforce_pos_lim)) {
          return kInf;
        }
      }
      const double tk = synchronize_section_exact(&cur_.blocks[k * num_dofs_]);
      cur_.t_sync[k] = tk;
      total += tk;
    }
    return total;
  }

  //! Whether step 2 finds profiles of all DoFs in section k for a duration
  bool has_profiles(size_t k, double duration) {
    for (size_t d = 0; d < num_dofs_; ++d) {
      if (blk_at(k, d).is_blocked(duration)) {
        const SectionLimits& lim = lim_at(k, d);
        const double p0 = pos_at(k, d), v0 = cv(k, d), a0 = ca(k, d);
        const double p1 = pos_at(k + 1, d), v1 = cv(k + 1, d), a1 = ca(k + 1, d);
        scratch_profile_.set_boundary(p0, v0, a0, p1, v1, a1);
        PositionThirdOrderStep2 step2{duration,  p0,        v0,        a0,        p1,       v1, a1,
                                      lim.v_max, lim.v_min, lim.a_max, lim.a_min, lim.j_max};
        if (!step2.get_profile(scratch_profile_)) {
          return false;
        }
      }
    }
    return true;
  }

  //! Exact durations for the states of the incumbent, where the optimizer planned the given ones
  /*!
   * In very short sections, rounding errors can hide profiles from step 1, for example in a section
   * of 10 ms in which a DoF needs almost the whole jerk. The next longer duration that it finds can
   * be many times as long. Hence step 2 tries the planned duration.
   */
  double evaluate_planned(size_t S, const std::vector<double>& planned) {
    double total = evaluate_incumbent_all(S, false);
    for (size_t k = 0; k < S && std::isfinite(total); ++k) {
      for (const double factor : {1.0, 1.0 + 1e-6, 1.0 + 1e-4}) {
        const double duration = planned[k] * factor;
        if (cur_.t_sync[k] > duration * (1.0 + 1e-6) && has_profiles(k, duration)) {
          total -= cur_.t_sync[k] - duration;
          cur_.t_sync[k] = duration;
        }
      }
    }
    return total;
  }

  //! Length of the best path between two states at rest, relative to the polyline through the
  //! waypoints
  double path_length_ratio(size_t S) const {
    constexpr int kSamples = 12;
    double length = 0.0, polyline = 0.0;
    for (size_t k = 0; k < S; ++k) {
      const double h = best_cum_times_[k] - (k > 0 ? best_cum_times_[k - 1] : 0.0);
      double section2 = 0.0;
      std::array<double, kSamples> step2{};
      for (size_t d = 0; d < num_dofs_; ++d) {
        const double p0 = pos_at(k, d), dp = pos_at(k + 1, d) - p0;
        section2 += dp * dp;
        double prev = p0;
        for (int i = 0; i < kSamples; ++i) {
          const double p =
              eval_profile_pos(best_profiles_[k * num_dofs_ + d], h * (i + 1) / kSamples);
          step2[i] += (p - prev) * (p - prev);
          prev = p;
        }
      }
      polyline += std::sqrt(section2);
      for (const double x : step2) {
        length += std::sqrt(x);
      }
    }
    return polyline > 0.0 ? length / polyline : 1.0;
  }

  //! Whether all waypoints and the states at both ends are on a line. Stores its unit direction in
  //! line_u_.
  bool detect_line(size_t S) {
    const size_t D = num_dofs_;
    std::vector<double> delta(D);
    const auto set_delta = [&](size_t k) {
      double norm2 = 0.0;
      for (size_t d = 0; d < D; ++d) {
        delta[d] = pos_at(k + 1, d) - pos_at(k, d);
        norm2 += delta[d] * delta[d];
      }
      return std::sqrt(norm2);
    };
    double longest = 0.0;
    for (size_t k = 0; k < S; ++k) {
      const double length = set_delta(k);
      if (length > longest) {
        longest = length;
        std::transform(delta.begin(), delta.end(), line_u_.begin(),
                       [&](double x) { return x / length; });
      }
    }
    double unused = 0.0;
    for (size_t k = 0; k < S; ++k) {
      set_delta(k);
      if (!project_on_line(delta.data(), unused)) {
        return false;
      }
    }
    return longest > 1e-12 && project_on_line(v0_.data(), unused) &&
           project_on_line(a0_.data(), unused) && project_on_line(v1_.data(), unused) &&
           project_on_line(a1_.data(), unused);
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
          if ((bl_cur.has_a() && std::abs(bl_cur.a_r - tl) <= tol_l) ||
              (bl_cur.has_b() && std::abs(bl_cur.b_r - tl) <= tol_l) ||
              (br_cur.has_a() && std::abs(br_cur.a_r - tr) <= tol_r) ||
              (br_cur.has_b() && std::abs(br_cur.b_r - tr) <= tol_r)) {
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
          project_state(k, d, v_tgt, a_tgt);

          const auto& b = bounds_[k * num_dofs_ + d];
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
            project_state(k, d, vn, an);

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
      max_dev = std::max(
          {max_dev, std::min(p_start, p_end) - ext.min, ext.max - std::max(p_start, p_end)});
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

    std::array<size_t, 3> peaks{0, 0, 0};
    std::array<double, 3> peak_vals{-1.0, -1.0, -1.0};
    for (size_t i = 0; i < nt; ++i) {
      const bool is_local_max = (i == 0 || dev_vals_[i] >= dev_vals_[i - 1]) &&
                                (i + 1 == nt || dev_vals_[i] >= dev_vals_[i + 1]);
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

  //! Use a scalar motion along the unit direction line_u_ for all DoFs of a section, so that its
  //! path is a straight line
  void realize_on_line(size_t k, const Profile& scalar) {
    for (size_t d = 0; d < num_dofs_; ++d) {
      const double u = line_u_[d];
      Profile& p = prof_at(k, d);
      p = scalar;
      for (size_t i = 0; i < p.j.size(); ++i) {
        p.j[i] *= u;
      }
      for (size_t i = 0; i < p.p.size(); ++i) {
        p.p[i] = pos_at(k, d) + u * (scalar.p[i] - scalar.p[0]);
        p.v[i] *= u;
        p.a[i] *= u;
      }
      p.pf = pos_at(k + 1, d);
      p.vf *= u;
      p.af *= u;
    }
  }

  //! Project on line_u_. Returns whether the values of all DoFs are along it.
  bool project_on_line(const double* x, double& out) const {
    double scale = 1.0;
    out = 0.0;
    for (size_t d = 0; d < num_dofs_; ++d) {
      out += x[d] * line_u_[d];
      scale = std::max(scale, std::abs(x[d]));
    }
    for (size_t d = 0; d < num_dofs_; ++d) {
      if (std::abs(x[d] - out * line_u_[d]) > 1e-11 * scale) {
        return false;
      }
    }
    return true;
  }

  //! Realize a section on a straight line. This needs states along it. Returns the duration, or a
  //! negative value.
  double realize_straight_section(size_t k) {
    const size_t D = num_dofs_;
    double length2 = 0.0;
    for (size_t d = 0; d < D; ++d) {
      line_u_[d] = pos_at(k + 1, d) - pos_at(k, d);
      length2 += line_u_[d] * line_u_[d];
    }
    if (!(length2 > 0.0)) {
      return -1.0;
    }
    const double length = std::sqrt(length2);
    for (double& u : line_u_) {
      u /= length;
    }
    double v0 = 0.0, a0 = 0.0, v1 = 0.0, a1 = 0.0;
    if (!project_on_line(&cur_.v[k * D], v0) || !project_on_line(&cur_.a[k * D], a0) ||
        !project_on_line(&cur_.v[(k + 1) * D], v1) || !project_on_line(&cur_.a[(k + 1) * D], a1)) {
      return -1.0;
    }
    const SectionLimits lim = line_limits(&limits_[k * D]);
    Block block;
    if (!compute_block(0.0, v0, a0, length, v1, a1, lim, block)) {
      return -1.0;
    }
    const LightBlock light = LightBlock::from_block(block);
    double t = std::max(cur_.t_sync[k], block.t_min);
    if (light.a_l < t && t < light.a_r) t = light.a_r;
    if (light.b_l < t && t < light.b_r) t = light.b_r;
    if (const Profile* profile = find_profile(block, t, 16.0 * kEps * std::max(1.0, t))) {
      realize_on_line(k, *profile);
    } else {
      Profile p;
      p.set_boundary(0.0, v0, a0, length, v1, a1);
      PositionThirdOrderStep2 step2{t,  0.0,       v0,        a0,        length,    v1,
                                    a1, lim.v_max, lim.v_min, lim.a_max, lim.a_min, lim.j_max};
      if (!step2.get_profile(p)) {
        return -1.0;
      }
      realize_on_line(k, p);
    }
    cur_.t_sync[k] = t;
    return t;
  }

  //! Replace the profile of a DoF by one with a single velocity between the states at both ends. In
  //! contrast to the profiles of step 2, it does not move further than necessary if the DoF has
  //! time left. Returns whether it exists and keeps the position limits.
  bool realize_with_plateau(size_t k, size_t d, double t_sec) {
    const auto& lim = lim_at(k, d);
    const double p0 = pos_at(k, d), dp = pos_at(k + 1, d) - p0;
    const double v0 = cv(k, d), a0 = ca(k, d), v1 = cv(k + 1, d), a1 = ca(k + 1, d);
    Plateau m;
    if (!find_plateau(t_sec, v0, a0, v1, a1, dp, lim, m)) {
      return false;
    }
    Profile p;
    p.set_boundary(p0, v0, a0, p0 + dp, v1, a1);
    p.t = {m.start.t[0], m.start.t[1], m.start.t[2], m.cruise, m.end.t[2], m.end.t[1], m.end.t[0]};
    p.j = {m.start.jerk, 0.0, -m.start.jerk, 0.0, -m.end.jerk, 0.0, m.end.jerk};
    for (size_t i = 0; i < 7; ++i) {
      p.t_sum[i] = (i > 0 ? p.t_sum[i - 1] : 0.0) + p.t[i];
      std::tie(p.p[i + 1], p.v[i + 1], p.a[i + 1]) =
          integrate(p.t[i], p.p[i], p.v[i], p.a[i], p.j[i]);
    }
    p.t_sum[6] = t_sec;
    if (!check_profile_pos_limits(p, lim)) {
      return false;
    }
    prof_at(k, d) = p;
    return true;
  }

  double realize_section(size_t k) {
    const double t_sync = cur_.t_sync[k];
    for (size_t d = 0; d < num_dofs_; ++d) {
      if (!compute_block(pos_at(k, d), cv(k, d), ca(k, d), pos_at(k + 1, d), cv(k + 1, d),
                         ca(k + 1, d), lim_at(k, d), sec_full_blocks_[d])) {
        return -1.0;
      }
    }

    if (straight_[k] != 0) {
      const double t_straight = realize_straight_section(k);
      if (t_straight >= 0.0) {
        return t_straight;
      }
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
        PositionThirdOrderStep2 step2{t_try, p0,        v0,        a0,        p1,        v1,
                                      a1,    lim.v_max, lim.v_min, lim.a_max, lim.a_min, lim.j_max};
        if (step2.get_profile(p)) {
          continue;
        }
        if (const Profile* prof = find_profile(blk, t_try, 1e-9 * std::max(1.0, t_try))) {
          p = *prof;
          continue;
        }
        all_ok = false;
        const double t_next = t_try + kEps * std::max(1.0, t_try);
        if (blk.a && blk.a->left <= t_next && blk.a->right > t_next) {
          t_bump = std::min(t_bump, blk.a->right);
        }
        if (blk.b && blk.b->left <= t_next && blk.b->right > t_next) {
          t_bump = std::min(t_bump, blk.b->right);
        }
      }
      if (all_ok) {
        for (size_t d = 0; d < num_dofs_; ++d) {
          if (has_path_dev_limit_ || !check_profile_pos_limits(prof_at(k, d), lim_at(k, d))) {
            realize_with_plateau(k, d, t_try);
          }
        }
        cur_.t_sync[k] = t_try;
        return t_try;
      }
      if (t_bump > kMaxValidDuration) {
        // Step 2 failed for numerical reasons, and no blocked interval tells where the next
        // feasible duration is. Try longer durations, with growing relative steps.
        static constexpr std::array<double, 12> kNudge{1e-6, 1e-4, 1e-3, 1e-2, 0.05, 0.15,
                                                       0.35, 0.75, 1.5,  3.0,  6.0,  12.0};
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
      const double t_sec = realize_section(k);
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
        if (!compute_block_1d(k, d, cv(k, d), ca(k, d), cv(k + 1, d), ca(k + 1, d), blk_at(k, d),
                              false)) {
          return false;
        }
      }
      cur_.t_sync[k] = synchronize_section_exact(&cur_.blocks[k * num_dofs_]);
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

  //! Remember the states, blocks, durations and profiles of the sections k_lo..k_hi-1 for
  //! restore_sections()
  void save_sections(size_t k_lo, size_t k_hi) {
    const auto copy = [](const auto& from, auto& to, size_t first, size_t last) {
      to.assign(from.begin() + static_cast<std::ptrdiff_t>(first),
                from.begin() + static_cast<std::ptrdiff_t>(last));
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

  //! Slow down the saved states at the internal waypoints of section k, and update the adjacent
  //! sections
  bool scale_section_states(size_t k, size_t N, double gamma) {
    const auto scale = [&](size_t wk, const std::vector<double>& saved_v,
                           const std::vector<double>& saved_a) {
      if (wk < 1 || wk > N) {
        return;
      }
      for (size_t d = 0; d < num_dofs_; ++d) {
        double v = gamma * saved_v[d];
        double a = gamma * gamma * saved_a[d];
        project_state(wk, d, v, a);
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
            const double tj = realize_section(j);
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
      return !has_path_dev_limit_ ||
             eval_section_max_deviation(k, t_sec) <= dev_lim_ + 1e-6 * std::max(1.0, dev_lim_);
    };

    const auto section_ok_full = [&](size_t k, double t_sec) -> bool {
      return section_ok_base(k, t_sec) && !has_smooth_section_reversal(k, S, t_sec);
    };

    bool base_compliant = true;
    bool full_compliant = true;
    for (size_t k = 0; k < S && base_compliant; ++k) {
      base_compliant = section_ok_base(k, cur_.t_sync[k]);
      full_compliant =
          full_compliant && base_compliant && !has_smooth_section_reversal(k, S, cur_.t_sync[k]);
    }
    if (full_compliant) {
      return cleanup_reversals_and_blocked_jumps(N, final_dur, section_ok_base);
    }

    for (int pass = 0; pass < 12; ++pass) {
      bool any_viol = false;
      for (size_t idx = 0; idx < S; ++idx) {
        const size_t k = (pass & 1) ? (S - 1 - idx) : idx;
        if (section_ok_full(k, cur_.t_sync[k])) {
          continue;
        }
        any_viol = true;

        if (has_path_dev_limit_ && !straight_[k] && !section_ok_base(k, cur_.t_sync[k])) {
          straight_[k] = 1;
          const double t_new = realize_section(k);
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
          const double t_k = realize_section(k);
          return t_k >= 0.0 && section_ok_full(k, t_k);
        };

        bool found = test_gamma(0.0);
        double feasible_scale = 0.0;
        if (!found && has_path_dev_limit_ && !straight_[k]) {
          straight_[k] = 1;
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
          realize_section(k - 1);
        }
        if (k + 1 < S) {
          realize_section(k + 1);
        }
      }

      if (!realize_trajectory(S, final_dur, fail_sec)) {
        return false;
      }
      if (!any_viol) {
        return cleanup_reversals_and_blocked_jumps(N, final_dur, section_ok_base);
      }
    }

    // Stop at the waypoints of the remaining violations if the bisection passes did not fully
    // propagate
    for (size_t iter = 0; iter < S + 2; ++iter) {
      bool any_viol = false;
      bool any_changed = false;
      for (size_t k = 0; k < S; ++k) {
        if (section_ok_full(k, cur_.t_sync[k])) {
          continue;
        }
        any_viol = true;
        if (has_path_dev_limit_ && !straight_[k] && !section_ok_base(k, cur_.t_sync[k])) {
          straight_[k] = 1;
          any_changed = true;
        }
        any_changed |= stop_at_section_ends(k, N);
        const size_t k_lo = (k > 0) ? (k - 1) : 0;
        const size_t k_hi = std::min(S, k + 2);
        if (!recompute_section_range(k_lo, k_hi)) {
          return false;
        }
        for (size_t j = k_lo; j < k_hi; ++j) {
          realize_section(j);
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

  //! Values of a state at the start (direction 1) or at the end (direction -1) that need to be
  //! within the limits. The last one is the velocity at which the acceleration can be zero, which
  //! the motion reaches after the start, or had before the end.
  static std::array<double, 3> values_at_end(double v, double a, double j_max, double direction) {
    return {v, a, v + direction * a * std::abs(a) / (2.0 * j_max)};
  }

  //! Extend the limits of the section at one end slightly, so that they include a state that
  //! exceeds them by at most kEndStateTolerance
  static void allow_state(double v, double a, double direction, SectionLimits& lim) {
    const auto [v_end, a_end, v_peak] = values_at_end(v, a, lim.j_max, direction);
    lim.v_max = std::max({lim.v_max, v_end, v_peak});
    lim.v_min = std::min({lim.v_min, v_end, v_peak});
    lim.a_max = std::max(lim.a_max, a_end);
    lim.a_min = std::min(lim.a_min, a_end);
    // States from an earlier motion often leave no choice but to continue at the limits. Without
    // any room, rounding errors make the durations of the joints incompatible.
    constexpr double kRoom = 1.0 + 1e-6;
    lim.v_max *= kRoom;
    lim.v_min *= kRoom;
    lim.a_max *= kRoom;
    lim.a_min *= kRoom;
    lim.j_max *= kRoom;
  }

  //! Find a state at the start or at the end that is outside of the limits of its section
  static std::optional<EndStateViolation> find_end_state_violation(
      const WaypointsProblem& problem, const std::vector<size_t>& sections) {
    using Kind = EndStateViolation::Kind;
    const size_t D = problem.num_dofs;
    for (const bool at_end : {false, true}) {
      const WaypointsState& state = at_end ? problem.end : problem.start;
      const size_t section = at_end ? sections.back() : sections.front();
      for (size_t d = 0; d < state.v.size(); ++d) {
        const auto& lim = problem.limits[section * D + d];
        const auto values = values_at_end(state.v[d], state.a[d], lim.j_max, at_end ? -1.0 : 1.0);
        for (const Kind kind : {Kind::Velocity, Kind::Acceleration, Kind::VelocityPeak}) {
          const double value = values[static_cast<size_t>(kind)];
          const bool is_a = kind == Kind::Acceleration;
          const double limit =
              value > 0.0 ? (is_a ? lim.a_max : lim.v_max) : (is_a ? lim.a_min : lim.v_min);
          if (std::abs(value) > (1.0 + kEndStateTolerance) * std::abs(limit)) {
            return EndStateViolation{at_end, d, kind, value, limit};
          }
        }
      }
    }
    return std::nullopt;
  }

  //! Merge runs of waypoints within the tolerance. Returns the kept waypoint of each run, and
  //! stores the sections between the runs. The first and last waypoint are always kept, a single
  //! one is left if all are the same.
  static std::vector<size_t> merge_duplicates(const WaypointsProblem& problem,
                                              std::vector<size_t>& sections) {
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

    // All waypoints of a run are close to its first one, so that slow motions are not merged step
    // by step
    std::vector<size_t> kept{0};
    for (size_t i = 1; i < last; ++i) {
      if (!within(kept.back(), i, tol)) {
        kept.push_back(i);
      }
    }
    if (kept.size() == 1 && within(0, last, 0.0) && problem.start == problem.end) {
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
  void compute_waypoint_bounds(size_t N) {
    const size_t D = num_dofs_;
    // Lowest and highest acceleration before and after each waypoint
    std::vector<std::pair<double, double>> before(has_pos_limits_ ? (N + 1) * D : 0), after(before);
    if (has_pos_limits_) {
      const auto widen = [&](std::pair<double, double>& range, size_t k, size_t d) {
        range = {std::min(range.first, lim_at(k, d).a_min),
                 std::max(range.second, lim_at(k, d).a_max)};
      };
      for (size_t k = 1; k <= N; ++k) {
        for (size_t d = 0; d < D; ++d) {
          before[k * D + d] = before[(k - 1) * D + d];
          widen(before[k * D + d], k - 1, d);
        }
      }
      for (size_t k = N + 1; k-- > 1;) {
        for (size_t d = 0; d < D; ++d) {
          after[k * D + d] = k < N ? after[(k + 1) * D + d] : std::pair{0.0, 0.0};
          widen(after[k * D + d], k, d);
        }
      }
    }
    std::vector<uint8_t> stationary_dof(D, 0);
    for (size_t d = 0; d < D; ++d) {
      if (v0_[d] != 0.0 || a0_[d] != 0.0 || v1_[d] != 0.0 || a1_[d] != 0.0) continue;
      const double p0 = pos_at(0, d);
      bool same = true;
      for (size_t k = 1; k <= N + 1; ++k) {
        if (pos_at(k, d) != p0) {
          same = false;
          break;
        }
      }
      if (same) stationary_dof[d] = 1;
    }
    for (size_t k = 1; k <= N; ++k) {
      for (size_t d = 0; d < D; ++d) {
        if (stationary_dof[d]) {
          bounds_[k * D + d] = {0.0, 0.0, 0.0, 0.0};
          continue;
        }
        const SectionLimits &lp = lim_at(k - 1, d), &ln = lim_at(k, d),
                            &lm = merged_limits_[k * D + d];
        WaypointsStateBounds& b = bounds_[k * D + d];
        b = {std::max({lp.v_min, ln.v_min, lm.v_min}), std::min({lp.v_max, ln.v_max, lm.v_max}),
             std::max({lp.a_min, ln.a_min, lm.a_min}), std::min({lp.a_max, ln.a_max, lm.a_max})};
        // The speed can be reached and reduced within the position limits, from and to rest or the
        // speed at the start and at the end
        if (has_pos_limits_) {
          const double up = lp.p_max - pos_at(k, d), down = pos_at(k, d) - lp.p_min;
          const double v02 = v0_[d] * v0_[d], v12 = v1_[d] * v1_[d];
          const auto &p = before[k * D + d], &n = after[k * D + d];
          b.v_max = std::min({b.v_max, std::sqrt(v12 - 2.0 * n.first * up),
                              std::sqrt(v02 + 2.0 * p.second * down)});
          b.v_min = std::max({b.v_min, -std::sqrt(v12 + 2.0 * n.second * down),
                              -std::sqrt(v02 - 2.0 * p.first * up)});
        }
        // Without deviation, a single DoF cannot overshoot where it reverses
        const double to = pos_at(k, d) - pos_at(k - 1, d), from = pos_at(k + 1, d) - pos_at(k, d);
        if (dev_lim_ == 0.0 && to * from < 0.0) {
          b.v_min = b.v_max = 0.0;
          (to > 0.0 ? b.a_max : b.a_min) = 0.0;
        }
      }
    }
  }

  //! Exact profiles of all sections for the states of the incumbent, within the position and path
  //! deviation limits
  bool realize_incumbent(size_t N, double& out_dur, bool& out_pos_ok) {
    const size_t S = N + 1;
    size_t fail_sec = 0;
    out_pos_ok = true;
    std::fill(straight_.begin(), straight_.end(), static_cast<uint8_t>(0));
    bool realized = realize_trajectory(S, out_dur, fail_sec);
    for (size_t i = 0; i < S && !realized; ++i) {
      if (!stop_at_section_ends(fail_sec, N) ||
          !recompute_section_range((fail_sec > 0) ? (fail_sec - 1) : 0,
                                   std::min(S, fail_sec + 2))) {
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

  //! Set the states at all internal waypoints to rest
  void stop_at_all_waypoints() {
    std::fill(cur_.v.begin(), cur_.v.end(), 0.0);
    std::fill(cur_.a.begin(), cur_.a.end(), 0.0);
    set_end_states(cur_.v, cur_.a);
  }

  void keep_result(double duration) {
    best_dur_ = duration;
    best_profiles_ = out_profiles_;
    best_cum_times_ = out_cum_times_;
  }

  //! Starting point of the optimizer
  enum class Start {
    Coarse,      //!< from the motion through a part of the waypoints, if they are dense
    CoarseFast,  //!< the same with a faster search, which gets stuck a little more often
    Monotone,  //!< the durations of Follow, with states that do not overshoot between the waypoints
    Follow,    //!< follow the path as fast as possible from the exact states at both ends
    FollowFast,    //!< the same, without regard for the limits
    Stop,          //!< stop at every waypoint. This is always possible, but slow
    FollowSlower,  //!< Follow with slower states at the ends, which are further away from the limits
  };

  //! The waypoints of a coarse motion: the corners, and every fourth one between them. Empty if
  //! there are not enough others.
  std::vector<size_t> coarse_waypoints(size_t S) const {
    constexpr size_t kFewest = 24, kStride = 4;
    constexpr double kCorner = 0.8;  // cosine of the angle
    if (S < kFewest) {
      return {};
    }
    std::vector<size_t> kept{0};
    double last_length = 0.0;
    for (size_t k = 0; k < S; ++k) {
      double length2 = 0.0, dot = 0.0;
      for (size_t d = 0; d < num_dofs_; ++d) {
        const double unit = lim_at(k, d).v_max - lim_at(k, d).v_min;
        const double dp = (pos_at(k + 1, d) - pos_at(k, d)) / unit;
        length2 += dp * dp;
        dot += k > 0 ? dp * (pos_at(k, d) - pos_at(k - 1, d)) / unit : 0.0;
      }
      const double length = std::sqrt(length2);
      if (k > 0 && (k - kept.back() >= kStride || dot < kCorner * length * last_length)) {
        kept.push_back(k);
      }
      last_length = length;
    }
    kept.push_back(S);
    return 5 * kept.size() <= 3 * S ? kept : std::vector<size_t>{};
  }

  //! Start from the motion through a part of the waypoints. It is fast to plan, and close to the
  //! result.
  bool find_coarse_start(size_t N, Start coarse_start) {
    const size_t D = num_dofs_;
    const std::vector<size_t> kept = coarse_waypoints(N + 1);
    if (kept.size() < 3) {
      return false;
    }
    const size_t M = kept.size() - 2;
    WaypointsSolver coarse;
    coarse.allocate(D, M);
    coarse.v0_ = v0_;
    coarse.a0_ = a0_;
    coarse.v1_ = v1_;
    coarse.a1_ = a1_;
    std::fill(coarse.limits_.begin(), coarse.limits_.end(), kNoLimits);
    for (size_t m = 0; m < M + 2; ++m) {
      for (size_t d = 0; d < D; ++d) {
        coarse.pos_at(m, d) = pos_at(kept[m], d);
        coarse.merged_limits_[m * D + d] = merged_limits_[kept[m] * D + d];
        for (size_t k = kept[m]; m <= M && k < kept[m + 1]; ++k) {
          merge_limits(coarse.lim_at(m, d), lim_at(k, d));
          merge_limits(coarse.lim_at(m, d), merged_limits_[k * D + d]);
        }
      }
    }
    // Tighter limits further along can exclude the given states
    const auto excludes = [&](size_t m, const std::vector<double>& v,
                              const std::vector<double>& a) {
      for (size_t d = 0; d < D; ++d) {
        const SectionLimits& l = coarse.lim_at(m, d);
        if (v[d] < l.v_min || v[d] > l.v_max || a[d] < l.a_min || a[d] > l.a_max) {
          return true;
        }
      }
      return false;
    };
    if (excludes(0, v0_, a0_) || excludes(M, v1_, a1_)) {
      return false;
    }
    coarse.has_pos_limits_ = has_pos_limits_;
    coarse.compute_waypoint_bounds(M);
    const double tolerance = coarse_start == Start::CoarseFast ? 1e-2 : 1e-3;
    for (const Start start : {coarse_start, Start::Monotone, Start::Follow, Start::Stop}) {
      if (coarse.find_start(M, start) &&
          coarse.run_exact(M, kSteps, kStayClose, search(start), tolerance)) {
        for (size_t m = 0; m <= M; ++m) {
          divide_section(coarse, m, kept[m], kept[m + 1]);
        }
        follow_h_ = opt_h_;
        return true;
      }
    }
    return false;
  }

  //! Write the states and durations of the sections first..last-1 to opt_v_, opt_a_ and opt_h_,
  //! from a polynomial between the states of section m of a coarse motion. The waypoints divide its
  //! length in the same way as that of the polyline.
  void divide_section(const WaypointsSolver& coarse, size_t m, size_t first, size_t last) {
    const size_t D = num_dofs_, count = last - first, samples = 16 * count;
    const double h = coarse.opt_h_[m];
    const auto state = [&](size_t d, double s) {
      const size_t u = m * D + d;
      const double dp = coarse.pos_[u + D] - coarse.pos_[u];
      const double v0 = coarse.opt_v_[u] * h, a0 = coarse.opt_a_[u] * h * h;
      const double v1 = coarse.opt_v_[u + D] * h, a1 = coarse.opt_a_[u + D] * h * h;
      const double c3 = 10.0 * dp - 6.0 * v0 - 4.0 * v1 - 1.5 * a0 + 0.5 * a1,
                   c4 = -15.0 * dp + 8.0 * v0 + 7.0 * v1 + 1.5 * a0 - a1,
                   c5 = 6.0 * dp - 3.0 * (v0 + v1) - 0.5 * (a0 - a1);
      return std::pair{v0 + s * (a0 + s * (3.0 * c3 + s * (4.0 * c4 + s * 5.0 * c5))),
                       a0 + s * (6.0 * c3 + s * (12.0 * c4 + s * 20.0 * c5))};
    };
    const auto unit = [&](size_t d) { return lim_at(first, d).v_max - lim_at(first, d).v_min; };
    std::vector<double> motion(samples + 1, 0.0), polyline(count + 1, 0.0);
    for (size_t i = 0; i < samples; ++i) {
      double speed2 = 0.0;
      for (size_t d = 0; d < D; ++d) {
        const double v =
            state(d, (static_cast<double>(i) + 0.5) / static_cast<double>(samples)).first / unit(d);
        speed2 += v * v;
      }
      motion[i + 1] = motion[i] + std::sqrt(speed2);
    }
    for (size_t k = 0; k < count; ++k) {
      double length2 = 0.0;
      for (size_t d = 0; d < D; ++d) {
        const double dp = (pos_at(first + k + 1, d) - pos_at(first + k, d)) / unit(d);
        length2 += dp * dp;
      }
      polyline[k + 1] = polyline[k] + std::sqrt(length2);
    }
    double s_last = 0.0;
    for (size_t k = 1, i = 0; k <= count; ++k) {
      double s = 1.0;
      if (k < count) {
        const double at = polyline[k] / polyline.back() * motion.back();
        while (i + 1 < samples && motion[i + 1] < at) {
          ++i;
        }
        const double step = std::max(motion[i + 1] - motion[i], 1e-300);
        s = (static_cast<double>(i) + std::clamp((at - motion[i]) / step, 0.0, 1.0)) /
            static_cast<double>(samples);
      }
      opt_h_[first + k - 1] = std::max(s - s_last, 1e-6) * h;
      s_last = s;
      for (size_t d = 0; d < D; ++d) {
        const auto [v, a] = state(d, s);
        opt_v_[(first + k) * D + d] = v / h;
        opt_a_[(first + k) * D + d] = a / (h * h);
      }
    }
  }

  static WaypointsExact::Start search(Start start) {
    return start == Start::CoarseFast ? WaypointsExact::Start::Near : WaypointsExact::Start::Any;
  }

  //! Write a starting point to opt_v_, opt_a_ and opt_h_
  bool find_start(size_t N, Start start) {
    const size_t S = N + 1, D = num_dofs_;
    if (start == Start::Coarse || start == Start::CoarseFast) {
      return find_coarse_start(N, start);
    }
    std::fill(opt_v_.begin(), opt_v_.end(), 0.0);
    std::fill(opt_a_.begin(), opt_a_.end(), 0.0);
    set_end_states(opt_v_, opt_a_);
    if (start == Start::Stop) {
      stop_at_all_waypoints();
      if (!std::isfinite(evaluate_incumbent_all(S, false))) {
        return false;
      }
      opt_h_ = cur_.t_sync;
      return true;
    }
    const double factor = start == Start::FollowSlower ? 0.9 : 1.0;
    for (size_t d = 0; d < D; ++d) {
      for (size_t u : {d, S * D + d}) {
        opt_v_[u] *= factor;
        opt_a_[u] *= factor * factor;
      }
    }
    path_start_.set_problem(S, D, pos_.data(), limits_.data(), opt_v_.data(), opt_a_.data());
    if (start == Start::FollowFast) {
      path_start_.follow_path_at(1.0, opt_v_.data(), opt_a_.data(), opt_h_.data());
    } else {
      path_start_.follow_path(opt_v_.data(), opt_a_.data(), opt_h_.data());
    }
    // Between two waypoints that nearly coincide, there has to be time to turn. From a much shorter
    // duration, the optimizer needs many steps to get there.
    constexpr double kShortest = 0.01;
    for (size_t k = 0; k < S && S > 1; ++k) {
      const double neighbors = std::min(k > 0 ? opt_h_[k - 1] : kInf, k < N ? opt_h_[k + 1] : kInf);
      opt_h_[k] = std::max(opt_h_[k], kShortest * neighbors);
    }
    if (start == Start::Monotone) {
      follow_h_ = opt_h_;
      set_monotone_states(N);
    }
    return true;
  }

  //! States for the durations opt_h_ that only reverse at a waypoint where the positions do. Next
  //! to a moving start or end, they are fast enough for it.
  void set_monotone_states(size_t N) {
    const size_t D = num_dofs_;
    const auto delta = [&](size_t k, size_t d) { return pos_at(k + 1, d) - pos_at(k, d); };
    for (size_t k = 1; k <= N; ++k) {
      const double tl = opt_h_[k - 1], tr = opt_h_[k];
      for (size_t d = 0; d < D; ++d) {
        const double vl = delta(k - 1, d) / tl, vr = delta(k, d) / tr;
        opt_v_[k * D + d] = vl * vr > 0.0 ? (tl + tr) / (tl / vr + tr / vl) : 0.0;
        opt_a_[k * D + d] = 2.0 * (vr - vl) / (tl + tr);
      }
    }
    // Use a part of the largest acceleration, since it also takes time to reach it
    constexpr double kPart = 0.25;
    // Slow down the velocity v from one side of a section to waypoint k at the other. Returns
    // whether to go on.
    const auto pass = [&](size_t k, size_t section, size_t d, double a_max, double& v) {
      const double dp = delta(section, d), v2 = v * v - 2.0 * kPart * a_max * std::abs(dp);
      double& at = opt_v_[k * D + d];
      if (!(v * dp > 0.0) || !(at * dp > 0.0)) {
        return false;
      }
      const bool faster = v2 > at * at;
      if (faster) {
        at = std::copysign(std::sqrt(v2), v);
      }
      if (D == 1) {  // otherwise, other DoFs can need more time
        opt_h_[section] = std::min(opt_h_[section], 2.0 * dp / (v + at));
      }
      v = at;
      return faster;
    };
    for (size_t d = 0; d < D; ++d) {
      double v = v0_[d];
      for (size_t k = 1; k <= N; ++k) {
        const SectionLimits& l = lim_at(k - 1, d);
        if (!pass(k, k - 1, d, v > 0.0 ? -l.a_min : l.a_max, v)) break;
      }
      v = v1_[d];
      for (size_t k = N; k > 0; --k) {
        const SectionLimits& l = lim_at(k, d);
        if (!pass(k, k, d, v > 0.0 ? l.a_max : -l.a_min, v)) break;
      }
    }
  }

  //! Most linear programs of a solution, they are usually fewer
  static constexpr size_t kSteps = 30;

  //! Cost of the distance from the starting point, which only holds the DoFs that do not limit the
  //! duration
  static constexpr double kStayClose = 1e-5;

  //! Optimize the states and durations in opt_v_, opt_a_ and opt_h_, and use the states for the
  //! incumbent. Returns whether the optimization converged, and the exact profiles exist. They can
  //! take longer than planned. A rough solution does not need them.
  bool run_exact(size_t N, size_t steps, double stay_close = kStayClose,
                 WaypointsExact::Start start = WaypointsExact::Start::Any, double rough = 0.0) {
    const size_t S = N + 1, D = num_dofs_;
    set_end_states(opt_v_, opt_a_);
    exact_.set_problem(S, D, pos_.data(), limits_.data(), bounds_.data());
    const double duration =
        exact_.solve(steps, stay_close, opt_v_.data(), opt_a_.data(), opt_h_.data(), start, rough);
    if (rough > 0.0) {
      return std::isfinite(duration);
    }
    cur_.v = opt_v_;
    cur_.a = opt_a_;
    for (size_t k = 1; k <= N; ++k) {
      for (size_t d = 0; d < D; ++d) {
        project_state(k, d, cv(k, d), ca(k, d));
      }
    }
    const double exact = evaluate_planned(S, opt_h_);
    // If the exact profiles are much faster, the optimizer did not converge
    as_planned_ = exact < duration * (1.0 + 1e-3) && exact > 0.95 * duration;
    // A small violation matters in short sections, where the exact profiles can take much longer
    return std::isfinite(exact) && std::isfinite(duration);
  }

  //! Realize the incumbent with all limits, and keep it if it is the shortest. Returns whether this
  //! did not take longer than planned.
  bool realize_states(size_t N, bool* realized = nullptr) {
    if (realized) *realized = false;
    const size_t S = N + 1;
    double planned = 0.0;
    for (size_t k = 0; k < S; ++k) {
      planned += cur_.t_sync[k];
    }
    if (smoothing_steps_ > 0) {
      smooth_slack_axes(N);
    }
    bool pos_ok = true;
    double duration = kInf;
    if (!realize_incumbent(N, duration, pos_ok)) {
      return false;
    }
    for (size_t k = 0; k < S; ++k) {
      if (has_smooth_section_reversal(k, S, cur_.t_sync[k])) {
        return false;
      }
    }
    if (realized) *realized = true;
    if (duration < best_dur_) {
      keep_result(duration);
    }
    return duration <= planned * (1.0 + 1e-3);
  }

  //! Choose the limits of the distance in WaypointsExact so that the exact profiles for the states
  //! of the incumbent would be at the limit of the path deviation. Returns whether they are within
  //! it. Repeated calls always tighten the limits of the sections that exceed it.
  bool adapt_tube(size_t S, bool repeated = false) {
    std::fill(straight_.begin(), straight_.end(), static_cast<uint8_t>(0));
    constexpr double kMargin = 0.98;
    bool ok = true;
    exact_.tube_distances(cur_.v.data(), cur_.a.data(), cur_.t_sync.data(), tube_distances_.data());
    for (size_t k = 0; k < S; ++k) {
      const double t = realize_section(k);
      const double distance = t < 0.0 ? kInf : eval_section_max_deviation(k, t);
      ok = ok && distance <= dev_lim_ * (1.0 + 1e-6);
      const double ratio =
          std::isfinite(distance) && distance > 0.0 ? tube_distances_[k] / distance : 1.0;
      const double last = tube_[k];
      tube_[k] = dev_lim_ * kMargin * std::clamp(ratio, 0.1, 5.0);
      if (repeated && distance > dev_lim_) {
        tube_[k] = std::min(tube_[k], last * std::max(kMargin * dev_lim_ / distance, 0.3));
      }
    }
    return ok;
  }

  //! Result of the optimizer without the path deviation limit, and without the exact profiles
  struct Candidate {
    WaypointsExact::Turning turning;
    double duration;
    std::vector<double> v, a, h;
  };

  //! Optimize opt_v_, opt_a_ and opt_h_ within the path deviation limit, until the exact profiles
  //! keep it
  bool optimize_within_tube(size_t N) {
    constexpr size_t kMoreSteps = 10;
    constexpr int kRounds = 4;
    bool within = false;
    exact_.set_tube(tube_.data());
    for (int round = 0; round < kRounds && !within; ++round) {
      run_exact(N, round == 0 ? kSteps : kMoreSteps, kStayClose,
                round > 0 ? WaypointsExact::Start::Solution : WaypointsExact::Start::Any);
      if (!std::isfinite(evaluate_planned(N + 1, opt_h_))) {
        break;
      }
      within = adapt_tube(N + 1, true);
      bool realized = false;
      realize_states(N, &realized);
      if (within && !realized) {
        within = false;
      }
    }
    exact_.set_tube(nullptr);
    return within;
  }

  //! Realize a candidate within all limits, and keep it if it is the shortest. Returns whether
  //! other candidates are not necessary.
  bool finish(size_t N, const Candidate& candidate) {
    const size_t S = N + 1;
    cur_.v = candidate.v;
    cur_.a = candidate.a;
    if (!std::isfinite(evaluate_planned(S, candidate.h))) {
      return false;
    }
    if (!has_path_dev_limit_ || dev_lim_ == 0.0 || adapt_tube(S)) {
      return realize_states(N);
    }
    // The motion exceeds the path deviation. One option is to slow it down afterwards. The other is
    // to optimize again within the limit, until the exact profiles keep it.
    realize_states(N);
    opt_v_ = candidate.v;
    opt_a_ = candidate.a;
    opt_h_ = candidate.h;
    exact_.set_turning(candidate.turning);
    if (!optimize_within_tube(N) && find_start(N, Start::Monotone) &&
        best_dur_ > std::accumulate(follow_h_.begin(), follow_h_.end(), 0.0)) {
      // Worse than following the path, which is usually within the limit
      std::fill(tube_.begin(), tube_.end(), dev_lim_);
      optimize_within_tube(N);
    }
    return std::isfinite(best_dur_);
  }

  //! Whether a section takes much longer than along the path or in the coarse motion. Then the
  //! motion may brake, turn around or make a detour that is not necessary.
  bool has_slow_section(const Candidate& candidate) const {
    constexpr double kSlow = 1.3;
    for (size_t k = 0; k < follow_h_.size(); ++k) {
      if (candidate.h[k] > kSlow * follow_h_[k]) {
        return true;
      }
    }
    return false;
  }

  //! Avoid wide detours between the waypoints, if this costs little time
  void shorten_path(size_t N) {
    // The path may be up to 22% longer than the polyline through the waypoints. Otherwise, a part
    // of the distance to a start with a short path is added to the costs. This may take up to 10%
    // more time. The values are documented in docs/guide/zuegig.md.
    constexpr double kMaxLength = 1.22, kMaxDuration = 1.1;
    if (!(path_length_ratio(N + 1) > kMaxLength)) {
      return;
    }
    const double duration = best_dur_;
    const std::vector<Profile> profiles = best_profiles_;
    const std::vector<double> cum_times = best_cum_times_;
    for (const double stay_close : {1e-3, 1e-2, 1e-1}) {
      exact_.set_turning(WaypointsExact::Turning::AtRest);
      if (!find_start(N, Start::Monotone) || !run_exact(N, kSteps, stay_close)) {
        continue;
      }
      best_dur_ = kInf;
      finish(N, {WaypointsExact::Turning::AtRest, 0.0, cur_.v, cur_.a, cur_.t_sync});
      if (best_dur_ <= kMaxDuration * duration && path_length_ratio(N + 1) <= kMaxLength) {
        return;
      }
    }
    best_dur_ = duration;
    best_profiles_ = profiles;
    best_cum_times_ = cum_times;
  }

  //! Try the starting points, until the motion has no slow section or several of them agree
  void optimize(size_t N) {
    using Turning = WaypointsExact::Turning;
    // The first starting point is good enough between states at rest. Otherwise, a single DoF often
    // has more ways to turn around, but is fast to plan.
    const size_t enough = !start_moves_ && !end_moves_ ? 1 : num_dofs_ > 1 ? 2 : 3;
    std::vector<Candidate> candidates;  // not finished, from the longest to the shortest
    size_t same = 0;
    double shortest = kInf;
    const auto finish_best = [&] {
      const Candidate best = std::move(candidates.back());
      candidates.pop_back();
      return finish(N, best);
    };
    // The fast search gets stuck more often next to a moving start or end
    const Start first = start_moves_ || end_moves_ ? Start::Coarse : Start::CoarseFast;
    const Start second = first == Start::Coarse ? Start::CoarseFast : Start::Coarse;
    // Next to position limits, the more cautious way to turn around is easier to realize
    for (const Turning turning : {Turning::AtRest, Turning::Fastest}) {
      for (const Start start : {first, second, Start::Monotone, Start::Follow, Start::FollowFast,
                                Start::Stop, Start::FollowSlower}) {
        exact_.set_turning(turning);
        if (!find_start(N, start) || !run_exact(N, kSteps, kStayClose, search(start))) {
          continue;
        }
        Candidate next{turning, 0.0, cur_.v, cur_.a, cur_.t_sync};
        next.duration = std::accumulate(next.h.begin(), next.h.end(), 0.0);
        if (as_planned_) {
          same = next.duration < (1.0 - 1e-3) * shortest   ? 1
                 : next.duration < (1.0 + 1e-3) * shortest ? same + 1
                                                           : same;
        }
        const bool good = as_planned_ && exact_.converged();
        shortest = std::min(shortest, next.duration);
        candidates.insert(std::upper_bound(candidates.begin(), candidates.end(), next,
                                           [](const Candidate& x, const Candidate& y) {
                                             return x.duration > y.duration;
                                           }),
                          std::move(next));
        if (good && (same >= enough || !has_slow_section(candidates.back())) && finish_best()) {
          return;
        }
      }
      if (!has_pos_limits_) {
        break;
      }
    }
    while (!candidates.empty() && !finish_best()) {
    }
  }

  //! Plan the motion on a straight line as the one of a single DoF. Returns whether there is one.
  bool solve_line(size_t N) {
    const size_t S = N + 1, D = num_dofs_;
    WaypointsSolver line;
    line.has_pos_limits_ = has_pos_limits_;
    line.dev_lim_ = dev_lim_;
    line.has_path_dev_limit_ = has_path_dev_limit_;
    line.allocate(1, N);
    for (size_t k = 0; k <= S; ++k) {
      for (size_t d = 0; d < D; ++d) {
        line.pos_[k] += (pos_at(k, d) - pos_[d]) * line_u_[d];
      }
      line.merged_limits_[k] = line_limits(&merged_limits_[k * D]);
    }
    const auto [p_min, p_max] = std::minmax_element(line.pos_.begin(), line.pos_.end());
    for (size_t k = 0; k < S; ++k) {
      SectionLimits& l = line.limits_[k] = line_limits(&limits_[k * D]);
      l.p_min = std::min(l.p_min, *p_min);
      l.p_max = std::max(l.p_max, *p_max);
    }
    project_on_line(v0_.data(), line.v0_[0]);
    project_on_line(a0_.data(), line.a0_[0]);
    project_on_line(v1_.data(), line.v1_[0]);
    project_on_line(a1_.data(), line.a1_[0]);
    line.start_moves_ = start_moves_;
    line.end_moves_ = end_moves_;
    if (line.plan(N) != Result::Working) {
      return false;
    }
    for (size_t k = 0; k < S; ++k) {
      realize_on_line(k, line.best_profiles_[k]);
    }
    out_cum_times_ = line.best_cum_times_;
    keep_result(line.best_dur_);
    return true;
  }

  //! Motion for the problem in the members, which is stored in best_profiles_ and best_cum_times_
  Result plan(size_t N) {
    compute_waypoint_bounds(N);
    double line_duration = kInf;
    if (num_dofs_ > 1 && detect_line(N + 1) && solve_line(N)) {
      line_duration = best_dur_;
    }
    if (dev_lim_ == 0.0 && num_dofs_ > 1) {
      return std::isfinite(line_duration) ? Result::Working : Result::ErrorPositionalLimits;
    }
    if (std::isfinite(line_duration) && has_single_slowest_dof(N + 1)) {
      return Result::Working;
    }
    // The DoFs can be faster if they do not stay on the line. Otherwise, prefer the line. The gain
    // has to be larger than the tolerance of the optimizer.
    const double to_beat = line_duration * (1.0 - 3e-3);
    if (N > 0) {
      best_dur_ = to_beat;
      optimize(N);
      if (std::isfinite(best_dur_) && !start_moves_ && !end_moves_) {
        shorten_path(N);
      }
    }
    if (N == 0 || best_dur_ == to_beat) {  // still the line
      best_dur_ = line_duration * (1.0 - 1e-9);
    }
    stop_at_all_waypoints();
    const double stopping = evaluate_incumbent_all(N + 1, false);
    if (N > 0 && std::isfinite(best_dur_) && !(stopping < best_dur_)) {
      return Result::Working;
    }
    Result status = Result::ErrorExecutionTimeCalculation;
    if (std::isfinite(stopping)) {
      double duration = kInf;
      bool pos_ok = true;
      if (realize_incumbent(N, duration, pos_ok)) {
        if (duration < best_dur_) {
          keep_result(duration);
        }
      } else {
        status = pos_ok ? Result::ErrorSynchronizationCalculation : Result::ErrorPositionalLimits;
      }
    }
    return std::isfinite(best_dur_) ? Result::Working : status;
  }

  Result solve(const WaypointsProblem& problem, const size_t* waypoints, const size_t* sections,
               size_t S, WaypointsSolution& solution) {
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
    std::fill(merged_limits_.begin(), merged_limits_.end(), kNoLimits);
    for (size_t k = 1; k < S; ++k) {
      for (size_t i = sections[k - 1] + 1; i < sections[k]; ++i) {
        for (size_t d = 0; d < D; ++d) {
          merge_limits(merged_limits_[k * D + d], problem.limits[i * D + d]);
        }
      }
    }
    const auto set_state = [&](const WaypointsState& state, double* v, double* a, size_t k,
                               double direction) {
      if (state.v.empty()) {
        return false;
      }
      std::copy_n(state.v.begin(), D, v);
      std::copy_n(state.a.begin(), D, a);
      for (size_t d = 0; d < D; ++d) {
        allow_state(v[d], a[d], direction, lim_at(k, d));
      }
      const auto moves = [](double x) { return x != 0.0; };
      return std::any_of(v, v + D, moves) || std::any_of(a, a + D, moves);
    };
    if (waypoints[0] == 0) {
      start_moves_ = set_state(problem.start, v0_.data(), a0_.data(), 0, 1.0);
    }
    if ((waypoints[S] + 1) * D == problem.positions.size()) {
      end_moves_ = set_state(problem.end, v1_.data(), a1_.data(), N, -1.0);
    }

    const Result status = plan(N);
    if (status != Result::Working) {
      return status;
    }
    const double t_start =
        solution.cumulative_times.empty() ? 0.0 : solution.cumulative_times.back();
    for (const double t : best_cum_times_) {
      solution.cumulative_times.push_back(t_start + t);
    }
    solution.profiles.insert(solution.profiles.end(), best_profiles_.begin(), best_profiles_.end());
    return Result::Working;
  }
};

//! Whether the direction of the path changes at waypoint b, between a and c
bool is_corner(const WaypointsProblem& problem, size_t a, size_t b, size_t c, bool exact) {
  const size_t D = problem.num_dofs;
  double l2_l = 0.0, l2_r = 0.0, dot_lr = 0.0;
  for (size_t d = 0; d < D; ++d) {
    const double p = problem.positions[b * D + d];
    const double dl = p - problem.positions[a * D + d];
    const double dr = problem.positions[c * D + d] - p;
    l2_l += dl * dl;
    l2_r += dr * dr;
    dot_lr += dl * dr;
  }
  if (!exact) {
    // Turns of less than 1.4e-5 rad are rounding errors
    return dot_lr < (1.0 - 1e-10) * std::sqrt(l2_l) * std::sqrt(l2_r);
  }
  if (!(l2_l > 0.0 && l2_r > 0.0)) {
    return false;
  }
  if (dot_lr <= 0.0) {
    return true;
  }
  // Match project_on_line's 1e-11 sine tolerance (1 - 1e-22 vanishes in double)
  const double proj = dot_lr / l2_l;
  double perp2 = 0.0;
  for (size_t d = 0; d < D; ++d) {
    const double p = problem.positions[b * D + d];
    const double dl = p - problem.positions[a * D + d];
    const double dr = problem.positions[c * D + d] - p;
    const double e = dr - proj * dl;
    perp2 += e * e;
  }
  return perp2 > 1e-22 * l2_r;
}

}  // namespace

WaypointsSolution solve_waypoints(const WaypointsProblem& problem) {
  WaypointsSolution solution;
  const std::vector<size_t> kept = WaypointsSolver::merge_duplicates(problem, solution.sections);
  // Without deviation, the motion stops at all corners. The straight lines between them are
  // independent.
  const bool split = problem.max_path_deviation == 0.0 && problem.num_dofs > 1;
  solution.status = Result::Working;
  if (!solution.sections.empty()) {
    solution.violation = WaypointsSolver::find_end_state_violation(problem, solution.sections);
    if (solution.violation) {
      solution.status = Result::ErrorInvalidInput;
    }
  }
  for (size_t first = 0, last = 0; first + 1 < kept.size() && solution.status == Result::Working;
       first = last) {
    last = split ? first + 1 : kept.size() - 1;
    while (last + 1 < kept.size() &&
           !is_corner(problem, kept[last - 1], kept[last], kept[last + 1], split)) {
      ++last;
    }
    solution.status = WaypointsSolver{}.solve(problem, &kept[first], &solution.sections[first],
                                              last - first, solution);
    if (split && solution.status == Result::ErrorPositionalLimits && last - first > 1) {
      solution.status = Result::Working;
      for (size_t i = first; i < last && solution.status == Result::Working; ++i) {
        solution.status =
            WaypointsSolver{}.solve(problem, &kept[i], &solution.sections[i], 1, solution);
      }
    }
  }
  return solution;
}

}  // namespace vegam::detail::zuegig
