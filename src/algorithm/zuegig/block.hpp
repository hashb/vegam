#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>

#include "profile.hpp"


namespace zuegig {

//! Which times are possible for synchronization?
class Block {
    template<size_t N>
    inline static void remove_profile(std::array<Profile, N>& valid_profiles, size_t& valid_profile_counter, size_t index) {
        for (size_t i = index; i < valid_profile_counter - 1; ++i) {
            valid_profiles[i] = valid_profiles[i + 1];
        }
        valid_profile_counter -= 1;
    }

public:
    struct Interval {
        double left {0.0}, right {0.0}; // [s]
        Profile profile; // Profile corresponding to right (end) time

        explicit Interval(double left, double right): left(left), right(right) { }

        explicit Interval(const Profile& profile_left, const Profile& profile_right) {
            const double left_duration = profile_left.t_sum.back() + profile_left.brake.duration;
            const double right_duration = profile_right.t_sum.back() + profile_right.brake.duration;
            if (left_duration < right_duration) {
                left = left_duration;
                right = right_duration;
                profile = profile_right;
            } else {
                left = right_duration;
                right = left_duration;
                profile = profile_left;
            }
        };
    };

    void set_min_profile(const Profile& profile) {
        p_min = profile;
        t_min = p_min.t_sum.back() + p_min.brake.duration;
        a = std::nullopt;
        b = std::nullopt;
    }

    Profile p_min; // Save min profile so that it doesn't need to be recalculated in Step2
    double t_min {0.0}; // [s]

    // Max. 2 intervals can be blocked: called a and b with corresponding profiles, order does not matter
    std::optional<Interval> a, b;

    template<size_t N, bool numerical_robust = true>
    static bool calculate_block(Block& block, std::array<Profile, N>& valid_profiles, size_t valid_profile_counter) {
        // A symmetric reversal (e.g. pd = 0, vf = -v0, af = a0) has double roots which are found in both directions. Two
        // such pairs leave three distinct profiles.
        if (valid_profile_counter == 5) {
            std::array<size_t, 2> duplicates {};
            size_t number_duplicates = 0;
            for (size_t j = 1; j < 5; ++j) {
                for (size_t i = 0; i < j; ++i) {
                    const double ti = valid_profiles[i].t_sum.back(), tj = valid_profiles[j].t_sum.back();
                    if (valid_profiles[i].direction != valid_profiles[j].direction
                        && std::abs(ti - tj) < 256 * std::numeric_limits<double>::epsilon() * std::max({1.0, std::abs(ti), std::abs(tj)})) {
                        if (number_duplicates < 2) {
                            duplicates[number_duplicates] = j;
                        }
                        ++number_duplicates;
                        break;
                    }
                }
            }
            if (number_duplicates == 2) {
                remove_profile<N>(valid_profiles, valid_profile_counter, duplicates[1]);
                remove_profile<N>(valid_profiles, valid_profile_counter, duplicates[0]);
            }
        }

        if (valid_profile_counter == 1) {
            block.set_min_profile(valid_profiles[0]);
            return true;

        } else if (valid_profile_counter == 2) {
            const double t_scale = std::max({1.0, std::abs(valid_profiles[0].t_sum.back()), std::abs(valid_profiles[1].t_sum.back())});
            if (std::abs(valid_profiles[0].t_sum.back() - valid_profiles[1].t_sum.back()) < 8 * std::numeric_limits<double>::epsilon() * t_scale) {
                block.set_min_profile(valid_profiles[0]);
                return true;
            }

            if constexpr (numerical_robust) {
                const size_t idx_min = (valid_profiles[0].t_sum.back() < valid_profiles[1].t_sum.back()) ? 0 : 1;
                const size_t idx_else_1 = (idx_min + 1) % 2;

                block.set_min_profile(valid_profiles[idx_min]);
                block.a = Interval(valid_profiles[idx_min], valid_profiles[idx_else_1]);
                return true;
            }

        // Only happens due to numerical issues
        } else if (valid_profile_counter == 4) {
            // Find the closest opposite-direction duplicate pair among all 4 profiles.
            size_t best_j = N;
            double best_rel = std::numeric_limits<double>::infinity();
            for (size_t i = 0; i < 4; ++i) {
                for (size_t j = i + 1; j < 4; ++j) {
                    if (valid_profiles[i].direction == valid_profiles[j].direction) {
                        continue;
                    }
                    const double ti = valid_profiles[i].t_sum.back();
                    const double tj = valid_profiles[j].t_sum.back();
                    const double scale = std::max({1.0, std::abs(ti), std::abs(tj)});
                    const double rel = std::abs(ti - tj) / scale;
                    if (rel < best_rel) {
                        best_rel = rel;
                        best_j = j;
                    }
                }
            }
            if (best_j < N && best_rel < 256 * std::numeric_limits<double>::epsilon()) {
                remove_profile<N>(valid_profiles, valid_profile_counter, best_j);
            } else {
                return false;
            }

        } else if (valid_profile_counter % 2 == 0) {
            return false;
        }

        // Find index of fastest profile
        const auto idx_min_it = std::min_element(valid_profiles.cbegin(), valid_profiles.cbegin() + valid_profile_counter, [](const Profile& a, const Profile& b) { return a.t_sum.back() < b.t_sum.back(); });
        const size_t idx_min = std::distance(valid_profiles.cbegin(), idx_min_it);

        block.set_min_profile(valid_profiles[idx_min]);

        if (valid_profile_counter == 3) {
            const size_t idx_else_1 = (idx_min + 1) % 3;
            const size_t idx_else_2 = (idx_min + 2) % 3;

            block.a = Interval(valid_profiles[idx_else_1], valid_profiles[idx_else_2]);
            return true;

        } else if (valid_profile_counter == 5) {
            const size_t idx_else_1 = (idx_min + 1) % 5;
            const size_t idx_else_2 = (idx_min + 2) % 5;
            const size_t idx_else_3 = (idx_min + 3) % 5;
            const size_t idx_else_4 = (idx_min + 4) % 5;

            if (valid_profiles[idx_else_1].direction == valid_profiles[idx_else_2].direction) {
                block.a = Interval(valid_profiles[idx_else_1], valid_profiles[idx_else_2]);
                block.b = Interval(valid_profiles[idx_else_3], valid_profiles[idx_else_4]);
            } else {
                block.a = Interval(valid_profiles[idx_else_1], valid_profiles[idx_else_4]);
                block.b = Interval(valid_profiles[idx_else_2], valid_profiles[idx_else_3]);
            }
            return true;
        }

        return false;
    }

    inline bool is_blocked(double t) const {
        return (t < t_min) || (a && a->left < t && t < a->right) || (b && b->left < t && t < b->right);
    }

    const Profile& get_profile(double t) const {
        if (b && t >= b->right) {
            return b->profile;
        }
        if (a && t >= a->right) {
            return a->profile;
        }
        return p_min;
    }
};

} // namespace zuegig
