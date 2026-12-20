#ifndef VEGAM_ALGORITHM_HARD_CONSTRAINT_ROWS_HPP
#define VEGAM_ALGORITHM_HARD_CONSTRAINT_ROWS_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include "solver/banded_lp.hpp"

namespace vegam::algorithm::detail {

// Screen rows on the same four columns against a small set of retained rows.
// All coefficients are normalized to max |a_i| = 1. For a given dominant
// coefficient (index and sign), keep the tightest row at the box midpoint.
// A retained row `h.z <= d` implies a candidate row `a.z <= b` throughout the
// variable box whenever `d + max_box (a - h).z <= b`.
// Only these proven redundancies are discarded.
class HardConstraintRows {
 public:
  using Coefficients = std::array<value_type, solver::BandedLP::kWidth>;

  HardConstraintRows() = default;

  HardConstraintRows(solver::BandedLP& lp, const Vector& lower, const Vector& upper,
                     const Vector& scale) {
    reset(lp, lower, upper, scale);
  }

  void reset(solver::BandedLP& lp, const Vector& lower, const Vector& upper, const Vector& scale) {
    lp_ = &lp;
    const Eigen::Index n = scale.size();
    lower_.resize(n);
    upper_.resize(n);
    for (Eigen::Index col = 0; col < n; ++col) {
      const value_type invS = 1.0 / scale[col];
      lower_[col] = lower[col] * invS;
      upper_[col] = upper[col] * invS;
    }
    lp_->setVariableBounds(lower_, upper_);
    for (auto& bucket : buckets_) bucket.clear();
    start_ = -1;
  }

  void add(Eigen::Index start, const Coefficients& a, value_type rhs) {
    if (start != start_) openGroup(start);
    addToCurrent(a, rhs);
  }

  // Caller guarantees `start` matches the currently open group (or calls openGroup first).
  void addInOpenGroup(Eigen::Index start, const Coefficients& a, value_type rhs) {
    if (start != start_) openGroup(start);
    addToCurrent(a, rhs);
  }

  // Fast path when the caller has already normalized `a` (max |a_i| = 1) and computed
  // its midpoint slack and dominant-axis bucket key.
  void addNormalized(Eigen::Index start, const Coefficients& a, value_type rhs, value_type slack,
                     int key) {
    if (start != start_) openGroup(start);
    auto& bucket = buckets_[static_cast<std::size_t>(key)];
    if (bucket.empty()) {
      bestIdx_[static_cast<std::size_t>(key)] = 0;
      bucket.push_back({a, rhs, slack});
      return;
    }
    const Row& best = bucket[bestIdx_[static_cast<std::size_t>(key)]];
    if (slack < best.slack) {
      bestIdx_[static_cast<std::size_t>(key)] = bucket.size();
      bucket.push_back({a, rhs, slack});
      return;
    }
    if (implies(best, a, rhs, slack)) return;
    bucket.push_back({a, rhs, slack});
  }

  // Emit the last group too, before solving the LP.
  void flush() {
    if (start_ < 0) return;
    constexpr std::size_t kMaxRefs = 8;
    const value_type half0 = half_[0], half1 = half_[1], half2 = half_[2], half3 = half_[3];
    auto impliesLocal = [&](const Row& kept, const Row& row) {
      const value_type s =
          std::abs(row.a[0] - kept.a[0]) * half0 + std::abs(row.a[1] - kept.a[1]) * half1 +
          std::abs(row.a[2] - kept.a[2]) * half2 + std::abs(row.a[3] - kept.a[3]) * half3;
      const value_type mag =
          std::abs(kept.rhs) + std::abs(row.rhs) + std::abs(kept.slack) + std::abs(row.slack) + s;
      // Keep near ties, including rows separated only by roundoff.
      return (row.slack - kept.slack) - s > 1e-8 * (1 + mag);
    };
    Row refs[kMaxRefs];
    for (int key = 0; key < 2 * solver::BandedLP::kWidth; ++key) {
      auto& bucket = buckets_[static_cast<std::size_t>(key)];
      if (bucket.empty()) continue;
      const std::size_t b = bestIdx_[static_cast<std::size_t>(key)];
      const Row bestRow = bucket[b];
      lp_->addRow(start_, bestRow.a.data(), bestRow.rhs);
      if (bucket.size() == 1) {
        bucket.clear();
        continue;
      }
      // Compact non-dominated candidates (excluding bestRow) in place.
      std::size_t keepCount = 0;
      for (std::size_t i = 0; i < bucket.size(); ++i) {
        if (i == b || impliesLocal(bestRow, bucket[i])) continue;
        bucket[keepCount++] = bucket[i];
      }
      if (keepCount == 0) {
        bucket.clear();
        continue;
      }
      if (keepCount == 1) {
        lp_->addRow(start_, bucket[0].a.data(), bucket[0].rhs);
        bucket.clear();
        continue;
      }
      if (keepCount <= 24) {
        // Inline insertion sort avoids introsort setup for small per-key buckets.
        for (std::size_t i = 1; i < keepCount; ++i) {
          const Row v = bucket[i];
          std::size_t j = i;
          while (j > 0 && bucket[j - 1].slack > v.slack) {
            bucket[j] = bucket[j - 1];
            --j;
          }
          bucket[j] = v;
        }
      } else {
        std::sort(bucket.begin(), bucket.begin() + static_cast<std::ptrdiff_t>(keepCount),
                  [](const Row& r1, const Row& r2) { return r1.slack < r2.slack; });
      }
      std::size_t nRefs = 0;
      for (std::size_t i = 0; i < keepCount; ++i) {
        const Row& row = bucket[i];
        bool dominated = false;
        for (std::size_t r = 0; r < nRefs; ++r) {
          if (impliesLocal(refs[r], row)) {
            dominated = true;
            break;
          }
        }
        if (dominated) continue;
        lp_->addRow(start_, row.a.data(), row.rhs);
        if (nRefs < kMaxRefs) refs[nRefs++] = row;
      }
      bucket.clear();
    }
    start_ = -1;
  }

 private:
  void openGroup(Eigen::Index start) {
    flush();
    start_ = start;
    const Eigen::Index n = lower_.size();
    for (int i = 0; i < solver::BandedLP::kWidth; ++i) {
      const Eigen::Index col = start + i;
      const value_type lo = col < n ? lower_[col] : 0;
      const value_type hi = col < n ? upper_[col] : 0;
      mid_[i] = (lo + hi) * 0.5;
      half_[i] = (hi - lo) * 0.5;
    }
    bestIdx_.fill(0);
  }

  struct Row {
    Coefficients a;
    value_type rhs, slack;
  };

  bool implies(const Row& kept, const Coefficients& a, value_type rhs, value_type slack) const {
    const value_type s =
        std::abs(a[0] - kept.a[0]) * half_[0] + std::abs(a[1] - kept.a[1]) * half_[1] +
        std::abs(a[2] - kept.a[2]) * half_[2] + std::abs(a[3] - kept.a[3]) * half_[3];
    const value_type mag =
        std::abs(kept.rhs) + std::abs(rhs) + std::abs(kept.slack) + std::abs(slack) + s;
    return (slack - kept.slack) - s > 1e-8 * (1 + mag);
  }

  void addToCurrent(const Coefficients& a, value_type rhs) {
    int axis = 0;
    value_type maxa = std::abs(a[0]);
    for (int i = 1; i < solver::BandedLP::kWidth; ++i) {
      const value_type ai = std::abs(a[i]);
      if (ai > maxa) {
        maxa = ai;
        axis = i;
      }
    }
    const value_type slack =
        rhs - (a[0] * mid_[0] + a[1] * mid_[1] + a[2] * mid_[2] + a[3] * mid_[3]);
    const int key = 2 * axis + (a[axis] < 0);
    auto& bucket = buckets_[static_cast<std::size_t>(key)];
    if (bucket.empty()) {
      bestIdx_[static_cast<std::size_t>(key)] = 0;
      bucket.push_back({a, rhs, slack});
      return;
    }
    const Row& best = bucket[bestIdx_[static_cast<std::size_t>(key)]];
    if (slack < best.slack) {
      bestIdx_[static_cast<std::size_t>(key)] = bucket.size();
      bucket.push_back({a, rhs, slack});
      return;
    }
    if (implies(best, a, rhs, slack)) return;
    bucket.push_back({a, rhs, slack});
  }

  solver::BandedLP* lp_ = nullptr;
  Vector lower_, upper_;
  Eigen::Index start_ = -1;
  Coefficients mid_{}, half_{};
  std::array<std::size_t, 2 * solver::BandedLP::kWidth> bestIdx_{};
  std::array<std::vector<Row>, 2 * solver::BandedLP::kWidth> buckets_;
};

}  // namespace vegam::algorithm::detail

#endif  // VEGAM_ALGORITHM_HARD_CONSTRAINT_ROWS_HPP
