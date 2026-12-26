#ifndef VEGAM_ALGORITHM_HARD_CONSTRAINT_ROWS_HPP
#define VEGAM_ALGORITHM_HARD_CONSTRAINT_ROWS_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include "solver/banded_lp.hpp"

namespace vegam::detail {

// Screens 4-column LP rows (normalized to max |a_i| = 1) per dominant signed axis, dropping only
// candidates proven redundant throughout the scaled variable box: d + max_box (a - h).z <= b.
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
    dirtyMask_ = 0;
    start_ = -1;
  }

  void add(Eigen::Index start, const Coefficients& a, value_type rhs) {
    if (start != start_) openGroup(start);
    int axis = 0;
    value_type maxa = std::abs(a[0]);
    for (int i = 1; i < solver::BandedLP::kWidth; ++i)
      if (const value_type ai = std::abs(a[i]); ai > maxa) {
        maxa = ai;
        axis = i;
      }
    const value_type slack =
        rhs - (a[0] * mid_[0] + a[1] * mid_[1] + a[2] * mid_[2] + a[3] * mid_[3]);
    addNormalized(start, a, rhs, slack, 2 * axis + (a[axis] < 0));
  }

  void addNormalized(Eigen::Index start, const Coefficients& a, value_type rhs, value_type slack,
                     int key) {
    if (start != start_) openGroup(start);
    const std::size_t ukey = static_cast<std::size_t>(key);
    auto& bucket = buckets_[ukey];
    if (bucket.empty()) {
      dirtyMask_ |= static_cast<unsigned>(1u << key);
      bestIdx_[ukey] = 0;
      bucket.push_back({a, rhs, slack});
      return;
    }
    const Row& best = bucket[bestIdx_[ukey]];
    if (slack < best.slack) {
      bestIdx_[ukey] = bucket.size();
      bucket.push_back({a, rhs, slack});
    } else if (!implies(best, a, rhs, slack)) {
      bucket.push_back({a, rhs, slack});
    }
  }

  void flush() {
    if (start_ < 0) return;
    constexpr std::size_t kMaxRefs = 8;
    Row refs[kMaxRefs];
    unsigned mask = dirtyMask_;
    dirtyMask_ = 0;
    while (mask) {
#if defined(__GNUC__) || defined(__clang__)
      const int key = __builtin_ctz(mask);
#else
      int key = 0;
      while (((mask >> key) & 1u) == 0) ++key;
#endif
      mask &= mask - 1;
      auto& bucket = buckets_[static_cast<std::size_t>(key)];
      const std::size_t b = bestIdx_[static_cast<std::size_t>(key)];
      const Row bestRow = bucket[b];
      lp_->addRow(start_, bestRow.a.data(), bestRow.rhs);
      std::size_t keep = 0;
      for (std::size_t i = 0; i < bucket.size(); ++i)
        if (i != b && !implies(bestRow, bucket[i].a, bucket[i].rhs, bucket[i].slack))
          bucket[keep++] = bucket[i];
      auto rowLess = [](const Row& r1, const Row& r2) {
        if (r1.slack != r2.slack) return r1.slack < r2.slack;
        if (r1.rhs != r2.rhs) return r1.rhs < r2.rhs;
        return r1.a < r2.a;
      };
      if (keep <= 24) {
        for (std::size_t i = 1; i < keep; ++i) {
          const Row v = bucket[i];
          std::size_t j = i;
          while (j > 0 && rowLess(v, bucket[j - 1])) {
            bucket[j] = bucket[j - 1];
            --j;
          }
          bucket[j] = v;
        }
      } else {
        std::sort(bucket.begin(), bucket.begin() + static_cast<std::ptrdiff_t>(keep), rowLess);
      }
      std::size_t nRefs = 0;
      for (std::size_t i = 0; i < keep; ++i) {
        const Row& row = bucket[i];
        bool dominated = false;
        for (std::size_t r = 0; r < nRefs && !dominated; ++r)
          dominated = implies(refs[r], row.a, row.rhs, row.slack);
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
      const value_type lo = col < n ? lower_[col] : 0, hi = col < n ? upper_[col] : 0;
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
    const value_type diff = slack - kept.slack;
    if (!(diff > 0)) return false;
    const value_type s =
        std::abs(a[0] - kept.a[0]) * half_[0] + std::abs(a[1] - kept.a[1]) * half_[1] +
        std::abs(a[2] - kept.a[2]) * half_[2] + std::abs(a[3] - kept.a[3]) * half_[3];
    if (diff <= s) return false;
    const value_type mag =
        std::abs(kept.rhs) + std::abs(rhs) + std::abs(kept.slack) + std::abs(slack) + s;
    return diff - s > 1e-8 * (1 + mag);
  }

  solver::BandedLP* lp_ = nullptr;
  Vector lower_, upper_;
  Eigen::Index start_ = -1;
  unsigned dirtyMask_ = 0;
  Coefficients mid_{}, half_{};
  std::array<std::size_t, 2 * solver::BandedLP::kWidth> bestIdx_{};
  std::array<std::vector<Row>, 2 * solver::BandedLP::kWidth> buckets_;
};

}  // namespace vegam::detail

#endif  // VEGAM_ALGORITHM_HARD_CONSTRAINT_ROWS_HPP
