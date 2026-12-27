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

  void openGroup(Eigen::Index start) {
    if (start == start_) return;
    flush();
    start_ = start;
    const Eigen::Index n = lower_.size();
    midL1_ = 0;
    for (int i = 0; i < solver::BandedLP::kWidth; ++i) {
      const Eigen::Index col = start + i;
      const value_type lo = col < n ? lower_[col] : 0, hi = col < n ? upper_[col] : 0;
      mid_[i] = (lo + hi) * 0.5;
      half_[i] = (hi - lo) * 0.5;
      midL1_ += std::abs(mid_[i]);
    }
  }

  static void dominantAxis(const Coefficients& a, int& axis, value_type& maxabs) {
    const value_type a0 = std::abs(a[0]), a1 = std::abs(a[1]), a2 = std::abs(a[2]),
                     a3 = std::abs(a[3]);
    const bool p01 = a1 > a0, p23 = a3 > a2;
    const value_type m01 = p01 ? a1 : a0, m23 = p23 ? a3 : a2;
    axis = m23 > m01 ? (p23 ? 3 : 2) : (p01 ? 1 : 0);
    maxabs = m23 > m01 ? m23 : m01;
  }

  void add(Eigen::Index start, const Coefficients& a, value_type rhs) {
    if (start != start_) openGroup(start);
    int axis;
    value_type maxa;
    dominantAxis(a, axis, maxa);
    if (maxa == 0) return;
    const value_type slack =
        rhs - (a[0] * mid_[0] + a[1] * mid_[1] + a[2] * mid_[2] + a[3] * mid_[3]);
    addPreNormalized(a, slack, maxa, 2 * axis + (a[axis] < 0));
  }

  void addPreNormalized(const Coefficients& s, value_type rawSlack, value_type maxabs, int key) {
    const std::size_t ukey = static_cast<std::size_t>(key);
    const unsigned bit = 1u << key;
    if (!(dirtyMask_ & bit)) {
      const value_type inv = 1.0 / maxabs;
      dirtyMask_ |= bit;
      best_[ukey] = {{s[0] * inv, s[1] * inv, s[2] * inv, s[3] * inv}, rawSlack * inv};
      bestTol_[ukey] = 1 + std::abs(best_[ukey].slack) + 2 * midL1_;
      return;
    }
    const Row& best = best_[ukey];
    const value_type diff = rawSlack - best.slack * maxabs;
    if (diff > 0) {
      const value_type sv = std::abs(s[0] - best.a[0] * maxabs) * half_[0] +
                            std::abs(s[1] - best.a[1] * maxabs) * half_[1] +
                            std::abs(s[2] - best.a[2] * maxabs) * half_[2] +
                            std::abs(s[3] - best.a[3] * maxabs) * half_[3];
      if (diff > sv && diff - sv > 1e-8 * (maxabs * bestTol_[ukey] + std::abs(rawSlack) + sv))
        return;
    }
    const value_type inv = 1.0 / maxabs;
    const Row row{{s[0] * inv, s[1] * inv, s[2] * inv, s[3] * inv}, rawSlack * inv};
    auto& bucket = buckets_[ukey];
    if (row.slack < best.slack) {
      if (!implies(row, best.a, best.slack)) bucket.push_back(best);
      best_[ukey] = row;
      bestTol_[ukey] = 1 + std::abs(row.slack) + 2 * midL1_;
    } else {
      bucket.push_back(row);
    }
  }

  void flush() {
    if (start_ < 0) return;
    constexpr std::size_t kMaxRefs = 8;
    Row refs[kMaxRefs];
    auto emit = [&](const Row& r) {
      lp_->addRow(
          start_, r.a.data(),
          r.slack + r.a[0] * mid_[0] + r.a[1] * mid_[1] + r.a[2] * mid_[2] + r.a[3] * mid_[3]);
    };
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
      const std::size_t ukey = static_cast<std::size_t>(key);
      const Row bestRow = best_[ukey];
      emit(bestRow);
      auto& bucket = buckets_[ukey];
      if (bucket.empty()) continue;
      if (bucket.size() == 1) {
        if (!implies(bestRow, bucket[0].a, bucket[0].slack)) emit(bucket[0]);
        bucket.clear();
        continue;
      }
      std::size_t keep = 0;
      for (std::size_t i = 0; i < bucket.size(); ++i)
        if (!implies(bestRow, bucket[i].a, bucket[i].slack)) bucket[keep++] = bucket[i];
      if (keep > 1) {
        if (keep <= 24) {
          for (std::size_t i = 1; i < keep; ++i) {
            const Row v = bucket[i];
            std::size_t j = i;
            for (; j > 0 && v.slack < bucket[j - 1].slack; --j) bucket[j] = bucket[j - 1];
            bucket[j] = v;
          }
        } else {
          std::sort(bucket.begin(), bucket.begin() + static_cast<std::ptrdiff_t>(keep),
                    [](const Row& r1, const Row& r2) { return r1.slack < r2.slack; });
        }
      }
      std::size_t nRefs = 0;
      for (std::size_t i = 0; i < keep; ++i) {
        const Row& row = bucket[i];
        bool dominated = false;
        for (std::size_t r = 0; r < nRefs && !dominated; ++r)
          dominated = implies(refs[r], row.a, row.slack);
        if (dominated) continue;
        emit(row);
        if (nRefs < kMaxRefs) refs[nRefs++] = row;
      }
      bucket.clear();
    }
    start_ = -1;
  }

 private:
  struct Row {
    Coefficients a;
    value_type slack;
  };

  bool implies(const Row& kept, const Coefficients& a, value_type slack) const {
    const value_type diff = slack - kept.slack;
    if (!(diff > 0)) return false;
    const value_type s =
        std::abs(a[0] - kept.a[0]) * half_[0] + std::abs(a[1] - kept.a[1]) * half_[1] +
        std::abs(a[2] - kept.a[2]) * half_[2] + std::abs(a[3] - kept.a[3]) * half_[3];
    if (diff <= s) return false;
    const value_type mag = std::abs(kept.slack) + std::abs(slack) + 2 * midL1_ + s;
    return diff - s > 1e-8 * (1 + mag);
  }

  solver::BandedLP* lp_ = nullptr;
  Vector lower_, upper_;
  Eigen::Index start_ = -1;
  unsigned dirtyMask_ = 0;
  Coefficients mid_{}, half_{};
  value_type midL1_ = 0;
  std::array<Row, 2 * solver::BandedLP::kWidth> best_{};
  std::array<value_type, 2 * solver::BandedLP::kWidth> bestTol_{};
  std::array<std::vector<Row>, 2 * solver::BandedLP::kWidth> buckets_;
};

}  // namespace vegam::detail

#endif  // VEGAM_ALGORITHM_HARD_CONSTRAINT_ROWS_HPP
