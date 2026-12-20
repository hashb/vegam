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
    const Coefficients up{1, 0, 0, 0}, down{-1, 0, 0, 0};
    for (Eigen::Index col = 0; col < n; ++col) {
      const value_type invS = 1.0 / scale[col];
      const value_type lo = lower[col] * invS;
      const value_type hi = upper[col] * invS;
      lower_[col] = lo;
      upper_[col] = hi;
      lp_->addRow(col, up.data(), hi);
      lp_->addRow(col, down.data(), -lo);
    }
    rows_.clear();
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

  // Emit the last group too, before solving the LP.
  void flush() {
    if (rows_.empty()) {
      start_ = -1;
      return;
    }
    constexpr std::size_t kMaxRefs = 8;
    const value_type l0 = lo_[0], l1 = lo_[1], l2 = lo_[2], l3 = lo_[3];
    const value_type h0 = hi_[0], h1 = hi_[1], h2 = hi_[2], h3 = hi_[3];
    auto impliesLocal = [&](const Row& kept, const Row& row) {
      const value_type d0 = row.a[0] - kept.a[0];
      const value_type d1 = row.a[1] - kept.a[1];
      const value_type d2 = row.a[2] - kept.a[2];
      const value_type d3 = row.a[3] - kept.a[3];
      const value_type t0 = d0 * (d0 < 0 ? l0 : h0);
      const value_type t1 = d1 * (d1 < 0 ? l1 : h1);
      const value_type t2 = d2 * (d2 < 0 ? l2 : h2);
      const value_type t3 = d3 * (d3 < 0 ? l3 : h3);
      const value_type bound = kept.rhs + (t0 + t1) + (t2 + t3);
      const value_type mag = std::abs(kept.rhs) + std::abs(row.rhs) +
                             (std::abs(t0) + std::abs(t1)) + (std::abs(t2) + std::abs(t3));
      // Keep near ties, including rows separated only by roundoff.
      return row.rhs - bound > 1e-8 * (1 + mag);
    };
    for (auto& bucket : survivors_) bucket.clear();
    const Eigen::Index n = static_cast<Eigen::Index>(rows_.size());
    for (Eigen::Index i = 0; i < n; ++i) {
      const Row& row = rows_[static_cast<std::size_t>(i)];
      const Eigen::Index b = best_[row.key];
      if (i == b || impliesLocal(rows_[static_cast<std::size_t>(b)], row)) continue;
      survivors_[row.key].push_back(i);
    }
    Row refs[kMaxRefs];
    for (int key = 0; key < 2 * solver::BandedLP::kWidth; ++key) {
      const Eigen::Index b = best_[key];
      if (b < 0) continue;
      const Row& bestRow = rows_[static_cast<std::size_t>(b)];
      lp_->addRow(start_, bestRow.a.data(), bestRow.rhs);
      auto& bucket = survivors_[key];
      if (bucket.empty()) continue;
      if (bucket.size() == 1) {
        const Row& row = rows_[static_cast<std::size_t>(bucket[0])];
        lp_->addRow(start_, row.a.data(), row.rhs);
        continue;
      }
      if (bucket.size() <= 24) {
        // Inline insertion sort avoids introsort setup for small per-key buckets.
        for (std::size_t i = 1; i < bucket.size(); ++i) {
          const Eigen::Index v = bucket[i];
          const value_type vs = rows_[static_cast<std::size_t>(v)].slack;
          std::size_t j = i;
          while (j > 0 && rows_[static_cast<std::size_t>(bucket[j - 1])].slack > vs) {
            bucket[j] = bucket[j - 1];
            --j;
          }
          bucket[j] = v;
        }
      } else {
        std::sort(bucket.begin(), bucket.end(), [&](Eigen::Index i1, Eigen::Index i2) {
          return rows_[static_cast<std::size_t>(i1)].slack <
                 rows_[static_cast<std::size_t>(i2)].slack;
        });
      }
      std::size_t nRefs = 0;
      for (Eigen::Index idx : bucket) {
        const Row& row = rows_[static_cast<std::size_t>(idx)];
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
    }
    rows_.clear();
    start_ = -1;
  }

 private:
  void openGroup(Eigen::Index start) {
    flush();
    start_ = start;
    const Eigen::Index n = lower_.size();
    for (int i = 0; i < solver::BandedLP::kWidth; ++i) {
      const Eigen::Index col = start + i;
      lo_[i] = col < n ? lower_[col] : 0;
      hi_[i] = col < n ? upper_[col] : 0;
      mid_[i] = (lo_[i] + hi_[i]) * 0.5;
    }
    best_.fill(-1);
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
    if (best_[key] < 0 || slack < rows_[best_[key]].slack)
      best_[key] = static_cast<Eigen::Index>(rows_.size());
    rows_.push_back({a, rhs, slack, key});
  }

  struct Row {
    Coefficients a;
    value_type rhs, slack;
    int key;
  };

  solver::BandedLP* lp_ = nullptr;
  Vector lower_, upper_;
  Eigen::Index start_ = -1;
  Coefficients lo_{}, hi_{}, mid_{};
  std::array<Eigen::Index, 2 * solver::BandedLP::kWidth> best_{};
  std::vector<Row> rows_;
  std::array<std::vector<Eigen::Index>, 2 * solver::BandedLP::kWidth> survivors_;
};

}  // namespace vegam::algorithm::detail

#endif  // VEGAM_ALGORITHM_HARD_CONSTRAINT_ROWS_HPP
