#ifndef VEGAM_ALGORITHM_HARD_CONSTRAINT_ROWS_HPP
#define VEGAM_ALGORITHM_HARD_CONSTRAINT_ROWS_HPP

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

  HardConstraintRows(solver::BandedLP& lp, const Vector& lower, const Vector& upper,
                     const Vector& scale)
      : lp_(lp), lower_(lower.cwiseQuotient(scale)), upper_(upper.cwiseQuotient(scale)) {
    const Coefficients up{1, 0, 0, 0}, down{-1, 0, 0, 0};
    for (Eigen::Index col = 0; col < scale.size(); ++col) {
      lp_.addRow(col, up.data(), upper_[col]);
      lp_.addRow(col, down.data(), -lower_[col]);
    }
  }

  void add(Eigen::Index start, const Coefficients& a, value_type rhs) {
    if (start != start_) {
      flush();
      start_ = start;
      for (int i = 0; i < solver::BandedLP::kWidth; ++i) {
        const Eigen::Index col = start + i;
        lo_[i] = col < lower_.size() ? lower_[col] : 0;
        hi_[i] = col < upper_.size() ? upper_[col] : 0;
        mid_[i] = (lo_[i] + hi_[i]) * 0.5;
      }
      best_.fill(-1);
    }
    int axis = 0;
    value_type slack = rhs;
    for (int i = 0; i < solver::BandedLP::kWidth; ++i) {
      if (std::abs(a[i]) > std::abs(a[axis])) axis = i;
      slack -= a[i] * mid_[i];
    }
    const int key = 2 * axis + (a[axis] < 0);
    if (best_[key] < 0 || slack < rows_[best_[key]].slack)
      best_[key] = static_cast<Eigen::Index>(rows_.size());
    rows_.push_back({a, rhs, slack, key});
  }

  // Emit the last group too, before solving the LP.
  void flush() {
    for (const Row& row : rows_) {
      const Row& kept = rows_[best_[row.key]];
      if (&row != &kept && implies(kept, row)) continue;
      lp_.addRow(start_, row.a.data(), row.rhs);
    }
    rows_.clear();
    start_ = -1;
  }

 private:
  struct Row {
    Coefficients a;
    value_type rhs, slack;
    int key;
  };

  bool implies(const Row& kept, const Row& row) const {
    value_type bound = kept.rhs, magnitude = std::abs(kept.rhs) + std::abs(row.rhs);
    for (int i = 0; i < solver::BandedLP::kWidth; ++i) {
      const value_type diff = row.a[i] - kept.a[i];
      const value_type term = diff * (diff < 0 ? lo_[i] : hi_[i]);
      bound += term;
      magnitude += std::abs(term);
    }
    // Keep near ties, including rows separated only by roundoff.
    return row.rhs - bound > 1e-8 * (1 + magnitude);
  }

  solver::BandedLP& lp_;
  const Vector lower_, upper_;
  Eigen::Index start_ = -1;
  Coefficients lo_, hi_, mid_;
  std::array<Eigen::Index, 2 * solver::BandedLP::kWidth> best_;
  std::vector<Row> rows_;
};

}  // namespace vegam::algorithm::detail

#endif  // VEGAM_ALGORITHM_HARD_CONSTRAINT_ROWS_HPP
