#ifndef VEGAM_SRC_CONSTRAINT_BATCH_SCALE_HPP
#define VEGAM_SRC_CONSTRAINT_BATCH_SCALE_HPP

#include <functional>
#include <vegam/constraint/limit_functions.hpp>

namespace vegam::detail {

struct LimitsAccess {
  using BatchScaleFn = std::function<void(const Eigen::Ref<const Vector>&, Vector&)>;

  static const BatchScaleFn& batchScale(const constraint::Limits& limits) {
    return limits.m_batchScaleFn;
  }

  static constraint::Limits scaledWithBatch(const constraint::Limits& limits,
                                            constraint::ScalarLimitFn scaleFn,
                                            BatchScaleFn batchFn) {
    constraint::Limits out = limits.scaled(std::move(scaleFn));
    out.m_batchScaleFn = std::move(batchFn);
    return out;
  }
};

}  // namespace vegam::detail

#endif  // VEGAM_SRC_CONSTRAINT_BATCH_SCALE_HPP
