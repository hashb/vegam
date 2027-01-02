#ifndef VEGAM_SRC_CONSTRAINT_BATCH_SCALE_HPP
#define VEGAM_SRC_CONSTRAINT_BATCH_SCALE_HPP

#include <functional>
#include <vegam/constraint/limit_functions.hpp>

namespace vegam::detail {

struct LimitsAccess {
  using BatchScaleFn = std::function<void(const Eigen::Ref<const Vector>&, Vector&)>;

  static bool isScaled(const constraint::Limits& limits) { return limits.isScaled(); }
  static bool hasScalePoints(const constraint::Limits& limits) { return limits.hasScalePoints(); }
  static const Vector& baseLower(const constraint::Limits& limits) { return limits.baseLower(); }
  static const Vector& baseUpper(const constraint::Limits& limits) { return limits.baseUpper(); }
  static const constraint::ScalarLimitFn& scaleFunction(const constraint::Limits& limits) {
    return limits.scaleFunction();
  }
  static const Vector& scalePositions(const constraint::Limits& limits) {
    return limits.scalePositions();
  }
  static const Vector& scaleFactors(const constraint::Limits& limits) {
    return limits.scaleFactors();
  }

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
