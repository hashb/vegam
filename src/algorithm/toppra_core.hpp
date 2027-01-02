#ifndef VEGAM_SRC_ALGORITHM_TOPPRA_CORE_HPP
#define VEGAM_SRC_ALGORITHM_TOPPRA_CORE_HPP

#include "algorithm/core.hpp"

namespace vegam {
namespace algorithm {

/// The implementation of TOPPRA. Internal.
class ToppraCore : public detail::AlgorithmCore {
 public:
  ToppraCore(const GeometricPathPtr& path, LinearConstraintPtrs constraints);

  ParameterizerPtr makeParameterizer() const override;
  value_type currentDuration() const override;

 protected:
  /// With allowThirdOrder, the third-order constraints are accepted (and
  /// left to a subclass).
  ToppraCore(const GeometricPathPtr& path, LinearConstraintPtrs constraints, bool allowThirdOrder);

  ReturnCode computeForwardPass() override;
  std::optional<value_type> fixedEndAcceleration(int end) const override;
};

}  // namespace algorithm
}  // namespace vegam

#endif  // VEGAM_SRC_ALGORITHM_TOPPRA_CORE_HPP
