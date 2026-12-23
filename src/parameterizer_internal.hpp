#ifndef VEGAM_SRC_PARAMETERIZER_INTERNAL_HPP
#define VEGAM_SRC_PARAMETERIZER_INTERNAL_HPP

#include <vegam/constraint.hpp>
#include <vegam/parameterizer.hpp>

namespace vegam {
namespace detail {

// Evaluate only the derivative orders requested by `mask` (LinearConstraint::DerivativeMask).
// Output matrices whose bit is clear in `mask` must have 0 rows and `times.size()` columns;
// requested output matrices must have configSize (for q) or dof (for qd..qddd) rows and
// `times.size()` columns.
void evalDerivativesMasked(const Parameterizer& traj, const Vector& times, unsigned mask,
                           Eigen::Ref<Matrix> q, Eigen::Ref<Matrix> qd, Eigen::Ref<Matrix> qdd,
                           Eigen::Ref<Matrix> qddd, Vector* positions = nullptr);

}  // namespace detail
}  // namespace vegam

#endif  // VEGAM_SRC_PARAMETERIZER_INTERNAL_HPP
