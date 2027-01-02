#ifndef VEGAM_SRC_PARAMETERIZER_INTERNAL_HPP
#define VEGAM_SRC_PARAMETERIZER_INTERNAL_HPP

#include <algorithm>
#include <vegam/constraint.hpp>
#include <vegam/parameterizer.hpp>

namespace vegam {
namespace parameterizer {
class ConstAccel;
class CubicSpline;
class QuinticSpline;
}  // namespace parameterizer

namespace detail {

// Tolerance for floating-point tick rounding near t = 0 and t = duration().
inline value_type endpointTimeTolerance(value_type duration) {
  return value_type(1e-9) * std::max(duration, value_type(1));
}

// Reusable scratch buffers for path-position evaluation inside chunked sampling.
struct PathPositionScratch {
  Vector times;
  Vector s, sd, sdd, sddd;
  Matrix p1, p2;
};

struct ParameterizerAccess {
  // Evaluate s, sd, sdd, sddd at `times`, using precomputed `intervals` (length times.size())
  // directly for built-in ConstAccel and QuinticSpline parameterizers to avoid interval searches.
  // When `intervals` is nullptr or `traj` is a custom Parameterizer, falls back to
  // `traj.evalPathPosition`.
  static void evalPathPosition(const Parameterizer& traj, const Eigen::Ref<const Vector>& times,
                               const Eigen::Index* intervals, bool needSddd,
                               PathPositionScratch& scratch);
  static void evalConstAccel(const parameterizer::ConstAccel& ca,
                             const Eigen::Ref<const Vector>& times, const Eigen::Index* intervals,
                             bool needSddd, PathPositionScratch& scratch);
  static void evalCubic(const parameterizer::CubicSpline& cs, const Eigen::Ref<const Vector>& times,
                        const Eigen::Index* intervals, bool needSddd, PathPositionScratch& scratch);
  static void evalQuintic(const parameterizer::QuinticSpline& qs,
                          const Eigen::Ref<const Vector>& times, const Eigen::Index* intervals,
                          PathPositionScratch& scratch);
  static void evalPathPositionSingleInInterval(const Parameterizer& traj, value_type time,
                                               Eigen::Index interval, value_type& s, value_type& sd,
                                               value_type& sdd, value_type& sddd);
  static void evalConstAccelSingle(const parameterizer::ConstAccel& ca, value_type time,
                                   Eigen::Index interval, value_type& s, value_type& sd,
                                   value_type& sdd, value_type& sddd);
  static void evalCubicSingle(const parameterizer::CubicSpline& cs, value_type time,
                              Eigen::Index interval, value_type& s, value_type& sd, value_type& sdd,
                              value_type& sddd);
  static void evalQuinticSingle(const parameterizer::QuinticSpline& qs, value_type time,
                                Eigen::Index interval, value_type& s, value_type& sd,
                                value_type& sdd, value_type& sddd);
};

// Evaluate only the derivative orders requested by `mask` (LinearConstraint::DerivativeMask),
// reusing `scratch` to avoid per-call heap allocations. On return, `scratch.s` holds s(t).
// Output matrices whose bit is clear in `mask` must have 0 rows and `times.size()` columns;
// requested output matrices must have configSize (for q) or dof (for qd..qddd) rows and
// `times.size()` columns.
void evalDerivativesMasked(const Parameterizer& traj, const Eigen::Ref<const Vector>& times,
                           const Eigen::Index* intervals, unsigned mask, Eigen::Ref<Matrix> q,
                           Eigen::Ref<Matrix> qd, Eigen::Ref<Matrix> qdd, Eigen::Ref<Matrix> qddd,
                           PathPositionScratch& scratch, bool needSddd = false);

// Convenience overload allocating temporary scratch buffers.
void evalDerivativesMasked(const Parameterizer& traj, const Vector& times, unsigned mask,
                           Eigen::Ref<Matrix> q, Eigen::Ref<Matrix> qd, Eigen::Ref<Matrix> qdd,
                           Eigen::Ref<Matrix> qddd, Vector* positions = nullptr);

// Single-sample evaluation at `time` within known grid `interval`, computing only the derivative
// orders requested by `mask` (unneeded output vectors must have size 0).
void evalDerivativesSingleInInterval(const Parameterizer& traj, value_type time,
                                     Eigen::Index interval, unsigned mask, Eigen::Ref<Vector> q,
                                     Eigen::Ref<Vector> qd, Eigen::Ref<Vector> qdd,
                                     Eigen::Ref<Vector> qddd);

}  // namespace detail
}  // namespace vegam

#endif  // VEGAM_SRC_PARAMETERIZER_INTERNAL_HPP
