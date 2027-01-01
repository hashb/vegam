#ifndef VEGAM_PARAMETERIZER_CUBIC_SPLINE_HPP
#define VEGAM_PARAMETERIZER_CUBIC_SPLINE_HPP

#include <vegam/geometric_path/piecewise_poly_path.hpp>
#include <vegam/parameterizer.hpp>

namespace vegam {

namespace detail {
struct ParameterizerAccess;
}  // namespace detail

namespace parameterizer {

/// C2 cubic trajectory in time with piecewise-constant joint jerk (output of planWaypoints()).
/// Wraps a cubic PiecewisePolyPath `q(s)` with uniform time scaling
/// `s(t) = s_0 + (t / duration) * (s_1 - s_0)`.
class VEGAM_EXPORT CubicSpline : public Parameterizer {
 public:
  /// Wrap a cubic PiecewisePolyPath `path`. When `duration == 0`, uses `path->length()` so
  /// `s(t) = s_0 + t`. Throws std::invalid_argument if `path` is null, not degree 3, has
  /// non-positive length, or `duration` is negative or non-finite.
  explicit CubicSpline(const PiecewisePolyPathPtr& path, value_type duration = 0);

 private:
  friend struct detail::ParameterizerAccess;

  void evalPathPositionImpl(const Vector& times, Vector& s, Vector& sd, Vector& sdd,
                            Vector& sddd) const override;
  void evalPathPositionSingleImpl(value_type t, value_type& s, value_type& sd, value_type& sdd,
                                  value_type& sddd) const override;
  value_type timeAtPathPositionImpl(value_type s) const override;
  void evalInInterval(Eigen::Index k, value_type t, value_type& s, value_type& sd, value_type& sdd,
                      value_type& sddd) const;

  value_type m_s0 = 0;
  value_type m_s1 = 0;
  value_type m_duration = 0;
  value_type m_rate = 1;
};

}  // namespace parameterizer
}  // namespace vegam

#endif  // VEGAM_PARAMETERIZER_CUBIC_SPLINE_HPP
