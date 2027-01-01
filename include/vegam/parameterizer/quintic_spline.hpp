#ifndef VEGAM_PARAMETERIZER_QUINTIC_SPLINE_HPP
#define VEGAM_PARAMETERIZER_QUINTIC_SPLINE_HPP

#include <vegam/parameterizer.hpp>

namespace vegam {

namespace detail {
struct ParameterizerAccess;
}  // namespace detail

namespace parameterizer {

/// C2 quintic time parameterization (default output of TOPPRA3).
/// Matches path position, path velocity, and path acceleration at every gridpoint
/// (jerk may jump across gridpoints). Integrating the cubic Hermite path velocity over
/// interval duration T gives `ds = (a_k - a_{k+1}) T^2 / 12 + (v_k + v_{k+1}) T / 2`.
class VEGAM_EXPORT QuinticSpline : public Parameterizer {
 public:
  /// From path velocities `vs` (sd) at `gridpoints`, the path accelerations estimated from
  /// them (0 at the ends when `zeroEndAcceleration`).
  QuinticSpline(GeometricPathPtr path, const Vector& gridpoints, const Vector& vs,
                bool zeroEndAcceleration = true);
  /// From path velocities `vs` (sd) and path accelerations `accelerations` (sdd) at `gridpoints`.
  QuinticSpline(GeometricPathPtr path, const Vector& gridpoints, const Vector& vs,
                const Vector& accelerations);

  /// From squared path velocities `vsquared` (x = sd^2), accelerations estimated.
  static QuinticSpline fromSquaredVelocities(GeometricPathPtr path, const Vector& gridpoints,
                                             const Vector& vsquared,
                                             bool zeroEndAcceleration = true);
  /// From squared path velocities `vsquared` (x = sd^2) and path accelerations.
  static QuinticSpline fromSquaredVelocities(GeometricPathPtr path, const Vector& gridpoints,
                                             const Vector& vsquared, const Vector& accelerations);

  const Vector& pathAccelerations() const {
    return m_as;
  }  ///< Path accelerations sdd at gridpoints.

 private:
  friend struct detail::ParameterizerAccess;

  void evalPathPositionImpl(const Vector& times, Vector& s, Vector& sd, Vector& sdd,
                            Vector& sddd) const override;
  void evalPathPositionSingleImpl(value_type t, value_type& s, value_type& sd, value_type& sdd,
                                  value_type& sddd) const override;
  bool validateImpl() const override;
  void computeCoefficients();
  void evalInInterval(Eigen::Index k, value_type t, value_type& s, value_type& sd, value_type& sdd,
                      value_type& sddd) const;

  Vector m_as;
  Eigen::Matrix<value_type, Eigen::Dynamic, 6, Eigen::RowMajor> m_coeffs;  // (N, 6) ascending t^i
};

}  // namespace parameterizer
}  // namespace vegam

#endif
