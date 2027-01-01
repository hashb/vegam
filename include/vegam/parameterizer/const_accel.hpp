// Portions of this file (the ConstAccel parameterizer) are derived from toppra
// (https://github.com/hungpham2511/toppra).
// Copyright (c) 2017 Hung Pham, MIT License; the license text is in the NOTICE
// file at the root of this repository.
// Modified for vegam.

#ifndef VEGAM_PARAMETERIZER_CONST_ACCEL_HPP
#define VEGAM_PARAMETERIZER_CONST_ACCEL_HPP

#include <vegam/parameterizer.hpp>

namespace vegam {

namespace detail {
struct ParameterizerAccess;
}  // namespace detail

namespace parameterizer {

/// Piecewise-constant path acceleration parameterizer (default output of TOPPRA).
/// At interior gridpoints, evaluation uses the outgoing acceleration; at the final
/// gridpoint, it uses the incoming acceleration. Sampled jerk omits impulses at jumps.
class VEGAM_EXPORT ConstAccel : public Parameterizer {
 public:
  /// From path velocities `vs` (sd) at `gridpoints`.
  ConstAccel(GeometricPathPtr path, const Vector& gridpoints, const Vector& vs);

  /// From squared path velocities `vsquared` (x = sd^2) at `gridpoints`.
  static ConstAccel fromSquaredVelocities(GeometricPathPtr path, const Vector& gridpoints,
                                          const Vector& vsquared);

 private:
  friend struct detail::ParameterizerAccess;

  void evalPathPositionImpl(const Vector& times, Vector& s, Vector& sd, Vector& sdd,
                            Vector& sddd) const override;
  void evalPathPositionSingleImpl(value_type t, value_type& s, value_type& sd, value_type& sdd,
                                  value_type& sddd) const override;
  void evalInInterval(Eigen::Index k, value_type t, value_type& s, value_type& sd,
                      value_type& sdd) const;

  Vector m_us;
};

}  // namespace parameterizer
}  // namespace vegam

#endif
