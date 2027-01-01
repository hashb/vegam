#ifndef VEGAM_PARAMETERIZER_STATIONARY_HPP
#define VEGAM_PARAMETERIZER_STATIONARY_HPP

#include <vegam/parameterizer.hpp>

namespace vegam {
namespace parameterizer {

/// Holds the start configuration of a stationary path at rest for `duration`.
class VEGAM_EXPORT Stationary : public Parameterizer {
 public:
  /// Holds the start of `path` for `duration` seconds.
  explicit Stationary(const GeometricPathPtr& path, value_type duration = 0);

 private:
  void evalPathPositionImpl(const Vector& times, Vector& s, Vector& sd, Vector& sdd,
                            Vector& sddd) const override;
  void evalPathPositionSingleImpl(value_type t, value_type& s, value_type& sd, value_type& sdd,
                                  value_type& sddd) const override;
  value_type timeAtPathPositionImpl(value_type s) const override;
};

}  // namespace parameterizer
}  // namespace vegam

#endif
