#ifndef VEGAM_SRC_ALGORITHM_TOPPRA3_MODEL_TYPES_HPP
#define VEGAM_SRC_ALGORITHM_TOPPRA3_MODEL_TYPES_HPP

// Linearization types shared by the SLP (toppra3_model.cpp) and the interior
// point method (toppra3_ipm.cpp).

#include "hard_constraint_rows.hpp"
#include "toppra3_types.hpp"

namespace vegam {
namespace algorithm {

struct Toppra3Core::Subproblem {
  const Vector& xbar;
  const Vector& abar;
  SubproblemParams params;
  bool relaxOthers = false;
  Eigen::Index N = 0, ncols = 0;
  detail::HardConstraintRows* hardRows = nullptr;
  bool infeasible = false;
  value_type wj = 0, wa = 0;

  value_type value(Eigen::Index g) const { return (g % 2 == 0) ? xbar[g / 2] : abar[g / 2]; }
};

struct Toppra3Core::IntervalModel {
  value_type D;
  value_type v0, v1;
  value_type a0, a1;
  value_type vfloor0, vfloor1;
  value_type T;
  std::array<value_type, 4> g, zbar;
  value_type c0;
  value_type dvbar;
  std::array<value_type, 4> ddv;
};

struct Toppra3Core::SampleModel {
  const ProfilePoint& point;
  PathDerivatives q;
  bool interior;
  Eigen::Index interiorIdx;
  value_type sd, sdd, Nbar;
  std::array<value_type, 4> dsd, dsdd, dN, ds;
  value_type pos;
};

}  // namespace algorithm
}  // namespace vegam

#endif  // VEGAM_SRC_ALGORITHM_TOPPRA3_MODEL_TYPES_HPP
