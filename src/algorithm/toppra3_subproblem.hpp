// The linearized model of one subproblem (toppra3_model.cpp, toppra3_tool_rows.cpp).
#ifndef VEGAM_SRC_ALGORITHM_TOPPRA3_SUBPROBLEM_HPP
#define VEGAM_SRC_ALGORITHM_TOPPRA3_SUBPROBLEM_HPP

#include <Eigen/Core>
#include <array>

#include "algorithm/toppra3_types.hpp"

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
  Eigen::Index fastStart = -1;
  bool fastActive = false;
  std::array<value_type, 4> fastScale{}, fastMid{}, fastHalf{};

  value_type value(Eigen::Index g) const { return (g % 2 == 0) ? xbar[g / 2] : abar[g / 2]; }

  // Center and half-width of dz = z - zbar over the interval trust box.
  void trustBox(const std::vector<Eigen::Index>& colOf, const Vector& lb, const Vector& ub,
                Eigen::Index k, const std::array<value_type, 4>& zbar,
                std::array<value_type, 4>& mid, std::array<value_type, 4>& half) const {
    for (int w = 0; w < 4; ++w) {
      if (fastActive) {
        mid[w] = fastMid[w] - zbar[w];
        half[w] = fastHalf[w];
      } else {
        const Eigen::Index col = colOf[2 * k + w];
        mid[w] = col < 0 ? 0 : 0.5 * (lb[col] + ub[col]) - zbar[w];
        half[w] = col < 0 ? 0 : 0.5 * (ub[col] - lb[col]);
      }
    }
  }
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

// |W + M dz| <= R + g . dz in the interval variables dz = z - zbar. The rows of `frame` are the axes
// of the polytope. `keep` > 0 allows that share of the current violation of each face.
struct Toppra3Core::NormRow {
  Eigen::Vector3d W;
  std::array<Eigen::Vector3d, 4> M;
  value_type R = 0;
  std::array<value_type, 4> g{};
  Eigen::Matrix3d frame;
  value_type keep = 0;
};

}  // namespace algorithm
}  // namespace vegam

#endif  // VEGAM_SRC_ALGORITHM_TOPPRA3_SUBPROBLEM_HPP
