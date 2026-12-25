// The linearized model of one subproblem (toppra3_model.cpp, toppra3_tool_rows.cpp).
#ifndef VEGAM_SRC_ALGORITHM_TOPPRA3_SUBPROBLEM_HPP
#define VEGAM_SRC_ALGORITHM_TOPPRA3_SUBPROBLEM_HPP

#include <Eigen/Core>
#include <array>
#include <cmath>

#include "algorithm/hard_constraint_rows.hpp"
#include "algorithm/toppra3_types.hpp"
#include "tolerances.hpp"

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

  // Inline fast path for non-elastic intervals whose 4 variables are consecutive LP columns.
  bool tryAddFastRow(const std::array<value_type, 4>& c, value_type rhs, bool localResolve) {
    if (!fastActive) return false;
    const value_type midDot =
        c[0] * fastMid[0] + c[1] * fastMid[1] + c[2] * fastMid[2] + c[3] * fastMid[3];
    const value_type halfDot = std::abs(c[0]) * fastHalf[0] + std::abs(c[1]) * fastHalf[1] +
                               std::abs(c[2]) * fastHalf[2] + std::abs(c[3]) * fastHalf[3];
    if (midDot + halfDot <= rhs) return true;
    const value_type s0 = c[0] * fastScale[0], s1 = c[1] * fastScale[1], s2 = c[2] * fastScale[2],
                     s3 = c[3] * fastScale[3];
    value_type maxabs = std::abs(s0), dom = s0;
    int axis = 0;
    if (const value_type a1 = std::abs(s1); a1 > maxabs) {
      maxabs = a1;
      dom = s1;
      axis = 1;
    }
    if (const value_type a2 = std::abs(s2); a2 > maxabs) {
      maxabs = a2;
      dom = s2;
      axis = 2;
    }
    if (const value_type a3 = std::abs(s3); a3 > maxabs) {
      maxabs = a3;
      dom = s3;
      axis = 3;
    }
    if (maxabs == 0) {
      if (!localResolve && rhs < -detail::kFeasibilitySlack * std::abs(rhs)) infeasible = true;
      return true;
    }
    const value_type invMax = 1.0 / maxabs;
    hardRows->addNormalized(fastStart, {s0 * invMax, s1 * invMax, s2 * invMax, s3 * invMax},
                            rhs * invMax, (rhs - midDot) * invMax, 2 * axis + (dom < 0));
    return true;
  }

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
