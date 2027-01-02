// The quintic motion over one interval of the grid and its derivatives by the values at the knots.
#ifndef VEGAM_SOLVER_INTERVAL_KINEMATICS_HPP
#define VEGAM_SOLVER_INTERVAL_KINEMATICS_HPP

#include "solver/quintic_ipm.hpp"

#include <cmath>

namespace vegam {
namespace solver {

inline bool IntervalKinematicsX::computePrimalFromV(value_type D_, value_type inv2D, value_type x0_,
                                                    value_type v0_, value_type a0_, value_type x1_,
                                                    value_type v1_, value_type a1_, bool checkP1,
                                                    bool checkP2) {
  D = D_;
  x0 = x0_;
  a0 = a0_;
  x1 = x1_;
  a1 = a1_;
  v0 = v0_;
  v1 = v1_;
  beta = 0.5 * (v0 + v1);
  alpha = (a0 - a1) * (1.0 / 12.0);
  const value_type disc = beta * beta + 4.0 * alpha * D;
  if (!(beta > 0.0) || !(disc > 0.0)) return false;
  M = std::sqrt(disc);
  const value_type denom = beta + M;
  if (!(denom > 0.0) || !(denom < infty)) return false;
  T = (2.0 * D) / denom;
  if (!(T > 0.0) || !(T < infty)) return false;
  P1 = v0 + (a0 * T) * (1.0 / 3.0);
  P2 = v1 - (a1 * T) * (1.0 / 3.0);
  if ((checkP1 && !(P1 > 0.0)) || (checkP2 && !(P2 > 0.0))) return false;
  invT = denom * inv2D;
  dv = (v1 - v0) * invT;
  return true;
}

inline bool IntervalKinematicsX::computePrimal(value_type D_, value_type x0_, value_type a0_,
                                               value_type x1_, value_type a1_, bool checkP1,
                                               bool checkP2) {
  if (!(x0_ >= 0.0) || !(x1_ >= 0.0) || !(x0_ < infty) || !(x1_ < infty)) return false;
  return computePrimalFromV(D_, 0.5 / D_, x0_, std::sqrt(x0_), a0_, x1_, std::sqrt(x1_), a1_,
                            checkP1, checkP2);
}

inline void IntervalKinematicsX::computeDerivs(value_type iv0_, value_type iv1_) {
  iv0 = iv0_;
  iv1 = iv1_;
  invT2 = invT * invT;
  invM = 1.0 / M;
  const value_type gV = -0.5 * T * invM;
  const value_type gA = -(T * T) * (1.0 / 12.0) * invM;
  gTv = {gV, gA, gV, -gA};
  gTx = {gV * iv0, gA, gV * iv1, -gA};
}

inline bool IntervalKinematicsX::compute(value_type D_, value_type x0_, value_type a0_,
                                         value_type x1_, value_type a1_, bool checkP1,
                                         bool checkP2) {
  if (!computePrimal(D_, x0_, a0_, x1_, a1_, checkP1, checkP2)) return false;
  computeDerivs(x0 > 0.0 ? (0.5 / v0) : 0.0, x1 > 0.0 ? (0.5 / v1) : 0.0);
  return true;
}

inline void IntervalKinematicsX::evalSample(const QuinticBasis& b, value_type& sd, value_type& sdd,
                                            value_type& sddd) const {
  if (b.theta <= 0.0) {
    sd = v0;
    sdd = a0;
    sddd = (6.0 * dv - 4.0 * a0 - 2.0 * a1) * invT;
    return;
  }
  if (b.theta >= 1.0) {
    sd = v1;
    sdd = a1;
    sddd = (-6.0 * dv + 2.0 * a0 + 4.0 * a1) * invT;
    return;
  }
  sd = b.h00 * v0 + b.h01 * v1 + T * (b.h10 * a0 + b.h11 * a1);
  sdd = b.cd * dv + b.cb0 * a0 + b.cb1 * a1;
  sddd = (b.ce * dv + b.cf0 * a0 + b.cf1 * a1) * invT;
}

inline void IntervalKinematicsX::sampleJacobian(const QuinticBasis& b, value_type Jv[3][4],
                                                value_type Jx[3][4]) const {
  const value_type Nj = b.ce * dv + b.cf0 * a0 + b.cf1 * a1;
  const value_type ceT2 = b.ce * invT2;
  const value_type jT = (Nj + b.ce * dv) * invT2;
  Jv[2][0] = -ceT2 - jT * gTv[0];
  Jv[2][1] = b.cf0 * invT - jT * gTv[1];
  Jv[2][2] = ceT2 - jT * gTv[2];
  Jv[2][3] = b.cf1 * invT - jT * gTv[3];

  if (b.theta <= 0.0) {
    Jv[0][0] = 1.0;
    Jv[0][1] = Jv[0][2] = Jv[0][3] = 0.0;
    Jv[1][0] = 0.0;
    Jv[1][1] = 1.0;
    Jv[1][2] = Jv[1][3] = 0.0;
  } else if (b.theta >= 1.0) {
    Jv[0][0] = Jv[0][1] = 0.0;
    Jv[0][2] = 1.0;
    Jv[0][3] = 0.0;
    Jv[1][0] = Jv[1][1] = Jv[1][2] = 0.0;
    Jv[1][3] = 1.0;
  } else {
    const value_type Ca = b.h10 * a0 + b.h11 * a1;
    Jv[0][0] = b.h00 + Ca * gTv[0];
    Jv[0][1] = T * b.h10 + Ca * gTv[1];
    Jv[0][2] = b.h01 + Ca * gTv[2];
    Jv[0][3] = T * b.h11 + Ca * gTv[3];
    const value_type cddvT = b.cd * dv * invT;
    const value_type cdT = b.cd * invT;
    Jv[1][0] = -cdT - cddvT * gTv[0];
    Jv[1][1] = b.cb0 - cddvT * gTv[1];
    Jv[1][2] = cdT - cddvT * gTv[2];
    Jv[1][3] = b.cb1 - cddvT * gTv[3];
  }

  for (int r = 0; r < 3; ++r) {
    Jx[r][0] = Jv[r][0] * iv0;
    Jx[r][1] = Jv[r][1];
    Jx[r][2] = Jv[r][2] * iv1;
    Jx[r][3] = Jv[r][3];
  }
}

inline void IntervalKinematicsX::project3x4Endpoint(int iV, int iA, value_type iv,
                                                    const value_type j2[4],
                                                    const value_type W[3][3],
                                                    value_type Hloc[4][4]) {
  const value_type w00 = W[0][0], w10 = W[1][0], w11 = W[1][1];
  const value_type w20 = W[2][0], w21 = W[2][1], w22 = W[2][2];
  Hloc[iV][iV] += iv * iv * w00;
  Hloc[iA][iV] += iv * w10;
  Hloc[iA][iA] += w11;
  const value_type ivW20 = iv * w20;
  for (int c = 0; c < 4; ++c) {
    const value_type tV = ivW20 * j2[c];
    const value_type tA = w21 * j2[c];
    if (iV >= c)
      Hloc[iV][c] += tV;
    else
      Hloc[c][iV] += tV;
    if (iA >= c)
      Hloc[iA][c] += tA;
    else
      Hloc[c][iA] += tA;
  }
  Hloc[iV][iV] += ivW20 * j2[iV];
  Hloc[iA][iA] += w21 * j2[iA];
  for (int r = 0; r < 4; ++r) {
    const value_type wr = w22 * j2[r];
    for (int c = 0; c <= r; ++c) Hloc[r][c] += wr * j2[c];
  }
}

inline void IntervalKinematicsX::accumKinematicCurvature(const QuinticBasis& b,
                                                         const value_type Jv[3][4], value_type w0,
                                                         value_type w1, value_type w2,
                                                         value_type& sumHT, value_type& sumGG,
                                                         value_type sumVec[4], value_type& sumGV0,
                                                         value_type& sumGV1) const {
  const value_type Nj = b.ce * dv + b.cf0 * a0 + b.cf1 * a1;
  if (b.theta <= 0.0 || b.theta >= 1.0) {
    const bool atStart = b.theta <= 0.0;
    sumHT -= w2 * ((Nj + b.ce * dv) * invT2);
    sumGG += w2 * ((4.0 * b.ce * dv + 2.0 * Nj) * invT2 * invT);
    const value_type q0 = w2 * (2.0 * b.ce * invT2 * invT);
    sumVec[0] += q0;
    sumVec[1] -= w2 * (b.cf0 * invT2);
    sumVec[2] -= q0;
    sumVec[3] -= w2 * (b.cf1 * invT2);
    sumGV0 += (atStart ? w0 : 0.0) + w2 * Jv[2][0];
    sumGV1 += (atStart ? 0.0 : w0) + w2 * Jv[2][2];
    return;
  }
  const value_type Ca = b.h10 * a0 + b.h11 * a1;
  sumHT += w0 * Ca - w1 * (b.cd * dv * invT) - w2 * ((Nj + b.ce * dv) * invT2);
  sumGG += w1 * (2.0 * b.cd * dv * invT2) + w2 * ((4.0 * b.ce * dv + 2.0 * Nj) * invT2 * invT);
  const value_type q0 = w1 * (b.cd * invT2) + w2 * (2.0 * b.ce * invT2 * invT);
  sumVec[0] += q0;
  sumVec[1] += w0 * b.h10 - w2 * (b.cf0 * invT2);
  sumVec[2] -= q0;
  sumVec[3] += w0 * b.h11 - w2 * (b.cf1 * invT2);
  sumGV0 += w0 * Jv[0][0] + w1 * Jv[1][0] + w2 * Jv[2][0];
  sumGV1 += w0 * Jv[0][2] + w1 * Jv[1][2] + w2 * Jv[2][2];
}

}  // namespace solver
}  // namespace vegam

#endif  // VEGAM_SOLVER_INTERVAL_KINEMATICS_HPP
