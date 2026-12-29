// Lattice-based greatest-element warm start (Section IV + Appendix A), Lemma 2 homogeneous
// scaling, and pentadiagonal Phase-I fallback for CertTOPPCore (Chen & Ding, arXiv:2612.21150).

#include "algorithm/certtopp_core.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace vegam {
namespace algorithm {
namespace {

using solver::PentadiagonalIPM;

}  // namespace

void CertTOPPCore::forwardBackwardSweep(const LatticeData& lat, Vector& b) {
  const Eigen::Index n = lat.n;
  if (n <= 0) return;

  // Forward sweep: x[k+1] <= m * x[k] + c for k = 0 .. n-2.
  for (Eigen::Index k = 0; k + 1 < n; ++k) {
    const std::size_t uk = static_cast<std::size_t>(k);
    const value_type bk = b[k];
    value_type best = b[k + 1];
    for (std::size_t idx = lat.fwdBegin[uk]; idx < lat.fwdBegin[uk + 1]; ++idx) {
      best = std::min(best, lat.fwdM[idx] * bk + lat.fwdC[idx]);
    }
    b[k + 1] = std::max<value_type>(0.0, best);
  }

  // Backward sweep: x[k] <= m * x[k+1] + c for k = n-2 .. 0.
  for (Eigen::Index k = n - 2; k >= 0; --k) {
    const std::size_t uk = static_cast<std::size_t>(k);
    const value_type bk1 = b[k + 1];
    value_type best = b[k];
    for (std::size_t idx = lat.bwdBegin[uk]; idx < lat.bwdBegin[uk + 1]; ++idx) {
      best = std::min(best, lat.bwdM[idx] * bk1 + lat.bwdC[idx]);
    }
    b[k] = std::max<value_type>(0.0, best);
  }
}

void CertTOPPCore::singleAxisHullPass(const LatticeData::AxisJerk& ax, const Vector& rho,
                                      Vector& b) {
  const Eigen::Index n = b.size();
  if (n <= 0 || static_cast<Eigen::Index>(ax.isReg.size()) != n) return;

  std::vector<value_type> phi, z, Q, yBar, Y;
  std::vector<std::size_t> hull;

  auto bAt = [&](Eigen::Index idx) -> value_type { return (idx >= 0 && idx < n) ? b[idx] : 0.0; };

  Eigen::Index iStart = 0;
  while (iStart < n) {
    if (!ax.isReg[static_cast<std::size_t>(iStart)] || !(rho[iStart] > 0.0)) {
      ++iStart;
      continue;
    }

    // Build maximal numerically well-conditioned sub-run [iStart, iEnd] satisfying Eq. (42).
    phi.clear();
    z.clear();
    Q.clear();

    const value_type dqCurr = ax.dqAbs[static_cast<std::size_t>(iStart + 1)];
    const value_type dqPrev = ax.dqAbs[static_cast<std::size_t>(iStart)];
    value_type phiPrev = 1.0;
    if (dqPrev > 1e-3 * dqCurr && dqCurr > 0.0) {
      const value_type ratio = dqCurr / dqPrev;
      phiPrev = std::clamp(ratio * ratio, value_type(1e-4), value_type(1e4));
    }
    phi.push_back(phiPrev);  // j = 0: node iStart - 1
    phi.push_back(1.0);      // j = 1: node iStart

    z.push_back(0.0);
    z.push_back(1.0);
    Q.push_back(0.0);
    Q.push_back(0.0);

    value_type dz = 1.0;
    value_type slope = 0.0;
    Eigen::Index iEnd = iStart - 1;

    for (Eigen::Index i = iStart; i < n; ++i) {
      const std::size_t ui = static_cast<std::size_t>(i);
      if (!ax.isReg[ui] || !(rho[i] > 0.0)) break;
      const value_type pPrev = phi[phi.size() - 2];
      const value_type pCurr = phi[phi.size() - 1];
      const value_type pNext = -(ax.cm[ui] * pPrev + ax.c0[ui] * pCurr) / ax.cp[ui];
      if (!std::isfinite(pNext) || !(pNext > 1e-10 * pCurr) || pNext > 1e10 * pCurr) break;

      const value_type alpha = ax.cm[ui] * pPrev;
      const value_type beta = ax.cp[ui] * pNext;
      if (!(alpha > 0.0) || !(beta > 0.0)) break;
      const value_type dzNext = dz * (alpha / beta);
      if (!std::isfinite(dzNext) || !(dzNext > 1e-10) || dzNext > 1e10) break;

      const value_type kappa = alpha * dz;
      const value_type r_i = ax.J[ui] / std::sqrt(rho[i]);
      const value_type gamma_i = r_i / kappa;
      if (!std::isfinite(gamma_i)) break;

      phi.push_back(pNext);
      z.push_back(z.back() + dzNext);
      slope += gamma_i;
      Q.push_back(Q.back() + slope * dzNext);
      dz = dzNext;
      iEnd = i;
    }

    if (iEnd < iStart) {
      // Single-node fallback if homogeneous recurrence split immediately.
      const std::size_t ui = static_cast<std::size_t>(iStart);
      if (ax.isReg[ui] && rho[iStart] > 0.0) {
        const value_type r_i = ax.J[ui] / std::sqrt(rho[iStart]);
        const value_type rhs =
            (ax.cm[ui] * bAt(iStart - 1) + ax.cp[ui] * bAt(iStart + 1) + r_i) / (-ax.c0[ui]);
        b[iStart] = std::max<value_type>(0.0, std::min(b[iStart], rhs));
      }
      ++iStart;
      continue;
    }

    const std::size_t L = phi.size();  // (iEnd - iStart + 1) + 2
    yBar.resize(L);
    Y.resize(L);
    for (std::size_t j = 0; j < L; ++j) {
      const Eigen::Index node = iStart - 1 + static_cast<Eigen::Index>(j);
      yBar[j] = bAt(node) / phi[j];
      Y[j] = yBar[j] + Q[j];
    }

    // Stack-based lower convex hull of (z[j], Y[j]) for j = 0 .. L - 1.
    hull.clear();
    hull.reserve(L);
    for (std::size_t j = 0; j < L; ++j) {
      while (hull.size() >= 2) {
        const std::size_t aIdx = hull[hull.size() - 2];
        const std::size_t bIdx = hull[hull.size() - 1];
        const value_type dz1 = z[bIdx] - z[aIdx];
        const value_type dy1 = Y[bIdx] - Y[aIdx];
        const value_type dz2 = z[j] - z[bIdx];
        const value_type dy2 = Y[j] - Y[bIdx];
        if (dy1 * dz2 >= dy2 * dz1) {
          hull.pop_back();
        } else {
          break;
        }
      }
      hull.push_back(j);
    }

    // Interpolate lower hull and update interior nodes j = 1 .. L - 2.
    for (std::size_t h = 0; h + 1 < hull.size(); ++h) {
      const std::size_t j0 = hull[h];
      const std::size_t j1 = hull[h + 1];
      const value_type z0 = z[j0], z1 = z[j1];
      const value_type y0 = Y[j0], y1 = Y[j1];
      const value_type invDz = (z1 > z0) ? (1.0 / (z1 - z0)) : 0.0;
      for (std::size_t j = j0; j <= j1; ++j) {
        if (j == 0 || j == L - 1) continue;
        const value_type hVal = (j == j0)   ? y0
                                : (j == j1) ? y1
                                            : (y0 + (z[j] - z0) * invDz * (y1 - y0));
        const value_type yNew = std::clamp(hVal - Q[j], value_type(0.0), yBar[j]);
        const Eigen::Index node = iStart - 1 + static_cast<Eigen::Index>(j);
        b[node] = std::min(b[node], phi[j] * yNew);
      }
    }

    iStart = iEnd + 1;
  }
}

void CertTOPPCore::solveFrozenLattice(const LatticeData& lat, const Vector& rho, const Vector& cap,
                                      Vector& out, int maxPolicySteps) {
  const Eigen::Index n = lat.n;
  out = cap;
  if (n <= 0) return;

  // One initial monotone sweep: forward-backward 2nd-order pass + per-axis O(N) convex hulls.
  forwardBackwardSweep(lat, out);
  for (const auto& ax : lat.axes) singleAxisHullPass(ax, rho, out);
  forwardBackwardSweep(lat, out);

  if (lat.axes.empty() || maxPolicySteps <= 0) return;

  // Precompute invSqrtRho = 1 / sqrt(rho_i) for active regular N-side constraints.
  Vector invSqrtRho(n);
  for (Eigen::Index i = 0; i < n; ++i)
    invSqrtRho[i] = (rho[i] > 0.0) ? (1.0 / std::sqrt(rho[i])) : 0.0;

  // Multi-axis policy iteration from above via Thomas tridiagonal solver (Appendix A.C).
  std::vector<value_type> dM(static_cast<std::size_t>(n));
  std::vector<value_type> dP(static_cast<std::size_t>(n));
  std::vector<value_type> eVec(static_cast<std::size_t>(n));
  std::vector<value_type> phiVal(static_cast<std::size_t>(n));
  std::vector<value_type> cPrime(static_cast<std::size_t>(n));
  std::vector<value_type> rPrime(static_cast<std::size_t>(n));
  Vector xSol(n);

  for (int step = 0; step < maxPolicySteps; ++step) {
    // Select binding monotone affine constraint at each interior node i:
    //   b_i <= dM[i] * b_{i-1} + dP[i] * b_{i+1} + eVec[i].
    for (Eigen::Index i = 0; i < n; ++i) {
      const std::size_t ui = static_cast<std::size_t>(i);
      const value_type bPrev = (i > 0) ? out[i - 1] : 0.0;
      const value_type bNext = (i + 1 < n) ? out[i + 1] : 0.0;

      value_type bestVal = cap[i];
      value_type bestDm = 0.0, bestDp = 0.0, bestE = cap[i];

      // 2-sample forward bounds from segment i - 1 (x[i] <= m * x[i-1] + c).
      if (i > 0) {
        const std::size_t seg = static_cast<std::size_t>(i - 1);
        for (std::size_t idx = lat.fwdBegin[seg]; idx < lat.fwdBegin[seg + 1]; ++idx) {
          const value_type val = lat.fwdM[idx] * bPrev + lat.fwdC[idx];
          if (val < bestVal) {
            bestVal = val;
            bestDm = lat.fwdM[idx];
            bestDp = 0.0;
            bestE = lat.fwdC[idx];
          }
        }
      }
      // 2-sample backward bounds from segment i (x[i] <= m * x[i+1] + c).
      if (i + 1 < n) {
        const std::size_t seg = static_cast<std::size_t>(i);
        for (std::size_t idx = lat.bwdBegin[seg]; idx < lat.bwdBegin[seg + 1]; ++idx) {
          const value_type val = lat.bwdM[idx] * bNext + lat.bwdC[idx];
          if (val < bestVal) {
            bestVal = val;
            bestDm = 0.0;
            bestDp = lat.bwdM[idx];
            bestE = lat.bwdC[idx];
          }
        }
      }
      // Regular frozen N-side jerk bounds across all axes.
      if (invSqrtRho[i] > 0.0) {
        for (const auto& ax : lat.axes) {
          if (!ax.isReg[ui]) continue;
          const value_type invNegC0 = 1.0 / (-ax.c0[ui]);
          const value_type dm = (i > 0) ? (ax.cm[ui] * invNegC0) : 0.0;
          const value_type dp = (i + 1 < n) ? (ax.cp[ui] * invNegC0) : 0.0;
          const value_type ev = (ax.J[ui] * invSqrtRho[i]) * invNegC0;
          const value_type val = dm * bPrev + dp * bNext + ev;
          if (val < bestVal) {
            bestVal = val;
            bestDm = dm;
            bestDp = dp;
            bestE = ev;
          }
        }
      }

      dM[ui] = bestDm;
      dP[ui] = bestDp;
      eVec[ui] = bestE;
      phiVal[ui] = std::max<value_type>(0.0, bestVal);
    }

    // Solve tridiagonal M-matrix system (I - D_pi) x = e_pi via Thomas elimination with
    // pivot safeguard replacing any near-singular row by x_i = out[i] (Appendix A.C).
    cPrime[0] = -dP[0];
    rPrime[0] = eVec[0];
    for (Eigen::Index i = 1; i < n; ++i) {
      const std::size_t ui = static_cast<std::size_t>(i);
      const value_type piv = 1.0 + dM[ui] * cPrime[ui - 1];
      if (!std::isfinite(piv) || piv < 1e-10) {
        cPrime[ui] = 0.0;
        rPrime[ui] = out[i];
      } else {
        const value_type invPiv = 1.0 / piv;
        cPrime[ui] = -dP[ui] * invPiv;
        rPrime[ui] = (eVec[ui] + dM[ui] * rPrime[ui - 1]) * invPiv;
      }
    }
    xSol[n - 1] = rPrime[static_cast<std::size_t>(n - 1)];
    for (Eigen::Index i = n - 2; i >= 0; --i) {
      const std::size_t ui = static_cast<std::size_t>(i);
      xSol[i] = rPrime[ui] - cPrime[ui] * xSol[i + 1];
    }

    // Monotone upper-bound update: out = min(xSol, out, phi(out)).
    value_type maxRelDiff = 0.0;
    for (Eigen::Index i = 0; i < n; ++i) {
      const value_type oldVal = out[i];
      value_type nextVal = std::min(oldVal, phiVal[static_cast<std::size_t>(i)]);
      if (std::isfinite(xSol[i]) && xSol[i] >= 0.0) nextVal = std::min(nextVal, xSol[i]);
      nextVal = std::max<value_type>(0.0, nextVal);
      out[i] = nextVal;
      if (oldVal > 0.0) maxRelDiff = std::max(maxRelDiff, (oldVal - nextVal) / oldVal);
    }
    if (maxRelDiff < 1e-5) break;
  }
}

Vector CertTOPPCore::computeLatticeUpperBound(const LatticeData& lat) {
  const Eigen::Index n = lat.n;
  if (n <= 0) return Vector();

  // Step 0: u^(0) = 2nd-order velocity-acceleration-torque forward-backward upper bound.
  Vector u0 = lat.B;
  forwardBackwardSweep(lat, u0);
  if (lat.axes.empty()) return u0;

  // Step 1 (Lemma 5, 1 round, Appendix A.C):
  //   v^(1) = G(u^(0), u^(0)),   u^(1) = G(v^(1), u^(0)).
  // Keep policy steps modest since only a warm start is needed.
  const int steps = (n > 1000) ? 10 : 16;
  Vector v1, u1;
  solveFrozenLattice(lat, u0, u0, v1, steps);
  solveFrozenLattice(lat, v1, u0, u1, steps);
  return u1;
}

bool CertTOPPCore::hasNonPositiveRhs(const Problem& prob) {
  for (Eigen::Index i = 0; i < prob.n; ++i) {
    if (i < prob.xLower.size() && prob.xLower[i] > 0.0) return true;
  }
  for (Eigen::Index r = 0; r < prob.nLinP; ++r) {
    const std::size_t ur = static_cast<std::size_t>(r);
    if (prob.linPRhsHi[ur] < 0.0 || prob.linPRhsLo[ur] < 0.0) return true;
  }
  for (Eigen::Index r = 0; r < prob.nLin1; ++r) {
    if (prob.lin1Rhs[static_cast<std::size_t>(r)] < 0.0) return true;
  }
  for (Eigen::Index r = 0; r < prob.nLin3; ++r) {
    if (prob.lin3Rhs[static_cast<std::size_t>(r)] < 0.0) return true;
  }
  for (Eigen::Index r = 0; r < prob.nNlP; ++r) {
    const std::size_t ur = static_cast<std::size_t>(r);
    if (prob.nlPRhsHi[ur] <= 0.0 || prob.nlPRhsLo[ur] <= 0.0) return true;
  }
  for (Eigen::Index r = 0; r < prob.nNl1; ++r) {
    if (prob.nl1Rhs[static_cast<std::size_t>(r)] <= 0.0) return true;
  }
  for (const auto& ep : prob.epRows) {
    if (ep.rhs <= 0.0) return true;
  }
  return false;
}

value_type CertTOPPCore::maxFeasibleScale(const Problem& prob, const Vector& seed) {
  const Eigen::Index n = prob.n;
  if (n <= 0 || seed.size() != n) return 0.0;

  value_type alpha1 = infty;   // linear scaling: c <= alpha1
  value_type alpha32 = infty;  // 3/2-degree scaling: c^{3/2} <= alpha32

  Vector sq(n);
  for (Eigen::Index i = 0; i < n; ++i) {
    if (!(seed[i] > 0.0) || !std::isfinite(seed[i])) return 0.0;
    sq[i] = std::sqrt(seed[i]);
    if (i < prob.xUpper.size() && std::isfinite(prob.xUpper[i])) {
      if (!(prob.xUpper[i] > 0.0)) return 0.0;
      alpha1 = std::min(alpha1, prob.xUpper[i] / seed[i]);
    }
    if (i < prob.xLower.size() && prob.xLower[i] > 0.0) return 0.0;
  }

  for (Eigen::Index r = 0; r < prob.nLinP; ++r) {
    const std::size_t ur = static_cast<std::size_t>(r);
    const int32_t i = prob.linPIdx[ur];
    const value_type a0 = prob.linPAm[ur], a1 = prob.linPAp[ur];
    const value_type v = a0 * seed[i] + a1 * seed[i + 1];
    const value_type rHi = prob.linPRhsHi[ur], rLo = prob.linPRhsLo[ur];
    if (rHi <= 0.0 || rLo <= 0.0) {
      const value_type tol = 1e-12 * (std::abs(a0 * seed[i]) + std::abs(a1 * seed[i + 1]));
      if (rHi <= 0.0 && !(v < -tol)) return 0.0;
      if (rLo <= 0.0 && !(-v < -tol)) return 0.0;
    }
    if (rHi > 0.0 && v > 0.0) alpha1 = std::min(alpha1, rHi / v);
    if (rLo > 0.0 && v < 0.0) alpha1 = std::min(alpha1, rLo / (-v));
  }
  for (Eigen::Index r = 0; r < prob.nLin1; ++r) {
    const std::size_t ur = static_cast<std::size_t>(r);
    const int32_t i = prob.lin1Idx[ur];
    const value_type a0 = prob.lin1Am[ur], a1 = prob.lin1Ap[ur];
    const value_type v = a0 * seed[i] + a1 * seed[i + 1];
    const value_type rhs = prob.lin1Rhs[ur];
    if (rhs <= 0.0) {
      const value_type tol = 1e-12 * (std::abs(a0 * seed[i]) + std::abs(a1 * seed[i + 1]));
      if (!(v < -tol)) return 0.0;
    } else if (v > 0.0) {
      alpha1 = std::min(alpha1, rhs / v);
    }
  }
  for (Eigen::Index r = 0; r < prob.nLin3; ++r) {
    const std::size_t ur = static_cast<std::size_t>(r);
    const int32_t i = prob.lin3Idx[ur];
    const value_type am = prob.lin3Am[ur], a0 = prob.lin3A0[ur], ap = prob.lin3Ap[ur];
    const value_type xm = (i > 0) ? seed[i - 1] : 0.0;
    const value_type xp = (i + 1 < n) ? seed[i + 1] : 0.0;
    const value_type v = am * xm + a0 * seed[i] + ap * xp;
    const value_type rhs = prob.lin3Rhs[ur];
    if (rhs <= 0.0) {
      const value_type tol =
          1e-12 * (std::abs(am * xm) + std::abs(a0 * seed[i]) + std::abs(ap * xp));
      if (!(v < -tol)) return 0.0;
    } else if (v > 0.0) {
      alpha1 = std::min(alpha1, rhs / v);
    }
  }
  for (Eigen::Index r = 0; r < prob.nQuad2; ++r) {
    const std::size_t ur = static_cast<std::size_t>(r);
    const int32_t i = prob.quad2Idx[ur];
    const value_type x0 = seed[i], x1 = seed[i + 1];
    const value_type val =
        prob.quad2Q0[ur] * x0 * x0 + 2.0 * prob.quad2Q1[ur] * x0 * x1 + prob.quad2Q2[ur] * x1 * x1;
    if (val > 0.0) alpha1 = std::min(alpha1, 1.0 / std::sqrt(val));
  }

  auto boundCubic = [&](value_type c3, value_type c1, value_type rhs) {
    if (!(rhs > 0.0)) {
      alpha1 = 0.0;
      return;
    }
    if (c3 > 0.0) {
      // Exact unique positive root t* of f(t) = c3 * t^3 + c1 * t - rhs = 0 (scale c = t^2).
      // Skip if current best scale bound tCur already satisfies f(tCur) <= 0.
      value_type tCur =
          std::isfinite(alpha1) ? std::sqrt(std::max<value_type>(alpha1, 0.0)) : infty;
      if (std::isfinite(alpha32))
        tCur = std::min(tCur, std::cbrt(std::max<value_type>(alpha32, 0.0)));
      if (std::isfinite(tCur) && c3 * tCur * tCur * tCur + c1 * tCur <= rhs) return;
      if (c1 == 0.0) {
        alpha32 = std::min(alpha32, rhs / c3);
        return;
      }
      const value_type a = std::cbrt(rhs / c3);
      // Start strictly above t* where f(t) >= 0, f'(t) > 0, f''(t) > 0 so Newton decreases monotonically.
      value_type t = (c1 > 0.0) ? std::min(a, rhs / c1) : (a + std::sqrt(-c1 / c3));
      for (int it = 0; it < 6; ++it) {
        const value_type t2 = t * t;
        const value_type f = (c3 * t2 + c1) * t - rhs;
        const value_type df = 3.0 * c3 * t2 + c1;
        if (!(df > 0.0)) break;
        const value_type step = f / df;
        t -= step;
        if (std::abs(step) <= 1e-13 * t) break;
      }
      if (t > 0.0) alpha1 = std::min(alpha1, t * t);
    } else if (c1 > 0.0) {
      // c3 <= 0, c1 > 0: c3 * t^3 <= 0 helps, so t = rhs / c1 is always safe; if c3 < 0 and peak
      // value at t_peak = sqrt(c1 / (-3 c3)) is < rhs, the constraint holds for all t >= 0.
      if (c3 < 0.0) {
        const value_type tPeak = std::sqrt(c1 / (-3.0 * c3));
        if ((2.0 / 3.0) * c1 * tPeak < rhs) return;
      }
      const value_type t = rhs / c1;
      alpha1 = std::min(alpha1, t * t);
    }
  };

  for (Eigen::Index r = 0; r < prob.nNlP; ++r) {
    const std::size_t ur = static_cast<std::size_t>(r);
    const int32_t i = prob.nlPIdx[ur];
    const value_type xm = (i > 0) ? seed[i - 1] : 0.0;
    const value_type xp = (i + 1 < n) ? seed[i + 1] : 0.0;
    const value_type lVal = prob.nlPCm[ur] * xm + prob.nlPC0[ur] * seed[i] + prob.nlPCp[ur] * xp;
    const value_type c3 = sq[i] * lVal;
    const value_type c1 = sq[i] * prob.nlPE[ur];
    boundCubic(c3, c1, prob.nlPRhsHi[ur]);
    boundCubic(-c3, -c1, prob.nlPRhsLo[ur]);
  }
  for (Eigen::Index r = 0; r < prob.nNl1; ++r) {
    const std::size_t ur = static_cast<std::size_t>(r);
    const int32_t i = prob.nl1Idx[ur];
    const value_type xm = (i > 0) ? seed[i - 1] : 0.0;
    const value_type xp = (i + 1 < n) ? seed[i + 1] : 0.0;
    const value_type lVal = prob.nl1Cm[ur] * xm + prob.nl1C0[ur] * seed[i] + prob.nl1Cp[ur] * xp;
    const value_type sg = prob.nl1Sign[ur];
    boundCubic(sg * sq[i] * lVal, sg * sq[i] * prob.nl1E[ur], prob.nl1Rhs[ur]);
  }
  for (Eigen::Index r = 0; r < prob.nQuad3; ++r) {
    const std::size_t ur = static_cast<std::size_t>(r);
    const int32_t i = prob.quad3Idx[ur];
    const value_type xm = (i > 0) ? seed[i - 1] : 0.0;
    const value_type x0 = seed[i];
    const value_type xp = (i + 1 < n) ? seed[i + 1] : 0.0;
    const value_type Q = prob.quad3Qmm[ur] * xm * xm + prob.quad3Q00[ur] * x0 * x0 +
                         prob.quad3Qpp[ur] * xp * xp + 2.0 * prob.quad3Qm0[ur] * xm * x0 +
                         2.0 * prob.quad3Qmp[ur] * xm * xp + 2.0 * prob.quad3Q0p[ur] * x0 * xp;
    const value_type x0Q = x0 * Q;
    if (x0Q > 0.0) alpha32 = std::min(alpha32, 1.0 / std::sqrt(x0Q));
  }
  for (const auto& es : prob.epSamples) {
    value_type xe = es.xCoeff0 * seed[es.col0] + es.xCoeff1 * seed[es.col1];
    value_type ae = es.aCoeff0 * seed[es.col0] + es.aCoeff1 * seed[es.col1];
    if (es.hasCol2) {
      xe += es.xCoeff2 * seed[es.col2];
      ae += es.aCoeff2 * seed[es.col2];
    }
    const auto ek = PentadiagonalIPM::evalEndpointQuintic(es.D, es.theta, xe, ae, es.zeroA0);
    if (!ek.valid) return 0.0;
    for (std::size_t ri = es.rowBegin; ri < es.rowEnd; ++ri) {
      const auto& ep = prob.epRows[ri];
      if (!(ep.rhs > 0.0)) return 0.0;
      if (ep.isSecondOrder) {
        const value_type val = ep.Fa * ek.sdd + ep.Fb * ek.sd * ek.sd;
        if (val > 0.0) alpha1 = std::min(alpha1, ep.rhs / val);
      } else {
        const value_type c3 =
            ep.Fa * ek.sddd + ep.Fb * ek.sd * ek.sdd + ep.Fc * ek.sd * ek.sd * ek.sd;
        const value_type c1 = ep.Fe * ek.sd;
        boundCubic(c3, c1, ep.rhs);
      }
    }
  }

  value_type cMax = alpha1;
  if (std::isfinite(alpha32)) cMax = std::min(cMax, std::cbrt(alpha32 * alpha32));
  return cMax;
}

bool CertTOPPCore::findInitialFeasible(const Problem& prob, Vector& x, value_type& failPos,
                                       value_type& warmScale) {
  warmScale = 0.0;
  failPos = m_data.gridpoints[0];
  const Eigen::Index n = prob.n;
  if (n <= 0) return false;

  const Vector& g = m_data.gridpoints;
  const value_type s0 = g[0], S = g[m_N] - s0;
  const value_type invS = (S > 0.0) ? (1.0 / S) : 1.0;

  // Smooth fallback arch: (4 u (1 - u))^{4/3} matches s^{4/3} zero-end-accel scaling.
  Vector archSeed(n);
  for (Eigen::Index i = 0; i < n; ++i) {
    value_type sNode = 0.0;
    if (prob.useBSpline) {
      if (prob.bsOff0 && i == 0) {
        sNode = g[0] + m_deltas[0] / 3.0;
      } else if (prob.bsOffN && i == n - 1) {
        sNode = g[m_N] - m_deltas[m_N - 1] / 3.0;
      } else {
        const Eigen::Index k = i - prob.bsOff0 + 1;  // in [1, N-1]
        sNode = (g[k - 1] + g[k] + g[k + 1]) / 3.0;
      }
    } else {
      sNode = g[i + 1];
    }
    const value_type u =
        std::clamp((sNode - s0) * invS, value_type(1e-12), value_type(1.0 - 1e-12));
    const value_type base = 4.0 * u * (1.0 - u);
    archSeed[i] = std::pow(base, (prob.zeroEndA0 || prob.zeroEndAN) ? (4.0 / 3.0) : 1.0);
  }

  if (!hasNonPositiveRhs(prob)) {
    // 1. Same-grid enforcement retry warm start: try both global Lemma 2 scaling and a wide,
    //    smoothly damped local dip around only the newly violated knots, picking whichever gives
    //    the shorter strictly feasible travel time.
    if (m_solveIndex > 0 && m_prevN == n && m_prevX.size() == n) {
      Vector warm = m_prevX * (m_prevXRef / prob.xRef);
      for (Eigen::Index i = 0; i < n; ++i) {
        if (std::isfinite(prob.xUpper[i]) && warm[i] > 0.99 * prob.xUpper[i])
          warm[i] = 0.99 * prob.xUpper[i];
      }
      const value_type cWarm = maxFeasibleScale(prob, warm);
      if (std::isfinite(cWarm) && cWarm > 0.0) {
        Vector bestCand = warm * std::min<value_type>(0.96 * cWarm, 0.995);
        value_type bestC = cWarm;
        if (cWarm < 0.92 && n >= 16) {
          // Compute per-node local violation scale, then smooth widely so we don't spike b''.
          Vector locScale = Vector::Ones(n);
          Vector sqW = warm.cwiseSqrt();
          for (Eigen::Index r = 0; r < prob.nLinP; ++r) {
            const std::size_t ur = static_cast<std::size_t>(r);
            const int32_t i = prob.linPIdx[ur];
            const value_type v = prob.linPAm[ur] * warm[i] + prob.linPAp[ur] * warm[i + 1];
            if (prob.linPRhsHi[ur] > 0.0 && v > 0.98 * prob.linPRhsHi[ur]) {
              const value_type sc = prob.linPRhsHi[ur] / v;
              locScale[i] = std::min(locScale[i], sc);
              locScale[i + 1] = std::min(locScale[i + 1], sc);
            }
            if (prob.linPRhsLo[ur] > 0.0 && -v > 0.98 * prob.linPRhsLo[ur]) {
              const value_type sc = prob.linPRhsLo[ur] / (-v);
              locScale[i] = std::min(locScale[i], sc);
              locScale[i + 1] = std::min(locScale[i + 1], sc);
            }
          }
          for (Eigen::Index r = 0; r < prob.nLin1; ++r) {
            const std::size_t ur = static_cast<std::size_t>(r);
            const int32_t i = prob.lin1Idx[ur];
            const value_type v = prob.lin1Am[ur] * warm[i] + prob.lin1Ap[ur] * warm[i + 1];
            if (prob.lin1Rhs[ur] > 0.0 && v > 0.98 * prob.lin1Rhs[ur]) {
              const value_type sc = prob.lin1Rhs[ur] / v;
              locScale[i] = std::min(locScale[i], sc);
              locScale[i + 1] = std::min(locScale[i + 1], sc);
            }
          }
          for (Eigen::Index r = 0; r < prob.nNlP; ++r) {
            const std::size_t ur = static_cast<std::size_t>(r);
            const int32_t i = prob.nlPIdx[ur];
            const value_type xm = (i > 0) ? warm[i - 1] : 0.0;
            const value_type xp = (i + 1 < n) ? warm[i + 1] : 0.0;
            const value_type F = sqW[i] * (prob.nlPCm[ur] * xm + prob.nlPC0[ur] * warm[i] +
                                           prob.nlPCp[ur] * xp + prob.nlPE[ur]);
            value_type ratio = 1.0;
            if (prob.nlPRhsHi[ur] > 0.0 && F > 0.98 * prob.nlPRhsHi[ur])
              ratio = std::min(ratio, prob.nlPRhsHi[ur] / F);
            if (prob.nlPRhsLo[ur] > 0.0 && -F > 0.98 * prob.nlPRhsLo[ur])
              ratio = std::min(ratio, prob.nlPRhsLo[ur] / (-F));
            if (ratio < 1.0) {
              const value_type sc = std::cbrt(ratio * ratio);
              locScale[i] = std::min(locScale[i], sc);
            }
          }
          for (Eigen::Index r = 0; r < prob.nQuad3; ++r) {
            const std::size_t ur = static_cast<std::size_t>(r);
            const int32_t i = prob.quad3Idx[ur];
            const value_type xm = (i > 0) ? warm[i - 1] : 0.0;
            const value_type x0 = warm[i];
            const value_type xp = (i + 1 < n) ? warm[i + 1] : 0.0;
            const value_type Q = prob.quad3Qmm[ur] * xm * xm + prob.quad3Q00[ur] * x0 * x0 +
                                 prob.quad3Qpp[ur] * xp * xp + 2.0 * prob.quad3Qm0[ur] * xm * x0 +
                                 2.0 * prob.quad3Qmp[ur] * xm * xp +
                                 2.0 * prob.quad3Q0p[ur] * x0 * xp;
            const value_type x0Q = x0 * Q;
            if (x0Q > 0.96) {
              const value_type sc = std::pow(1.0 / x0Q, 1.0 / 3.0);
              locScale[i] = std::min(locScale[i], sc);
            }
          }
          // Spread any local dip symmetrically by 2 nodes, then smooth with 8 Gaussian passes.
          Vector tmp(n);
          for (int spread = 0; spread < 2; ++spread) {
            tmp = locScale;
            for (Eigen::Index i = 0; i < n; ++i) {
              if (i > 0) tmp[i] = std::min(tmp[i], locScale[i - 1]);
              if (i + 1 < n) tmp[i] = std::min(tmp[i], locScale[i + 1]);
            }
            locScale.swap(tmp);
          }
          for (int pass = 0; pass < 8; ++pass) {
            tmp[0] = 0.75 * locScale[0] + 0.25 * locScale[1];
            tmp[n - 1] = 0.75 * locScale[n - 1] + 0.25 * locScale[n - 2];
            for (Eigen::Index i = 1; i + 1 < n; ++i)
              tmp[i] = 0.25 * locScale[i - 1] + 0.5 * locScale[i] + 0.25 * locScale[i + 1];
            locScale.swap(tmp);
          }
          Vector warmLoc = warm.cwiseProduct(locScale);
          const value_type cLoc = maxFeasibleScale(prob, warmLoc);
          if (std::isfinite(cLoc) && cLoc > 0.0) {
            Vector candLoc = warmLoc * std::min<value_type>(0.96 * cLoc, 0.995);
            value_type tGlobal = 0.0, tLoc = 0.0;
            for (Eigen::Index i = 0; i < n; ++i) {
              tGlobal += prob.w[i] / std::sqrt(bestCand[i]);
              tLoc += prob.w[i] / std::sqrt(candLoc[i]);
            }
            if (tLoc < tGlobal) {
              bestCand = std::move(candLoc);
              bestC = cLoc;
            }
          }
        }
        x = std::move(bestCand);
        warmScale = bestC;
        return true;
      }
    }

    // 2. Paper Section IV / Appendix A: lattice greatest-element upper bound + Lemma 2 scaling.
    Vector uLat = computeLatticeUpperBound(prob.lattice);
    // Keep strictly positive everywhere so Lemma 2 applies cleanly.
    const value_type maxLat = (uLat.size() == n) ? uLat.maxCoeff() : 0.0;
    if (std::isfinite(maxLat) && maxLat > 0.0) {
      const value_type floorLat = 1e-10 * maxLat;
      for (Eigen::Index i = 0; i < n; ++i) {
        if (!(uLat[i] > floorLat)) uLat[i] = std::min(prob.xUpper[i] * 0.5, floorLat);
      }
      // When QuinticSpline endpoint rows are present, ensure uLat[0], uLat[n-1] keep endpoint
      // slope gamma = a_end * D / x_end inside the monotone QuinticSpline domain.
      auto clampEndForQuintic = [&](bool isStart) {
        if (n < 2) return;
        const bool zeroA0 = isStart ? prob.zeroEndA0 : prob.zeroEndAN;
        const bool freeEndCtrl = isStart ? (prob.bsOff0 != 0) : (prob.bsOffN != 0);
        const value_type D = isStart ? m_deltas[0] : m_deltas[m_N - 1];
        const value_type gamMax = zeroA0 ? 0.60 : 0.85;
        if (prob.useBSpline && freeEndCtrl && n >= 3) {
          const Eigen::Index i0 = isStart ? 0 : (n - 1);
          const Eigen::Index i1 = isStart ? 1 : (n - 2);
          const Eigen::Index i2 = isStart ? 2 : (n - 3);
          const auto bw = bsplineKnotWeights(m_deltas, isStart ? 1 : (m_N - 1), prob.bsOff0 != 0,
                                             prob.bsOffN != 0);
          const value_type xC0 = isStart ? bw.wM : bw.wP;
          const value_type xC1 = bw.w0;
          const value_type xC2 = isStart ? bw.wP : bw.wM;
          const value_type aC0 = (isStart ? 0.5 : -0.5) * (isStart ? bw.dM : bw.dP);
          const value_type aC1 = (isStart ? 0.5 : -0.5) * bw.d0;
          const value_type aC2 = (isStart ? 0.5 : -0.5) * (isStart ? bw.dP : bw.dM);
          const value_type m0 = aC0 - gamMax * xC0 / D;
          const value_type m1 = aC1 - gamMax * xC1 / D;
          const value_type m2 = aC2 - gamMax * xC2 / D;
          const value_type val = m0 * uLat[i0] + m1 * uLat[i1] + m2 * uLat[i2];
          if (val > 0.0 && m2 > 0.0) {
            const value_type cap2 = -(m0 * uLat[i0] + m1 * uLat[i1]) / m2;
            if (cap2 > floorLat) {
              uLat[i2] = std::min(uLat[i2], cap2);
            } else {
              uLat[i2] = std::max(floorLat, 0.5 * uLat[i1]);
            }
          }
          return;
        }
        const Eigen::Index i0 = isStart ? 0 : (n - 1);
        const Eigen::Index i1 = isStart ? 1 : (n - 2);
        value_type xC0 = 1.0, xC1 = 0.0, aC0 = 0.0, aC1 = 0.0;
        if (prob.useBSpline) {
          const auto bw = bsplineKnotWeights(m_deltas, isStart ? 1 : (m_N - 1), prob.bsOff0 != 0,
                                             prob.bsOffN != 0);
          xC0 = bw.w0;
          xC1 = isStart ? bw.wP : bw.wM;
          aC0 = (isStart ? 0.5 : -0.5) * bw.d0;
          aC1 = (isStart ? 0.5 : -0.5) * (isStart ? bw.dP : bw.dM);
        } else {
          const value_type h0 = D;
          const value_type h1 = isStart ? m_deltas[1] : m_deltas[m_N - 2];
          aC0 = 0.5 * (h1 - h0) / (h0 * h1);
          aC1 = 0.5 * h0 / (h1 * (h0 + h1));
        }
        const value_type c1Eff = aC1 - gamMax * xC1 / D;
        const value_type c0Eff = gamMax * xC0 / D - aC0;
        if (c1Eff > 0.0) {
          if (c0Eff > 0.0) {
            uLat[i1] = std::min(uLat[i1], (c0Eff / c1Eff) * uLat[i0]);
          } else {
            uLat[i1] = std::max(floorLat, 0.5 * uLat[i0]);
          }
        }
      };
      if (!prob.epSamples.empty()) {
        clampEndForQuintic(true);
        clampEndForQuintic(false);
      }

      const value_type cLat = maxFeasibleScale(prob, uLat);
      if (std::isfinite(cLat) && cLat > 0.0) {
        Vector candLat = uLat * std::min<value_type>(0.90 * cLat, 0.98);
        // Compare against smooth arch fallback if lattice scaling was heavily pinched (cLat << 1).
        if (cLat >= 0.05) {
          x = std::move(candLat);
          return true;
        }
        const value_type cArch = maxFeasibleScale(prob, archSeed);
        if (std::isfinite(cArch) && cArch > 0.0) {
          Vector candArch = archSeed * (0.85 * cArch);
          value_type tLat = 0.0, tArch = 0.0;
          for (Eigen::Index i = 0; i < n; ++i) {
            tLat += prob.w[i] / std::sqrt(candLat[i]);
            tArch += prob.w[i] / std::sqrt(candArch[i]);
          }
          x = (tArch < tLat) ? std::move(candArch) : std::move(candLat);
          return true;
        }
        x = std::move(candLat);
        return true;
      }
    }

    // 3. Smooth arch fallback scaled via Lemma 2.
    const value_type cArch = maxFeasibleScale(prob, archSeed);
    if (std::isfinite(cArch) && cArch > 0.0) {
      x = archSeed * (0.80 * cArch);
      return true;
    }
  }

  // 4. General Phase-I fallback (handles lower velocity bounds xLower > 0 or static constraints).
  PentadiagonalIPM::PhaseIInfo info;
  if (m_ipm.solvePhaseI(prob, archSeed, x, &info)) return true;
  if (info.worstNode == -2)
    failPos = g[m_N];
  else if (info.worstNode >= 0 && info.worstNode < n) {
    const Eigen::Index gk = std::clamp<Eigen::Index>(info.worstNode - prob.bsOff0 + 1, 0, m_N);
    failPos = g[gk];
  } else
    failPos = g[0];
  return false;
}

}  // namespace algorithm
}  // namespace vegam
