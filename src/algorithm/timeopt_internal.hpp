#ifndef VEGAM_SRC_ALGORITHM_TIMEOPT_INTERNAL_HPP
#define VEGAM_SRC_ALGORITHM_TIMEOPT_INTERNAL_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include "algorithm/timeopt_core.hpp"
#include "algorithm/timeopt_pruner.hpp"
#include "algorithm/tool_curve.hpp"
#include "algorithm/torque_curve.hpp"
#include "tolerances.hpp"

#include <vegam/constraint/joint_acceleration.hpp>
#include <vegam/constraint/joint_velocity.hpp>

namespace vegam {
namespace algorithm {
namespace timeopt_detail {

constexpr value_type kUBoundInactive = 1e11;
constexpr value_type kSampleSpacing = 0.01;
constexpr value_type kEndGammaMax =
    2.0 / 3.0;  // Exact S-curve monotonicity/jerk ratio a1 <= 2/3 x1/D
constexpr value_type kModelMargin = 2e-3;
constexpr value_type kFastVelMargin = 1.5e-3;
constexpr value_type kFastAccMargin = 2.2e-2;
constexpr value_type kFastJerkMargin = 1.4e-2;
constexpr value_type kFast2ndAccMargin = 6.0e-3;
constexpr int kEndpointRefinement = 6;
constexpr int kFastEndpointRefinement = 5;

inline value_type dot4(const value_type a[4], const value_type* x) {
  return a[0] * x[0] + a[1] * x[1] + a[2] * x[2] + a[3] * x[3];
}

// Combine physical 3rd-order coefficients (fa * sddd + fb * sd * sdd + fc * sd^3) into B-spline
// control weights p for sqrt(x) * p^T r, where sddd = 0.5 x'' sqrt(x), sd*sdd = 0.5 x' sqrt(x).
inline std::array<value_type, 4> combineBasis3rd(value_type fa, value_type fb, value_type fc,
                                                 value_type xRef32,
                                                 const std::array<value_type, 4>& b,
                                                 const std::array<value_type, 4>& db,
                                                 const std::array<value_type, 4>& ddb) {
  const value_type cA = 0.5 * fa * xRef32;
  const value_type cB = 0.5 * fb * xRef32;
  const value_type cC = fc * xRef32;
  std::array<value_type, 4> p;
  for (int d = 0; d < 4; ++d) {
    const std::size_t ud = static_cast<std::size_t>(d);
    p[ud] = cA * ddb[ud] + cB * db[ud] + cC * b[ud];
  }
  return p;
}

// Interpolate squared velocity upper bound xHi = v_max^2 by linearly interpolating 1 / sqrt(xHi)
// (= ||dq/ds|| / v_lim). Exact for linear speed gain, conservative (HM <= AM) for linear limit
// ramps, and remains finite even when one endpoint has an infinite bound.
inline value_type interpXHi(value_type xHi0, value_type xHi1, value_type w0, value_type w1) {
  const bool f0 = std::isfinite(xHi0), f1 = std::isfinite(xHi1);
  if (!f0 && !f1) return infty;
  if (f0 && !(xHi0 > 0.0)) return xHi0;
  if (f1 && !(xHi1 > 0.0)) return xHi1;
  const value_type inv0 = f0 ? (1.0 / std::sqrt(xHi0)) : 0.0;
  const value_type inv1 = f1 ? (1.0 / std::sqrt(xHi1)) : 0.0;
  const value_type inv = w0 * inv0 + w1 * inv1;
  return inv > 0.0 ? (1.0 / (inv * inv)) : infty;
}

// O(h^3) concave-corrected harmonic interpolation of xHi = v_max^2 on [g_k, g_{k+1}].
// When f(s) = 1 / sqrt(xHi(s)) = ||J q'|| / v_lim is concave (local tool-speed peak inside the
// interval), adds the exact quadratic sagitta 0.5 * lam * (1 - lam) * h^2 * max(0, -f'').
template <typename InvVAt, typename StepsAt>
inline value_type interpXHiCurved(Eigen::Index k, Eigen::Index N, value_type lam,
                                  const Vector& deltas, InvVAt&& invVAt, StepsAt&& stepsAt) {
  bool ok0 = false, ok1 = false;
  value_type f0 = 0.0, f1 = 0.0;
  const value_type raw0 = invVAt(k, ok0, f0);
  if (!ok0) return raw0;
  const value_type raw1 = invVAt(k + 1, ok1, f1);
  if (!ok1) return raw1;
  const value_type w0 = 1.0 - lam, w1 = lam;
  const value_type fLin = w0 * f0 + w1 * f1;
  if (!(fLin > 0.0)) return infty;
  const value_type h = deltas[k];
  bool haveL = false, haveR = false;
  value_type d2L = 0.0, d2R = 0.0;
  if (k > 0 && !stepsAt(k)) {
    bool okM = false;
    value_type fM = 0.0;
    invVAt(k - 1, okM, fM);
    if (okM) {
      const value_type hL = deltas[k - 1];
      d2L = 2.0 * ((f1 - f0) / h - (f0 - fM) / hL) / (hL + h);
      haveL = std::isfinite(d2L);
    }
  }
  if (k + 1 < N && !stepsAt(k + 1)) {
    bool okP = false;
    value_type fP = 0.0;
    invVAt(k + 2, okP, fP);
    if (okP) {
      const value_type hR = deltas[k + 1];
      d2R = 2.0 * ((fP - f1) / hR - (f1 - f0) / h) / (h + hR);
      haveR = std::isfinite(d2R);
    }
  }
  const value_type d2 = (haveL && haveR) ? (w0 * d2L + w1 * d2R) : haveL ? d2L : haveR ? d2R : 0.0;
  const value_type sagitta =
      d2 < 0.0 ? std::min<value_type>(0.5 * lam * (1.0 - lam) * h * h * (-d2), 0.25 * fLin) : 0.0;
  const value_type fCorr = fLin + sagitta;
  return 1.0 / (fCorr * fCorr);
}

// Detect whether a single column of linear rows (fa, fb) consists of antipodal pairs either split
// [0..half) vs [half..nr) or adjacent (2*j, 2*j+1).
inline void detectPairedColumn(const value_type* fa, const value_type* fb, Eigen::Index nr,
                               bool& splitPaired, bool& adjPaired) {
  splitPaired = (nr >= 2 && (nr % 2 == 0));
  if (splitPaired) {
    const Eigen::Index half = nr / 2;
    for (Eigen::Index r = 0; r < half; ++r) {
      if (fa[r] != -fa[r + half] || fb[r] != -fb[r + half]) {
        splitPaired = false;
        break;
      }
    }
  }
  adjPaired = (!splitPaired && nr >= 2 && (nr % 2 == 0));
  if (adjPaired) {
    for (Eigen::Index r = 0; r < nr; r += 2) {
      if (fa[r] != -fa[r + 1] || fb[r] != -fb[r + 1]) {
        adjPaired = false;
        break;
      }
    }
  }
}

// Detect whether linear rows in ConstraintParams are antipodal pairs consistently across [0..N].
template <class ParamsT>
inline void detectPairedConstraintRows(const ParamsT& p, Eigen::Index N, bool& splitPaired,
                                       bool& adjPaired) {
  splitPaired = false;
  adjPaired = false;
  if (!p.hasLinear()) return;
  const Eigen::Index nr = p.G.rows();
  if (nr < 2 || (nr % 2 != 0)) return;
  bool allSplit = true, allAdj = true;
  for (Eigen::Index col = 0; col <= N && (allSplit || allAdj); ++col) {
    bool sp = false, ap = false;
    detectPairedColumn(p.Fa.col(col).data(), p.Fb.col(col).data(), nr, sp, ap);
    if (!sp) allSplit = false;
    if (!ap) allAdj = false;
  }
  splitPaired = allSplit;
  adjPaired = !allSplit && allAdj;
}

// Tighten squared-speed upper bound `xHi` from a ToolCurve velocity constraint (box or norm).
// Returns false on static infeasibility (recording `failPos`).
inline bool tightenToolCurveVelocityBound(const detail::ToolCurve& curve, bool isBox,
                                          Eigen::Index k, value_type s, value_type ds,
                                          value_type kappa, value_type& xHi, value_type& failPos) {
  detail::ToolCurve::Point pt;
  curve.eval(k, ds, pt);
  if (isBox) {
    const auto* box = curve.box(detail::ToolCurve::kVelocity);
    Eigen::Vector3d lo3, hi3;
    const Eigen::Index mc = box->count();
    box->limitsInto(s, lo3.head(mc), hi3.head(mc));
    for (Eigen::Index j = 0; j < mc; ++j) {
      const value_type v = pt.d1[j];
      if (v > 0.0 && std::isfinite(hi3[j])) {
        const value_type lim = hi3[j] > 0.0 ? kappa * hi3[j] : hi3[j];
        if (lim <= 0.0) {
          failPos = s;
          return false;
        }
        const value_type ratio = lim / v;
        xHi = std::min(xHi, ratio * ratio);
      } else if (v < 0.0 && std::isfinite(lo3[j])) {
        const value_type lim = lo3[j] < 0.0 ? kappa * (-lo3[j]) : -lo3[j];
        if (lim <= 0.0) {
          failPos = s;
          return false;
        }
        const value_type ratio = lim / (-v);
        xHi = std::min(xHi, ratio * ratio);
      }
    }
  } else if (curve.velocity()) {
    const value_type lim = kappa * curve.velocity()->limitAt(s);
    const value_type nrm2 = pt.d1.squaredNorm();
    if (std::isfinite(lim) && nrm2 > 0.0) xHi = std::min(xHi, (lim * lim) / nrm2);
  }
  return true;
}

// Emit 2nd-order linear half-space pairs (fa * sdd + fb * sd^2 in [-rhsLo, rhsHi]) for a ToolCurve
// acceleration constraint (axis box or inscribed 2D polygon for Euclidean norm).
template <class EmitPairFn>
inline bool forEachToolCurveAccPair(const detail::ToolCurve& curve, bool isBox, Eigen::Index k,
                                    value_type s, value_type ds, value_type kappa,
                                    EmitPairFn&& emitPair) {
  detail::ToolCurve::Point pt;
  curve.eval(k, ds, pt);
  if (isBox) {
    const auto* box = curve.box(detail::ToolCurve::kAcceleration);
    Eigen::Vector3d lo3, hi3;
    const Eigen::Index mc = box->count();
    box->limitsInto(s, lo3.head(mc), hi3.head(mc));
    for (Eigen::Index j = 0; j < mc; ++j) {
      if (!emitPair(pt.d1[j], pt.d2[j], hi3[j] > 0.0 ? kappa * hi3[j] : hi3[j],
                    std::isfinite(hi3[j]), lo3[j] < 0.0 ? kappa * (-lo3[j]) : -lo3[j],
                    std::isfinite(lo3[j])))
        return false;
    }
  } else if (curve.acceleration()) {
    const value_type lim = kappa * curve.acceleration()->limitAt(s);
    if (std::isfinite(lim)) {
      const value_type n1 = pt.d1.norm(), n2 = pt.d2.norm();
      const value_type nMax = std::max(n1, n2);
      if (nMax > 0.0) {
        const Eigen::Vector3d e1 = (n1 >= n2 ? pt.d1 : pt.d2) / nMax;
        Eigen::Vector3d perp = (n1 >= n2 ? pt.d2 : pt.d1);
        perp -= perp.dot(e1) * e1;
        const value_type nPerp = perp.norm();
        if (nPerp <= 1e-14 * nMax) {
          const value_type fa = e1.dot(pt.d1), fb = e1.dot(pt.d2);
          if (!emitPair(fa, fb, lim, true, lim, true)) return false;
        } else {
          const Eigen::Vector3d e2 = perp / nPerp;
          const auto& poly = detail::ToolCurve::unitPolygon2D();
          const value_type rhs = lim * poly.radius;
          const value_type d1e1 = e1.dot(pt.d1), d1e2 = e2.dot(pt.d1);
          const value_type d2e1 = e1.dot(pt.d2), d2e2 = e2.dot(pt.d2);
          for (Eigen::Index f = 0; f < poly.normals.rows(); ++f) {
            const value_type nx = poly.normals(f, 0), ny = poly.normals(f, 1);
            const value_type fa = nx * d1e1 + ny * d1e2;
            const value_type fb = nx * d2e1 + ny * d2e2;
            if (!emitPair(fa, fb, rhs, true, rhs, true)) return false;
          }
        }
      }
    }
  }
  return true;
}

// Emit 2nd-order linear pairs (a * sdd + b * sd^2 in [-rhsLo, rhsHi]) for a TorqueCurve.
template <class HeadroomFn, class EmitPairFn>
inline bool forEachTorqueCurvePair(const detail::TorqueCurve& tc, Eigen::Index k, value_type ds,
                                   value_type kappa, HeadroomFn&& headroom, EmitPairFn&& emitPair) {
  const auto loc = tc.locate(k, ds);
  for (std::size_t blk = 0; blk < tc.numBlocks(); ++blk) {
    detail::TorqueCurve::Coefficients coef;
    tc.evalBlock(loc, blk, &coef, nullptr);
    const auto& lim = tc.limits(k, blk);
    const Eigen::Index nb = tc.blockCount(blk);
    for (Eigen::Index j = 0; j < nb; ++j) {
      const bool hasHi = (lim.hiMask & (1u << j)) != 0;
      const bool hasLo = (lim.loMask & (1u << j)) != 0;
      if (!hasHi && !hasLo) continue;
      const value_type rhsHi = hasHi ? headroom(kappa, lim.upper[j], coef.c[j]) : infty;
      const value_type rhsLo = hasLo ? headroom(kappa, -lim.lower[j], -coef.c[j]) : infty;
      if (!emitPair(coef.a[j], coef.b[j], rhsHi, hasHi, rhsLo, hasLo)) return false;
    }
  }
  return true;
}

// Emit 3rd-order torque-rate pairs (a * sddd + p * sd*sdd + q * sd^3 + r * sd in [-rhsLo, rhsHi]).
template <class EmitPairFn>
inline bool forEachTorqueRatePair(const detail::TorqueCurve& tc, Eigen::Index k, value_type ds,
                                  value_type kappa, EmitPairFn&& emitPair) {
  const auto loc = tc.locate(k, ds);
  for (std::size_t blk = 0; blk < tc.numBlocks(); ++blk) {
    detail::TorqueCurve::RateCoefficients rc;
    tc.evalBlock(loc, blk, nullptr, nullptr, &rc, nullptr);
    const auto& lim = tc.rateLimits(k, blk);
    const Eigen::Index nb = tc.blockCount(blk);
    for (Eigen::Index j = 0; j < nb; ++j) {
      const bool hasHi = (lim.hiMask & (1u << j)) != 0;
      const bool hasLo = (lim.loMask & (1u << j)) != 0;
      if (!hasHi && !hasLo) continue;
      if (!emitPair(rc.a[j], rc.p[j], rc.q[j], rc.r[j], hasHi ? kappa * lim.upper[j] : infty, hasHi,
                    hasLo ? kappa * (-lim.lower[j]) : infty, hasLo))
        return false;
    }
  }
  return true;
}

// Emit 3rd-order tool-jerk pairs (fa * sddd + fb * sd*sdd + fc * sd^3 in [-rhsLo, rhsHi]).
template <class EmitPairFn>
inline bool forEachToolCurveJerkPair(const detail::ToolCurve& curve, bool isBox, Eigen::Index k,
                                     value_type s, value_type ds, value_type kappa,
                                     EmitPairFn&& emitPair) {
  detail::ToolCurve::Point pt;
  curve.eval(k, ds, pt);
  if (isBox) {
    const auto* box = curve.box(detail::ToolCurve::kJerk);
    Eigen::Vector3d lo3, hi3;
    const Eigen::Index m = box->count();
    box->limitsInto(s, lo3.head(m), hi3.head(m));
    for (Eigen::Index j = 0; j < m; ++j) {
      if (!emitPair(pt.d1[j], 3.0 * pt.d2[j], pt.d3[j], hi3[j] > 0.0 ? kappa * hi3[j] : hi3[j],
                    std::isfinite(hi3[j]), lo3[j] < 0.0 ? kappa * (-lo3[j]) : -lo3[j],
                    std::isfinite(lo3[j])))
        return false;
    }
  } else if (curve.jerk()) {
    const value_type lim = kappa * curve.jerk()->limitAt(s);
    if (std::isfinite(lim)) {
      const auto& poly = detail::ToolCurve::unitPolyhedron3D();
      const value_type rhs = lim * poly.radius;
      for (Eigen::Index f = 0; f < poly.normals.rows(); ++f) {
        const Eigen::Vector3d nrm = poly.normals.row(f).transpose();
        if (!emitPair(nrm.dot(pt.d1), 3.0 * nrm.dot(pt.d2), nrm.dot(pt.d3), rhs, true, rhs, true))
          return false;
      }
    }
  }
  return true;
}

// Convert bucket counts in place into exclusive prefix-sum write cursors.
inline void exclusiveScan(std::vector<Eigen::Index>& counts) {
  Eigen::Index off = 0;
  for (Eigen::Index& cnt : counts) {
    const Eigen::Index c = cnt;
    cnt = off;
    off += c;
  }
}

}  // namespace timeopt_detail

struct TimeOptCore::RetryCache {
  struct Slice {
    std::size_t begin = 0;
    std::size_t end = 0;
  };

  struct MidSample {
    Eigen::Index k = 0;
    value_type s = 0.0;
    Eigen::Index cs = 0;
    std::array<value_type, 4> b{}, db{}, ddb{};
    bool isExtra = false;
  };

  struct CachedMidSample {
    MidSample ms;
    value_type frac = 0.0;
    bool recordSampled = false;
    bool isNew = false;
    timeopt_detail::Bounds2D bounds;
    Slice linP, lin1;
    bool hasNl = false;
    Slice nlP, nl1;
  };

  struct CachedLeftKnot {
    MidSample ms;
    Slice linP, lin1;
  };

  enum class BuiltInKind { kVel, kAcc, kTorque, kToolVel, kToolAcc, kGeneralParam };
  struct BuiltInEntry {
    BuiltInKind kind;
    std::size_t cid;
    const constraint::JointVelocity* vel = nullptr;
    const constraint::JointAcceleration* acc = nullptr;
    const detail::ToolCurve* tool = nullptr;
    bool toolBox = false;
    const ConstraintParams* param = nullptr;
    bool splitPaired = false;
    bool adjPaired = false;
  };

  bool valid = false;
  Eigen::Index gridSize = 0;
  std::vector<Vector> prevLimitScale;
  bool hasGeneralXBounds = false;

  // Cached spline, objective, and gridpoint basis.
  value_type s0 = 0.0, S = 1.0, invS = 1.0, invS2 = 1.0;
  value_type xRef = 1.0, modelTight = 1.0, absXTol = 0.0;
  bool thirdOrder = false, useQuintic = false, epQuintic0 = false, epQuinticN = false;
  bool zeroEndA0 = false, zeroEndAN = false;
  int subSamples = 2;
  Eigen::Index nFree = 0;
  detail::ClampedCubicBSpline spline;
  std::vector<ObjSample> obj;
  Vector rUpper;
  std::vector<Eigen::Index> gridCol;
  std::vector<std::array<value_type, 4>> gridB, gridDb, gridDdb;

  // Per-retry dirty masks (0 = clean, 1 = dirty): 2nd-order changes also mark 3rd-order dirty
  // because 3D jerk pruning depends on the 2D (x, u) envelope bounds.
  std::vector<uint8_t> nodeDirty2nd;
  std::vector<uint8_t> nodeDirty3rd;
  std::vector<uint8_t> intervalDirty2nd;
  std::vector<uint8_t> intervalDirty3rd;
  std::vector<uint8_t> extraAdded;

  // Flat row arenas (cleared on new grid; dirty buckets append to tail on retries).
  std::vector<LinearPairRow> linPairArena;
  std::vector<LinearRow> linOneArena;
  std::vector<StagedNlPair> nlPairArena;
  std::vector<StagedNlOne> nlOneArena;
  std::size_t lastLinPairs = 0, lastLinOnes = 0;
  std::size_t lastNlSamples = 0, lastNlPairs = 0, lastNlOnes = 0;

  // Bucket 1: Gridpoint 2nd-order rows, bounds, and local speed envelope.
  std::vector<Slice> gridLP, gridL1;
  std::vector<timeopt_detail::Bounds2D> gridBounds;
  Vector gridEnv2nd;

  // Bucket 2: Quarter-point velocity geometry & rows.
  bool hasQuarterVel = false;
  bool quarterHasJointVel = false;
  Vector sVel;
  Vectors dqsVel;
  std::vector<Eigen::Index> qCol;
  std::vector<std::array<value_type, 4>> qB;
  std::vector<Slice> quarterLP, quarterL1;

  // Bucket 3 & 4: Interior midSamples & left-knot samples with cached path derivatives.
  std::vector<CachedMidSample> midSamples;
  Vectors midDq, midDdq, midDddq;
  std::vector<CachedLeftKnot> leftKnots;
  Vectors leftDq, leftDdq;
  std::vector<BuiltInEntry> builtInMidEntries;
  std::vector<BuiltInEntry> builtInLeftEntries;

  // Bucket 5: Endpoint monotonicity linear rows.
  Slice epMonoL1;

  // Bucket 6: Gridpoint 3rd-order samples (g_k+ and optional g_{k+1}-).
  std::vector<uint8_t> needLeftSide;
  std::vector<uint8_t> gridRightHasNl, gridLeftHasNl;
  std::vector<Slice> gridRightNlP, gridRightNl1, gridLeftNlP, gridLeftNl1;

  // Bucket 7: Endpoint QuinticSpline samples & rows (start and end separately).
  std::vector<EndpointSample> epStartSamples, epEndSamples;
  std::vector<EndpointRow> epStartRows, epEndRows;
  std::vector<value_type> epStartSampledFracs, epEndSampledFracs;

  void clearArenasAndBuckets() {
    linPairArena.clear();
    linOneArena.clear();
    nlPairArena.clear();
    nlOneArena.clear();
    gridLP.clear();
    gridL1.clear();
    gridBounds.clear();
    quarterLP.clear();
    quarterL1.clear();
    midSamples.clear();
    midDq.clear();
    midDdq.clear();
    midDddq.clear();
    leftKnots.clear();
    leftDq.clear();
    leftDdq.clear();
    builtInMidEntries.clear();
    builtInLeftEntries.clear();
    epMonoL1 = {};
    needLeftSide.clear();
    gridRightHasNl.clear();
    gridLeftHasNl.clear();
    gridRightNlP.clear();
    gridRightNl1.clear();
    gridLeftNlP.clear();
    gridLeftNl1.clear();
    epStartSamples.clear();
    epEndSamples.clear();
    epStartRows.clear();
    epEndRows.clear();
    epStartSampledFracs.clear();
    epEndSampledFracs.clear();
  }

  template <class T>
  static Slice recordSlice(std::vector<T>& arena, const std::vector<T>& src, std::size_t srcBegin) {
    const std::size_t a0 = arena.size();
    if (srcBegin < src.size())
      arena.insert(arena.end(), src.begin() + static_cast<std::ptrdiff_t>(srcBegin), src.end());
    return {a0, arena.size()};
  }

  template <class T>
  static void emitSlice(const std::vector<T>& arena, Slice sl, std::vector<T>& dst) {
    if (sl.begin < sl.end)
      dst.insert(dst.end(), arena.begin() + static_cast<std::ptrdiff_t>(sl.begin),
                 arena.begin() + static_cast<std::ptrdiff_t>(sl.end));
  }
};

struct TimeOptCore::BuildContext {
  using MidSample = RetryCache::MidSample;

  Problem& prob;
  value_type& failPos;
  RetryCache& cache;
  bool reuseCache = false;
  std::vector<std::pair<Eigen::Index, value_type>> newExtraFractions;

  BuildContext(Problem& p, value_type& fp, RetryCache& c, bool reuse = false)
      : prob(p), failPos(fp), cache(c), reuseCache(reuse) {}

  value_type s0 = 0.0;
  value_type S = 1.0;
  value_type invS = 1.0;
  value_type invS2 = 1.0;
  Eigen::Index nFree = 0;
  bool thirdOrder = false;
  bool useQuintic = false;
  bool epQuintic0 = false;
  bool epQuinticN = false;
  value_type modelTight = 1.0;
  value_type absXTol = 0.0;
  int subSamples = 2;

  std::vector<Eigen::Index> gridCol;
  std::vector<std::array<value_type, 4>> gridB;
  std::vector<std::array<value_type, 4>> gridDb;
  std::vector<std::array<value_type, 4>> gridDdb;

  std::vector<LinearPairRow> linPairs;
  std::vector<LinearRow> linOnes;
  timeopt_detail::Pruner2D pruner;
  std::vector<timeopt_detail::Bounds2D> gridBounds;
  Vector gridEnv;
  struct EnvLine {
    value_type m, c;
  };
  std::vector<std::size_t> envUBegin, envVBegin;
  std::vector<EnvLine> envULines, envVLines;
  std::vector<timeopt_detail::Bounds2D> midBounds;

  value_type xRef32 = 1.0;
  value_type xRef12 = 1.0;
  std::vector<StagedNlSample> stagedSamples;
  std::vector<StagedNlPair> stagedPairs;
  std::vector<StagedNlOne> stagedOnes;
  Vector jLo, jHi, jtLo, jtHi;
  std::vector<Eigen::Index> jerkOrder;
  std::vector<Eigen::Index> jerkCerts;
  std::vector<value_type> jerkScore;

  void evalBasis(value_type sPhys, Eigen::Index& colStart, std::array<value_type, 4>& b,
                 std::array<value_type, 4>& dbPhys, std::array<value_type, 4>& ddbPhys) const {
    const value_type u = std::clamp((sPhys - s0) * invS, value_type(0.0), value_type(1.0));
    const detail::CubicBSplineSample smp = prob.spline.eval(u);
    mapToFreeControls(smp.span, nFree, smp.b, colStart, b);
    Eigen::Index cs1 = 0, cs2 = 0;
    mapToFreeControls(smp.span, nFree, smp.db, cs1, dbPhys);
    mapToFreeControls(smp.span, nFree, smp.ddb, cs2, ddbPhys);
    for (int d = 0; d < 4; ++d) {
      dbPhys[static_cast<std::size_t>(d)] *= invS;
      ddbPhys[static_cast<std::size_t>(d)] *= invS2;
    }
  }

  bool pushLinearRow(Eigen::Index colStart, const std::array<value_type, 4>& a, value_type rhs,
                     value_type pos) {
    if (!std::isfinite(rhs)) {
      if (rhs < 0.0) {
        failPos = pos;
        return false;
      }
      return true;
    }
    const value_type aNorm =
        std::max({std::abs(a[0]), std::abs(a[1]), std::abs(a[2]), std::abs(a[3])});
    if (!(aNorm > 0.0)) {
      if (rhs < -detail::kRelativeZero * std::max<value_type>(1.0, std::abs(rhs))) {
        failPos = pos;
        return false;
      }
      return true;
    }
    const value_type scale = std::max({aNorm, std::abs(rhs), value_type(1e-300)});
    const value_type invScale = 1.0 / scale;
    linOnes.push_back({colStart,
                       {a[0] * invScale, a[1] * invScale, a[2] * invScale, a[3] * invScale},
                       rhs * invScale});
    return true;
  }

  bool pushLinearPair(Eigen::Index colStart, const std::array<value_type, 4>& a, value_type rhsHi,
                      bool hasHi, value_type rhsLo, bool hasLo, value_type pos) {
    if (hasHi && !std::isfinite(rhsHi)) {
      if (rhsHi < 0.0) {
        failPos = pos;
        return false;
      }
      hasHi = false;
    }
    if (hasLo && !std::isfinite(rhsLo)) {
      if (rhsLo < 0.0) {
        failPos = pos;
        return false;
      }
      hasLo = false;
    }
    if (!hasHi && !hasLo) return true;
    const value_type aNorm =
        std::max({std::abs(a[0]), std::abs(a[1]), std::abs(a[2]), std::abs(a[3])});
    if (!(aNorm > 0.0)) {
      if ((hasHi && rhsHi < -detail::kRelativeZero * std::max<value_type>(1.0, std::abs(rhsHi))) ||
          (hasLo && rhsLo < -detail::kRelativeZero * std::max<value_type>(1.0, std::abs(rhsLo)))) {
        failPos = pos;
        return false;
      }
      return true;
    }
    if (hasHi && hasLo) {
      const value_type rMin = std::min(std::abs(rhsHi), std::abs(rhsLo));
      const value_type rMax = std::max(std::abs(rhsHi), std::abs(rhsLo));
      if (rMax <= 1e4 * std::max({aNorm, rMin, value_type(1e-300)})) {
        const value_type scale = std::max({aNorm, rMax, value_type(1e-300)});
        const value_type invScale = 1.0 / scale;
        linPairs.push_back({colStart,
                            {a[0] * invScale, a[1] * invScale, a[2] * invScale, a[3] * invScale},
                            rhsHi * invScale,
                            rhsLo * invScale});
        return true;
      }
    }
    if (hasHi && !pushLinearRow(colStart, a, rhsHi, pos)) return false;
    if (hasLo) {
      const std::array<value_type, 4> aNeg = {-a[0], -a[1], -a[2], -a[3]};
      if (!pushLinearRow(colStart, aNeg, rhsLo, pos)) return false;
    }
    return true;
  }

  bool pushNlPair(const std::array<value_type, 4>& pRaw, value_type eRaw, value_type rhsHiRaw,
                  bool hasHi, value_type rhsLoRaw, bool hasLo, value_type pos) {
    if (hasHi && !std::isfinite(rhsHiRaw)) {
      if (rhsHiRaw < 0.0) {
        failPos = pos;
        return false;
      }
      hasHi = false;
    }
    if (hasLo && !std::isfinite(rhsLoRaw)) {
      if (rhsLoRaw < 0.0) {
        failPos = pos;
        return false;
      }
      hasLo = false;
    }
    if (!hasHi && !hasLo) return true;
    const value_type pNorm =
        std::max({std::abs(pRaw[0]), std::abs(pRaw[1]), std::abs(pRaw[2]), std::abs(pRaw[3])});
    if (!(pNorm > 0.0) && eRaw == 0.0) {
      if ((hasHi && rhsHiRaw < -detail::kRelativeZero) ||
          (hasLo && rhsLoRaw < -detail::kRelativeZero)) {
        failPos = pos;
        return false;
      }
      return true;
    }
    if (hasHi && hasLo) {
      const value_type rMin = std::min(std::abs(rhsHiRaw), std::abs(rhsLoRaw));
      const value_type rMax = std::max(std::abs(rhsHiRaw), std::abs(rhsLoRaw));
      if (rMax <= 1e4 * std::max({pNorm, std::abs(eRaw), rMin, value_type(1e-300)})) {
        const value_type scale = std::max({pNorm, std::abs(eRaw), rMax, value_type(1e-300)});
        const value_type invScale = 1.0 / scale;
        StagedNlPair pair;
        for (int d = 0; d < 4; ++d)
          pair.p[static_cast<std::size_t>(d)] = pRaw[static_cast<std::size_t>(d)] * invScale;
        pair.e = eRaw * invScale;
        pair.rhsHi = rhsHiRaw * invScale;
        pair.rhsLo = rhsLoRaw * invScale;
        stagedPairs.push_back(pair);
        return true;
      }
    }
    auto pushOne = [&](value_type sign, value_type rhsRaw) {
      const value_type scale =
          std::max({pNorm, std::abs(eRaw), std::abs(rhsRaw), value_type(1e-300)});
      const value_type invScale = 1.0 / scale;
      StagedNlOne one;
      for (int d = 0; d < 4; ++d)
        one.p[static_cast<std::size_t>(d)] = pRaw[static_cast<std::size_t>(d)] * invScale;
      one.e = eRaw * invScale;
      one.rhs = rhsRaw * invScale;
      one.sign = sign;
      stagedOnes.push_back(one);
    };
    if (hasHi) pushOne(1.0, rhsHiRaw);
    if (hasLo) pushOne(-1.0, rhsLoRaw);
    return true;
  }
};

}  // namespace algorithm
}  // namespace vegam

#endif  // VEGAM_SRC_ALGORITHM_TIMEOPT_INTERNAL_HPP
