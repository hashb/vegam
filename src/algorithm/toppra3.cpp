#include "algorithm/toppra3_core.hpp"

#include "algorithm/tool_curve.hpp"
#include "algorithm/torque_curve.hpp"
#include "constraint/bounds_helpers.hpp"
#include "constraint/path_derivative_cache.hpp"
#include "constraint/raw_params.hpp"
#include "exact_type.hpp"
#include "log_internal.hpp"
#include "parameterizer/quintic_helpers.hpp"
#include "solver/profile_repair.hpp"
#include "tolerances.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vegam/constraint/joint_acceleration.hpp>
#include <vegam/constraint/joint_jerk.hpp>
#include <vegam/constraint/joint_torque.hpp>
#include <vegam/constraint/joint_torque_rate.hpp>
#include <vegam/constraint/joint_velocity.hpp>
#include <vegam/geometric_path/piecewise_poly_path.hpp>
#include <vegam/parameterizer/quintic_spline.hpp>

namespace vegam {
namespace algorithm {

namespace {
using V3 = Eigen::Vector3d;
using vegam::detail::ToolCurve;
using vegam::detail::TorqueCurve;

// Collocation points closer than this fraction of an interval count as the same point. Another
// one there would nearly repeat the rows of the first.
constexpr value_type kSampleSpacing = 0.02;

inline value_type tightenedHeadroom(value_type scaleLimit, value_type tight, value_type g,
                                    value_type fc) {
  const value_type head = g - fc;
  return head > 0.0 ? (tight * scaleLimit * head) : head;
}

inline value_type safeInvScale(value_type room, value_type refMag) {
  const value_type sc = room > 0.0 ? room : std::max<value_type>(refMag, 1.0);
  return 1.0 / std::max<value_type>(sc, 1e-15);
}

inline value_type tightenLower(value_type val, value_type sc) {
  if (!std::isfinite(val)) return val;
  if (sc <= 0.0) return val > 0.0 ? infty : value_type(0.0);
  return val > 0.0 ? val / sc : val * sc;
}

inline value_type tightenUpper(value_type val, value_type sc) {
  if (!std::isfinite(val)) return val;
  if (sc <= 0.0) return val < 0.0 ? -infty : value_type(0.0);
  return val < 0.0 ? val / sc : val * sc;
}

inline void evalPolyDerivs(const PiecewisePolyPath& pp, std::size_t seg, value_type s, Vector& dq,
                           Vector& ddq, Vector& dddq) {
  const auto& breaks = pp.breakpoints();
  if (s < breaks[seg] || s > breaks[seg + 1]) {
    auto it = std::upper_bound(breaks.begin() + 1, breaks.end() - 1, s);
    seg = static_cast<std::size_t>(it - breaks.begin()) - 1;
  }
  const auto coef = pp.segmentCoefficients(seg);
  const Eigen::Index deg = coef.rows() - 1;
  const Eigen::Index dof = coef.cols();
  const value_type tau = s - breaks[seg];
  if (deg == 3) {
    const auto c3 = coef.row(0), c2 = coef.row(1), c1 = coef.row(2);
    for (Eigen::Index j = 0; j < dof; ++j) {
      const value_type a3 = c3[j], a2 = c2[j], a1 = c1[j];
      dq[j] = (3.0 * a3 * tau + 2.0 * a2) * tau + a1;
      ddq[j] = 6.0 * a3 * tau + 2.0 * a2;
      dddq[j] = 6.0 * a3;
    }
    return;
  }
  dq.setZero(dof);
  ddq.setZero(dof);
  dddq.setZero(dof);
  for (Eigen::Index j = 0; j < dof; ++j) {
    value_type d1 = 0.0, d2 = 0.0, d3 = 0.0;
    for (Eigen::Index r = 0; r < deg; ++r) {
      const value_type k = static_cast<value_type>(deg - r);
      const value_type c = coef(r, j);
      d1 = d1 * tau + k * c;
      if (deg - r >= 2) d2 = d2 * tau + k * (k - 1.0) * c;
      if (deg - r >= 3) d3 = d3 * tau + k * (k - 1.0) * (k - 2.0) * c;
    }
    dq[j] = d1;
    ddq[j] = d2;
    dddq[j] = d3;
  }
}

// Scalar velocity bound for 1..3-axis tool box constraints without constructing
// temporary Eigen::VectorXd objects from Eigen::Vector3d::head(m) (avoids heap
// allocations and GCC 15 AVX -Werror=array-bounds on 24-byte Vector3d).
inline Bound boxVelocityBound(const V3& w, const V3& lower, const V3& upper, Eigen::Index count) {
  value_type sdmin = -infty, sdmax = infty;
  for (Eigen::Index k = 0; k < count; ++k) {
    if (w[k] > 0.0) {
      sdmax = std::min(upper[k] / w[k], sdmax);
      sdmin = std::max(lower[k] / w[k], sdmin);
    } else if (w[k] < 0.0) {
      sdmax = std::min(lower[k] / w[k], sdmax);
      sdmin = std::max(upper[k] / w[k], sdmin);
    } else if (upper[k] < 0.0 || lower[k] > 0.0) {
      return Bound(infty, 0.0);
    }
  }
  return Bound(sdmin > 0.0 ? sdmin * sdmin : 0.0, sdmax > 0.0 ? sdmax * sdmax : 0.0);
}

inline value_type readToolNormAtKnot(const ToolCurve& curve, ToolCurve::Quantity q, Eigen::Index k,
                                     Eigen::Index N, value_type sK,
                                     const detail::LimitSteps& steps) {
  if (curve.hasCachedNorm(q)) {
    const Eigen::Index kL = std::max<Eigen::Index>(0, k - 1);
    const Eigen::Index kR = std::min<Eigen::Index>(N - 1, k);
    return std::min(curve.cachedNormLimit(q, kL), curve.cachedNormLimit(q, kR));
  }
  if (steps.stepsAt(k))
    return std::min(curve.normLimitAt(q, steps.before(k)), curve.normLimitAt(q, steps.after(k)));
  return curve.normLimitAt(q, sK);
}

inline void readToolBoxAtKnot(const ToolCurve& curve, ToolCurve::Quantity q, Eigen::Index k,
                              Eigen::Index N, value_type sK, const detail::LimitSteps& steps,
                              V3& loV, V3& hiV) {
  const auto* box = curve.box(q);
  const Eigen::Index m = box->count();
  loV = V3::Constant(-infty);
  hiV = V3::Constant(infty);
  if (curve.hasCachedBox(q)) {
    const Eigen::Index kL = std::max<Eigen::Index>(0, k - 1);
    const Eigen::Index kR = std::min<Eigen::Index>(N - 1, k);
    const auto& bL = curve.cachedBoxLimit(q, kL);
    const auto& bR = curve.cachedBoxLimit(q, kR);
    for (Eigen::Index j = 0; j < m; ++j) {
      const unsigned bit = 1u << j;
      if ((bL.hiMask | bR.hiMask) & bit)
        hiV[j] = ((bL.hiMask & bit) && (bR.hiMask & bit)) ? std::min(bL.hi[j], bR.hi[j])
                 : (bL.hiMask & bit)                      ? bL.hi[j]
                                                          : bR.hi[j];
      if ((bL.loMask | bR.loMask) & bit)
        loV[j] = ((bL.loMask & bit) && (bR.loMask & bit)) ? std::max(bL.lo[j], bR.lo[j])
                 : (bL.loMask & bit)                      ? bL.lo[j]
                                                          : bR.lo[j];
    }
    return;
  }
  if (steps.stepsAt(k)) {
    V3 lo2 = V3::Constant(-infty), hi2 = V3::Constant(infty);
    box->limitsInto(steps.before(k), loV.head(m), hiV.head(m));
    box->limitsInto(steps.after(k), lo2.head(m), hi2.head(m));
    for (Eigen::Index j = 0; j < m; ++j) {
      loV[j] = std::max(loV[j], lo2[j]);
      hiV[j] = std::min(hiV[j], hi2[j]);
    }
  } else {
    box->limitsInto(sK, loV.head(m), hiV.head(m));
  }
}

// Shrink nodal accelerations so QuinticSpline interval kinematics (disc > 0, P1 > 0, P2 > 0)
// hold strictly on every interval.
inline void clampIntervalAccelerations(const Vector& deltas, const Vector& v,
                                       const std::vector<char>* freeA, Vector& a, int maxPasses) {
  const Eigen::Index N = deltas.size();
  for (int pass = 0; pass < maxPasses; ++pass) {
    bool shrunk = false;
    for (Eigen::Index k = 0; k < N; ++k) {
      const value_type D = deltas[k], v0 = v[k], v1 = v[k + 1];
      const value_type beta = 0.5 * (v0 + v1);
      const value_type disc = beta * beta + (a[k] - a[k + 1]) * D / 3.0;
      bool ok = disc > 0.2 * beta * beta;
      if (ok) {
        const value_type T = 2.0 * D / (beta + std::sqrt(disc));
        if (k > 0 && v0 + a[k] * T / 3.0 < 0.2 * v0) ok = false;
        if (k + 1 < N && v1 - a[k + 1] * T / 3.0 < 0.2 * v1) ok = false;
      }
      if (!ok) {
        if (k > 0 && (!freeA || (*freeA)[static_cast<std::size_t>(k)])) a[k] *= 0.5;
        if (k + 1 < N && (!freeA || (*freeA)[static_cast<std::size_t>(k + 1)])) a[k + 1] *= 0.5;
        shrunk = true;
      }
    }
    if (!shrunk) break;
  }
}

inline void pushBox2(std::vector<solver::FlatBox2>& out, value_type a, value_type b, value_type sc,
                     value_type tight, value_type loRaw, value_type hiRaw, value_type fc) {
  if (std::isinf(hiRaw) && hiRaw < 0.0) {
    out.push_back({0.0, 0.0, 0.0, -1.0, 0.0, 1.0});
    return;
  }
  if (std::isinf(loRaw) && loRaw < 0.0) {
    out.push_back({0.0, 0.0, -1.0, 0.0, 1.0, 0.0});
    return;
  }
  const bool hasHi = std::isfinite(hiRaw), hasLo = std::isfinite(loRaw);
  if (!hasHi && !hasLo) return;
  if (a == 0.0 && b == 0.0) {
    const value_type hiTol =
        vegam::detail::kRelativeZero * std::max<value_type>({1.0, std::abs(hiRaw), std::abs(fc)});
    const value_type loTol =
        vegam::detail::kRelativeZero * std::max<value_type>({1.0, std::abs(loRaw), std::abs(fc)});
    if ((!hasHi || fc <= hiRaw + hiTol) && (!hasLo || -fc <= loRaw + loTol)) return;
  }
  const value_type hi = hasHi ? tightenedHeadroom(sc, tight, hiRaw, fc) : 0.0;
  const value_type lo = hasLo ? tightenedHeadroom(sc, tight, loRaw, -fc) : 0.0;
  const value_type invHi = hasHi ? safeInvScale(hi, std::max(std::abs(hiRaw), std::abs(fc))) : 0.0;
  const value_type invLo = hasLo ? safeInvScale(lo, std::max(std::abs(loRaw), std::abs(fc))) : 0.0;
  out.push_back({a, b, lo, hi, invLo, invHi});
}

inline void pushBox3(std::vector<solver::FlatBox3>& out, value_type a, value_type b, value_type c,
                     value_type e, value_type sc, value_type tight, value_type loRaw,
                     value_type hiRaw, value_type fc) {
  if (std::isinf(hiRaw) && hiRaw < 0.0) {
    out.push_back({0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0});
    return;
  }
  if (std::isinf(loRaw) && loRaw < 0.0) {
    out.push_back({0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0});
    return;
  }
  const bool hasHi = std::isfinite(hiRaw), hasLo = std::isfinite(loRaw);
  if (!hasHi && !hasLo) return;
  if (a == 0.0 && b == 0.0 && c == 0.0 && e == 0.0) {
    const value_type hiTol =
        vegam::detail::kRelativeZero * std::max<value_type>({1.0, std::abs(hiRaw), std::abs(fc)});
    const value_type loTol =
        vegam::detail::kRelativeZero * std::max<value_type>({1.0, std::abs(loRaw), std::abs(fc)});
    if ((!hasHi || fc <= hiRaw + hiTol) && (!hasLo || -fc <= loRaw + loTol)) return;
  }
  const value_type hi = hasHi ? tightenedHeadroom(sc, tight, hiRaw, fc) : 0.0;
  const value_type lo = hasLo ? tightenedHeadroom(sc, tight, loRaw, -fc) : 0.0;
  const value_type invHi = hasHi ? safeInvScale(hi, std::max(std::abs(hiRaw), std::abs(fc))) : 0.0;
  const value_type invLo = hasLo ? safeInvScale(lo, std::max(std::abs(loRaw), std::abs(fc))) : 0.0;
  out.push_back({a, b, c, e, lo, hi, invLo, invHi});
}

inline void pushNorm2(std::vector<solver::FlatNorm2>& out, const V3& p1, const V3& p2,
                      value_type rawR, value_type sc, value_type tight) {
  if (!std::isfinite(rawR)) return;
  if (rawR >= 0.0 && p1.isZero(0.0) && p2.isZero(0.0)) return;
  const value_type R = tight * sc * rawR;
  const value_type invR2 = R > 0.0 ? (1.0 / (R * R)) : -1.0;
  out.push_back({{p1[0], p1[1], p1[2]}, {p2[0], p2[1], p2[2]}, invR2});
}

inline void pushNorm3(std::vector<solver::FlatNorm3>& out, const V3& p1, const V3& p2, const V3& p3,
                      value_type rawR, value_type sc, value_type tight) {
  if (!std::isfinite(rawR)) return;
  if (rawR >= 0.0 && p1.isZero(0.0) && p2.isZero(0.0) && p3.isZero(0.0)) return;
  const value_type R = tight * sc * rawR;
  const value_type invR2 = R > 0.0 ? (1.0 / (R * R)) : -1.0;
  out.push_back({{p1[0], p1[1], p1[2]}, {p2[0], p2[1], p2[2]}, {p3[0], p3[1], p3[2]}, invR2});
}

// Rigorous 2D Fourier-Motzkin polygon bound + ToolAccelerationNorm cross-product bound
// in (x, a) with x >= 0, returning tightened (xUb, aMin, aMax) and pruning provably-inactive
// FlatBox2 sides (guaranteed slack > 0.15 at every feasible point).
inline void tightenAndPruneBox2(std::vector<solver::FlatBox2>& boxes, std::uint32_t bBeg,
                                const std::vector<solver::FlatNorm2>& norms, std::uint32_t nBeg,
                                value_type& xUb, value_type aLoBound, value_type aHiBound,
                                value_type& aMinOut, value_type& aMaxOut) {
  // 1. Exact cross-product curvature cap from 3D ellipsoids ||p1 * a + p2 * x|| <= R:
  //    ||p1 x p2|| * x <= ||p1|| * R.
  for (std::uint32_t r = nBeg; r < norms.size(); ++r) {
    const auto& n = norms[r];
    if (!(n.invR2 > 0.0)) return;
    const value_type R = 1.0 / std::sqrt(n.invR2);
    const value_type n1 = std::sqrt(n.p1[0] * n.p1[0] + n.p1[1] * n.p1[1] + n.p1[2] * n.p1[2]);
    const value_type c0 = n.p1[1] * n.p2[2] - n.p1[2] * n.p2[1];
    const value_type c1 = n.p1[2] * n.p2[0] - n.p1[0] * n.p2[2];
    const value_type c2 = n.p1[0] * n.p2[1] - n.p1[1] * n.p2[0];
    const value_type cx = std::sqrt(c0 * c0 + c1 * c1 + c2 * c2);
    if (cx > 1e-12) {
      xUb = std::min(xUb, (n1 * R) / cx);
    } else if (n1 == 0.0) {
      const value_type n2 = std::sqrt(n.p2[0] * n.p2[0] + n.p2[1] * n.p2[1] + n.p2[2] * n.p2[2]);
      if (n2 > 0.0) xUb = std::min(xUb, R / n2);
    }
  }

  // 2. Collect half-planes a <= alpha_i * x + beta_i (upper) and a >= gamma_j * x + delta_j (lower).
  struct Line {
    value_type slope, intercept;
  };
  std::array<Line, 48> up{}, lo{};
  std::size_t nUp = 0, nLo = 0;
  auto addHalfPlane = [&](value_type ca, value_type cb, value_type h) {
    if (ca > 1e-15) {
      if (nUp < up.size()) up[nUp++] = {-cb / ca, h / ca};
    } else if (ca < -1e-15) {
      if (nLo < lo.size()) lo[nLo++] = {-cb / ca, h / ca};
    } else if (cb > 1e-15 && h >= 0.0) {
      xUb = std::min(xUb, h / cb);
    }
  };
  if (std::isfinite(aHiBound)) up[nUp++] = {0.0, aHiBound};
  if (std::isfinite(aLoBound)) lo[nLo++] = {0.0, aLoBound};
  for (std::uint32_t r = bBeg; r < boxes.size(); ++r) {
    const auto& b = boxes[r];
    if (b.invHi > 0.0) addHalfPlane(b.a, b.b, b.hi);
    if (b.invLo > 0.0) addHalfPlane(-b.a, -b.b, b.lo);
  }
  // Also include per-component norm relaxations |p1_c * a + p2_c * x| <= R for tighter FM bounds.
  for (std::uint32_t r = nBeg; r < norms.size(); ++r) {
    const auto& n = norms[r];
    const value_type R = 1.0 / std::sqrt(n.invR2);
    for (int c = 0; c < 3; ++c) {
      addHalfPlane(n.p1[c], n.p2[c], R);
      addHalfPlane(-n.p1[c], -n.p2[c], R);
    }
  }

  // Exact Fourier-Motzkin pair elimination on a: (gamma_j - alpha_i) * x <= beta_i - delta_j.
  for (std::size_t i = 0; i < nUp; ++i) {
    for (std::size_t j = 0; j < nLo; ++j) {
      const value_type denom = lo[j].slope - up[i].slope;
      if (denom > 1e-12) {
        const value_type num = up[i].intercept - lo[j].intercept;
        if (num < 0.0) return;  // empty/infeasible polygon: skip pruning safely
        xUb = std::min(xUb, num / denom);
      }
    }
  }
  if (!std::isfinite(xUb) || xUb < 0.0) return;

  // 3. Tight [aMin, aMax] over x in [0, xUb].
  value_type aMax = infty, aMin = -infty;
  for (std::size_t i = 0; i < nUp; ++i)
    aMax = std::min(aMax, up[i].intercept + std::max<value_type>(up[i].slope, 0.0) * xUb);
  for (std::size_t j = 0; j < nLo; ++j)
    aMin = std::max(aMin, lo[j].intercept + std::min<value_type>(lo[j].slope, 0.0) * xUb);
  if (!std::isfinite(aMin) || !std::isfinite(aMax) || aMin > aMax + 1e-9) return;
  aMinOut = aMin;
  aMaxOut = aMax;

  // 4. Prune provably-inactive FlatBox2 sides (guaranteed slack > 0.15 for all feasible (x, a)).
  std::uint32_t wr = bBeg;
  for (std::uint32_t r = bBeg; r < boxes.size(); ++r) {
    auto row = boxes[r];
    const value_type aPos = std::max(row.a * aMin, row.a * aMax);
    const value_type aNeg = std::max(-row.a * aMin, -row.a * aMax);
    const value_type maxPos = aPos + std::max<value_type>(row.b, 0.0) * xUb;
    const value_type maxNeg = aNeg + std::max<value_type>(-row.b, 0.0) * xUb;
    if (row.invHi > 0.0 && row.hi > 0.0 && maxPos < 0.85 * row.hi) row.invHi = 0.0;
    if (row.invLo > 0.0 && row.lo > 0.0 && maxNeg < 0.85 * row.lo) row.invLo = 0.0;
    if (row.invHi > 0.0 || row.invLo > 0.0) boxes[wr++] = row;
  }
  boxes.resize(wr);
}

}  // namespace

namespace {
// Between moving ends: the relative excess over the limits above which trying harder is no use, and
// the room to them that the interior-point method can start from.
constexpr value_type kHopelessExcess = 0.1, kSmallRoom = 5e-5;
}  // namespace

// ============================================================================
// Toppra3Core construction, configuration, and constraint setup
// ============================================================================

Toppra3Core::Toppra3Core(const GeometricPathPtr& path, LinearConstraintPtrs constraints,
                         bool asToppra)
    : ToppraCore(path, std::move(constraints), true), m_asToppra(asToppra) {
  if (!m_inputError.empty() || !m_unknownError.empty()) return;
  try {
    const bool isPoly = dynamic_cast<const PiecewisePolyPath*>(m_path.get()) != nullptr;
    for (std::size_t c = 0; c < m_constraints.size(); ++c) {
      const LinearConstraint& lc = *m_constraints[c];
      if (isPoly &&
          (vegam::detail::isToolConstraint(lc) ||
           detail::isAnyExactType<constraint::JointTorque, constraint::JointTorqueRate>(lc)))
        m_hasCurveConstraints = true;
      if (lc.order() < 2 || lc.order() > 3)
        throw std::invalid_argument("TOPPRA3 only supports second- and third-order constraints.");
      if (lc.order() == 2) {
        if (const auto* vel = detail::exactCast<constraint::JointVelocity>(lc)) {
          constraint::checkDof(vel->dof(), m_path->dof(), "JointVelocity");
          m_jointVelConstraints.push_back(c);
        } else if (const auto* acc = detail::exactCast<constraint::JointAcceleration>(lc)) {
          constraint::checkDof(acc->dof(), m_path->dof(), "JointAcceleration");
          m_jointAccConstraints.push_back(c);
        }
        continue;
      }
      if (const auto* jerk = detail::exactCast<constraint::JointJerk>(lc)) {
        constraint::checkDof(jerk->dof(), m_path->dof(), "JointJerk");
        m_jointJerkConstraints.push_back(c);
      } else {
        m_generalThirdOrderConstraints.push_back(c);
      }
    }
  } catch (...) {
    recordInitException(std::current_exception());
  }
}

Toppra3Core::~Toppra3Core() = default;

bool Toppra3Core::canOptimizeSpline() const {
  if (constantAccelerationOutput()) return false;
  // A spline cannot follow jumps in the curvature within the limits.
  const auto* poly = dynamic_cast<const PiecewisePolyPath*>(m_path.get());
  return !poly || poly->derivativeJump(2) <= detail::kPathJumpTolerance;
}

void Toppra3Core::configureAlgorithm(const PlanOptions& options) {
  setTOPPRA3Options(m_asToppra ? TOPPRA3Options{} : options.toppra3);
}

void Toppra3Core::setTOPPRA3Options(const TOPPRA3Options& options) {
  if (options.max_iterations < 0)
    throw std::invalid_argument("TOPPRA3: max_iterations must be nonnegative.");
  if (!std::isfinite(options.tolerance) || options.tolerance < 0)
    throw std::invalid_argument("TOPPRA3: tolerance must be finite and nonnegative.");
  const int targetEndpoint = m_customEndpointRefinement
                                 ? m_endpointRefinement
                                 : (fastMode() ? kFastEndpointRefinement : kEndpointRefinement);
  if (options != m_options || targetEndpoint != m_endpointRefinement) {
    m_options = options;
    m_endpointRefinement = targetEndpoint;
    m_initialized = false;
    invalidateResult();
  }
}

const std::vector<const ToolCurve*>& Toppra3Core::toolCurves() const {
  static const std::vector<const ToolCurve*> none;
  return m_toolCurves && solvesDirectly() ? m_toolCurves->ready() : none;
}

bool Toppra3Core::onToolCurve(std::size_t cid) const {
  return m_toolCurves && solvesDirectly() && m_toolCurves->find(cid) != nullptr;
}

const TorqueCurve* Toppra3Core::torqueCurve() const {
  return m_torqueCurve && m_torqueCurve->ready() && solvesDirectly() ? m_torqueCurve.get()
                                                                     : nullptr;
}

bool Toppra3Core::onTorqueCurve(std::size_t cid) const {
  const TorqueCurve* curve = torqueCurve();
  return curve && curve->hasTorque() && curve->constraintId() == cid;
}

bool Toppra3Core::onTorqueRate(std::size_t cid) const {
  const TorqueCurve* curve = torqueCurve();
  return curve && curve->hasRate() && curve->rateId() == cid;
}

bool Toppra3Core::handlesSecondOrderDirectly(std::size_t cid) const {
  if (!solvesDirectly()) return false;
  const LinearConstraint& lc = *m_constraints[cid];
  if (detail::isAnyExactType<constraint::JointVelocity, constraint::JointAcceleration>(lc))
    return true;
  return onToolCurve(cid) || onTorqueCurve(cid);
}

value_type Toppra3Core::modelMargin() const {
  if (!limitsEnforced()) return 5e-4;
  if (fastMode()) return 1.5e-3;
  return m_gridRefinement >= 2 ? 2e-3 : 5e-4;
}

value_type Toppra3Core::tightened(value_type margin, value_type s) const {
  const value_type relief = endRelief(s);
  return 1.0 - margin * (1.0 - relief) +
         (m_looseNearEnds ? 0.5 * detail::kMovingEndTolerance * std::min(4 * relief, 1.0) : 0.0);
}

bool Toppra3Core::zeroDerivativeEnd(Eigen::Index e) const {
  const Vector& g = m_data.gridpoints;
  return m_dq[e].cwiseAbs().maxCoeff() <= 1e-6 * (g[m_N] - g[0]) * m_ddq[e].cwiseAbs().maxCoeff();
}

void Toppra3Core::evaluateThirdOrderConstraints(
    const vegam::detail::PathDerivativeCache& pathData) {
  m_thirdOrderParams.clear();
  if (!solvesDirectly()) return;
  const Eigen::Index N = m_N, dof = m_path->dof();
  const Vector& g = m_data.gridpoints;
  Vector sStart(N), sEnd(N);
  for (Eigen::Index k = 0; k < N; ++k) {
    sStart[k] = g[k] + vegam::detail::kOneSidedOffset * m_deltas[k];
    sEnd[k] = g[k + 1] - vegam::detail::kOneSidedOffset * m_deltas[k];
  }
  m_dddqStart = m_path->eval(sStart, 3);
  m_dddqEnd = m_path->eval(sEnd, 3);
  for (Eigen::Index k = 0; k < N; ++k)
    if (m_dddqStart[k].size() != dof || !m_dddqStart[k].allFinite() || m_dddqEnd[k].size() != dof ||
        !m_dddqEnd[k].allFinite())
      throw std::invalid_argument(
          "The third derivative of the path is not finite or has the wrong size.");
  if (m_generalThirdOrderConstraints.empty()) return;
  const Vectors& q = pathData.eval(0);
  for (const Vector& qi : q)
    if (qi.size() != m_path->configSize() || !qi.allFinite())
      throw std::invalid_argument("The path configuration is not finite or has the wrong size.");
  const std::size_t n2 = static_cast<std::size_t>(2 * N);
  for (std::size_t c : m_generalThirdOrderConstraints) {
    const LinearConstraint& lc = *m_constraints[c];
    if (onToolCurve(c) || onTorqueRate(c)) continue;
    ThirdOrderParams p;
    p.cid = c;
    lc.computeThirdOrderIntervalParams(*m_path, m_limitSteps->tighterSides(c), q, m_dq, m_ddq,
                                       m_dddqStart, m_dddqEnd, p.Fa, p.Fb, p.Fc, p.Fe, p.Fd, p.G);
    const auto mixed = m_limitSteps->mixedGridSteps(c);
    if (!mixed.empty())
      if (const auto* box = dynamic_cast<const constraint::ComponentwiseConstraint*>(&lc)) {
        const Eigen::Index m = box->count();
        Vector lo(m), hi(m), gAfter(2 * m);
        for (const Eigen::Index i : mixed) {
          box->limitsInto(m_limitSteps->after(i), lo, hi);
          gAfter << hi, -lo;
          for (const std::size_t end :
               {static_cast<std::size_t>(2 * i - 1), static_cast<std::size_t>(2 * i)})
            if (end < p.G.size() && p.G[end].size() == gAfter.size())
              p.G[end] = p.G[end].cwiseMin(gAfter);
        }
      }
    const std::string name = "Constraint " + std::to_string(c);
    if (p.Fa.size() != n2 || p.Fb.size() != n2 || p.Fc.size() != n2 || p.Fe.size() != n2 ||
        p.Fd.size() != n2 || p.G.size() != n2)
      throw std::invalid_argument(name + ": wrong number of third-order interval parameters.");
    for (std::size_t i = 0; i < n2; ++i) {
      const Eigen::Index nrows = p.G[i].size();
      if (p.Fa[i].size() != nrows || p.Fb[i].size() != nrows || p.Fc[i].size() != nrows ||
          p.Fe[i].size() != nrows || p.Fd[i].size() != nrows)
        throw std::invalid_argument(name + ": mismatched third-order row sizes.");
      if (!p.Fa[i].allFinite() || !p.Fb[i].allFinite() || !p.Fc[i].allFinite() ||
          !p.Fe[i].allFinite() || !p.Fd[i].allFinite() || p.G[i].hasNaN())
        throw std::invalid_argument(name + ": third-order coefficients are not finite.");
      if (i % 2 == 1 && p.G[i].size() != p.G[i - 1].size())
        throw std::invalid_argument(name +
                                    ": third-order row count differs between interval ends.");
      if ((p.Fd[i].array() != 0).any()) m_hasStaticPart[c] = 1;
    }
    m_thirdOrderParams.push_back(std::move(p));
  }
}

value_type Toppra3Core::stationaryRowRatio(std::size_t cid, Eigen::Index i) const {
  if (m_constraints[cid]->order() == 2) return ToppraCore::stationaryRowRatio(cid, i);
  for (const auto& p : m_thirdOrderParams) {
    if (p.cid != cid) continue;
    value_type worst = 0;
    for (Eigen::Index side = std::max<Eigen::Index>(0, 2 * i - 1);
         side <= std::min<Eigen::Index>(2 * i, 2 * m_N - 1); ++side) {
      const value_type r = staticRowRatio(p.Fd[side], p.G[side]);
      if (std::isnan(r)) return r;
      worst = std::max(worst, r);
    }
    return worst;
  }
  return -1;
}

void Toppra3Core::checkModelRows(const Parameterizer& trajectory, std::size_t cid,
                                 value_type& worst) {
  if (m_constraints[cid]->order() == 2) return ToppraCore::checkModelRows(trajectory, cid, worst);
  const Vector& knots = trajectory.times();
  const int segments = std::max({2, m_enforcement.samples_per_segment, 17});
  for (const ThirdOrderParams& prm : m_thirdOrderParams) {
    if (prm.cid != cid) continue;
    for (Eigen::Index k = 0; k < m_N; ++k) {
      const std::size_t i0 = static_cast<std::size_t>(2 * k), i1 = i0 + 1;
      Vector times = Vector::LinSpaced(segments + 1, knots[k], knots[k + 1]);
      times[segments] = std::nextafter(knots[k + 1], knots[k]);
      Vector s, v, a, j;
      trajectory.evalPathPosition(times, s, v, a, j);
      const Eigen::Index nrows = prm.G[i0].size();
      for (Eigen::Index i = 0; i < times.size(); ++i) {
        const value_type lam =
            i == 0          ? 0.0
            : i == segments ? 1.0
                            : std::clamp((s[i] - m_data.gridpoints[k]) / m_deltas[k], 0.0, 1.0);
        for (Eigen::Index r = 0; r < nrows; ++r) {
          const value_type g0 = prm.G[i0][r], g1 = prm.G[i1][r];
          if (g0 == -infty || g1 == -infty) {
            noteLimitRatio(cid, s[i], infty, worst);
            continue;
          }
          if (!std::isfinite(g0) || !std::isfinite(g1)) {
            if (lam != 0.0 && lam != 1.0) continue;
            const std::size_t end = lam == 0.0 ? i0 : i1;
            if (!std::isfinite(prm.G[end][r])) continue;
            const value_type rhs = prm.G[end][r] - prm.Fd[end][r];
            const value_type sc = rhs > 0 ? rhs
                                          : std::max<value_type>({std::abs(prm.G[end][r]),
                                                                  std::abs(prm.Fd[end][r]), 1.0});
            const value_type lhs = prm.Fa[end][r] * j[i] + prm.Fb[end][r] * v[i] * a[i] +
                                   prm.Fc[end][r] * v[i] * v[i] * v[i] + prm.Fe[end][r] * v[i];
            const value_type ratio = std::isfinite(lhs) ? 1.0 + (lhs - rhs) / sc : infty;
            noteLimitRatio(cid, s[i], std::max<value_type>(0.0, ratio), worst);
            continue;
          }
          const value_type fa = prm.Fa[i0][r] + lam * (prm.Fa[i1][r] - prm.Fa[i0][r]);
          const value_type fb = prm.Fb[i0][r] + lam * (prm.Fb[i1][r] - prm.Fb[i0][r]);
          const value_type fc = prm.Fc[i0][r] + lam * (prm.Fc[i1][r] - prm.Fc[i0][r]);
          const value_type fe = prm.Fe[i0][r] + lam * (prm.Fe[i1][r] - prm.Fe[i0][r]);
          const value_type rhs0 = g0 - prm.Fd[i0][r], rhs1 = g1 - prm.Fd[i1][r];
          const value_type sc0 =
              rhs0 > 0 ? rhs0 : std::max<value_type>({std::abs(g0), std::abs(prm.Fd[i0][r]), 1.0});
          const value_type sc1 =
              rhs1 > 0 ? rhs1 : std::max<value_type>({std::abs(g1), std::abs(prm.Fd[i1][r]), 1.0});
          const value_type rhs = rhs0 + lam * (rhs1 - rhs0);
          const value_type sc = sc0 + lam * (sc1 - sc0);
          const value_type lhs = fa * j[i] + fb * v[i] * a[i] + fc * v[i] * v[i] * v[i] + fe * v[i];
          const value_type ratio = std::isfinite(lhs) ? 1.0 + (lhs - rhs) / sc : infty;
          noteLimitRatio(cid, s[i], std::max<value_type>(0.0, ratio), worst);
        }
      }
    }
  }
}

value_type Toppra3Core::duration(const Vector& x, const Vector& a) const {
  value_type T = 0;
  for (Eigen::Index k = 0; k < m_N; ++k) {
    const value_type Tk =
        vegam::detail::intervalDuration(m_deltas[k], std::sqrt(std::max(x[k], 0.0)),
                                        std::sqrt(std::max(x[k + 1], 0.0)), a[k], a[k + 1]);
    if (!std::isfinite(Tk) || !(Tk > 0)) return infty;
    T += Tk;
  }
  return T;
}

ParameterizerPtr Toppra3Core::makeParameterizer() const {
  if (m_data.stationary) return makeStationaryParameterizer();
  if (m_outputType == OutputType::ConstAccel) return ToppraCore::makeParameterizer();
  const Vector vs = m_data.pathVelocities();
  if (m_data.path_accelerations.size() == m_data.gridpoints.size())
    return std::make_shared<parameterizer::QuinticSpline>(m_path, m_data.gridpoints, vs,
                                                          m_data.path_accelerations);
  return std::make_shared<parameterizer::QuinticSpline>(m_path, m_data.gridpoints, vs,
                                                        m_options.zero_end_acceleration);
}

std::optional<value_type> Toppra3Core::fixedEndAcceleration(int end) const {
  const PathState& state = end == 0 ? m_start : m_end;
  if (m_asToppra || isMoving(state)) return ToppraCore::fixedEndAcceleration(end);
  if (!m_options.zero_end_acceleration ||
      (solvesDirectly() && zeroDerivativeEnd(end == 0 ? 0 : m_N)))
    return std::nullopt;
  return 0;
}

Vector Toppra3Core::estimatePathAccelerations(const Vector& gridpoints, const Vector& x) const {
  const auto first = fixedEndAcceleration(0), last = fixedEndAcceleration(1);
  // A free end at rest also frees the other one in the estimate.
  const bool anyFree = !first || !last;
  return vegam::detail::computePathAccelerations(
      gridpoints, x, anyFree && !isMoving(m_start) ? std::nullopt : first,
      anyFree && !isMoving(m_end) ? std::nullopt : last);
}

value_type Toppra3Core::currentDuration() const {
  if (m_data.stationary) return m_stationaryDuration;
  if (m_outputType == OutputType::ConstAccel) return ToppraCore::currentDuration();
  if (m_data.path_accelerations.size() == m_data.gridpoints.size())
    return duration(m_data.path_velocities_squared, m_data.path_accelerations);
  return makeParameterizer()->duration();
}

bool Toppra3Core::handleViolation(std::size_t c, Eigen::Index k, value_type theta, value_type r) {
  if (!solvesDirectly() || m_sampleBegin.size() != static_cast<std::size_t>(m_N) + 1) return false;
  if (!(theta > 0.0 && theta < 1.0)) return false;
  const LinearConstraint& lc = *m_constraints[c];
  const bool curves = curveMode();
  bool nearExisting = false;
  for (Eigen::Index p = m_sampleBegin[static_cast<std::size_t>(k)];
       p < m_sampleBegin[static_cast<std::size_t>(k) + 1]; ++p)
    if (std::abs(m_samples[static_cast<std::size_t>(p)].theta - theta) < kSampleSpacing) {
      nearExisting = true;
      break;
    }
  const bool lastRetry =
      (m_solveIndex + 2 >= m_enforcement.max_iterations) &&
      (m_solveIndex > 0 ||
       (m_gridRefinement > 0 && m_gridRefinement >= std::min(2, m_enforcement.grid_refinements)));
  if (nearExisting) {
    // On solve 0, interior samples were evaluated at uniform s_k + theta * D instead of the
    // actual s(theta). Re-evaluating this interval at s(theta) on solve 1 resolves large
    // position-shift violations without over-tightening m_limitScale across neighboring knots.
    if (m_solveIndex == 0 && !lastRetry && r > 1.0 + 2e-3) {
      if (k >= 0 && k < m_N && m_intervalSampleAdded.size() == static_cast<std::size_t>(m_N))
        m_intervalSampleAdded[static_cast<std::size_t>(k)] = 1;
      return true;
    }
    return false;
  }
  if (m_pendingSamples.size() != static_cast<std::size_t>(m_N))
    m_pendingSamples.assign(static_cast<std::size_t>(m_N), {{{0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}}});
  const std::size_t bucket = theta < (1.0 / 3.0) ? 0u : (theta < (2.0 / 3.0) ? 1u : 2u);
  auto& slot = m_pendingSamples[static_cast<std::size_t>(k)][bucket];
  if (r > slot.second) slot = {theta, r};
  // The next solve gets a collocation point at theta. Returning true relies on that alone, for
  // violations above 0.2% (0.1% for some jerk limits) in the first solves. Otherwise the limits
  // nearby are tightened too.
  if (lastRetry) return false;
  if (fastMode()) return m_solveIndex == 0 && r > 1.0 + 2e-3;
  if (lc.order() != 3)
    return (m_solveIndex == 0 || (m_solveIndex == 1 && !isPureXBound(c) && k > 0 && k + 1 < m_N)) &&
           r > 1.0 + 2e-3;
  return m_solveIndex == 0 && (r > 1.0 + 2e-3 || (!curves && r > 1.0 + 1e-3));
}

void Toppra3Core::buildSamplePoints() {
  const Eigen::Index N = m_N;
  m_samples.clear();
  m_sampleBegin.assign(static_cast<std::size_t>(N) + 1, 0);
  m_interiorOfSample.clear();
  m_numInteriorSamples = 0;
  std::vector<value_type> thetas;
  const Eigen::Index denseEnds = fastMode() ? 1 : 2;
  const bool twoInterior =
      limitsEnforced() || (!curveMode() && m_limitSteps && !m_limitSteps->positions().empty());
  for (Eigen::Index k = 0; k < N; ++k) {
    const bool nearStep =
        m_limitSteps &&
        (m_limitSteps->stepsAt(k) || m_limitSteps->stepsAt(k + 1) ||
         (k > 0 && m_limitSteps->stepsAt(k - 1)) || (k + 2 <= N && m_limitSteps->stepsAt(k + 2)));
    thetas.clear();
    thetas.push_back(0.0);
    if (k < denseEnds || k >= N - denseEnds) {
      if (k == 0 && !fastMode()) thetas.push_back(0.125);
      thetas.push_back(0.25);
      if (k == 0 && m_freeA0) thetas.push_back(0.375);
      thetas.push_back(0.5);
      if (k == N - 1 && m_freeAN) thetas.push_back(0.625);
      thetas.push_back(0.75);
      if (k == N - 1 && !fastMode()) thetas.push_back(0.875);
    } else if (!fastMode() && m_gridRefinement > 0 && twoInterior) {
      // Refined grids include the midpoint 1/2 to eliminate quadratic sdd / |dq| arches.
      thetas.push_back(0.25);
      thetas.push_back(0.5);
      thetas.push_back(0.75);
    } else if (twoInterior || nearStep) {
      // Two interior points (1/3, 2/3) bound quadratic sdd(theta) and cubic sd^3 tightly.
      thetas.push_back(1.0 / 3.0);
      thetas.push_back(2.0 / 3.0);
    } else {
      thetas.push_back(0.5);
    }
    thetas.push_back(1.0);
    const auto& extra = m_extraSamples[static_cast<std::size_t>(k)];
    thetas.insert(thetas.end(), extra.begin(), extra.end());
    std::sort(thetas.begin(), thetas.end());
    m_sampleBegin[static_cast<std::size_t>(k)] = static_cast<Eigen::Index>(m_samples.size());
    for (value_type th : thetas) {
      m_samples.push_back(solver::QuinticBasis::make(th));
      if (th > 0.0 && th < 1.0)
        m_interiorOfSample.push_back(m_numInteriorSamples++);
      else
        m_interiorOfSample.push_back(-1);
    }
  }
  m_sampleBegin[static_cast<std::size_t>(N)] = static_cast<Eigen::Index>(m_samples.size());
  m_samplesDirty = false;
}

// ============================================================================
// Model preparation and flat contiguous table construction
// ============================================================================

ReturnCode Toppra3Core::prepareModel(bool sameGrid, bool clearExtraSamples) {
  const Eigen::Index N = m_N, dof = m_path->dof();
  const Vector& g = m_data.gridpoints;

  m_freeA0 = !fixedEndAcceleration(0);
  m_freeAN = !fixedEndAcceleration(1);
  if (!sameGrid || m_intervalSampleAdded.size() != static_cast<std::size_t>(N))
    m_intervalSampleAdded.assign(static_cast<std::size_t>(N), 0);

  if (!sameGrid) {
    if (clearExtraSamples || m_extraSamples.size() != static_cast<std::size_t>(N))
      m_extraSamples.assign(static_cast<std::size_t>(N), {});
    m_pendingSamples.clear();
    m_genericInterior.clear();
    m_genericThirdInterior.clear();
    m_genericInteriorS.resize(0);
    m_genericInteriorIvBegin.clear();
    m_samplesDirty = true;

    m_polyPath = detail::exactCast<PiecewisePolyPath>(*m_path);
    m_polySeg.clear();
    if (m_polyPath) {
      const auto& breaks = m_polyPath->breakpoints();
      m_polySeg.resize(static_cast<std::size_t>(N));
      std::size_t seg = 0;
      for (Eigen::Index k = 0; k < N; ++k) {
        const value_type mid = 0.5 * (g[k] + g[k + 1]);
        while (seg + 1 < m_polyPath->numSegments() && breaks[seg + 1] <= mid) ++seg;
        m_polySeg[static_cast<std::size_t>(k)] = seg;
      }
    }

    auto buildTables = [&](const std::vector<std::size_t>& ids, std::vector<BoxLimitTable>& out,
                           bool needKnots) -> ReturnCode {
      out.clear();
      out.reserve(ids.size());
      Vector lo(dof), hi(dof), lo2(dof), hi2(dof);
      for (std::size_t cid : ids) {
        const auto* box =
            static_cast<const constraint::ComponentwiseConstraint*>(m_constraints[cid].get());
        BoxLimitTable tab;
        tab.cid = cid;
        tab.box = box;
        tab.constant = !box->isPositionDependent();
        tab.constantInIntervals = tab.constant || m_limitSteps->constantInIntervals(cid);
        if (tab.constant) {
          box->limitsInto(g[0], lo, hi);
          tab.ivLo = lo;
          tab.ivHi = hi;
          if (needKnots) {
            tab.knotLo = lo;
            tab.knotHi = hi;
          }
          if ((lo.array() > hi.array()).any()) return ReturnCode::ERR_FAIL_CONTROLLABLE;
        } else if (tab.constantInIntervals) {
          tab.ivLo.resize(dof, N);
          tab.ivHi.resize(dof, N);
          for (Eigen::Index k = 0; k < N; ++k) {
            box->limitsInto(0.5 * (g[k] + g[k + 1]), lo, hi);
            tab.ivLo.col(k) = lo;
            tab.ivHi.col(k) = hi;
            if ((lo.array() > hi.array()).any()) return ReturnCode::ERR_FAIL_CONTROLLABLE;
          }
          if (needKnots) {
            tab.knotLo.resize(dof, N + 1);
            tab.knotHi.resize(dof, N + 1);
            for (Eigen::Index k = 0; k <= N; ++k) {
              const Eigen::Index kL = std::max<Eigen::Index>(0, k - 1),
                                 kR = std::min<Eigen::Index>(N - 1, k);
              tab.knotLo.col(k) = tab.ivLo.col(kL).cwiseMax(tab.ivLo.col(kR));
              tab.knotHi.col(k) = tab.ivHi.col(kL).cwiseMin(tab.ivHi.col(kR));
            }
          }
        } else if (needKnots) {
          const Vector at = m_limitSteps->tighterSides(cid);
          tab.knotLo.resize(dof, N + 1);
          tab.knotHi.resize(dof, N + 1);
          for (Eigen::Index k = 0; k <= N; ++k) {
            box->limitsInto(at[k], lo, hi);
            tab.knotLo.col(k) = lo;
            tab.knotHi.col(k) = hi;
          }
          for (const Eigen::Index k : m_limitSteps->mixedGridSteps(cid)) {
            box->limitsInto(m_limitSteps->after(k), lo2, hi2);
            tab.knotLo.col(k) = tab.knotLo.col(k).cwiseMax(lo2);
            tab.knotHi.col(k) = tab.knotHi.col(k).cwiseMin(hi2);
          }
        }
        out.push_back(std::move(tab));
      }
      return ReturnCode::OK;
    };

    if (buildTables(m_jointVelConstraints, m_velTables, true) != ReturnCode::OK) {
      m_messages << "TOPPRA3: infeasible joint velocity limits.\n";
      return ReturnCode::ERR_FAIL_CONTROLLABLE;
    }
    if (buildTables(m_jointAccConstraints, m_accTables, true) != ReturnCode::OK) {
      m_messages << "TOPPRA3: infeasible joint acceleration limits.\n";
      return ReturnCode::ERR_FAIL_CONTROLLABLE;
    }
    if (buildTables(m_jointJerkConstraints, m_jrkTables, false) != ReturnCode::OK) {
      m_messages << "TOPPRA3: infeasible joint jerk limits.\n";
      return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
    }

    for (const BoxLimitTable& tab : m_jrkTables) {
      if (tab.constant) {
        for (Eigen::Index j = 0; j < dof; ++j)
          if (tab.ivLo(j, 0) == 0.0 && tab.ivHi(j, 0) == 0.0 &&
              std::any_of(m_dq.begin(), m_dq.end(),
                          [j](const Vector& dq) { return dq[j] != 0.0; })) {
            m_messages << "Joint " << j << " moves but its jerk limit is zero.\n";
            return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
          }
      }
    }
    for (const ThirdOrderParams& prm : m_thirdOrderParams)
      for (std::size_t i = 0; i < prm.G.size(); ++i)
        for (Eigen::Index r = 0; r < prm.G[i].size(); ++r) {
          const value_type gv = prm.G[i][r];
          if (std::isinf(gv) && gv < 0.0) {
            m_messages << "TOPPRA3: infeasible third-order constraint.\n";
            return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
          }
          if (prm.Fa[i][r] == 0.0 && prm.Fb[i][r] == 0.0 && prm.Fc[i][r] == 0.0 &&
              prm.Fe[i][r] == 0.0) {
            const value_type fd = prm.Fd[i][r];
            if (gv - fd < -vegam::detail::kRelativeZero *
                              std::max<value_type>({1.0, std::abs(gv), std::abs(fd)})) {
              m_messages << "TOPPRA3: infeasible third-order constraint "
                            "(static offset exceeds limit).\n";
              return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
            }
          }
        }
  }

  // Incorporate pending interior violation samples added by handleViolation().
  if (m_pendingSamples.size() == static_cast<std::size_t>(N)) {
    for (Eigen::Index k = 0; k < N; ++k) {
      for (const auto& entry : m_pendingSamples[static_cast<std::size_t>(k)]) {
        if (!(entry.second > 0.0)) continue;
        const value_type th = entry.first;
        bool dup = false;
        for (Eigen::Index p = m_sampleBegin[static_cast<std::size_t>(k)];
             p < m_sampleBegin[static_cast<std::size_t>(k) + 1]; ++p)
          if (std::abs(m_samples[static_cast<std::size_t>(p)].theta - th) < kSampleSpacing)
            dup = true;
        for (value_type ex : m_extraSamples[static_cast<std::size_t>(k)])
          if (std::abs(ex - th) < kSampleSpacing) dup = true;
        if (!dup) {
          m_extraSamples[static_cast<std::size_t>(k)].push_back(th);
          m_intervalSampleAdded[static_cast<std::size_t>(k)] = 1;
          m_samplesDirty = true;
        }
      }
    }
    m_pendingSamples.clear();
  }
  if (m_samplesDirty) buildSamplePoints();

  // Knot velocity margin keeps cruise segments chatter-free (5e-4 fast; 0 strict until refined).
  const value_type marginVel = fastMode() ? 5e-4 : (m_gridRefinement >= 2 ? modelMargin() : 0.0);
  m_vLo.setZero(N + 1);
  m_vHi.setConstant(N + 1, infty);
  m_aLo.setConstant(N + 1, -infty);
  m_aHi.setConstant(N + 1, infty);

  for (const BoxLimitTable& tab : m_velTables) {
    for (Eigen::Index k = 0; k <= N; ++k) {
      const Eigen::Index col = tab.constant ? 0 : k;
      const value_type sc = limitScale(tab.cid, k) * tightened(marginVel, g[k]);
      const Bound xb = detail::ConstraintAccess::velocityBound(
          m_dq[static_cast<std::size_t>(k)], tab.knotLo.col(col), tab.knotHi.col(col));
      if (sc <= 0.0 && xb[0] > 0.0) {
        m_messages << "TOPPRA3: velocity lower bound is infeasible at gridpoint " << k
                   << " (s = " << g[k] << ").\n";
        m_data.failure_position = g[k];
        return ReturnCode::ERR_FAIL_CONTROLLABLE;
      }
      m_vLo[k] = std::max(m_vLo[k], tightenLower(std::sqrt(std::max<value_type>(xb[0], 0.0)), sc));
      if (std::isfinite(xb[1]))
        m_vHi[k] = std::min(m_vHi[k], sc * std::sqrt(std::max<value_type>(xb[1], 0.0)));
    }
  }
  for (const ToolCurve* curve : toolCurves()) {
    if (!curve->hasVelocity()) continue;
    for (Eigen::Index k = 0; k <= N; ++k) {
      if (curve->velocity()) {
        const std::size_t cid = curve->constraintId(ToolCurve::kVelocity);
        const value_type rawLim =
            readToolNormAtKnot(*curve, ToolCurve::kVelocity, k, N, g[k], *m_limitSteps);
        const value_type n1 = curve->d1(k).norm();
        if (std::isfinite(rawLim) && n1 > 0.0)
          m_vHi[k] =
              std::min(m_vHi[k], tightened(marginVel, g[k]) * limitScale(cid, k) * rawLim / n1);
      }
      if (const auto* box = curve->box(ToolCurve::kVelocity)) {
        const std::size_t cid = curve->boxConstraintId(ToolCurve::kVelocity);
        const value_type sc = tightened(marginVel, g[k]) * limitScale(cid, k);
        V3 loV, hiV;
        readToolBoxAtKnot(*curve, ToolCurve::kVelocity, k, N, g[k], *m_limitSteps, loV, hiV);
        const Bound xb = boxVelocityBound(curve->d1(k), loV, hiV, box->count());
        if (sc <= 0.0 && xb[0] > 0.0) {
          m_messages << "TOPPRA3: tool velocity lower bound is infeasible at gridpoint " << k
                     << " (s = " << g[k] << ").\n";
          m_data.failure_position = g[k];
          return ReturnCode::ERR_FAIL_CONTROLLABLE;
        }
        m_vLo[k] =
            std::max(m_vLo[k], tightenLower(std::sqrt(std::max<value_type>(xb[0], 0.0)), sc));
        if (std::isfinite(xb[1]))
          m_vHi[k] = std::min(m_vHi[k], sc * std::sqrt(std::max<value_type>(xb[1], 0.0)));
      }
    }
  }
  for (const auto& prm : m_params) {
    for (Eigen::Index k = 0; k <= N; ++k) {
      const value_type sc = limitScale(prm.cid, k);
      if (prm.hasXbounds) {
        const value_type scV = sc * tightened(marginVel, g[k]);
        const Bound& xb = prm.xbound[static_cast<std::size_t>(k)];
        if (scV <= 0.0 && xb[0] > 0.0) {
          m_messages << "TOPPRA3: velocity lower bound is infeasible at gridpoint " << k
                     << " (s = " << g[k] << ").\n";
          m_data.failure_position = g[k];
          return ReturnCode::ERR_FAIL_CONTROLLABLE;
        }
        m_vLo[k] =
            std::max(m_vLo[k], tightenLower(std::sqrt(std::max<value_type>(xb[0], 0.0)), scV));
        if (std::isfinite(xb[1]))
          m_vHi[k] = std::min(m_vHi[k], scV * std::sqrt(std::max<value_type>(xb[1], 0.0)));
      }
      if (prm.hasUbounds) {
        const Bound& ub = prm.ubound[static_cast<std::size_t>(k)];
        if (sc <= 0.0 &&
            ((std::isfinite(ub[0]) && ub[0] > 0.0) || (std::isfinite(ub[1]) && ub[1] < 0.0))) {
          m_messages << "TOPPRA3: acceleration bound is infeasible at gridpoint " << k
                     << " (s = " << g[k] << ").\n";
          m_data.failure_position = g[k];
          return ReturnCode::ERR_FAIL_CONTROLLABLE;
        }
        if (std::isfinite(ub[0])) m_aLo[k] = std::max(m_aLo[k], tightenLower(ub[0], sc));
        if (std::isfinite(ub[1])) m_aHi[k] = std::min(m_aHi[k], tightenUpper(ub[1], sc));
      }
    }
  }

  const bool movingStart = isMoving(m_start), movingEnd = isMoving(m_end);
  if (!movingStart && (m_vLo[0] > 1e-6 || m_vHi[0] < -1e-9)) {
    m_messages << "Zero start velocity violates the velocity bounds at the start of the path.\n";
    m_data.failure_position = g[0];
    return ReturnCode::ERR_FAIL_CONTROLLABLE;
  }
  if (!movingEnd && (m_vLo[N] > 1e-6 || m_vHi[N] < -1e-9)) {
    m_messages << "Zero end velocity violates the velocity bounds at the end of the path.\n";
    m_data.failure_position = g[N];
    return ReturnCode::ERR_FAIL_CONTROLLABLE;
  }
  if (m_freeA0 && !movingStart)
    m_aLo[0] = std::max<value_type>(m_aLo[0], 0.0);
  else if (!movingStart && (m_aLo[0] > 1e-9 || m_aHi[0] < -1e-9)) {
    m_messages << "Zero start acceleration violates path acceleration bounds.\n";
    m_data.failure_position = g[0];
    return ReturnCode::ERR_FAIL_CONTROLLABLE;
  }
  if (m_freeAN && !movingEnd)
    m_aHi[N] = std::min<value_type>(m_aHi[N], 0.0);
  else if (!movingEnd && (m_aLo[N] > 1e-9 || m_aHi[N] < -1e-9)) {
    m_messages << "Zero end acceleration violates path acceleration bounds.\n";
    m_data.failure_position = g[N];
    return ReturnCode::ERR_FAIL_CONTROLLABLE;
  }
  for (Eigen::Index k = 1; k < N; ++k) {
    if (m_vLo[k] > m_vHi[k] * (1.0 + detail::kRelTol) + 1e-12 || !(m_vHi[k] > 0.0) ||
        m_aLo[k] > m_aHi[k] + 1e-12) {
      m_messages << "Empty velocity or acceleration bounds at gridpoint " << k << " (s = " << g[k]
                 << ").\n";
      m_data.failure_position = g[k];
      return ReturnCode::ERR_FAIL_CONTROLLABLE;
    }
  }

  std::vector<value_type> finiteV;
  finiteV.reserve(static_cast<std::size_t>(N));
  for (Eigen::Index k = 1; k < N; ++k)
    if (std::isfinite(m_vHi[k]) && m_vHi[k] > 0.0) finiteV.push_back(m_vHi[k]);
  value_type vFromVel = infty;
  if (!finiteV.empty()) {
    std::nth_element(finiteV.begin(), finiteV.begin() + finiteV.size() / 2, finiteV.end());
    vFromVel = finiteV[finiteV.size() / 2];
  }
  value_type vEst = vFromVel;
  {
    const value_type L = g[N] - g[0];
    value_type aEst = infty, jEst = infty;
    for (Eigen::Index k = 0; k <= N; ++k) {
      const Vector& dq = m_dq[static_cast<std::size_t>(k)];
      for (const BoxLimitTable& tab : m_accTables) {
        const Eigen::Index col = tab.constant ? 0 : k;
        for (Eigen::Index j = 0; j < dof; ++j)
          if (std::abs(dq[j]) > 0.0) {
            const value_type lim = std::max(tab.knotHi(j, col), -tab.knotLo(j, col));
            if (std::isfinite(lim) && lim > 0.0) aEst = std::min(aEst, lim / std::abs(dq[j]));
          }
      }
      if (k < N)
        for (const BoxLimitTable& tab : m_jrkTables) {
          if (!tab.constantInIntervals) continue;
          const Eigen::Index col = tab.constant ? 0 : k;
          for (Eigen::Index j = 0; j < dof; ++j)
            if (std::abs(dq[j]) > 0.0) {
              const value_type lim = std::max(tab.ivHi(j, col), -tab.ivLo(j, col));
              if (std::isfinite(lim) && lim > 0.0) jEst = std::min(jEst, lim / std::abs(dq[j]));
            }
        }
    }
    value_type vDyn = infty;
    if (std::isfinite(aEst) && aEst > 0.0) vDyn = std::min(vDyn, std::sqrt(aEst * L));
    if (std::isfinite(jEst) && jEst > 0.0) vDyn = std::min(vDyn, std::cbrt(jEst * L * L));
    if (!std::isfinite(vFromVel) || (std::isfinite(vDyn) && vDyn < 0.25 * vFromVel)) vEst = vDyn;
  }
  m_vScale = (std::isfinite(vEst) && vEst > 0.0) ? vEst : 1.0;
  m_xScale = m_vScale * m_vScale;
  return ReturnCode::OK;
}

void Toppra3Core::buildFlatProblem(const Vector* refX, const Vector* refA, bool incremental,
                                   const std::vector<char>* extraIvDirty) {
  const Eigen::Index N = m_N, dof = m_path->dof();
  const Vector& g = m_data.gridpoints;
  const value_type margin = modelMargin();
  const TorqueCurve* tc = torqueCurve();
  const auto& toolList = toolCurves();

  const bool doInc = incremental && m_problem.N == N && N > 25 &&
                     m_previousLimitScale.size() == m_limitScale.size();
  std::vector<char> knotDirty, ivDirty;
  bool carryWS = false;
  if (doInc) {
    std::swap(m_problem, m_prevProblem);
    m_problem.knotBox2.reserve(m_prevProblem.knotBox2.size() + 64);
    m_problem.knotNorm2.reserve(m_prevProblem.knotNorm2.size() + 16);
    m_problem.samples.reserve(m_prevProblem.samples.size() + 64);
    m_problem.sampBox2.reserve(m_prevProblem.sampBox2.size() + 256);
    m_problem.sampNorm2.reserve(m_prevProblem.sampNorm2.size() + 32);
    m_problem.sampBox3.reserve(m_prevProblem.sampBox3.size() + 256);
    m_problem.sampNorm3.reserve(m_prevProblem.sampNorm3.size() + 32);
    knotDirty.assign(static_cast<std::size_t>(N) + 1, 0);
    for (std::size_t c = 0; c < m_limitScale.size(); ++c) {
      if (m_previousLimitScale[c].size() != m_limitScale[c].size()) {
        std::fill(knotDirty.begin(), knotDirty.end(), 1);
        break;
      }
      for (Eigen::Index k = 0; k <= N; ++k)
        if (m_limitScale[c][k] != m_previousLimitScale[c][k])
          knotDirty[static_cast<std::size_t>(k)] = 1;
    }
    ivDirty.assign(static_cast<std::size_t>(N), 0);
    for (Eigen::Index k = 0; k < N; ++k) {
      const std::size_t uk = static_cast<std::size_t>(k);
      if (m_intervalSampleAdded[uk] || knotDirty[uk] || knotDirty[uk + 1] ||
          (uk < m_violatedIntervals.size() && m_violatedIntervals[uk] != 0) ||
          (extraIvDirty && uk < extraIvDirty->size() && (*extraIvDirty)[uk]))
        ivDirty[uk] = 1;
    }
    carryWS = m_fullWS.matches(m_prevProblem);
    if (carryWS) {
      m_retryWS.clear();
      m_retryWS.k2.reserve(m_fullWS.k2.size() + 128);
      m_retryWS.kn2.reserve(m_fullWS.kn2.size() + 32);
      m_retryWS.s2.reserve(m_fullWS.s2.size() + 512);
      m_retryWS.sn2.reserve(m_fullWS.sn2.size() + 64);
      m_retryWS.s3.reserve(m_fullWS.s3.size() + 512);
      m_retryWS.sn3.reserve(m_fullWS.sn3.size() + 64);
      m_retryWS.knotDirty = knotDirty;
      m_retryWS.ivDirty = ivDirty;
    }
  }
  m_hasRetryWS = doInc && carryWS;

  m_problem.N = N;
  m_problem.vScale = m_vScale;
  m_problem.pathLength = g[N] - g[0];
  m_problem.deltas = m_deltas;
  m_problem.xLo = m_vLo.cwiseAbs2();
  m_problem.xHi.resize(N + 1);
  for (Eigen::Index k = 0; k <= N; ++k)
    m_problem.xHi[k] = std::isfinite(m_vHi[k]) ? (m_vHi[k] * m_vHi[k]) : infty;
  m_problem.aLo = m_aLo;
  m_problem.aHi = m_aHi;
  m_problem.freeX.assign(static_cast<std::size_t>(N) + 1, 1);
  m_problem.freeX[0] = 0;
  m_problem.freeX[static_cast<std::size_t>(N)] = 0;
  m_problem.freeA.assign(static_cast<std::size_t>(N) + 1, 1);
  m_problem.freeA[0] = m_freeA0 ? 1 : 0;
  m_problem.freeA[static_cast<std::size_t>(N)] = m_freeAN ? 1 : 0;

  m_problem.clearPools();
  m_problem.knotBox2Begin.resize(static_cast<std::size_t>(N) + 1);
  m_problem.knotBox2End.resize(static_cast<std::size_t>(N) + 1);
  m_problem.knotNorm2Begin.resize(static_cast<std::size_t>(N) + 1);
  m_problem.knotNorm2End.resize(static_cast<std::size_t>(N) + 1);
  m_problem.sampleBegin.resize(static_cast<std::size_t>(N) + 1);

  // ---- 1. Pack per-knot 2nd-order linear & norm^2 constraints (incremental on retries) ----
  Vector xUbKnot = Vector::Constant(N + 1, infty);
  Vector aUb = Vector::Constant(N + 1, infty);
  for (Eigen::Index k = 0; k <= N; ++k) {
    const std::size_t uk = static_cast<std::size_t>(k);
    m_problem.knotBox2Begin[uk] = static_cast<std::uint32_t>(m_problem.knotBox2.size());
    m_problem.knotNorm2Begin[uk] = static_cast<std::uint32_t>(m_problem.knotNorm2.size());
    if (doInc && !knotDirty[uk]) {
      const std::uint32_t kb0 = m_prevProblem.knotBox2Begin[uk],
                          kb1 = m_prevProblem.knotBox2End[uk];
      const std::uint32_t kn0 = m_prevProblem.knotNorm2Begin[uk],
                          kn1 = m_prevProblem.knotNorm2End[uk];
      m_problem.knotBox2.insert(m_problem.knotBox2.end(), m_prevProblem.knotBox2.begin() + kb0,
                                m_prevProblem.knotBox2.begin() + kb1);
      m_problem.knotNorm2.insert(m_problem.knotNorm2.end(), m_prevProblem.knotNorm2.begin() + kn0,
                                 m_prevProblem.knotNorm2.begin() + kn1);
      m_problem.knotBox2End[uk] = static_cast<std::uint32_t>(m_problem.knotBox2.size());
      m_problem.knotNorm2End[uk] = static_cast<std::uint32_t>(m_problem.knotNorm2.size());
      if (carryWS) {
        m_retryWS.k2.insert(m_retryWS.k2.end(), m_fullWS.k2.begin() + kb0,
                            m_fullWS.k2.begin() + kb1);
        m_retryWS.kn2.insert(m_retryWS.kn2.end(), m_fullWS.kn2.begin() + kn0,
                             m_fullWS.kn2.begin() + kn1);
      }
      continue;
    }
    const value_type tight = tightened(margin, g[k]);
    xUbKnot[k] = m_problem.freeX[uk] ? m_problem.xHi[k] : (k == 0 ? startX() : endX());
    const value_type given =
        m_problem.freeA[uk] ? 0.0 : fixedEndAcceleration(k == 0 ? 0 : 1).value_or(0.0);
    const value_type aLoB = m_problem.freeA[uk] ? m_aLo[k] : given;
    const value_type aHiB = m_problem.freeA[uk] ? m_aHi[k] : given;
    if (!m_problem.freeA[uk]) aUb[k] = std::abs(given);
    if (m_problem.freeX[uk] || m_problem.freeA[uk]) {
      const Vector& dq = m_dq[uk];
      const Vector& ddq = m_ddq[uk];
      const Eigen::Index kL = std::max<Eigen::Index>(0, k - 1),
                         kR = std::min<Eigen::Index>(N - 1, k);

      for (const BoxLimitTable& tab : m_accTables) {
        const value_type sc = limitScale(tab.cid, k);
        const Eigen::Index col = tab.constant ? 0 : k;
        const value_type* loCol = tab.knotLo.col(col).data();
        const value_type* hiCol = tab.knotHi.col(col).data();
        for (Eigen::Index j = 0; j < dof; ++j)
          pushBox2(m_problem.knotBox2, dq[j], ddq[j], sc, tight, -loCol[j], hiCol[j], 0.0);
      }
      if (tc && tc->hasTorque()) {
        const value_type sc = limitScale(tc->constraintId(), k);
        for (std::size_t blk = 0; blk < tc->numBlocks(); ++blk) {
          const Eigen::Index nb = tc->blockCount(blk);
          const auto& ta = tc->a(k, blk);
          const auto& tb = tc->b(k, blk);
          const auto& tc0 = tc->c(k, blk);
          const auto& limL = tc->limits(kL, blk);
          const auto& limR = tc->limits(kR, blk);
          for (Eigen::Index i = 0; i < nb; ++i) {
            const unsigned bit = 1u << i;
            const bool hiL = (limL.hiMask & bit) != 0, hiR = (limR.hiMask & bit) != 0;
            const bool loL = (limL.loMask & bit) != 0, loR = (limR.loMask & bit) != 0;
            const value_type hiRaw = (hiL && hiR) ? std::min(limL.upper[i], limR.upper[i])
                                     : hiL        ? limL.upper[i]
                                     : hiR        ? limR.upper[i]
                                                  : infty;
            const value_type loRaw = (loL && loR) ? std::min(-limL.lower[i], -limR.lower[i])
                                     : loL        ? -limL.lower[i]
                                     : loR        ? -limR.lower[i]
                                                  : infty;
            pushBox2(m_problem.knotBox2, ta[i], tb[i], sc, tight, loRaw, hiRaw, tc0[i]);
          }
        }
      }
      for (const ToolCurve* curve : toolList) {
        if (!curve->hasAcceleration()) continue;
        const V3& p1 = curve->d1(k);
        const V3& p2 = curve->d2(k);
        if (curve->acceleration()) {
          const std::size_t cid = curve->constraintId(ToolCurve::kAcceleration);
          const value_type rawR =
              readToolNormAtKnot(*curve, ToolCurve::kAcceleration, k, N, g[k], *m_limitSteps);
          pushNorm2(m_problem.knotNorm2, p1, p2, rawR, limitScale(cid, k), tight);
        }
        if (const auto* box = curve->box(ToolCurve::kAcceleration)) {
          const std::size_t cid = curve->boxConstraintId(ToolCurve::kAcceleration);
          const value_type sc = limitScale(cid, k);
          V3 loV, hiV;
          readToolBoxAtKnot(*curve, ToolCurve::kAcceleration, k, N, g[k], *m_limitSteps, loV, hiV);
          for (Eigen::Index j = 0; j < box->count(); ++j)
            pushBox2(m_problem.knotBox2, p1[j], p2[j], sc, tight, -loV[j], hiV[j], 0.0);
        }
      }
      for (const auto& prm : m_params) {
        if (!prm.hasLinear()) continue;
        const value_type sc = limitScale(prm.cid, k);
        const value_type* fa = prm.Fa.col(k).data();
        const value_type* fb = prm.Fb.col(k).data();
        const value_type* fc = prm.hasStaticFc() ? prm.Fc.col(k).data() : nullptr;
        const value_type* gv = prm.G.col(k).data();
        for (Eigen::Index r = 0; r < prm.G.rows(); ++r)
          if (!(std::isinf(gv[r]) && gv[r] > 0.0))
            pushBox2(m_problem.knotBox2, fa[r], fb[r], sc, tight, infty, gv[r], fc ? fc[r] : 0.0);
      }

      if (N <= 25) {
        value_type aMinK = -infty, aMaxK = infty;
        tightenAndPruneBox2(m_problem.knotBox2, m_problem.knotBox2Begin[uk], m_problem.knotNorm2,
                            m_problem.knotNorm2Begin[uk], xUbKnot[k], aLoB, aHiB, aMinK, aMaxK);
        if (std::isfinite(aMinK) && std::isfinite(aMaxK))
          aUb[k] = std::max(std::abs(aMinK), std::abs(aMaxK));
      }
    }
    m_problem.knotBox2End[uk] = static_cast<std::uint32_t>(m_problem.knotBox2.size());
    m_problem.knotNorm2End[uk] = static_cast<std::uint32_t>(m_problem.knotNorm2.size());
    if (carryWS) {
      m_retryWS.k2.resize(m_problem.knotBox2.size(), 0);
      m_retryWS.kn2.resize(m_problem.knotNorm2.size(), 0);
    }
  }

  // ---- 2. Pack per-interval collocation samples ----
  Vector dqBuf(dof), ddqBuf(dof), dddqBuf(dof), loBuf(dof), hiBuf(dof);
  const bool needPathInterior =
      !m_jrkTables.empty() || !m_velTables.empty() || !m_accTables.empty();
  const value_type marginVel = fastMode() ? 4e-4 : (m_gridRefinement >= 2 ? margin : 5e-4);

  for (Eigen::Index k = 0; k < N; ++k) {
    const std::size_t uk = static_cast<std::size_t>(k);
    m_problem.sampleBegin[uk] = static_cast<std::uint32_t>(m_problem.samples.size());
    if (doInc && !ivDirty[uk]) {
      const std::uint32_t sp0 = m_prevProblem.sampleBegin[uk],
                          sp1 = m_prevProblem.sampleBegin[uk + 1];
      if (sp0 < sp1) {
        const std::uint32_t b20 = m_prevProblem.samples[sp0].box2Begin;
        const std::uint32_t b21 = m_prevProblem.samples[sp1 - 1].box2End;
        const std::uint32_t n20 = m_prevProblem.samples[sp0].norm2Begin;
        const std::uint32_t n21 = m_prevProblem.samples[sp1 - 1].norm2End;
        const std::uint32_t b30 = m_prevProblem.samples[sp0].box3Begin;
        const std::uint32_t b31 = m_prevProblem.samples[sp1 - 1].box3End;
        const std::uint32_t n30 = m_prevProblem.samples[sp0].norm3Begin;
        const std::uint32_t n31 = m_prevProblem.samples[sp1 - 1].norm3End;
        const std::uint32_t newB2 = static_cast<std::uint32_t>(m_problem.sampBox2.size());
        const std::uint32_t newN2 = static_cast<std::uint32_t>(m_problem.sampNorm2.size());
        const std::uint32_t newB3 = static_cast<std::uint32_t>(m_problem.sampBox3.size());
        const std::uint32_t newN3 = static_cast<std::uint32_t>(m_problem.sampNorm3.size());
        m_problem.sampBox2.insert(m_problem.sampBox2.end(), m_prevProblem.sampBox2.begin() + b20,
                                  m_prevProblem.sampBox2.begin() + b21);
        m_problem.sampNorm2.insert(m_problem.sampNorm2.end(), m_prevProblem.sampNorm2.begin() + n20,
                                   m_prevProblem.sampNorm2.begin() + n21);
        m_problem.sampBox3.insert(m_problem.sampBox3.end(), m_prevProblem.sampBox3.begin() + b30,
                                  m_prevProblem.sampBox3.begin() + b31);
        m_problem.sampNorm3.insert(m_problem.sampNorm3.end(), m_prevProblem.sampNorm3.begin() + n30,
                                   m_prevProblem.sampNorm3.begin() + n31);
        for (std::uint32_t p = sp0; p < sp1; ++p) {
          solver::FlatSample dst = m_prevProblem.samples[p];
          dst.box2Begin = newB2 + (dst.box2Begin - b20);
          dst.box2End = newB2 + (dst.box2End - b20);
          dst.norm2Begin = newN2 + (dst.norm2Begin - n20);
          dst.norm2End = newN2 + (dst.norm2End - n20);
          dst.box3Begin = newB3 + (dst.box3Begin - b30);
          dst.box3End = newB3 + (dst.box3End - b30);
          dst.norm3Begin = newN3 + (dst.norm3Begin - n30);
          dst.norm3End = newN3 + (dst.norm3End - n30);
          m_problem.samples.push_back(dst);
        }
        if (carryWS) {
          m_retryWS.s2.insert(m_retryWS.s2.end(), m_fullWS.s2.begin() + b20,
                              m_fullWS.s2.begin() + b21);
          m_retryWS.sn2.insert(m_retryWS.sn2.end(), m_fullWS.sn2.begin() + n20,
                               m_fullWS.sn2.begin() + n21);
          m_retryWS.s3.insert(m_retryWS.s3.end(), m_fullWS.s3.begin() + b30,
                              m_fullWS.s3.begin() + b31);
          m_retryWS.sn3.insert(m_retryWS.sn3.end(), m_fullWS.sn3.begin() + n30,
                               m_fullWS.sn3.begin() + n31);
        }
      }
      continue;
    }
    const value_type D = m_deltas[k], s0 = g[k];

    // Precompute interval duration T if reference profile (refX, refA) is supplied.
    value_type refT = 0.0, refV0 = 0.0, refV1 = 0.0, refA0 = 0.0, refA1 = 0.0;
    bool hasRefT = false;
    if (refX && refA) {
      refV0 = std::sqrt(std::max<value_type>((*refX)[k], 0.0));
      refV1 = std::sqrt(std::max<value_type>((*refX)[k + 1], 0.0));
      refA0 = (*refA)[k];
      refA1 = (*refA)[k + 1];
      refT = vegam::detail::intervalDuration(D, refV0, refV1, refA0, refA1);
      hasRefT = std::isfinite(refT) && refT > 0.0;
    }

    for (Eigen::Index p = m_sampleBegin[uk]; p < m_sampleBegin[uk + 1]; ++p) {
      const solver::QuinticBasis& basis = m_samples[static_cast<std::size_t>(p)];
      const value_type theta = basis.theta;
      const bool isInterior = theta > 0.0 && theta < 1.0;

      // Exact/S-curve path position for interior samples.
      value_type uPos = 0.0;
      if (theta >= 1.0) {
        uPos = D;
      } else if (isInterior) {
        if (hasRefT) {
          uPos = refT * (basis.sv0 * refV0 + basis.sv1 * refV1) +
                 refT * refT * (basis.sa0 * refA0 + basis.sa1 * refA1);
        } else if (k == 0) {
          uPos = (m_freeA0 ? (theta * theta) : (theta * theta * theta)) * D;
        } else if (k == N - 1) {
          const value_type om = 1.0 - theta;
          uPos = (1.0 - (m_freeAN ? (om * om) : (om * om * om))) * D;
        } else {
          uPos = theta * D;
        }
        uPos = vegam::detail::insideInterval(uPos, D);
      }
      const value_type sPos = s0 + uPos;
      const value_type lam = uPos / D;
      const value_type tight = tightened(margin, sPos), tightVel = tightened(marginVel, sPos);
      auto scaleAt = [&](std::size_t cid) {
        const value_type k0 = limitScale(cid, k), k1 = limitScale(cid, k + 1);
        return k0 + lam * (k1 - k0);
      };

      solver::FlatSample smp;
      smp.basis = basis;
      smp.box2Begin = static_cast<std::uint32_t>(m_problem.sampBox2.size());
      smp.norm2Begin = static_cast<std::uint32_t>(m_problem.sampNorm2.size());
      smp.box3Begin = static_cast<std::uint32_t>(m_problem.sampBox3.size());
      smp.norm3Begin = static_cast<std::uint32_t>(m_problem.sampNorm3.size());

      const Vector *dqPtr = nullptr, *ddqPtr = nullptr, *dddqPtr = nullptr;
      if (!m_jrkTables.empty() || (isInterior && needPathInterior)) {
        if (theta <= 0.0) {
          dqPtr = &m_dq[uk];
          ddqPtr = &m_ddq[uk];
          dddqPtr = &m_dddqStart[uk];
        } else if (theta >= 1.0) {
          dqPtr = &m_dq[uk + 1];
          ddqPtr = &m_ddq[uk + 1];
          dddqPtr = &m_dddqEnd[uk];
        } else if (m_polyPath) {
          evalPolyDerivs(*m_polyPath, m_polySeg[uk], sPos, dqBuf, ddqBuf, dddqBuf);
          dqPtr = &dqBuf;
          ddqPtr = &ddqBuf;
          dddqPtr = &dddqBuf;
        } else {
          m_path->evalInto(sPos, 1, dqBuf);
          m_path->evalInto(sPos, 2, ddqBuf);
          m_path->evalInto(sPos, 3, dddqBuf);
          dqPtr = &dqBuf;
          ddqPtr = &ddqBuf;
          dddqPtr = &dddqBuf;
        }
      }

      auto loadBoxPtrs = [&](const BoxLimitTable& tab, const value_type*& loP,
                             const value_type*& hiP) {
        if (tab.constant) {
          loP = tab.ivLo.col(0).data();
          hiP = tab.ivHi.col(0).data();
        } else if (tab.constantInIntervals) {
          loP = tab.ivLo.col(k).data();
          hiP = tab.ivHi.col(k).data();
        } else {
          tab.box->limitsInto(sPos, loBuf, hiBuf);
          loP = loBuf.data();
          hiP = hiBuf.data();
        }
      };

      // ---- Interior 1st-order (collapsed to 1 scalar [vMin, vMax]) & 2nd-order ----
      value_type endSpeedFloor = 0.0;
      if (isInterior) {
        // A motion that slows down hard from a given state must not turn back before the next knot.
        constexpr value_type kSlowest = 0.05;
        if (k == 0) endSpeedFloor = kSlowest * std::sqrt(startX());
        if (k == N - 1) endSpeedFloor = std::max(endSpeedFloor, kSlowest * std::sqrt(endX()));
        for (const BoxLimitTable& tab : m_velTables) {
          const value_type sc = scaleAt(tab.cid) * tightVel;
          const value_type *loP = nullptr, *hiP = nullptr;
          loadBoxPtrs(tab, loP, hiP);
          const Eigen::Map<const Vector> loM(loP, dof), hiM(hiP, dof);
          const Bound xb = detail::ConstraintAccess::velocityBound(*dqPtr, loM, hiM);
          if (xb[0] > xb[1] + 1e-12 || (sc <= 0.0 && xb[0] > 0.0)) {
            smp.vMax = -1.0;
          } else {
            smp.vMin =
                std::max(smp.vMin, tightenLower(std::sqrt(std::max<value_type>(xb[0], 0.0)), sc));
            if (std::isfinite(xb[1]))
              smp.vMax = std::min(smp.vMax, sc * std::sqrt(std::max<value_type>(xb[1], 0.0)));
          }
        }
        for (const BoxLimitTable& tab : m_accTables) {
          const value_type sc = scaleAt(tab.cid);
          const value_type *loP = nullptr, *hiP = nullptr;
          loadBoxPtrs(tab, loP, hiP);
          const Vector &dq = *dqPtr, &ddq = *ddqPtr;
          for (Eigen::Index j = 0; j < dof; ++j)
            pushBox2(m_problem.sampBox2, dq[j], ddq[j], sc, tight, -loP[j], hiP[j], 0.0);
        }
        const Eigen::Index intIdx = m_interiorOfSample[static_cast<std::size_t>(p)];
        if (intIdx >= 0 && !m_genericInterior.empty()) {
          const std::size_t iu = static_cast<std::size_t>(intIdx);
          for (const auto& gp : m_genericInterior) {
            const auto& prm = m_params[gp.paramIdx];
            const value_type sc = scaleAt(prm.cid);
            if (gp.hasXbounds) {
              const Bound& xb = gp.xbound[iu];
              const value_type scV = sc * tightVel;
              if (xb[0] > xb[1] + 1e-12 || (scV <= 0.0 && xb[0] > 0.0)) {
                smp.vMax = -1.0;
              } else {
                smp.vMin = std::max(smp.vMin,
                                    tightenLower(std::sqrt(std::max<value_type>(xb[0], 0.0)), scV));
                if (std::isfinite(xb[1]))
                  smp.vMax = std::min(smp.vMax, scV * std::sqrt(std::max<value_type>(xb[1], 0.0)));
              }
            }
            if (gp.hasLinear) {
              const Vector &Fa = gp.Fa[iu], &Fb = gp.Fb[iu], &Fc = gp.Fc[iu], &G = gp.G[iu];
              for (Eigen::Index r = 0; r < G.size(); ++r)
                if (!(std::isinf(G[r]) && G[r] > 0.0))
                  pushBox2(m_problem.sampBox2, Fa[r], Fb[r], sc, tight, infty, G[r], Fc[r]);
            }
          }
        } else {
          for (const auto& prm : m_params) {
            if (!prm.hasXbounds) continue;
            const value_type x0 = prm.xbound[uk][1], x1 = prm.xbound[uk + 1][1];
            if (!std::isfinite(x0) || !std::isfinite(x1)) continue;
            const value_type v0 = std::sqrt(std::max<value_type>(x0, 0.0));
            const value_type v1 = std::sqrt(std::max<value_type>(x1, 0.0));
            smp.vMax = std::min(smp.vMax, tightVel * scaleAt(prm.cid) * (v0 + lam * (v1 - v0)));
          }
        }
      }

      // ---- TorqueCurve (interior torque + all 3rd-order torque rate) ----
      if (tc) {
        const bool doTorque = isInterior && tc->hasTorque();
        const bool doRate = tc->hasRate();
        if (doTorque || doRate) {
          const TorqueCurve::Location loc =
              isInterior ? tc->locate(k, uPos) : TorqueCurve::Location{};
          const value_type scT = doTorque ? scaleAt(tc->constraintId()) : 1.0;
          const value_type scR = doRate ? scaleAt(tc->rateId()) : 1.0;
          for (std::size_t blk = 0; blk < tc->numBlocks(); ++blk) {
            const Eigen::Index nb = tc->blockCount(blk);
            TorqueCurve::Coefficients f;
            TorqueCurve::RateCoefficients rf;
            if (isInterior)
              tc->evalBlock(loc, blk, doTorque ? &f : nullptr, nullptr, doRate ? &rf : nullptr,
                            nullptr);
            else
              rf = theta <= 0.0 ? tc->rateStart(k, blk) : tc->rateEnd(k, blk);
            if (doTorque) {
              const auto& lim = tc->limits(k, blk);
              for (Eigen::Index i = 0; i < nb; ++i) {
                const value_type hiRaw = (lim.hiMask & (1u << i)) ? lim.upper[i] : infty;
                const value_type loRaw = (lim.loMask & (1u << i)) ? -lim.lower[i] : infty;
                pushBox2(m_problem.sampBox2, f.a[i], f.b[i], scT, tight, loRaw, hiRaw, f.c[i]);
              }
            }
            if (doRate) {
              const auto& lim = tc->rateLimits(k, blk);
              for (Eigen::Index i = 0; i < nb; ++i) {
                const value_type hiRaw = (lim.hiMask & (1u << i)) ? lim.upper[i] : infty;
                const value_type loRaw = (lim.loMask & (1u << i)) ? -lim.lower[i] : infty;
                pushBox3(m_problem.sampBox3, rf.a[i], rf.p[i], rf.q[i], rf.r[i], scR, tight, loRaw,
                         hiRaw, 0.0);
              }
            }
          }
        }
      }

      // ---- ToolCurves (interior vel/acc + endpoint/dense jerk, exact smooth norm^2) ----
      for (const ToolCurve* curve : toolList) {
        const bool doVel = isInterior && curve->hasVelocity();
        const bool doAcc = isInterior && curve->hasAcceleration();
        const bool doJrk = curve->hasJerk();
        if (!doVel && !doAcc && !doJrk) continue;
        ToolCurve::Point pt;
        curve->evalAt(k, theta, uPos, pt);
        if (doVel) {
          if (curve->velocity()) {
            const std::size_t cid = curve->constraintId(ToolCurve::kVelocity);
            const value_type rawR = curve->hasCachedNorm(ToolCurve::kVelocity)
                                        ? curve->cachedNormLimit(ToolCurve::kVelocity, k)
                                        : curve->normLimitAt(ToolCurve::kVelocity, sPos);
            const value_type n1 = pt.d1.norm();
            if (std::isfinite(rawR) && n1 > 0.0)
              smp.vMax = std::min(smp.vMax, tightVel * scaleAt(cid) * rawR / n1);
          }
          if (const auto* box = curve->box(ToolCurve::kVelocity)) {
            const std::size_t cid = curve->boxConstraintId(ToolCurve::kVelocity);
            const value_type sc = tightVel * scaleAt(cid);
            ToolCurve::BoxLimit scratch;
            const ToolCurve::BoxLimit& lim = curve->hasCachedBox(ToolCurve::kVelocity)
                                                 ? curve->cachedBoxLimit(ToolCurve::kVelocity, k)
                                                 : (scratch.fill(*box, sPos), scratch);
            const Eigen::Index m = box->count();
            V3 loV = V3::Constant(-infty), hiV = V3::Constant(infty);
            for (Eigen::Index j = 0; j < m; ++j) {
              if (lim.hiMask & (1u << j)) hiV[j] = lim.hi[j];
              if (lim.loMask & (1u << j)) loV[j] = lim.lo[j];
            }
            const Bound xb = boxVelocityBound(pt.d1, loV, hiV, m);
            if (xb[0] > xb[1] + 1e-12 || (sc <= 0.0 && xb[0] > 0.0)) {
              smp.vMax = -1.0;
            } else {
              smp.vMin =
                  std::max(smp.vMin, tightenLower(std::sqrt(std::max<value_type>(xb[0], 0.0)), sc));
              if (std::isfinite(xb[1]))
                smp.vMax = std::min(smp.vMax, sc * std::sqrt(std::max<value_type>(xb[1], 0.0)));
            }
          }
        }
        if (doAcc) {
          if (curve->acceleration()) {
            const std::size_t cid = curve->constraintId(ToolCurve::kAcceleration);
            const value_type rawR = curve->hasCachedNorm(ToolCurve::kAcceleration)
                                        ? curve->cachedNormLimit(ToolCurve::kAcceleration, k)
                                        : curve->normLimitAt(ToolCurve::kAcceleration, sPos);
            pushNorm2(m_problem.sampNorm2, pt.d1, pt.d2, rawR, scaleAt(cid), tight);
          }
          if (const auto* box = curve->box(ToolCurve::kAcceleration)) {
            const std::size_t cid = curve->boxConstraintId(ToolCurve::kAcceleration);
            const value_type sc = scaleAt(cid);
            ToolCurve::BoxLimit scratch;
            const ToolCurve::BoxLimit& lim =
                curve->hasCachedBox(ToolCurve::kAcceleration)
                    ? curve->cachedBoxLimit(ToolCurve::kAcceleration, k)
                    : (scratch.fill(*box, sPos), scratch);
            const Eigen::Index m = box->count();
            for (Eigen::Index j = 0; j < m; ++j) {
              const value_type hiRaw = (lim.hiMask & (1u << j)) ? lim.hi[j] : infty;
              const value_type loRaw = (lim.loMask & (1u << j)) ? -lim.lo[j] : infty;
              pushBox2(m_problem.sampBox2, pt.d1[j], pt.d2[j], sc, tight, loRaw, hiRaw, 0.0);
            }
          }
        }
        if (doJrk) {
          if (curve->jerk()) {
            const std::size_t cid = curve->constraintId(ToolCurve::kJerk);
            const value_type rawR = curve->hasCachedNorm(ToolCurve::kJerk)
                                        ? curve->cachedNormLimit(ToolCurve::kJerk, k)
                                        : curve->normLimitAt(ToolCurve::kJerk, sPos);
            pushNorm3(m_problem.sampNorm3, pt.d1, pt.d2, pt.d3, rawR, scaleAt(cid), tight);
          }
          if (const auto* box = curve->box(ToolCurve::kJerk)) {
            const std::size_t cid = curve->boxConstraintId(ToolCurve::kJerk);
            const value_type sc = scaleAt(cid);
            ToolCurve::BoxLimit scratch;
            const ToolCurve::BoxLimit& lim = curve->hasCachedBox(ToolCurve::kJerk)
                                                 ? curve->cachedBoxLimit(ToolCurve::kJerk, k)
                                                 : (scratch.fill(*box, sPos), scratch);
            const Eigen::Index m = box->count();
            for (Eigen::Index j = 0; j < m; ++j) {
              const value_type hiRaw = (lim.hiMask & (1u << j)) ? lim.hi[j] : infty;
              const value_type loRaw = (lim.loMask & (1u << j)) ? -lim.lo[j] : infty;
              pushBox3(m_problem.sampBox3, pt.d1[j], 3.0 * pt.d2[j], pt.d3[j], 0.0, sc, tight,
                       loRaw, hiRaw, 0.0);
            }
          }
        }
      }

      // Cap the heuristic end-interval speed floor against smp.vMax after all velocity limits
      // have been applied so derivative spikes cannot make the interval falsely infeasible.
      if (isInterior && endSpeedFloor > 0.0) {
        if (std::isfinite(smp.vMax) && smp.vMax > 0.0)
          endSpeedFloor = std::min(endSpeedFloor, 0.5 * smp.vMax);
        else if (smp.vMax <= 0.0)
          endSpeedFloor = 0.0;
        smp.vMin = std::max(smp.vMin, endSpeedFloor);
      }

      // ---- Direct JointJerk ----
      if (!m_jrkTables.empty()) {
        const Vector &dq = *dqPtr, &ddq = *ddqPtr, &dddq = *dddqPtr;
        for (const BoxLimitTable& tab : m_jrkTables) {
          const value_type sc = scaleAt(tab.cid);
          const value_type *loP = nullptr, *hiP = nullptr;
          loadBoxPtrs(tab, loP, hiP);
          for (Eigen::Index j = 0; j < dof; ++j)
            pushBox3(m_problem.sampBox3, dq[j], 3.0 * ddq[j], dddq[j], 0.0, sc, tight, -loP[j],
                     hiP[j], 0.0);
        }
      }

      // ---- Generic 3rd-order constraints ----
      if (!m_thirdOrderParams.empty()) {
        const Eigen::Index intIdx = m_interiorOfSample[static_cast<std::size_t>(p)];
        if (isInterior && intIdx >= 0 && !m_genericThirdInterior.empty()) {
          const std::size_t iu = static_cast<std::size_t>(intIdx);
          for (const auto& gt : m_genericThirdInterior) {
            const ThirdOrderParams& prm = m_thirdOrderParams[gt.paramIdx];
            const value_type sc = scaleAt(prm.cid);
            const Vector &Fa = gt.Fa[iu], &Fb = gt.Fb[iu], &Fc = gt.Fc[iu], &Fe = gt.Fe[iu],
                         &Fd = gt.Fd[iu], &G = gt.G[iu];
            for (Eigen::Index r = 0; r < G.size(); ++r) {
              if (std::isinf(G[r]) && G[r] > 0.0) continue;
              pushBox3(m_problem.sampBox3, Fa[r], Fb[r], Fc[r], Fe[r], sc, tight, infty, G[r],
                       Fd[r]);
            }
          }
        } else {
          const std::size_t i0 = static_cast<std::size_t>(2 * k), i1 = i0 + 1;
          for (const ThirdOrderParams& prm : m_thirdOrderParams) {
            const value_type k0 = limitScale(prm.cid, k), k1 = limitScale(prm.cid, k + 1);
            const Vector &Fa0 = prm.Fa[i0], &Fa1 = prm.Fa[i1], &Fb0 = prm.Fb[i0], &Fb1 = prm.Fb[i1],
                         &Fc0 = prm.Fc[i0], &Fc1 = prm.Fc[i1], &Fe0 = prm.Fe[i0], &Fe1 = prm.Fe[i1],
                         &Fd0 = prm.Fd[i0], &Fd1 = prm.Fd[i1], &G0 = prm.G[i0], &G1 = prm.G[i1];
            for (Eigen::Index r = 0; r < G0.size(); ++r) {
              if (!std::isfinite(G0[r]) || !std::isfinite(G1[r])) {
                if ((std::isinf(G0[r]) && G0[r] < 0.0) || (std::isinf(G1[r]) && G1[r] < 0.0)) {
                  pushBox3(m_problem.sampBox3, 0.0, 0.0, 0.0, 0.0, 1.0, tight, infty, -infty, 0.0);
                  continue;
                }
                if (isInterior) continue;
                const std::size_t end = theta <= 0.0 ? i0 : i1;
                if (std::isinf(prm.G[end][r]) && prm.G[end][r] > 0.0) continue;
                pushBox3(m_problem.sampBox3, prm.Fa[end][r], prm.Fb[end][r], prm.Fc[end][r],
                         prm.Fe[end][r], theta <= 0.0 ? k0 : k1, tight, infty, prm.G[end][r],
                         prm.Fd[end][r]);
                continue;
              }
              const value_type fa = Fa0[r] + lam * (Fa1[r] - Fa0[r]);
              const value_type fb = Fb0[r] + lam * (Fb1[r] - Fb0[r]);
              const value_type fc = Fc0[r] + lam * (Fc1[r] - Fc0[r]);
              const value_type fe = Fe0[r] + lam * (Fe1[r] - Fe0[r]);
              const value_type refMag = std::max(
                  {std::abs(G0[r]), std::abs(G1[r]), std::abs(Fd0[r]), std::abs(Fd1[r]), 1.0});
              if (fa == 0.0 && fb == 0.0 && fc == 0.0 && fe == 0.0) {
                const value_type gInt = G0[r] + lam * (G1[r] - G0[r]);
                const value_type fdInt = Fd0[r] + lam * (Fd1[r] - Fd0[r]);
                if (fdInt <= gInt + vegam::detail::kRelativeZero * refMag) continue;
              }
              const value_type hi0 = tightenedHeadroom(k0, tight, G0[r], Fd0[r]);
              const value_type hi1 = tightenedHeadroom(k1, tight, G1[r], Fd1[r]);
              const value_type hi = hi0 + lam * (hi1 - hi0);
              m_problem.sampBox3.push_back(
                  {fa, fb, fc, fe, 0.0, hi, 0.0, safeInvScale(hi, refMag)});
            }
          }
        }
      }

      // Rigorous 2D polygon + 3rd-order pruning only on tiny problems (solved without Working-Set);
      // on larger problems Working-Set IPM skips inactive rows in O(m) without O(m^2) FM pairs.
      if (N <= 25) {
        value_type vUb = infty, aUbSmp = infty;
        if (!isInterior) {
          const Eigen::Index kk = theta <= 0.0 ? k : k + 1;
          if (std::isfinite(xUbKnot[kk])) vUb = std::sqrt(std::max<value_type>(xUbKnot[kk], 0.0));
          aUbSmp = aUb[kk];
        } else {
          value_type xUbS =
              (std::isfinite(smp.vMax) && smp.vMax > 0.0) ? (smp.vMax * smp.vMax) : infty;
          value_type aMinS = -infty, aMaxS = infty;
          tightenAndPruneBox2(m_problem.sampBox2, smp.box2Begin, m_problem.sampNorm2,
                              smp.norm2Begin, xUbS, -infty, infty, aMinS, aMaxS);
          if (std::isfinite(xUbS) && xUbS >= 0.0) vUb = std::sqrt(xUbS);
          if (std::isfinite(aMinS) && std::isfinite(aMaxS))
            aUbSmp = std::max(std::abs(aMinS), std::abs(aMaxS));
        }
        if (std::isfinite(vUb) && std::isfinite(aUbSmp)) {
          const value_type vUb3 = vUb * vUb * vUb;
          const value_type vA = vUb * aUbSmp;
          value_type jUb = infty;
          for (std::uint32_t r = smp.box3Begin; r < m_problem.sampBox3.size(); ++r) {
            const auto& b = m_problem.sampBox3[r];
            if (std::abs(b.a) > 0.0 && b.invHi > 0.0 && b.invLo > 0.0 && b.hi > 0.0 && b.lo > 0.0) {
              const value_type num = std::max(b.hi, b.lo) + std::abs(b.b) * vA +
                                     std::abs(b.c) * vUb3 + std::abs(b.e) * vUb;
              jUb = std::min(jUb, num / std::abs(b.a));
            }
          }
          for (std::uint32_t r = smp.norm3Begin; r < m_problem.sampNorm3.size(); ++r) {
            const auto& n = m_problem.sampNorm3[r];
            if (n.invR2 > 0.0) {
              const value_type n1 =
                  std::sqrt(n.p1[0] * n.p1[0] + n.p1[1] * n.p1[1] + n.p1[2] * n.p1[2]);
              const value_type n2 =
                  std::sqrt(n.p2[0] * n.p2[0] + n.p2[1] * n.p2[1] + n.p2[2] * n.p2[2]);
              const value_type n3 =
                  std::sqrt(n.p3[0] * n.p3[0] + n.p3[1] * n.p3[1] + n.p3[2] * n.p3[2]);
              if (n1 > 0.0)
                jUb = std::min(jUb, (1.0 / std::sqrt(n.invR2) + 3.0 * n2 * vA + n3 * vUb3) / n1);
            }
          }
          if (std::isfinite(jUb)) {
            std::uint32_t wr = smp.box3Begin;
            for (std::uint32_t r = smp.box3Begin; r < m_problem.sampBox3.size(); ++r) {
              auto row = m_problem.sampBox3[r];
              const value_type base = std::abs(row.a) * jUb + std::abs(row.b) * vA;
              const value_type maxPos = base + std::max<value_type>(row.c, 0.0) * vUb3 +
                                        std::max<value_type>(row.e, 0.0) * vUb;
              const value_type maxNeg = base + std::max<value_type>(-row.c, 0.0) * vUb3 +
                                        std::max<value_type>(-row.e, 0.0) * vUb;
              if (row.invHi > 0.0 && row.hi > 0.0 && maxPos < 0.85 * row.hi) row.invHi = 0.0;
              if (row.invLo > 0.0 && row.lo > 0.0 && maxNeg < 0.85 * row.lo) row.invLo = 0.0;
              if (row.invHi > 0.0 || row.invLo > 0.0) m_problem.sampBox3[wr++] = row;
            }
            m_problem.sampBox3.resize(wr);
          }
        }
      }

      smp.box2End = static_cast<std::uint32_t>(m_problem.sampBox2.size());
      smp.norm2End = static_cast<std::uint32_t>(m_problem.sampNorm2.size());
      smp.box3End = static_cast<std::uint32_t>(m_problem.sampBox3.size());
      smp.norm3End = static_cast<std::uint32_t>(m_problem.sampNorm3.size());
      m_problem.samples.push_back(smp);
    }
    if (carryWS) {
      m_retryWS.s2.resize(m_problem.sampBox2.size(), 0);
      m_retryWS.sn2.resize(m_problem.sampNorm2.size(), 0);
      m_retryWS.s3.resize(m_problem.sampBox3.size(), 0);
      m_retryWS.sn3.resize(m_problem.sampNorm3.size(), 0);
    }
  }
  m_problem.sampleBegin[static_cast<std::size_t>(N)] =
      static_cast<std::uint32_t>(m_problem.samples.size());
  if (!fastMode() && N > 1) {
    // Ratio-capped Bernstein degree-4 velocity hull: uses exact (w0, w1) on smooth segments
    // while capping the cross-endpoint weight ratio so C1/C3 never over-constrain a fast knot
    // next to a tight neighbor on coarse grids or across velocity limit steps.
    Vector wKnot = Vector::Zero(N + 1);
    for (Eigen::Index k = 0; k <= N; ++k)
      if (std::isfinite(m_vHi[k]) && m_vHi[k] > 0.0) wKnot[k] = 1.0 / m_vHi[k];
    m_problem.velW0.setZero(N);
    m_problem.velW1.setZero(N);
    constexpr value_type kMaxWeightRatio = 1.12;
    for (Eigen::Index k = 0; k < N; ++k) {
      value_type w0 = wKnot[k], w1 = wKnot[k + 1];
      if (w0 > 0.0 && w1 > 0.0) {
        w0 = std::min(w0, kMaxWeightRatio * w1);
        w1 = std::min(w1, kMaxWeightRatio * w0);
        m_problem.velW0[k] = w0;
        m_problem.velW1[k] = w1;
      }
    }

    // Dimensionless C^3 knot jerk-jump smoothness (Band-5 pseudo-Huber) + tiny quadratic
    // acceleration bulge penalty (path-unit and time-scale invariant): eliminates knot chatter
    // and inter-knot velocity bulges without distorting bang-bang durations.
    Vector wA = Vector::Zero(N + 1);
    for (Eigen::Index k = 0; k <= N; ++k) {
      const std::size_t uk = static_cast<std::size_t>(k);
      if (std::isfinite(m_aHi[k]) && m_aHi[k] > 0.0) wA[k] = std::max(wA[k], 1.0 / m_aHi[k]);
      if (std::isfinite(m_aLo[k]) && m_aLo[k] < 0.0) wA[k] = std::max(wA[k], -1.0 / m_aLo[k]);
      for (std::uint32_t r = m_problem.knotBox2Begin[uk]; r < m_problem.knotBox2End[uk]; ++r) {
        const auto& b = m_problem.knotBox2[r];
        const value_type aa = std::abs(b.a);
        if (b.invHi > 0.0 && b.hi > 0.0) wA[k] = std::max(wA[k], aa * b.invHi);
        if (b.invLo > 0.0 && b.lo > 0.0) wA[k] = std::max(wA[k], aa * b.invLo);
      }
      for (std::uint32_t r = m_problem.knotNorm2Begin[uk]; r < m_problem.knotNorm2End[uk]; ++r) {
        const auto& n = m_problem.knotNorm2[r];
        if (n.invR2 > 0.0) {
          const value_type n1 =
              std::sqrt(n.p1[0] * n.p1[0] + n.p1[1] * n.p1[1] + n.p1[2] * n.p1[2]);
          wA[k] = std::max(wA[k], n1 * std::sqrt(n.invR2));
        }
      }
    }
    m_problem.bulgeWeight.resize(N);
    m_problem.knotJumpScale.setZero(N + 1);
    const value_type invV = 1.0 / std::max<value_type>(m_vScale, 1e-12);
    const value_type tScale = (g[N] - g[0]) * invV;
    auto accumWJ = [&](std::uint32_t p, Eigen::Index kKnot) {
      const auto& smp = m_problem.samples[p];
      value_type& wj = m_problem.knotJumpScale[kKnot];
      for (std::uint32_t r = smp.box3Begin; r < smp.box3End; ++r) {
        const auto& b = m_problem.sampBox3[r];
        const value_type aa = std::abs(b.a);
        if (b.invHi > 0.0 && b.hi > 0.0) wj = std::max(wj, aa * b.invHi);
        if (b.invLo > 0.0 && b.lo > 0.0) wj = std::max(wj, aa * b.invLo);
      }
      for (std::uint32_t r = smp.norm3Begin; r < smp.norm3End; ++r) {
        const auto& n = m_problem.sampNorm3[r];
        if (n.invR2 > 0.0) {
          const value_type n1 =
              std::sqrt(n.p1[0] * n.p1[0] + n.p1[1] * n.p1[1] + n.p1[2] * n.p1[2]);
          wj = std::max(wj, n1 * std::sqrt(n.invR2));
        }
      }
    };
    for (Eigen::Index k = 0; k < N; ++k) {
      const std::size_t uk = static_cast<std::size_t>(k);
      const std::uint32_t sb = m_problem.sampleBegin[uk], se = m_problem.sampleBegin[uk + 1];
      if (sb < se) {
        if (k > 0) accumWJ(sb, k);
        if (k + 1 < N) accumWJ(se - 1, k + 1);
      }
      const value_type tIv = m_deltas[k] * invV;
      const value_type wAk = std::max(wA[k], wA[k + 1]);
      m_problem.bulgeWeight[k] = 5e-4 * tIv * wAk * wAk;
    }
    // The weight of 3e-4 is kept from the jerk-jump regularization of the earlier SLP solver. The
    // width of the quadratic part of the penalty grows with N.
    m_problem.knotJumpPenalty = 3e-4 * tScale;
    m_problem.knotJumpHuber = std::max<value_type>(2e-2, 5e-5 * static_cast<value_type>(N));
  } else {
    m_problem.velW0.resize(0);
    m_problem.velW1.resize(0);
    m_problem.bulgeWeight.resize(0);
    m_problem.knotJumpScale.resize(0);
    m_problem.knotJumpPenalty = 0.0;
  }
}

void Toppra3Core::refreshGenericInterior(const Vector* x, const Vector* a, bool sameGrid,
                                         const std::vector<char>* extraIvDirty) {
  bool anyGeneric2 = false;
  for (const auto& prm : m_params)
    if (prm.hasLinear() || prm.hasXbounds) {
      anyGeneric2 = true;
      break;
    }
  const bool anyGeneric3 = !m_thirdOrderParams.empty();
  if ((!anyGeneric2 && !anyGeneric3) || m_numInteriorSamples == 0) {
    m_genericInterior.clear();
    m_genericThirdInterior.clear();
    m_genericInteriorS.resize(0);
    m_genericInteriorIvBegin.clear();
    return;
  }

  const Eigen::Index N = m_N;
  const Vector& g = m_data.gridpoints;
  const std::size_t nInt = static_cast<std::size_t>(m_numInteriorSamples);
  std::vector<Eigen::Index> newIvBegin(static_cast<std::size_t>(N) + 1, 0);
  for (Eigen::Index k = 0; k < N; ++k) {
    Eigen::Index cnt = 0;
    for (Eigen::Index p = m_sampleBegin[static_cast<std::size_t>(k)];
         p < m_sampleBegin[static_cast<std::size_t>(k) + 1]; ++p)
      if (m_interiorOfSample[static_cast<std::size_t>(p)] >= 0) ++cnt;
    newIvBegin[static_cast<std::size_t>(k) + 1] = newIvBegin[static_cast<std::size_t>(k)] + cnt;
  }

  const bool have2 = !anyGeneric2 || !m_genericInterior.empty();
  const bool have3 = !anyGeneric3 || !m_genericThirdInterior.empty();
  const bool canInc = sameGrid && have2 && have3 &&
                      m_genericInteriorIvBegin.size() == static_cast<std::size_t>(N) + 1 &&
                      m_genericInteriorS.size() == m_genericInteriorIvBegin.back();

  Vector sNext(m_numInteriorSamples);
  std::vector<Eigen::Index> oldMap(nInt, -1);  // >= 0: reuse from old cache; -1: evaluate
  std::vector<Eigen::Index> dirtyNewIdx;
  for (Eigen::Index k = 0; k < N; ++k) {
    const std::size_t uk = static_cast<std::size_t>(k);
    const Eigen::Index nb0 = newIvBegin[uk], nb1 = newIvBegin[uk + 1];
    const bool ivDirty =
        !canInc || m_intervalSampleAdded[uk] ||
        (uk < m_violatedIntervals.size() && m_violatedIntervals[uk] != 0) ||
        (extraIvDirty && uk < extraIvDirty->size() && (*extraIvDirty)[uk]) ||
        (m_genericInteriorIvBegin[uk + 1] - m_genericInteriorIvBegin[uk] != nb1 - nb0);
    if (!ivDirty) {
      const Eigen::Index ob0 = m_genericInteriorIvBegin[uk];
      for (Eigen::Index off = 0; off < nb1 - nb0; ++off) {
        sNext[nb0 + off] = m_genericInteriorS[ob0 + off];
        oldMap[static_cast<std::size_t>(nb0 + off)] = ob0 + off;
      }
      continue;
    }
    const value_type D = m_deltas[k];
    value_type v0 = 0.0, v1 = 0.0, a0 = 0.0, a1 = 0.0, T = 0.0;
    bool okT = false;
    if (x && a) {
      v0 = std::sqrt(std::max<value_type>((*x)[k], 0.0));
      v1 = std::sqrt(std::max<value_type>((*x)[k + 1], 0.0));
      a0 = (*a)[k];
      a1 = (*a)[k + 1];
      T = vegam::detail::intervalDuration(D, v0, v1, a0, a1);
      okT = std::isfinite(T) && T > 0.0;
    }
    for (Eigen::Index p = m_sampleBegin[uk]; p < m_sampleBegin[uk + 1]; ++p) {
      const Eigen::Index intIdx = m_interiorOfSample[static_cast<std::size_t>(p)];
      if (intIdx < 0) continue;
      const auto& b = m_samples[static_cast<std::size_t>(p)];
      value_type pos = 0.0;
      if (okT) {
        pos = T * (b.sv0 * v0 + b.sv1 * v1) + T * T * (b.sa0 * a0 + b.sa1 * a1);
      } else if (k == 0) {
        pos = (m_freeA0 ? (b.theta * b.theta) : (b.theta * b.theta * b.theta)) * D;
      } else if (k == N - 1) {
        const value_type om = 1.0 - b.theta;
        pos = (1.0 - (m_freeAN ? (om * om) : (om * om * om))) * D;
      } else {
        pos = b.theta * D;
      }
      sNext[intIdx] = g[k] + vegam::detail::insideInterval(pos, D);
      dirtyNewIdx.push_back(intIdx);
    }
  }

  if (canInc && dirtyNewIdx.empty()) return;

  const std::size_t nDirty = dirtyNewIdx.size();
  Vector sDirty(static_cast<Eigen::Index>(nDirty));
  for (std::size_t d = 0; d < nDirty; ++d)
    sDirty[static_cast<Eigen::Index>(d)] = sNext[dirtyNewIdx[d]];

  const vegam::detail::PathDerivativeCache pathData(*m_path, sDirty);
  const vegam::detail::PathDerivativeCacheScope cacheScope(&pathData);

  if (anyGeneric2) {
    std::vector<GenericInteriorParam> prev2 = std::move(m_genericInterior);
    m_genericInterior.clear();
    Vectors aBuf, bBuf, cBuf, gBuf;
    Matrices FBuf;
    Bounds uBuf, xBuf;
    std::size_t prevSlot = 0;
    for (std::size_t idx = 0; idx < m_params.size(); ++idx) {
      const auto& prm = m_params[idx];
      if (!prm.hasLinear() && !prm.hasXbounds) continue;
      vegam::detail::computeRawParams(*m_constraints[prm.cid], *m_path, sDirty, aBuf, bBuf, cBuf,
                                      FBuf, gBuf, uBuf, xBuf);
      const GenericInteriorParam* oldP =
          (canInc && prevSlot < prev2.size()) ? &prev2[prevSlot] : nullptr;
      ++prevSlot;
      GenericInteriorParam gp;
      gp.paramIdx = idx;
      gp.constantF = prm.constantF;
      gp.hasLinear = prm.hasLinear();
      gp.hasXbounds = prm.hasXbounds;
      if (gp.hasXbounds) {
        if (xBuf.size() != nDirty)
          throw std::invalid_argument("Constraint " + std::to_string(prm.cid) +
                                      ": wrong number of interior velocity bounds.");
        gp.xbound.resize(nInt);
        if (oldP)
          for (std::size_t i = 0; i < nInt; ++i)
            if (oldMap[i] >= 0) gp.xbound[i] = oldP->xbound[static_cast<std::size_t>(oldMap[i])];
        for (std::size_t d = 0; d < nDirty; ++d)
          gp.xbound[static_cast<std::size_t>(dirtyNewIdx[d])] = xBuf[d];
      }
      if (gp.hasLinear) {
        const std::size_t nF = prm.constantF ? 1 : nDirty;
        if (aBuf.size() != nDirty || bBuf.size() != nDirty || cBuf.size() != nDirty ||
            FBuf.size() != nF || gBuf.size() != nF)
          throw std::invalid_argument("Constraint " + std::to_string(prm.cid) +
                                      ": wrong number of interior parameters.");
        gp.Fa.resize(nInt);
        gp.Fb.resize(nInt);
        gp.Fc.resize(nInt);
        gp.G.resize(nInt);
        if (oldP) {
          for (std::size_t i = 0; i < nInt; ++i) {
            if (oldMap[i] < 0) continue;
            const std::size_t oi = static_cast<std::size_t>(oldMap[i]);
            gp.Fa[i] = std::move(prev2[prevSlot - 1].Fa[oi]);
            gp.Fb[i] = std::move(prev2[prevSlot - 1].Fb[oi]);
            gp.Fc[i] = std::move(prev2[prevSlot - 1].Fc[oi]);
            gp.G[i] = std::move(prev2[prevSlot - 1].G[oi]);
          }
        }
        for (std::size_t d = 0; d < nDirty; ++d) {
          const std::size_t fk = prm.constantF ? 0 : d;
          if (!aBuf[d].allFinite() || !bBuf[d].allFinite() || !cBuf[d].allFinite() ||
              !FBuf[fk].allFinite() || gBuf[fk].hasNaN())
            throw std::invalid_argument("Constraint " + std::to_string(prm.cid) +
                                        ": interior parameter is not finite.");
          const std::size_t dst = static_cast<std::size_t>(dirtyNewIdx[d]);
          gp.Fa[dst].noalias() = FBuf[fk] * aBuf[d];
          gp.Fb[dst].noalias() = FBuf[fk] * bBuf[d];
          gp.Fc[dst].noalias() = FBuf[fk] * cBuf[d];
          gp.G[dst] = gBuf[fk];
        }
      }
      m_genericInterior.push_back(std::move(gp));
    }
  }
  if (anyGeneric3) {
    std::vector<GenericThirdInterior> prev3 = std::move(m_genericThirdInterior);
    m_genericThirdInterior.clear();
    const Vectors& qInt = pathData.eval(0);
    const Vectors& dqInt = pathData.eval(1);
    const Vectors& ddqInt = pathData.eval(2);
    const Vectors dddqInt = m_path->eval(sDirty, 3);
    for (std::size_t idx = 0; idx < m_thirdOrderParams.size(); ++idx) {
      const LinearConstraint& lc = *m_constraints[m_thirdOrderParams[idx].cid];
      GenericThirdInterior gt;
      gt.paramIdx = idx;
      gt.Fa.resize(nInt);
      gt.Fb.resize(nInt);
      gt.Fc.resize(nInt);
      gt.Fe.resize(nInt);
      gt.Fd.resize(nInt);
      gt.G.resize(nInt);
      if (canInc && idx < prev3.size()) {
        for (std::size_t i = 0; i < nInt; ++i) {
          if (oldMap[i] < 0) continue;
          const std::size_t oi = static_cast<std::size_t>(oldMap[i]);
          gt.Fa[i] = std::move(prev3[idx].Fa[oi]);
          gt.Fb[i] = std::move(prev3[idx].Fb[oi]);
          gt.Fc[i] = std::move(prev3[idx].Fc[oi]);
          gt.Fe[i] = std::move(prev3[idx].Fe[oi]);
          gt.Fd[i] = std::move(prev3[idx].Fd[oi]);
          gt.G[i] = std::move(prev3[idx].G[oi]);
        }
      }
      for (std::size_t d = 0; d < nDirty; ++d) {
        const std::size_t dst = static_cast<std::size_t>(dirtyNewIdx[d]);
        lc.computeThirdOrderParams(sDirty[static_cast<Eigen::Index>(d)], qInt[d], dqInt[d],
                                   ddqInt[d], dddqInt[d], gt.Fa[dst], gt.Fb[dst], gt.Fc[dst],
                                   gt.Fe[dst], gt.Fd[dst], gt.G[dst]);
        if (!gt.Fa[dst].allFinite() || !gt.Fb[dst].allFinite() || !gt.Fc[dst].allFinite() ||
            !gt.Fe[dst].allFinite() || !gt.Fd[dst].allFinite() || gt.G[dst].hasNaN())
          throw std::invalid_argument("Constraint " + std::to_string(m_thirdOrderParams[idx].cid) +
                                      ": interior third-order parameter is not finite.");
      }
      m_genericThirdInterior.push_back(std::move(gt));
    }
  }
  m_genericInteriorS = std::move(sNext);
  m_genericInteriorIvBegin = std::move(newIvBegin);
}

// Speed, path acceleration and path jerk that the limits allow at each gridpoint, each on its own,
// directly from the rows of m_problem.
void Toppra3Core::localCaps(Vector& v, Vector& aCap, Vector& jCap) const {
  const Eigen::Index N = m_N;
  const solver::QuinticProblem& prob = m_problem;
  v.setConstant(N + 1, infty);
  aCap.setConstant(N + 1, infty);
  jCap.setConstant(N + 1, infty);
  v[0] = 0.0;
  v[N] = 0.0;

  for (Eigen::Index k = 0; k <= N; ++k) {
    const std::size_t uk = static_cast<std::size_t>(k);
    if (k > 0 && k < N) {
      if (std::isfinite(prob.xHi[k]) && prob.xHi[k] > 0.0)
        v[k] = std::min(v[k], std::sqrt(prob.xHi[k]));
      v[k] = std::min(v[k], m_vHi[k]);
    }
    if (std::isfinite(prob.aHi[k]) && prob.aHi[k] > 0.0) aCap[k] = std::min(aCap[k], prob.aHi[k]);
    if (std::isfinite(prob.aLo[k]) && prob.aLo[k] < 0.0) aCap[k] = std::min(aCap[k], -prob.aLo[k]);
    for (std::uint32_t r = prob.knotBox2Begin[uk]; r < prob.knotBox2End[uk]; ++r) {
      const auto& b = prob.knotBox2[r];
      const value_type aa = std::abs(b.a);
      if (aa > 1e-15) {
        if (b.invHi > 0.0 && b.hi > 0.0) aCap[k] = std::min(aCap[k], b.hi / aa);
        if (b.invLo > 0.0 && b.lo > 0.0) aCap[k] = std::min(aCap[k], b.lo / aa);
      }
      if (k > 0 && k < N && std::abs(b.b) > 1e-15) {
        if (b.b > 0.0 && b.invHi > 0.0 && b.hi > 0.0) v[k] = std::min(v[k], std::sqrt(b.hi / b.b));
        if (b.b < 0.0 && b.invLo > 0.0 && b.lo > 0.0)
          v[k] = std::min(v[k], std::sqrt(b.lo / (-b.b)));
      }
    }
    for (std::uint32_t r = prob.knotNorm2Begin[uk]; r < prob.knotNorm2End[uk]; ++r) {
      const auto& n = prob.knotNorm2[r];
      if (!(n.invR2 > 0.0)) continue;
      const value_type R = 1.0 / std::sqrt(n.invR2);
      const value_type n1 = std::sqrt(n.p1[0] * n.p1[0] + n.p1[1] * n.p1[1] + n.p1[2] * n.p1[2]);
      if (n1 > 1e-15) aCap[k] = std::min(aCap[k], R / n1);
      if (k > 0 && k < N) {
        const value_type n2 = std::sqrt(n.p2[0] * n.p2[0] + n.p2[1] * n.p2[1] + n.p2[2] * n.p2[2]);
        if (n2 > 1e-15) v[k] = std::min(v[k], std::sqrt(R / n2));
      }
    }
  }

  for (Eigen::Index k = 0; k < N; ++k) {
    const std::size_t uk = static_cast<std::size_t>(k);
    for (std::uint32_t p = prob.sampleBegin[uk]; p < prob.sampleBegin[uk + 1]; ++p) {
      const auto& smp = prob.samples[p];
      if (std::isfinite(smp.vMax) && smp.vMax > 0.0) {
        if (k > 0 && smp.basis.theta <= 0.5) v[k] = std::min(v[k], smp.vMax);
        if (k + 1 < N && smp.basis.theta >= 0.5) v[k + 1] = std::min(v[k + 1], smp.vMax);
      }
      if (smp.basis.theta > 0.0 && smp.basis.theta < 1.0) continue;
      const Eigen::Index kn = smp.basis.theta <= 0.0 ? k : (k + 1);
      for (std::uint32_t r = smp.box3Begin; r < smp.box3End; ++r) {
        const auto& b = prob.sampBox3[r];
        const value_type aa = std::abs(b.a);
        if (aa > 1e-15) {
          if (b.invHi > 0.0 && b.hi > 0.0) jCap[kn] = std::min(jCap[kn], b.hi / aa);
          if (b.invLo > 0.0 && b.lo > 0.0) jCap[kn] = std::min(jCap[kn], b.lo / aa);
        }
        if (kn > 0 && kn < N && (std::isfinite(v[kn]) || std::isfinite(aCap[kn])) &&
            std::abs(b.c) > 1e-15) {
          if (b.c > 0.0 && b.invHi > 0.0 && b.hi > 0.0)
            v[kn] = std::min(v[kn], std::cbrt(b.hi / b.c));
          if (b.c < 0.0 && b.invLo > 0.0 && b.lo > 0.0)
            v[kn] = std::min(v[kn], std::cbrt(b.lo / (-b.c)));
        }
      }
      for (std::uint32_t r = smp.norm3Begin; r < smp.norm3End; ++r) {
        const auto& n = prob.sampNorm3[r];
        if (!(n.invR2 > 0.0)) continue;
        const value_type R = 1.0 / std::sqrt(n.invR2);
        const value_type n1 = std::sqrt(n.p1[0] * n.p1[0] + n.p1[1] * n.p1[1] + n.p1[2] * n.p1[2]);
        if (n1 > 1e-15) jCap[kn] = std::min(jCap[kn], R / n1);
        if (kn > 0 && kn < N && (std::isfinite(v[kn]) || std::isfinite(aCap[kn]))) {
          const value_type n3 =
              std::sqrt(n.p3[0] * n.p3[0] + n.p3[1] * n.p3[1] + n.p3[2] * n.p3[2]);
          if (n3 > 1e-15) v[kn] = std::min(v[kn], std::cbrt(R / n3));
        }
      }
    }
  }
  if (N >= 2) {
    aCap[0] = std::min(aCap[0], aCap[1]);
    aCap[N] = std::min(aCap[N], aCap[N - 1]);
  }
}

ReturnCode Toppra3Core::buildInitialGuess(Vector& x, Vector& a, bool& restFeasible) const {
  const Eigen::Index N = m_N;
  const Vector& g = m_data.gridpoints;
  const solver::QuinticProblem& prob = m_problem;

  // 1. Local speed, acceleration, and jerk caps.
  Vector v, aCap, jCap;
  localCaps(v, aCap, jCap);

  // 2. Forward & backward 2nd-order kinematic acceleration sweep (verifies path velocity is bounded).
  for (Eigen::Index k = 0; k < N; ++k) {
    const value_type ak = std::min(aCap[k], aCap[k + 1]);
    if (std::isfinite(ak) && ak > 0.0)
      v[k + 1] = std::min(v[k + 1], std::sqrt(v[k] * v[k] + 2.0 * ak * m_deltas[k]));
  }
  for (Eigen::Index k = N - 1; k >= 1; --k) {
    const value_type ak = std::min(aCap[k], aCap[k + 1]);
    if (std::isfinite(ak) && ak > 0.0)
      v[k] = std::min(v[k], std::sqrt(v[k + 1] * v[k + 1] + 2.0 * ak * m_deltas[k]));
  }

  // 3. Apply constant-jerk S-curve endpoint speed caps for a tighter third-order initial profile
  //    (and to bound velocity on jerk-only problems before the finiteness check below).
  for (Eigen::Index k = 0; k < N; ++k) {
    const value_type jk = std::min(jCap[k], jCap[k + 1]);
    if (std::isfinite(jk) && jk > 0.0 && !m_freeA0)
      v[k + 1] = std::min(v[k + 1], std::cbrt(4.5 * jk) * std::pow(g[k + 1] - g[0], 2.0 / 3.0));
  }
  for (Eigen::Index k = N - 1; k >= 1; --k) {
    const value_type jk = std::min(jCap[k], jCap[k + 1]);
    if (std::isfinite(jk) && jk > 0.0 && !m_freeAN)
      v[k] = std::min(v[k], std::cbrt(4.5 * jk) * std::pow(g[N] - g[k], 2.0 / 3.0));
  }

  for (Eigen::Index k = 1; k < N; ++k) {
    if (std::isfinite(v[k]) && v[k] > 0.0) continue;
    if (!dynamic_cast<const PiecewisePolyPath*>(m_path.get()) &&
        std::all_of(m_dq.begin(), m_dq.end(), [](const Vector& dq) { return dq.isZero(0); }))
      throw std::invalid_argument(
          "The custom path has zero first derivative at every gridpoint. If it holds one "
          "configuration over the entire interval, set is_constant = True in Python or "
          "override isConstant() to return true in C++. Otherwise, check the path derivatives "
          "and refine the grid to capture the motion.");
    if (!std::isfinite(v[k])) {
      if (!m_thirdOrderParams.empty() || (torqueCurve() && torqueCurve()->hasRate())) {
        v[k] = m_vScale;
      } else {
        std::ostringstream oss;
        oss << "No constraint bounds the path velocity at s = " << g[k] << " (gridpoint " << k
            << "): the fastest motion there is infinitely fast. Add a velocity or an acceleration "
               "limit on a joint that moves there.";
        throw std::invalid_argument(oss.str());
      }
    }
  }

  const value_type vFloor = std::max<value_type>(1e-5 * m_vScale, 1e-12);
  for (Eigen::Index k = 1; k < N; ++k) v[k] = std::max(v[k], vFloor);

  const Eigen::Index skipEnd = std::min<Eigen::Index>(m_endpointRefinement + 1, N / 4);
  Vector vSm = v;
  for (int pass = 0; pass < 2; ++pass) {
    for (Eigen::Index k = 1; k < N; ++k) {
      if ((k <= skipEnd && !m_freeA0) || (k >= N - skipEnd && !m_freeAN)) continue;
      const value_type hL = m_deltas[k - 1], hR = m_deltas[k];
      const value_type avg = (hR * v[k - 1] + hL * v[k + 1]) / (hL + hR);
      vSm[k] = std::min(v[k], 0.5 * (v[k] + avg));
    }
    v.swap(vSm);
  }
  // Clamp a_k to strictly satisfy P1 > 0, P2 > 0, disc > 0 on every interval and a bounds.
  auto sanitizeProfile = [&]() {
    v[0] = 0.0;
    v[N] = 0.0;
    x = v.cwiseAbs2();
    a = estimatePathAccelerations(g, x);
    if (!m_freeA0) {
      a[0] = 0.0;
      if (N >= 2) {
        const value_type aS1 = (2.0 / 3.0) * x[1] / m_deltas[0];
        a[1] = std::min(aS1, std::isfinite(aCap[1]) ? 0.9 * aCap[1] : aS1);
      }
    } else {
      a[0] = std::max<value_type>(std::abs(a[0]), 0.35 * x[1] / m_deltas[0]);
      if (std::isfinite(aCap[0])) a[0] = std::min(a[0], 0.9 * aCap[0]);
    }
    if (!m_freeAN) {
      a[N] = 0.0;
      if (N >= 2) {
        const value_type aSN1 = (2.0 / 3.0) * x[N - 1] / m_deltas[N - 1];
        a[N - 1] = -std::min(aSN1, std::isfinite(aCap[N - 1]) ? 0.9 * aCap[N - 1] : aSN1);
      }
    } else {
      a[N] = -std::max<value_type>(std::abs(a[N]), 0.35 * x[N - 1] / m_deltas[N - 1]);
      if (std::isfinite(aCap[N])) a[N] = std::max(a[N], -0.9 * aCap[N]);
    }
    if (N >= 6) {
      Vector aSm = a;
      for (int pass = 0; pass < 2; ++pass) {
        for (Eigen::Index k = 2; k <= N - 2; ++k) {
          if ((k <= skipEnd && !m_freeA0) || (k >= N - skipEnd && !m_freeAN)) continue;
          aSm[k] = 0.25 * a[k - 1] + 0.5 * a[k] + 0.25 * a[k + 1];
        }
        a.swap(aSm);
      }
    }
    for (Eigen::Index k = 0; k <= N; ++k) {
      if (!prob.freeA[static_cast<std::size_t>(k)]) {
        a[k] = 0.0;
        continue;
      }
      if (std::isfinite(m_aLo[k]) && m_aLo[k] < 0.0 && a[k] < 0.8 * m_aLo[k]) a[k] = 0.8 * m_aLo[k];
      if (std::isfinite(m_aHi[k]) && m_aHi[k] > 0.0 && a[k] > 0.8 * m_aHi[k]) a[k] = 0.8 * m_aHi[k];
    }
    clampIntervalAccelerations(m_deltas, v, &prob.freeA, a, 6);
  };

  sanitizeProfile();

  // Local per-interval damping only on small grids (large grids N >= 100 use coarse-to-fine MG).
  Vector ivGamma(N);
  value_type gamma = m_ipm.computeMaxFeasibleScale(m_problem, x, a, restFeasible, &ivGamma);
  value_type bestFeasF = (restFeasible && std::isfinite(gamma) && gamma > 0.0)
                             ? (duration(x, a) / std::min<value_type>(gamma, 1.0))
                             : infty;
  const int maxDampPasses = (N >= 100) ? 0 : 3;
  for (int pass = 0;
       pass < maxDampPasses && restFeasible && std::isfinite(gamma) && gamma > 0.0 && gamma < 0.85;
       ++pass) {
    Vector vMul = Vector::Ones(N + 1);
    bool modified = false;
    const value_type thresh = std::min<value_type>(0.95, gamma + 0.25);
    for (Eigen::Index k = 0; k < N; ++k) {
      if (!(ivGamma[k] < thresh)) continue;
      const value_type fac = std::max<value_type>(0.94 * ivGamma[k], 0.35);
      if (k >= 1) vMul[k] = std::min(vMul[k], fac);
      if (k + 1 < N) vMul[k + 1] = std::min(vMul[k + 1], fac);
      modified = true;
    }
    if (!modified) break;
    Vector xTry(N + 1);
    xTry[0] = 0.0;
    xTry[N] = 0.0;
    for (Eigen::Index k = 1; k < N; ++k) {
      const value_type vk = std::max(vFloor, v[k] * vMul[k]);
      xTry[k] = vk * vk;
    }
    Vector xSm = xTry;
    for (int sm = 0; sm < 3; ++sm) {
      for (Eigen::Index k = 1; k < N; ++k) {
        if ((k <= skipEnd && !m_freeA0) || (k >= N - skipEnd && !m_freeAN)) continue;
        const value_type hL = m_deltas[k - 1], hR = m_deltas[k];
        const value_type lin = (hR * xTry[k - 1] + hL * xTry[k + 1]) / (hL + hR);
        xSm[k] = std::min(xTry[k], 0.5 * (xTry[k] + lin));
      }
      xTry.swap(xSm);
    }
    Vector vTry(N + 1);
    vTry[0] = 0.0;
    vTry[N] = 0.0;
    for (Eigen::Index k = 1; k < N; ++k)
      vTry[k] = std::max(vFloor, std::sqrt(std::max<value_type>(xTry[k], 0.0)));
    // Propagate acceleration smoothness across neighbors so damped knots stay consistent.
    for (Eigen::Index k = 0; k < N; ++k) {
      const value_type ak = std::min(aCap[k], aCap[k + 1]);
      if (std::isfinite(ak) && ak > 0.0)
        vTry[k + 1] = std::min(vTry[k + 1], std::sqrt(vTry[k] * vTry[k] + 2.0 * ak * m_deltas[k]));
    }
    for (Eigen::Index k = N - 1; k >= 1; --k) {
      const value_type ak = std::min(aCap[k], aCap[k + 1]);
      if (std::isfinite(ak) && ak > 0.0)
        vTry[k] = std::min(vTry[k], std::sqrt(vTry[k + 1] * vTry[k + 1] + 2.0 * ak * m_deltas[k]));
    }
    Vector xPrev = x, aPrev = a, vPrev = v;
    v.swap(vTry);
    sanitizeProfile();
    bool rfTry = true;
    Vector ivTry(N);
    const value_type gTry = m_ipm.computeMaxFeasibleScale(m_problem, x, a, rfTry, &ivTry);
    const value_type feasTry = (rfTry && std::isfinite(gTry) && gTry > 0.0)
                                   ? (duration(x, a) / std::min<value_type>(gTry, 1.0))
                                   : infty;
    if (feasTry < 0.98 * bestFeasF) {
      bestFeasF = feasTry;
      gamma = gTry;
      restFeasible = rfTry;
      ivGamma.swap(ivTry);
    } else {
      v.swap(vPrev);
      x.swap(xPrev);
      a.swap(aPrev);
      break;
    }
  }

  // Exact 1-step time scaling projection: (x -> g^2 x, a -> g^2 a).
  // Also scale down when !restFeasible so all upper velocity/accel/jerk limits start feasible
  // before Phase-I resolves the few zero/negative-headroom rows.
  if (std::isfinite(gamma) && gamma > 0.0 && (restFeasible || gamma < 1.0)) {
    // Stay 6% below the limits: the interior-point method must start strictly inside them.
    const value_type gSafe = 0.94 * std::min<value_type>(gamma, 1.0);
    const value_type g2 = gSafe * gSafe;
    x *= g2;
    a *= g2;
  }
  return ReturnCode::OK;
}

namespace {
bool projectFeasibleWithLocalNotch(const solver::QuinticIPM& ipm,
                                   const solver::QuinticProblem& prob, Vector& x, Vector& a,
                                   value_type safety, value_type notchBelow, value_type minGamma,
                                   value_type minLocGamma, value_type minGain, bool& restFeasible,
                                   value_type& gEffOut) {
  auto totalDur = [&](const Vector& xx, const Vector& aa) {
    value_type tot = 0.0;
    for (Eigen::Index k = 0; k < prob.N; ++k) {
      const value_type T = vegam::detail::intervalDuration(
          prob.deltas[k], std::sqrt(std::max<value_type>(xx[k], 0.0)),
          std::sqrt(std::max<value_type>(xx[k + 1], 0.0)), aa[k], aa[k + 1]);
      if (!std::isfinite(T) || !(T > 0.0)) return infty;
      tot += T;
    }
    return tot;
  };
  Vector ivG;
  const value_type gamma = ipm.computeMaxFeasibleScale(prob, x, a, restFeasible, &ivG);
  if (!restFeasible || !std::isfinite(gamma) || !(gamma > minGamma)) return false;
  const value_type gSafe = safety * std::min<value_type>(gamma, 1.0);
  if (gamma < notchBelow) {
    const Eigen::Index N = prob.N;
    Vector gKnot = Vector::Ones(N + 1);
    for (Eigen::Index k = 0; k < N; ++k) {
      if (ivG[k] < 1.0) {
        gKnot[k] = std::min(gKnot[k], ivG[k]);
        gKnot[k + 1] = std::min(gKnot[k + 1], ivG[k]);
      }
    }
    constexpr value_type kMaxSlope = 0.05;
    for (Eigen::Index k = 1; k <= N; ++k) gKnot[k] = std::min(gKnot[k], gKnot[k - 1] + kMaxSlope);
    for (Eigen::Index k = N - 1; k >= 0; --k)
      gKnot[k] = std::min(gKnot[k], gKnot[k + 1] + kMaxSlope);
    Vector xLoc = x, aLoc = a;
    for (Eigen::Index k = 0; k <= N; ++k) {
      const value_type g2 = gKnot[k] * gKnot[k];
      xLoc[k] *= g2;
      aLoc[k] *= g2;
    }
    bool rfLoc = true;
    const value_type gLoc = ipm.computeMaxFeasibleScale(prob, xLoc, aLoc, rfLoc);
    if (rfLoc && std::isfinite(gLoc) && gLoc > minLocGamma) {
      const value_type gsLoc = safety * std::min<value_type>(gLoc, 1.0);
      xLoc *= gsLoc * gsLoc;
      aLoc *= gsLoc * gsLoc;
      const value_type fOrig = totalDur(x, a), fLoc = totalDur(xLoc, aLoc);
      if (fLoc < minGain * (fOrig / gSafe)) {
        x.swap(xLoc);
        a.swap(aLoc);
        gEffOut = fOrig / fLoc;
        return true;
      }
    }
  }
  const value_type g2 = gSafe * gSafe;
  x *= g2;
  a *= g2;
  gEffOut = gamma;
  return true;
}
}  // namespace

bool Toppra3Core::coarseWarmStart(Vector& x, Vector& a, bool& restFeasible, value_type& gFineOut) {
  gFineOut = 0.0;
  const Eigen::Index N = m_N;
  if (N < 100 || !restFeasible || m_options.max_iterations <= 2) return false;
  const Vector& g = m_data.gridpoints;
  const solver::QuinticProblem& fine = m_problem;

  // 1. Select coarse knots (adaptive stride capped to preserve accuracy on large grids), which
  // leaves 128 to 160 intervals, plus limit steps, on grids of 512 to 1536.
  const Eigen::Index stride = std::clamp<Eigen::Index>(N / 128, 4, 12);
  std::vector<Eigen::Index> idx;
  idx.reserve(static_cast<std::size_t>(N / stride + 16));
  idx.push_back(0);
  for (Eigen::Index k = 1; k < N; ++k) {
    const bool isStep = m_limitSteps && m_limitSteps->stepsAt(k);
    if (isStep || (k - idx.back() >= stride && N - k >= 2)) idx.push_back(k);
  }
  idx.push_back(N);
  const Eigen::Index Nc = static_cast<Eigen::Index>(idx.size()) - 1;
  if (Nc < 8 || Nc * 2 >= N) return false;

  // 2. Assemble coarse QuinticProblem directly from m_problem (no robot/curve callbacks).
  solver::QuinticProblem& cp = m_coarseProb;
  cp.N = Nc;
  cp.pathLength = fine.pathLength;
  cp.vScale = fine.vScale;
  cp.deltas.resize(Nc);
  cp.xLo.resize(Nc + 1);
  cp.xHi.resize(Nc + 1);
  cp.aLo.resize(Nc + 1);
  cp.aHi.resize(Nc + 1);
  cp.freeX.resize(static_cast<std::size_t>(Nc) + 1);
  cp.freeA.resize(static_cast<std::size_t>(Nc) + 1);
  cp.knotBox2Begin.resize(static_cast<std::size_t>(Nc) + 1);
  cp.knotBox2End.resize(static_cast<std::size_t>(Nc) + 1);
  cp.knotNorm2Begin.resize(static_cast<std::size_t>(Nc) + 1);
  cp.knotNorm2End.resize(static_cast<std::size_t>(Nc) + 1);
  cp.sampleBegin.resize(static_cast<std::size_t>(Nc) + 1);
  cp.velW0.resize(0);
  cp.velW1.resize(0);
  cp.bulgeWeight.resize(0);
  cp.knotJumpScale.resize(0);
  cp.knotJumpPenalty = 0.0;
  cp.clearPools();

  for (Eigen::Index c = 0; c <= Nc; ++c) {
    const std::size_t uc = static_cast<std::size_t>(c);
    const Eigen::Index kf = idx[uc];
    const std::size_t ukf = static_cast<std::size_t>(kf);
    cp.xLo[c] = fine.xLo[kf];
    cp.xHi[c] = fine.xHi[kf];
    cp.aLo[c] = fine.aLo[kf];
    cp.aHi[c] = fine.aHi[kf];
    cp.freeX[uc] = fine.freeX[ukf];
    cp.freeA[uc] = fine.freeA[ukf];
    cp.knotBox2Begin[uc] = static_cast<std::uint32_t>(cp.knotBox2.size());
    cp.knotBox2.insert(cp.knotBox2.end(), fine.knotBox2.begin() + fine.knotBox2Begin[ukf],
                       fine.knotBox2.begin() + fine.knotBox2End[ukf]);
    cp.knotBox2End[uc] = static_cast<std::uint32_t>(cp.knotBox2.size());
    cp.knotNorm2Begin[uc] = static_cast<std::uint32_t>(cp.knotNorm2.size());
    cp.knotNorm2.insert(cp.knotNorm2.end(), fine.knotNorm2.begin() + fine.knotNorm2Begin[ukf],
                        fine.knotNorm2.begin() + fine.knotNorm2End[ukf]);
    cp.knotNorm2End[uc] = static_cast<std::uint32_t>(cp.knotNorm2.size());
  }

  static const solver::QuinticBasis kB0 = solver::QuinticBasis::make(0.0);
  static const solver::QuinticBasis kBM = solver::QuinticBasis::make(0.5);
  static const solver::QuinticBasis kB1 = solver::QuinticBasis::make(1.0);
  for (Eigen::Index c = 0; c < Nc; ++c) {
    const std::size_t uc = static_cast<std::size_t>(c);
    const Eigen::Index kA = idx[uc], kB = idx[uc + 1];
    cp.deltas[c] = g[kB] - g[kA];
    cp.sampleBegin[uc] = static_cast<std::uint32_t>(cp.samples.size());

    auto copySmpEnd = [&](Eigen::Index kf, bool atEnd, const solver::QuinticBasis& basis) {
      const std::size_t ukf = static_cast<std::size_t>(kf);
      const std::uint32_t sb = fine.sampleBegin[ukf], se = fine.sampleBegin[ukf + 1];
      if (sb >= se) return;
      const solver::FlatSample& src = fine.samples[atEnd ? (se - 1) : sb];
      solver::FlatSample dst;
      dst.basis = basis;
      dst.box2Begin = dst.box2End = static_cast<std::uint32_t>(cp.sampBox2.size());
      dst.norm2Begin = dst.norm2End = static_cast<std::uint32_t>(cp.sampNorm2.size());
      dst.box3Begin = static_cast<std::uint32_t>(cp.sampBox3.size());
      cp.sampBox3.insert(cp.sampBox3.end(), fine.sampBox3.begin() + src.box3Begin,
                         fine.sampBox3.begin() + src.box3End);
      dst.box3End = static_cast<std::uint32_t>(cp.sampBox3.size());
      dst.norm3Begin = static_cast<std::uint32_t>(cp.sampNorm3.size());
      cp.sampNorm3.insert(cp.sampNorm3.end(), fine.sampNorm3.begin() + src.norm3Begin,
                          fine.sampNorm3.begin() + src.norm3End);
      dst.norm3End = static_cast<std::uint32_t>(cp.sampNorm3.size());
      if (dst.box3Begin < dst.box3End || dst.norm3Begin < dst.norm3End) cp.samples.push_back(dst);
    };

    copySmpEnd(kA, false, kB0);
    // Midpoint sample: aggregate velocity bounds across [kA, kB] + 2nd/3rd-order at kMid.
    {
      const Eigen::Index kMid = (kA + kB) / 2;
      const std::size_t uMid = static_cast<std::size_t>(kMid);
      solver::FlatSample dst;
      dst.basis = kBM;
      for (Eigen::Index k = kA + 1; k < kB; ++k)
        if (std::isfinite(fine.xHi[k]) && fine.xHi[k] > 0.0)
          dst.vMax = std::min(dst.vMax, std::sqrt(fine.xHi[k]));
      for (Eigen::Index k = kA; k < kB; ++k) {
        const std::size_t uk = static_cast<std::size_t>(k);
        for (std::uint32_t p = fine.sampleBegin[uk]; p < fine.sampleBegin[uk + 1]; ++p) {
          dst.vMin = std::max(dst.vMin, fine.samples[p].vMin);
          dst.vMax = std::min(dst.vMax, fine.samples[p].vMax);
        }
      }
      dst.box2Begin = static_cast<std::uint32_t>(cp.sampBox2.size());
      cp.sampBox2.insert(cp.sampBox2.end(), fine.knotBox2.begin() + fine.knotBox2Begin[uMid],
                         fine.knotBox2.begin() + fine.knotBox2End[uMid]);
      dst.box2End = static_cast<std::uint32_t>(cp.sampBox2.size());
      dst.norm2Begin = static_cast<std::uint32_t>(cp.sampNorm2.size());
      cp.sampNorm2.insert(cp.sampNorm2.end(), fine.knotNorm2.begin() + fine.knotNorm2Begin[uMid],
                          fine.knotNorm2.begin() + fine.knotNorm2End[uMid]);
      dst.norm2End = static_cast<std::uint32_t>(cp.sampNorm2.size());
      dst.box3Begin = static_cast<std::uint32_t>(cp.sampBox3.size());
      dst.norm3Begin = static_cast<std::uint32_t>(cp.sampNorm3.size());
      if (kMid < N) {
        const std::uint32_t sb = fine.sampleBegin[uMid], se = fine.sampleBegin[uMid + 1];
        if (sb < se) {
          const solver::FlatSample& src = fine.samples[sb];
          cp.sampBox3.insert(cp.sampBox3.end(), fine.sampBox3.begin() + src.box3Begin,
                             fine.sampBox3.begin() + src.box3End);
          cp.sampNorm3.insert(cp.sampNorm3.end(), fine.sampNorm3.begin() + src.norm3Begin,
                              fine.sampNorm3.begin() + src.norm3End);
        }
      }
      dst.box3End = static_cast<std::uint32_t>(cp.sampBox3.size());
      dst.norm3End = static_cast<std::uint32_t>(cp.sampNorm3.size());
      cp.samples.push_back(dst);
    }
    copySmpEnd(kB - 1, true, kB1);
  }
  cp.sampleBegin[static_cast<std::size_t>(Nc)] = static_cast<std::uint32_t>(cp.samples.size());

  // 3. Seed coarse (xC, aC) from fine x (re-normalized so one bad fine endpoint never crushes xC).
  Vector gC(Nc + 1), xC(Nc + 1), aC(Nc + 1);
  value_type xMaxC = 0.0;
  for (Eigen::Index c = 0; c <= Nc; ++c) {
    const Eigen::Index kf = idx[static_cast<std::size_t>(c)];
    gC[c] = g[kf];
    xC[c] = x[kf];
    xMaxC = std::max(xMaxC, xC[c]);
  }
  const value_type xScaleUp = (xMaxC > 0.0 && xMaxC < 0.25 * m_vScale * m_vScale)
                                  ? (0.25 * m_vScale * m_vScale / xMaxC)
                                  : 1.0;
  if (xScaleUp > 1.0) xC *= xScaleUp;
  aC = estimatePathAccelerations(gC, xC);
  if (!m_freeA0) aC[0] = 0.0;
  if (!m_freeAN) aC[Nc] = 0.0;
  Vector vC = xC.cwiseMax(0.0).cwiseSqrt();
  clampIntervalAccelerations(cp.deltas, vC, &cp.freeA, aC, 6);
  bool rfC = true;
  const value_type gScaleC = m_coarseIpm.computeMaxFeasibleScale(cp, xC, aC, rfC);
  if (!rfC || !std::isfinite(gScaleC) || !(gScaleC > 0.0)) return false;
  if (gScaleC < 1.0) {
    const value_type gs = 0.94 * gScaleC;
    xC *= gs * gs;
    aC *= gs * gs;
  }

  solver::QuinticIPM::Options cOpts;
  cOpts.max_iterations = fastMode() ? 28 : 35;
  cOpts.tolerance = fastMode() ? 3e-2 : 1.5e-2;
  cOpts.warm_start = false;
  const auto cStatus = m_coarseIpm.solve(cp, xC, aC, cOpts);
  if (cStatus != solver::QuinticIPM::Status::Optimal &&
      !(cStatus == solver::QuinticIPM::Status::MaxIterations && m_coarseIpm.finalGap() < 0.10))
    return false;

  // 4. Exact C^2 QuinticSpline prolongation from coarse knots to fine knots.
  Vector xTry(N + 1), aTry(N + 1);
  for (Eigen::Index c = 0; c <= Nc; ++c) {
    const Eigen::Index kf = idx[static_cast<std::size_t>(c)];
    xTry[kf] = xC[c];
    aTry[kf] = aC[c];
  }
  for (Eigen::Index c = 0; c < Nc; ++c) {
    const Eigen::Index kA = idx[static_cast<std::size_t>(c)],
                       kB = idx[static_cast<std::size_t>(c + 1)];
    if (kB <= kA + 1) continue;
    const value_type D = g[kB] - g[kA];
    const value_type v0 = std::sqrt(std::max<value_type>(xC[c], 0.0));
    const value_type v1 = std::sqrt(std::max<value_type>(xC[c + 1], 0.0));
    const value_type a0 = aC[c], a1 = aC[c + 1];
    const value_type T = vegam::detail::intervalDuration(D, v0, v1, a0, a1);
    if (!std::isfinite(T) || !(T > 0.0)) return false;
    const value_type dv = (v1 - v0) / T;
    for (Eigen::Index k = kA + 1; k < kB; ++k) {
      const value_type uTarget = g[k] - g[kA];
      value_type th = std::clamp<value_type>(uTarget / D, 0.02, 0.98);
      for (int nt = 0; nt < 4; ++nt) {
        const auto b = solver::QuinticBasis::make(th);
        const value_type sVal = T * (b.sv0 * v0 + b.sv1 * v1) + T * T * (b.sa0 * a0 + b.sa1 * a1);
        const value_type sd = b.h00 * v0 + b.h01 * v1 + T * (b.h10 * a0 + b.h11 * a1);
        if (!(sd > 1e-12)) break;
        th = std::clamp<value_type>(th - (sVal - uTarget) / (T * sd), 1e-6, 1.0 - 1e-6);
      }
      const auto b = solver::QuinticBasis::make(th);
      const value_type sd = b.h00 * v0 + b.h01 * v1 + T * (b.h10 * a0 + b.h11 * a1);
      const value_type sdd = b.cd * dv + b.cb0 * a0 + b.cb1 * a1;
      if (!std::isfinite(sd) || !(sd > 0.0) || !std::isfinite(sdd)) return false;
      xTry[k] = sd * sd;
      aTry[k] = sdd;
    }
  }

  // 5. Project prolonged profile strictly inside fine m_problem (local notch if 1-2 bad intervals).
  bool rfFine = true;
  value_type gFine = 0.0;
  if (!projectFeasibleWithLocalNotch(m_ipm, fine, xTry, aTry, 0.95, 0.92, 0.25, 0.30, 0.98, rfFine,
                                     gFine))
    return false;
  const value_type fOld = duration(x, a), fNew = duration(xTry, aTry);
  if (!(fNew < 0.95 * fOld)) return false;
  x.swap(xTry);
  a.swap(aTry);
  gFineOut = gFine;
  return true;
}

ReturnCode Toppra3Core::seedFromSecondOrder(Vector& x, Vector& a) {
  m_seedExcludedStart = false;
  auto savedParams = std::move(m_params);
  auto savedHasStaticPart = m_hasStaticPart;
  struct Guard {
    Toppra3Core* self;
    bool prev;
    decltype(savedParams)* saved;
    std::vector<char>* savedStatic;
    ~Guard() {
      self->m_computingFeasibleSets = prev;
      self->m_params = std::move(*saved);
      self->m_hasStaticPart = std::move(*savedStatic);
      self->m_data.controllable_sets.resize(0, 0);
    }
  } guard{this, m_computingFeasibleSets, &savedParams, &savedHasStaticPart};
  m_computingFeasibleSets = true;
  evaluateSecondOrderConstraints();
  const Eigen::Index N1 = m_data.gridpoints.size();
  m_stageRowOffset.assign(static_cast<std::size_t>(N1), 0);
  m_stageNbRows.assign(static_cast<std::size_t>(N1), 0);
  m_stageCoeffInfeasible.assign(static_cast<std::size_t>(N1), 0);
  m_stageInfeasible.assign(static_cast<std::size_t>(N1), 0);
  m_stageRestFeasible.assign(static_cast<std::size_t>(N1), 0);
  m_stageDirty.assign(static_cast<std::size_t>(N1), 1);
  m_stagesCompiled = false;
  m_xBounds.assign(static_cast<std::size_t>(N1), Bound(0, infty));
  m_uBounds.assign(static_cast<std::size_t>(N1), Bound(-infty, infty));
  estimateVelocityScale();
  const ReturnCode rc = solveSecondOrder();
  if (rc != ReturnCode::OK) {
    if (rc == ReturnCode::ERR_FAIL_FORWARD_PASS && isMoving(m_start) &&
        m_data.controllable_sets.rows() == m_N + 1 &&
        startX() > m_data.controllable_sets(0, 1) * (1 + 1e-9))
      m_seedExcludedStart = true;
    return rc;
  }
  x = m_data.path_velocities_squared;
  const value_type xFloor = std::max<value_type>(1e-10 * m_xScale, 1e-24);
  for (Eigen::Index k = 1; k < m_N; ++k) x[k] = std::max(x[k], xFloor);
  x[0] = startX();
  x[m_N] = endX();
  a = estimatePathAccelerations(m_data.gridpoints, x);
  if (const auto given = fixedEndAcceleration(0))
    a[0] = *given;
  else
    a[0] = std::max<value_type>(a[0], 0.25 * x[1] / m_deltas[0]);
  if (const auto given = fixedEndAcceleration(1))
    a[m_N] = *given;
  else
    a[m_N] = std::min<value_type>(a[m_N], -0.25 * x[m_N - 1] / m_deltas[m_N - 1]);
  // Sanitize accelerations so QuinticSpline interval kinematics (disc > 0, P1 > 0, P2 > 0) hold
  // strictly on every interval before Phase-I starts.
  Vector vSeed = x.cwiseMax(0.0).cwiseSqrt();
  clampIntervalAccelerations(m_deltas, vSeed, nullptr, a, 10);
  return ReturnCode::OK;
}

// Changes the velocity profile next to an end to what the jerk limits allow from the velocity and
// acceleration there.
void Toppra3Core::sweepFromEnd(int end, const Vector& aCap, const Vector& jCap, Vector& x) const {
  const std::optional<value_type> given = fixedEndAcceleration(end);
  if (!given) return;
  const Eigen::Index N = m_N;
  const Vector& g = m_data.gridpoints;
  const Eigen::Index e = end == 0 ? 0 : N, dir = end == 0 ? 1 : -1;
  for (const value_type sign : {1.0, -1.0}) {  // fastest rise of the velocity, then fastest drop
    value_type v = std::sqrt(x[e]), acc = static_cast<value_type>(dir) * *given;
    for (Eigen::Index k = e; k + dir > 0 && k + dir < N; k += dir) {
      const Eigen::Index next = k + dir;
      const value_type h = std::abs(g[next] - g[k]), jerk = sign * std::min(jCap[k], jCap[next]),
                       bound = std::min(aCap[k], aCap[next]);
      if (!std::isfinite(jerk) || jerk == 0) break;
      // No motion: it stops in spite of the largest jerk.
      if (sign > 0 && acc < 0 && acc * acc >= 2 * jerk * v) return;
      // The time to advance by h, by bisection: s(t) grows until the velocity falls to zero.
      auto position = [&](value_type t) { return ((jerk / 6 * t + 0.5 * acc) * t + v) * t; };
      value_type hi = 0;
      if (sign < 0) {
        hi = (acc + std::sqrt(std::max(acc * acc - 2 * jerk * v, 0.0))) / -jerk;
        if (!(position(hi) > h)) {
          v = 0;
          break;
        }
      } else {
        for (hi = v > 0 ? h / v : std::cbrt(6 * h / jerk); position(hi) < h;) hi *= 2;
      }
      value_type lo = 0;
      for (int it = 0; it < 50; ++it) {
        const value_type mid = 0.5 * (lo + hi);
        (position(mid) < h ? lo : hi) = mid;
      }
      v = std::max(v + (acc + 0.5 * jerk * hi) * hi, 0.0);
      acc = std::clamp(acc + jerk * hi, std::min(acc, -bound), std::max(acc, bound));
      const value_type reached = v * v;
      if (sign > 0 ? reached >= x[next] : reached <= x[next]) break;
      x[next] = reached;
    }
  }
}

// A first profile between ends of which one moves. Slowing down uniformly would change the given
// velocity, so unlike buildInitialGuess() this starts from the second-order solution, fits it to
// the jerk limits at the ends, and repairs it.
bool Toppra3Core::findStartBetweenEnds(Vector& x, Vector& a, value_type& excess) {
  const bool generic = !m_params.empty() || !m_thirdOrderParams.empty();
  auto build = [&] {
    if (generic) refreshGenericInterior(&x, &a, false);
    buildFlatProblem(&x, &a);
  };
  build();
  Vector v, aCap, jCap;
  localCaps(v, aCap, jCap);
  // Slightly more jerk than allowed. With less than an earlier motion had, a state at the end of it
  // stops before the end of the path.
  jCap *= 1.01;
  for (const int end : {0, 1}) sweepFromEnd(end, aCap, jCap, x);
  a = estimatePathAccelerations(m_data.gridpoints, x);
  for (const int end : {0, 1}) {
    const Eigen::Index e = end == 0 ? 0 : m_N, next = end == 0 ? 1 : m_N - 1;
    const value_type perLength = (end == 0 ? 1 : -1) * x[next] / m_deltas[std::min(e, next)];
    const auto given = fixedEndAcceleration(end);
    if (given) a[e] = *given;
    if (x[e] > 0) continue;
    // From rest with limited jerk, x grows with the 4/3 power of the distance. If the path starts
    // with a zero derivative, the acceleration is free, and the power is 2/3.
    a[next] = (given ? 2 : 1) * perLength / 3;
    if (!given) a[e] = perLength / 2;
  }
  clampIntervalAccelerations(m_deltas, x.cwiseMax(0.0).cwiseSqrt(), &m_problem.freeA, a, 10);
  const Vector xSeed = x, aSeed = a;
  // Where the second-order profile changes its acceleration at once, it is far outside the jerk
  // limits. With little choice left, such as at the end of an earlier motion, it is close to the
  // only motion there is.
  constexpr value_type kClose = 1;
  build();
  const bool close = solver::profileExcess(m_problem, x, a) < kClose;
  Vector xBest = xSeed, aBest = aSeed;
  value_type bestExcess = infty;
  for (const bool approximate : {!close, close}) {
    x = xSeed;
    a = aSeed;
    if (approximate) {
      build();
      excess = solver::approximateProfile(m_problem, x, a);
      if (excess > kHopelessExcess) continue;
      clampIntervalAccelerations(m_deltas, x.cwiseSqrt(), &m_problem.freeA, a, 10);
    }
    for (int round = 0; round < (generic ? 4 : 1); ++round) {
      // The rows depend on the positions of the samples, which the repair moves.
      build();
      excess = solver::repairProfile(m_problem, x, a, round == 0 ? 0.02 : kSmallRoom);
      if (excess < bestExcess) {
        bestExcess = excess;
        xBest = x;
        aBest = a;
      }
      if (excess < 0 && (!generic || round > 0)) return true;
    }
  }
  x = xBest;
  a = aBest;
  build();
  const auto ph = m_ipm.solvePhaseI(m_problem, x, a, 120);
  if (ph.feasible) return true;
  excess = ph.maxViolation;
  if (ph.worstKnot >= 0 && ph.worstKnot <= m_N)
    m_data.failure_position = m_data.gridpoints[ph.worstKnot];
  return false;
}

ReturnCode Toppra3Core::startBetweenEnds(Vector& x, Vector& a) {
  Vector xSeed, aSeed;
  ReturnCode seedRc = ReturnCode::OK;
  bool hasThirdOrder = !m_jrkTables.empty() || !m_thirdOrderParams.empty() ||
                       (torqueCurve() && torqueCurve()->hasRate());
  if (!hasThirdOrder)
    for (const auto* curve : toolCurves())
      if (curve->hasJerk()) {
        hasThirdOrder = true;
        break;
      }
  try {
    seedRc = seedFromSecondOrder(xSeed, aSeed);
  } catch (const std::invalid_argument& e) {
    if (!hasThirdOrder ||
        std::string(e.what()).find("No constraint bounds the path velocity") == std::string::npos)
      throw;
    // No 2nd-order constraint bounds the path velocity (e.g. jerk-only moving-end problem):
    // build a smooth finite seed connecting start and end states.
    const Eigen::Index N = m_N;
    const Vector& g = m_data.gridpoints;
    const value_type L = g[N] - g[0];
    buildFlatProblem();
    Vector vDummy, aCap, jCap;
    localCaps(vDummy, aCap, jCap);
    const bool hasGenericThirdOrder = !m_thirdOrderParams.empty() ||
                                      (torqueCurve() && torqueCurve()->hasRate()) ||
                                      std::any_of(toolCurves().begin(), toolCurves().end(),
                                                  [](const auto* c) { return c && c->hasJerk(); });
    bool bounded = hasGenericThirdOrder;
    if (!bounded) {
      if (N == 1) {
        bounded =
            (std::isfinite(jCap[0]) && jCap[0] > 0.0) || (std::isfinite(jCap[1]) && jCap[1] > 0.0);
      } else {
        bounded = true;
        for (Eigen::Index k = 1; k < N; ++k) {
          const bool vBounded = std::isfinite(m_vHi[k]) && m_vHi[k] > 0.0;
          const bool jBounded = std::isfinite(jCap[k]) && jCap[k] > 0.0;
          if (!vBounded && !jBounded) {
            bounded = false;
            break;
          }
        }
      }
    }
    if (!bounded) throw;
    xSeed.resize(N + 1);
    const value_type v0 = std::sqrt(startX()), v1 = std::sqrt(endX());
    const value_type vCruise = std::max({m_vScale, v0, v1});
    for (Eigen::Index k = 0; k <= N; ++k) {
      const value_type t = L > 0.0 ? (g[k] - g[0]) / L : 0.0;
      const value_type vLin = v0 + t * (v1 - v0);
      const value_type bump = 4.0 * t * (1.0 - t);
      value_type vk = vLin + bump * (vCruise - vLin);
      const value_type jk = jCap[k];
      if (std::isfinite(jk) && jk > 0.0) {
        if (!m_freeA0 && k > 0 && startX() == 0.0)
          vk = std::min(vk, std::cbrt(4.5 * jk) * std::pow(g[k] - g[0], 2.0 / 3.0));
        if (!m_freeAN && k < N && endX() == 0.0)
          vk = std::min(vk, std::cbrt(4.5 * jk) * std::pow(g[N] - g[k], 2.0 / 3.0));
      }
      if (std::isfinite(m_vHi[k]) && m_vHi[k] > 0.0) vk = std::min(vk, m_vHi[k]);
      xSeed[k] = vk * vk;
    }
    xSeed[0] = startX();
    xSeed[N] = endX();
    const value_type xFloor = std::max<value_type>(1e-10 * m_xScale, 1e-24);
    for (Eigen::Index k = 1; k < N; ++k) xSeed[k] = std::max(xSeed[k], xFloor);
    aSeed = estimatePathAccelerations(g, xSeed);
    if (const auto given = fixedEndAcceleration(0)) aSeed[0] = *given;
    if (const auto given = fixedEndAcceleration(1)) aSeed[N] = *given;
    Vector vSeed = xSeed.cwiseMax(0.0).cwiseSqrt();
    clampIntervalAccelerations(m_deltas, vSeed, nullptr, aSeed, 10);
    seedRc = ReturnCode::OK;
  }
  if (seedRc != ReturnCode::OK) return seedRc;
  for (;;) {
    x = xSeed;
    a = aSeed;
    value_type& excess = m_startExcess;
    if (findStartBetweenEnds(x, a, excess)) return ReturnCode::OK;
    // From a state on the edge of what the limits allow, the margins and the grid may leave no
    // motion. Use part of the tolerance then.
    if (m_looseNearEnds || !limitsEnforced() || excess > kHopelessExcess) break;
    m_looseNearEnds = true;
    if (const ReturnCode rc = prepareModel(false, /*clearExtraSamples=*/false);
        rc != ReturnCode::OK)
      return rc;
  }
  m_messages << "TOPPRA3: found no motion within the limits between the given states.\n";
  return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
}

bool Toppra3Core::relaxedStart(const solver::QuinticIPM::Options& options, Vector& x, Vector& a) {
  const solver::QuinticProblem full = m_problem;
  auto dropRowsWithoutHeadroom = [](auto& rows) {
    for (auto& row : rows) {
      if (!(row.hi > 0.0)) row.invHi = 0.0;
      if (!(row.lo > 0.0)) row.invLo = 0.0;
    }
  };
  m_problem.xLo.setZero();
  for (solver::FlatSample& sample : m_problem.samples) sample.vMin = 0.0;
  dropRowsWithoutHeadroom(m_problem.knotBox2);
  dropRowsWithoutHeadroom(m_problem.sampBox2);
  dropRowsWithoutHeadroom(m_problem.sampBox3);

  bool restFeasible = true, solved = false;
  if (buildInitialGuess(x, a, restFeasible) == ReturnCode::OK && restFeasible) {
    solver::QuinticIPM::Options relaxed = options;
    relaxed.tolerance = std::max<value_type>(options.tolerance, 1e-3);
    relaxed.warm_start = false;
    const auto status = m_ipm.solve(m_problem, x, a, relaxed);
    m_ipmIterations += static_cast<std::size_t>(m_ipm.iterations());
    solved = status == solver::QuinticIPM::Status::Optimal ||
             status == solver::QuinticIPM::Status::MaxIterations;
  }
  m_problem = full;
  return solved;
}

ReturnCode Toppra3Core::solveQuinticIpm() {
  m_seedExcludedStart = false;
  const Eigen::Index N = m_N;
  const bool sameGrid = m_solveIndex > 0 && m_sampleBegin.size() == static_cast<std::size_t>(N) + 1;
  if (const ReturnCode prep = prepareModel(sameGrid); prep != ReturnCode::OK) return prep;

  Vector x, a;
  bool warmRetry = sameGrid && m_previousX.size() == N + 1 && m_previousA.size() == N + 1;
  bool restFeasible = true;

  if (m_options.max_iterations == 0) {
    const ReturnCode seedRc = seedFromSecondOrder(x, a);
    if (seedRc != ReturnCode::OK) {
      // buildInitialGuess() constructs a rest-to-rest profile and must never replace a moving end.
      if (hasMovingEnd()) return seedRc;
      buildFlatProblem();
      if (const ReturnCode rc = buildInitialGuess(x, a, restFeasible); rc != ReturnCode::OK)
        return rc;
    }
    m_data.path_velocities_squared = x;
    m_data.path_accelerations = a;
    if (!limitsEnforced()) {
      m_messages << "TOPPRA3: max_iterations = 0 skips the jerk refinement. Raise "
                    "TOPPRA3Options::max_iterations or enable the limit enforcement.\n";
      return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
    }
    return ReturnCode::OK;
  }

  if (!sameGrid) {
    m_fullWS.clear();
    m_prevProblem.N = 0;
    m_hasRetryWS = false;
  }

  // Precompute local-window mask before refreshGenericInterior/buildFlatProblem so intervals
  // modified by a local resolve refresh their interior sample positions at the actual s(theta).
  std::vector<char> fullFreeX(static_cast<std::size_t>(N) + 1, 1);
  fullFreeX[0] = 0;
  fullFreeX[static_cast<std::size_t>(N)] = 0;
  std::vector<char> fullFreeA(static_cast<std::size_t>(N) + 1, 1);
  fullFreeA[0] = m_freeA0 ? 1 : 0;
  fullFreeA[static_cast<std::size_t>(N)] = m_freeAN ? 1 : 0;
  std::vector<char> locFreeX, locFreeA, locIvMask;
  Eigen::Index activeCount = 0;
  const Eigen::Index kSampleRad = std::max<Eigen::Index>(
      m_tuning.local_resolve_window, fastMode() ? kFastLocalResolveWindow : (N >= 200 ? 6 : 4));
  const Eigen::Index maxLocalActive = (N >= 100) ? (N / 3) : ((3 * N) / 4);
  auto markWindow = [&](Eigen::Index kCenter, Eigen::Index rad) {
    const Eigen::Index lo = std::max<Eigen::Index>(0, kCenter - rad);
    const Eigen::Index hi = std::min<Eigen::Index>(N, kCenter + 1 + rad);
    for (Eigen::Index j = lo; j <= hi; ++j) {
      const std::size_t uj = static_cast<std::size_t>(j);
      if (fullFreeX[uj]) locFreeX[uj] = 1;
      if (fullFreeA[uj]) locFreeA[uj] = 1;
    }
  };
  auto countActive = [&]() {
    Eigen::Index cnt = 0;
    for (Eigen::Index k = 0; k < N; ++k) {
      const std::size_t uk = static_cast<std::size_t>(k);
      if (locFreeX[uk] || locFreeA[uk] || locFreeX[uk + 1] || locFreeA[uk + 1]) ++cnt;
    }
    return cnt;
  };
  if (warmRetry && m_tuning.local_resolve_window > 0 &&
      m_previousLimitScale.size() == m_limitScale.size()) {
    locFreeX.assign(static_cast<std::size_t>(N) + 1, 0);
    locFreeA.assign(static_cast<std::size_t>(N) + 1, 0);
    for (Eigen::Index k = 0; k < N; ++k)
      if (m_intervalSampleAdded[static_cast<std::size_t>(k)] ||
          (static_cast<std::size_t>(k) < m_violatedIntervals.size() && m_violatedIntervals[k] != 0))
        markWindow(k, kSampleRad);
    for (std::size_t c = 0; c < m_limitScale.size(); ++c) {
      if (m_previousLimitScale[c].size() != m_limitScale[c].size()) continue;
      for (Eigen::Index k = 0; k <= N; ++k)
        if (m_limitScale[c][k] != m_previousLimitScale[c][k]) markWindow(std::min(k, N - 1), 1);
    }
    activeCount = countActive();
    if (activeCount > 0 && activeCount <= maxLocalActive) {
      locIvMask.assign(static_cast<std::size_t>(N), 0);
      for (Eigen::Index k = 0; k < N; ++k) {
        const std::size_t uk = static_cast<std::size_t>(k);
        if (locFreeX[uk] || locFreeA[uk] || locFreeX[uk + 1] || locFreeA[uk + 1]) locIvMask[uk] = 1;
      }
    }
  }

  const std::vector<char>* dirtyMask = locIvMask.empty() ? nullptr : &locIvMask;
  if (!m_params.empty() || !m_thirdOrderParams.empty()) {
    // Also mark intervals whose knot limitScale changed so full-grid retries refresh them.
    std::vector<char> genDirty;
    if (dirtyMask) {
      genDirty = *dirtyMask;
    } else if (warmRetry && m_previousLimitScale.size() == m_limitScale.size()) {
      genDirty.assign(static_cast<std::size_t>(N), 0);
      for (std::size_t c = 0; c < m_limitScale.size(); ++c) {
        if (m_previousLimitScale[c].size() != m_limitScale[c].size()) {
          std::fill(genDirty.begin(), genDirty.end(), 1);
          break;
        }
        for (Eigen::Index k = 0; k <= N; ++k) {
          if (m_limitScale[c][k] != m_previousLimitScale[c][k]) {
            if (k > 0) genDirty[static_cast<std::size_t>(k - 1)] = 1;
            if (k < N) genDirty[static_cast<std::size_t>(k)] = 1;
          }
        }
      }
    }
    refreshGenericInterior(warmRetry ? &m_previousX : nullptr, warmRetry ? &m_previousA : nullptr,
                           sameGrid, genDirty.empty() ? nullptr : &genDirty);
  }

  buildFlatProblem(warmRetry ? &m_previousX : nullptr, warmRetry ? &m_previousA : nullptr,
                   warmRetry, dirtyMask);

  solver::QuinticIPM::Options ipmOpts;
  ipmOpts.max_iterations = m_options.max_iterations >= 30
                               ? std::max(m_options.max_iterations, N >= 800 ? 80 : 50)
                               : m_options.max_iterations;
  // In fast mode, a gap of 1e-3 is enough. A first solve whose output is verified may stop at
  // 2e-3, since it is solved again if it exceeds a limit.
  const bool fastDefaultTol = fastMode() && m_options.tolerance >= 1e-4;
  ipmOpts.tolerance = fastDefaultTol
                          ? std::max<value_type>(m_options.tolerance,
                                                 (limitsEnforced() && !warmRetry) ? 2.0e-3 : 1.0e-3)
                          : m_options.tolerance;
  ipmOpts.warm_start = warmRetry;
  ipmOpts.stop_at_first_valid = m_options.stop_at_first_valid;

  // ---- Fast O(|W|) local-window warm retry when only a small subset of intervals changed ----
  bool solvedLocally = false;
  solver::QuinticIPM::Status status = solver::QuinticIPM::Status::InitialInfeasible;
  if (!locIvMask.empty()) {
    m_problem.freeX = locFreeX;
    m_problem.freeA = locFreeA;
    x = m_previousX;
    a = m_previousA;

    std::vector<char> violMark;
    const int phMaxIt = fastMode() ? 12 : 28;
    const int maxWiden = fastMode() ? 1 : 2;
    auto ph = m_ipm.solvePhaseI(m_problem, x, a, phMaxIt, &violMark);
    for (int widen = 0; widen < maxWiden && !ph.feasible && ph.worstKnot >= 0; ++widen) {
      // Widen all blocking boundary knots simultaneously (using fullFreeX/fullFreeA) and retry.
      const Eigen::Index wRad = kSampleRad + 2 + 2 * widen;
      bool expanded = false;
      for (Eigen::Index k = 0; k <= N; ++k) {
        if (static_cast<std::size_t>(k) < violMark.size() &&
            violMark[static_cast<std::size_t>(k)]) {
          markWindow(std::min(k, N - 1), wRad);
          expanded = true;
        }
      }
      if (!expanded) markWindow(std::min(ph.worstKnot, N - 1), wRad);
      activeCount = countActive();
      if (activeCount > maxLocalActive) break;
      m_problem.freeX = locFreeX;
      m_problem.freeA = locFreeA;
      ph = m_ipm.solvePhaseI(m_problem, x, a, phMaxIt, &violMark);
    }
    if (ph.feasible) {
      ++m_ipmSolves;
      ++m_localIpmSolves;
      solver::QuinticIPM::Options locOpts = ipmOpts;
      locOpts.warm_start = true;
      status = m_ipm.solve(m_problem, x, a, locOpts);
      m_ipmIterations += static_cast<std::size_t>(m_ipm.iterations());
      if (status == solver::QuinticIPM::Status::Optimal ||
          (status == solver::QuinticIPM::Status::MaxIterations && m_ipm.finalGap() < 0.05)) {
        solvedLocally = true;
        m_fullWS.clear();
      }
    }
    m_problem.freeX = fullFreeX;
    m_problem.freeA = fullFreeA;
  }

  // ---- Full-grid solve (cold start or full-grid warm retry fallback) ----
  if (!solvedLocally) {
    value_type warmEffG = 1.0;
    if (warmRetry && hasMovingEnd()) {
      x = m_previousX;
      a = m_previousA;
      warmRetry = solver::repairProfile(m_problem, x, a, kSmallRoom) < 0;
    } else if (warmRetry) {
      x = m_previousX;
      a = m_previousA;
      const value_type gamma = m_ipm.computeMaxFeasibleScale(m_problem, x, a, restFeasible);
      if (restFeasible && std::isfinite(gamma) && gamma > 0.30) {
        const value_type gSafe = 0.985 * std::min<value_type>(gamma, 1.0);
        const value_type g2 = gSafe * gSafe;
        x *= g2;
        a *= g2;
        warmEffG = gSafe;
      } else {
        warmRetry = false;
      }
    }

    bool mgWarm = false;
    value_type mgGFine = 0.0;
    if (!warmRetry && hasMovingEnd()) {
      if (const ReturnCode rc = startBetweenEnds(x, a); rc != ReturnCode::OK) return rc;
    } else if (!warmRetry) {
      if (const ReturnCode rc = buildInitialGuess(x, a, restFeasible); rc != ReturnCode::OK)
        return rc;
      if (!restFeasible) {
        const Vector xSmooth = x, aSmooth = a;
        constexpr int kPhaseIIterations = 120;
        solver::QuinticIPM::PhaseIResult ph;
        Vector xSeed, aSeed;
        auto repairSeed = [&]() {
          if (!m_params.empty() || !m_thirdOrderParams.empty()) {
            refreshGenericInterior(&xSeed, &aSeed, false);
            buildFlatProblem(&xSeed, &aSeed);
          }
          x = std::move(xSeed);
          a = std::move(aSeed);
          ph = m_ipm.solvePhaseI(m_problem, x, a, kPhaseIIterations);
        };
        const bool relaxedSolved = relaxedStart(ipmOpts, xSeed, aSeed);
        if (relaxedSolved || seedFromSecondOrder(xSeed, aSeed) == ReturnCode::OK) repairSeed();
        if (!ph.feasible && !relaxedSolved) {
          x = xSmooth;
          a = aSmooth;
          if (!m_params.empty() || !m_thirdOrderParams.empty()) {
            refreshGenericInterior(&x, &a, false);
            buildFlatProblem(&x, &a);
          }
          ph = m_ipm.solvePhaseI(m_problem, x, a, kPhaseIIterations);
        }
        if (!ph.feasible) {
          if (ph.worstKnot >= 0 && ph.worstKnot <= N)
            m_data.failure_position = m_data.gridpoints[ph.worstKnot];
          m_messages << "TOPPRA3: could not find a feasible third-order profile.\n";
          return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
        }
      } else {
        mgWarm = coarseWarmStart(x, a, restFeasible, mgGFine);
      }
    }

    ipmOpts.warm_start = warmRetry;
    ipmOpts.init_barrier = warmRetry ? (warmEffG < 0.90 ? 0.05 : 0.0)
                                     : (mgWarm ? (mgGFine >= 0.85 ? 0.15 : 0.25) : 0.0);
    ipmOpts.warm_active_set = (warmRetry && m_hasRetryWS) ? &m_retryWS : nullptr;
    if (hasMovingEnd()) ipmOpts.centering = 0.05;
    ++m_ipmSolves;
    status = m_ipm.solve(m_problem, x, a, ipmOpts);
    m_ipmIterations += static_cast<std::size_t>(m_ipm.iterations());
    if (status == solver::QuinticIPM::Status::Optimal ||
        status == solver::QuinticIPM::Status::MaxIterations)
      m_ipm.exportActiveSet(m_fullWS);

    if ((status == solver::QuinticIPM::Status::InitialInfeasible ||
         status == solver::QuinticIPM::Status::NumericalFailure) &&
        warmRetry) {
      if (hasMovingEnd()) {
        if (const ReturnCode rc = startBetweenEnds(x, a); rc != ReturnCode::OK) return rc;
        restFeasible = true;
      } else if (buildInitialGuess(x, a, restFeasible) != ReturnCode::OK) {
        return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
      }
      if (!restFeasible) {
        auto ph = m_ipm.solvePhaseI(m_problem, x, a, 50);
        if (!ph.feasible) {
          Vector xSeed, aSeed;
          const bool relaxedSolved = relaxedStart(ipmOpts, xSeed, aSeed);
          if (relaxedSolved || seedFromSecondOrder(xSeed, aSeed) == ReturnCode::OK) {
            if (!m_params.empty() || !m_thirdOrderParams.empty()) {
              refreshGenericInterior(&xSeed, &aSeed, false);
              buildFlatProblem(&xSeed, &aSeed);
            }
            x = std::move(xSeed);
            a = std::move(aSeed);
            ph = m_ipm.solvePhaseI(m_problem, x, a, 50);
          }
        }
        if (!ph.feasible) return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
      }
      ipmOpts.warm_start = false;
      ipmOpts.warm_active_set = nullptr;
      ipmOpts.init_barrier = 0.0;
      ++m_ipmSolves;
      status = m_ipm.solve(m_problem, x, a, ipmOpts);
      m_ipmIterations += static_cast<std::size_t>(m_ipm.iterations());
    }

    // Refresh generic interior constraints once if sample positions shifted for non-constantF
    // or position-dependent generic constraints (skipped for pure constantF identity kinematics).
    bool needGenericRefresh = false;
    for (const auto& gp : m_genericInterior)
      if ((gp.hasLinear && !gp.constantF) ||
          m_constraints[m_params[gp.paramIdx].cid]->isPositionDependent())
        needGenericRefresh = true;
    for (const auto& gt : m_genericThirdInterior)
      if (m_constraints[m_thirdOrderParams[gt.paramIdx].cid]->isPositionDependent())
        needGenericRefresh = true;
    if (status == solver::QuinticIPM::Status::Optimal && needGenericRefresh && !fastMode() &&
        !limitsEnforced()) {
      const Vector prevS = m_genericInteriorS;
      refreshGenericInterior(&x, &a, false);
      if (prevS.size() == m_genericInteriorS.size() &&
          (prevS - m_genericInteriorS).cwiseAbs().maxCoeff() >
              0.03 * (m_data.gridpoints[N] - m_data.gridpoints[0]) / static_cast<value_type>(N)) {
        const Vector xSaved = x, aSaved = a;
        buildFlatProblem(&x, &a);
        bool ready = true;
        if (hasMovingEnd()) {
          // Do not uniformly scale (x, a) when end states are fixed.
          ready = solver::repairProfile(m_problem, x, a, kSmallRoom) < 0;
          if (!ready) ready = m_ipm.solvePhaseI(m_problem, x, a, 20).feasible;
        } else {
          bool rf2 = true;
          const value_type g2 = m_ipm.computeMaxFeasibleScale(m_problem, x, a, rf2);
          if (rf2 && g2 > 0.0 && g2 < 1.0) {
            const value_type gs = 0.98 * g2;
            const value_type gs2 = gs * gs;
            for (Eigen::Index k = 0; k <= N; ++k) {
              const std::size_t uk = static_cast<std::size_t>(k);
              if (m_problem.freeX[uk]) x[k] *= gs2;
              if (m_problem.freeA[uk]) a[k] *= gs2;
            }
          }
          if (!rf2 || !(g2 > 0.0)) ready = m_ipm.solvePhaseI(m_problem, x, a, 20).feasible;
        }
        if (ready) {
          ipmOpts.warm_start = true;
          ipmOpts.warm_active_set = nullptr;
          ipmOpts.init_barrier = 0.0;
          ipmOpts.max_iterations = std::min(m_options.max_iterations, 15);
          ++m_ipmSolves;
          const auto refreshStatus = m_ipm.solve(m_problem, x, a, ipmOpts);
          m_ipmIterations += static_cast<std::size_t>(m_ipm.iterations());
          if (refreshStatus != solver::QuinticIPM::Status::Optimal) {
            x = xSaved;
            a = aSaved;
          } else {
            m_ipm.exportActiveSet(m_fullWS);
          }
        } else {
          x = xSaved;
          a = aSaved;
        }
      }
    }
  }

  if (vegam::detail::logEnabled(LogLevel::Debug)) {
    std::ostringstream dbg;
    dbg << "TOPPRA3: solve " << m_solveIndex << (solvedLocally ? " (local)" : "") << " N=" << N
        << " ipm its=" << m_ipm.iterations() << " gap=" << m_ipm.finalGap()
        << " T=" << m_ipm.finalObjective();
    vegam::detail::log(LogLevel::Debug, dbg.str());
  }

  if (status == solver::QuinticIPM::Status::InitialInfeasible ||
      status == solver::QuinticIPM::Status::NumericalFailure) {
    m_messages << "TOPPRA3: the jerk refinement found no profile within the third-order limits.\n";
    return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
  }
  if (status == solver::QuinticIPM::Status::MaxIterations && !limitsEnforced() &&
      m_ipm.finalGap() > 0.35) {
    m_messages << "TOPPRA3: the jerk refinement found no profile within the third-order limits "
                  "(iterations: "
               << m_ipm.iterations() << ", relative gap " << m_ipm.finalGap()
               << "). Raise TOPPRA3Options::max_iterations or enable the limit enforcement.\n";
    return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
  }

  m_data.path_velocities_squared = x;
  m_data.path_accelerations = a;
  m_previousX = x;
  m_previousA = a;
  m_previousLimitScale = m_limitScale;
  std::fill(m_intervalSampleAdded.begin(), m_intervalSampleAdded.end(), 0);

  if (!constantAccelerationOutput()) {
    try {
      m_validatedTrajectory = makeParameterizer();
    } catch (const std::invalid_argument& error) {
      m_validatedTrajectory.reset();
      m_messages << "TOPPRA3: " << error.what() << '\n';
      return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
    }
  }
  return ReturnCode::OK;
}

ReturnCode Toppra3Core::refine() {
  if (!solvesDirectly()) {
    m_data.path_accelerations =
        estimatePathAccelerations(m_data.gridpoints, m_data.path_velocities_squared);
    if (!constantAccelerationOutput()) {
      try {
        m_validatedTrajectory = makeParameterizer();
      } catch (const std::invalid_argument& error) {
        m_validatedTrajectory.reset();
        m_messages << "TOPPRA3: " << error.what() << '\n';
        return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
      }
    }
    return ReturnCode::OK;
  }
  return solveQuinticIpm();
}

}  // namespace algorithm
}  // namespace vegam
