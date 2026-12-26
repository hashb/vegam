#include <vegam/geometric_path/piecewise_poly_path.hpp>
#include <vegam/parameterizer.hpp>
#include <vegam/parameterizer/const_accel.hpp>
#include <vegam/parameterizer/quintic_spline.hpp>
#include <vegam/parameterizer/stationary.hpp>

#include "cycle_quantize.hpp"
#include "parameterizer_internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <typeinfo>

namespace vegam {

namespace {

constexpr Eigen::Index kStackDof = 64;

const PiecewisePolyPath* exactPiecewisePoly(const GeometricPath& path) {
  if (typeid(path) != typeid(PiecewisePolyPath)) return nullptr;
  return static_cast<const PiecewisePolyPath*>(&path);
}

std::size_t findPolySegment(const std::vector<value_type>& breaks, value_type pos) {
  auto it = std::upper_bound(breaks.begin() + 1, breaks.end() - 1, pos);
  return static_cast<std::size_t>(it - breaks.begin()) - 1;
}

template <typename F>
void forEachPolySegment(const std::vector<value_type>& breaks, const Vector& positions, F&& f) {
  const std::size_t last = breaks.size() - 2;
  std::size_t seg = 0;
  for (Eigen::Index i = 0; i < positions.size(); ++i) {
    const value_type s = positions[i];
    if (i == 0 || !(s >= positions[i - 1])) {
      seg = findPolySegment(breaks, s);
    } else {
      while (seg < last && s >= breaks[seg + 1]) ++seg;
    }
    f(i, seg, s);
  }
}

inline void evalPolyDerivsRange(const PiecewisePolyPath& pp, std::size_t seg, value_type pos,
                                value_type sd, value_type sdd, value_type sddd, Eigen::Index jBegin,
                                Eigen::Index jEnd, value_type* qOut, value_type* qdOut,
                                value_type* qddOut, value_type* qdddOut) {
  const auto& breaks = pp.breakpoints();
  const Eigen::Index rows = static_cast<Eigen::Index>(pp.degree()) + 1;
  const Eigen::Index count = jEnd - jBegin;
  if (pos < breaks.front() || pos > breaks.back()) {
    if (qOut) {
      const value_type* segData = pp.segmentCoefficients(seg).data();
      const value_type tau = std::clamp(pos, breaks.front(), breaks.back()) - breaks[seg];
      for (Eigen::Index j = jBegin; j < jEnd; ++j) {
        const value_type* col = segData + j * rows;
        value_type v = col[0];
        for (Eigen::Index k = 1; k < rows; ++k) v = v * tau + col[k];
        qOut[j - jBegin] = v;
      }
    }
    for (value_type* p : {qdOut, qddOut, qdddOut})
      if (p) std::fill_n(p, count, value_type(0));
    return;
  }
  const value_type* segData = pp.segmentCoefficients(seg).data();
  const value_type tau = pos - breaks[seg], sd2 = sd * sd, sd3 = sd2 * sd, c32 = 3 * sd * sdd;
  const bool needHigher = qdOut || qddOut || qdddOut;
  if (rows == 4) {
    for (Eigen::Index j = jBegin; j < jEnd; ++j) {
      const value_type* col = segData + j * 4;
      const Eigen::Index outIdx = j - jBegin;
      const value_type c0 = col[0], c1 = col[1], c2 = col[2];
      if (qOut) qOut[outIdx] = ((c0 * tau + c1) * tau + c2) * tau + col[3];
      if (!needHigher) continue;
      const value_type c0_3t = (3 * c0) * tau, c1_2 = 2 * c1;
      const value_type p1 = (c0_3t + c1_2) * tau + c2, p2 = 2 * c0_3t + c1_2;
      if (qdOut) qdOut[outIdx] = p1 * sd;
      if (qddOut) qddOut[outIdx] = p2 * sd2 + p1 * sdd;
      if (qdddOut) qdddOut[outIdx] = (6 * c0) * sd3 + p2 * c32 + p1 * sddd;
    }
    return;
  }
  for (Eigen::Index j = jBegin; j < jEnd; ++j) {
    const value_type* col = segData + j * rows;
    const Eigen::Index outIdx = j - jBegin;
    value_type d0 = col[0], d1 = 0, d2 = 0, d3 = 0;
    for (Eigen::Index k = 1; k < rows; ++k) {
      if (qdddOut) d3 = d3 * tau + d2;
      if (qddOut || qdddOut) d2 = d2 * tau + d1;
      if (needHigher) d1 = d1 * tau + d0;
      d0 = d0 * tau + col[k];
    }
    if (qOut) qOut[outIdx] = d0;
    if (qdOut) qdOut[outIdx] = d1 * sd;
    if (qddOut) qddOut[outIdx] = (2 * d2) * sd2 + d1 * sdd;
    if (qdddOut) qdddOut[outIdx] = (6 * d3) * sd3 + (2 * d2) * c32 + d1 * sddd;
  }
}

inline void evalPolyDerivsAt(const PiecewisePolyPath& pp, std::size_t seg, value_type pos,
                             value_type sd, value_type sdd, value_type sddd, value_type* qOut,
                             value_type* qdOut, value_type* qddOut, value_type* qdddOut) {
  evalPolyDerivsRange(pp, seg, pos, sd, sdd, sddd, 0, pp.dof(), qOut, qdOut, qddOut, qdddOut);
}

bool evalPolyDerivsChecked(const PiecewisePolyPath& pp, std::size_t seg, value_type pos,
                           value_type sd, value_type sdd, value_type sddd, bool needQ, bool needQd,
                           bool needQdd, bool needQddd, Eigen::Ref<Vector> q, Eigen::Ref<Vector> qd,
                           Eigen::Ref<Vector> qdd, Eigen::Ref<Vector> qddd) noexcept {
  const Eigen::Index dof = pp.dof();
  value_type qBuf[kStackDof], qdBuf[kStackDof], qddBuf[kStackDof], qdddBuf[kStackDof];
  auto allFiniteChunk = [](const value_type* p, Eigen::Index n) noexcept {
    return Eigen::Map<const Vector>(p, n).allFinite();
  };
  if (dof <= kStackDof) {
    evalPolyDerivsRange(pp, seg, pos, sd, sdd, sddd, 0, dof, needQ ? qBuf : nullptr,
                        needQd ? qdBuf : nullptr, needQdd ? qddBuf : nullptr,
                        needQddd ? qdddBuf : nullptr);
    if ((needQ && !allFiniteChunk(qBuf, dof)) || (needQd && !allFiniteChunk(qdBuf, dof)) ||
        (needQdd && !allFiniteChunk(qddBuf, dof)) || (needQddd && !allFiniteChunk(qdddBuf, dof)))
      return false;
    if (needQ) q = Eigen::Map<const Vector>(qBuf, dof);
    if (needQd) qd = Eigen::Map<const Vector>(qdBuf, dof);
    if (needQdd) qdd = Eigen::Map<const Vector>(qddBuf, dof);
    if (needQddd) qddd = Eigen::Map<const Vector>(qdddBuf, dof);
    return true;
  }
  for (Eigen::Index j = 0; j < dof; j += kStackDof) {
    const Eigen::Index end = std::min(j + kStackDof, dof);
    const Eigen::Index n = end - j;
    evalPolyDerivsRange(pp, seg, pos, sd, sdd, sddd, j, end, needQ ? qBuf : nullptr,
                        needQd ? qdBuf : nullptr, needQdd ? qddBuf : nullptr,
                        needQddd ? qdddBuf : nullptr);
    if ((needQ && !allFiniteChunk(qBuf, n)) || (needQd && !allFiniteChunk(qdBuf, n)) ||
        (needQdd && !allFiniteChunk(qddBuf, n)) || (needQddd && !allFiniteChunk(qdddBuf, n)))
      return false;
  }
  evalPolyDerivsAt(pp, seg, pos, sd, sdd, sddd, needQ ? q.data() : nullptr,
                   needQd ? qd.data() : nullptr, needQdd ? qdd.data() : nullptr,
                   needQddd ? qddd.data() : nullptr);
  return true;
}

void evalGenericPathDerivs(const GeometricPath& path, Eigen::Index dof, value_type s, value_type sd,
                           value_type sdd, value_type sddd, bool needQ, bool needQd, bool needQdd,
                           bool needQddd, Eigen::Ref<Vector> q, Eigen::Ref<Vector> qd,
                           Eigen::Ref<Vector> qdd, Eigen::Ref<Vector> qddd) {
  if (needQ) path.evalInto(s, 0, q);
  const bool needP1 = needQd || needQdd || needQddd, needP2 = needQdd || needQddd;
  value_type p1Stack[kStackDof], p2Stack[kStackDof];
  Vector p1Heap, p2Heap;
  auto scratchData = [&](value_type* stackBuf, Vector& heapBuf) -> value_type* {
    if (dof <= kStackDof) return stackBuf;
    heapBuf.resize(dof);
    return heapBuf.data();
  };
  value_type *p1Ptr = nullptr, *p2Ptr = nullptr;
  if (needP1) {
    if (needQd) {
      path.evalInto(s, 1, qd);
      p1Ptr = qd.data();
    } else {
      p1Ptr = scratchData(p1Stack, p1Heap);
      Eigen::Map<Vector> p1Map(p1Ptr, dof);
      path.evalInto(s, 1, p1Map);
    }
  }
  if (needP2) {
    if (needQdd) {
      path.evalInto(s, 2, qdd);
      p2Ptr = qdd.data();
    } else {
      p2Ptr = scratchData(p2Stack, p2Heap);
      Eigen::Map<Vector> p2Map(p2Ptr, dof);
      path.evalInto(s, 2, p2Map);
    }
  }
  if (needQddd) path.evalInto(s, 3, qddd);
  if (!needP1) return;
  const Eigen::Map<const Vector> p1(p1Ptr, dof);
  const Eigen::Map<const Vector> p2(p2Ptr, needP2 ? dof : 0);
  if (needQddd) qddd = qddd * (sd * sd * sd) + p2 * (3 * sd * sdd) + p1 * sddd;
  if (needQdd) qdd = qdd * (sd * sd) + p1 * sdd;
  if (needQd) qd *= sd;
}

bool evalGenericPathDerivsChecked(const GeometricPath& path, Eigen::Index configSize,
                                  Eigen::Index dof, value_type s, value_type sd, value_type sdd,
                                  value_type sddd, bool needQ, bool needQd, bool needQdd,
                                  bool needQddd, Eigen::Ref<Vector> q, Eigen::Ref<Vector> qd,
                                  Eigen::Ref<Vector> qdd, Eigen::Ref<Vector> qddd) {
  value_type qStack[kStackDof], p1Stack[kStackDof], p2Stack[kStackDof], p3Stack[kStackDof];
  Vector qHeap, p1Heap, p2Heap, p3Heap;
  auto scratchData = [](Eigen::Index size, value_type* stackBuf, Vector& heapBuf) -> value_type* {
    if (size <= kStackDof) return stackBuf;
    heapBuf.resize(size);
    return heapBuf.data();
  };

  value_type* qPtr = nullptr;
  if (needQ) {
    qPtr = scratchData(configSize, qStack, qHeap);
    Eigen::Map<Vector> qMap(qPtr, configSize);
    path.evalInto(s, 0, qMap);
    if (!qMap.allFinite()) return false;
  }

  const bool needP1 = needQd || needQdd || needQddd;
  const bool needP2 = needQdd || needQddd;
  value_type *p1Ptr = nullptr, *p2Ptr = nullptr, *p3Ptr = nullptr;
  if (needP1) {
    p1Ptr = scratchData(dof, p1Stack, p1Heap);
    Eigen::Map<Vector> p1Map(p1Ptr, dof);
    path.evalInto(s, 1, p1Map);
    if (!p1Map.allFinite()) return false;
  }
  if (needP2) {
    p2Ptr = scratchData(dof, p2Stack, p2Heap);
    Eigen::Map<Vector> p2Map(p2Ptr, dof);
    path.evalInto(s, 2, p2Map);
    if (!p2Map.allFinite()) return false;
  }
  if (needQddd) {
    p3Ptr = scratchData(dof, p3Stack, p3Heap);
    Eigen::Map<Vector> p3Map(p3Ptr, dof);
    path.evalInto(s, 3, p3Map);
    if (!p3Map.allFinite()) return false;
  }

  if (needP1) {
    Eigen::Map<Vector> p1(p1Ptr, dof);
    Eigen::Map<Vector> p2(p2Ptr, needP2 ? dof : 0);
    Eigen::Map<Vector> p3(p3Ptr, needQddd ? dof : 0);
    if (needQddd) {
      p3 = p3 * (sd * sd * sd) + p2 * (3 * sd * sdd) + p1 * sddd;
      if (!p3.allFinite()) return false;
    }
    if (needQdd) {
      p2 = p2 * (sd * sd) + p1 * sdd;
      if (!p2.allFinite()) return false;
    }
    if (needQd) {
      p1 *= sd;
      if (!p1.allFinite()) return false;
    }
  }

  if (needQ) q = Eigen::Map<const Vector>(qPtr, configSize);
  if (needQd) qd = Eigen::Map<const Vector>(p1Ptr, dof);
  if (needQdd) qdd = Eigen::Map<const Vector>(p2Ptr, dof);
  if (needQddd) qddd = Eigen::Map<const Vector>(p3Ptr, dof);
  return true;
}

bool evalSingleNoThrow(const Parameterizer& traj, value_type t, bool isStationary,
                       Eigen::Index interval, unsigned mask, Eigen::Ref<Vector> q,
                       Eigen::Ref<Vector> qd, Eigen::Ref<Vector> qdd,
                       Eigen::Ref<Vector> qddd) noexcept {
  const unsigned m = mask & LinearConstraint::kNeedAllDerivatives;
  const bool needQ = m & LinearConstraint::kNeedQ, needQd = m & LinearConstraint::kNeedQd,
             needQdd = m & LinearConstraint::kNeedQdd, needQddd = m & LinearConstraint::kNeedQddd;
  if (q.size() != (needQ ? traj.configSize() : 0) || qd.size() != (needQd ? traj.dof() : 0) ||
      qdd.size() != (needQdd ? traj.dof() : 0) || qddd.size() != (needQddd ? traj.dof() : 0))
    return false;
  if (m == 0) return true;

  value_type s = 0, sd = 0, sdd = 0, sddd = 0;
  if (typeid(traj) == typeid(parameterizer::ConstAccel)) {
    detail::ParameterizerAccess::evalConstAccelSingle(
        static_cast<const parameterizer::ConstAccel&>(traj), t, interval, s, sd, sdd, sddd);
  } else if (typeid(traj) == typeid(parameterizer::QuinticSpline)) {
    detail::ParameterizerAccess::evalQuinticSingle(
        static_cast<const parameterizer::QuinticSpline&>(traj), t, interval, s, sd, sdd, sddd);
  } else if (isStationary) {
    s = traj.gridpoints()[0];
  } else {
    try {
      traj.evalPathPositionSingle(t, s, sd, sdd, sddd);
    } catch (...) {
      return false;
    }
    if (!std::isfinite(s) || !std::isfinite(sd) || !std::isfinite(sdd) || !std::isfinite(sddd))
      return false;
  }

  const GeometricPath& path = *traj.geometricPath();
  if (const auto* pp = exactPiecewisePoly(path)) {
    return evalPolyDerivsChecked(*pp, findPolySegment(pp->breakpoints(), s), s, sd, sdd, sddd,
                                 needQ, needQd, needQdd, needQddd, q, qd, qdd, qddd);
  }

  try {
    return evalGenericPathDerivsChecked(path, traj.configSize(), traj.dof(), s, sd, sdd, sddd,
                                        needQ, needQd, needQdd, needQddd, q, qd, qdd, qddd);
  } catch (...) {
    return false;
  }
}

}  // namespace

Parameterizer::Parameterizer(GeometricPathPtr path, const Vector& gridpoints, const Vector& vs)
    : m_configSize(path ? path->configSize() : 0),
      m_dof(path ? path->dof() : 0),
      m_path(std::move(path)),
      m_gridpoints(gridpoints),
      m_vs(vs) {
  if (!m_path) throw std::invalid_argument("Parameterizer: null path.");
  if (gridpoints.size() < 2 || gridpoints.size() != vs.size())
    throw std::invalid_argument("Parameterizer: gridpoints and vs must have the same size (>= 2).");
  if (!gridpoints.allFinite() || (gridpoints.tail(gridpoints.size() - 1).array() <=
                                  gridpoints.head(gridpoints.size() - 1).array())
                                     .any())
    throw std::invalid_argument(
        "Parameterizer: gridpoints must be finite and strictly increasing.");
  if (!m_vs.allFinite() || (m_vs.array() < 0).any())
    throw std::invalid_argument(
        "Parameterizer: path velocities vs must be finite and non-negative.");
}

Vector Parameterizer::velocitiesFromSquared(const Vector& vsquared) {
  if (!vsquared.allFinite())
    throw std::invalid_argument("Parameterizer: squared path velocities must be finite.");
  return vsquared.cwiseMax(0).cwiseSqrt();
}

Vector Parameterizer::evalSingle(value_type t, int order) const {
  if (order < 0 || order > 3)
    throw std::invalid_argument("Parameterizer: order must be in [0, 3].");
  Vector out(order == 0 ? m_configSize : m_dof);
  evalInto(t, order, out);
  return out;
}

void Parameterizer::evalInto(value_type t, int order, Eigen::Ref<Vector> out) const {
  if (order < 0 || order > 3)
    throw std::invalid_argument("Parameterizer: order must be in [0, 3].");
  if (!std::isfinite(t)) throw std::invalid_argument("Parameterizer: time must be finite.");
  Vector empty;
  auto pick = [&](int ord) -> Eigen::Ref<Vector> {
    return order == ord ? out : Eigen::Ref<Vector>(empty);
  };
  detail::evalDerivativesSingleInInterval(*this, t, -1, 1u << order, pick(0), pick(1), pick(2),
                                          pick(3));
}

bool Parameterizer::tryEvalInto(value_type t, int order, Eigen::Ref<Vector> out,
                                Eigen::Index* intervalHint) const noexcept {
  if (!std::isfinite(t) || order < 0 || order > 3) return false;
  if (out.size() != (order == 0 ? m_configSize : m_dof)) return false;
  const bool isStationary = typeid(*this) == typeid(parameterizer::Stationary);
  const bool isBuiltin = isStationary || typeid(*this) == typeid(parameterizer::ConstAccel) ||
                         typeid(*this) == typeid(parameterizer::QuinticSpline);
  Eigen::Index interval = -1;
  if (intervalHint != nullptr && m_ts.size() >= 2) {
    const Eigen::Index clamped = std::clamp<Eigen::Index>(*intervalHint, 0, m_ts.size() - 2);
    interval = isStationary ? 0 : findInterval(t, clamped);
  } else if (isBuiltin && !isStationary) {
    interval = findInterval(t);
  }
  Vector empty;
  auto pick = [&](int ord) -> Eigen::Ref<Vector> {
    return order == ord ? out : Eigen::Ref<Vector>(empty);
  };
  const bool ok = evalSingleNoThrow(*this, t, isStationary, interval, 1u << order, pick(0), pick(1),
                                    pick(2), pick(3));
  if (ok && intervalHint != nullptr && interval >= 0) *intervalHint = interval;
  return ok;
}

bool Parameterizer::tryEvalDerivativesSingle(value_type t, Eigen::Ref<Vector> q,
                                             Eigen::Ref<Vector> qd, Eigen::Ref<Vector> qdd,
                                             Eigen::Ref<Vector> qddd,
                                             Eigen::Index* intervalHint) const noexcept {
  if (!std::isfinite(t)) return false;
  if (q.size() != m_configSize || qd.size() != m_dof || qdd.size() != m_dof || qddd.size() != m_dof)
    return false;
  const bool isStationary = typeid(*this) == typeid(parameterizer::Stationary);
  const bool isBuiltin = isStationary || typeid(*this) == typeid(parameterizer::ConstAccel) ||
                         typeid(*this) == typeid(parameterizer::QuinticSpline);
  Eigen::Index interval = -1;
  if (intervalHint != nullptr && m_ts.size() >= 2) {
    const Eigen::Index clamped = std::clamp<Eigen::Index>(*intervalHint, 0, m_ts.size() - 2);
    interval = isStationary ? 0 : findInterval(t, clamped);
  } else if (isBuiltin && !isStationary) {
    interval = findInterval(t);
  }
  const bool ok = evalSingleNoThrow(*this, t, isStationary, interval,
                                    LinearConstraint::kNeedAllDerivatives, q, qd, qdd, qddd);
  if (ok && intervalHint != nullptr && interval >= 0) *intervalHint = interval;
  return ok;
}

void Parameterizer::evalPathPosition(const Vector& times, Vector& s, Vector& sd, Vector& sdd,
                                     Vector& sddd) const {
  if (!times.allFinite()) throw std::invalid_argument("Parameterizer: times must be finite.");
  evalPathPositionImpl(times, s, sd, sdd, sddd);
}

void Parameterizer::evalPathPositionSingle(value_type t, value_type& s, value_type& sd,
                                           value_type& sdd, value_type& sddd) const {
  if (!std::isfinite(t)) throw std::invalid_argument("Parameterizer: time must be finite.");
  evalPathPositionSingleImpl(t, s, sd, sdd, sddd);
}

bool Parameterizer::validate() const {
  if ((m_vs.array() < 0).any() || !m_vs.allFinite()) return false;
  const Eigen::Index n = m_gridpoints.size();
  if (((m_gridpoints.tail(n - 1) - m_gridpoints.head(n - 1)).array() <= 0).any()) return false;
  if ((m_vs.segment(1, n - 2).array() <= 0).any()) return false;
  const Vector& ts = times();
  if (!ts.allFinite()) return false;
  return validateImpl();
}

void Parameterizer::evalPathPositionSingleImpl(value_type t, value_type& s, value_type& sd,
                                               value_type& sdd, value_type& sddd) const {
  Vector ts(1), sv, sdv, sddv, sdddv;
  ts[0] = t;
  evalPathPosition(ts, sv, sdv, sddv, sdddv);
  s = sv[0];
  sd = sdv[0];
  sdd = sddv[0];
  sddd = sdddv[0];
}

value_type Parameterizer::timeAtPathPositionImpl(value_type s) const {
  if (!std::isfinite(s))
    throw std::invalid_argument("timeAtPathPosition: the path position must be finite.");
  const Vector& g = m_gridpoints;
  const Vector& ts = times();
  const Eigen::Index n = g.size();
  const value_type margin = 1e-9 * (g[n - 1] - g[0]);
  if (s < g[0] - margin || s > g[n - 1] + margin) {
    std::ostringstream oss;
    oss << "timeAtPathPosition: the path position " << s << " is outside the path interval ["
        << g[0] << ", " << g[n - 1] << "].";
    throw std::invalid_argument(oss.str());
  }
  if (s <= g[0]) return ts[0];
  s = std::min(s, g[n - 1]);
  const Eigen::Index k =
      static_cast<Eigen::Index>(std::lower_bound(g.data() + 1, g.data() + n, s) - g.data()) - 1;
  // Return exact gridpoint time (near rest, bisection could land earlier within roundoff).
  if (s == g[k + 1]) return ts[k + 1];
  value_type lo = ts[k], hi = ts[k + 1];
  value_type sAt, sd, sdd, sddd;
  for (int it = 0; it < 200 && hi - lo > 4 * std::numeric_limits<value_type>::epsilon() *
                                             std::max(std::abs(hi), value_type(1));
       ++it) {
    const value_type mid = 0.5 * (lo + hi);
    evalPathPositionSingle(mid, sAt, sd, sdd, sddd);
    (sAt >= s ? hi : lo) = mid;
  }
  return hi;
}

Vector Parameterizer::timesAtPathPositions(const Vector& positions) const {
  Vector times(positions.size());
  for (Eigen::Index i = 0; i < positions.size(); ++i) times[i] = timeAtPathPosition(positions[i]);
  return times;
}

Eigen::Index Parameterizer::findInterval(value_type t) const {
  const Vector& ts = times();
  const Eigen::Index n = ts.size();
  const value_type* begin = ts.data();
  const value_type* it = std::upper_bound(begin + 1, begin + n - 1, t);
  return static_cast<Eigen::Index>(it - begin) - 1;
}

Eigen::Index Parameterizer::findInterval(value_type t, Eigen::Index hint) const {
  const Vector& ts = times();
  const Eigen::Index last = ts.size() - 2;
  // Interval k holds the times from ts[k] up to, but not including,
  // ts[k + 1]; the first and the last one also hold the times outside.
  auto contains = [&](Eigen::Index k) {
    return (k == 0 || ts[k] <= t) && (k == last || t < ts[k + 1]);
  };
  if (contains(hint)) return hint;
  if (hint < last && contains(hint + 1)) return hint + 1;
  return findInterval(t);
}

void Parameterizer::evalDerivatives(const Vector& times, Vectors& q, Vectors& qd, Vectors& qdd,
                                    Vectors& qddd) const {
  Vector s, sd, sdd, sddd;
  evalPathPosition(times, s, sd, sdd, sddd);
  if (const auto* pp = exactPiecewisePoly(*m_path)) {
    const std::size_t n = static_cast<std::size_t>(times.size());
    q.resize(n);
    qd.resize(n);
    qdd.resize(n);
    qddd.resize(n);
    forEachPolySegment(pp->breakpoints(), s, [&](Eigen::Index i, std::size_t seg, value_type pos) {
      const std::size_t k = static_cast<std::size_t>(i);
      if (q[k].size() != m_configSize) q[k].resize(m_configSize);
      if (qd[k].size() != m_dof) qd[k].resize(m_dof);
      if (qdd[k].size() != m_dof) qdd[k].resize(m_dof);
      if (qddd[k].size() != m_dof) qddd[k].resize(m_dof);
      evalPolyDerivsAt(*pp, seg, pos, sd[i], sdd[i], sddd[i], q[k].data(), qd[k].data(),
                       qdd[k].data(), qddd[k].data());
    });
    return;
  }
  m_path->evalInto(s, 0, q);
  m_path->evalInto(s, 1, qd);    // q'
  m_path->evalInto(s, 2, qdd);   // q''
  m_path->evalInto(s, 3, qddd);  // q'''
  // Chain rule in place: highest order first so lower-order buffers still hold q', q''.
  for (Eigen::Index i = 0; i < times.size(); ++i) {
    const value_type sd2 = sd[i] * sd[i];
    qddd[i] = qddd[i] * (sd2 * sd[i]) + qdd[i] * (3 * sd[i] * sdd[i]) + qd[i] * sddd[i];
    qdd[i] = qdd[i] * sd2 + qd[i] * sdd[i];
    qd[i] *= sd[i];
  }
}

void Parameterizer::evalDerivatives(const Vector& times, Eigen::Ref<Matrix> q,
                                    Eigen::Ref<Matrix> qd, Eigen::Ref<Matrix> qdd,
                                    Eigen::Ref<Matrix> qddd, Vector* positions) const {
  detail::evalDerivativesMasked(*this, times, LinearConstraint::kNeedAllDerivatives, q, qd, qdd,
                                qddd, positions);
}

void detail::ParameterizerAccess::evalPathPosition(const Parameterizer& traj,
                                                   const Eigen::Ref<const Vector>& times,
                                                   const Eigen::Index* intervals, bool needSddd,
                                                   PathPositionScratch& scratch) {
  if (intervals != nullptr) {
    if (typeid(traj) == typeid(parameterizer::ConstAccel)) {
      evalConstAccel(static_cast<const parameterizer::ConstAccel&>(traj), times, intervals,
                     needSddd, scratch);
      return;
    }
    if (typeid(traj) == typeid(parameterizer::QuinticSpline)) {
      evalQuintic(static_cast<const parameterizer::QuinticSpline&>(traj), times, intervals,
                  scratch);
      return;
    }
  }
  scratch.times = times;
  traj.evalPathPosition(scratch.times, scratch.s, scratch.sd, scratch.sdd, scratch.sddd);
}

void detail::evalDerivativesMasked(const Parameterizer& traj, const Eigen::Ref<const Vector>& times,
                                   const Eigen::Index* intervals, unsigned mask,
                                   Eigen::Ref<Matrix> q, Eigen::Ref<Matrix> qd,
                                   Eigen::Ref<Matrix> qdd, Eigen::Ref<Matrix> qddd,
                                   PathPositionScratch& scratch, bool needSddd) {
  const Eigen::Index n = times.size();
  const unsigned m = mask & LinearConstraint::kNeedAllDerivatives;
  const bool needQ = m & LinearConstraint::kNeedQ, needQd = m & LinearConstraint::kNeedQd,
             needQdd = m & LinearConstraint::kNeedQdd, needQddd = m & LinearConstraint::kNeedQddd;
  if (q.rows() != (needQ ? traj.configSize() : 0) || q.cols() != n ||
      qd.rows() != (needQd ? traj.dof() : 0) || qd.cols() != n ||
      qdd.rows() != (needQdd ? traj.dof() : 0) || qdd.cols() != n ||
      qddd.rows() != (needQddd ? traj.dof() : 0) || qddd.cols() != n)
    throw std::invalid_argument(
        "Parameterizer::evalDerivatives: output matrix dimensions must match dof and times.");
  if (!times.allFinite()) throw std::invalid_argument("Parameterizer: times must be finite.");

  ParameterizerAccess::evalPathPosition(traj, times, intervals, needQddd || needSddd, scratch);
  if (m == 0) return;
  const Vector &s = scratch.s, &sd = scratch.sd, &sdd = scratch.sdd, &sddd = scratch.sddd;
  const bool needP1 = needQd || needQdd || needQddd, needP2 = needQdd || needQddd;
  const GeometricPath& path = *traj.geometricPath();
  if (const auto* pp = exactPiecewisePoly(path)) {
    const Eigen::Index sq = q.outerStride(), sqd = qd.outerStride(), sqdd = qdd.outerStride(),
                       sqddd = qddd.outerStride();
    forEachPolySegment(pp->breakpoints(), s, [&](Eigen::Index i, std::size_t seg, value_type pos) {
      evalPolyDerivsAt(
          *pp, seg, pos, needP1 ? sd[i] : 0, needP2 ? sdd[i] : 0, needQddd ? sddd[i] : 0,
          needQ ? q.data() + i * sq : nullptr, needQd ? qd.data() + i * sqd : nullptr,
          needQdd ? qdd.data() + i * sqdd : nullptr, needQddd ? qddd.data() + i * sqddd : nullptr);
    });
    return;
  }
  const Eigen::Index dof = traj.dof();
  if (needQ) path.evalColumns(s, 0, q);
  if (needP1) {
    if (!needQd) scratch.p1.resize(dof, n);
    path.evalColumns(s, 1, needQd ? qd : Eigen::Ref<Matrix>(scratch.p1));
  }
  if (needP2) {
    if (!needQdd) scratch.p2.resize(dof, n);
    path.evalColumns(s, 2, needQdd ? qdd : Eigen::Ref<Matrix>(scratch.p2));
  }
  if (needQddd) path.evalColumns(s, 3, qddd);
  if (!needP1) return;
  const Eigen::Ref<const Matrix> p1Mat =
      needQd ? Eigen::Ref<const Matrix>(qd) : Eigen::Ref<const Matrix>(scratch.p1);
  const Eigen::Ref<const Matrix> p2Mat =
      needQdd ? Eigen::Ref<const Matrix>(qdd) : Eigen::Ref<const Matrix>(scratch.p2);
  for (Eigen::Index i = 0; i < n; ++i) {
    const value_type sdI = sd[i];
    if (needQddd)
      qddd.col(i) = qddd.col(i) * (sdI * sdI * sdI) + p2Mat.col(i) * (3 * sdI * sdd[i]) +
                    p1Mat.col(i) * sddd[i];
    if (needQdd) qdd.col(i) = qdd.col(i) * (sdI * sdI) + p1Mat.col(i) * sdd[i];
    if (needQd) qd.col(i) *= sdI;
  }
}

void detail::evalDerivativesMasked(const Parameterizer& traj, const Vector& times, unsigned mask,
                                   Eigen::Ref<Matrix> q, Eigen::Ref<Matrix> qd,
                                   Eigen::Ref<Matrix> qdd, Eigen::Ref<Matrix> qddd,
                                   Vector* positions) {
  PathPositionScratch scratch;
  evalDerivativesMasked(traj, times, nullptr, mask, q, qd, qdd, qddd, scratch);
  if (positions) positions->swap(scratch.s);
}

void detail::ParameterizerAccess::evalPathPositionSingleInInterval(
    const Parameterizer& traj, value_type time, Eigen::Index interval, value_type& s,
    value_type& sd, value_type& sdd, value_type& sddd) {
  if (interval >= 0) {
    if (typeid(traj) == typeid(parameterizer::ConstAccel)) {
      evalConstAccelSingle(static_cast<const parameterizer::ConstAccel&>(traj), time, interval, s,
                           sd, sdd, sddd);
      return;
    }
    if (typeid(traj) == typeid(parameterizer::QuinticSpline)) {
      evalQuinticSingle(static_cast<const parameterizer::QuinticSpline&>(traj), time, interval, s,
                        sd, sdd, sddd);
      return;
    }
  }
  traj.evalPathPositionSingle(time, s, sd, sdd, sddd);
}

void detail::evalDerivativesSingleInInterval(const Parameterizer& traj, value_type time,
                                             Eigen::Index interval, unsigned mask,
                                             Eigen::Ref<Vector> q, Eigen::Ref<Vector> qd,
                                             Eigen::Ref<Vector> qdd, Eigen::Ref<Vector> qddd) {
  if (!std::isfinite(time)) throw std::invalid_argument("Parameterizer: time must be finite.");
  const unsigned m = mask & LinearConstraint::kNeedAllDerivatives;
  const bool needQ = m & LinearConstraint::kNeedQ, needQd = m & LinearConstraint::kNeedQd,
             needQdd = m & LinearConstraint::kNeedQdd, needQddd = m & LinearConstraint::kNeedQddd;
  if (q.size() != (needQ ? traj.configSize() : 0) || qd.size() != (needQd ? traj.dof() : 0) ||
      qdd.size() != (needQdd ? traj.dof() : 0) || qddd.size() != (needQddd ? traj.dof() : 0))
    throw std::invalid_argument(
        "Parameterizer::evalDerivativesSingle: output buffer size mismatch.");
  if (m == 0) return;

  value_type s = 0, sd = 0, sdd = 0, sddd = 0;
  ParameterizerAccess::evalPathPositionSingleInInterval(traj, time, interval, s, sd, sdd, sddd);
  const GeometricPath& path = *traj.geometricPath();
  if (const auto* pp = exactPiecewisePoly(path)) {
    evalPolyDerivsAt(*pp, findPolySegment(pp->breakpoints(), s), s, sd, sdd, sddd,
                     needQ ? q.data() : nullptr, needQd ? qd.data() : nullptr,
                     needQdd ? qdd.data() : nullptr, needQddd ? qddd.data() : nullptr);
    return;
  }
  evalGenericPathDerivs(path, traj.dof(), s, sd, sdd, sddd, needQ, needQd, needQdd, needQddd, q, qd,
                        qdd, qddd);
}

void Parameterizer::evalDerivativesSingle(value_type t, Eigen::Ref<Vector> q, Eigen::Ref<Vector> qd,
                                          Eigen::Ref<Vector> qdd, Eigen::Ref<Vector> qddd) const {
  detail::evalDerivativesSingleInInterval(*this, t, -1, LinearConstraint::kNeedAllDerivatives, q,
                                          qd, qdd, qddd);
}

void Parameterizer::sampleAtCycle(value_type dt, Vector& times, Vectors& q, Vectors& qd,
                                  Vectors& qdd, Vectors& qddd) const {
  times = cycleTimes(dt);
  evalDerivatives(times, q, qd, qdd, qddd);
}

Vector Parameterizer::cycleTimes(value_type dt) const {
  if (!std::isfinite(dt) || !(dt > 0))
    throw std::invalid_argument(
        "Parameterizer::sampleAtCycle: cycle time dt must be finite and positive.");
  const value_type T = duration();
  if (!std::isfinite(T) || T < 0)
    throw std::logic_error(
        "Parameterizer::sampleAtCycle: trajectory duration must be finite and non-negative.");
  if (T == 0) return Vector::Zero(1);
  const value_type ratio = T / dt;
  if (!std::isfinite(ratio))
    throw std::invalid_argument(
        "Parameterizer::sampleAtCycle: cycle time dt is too small for trajectory duration.");
  const detail::QuantizedCycle qCycle = detail::quantizeCycleSteps(ratio);
  constexpr Eigen::Index maxSamples = 1000000;
  if (qCycle.steps >= maxSamples)
    throw std::invalid_argument(
        "Parameterizer::sampleAtCycle: more than one million samples requested.");
  const Eigen::Index K = static_cast<Eigen::Index>(qCycle.steps);
  Vector times(K + 1);
  for (Eigen::Index k = 0; k < K; ++k) times[k] = static_cast<value_type>(k) * dt;
  times[K] = qCycle.aligned ? static_cast<value_type>(K) * dt : T;
  return times;
}

Vectors Parameterizer::eval(const Vector& times, int order) const {
  if (order < 0 || order > 3)
    throw std::invalid_argument("Parameterizer: order must be in [0, 3].");
  const Eigen::Index dim = order == 0 ? m_configSize : m_dof;
  Matrix columns(dim, times.size());
  evalColumns(times, order, columns);
  Vectors out;
  out.reserve(static_cast<std::size_t>(times.size()));
  for (Eigen::Index i = 0; i < times.size(); ++i) out.emplace_back(columns.col(i));
  return out;
}

void Parameterizer::evalColumns(const Vector& times, int order, Eigen::Ref<Matrix> out) const {
  if (order < 0 || order > 3)
    throw std::invalid_argument("Parameterizer: order must be in [0, 3].");
  const Eigen::Index n = times.size();
  if (out.rows() != (order == 0 ? m_configSize : m_dof) || out.cols() != n)
    throw std::invalid_argument(
        "Parameterizer::evalColumns: output dimensions must match the requested order and times.");
  Matrix empty(0, n);
  auto pick = [&](int ord) -> Eigen::Ref<Matrix> {
    return order == ord ? out : Eigen::Ref<Matrix>(empty);
  };
  detail::evalDerivativesMasked(*this, times, 1u << order, pick(0), pick(1), pick(2), pick(3));
}

}  // namespace vegam
