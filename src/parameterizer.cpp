#include <vegam/geometric_path/piecewise_poly_path.hpp>
#include <vegam/parameterizer.hpp>
#include <vegam/parameterizer/const_accel.hpp>
#include <vegam/parameterizer/quintic_spline.hpp>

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

inline void evalPolyJointDerivs(const value_type* col, Eigen::Index rows, value_type tau,
                                value_type& p0, value_type& p1, value_type& p2, value_type& p3) {
  if (rows == 4) {
    const value_type c0 = col[0], c1 = col[1], c2 = col[2], c3 = col[3];
    p0 = ((c0 * tau + c1) * tau + c2) * tau + c3;
    p1 = ((3 * c0) * tau + 2 * c1) * tau + c2;
    p2 = (6 * c0) * tau + 2 * c1;
    p3 = 6 * c0;
    return;
  }
  value_type d0 = col[0], d1 = 0, d2 = 0, d3 = 0;
  for (Eigen::Index k = 1; k < rows; ++k) {
    d3 = d3 * tau + d2;
    d2 = d2 * tau + d1;
    d1 = d1 * tau + d0;
    d0 = d0 * tau + col[k];
  }
  p0 = d0;
  p1 = d1;
  p2 = 2 * d2;
  p3 = 6 * d3;
}

inline void evalPolyDerivsAt(const PiecewisePolyPath& pp, std::size_t seg, value_type pos,
                             value_type sd, value_type sdd, value_type sddd, value_type* qOut,
                             value_type* qdOut, value_type* qddOut, value_type* qdddOut) {
  const auto& breaks = pp.breakpoints();
  const value_type lo = breaks.front(), hi = breaks.back();
  const value_type* segData = pp.segmentCoefficients(seg).data();
  const Eigen::Index rows = static_cast<Eigen::Index>(pp.degree()) + 1;
  const Eigen::Index dof = pp.dof();
  if (pos < lo || pos > hi) {
    const value_type tau = std::clamp(pos, lo, hi) - breaks[seg];
    for (Eigen::Index j = 0; j < dof; ++j) {
      const value_type* col = segData + j * rows;
      value_type v = col[0];
      for (Eigen::Index k = 1; k < rows; ++k) v = v * tau + col[k];
      qOut[j] = v;
    }
    std::fill_n(qdOut, dof, value_type(0));
    std::fill_n(qddOut, dof, value_type(0));
    std::fill_n(qdddOut, dof, value_type(0));
    return;
  }
  const value_type tau = pos - breaks[seg];
  const value_type sd2 = sd * sd;
  const value_type sd3 = sd2 * sd;
  const value_type c32 = 3 * sd * sdd;
  for (Eigen::Index j = 0; j < dof; ++j) {
    value_type p0, p1, p2, p3;
    evalPolyJointDerivs(segData + j * rows, rows, tau, p0, p1, p2, p3);
    qOut[j] = p0;
    qdOut[j] = p1 * sd;
    qddOut[j] = p2 * sd2 + p1 * sdd;
    qdddOut[j] = p3 * sd3 + p2 * c32 + p1 * sddd;
  }
}

inline void evalPolyOrderAt(const PiecewisePolyPath& pp, std::size_t seg, value_type pos,
                            value_type sd, value_type sdd, value_type sddd, int order,
                            value_type* out) {
  const auto& breaks = pp.breakpoints();
  const value_type lo = breaks.front(), hi = breaks.back();
  const value_type* segData = pp.segmentCoefficients(seg).data();
  const Eigen::Index rows = static_cast<Eigen::Index>(pp.degree()) + 1;
  const Eigen::Index dof = pp.dof();
  if (pos < lo || pos > hi) {
    if (order > 0) {
      std::fill_n(out, dof, value_type(0));
      return;
    }
    pos = std::clamp(pos, lo, hi);
  }
  const value_type tau = pos - breaks[seg];
  if (order == 0) {
    if (rows == 4) {
      for (Eigen::Index j = 0; j < dof; ++j) {
        const value_type* col = segData + j * 4;
        out[j] = ((col[0] * tau + col[1]) * tau + col[2]) * tau + col[3];
      }
    } else {
      for (Eigen::Index j = 0; j < dof; ++j) {
        const value_type* col = segData + j * rows;
        value_type v = col[0];
        for (Eigen::Index k = 1; k < rows; ++k) v = v * tau + col[k];
        out[j] = v;
      }
    }
    return;
  }
  if (order == 1) {
    for (Eigen::Index j = 0; j < dof; ++j) {
      value_type p0, p1, p2, p3;
      evalPolyJointDerivs(segData + j * rows, rows, tau, p0, p1, p2, p3);
      out[j] = p1 * sd;
    }
    return;
  }
  const value_type sd2 = sd * sd;
  if (order == 2) {
    for (Eigen::Index j = 0; j < dof; ++j) {
      value_type p0, p1, p2, p3;
      evalPolyJointDerivs(segData + j * rows, rows, tau, p0, p1, p2, p3);
      out[j] = p2 * sd2 + p1 * sdd;
    }
    return;
  }
  const value_type sd3 = sd2 * sd;
  const value_type c32 = 3 * sd * sdd;
  for (Eigen::Index j = 0; j < dof; ++j) {
    value_type p0, p1, p2, p3;
    evalPolyJointDerivs(segData + j * rows, rows, tau, p0, p1, p2, p3);
    out[j] = p3 * sd3 + p2 * c32 + p1 * sddd;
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
  value_type s = 0, sd = 0, sdd = 0, sddd = 0;
  evalPathPositionSingle(t, s, sd, sdd, sddd);
  const Eigen::Index dim = order == 0 ? m_configSize : m_dof;
  Vector out(dim);
  if (const auto* pp = exactPiecewisePoly(*m_path)) {
    const std::size_t seg = findPolySegment(pp->breakpoints(), s);
    evalPolyOrderAt(*pp, seg, s, sd, sdd, sddd, order, out.data());
    return out;
  }
  m_path->evalInto(s, order, out);
  if (order == 0) return out;
  if (order == 1) {
    out *= sd;
    return out;
  }
  Vector q1(m_dof);
  m_path->evalInto(s, 1, q1);
  if (order == 2) {
    out = out * (sd * sd) + q1 * sdd;
    return out;
  }
  Vector q2(m_dof);
  m_path->evalInto(s, 2, q2);
  out = out * (sd * sd * sd) + q2 * (3 * sd * sdd) + q1 * sddd;
  return out;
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

namespace {

template <bool NeedQ, bool NeedQd, bool NeedQdd, bool NeedQddd>
void evalPolyBatchMasked(const PiecewisePolyPath& pp, const Vector& s, const Vector& sd,
                         const Vector& sdd, const Vector& sddd, Eigen::Ref<Matrix> q,
                         Eigen::Ref<Matrix> qd, Eigen::Ref<Matrix> qdd, Eigen::Ref<Matrix> qddd) {
  const auto& breaks = pp.breakpoints();
  const value_type lo = breaks.front(), hi = breaks.back();
  const Eigen::Index rows = static_cast<Eigen::Index>(pp.degree()) + 1;
  const Eigen::Index dof = pp.dof();
  const Eigen::Index sq = q.outerStride(), sqd = qd.outerStride(), sqdd = qdd.outerStride(),
                     sqddd = qddd.outerStride();
  value_type* const qBase = NeedQ ? q.data() : nullptr;
  value_type* const qdBase = NeedQd ? qd.data() : nullptr;
  value_type* const qddBase = NeedQdd ? qdd.data() : nullptr;
  value_type* const qdddBase = NeedQddd ? qddd.data() : nullptr;

  forEachPolySegment(breaks, s, [&](Eigen::Index i, std::size_t seg, value_type pos) {
    const value_type* const segData = pp.segmentCoefficients(seg).data();
    value_type* const qOut = NeedQ ? qBase + i * sq : nullptr;
    value_type* const qdOut = NeedQd ? qdBase + i * sqd : nullptr;
    value_type* const qddOut = NeedQdd ? qddBase + i * sqdd : nullptr;
    value_type* const qdddOut = NeedQddd ? qdddBase + i * sqddd : nullptr;

    if (pos < lo || pos > hi) {
      if constexpr (NeedQ) {
        const value_type tau = std::clamp(pos, lo, hi) - breaks[seg];
        for (Eigen::Index j = 0; j < dof; ++j) {
          const value_type* col = segData + j * rows;
          value_type v = col[0];
          for (Eigen::Index k = 1; k < rows; ++k) v = v * tau + col[k];
          qOut[j] = v;
        }
      }
      if constexpr (NeedQd) std::fill_n(qdOut, dof, value_type(0));
      if constexpr (NeedQdd) std::fill_n(qddOut, dof, value_type(0));
      if constexpr (NeedQddd) std::fill_n(qdddOut, dof, value_type(0));
      return;
    }

    const value_type tau = pos - breaks[seg];
    const value_type sdI = (NeedQd || NeedQdd || NeedQddd) ? sd[i] : value_type(0);
    const value_type sddI = (NeedQdd || NeedQddd) ? sdd[i] : value_type(0);
    const value_type sdddI = NeedQddd ? sddd[i] : value_type(0);
    const value_type sd2 = (NeedQdd || NeedQddd) ? sdI * sdI : value_type(0);
    const value_type sd3 = NeedQddd ? sd2 * sdI : value_type(0);
    const value_type c32 = NeedQddd ? 3 * sdI * sddI : value_type(0);

    if (rows == 4) {
      for (Eigen::Index j = 0; j < dof; ++j) {
        const value_type* col = segData + j * 4;
        const value_type c0 = col[0], c1 = col[1], c2 = col[2];
        if constexpr (NeedQ) qOut[j] = ((c0 * tau + c1) * tau + c2) * tau + col[3];
        if constexpr (NeedQd || NeedQdd || NeedQddd) {
          const value_type c0_3t = (3 * c0) * tau;
          const value_type c1_2 = 2 * c1;
          const value_type p1 = (c0_3t + c1_2) * tau + c2;
          if constexpr (NeedQd) qdOut[j] = p1 * sdI;
          if constexpr (NeedQdd || NeedQddd) {
            const value_type p2 = 2 * c0_3t + c1_2;
            if constexpr (NeedQdd) qddOut[j] = p2 * sd2 + p1 * sddI;
            if constexpr (NeedQddd) qdddOut[j] = (6 * c0) * sd3 + p2 * c32 + p1 * sdddI;
          }
        }
      }
      return;
    }

    for (Eigen::Index j = 0; j < dof; ++j) {
      const value_type* col = segData + j * rows;
      value_type d0 = col[0], d1 = 0, d2 = 0, d3 = 0;
      for (Eigen::Index k = 1; k < rows; ++k) {
        if constexpr (NeedQddd) d3 = d3 * tau + d2;
        if constexpr (NeedQdd || NeedQddd) d2 = d2 * tau + d1;
        if constexpr (NeedQd || NeedQdd || NeedQddd) d1 = d1 * tau + d0;
        d0 = d0 * tau + col[k];
      }
      if constexpr (NeedQ) qOut[j] = d0;
      if constexpr (NeedQd) qdOut[j] = d1 * sdI;
      if constexpr (NeedQdd) qddOut[j] = (2 * d2) * sd2 + d1 * sddI;
      if constexpr (NeedQddd) qdddOut[j] = (6 * d3) * sd3 + (2 * d2) * c32 + d1 * sdddI;
    }
  });
}

void evalPolyBatchMaskedRuntime(const PiecewisePolyPath& pp, const Vector& s, const Vector& sd,
                                const Vector& sdd, const Vector& sddd, unsigned mask,
                                Eigen::Ref<Matrix> q, Eigen::Ref<Matrix> qd, Eigen::Ref<Matrix> qdd,
                                Eigen::Ref<Matrix> qddd) {
  const bool needQ = (mask & LinearConstraint::kNeedQ) != 0;
  const bool needQd = (mask & LinearConstraint::kNeedQd) != 0;
  const bool needQdd = (mask & LinearConstraint::kNeedQdd) != 0;
  const bool needQddd = (mask & LinearConstraint::kNeedQddd) != 0;
  const auto& breaks = pp.breakpoints();
  const value_type lo = breaks.front(), hi = breaks.back();
  const Eigen::Index rows = static_cast<Eigen::Index>(pp.degree()) + 1;
  const Eigen::Index dof = pp.dof();
  const Eigen::Index sq = q.outerStride(), sqd = qd.outerStride(), sqdd = qdd.outerStride(),
                     sqddd = qddd.outerStride();
  value_type* const qBase = needQ ? q.data() : nullptr;
  value_type* const qdBase = needQd ? qd.data() : nullptr;
  value_type* const qddBase = needQdd ? qdd.data() : nullptr;
  value_type* const qdddBase = needQddd ? qddd.data() : nullptr;

  forEachPolySegment(breaks, s, [&](Eigen::Index i, std::size_t seg, value_type pos) {
    const value_type* const segData = pp.segmentCoefficients(seg).data();
    if (pos < lo || pos > hi) {
      if (needQ) {
        const value_type tau = std::clamp(pos, lo, hi) - breaks[seg];
        value_type* qOut = qBase + i * sq;
        for (Eigen::Index j = 0; j < dof; ++j) {
          const value_type* col = segData + j * rows;
          value_type v = col[0];
          for (Eigen::Index k = 1; k < rows; ++k) v = v * tau + col[k];
          qOut[j] = v;
        }
      }
      if (needQd) std::fill_n(qdBase + i * sqd, dof, value_type(0));
      if (needQdd) std::fill_n(qddBase + i * sqdd, dof, value_type(0));
      if (needQddd) std::fill_n(qdddBase + i * sqddd, dof, value_type(0));
      return;
    }
    const value_type tau = pos - breaks[seg];
    const value_type sdI = (needQd || needQdd || needQddd) ? sd[i] : value_type(0);
    const value_type sddI = (needQdd || needQddd) ? sdd[i] : value_type(0);
    const value_type sdddI = needQddd ? sddd[i] : value_type(0);
    const value_type sd2 = (needQdd || needQddd) ? sdI * sdI : value_type(0);
    const value_type sd3 = needQddd ? sd2 * sdI : value_type(0);
    const value_type c32 = needQddd ? 3 * sdI * sddI : value_type(0);
    for (Eigen::Index j = 0; j < dof; ++j) {
      value_type p0, p1, p2, p3;
      evalPolyJointDerivs(segData + j * rows, rows, tau, p0, p1, p2, p3);
      if (needQ) qBase[i * sq + j] = p0;
      if (needQd) qdBase[i * sqd + j] = p1 * sdI;
      if (needQdd) qddBase[i * sqdd + j] = p2 * sd2 + p1 * sddI;
      if (needQddd) qdddBase[i * sqddd + j] = p3 * sd3 + p2 * c32 + p1 * sdddI;
    }
  });
}

}  // namespace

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
                                   PathPositionScratch& scratch) {
  const Eigen::Index n = times.size();
  const unsigned m = mask & LinearConstraint::kNeedAllDerivatives;
  const bool needQ = (m & LinearConstraint::kNeedQ) != 0;
  const bool needQd = (m & LinearConstraint::kNeedQd) != 0;
  const bool needQdd = (m & LinearConstraint::kNeedQdd) != 0;
  const bool needQddd = (m & LinearConstraint::kNeedQddd) != 0;
  const Eigen::Index wantQ = needQ ? traj.configSize() : 0;
  const Eigen::Index wantQd = needQd ? traj.dof() : 0;
  const Eigen::Index wantQdd = needQdd ? traj.dof() : 0;
  const Eigen::Index wantQddd = needQddd ? traj.dof() : 0;
  if (q.rows() != wantQ || q.cols() != n || qd.rows() != wantQd || qd.cols() != n ||
      qdd.rows() != wantQdd || qdd.cols() != n || qddd.rows() != wantQddd || qddd.cols() != n)
    throw std::invalid_argument(
        "Parameterizer::evalDerivatives: output matrix dimensions must match dof and times.");

  ParameterizerAccess::evalPathPosition(traj, times, intervals, needQddd, scratch);
  const Vector& s = scratch.s;
  const Vector& sd = scratch.sd;
  const Vector& sdd = scratch.sdd;
  const Vector& sddd = scratch.sddd;
  if (m != 0) {
    const GeometricPath& path = *traj.geometricPath();
    if (const auto* pp = exactPiecewisePoly(path)) {
      switch (m) {
        case LinearConstraint::kNeedQd:
          evalPolyBatchMasked<false, true, false, false>(*pp, s, sd, sdd, sddd, q, qd, qdd, qddd);
          break;
        case LinearConstraint::kNeedQdd:
          evalPolyBatchMasked<false, false, true, false>(*pp, s, sd, sdd, sddd, q, qd, qdd, qddd);
          break;
        case LinearConstraint::kNeedQddd:
          evalPolyBatchMasked<false, false, false, true>(*pp, s, sd, sdd, sddd, q, qd, qdd, qddd);
          break;
        case LinearConstraint::kNeedQd | LinearConstraint::kNeedQdd:
          evalPolyBatchMasked<false, true, true, false>(*pp, s, sd, sdd, sddd, q, qd, qdd, qddd);
          break;
        case LinearConstraint::kNeedQd | LinearConstraint::kNeedQdd | LinearConstraint::kNeedQddd:
          evalPolyBatchMasked<false, true, true, true>(*pp, s, sd, sdd, sddd, q, qd, qdd, qddd);
          break;
        case LinearConstraint::kNeedQ | LinearConstraint::kNeedQd:
          evalPolyBatchMasked<true, true, false, false>(*pp, s, sd, sdd, sddd, q, qd, qdd, qddd);
          break;
        case LinearConstraint::kNeedQ | LinearConstraint::kNeedQd | LinearConstraint::kNeedQdd:
          evalPolyBatchMasked<true, true, true, false>(*pp, s, sd, sdd, sddd, q, qd, qdd, qddd);
          break;
        case LinearConstraint::kNeedAllDerivatives:
          evalPolyBatchMasked<true, true, true, true>(*pp, s, sd, sdd, sddd, q, qd, qdd, qddd);
          break;
        default:
          evalPolyBatchMaskedRuntime(*pp, s, sd, sdd, sddd, m, q, qd, qdd, qddd);
          break;
      }
    } else {
      const Eigen::Index dof = traj.dof();
      if (needQ) path.evalColumns(s, 0, q);
      const bool needP1 = needQd || needQdd || needQddd;
      const bool needP2 = needQdd || needQddd;
      if (needP1) {
        if (needQd) {
          path.evalColumns(s, 1, qd);
        } else {
          scratch.p1.resize(dof, n);
          path.evalColumns(s, 1, scratch.p1);
        }
      }
      if (needP2) {
        if (needQdd) {
          path.evalColumns(s, 2, qdd);
        } else {
          scratch.p2.resize(dof, n);
          path.evalColumns(s, 2, scratch.p2);
        }
      }
      if (needQddd) path.evalColumns(s, 3, qddd);

      // Apply chain rule highest order first so lower-order buffers still hold q' and q''.
      if (needP1) {
        for (Eigen::Index i = 0; i < n; ++i) {
          const value_type sdI = sd[i];
          if (needQddd) {
            const Eigen::Ref<const Vector> p1 = needQd
                                                    ? Eigen::Ref<const Vector>(qd.col(i))
                                                    : Eigen::Ref<const Vector>(scratch.p1.col(i));
            const Eigen::Ref<const Vector> p2 = needQdd
                                                    ? Eigen::Ref<const Vector>(qdd.col(i))
                                                    : Eigen::Ref<const Vector>(scratch.p2.col(i));
            qddd.col(i) = qddd.col(i) * (sdI * sdI * sdI) + p2 * (3 * sdI * sdd[i]) + p1 * sddd[i];
          }
          if (needQdd) {
            const Eigen::Ref<const Vector> p1 = needQd
                                                    ? Eigen::Ref<const Vector>(qd.col(i))
                                                    : Eigen::Ref<const Vector>(scratch.p1.col(i));
            qdd.col(i) = qdd.col(i) * (sdI * sdI) + p1 * sdd[i];
          }
          if (needQd) qd.col(i) *= sdI;
        }
      }
    }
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
  if (typeid(traj) == typeid(parameterizer::ConstAccel)) {
    evalConstAccelSingle(static_cast<const parameterizer::ConstAccel&>(traj), time, interval, s, sd,
                         sdd, sddd);
    return;
  }
  if (typeid(traj) == typeid(parameterizer::QuinticSpline)) {
    evalQuinticSingle(static_cast<const parameterizer::QuinticSpline&>(traj), time, interval, s, sd,
                      sdd, sddd);
    return;
  }
  traj.evalPathPositionSingle(time, s, sd, sdd, sddd);
}

void detail::evalDerivativesSingleInInterval(const Parameterizer& traj, value_type time,
                                             Eigen::Index interval, unsigned mask,
                                             Eigen::Ref<Vector> q, Eigen::Ref<Vector> qd,
                                             Eigen::Ref<Vector> qdd, Eigen::Ref<Vector> qddd) {
  const unsigned m = mask & LinearConstraint::kNeedAllDerivatives;
  const bool needQ = (m & LinearConstraint::kNeedQ) != 0;
  const bool needQd = (m & LinearConstraint::kNeedQd) != 0;
  const bool needQdd = (m & LinearConstraint::kNeedQdd) != 0;
  const bool needQddd = (m & LinearConstraint::kNeedQddd) != 0;
  const Eigen::Index wantQ = needQ ? traj.configSize() : 0;
  const Eigen::Index wantQd = needQd ? traj.dof() : 0;
  const Eigen::Index wantQdd = needQdd ? traj.dof() : 0;
  const Eigen::Index wantQddd = needQddd ? traj.dof() : 0;
  if (q.size() != wantQ || qd.size() != wantQd || qdd.size() != wantQdd || qddd.size() != wantQddd)
    throw std::invalid_argument(
        "Parameterizer::evalDerivativesSingle: output buffer size mismatch.");
  if (m == 0) return;

  value_type s = 0, sd = 0, sdd = 0, sddd = 0;
  ParameterizerAccess::evalPathPositionSingleInInterval(traj, time, interval, s, sd, sdd, sddd);
  const GeometricPath& path = *traj.geometricPath();
  if (const auto* pp = exactPiecewisePoly(path)) {
    const std::size_t seg = findPolySegment(pp->breakpoints(), s);
    const auto& breaks = pp->breakpoints();
    const value_type lo = breaks.front(), hi = breaks.back();
    const value_type* segData = pp->segmentCoefficients(seg).data();
    const Eigen::Index rows = static_cast<Eigen::Index>(pp->degree()) + 1;
    const Eigen::Index dof = pp->dof();
    if (s < lo || s > hi) {
      if (needQ) {
        const value_type tau = std::clamp(s, lo, hi) - breaks[seg];
        for (Eigen::Index j = 0; j < dof; ++j) {
          const value_type* col = segData + j * rows;
          value_type v = col[0];
          for (Eigen::Index k = 1; k < rows; ++k) v = v * tau + col[k];
          q[j] = v;
        }
      }
      if (needQd) qd.setZero();
      if (needQdd) qdd.setZero();
      if (needQddd) qddd.setZero();
      return;
    }
    const value_type tau = s - breaks[seg];
    const value_type sd2 = sd * sd;
    const value_type sd3 = sd2 * sd;
    const value_type c32 = 3 * sd * sdd;
    for (Eigen::Index j = 0; j < dof; ++j) {
      value_type p0, p1, p2, p3;
      evalPolyJointDerivs(segData + j * rows, rows, tau, p0, p1, p2, p3);
      if (needQ) q[j] = p0;
      if (needQd) qd[j] = p1 * sd;
      if (needQdd) qdd[j] = p2 * sd2 + p1 * sdd;
      if (needQddd) qddd[j] = p3 * sd3 + p2 * c32 + p1 * sddd;
    }
    return;
  }
  const Eigen::Index dof = traj.dof();
  if (needQ) path.evalInto(s, 0, q);
  const bool needP1 = needQd || needQdd || needQddd;
  const bool needP2 = needQdd || needQddd;
  Vector p1Buf, p2Buf;
  if (needP1) {
    if (needQd) {
      path.evalInto(s, 1, qd);
    } else {
      p1Buf.resize(dof);
      path.evalInto(s, 1, p1Buf);
    }
  }
  if (needP2) {
    if (needQdd) {
      path.evalInto(s, 2, qdd);
    } else {
      p2Buf.resize(dof);
      path.evalInto(s, 2, p2Buf);
    }
  }
  if (needQddd) path.evalInto(s, 3, qddd);
  if (needP1) {
    const value_type sd2 = (needQdd || needQddd) ? sd * sd : value_type(0);
    const value_type sd3 = needQddd ? sd2 * sd : value_type(0);
    const value_type c32 = needQddd ? 3 * sd * sdd : value_type(0);
    for (Eigen::Index j = 0; j < dof; ++j) {
      const value_type q1 = needQd ? qd[j] : p1Buf[j];
      const value_type q2 = needP2 ? (needQdd ? qdd[j] : p2Buf[j]) : value_type(0);
      if (needQddd) qddd[j] = qddd[j] * sd3 + q2 * c32 + q1 * sddd;
      if (needQdd) qdd[j] = q2 * sd2 + q1 * sdd;
      if (needQd) qd[j] = q1 * sd;
    }
  }
}

void Parameterizer::evalDerivativesSingle(value_type t, Eigen::Ref<Vector> q, Eigen::Ref<Vector> qd,
                                          Eigen::Ref<Vector> qdd, Eigen::Ref<Vector> qddd) const {
  if (q.size() != m_configSize || qd.size() != m_dof || qdd.size() != m_dof || qddd.size() != m_dof)
    throw std::invalid_argument(
        "Parameterizer::evalDerivativesSingle: output buffer size mismatch.");
  value_type s = 0, sd = 0, sdd = 0, sddd = 0;
  evalPathPositionSingle(t, s, sd, sdd, sddd);
  if (const auto* pp = exactPiecewisePoly(*m_path)) {
    const std::size_t seg = findPolySegment(pp->breakpoints(), s);
    evalPolyDerivsAt(*pp, seg, s, sd, sdd, sddd, q.data(), qd.data(), qdd.data(), qddd.data());
    return;
  }
  m_path->evalInto(s, 0, q);
  m_path->evalInto(s, 1, qd);
  m_path->evalInto(s, 2, qdd);
  m_path->evalInto(s, 3, qddd);
  const value_type sd2 = sd * sd;
  const value_type sd3 = sd2 * sd;
  const value_type c32 = 3 * sd * sdd;
  for (Eigen::Index j = 0; j < m_dof; ++j) {
    const value_type q1 = qd[j];
    const value_type q2 = qdd[j];
    const value_type q3 = qddd[j];
    qd[j] = q1 * sd;
    qdd[j] = q2 * sd2 + q1 * sdd;
    qddd[j] = q3 * sd3 + q2 * c32 + q1 * sddd;
  }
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
  Vector s, sd, sdd, sddd;
  evalPathPosition(times, s, sd, sdd, sddd);
  if (const auto* pp = exactPiecewisePoly(*m_path)) {
    const Eigen::Index stride = out.outerStride();
    value_type* base = out.data();
    forEachPolySegment(pp->breakpoints(), s, [&](Eigen::Index i, std::size_t seg, value_type pos) {
      evalPolyOrderAt(*pp, seg, pos, sd[i], sdd[i], sddd[i], order, base + i * stride);
    });
    return;
  }
  // Only request the derivatives needed for this order, including for Python paths.
  Matrix q1, q2;
  if (order >= 2) {
    q1.resize(m_dof, n);
    m_path->evalColumns(s, 1, q1);
  }
  if (order == 3) {
    q2.resize(m_dof, n);
    m_path->evalColumns(s, 2, q2);
  }
  m_path->evalColumns(s, order, out);
  if (order == 1) {
    for (Eigen::Index i = 0; i < n; ++i) out.col(i) *= sd[i];
  } else if (order == 2) {
    for (Eigen::Index i = 0; i < n; ++i)
      out.col(i) = out.col(i) * (sd[i] * sd[i]) + q1.col(i) * sdd[i];
  } else if (order == 3) {
    for (Eigen::Index i = 0; i < n; ++i)
      out.col(i) = out.col(i) * (sd[i] * sd[i] * sd[i]) + q2.col(i) * (3 * sd[i] * sdd[i]) +
                   q1.col(i) * sddd[i];
  }
}

}  // namespace vegam
