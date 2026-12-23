// Ideas from intrinsic-core (https://github.com/intrinsic-ai/intrinsic-core):
// the iterative limit enforcement, which tightens the overshooting limits and
// solves again.
// No code from intrinsic-core is included.

#include "algorithm/toppra3_core.hpp"

#include "log_internal.hpp"

#include "toppra3_types.hpp"

#include "hard_constraint_rows.hpp"
#include "tolerances.hpp"
#include "constraint/path_derivative_cache.hpp"
#include "constraint/raw_params.hpp"
#include "parameterizer/quintic_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vegam/constraint/joint_acceleration.hpp>
#include <vegam/geometric_path/piecewise_poly_path.hpp>
#include <vegam/parameterizer.hpp>

namespace vegam {
namespace algorithm {
namespace {
// Penalize a change in jerk within an interval less than the same jump at a gridpoint.
constexpr value_type kJerkRampWeight = 0.5;

// Evaluate 1st, 2nd, and 3rd derivatives of a single PiecewisePolyPath segment in one pass.
void evalPolyDerivs123(const PiecewisePolyPath& pp, std::size_t seg, value_type sPos, Vector& dq,
                       Vector& ddq, Vector& dddq) {
  const Eigen::Index dof = pp.dof();
  if (dq.size() != dof) dq.resize(dof);
  if (ddq.size() != dof) ddq.resize(dof);
  if (dddq.size() != dof) dddq.resize(dof);
  const int deg = pp.degree();
  const value_type* segData = pp.segmentCoefficients(seg).data();
  const value_type tau = sPos - pp.breakpoints()[seg];
  if (deg == 3) {
    for (Eigen::Index j = 0; j < dof; ++j) {
      const value_type* col = segData + j * 4;
      const value_type c0 = col[0], c1 = col[1], c2 = col[2];
      dddq[j] = 6 * c0;
      ddq[j] = 6 * c0 * tau + 2 * c1;
      dq[j] = (3 * c0 * tau + 2 * c1) * tau + c2;
    }
    return;
  }
  if (deg == 6) {
    for (Eigen::Index j = 0; j < dof; ++j) {
      const value_type* col = segData + j * 7;
      const value_type c0 = col[0], c1 = col[1], c2 = col[2], c3 = col[3], c4 = col[4], c5 = col[5];
      dq[j] =
          (((((6 * c0 * tau + 5 * c1) * tau + 4 * c2) * tau + 3 * c3) * tau + 2 * c4) * tau) + c5;
      ddq[j] = ((((30 * c0 * tau + 20 * c1) * tau + 12 * c2) * tau + 6 * c3) * tau) + 2 * c4;
      dddq[j] = (((120 * c0 * tau + 60 * c1) * tau + 24 * c2) * tau) + 6 * c3;
    }
    return;
  }
  pp.evalInto(sPos, 1, dq);
  pp.evalInto(sPos, 2, ddq);
  pp.evalInto(sPos, 3, dddq);
}
}  // namespace

void Toppra3Core::thirdOrderRowEnd(value_type scaleLimit, value_type tight, value_type g,
                                   value_type fd, value_type& rhs, value_type& scale) {
  rhs = tightenedHeadroom(scaleLimit, tight, g, fd);
  if (rhs > 0)
    scale = rhs;
  else
    scale = std::max<value_type>({std::abs(g), std::abs(fd), 1.0});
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

value_type Toppra3Core::objective(const Vector& x, const Vector& a) const {
  const value_type wj = m_jerkRegularization, wa = m_accelerationRegularization;
  if (wj <= 0 && wa <= 0) return duration(x, a);
  // Add two L1 penalties to duration: changes in path jerk within intervals
  // and across gridpoints, and peak deviation of path acceleration from linear
  // interpolation between endpoints (T * |end - start| / 8 at the midpoint for
  // linear jerk).
  value_type Ttotal = 0, penalty = 0, previous = 0;
  for (Eigen::Index k = 0; k < m_N; ++k) {
    const value_type v0 = std::sqrt(std::max(x[k], 0.0));
    const value_type v1 = std::sqrt(std::max(x[k + 1], 0.0));
    const value_type T = vegam::detail::intervalDuration(m_deltas[k], v0, v1, a[k], a[k + 1]);
    if (!std::isfinite(T) || !(T > 0)) return infty;
    Ttotal += T;
    const value_type dv = (v1 - v0) / T;
    const value_type start = (6 * dv - 4 * a[k] - 2 * a[k + 1]) / T;
    const value_type end = (-6 * dv + 2 * a[k] + 4 * a[k + 1]) / T;
    if (k > 0) penalty += wj * m_jerkWeight[k] * std::abs(start - previous);
    penalty += (wj * kJerkRampWeight * 0.5 * (m_jerkWeight[k] + m_jerkWeight[k + 1]) +
                wa * 0.5 * (m_accelWeight[k] + m_accelWeight[k + 1]) * T / 8) *
               std::abs(end - start);
    previous = end;
  }
  return Ttotal + m_regularizationTime * penalty;
}

Toppra3Core::PathDerivatives Toppra3Core::pathDerivativesAt(Eigen::Index k, Eigen::Index p) const {
  const value_type theta = m_points[p].theta;
  if (theta <= 0) return {m_dq[k], m_ddq[k], m_dddqStart[k]};
  if (theta >= 1) return {m_dq[k + 1], m_ddq[k + 1], m_dddqEnd[k]};
  const Eigen::Index idx = m_interiorOfPoint[p];
  return {m_interiorCache->dq[idx], m_interiorCache->ddq[idx], m_interiorCache->dddq[idx]};
}

void Toppra3Core::prepareInteriorCache(const Vector& x, const Vector& a, bool useFloor,
                                       bool needConstraints) const {
  const Eigen::Index nInterior = m_interiorBegin.empty() ? 0 : m_interiorBegin[m_N];
  if (nInterior == 0) {
    m_interiorCache->s.resize(0);
    m_interiorCache->valid = true;
    m_interiorCache->constraintsValid = true;
    return;
  }
  const Vector& g = m_data.gridpoints;
  Vector& sNext = m_interiorCache->sScratch;
  sNext.resize(nInterior);
  for (Eigen::Index k = 0; k < m_N; ++k) {
    if (m_interiorBegin[k] == m_interiorBegin[k + 1]) continue;
    const value_type D = m_deltas[k];
    const value_type x0 = useFloor ? flooredX(x, k) : std::max(x[k], 0.0);
    const value_type x1 = useFloor ? flooredX(x, k + 1) : std::max(x[k + 1], 0.0);
    const value_type v0 = std::sqrt(x0), v1 = std::sqrt(x1);
    const value_type a0 = a[k], a1 = a[k + 1];
    const value_type T = vegam::detail::intervalDuration(D, v0, v1, a0, a1);
    const bool okT = std::isfinite(T) && T > 0;
    for (Eigen::Index p = m_pointBegin[k]; p < m_pointBegin[k + 1]; ++p) {
      const Eigen::Index idx = m_interiorOfPoint[p];
      if (idx < 0) continue;
      const ProfilePoint& c = m_points[p];
      value_type pos =
          okT ? (T * (c.sv0 * v0 + c.sv1 * v1) + T * T * (c.sa0 * a0 + c.sa1 * a1)) : (c.theta * D);
      pos = vegam::detail::insideInterval(pos, D);
      sNext[idx] = g[k] + pos;
    }
  }
  const bool sameS = m_interiorCache->valid && m_interiorCache->s.size() == nInterior &&
                     m_interiorCache->s == sNext;
  const bool canIncremental = m_interiorCache->valid && m_interiorCache->s.size() == nInterior &&
                              m_interiorCache->dq.size() == static_cast<std::size_t>(nInterior);
  bool incrementalPath = false;
  if (!sameS) {
    auto& changed = m_interiorCache->changedIdx;
    changed.clear();
    if (canIncremental) {
      for (Eigen::Index i = 0; i < nInterior; ++i)
        if (m_interiorCache->s[i] != sNext[i]) changed.push_back(i);
      incrementalPath =
          !changed.empty() && changed.size() * 2 < static_cast<std::size_t>(nInterior);
    }
    const auto* pp = dynamic_cast<const PiecewisePolyPath*>(m_path.get());
    const bool usePolyFast =
        pp != nullptr && m_intervalPolySeg.size() == static_cast<std::size_t>(m_N);
    auto evalAt = [&](Eigen::Index idx, value_type sPos, Vector& dqOut, Vector& ddqOut,
                      Vector& dddqOut) {
      const Eigen::Index k = m_interiorInterval[idx];
      const std::size_t ku = static_cast<std::size_t>(k);
      if (m_isStraight[ku]) {
        dqOut = m_dq[ku];
        ddqOut.setZero(m_path->dof());
        dddqOut.setZero(m_path->dof());
        return;
      }
      const Eigen::Index seg = m_intervalPolySeg[ku];
      if (seg >= 0) {
        evalPolyDerivs123(*pp, static_cast<std::size_t>(seg), sPos, dqOut, ddqOut, dddqOut);
      } else {
        const Eigen::Index dof = m_path->dof();
        if (dqOut.size() != dof) dqOut.resize(dof);
        if (ddqOut.size() != dof) ddqOut.resize(dof);
        if (dddqOut.size() != dof) dddqOut.resize(dof);
        pp->evalInto(sPos, 1, dqOut);
        pp->evalInto(sPos, 2, ddqOut);
        pp->evalInto(sPos, 3, dddqOut);
      }
    };
    if (incrementalPath) {
      const Eigen::Index nCh = static_cast<Eigen::Index>(changed.size());
      Vector& sCh = m_interiorCache->sChanged;
      sCh.resize(nCh);
      for (Eigen::Index j = 0; j < nCh; ++j) {
        const Eigen::Index idx = changed[static_cast<std::size_t>(j)];
        sCh[j] = sNext[idx];
        m_interiorCache->s[idx] = sNext[idx];
      }
      if (usePolyFast) {
        const std::size_t uCh = static_cast<std::size_t>(nCh);
        if (m_interiorCache->hasNonDirect) {
          m_interiorCache->dqChanged.resize(uCh);
          m_interiorCache->ddqChanged.resize(uCh);
          m_interiorCache->dddqChanged.resize(uCh);
        }
        for (Eigen::Index j = 0; j < nCh; ++j) {
          const Eigen::Index idx = changed[static_cast<std::size_t>(j)];
          const std::size_t idxu = static_cast<std::size_t>(idx);
          evalAt(idx, sCh[j], m_interiorCache->dq[idxu], m_interiorCache->ddq[idxu],
                 m_interiorCache->dddq[idxu]);
          if (m_interiorCache->hasNonDirect) {
            const std::size_t ju = static_cast<std::size_t>(j);
            m_interiorCache->dqChanged[ju] = m_interiorCache->dq[idxu];
            m_interiorCache->ddqChanged[ju] = m_interiorCache->ddq[idxu];
            m_interiorCache->dddqChanged[ju] = m_interiorCache->dddq[idxu];
          }
        }
      } else {
        m_path->evalInto(sCh, 1, m_interiorCache->dqChanged);
        m_path->evalInto(sCh, 2, m_interiorCache->ddqChanged);
        m_path->evalInto(sCh, 3, m_interiorCache->dddqChanged);
        for (Eigen::Index j = 0; j < nCh; ++j) {
          const std::size_t idx = static_cast<std::size_t>(changed[static_cast<std::size_t>(j)]);
          const std::size_t ju = static_cast<std::size_t>(j);
          m_interiorCache->dq[idx] = m_interiorCache->dqChanged[ju];
          m_interiorCache->ddq[idx] = m_interiorCache->ddqChanged[ju];
          m_interiorCache->dddq[idx] = m_interiorCache->dddqChanged[ju];
        }
      }
    } else {
      m_interiorCache->s.swap(sNext);
      if (usePolyFast) {
        const std::size_t uInt = static_cast<std::size_t>(nInterior);
        m_interiorCache->dq.resize(uInt);
        m_interiorCache->ddq.resize(uInt);
        m_interiorCache->dddq.resize(uInt);
        for (Eigen::Index i = 0; i < nInterior; ++i) {
          const std::size_t iu = static_cast<std::size_t>(i);
          evalAt(i, m_interiorCache->s[i], m_interiorCache->dq[iu], m_interiorCache->ddq[iu],
                 m_interiorCache->dddq[iu]);
        }
      } else {
        m_path->evalInto(m_interiorCache->s, 1, m_interiorCache->dq);
        m_path->evalInto(m_interiorCache->s, 2, m_interiorCache->ddq);
        m_path->evalInto(m_interiorCache->s, 3, m_interiorCache->dddq);
      }
    }
    m_interiorCache->valid = true;
  }
  // A jerk-only check can move the samples without evaluating second-order
  // rows. Only this call knows which positions changed since the last pass.
  const bool canPatchRows = incrementalPath && m_interiorCache->constraintsValid;
  if (!sameS) m_interiorCache->constraintsValid = false;
  if (needConstraints && !m_interiorCache->constraintsValid) {
    if (m_interiorCache->hasNonDirect) {
      // Variable-F rows can track a frame across the ordered samples (e.g.
      // ToolAccelerationNorm). Finite differences need one consistent frame.
      // Direct joint acceleration only updates position-dependent bounds.
      const auto& evals = m_interiorCache->evals;
      const auto pointwise = [](const InteriorConstraintEval& ev) {
        return ev.constantF || ev.directJointAccel;
      };
      const bool partial = canPatchRows && std::all_of(evals.begin(), evals.end(), pointwise);
      const auto& changed = m_interiorCache->changedIdx;
      const Eigen::Index nEval = partial ? static_cast<Eigen::Index>(changed.size()) : nInterior;
      const Vector& sEval = partial ? m_interiorCache->sChanged : m_interiorCache->s;
      const Vectors& dqEval = partial ? m_interiorCache->dqChanged : m_interiorCache->dq;
      const Vectors& ddqEval = partial ? m_interiorCache->ddqChanged : m_interiorCache->ddq;
      const vegam::detail::PathDerivativeCache pathData(*m_path, sEval, &dqEval, &ddqEval);
      const vegam::detail::PathDerivativeCacheScope cacheScope(&pathData);
      for (InteriorConstraintEval& ev : m_interiorCache->evals) {
        const ConstraintParams& prm = m_params[ev.paramIdx];
        const LinearConstraint& lc = *m_constraints[prm.cid];
        if (ev.directJointAccel) {
          if (ev.constantF) continue;
          // Position-dependent JointAcceleration: F = [I; -I] and c = 0
          // are known, so only the limit vector G(s) needs evaluation.
          const auto& acc = static_cast<const constraint::JointAcceleration&>(lc);
          const Eigen::Index dof = m_path->dof();
          if (!partial) ev.G.resize(static_cast<std::size_t>(nInterior));
          Vector lo(dof), hi(dof), scales;
          const bool scaled = acc.isScaled();
          if (scaled) acc.evalScales(sEval, scales);
          for (Eigen::Index j = 0; j < nEval; ++j) {
            const Eigen::Index dst = partial ? changed[static_cast<std::size_t>(j)] : j;
            if (scaled)
              acc.writeScaledBounds(scales[j], lo, hi);
            else
              acc.limitsInto(sEval[j], lo, hi);
            Vector& gi = ev.G[static_cast<std::size_t>(dst)];
            if (gi.size() != 2 * dof) gi.resize(2 * dof);
            gi.head(dof) = hi;
            gi.tail(dof) = -lo;
          }
          continue;
        }
        vegam::detail::computeRawParams(lc, *m_path, sEval, m_interiorCache->aScratch,
                                        m_interiorCache->bScratch, m_interiorCache->cScratch,
                                        m_interiorCache->FScratch, m_interiorCache->gScratch,
                                        m_interiorCache->uScratch, m_interiorCache->xScratch);
        const std::size_t nInt = static_cast<std::size_t>(nEval);
        const bool constF = ev.constantF;
        const std::size_t nF = constF ? 1 : nInt;
        if (m_interiorCache->aScratch.size() != nInt || m_interiorCache->bScratch.size() != nInt ||
            m_interiorCache->cScratch.size() != nInt || m_interiorCache->FScratch.size() != nF ||
            m_interiorCache->gScratch.size() != nF)
          throw std::invalid_argument("Constraint " + std::to_string(prm.cid) +
                                      ": wrong number of interior parameters.");
        if (!partial) {
          ev.Fa.resize(nInterior);
          ev.Fb.resize(nInterior);
          ev.Fc.resize(nInterior);
          ev.G.resize(nInterior);
        }
        for (Eigen::Index j = 0; j < nEval; ++j) {
          const Eigen::Index dst = partial ? changed[static_cast<std::size_t>(j)] : j;
          const std::size_t fk = constF ? 0 : static_cast<std::size_t>(j);
          if (!m_interiorCache->aScratch[j].allFinite() ||
              !m_interiorCache->bScratch[j].allFinite() ||
              !m_interiorCache->cScratch[j].allFinite() ||
              !m_interiorCache->FScratch[fk].allFinite() || m_interiorCache->gScratch[fk].hasNaN())
            throw std::invalid_argument("Constraint " + std::to_string(prm.cid) +
                                        ": interior parameter is not finite.");
          ev.Fa[dst].noalias() = m_interiorCache->FScratch[fk] * m_interiorCache->aScratch[j];
          ev.Fb[dst].noalias() = m_interiorCache->FScratch[fk] * m_interiorCache->bScratch[j];
          ev.Fc[dst].noalias() = m_interiorCache->FScratch[fk] * m_interiorCache->cScratch[j];
          ev.G[dst] = m_interiorCache->gScratch[fk];
        }
      }
    }
    m_interiorCache->constraintsValid = true;
  }
}

template <typename F>
void Toppra3Core::forEachInteriorRow(Eigen::Index k, Eigen::Index interiorIdx, value_type sd,
                                     value_type sdd, F&& f) const {
  const Vector& g = m_data.gridpoints;
  const value_type D = m_deltas[k];
  const value_type sp = m_interiorCache->s[interiorIdx];
  const value_type lam = (sp - g[k]) / D;
  const value_type tight = 1 - kFeasibilityTolerance;
  const value_type sd2 = sd * sd;
  const Eigen::Index ib0 = m_interiorBegin[k], ib1 = m_interiorBegin[k + 1];
  const Eigen::Index nInterior = m_interiorCache->s.size();
  const value_type minStep = vegam::detail::kRelativeZero * D;

  auto tightenedRhs = [tight](value_type scaleK, value_type Gval, value_type FcVal) {
    return tightenedHeadroom(scaleK, tight, Gval, FcVal);
  };
  auto deriv3 = [](bool hasL, value_type dL, value_type vL, value_type vP, bool hasR, value_type dR,
                   value_type vR) -> value_type {
    if (hasL && hasR) return (((vR - vP) / dR) * dL + ((vP - vL) / dL) * dR) / (dL + dR);
    if (hasL) return (vP - vL) / dL;
    if (hasR) return (vR - vP) / dR;
    return 0;
  };

  auto emitFiniteDiffRows =
      [&](Eigen::Index nrows, value_type kP, const Eigen::Ref<const Vector>& GP,
          const Eigen::Ref<const Vector>& GL, const Eigen::Ref<const Vector>& GR, bool hasLeftPos,
          value_type dL, value_type kL, bool hasRightPos, value_type dR, value_type kR,
          auto&& evalP, auto&& evalL, auto&& evalR) {
        for (Eigen::Index r = 0; r < nrows; ++r) {
          const value_type Gv = GP[r];
          if (std::isinf(Gv) && Gv > 0) continue;
          value_type Fa, Fb, FcP;
          evalP(r, Fa, Fb, FcP);
          const value_type hP = Fa * sdd + Fb * sd2 - tightenedRhs(kP, Gv, FcP);
          const bool hasL = hasLeftPos && !(std::isinf(GL[r]) && GL[r] > 0);
          const bool hasR = hasRightPos && !(std::isinf(GR[r]) && GR[r] > 0);
          const value_type hL = hasL ? evalL(r, kL, GL[r]) : 0.0;
          const value_type hR = hasR ? evalR(r, kR, GR[r]) : 0.0;
          const value_type dhds = deriv3(hasL, dL, hL, hP, hasR, dR, hR);
          f(hP, Fa, 2 * Fb * sd, dhds, std::abs(kP * Gv));
        }
      };

  static const Vector kEmptyVec;
  for (const InteriorConstraintEval& ev : m_interiorCache->evals) {
    const ConstraintParams& prm = m_params[ev.paramIdx];
    const value_type k0 = limitScale(prm.cid, k);
    const value_type k1 = limitScale(prm.cid, k + 1);
    const value_type kP = k0 + lam * (k1 - k0);
    const bool leftInt = interiorIdx > ib0 && sp - m_interiorCache->s[interiorIdx - 1] > minStep;
    const bool rightInt =
        interiorIdx + 1 < ib1 && m_interiorCache->s[interiorIdx + 1] - sp > minStep;
    if (ev.directJointAccel) {
      if (ev.constantF) {
        const value_type dkds = (k1 - k0) / D;
        if (!ev.straightScalar.empty() && ev.straightScalar[static_cast<std::size_t>(k)]) {
          const value_type sHi = ev.straightSddHi[k];
          const value_type sLo = ev.straightSddLo[k];
          if (std::isfinite(sHi)) {
            const value_type rhs = tightenedRhs(kP, sHi, 0.0);
            f(sdd - rhs, 1.0, 0.0, -tight * sHi * dkds, kP * sHi);
          }
          if (std::isfinite(sLo)) {
            const value_type negLo = -sLo;
            const value_type rhs = tightenedRhs(kP, negLo, 0.0);
            f(-sdd - rhs, -1.0, 0.0, -tight * negLo * dkds, kP * negLo);
          }
          continue;
        }
        const Eigen::Index dof = m_path->dof();
        const auto GP = prm.G.col(0);
        const Vector& dqP = m_interiorCache->dq[interiorIdx];
        const Vector& ddqP = m_interiorCache->ddq[interiorIdx];
        const Vector& dddqP = m_interiorCache->dddq[interiorIdx];
        for (Eigen::Index j = 0; j < dof; ++j) {
          const value_type dqj = dqP[j], ddqj = ddqP[j];
          const value_type aP = dqj * sdd + ddqj * sd2;
          const value_type daDs = ddqj * sdd + dddqP[j] * sd2;
          const value_type dsd2 = 2 * ddqj * sd;
          for (int side = 0; side < 2; ++side) {
            const Eigen::Index r = side == 0 ? j : j + dof;
            const value_type Gv = GP[r];
            if (std::isinf(Gv) && Gv > 0) continue;
            const value_type sgn = side == 0 ? 1.0 : -1.0;
            const value_type hP = sgn * aP - tightenedRhs(kP, Gv, 0.0);
            const value_type drhsDs = Gv > 0 ? tight * Gv * dkds : 0.0;
            f(hP, sgn * dqj, sgn * dsd2, sgn * daDs - drhsDs, std::abs(kP * Gv));
          }
        }
        continue;
      }
      const Eigen::Index dof = m_path->dof();
      const value_type sL = leftInt ? m_interiorCache->s[interiorIdx - 1] : g[k];
      const value_type sR = rightInt ? m_interiorCache->s[interiorIdx + 1] : g[k + 1];
      const Eigen::Ref<const Vector> GP(ev.G[interiorIdx]);
      const Eigen::Ref<const Vector> GL = leftInt ? Eigen::Ref<const Vector>(ev.G[interiorIdx - 1])
                                                  : Eigen::Ref<const Vector>(prm.G.col(k));
      const Eigen::Ref<const Vector> GR = rightInt ? Eigen::Ref<const Vector>(ev.G[interiorIdx + 1])
                                                   : Eigen::Ref<const Vector>(prm.G.col(k + 1));
      const Vector& dqP = m_interiorCache->dq[interiorIdx];
      const Vector& ddqP = m_interiorCache->ddq[interiorIdx];
      const Vector& dqL = leftInt ? m_interiorCache->dq[interiorIdx - 1] : m_dq[k];
      const Vector& ddqL = leftInt ? m_interiorCache->ddq[interiorIdx - 1] : m_ddq[k];
      const Vector& dqR = rightInt ? m_interiorCache->dq[interiorIdx + 1] : m_dq[k + 1];
      const Vector& ddqR = rightInt ? m_interiorCache->ddq[interiorIdx + 1] : m_ddq[k + 1];
      const value_type dL = sp - sL, dR = sR - sp;
      const value_type kL = k0 + ((sL - g[k]) / D) * (k1 - k0);
      const value_type kR = k0 + ((sR - g[k]) / D) * (k1 - k0);
      const bool hasLeftPos = dL > 0, hasRightPos = dR > 0;
      for (Eigen::Index j = 0; j < dof; ++j) {
        const value_type dqj = dqP[j], ddqj = ddqP[j];
        const value_type aP = dqj * sdd + ddqj * sd2;
        const value_type aL = dqL[j] * sdd + ddqL[j] * sd2;
        const value_type aR = dqR[j] * sdd + ddqR[j] * sd2;
        const value_type dsd2 = 2 * ddqj * sd;
        for (int side = 0; side < 2; ++side) {
          const Eigen::Index r = side == 0 ? j : j + dof;
          const value_type Gv = GP[r];
          if (std::isinf(Gv) && Gv > 0) continue;
          const value_type sgn = side == 0 ? 1.0 : -1.0;
          const value_type hP = sgn * aP - tightenedRhs(kP, Gv, 0.0);
          const bool hasL = hasLeftPos && !(std::isinf(GL[r]) && GL[r] > 0);
          const bool hasR = hasRightPos && !(std::isinf(GR[r]) && GR[r] > 0);
          const value_type hL = hasL ? (sgn * aL - tightenedRhs(kL, GL[r], 0.0)) : 0.0;
          const value_type hR = hasR ? (sgn * aR - tightenedRhs(kR, GR[r], 0.0)) : 0.0;
          const value_type dhds = deriv3(hasL, dL, hL, hP, hasR, dR, hR);
          f(hP, sgn * dqj, sgn * dsd2, dhds, std::abs(kP * Gv));
        }
      }
      continue;
    }

    const Vector &FaP = ev.Fa[interiorIdx], &FbP = ev.Fb[interiorIdx], &FcP = ev.Fc[interiorIdx],
                 &GP = ev.G[interiorIdx];
    auto emitMatrixRows =
        [&](bool hasLeftPos, value_type dL, value_type kL, const Eigen::Ref<const Vector>& FaL,
            const Eigen::Ref<const Vector>& FbL, const Eigen::Ref<const Vector>& FcL,
            const Eigen::Ref<const Vector>& GL, bool hasRightPos, value_type dR, value_type kR,
            const Eigen::Ref<const Vector>& FaR, const Eigen::Ref<const Vector>& FbR,
            const Eigen::Ref<const Vector>& FcR, const Eigen::Ref<const Vector>& GR) {
          emitFiniteDiffRows(
              GP.size(), kP, GP, GL, GR, hasLeftPos, dL, kL, hasRightPos, dR, kR,
              [&](Eigen::Index r, value_type& Fa, value_type& Fb, value_type& fcP) {
                Fa = FaP[r];
                Fb = FbP[r];
                fcP = FcP[r];
              },
              [&](Eigen::Index r, value_type sK, value_type gL) {
                const value_type fc = FcL.size() > 0 ? FcL[r] : value_type(0);
                return FaL[r] * sdd + FbL[r] * sd2 - tightenedRhs(sK, gL, fc);
              },
              [&](Eigen::Index r, value_type sK, value_type gR) {
                const value_type fc = FcR.size() > 0 ? FcR[r] : value_type(0);
                return FaR[r] * sdd + FbR[r] * sd2 - tightenedRhs(sK, gR, fc);
              });
        };
    if (ev.constantF) {
      const value_type sL = leftInt ? m_interiorCache->s[interiorIdx - 1] : g[k];
      const value_type sR = rightInt ? m_interiorCache->s[interiorIdx + 1] : g[k + 1];
      const value_type dL = sp - sL, dR = sR - sp;
      const value_type kL = k0 + ((sL - g[k]) / D) * (k1 - k0);
      const value_type kR = k0 + ((sR - g[k]) / D) * (k1 - k0);
      const Eigen::Ref<const Vector> fcL =
          leftInt ? Eigen::Ref<const Vector>(ev.Fc[interiorIdx - 1])
                  : (prm.hasStaticFc() ? Eigen::Ref<const Vector>(prm.Fc.col(k))
                                       : Eigen::Ref<const Vector>(kEmptyVec));
      const Eigen::Ref<const Vector> fcR =
          rightInt ? Eigen::Ref<const Vector>(ev.Fc[interiorIdx + 1])
                   : (prm.hasStaticFc() ? Eigen::Ref<const Vector>(prm.Fc.col(k + 1))
                                        : Eigen::Ref<const Vector>(kEmptyVec));
      emitMatrixRows(dL > 0, dL, kL,
                     leftInt ? Eigen::Ref<const Vector>(ev.Fa[interiorIdx - 1])
                             : Eigen::Ref<const Vector>(prm.Fa.col(k)),
                     leftInt ? Eigen::Ref<const Vector>(ev.Fb[interiorIdx - 1])
                             : Eigen::Ref<const Vector>(prm.Fb.col(k)),
                     fcL,
                     leftInt ? Eigen::Ref<const Vector>(ev.G[interiorIdx - 1])
                             : Eigen::Ref<const Vector>(prm.G.col(k)),
                     dR > 0, dR, kR,
                     rightInt ? Eigen::Ref<const Vector>(ev.Fa[interiorIdx + 1])
                              : Eigen::Ref<const Vector>(prm.Fa.col(k + 1)),
                     rightInt ? Eigen::Ref<const Vector>(ev.Fb[interiorIdx + 1])
                              : Eigen::Ref<const Vector>(prm.Fb.col(k + 1)),
                     fcR,
                     rightInt ? Eigen::Ref<const Vector>(ev.G[interiorIdx + 1])
                              : Eigen::Ref<const Vector>(prm.G.col(k + 1)));
    } else {
      // Non-constant F (e.g. ToolAccelerationNorm): differentiate using
      // neighboring interior evaluations from the same computeRawParams pass
      // so the local frame orientation is consistent across neighbors.
      const bool leftOk = interiorIdx > 0 && sp - m_interiorCache->s[interiorIdx - 1] > minStep;
      const bool rightOk =
          interiorIdx + 1 < nInterior && m_interiorCache->s[interiorIdx + 1] - sp > minStep;
      auto scaleAtInterior = [&](Eigen::Index i) {
        const Eigen::Index ki = m_interiorInterval[i];
        const value_type li = (m_interiorCache->s[i] - g[ki]) / m_deltas[ki];
        return limitScale(prm.cid, ki) +
               li * (limitScale(prm.cid, ki + 1) - limitScale(prm.cid, ki));
      };
      const value_type dL = leftOk ? (sp - m_interiorCache->s[interiorIdx - 1]) : 0.0;
      const value_type dR = rightOk ? (m_interiorCache->s[interiorIdx + 1] - sp) : 0.0;
      const value_type kL = leftOk ? scaleAtInterior(interiorIdx - 1) : kP;
      const value_type kR = rightOk ? scaleAtInterior(interiorIdx + 1) : kP;
      emitMatrixRows(leftOk, dL, kL, leftOk ? ev.Fa[interiorIdx - 1] : FaP,
                     leftOk ? ev.Fb[interiorIdx - 1] : FbP, leftOk ? ev.Fc[interiorIdx - 1] : FcP,
                     leftOk ? ev.G[interiorIdx - 1] : GP, rightOk, dR, kR,
                     rightOk ? ev.Fa[interiorIdx + 1] : FaP, rightOk ? ev.Fb[interiorIdx + 1] : FbP,
                     rightOk ? ev.Fc[interiorIdx + 1] : FcP, rightOk ? ev.G[interiorIdx + 1] : GP);
    }
  }
}

void Toppra3Core::buildVelocityHulls() {
  const Eigen::Index N = m_N;
  m_velocityHulls.clear();
  m_velocityHullBegin.assign(N + 1, 0);
  // Precompute velocity weights w[i] = 1 / sqrt(xbound[i][1]) and concavity once per solve.
  struct VelConstraintCache {
    std::size_t cid;
    std::vector<value_type> w, conc;
  };
  std::vector<VelConstraintCache> caches;
  for (const ConstraintParams& prm : m_params) {
    if (!prm.hasXbounds) continue;
    VelConstraintCache vc;
    vc.cid = prm.cid;
    vc.w.resize(static_cast<std::size_t>(N + 1));
    vc.conc.assign(static_cast<std::size_t>(N + 1), 0.0);
    for (Eigen::Index i = 0; i <= N; ++i) {
      const value_type b = prm.xbound[i][1];
      vc.w[static_cast<std::size_t>(i)] = b > 0 ? (std::isfinite(b) ? 1 / std::sqrt(b) : 0.0)
                                                : std::numeric_limits<value_type>::infinity();
    }
    for (Eigen::Index i = 1; i < N; ++i) {
      const value_type wm = vc.w[static_cast<std::size_t>(i - 1)];
      const value_type wc = vc.w[static_cast<std::size_t>(i)];
      const value_type wp = vc.w[static_cast<std::size_t>(i + 1)];
      if (!std::isfinite(wm) || !std::isfinite(wc) || !std::isfinite(wp)) continue;
      const value_type hm = m_deltas[i - 1], hp = m_deltas[i];
      vc.conc[static_cast<std::size_t>(i)] =
          std::max(0.0, -2 * ((wp - wc) / hp - (wc - wm) / hm) / (hm + hp));
    }
    caches.push_back(std::move(vc));
  }
  m_velocityHulls.reserve(static_cast<std::size_t>(N) * caches.size());
  for (Eigen::Index k = 0; k < N; ++k) {
    m_velocityHullBegin[k] = static_cast<Eigen::Index>(m_velocityHulls.size());
    const value_type D = m_deltas[k];
    const std::size_t ku = static_cast<std::size_t>(k);
    for (const VelConstraintCache& vc : caches) {
      const value_type r0 = vc.w[ku], r1 = vc.w[ku + 1];
      if (!std::isfinite(r0) || !std::isfinite(r1) || (r0 == 0 && r1 == 0)) continue;
      const value_type bulge =
          std::min(std::max(vc.conc[ku], vc.conc[ku + 1]) * D * D / 8, 0.5 * std::max(r0, r1));
      m_velocityHulls.push_back(
          {(r0 + bulge) / limitScale(vc.cid, k), (r1 + bulge) / limitScale(vc.cid, k + 1)});
    }
  }
  m_velocityHullBegin[N] = static_cast<Eigen::Index>(m_velocityHulls.size());
}

template <typename F>
void Toppra3Core::forEachVelocityHullRow(Eigen::Index k, value_type v0, value_type v1, value_type T,
                                         F&& f) const {
  // Bound the quartic product w(s(t)) * sd(t) <= 1 via its Bernstein control points,
  // with P = (v0, v0 + a0 T / 3, v1 - a1 T / 3, v1) and w tilted at the slower end.
  const value_type D = m_deltas[k];
  {
    const value_type unit = D / T;
    f(std::array<value_type, 4>{0, -1 / unit, 0, 0}, 0.0, 1.0);
    f(std::array<value_type, 4>{0, 0, -1 / unit, 0}, 0.0, 1.0);
  }
  const Eigen::Index h0 = m_velocityHullBegin[k], h1 = m_velocityHullBegin[k + 1];
  for (Eigen::Index h = h0; h < h1; ++h) {
    value_type w0 = m_velocityHulls[static_cast<std::size_t>(h)].w0;
    value_type w1 = m_velocityHulls[static_cast<std::size_t>(h)].w1;
    if (w0 >= w1)
      w1 = w0 + (w1 - w0) * std::min(1.0, std::max(0.0, v0 * T / D));
    else
      w0 = w1 + (w0 - w1) * std::min(1.0, std::max(0.0, v1 * T / D));
    f(std::array<value_type, 4>{w1, 3 * w0, 0, 0}, 4.0, 4.0);
    f(std::array<value_type, 4>{0, w1, w0, 0}, 2.0, 2.0);
    f(std::array<value_type, 4>{0, 0, 3 * w1, w0}, 4.0, 4.0);
  }
}

template <typename F>
bool Toppra3Core::forEachThirdOrderRow(Eigen::Index k, value_type lam, value_type relax, F&& f,
                                       std::optional<std::size_t> originalConstraint) const {
  const value_type tight = originalConstraint ? 1 : 1 - kFeasibilityTolerance;
  const std::size_t i0 = static_cast<std::size_t>(2 * k), i1 = i0 + 1;
  bool feasible = true;
  for (const ThirdOrderConstraintParams& prm : m_thirdOrderParams) {
    if (originalConstraint && prm.cid != *originalConstraint) continue;
    const value_type k0 = originalConstraint ? 1 : limitScale(prm.cid, k);
    const value_type k1 = originalConstraint ? 1 : limitScale(prm.cid, k + 1);
    const Vector &Fa0 = prm.Fa[i0], &Fa1 = prm.Fa[i1];
    const Vector &Fb0 = prm.Fb[i0], &Fb1 = prm.Fb[i1];
    const Vector &Fc0 = prm.Fc[i0], &Fc1 = prm.Fc[i1];
    const Vector &Fe0 = prm.Fe[i0], &Fe1 = prm.Fe[i1];
    const Vector &Fd0 = prm.Fd[i0], &Fd1 = prm.Fd[i1];
    const Vector &G0 = prm.G[i0], &G1 = prm.G[i1];
    for (Eigen::Index r = 0; r < G0.size(); ++r) {
      if (!std::isfinite(G0[r]) || !std::isfinite(G1[r])) {
        if (G0[r] == -infty || G1[r] == -infty) {
          feasible = false;
          continue;
        }
        // A +inf endpoint leaves the open interval unbounded. Its finite neighbor
        // still contributes a one-sided gridpoint row in both the LP and the
        // output check; no interpolation derivative is needed there.
        if (lam != 0 && lam != 1) continue;
        const auto end = lam == 0 ? i0 : i1;
        if (!std::isfinite(prm.G[end][r])) continue;
        ThirdOrderRow row{};
        row.Fa = prm.Fa[end][r];
        row.Fb = prm.Fb[end][r];
        row.Fc = prm.Fc[end][r];
        row.Fe = prm.Fe[end][r];
        thirdOrderRowEnd(lam == 0 ? k0 : k1, tight, prm.G[end][r], prm.Fd[end][r], row.R,
                         row.scale);
        row.R += (relax - 1) * row.scale;
        f(row);
        continue;
      }
      const value_type dFa = Fa1[r] - Fa0[r];
      const value_type dFb = Fb1[r] - Fb0[r];
      const value_type dFc = Fc1[r] - Fc0[r];
      const value_type dFe = Fe1[r] - Fe0[r];
      value_type rhs0, scale0, rhs1, scale1;
      thirdOrderRowEnd(k0, tight, G0[r], Fd0[r], rhs0, scale0);
      thirdOrderRowEnd(k1, tight, G1[r], Fd1[r], rhs1, scale1);
      const value_type R0 = rhs0 + (relax - 1) * scale0;
      const value_type R1 = rhs1 + (relax - 1) * scale1;
      const ThirdOrderRow row{Fa0[r] + lam * dFa,
                              Fb0[r] + lam * dFb,
                              Fc0[r] + lam * dFc,
                              Fe0[r] + lam * dFe,
                              dFa,
                              dFb,
                              dFc,
                              dFe,
                              R0 + lam * (R1 - R0),
                              R1 - R0,
                              scale0 + lam * (scale1 - scale0)};
      f(row);
    }
  }
  return feasible;
}

value_type Toppra3Core::velocityHullViolation(Eigen::Index k, value_type v0, value_type v1,
                                              value_type a0, value_type a1, value_type T) const {
  // Bernstein coefficients of the cubic path velocity of the interval.
  const std::array<value_type, 4> P{v0, v0 + a0 * T / 3, v1 - a1 * T / 3, v1};
  value_type violation = 0;
  forEachVelocityHullRow(
      k, v0, v1, T, [&](const std::array<value_type, 4>& c, value_type rhs, value_type scale) {
        const value_type lhs = c[0] * P[0] + c[1] * P[1] + c[2] * P[2] + c[3] * P[3];
        violation = std::max(violation, (lhs - rhs) / scale);
      });
  return violation;
}

value_type Toppra3Core::velocityHullViolation(const Vector& x, const Vector& a) const {
  value_type violation = 0;
  for (Eigen::Index k = 0; k < m_N; ++k) {
    const value_type v0 = std::sqrt(std::max(x[k], 0.0));
    const value_type v1 = std::sqrt(std::max(x[k + 1], 0.0));
    const value_type T = vegam::detail::intervalDuration(m_deltas[k], v0, v1, a[k], a[k + 1]);
    if (!std::isfinite(T) || !(T > 0)) return infty;
    violation = std::max(violation, velocityHullViolation(k, v0, v1, a[k], a[k + 1], T));
  }
  return violation;
}

void Toppra3Core::checkModelRows(const Parameterizer& trajectory, std::size_t cid,
                                 value_type& worst) {
  if (m_constraints[cid]->order() == 2) return ToppraCore::checkModelRows(trajectory, cid, worst);
  const Vector& knots = trajectory.times();
  const int segments =
      std::max({2, m_enforcement.samples_per_segment, kJerkSamples, kEndpointJerkSamples});
  for (Eigen::Index k = 0; k < m_N; ++k) {
    Vector times = Vector::LinSpaced(segments + 1, knots[k], knots[k + 1]);
    // Evaluate both one-sided jerks at an interior gridpoint.
    times[segments] = std::nextafter(knots[k + 1], knots[k]);
    Vector s, v, a, j;
    trajectory.evalPathPosition(times, s, v, a, j);
    for (Eigen::Index i = 0; i < times.size(); ++i) {
      // The last sample uses the incoming jerk, but the row belongs to
      // the exact endpoint even if nextafter moved s by a few ulps.
      const value_type lam =
          i == 0          ? 0
          : i == segments ? 1
                          : std::clamp((s[i] - m_data.gridpoints[k]) / m_deltas[k], 0.0, 1.0);
      const bool ok = forEachThirdOrderRow(
          k, lam, 1,
          [&](const ThirdOrderRow& row) {
            const value_type x = v[i] * v[i];
            const value_type lhs =
                row.Fa * j[i] + row.Fb * v[i] * a[i] + row.Fc * x * v[i] + row.Fe * v[i];
            const value_type ratio = std::isfinite(lhs) ? 1 + (lhs - row.R) / row.scale : infty;
            noteLimitRatio(cid, s[i], std::max(value_type(0), ratio), worst);
          },
          cid);
      if (!ok) noteLimitRatio(cid, s[i], infty, worst);
    }
  }
}

value_type Toppra3Core::modelViolation(const Vector& x, const Vector& a, bool interior,
                                       std::vector<value_type>* perInterval,
                                       value_type* thirdOrderOnly) const {
  prepareInteriorCache(x, a, false, interior);
  value_type violation = 0;
  value_type v3 = 0;
  const bool hasJointJerk = !m_jointJerkConstraints.empty();
  const bool hasGeneral = !m_thirdOrderParams.empty();
  const Eigen::Index dof = m_path->dof();
  if (perInterval) perInterval->assign(m_N, 0);
  auto add = [&](Eigen::Index k, value_type v) {
    violation = std::max(violation, v);
    if (perInterval) (*perInterval)[k] = std::max((*perInterval)[k], v);
  };
  auto add3 = [&](Eigen::Index k, value_type v) {
    v3 = std::max(v3, v);
    add(k, v);
  };
  for (Eigen::Index k = 0; k < m_N; ++k) {
    const value_type D = m_deltas[k];
    const value_type v0 = std::sqrt(std::max(x[k], 0.0));
    const value_type v1 = std::sqrt(std::max(x[k + 1], 0.0));
    const value_type T = vegam::detail::intervalDuration(D, v0, v1, a[k], a[k + 1]);
    if (!std::isfinite(T) || !(T > 0)) {
      add3(k, infty);
      if (thirdOrderOnly) *thirdOrderOnly = infty;
      if (!perInterval) return infty;
      continue;
    }
    const value_type dv = (v1 - v0) / T;
    if (interior) add(k, velocityHullViolation(k, v0, v1, a[k], a[k + 1], T));
    const Eigen::Index p0 = m_pointBegin[k], p1 = m_pointBegin[k + 1];
    for (Eigen::Index p = p0; p < p1; ++p) {
      const ProfilePoint& c = m_points[p];
      const value_type sd = c.cv0 * v0 + c.cv1 * v1 + T * (c.ca0 * a[k] + c.ca1 * a[k + 1]);
      const value_type sdd = c.cd * dv + c.cb0 * a[k] + c.cb1 * a[k + 1];
      const value_type sddd = (c.ce * dv + c.cf0 * a[k] + c.cf1 * a[k + 1]) / T;
      const bool isInterior = c.theta > 0 && c.theta < 1;
      value_type pos = 0;
      if (isInterior) {
        pos = T * (c.sv0 * v0 + c.sv1 * v1) + T * T * (c.sa0 * a[k] + c.sa1 * a[k + 1]);
        const Eigen::Index idx = m_interiorOfPoint[p];
        if (interior && idx >= 0) {
          forEachInteriorRow(
              k, idx, sd, sdd,
              [&](value_type h, value_type, value_type, value_type, value_type scale) {
                add(k, h / std::max(scale, std::numeric_limits<value_type>::min()));
              });
        }
      }
      if (hasJointJerk) {
        if (!m_straightJerkScalar.empty() && m_straightJerkScalar[static_cast<std::size_t>(k)]) {
          if (!isInterior) {
            const value_type sHi = m_straightSdddHi[k];
            const value_type sLo = m_straightSdddLo[k];
            if (std::isfinite(sHi)) add3(k, (sddd - sHi) / sHi);
            if (std::isfinite(sLo)) add3(k, (sLo - sddd) / (-sLo));
          }
        } else {
          const PathDerivatives q = pathDerivativesAt(k, p);
          const value_type sd3 = sd * sd * sd, sdsdd3 = 3 * sd * sdd;
          for (Eigen::Index j = 0; j < dof; ++j) {
            const value_type J = q.dddq[j] * sd3 + q.ddq[j] * sdsdd3 + q.dq[j] * sddd;
            const value_type jhi = m_jhi(k, j), jlo = m_jlo(k, j);
            if (std::isfinite(jhi)) {
              const value_type scale = jhi > 0 ? jhi : std::max<value_type>(std::abs(jhi), 1.0);
              add3(k, (J - jhi) / scale);
            }
            if (std::isfinite(jlo)) {
              const value_type scale = jlo < 0 ? -jlo : std::max<value_type>(std::abs(jlo), 1.0);
              add3(k, (jlo - J) / scale);
            }
          }
        }
      }
      if (hasGeneral) {
        const value_type lam = c.theta <= 0   ? 0.0
                               : c.theta >= 1 ? 1.0
                                              : vegam::detail::insideInterval(pos, D) / D;
        const value_type sd2 = sd * sd, sd3 = sd2 * sd, sdsdd = sd * sdd;
        const bool ok = forEachThirdOrderRow(k, lam, 1.0, [&](const ThirdOrderRow& row) {
          const value_type W = row.Fa * sddd + row.Fb * sdsdd + row.Fc * sd3 + row.Fe * sd;
          add3(k, (W - row.R) / row.scale);
        });
        if (!ok) {
          add3(k, infty);
          if (thirdOrderOnly) *thirdOrderOnly = infty;
          if (!perInterval) return infty;
        }
      }
    }
  }
  if (thirdOrderOnly) *thirdOrderOnly = v3;
  return violation;
}

struct Toppra3Core::Subproblem {
  const Vector& xbar;
  const Vector& abar;
  SubproblemParams params;
  bool relaxOthers = false;
  Eigen::Index N = 0, ncols = 0;
  detail::HardConstraintRows* hardRows = nullptr;
  bool infeasible = false;
  value_type wj = 0, wa = 0;
  // Cached fast-path data for the active interval k (when all 4 vars are contiguous free columns).
  Eigen::Index fastStart = -1;
  bool fastActive = false;
  std::array<value_type, 4> fastScale{}, fastMid{}, fastHalf{};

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

void Toppra3Core::setSubproblemBounds(Subproblem& sp) {
  const Eigen::Index N = sp.N;
  const Vector &xbar = sp.xbar, &abar = sp.abar;
  // RMS interior acceleration scale, excluding geometrically refined end intervals.
  value_type amax = 0;
  {
    const Eigen::Index L = static_cast<Eigen::Index>(m_endpointRefinement) + 1;
    Eigen::Index n = 0;
    for (Eigen::Index k = L; k + L <= N; ++k, ++n) amax += abar[k] * abar[k];
    amax = n > 0 ? std::sqrt(amax / n) : abar.cwiseAbs().maxCoeff();
    amax = std::max(amax, 1e-9 * m_xScale / (m_data.gridpoints[N] - m_data.gridpoints[0]));
  }

  m_lb.resize(sp.ncols);
  m_ub.resize(sp.ncols);
  m_scale.resize(sp.ncols);
  for (Eigen::Index g = 0; g < 2 * (N + 1); ++g) {
    const Eigen::Index col = m_colOf[g], k = g / 2;
    if (col < 0) continue;
    if (g % 2 == 0) {
      const value_type r = sp.params.rho * std::max(xbar[k], xFloor(xbar, k));
      m_ub[col] = std::min(m_xUpperAtGridpoints[k], xbar[k] + r);
      m_lb[col] = std::max({m_xBounds[k][0], xbar[k] - r, 0.0});
      m_scale[col] = std::max(xbar[k], xFloor(xbar, k));
    } else {
      value_type ref = std::max(std::abs(abar[k]), 0.1 * amax);
      if (k > 0) ref = std::max(ref, 0.25 * std::abs(abar[k - 1]));
      if (k < N) ref = std::max(ref, 0.25 * std::abs(abar[k + 1]));
      ref = std::max(ref, sp.params.aFloor * amax);
      // Cap acceleration step so interior Bernstein velocity shift matches velocity step.
      for (Eigen::Index j : {k - 1, k}) {
        if (j < 0 || j >= N) continue;
        const value_type beta =
            0.5 * (std::sqrt(flooredX(xbar, j)) + std::sqrt(flooredX(xbar, j + 1)));
        ref = std::min(ref, std::max(std::abs(abar[k]), 3 * beta * beta / m_deltas[j]));
      }
      m_ub[col] = abar[k] + sp.params.rho * ref;
      m_lb[col] = abar[k] - sp.params.rho * ref;
      m_scale[col] = ref;
    }
    if (m_lb[col] > m_ub[col]) m_lb[col] = m_ub[col];
  }
}

void Toppra3Core::addSubproblemRow(Subproblem& sp, Eigen::Index g0,
                                   const std::array<value_type, 4>& c, value_type rhs,
                                   value_type rowScale) {
  if (sp.fastActive) {
    const value_type midDot =
        c[0] * sp.fastMid[0] + c[1] * sp.fastMid[1] + c[2] * sp.fastMid[2] + c[3] * sp.fastMid[3];
    const value_type halfDot = std::abs(c[0]) * sp.fastHalf[0] + std::abs(c[1]) * sp.fastHalf[1] +
                               std::abs(c[2]) * sp.fastHalf[2] + std::abs(c[3]) * sp.fastHalf[3];
    if (midDot + halfDot <= rhs) return;
    const value_type s0 = c[0] * sp.fastScale[0], s1 = c[1] * sp.fastScale[1],
                     s2 = c[2] * sp.fastScale[2], s3 = c[3] * sp.fastScale[3];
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
      if (!m_localResolve && rhs < -vegam::detail::kFeasibilitySlack * std::abs(rhs))
        sp.infeasible = true;
      return;
    }
    const value_type invMax = 1.0 / maxabs;
    const int key = 2 * axis + (dom < 0);
    sp.hardRows->addNormalized(sp.fastStart, {s0 * invMax, s1 * invMax, s2 * invMax, s3 * invMax},
                               rhs * invMax, (rhs - midDot) * invMax, key);
    return;
  }
  std::array<value_type, 4> coef{};
  value_type maxabs = 0, maxlhs = 0, minlhs = 0;
  value_type magnitude = std::abs(rhs);
  Eigen::Index start = -1;
  for (int w = 0; w < 4; ++w) {
    if (c[w] == 0) continue;
    const Eigen::Index g = g0 + w, col = m_colOf[g];
    if (col < 0) {
      rhs -= c[w] * sp.value(g);
      magnitude += std::abs(c[w] * sp.value(g));
      continue;
    }
    if (start < 0) start = col;
    const value_type loTerm = c[w] * m_lb[col], hiTerm = c[w] * m_ub[col];
    maxlhs += std::max(loTerm, hiTerm);
    minlhs += std::min(loTerm, hiTerm);
    coef[col - start] = c[w] * m_scale[col];
    maxabs = std::max(maxabs, std::abs(coef[col - start]));
  }
  if (maxabs == 0) {
    // In a local re-solve, the rows of fixed variables only hold the
    // previous solution, which no program can change.
    if (m_localResolve) return;
    if (!sp.params.elastic && rhs < -vegam::detail::kFeasibilitySlack * magnitude)
      sp.infeasible = true;
    return;
  }
  if (maxlhs <= rhs) return;  // redundant within the bounds
  const value_type invMax = 1.0 / maxabs;
  for (value_type& v : coef) v *= invMax;
  const value_type rhsNorm = rhs * invMax;
  if (!sp.params.elastic) {
    sp.hardRows->add(start, coef, rhsNorm);
    return;
  }
  const value_type effScale = (rowScale > 0 && std::isfinite(rowScale)) ? rowScale : maxabs;
  const int width = std::min<int>(4, static_cast<int>(sp.ncols - start));
  m_elasticRows.push_back({start,
                           width,
                           {coef[0], coef[1], coef[2], coef[3]},
                           rhsNorm,
                           maxabs / effScale,
                           minlhs >= rhs});
}

void Toppra3Core::addKnotRows(Subproblem& sp) {
  for (const KnotRow& row : m_knotRows) {
    if (m_localResolve && m_colOf[2 * row.k] < 0 && m_colOf[2 * row.k + 1] < 0) continue;
    addSubproblemRow(sp, 2 * row.k, {row.cx, row.ca, 0, 0}, row.rhs, row.scale);
  }
}

// Integrating the cubic path velocity gives D = beta T + alpha T^2, where D is
// the path increment. Differentiate the positive duration root with respect to
// squared path velocities and path accelerations at both interval endpoints.
Toppra3Core::IntervalModel Toppra3Core::linearizeInterval(const Subproblem& sp, Eigen::Index k) {
  const Vector& abar = sp.abar;
  IntervalModel m;
  const value_type D = m.D = m_deltas[k];
  const value_type x0 = flooredX(sp.xbar, k), x1 = flooredX(sp.xbar, k + 1);
  const value_type v0 = m.v0 = std::sqrt(x0), v1 = m.v1 = std::sqrt(x1);
  const value_type beta = 0.5 * (v0 + v1);
  const value_type alpha = (abar[k] - abar[k + 1]) / 12;
  const value_type disc = beta * beta + 4 * alpha * D;
  value_type T, dT_dbeta, dT_dalpha = 0;
  if (disc > 0 && beta + std::sqrt(disc) > 0) {
    const value_type R = std::sqrt(disc), den = beta + R;
    T = 2 * D / den;
    dT_dbeta = -2 * D / (den * den) * (1 + beta / R);
    dT_dalpha = -2 * D / (den * den) * (2 * D / R);
  } else {
    T = 2 * D / beta;
    dT_dbeta = -2 * D / (beta * beta);
  }
  m.T = T;
  // Keep the gradient in interleaved order (x_k, a_k, x_{k+1}, a_{k+1}).
  // Fixed variables have no column in the linear program.
  std::array<value_type, 4>& g = m.g;
  g = {dT_dbeta / (4 * v0), dT_dalpha / 12, dT_dbeta / (4 * v1), -dT_dalpha / 12};
  m.zbar = {x0, abar[k], x1, abar[k + 1]};
  value_type c0 = T;
  for (int w = 0; w < 4; ++w) {
    const Eigen::Index col = m_colOf[2 * k + w];
    if (col < 0) {
      g[w] = 0;
      continue;
    }
    c0 -= g[w] * m.zbar[w];
    m_f[col] += g[w];
  }
  m.c0 = c0;
  // dv is the mean path acceleration (v1 - v0) / T. Express it in the
  // squared-speed variables using beta T = D - alpha T^2. Bound the
  // denominator away from zero to keep the linearization well conditioned.
  const value_type rho_k = 1 / std::max(0.1, 1 - T * T * alpha / D);
  const value_type u = (x1 - x0) / (2 * D);
  m.dvbar = rho_k * u;
  m.a0 = abar[k];
  m.a1 = abar[k + 1];
  m.vfloor0 = std::sqrt(xFloor(sp.xbar, k));
  m.vfloor1 = std::sqrt(xFloor(sp.xbar, k + 1));
  // Gradients over z = (x_k, a_k, x_{k+1}, a_{k+1}) of rho_k and dv.
  const std::array<value_type, 4> dalpha{0, 1.0 / 12, 0, -1.0 / 12};
  for (int w = 0; w < 4; ++w) {
    const value_type drho = rho_k * rho_k * (2 * T * alpha * g[w] + T * T * dalpha[w]) / D;
    m.ddv[w] = u * drho;
  }
  m.ddv[0] -= rho_k / (2 * D);
  m.ddv[2] += rho_k / (2 * D);
  return m;
}

void Toppra3Core::setPathJerkModels(Eigen::Index k, const IntervalModel& m) {
  // Path jerk at the start and at the end of the interval,
  //   (6 dv - 4 a_k - 2 a_{k+1}) / T_k and (-6 dv + 2 a_k + 4 a_{k+1}) / T_k.
  const value_type T = m.T;
  const value_type NS = 6 * m.dvbar - 4 * m.a0 - 2 * m.a1, NE = -6 * m.dvbar + 2 * m.a0 + 4 * m.a1;
  auto& ms = m_pathJerkStart[static_cast<std::size_t>(k)];
  auto& me = m_pathJerkEnd[static_cast<std::size_t>(k)];
  auto& mr = m_ripple[static_cast<std::size_t>(k)];
  ms[4] = NS / T;
  me[4] = NE / T;
  mr[4] = NE - NS;
  for (int w = 0; w < 4; ++w) {
    if (m_colOf[2 * k + w] < 0) {
      ms[w] = me[w] = mr[w] = 0;
      continue;
    }
    const value_type dNS = 6 * m.ddv[w] + (w == 1 ? -4 : 0) + (w == 3 ? -2 : 0);
    const value_type dNE = -6 * m.ddv[w] + (w == 1 ? 2 : 0) + (w == 3 ? 4 : 0);
    ms[w] = (dNS - NS / T * m.g[w]) / T;
    me[w] = (dNE - NE / T * m.g[w]) / T;
    mr[w] = dNE - dNS;
    ms[4] -= ms[w] * m.zbar[w];
    me[4] -= me[w] * m.zbar[w];
    mr[4] -= mr[w] * m.zbar[w];
  }
}

// Linearized interval velocity hull bounds (see forEachVelocityHullRow).
void Toppra3Core::addVelocityHullRows(Subproblem& sp, Eigen::Index k, const IntervalModel& m) {
  const value_type v0 = m.v0, v1 = m.v1, a0 = m.a0, a1 = m.a1, T = m.T;
  const std::array<value_type, 4>& g = m.g;
  const std::array<value_type, 4> P{v0, v0 + a0 * T / 3, v1 - a1 * T / 3, v1};
  std::array<std::array<value_type, 4>, 4> dP{};
  dP[0][0] = 1 / (2 * std::max(v0, m.vfloor0));
  dP[3][2] = 1 / (2 * std::max(v1, m.vfloor1));
  for (int w = 0; w < 4; ++w) {
    dP[1][w] = dP[0][w] + a0 / 3 * g[w];
    dP[2][w] = dP[3][w] - a1 / 3 * g[w];
  }
  dP[1][1] += T / 3;
  dP[2][3] -= T / 3;
  forEachVelocityHullRow(
      k, v0, v1, T, [&](const std::array<value_type, 4>& c, value_type rhs, value_type scale) {
        std::array<value_type, 4> d;
        value_type cst = -rhs;
        for (int i = 0; i < 4; ++i) cst += c[i] * P[i];
        const value_type h = cst;
        for (int w = 0; w < 4; ++w) {
          d[w] = c[0] * dP[0][w] + c[1] * dP[1][w] + c[2] * dP[2][w] + c[3] * dP[3][w];
          cst -= d[w] * m.zbar[w];
        }
        // Relax by 0.75 of current violation in continuation so each step reduces it.
        const value_type slack = sp.relaxOthers ? 0.75 * std::max(0.0, h) : 0.0;
        addSubproblemRow(sp, 2 * k, d, slack - cst, scale);
      });
}

Toppra3Core::SampleModel Toppra3Core::sampleModel(Eigen::Index k, Eigen::Index p,
                                                  const IntervalModel& m) const {
  const ProfilePoint& c = m_points[p];
  const Eigen::Index idx = m_interiorOfPoint[p];
  const bool interior = idx >= 0;
  const value_type v0 = m.v0, v1 = m.v1, a0 = m.a0, a1 = m.a1, T = m.T;
  const std::array<value_type, 4>& g = m.g;
  const value_type ca = c.ca0 * a0 + c.ca1 * a1;
  SampleModel s{c,
                pathDerivativesAt(k, p),
                interior,
                idx,
                c.cv0 * v0 + c.cv1 * v1 + T * ca,
                c.cd * m.dvbar + c.cb0 * a0 + c.cb1 * a1,
                c.ce * m.dvbar + c.cf0 * a0 + c.cf1 * a1,
                {c.cv0 / (2 * std::max(v0, m.vfloor0)), T * c.ca0,
                 c.cv1 / (2 * std::max(v1, m.vfloor1)), T * c.ca1},
                {},
                {},
                {},
                0.0};
  // The collocation point keeps its time fraction as the profile changes.
  // Its path position s = s_k + T Sv + T^2 Sa therefore moves. Differentiate
  // the path terms at this position, treating the fourth derivative as zero.
  const value_type Sv = c.sv0 * v0 + c.sv1 * v1, Sa = c.sa0 * a0 + c.sa1 * a1;
  for (int w = 0; w < 4; ++w) {
    s.dsd[w] += ca * g[w];
    s.dsdd[w] = c.cd * m.ddv[w];
    s.dN[w] = c.ce * m.ddv[w];
    s.ds[w] = interior ? (Sv + 2 * T * Sa) * g[w] : 0;
  }
  s.dsdd[1] += c.cb0;
  s.dsdd[3] += c.cb1;
  s.dN[1] += c.cf0;
  s.dN[3] += c.cf1;
  if (interior) {
    s.ds[0] += T * c.sv0 / (2 * std::max(v0, m.vfloor0));
    s.ds[2] += T * c.sv1 / (2 * std::max(v1, m.vfloor1));
    s.ds[1] += T * T * c.sa0;
    s.ds[3] += T * T * c.sa1;
  }
  s.pos = interior ? (T * Sv + T * T * Sa) : 0.0;
  return s;
}

void Toppra3Core::addInteriorRows(Subproblem& sp, Eigen::Index k, const SampleModel& s,
                                  const IntervalModel& m) {
  forEachInteriorRow(
      k, s.interiorIdx, s.sd, s.sdd,
      [&](value_type h, value_type dhdsdd, value_type dhdsd, value_type dhds, value_type scale) {
        std::array<value_type, 4> d;
        value_type cst = h;
        for (int w = 0; w < 4; ++w) {
          d[w] = dhdsdd * s.dsdd[w] + dhdsd * s.dsd[w] + dhds * s.ds[w];
          cst -= d[w] * m.zbar[w];
        }
        const value_type slack =
            sp.relaxOthers
                ? std::max({0.0, sp.params.interiorKeep * h, (sp.params.relax - 1) * scale})
                : 0.0;
        addSubproblemRow(sp, 2 * k, d, slack - cst, scale);
      });
}

void Toppra3Core::addJointJerkRows(Subproblem& sp, Eigen::Index k, const SampleModel& s,
                                   const IntervalModel& m) {
  const bool straightScalar =
      !m_straightJerkScalar.empty() && m_straightJerkScalar[static_cast<std::size_t>(k)];
  if (straightScalar && s.interior) return;
  const std::array<value_type, 4>& g = m.g;
  const value_type T = m.T;
  const bool fast = sp.fastActive;
  const value_type gDotMid = fast ? (g[0] * sp.fastMid[0] + g[1] * sp.fastMid[1] +
                                     g[2] * sp.fastMid[2] + g[3] * sp.fastMid[3])
                                  : 0.0;
  auto emitFast = [&](const value_type c0, const value_type c1, const value_type c2,
                      const value_type c3, value_type rhs, value_type midDot) {
    const value_type halfDot = std::abs(c0) * sp.fastHalf[0] + std::abs(c1) * sp.fastHalf[1] +
                               std::abs(c2) * sp.fastHalf[2] + std::abs(c3) * sp.fastHalf[3];
    if (midDot + halfDot <= rhs) return;
    const value_type s0 = c0 * sp.fastScale[0], s1 = c1 * sp.fastScale[1],
                     s2 = c2 * sp.fastScale[2], s3 = c3 * sp.fastScale[3];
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
      if (!m_localResolve && rhs < -vegam::detail::kFeasibilitySlack * std::abs(rhs))
        sp.infeasible = true;
      return;
    }
    const value_type invMax = 1.0 / maxabs;
    const int key = 2 * axis + (dom < 0);
    sp.hardRows->addNormalized(sp.fastStart, {s0 * invMax, s1 * invMax, s2 * invMax, s3 * invMax},
                               rhs * invMax, (rhs - midDot) * invMax, key);
  };
  if (straightScalar) {
    value_type cst = s.Nbar;
    for (int w = 0; w < 4; ++w) cst -= s.dN[w] * m.zbar[w];
    const value_type dDotMid = fast ? (s.dN[0] * sp.fastMid[0] + s.dN[1] * sp.fastMid[1] +
                                       s.dN[2] * sp.fastMid[2] + s.dN[3] * sp.fastMid[3])
                                    : 0.0;
    const value_type rawHi = m_straightSdddHi[k], rawLo = m_straightSdddLo[k];
    if (std::isfinite(rawHi)) {
      const value_type jhi = sp.params.relax * rawHi;
      if (fast)
        emitFast(s.dN[0] - jhi * g[0], s.dN[1] - jhi * g[1], s.dN[2] - jhi * g[2],
                 s.dN[3] - jhi * g[3], jhi * m.c0 - cst, dDotMid - jhi * gDotMid);
      else
        addSubproblemRow(sp, 2 * k,
                         {s.dN[0] - jhi * g[0], s.dN[1] - jhi * g[1], s.dN[2] - jhi * g[2],
                          s.dN[3] - jhi * g[3]},
                         jhi * m.c0 - cst, std::max(std::abs(jhi), rawHi) * T);
    }
    if (std::isfinite(rawLo)) {
      const value_type jlo = sp.params.relax * rawLo;
      if (fast)
        emitFast(-s.dN[0] + jlo * g[0], -s.dN[1] + jlo * g[1], -s.dN[2] + jlo * g[2],
                 -s.dN[3] + jlo * g[3], -jlo * m.c0 + cst, jlo * gDotMid - dDotMid);
      else
        addSubproblemRow(sp, 2 * k,
                         {-s.dN[0] + jlo * g[0], -s.dN[1] + jlo * g[1], -s.dN[2] + jlo * g[2],
                          -s.dN[3] + jlo * g[3]},
                         -jlo * m.c0 + cst, std::max(std::abs(jlo), -rawLo) * T);
    }
    return;
  }
  const Vector &dq = s.q.dq, &ddq = s.q.ddq, &dddq = s.q.dddq;
  const value_type sd = s.sd, sdd = s.sdd;
  const value_type sd2 = sd * sd, sd3 = sd2 * sd;
  const value_type sdsdd3 = 3 * sd * sdd, T3sd2 = 3 * T * sd2, T3 = 3 * T;
  const value_type relaxM1 = sp.params.relax - 1;
  std::array<value_type, 4> dsdSdd{};
  for (int w = 0; w < 4; ++w) dsdSdd[w] = s.dsd[w] * sdd + sd * s.dsdd[w];
  const Eigen::Index dof = m_path->dof();
  for (Eigen::Index j = 0; j < dof; ++j) {
    const value_type dqj = dq[j], ddqj = ddq[j], dddqj = dddq[j];
    const value_type P = dddqj * sd3 + ddqj * sdsdd3;
    // Variation of q' N + T P with the sample position.
    const value_type dJds = s.Nbar * ddqj + T3 * dddqj * sd * sdd;
    const value_type cDdd = T3sd2 * dddqj, cDd = T3 * ddqj;
    std::array<value_type, 4> d;
    value_type cst = dqj * s.Nbar + T * P;
    for (int w = 0; w < 4; ++w) {
      d[w] = dqj * s.dN[w] + cDdd * s.dsd[w] + cDd * dsdSdd[w] + P * g[w] + dJds * s.ds[w];
      cst -= d[w] * m.zbar[w];
    }
    const value_type dDotMid = fast ? (d[0] * sp.fastMid[0] + d[1] * sp.fastMid[1] +
                                       d[2] * sp.fastMid[2] + d[3] * sp.fastMid[3])
                                    : 0.0;
    const value_type rawHi = m_jhi(k, j), rawLo = m_jlo(k, j);
    if (std::isfinite(rawHi)) {
      const value_type scaleHi = rawHi > 0 ? rawHi : std::max<value_type>(std::abs(rawHi), 1.0);
      const value_type jhi = rawHi + relaxM1 * scaleHi;
      if (fast)
        emitFast(d[0] - jhi * g[0], d[1] - jhi * g[1], d[2] - jhi * g[2], d[3] - jhi * g[3],
                 jhi * m.c0 - cst, dDotMid - jhi * gDotMid);
      else
        addSubproblemRow(
            sp, 2 * k, {d[0] - jhi * g[0], d[1] - jhi * g[1], d[2] - jhi * g[2], d[3] - jhi * g[3]},
            jhi * m.c0 - cst, std::max(std::abs(jhi), scaleHi) * T);
    }
    if (std::isfinite(rawLo)) {
      const value_type scaleLo = rawLo < 0 ? -rawLo : std::max<value_type>(std::abs(rawLo), 1.0);
      const value_type jlo = rawLo - relaxM1 * scaleLo;
      if (fast)
        emitFast(-d[0] + jlo * g[0], -d[1] + jlo * g[1], -d[2] + jlo * g[2], -d[3] + jlo * g[3],
                 -jlo * m.c0 + cst, jlo * gDotMid - dDotMid);
      else
        addSubproblemRow(
            sp, 2 * k,
            {-d[0] + jlo * g[0], -d[1] + jlo * g[1], -d[2] + jlo * g[2], -d[3] + jlo * g[3]},
            -jlo * m.c0 + cst, std::max(std::abs(jlo), scaleLo) * T);
    }
  }
}

// Generalized third-order rows: Fa * N + T * (Fb*sd*sdd + Fc*sd^3 + Fe*sd - R) <= 0.
void Toppra3Core::addThirdOrderRows(Subproblem& sp, Eigen::Index k, const SampleModel& s,
                                    const IntervalModel& m) {
  const value_type D = m.D, T = m.T, sd = s.sd, sdd = s.sdd, Nbar = s.Nbar;
  const std::array<value_type, 4>& g = m.g;
  const value_type theta = s.point.theta;
  const value_type lam = theta <= 0   ? 0.0
                         : theta >= 1 ? 1.0
                                      : vegam::detail::insideInterval(s.pos, D) / D;
  const value_type sd2 = sd * sd, sd3 = sd2 * sd, sdsdd = sd * sdd;
  const bool ok = forEachThirdOrderRow(k, lam, sp.params.relax, [&](const ThirdOrderRow& row) {
    const value_type P = row.Fb * sdsdd + row.Fc * sd3 + row.Fe * sd;
    const value_type H = row.Fa * Nbar + T * (P - row.R);
    const value_type dPdsd = row.Fb * sdd + 3 * row.Fc * sd2 + row.Fe;
    const value_type dPdsdd = row.Fb * sd;
    const value_type dHds =
        s.interior
            ? (row.dFa * Nbar + T * (row.dFb * sdsdd + row.dFc * sd3 + row.dFe * sd - row.dR)) / D
            : 0.0;
    std::array<value_type, 4> d;
    value_type cst = H;
    for (int w = 0; w < 4; ++w) {
      d[w] = row.Fa * s.dN[w] + (P - row.R) * g[w] + T * (dPdsd * s.dsd[w] + dPdsdd * s.dsdd[w]) +
             dHds * s.ds[w];
      cst -= d[w] * m.zbar[w];
    }
    addSubproblemRow(sp, 2 * k, d, -cst, T * row.scale);
  });
  if (!ok) sp.infeasible = true;
}

void Toppra3Core::addRegularizationCost(const Subproblem& sp, value_type weight) {
  const Eigen::Index N = sp.N;
  auto addVariation = [&](Eigen::Index g0, const std::array<value_type, 6>& c, value_type c0,
                          value_type w, int width) {
    std::array<value_type, 6> coef{};
    Eigen::Index start = -1;
    value_type maxabs = 0;
    for (int i = 0; i < width; ++i) {
      const Eigen::Index col = g0 + i < 2 * (N + 1) ? m_colOf[g0 + i] : -1;
      if (col < 0 || c[i] == 0) continue;
      if (start < 0) start = col;
      coef[col - start] = c[i] * m_scale[col];
      maxabs = std::max(maxabs, std::abs(coef[col - start]));
    }
    if (start < 0 || maxabs == 0 || w <= 0) return;
    for (int i = 0; i < width; ++i) coef[i] /= maxabs;
    m_lp->addAbsoluteCost(start, coef.data(), -c0 / maxabs, weight * w * maxabs, width);
  };
  auto intervalFree = [&](Eigen::Index k) {
    return m_colOf[2 * k] >= 0 || m_colOf[2 * k + 1] >= 0 || m_colOf[2 * k + 2] >= 0 ||
           m_colOf[2 * k + 3] >= 0;
  };
  for (Eigen::Index k = 0; k < N; ++k) {
    const bool freeK = !m_localResolve || intervalFree(k);
    const bool freePrev = !m_localResolve || (k > 0 && intervalFree(k - 1));
    if (!freeK && !freePrev) continue;
    const std::size_t ku = static_cast<std::size_t>(k);
    const auto& ms = m_pathJerkStart[ku];
    if (k > 0) {
      const auto& pe = m_pathJerkEnd[ku - 1];
      addVariation(2 * (k - 1), {-pe[0], -pe[1], ms[0] - pe[2], ms[1] - pe[3], ms[2], ms[3]},
                   ms[4] - pe[4], sp.wj * m_jerkWeight[k], 6);
    }
    if (!freeK) continue;
    const auto& me = m_pathJerkEnd[ku];
    const auto& mr = m_ripple[ku];
    // Both penalties scale |NE - NS| (one by wRamp / T, one by wRipple) with
    // positive weights, so wRamp * |(NE - NS) / T| + wRipple * |NE - NS| is
    // identically |(wRamp / T + wRipple) * (NE - NS)| — one L1 term per interval.
    const value_type wRamp =
        sp.wj * kJerkRampWeight * 0.5 * (m_jerkWeight[k] + m_jerkWeight[k + 1]);
    const value_type wRipple = sp.wa * 0.5 * (m_accelWeight[k] + m_accelWeight[k + 1]) / 8;
    if (wRamp > 0 || wRipple > 0) {
      addVariation(
          2 * k,
          {wRamp * (me[0] - ms[0]) + wRipple * mr[0], wRamp * (me[1] - ms[1]) + wRipple * mr[1],
           wRamp * (me[2] - ms[2]) + wRipple * mr[2], wRamp * (me[3] - ms[3]) + wRipple * mr[3], 0,
           0},
          wRamp * (me[4] - ms[4]) + wRipple * mr[4], 1.0, 4);
    }
  }
}

// Exact L1 elastic hinge M * max(0, c^T z - rhs) = 0.5*M*(|c^T z - rhs| + c^T z - rhs)
// via BandedLP's O(1) abs-cost elimination (M > duration sensitivity so feasibility wins).
void Toppra3Core::addElasticPenalties(value_type regWeight) {
  constexpr value_type kElasticPenalty = 10.0;
  for (const ElasticRow& er : m_elasticRows) {
    const value_type wRow = std::min<value_type>(
        1e4, std::max<value_type>(10.0, kElasticPenalty * regWeight * er.invRowScale));
    if (er.alwaysViolated) {
      for (int w = 0; w < er.width; ++w) m_f[er.start + w] += wRow * er.coef[w];
    } else {
      for (int w = 0; w < er.width; ++w) m_f[er.start + w] += 0.5 * wRow * er.coef[w];
      m_lp->addAbsoluteCost(er.start, er.coef, er.rhs, 0.5 * wRow, er.width);
    }
  }
}

bool Toppra3Core::solveSubproblem(const Vector& xbar, const Vector& abar,
                                  const SubproblemParams& params, Vector& xnew, Vector& anew) {
  const Eigen::Index N = m_N;
  const value_type wj = m_jerkRegularization, wa = m_accelerationRegularization;
  const bool regularize = wj > 0 || wa > 0;
  Subproblem sp{xbar, abar, params};
  sp.relaxOthers = params.relax > 1;
  sp.N = N;
  sp.ncols = static_cast<Eigen::Index>(
      std::count_if(m_colOf.begin(), m_colOf.end(), [](Eigen::Index c) { return c >= 0; }));
  sp.wj = wj;
  sp.wa = wa;
  if (regularize) {
    const std::size_t n = static_cast<std::size_t>(N);
    m_pathJerkStart.resize(n);
    m_pathJerkEnd.resize(n);
    m_ripple.resize(n);
  }
  prepareInteriorCache(xbar, abar, true, true);
  setSubproblemBounds(sp);

  m_lp->reset(sp.ncols);
  auto& hardRows = m_interiorCache->hardRows;
  hardRows.reset(*m_lp, m_lb, m_ub, m_scale);
  sp.hardRows = &hardRows;
  m_elasticRows.clear();
  addKnotRows(sp);
  m_f.setZero(sp.ncols);
  const bool hasJointJerk = !m_jointJerkConstraints.empty();
  const bool hasGeneral = !m_thirdOrderParams.empty();
  auto intervalFree = [&](Eigen::Index k) {
    return m_colOf[2 * k] >= 0 || m_colOf[2 * k + 1] >= 0 || m_colOf[2 * k + 2] >= 0 ||
           m_colOf[2 * k + 3] >= 0;
  };
  for (Eigen::Index k = 0; k < N; ++k) {
    sp.fastActive = false;
    if (m_localResolve && !intervalFree(k)) {
      if (regularize && ((k > 0 && intervalFree(k - 1)) || (k + 1 < N && intervalFree(k + 1)))) {
        const IntervalModel m = linearizeInterval(sp, k);
        setPathJerkModels(k, m);
      }
      continue;
    }
    const IntervalModel m = linearizeInterval(sp, k);
    if (regularize) setPathJerkModels(k, m);
    if (!sp.params.elastic) {
      const Eigen::Index c0 = m_colOf[2 * k];
      if (c0 >= 0 && m_colOf[2 * k + 1] == c0 + 1 && m_colOf[2 * k + 2] == c0 + 2 &&
          m_colOf[2 * k + 3] == c0 + 3) {
        sp.fastActive = true;
        sp.fastStart = c0;
        for (int w = 0; w < 4; ++w) {
          const value_type lb = m_lb[c0 + w], ub = m_ub[c0 + w];
          sp.fastScale[w] = m_scale[c0 + w];
          sp.fastMid[w] = 0.5 * (lb + ub);
          sp.fastHalf[w] = 0.5 * (ub - lb);
        }
      }
    }
    addVelocityHullRows(sp, k, m);
    for (Eigen::Index p = m_pointBegin[k]; p < m_pointBegin[k + 1]; ++p) {
      const SampleModel s = sampleModel(k, p, m);
      if (s.interior) addInteriorRows(sp, k, s, m);
      if (hasJointJerk) addJointJerkRows(sp, k, s, m);
      if (hasGeneral) addThirdOrderRows(sp, k, s, m);
    }
  }
  sp.fastActive = false;
  hardRows.flush();
  if (sp.infeasible) {
    VEGAM_LOG_DEBUG("TOPPRA3: trivially infeasible row");
    return false;
  }

  m_f = m_f.cwiseProduct(m_scale);
  const value_type fmax = m_f.cwiseAbs().maxCoeff();
  if (fmax > 0) m_f /= fmax;
  const value_type regWeight = m_regularizationTime / (fmax > 0 ? fmax : 1);
  if (regularize) addRegularizationCost(sp, regWeight);
  if (params.elastic && !m_elasticRows.empty()) addElasticPenalties(regWeight);

  m_z.resize(sp.ncols);
  for (Eigen::Index g = 0; g < 2 * (N + 1); ++g) {
    const Eigen::Index col = m_colOf[g];
    if (col >= 0) m_z[col] = std::min(std::max(sp.value(g), m_lb[col]), m_ub[col]) / m_scale[col];
  }
  m_lp->options().tolerance = params.lpTolerance;
  m_lp->options().abort_on_divergence = m_localResolve;
  auto runLP = [&](int maxCorrectors) {
    ++m_lpSolves;
    if (m_localResolve) ++m_localLpSolves;
    m_lp->options().max_correctors = maxCorrectors;
    return m_lp->solve(m_f, m_z);
  };
  solver::BandedLP::Status status = runLP(0);
  if (status == solver::BandedLP::Status::MaxIterations) {
    // Retry once with Gondzio centrality correctors on degenerate subproblems.
    status = runLP(2);
  }
  if (status != solver::BandedLP::Status::Optimal) {
    VEGAM_LOG_DEBUG("BandedLP failed with status " << static_cast<int>(status) << " after "
                                                   << m_lp->iterations() << " iterations");
    return false;
  }

  xnew = xbar;
  anew = abar;
  for (Eigen::Index g = 0; g < 2 * (N + 1); ++g) {
    const Eigen::Index col = m_colOf[g];
    if (col < 0) continue;
    const value_type v = std::min(std::max(m_z[col] * m_scale[col], m_lb[col]), m_ub[col]);
    (g % 2 == 0 ? xnew : anew)[g / 2] = v;
  }
  return true;
}

}  // namespace algorithm
}  // namespace vegam
