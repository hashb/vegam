// Ideas from intrinsic-core (https://github.com/intrinsic-ai/intrinsic-core):
// the iterative limit enforcement, which tightens the overshooting limits and solves again.
// No code from intrinsic-core is included.

#include "algorithm/toppra3_core.hpp"

#include "algorithm/tool_curve.hpp"
#include "algorithm/torque_curve.hpp"
#include "constraint/path_derivative_cache.hpp"
#include "constraint/raw_params.hpp"
#include "hard_constraint_rows.hpp"
#include "log_internal.hpp"
#include "parameterizer/quintic_helpers.hpp"
#include "tolerances.hpp"
#include "toppra3_subproblem.hpp"
#include "toppra3_types.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <typeinfo>
#include <vegam/constraint/joint_acceleration.hpp>
#include <vegam/constraint/joint_velocity.hpp>
#include <vegam/parameterizer.hpp>

namespace vegam {
namespace algorithm {
namespace {
constexpr value_type kJerkRampWeight = 0.5;
using vegam::detail::TorqueCurve;
}  // namespace

const TorqueCurve* Toppra3Core::torqueCurve() const {
  return m_torqueCurve && m_torqueCurve->ready() && hasThirdOrderConstraints() ? m_torqueCurve.get()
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

void Toppra3Core::thirdOrderRowEnd(value_type scaleLimit, value_type tight, value_type g,
                                   value_type fd, value_type& rhs, value_type& scale) {
  rhs = tightenedHeadroom(scaleLimit, tight, g, fd);
  scale = rhs > 0 ? rhs : std::max<value_type>({std::abs(g), std::abs(fd), 1.0});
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
  const bool l2 = curveMode();
  auto term = [&](value_type w, value_type v) { return l2 ? 0.5 * w * v * v : w * std::abs(v); };
  value_type Ttotal = 0, penalty = 0, previous = 0;
  for (Eigen::Index k = 0; k < m_N; ++k) {
    const value_type v0 = std::sqrt(std::max(x[k], 0.0)), v1 = std::sqrt(std::max(x[k + 1], 0.0));
    const value_type T = vegam::detail::intervalDuration(m_deltas[k], v0, v1, a[k], a[k + 1]);
    if (!std::isfinite(T) || !(T > 0)) return infty;
    Ttotal += T;
    const value_type dv = (v1 - v0) / T;
    const value_type start = (6 * dv - 4 * a[k] - 2 * a[k + 1]) / T;
    const value_type end = (-6 * dv + 2 * a[k] + 4 * a[k + 1]) / T;
    if (k > 0) penalty += term(wj, m_jerkWeight[k] * (start - previous));
    const value_type dJerk = end - start;
    penalty += term(wj * kJerkRampWeight, 0.5 * (m_jerkWeight[k] + m_jerkWeight[k + 1]) * dJerk) +
               term(wa, 0.5 * (m_accelWeight[k] + m_accelWeight[k + 1]) * (T / 8) * dJerk);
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
  auto& ic = *m_interiorCache;
  const Eigen::Index nInterior = m_interiorBegin.empty() ? 0 : m_interiorBegin[m_N];
  if (nInterior == 0) {
    ic.s.resize(0);
    ic.valid = ic.constraintsValid = true;
    return;
  }
  const Vector& g = m_data.gridpoints;
  Vector& sNext = ic.sScratch;
  sNext.resize(nInterior);
  for (Eigen::Index k = 0; k < m_N; ++k) {
    if (m_interiorBegin[k] == m_interiorBegin[k + 1]) continue;
    const value_type D = m_deltas[k], a0 = a[k], a1 = a[k + 1];
    const value_type v0 = std::sqrt(useFloor ? flooredX(x, k) : std::max(x[k], 0.0));
    const value_type v1 = std::sqrt(useFloor ? flooredX(x, k + 1) : std::max(x[k + 1], 0.0));
    const value_type T = vegam::detail::intervalDuration(D, v0, v1, a0, a1);
    const bool okT = std::isfinite(T) && T > 0;
    for (Eigen::Index p = m_pointBegin[k]; p < m_pointBegin[k + 1]; ++p) {
      const Eigen::Index idx = m_interiorOfPoint[p];
      if (idx < 0) continue;
      const ProfilePoint& c = m_points[p];
      const value_type pos =
          okT ? (T * (c.sv0 * v0 + c.sv1 * v1) + T * T * (c.sa0 * a0 + c.sa1 * a1)) : (c.theta * D);
      sNext[idx] = g[k] + vegam::detail::insideInterval(pos, D);
    }
  }
  const bool sameS = ic.valid && ic.s.size() == nInterior && ic.s == sNext;
  bool incrementalPath = false;
  if (!sameS) {
    auto& changed = ic.changedIdx;
    changed.clear();
    if (ic.valid && ic.s.size() == nInterior &&
        ic.dq.size() == static_cast<std::size_t>(nInterior)) {
      for (Eigen::Index i = 0; i < nInterior; ++i)
        if (ic.s[i] != sNext[i]) changed.push_back(i);
      incrementalPath =
          !changed.empty() && changed.size() * 2 < static_cast<std::size_t>(nInterior);
    }
    if (incrementalPath) {
      const Eigen::Index nCh = static_cast<Eigen::Index>(changed.size());
      ic.sChanged.resize(nCh);
      for (Eigen::Index j = 0; j < nCh; ++j)
        ic.sChanged[j] = ic.s[changed[static_cast<std::size_t>(j)]] =
            sNext[changed[static_cast<std::size_t>(j)]];
    } else {
      ic.s.swap(sNext);
    }
    const Vector& sEval = incrementalPath ? ic.sChanged : ic.s;
    Vectors &dqDst = incrementalPath ? ic.dqChanged : ic.dq,
            &ddqDst = incrementalPath ? ic.ddqChanged : ic.ddq,
            &dddqDst = incrementalPath ? ic.dddqChanged : ic.dddq;
    m_path->evalInto(sEval, 1, dqDst);
    m_path->evalInto(sEval, 2, ddqDst);
    m_path->evalInto(sEval, 3, dddqDst);
    if (incrementalPath)
      for (std::size_t j = 0; j < changed.size(); ++j) {
        const std::size_t idx = static_cast<std::size_t>(changed[j]);
        ic.dq[idx] = dqDst[j];
        ic.ddq[idx] = ddqDst[j];
        ic.dddq[idx] = dddqDst[j];
      }
    ic.valid = true;
  }
  const bool canPatchRows = incrementalPath && ic.constraintsValid;
  if (!sameS) ic.constraintsValid = false;
  if (!needConstraints || ic.constraintsValid) return;
  if (!ic.evals.empty()) {
    const bool partial =
        canPatchRows && std::all_of(ic.evals.begin(), ic.evals.end(),
                                    [](const InteriorConstraintEval& ev) { return ev.constantF; });
    const auto& changed = ic.changedIdx;
    const Eigen::Index nEval = partial ? static_cast<Eigen::Index>(changed.size()) : nInterior;
    const Vector& sEval = partial ? ic.sChanged : ic.s;
    const vegam::detail::PathDerivativeCache pathData(
        *m_path, sEval, &(partial ? ic.dqChanged : ic.dq), &(partial ? ic.ddqChanged : ic.ddq));
    const vegam::detail::PathDerivativeCacheScope cacheScope(&pathData);
    for (InteriorConstraintEval& ev : ic.evals) {
      const ConstraintParams& prm = m_params[ev.paramIdx];
      vegam::detail::computeRawParams(*m_constraints[prm.cid], *m_path, sEval, ic.aScratch,
                                      ic.bScratch, ic.cScratch, ic.FScratch, ic.gScratch,
                                      ic.uScratch, ic.xScratch);
      const std::size_t nInt = static_cast<std::size_t>(nEval), nF = ev.constantF ? 1 : nInt;
      if (ic.aScratch.size() != nInt || ic.bScratch.size() != nInt || ic.cScratch.size() != nInt ||
          ic.FScratch.size() != nF || ic.gScratch.size() != nF)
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
        const std::size_t fk = ev.constantF ? 0 : static_cast<std::size_t>(j);
        if (!ic.aScratch[j].allFinite() || !ic.bScratch[j].allFinite() ||
            !ic.cScratch[j].allFinite() || !ic.FScratch[fk].allFinite() || ic.gScratch[fk].hasNaN())
          throw std::invalid_argument("Constraint " + std::to_string(prm.cid) +
                                      ": interior parameter is not finite.");
        ev.Fa[dst].noalias() = ic.FScratch[fk] * ic.aScratch[j];
        ev.Fb[dst].noalias() = ic.FScratch[fk] * ic.bScratch[j];
        ev.Fc[dst].noalias() = ic.FScratch[fk] * ic.cScratch[j];
        ev.G[dst] = ic.gScratch[fk];
      }
    }
  }
  ic.constraintsValid = true;
}

template <bool NeedDerivs, typename F>
void Toppra3Core::forEachInteriorRow(Eigen::Index k, Eigen::Index interiorIdx, value_type sd,
                                     value_type sdd, F&& f) const {
  const Vector& g = m_data.gridpoints;
  const value_type D = m_deltas[k], sp = m_interiorCache->s[interiorIdx], lam = (sp - g[k]) / D;
  const value_type tight = 1 - modelMargin(), sd2 = sd * sd,
                   minStep = vegam::detail::kRelativeZero * D;
  const Eigen::Index ib0 = m_interiorBegin[k], ib1 = m_interiorBegin[k + 1],
                     nInterior = m_interiorCache->s.size();
  const bool leftInt =
      NeedDerivs && interiorIdx > ib0 && sp - m_interiorCache->s[interiorIdx - 1] > minStep;
  const bool rightInt =
      NeedDerivs && interiorIdx + 1 < ib1 && m_interiorCache->s[interiorIdx + 1] - sp > minStep;
  const value_type sLG = leftInt ? m_interiorCache->s[interiorIdx - 1] : g[k];
  const value_type sRG = rightInt ? m_interiorCache->s[interiorIdx + 1] : g[k + 1];
  static const Vector kEmptyVec;
  using Ref = Eigen::Ref<const Vector>;

  for (const InteriorConstraintEval& ev : m_interiorCache->evals) {
    const ConstraintParams& prm = m_params[ev.paramIdx];
    const value_type k0 = limitScale(prm.cid, k), k1 = limitScale(prm.cid, k + 1);
    const value_type kP = k0 + lam * (k1 - k0);
    const Vector &FaP = ev.Fa[interiorIdx], &FbP = ev.Fb[interiorIdx], &FcP = ev.Fc[interiorIdx],
                 &GP = ev.G[interiorIdx];
    if constexpr (!NeedDerivs) {
      for (Eigen::Index r = 0; r < GP.size(); ++r)
        if (!(std::isinf(GP[r]) && GP[r] > 0))
          f(FaP[r] * sdd + FbP[r] * sd2 - tightenedHeadroom(kP, tight, GP[r], FcP[r]), 0.0, 0.0,
            0.0, std::abs(kP * GP[r]));
      continue;
    }
    const bool sameLimits = m_limitSteps->constantInIntervals(prm.cid);
    struct Side {
      bool ok;
      value_type d, scale;
      Ref Fa, Fb, Fc, G;
      value_type eval(Eigen::Index r, value_type sddv, value_type sd2v, value_type t,
                      bool& has) const {
        has = ok && !(std::isinf(G[r]) && G[r] > 0);
        return has ? Fa[r] * sddv + Fb[r] * sd2v -
                         tightenedHeadroom(scale, t, G[r], Fc.size() > 0 ? Fc[r] : 0.0)
                   : 0.0;
      }
    };
    auto makeSide = [&](bool useInt, Eigen::Index adj, Eigen::Index col, value_type sGrid) -> Side {
      const value_type dGrid = std::abs(sp - sGrid);
      const bool ok = ev.constantF ? (dGrid > 0)
                                   : (adj >= 0 && adj < nInterior &&
                                      std::abs(sp - m_interiorCache->s[adj]) > minStep);
      const value_type d = ev.constantF ? dGrid : (ok ? std::abs(sp - m_interiorCache->s[adj]) : 0);
      value_type sc = kP;
      if (ev.constantF) {
        sc = k0 + ((sGrid - g[k]) / D) * (k1 - k0);
      } else if (ok) {
        const Eigen::Index ki = m_interiorInterval[adj];
        sc = limitScale(prm.cid, ki) + ((m_interiorCache->s[adj] - g[ki]) / m_deltas[ki]) *
                                           (limitScale(prm.cid, ki + 1) - limitScale(prm.cid, ki));
      }
      auto pick = [&](const Vectors& v, const Matrix& m, const Vector& fb) -> Ref {
        return ev.constantF ? (useInt ? Ref(v[adj]) : Ref(m.col(col)))
                            : (ok ? Ref(v[adj]) : Ref(fb));
      };
      const Ref fc = (!ev.constantF || useInt)
                         ? (ok || ev.constantF ? Ref(ev.Fc[adj]) : Ref(FcP))
                         : (prm.hasStaticFc() ? Ref(prm.Fc.col(col)) : Ref(kEmptyVec));
      return {ok,
              d,
              sc,
              pick(ev.Fa, prm.Fa, FaP),
              pick(ev.Fb, prm.Fb, FbP),
              fc,
              sameLimits ? Ref(GP) : pick(ev.G, prm.G, GP)};
    };
    const Side L = makeSide(leftInt, interiorIdx - 1, k, sLG);
    const Side R = makeSide(rightInt, interiorIdx + 1, k + 1, sRG);
    for (Eigen::Index r = 0; r < GP.size(); ++r) {
      if (std::isinf(GP[r]) && GP[r] > 0) continue;
      const value_type hP =
          FaP[r] * sdd + FbP[r] * sd2 - tightenedHeadroom(kP, tight, GP[r], FcP[r]);
      bool hasL = false, hasR = false;
      const value_type hL = L.eval(r, sdd, sd2, tight, hasL);
      const value_type hR = R.eval(r, sdd, sd2, tight, hasR);
      const value_type slope =
          (hasL && hasR) ? (((hR - hP) / R.d) * L.d + ((hP - hL) / L.d) * R.d) / (L.d + R.d)
                         : (hasL ? (hP - hL) / L.d : (hasR ? (hR - hP) / R.d : 0.0));
      f(hP, FaP[r], 2 * FbP[r] * sd, slope, std::abs(kP * GP[r]));
    }
  }
}

void Toppra3Core::buildVelocityHulls() {
  const Eigen::Index N = m_N;
  m_velocityHulls.clear();
  m_velocityHullBegin.assign(N + 1, 0);
  struct VelCache {
    std::size_t cid;
    std::vector<value_type> before, after, conc;
  };
  std::vector<VelCache> caches;
  auto weight = [](const Bound& bound) {
    return bound[1] > 0 ? (std::isfinite(bound[1]) ? 1 / std::sqrt(bound[1]) : 0.0) : infty;
  };
  for (const ConstraintParams& prm : m_params) {
    if (!prm.hasXbounds) continue;
    VelCache vc{prm.cid,
                std::vector<value_type>(static_cast<std::size_t>(N + 1)),
                {},
                std::vector<value_type>(static_cast<std::size_t>(N + 1), 0.0)};
    for (std::size_t i = 0; i < vc.before.size(); ++i) vc.before[i] = weight(prm.xbound[i]);
    vc.after = vc.before;
    const auto steps = m_limitSteps->gridSteps(prm.cid);
    if (!steps.empty()) {
      Vector sides(2 * static_cast<Eigen::Index>(steps.size()));
      for (std::size_t j = 0; j < steps.size(); ++j) {
        sides[2 * static_cast<Eigen::Index>(j)] = m_limitSteps->before(steps[j].gridpoint);
        sides[2 * static_cast<Eigen::Index>(j) + 1] = m_limitSteps->after(steps[j].gridpoint);
      }
      Vectors a, b, c, g;
      Matrices F;
      Bounds ubound, xbound;
      vegam::detail::computeRawParams(*m_constraints[prm.cid], *m_path, sides, a, b, c, F, g,
                                      ubound, xbound);
      for (std::size_t j = 0; j < steps.size(); ++j) {
        const auto gi = static_cast<std::size_t>(steps[j].gridpoint);
        vc.before[gi] = weight(xbound[2 * j]);
        vc.after[gi] = weight(xbound[2 * j + 1]);
      }
    }
    for (Eigen::Index i = 1; i < N; ++i) {
      const std::size_t iu = static_cast<std::size_t>(i);
      const value_type wm = vc.after[iu - 1], wc = vc.before[iu], wp = vc.before[iu + 1];
      if (wc != vc.after[iu] || !std::isfinite(wm) || !std::isfinite(wc) || !std::isfinite(wp))
        continue;
      const value_type hm = m_deltas[i - 1], hp = m_deltas[i];
      vc.conc[iu] = std::max(0.0, -2 * ((wp - wc) / hp - (wc - wm) / hm) / (hm + hp));
    }
    caches.push_back(std::move(vc));
  }
  m_velocityHulls.reserve(static_cast<std::size_t>(N) * caches.size());
  for (Eigen::Index k = 0; k < N; ++k) {
    m_velocityHullBegin[k] = static_cast<Eigen::Index>(m_velocityHulls.size());
    const value_type D = m_deltas[k];
    const std::size_t ku = static_cast<std::size_t>(k);
    for (const VelCache& vc : caches) {
      const value_type r0 = vc.after[ku], r1 = vc.before[ku + 1];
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
  const value_type D = m_deltas[k], invUnit = T / D;
  f(std::array<value_type, 4>{0, -invUnit, 0, 0}, 0.0, 1.0);
  f(std::array<value_type, 4>{0, 0, -invUnit, 0}, 0.0, 1.0);
  for (Eigen::Index h = m_velocityHullBegin[k]; h < m_velocityHullBegin[k + 1]; ++h) {
    value_type w0 = m_velocityHulls[static_cast<std::size_t>(h)].w0;
    value_type w1 = m_velocityHulls[static_cast<std::size_t>(h)].w1;
    if (w0 >= w1)
      w1 = w0 + (w1 - w0) * std::clamp(v0 * invUnit, 0.0, 1.0);
    else
      w0 = w1 + (w0 - w1) * std::clamp(v1 * invUnit, 0.0, 1.0);
    f(std::array<value_type, 4>{w1, 3 * w0, 0, 0}, 4.0, 4.0);
    f(std::array<value_type, 4>{0, w1, w0, 0}, 2.0, 2.0);
    f(std::array<value_type, 4>{0, 0, 3 * w1, w0}, 4.0, 4.0);
  }
}

template <typename F>
bool Toppra3Core::forEachThirdOrderRow(Eigen::Index k, value_type lam, value_type relax, F&& f,
                                       std::optional<std::size_t> originalConstraint) const {
  const value_type tight = originalConstraint ? 1 : 1 - modelMargin();
  const std::size_t i0 = static_cast<std::size_t>(2 * k), i1 = i0 + 1;
  bool feasible = true;
  for (const ThirdOrderConstraintParams& prm : m_thirdOrderParams) {
    if (originalConstraint && prm.cid != *originalConstraint) continue;
    const value_type k0 = originalConstraint ? 1 : limitScale(prm.cid, k);
    const value_type k1 = originalConstraint ? 1 : limitScale(prm.cid, k + 1);
    const Vector &Fa0 = prm.Fa[i0], &Fa1 = prm.Fa[i1], &Fb0 = prm.Fb[i0], &Fb1 = prm.Fb[i1],
                 &Fc0 = prm.Fc[i0], &Fc1 = prm.Fc[i1], &Fe0 = prm.Fe[i0], &Fe1 = prm.Fe[i1],
                 &Fd0 = prm.Fd[i0], &Fd1 = prm.Fd[i1], &G0 = prm.G[i0], &G1 = prm.G[i1];
    for (Eigen::Index r = 0; r < G0.size(); ++r) {
      if (!std::isfinite(G0[r]) || !std::isfinite(G1[r])) {
        if (G0[r] == -infty || G1[r] == -infty) {
          feasible = false;
          continue;
        }
        if (lam != 0 && lam != 1) continue;
        const auto end = lam == 0 ? i0 : i1;
        if (!std::isfinite(prm.G[end][r])) continue;
        ThirdOrderRow row{
            prm.Fa[end][r], prm.Fb[end][r], prm.Fc[end][r], prm.Fe[end][r], 0, 0, 0, 0, 0, 0, 0};
        thirdOrderRowEnd(lam == 0 ? k0 : k1, tight, prm.G[end][r], prm.Fd[end][r], row.R,
                         row.scale);
        row.R += (relax - 1) * row.scale;
        f(row);
        continue;
      }
      value_type rhs0, scale0, rhs1, scale1;
      thirdOrderRowEnd(k0, tight, G0[r], Fd0[r], rhs0, scale0);
      thirdOrderRowEnd(k1, tight, G1[r], Fd1[r], rhs1, scale1);
      const value_type R0 = rhs0 + (relax - 1) * scale0, R1 = rhs1 + (relax - 1) * scale1;
      const value_type dFa = Fa1[r] - Fa0[r], dFb = Fb1[r] - Fb0[r], dFc = Fc1[r] - Fc0[r],
                       dFe = Fe1[r] - Fe0[r];
      f(ThirdOrderRow{Fa0[r] + lam * dFa, Fb0[r] + lam * dFb, Fc0[r] + lam * dFc,
                      Fe0[r] + lam * dFe, dFa, dFb, dFc, dFe, R0 + lam * (R1 - R0), R1 - R0,
                      scale0 + lam * (scale1 - scale0)});
    }
  }
  return feasible;
}

value_type Toppra3Core::velocityHullViolation(Eigen::Index k, value_type v0, value_type v1,
                                              value_type a0, value_type a1, value_type T) const {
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
    if (m_localResolve && !intervalFree(k)) continue;
    const value_type v0 = std::sqrt(std::max(x[k], 0.0)), v1 = std::sqrt(std::max(x[k + 1], 0.0));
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
    times[segments] = std::nextafter(knots[k + 1], knots[k]);
    Vector s, v, a, j;
    trajectory.evalPathPosition(times, s, v, a, j);
    for (Eigen::Index i = 0; i < times.size(); ++i) {
      const value_type lam =
          i == 0          ? 0
          : i == segments ? 1
                          : std::clamp((s[i] - m_data.gridpoints[k]) / m_deltas[k], 0.0, 1.0);
      const bool ok = forEachThirdOrderRow(
          k, lam, 1,
          [&](const ThirdOrderRow& row) {
            const value_type lhs =
                row.Fa * j[i] + row.Fb * v[i] * a[i] + row.Fc * v[i] * v[i] * v[i] + row.Fe * v[i];
            const value_type ratio = std::isfinite(lhs) ? 1 + (lhs - row.R) / row.scale : infty;
            noteLimitRatio(cid, s[i], std::max<value_type>(0, ratio), worst);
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
  value_type violation = 0, v3 = 0;
  const bool hasJointJerk = !m_jointJerkConstraints.empty(), hasGeneral = hasNonCurveThirdOrder();
  const auto& tcs = toolCurves();
  const bool hasToolCurves = std::any_of(tcs.begin(), tcs.end(), [interior](const auto* t) {
    return interior ? t->hasAcceleration() : t->hasJerk();
  });
  const TorqueCurve* curve = torqueCurve();
  const bool hasTorque = interior && curve && curve->hasTorque();
  const bool hasTorqueRate = curve && curve->hasRate();
  const auto& directAccels = m_interiorCache->directAccels;
  const Eigen::Index dof = m_path->dof();
  const value_type tight = 1 - modelMargin();
  if (perInterval) perInterval->assign(m_N, 0);
  auto add = [&](Eigen::Index k, value_type v) {
    violation = std::max(violation, v);
    if (perInterval) (*perInterval)[k] = std::max((*perInterval)[k], v);
  };
  auto add3 = [&](Eigen::Index k, value_type v) {
    v3 = std::max(v3, v);
    add(k, v);
  };
  auto scaleAt = [&](std::size_t cid, Eigen::Index k, value_type lam) {
    const value_type k0 = limitScale(cid, k);
    return k0 + lam * (limitScale(cid, k + 1) - k0);
  };
  for (Eigen::Index k = 0; k < m_N; ++k) {
    if (m_localResolve && !perInterval && !intervalFree(k)) continue;
    const value_type D = m_deltas[k];
    const value_type v0 = std::sqrt(std::max(x[k], 0.0)), v1 = std::sqrt(std::max(x[k + 1], 0.0));
    const value_type T = vegam::detail::intervalDuration(D, v0, v1, a[k], a[k + 1]);
    if (!std::isfinite(T) || !(T > 0)) {
      add3(k, infty);
      if (thirdOrderOnly) *thirdOrderOnly = infty;
      if (!perInterval) return infty;
      continue;
    }
    const value_type dv = (v1 - v0) / T;
    if (interior) add(k, velocityHullViolation(k, v0, v1, a[k], a[k + 1], T));
    for (Eigen::Index p = m_pointBegin[k]; p < m_pointBegin[k + 1]; ++p) {
      const ProfilePoint& c = m_points[p];
      const value_type sd = c.cv0 * v0 + c.cv1 * v1 + T * (c.ca0 * a[k] + c.ca1 * a[k + 1]);
      const value_type sdd = c.cd * dv + c.cb0 * a[k] + c.cb1 * a[k + 1];
      const value_type sddd = (c.ce * dv + c.cf0 * a[k] + c.cf1 * a[k + 1]) / T;
      const bool isInterior = c.theta > 0 && c.theta < 1;
      const value_type pos =
          isInterior ? (T * (c.sv0 * v0 + c.sv1 * v1) + T * T * (c.sa0 * a[k] + c.sa1 * a[k + 1]))
                     : 0.0;
      const value_type u = isInterior ? vegam::detail::insideInterval(pos, D) : 0.0;
      const value_type lam = c.theta <= 0 ? 0.0 : (c.theta >= 1 ? 1.0 : u / D);
      if (isInterior) {
        const Eigen::Index idx = m_interiorOfPoint[p];
        if (interior && idx >= 0) {
          if (!m_interiorCache->evals.empty())
            forEachInteriorRow<false>(
                k, idx, sd, sdd,
                [&](value_type h, value_type, value_type, value_type, value_type scale) {
                  add(k, h / std::max(scale, std::numeric_limits<value_type>::min()));
                });
          const Vector &dqP = m_interiorCache->dq[idx], &ddqP = m_interiorCache->ddq[idx];
          for (const DirectAccelEval& da : directAccels) {
            const ConstraintParams& prm = m_params[da.paramIdx];
            const auto G = da.constant ? prm.G.col(0) : da.intervalG.col(k);
            const value_type sc = scaleAt(prm.cid, k, lam);
            for (Eigen::Index j0 = 0; j0 < dof; j0 += 8) {
              const Eigen::Index nb = std::min<Eigen::Index>(8, dof - j0);
              Arr8 mv = Arr8::Zero();
              BoxBounds8 lim;
              for (Eigen::Index i = 0; i < nb; ++i) {
                mv[i] = dqP[j0 + i] * sdd + ddqP[j0 + i] * (sd * sd);
                lim.set(i, G[j0 + i], G[dof + j0 + i]);
              }
              add(k, evalBox2ndViolation(nb, mv, Arr8::Zero(), lim, sc, tight));
            }
          }
        }
        if (hasTorque) {
          TorqueCurve::Coefficients f;
          curve->eval(k, u, f);
          BoxBounds8 lim;
          const unsigned hiM = curve->upperMask(k), loM = curve->lowerMask(k);
          for (Eigen::Index j = 0; j < curve->dof(); ++j)
            lim.set(j, (hiM & (1u << j)) ? curve->upper(k)[j] : infty,
                    (loM & (1u << j)) ? -curve->lower(k)[j] : infty);
          add(k, evalBox2ndViolation(curve->dof(), f.a * sdd + f.b * (sd * sd), f.c, lim,
                                     scaleAt(curve->constraintId(), k, lam), tight));
        }
      }
      if (hasTorqueRate) {
        Arr8 ratios;
        if (!isInterior) {
          const Arr8 rate =
              (c.theta <= 0 ? curve->rateStart(k) : curve->rateEnd(k)).at(sd, sdd, sddd);
          ratios = (rate * curve->rateInvUpper(k)).max(rate * curve->rateInvLower(k));
        } else {
          curve->rateRatios(k, u, sd, sdd, sddd, ratios.data());
        }
        add3(k, ratios.head(curve->dof()).maxCoeff() / scaleAt(curve->rateId(), k, lam) - tight);
      }
      if (hasJointJerk) {
        const PathDerivatives q = pathDerivativesAt(k, p);
        const value_type sd3 = sd * sd * sd, sdsdd3 = 3 * sd * sdd;
        const value_type *jhiRow = m_jhi.row(k).data(), *jloRow = m_jlo.row(k).data();
        for (Eigen::Index j0 = 0; j0 < dof; j0 += 8) {
          const Eigen::Index nb = std::min<Eigen::Index>(8, dof - j0);
          Arr8 J = Arr8::Zero();
          BoxBounds8 lim;
          for (Eigen::Index i = 0; i < nb; ++i) {
            const Eigen::Index j = j0 + i;
            J[i] = q.dddq[j] * sd3 + q.ddq[j] * sdsdd3 + q.dq[j] * sddd;
            lim.set(i, jhiRow[j], -jloRow[j]);
          }
          add3(k, evalBox2ndViolation(nb, J, Arr8::Zero(), lim, 1.0, 1.0));
        }
      }
      if (hasToolCurves) {
        value_type va, vj;
        toolViolation(k, c.theta, pos, sd, sdd, sddd, interior, va, vj);
        if (interior) add(k, va);
        add3(k, vj);
      }
      if (hasGeneral) {
        const value_type sd3 = sd * sd * sd, sdsdd = sd * sdd;
        const bool ok = forEachThirdOrderRow(k, lam, 1.0, [&](const ThirdOrderRow& row) {
          add3(k,
               (row.Fa * sddd + row.Fb * sdsdd + row.Fc * sd3 + row.Fe * sd - row.R) / row.scale);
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

void Toppra3Core::setSubproblemBounds(Subproblem& sp) {
  const Eigen::Index N = sp.N, L = static_cast<Eigen::Index>(endpointRefinement()) + 1;
  const Vector &xbar = sp.xbar, &abar = sp.abar;
  value_type amax = 0;
  Eigen::Index n = 0;
  for (Eigen::Index k = L; k + L <= N; ++k, ++n) amax += abar[k] * abar[k];
  amax = std::max(n > 0 ? std::sqrt(amax / n) : abar.cwiseAbs().maxCoeff(),
                  1e-9 * m_xScale / (m_data.gridpoints[N] - m_data.gridpoints[0]));
  m_lb.resize(sp.ncols);
  m_ub.resize(sp.ncols);
  m_scale.resize(sp.ncols);
  for (Eigen::Index g = 0; g < 2 * (N + 1); ++g) {
    const Eigen::Index col = m_colOf[g], k = g / 2;
    if (col < 0) continue;
    const value_type rho =
        m_localRadius.size() > 0 ? std::min(sp.params.rho, m_localRadius[k]) : sp.params.rho;
    if (g % 2 == 0) {
      const value_type sc = std::max(xbar[k], xFloor(xbar, k)), r = rho * sc;
      m_ub[col] = std::min(m_xUpperAtGridpoints[k], xbar[k] + r);
      m_lb[col] = std::max({m_xBounds[k][0], xbar[k] - r, 0.0});
      m_scale[col] = sc;
    } else {
      value_type ref = std::max({std::abs(abar[k]), 0.1 * amax, sp.params.aFloor * amax});
      if (k > 0) ref = std::max(ref, 0.25 * std::abs(abar[k - 1]));
      if (k < N) ref = std::max(ref, 0.25 * std::abs(abar[k + 1]));
      for (Eigen::Index j : {k - 1, k})
        if (j >= 0 && j < N) {
          const value_type beta =
              0.5 * (std::sqrt(flooredX(xbar, j)) + std::sqrt(flooredX(xbar, j + 1)));
          ref = std::min(ref, std::max(std::abs(abar[k]), 3 * beta * beta / m_deltas[j]));
        }
      m_ub[col] = abar[k] + rho * ref;
      m_lb[col] = abar[k] - rho * ref;
      m_scale[col] = ref;
    }
    if (m_lb[col] > m_ub[col]) m_lb[col] = m_ub[col];
  }
}

void Toppra3Core::addSubproblemRow(Subproblem& sp, Eigen::Index g0,
                                   const std::array<value_type, 4>& c, value_type rhs,
                                   value_type rowScale) {
  std::array<value_type, 4> coef{};
  value_type maxabs = 0, maxlhs = 0, minlhs = 0, magnitude = std::abs(rhs);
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
    if (!m_localResolve && !sp.params.elastic &&
        rhs < -vegam::detail::kFeasibilitySlack * magnitude)
      sp.infeasible = true;
    return;
  }
  if (maxlhs <= rhs) return;
  const value_type invMax = 1.0 / maxabs;
  for (value_type& v : coef) v *= invMax;
  const value_type rhsNorm = rhs * invMax;
  if (!sp.params.elastic) {
    sp.hardRows->add(start, coef, rhsNorm);
    return;
  }
  const value_type effScale = (rowScale > 0 && std::isfinite(rowScale)) ? rowScale : maxabs;
  m_elasticRows.push_back({start,
                           std::min<int>(4, static_cast<int>(sp.ncols - start)),
                           {coef[0], coef[1], coef[2], coef[3]},
                           rhsNorm,
                           maxabs / effScale,
                           minlhs >= rhs});
}

void Toppra3Core::addKnotRows(Subproblem& sp, Eigen::Index k) {
  const std::size_t begin = m_knotRowBegin[static_cast<std::size_t>(k)],
                    end = m_knotRowBegin[static_cast<std::size_t>(k) + 1];
  if (begin == end) return;
  const Eigen::Index cx = m_colOf[2 * k], ca = m_colOf[2 * k + 1];
  if (m_localResolve && cx < 0 && ca < 0) return;
  const bool fast = !sp.params.elastic && cx >= 0 && ca >= 0;
  const value_type lbX = fast ? m_lb[cx] : 0, ubX = fast ? m_ub[cx] : 0, lbA = fast ? m_lb[ca] : 0,
                   ubA = fast ? m_ub[ca] : 0;
  const value_type midX = 0.5 * (lbX + ubX), midA = 0.5 * (lbA + ubA);
  for (std::size_t i = begin; i < end; ++i) {
    const KnotRow& row = m_knotRows[i];
    if (fast) {
      if (std::max(row.cx * lbX, row.cx * ubX) + std::max(row.ca * lbA, row.ca * ubA) <= row.rhs)
        continue;
      if (sp.fastActive) {
        sp.emitFastNormalized({row.cx, row.ca, 0, 0}, row.rhs,
                              row.rhs - row.cx * midX - row.ca * midA);
        continue;
      }
    }
    addSubproblemRow(sp, 2 * k, {row.cx, row.ca, 0, 0}, row.rhs, row.scale);
  }
}

Toppra3Core::IntervalModel Toppra3Core::linearizeInterval(const Subproblem& sp, Eigen::Index k) {
  const Vector& abar = sp.abar;
  IntervalModel m;
  const value_type D = m.D = m_deltas[k];
  const value_type x0 = flooredX(sp.xbar, k), x1 = flooredX(sp.xbar, k + 1);
  const value_type v0 = m.v0 = std::sqrt(x0), v1 = m.v1 = std::sqrt(x1);
  const value_type beta = 0.5 * (v0 + v1), alpha = (abar[k] - abar[k + 1]) / 12;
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
  m.g = {dT_dbeta / (4 * v0), dT_dalpha / 12, dT_dbeta / (4 * v1), -dT_dalpha / 12};
  m.zbar = {x0, abar[k], x1, abar[k + 1]};
  value_type c0 = T, gMid = 0, gHalf = 0;
  for (int w = 0; w < 4; ++w) {
    const Eigen::Index col = m_colOf[2 * k + w];
    if (col < 0) {
      m.g[w] = m.dzHalf[w] = 0;
      m.dzMid[w] = sp.value(2 * k + w) - m.zbar[w];
      continue;
    }
    c0 -= m.g[w] * m.zbar[w];
    m_f[col] += m.g[w];
    m.dzMid[w] = 0.5 * (m_lb[col] + m_ub[col]) - m.zbar[w];
    m.dzHalf[w] = 0.5 * (m_ub[col] - m_lb[col]);
    gMid += m.g[w] * m.dzMid[w];
    gHalf += std::abs(m.g[w]) * m.dzHalf[w];
  }
  m.c0 = c0;
  m.Tmid = T + gMid;
  m.Tmin = m.Tmid - gHalf;
  const value_type rho_k = 1 / std::max(0.1, 1 - T * T * alpha / D), u = (x1 - x0) / (2 * D);
  m.dvbar = rho_k * u;
  m.a0 = abar[k];
  m.a1 = abar[k + 1];
  m.vfloor0 = std::sqrt(xFloor(sp.xbar, k));
  m.vfloor1 = std::sqrt(xFloor(sp.xbar, k + 1));
  const std::array<value_type, 4> dalpha{0, 1.0 / 12, 0, -1.0 / 12};
  for (int w = 0; w < 4; ++w)
    m.ddv[w] = u * rho_k * rho_k * (2 * T * alpha * m.g[w] + T * T * dalpha[w]) / D;
  m.ddv[0] -= rho_k / (2 * D);
  m.ddv[2] += rho_k / (2 * D);
  return m;
}

void Toppra3Core::setPathJerkModels(Eigen::Index k, const IntervalModel& m) {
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
    const value_type dNS = 6 * m.ddv[w] + (w == 1 ? -4 : w == 3 ? -2 : 0);
    const value_type dNE = -6 * m.ddv[w] + (w == 1 ? 2 : w == 3 ? 4 : 0);
    ms[w] = (dNS - NS / T * m.g[w]) / T;
    me[w] = (dNE - NE / T * m.g[w]) / T;
    mr[w] = dNE - dNS;
    ms[4] -= ms[w] * m.zbar[w];
    me[4] -= me[w] * m.zbar[w];
    mr[4] -= mr[w] * m.zbar[w];
  }
}

void Toppra3Core::addVelocityHullRows(Subproblem& sp, Eigen::Index k, const IntervalModel& m) {
  const value_type v0 = m.v0, v1 = m.v1, a0 = m.a0, a1 = m.a1, T = m.T;
  const std::array<value_type, 4> P{v0, v0 + a0 * T / 3, v1 - a1 * T / 3, v1};
  std::array<std::array<value_type, 4>, 4> dP{};
  dP[0][0] = 1 / (2 * std::max(v0, m.vfloor0));
  dP[3][2] = 1 / (2 * std::max(v1, m.vfloor1));
  for (int w = 0; w < 4; ++w) {
    dP[1][w] = dP[0][w] + a0 / 3 * m.g[w];
    dP[2][w] = dP[3][w] - a1 / 3 * m.g[w];
  }
  dP[1][1] += T / 3;
  dP[2][3] -= T / 3;
  forEachVelocityHullRow(
      k, v0, v1, T, [&](const std::array<value_type, 4>& c, value_type rhs, value_type scale) {
        const value_type h = c[0] * P[0] + c[1] * P[1] + c[2] * P[2] + c[3] * P[3] - rhs;
        std::array<value_type, 4> d;
        for (int w = 0; w < 4; ++w)
          d[w] = c[0] * dP[0][w] + c[1] * dP[1][w] + c[2] * dP[2][w] + c[3] * dP[3][w];
        sp.emitScreened(k, m, d, h, sp.relaxOthers ? 0.75 * std::max(0.0, h) : 0.0, scale);
      });
}

Toppra3Core::SampleModel Toppra3Core::sampleModel(Eigen::Index k, Eigen::Index p,
                                                  const IntervalModel& m) const {
  const ProfilePoint& c = m_points[p];
  const Eigen::Index idx = m_interiorOfPoint[p];
  const bool interior = idx >= 0;
  const value_type v0 = m.v0, v1 = m.v1, a0 = m.a0, a1 = m.a1, T = m.T;
  const value_type ca = c.ca0 * a0 + c.ca1 * a1, Sv = c.sv0 * v0 + c.sv1 * v1,
                   Sa = c.sa0 * a0 + c.sa1 * a1;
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
                interior ? (T * Sv + T * T * Sa) : 0.0};
  for (int w = 0; w < 4; ++w) {
    s.dsd[w] += ca * m.g[w];
    s.dsdd[w] = c.cd * m.ddv[w];
    s.dN[w] = c.ce * m.ddv[w];
    s.ds[w] = interior ? (Sv + 2 * T * Sa) * m.g[w] : 0;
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
  return s;
}

void Toppra3Core::addInteriorRows(Subproblem& sp, Eigen::Index k, const SampleModel& s,
                                  const IntervalModel& m) {
  forEachInteriorRow<true>(
      k, s.interiorIdx, s.sd, s.sdd,
      [&](value_type h, value_type dhdsdd, value_type dhdsd, value_type dhds, value_type scale) {
        const value_type slack =
            sp.relaxOthers
                ? std::max({0.0, sp.params.interiorKeep * h, (sp.params.relax - 1) * scale})
                : 0.0;
        std::array<value_type, 4> d;
        for (int w = 0; w < 4; ++w) d[w] = dhdsdd * s.dsdd[w] + dhdsd * s.dsd[w] + dhds * s.ds[w];
        sp.emitScreened(k, m, d, h, slack, scale);
      });
}

void Toppra3Core::addDirectBoxRows(Subproblem& sp, Eigen::Index k, const SampleModel& s,
                                   const IntervalModel& m) {
  const value_type D = m.D, T = m.T, sd = s.sd, sdd = s.sdd, sd2 = sd * sd,
                   tight = 1 - modelMargin();
  const value_type u =
      s.interior ? vegam::detail::insideInterval(s.pos, D) : (s.point.theta <= 0 ? 0.0 : D);
  const Eigen::Index dof = m_path->dof();
  const Arr8 zero = Arr8::Zero();
  auto scaleOf = [&](std::size_t cid, value_type& slope) {
    const value_type k0 = limitScale(cid, k), k1 = limitScale(cid, k + 1);
    slope = (k1 - k0) / D;
    return k0 + u * slope;
  };
  if (s.interior) {
    for (const DirectAccelEval& da : m_interiorCache->directAccels) {
      const ConstraintParams& prm = m_params[da.paramIdx];
      value_type slope;
      const value_type sc = scaleOf(prm.cid, slope);
      const auto G = da.constant ? prm.G.col(0) : da.intervalG.col(k);
      for (Eigen::Index j0 = 0; j0 < dof; j0 += 8) {
        const Eigen::Index nb = std::min<Eigen::Index>(8, dof - j0);
        Arr8 vdq = zero, vddq = zero, vdddq = zero;
        BoxBounds8 lim;
        for (Eigen::Index i = 0; i < nb; ++i) {
          const Eigen::Index j = j0 + i;
          vdq[i] = s.q.dq[j];
          vddq[i] = s.q.ddq[j];
          vdddq[i] = s.q.dddq[j];
          lim.set(i, G[j], G[dof + j]);
        }
        if (lim.infeasible) sp.infeasible = true;
        sp.emitBox2nd<false>(k, s, m, nb, vdq, vddq, zero, vddq, vdddq, zero, lim.hi, lim.lo,
                             lim.hiMask, lim.loMask, sc, slope, tight);
      }
    }
    if (const TorqueCurve* curve = torqueCurve(); curve && curve->hasTorque()) {
      TorqueCurve::Coefficients f, df;
      curve->eval(k, u, f, &df);
      value_type slope;
      const value_type sc = scaleOf(curve->constraintId(), slope);
      sp.emitBox2nd<true>(k, s, m, curve->dof(), f.a, f.b, f.c, df.a, df.b, df.c, curve->upper(k),
                          -curve->lower(k), curve->upperMask(k), curve->lowerMask(k), sc, slope,
                          tight);
    }
  }
  if (const TorqueCurve* curve = torqueCurve(); curve && curve->hasRate()) {
    TorqueCurve::RateCoefficients fBuf, df;
    const auto& f = !s.interior ? (s.point.theta <= 0 ? curve->rateStart(k) : curve->rateEnd(k))
                                : (curve->evalRate(k, u, fBuf, &df), fBuf);
    const Arr8 P = f.p * (sd * sdd) + f.q * (sd2 * sd) + f.r * sd;
    const Arr8 dPdsd = f.p * sdd + f.q * (3 * sd2) + f.r, dPdsdd = f.p * sd,
               H = f.a * s.Nbar + T * P;
    std::array<Arr8, 4> d;
    if (s.interior) {
      const Arr8 along = df.a * s.Nbar + T * (df.p * (sd * sdd) + df.q * (sd2 * sd) + df.r * sd);
      for (int w = 0; w < 4; ++w)
        d[w] = f.a * s.dN[w] + P * m.g[w] + dPdsd * (T * s.dsd[w]) + dPdsdd * (T * s.dsdd[w]) +
               along * s.ds[w];
    } else {
      for (int w = 0; w < 4; ++w) d[w] = f.a * s.dN[w] + P * m.g[w];
      const int iw = s.point.theta <= 0 ? 0 : 2;
      d[iw] += dPdsd * (T * s.dsd[iw]);
      d[iw + 1] += dPdsdd * T;
    }
    value_type slope;
    const value_type sc = scaleOf(curve->rateId(), slope), rt = sp.params.relax * tight;
    const Arr8 upper = curve->rateUpper(k), negLo = -curve->rateLower(k);
    const Arr8 drHi = (rt * slope) * upper, drLo = (rt * slope) * negLo;
    const bool vary = s.interior && slope != 0;
    sp.emitBox3rd(k, s, m, curve->dof(), H, d, (rt * sc) * upper, (rt * sc) * negLo, sc * upper,
                  sc * negLo, vary ? &drHi : nullptr, vary ? &drLo : nullptr,
                  curve->rateUpperMask(k), curve->rateLowerMask(k));
  }
  if (!m_jointJerkConstraints.empty()) {
    const value_type sd3 = sd2 * sd, sdsdd3 = 3 * sd * sdd, Tsdsdd3 = T * sdsdd3, Tsd3 = T * sd3;
    const value_type T3 = 3 * T, T3sd2 = T3 * sd2, relaxM1 = sp.params.relax - 1;
    std::array<value_type, 4> aDd{}, aDdd{};
    for (int w = 0; w < 4; ++w) {
      aDd[w] = T3 * (s.dsd[w] * sdd + sd * s.dsdd[w]) + sdsdd3 * m.g[w] +
               (s.interior ? s.Nbar * s.ds[w] : 0);
      aDdd[w] = T3sd2 * s.dsd[w] + sd3 * m.g[w] + (s.interior ? Tsdsdd3 * s.ds[w] : 0);
    }
    const value_type *jhiRow = m_jhi.row(k).data(), *jloRow = m_jlo.row(k).data();
    for (Eigen::Index j0 = 0; j0 < dof; j0 += 8) {
      const Eigen::Index nb = std::min<Eigen::Index>(8, dof - j0);
      Arr8 vdq = zero, vddq = zero, vdddq = zero, roomHi = zero, roomLo = zero;
      Arr8 scHi = Arr8::Ones(), scLo = Arr8::Ones();
      unsigned hiMask = 0, loMask = 0;
      auto setLim = [&](Eigen::Index i, value_type v, Arr8& room, Arr8& sc, unsigned& mask) {
        if (!std::isfinite(v)) return;
        sc[i] = v > 0 ? v : std::max<value_type>(std::abs(v), 1.0);
        room[i] = v + relaxM1 * sc[i];
        mask |= (1u << i);
      };
      for (Eigen::Index i = 0; i < nb; ++i) {
        const Eigen::Index j = j0 + i;
        vdq[i] = s.q.dq[j];
        vddq[i] = s.q.ddq[j];
        vdddq[i] = s.q.dddq[j];
        setLim(i, jhiRow[j], roomHi, scHi, hiMask);
        setLim(i, -jloRow[j], roomLo, scLo, loMask);
      }
      const Arr8 H = vdq * s.Nbar + vddq * Tsdsdd3 + vdddq * Tsd3;
      std::array<Arr8, 4> d;
      for (int w = 0; w < 4; ++w) d[w] = vdq * s.dN[w] + vddq * aDd[w] + vdddq * aDdd[w];
      sp.emitBox3rd(k, s, m, nb, H, d, roomHi, roomLo, scHi, scLo, nullptr, nullptr, hiMask,
                    loMask);
    }
  }
}

void Toppra3Core::addThirdOrderRows(Subproblem& sp, Eigen::Index k, const SampleModel& s,
                                    const IntervalModel& m) {
  const value_type D = m.D, T = m.T, sd = s.sd, sdd = s.sdd, sd2 = sd * sd, sd3 = sd2 * sd,
                   sdsdd = sd * sdd;
  const value_type lam = s.point.theta <= 0   ? 0.0
                         : s.point.theta >= 1 ? 1.0
                                              : vegam::detail::insideInterval(s.pos, D) / D;
  const bool ok = forEachThirdOrderRow(k, lam, sp.params.relax, [&](const ThirdOrderRow& row) {
    const value_type P = row.Fb * sdsdd + row.Fc * sd3 + row.Fe * sd;
    const value_type H = row.Fa * s.Nbar + T * (P - row.R);
    const value_type dPdsd = row.Fb * sdd + 3 * row.Fc * sd2 + row.Fe, dPdsdd = row.Fb * sd;
    const value_type dHds =
        s.interior
            ? (row.dFa * s.Nbar + T * (row.dFb * sdsdd + row.dFc * sd3 + row.dFe * sd - row.dR)) / D
            : 0.0;
    std::array<value_type, 4> d;
    for (int w = 0; w < 4; ++w)
      d[w] = row.Fa * s.dN[w] + (P - row.R) * m.g[w] + T * (dPdsd * s.dsd[w] + dPdsdd * s.dsdd[w]) +
             dHds * s.ds[w];
    sp.emitScreened(k, m, d, H, 0.0, T * row.scale);
  });
  if (!ok) sp.infeasible = true;
}

void Toppra3Core::addRegularizationCost(const Subproblem& sp, value_type weight) {
  const Eigen::Index N = sp.N;
  const bool l2 = curveMode();
  auto addVariation = [&](Eigen::Index g0, const std::array<value_type, 6>& c, value_type c0,
                          value_type w, value_type unitScale, int width) {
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
    if (start < 0 || maxabs == 0 || w <= 0 || unitScale <= 0) return;
    const value_type inv = 1.0 / maxabs;
    for (int i = 0; i < width; ++i) coef[i] *= inv;
    if (l2)
      m_lp->addQuadraticCost(start, coef.data(), -c0 * inv,
                             weight * w * unitScale * unitScale * maxabs * maxabs, width);
    else
      m_lp->addAbsoluteCost(start, coef.data(), -c0 * inv, weight * w * unitScale * maxabs, width);
  };
  for (Eigen::Index k = 0; k < N; ++k) {
    const bool freeK = !m_localResolve || intervalFree(k);
    const bool freePrev = !m_localResolve || (k > 0 && intervalFree(k - 1));
    if (!freeK && !freePrev) continue;
    const std::size_t ku = static_cast<std::size_t>(k);
    const auto& ms = m_pathJerkStart[ku];
    if (sp.wj > 0) {
      if (k > 0) {
        const auto& pe = m_pathJerkEnd[ku - 1];
        addVariation(2 * (k - 1), {-pe[0], -pe[1], ms[0] - pe[2], ms[1] - pe[3], ms[2], ms[3]},
                     ms[4] - pe[4], sp.wj, m_jerkWeight[k], 6);
      }
      if (!freeK) continue;
      const auto& me = m_pathJerkEnd[ku];
      addVariation(2 * k, {me[0] - ms[0], me[1] - ms[1], me[2] - ms[2], me[3] - ms[3], 0, 0},
                   me[4] - ms[4], sp.wj * kJerkRampWeight,
                   0.5 * (m_jerkWeight[k] + m_jerkWeight[k + 1]), 4);
    } else if (!freeK) {
      continue;
    }
    const auto& mr = m_ripple[ku];
    addVariation(2 * k, {mr[0], mr[1], mr[2], mr[3], 0, 0}, mr[4], sp.wa,
                 0.5 * (m_accelWeight[k] + m_accelWeight[k + 1]) / 8, 4);
  }
}

void Toppra3Core::addElasticPenalties(value_type regWeight) {
  constexpr value_type kElasticPenalty = 10.0;
  for (const ElasticRow& er : m_elasticRows) {
    const value_type wRow =
        std::clamp<value_type>(kElasticPenalty * regWeight * er.invRowScale, 10.0, 1e4);
    const value_type fMul = er.alwaysViolated ? wRow : 0.5 * wRow;
    for (int w = 0; w < er.width; ++w) m_f[er.start + w] += fMul * er.coef[w];
    if (!er.alwaysViolated) m_lp->addAbsoluteCost(er.start, er.coef, er.rhs, 0.5 * wRow, er.width);
  }
}

bool Toppra3Core::solveSubproblem(const Vector& xbar, const Vector& abar,
                                  const SubproblemParams& params, Vector& xnew, Vector& anew) {
  const Eigen::Index N = m_N;
  const value_type wj = m_jerkRegularization, wa = m_accelerationRegularization;
  const bool curves = curveSolve();
  const bool regularize = (wj > 0 || wa > 0) && (!curves || !(params.relax > 1));
  Subproblem sp{this, xbar, abar, params};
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
  m_f.setZero(sp.ncols);
  const bool hasGeneral = hasNonCurveThirdOrder(),
             hasGeneralInterior = !m_interiorCache->evals.empty();
  const auto& tcs = toolCurves();
  const bool hasToolCurves =
      std::any_of(tcs.begin(), tcs.end(), [](const auto* t) { return t->hasAcceleration(); });
  for (Eigen::Index k = 0; k < N; ++k) {
    sp.fastActive = false;
    if (m_localResolve && !intervalFree(k)) {
      addKnotRows(sp, k);
      if (regularize && ((k > 0 && intervalFree(k - 1)) || (k + 1 < N && intervalFree(k + 1))))
        setPathJerkModels(k, linearizeInterval(sp, k));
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
        for (int w = 0; w < 4; ++w) sp.fastScale[w] = m_scale[c0 + w];
      }
    }
    addKnotRows(sp, k);
    addVelocityHullRows(sp, k, m);
    const bool skipInterior = curves && sp.params.relax > 1.1 && k > 0 && k + 1 < N;
    for (Eigen::Index p = m_pointBegin[k]; p < m_pointBegin[k + 1]; ++p) {
      if (skipInterior && m_interiorOfPoint[p] >= 0) continue;
      const SampleModel s = sampleModel(k, p, m);
      if (s.interior && hasGeneralInterior) addInteriorRows(sp, k, s, m);
      addDirectBoxRows(sp, k, s, m);
      if (hasGeneral) addThirdOrderRows(sp, k, s, m);
      if (hasToolCurves) addToolRows(sp, k, s, m);
    }
  }
  sp.fastActive = false;
  addKnotRows(sp, N);
  hardRows.flush();
  if (sp.infeasible) return false;

  m_f = m_f.cwiseProduct(m_scale);
  const value_type fmax = m_f.cwiseAbs().maxCoeff();
  if (fmax > 0) m_f /= fmax;
  const value_type regWeight = m_regularizationTime / (fmax > 0 ? fmax : 1);
  if (regularize) addRegularizationCost(sp, regWeight);
  if (params.elastic && !m_elasticRows.empty()) addElasticPenalties(regWeight);

  m_z.resize(sp.ncols);
  for (Eigen::Index g = 0; g < 2 * (N + 1); ++g)
    if (const Eigen::Index col = m_colOf[g]; col >= 0)
      m_z[col] = std::clamp(sp.value(g), m_lb[col], m_ub[col]) / m_scale[col];
  m_lp->options().tolerance = params.lpTolerance;
  m_lp->options().abort_on_divergence = m_localResolve || (curves && !params.elastic);
  auto runLP = [&](int maxCorrectors) {
    ++m_lpSolves;
    if (m_localResolve) ++m_localLpSolves;
    m_lp->options().max_correctors = maxCorrectors;
    return m_lp->solve(m_f, m_z);
  };
  solver::BandedLP::Status status = runLP(0);
  if (status == solver::BandedLP::Status::MaxIterations) status = runLP(2);
  if (status != solver::BandedLP::Status::Optimal) {
    VEGAM_LOG_DEBUG("BandedLP failed with status " << static_cast<int>(status) << " after "
                                                   << m_lp->iterations() << " iterations");
    return false;
  }

  xnew = xbar;
  anew = abar;
  for (Eigen::Index g = 0; g < 2 * (N + 1); ++g)
    if (const Eigen::Index col = m_colOf[g]; col >= 0)
      (g % 2 == 0 ? xnew : anew)[g / 2] = std::clamp(m_z[col] * m_scale[col], m_lb[col], m_ub[col]);
  return true;
}

}  // namespace algorithm
}  // namespace vegam
