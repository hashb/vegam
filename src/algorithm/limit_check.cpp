// Ideas from intrinsic-core (https://github.com/intrinsic-ai/intrinsic-core):
// constraint coefficients compiled once into per-stage rows in pre-allocated
// buffers, the analytic forward step, and the iterative limit enforcement,
// which samples the output, tightens the overshooting limits and solves again.
// No code from intrinsic-core is included.

#include "algorithm/core.hpp"

#include "algorithm/limit_steps.hpp"
#include "algorithm/tool_curve.hpp"
#include "algorithm/torque_curve.hpp"
#include "constraint/limit_ratios.hpp"
#include "output_samples.hpp"
#include "tolerances.hpp"

#include <algorithm>
#include <cmath>
#include <vegam/parameterizer.hpp>
#include <vegam/parameterizer/quintic_spline.hpp>

namespace vegam {

namespace {
// A violation within this fraction of an interval from one of its ends also
// marks the interval on that side.
constexpr value_type kNearIntervalEnd = 0.25;
}  // namespace

value_type detail::AlgorithmCore::slowDownToLimits(value_type largest) {
  // Re-sample after each stretch because parabolic peaks move when slowed down.
  const Vector x0 = m_data.path_velocities_squared, a0 = m_data.path_accelerations;
  const value_type scaling0 = m_data.time_scaling;
  auto restore = [&] {
    m_data.path_velocities_squared = x0;
    m_data.path_accelerations = a0;
    m_data.time_scaling = scaling0;
  };
  value_type total = 1, reached = infty;
  constexpr int kRounds = 6;
  for (int round = 0; round <= kRounds; ++round) {
    const auto trajectory = sampleOutput();
    const value_type stretch = requiredStretch(*trajectory, largest / total, &reached);
    if (!std::isfinite(stretch)) {
      restore();
      return infty;
    }
    if (!(stretch > 1)) break;
    if (round == kRounds) {
      reached = infty;
      break;
    }
    stretchTime(stretch);
    total *= stretch;
  }
  if (!(reached <= 1 + m_enforcement.tolerance)) restore();
  return reached;
}

void detail::AlgorithmCore::sampleTrajectory(const Parameterizer& trajectory, bool incremental) {
  m_samples->sample(trajectory, m_data.gridpoints, *m_path, m_constraints, m_enforcement,
                    m_toolCurves.get(), m_torqueCurve.get(), !m_limitSteps->constantInIntervals(),
                    incremental);
}

ParameterizerPtr detail::AlgorithmCore::sampleOutput(bool incremental) {
  auto trajectory = m_validatedTrajectory ? std::move(m_validatedTrajectory) : makeParameterizer();
  sampleTrajectory(*trajectory, incremental);
  return trajectory;
}

bool detail::AlgorithmCore::isPureXBound(std::size_t cid) const {
  for (const ConstraintParams& p : m_params)
    if (p.cid == cid) return !p.hasLinear() && p.hasXbounds && !p.hasUbounds;
  const LinearConstraint& lc = *m_constraints[cid];
  return !lc.hasLinearInequalities() && lc.hasXbounds() && !lc.hasUbounds();
}

value_type detail::AlgorithmCore::requiredStretch(const Parameterizer& trajectory,
                                                  value_type largest, value_type* reached) {
  if (m_samples->isPartial()) sampleTrajectory(trajectory, false);
  const detail::OutputSamples& samples = *m_samples;
  const std::size_t nsamples = static_cast<std::size_t>(samples.count());
  std::vector<std::pair<std::size_t, std::size_t>> violations;
  std::vector<std::vector<char>> inSet(m_constraints.size());
  value_type worst = 0;
  m_worstConstraint = -1;
  for (std::size_t c = 0; c < m_constraints.size(); ++c) {
    inSet[c].assign(nsamples, 0);
    for (std::size_t t = 0; t < nsamples; ++t) {
      const Eigen::Index ti = static_cast<Eigen::Index>(t);
      const value_type r = samples.ratio(c, ti);
      if (r < 0) {
        checkModelRows(trajectory, c, worst);
        break;
      }
      noteLimitRatio(c, samples.position(ti), r, worst);
      if (r > 1) {
        violations.emplace_back(c, t);
        inSet[c][t] = 1;
      }
    }
  }
  if (reached) *reached = worst;
  if (violations.empty()) return 1;
  if (!(largest > 1)) return infty;
  struct SampleState {
    Vector q, qd, qdd, qddd;
  };
  std::vector<int> stateSlot(nsamples, -1);
  std::vector<SampleState> cachedStates;
  auto stateFor = [&](std::size_t t) -> const SampleState& {
    int& slot = stateSlot[t];
    if (slot < 0) {
      slot = static_cast<int>(cachedStates.size());
      SampleState st;
      const unsigned mask = samples.derivMask();
      st.q.resize((mask & LinearConstraint::kNeedQ) ? trajectory.configSize() : 0);
      st.qd.resize((mask & LinearConstraint::kNeedQd) ? trajectory.dof() : 0);
      st.qdd.resize((mask & LinearConstraint::kNeedQdd) ? trajectory.dof() : 0);
      st.qddd.resize((mask & LinearConstraint::kNeedQddd) ? trajectory.dof() : 0);
      const Eigen::Index ti = static_cast<Eigen::Index>(t);
      detail::evalDerivativesSingleInInterval(trajectory, samples.time(ti), samples.interval(ti),
                                              mask, st.q, st.qd, st.qdd, st.qddd);
      cachedStates.push_back(std::move(st));
    }
    return cachedStates[static_cast<std::size_t>(slot)];
  };
  Vector v, a, j;
  auto sampleRatio = [&](std::size_t c, std::size_t t, value_type c1) {
    const value_type c2 = c1 * c1, c3 = c2 * c1;
    const Eigen::Index col = static_cast<Eigen::Index>(t);
    const SampleState& st = stateFor(t);
    v = c1 * st.qd;
    a = c2 * st.qdd;
    j = c3 * st.qddd;
    const value_type ratio = detail::maxLimitRatioAt(*m_constraints[c], samples.position(col), st.q,
                                                     v, a, j, m_ratioScratch);
    m_samples->checkAvailability(c, !(ratio < 0));
    return ratio;
  };
  auto ratioAt = [&](value_type c) {
    value_type r = 0;
    for (const auto& ct : violations) r = std::max(r, sampleRatio(ct.first, ct.second, 1 / c));
    return r;
  };
  // Bracket and bisect the minimum stretch; re-check all samples since
  // terms that are not monotone in the speed can push new samples over 1.
  value_type hi = std::isfinite(worst) ? std::min(largest, std::max(worst, 1 + 1e-6))
                                       : std::min(largest, value_type(2));
  for (int round = 0;; ++round) {
    value_type lo = 1;
    int evaluations = 0;
    while (!(ratioAt(hi) <= 1)) {
      if (!(hi < largest)) return infty;
      lo = hi;
      hi = std::min(largest, 2 * hi);
      if (++evaluations > 20 || !std::isfinite(hi)) return infty;
    }
    for (int it = 0; it < 30 && hi - lo > 1e-4 * lo; ++it) {
      const value_type mid = 0.5 * (lo + hi);
      (ratioAt(mid) <= 1 ? hi : lo) = mid;
    }
    value_type all = 0;
    bool added = false;
    m_worstConstraint = -1;
    const auto& stretched = m_samples->evaluateStretched(trajectory, m_constraints, 1 / hi);
    for (std::size_t c = 0; c < m_constraints.size(); ++c) {
      for (std::size_t t = 0; t < nsamples; ++t) {
        const Eigen::Index ti = static_cast<Eigen::Index>(t);
        if (samples.ratio(c, ti) < 0) break;
        const value_type r = stretched[c][t];
        if (std::isnan(r)) return infty;
        noteLimitRatio(c, samples.position(ti), r, all);
        if (r > 1 && !inSet[c][t]) {
          violations.emplace_back(c, t);
          inSet[c][t] = 1;
          added = true;
        }
      }
    }
    if (!added || round >= 8) {
      if (reached) *reached = std::max(all, std::min(worst, 1.0));
      return hi;
    }
  }
}

// Custom constraints may only supply discretized rows. Check the gridpoint
// profile against the original bounds, including after a time stretch.
void detail::AlgorithmCore::checkModelRows(const Parameterizer& trajectory, std::size_t cid,
                                           value_type& worst) {
  const Vector& x = m_data.path_velocities_squared;
  // Both algorithms can emit either output; use the quintic's actual gridpoint
  // path accelerations, including any monotonicity adjustments.
  const auto* spline = dynamic_cast<const parameterizer::QuinticSpline*>(&trajectory);
  auto intervalAcceleration = [&](Eigen::Index k) { return (x[k + 1] - x[k]) / (2 * m_deltas[k]); };
  auto ratio = [](value_type lhs, value_type rhs) {
    if (!std::isfinite(lhs)) return infty;
    if (rhs < 0) return lhs < 0 ? rhs / lhs : infty;
    if (lhs <= 0) return value_type(0);
    return rhs > 0 ? lhs / rhs : infty;
  };
  for (const ConstraintParams& p : m_params) {
    if (p.cid != cid) continue;
    for (Eigen::Index i = 0; i <= m_N; ++i) {
      const Eigen::Index k = std::min<Eigen::Index>(i, m_N - 1);
      const value_type u = spline ? spline->pathAccelerations()[i] : intervalAcceleration(k);
      value_type r = 0;
      if (p.hasXbounds) r = std::max(ratio(x[i], p.xbound[i][1]), ratio(-x[i], -p.xbound[i][0]));
      if (p.hasUbounds) r = std::max({r, ratio(u, p.ubound[i][1]), ratio(-u, -p.ubound[i][0])});
      if (p.hasLinear()) {
        // compileStages enforces each gridpoint's linear inequality rows against both the
        // incoming and outgoing interval accelerations; direct u bounds above apply only to
        // the outgoing interval at interior gridpoints.
        const bool both = !spline && i > 0 && i < m_N;
        const value_type incoming = both ? intervalAcceleration(i - 1) : u;
        const Eigen::Index kRows = p.G.rows();
        const value_type* faCol = p.Fa.col(i).data();
        const value_type* fbCol = p.Fb.col(i).data();
        const value_type* fcCol = p.hasStaticFc() ? p.Fc.col(i).data() : nullptr;
        const value_type* gCol = p.G.col(i).data();
        for (Eigen::Index j = 0; j < kRows; ++j) {
          const value_type offset = fbCol[j] * x[i] + (fcCol ? fcCol[j] : value_type(0));
          const value_type fa = faCol[j];
          r = std::max(r, ratio(fa * u + offset, gCol[j]));
          if (both) r = std::max(r, ratio(fa * incoming + offset, gCol[j]));
        }
      }
      noteLimitRatio(cid, m_data.gridpoints[i], r, worst);
    }
  }
}

value_type detail::AlgorithmCore::checkAndTightenLimits(const Parameterizer& trajectory,
                                                        bool tighten) {
  detail::OutputSamples& samples = *m_samples;
  const Eigen::Index N = m_N;
  const Eigen::Index nsamples = samples.count();

  value_type max_ratio = 0;
  const value_type tol = m_enforcement.tolerance;
  m_violatedIntervals.assign(N, 0);
  m_worstConstraint = -1;
  m_worstPosition = std::numeric_limits<value_type>::quiet_NaN();
  Vector& factor = m_tightenFactor;
  std::vector<Eigen::Index>& worst = m_tightenWorst;
  if (factor.size() != N + 1) factor.resize(N + 1);
  for (std::size_t c = 0; c < m_constraints.size(); ++c) {
    const LinearConstraint& lc = *m_constraints[c];
    const bool onTorqueGrid = m_torqueCurve && m_torqueCurve->onGrid(m_data.gridpoints);
    const bool onTorque = onTorqueGrid && m_torqueCurve->constraintId() == c;
    const bool onTorqueRate = onTorqueGrid && m_torqueCurve->rateId() == c;
    const bool onTool =
        m_toolCurves && m_toolCurves->onGrid(m_data.gridpoints) && m_toolCurves->find(c);
    // Interpolated curves carry small approximation error (<= 2e-4 torque, <= 5e-4 rate, <= 1e-4
    // tool); verify exact ratios only in the narrow band around `1 + tol`.
    const value_type curveErr =
        (tol >= 5e-4) ? (onTorqueRate ? 5e-4 : (onTorque ? 2.5e-4 : (onTool ? 2e-4 : 0.0))) : 0.0;
    const value_type cTol = curveErr > 0 ? std::max<value_type>(0, tol - curveErr) : tol;
    const int window = lc.order() == 3   ? m_tuning.jerk_window
                       : isPureXBound(c) ? m_tuning.velocity_window
                                         : m_tuning.acceleration_window;
    factor.setOnes();
    bool checkable = true;
    // Worst sample of each interval among those that tighten the limit.
    worst.assign(static_cast<std::size_t>(N), -1);
    std::vector<value_type> worstRatio(static_cast<std::size_t>(N), 0.0);
    if (!samples.hasPhysical(c)) {
      checkModelRows(trajectory, c, max_ratio);
      checkable = false;
    } else {
      for (Eigen::Index t = 0; t < nsamples; ++t) {
        value_type r = samples.ratio(c, t);
        if (std::isnan(r)) return r;
        if (r < 0) {
          checkModelRows(trajectory, c, max_ratio);
          checkable = false;
          break;
        }
        if (curveErr > 0 && r > 1 + cTol && r <= 1 + tol + curveErr) {
          const detail::OutputSamples::Derivatives d = samples.load(trajectory, t);
          const value_type exact = detail::maxLimitRatioAt(lc, samples.position(t), d.q, d.qd,
                                                           d.qdd, d.qddd, m_ratioScratch);
          if (std::isnan(exact)) return exact;
          if (exact >= 0) r = exact;
        }
        noteLimitRatio(c, samples.position(t), r, max_ratio);
        if (r > 1 + tol) {
          const Eigen::Index k = samples.interval(t);
          const value_type frac = samples.fraction(t);
          const char level = r > detail::kSignificantViolation ? detail::kViolatedSignificantly
                                                               : detail::kViolated;
          m_violatedIntervals[k] = std::max(m_violatedIntervals[k], level);
          if (frac < kNearIntervalEnd && k > 0)
            m_violatedIntervals[k - 1] = std::max(m_violatedIntervals[k - 1], level);
          if (frac > 1 - kNearIntervalEnd && k + 1 < N)
            m_violatedIntervals[k + 1] = std::max(m_violatedIntervals[k + 1], level);
          if (tighten) {
            if (handleViolation(c, k, frac, r)) continue;
            if (worst[k] < 0 || r > worstRatio[static_cast<std::size_t>(k)]) {
              worst[k] = t;
              worstRatio[static_cast<std::size_t>(k)] = r;
            }
          }
        }
      }
      if (checkable && samples.isPartial()) {
        for (Eigen::Index k = 0; k < N; ++k) {
          if (!samples.intervalSkipped(k)) continue;
          const value_type r = samples.cachedMaxRatio(c, k);
          if (r >= 0) noteLimitRatio(c, samples.cachedWorstPos(c, k), r, max_ratio);
        }
      }
    }
    if (!checkable || !tighten) continue;
    for (Eigen::Index k = 0; k < N; ++k) {
      const Eigen::Index t = worst[k];
      if (t < 0) continue;
      value_type f = worstRatio[static_cast<std::size_t>(k)];
      if (m_hasStaticPart[c]) {
        const detail::OutputSamples::Derivatives d = samples.load(trajectory, t);
        f = headroomRatio(c, samples.position(t), d.q, d.qd, d.qdd, d.qddd, f);
      }
      const Eigen::Index i0 = std::max<Eigen::Index>(0, k - window);
      const Eigen::Index i1 = std::min<Eigen::Index>(N, k + 1 + window);
      for (Eigen::Index i = i0; i <= i1; ++i) factor[i] = std::max(factor[i], f);
    }
    for (Eigen::Index i = 0; i <= N; ++i) {
      if (factor[i] > 1) {
        m_limitScale[c][i] /= factor[i] * (1 + m_tuning.margin);
        if (m_stagesCompiled && lc.order() == 2) {
          // Stage j uses limitScale at j, j + 1 (rows & terminal u-bound), and j +/- 1 (x tangent cap).
          if (i > 0) m_stageDirty[static_cast<std::size_t>(i - 1)] = 1;
          m_stageDirty[static_cast<std::size_t>(i)] = 1;
          if (i < N) m_stageDirty[static_cast<std::size_t>(i + 1)] = 1;
        }
      }
    }
  }
  return max_ratio;
}

value_type detail::AlgorithmCore::headroomRatio(std::size_t c, value_type s, const Vector& q,
                                                const Vector& qd, const Vector& qdd,
                                                const Vector& qddd, value_type r) {
  if (!m_hasStaticPart[c] || !(r > 1) || !std::isfinite(r)) return r;
  const LinearConstraint& lc = *m_constraints[c];
  // Find lambda in (0, 1) where slowing time by 1/sqrt(lambda) (scaling qd by sqrt(lambda),
  // qdd by lambda, and qddd by lambda^(3/2)) reduces the max limit ratio to 1; the resulting
  // dynamic-headroom overshoot factor is 1 / lambda.
  auto ratioAt = [&](value_type lambda) {
    const value_type root = std::sqrt(lambda);
    m_scaledQd = root * qd;
    m_scaledQdd = lambda * qdd;
    m_scaledQddd = (lambda * root) * qddd;
    const value_type ratio =
        detail::maxLimitRatioAt(lc, s, q, m_scaledQd, m_scaledQdd, m_scaledQddd, m_ratioScratch);
    m_samples->checkAvailability(c, !(ratio < 0));
    return ratio;
  };
  value_type lo = 0, flo = ratioAt(1e-12);
  if (!(flo < 1)) return r;
  // Illinois-style bracketed secant with midpoint safeguard.
  value_type hi = 1, fhi = r, lambda = 1;
  int side = 0;
  for (int it = 0; it < 12; ++it) {
    if (side >= 2 || side <= -2)
      lambda = 0.5 * (lo + hi);
    else
      lambda = lo + (1 - flo) * (hi - lo) / (fhi - flo);
    if (it == 11 || hi - lo <= 1e-4 * hi) break;
    const value_type f = ratioAt(lambda);
    if (std::isnan(f) || f < 0) return r;
    if (std::abs(1 - f) < 1e-3 * (r - 1)) break;
    if (f < 1) {
      lo = lambda;
      flo = f;
      side = side > 0 ? side + 1 : 1;
    } else {
      hi = lambda;
      fhi = f;
      side = side < 0 ? side - 1 : -1;
    }
  }
  return lambda > 0 ? 1 / lambda : r;
}

}  // namespace vegam
