// Ideas from intrinsic-core (https://github.com/intrinsic-ai/intrinsic-core):
// constraint coefficients compiled once into per-stage rows in pre-allocated
// buffers, the analytic forward step, and the iterative limit enforcement,
// which samples the output, tightens the overshooting limits and solves again.
// No code from intrinsic-core is included.

#include "algorithm/core.hpp"

#include "log_internal.hpp"

#include "tolerances.hpp"

#include "solver/lp2d.hpp"

#include <algorithm>
#include <cmath>

namespace vegam {
namespace {

constexpr value_type kEmptyTolerance = 1e-8;

}  // namespace

// Admissible path acceleration interval in scaled variables (x / X, u / U).
struct detail::AlgorithmCore::AccelerationInterval {
  value_type lo, hi;
  value_type scale;

  AccelerationInterval(value_type lower, value_type upper)
      : lo(lower), hi(upper), scale(std::abs(upper) + std::abs(lower)) {}

  // Cut by a u + b x <= rhs; returns false if independent of u and violated.
  bool cut(value_type a, value_type b, value_type rhs, value_type x) {
    const value_type rem = rhs - b * x;
    if (std::abs(a) <= detail::kRelativeZero * (std::abs(a) + std::abs(b))) {
      const value_type norm = std::hypot(a, b);
      if (std::abs(a) <= detail::kRelativeZero * norm)
        return !(rem < -detail::kFeasibilitySlack * (norm + std::abs(rhs)));
    }
    const value_type t = rem / a;
    if (a > 0)
      hi = std::min(hi, t);
    else
      lo = std::max(lo, t);
    return true;
  }

  value_type magnitude() const { return std::max(scale, std::abs(hi) + std::abs(lo)); }
  bool empty() const { return hi < lo && lo - hi > kEmptyTolerance * (1 + magnitude()); }
};

void detail::AlgorithmCore::compileStages() {
  const Eigen::Index N1 = m_data.gridpoints.size();
  const bool between = boundVelocityBetweenGridpoints();
  const bool full = !m_stagesCompiled || m_compiledBetween != between ||
                    static_cast<Eigen::Index>(m_stageDirty.size()) != N1;
  if (full) {
    Eigen::Index rowsPerPoint = 0;
    for (const ConstraintParams& p : m_params) rowsPerPoint += p.G.rows();
    m_stageRowOffset.resize(static_cast<std::size_t>(N1));
    m_stageNbRows.resize(static_cast<std::size_t>(N1));
    Eigen::Index offset = 0;
    for (Eigen::Index i = 0; i < N1; ++i) {
      const Eigen::Index nrows = (i + 1 < N1) ? 2 * rowsPerPoint : rowsPerPoint;
      m_stageRowOffset[static_cast<std::size_t>(i)] = offset;
      m_stageNbRows[static_cast<std::size_t>(i)] = nrows;
      // Two extra rows hold the constraint on the next squared velocity.
      offset += nrows + 2;
    }
    if (m_stageRows.rows() < offset) m_stageRows.resize(offset, 3);
    m_stageCoeffInfeasible.assign(static_cast<std::size_t>(N1), 0);
    m_stageInfeasible.assign(static_cast<std::size_t>(N1), 0);
    m_stageRestFeasible.assign(static_cast<std::size_t>(N1), 0);
    m_stageDirty.assign(static_cast<std::size_t>(N1), 0);
  }

  for (Eigen::Index i = 0; i < N1; ++i) {
    const std::size_t ui = static_cast<std::size_t>(i);
    if (!full && !m_stageDirty[ui]) continue;
    m_stageDirty[ui] = 0;

    Eigen::Index r = m_stageRowOffset[ui];
    Bound xb(0, m_xCap);
    // x_next = x + 2 delta u. No stage between two bounded squared
    // velocities can require a larger magnitude of path acceleration.
    const value_type maxU = m_xCap / (2 * m_deltas[std::min<Eigen::Index>(i, m_N - 1)]);
    Bound ub(-maxU, maxU);
    value_type atGridpoint = xb[1];  // upper bound on x without the caps below
    bool coeffInfeasible = !full && m_stageCoeffInfeasible[ui] != 0;
    bool stageInfeasible = coeffInfeasible;
    bool restOk = true;
    for (const ConstraintParams& p : m_params) {
      const value_type kappa = m_limitScale[p.cid][i];
      if (p.hasLinear()) {
        const Eigen::Index k = p.G.rows();
        const bool hasFc = p.hasStaticFc();
        const value_type* g0 = p.G.col(i).data();
        const value_type* fc0 = hasFc ? p.Fc.col(i).data() : nullptr;
        if (full) {
          const value_type* fa0 = p.Fa.col(i).data();
          const value_type* fb0 = p.Fb.col(i).data();
          for (Eigen::Index n = 0; n < k; ++n) {
            m_stageRows(r + n, 0) = fa0[n];
            m_stageRows(r + n, 1) = fb0[n];
            const value_type rhs = scaledHeadroom(kappa, g0[n], fc0 ? fc0[n] : value_type(0));
            m_stageRows(r + n, 2) = rhs;
            if (!(rhs >= 0)) {
              restOk = false;
              if (std::isnan(rhs) || std::isinf(rhs)) stageInfeasible = true;
            }
          }
        } else {
          for (Eigen::Index n = 0; n < k; ++n) {
            const value_type rhs = scaledHeadroom(kappa, g0[n], fc0 ? fc0[n] : value_type(0));
            m_stageRows(r + n, 2) = rhs;
            if (!(rhs >= 0)) {
              restOk = false;
              if (std::isnan(rhs) || std::isinf(rhs)) stageInfeasible = true;
            }
          }
        }
        r += k;
        if (i + 1 < N1) {
          const value_type kn = m_limitScale[p.cid][i + 1];
          const value_type* g1 = p.G.col(i + 1).data();
          const value_type* fc1 = hasFc ? p.Fc.col(i + 1).data() : nullptr;
          if (full) {
            const value_type d2 = 2 * m_deltas[i];
            const value_type* fa1Base = p.Fa.col(i + 1).data();
            const value_type* fb1 = p.Fb.col(i + 1).data();
            for (Eigen::Index n = 0; n < k; ++n) {
              const value_type fa1 = fa1Base[n] + d2 * fb1[n];
              m_stageRows(r + n, 0) = fa1;
              m_stageRows(r + n, 1) = fb1[n];
              if (!std::isfinite(fa1)) {
                coeffInfeasible = true;
                stageInfeasible = true;
              }
              const value_type rhs = scaledHeadroom(kn, g1[n], fc1 ? fc1[n] : value_type(0));
              m_stageRows(r + n, 2) = rhs;
              if (!(rhs >= 0)) {
                restOk = false;
                if (std::isnan(rhs) || std::isinf(rhs)) stageInfeasible = true;
              }
            }
          } else {
            for (Eigen::Index n = 0; n < k; ++n) {
              const value_type rhs = scaledHeadroom(kn, g1[n], fc1 ? fc1[n] : value_type(0));
              m_stageRows(r + n, 2) = rhs;
              if (!(rhs >= 0)) {
                restOk = false;
                if (std::isnan(rhs) || std::isinf(rhs)) stageInfeasible = true;
              }
            }
          }
          r += k;
        }
      }
      if (p.hasXbounds) {
        xb[0] = std::max(xb[0], kappa * kappa * p.xbound[ui][0]);
        xb[1] = std::min(xb[1], kappa * kappa * p.xbound[ui][1]);
        atGridpoint = std::min(atGridpoint, kappa * kappa * p.xbound[ui][1]);
        if (between) {
          // Tangent cap keeping piecewise-linear x <= 1/w(s)^2 between gridpoints (see docs/design.md).
          const value_type bi = kappa * kappa * p.xbound[ui][1];
          for (Eigen::Index n : {i - 1, i + 1}) {
            if (n < 0 || n >= N1) continue;
            const value_type kn = m_limitScale[p.cid][n];
            const value_type bn = kn * kn * p.xbound[static_cast<std::size_t>(n)][1];
            if (!(bn < bi)) continue;
            const value_type ratio = std::isfinite(bi) ? std::sqrt(bn / bi) : 0;
            xb[1] = std::min(xb[1], (3 - 2 * ratio) * bn);
          }
        }
      }
      if (p.hasUbounds) {
        ub[0] = std::max(ub[0], kappa * p.ubound[ui][0]);
        ub[1] = std::min(ub[1], kappa * p.ubound[ui][1]);
        // The final interval supplies the acceleration at the terminal gridpoint.
        if (i == m_N - 1 && constantAccelerationOutput()) {
          const value_type endScale = m_limitScale[p.cid][m_N];
          ub[0] = std::max(ub[0], endScale * p.ubound[static_cast<std::size_t>(m_N)][0]);
          ub[1] = std::min(ub[1], endScale * p.ubound[static_cast<std::size_t>(m_N)][1]);
        }
      }
    }
    m_xUpperAtGridpoints[i] = atGridpoint;
    m_xBounds[ui] = xb;
    m_uBounds[ui] = ub;
    const value_type scale0 = m_xScale / (2 * m_deltas[std::min<Eigen::Index>(i, m_N - 1)]);
    if (!xb.allFinite() || !ub.allFinite() || !std::isfinite(scale0) || !(scale0 > 0))
      stageInfeasible = true;
    if (stageInfeasible || xb[0] > 0 || ub[0] > 0 || ub[1] < 0) restOk = false;
    if (full) m_stageCoeffInfeasible[ui] = coeffInfeasible ? 1 : 0;
    m_stageInfeasible[ui] = stageInfeasible ? 1 : 0;
    m_stageRestFeasible[ui] = restOk ? 1 : 0;
  }

  m_stagesCompiled = true;
  m_compiledBetween = between;
  m_anyStageExcludesRest = false;
  for (Eigen::Index i = 0; i < m_N; ++i) {
    if (!m_stageRestFeasible[static_cast<std::size_t>(i)]) {
      m_anyStageExcludesRest = true;
      break;
    }
  }
}

ReturnCode detail::AlgorithmCore::computeControllableSets() {
  const Eigen::Index N = m_N;
  Matrix& K = m_data.controllable_sets;
  const value_type abs_tol = detail::kAbsTol * m_xScale;
  if (m_xBounds[N][0] > abs_tol || m_xBounds[N][1] < -abs_tol) {
    m_messages << "Zero end velocity violates the velocity bounds at the "
                  "end of the path.\n";
    m_data.failure_position = m_data.gridpoints[N];
    return ReturnCode::ERR_FAIL_CONTROLLABLE;
  }
  K.row(N) << 0, 0;
  m_lp2d->resetWarmStart();
  if (m_anyStageExcludesRest) m_lp2dMin->resetWarmStart();
  Eigen::Vector2d y;
  const Eigen::Vector2d cMax(0, 1);   // maximize x
  const Eigen::Vector2d cMin(0, -1);  // minimize x
  for (Eigen::Index i = N - 1; i >= 0; --i) {
    const std::size_t ui = static_cast<std::size_t>(i);
    const value_type lo_next = K(i + 1, 0);
    const value_type hi_next = K(i + 1, 1);
    const Bound& xb = m_xBounds[ui];
    if (xb[0] > xb[1] * (1 + detail::kRelTol) + abs_tol) {
      m_messages << "Empty velocity bounds at gridpoint " << i << ".\n";
      m_data.failure_position = m_data.gridpoints[i];
      return ReturnCode::ERR_FAIL_CONTROLLABLE;
    }
    bool solved = false;
    const Eigen::Index off = m_stageRowOffset[ui];
    const Eigen::Index nr = m_stageNbRows[ui];
    Eigen::Vector2d low, high, scale;
    if (!m_stageInfeasible[ui]) {
      const value_type d2 = 2 * m_deltas[i];
      m_stageRows.row(off + nr) << d2, 1, hi_next;         //  x + 2 d u <= hi_next
      m_stageRows.row(off + nr + 1) << -d2, -1, -lo_next;  // -x - 2 d u <= -lo_next
      low << std::max(m_uBounds[ui][0], (lo_next - xb[1]) / d2), xb[0];
      high << std::min(m_uBounds[ui][1], (hi_next - xb[0]) / d2), xb[1];
      // Solved in units of the typical x, and of the path acceleration that
      // changes x by that much over the stage.
      scale << m_xScale / d2, m_xScale;
      solved =
          m_lp2d->solveValidated(cMax, m_stageRows.middleRows(off, nr + 2), low, high, y, scale);
    }
    if (!solved) {
      m_messages << "Failed to compute the controllable set at gridpoint " << i
                 << " (s = " << m_data.gridpoints[i] << "). The problem is likely infeasible.\n";
      m_data.failure_position = m_data.gridpoints[i];
      return ReturnCode::ERR_FAIL_CONTROLLABLE;
    }
    const value_type hi = std::max(xb[0], y[1]);
    value_type lo = xb[0];
    // Propagate lower controllable bound when rest is excluded at this or a later stage.
    if (m_anyStageExcludesRest && hi > xb[0] && !(lo_next <= 0 && m_stageRestFeasible[ui])) {
      value_type uProbe = 0;
      if (!forwardStep(i, xb[0], lo_next, hi_next, uProbe)) {
        Eigen::Vector2d yMin;
        const bool minSolved = m_lp2dMin->solveValidated(cMin, m_stageRows.middleRows(off, nr + 2),
                                                         low, high, yMin, scale);
        if (minSolved) {
          lo = std::min(hi, std::max(xb[0], yMin[1]));
        } else if (forwardStep(i, hi, lo_next, hi_next, uProbe)) {
          value_type infeasible = xb[0], feasible = hi;
          for (int it = 0; it < 64 && feasible - infeasible > 1e-9 * (feasible + m_xScale); ++it) {
            const value_type mid = 0.5 * (infeasible + feasible);
            if (forwardStep(i, mid, lo_next, hi_next, uProbe))
              feasible = mid;
            else
              infeasible = mid;
          }
          lo = feasible;
        } else {
          VEGAM_LOG_WARN("controllable set at gridpoint "
                         << i << " (s = " << m_data.gridpoints[i] << "): no velocity in [" << xb[0]
                         << ", " << hi << "] passes the step check to the next set; keeping "
                         << xb[0] << " as its lower bound");
        }
      }
    }
    K(i, 0) = lo;
    K(i, 1) = hi;
  }
  return ReturnCode::OK;
}

bool detail::AlgorithmCore::forwardStep(Eigen::Index i, value_type x, value_type x_next_min,
                                        value_type x_next_max, value_type& u) const {
  const std::size_t ui = static_cast<std::size_t>(i);
  const value_type d2 = 2 * m_deltas[i];
  const value_type X = m_xScale, U = X / d2;
  const value_type xs = x / X;
  AccelerationInterval range(std::max(m_uBounds[ui][0] / U, (x_next_min - x) / X),
                             std::min(m_uBounds[ui][1] / U, (x_next_max - x) / X));
  const Eigen::Index off = m_stageRowOffset[ui];
  const Eigen::Index nr = m_stageNbRows[ui];
  const value_type* row = m_stageRows.data() + 3 * off;
  for (Eigen::Index r = 0; r < nr; ++r, row += 3)
    if (!range.cut(row[0] * U, row[1] * X, row[2], xs)) return false;
  if (range.empty()) return false;
  u = range.hi * U;
  return true;
}

ReturnCode detail::AlgorithmCore::computeFeasibleSetsUnchecked() {
  m_messages.clear();
  initialize();
  for (Vector& scale : m_limitScale) scale.setOnes();
  m_stagesCompiled = false;
  compileStages();
  Eigen::Vector2d y;
  for (Eigen::Index i = 0; i <= m_N; ++i) {
    const std::size_t ui = static_cast<std::size_t>(i);
    if (m_stageInfeasible[ui]) {
      m_messages << "Failed to compute the feasible set at gridpoint " << i << ".\n";
      return ReturnCode::ERR_FAIL_FEASIBLE;
    }
    const Eigen::Index off = m_stageRowOffset[ui];
    const Eigen::Index nr = m_stageNbRows[ui];
    const Eigen::Vector2d low(m_uBounds[ui][0], m_xBounds[ui][0]);
    const Eigen::Vector2d high(m_uBounds[ui][1], m_xBounds[ui][1]);
    const Eigen::Vector2d scale(m_xScale / (2 * m_deltas[std::min<Eigen::Index>(i, m_N - 1)]),
                                m_xScale);
    for (int dir : {1, -1}) {
      m_lp2d->resetWarmStart();
      const bool solved = m_lp2d->solveValidated(
          Eigen::Vector2d(0, dir), m_stageRows.middleRows(off, nr), low, high, y, scale);
      if (!solved) {
        m_messages << "Failed to compute the feasible set at gridpoint " << i << ".\n";
        return ReturnCode::ERR_FAIL_FEASIBLE;
      }
      // The LP is solved in scaled units: keep round-off inside the velocity bounds
      // (x = sd^2 >= 0), as the controllable sets do.
      m_data.feasible_sets(i, dir > 0 ? 1 : 0) = std::min(std::max(y[1], low[1]), high[1]);
    }
  }
  return ReturnCode::OK;
}

}  // namespace vegam
