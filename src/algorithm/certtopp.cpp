// CertTOPP: direct pentadiagonal primal-dual interior-point timing optimizer with
// lattice-based warm starting and O(Nm) global optimality certificates
// (Chen & Ding, "Fast Jerk-Limited Time-Optimal Path Parameterization with Global
// Optimality Certificates", arXiv:2612.21150).

#include "algorithm/certtopp_core.hpp"

#include "algorithm/limit_steps.hpp"
#include "algorithm/tool_curve.hpp"
#include "algorithm/toppra3_core.hpp"
#include "algorithm/torque_curve.hpp"
#include "constraint/bounds_helpers.hpp"
#include "constraint/raw_params.hpp"
#include "exact_type.hpp"
#include "parameterizer/quintic_helpers.hpp"
#include "tolerances.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <vegam/constraint/joint_acceleration.hpp>
#include <vegam/constraint/joint_jerk.hpp>
#include <vegam/constraint/joint_torque.hpp>
#include <vegam/constraint/joint_velocity.hpp>
#include <vegam/geometric_path/piecewise_poly_path.hpp>
#include <vegam/parameterizer/const_accel.hpp>
#include <vegam/parameterizer/quintic_spline.hpp>

namespace vegam {
namespace algorithm {
namespace {

constexpr value_type kUBoundInactive = 1e11;
constexpr value_type kModelMargin = 2e-3;
constexpr value_type kFastVelMargin = 3.0e-3;
constexpr value_type kFastAccMargin = 1.5e-2;
constexpr value_type kFastJerkMargin = 1.2e-2;
constexpr value_type kFast2ndAccMargin = 5.0e-3;
constexpr int kEndpointRefinement = 5;
constexpr int kFastEndpointRefinement = 4;
constexpr value_type kEndGammaMax = 2.0 / 3.0;
constexpr value_type kZeroEndCapConst = 2.7256808850262436;  // 6^(4/3) / 4 = (9/2)^(2/3)

bool thirdOrderVectorsDiffer(const Vector& a, const Vector& b) {
  if (a.size() != b.size()) return true;
  for (Eigen::Index r = 0; r < a.size(); ++r) {
    if (a[r] == b[r]) continue;
    if (!std::isfinite(a[r]) || !std::isfinite(b[r])) return true;
    const value_type scale = std::max({std::abs(a[r]), std::abs(b[r]), value_type(1.0)});
    if (std::abs(a[r] - b[r]) > 1e-10 * scale) return true;
  }
  return false;
}

// Scalar velocity bound for 1..3-axis tool box constraints without constructing
// temporary Eigen::VectorXd objects from Eigen::Vector3d::head(mc) (avoids
// heap allocations and GCC 15 AVX -Werror=array-bounds on 24-byte Vector3d).
Bound boxVelocityBound(const Eigen::Vector3d& w, const Eigen::Vector3d& lower,
                       const Eigen::Vector3d& upper, Eigen::Index count) {
  value_type sdmin = -infty, sdmax = infty;
  for (Eigen::Index k = 0; k < count; ++k) {
    if (w[k] > 0) {
      sdmax = std::min(upper[k] / w[k], sdmax);
      sdmin = std::max(lower[k] / w[k], sdmin);
    } else if (w[k] < 0) {
      sdmax = std::min(lower[k] / w[k], sdmax);
      sdmin = std::max(upper[k] / w[k], sdmin);
    } else if (upper[k] < 0 || lower[k] > 0) {
      return Bound(infty, 0);
    }
  }
  return Bound(sdmin > 0 ? sdmin * sdmin : 0, sdmax > 0 ? sdmax * sdmax : 0);
}

void detectPairedColumn(const value_type* fa, const value_type* fb, Eigen::Index nr,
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

// Per-segment exact 1D lower-envelope pruner for monotone 2-sample lambda-discretized rows:
//   am * x[i] + ap * x[i+1] <= rhs   with am * ap <= 0.
struct SegmentPruner2 {
  struct OrigPair {
    value_type am, ap, rhsHi, rhsLo;
  };
  struct OrigOne {
    value_type am, ap, rhs;
  };
  struct Line2D {
    value_type m, c;
    int idx;
    int8_t side;  // 0 = pair hi, 1 = pair lo, -1 = standalone
  };

  static void buildLowerEnvelope(std::vector<Line2D>& lines, value_type lo, value_type hi,
                                 std::vector<Line2D>& env, std::vector<value_type>& envX) {
    env.clear();
    envX.clear();
    if (lines.empty()) return;
    if (hi <= lo) {
      std::size_t best = 0;
      value_type bestVal = lines[0].m * lo + lines[0].c;
      for (std::size_t i = 1; i < lines.size(); ++i) {
        const value_type v = lines[i].m * lo + lines[i].c;
        if (v < bestVal) {
          bestVal = v;
          best = i;
        }
      }
      env.push_back(lines[best]);
      envX.push_back(-infty);
      return;
    }
    std::sort(lines.begin(), lines.end(), [](const Line2D& a, const Line2D& b) {
      if (a.m != b.m) return a.m > b.m;
      return a.c < b.c;
    });
    const value_type xMid = 0.5 * (lo + hi);
    for (const Line2D& ln : lines) {
      bool handled = false;
      while (!env.empty()) {
        const Line2D& top = env.back();
        const value_type dm = top.m - ln.m;
        if (dm == 0.0) {
          handled = true;
          break;
        }
        const value_type xInt = (ln.c - top.c) / dm;
        if (!std::isfinite(xInt)) {
          if (ln.m * xMid + ln.c < top.m * xMid + top.c) {
            env.pop_back();
            envX.pop_back();
            continue;
          }
          handled = true;
          break;
        }
        if (env.size() >= 2 && xInt <= envX.back()) {
          env.pop_back();
          envX.pop_back();
          continue;
        }
        env.push_back(ln);
        envX.push_back(xInt);
        handled = true;
        break;
      }
      if (!handled) {
        env.push_back(ln);
        envX.push_back(-infty);
      }
    }
  }

  std::vector<OrigPair> pairs;
  std::vector<OrigOne> ones;
  std::vector<Line2D> fwdLines;  // x[i+1] <= m * x[i] + c
  std::vector<Line2D> bwdLines;  // x[i]   <= m * x[i+1] + c
  std::vector<Line2D> envF, envB;
  std::vector<value_type> envFX, envBX;
  std::vector<uint8_t> pairKeep, oneKeep;
  std::vector<int> bypassOnes;
  std::vector<std::pair<int, int8_t>> bypassPairs;

  void reset() {
    pairs.clear();
    ones.clear();
    fwdLines.clear();
    bwdLines.clear();
    bypassOnes.clear();
    bypassPairs.clear();
  }

  bool pushMonotoneLine(value_type am, value_type ap, value_type rhs, int idx, int8_t side) {
    if (ap > 0.0 && am <= 0.0) {
      const value_type m = -am / ap;
      const value_type c = rhs / ap;
      if (std::isfinite(m) && std::isfinite(c)) {
        fwdLines.push_back({m, c, idx, side});
        return true;
      }
      return false;
    }
    if (am > 0.0 && ap <= 0.0) {
      const value_type m = -ap / am;
      const value_type c = rhs / am;
      if (std::isfinite(m) && std::isfinite(c)) {
        bwdLines.push_back({m, c, idx, side});
        return true;
      }
      return false;
    }
    return false;
  }

  void addOne(value_type am, value_type ap, value_type rhs) {
    if (am <= 0.0 && ap <= 0.0 && rhs >= 0.0) return;  // trivially satisfied for all x >= 0
    const int idx = static_cast<int>(ones.size());
    ones.push_back({am, ap, rhs});
    if (!pushMonotoneLine(am, ap, rhs, idx, -1)) bypassOnes.push_back(idx);
  }

  void addPair(value_type am, value_type ap, value_type rhsHi, bool hasHi, value_type rhsLo,
               bool hasLo) {
    if (hasHi && am <= 0.0 && ap <= 0.0 && rhsHi >= 0.0) hasHi = false;
    if (hasLo && -am <= 0.0 && -ap <= 0.0 && rhsLo >= 0.0) hasLo = false;
    if (!hasHi && !hasLo) return;
    if (hasHi && hasLo) {
      const int idx = static_cast<int>(pairs.size());
      pairs.push_back({am, ap, rhsHi, rhsLo});
      if (!pushMonotoneLine(am, ap, rhsHi, idx, 0)) bypassPairs.push_back({idx, 0});
      if (!pushMonotoneLine(-am, -ap, rhsLo, idx, 1)) bypassPairs.push_back({idx, 1});
      return;
    }
    if (hasHi)
      addOne(am, ap, rhsHi);
    else
      addOne(-am, -ap, rhsLo);
  }

  template <class EmitPair, class EmitOne, class EmitFwdLat, class EmitBwdLat>
  void pruneAndEmit(value_type lo0, value_type hi0, value_type lo1, value_type hi1,
                    EmitPair&& emitPair, EmitOne&& emitOne, EmitFwdLat&& emitFwdLat,
                    EmitBwdLat&& emitBwdLat) {
    const value_type domLo0 = std::max<value_type>(lo0, 0.0);
    const value_type domHi0 = std::isfinite(hi0) ? std::max(hi0, domLo0) : domLo0;
    const value_type domLo1 = std::max<value_type>(lo1, 0.0);
    const value_type domHi1 = std::isfinite(hi1) ? std::max(hi1, domLo1) : domLo1;

    buildLowerEnvelope(fwdLines, domLo0, domHi0, envF, envFX);
    buildLowerEnvelope(bwdLines, domLo1, domHi1, envB, envBX);

    pairKeep.assign(pairs.size(), 0);
    oneKeep.assign(ones.size(), 0);

    auto mark = [&](const std::vector<Line2D>& env, const std::vector<value_type>& envX,
                    value_type dLo, value_type dHi, bool finiteHi, auto&& emitLat) {
      const value_type pad = finiteHi ? (1e-9 * std::max<value_type>(1.0, dHi - dLo)) : 0.0;
      const value_type cLo = dLo - pad;
      const value_type cHi = finiteHi ? (dHi + pad) : infty;
      const std::size_t k = env.size();
      for (std::size_t t = 0; t < k; ++t) {
        const value_type segLo = envX[t];
        const value_type segHi = (t + 1 < k) ? envX[t + 1] : infty;
        if (segHi >= cLo && segLo <= cHi) {
          const auto& ln = env[t];
          if (ln.side < 0)
            oneKeep[static_cast<std::size_t>(ln.idx)] = 1;
          else
            pairKeep[static_cast<std::size_t>(ln.idx)] |= static_cast<uint8_t>(1u << ln.side);
          if (ln.m >= 0.0 && ln.c >= 0.0) emitLat(ln.m, ln.c);
        }
      }
    };

    mark(envF, envFX, domLo0, domHi0, std::isfinite(hi0), emitFwdLat);
    mark(envB, envBX, domLo1, domHi1, std::isfinite(hi1), emitBwdLat);

    const bool finiteBox = std::isfinite(hi0) && std::isfinite(hi1);
    auto boxDominated = [&](value_type am, value_type ap, value_type rhs) -> bool {
      return finiteBox && am >= 0.0 && ap >= 0.0 && rhs > 0.0 &&
             am * domHi0 + ap * domHi1 <= rhs * (1.0 - 1e-9);
    };
    for (int idx : bypassOnes) {
      const OrigOne& o = ones[static_cast<std::size_t>(idx)];
      if (!boxDominated(o.am, o.ap, o.rhs)) oneKeep[static_cast<std::size_t>(idx)] = 1;
    }
    for (const auto& [idx, side] : bypassPairs) {
      const OrigPair& pr = pairs[static_cast<std::size_t>(idx)];
      const value_type am = (side == 0) ? pr.am : -pr.am;
      const value_type ap = (side == 0) ? pr.ap : -pr.ap;
      const value_type rhs = (side == 0) ? pr.rhsHi : pr.rhsLo;
      if (!boxDominated(am, ap, rhs))
        pairKeep[static_cast<std::size_t>(idx)] |= static_cast<uint8_t>(1u << side);
    }

    for (std::size_t i = 0; i < pairs.size(); ++i) {
      const uint8_t mask = pairKeep[i];
      if (!mask) continue;
      const OrigPair& pr = pairs[i];
      if (mask == 3u)
        emitPair(pr.am, pr.ap, pr.rhsHi, pr.rhsLo);
      else if (mask == 1u)
        emitOne(pr.am, pr.ap, pr.rhsHi);
      else
        emitOne(-pr.am, -pr.ap, pr.rhsLo);
    }
    for (std::size_t i = 0; i < ones.size(); ++i) {
      if (!oneKeep[i]) continue;
      const OrigOne& o = ones[i];
      emitOne(o.am, o.ap, o.rhs);
    }
  }
};

}  // namespace

CertTOPPCore::CertTOPPCore(const GeometricPathPtr& path, LinearConstraintPtrs constraints)
    : AlgorithmCore(path, std::move(constraints)) {
  if (!m_inputError.empty()) return;
  try {
    for (std::size_t c = 0; c < m_constraints.size(); ++c) {
      const LinearConstraint& lc = *m_constraints[c];
      if (lc.order() < 3) continue;
      if (lc.order() > 3)
        throw std::invalid_argument("CertTOPP only supports second- and third-order constraints.");
      if (const auto* jerk = detail::exactCast<constraint::JointJerk>(lc)) {
        constraint::checkDof(jerk->dof(), m_path->dof(), "JointJerk");
        m_jointJerkConstraints.push_back(c);
      } else {
        m_generalThirdOrderConstraints.push_back(c);
      }
    }
  } catch (const std::invalid_argument& e) {
    m_inputError = e.what();
  }
}

CertTOPPCore::~CertTOPPCore() = default;

void CertTOPPCore::configureAlgorithm(const PlanOptions& options) {
  setCertTOPPOptions(options.certtopp);
}

void CertTOPPCore::setCertTOPPOptions(const CertTOPPOptions& options) {
  if (options.max_iterations < 1)
    throw std::invalid_argument("CertTOPP: max_iterations must be at least 1.");
  if (!std::isfinite(options.tolerance) || options.tolerance < 0)
    throw std::invalid_argument("CertTOPP: tolerance must be finite and nonnegative.");
  if (options.intervals_per_segment < 0)
    throw std::invalid_argument("CertTOPP: intervals_per_segment must be nonnegative.");
  if (options != m_options) {
    m_options = options;
    m_initialized = false;
    m_retryCache.valid = false;
    clearCertificate();
    invalidateResult();
  }
}

void CertTOPPCore::clearCertificate() {
  std::lock_guard<std::mutex> lock(m_certMutex);
  m_certComputed = false;
  m_certificate.reset();
  m_certSnapshot.reset();
  m_certGrid.resize(0);
  m_certXPhys.resize(0);
}

std::optional<OptimalityCertificate> CertTOPPCore::certificate() const {
  if (m_data.stationary || m_data.path_velocities_squared.size() == 0) return std::nullopt;
  const ReturnCode status = m_data.status;
  if (status != ReturnCode::OK && status != ReturnCode::ERR_LIMITS_NOT_SATISFIED &&
      status != ReturnCode::ERR_TARGET_DURATION)
    return std::nullopt;
  if (m_data.time_scaling != 1.0) return std::nullopt;
  std::lock_guard<std::mutex> lock(m_certMutex);
  if (m_certGrid.size() != m_data.gridpoints.size() ||
      m_certXPhys.size() != m_data.path_velocities_squared.size() ||
      m_certGrid != m_data.gridpoints || m_certXPhys != m_data.path_velocities_squared) {
    return std::nullopt;
  }
  if (!m_certComputed) {
    m_certComputed = true;
    if (m_certSnapshot) {
      const auto c =
          IPM::computeCertificate(m_certSnapshot->prob, m_certSnapshot->x, m_certSnapshot->duals);
      if (c.valid) {
        m_certificate =
            OptimalityCertificate{c.primal_time,           c.dual_lower_bound, c.relative_gap,
                                  c.exactness_test_passed, c.min_nu,           c.failing_nodes};
      }
    }
    m_certSnapshot.reset();
  }
  return m_certificate;
}

void CertTOPPCore::initLimitScale(std::size_t cid, Vector& scale) const {
  const Eigen::Index N1 = m_data.gridpoints.size();
  value_type margin = 0.0;
  if (fastMode() && limitsEnforced() && N1 > 1) {
    if (isPureXBound(cid))
      margin = kFastVelMargin;
    else if (m_constraints[cid]->order() == 3)
      margin = kFastJerkMargin;
    else if (hasThirdOrderConstraints())
      margin = kFastAccMargin;
    else
      margin = kFast2ndAccMargin;
  }
  scale.setConstant(N1, 1.0 - margin);
}

Vector CertTOPPCore::defaultGridpoints() const {
  const int perSegment = m_options.intervals_per_segment > 0 ? m_options.intervals_per_segment
                                                             : (fastMode() ? 10 : 14);
  const int scaledMin =
      static_cast<int>(std::min<long long>(4LL * perSegment, std::numeric_limits<int>::max()));
  const int minIntervals =
      m_limitSteps->anyContinuous()
          ? kContinuousLimitIntervals
          : (m_options.intervals_per_segment > 0 ? scaledMin
                                                 : (hasThirdOrderConstraints() ? 40 : 50));
  return Toppra3Core::proposeGridpoints(*m_path, perSegment, minIntervals);
}

Vector CertTOPPCore::refineGridpoints(const Vector& input) const {
  const bool filterSmooth = hasThirdOrderConstraints() && m_generalThirdOrderConstraints.empty();
  const int ep =
      hasThirdOrderConstraints() ? (fastMode() ? kFastEndpointRefinement : kEndpointRefinement) : 0;
  return refinePathGridpoints(*m_path, input, m_baseGrid, m_limitSteps.get(), filterSmooth, ep, ep);
}

bool CertTOPPCore::zeroDerivativeEnd(Eigen::Index e) const {
  const Vector& g = m_data.gridpoints;
  return m_dq[static_cast<std::size_t>(e)].cwiseAbs().maxCoeff() <=
         1e-6 * (g[m_N] - g[0]) * m_ddq[static_cast<std::size_t>(e)].cwiseAbs().maxCoeff();
}

bool CertTOPPCore::onToolCurve(std::size_t cid) const {
  return m_toolCurves && hasThirdOrderConstraints() && m_toolCurves->find(cid);
}

bool CertTOPPCore::onTorqueRate(std::size_t cid) const {
  return m_torqueCurve && m_torqueCurve->ready() && m_torqueCurve->hasRate() &&
         m_torqueCurve->rateId() == cid;
}

bool CertTOPPCore::hasTorqueConstraint() const {
  if (m_torqueCurve && m_torqueCurve->ready()) return true;
  for (std::size_t c = 0; c < m_constraints.size(); ++c) {
    if (m_hasStaticPart[c]) return true;
    if (dynamic_cast<const constraint::JointTorque*>(m_constraints[c].get())) return true;
  }
  return false;
}

void CertTOPPCore::evaluateThirdOrderConstraints(
    const vegam::detail::PathDerivativeCache& pathData) {
  m_retryCache.valid = false;
  m_thirdOrderParams.clear();
  if (!hasThirdOrderConstraints()) return;
  const Eigen::Index N = m_N, dof = m_path->dof();
  const Vector& g = m_data.gridpoints;
  Vector sStart(N), sEnd(N);
  for (Eigen::Index k = 0; k < N; ++k) {
    sStart[k] = g[k] + vegam::detail::kOneSidedOffset * m_deltas[k];
    sEnd[k] = g[k + 1] - vegam::detail::kOneSidedOffset * m_deltas[k];
  }
  m_dddqStart = m_path->eval(sStart, 3);
  m_dddqEnd = m_path->eval(sEnd, 3);
  for (Eigen::Index k = 0; k < N; ++k) {
    const std::size_t uk = static_cast<std::size_t>(k);
    if (m_dddqStart[uk].size() != dof || !m_dddqStart[uk].allFinite() ||
        m_dddqEnd[uk].size() != dof || !m_dddqEnd[uk].allFinite())
      throw std::invalid_argument(
          "The third derivative of the path is not finite or has the wrong size.");
  }
  if (m_generalThirdOrderConstraints.empty()) return;
  const Vectors& q = pathData.eval(0);
  for (const Vector& qi : q)
    if (qi.size() != m_path->configSize() || !qi.allFinite())
      throw std::invalid_argument("The path configuration is not finite or has the wrong size.");
  const std::size_t n2 = static_cast<std::size_t>(2 * N);
  for (std::size_t c : m_generalThirdOrderConstraints) {
    if (onToolCurve(c) || onTorqueRate(c)) continue;
    const LinearConstraint& lc = *m_constraints[c];
    ThirdOrderParams p;
    p.cid = c;
    lc.computeThirdOrderIntervalParams(*m_path, m_limitSteps->tighterSides(c), q, m_dq, m_ddq,
                                       m_dddqStart, m_dddqEnd, p.Fa, p.Fb, p.Fc, p.Fe, p.Fd, p.G);
    const auto mixed = m_limitSteps->mixedGridSteps(c);
    if (!mixed.empty()) {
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

value_type CertTOPPCore::stationaryRowRatio(std::size_t cid, Eigen::Index i) const {
  if (m_constraints[cid]->order() == 2) return AlgorithmCore::stationaryRowRatio(cid, i);
  for (const auto& p : m_thirdOrderParams) {
    if (p.cid != cid) continue;
    value_type worst = 0;
    for (Eigen::Index side = std::max<Eigen::Index>(0, 2 * i - 1);
         side <= std::min<Eigen::Index>(2 * i, 2 * m_N - 1); ++side) {
      const value_type r =
          staticRowRatio(p.Fd[static_cast<std::size_t>(side)], p.G[static_cast<std::size_t>(side)]);
      if (std::isnan(r)) return r;
      worst = std::max(worst, r);
    }
    return worst;
  }
  return -1;
}

void CertTOPPCore::checkModelRows(const Parameterizer& trajectory, std::size_t cid,
                                  value_type& worst) {
  if (m_constraints[cid]->order() == 2) {
    AlgorithmCore::checkModelRows(trajectory, cid, worst);
    return;
  }
  const auto* spline = dynamic_cast<const parameterizer::QuinticSpline*>(&trajectory);
  if (!spline) return;
  const Vector& times = spline->times();
  for (const ThirdOrderParams& p : m_thirdOrderParams) {
    if (p.cid != cid) continue;
    for (Eigen::Index k = 0; k < m_N; ++k) {
      for (int end = 0; end < 2; ++end) {
        const value_type t = end == 0 ? times[k] : times[k + 1];
        const value_type eps = 1e-9 * (times[k + 1] - times[k]);
        const value_type tq = end == 0 ? t + eps : t - eps;
        value_type s = 0, sd = 0, sdd = 0, sddd = 0;
        spline->evalPathPositionSingle(tq, s, sd, sdd, sddd);
        const std::size_t side = static_cast<std::size_t>(2 * k + end);
        const Eigen::Index nr = p.G[side].size();
        value_type rMax = 0;
        for (Eigen::Index j = 0; j < nr; ++j) {
          const value_type lhs = p.Fa[side][j] * sddd + p.Fb[side][j] * sd * sdd +
                                 p.Fc[side][j] * sd * sd * sd + p.Fe[side][j] * sd + p.Fd[side][j];
          const value_type rhs = p.G[side][j];
          value_type r = 0;
          if (!std::isfinite(lhs))
            r = infty;
          else if (rhs < 0)
            r = lhs < 0 ? rhs / lhs : infty;
          else if (lhs > 0)
            r = rhs > 0 ? lhs / rhs : infty;
          rMax = std::max(rMax, r);
        }
        noteLimitRatio(cid, m_data.gridpoints[k + end], rMax, worst);
      }
    }
  }
}

bool CertTOPPCore::handleViolation(std::size_t c, Eigen::Index k, value_type theta, value_type r) {
  if (k < 0 || k >= m_N) return false;
  const bool thirdOrder = hasThirdOrderConstraints();
  const bool useQuintic = !constantAccelerationOutput();
  const bool useBSpline = useQuintic && m_N >= 2;
  const bool useEpQuintic =
      thirdOrder && useQuintic && m_N >= 2 && (m_options.zero_end_acceleration || limitsEnforced());

  // 1. Endpoint QuinticSpline intervals [g_0, g_1] and [g_{N-1}, g_N]: add extra time-fraction
  //    samples directly in endpoint time coordinates (matching addEndpointQuinticConstraints).
  if (useEpQuintic && (k == 0 || k == m_N - 1)) {
    const bool isStart = (k == 0);
    const value_type th = isStart ? theta : (1.0 - theta);
    if (th > 0.03 && th < 0.97) {
      if (r <= 1.03) return false;
      static constexpr std::array<value_type, 5> kBaseThetas = {0.0, 0.35, 0.5, 0.675, 1.0};
      const int side = isStart ? 0 : 1;
      bool dup = false;
      for (value_type ex : kBaseThetas)
        if (std::abs(ex - th) < 0.04) dup = true;
      for (value_type ex : m_extraEpThetas[side])
        if (std::abs(ex - th) < 0.04) dup = true;
      if (!dup && m_extraEpThetas[side].size() < 4) {
        m_extraEpThetas[side].push_back(th);
        return m_solveIndex == 0 && !isPureXBound(c) && r > 1.08;
      }
      return false;
    }
  }

  // Convert QuinticSpline time fraction theta into exact path fraction frac and (b_s, a_s, sddd).
  value_type frac = theta;
  value_type bViol = 0.0, aViol = 0.0;
  value_type sddd0 = 0.0, sddd1 = 0.0, sdddViol = 0.0;
  bool haveKin = false;
  if (useQuintic && m_data.path_velocities_squared.size() == m_N + 1 &&
      m_data.path_accelerations.size() == m_N + 1) {
    const value_type D = m_deltas[k];
    const value_type v0 = std::sqrt(std::max<value_type>(m_data.path_velocities_squared[k], 0.0));
    const value_type v1 =
        std::sqrt(std::max<value_type>(m_data.path_velocities_squared[k + 1], 0.0));
    const value_type a0 = m_data.path_accelerations[k];
    const value_type a1 = m_data.path_accelerations[k + 1];
    const value_type T = vegam::detail::intervalDuration(D, v0, v1, a0, a1);
    if (std::isfinite(T) && T > 0.0 && D > 0.0) {
      const value_type T2 = T * T;
      const value_type T3 = T2 * T;
      const value_type p1 = v0 * T;
      const value_type p2 = 0.5 * a0 * T2;
      const value_type p3 = 10.0 * D - (4.0 * v1 + 6.0 * v0) * T - 0.5 * (3.0 * a0 - a1) * T2;
      const value_type p4 =
          -15.0 * D + (7.0 * v1 + 8.0 * v0) * T + 0.5 * (3.0 * a0 - 2.0 * a1) * T2;
      const value_type p5 = 6.0 * D - 3.0 * (v1 + v0) * T + 0.5 * (a1 - a0) * T2;
      const value_type th = std::clamp(theta, value_type(0.0), value_type(1.0));
      const value_type ds = (((((p5 * th + p4) * th + p3) * th + p2) * th + p1) * th);
      const value_type sd =
          ((((5.0 * p5 * th + 4.0 * p4) * th + 3.0 * p3) * th + 2.0 * p2) * th + p1) / T;
      const value_type sdd = (((20.0 * p5 * th + 12.0 * p4) * th + 6.0 * p3) * th + 2.0 * p2) / T2;
      const value_type jv = ((60.0 * p5 * th + 24.0 * p4) * th + 6.0 * p3) / T3;
      const value_type j0 = (6.0 * p3) / T3;
      const value_type j1 = (60.0 * p5 + 24.0 * p4 + 6.0 * p3) / T3;
      if (std::isfinite(ds) && std::isfinite(sd) && std::isfinite(sdd) && std::isfinite(jv)) {
        frac = std::clamp(ds / D, value_type(0.0), value_type(1.0));
        bViol = sd * sd;
        aViol = sdd;
        sddd0 = j0;
        sddd1 = j1;
        sdddViol = jv;
        haveKin = true;
      }
    }
  }

  const bool isToolAccNorm = m_toolCurves && m_toolCurves->find(c) &&
                             m_toolCurves->quantity(c) == detail::ToolCurve::kAcceleration &&
                             !m_toolCurves->isBox(c) &&
                             m_toolCurves->find(c)->acceleration() != nullptr;

  // 2. Knot 2nd-order exactness row in B-spline mode (replaces Greville FD mismatch at g_k
  //    with the exact 3-sample B-spline knot constraint B(g_k), 0.5*B'(g_k)).
  if (useBSpline && m_constraints[c]->order() == 2 && !isPureXBound(c) &&
      (frac <= 0.10 || frac >= 0.90)) {
    const Eigen::Index kNode = (frac <= 0.10) ? k : (k + 1);
    if (kNode >= 1 && kNode <= m_N - 1) {
      Eigen::Vector3d dir = Eigen::Vector3d::Zero();
      bool hasDir = false;
      if (isToolAccNorm) {
        const auto& curve = *m_toolCurves->find(c);
        detail::ToolCurve::Point pt;
        curve.evalAt(kNode, 0.0, 0.0, pt);
        const Eigen::Vector3d vAcc = pt.d1 * m_data.path_accelerations[kNode] +
                                     pt.d2 * m_data.path_velocities_squared[kNode];
        const value_type nrm = vAcc.norm();
        if (!(nrm > 1e-12)) return false;
        dir = vAcc / nrm;
        hasDir = true;
      }
      if (static_cast<Eigen::Index>(m_extraHead.size()) != m_N + 1)
        m_extraHead.assign(static_cast<std::size_t>(m_N) + 1, -1);
      int existing = 0;
      for (int32_t idx = m_extraHead[static_cast<std::size_t>(kNode)]; idx >= 0;
           idx = m_extraSamples[static_cast<std::size_t>(idx)].next) {
        const ExtraSample& es = m_extraSamples[static_cast<std::size_t>(idx)];
        if (es.cid == c && es.isKnot2nd) {
          if (!hasDir) return false;
          if (es.hasDir && es.dir.dot(dir) > 0.96) return false;
          ++existing;
        }
      }
      if (existing >= 3) return false;
      const int32_t newIdx = static_cast<int32_t>(m_extraSamples.size());
      const std::size_t uNode = static_cast<std::size_t>(kNode);
      m_extraSamples.push_back(
          {c, kNode, 0.0, true, hasDir, dir, m_extraHead[uNode], m_solveIndex, r, false, 1.0});
      m_extraHead[uNode] = newIdx;
      return m_solveIndex < 2 && r > 1.06;
    }
  }

  // 3. Interior-span dynamic pentadiagonal constraint at s = g_k + frac * h_k.
  if (frac <= 0.06 || frac >= 0.94) return false;
  if (useBSpline && (k <= 0 || k >= m_N - 1)) return false;

  Eigen::Vector3d dir = Eigen::Vector3d::Zero();
  bool hasDir = false;
  if (isToolAccNorm) {
    if (!haveKin) return false;
    const auto& curve = *m_toolCurves->find(c);
    detail::ToolCurve::Point pt;
    curve.evalAt(k, frac, frac * m_deltas[k], pt);
    const Eigen::Vector3d vAcc = pt.d1 * aViol + pt.d2 * bViol;
    const value_type nrm = vAcc.norm();
    if (!(nrm > 1e-12)) return false;
    dir = vAcc / nrm;
    hasDir = true;
  }

  // Choose the anchor knot (k or k+1) and linear-B'' ratio alpha = sddd(sEval) / sddd(g_{kNode})
  // in [0, 1] so a 3-variable pentadiagonal stencil matches QuinticSpline mid-span bowing when
  // B'' changes sign or grows across [g_k, g_{k+1}].
  bool useRightKnot = (frac >= 0.5);
  value_type d2Alpha = 1.0;
  if (useBSpline && haveKin && m_constraints[c]->order() == 3) {
    const value_type absV = std::abs(sdddViol);
    const bool okL = (sddd0 * sdddViol > 0.0 && std::abs(sddd0) >= 0.99 * absV);
    const bool okR = (sddd1 * sdddViol > 0.0 && std::abs(sddd1) >= 0.99 * absV);
    if (okL && okR) {
      useRightKnot = (frac >= 0.5);
    } else if (okR) {
      useRightKnot = true;
    } else if (okL) {
      useRightKnot = false;
    }
    const value_type sdddEnd = useRightKnot ? sddd1 : sddd0;
    if (std::abs(sdddEnd) > 1e-12 && (okL || okR)) {
      d2Alpha = std::clamp(sdddViol / sdddEnd, value_type(0.0), value_type(1.0));
    }
  }

  if (static_cast<Eigen::Index>(m_extraHead.size()) != m_N + 1)
    m_extraHead.assign(static_cast<std::size_t>(m_N) + 1, -1);
  int countHere = 0;
  int32_t sameSolveIdx = -1;
  for (int32_t idx = m_extraHead[static_cast<std::size_t>(k)]; idx >= 0;
       idx = m_extraSamples[static_cast<std::size_t>(idx)].next) {
    const ExtraSample& es = m_extraSamples[static_cast<std::size_t>(idx)];
    if (es.cid == c && !es.isKnot2nd) {
      if (es.solveIdx == m_solveIndex && (!hasDir || (es.hasDir && es.dir.dot(dir) > 0.90))) {
        sameSolveIdx = idx;
      } else if (std::abs(es.frac - frac) < 0.12 &&
                 (!hasDir || (es.hasDir && es.dir.dot(dir) > 0.95))) {
        return false;
      }
      ++countHere;
    }
  }
  if (sameSolveIdx >= 0) {
    ExtraSample& es = m_extraSamples[static_cast<std::size_t>(sameSolveIdx)];
    if (r > es.ratio) {
      es.frac = frac;
      es.dir = dir;
      es.ratio = r;
      es.useRightKnot = useRightKnot;
      es.d2Alpha = d2Alpha;
    }
    return false;
  }
  if (countHere >= (hasDir ? 3 : 2)) return false;
  const int32_t newIdx = static_cast<int32_t>(m_extraSamples.size());
  const std::size_t uk = static_cast<std::size_t>(k);
  m_extraSamples.push_back(
      {c, k, frac, false, hasDir, dir, m_extraHead[uk], m_solveIndex, r, useRightKnot, d2Alpha});
  m_extraHead[uk] = newIdx;
  if (m_constraints[c]->order() == 3) return false;
  return m_solveIndex < 2 && !isPureXBound(c) && r > 1.08;
}

ParameterizerPtr CertTOPPCore::makeParameterizer() const {
  if (m_data.stationary) return makeStationaryParameterizer();
  const Vector vs = m_data.pathVelocities();
  if (m_outputType == OutputType::ConstAccel)
    return std::make_shared<parameterizer::ConstAccel>(m_path, m_data.gridpoints, vs);
  if (m_data.path_accelerations.size() == m_data.gridpoints.size())
    return std::make_shared<parameterizer::QuinticSpline>(m_path, m_data.gridpoints, vs,
                                                          m_data.path_accelerations);
  return std::make_shared<parameterizer::QuinticSpline>(m_path, m_data.gridpoints, vs,
                                                        m_options.zero_end_acceleration);
}

value_type CertTOPPCore::currentDuration() const {
  if (m_data.stationary) return m_stationaryDuration;
  const Vector& g = m_data.gridpoints;
  const Vector& x = m_data.path_velocities_squared;
  if (m_outputType == OutputType::ConstAccel) {
    value_type total = 0;
    value_type v0 = std::sqrt(std::max(x[0], value_type(0)));
    for (Eigen::Index i = 0; i + 1 < g.size(); ++i) {
      const value_type v1 = std::sqrt(std::max(x[i + 1], value_type(0)));
      total += 2 * (g[i + 1] - g[i]) / (v0 + v1);
      v0 = v1;
    }
    return total;
  }
  if (m_data.path_accelerations.size() == g.size()) {
    const Vector& a = m_data.path_accelerations;
    value_type total = 0;
    for (Eigen::Index k = 0; k < m_N; ++k) {
      const value_type v0 = std::sqrt(std::max(x[k], value_type(0)));
      const value_type v1 = std::sqrt(std::max(x[k + 1], value_type(0)));
      total += vegam::detail::intervalDuration(g[k + 1] - g[k], v0, v1, a[k], a[k + 1]);
    }
    return total;
  }
  return makeParameterizer()->duration();
}

CertTOPPCore::BSplineKnotWeights CertTOPPCore::bsplineKnotWeights(const Vector& deltas,
                                                                  Eigen::Index k, bool freeStart,
                                                                  bool freeEnd) {
  const Eigen::Index N = deltas.size();
  const value_type hmm = (k >= 2) ? deltas[k - 2] : 0.0;
  const value_type hm = deltas[k - 1];
  const value_type hp = deltas[k];
  const value_type hpp = (k + 2 <= N) ? deltas[k + 1] : 0.0;
  const value_type s0 = hm + hp;
  const value_type sm = hmm + s0;
  const value_type sp = s0 + hpp;
  BSplineKnotWeights w;
  w.wM = (hp * hp) / (s0 * sm);
  w.wP = (hm * hm) / (s0 * sp);
  w.w0 = 1.0 - w.wM - w.wP;
  w.dM = -3.0 * hp / (s0 * sm);
  w.dP = 3.0 * hm / (s0 * sp);
  w.d0 = -w.dM - w.dP;
  w.eM = 6.0 / (s0 * sm);
  w.eP = 6.0 / (s0 * sp);
  w.e0 = -w.eM - w.eP;
  // When an endpoint does not use a free extra control point (freeStart/freeEnd == false, i.e.
  // linear b(s) near rest), enforce B''(g_0) = 0 via c_1 = (h_0 / (2 h_0 + h_1)) * c_2 (and
  // symmetrically at g_N), which reproduces linear profiles exactly and prevents boundary ringing.
  if (k == 1 && !freeStart) {
    const value_type alpha0 = hm / (2.0 * hm + hp);
    w.w0 += alpha0 * w.wM;
    w.wM = 0.0;
    w.d0 += alpha0 * w.dM;
    w.dM = 0.0;
    w.e0 += alpha0 * w.eM;
    w.eM = 0.0;
  }
  if (k == N - 1 && !freeEnd) {
    const value_type alphaN = hp / (hm + 2.0 * hp);
    w.w0 += alphaN * w.wP;
    w.wP = 0.0;
    w.d0 += alphaN * w.dP;
    w.dP = 0.0;
    w.e0 += alphaN * w.eP;
    w.eP = 0.0;
  }
  return w;
}

value_type CertTOPPCore::grevilleDelta(const Vector& deltas, Eigen::Index k) {
  const Eigen::Index N = deltas.size();
  const value_type hL = (k >= 1) ? deltas[k - 1] : 0.0;
  const value_type hM = deltas[k];
  const value_type hR = (k + 1 < N) ? deltas[k + 1] : 0.0;
  return (hL + hM + hR) / 3.0;
}

bool CertTOPPCore::addEndpointQuinticConstraints(Problem& prob, bool isStart,
                                                 value_type& failPos) const {
  const Vector& g = m_data.gridpoints;
  const Eigen::Index N = m_N;
  const Eigen::Index n = prob.n;
  const Eigen::Index dof = m_path->dof();
  const value_type xRef = prob.xRef;
  const value_type xRef12 = std::sqrt(xRef);
  const value_type xRef32 = xRef * xRef12;
  const value_type modelTight = limitsEnforced() ? (1.0 - kModelMargin) : 1.0;

  const Eigen::Index k = isStart ? 0 : (N - 1);
  const bool zeroA0 = isStart ? prob.zeroEndA0 : prob.zeroEndAN;
  const value_type D = m_deltas[k];

  // Express (x_end, a_signed) linearly in 2 or 3 interior variables, matching extractGridProfile().
  const bool freeEndCtrl = isStart ? (prob.bsOff0 != 0) : (prob.bsOffN != 0);
  bool hasCol2 = false;
  int32_t col0 = isStart ? 0 : static_cast<int32_t>(n - 1);
  int32_t col1 = (n >= 2) ? (isStart ? 1 : static_cast<int32_t>(n - 2)) : col0;
  int32_t col2 = col1;
  value_type xC0 = xRef, xC1 = 0.0, xC2 = 0.0;
  value_type aC0 = 0.0, aC1 = 0.0, aC2 = 0.0;
  if (prob.useBSpline && freeEndCtrl && n >= 3) {
    hasCol2 = true;
    col0 = isStart ? 0 : static_cast<int32_t>(n - 1);
    col1 = isStart ? 1 : static_cast<int32_t>(n - 2);
    col2 = isStart ? 2 : static_cast<int32_t>(n - 3);
    const auto bw =
        bsplineKnotWeights(m_deltas, isStart ? 1 : (N - 1), prob.bsOff0 != 0, prob.bsOffN != 0);
    xC0 = xRef * (isStart ? bw.wM : bw.wP);
    xC1 = xRef * bw.w0;
    xC2 = xRef * (isStart ? bw.wP : bw.wM);
    aC0 = (isStart ? 0.5 : -0.5) * xRef * (isStart ? bw.dM : bw.dP);
    aC1 = (isStart ? 0.5 : -0.5) * xRef * bw.d0;
    aC2 = (isStart ? 0.5 : -0.5) * xRef * (isStart ? bw.dP : bw.dM);
  } else if (prob.useBSpline) {
    const auto bw =
        bsplineKnotWeights(m_deltas, isStart ? 1 : (N - 1), prob.bsOff0 != 0, prob.bsOffN != 0);
    xC0 = xRef * bw.w0;
    xC1 = (n >= 2) ? (xRef * (isStart ? bw.wP : bw.wM)) : 0.0;
    aC0 = (isStart ? 0.5 : -0.5) * xRef * bw.d0;
    aC1 = (n >= 2) ? ((isStart ? 0.5 : -0.5) * xRef * (isStart ? bw.dP : bw.dM)) : 0.0;
  } else {
    const value_type h0 = isStart ? m_deltas[0] : m_deltas[N - 1];
    const value_type h1 = isStart ? m_deltas[1] : m_deltas[N - 2];
    aC0 = 0.5 * xRef * (h1 - h0) / (h0 * h1);
    aC1 = (n >= 2) ? (0.5 * xRef * h0 / (h1 * (h0 + h1))) : 0.0;
  }

  // Add endpoint monotonicity row: a_signed <= gammaMax * x_end / D (keeps QuinticSpline valid).
  if (hasCol2) {
    const value_type gammaMax = zeroA0 ? kEndGammaMax : 1.0;
    const value_type m0 = aC0 - gammaMax * xC0 / D;
    const value_type m1 = aC1 - gammaMax * xC1 / D;
    const value_type m2 = aC2 - gammaMax * xC2 / D;
    const value_type amMono = isStart ? m0 : m2;
    const value_type a0Mono = m1;
    const value_type apMono = isStart ? m2 : m0;
    const value_type sc =
        std::max<value_type>(std::abs(amMono) + std::abs(a0Mono) + std::abs(apMono), 1e-12);
    prob.lin3Idx.push_back(col1);
    prob.lin3Am.push_back(amMono);
    prob.lin3A0.push_back(a0Mono);
    prob.lin3Ap.push_back(apMono);
    prob.lin3Rhs.push_back(0.0);
    prob.lin3Inv.push_back(1.0 / sc);
    ++prob.nLin3;
  } else if (n >= 2) {
    const value_type gammaMax = zeroA0 ? kEndGammaMax : 1.0;
    const value_type m0 = aC0 - gammaMax * xC0 / D;
    const value_type m1 = aC1 - gammaMax * xC1 / D;
    const value_type amMono = isStart ? m0 : m1;
    const value_type apMono = isStart ? m1 : m0;
    const int32_t segIdx = isStart ? 0 : static_cast<int32_t>(n - 2);
    const value_type sc = std::max<value_type>(std::abs(amMono) + std::abs(apMono), 1e-12);
    prob.lin1Idx.push_back(segIdx);
    prob.lin1Am.push_back(amMono);
    prob.lin1Ap.push_back(apMono);
    prob.lin1Rhs.push_back(0.0);
    prob.lin1Inv.push_back(1.0 / sc);
    ++prob.nLin1;
  }

  std::vector<value_type> thetas = {0.0, 0.35, 0.5, 0.675, 1.0};
  const auto& extraTh = m_extraEpThetas[isStart ? 0 : 1];
  thetas.insert(thetas.end(), extraTh.begin(), extraTh.end());
  Vector sV(static_cast<Eigen::Index>(thetas.size()));
  for (std::size_t ti = 0; ti < thetas.size(); ++ti) {
    const value_type th = thetas[ti];
    if (th <= 0.0) {
      sV[static_cast<Eigen::Index>(ti)] =
          isStart ? (g[0] + detail::kOneSidedOffset * D) : (g[N] - detail::kOneSidedOffset * D);
    } else if (th >= 1.0) {
      sV[static_cast<Eigen::Index>(ti)] =
          isStart ? (g[1] - detail::kOneSidedOffset * D) : (g[N - 1] + detail::kOneSidedOffset * D);
    } else {
      const value_type th2 = th * th;
      const value_type sFrac = zeroA0 ? (th2 * th * (1.5 - 0.5 * th)) : th2;
      sV[static_cast<Eigen::Index>(ti)] = isStart ? (g[0] + sFrac * D) : (g[N] - sFrac * D);
    }
  }
  const Vectors dqs = m_path->eval(sV, 1);
  const Vectors ddqs = m_path->eval(sV, 2);
  const Vectors dddqs = m_path->eval(sV, 3);
  const value_type sddSign = isStart ? 1.0 : -1.0;

  auto pushEp2nd = [&](value_type Fa, value_type Fb, value_type rhs, value_type pos) -> bool {
    if (!std::isfinite(rhs)) {
      if (rhs < 0.0) {
        failPos = pos;
        return false;
      }
      return true;
    }
    const value_type mag = std::abs(Fa) * (xRef / D) + std::abs(Fb) * xRef;
    if (!(mag > 0.0)) {
      if (rhs < -detail::kRelativeZero * std::max<value_type>(1.0, std::abs(rhs))) {
        failPos = pos;
        return false;
      }
      return true;
    }
    const value_type invScale = 1.0 / std::max({std::abs(rhs), mag, value_type(1e-300)});
    prob.epRows.push_back({true, sddSign * Fa * invScale, Fb * invScale, 0.0, 0.0, rhs * invScale});
    ++prob.nEp;
    return true;
  };

  auto pushEp3rd = [&](value_type Fa, value_type Fb, value_type Fc, value_type Fe, value_type rhs,
                       value_type pos) -> bool {
    if (!std::isfinite(rhs)) {
      if (rhs < 0.0) {
        failPos = pos;
        return false;
      }
      return true;
    }
    const value_type mag = std::abs(Fa) * (xRef32 / (D * D)) + std::abs(Fb) * (xRef32 / D) +
                           std::abs(Fc) * xRef32 + std::abs(Fe) * xRef12;
    if (!(mag > 0.0)) {
      if (rhs < -detail::kRelativeZero * std::max<value_type>(1.0, std::abs(rhs))) {
        failPos = pos;
        return false;
      }
      return true;
    }
    const value_type invScale = 1.0 / std::max({std::abs(rhs), mag, value_type(1e-300)});
    prob.epRows.push_back({false, Fa * invScale, sddSign * Fb * invScale, Fc * invScale,
                           Fe * invScale, rhs * invScale});
    ++prob.nEp;
    return true;
  };

  Vector jLo(dof), jHi(dof), tLo(dof), tHi(dof);
  for (std::size_t ti = 0; ti < thetas.size(); ++ti) {
    const value_type th = thetas[ti];
    const value_type sp = sV[static_cast<Eigen::Index>(ti)];
    const std::size_t rowBegin = prob.epRows.size();
    const value_type lam = std::clamp((sp - g[k]) / D, value_type(0.0), value_type(1.0));
    const value_type w0 = 1.0 - lam, w1 = lam;

    // 2nd-order endpoint QuinticSpline checks at interior time fractions (and th=0 if !zeroA0).
    if ((th > 0.0 && th < 1.0) || (!zeroA0 && th == 0.0)) {
      for (std::size_t c = 0; c < m_constraints.size(); ++c) {
        const LinearConstraint& lc = *m_constraints[c];
        if (lc.order() != 2) continue;
        const value_type ks0 = limitScale(c, k), ks1 = limitScale(c, k + 1);
        const value_type kappa = std::min(ks0, ks1) * modelTight;
        if (const auto* acc = detail::exactCast<constraint::JointAcceleration>(lc)) {
          acc->limitsInto(sp, tLo, tHi);
          for (Eigen::Index j = 0; j < dof; ++j) {
            if (std::isfinite(tHi[j]) &&
                !pushEp2nd(dqs[ti][j], ddqs[ti][j], tHi[j] > 0.0 ? kappa * tHi[j] : tHi[j], sp))
              return false;
            if (std::isfinite(tLo[j]) && !pushEp2nd(-dqs[ti][j], -ddqs[ti][j],
                                                    tLo[j] < 0.0 ? kappa * (-tLo[j]) : -tLo[j], sp))
              return false;
          }
        } else if (m_torqueCurve && m_torqueCurve->ready() && m_torqueCurve->constraintId() == c) {
          const auto loc = m_torqueCurve->locate(k, sp - g[k]);
          for (std::size_t blk = 0; blk < m_torqueCurve->numBlocks(); ++blk) {
            detail::TorqueCurve::Coefficients coef;
            m_torqueCurve->evalBlock(loc, blk, &coef, nullptr);
            const auto& lim = m_torqueCurve->limits(k, blk);
            const Eigen::Index nb = m_torqueCurve->blockCount(blk);
            for (Eigen::Index j = 0; j < nb; ++j) {
              if ((lim.hiMask & (1u << j)) != 0) {
                const value_type rhs = scaledHeadroom(kappa, lim.upper[j], coef.c[j]);
                if (!pushEp2nd(coef.a[j], coef.b[j], rhs, sp)) return false;
              }
              if ((lim.loMask & (1u << j)) != 0) {
                const value_type rhs = scaledHeadroom(kappa, -lim.lower[j], -coef.c[j]);
                if (!pushEp2nd(-coef.a[j], -coef.b[j], rhs, sp)) return false;
              }
            }
          }
        } else if (m_toolCurves && m_toolCurves->find(c) &&
                   m_toolCurves->quantity(c) == detail::ToolCurve::kAcceleration) {
          const auto& curve = *m_toolCurves->find(c);
          detail::ToolCurve::Point pt;
          curve.eval(k, sp - g[k], pt);
          if (m_toolCurves->isBox(c)) {
            const auto* box = curve.box(detail::ToolCurve::kAcceleration);
            Eigen::Vector3d lo3, hi3;
            const Eigen::Index mc = box->count();
            box->limitsInto(sp, lo3.head(mc), hi3.head(mc));
            for (Eigen::Index j = 0; j < mc; ++j) {
              if (std::isfinite(hi3[j]) &&
                  !pushEp2nd(pt.d1[j], pt.d2[j], hi3[j] > 0.0 ? kappa * hi3[j] : hi3[j], sp))
                return false;
              if (std::isfinite(lo3[j]) &&
                  !pushEp2nd(-pt.d1[j], -pt.d2[j], lo3[j] < 0.0 ? kappa * (-lo3[j]) : -lo3[j], sp))
                return false;
            }
          } else if (curve.acceleration()) {
            const value_type lim = kappa * curve.acceleration()->limitAt(sp);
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
                  if (!pushEp2nd(fa, fb, lim, sp) || !pushEp2nd(-fa, -fb, lim, sp)) return false;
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
                    if (!pushEp2nd(fa, fb, rhs, sp) || !pushEp2nd(-fa, -fb, rhs, sp)) return false;
                  }
                }
              }
            }
          }
        } else {
          for (const ConstraintParams& p : m_params) {
            if (p.cid != c || !p.hasLinear()) continue;
            const value_type k0 = ks0 * modelTight, k1 = ks1 * modelTight;
            const Eigen::Index nr = p.G.rows();
            const value_type *fa0 = p.Fa.col(k).data(), *fa1 = p.Fa.col(k + 1).data();
            const value_type *fb0 = p.Fb.col(k).data(), *fb1 = p.Fb.col(k + 1).data();
            const value_type* fc0 = p.hasStaticFc() ? p.Fc.col(k).data() : nullptr;
            const value_type* fc1 = p.hasStaticFc() ? p.Fc.col(k + 1).data() : nullptr;
            const value_type *g0 = p.G.col(k).data(), *g1 = p.G.col(k + 1).data();
            for (Eigen::Index r = 0; r < nr; ++r) {
              if (!std::isfinite(g0[r]) || !std::isfinite(g1[r])) continue;
              const value_type rhs0 = scaledHeadroom(k0, g0[r], fc0 ? fc0[r] : 0.0);
              const value_type rhs1 = scaledHeadroom(k1, g1[r], fc1 ? fc1[r] : 0.0);
              if (!pushEp2nd(w0 * fa0[r] + w1 * fa1[r], w0 * fb0[r] + w1 * fb1[r],
                             w0 * rhs0 + w1 * rhs1, sp))
                return false;
            }
          }
        }
      }
    }

    // 3rd-order endpoint QuinticSpline checks at all fractions.
    if (!m_jointJerkConstraints.empty()) {
      jLo.setConstant(-infty);
      jHi.setConstant(infty);
      for (std::size_t c : m_jointJerkConstraints) {
        const auto& jc = static_cast<const constraint::JointJerk&>(*m_constraints[c]);
        const value_type kappa = std::min(limitScale(c, k), limitScale(c, k + 1)) * modelTight;
        jc.limitsInto(sp, tLo, tHi);
        for (Eigen::Index j = 0; j < dof; ++j) {
          jLo[j] = std::max(jLo[j], tLo[j] < 0 ? kappa * tLo[j] : tLo[j]);
          jHi[j] = std::min(jHi[j], tHi[j] > 0 ? kappa * tHi[j] : tHi[j]);
        }
      }
      for (Eigen::Index j = 0; j < dof; ++j) {
        const value_type fa = dqs[ti][j], fb = 3.0 * ddqs[ti][j], fc = dddqs[ti][j];
        if (std::isfinite(jHi[j]) && !pushEp3rd(fa, fb, fc, 0.0, jHi[j], sp)) return false;
        if (std::isfinite(jLo[j]) && !pushEp3rd(-fa, -fb, -fc, 0.0, -jLo[j], sp)) return false;
      }
    }
    for (std::size_t c : m_generalThirdOrderConstraints) {
      const value_type kappa = std::min(limitScale(c, k), limitScale(c, k + 1)) * modelTight;
      if (onTorqueRate(c)) {
        const auto loc = m_torqueCurve->locate(k, sp - g[k]);
        for (std::size_t blk = 0; blk < m_torqueCurve->numBlocks(); ++blk) {
          detail::TorqueCurve::RateCoefficients rc;
          m_torqueCurve->evalBlock(loc, blk, nullptr, nullptr, &rc, nullptr);
          const auto& lim = m_torqueCurve->rateLimits(k, blk);
          const Eigen::Index nb = m_torqueCurve->blockCount(blk);
          for (Eigen::Index j = 0; j < nb; ++j) {
            if ((lim.hiMask & (1u << j)) != 0 &&
                !pushEp3rd(rc.a[j], rc.p[j], rc.q[j], rc.r[j], kappa * lim.upper[j], sp))
              return false;
            if ((lim.loMask & (1u << j)) != 0 &&
                !pushEp3rd(-rc.a[j], -rc.p[j], -rc.q[j], -rc.r[j], kappa * (-lim.lower[j]), sp))
              return false;
          }
        }
      } else if (onToolCurve(c)) {
        const auto& curve = *m_toolCurves->find(c);
        detail::ToolCurve::Point pt;
        curve.eval(k, sp - g[k], pt);
        if (m_toolCurves->isBox(c)) {
          const auto* box = curve.box(detail::ToolCurve::kJerk);
          Eigen::Vector3d lo3, hi3;
          const Eigen::Index mc = box->count();
          box->limitsInto(sp, lo3.head(mc), hi3.head(mc));
          for (Eigen::Index j = 0; j < mc; ++j) {
            if (std::isfinite(hi3[j]) && !pushEp3rd(pt.d1[j], 3.0 * pt.d2[j], pt.d3[j], 0.0,
                                                    hi3[j] > 0.0 ? kappa * hi3[j] : hi3[j], sp))
              return false;
            if (std::isfinite(lo3[j]) && !pushEp3rd(-pt.d1[j], -3.0 * pt.d2[j], -pt.d3[j], 0.0,
                                                    lo3[j] < 0.0 ? kappa * (-lo3[j]) : -lo3[j], sp))
              return false;
          }
        } else if (curve.jerk()) {
          const value_type lim = kappa * curve.jerk()->limitAt(sp);
          if (std::isfinite(lim)) {
            const auto& poly = detail::ToolCurve::unitPolyhedron3D();
            const value_type rhs = lim * poly.radius;
            for (Eigen::Index f = 0; f < poly.normals.rows(); ++f) {
              const Eigen::Vector3d nrm = poly.normals.row(f).transpose();
              const value_type fa = nrm.dot(pt.d1), fb = 3.0 * nrm.dot(pt.d2), fc = nrm.dot(pt.d3);
              if (!pushEp3rd(fa, fb, fc, 0.0, rhs, sp) || !pushEp3rd(-fa, -fb, -fc, 0.0, rhs, sp))
                return false;
            }
          }
        }
      }
    }
    if (!m_thirdOrderParams.empty()) {
      const std::size_t i0 = static_cast<std::size_t>(2 * k), i1 = i0 + 1;
      for (const ThirdOrderParams& tp : m_thirdOrderParams) {
        const value_type k0 = limitScale(tp.cid, k) * modelTight;
        const value_type k1 = limitScale(tp.cid, k + 1) * modelTight;
        const Vector &Fa0 = tp.Fa[i0], &Fb0 = tp.Fb[i0], &Fc0 = tp.Fc[i0], &Fe0 = tp.Fe[i0],
                     &Fd0 = tp.Fd[i0], &G0 = tp.G[i0];
        const Vector &Fa1 = tp.Fa[i1], &Fb1 = tp.Fb[i1], &Fc1 = tp.Fc[i1], &Fe1 = tp.Fe[i1],
                     &Fd1 = tp.Fd[i1], &G1 = tp.G[i1];
        for (Eigen::Index r = 0; r < G0.size(); ++r) {
          if (!std::isfinite(G0[r]) || !std::isfinite(G1[r])) continue;
          const value_type rhs0 = scaledHeadroom(k0, G0[r], Fd0[r]);
          const value_type rhs1 = scaledHeadroom(k1, G1[r], Fd1[r]);
          if (!pushEp3rd(w0 * Fa0[r] + w1 * Fa1[r], w0 * Fb0[r] + w1 * Fb1[r],
                         w0 * Fc0[r] + w1 * Fc1[r], w0 * Fe0[r] + w1 * Fe1[r],
                         w0 * rhs0 + w1 * rhs1, sp))
            return false;
        }
      }
    }

    if (prob.epRows.size() > rowBegin) {
      prob.epSamples.push_back({isStart, zeroA0, hasCol2, col0, col1, col2, xC0, xC1, xC2, aC0, aC1,
                                aC2, D, th, rowBegin, prob.epRows.size()});
    }
  }
  return true;
}

bool CertTOPPCore::addExtraViolationConstraints(Problem& prob, value_type& failPos) const {
  if (m_extraSamples.empty()) return true;
  const Vector& g = m_data.gridpoints;
  const Eigen::Index N = m_N;
  const Eigen::Index n = prob.n;
  const Eigen::Index dof = m_path->dof();
  const value_type xRef = prob.xRef;
  const value_type invXRef = 1.0 / xRef;
  const value_type xRef12 = std::sqrt(xRef);
  const value_type xRef32 = xRef * xRef12;
  const value_type modelTight = limitsEnforced() ? (1.0 - kModelMargin) : 1.0;

  Vector tLo(dof), tHi(dof);

  auto pushLin3 = [&](Eigen::Index varIdx, value_type am, value_type a0, value_type ap,
                      value_type rhs, value_type pos) -> bool {
    if (!std::isfinite(rhs)) {
      if (rhs < 0.0) {
        failPos = pos;
        return false;
      }
      return true;
    }
    const value_type amS = (varIdx > 0) ? am : 0.0;
    const value_type apS = (varIdx + 1 < n) ? ap : 0.0;
    const value_type mag = std::abs(amS) + std::abs(a0) + std::abs(apS);
    if (!(mag > 0.0)) {
      if (rhs < -detail::kRelativeZero * std::max<value_type>(1.0, std::abs(rhs))) {
        failPos = pos;
        return false;
      }
      return true;
    }
    const value_type inv =
        1.0 / (rhs > 0.0 ? rhs : std::max<value_type>({std::abs(rhs), mag, 1e-12}));
    prob.lin3Idx.push_back(static_cast<int32_t>(varIdx));
    prob.lin3Am.push_back(amS);
    prob.lin3A0.push_back(a0);
    prob.lin3Ap.push_back(apS);
    prob.lin3Rhs.push_back(rhs);
    prob.lin3Inv.push_back(inv);
    ++prob.nLin3;
    return true;
  };

  auto pushNl3 = [&](Eigen::Index varIdx, value_type cm, value_type c0, value_type cp, value_type e,
                     value_type rHi, bool hasHi, value_type rLo, bool hasLo,
                     value_type pos) -> bool {
    if (hasHi && !std::isfinite(rHi)) {
      if (rHi < 0.0) {
        failPos = pos;
        return false;
      }
      hasHi = false;
    }
    if (hasLo && !std::isfinite(rLo)) {
      if (rLo < 0.0) {
        failPos = pos;
        return false;
      }
      hasLo = false;
    }
    if (!hasHi && !hasLo) return true;
    const value_type cmS = (varIdx > 0) ? cm : 0.0;
    const value_type cpS = (varIdx + 1 < n) ? cp : 0.0;
    const value_type mag = std::abs(cmS) + std::abs(c0) + std::abs(cpS) + std::abs(e);
    if (!(mag > 0.0)) {
      if ((hasHi && rHi < -detail::kRelativeZero) || (hasLo && rLo < -detail::kRelativeZero)) {
        failPos = pos;
        return false;
      }
      return true;
    }
    const int32_t i32 = static_cast<int32_t>(varIdx);
    if (hasHi && hasLo) {
      const value_type invHi =
          1.0 / (rHi > 0.0 ? rHi : std::max<value_type>({std::abs(rHi), mag, 1e-12}));
      const value_type invLo =
          1.0 / (rLo > 0.0 ? rLo : std::max<value_type>({std::abs(rLo), mag, 1e-12}));
      prob.nlPIdx.push_back(i32);
      prob.nlPCm.push_back(cmS);
      prob.nlPC0.push_back(c0);
      prob.nlPCp.push_back(cpS);
      prob.nlPE.push_back(e);
      prob.nlPRhsHi.push_back(rHi);
      prob.nlPRhsLo.push_back(rLo);
      prob.nlPInvHi.push_back(invHi);
      prob.nlPInvLo.push_back(invLo);
      ++prob.nNlP;
    } else {
      const bool isHi = hasHi;
      const value_type rhs = isHi ? rHi : rLo;
      const value_type inv =
          1.0 / (rhs > 0.0 ? rhs : std::max<value_type>({std::abs(rhs), mag, 1e-12}));
      prob.nl1Idx.push_back(i32);
      prob.nl1Cm.push_back(cmS);
      prob.nl1C0.push_back(c0);
      prob.nl1Cp.push_back(cpS);
      prob.nl1E.push_back(e);
      prob.nl1Rhs.push_back(rhs);
      prob.nl1Inv.push_back(inv);
      prob.nl1Sign.push_back(isHi ? 1.0 : -1.0);
      ++prob.nNl1;
    }
    return true;
  };

  for (const ExtraSample& es : m_extraSamples) {
    const std::size_t c = es.cid;
    if (c >= m_constraints.size()) continue;
    const LinearConstraint& lc = *m_constraints[c];

    if (!prob.useBSpline) {
      // Direct nodal 2nd-order interior sample on [g_k, g_{k+1}].
      if (es.isKnot2nd || es.k < 0 || es.k >= N || lc.order() != 2) continue;
      const Eigen::Index k = es.k;
      const value_type h = m_deltas[k];
      const value_type frac = es.frac;
      const value_type sEval = g[k] + frac * h;
      const value_type inv2h = 0.5 / h;
      const value_type ks = std::min(limitScale(c, k), limitScale(c, k + 1));
      const value_type kappa = ks * modelTight;
      auto emit2nd = [&](value_type fa, value_type fb, value_type rHi, bool hasHi, value_type rLo,
                         bool hasLo) -> bool {
        const value_type am = (-fa * inv2h + (1.0 - frac) * fb) * xRef;
        const value_type ap = (fa * inv2h + frac * fb) * xRef;
        auto pushSide = [&](value_type c0, value_type c1, value_type rhs) -> bool {
          if (!std::isfinite(rhs)) {
            if (rhs < 0.0) {
              failPos = sEval;
              return false;
            }
            return true;
          }
          if (k == 0) {
            if (c1 > 0.0)
              prob.xUpper[0] = std::min(prob.xUpper[0], rhs / c1);
            else if (c1 < 0.0 && rhs < 0.0)
              prob.xLower[0] = std::max(prob.xLower[0], rhs / c1);
            return true;
          }
          if (k == N - 1) {
            if (c0 > 0.0)
              prob.xUpper[n - 1] = std::min(prob.xUpper[n - 1], rhs / c0);
            else if (c0 < 0.0 && rhs < 0.0)
              prob.xLower[n - 1] = std::max(prob.xLower[n - 1], rhs / c0);
            return true;
          }
          const value_type mag = std::abs(c0) + std::abs(c1);
          if (!(mag > 0.0)) return true;
          const value_type inv =
              1.0 / (rhs > 0.0 ? rhs : std::max<value_type>({std::abs(rhs), mag, 1e-12}));
          prob.lin1Idx.push_back(static_cast<int32_t>(k - 1));
          prob.lin1Am.push_back(c0);
          prob.lin1Ap.push_back(c1);
          prob.lin1Rhs.push_back(rhs);
          prob.lin1Inv.push_back(inv);
          ++prob.nLin1;
          return true;
        };
        if (hasHi && !pushSide(am, ap, rHi)) return false;
        if (hasLo && !pushSide(-am, -ap, rLo)) return false;
        return true;
      };
      if (const auto* vel = detail::exactCast<constraint::JointVelocity>(lc)) {
        const Vector dq = m_path->evalSingle(sEval, 1);
        vel->limitsInto(sEval, tLo, tHi);
        const Bound xb = detail::ConstraintAccess::velocityBound(dq, tLo, tHi);
        if (std::isfinite(xb[1]) && xb[1] > 0.0 &&
            !emit2nd(0.0, 1.0, ks * ks * xb[1], true, infty, false))
          return false;
      } else if (m_toolCurves && m_toolCurves->find(c) &&
                 m_toolCurves->quantity(c) == detail::ToolCurve::kVelocity) {
        const auto& curve = *m_toolCurves->find(c);
        detail::ToolCurve::Point pt;
        curve.evalAt(k, frac, frac * h, pt);
        value_type xHi = infty;
        if (m_toolCurves->isBox(c)) {
          const auto* box = curve.box(detail::ToolCurve::kVelocity);
          Eigen::Vector3d lo3, hi3;
          const Eigen::Index mc = box->count();
          box->limitsInto(sEval, lo3.head(mc), hi3.head(mc));
          const Bound xb = boxVelocityBound(pt.d1, lo3, hi3, mc);
          if (std::isfinite(xb[1])) xHi = ks * ks * xb[1];
        } else if (curve.velocity()) {
          const value_type lim = ks * curve.velocity()->limitAt(sEval);
          const value_type n2 = pt.d1.squaredNorm();
          if (std::isfinite(lim) && n2 > 0.0) xHi = (lim * lim) / n2;
        }
        if (std::isfinite(xHi) && xHi > 0.0 && !emit2nd(0.0, 1.0, xHi, true, infty, false))
          return false;
      } else if (const auto* acc = detail::exactCast<constraint::JointAcceleration>(lc)) {
        const Vector dq = m_path->evalSingle(sEval, 1);
        const Vector ddq = m_path->evalSingle(sEval, 2);
        acc->limitsInto(sEval, tLo, tHi);
        for (Eigen::Index j = 0; j < dof; ++j) {
          const value_type rHi = tHi[j] > 0.0 ? kappa * tHi[j] : tHi[j];
          const value_type rLo = tLo[j] < 0.0 ? kappa * (-tLo[j]) : -tLo[j];
          if (!emit2nd(dq[j], ddq[j], rHi, std::isfinite(tHi[j]), rLo, std::isfinite(tLo[j])))
            return false;
        }
      } else if (m_torqueCurve && m_torqueCurve->ready() && m_torqueCurve->constraintId() == c) {
        const auto loc = m_torqueCurve->locate(k, frac * h);
        for (std::size_t blk = 0; blk < m_torqueCurve->numBlocks(); ++blk) {
          detail::TorqueCurve::Coefficients coef;
          m_torqueCurve->evalBlock(loc, blk, &coef, nullptr);
          const auto& lim = m_torqueCurve->limits(k, blk);
          const Eigen::Index nb = m_torqueCurve->blockCount(blk);
          for (Eigen::Index j = 0; j < nb; ++j) {
            const bool hasHi = (lim.hiMask & (1u << j)) != 0;
            const bool hasLo = (lim.loMask & (1u << j)) != 0;
            if (!hasHi && !hasLo) continue;
            const value_type rHi = hasHi ? scaledHeadroom(kappa, lim.upper[j], coef.c[j]) : infty;
            const value_type rLo = hasLo ? scaledHeadroom(kappa, -lim.lower[j], -coef.c[j]) : infty;
            if (!emit2nd(coef.a[j], coef.b[j], rHi, hasHi, rLo, hasLo)) return false;
          }
        }
      } else if (m_toolCurves && m_toolCurves->find(c) &&
                 m_toolCurves->quantity(c) == detail::ToolCurve::kAcceleration) {
        const auto& curve = *m_toolCurves->find(c);
        detail::ToolCurve::Point pt;
        curve.evalAt(k, frac, frac * h, pt);
        if (m_toolCurves->isBox(c)) {
          const auto* box = curve.box(detail::ToolCurve::kAcceleration);
          Eigen::Vector3d lo3, hi3;
          const Eigen::Index mc = box->count();
          box->limitsInto(sEval, lo3.head(mc), hi3.head(mc));
          for (Eigen::Index j = 0; j < mc; ++j) {
            const value_type rHi = hi3[j] > 0.0 ? kappa * hi3[j] : hi3[j];
            const value_type rLo = lo3[j] < 0.0 ? kappa * (-lo3[j]) : -lo3[j];
            if (!emit2nd(pt.d1[j], pt.d2[j], rHi, std::isfinite(hi3[j]), rLo,
                         std::isfinite(lo3[j])))
              return false;
          }
        } else if (es.hasDir && curve.acceleration()) {
          const value_type lim = kappa * curve.acceleration()->limitAt(sEval);
          if (std::isfinite(lim) &&
              !emit2nd(es.dir.dot(pt.d1), es.dir.dot(pt.d2), lim, true, infty, false))
            return false;
        }
      }
      continue;
    }

    // Clamped cubic B-spline mode: 3-variable linear-B'' Taylor discretization anchored at kNode
    // (strictly pentadiagonal; exact on cubics with B''(sEval) = alpha * B''(g_{kNode})).
    const Eigen::Index kNode = es.isKnot2nd ? es.k : (es.useRightKnot ? (es.k + 1) : es.k);
    if (kNode < 1 || kNode > N - 1) continue;
    if (!es.isKnot2nd && (es.k < 1 || es.k > N - 2)) continue;
    const Eigen::Index varIdx = prob.bsOff0 + (kNode - 1);
    const value_type ds = es.isKnot2nd ? 0.0
                                       : (es.useRightKnot ? (-(1.0 - es.frac) * m_deltas[es.k])
                                                          : (es.frac * m_deltas[es.k]));
    const value_type sEval = es.isKnot2nd ? g[kNode] : (g[es.k] + es.frac * m_deltas[es.k]);
    const BSplineKnotWeights bw =
        bsplineKnotWeights(m_deltas, kNode, prob.bsOff0 != 0, prob.bsOffN != 0);
    const value_type alpha = es.isKnot2nd ? value_type(1.0) : es.d2Alpha;
    const value_type c1 = 0.5 * (1.0 + alpha) * ds;
    const value_type c2 = (ds * ds / 6.0) * (2.0 + alpha);
    const value_type wM = bw.wM + ds * bw.dM + c2 * bw.eM;
    const value_type w0 = bw.w0 + ds * bw.d0 + c2 * bw.e0;
    const value_type wP = bw.wP + ds * bw.dP + c2 * bw.eP;
    const value_type dM = bw.dM + c1 * bw.eM;
    const value_type d0 = bw.d0 + c1 * bw.e0;
    const value_type dP = bw.dP + c1 * bw.eP;
    const value_type eM = alpha * bw.eM, e0 = alpha * bw.e0, eP = alpha * bw.eP;

    auto emit2ndLin3 = [&](value_type fa, value_type fb, value_type rHi, bool hasHi, value_type rLo,
                           bool hasLo) -> bool {
      const value_type am = (0.5 * fa * dM + fb * wM) * xRef;
      const value_type a0 = (0.5 * fa * d0 + fb * w0) * xRef;
      const value_type ap = (0.5 * fa * dP + fb * wP) * xRef;
      if (hasHi && !pushLin3(varIdx, am, a0, ap, rHi, sEval)) return false;
      if (hasLo && !pushLin3(varIdx, -am, -a0, -ap, rLo, sEval)) return false;
      return true;
    };

    auto emit3rdNl = [&](value_type Fa, value_type Fb, value_type Fc, value_type Fe, value_type rHi,
                         bool hasHi, value_type rLo, bool hasLo) -> bool {
      const value_type cm = (0.5 * Fa * eM + 0.5 * Fb * dM + Fc * wM) * xRef32;
      const value_type c0 = (0.5 * Fa * e0 + 0.5 * Fb * d0 + Fc * w0) * xRef32;
      const value_type cp = (0.5 * Fa * eP + 0.5 * Fb * dP + Fc * wP) * xRef32;
      return pushNl3(varIdx, cm, c0, cp, Fe * xRef12, rHi, hasHi, rLo, hasLo, sEval);
    };

    if (lc.order() == 2) {
      if (es.isKnot2nd) {
        const value_type kL = std::min(limitScale(c, kNode - 1), limitScale(c, kNode)) * modelTight;
        const value_type kR = std::min(limitScale(c, kNode), limitScale(c, kNode + 1)) * modelTight;
        const value_type kappa = std::min(kL, kR);
        const bool stepHere = m_limitSteps && m_limitSteps->stepsAt(kNode);
        const value_type sL = g[kNode] - detail::kOneSidedOffset * m_deltas[kNode - 1];
        const value_type sR = g[kNode] + detail::kOneSidedOffset * m_deltas[kNode];
        if (const auto* acc = detail::exactCast<constraint::JointAcceleration>(lc)) {
          const Vector& dq = m_dq[static_cast<std::size_t>(kNode)];
          const Vector ddqL = m_path->evalSingle(sL, 2);
          const Vector ddqR = m_path->evalSingle(sR, 2);
          const bool ddqJumps = (ddqL - ddqR).cwiseAbs().maxCoeff() >
                                1e-8 * std::max({ddqL.cwiseAbs().maxCoeff(),
                                                 ddqR.cwiseAbs().maxCoeff(), value_type(1.0)});
          auto emitAccAt = [&](value_type sp, const Vector& ddq, value_type kp) -> bool {
            acc->limitsInto(sp, tLo, tHi);
            for (Eigen::Index j = 0; j < dof; ++j) {
              const value_type rHi = tHi[j] > 0.0 ? kp * tHi[j] : tHi[j];
              const value_type rLo = tLo[j] < 0.0 ? kp * (-tLo[j]) : -tLo[j];
              if (!emit2ndLin3(dq[j], ddq[j], rHi, std::isfinite(tHi[j]), rLo,
                               std::isfinite(tLo[j])))
                return false;
            }
            return true;
          };
          if (stepHere || ddqJumps) {
            if (!emitAccAt(sL, ddqL, kL) || !emitAccAt(sR, ddqR, kR)) return false;
          } else {
            if (!emitAccAt(sR, ddqR, kappa)) return false;
          }
        } else if (m_torqueCurve && m_torqueCurve->ready() && m_torqueCurve->constraintId() == c) {
          auto emitTqAt = [&](Eigen::Index seg, value_type u, value_type kp) -> bool {
            const auto loc = m_torqueCurve->locate(seg, u);
            for (std::size_t blk = 0; blk < m_torqueCurve->numBlocks(); ++blk) {
              detail::TorqueCurve::Coefficients coef;
              m_torqueCurve->evalBlock(loc, blk, &coef, nullptr);
              const auto& lim = m_torqueCurve->limits(seg, blk);
              const Eigen::Index nb = m_torqueCurve->blockCount(blk);
              for (Eigen::Index j = 0; j < nb; ++j) {
                const bool hasHi = (lim.hiMask & (1u << j)) != 0;
                const bool hasLo = (lim.loMask & (1u << j)) != 0;
                if (!hasHi && !hasLo) continue;
                const value_type rHi = hasHi ? scaledHeadroom(kp, lim.upper[j], coef.c[j]) : infty;
                const value_type rLo =
                    hasLo ? scaledHeadroom(kp, -lim.lower[j], -coef.c[j]) : infty;
                if (!emit2ndLin3(coef.a[j], coef.b[j], rHi, hasHi, rLo, hasLo)) return false;
              }
            }
            return true;
          };
          if (stepHere) {
            if (!emitTqAt(kNode - 1, m_deltas[kNode - 1], kL) || !emitTqAt(kNode, 0.0, kR))
              return false;
          } else {
            if (!emitTqAt(kNode, 0.0, kappa)) return false;
          }
        } else if (m_toolCurves && m_toolCurves->find(c) &&
                   m_toolCurves->quantity(c) == detail::ToolCurve::kAcceleration) {
          const auto& curve = *m_toolCurves->find(c);
          detail::ToolCurve::Point pt;
          curve.evalAt(kNode, 0.0, 0.0, pt);
          if (m_toolCurves->isBox(c)) {
            const auto* box = curve.box(detail::ToolCurve::kAcceleration);
            Eigen::Vector3d lo3, hi3;
            const Eigen::Index mc = box->count();
            auto emitBoxAt = [&](value_type sp, value_type kp) -> bool {
              box->limitsInto(sp, lo3.head(mc), hi3.head(mc));
              for (Eigen::Index j = 0; j < mc; ++j) {
                const value_type rHi = hi3[j] > 0.0 ? kp * hi3[j] : hi3[j];
                const value_type rLo = lo3[j] < 0.0 ? kp * (-lo3[j]) : -lo3[j];
                if (!emit2ndLin3(pt.d1[j], pt.d2[j], rHi, std::isfinite(hi3[j]), rLo,
                                 std::isfinite(lo3[j])))
                  return false;
              }
              return true;
            };
            if (stepHere) {
              if (!emitBoxAt(sL, kL) || !emitBoxAt(sR, kR)) return false;
            } else {
              if (!emitBoxAt(sR, kappa)) return false;
            }
          } else if (es.hasDir && curve.acceleration()) {
            const value_type lim = stepHere ? std::min(kL * curve.acceleration()->limitAt(sL),
                                                       kR * curve.acceleration()->limitAt(sR))
                                            : (kappa * curve.acceleration()->limitAt(sR));
            if (std::isfinite(lim) &&
                !emit2ndLin3(es.dir.dot(pt.d1), es.dir.dot(pt.d2), lim, true, infty, false))
              return false;
          }
        } else {
          for (const ConstraintParams& p : m_params) {
            if (p.cid != c || !p.hasLinear()) continue;
            const Eigen::Index nr = p.G.rows();
            const value_type* fa = p.Fa.col(kNode).data();
            const value_type* fb = p.Fb.col(kNode).data();
            const value_type* fc = p.hasStaticFc() ? p.Fc.col(kNode).data() : nullptr;
            const value_type* gv = p.G.col(kNode).data();
            for (Eigen::Index r = 0; r < nr; ++r) {
              const value_type rhs = scaledHeadroom(kappa, gv[r], fc ? fc[r] : 0.0);
              if (!emit2ndLin3(fa[r], fb[r], rhs, true, infty, false)) return false;
            }
          }
        }
        continue;
      }

      // Interior 2nd-order sample on [g_k, g_{k+1}] at sEval = g_k + frac * h_k.
      const Eigen::Index k = es.k;
      const value_type h = m_deltas[k];
      const value_type ks = std::min(limitScale(c, k), limitScale(c, k + 1));
      const value_type kappa = ks * modelTight;
      if (const auto* vel = detail::exactCast<constraint::JointVelocity>(lc)) {
        const Vector dq = m_path->evalSingle(sEval, 1);
        vel->limitsInto(sEval, tLo, tHi);
        const Bound xb = detail::ConstraintAccess::velocityBound(dq, tLo, tHi);
        if (std::isfinite(xb[1]) && xb[1] > 0.0 &&
            !pushLin3(varIdx, wM, w0, wP, ks * ks * xb[1] * invXRef, sEval))
          return false;
      } else if (m_toolCurves && m_toolCurves->find(c) &&
                 m_toolCurves->quantity(c) == detail::ToolCurve::kVelocity) {
        const auto& curve = *m_toolCurves->find(c);
        detail::ToolCurve::Point pt;
        curve.evalAt(k, es.frac, es.frac * h, pt);
        value_type xHi = infty;
        if (m_toolCurves->isBox(c)) {
          const auto* box = curve.box(detail::ToolCurve::kVelocity);
          Eigen::Vector3d lo3, hi3;
          const Eigen::Index mc = box->count();
          box->limitsInto(sEval, lo3.head(mc), hi3.head(mc));
          const Bound xb = boxVelocityBound(pt.d1, lo3, hi3, mc);
          if (std::isfinite(xb[1])) xHi = ks * ks * xb[1];
        } else if (curve.velocity()) {
          const value_type lim = ks * curve.velocity()->limitAt(sEval);
          const value_type n2 = pt.d1.squaredNorm();
          if (std::isfinite(lim) && n2 > 0.0) xHi = (lim * lim) / n2;
        }
        if (std::isfinite(xHi) && xHi > 0.0 && !pushLin3(varIdx, wM, w0, wP, xHi * invXRef, sEval))
          return false;
      } else if (const auto* acc = detail::exactCast<constraint::JointAcceleration>(lc)) {
        const Vector dq = m_path->evalSingle(sEval, 1);
        const Vector ddq = m_path->evalSingle(sEval, 2);
        acc->limitsInto(sEval, tLo, tHi);
        for (Eigen::Index j = 0; j < dof; ++j) {
          const value_type rHi = tHi[j] > 0.0 ? kappa * tHi[j] : tHi[j];
          const value_type rLo = tLo[j] < 0.0 ? kappa * (-tLo[j]) : -tLo[j];
          if (!emit2ndLin3(dq[j], ddq[j], rHi, std::isfinite(tHi[j]), rLo, std::isfinite(tLo[j])))
            return false;
        }
      } else if (m_torqueCurve && m_torqueCurve->ready() && m_torqueCurve->constraintId() == c) {
        const auto loc = m_torqueCurve->locate(k, es.frac * h);
        for (std::size_t blk = 0; blk < m_torqueCurve->numBlocks(); ++blk) {
          detail::TorqueCurve::Coefficients coef;
          m_torqueCurve->evalBlock(loc, blk, &coef, nullptr);
          const auto& lim = m_torqueCurve->limits(k, blk);
          const Eigen::Index nb = m_torqueCurve->blockCount(blk);
          for (Eigen::Index j = 0; j < nb; ++j) {
            const bool hasHi = (lim.hiMask & (1u << j)) != 0;
            const bool hasLo = (lim.loMask & (1u << j)) != 0;
            if (!hasHi && !hasLo) continue;
            const value_type rHi = hasHi ? scaledHeadroom(kappa, lim.upper[j], coef.c[j]) : infty;
            const value_type rLo = hasLo ? scaledHeadroom(kappa, -lim.lower[j], -coef.c[j]) : infty;
            if (!emit2ndLin3(coef.a[j], coef.b[j], rHi, hasHi, rLo, hasLo)) return false;
          }
        }
      } else if (m_toolCurves && m_toolCurves->find(c) &&
                 m_toolCurves->quantity(c) == detail::ToolCurve::kAcceleration) {
        const auto& curve = *m_toolCurves->find(c);
        detail::ToolCurve::Point pt;
        curve.evalAt(k, es.frac, es.frac * h, pt);
        if (m_toolCurves->isBox(c)) {
          const auto* box = curve.box(detail::ToolCurve::kAcceleration);
          Eigen::Vector3d lo3, hi3;
          const Eigen::Index mc = box->count();
          box->limitsInto(sEval, lo3.head(mc), hi3.head(mc));
          for (Eigen::Index j = 0; j < mc; ++j) {
            const value_type rHi = hi3[j] > 0.0 ? kappa * hi3[j] : hi3[j];
            const value_type rLo = lo3[j] < 0.0 ? kappa * (-lo3[j]) : -lo3[j];
            if (!emit2ndLin3(pt.d1[j], pt.d2[j], rHi, std::isfinite(hi3[j]), rLo,
                             std::isfinite(lo3[j])))
              return false;
          }
        } else if (es.hasDir && curve.acceleration()) {
          const value_type lim = kappa * curve.acceleration()->limitAt(sEval);
          if (std::isfinite(lim) &&
              !emit2ndLin3(es.dir.dot(pt.d1), es.dir.dot(pt.d2), lim, true, infty, false))
            return false;
        }
      } else {
        const value_type wA = 1.0 - es.frac, wB = es.frac;
        for (const ConstraintParams& p : m_params) {
          if (p.cid != c || !p.hasLinear()) continue;
          const Eigen::Index nr = p.G.rows();
          for (Eigen::Index r = 0; r < nr; ++r) {
            const value_type fa = wA * p.Fa(r, k) + wB * p.Fa(r, k + 1);
            const value_type fb = wA * p.Fb(r, k) + wB * p.Fb(r, k + 1);
            const value_type fc = p.hasStaticFc() ? (wA * p.Fc(r, k) + wB * p.Fc(r, k + 1)) : 0.0;
            const value_type gv = wA * p.G(r, k) + wB * p.G(r, k + 1);
            const value_type rhs = scaledHeadroom(kappa, gv, fc);
            if (!emit2ndLin3(fa, fb, rhs, true, infty, false)) return false;
          }
        }
      }
      continue;
    }

    // Interior 3rd-order sample on [g_k, g_{k+1}] at sEval = g_k + frac * h_k.
    const Eigen::Index k = es.k;
    const value_type h = m_deltas[k];
    const value_type kappa = std::min(limitScale(c, k), limitScale(c, k + 1)) * modelTight;
    if (const auto* jc = detail::exactCast<constraint::JointJerk>(lc)) {
      const Vector dq = m_path->evalSingle(sEval, 1);
      const Vector ddq = m_path->evalSingle(sEval, 2);
      const Vector dddq = m_path->evalSingle(sEval, 3);
      jc->limitsInto(sEval, tLo, tHi);
      for (Eigen::Index j = 0; j < dof; ++j) {
        const value_type rHi = tHi[j] > 0.0 ? kappa * tHi[j] : tHi[j];
        const value_type rLo = tLo[j] < 0.0 ? kappa * (-tLo[j]) : -tLo[j];
        if (!emit3rdNl(dq[j], 3.0 * ddq[j], dddq[j], 0.0, rHi, std::isfinite(tHi[j]), rLo,
                       std::isfinite(tLo[j])))
          return false;
      }
    } else if (onTorqueRate(c)) {
      const auto loc = m_torqueCurve->locate(k, es.frac * h);
      for (std::size_t blk = 0; blk < m_torqueCurve->numBlocks(); ++blk) {
        detail::TorqueCurve::RateCoefficients rc;
        m_torqueCurve->evalBlock(loc, blk, nullptr, nullptr, &rc);
        const auto& lim = m_torqueCurve->rateLimits(k, blk);
        const Eigen::Index nb = m_torqueCurve->blockCount(blk);
        for (Eigen::Index j = 0; j < nb; ++j) {
          const bool hasHi = (lim.hiMask & (1u << j)) != 0;
          const bool hasLo = (lim.loMask & (1u << j)) != 0;
          if (!hasHi && !hasLo) continue;
          if (!emit3rdNl(rc.a[j], rc.p[j], rc.q[j], rc.r[j], hasHi ? kappa * lim.upper[j] : infty,
                         hasHi, hasLo ? kappa * (-lim.lower[j]) : infty, hasLo))
            return false;
        }
      }
    } else if (onToolCurve(c)) {
      const auto& curve = *m_toolCurves->find(c);
      detail::ToolCurve::Point pt;
      curve.evalAt(k, es.frac, es.frac * h, pt);
      if (m_toolCurves->isBox(c)) {
        const auto* box = curve.box(detail::ToolCurve::kJerk);
        Eigen::Vector3d lo3, hi3;
        const Eigen::Index mc = box->count();
        box->limitsInto(sEval, lo3.head(mc), hi3.head(mc));
        for (Eigen::Index j = 0; j < mc; ++j) {
          const value_type rHi = hi3[j] > 0.0 ? kappa * hi3[j] : hi3[j];
          const value_type rLo = lo3[j] < 0.0 ? kappa * (-lo3[j]) : -lo3[j];
          if (!emit3rdNl(pt.d1[j], 3.0 * pt.d2[j], pt.d3[j], 0.0, rHi, std::isfinite(hi3[j]), rLo,
                         std::isfinite(lo3[j])))
            return false;
        }
      } else if (curve.jerk()) {
        const value_type lim = kappa * curve.jerk()->limitAt(sEval);
        if (!std::isfinite(lim)) {
          if (lim < 0.0) {
            failPos = sEval;
            return false;
          }
          continue;
        }
        if (!(lim > 0.0)) {
          failPos = sEval;
          return false;
        }
        const value_type invLim = 1.0 / lim;
        Eigen::Vector3d wm, wv0, wp;
        for (int d = 0; d < 3; ++d) {
          const value_type cm =
              (0.5 * pt.d1[d] * eM + 1.5 * pt.d2[d] * dM + pt.d3[d] * wM) * xRef32;
          const value_type c0 =
              (0.5 * pt.d1[d] * e0 + 1.5 * pt.d2[d] * d0 + pt.d3[d] * w0) * xRef32;
          const value_type cp =
              (0.5 * pt.d1[d] * eP + 1.5 * pt.d2[d] * dP + pt.d3[d] * wP) * xRef32;
          wm[d] = (varIdx > 0) ? (cm * invLim) : 0.0;
          wv0[d] = c0 * invLim;
          wp[d] = (varIdx + 1 < n) ? (cp * invLim) : 0.0;
        }
        const value_type qmm = wm.squaredNorm();
        const value_type q00 = wv0.squaredNorm();
        const value_type qpp = wp.squaredNorm();
        if (qmm > 0.0 || q00 > 0.0 || qpp > 0.0) {
          prob.quad3Idx.push_back(static_cast<int32_t>(varIdx));
          prob.quad3Qmm.push_back(qmm);
          prob.quad3Q00.push_back(q00);
          prob.quad3Qpp.push_back(qpp);
          prob.quad3Qm0.push_back(wm.dot(wv0));
          prob.quad3Qmp.push_back(wm.dot(wp));
          prob.quad3Q0p.push_back(wv0.dot(wp));
          ++prob.nQuad3;
        }
      }
    } else {
      const std::size_t i0 = static_cast<std::size_t>(2 * k), i1 = i0 + 1;
      const value_type wA = 1.0 - es.frac, wB = es.frac;
      for (const ThirdOrderParams& tp : m_thirdOrderParams) {
        if (tp.cid != c) continue;
        const Eigen::Index nr = tp.G[i0].size();
        for (Eigen::Index r = 0; r < nr; ++r) {
          if (!std::isfinite(tp.G[i0][r]) || !std::isfinite(tp.G[i1][r])) continue;
          const value_type rhs0 = scaledHeadroom(kappa, tp.G[i0][r], tp.Fd[i0][r]);
          const value_type rhs1 = scaledHeadroom(kappa, tp.G[i1][r], tp.Fd[i1][r]);
          if (!emit3rdNl(
                  wA * tp.Fa[i0][r] + wB * tp.Fa[i1][r], wA * tp.Fb[i0][r] + wB * tp.Fb[i1][r],
                  wA * tp.Fc[i0][r] + wB * tp.Fc[i1][r], wA * tp.Fe[i0][r] + wB * tp.Fe[i1][r],
                  wA * rhs0 + wB * rhs1, true, infty, false))
            return false;
        }
      }
    }
  }
  return true;
}

ReturnCode CertTOPPCore::buildProblem(Problem& prob, value_type& failPos) {
  const Vector& g = m_data.gridpoints;
  const Eigen::Index N = m_N;
  const Eigen::Index dof = m_path->dof();
  failPos = g[0];
  if (N < 2) return ReturnCode::ERR_INVALID_INPUT;

  const value_type xRef = (std::isfinite(m_xScale) && m_xScale > 0.0) ? m_xScale : 1.0;
  const value_type invXRef = 1.0 / xRef;
  const value_type xRef12 = std::sqrt(xRef);
  const value_type xRef32 = xRef * xRef12;
  const value_type modelTight = limitsEnforced() ? (1.0 - kModelMargin) : 1.0;
  const value_type absXTol = detail::kAbsTol * xRef;

  const bool thirdOrder = hasThirdOrderConstraints();
  const bool useQuintic = !constantAccelerationOutput();
  const bool useBSpline = useQuintic && N >= 2;
  const bool zeroEndA0 =
      thirdOrder && useQuintic && m_options.zero_end_acceleration && !zeroDerivativeEnd(0);
  const bool zeroEndAN =
      thirdOrder && useQuintic && m_options.zero_end_acceleration && !zeroDerivativeEnd(N);
  const Eigen::Index bsOff0 = (useBSpline && zeroEndA0) ? 1 : 0;
  const Eigen::Index bsOffN = (useBSpline && zeroEndAN) ? 1 : 0;
  const Eigen::Index n = (N - 1) + bsOff0 + bsOffN;
  const bool useEpQuintic =
      thirdOrder && useQuintic && N >= 2 && (m_options.zero_end_acceleration || limitsEnforced());

  prob.n = n;
  prob.xRef = xRef;
  prob.zeroEndA0 = zeroEndA0;
  prob.zeroEndAN = zeroEndAN;
  prob.hasTorque = hasTorqueConstraint();
  prob.useBSpline = useBSpline;
  prob.bsOff0 = bsOff0;
  prob.bsOffN = bsOffN;

  // Check if same-grid RetryCache can skip unchanged phases (1: 2nd-order, 2: 3rd-order, 3: endpoints).
  const bool canScale3rd = (m_jointJerkConstraints.size() <= 1 && m_thirdOrderParams.empty());
  const bool recordCache = (m_solveIndex == 0 && limitsEnforced());
  const bool canReuse =
      (m_solveIndex > 0 && m_retryCache.valid && m_retryCache.gridN == N &&
       m_retryCache.xRef == xRef && m_retryCache.useBSpline == useBSpline &&
       m_retryCache.useEpQuintic == useEpQuintic && m_retryCache.zeroEndA0 == zeroEndA0 &&
       m_retryCache.zeroEndAN == zeroEndAN && m_retryCache.bsOff0 == bsOff0 &&
       m_retryCache.bsOffN == bsOffN && m_retryCache.baseLimitScale.size() == m_constraints.size());

  std::vector<uint8_t> cidDirty(m_constraints.size(), 0);
  std::vector<uint8_t> segDirty2nd;
  std::vector<uint8_t> segDirtyVel;
  bool any2ndDirty = true;
  bool anyEpDirty = true;
  if (canReuse) {
    any2ndDirty = false;
    anyEpDirty = (!m_extraEpThetas[0].empty() || !m_extraEpThetas[1].empty());
    segDirty2nd.assign(static_cast<std::size_t>(N), 0);
    segDirtyVel.assign(static_cast<std::size_t>(N), 0);
    const bool haveSegScale = (m_retryCache.segLimitScale.size() == m_constraints.size());
    for (std::size_t c = 0; c < m_constraints.size(); ++c) {
      const Vector& baseS = m_retryCache.baseLimitScale[c];
      const bool is2nd = (m_constraints[c]->order() == 2);
      const bool isVel = is2nd && isPureXBound(c);
      bool dirty = false;
      for (Eigen::Index k = 0; k <= N; ++k) {
        const value_type curS = limitScale(c, k);
        if (curS != baseS[k]) {
          dirty = true;
          if (k <= 1 || k >= N - 1) anyEpDirty = true;
        }
        if (is2nd && (!haveSegScale || curS != m_retryCache.segLimitScale[c][k])) {
          if (k < N) {
            segDirty2nd[static_cast<std::size_t>(k)] = 1;
            if (isVel) segDirtyVel[static_cast<std::size_t>(k)] = 1;
          }
          if (k > 0) {
            segDirty2nd[static_cast<std::size_t>(k - 1)] = 1;
            if (isVel) segDirtyVel[static_cast<std::size_t>(k - 1)] = 1;
          }
        }
      }
      if (dirty) {
        cidDirty[c] = 1;
        if (is2nd) any2ndDirty = true;
      }
    }
  } else if (recordCache) {
    m_retryCache.valid = false;
    m_retryCache.gridN = N;
    m_retryCache.xRef = xRef;
    m_retryCache.useBSpline = useBSpline;
    m_retryCache.useEpQuintic = useEpQuintic;
    m_retryCache.zeroEndA0 = zeroEndA0;
    m_retryCache.zeroEndAN = zeroEndAN;
    m_retryCache.canScale3rd = canScale3rd;
    m_retryCache.bsOff0 = bsOff0;
    m_retryCache.bsOffN = bsOffN;
    m_retryCache.baseLimitScale.resize(m_constraints.size());
    m_retryCache.segLimitScale.resize(m_constraints.size());
    for (std::size_t c = 0; c < m_constraints.size(); ++c) {
      m_retryCache.baseLimitScale[c].resize(N + 1);
      for (Eigen::Index k = 0; k <= N; ++k) m_retryCache.baseLimitScale[c][k] = limitScale(c, k);
      m_retryCache.segLimitScale[c] = m_retryCache.baseLimitScale[c];
    }
    m_retryCache.midVelXHi.resize(0);
    m_retryCache.seg2nd.assign(static_cast<std::size_t>(N), {});
    m_retryCache.nlPTags.clear();
    m_retryCache.nl1Tags.clear();
    m_retryCache.quad3Tags.clear();
  }

  Vector tLo(dof), tHi(dof);
  if (canReuse && !any2ndDirty) {
    prob.w = m_retryCache.w;
    prob.xLower = m_retryCache.xLower;
    prob.xUpper = m_retryCache.xUpper;
    prob.linPIdx = m_retryCache.linPIdx;
    prob.linPAm = m_retryCache.linPAm;
    prob.linPAp = m_retryCache.linPAp;
    prob.linPRhsHi = m_retryCache.linPRhsHi;
    prob.linPRhsLo = m_retryCache.linPRhsLo;
    prob.linPInvHi = m_retryCache.linPInvHi;
    prob.linPInvLo = m_retryCache.linPInvLo;
    prob.nLinP = static_cast<Eigen::Index>(prob.linPIdx.size());
    prob.lin1Idx = m_retryCache.lin1Idx;
    prob.lin1Am = m_retryCache.lin1Am;
    prob.lin1Ap = m_retryCache.lin1Ap;
    prob.lin1Rhs = m_retryCache.lin1Rhs;
    prob.lin1Inv = m_retryCache.lin1Inv;
    prob.nLin1 = static_cast<Eigen::Index>(prob.lin1Idx.size());
    prob.lin3Idx = m_retryCache.lin3Idx;
    prob.lin3Am = m_retryCache.lin3Am;
    prob.lin3A0 = m_retryCache.lin3A0;
    prob.lin3Ap = m_retryCache.lin3Ap;
    prob.lin3Rhs = m_retryCache.lin3Rhs;
    prob.lin3Inv = m_retryCache.lin3Inv;
    prob.nLin3 = static_cast<Eigen::Index>(prob.lin3Idx.size());
    prob.quad2Idx = m_retryCache.quad2Idx;
    prob.quad2Q0 = m_retryCache.quad2Q0;
    prob.quad2Q1 = m_retryCache.quad2Q1;
    prob.quad2Q2 = m_retryCache.quad2Q2;
    prob.nQuad2 = static_cast<Eigen::Index>(prob.quad2Idx.size());
    prob.lattice = m_retryCache.lattice2nd;
  } else {
    // Check rest endpoint velocity bounds (x_0 = x_N = 0).
    for (const ConstraintParams& p : m_params) {
      if (!p.hasXbounds) continue;
      const value_type k0 = limitScale(p.cid, 0);
      if (k0 * k0 * p.xbound[0][0] > absXTol || k0 * k0 * p.xbound[0][1] < -absXTol) {
        failPos = g[0];
        m_messages
            << "Zero start velocity violates the velocity bounds at the start of the path.\n";
        return ReturnCode::ERR_FAIL_FORWARD_PASS;
      }
      const value_type kN = limitScale(p.cid, N);
      const std::size_t uN = static_cast<std::size_t>(N);
      if (kN * kN * p.xbound[uN][0] > absXTol || kN * kN * p.xbound[uN][1] < -absXTol) {
        failPos = g[N];
        m_messages << "Zero end velocity violates the velocity bounds at the end of the path.\n";
        return ReturnCode::ERR_FAIL_CONTROLLABLE;
      }
    }

    // Objective weights w_i (Section III-C.4 & Appendix B-C, scaled so T(x) is in physical seconds).
    prob.w.resize(n);
    if (useBSpline) {
      const value_type dXi0 = m_deltas[0] / 3.0;
      const value_type dXiN1 = m_deltas[N - 1] / 3.0;
      if (bsOff0) prob.w[0] = (3.0 * dXi0 + 0.5 * grevilleDelta(m_deltas, 0)) / xRef12;
      if (bsOffN) prob.w[n - 1] = (0.5 * grevilleDelta(m_deltas, N - 1) + 3.0 * dXiN1) / xRef12;
      for (Eigen::Index k = 1; k < N; ++k) {
        const Eigen::Index varIdx = bsOff0 + (k - 1);
        const value_type wL = (k == 1 && !bsOff0) ? (2.0 * (dXi0 + grevilleDelta(m_deltas, 0)))
                                                  : (0.5 * grevilleDelta(m_deltas, k - 1));
        const value_type wR = (k == N - 1 && !bsOffN)
                                  ? (2.0 * (dXiN1 + grevilleDelta(m_deltas, N - 1)))
                                  : (0.5 * grevilleDelta(m_deltas, k));
        prob.w[varIdx] = (wL + wR) / xRef12;
      }
    } else {
      for (Eigen::Index i = 0; i < n; ++i) {
        const value_type hL = m_deltas[i], hR = m_deltas[i + 1];
        value_type wPhys = 0.5 * (hL + hR);
        if (n == 1) {
          wPhys = (zeroEndA0 ? 3.0 : 2.0) * hL + (zeroEndAN ? 3.0 : 2.0) * hR;
        } else if (i == 0) {
          wPhys = (zeroEndA0 ? 3.0 : 2.0) * hL + 0.5 * hR;
        } else if (i == n - 1) {
          wPhys = 0.5 * hL + (zeroEndAN ? 3.0 : 2.0) * hR;
        }
        prob.w[i] = wPhys / xRef12;
      }
    }

    // 1. Box velocity bounds (scaled by 1 / xRef).
    prob.xLower.setZero(n);
    prob.xUpper.setConstant(n, m_xCap * invXRef);
    auto gridVelBounds = [&](Eigen::Index k, value_type& xLo, value_type& xHi) {
      const std::size_t uk = static_cast<std::size_t>(k);
      xLo = 0.0;
      xHi = m_xCap;
      for (const ConstraintParams& p : m_params) {
        if (!p.hasXbounds) continue;
        const value_type ks = limitScale(p.cid, k);
        xLo = std::max(xLo, ks * ks * p.xbound[uk][0]);
        xHi = std::min(xHi, ks * ks * p.xbound[uk][1]);
      }
    };
    for (Eigen::Index k = 1; k < N; ++k) {
      value_type xLo = 0.0, xHi = m_xCap;
      gridVelBounds(k, xLo, xHi);
      if (xLo > xHi * (1.0 + detail::kRelTol) + absXTol) {
        failPos = g[k];
        m_messages << "Empty velocity bounds at gridpoint " << k << ".\n";
        return ReturnCode::ERR_FAIL_CONTROLLABLE;
      }
      if (xHi <= 0.0) {
        failPos = g[k];
        m_messages << "The velocity bounds leave no positive path velocity at s = " << g[k]
                   << " (check for a zero limit on a moving joint).\n";
        return ReturnCode::ERR_FAIL_CONTROLLABLE;
      }
      const Eigen::Index varIdx = bsOff0 + (k - 1);
      prob.xLower[varIdx] = std::max<value_type>(0.0, xLo * invXRef);
      prob.xUpper[varIdx] = xHi * invXRef;
    }
    if (useBSpline) {
      if (bsOff0) {
        value_type lo0 = 0.0, hi0 = m_xCap;
        gridVelBounds(0, lo0, hi0);
        prob.xLower[0] = 0.0;
        prob.xUpper[0] = std::min(hi0 * invXRef, prob.xUpper[1]);
      }
      if (bsOffN) {
        value_type loN = 0.0, hiN = m_xCap;
        gridVelBounds(N, loN, hiN);
        prob.xLower[n - 1] = 0.0;
        prob.xUpper[n - 1] = std::min(hiN * invXRef, prob.xUpper[n - 2]);
      }

      // In clamped cubic B-spline mode, B(g_k) = wM x_{var-1} + w0 x_{var} + wP x_{var+1}. Wherever
      // adjacent control-point bounds exceed xUpper[var] (e.g. across stepped velocity limits),
      // enforce the exact 3-sample linear bound B(g_k) <= xUpper[var] (and >= xLower[var] if > 0).
      for (Eigen::Index k = 1; k < N; ++k) {
        const Eigen::Index varIdx = bsOff0 + (k - 1);
        const auto bw = bsplineKnotWeights(m_deltas, k, bsOff0 != 0, bsOffN != 0);
        const value_type hiM = (varIdx > 0) ? prob.xUpper[varIdx - 1] : 0.0;
        const value_type hiCur = prob.xUpper[varIdx];
        const value_type hiP = (varIdx + 1 < n) ? prob.xUpper[varIdx + 1] : 0.0;
        if (std::isfinite(hiCur) && hiCur > 0.0 &&
            bw.wM * hiM + bw.w0 * hiCur + bw.wP * hiP > 1.0005 * hiCur) {
          prob.lin3Idx.push_back(static_cast<int32_t>(varIdx));
          prob.lin3Am.push_back((varIdx > 0) ? bw.wM : 0.0);
          prob.lin3A0.push_back(bw.w0);
          prob.lin3Ap.push_back((varIdx + 1 < n) ? bw.wP : 0.0);
          prob.lin3Rhs.push_back(hiCur);
          prob.lin3Inv.push_back(1.0 / hiCur);
          ++prob.nLin3;
        }
        if (prob.xLower[varIdx] > 0.0) {
          const value_type loCur = prob.xLower[varIdx];
          const value_type sc = (std::isfinite(hiCur) && hiCur > loCur)
                                    ? (hiCur - loCur)
                                    : std::max<value_type>(loCur, 1e-12);
          prob.lin3Idx.push_back(static_cast<int32_t>(varIdx));
          prob.lin3Am.push_back((varIdx > 0) ? -bw.wM : 0.0);
          prob.lin3A0.push_back(-bw.w0);
          prob.lin3Ap.push_back((varIdx + 1 < n) ? -bw.wP : 0.0);
          prob.lin3Rhs.push_back(-loCur);
          prob.lin3Inv.push_back(1.0 / sc);
          ++prob.nLin3;
        }
      }
    }

    // Optional midpoint velocity bounds (2-sample linear: 0.5*(b_k + b_{k+1}) <= B_{mid}) when
    // tighter than linear interpolation of gridpoint bounds.
    if (boundVelocityBetweenGridpoints() && N >= 2) {
      const bool reuseMidVel = (canReuse && m_retryCache.midVelXHi.size() == N);
      Vector midXHi;
      if (reuseMidVel) {
        midXHi = m_retryCache.midVelXHi;
      } else {
        midXHi.setConstant(N, infty);
      }
      bool hasJointVel = false;
      for (const auto& lc : m_constraints)
        if (detail::exactCast<constraint::JointVelocity>(*lc)) {
          hasJointVel = true;
          break;
        }
      Vectors dqMid;
      if (!reuseMidVel && hasJointVel) {
        Vector sMid(N);
        for (Eigen::Index k = 0; k < N; ++k) sMid[k] = g[k] + 0.5 * m_deltas[k];
        dqMid = m_path->eval(sMid, 1);
      }
      for (Eigen::Index k = 0; k < N; ++k) {
        value_type xMidHi = midXHi[k];
        if (!reuseMidVel || segDirtyVel[static_cast<std::size_t>(k)]) {
          const value_type sm = g[k] + 0.5 * m_deltas[k];
          xMidHi = infty;
          Vector dqSingle;
          if (reuseMidVel && hasJointVel) dqSingle = m_path->evalSingle(sm, 1);
          const Vector& dqK = reuseMidVel ? dqSingle : dqMid[static_cast<std::size_t>(k)];
          for (std::size_t c = 0; c < m_constraints.size(); ++c) {
            const LinearConstraint& lc = *m_constraints[c];
            if (lc.order() != 2) continue;
            const value_type ks = std::min(limitScale(c, k), limitScale(c, k + 1));
            if (const auto* vel = detail::exactCast<constraint::JointVelocity>(lc)) {
              vel->limitsInto(sm, tLo, tHi);
              const Bound xb = detail::ConstraintAccess::velocityBound(dqK, tLo, tHi);
              if (std::isfinite(xb[1])) xMidHi = std::min(xMidHi, ks * ks * xb[1]);
            } else if (m_toolCurves && m_toolCurves->find(c) &&
                       m_toolCurves->quantity(c) == detail::ToolCurve::kVelocity) {
              const auto& curve = *m_toolCurves->find(c);
              detail::ToolCurve::Point pt;
              curve.eval(k, 0.5 * m_deltas[k], pt);
              if (m_toolCurves->isBox(c)) {
                const auto* box = curve.box(detail::ToolCurve::kVelocity);
                Eigen::Vector3d lo3, hi3;
                const Eigen::Index mc = box->count();
                box->limitsInto(sm, lo3.head(mc), hi3.head(mc));
                const Bound xb = boxVelocityBound(pt.d1, lo3, hi3, mc);
                if (std::isfinite(xb[1])) xMidHi = std::min(xMidHi, ks * ks * xb[1]);
              } else if (curve.velocity()) {
                const value_type lim = ks * curve.velocity()->limitAt(sm);
                const value_type n2 = pt.d1.squaredNorm();
                if (std::isfinite(lim) && n2 > 0.0) xMidHi = std::min(xMidHi, (lim * lim) / n2);
              }
            }
          }
          midXHi[k] = xMidHi;
        }
        if (!std::isfinite(xMidHi)) continue;
        const value_type xMidScaled = xMidHi * invXRef;
        if (k == 0 && !bsOff0) {
          prob.xUpper[0] = std::min(prob.xUpper[0], 2.0 * xMidScaled);
        } else if (k == N - 1 && !bsOffN) {
          prob.xUpper[n - 1] = std::min(prob.xUpper[n - 1], 2.0 * xMidScaled);
        } else {
          const Eigen::Index seg = bsOff0 + k - 1;
          const value_type linCap = 0.5 * (prob.xUpper[seg] + prob.xUpper[seg + 1]);
          if (xMidScaled < 0.999 * linCap && xMidScaled > 0.0) {
            prob.lin1Idx.push_back(static_cast<int32_t>(seg));
            prob.lin1Am.push_back(0.5);
            prob.lin1Ap.push_back(0.5);
            prob.lin1Rhs.push_back(xMidScaled);
            prob.lin1Inv.push_back(1.0 / xMidScaled);
            ++prob.nLin1;
          }
        }
      }
      if (recordCache || reuseMidVel) m_retryCache.midVelXHi = std::move(midXHi);
    }

    // Paper Appendix B-C Eq. (46) leading-order zero-end-acceleration cap on b_1 and b_{N-1}
    // (applied to xUpper when !useEpQuintic, and always recorded as a warm-start cap in lattice.B).
    value_type endCapStart = infty, endCapEnd = infty;
    if (thirdOrder && !m_jointJerkConstraints.empty() && (zeroEndA0 || zeroEndAN)) {
      Vector jLo(dof), jHi(dof);
      auto computeEndCap = [&](bool isStart) -> value_type {
        const Eigen::Index eIdx = isStart ? 0 : N;
        const value_type h = isStart ? m_deltas[0] : m_deltas[N - 1];
        const value_type sProbe =
            isStart ? (g[0] + detail::kOneSidedOffset * h) : (g[N] - detail::kOneSidedOffset * h);
        const Vector& dqe = m_dq[static_cast<std::size_t>(eIdx)];
        value_type minRatio = infty;
        for (std::size_t c : m_jointJerkConstraints) {
          const auto& jc = static_cast<const constraint::JointJerk&>(*m_constraints[c]);
          const value_type ks = limitScale(c, eIdx) * modelTight;
          jc.limitsInto(sProbe, jLo, jHi);
          for (Eigen::Index p = 0; p < dof; ++p) {
            const value_type aDq = std::abs(dqe[p]);
            if (!(aDq > 1e-12)) continue;
            const value_type jp =
                std::min(jHi[p] > 0.0 ? ks * jHi[p] : infty, jLo[p] < 0.0 ? ks * (-jLo[p]) : infty);
            if (std::isfinite(jp)) minRatio = std::min(minRatio, jp / aDq);
          }
        }
        if (!std::isfinite(minRatio) || !(minRatio > 0.0)) return infty;
        return kZeroEndCapConst * std::pow(minRatio, 2.0 / 3.0) * std::pow(h, 4.0 / 3.0) * invXRef;
      };
      if (zeroEndA0) endCapStart = computeEndCap(true);
      if (zeroEndAN) endCapEnd = computeEndCap(false);
      if (!useEpQuintic) {
        if (std::isfinite(endCapStart)) {
          if (bsOff0) {
            prob.xUpper[0] = std::min(prob.xUpper[0], 0.40 * endCapStart);
            prob.xUpper[1] = std::min(prob.xUpper[1], 0.83 * endCapStart);
          } else {
            prob.xUpper[0] = std::min(prob.xUpper[0], 0.83 * endCapStart);
          }
        }
        if (std::isfinite(endCapEnd)) {
          if (bsOffN) {
            prob.xUpper[n - 1] = std::min(prob.xUpper[n - 1], 0.40 * endCapEnd);
            prob.xUpper[n - 2] = std::min(prob.xUpper[n - 2], 0.83 * endCapEnd);
          } else {
            prob.xUpper[n - 1] = std::min(prob.xUpper[n - 1], 0.83 * endCapEnd);
          }
        }
      }
    }

    // At a clamped (zero-tangent) endpoint, compute the analytical leading-order
    // 3*q''(0)*sqrt(b)*a <= J cap on c_2 / c_N. Applied to xUpper when !useEpQuintic (eliminating
    // the k=1 B-spline cancellation spike while keeping prob.nEp == 0 for the O(Nm) certificate),
    // and always applied as a warm-start cap in lattice.B so clamped paths converge in ~15 iters.
    value_type clampedCap0 = infty, clampedCapN = infty;
    if (thirdOrder && useBSpline &&
        ((!zeroEndA0 && zeroDerivativeEnd(0)) || (!zeroEndAN && zeroDerivativeEnd(N)))) {
      auto computeClampedEndCap = [&](bool isStart) -> value_type {
        const Eigen::Index eIdx = isStart ? 0 : N;
        const Eigen::Index segIdx = isStart ? 0 : (N - 1);
        const value_type h0 = isStart ? m_deltas[0] : m_deltas[N - 1];
        const value_type h1 = isStart ? m_deltas[1] : m_deltas[N - 2];
        const value_type sProbe =
            isStart ? (g[0] + detail::kOneSidedOffset * h0) : (g[N] - detail::kOneSidedOffset * h0);
        const value_type signDir = isStart ? 1.0 : -1.0;
        value_type minRatio = infty;
        auto pushFb = [&](value_type fb, value_type rhsHi, bool hasHi, value_type rhsLo,
                          bool hasLo) {
          const value_type sFb = signDir * fb;
          if (sFb > 1e-12 && hasHi && std::isfinite(rhsHi) && rhsHi > 0.0)
            minRatio = std::min(minRatio, rhsHi / sFb);
          else if (sFb < -1e-12 && hasLo && std::isfinite(rhsLo) && rhsLo > 0.0)
            minRatio = std::min(minRatio, rhsLo / (-sFb));
        };
        if (!m_jointJerkConstraints.empty()) {
          Vector jLo(dof), jHi(dof);
          const Vector& ddqe = m_ddq[static_cast<std::size_t>(eIdx)];
          for (std::size_t c : m_jointJerkConstraints) {
            const auto& jc = static_cast<const constraint::JointJerk&>(*m_constraints[c]);
            const value_type ks = limitScale(c, eIdx) * modelTight;
            jc.limitsInto(sProbe, jLo, jHi);
            for (Eigen::Index p = 0; p < dof; ++p) {
              pushFb(3.0 * ddqe[p], jHi[p] > 0.0 ? ks * jHi[p] : jHi[p], std::isfinite(jHi[p]),
                     jLo[p] < 0.0 ? ks * (-jLo[p]) : -jLo[p], std::isfinite(jLo[p]));
            }
          }
        }
        for (std::size_t c : m_generalThirdOrderConstraints) {
          const value_type ks = limitScale(c, eIdx) * modelTight;
          if (onTorqueRate(c)) {
            for (std::size_t blk = 0; blk < m_torqueCurve->numBlocks(); ++blk) {
              const auto& rc =
                  isStart ? m_torqueCurve->rateStart(0, blk) : m_torqueCurve->rateEnd(N - 1, blk);
              const auto& lim = m_torqueCurve->rateLimits(segIdx, blk);
              const Eigen::Index nb = m_torqueCurve->blockCount(blk);
              for (Eigen::Index j = 0; j < nb; ++j) {
                pushFb(rc.p[j], ks * lim.upper[j], (lim.hiMask & (1u << j)) != 0,
                       ks * (-lim.lower[j]), (lim.loMask & (1u << j)) != 0);
              }
            }
          } else if (onToolCurve(c)) {
            const auto& curve = *m_toolCurves->find(c);
            detail::ToolCurve::Point pt;
            curve.evalAt(segIdx, isStart ? 0.0 : 1.0, isStart ? 0.0 : h0, pt);
            if (m_toolCurves->isBox(c)) {
              const auto* box = curve.box(detail::ToolCurve::kJerk);
              Eigen::Vector3d lo3, hi3;
              const Eigen::Index mc = box->count();
              box->limitsInto(sProbe, lo3.head(mc), hi3.head(mc));
              for (Eigen::Index j = 0; j < mc; ++j) {
                pushFb(3.0 * pt.d2[j], hi3[j] > 0.0 ? ks * hi3[j] : hi3[j], std::isfinite(hi3[j]),
                       lo3[j] < 0.0 ? ks * (-lo3[j]) : -lo3[j], std::isfinite(lo3[j]));
              }
            } else if (curve.jerk()) {
              const value_type lim = ks * curve.jerk()->limitAt(sProbe);
              const value_type d2Norm = pt.d2.norm();
              if (std::isfinite(lim) && lim > 0.0 && d2Norm > 1e-12)
                minRatio = std::min(minRatio, lim / (3.0 * d2Norm));
            }
          }
        }
        if (!std::isfinite(minRatio) || !(minRatio > 0.0)) return infty;
        const value_type spanSum = 2.0 * h0 + h1;
        return 0.95 * spanSum *
               std::pow((2.0 / (3.0 * std::sqrt(3.0 * h0))) * minRatio, 2.0 / 3.0) * invXRef;
      };
      if (!zeroEndA0 && zeroDerivativeEnd(0)) clampedCap0 = computeClampedEndCap(true);
      if (!zeroEndAN && zeroDerivativeEnd(N)) clampedCapN = computeClampedEndCap(false);
      if (!useEpQuintic) {
        if (std::isfinite(clampedCap0) && clampedCap0 > 0.0)
          prob.xUpper[0] = std::min(prob.xUpper[0], clampedCap0);
        if (std::isfinite(clampedCapN) && clampedCapN > 0.0)
          prob.xUpper[n - 1] = std::min(prob.xUpper[n - 1], clampedCapN);
      }
    }

    // 2. Two-sample 2nd-order constraints on segments k = 0 .. N - 1 (Section III-C.2)
    //    with exact 1D lower-envelope pruning per segment, per-segment RetryCache reuse,
    //    and smooth Quad2Norm for ToolAccNorm.
    prob.lattice.n = n;
    prob.lattice.fwdBegin.assign(static_cast<std::size_t>(std::max<Eigen::Index>(n, 1)), 0);
    prob.lattice.bwdBegin.assign(static_cast<std::size_t>(std::max<Eigen::Index>(n, 1)), 0);

    SegmentPruner2 segPruner;
    const bool useSegCache =
        (canReuse && static_cast<Eigen::Index>(m_retryCache.seg2nd.size()) == N);
    const bool saveSegCache = (recordCache || useSegCache);
    Seg2ndCache* segCacheOut = nullptr;
    bool hasDdqJumps = false;
    if (!thirdOrder) {
      if (const auto* pp = dynamic_cast<const PiecewisePolyPath*>(m_path.get())) {
        hasDdqJumps = (pp->derivativeJump(2) > 1e-8);
      }
    }

    auto applyBox1D = [&](Eigen::Index varIdx, value_type coeff, value_type rhs,
                          value_type pos) -> bool {
      if (!std::isfinite(rhs)) {
        if (rhs < 0.0) {
          failPos = pos;
          return false;
        }
        return true;
      }
      if (coeff > 0.0) {
        const value_type bnd = rhs / coeff;
        prob.xUpper[varIdx] = std::min(prob.xUpper[varIdx], bnd);
        if (segCacheOut) segCacheOut->boxUpds.push_back({static_cast<int32_t>(varIdx), false, bnd});
      } else if (coeff < 0.0) {
        if (rhs < 0.0) {
          const value_type bnd = rhs / coeff;
          prob.xLower[varIdx] = std::max(prob.xLower[varIdx], bnd);
          if (segCacheOut)
            segCacheOut->boxUpds.push_back({static_cast<int32_t>(varIdx), true, bnd});
        }
      } else if (rhs < -detail::kRelativeZero * std::max<value_type>(1.0, std::abs(rhs))) {
        failPos = pos;
        return false;
      }
      return true;
    };

    for (Eigen::Index k = 0; k < N; ++k) {
      const value_type h = m_deltas[k];
      const bool isFirst = (k == 0);
      const bool isLast = (k == N - 1);
      const bool interiorSeg = (!isFirst || bsOff0 != 0) && (!isLast || bsOffN != 0);
      const int32_t segIdx = static_cast<int32_t>(bsOff0 + k - 1);
      const std::size_t ukSeg = static_cast<std::size_t>(k);

      if (useSegCache && !segDirty2nd[ukSeg]) {
        const Seg2ndCache& sc = m_retryCache.seg2nd[ukSeg];
        const bool boundsMatch =
            !interiorSeg ||
            (prob.xLower[segIdx] == sc.xLo0 && prob.xUpper[segIdx] == sc.xHi0 &&
             prob.xLower[segIdx + 1] == sc.xLo1 && prob.xUpper[segIdx + 1] == sc.xHi1);
        if (boundsMatch) {
          for (const auto& bu : sc.boxUpds) {
            if (bu.isLower)
              prob.xLower[bu.varIdx] = std::max(prob.xLower[bu.varIdx], bu.bound);
            else
              prob.xUpper[bu.varIdx] = std::min(prob.xUpper[bu.varIdx], bu.bound);
          }
          if (interiorSeg) {
            const std::size_t uSeg = static_cast<std::size_t>(segIdx);
            prob.lattice.fwdBegin[uSeg] = prob.lattice.fwdM.size();
            prob.lattice.bwdBegin[uSeg] = prob.lattice.bwdM.size();
            for (std::size_t r = 0; r < sc.linPAm.size(); ++r) {
              prob.linPIdx.push_back(segIdx);
              prob.linPAm.push_back(sc.linPAm[r]);
              prob.linPAp.push_back(sc.linPAp[r]);
              prob.linPRhsHi.push_back(sc.linPRhsHi[r]);
              prob.linPRhsLo.push_back(sc.linPRhsLo[r]);
              prob.linPInvHi.push_back(sc.linPInvHi[r]);
              prob.linPInvLo.push_back(sc.linPInvLo[r]);
            }
            prob.nLinP += static_cast<Eigen::Index>(sc.linPAm.size());
            for (std::size_t r = 0; r < sc.lin1Am.size(); ++r) {
              prob.lin1Idx.push_back(segIdx);
              prob.lin1Am.push_back(sc.lin1Am[r]);
              prob.lin1Ap.push_back(sc.lin1Ap[r]);
              prob.lin1Rhs.push_back(sc.lin1Rhs[r]);
              prob.lin1Inv.push_back(sc.lin1Inv[r]);
            }
            prob.nLin1 += static_cast<Eigen::Index>(sc.lin1Am.size());
            for (std::size_t r = 0; r < sc.quad2Q0.size(); ++r) {
              prob.quad2Idx.push_back(segIdx);
              prob.quad2Q0.push_back(sc.quad2Q0[r]);
              prob.quad2Q1.push_back(sc.quad2Q1[r]);
              prob.quad2Q2.push_back(sc.quad2Q2[r]);
            }
            prob.nQuad2 += static_cast<Eigen::Index>(sc.quad2Q0.size());
            prob.lattice.fwdM.insert(prob.lattice.fwdM.end(), sc.fwdM.begin(), sc.fwdM.end());
            prob.lattice.fwdC.insert(prob.lattice.fwdC.end(), sc.fwdC.begin(), sc.fwdC.end());
            prob.lattice.bwdM.insert(prob.lattice.bwdM.end(), sc.bwdM.begin(), sc.bwdM.end());
            prob.lattice.bwdC.insert(prob.lattice.bwdC.end(), sc.bwdC.begin(), sc.bwdC.end());
          }
          continue;
        }
      }

      segCacheOut = saveSegCache ? &m_retryCache.seg2nd[ukSeg] : nullptr;
      if (segCacheOut) {
        *segCacheOut = Seg2ndCache{};
        if (interiorSeg) {
          segCacheOut->xLo0 = prob.xLower[segIdx];
          segCacheOut->xHi0 = prob.xUpper[segIdx];
          segCacheOut->xLo1 = prob.xLower[segIdx + 1];
          segCacheOut->xHi1 = prob.xUpper[segIdx + 1];
        }
      }
      const value_type hDiff =
          useBSpline
              ? ((!interiorSeg && isFirst)
                     ? ((2.0 * m_deltas[0] + m_deltas[1]) / 3.0)
                     : ((!interiorSeg && isLast) ? ((2.0 * m_deltas[N - 1] + m_deltas[N - 2]) / 3.0)
                                                 : grevilleDelta(m_deltas, k)))
              : h;
      const value_type inv2h = 0.5 / hDiff;
      const value_type sMid = g[k] + 0.5 * h;
      const value_type sL = g[k] + detail::kOneSidedOffset * h;
      const value_type sR = g[k + 1] - detail::kOneSidedOffset * h;

      segPruner.reset();

      // Helper: discretize one 2nd-order half-space pair (-rhsLo <= Fa*sdd + Fb*b <= rhsHi)
      // at the left (evalAtRight = false, b_k) or right (evalAtRight = true, b_{k+1}) end of
      // segment [g_k, g_{k+1}], folding endpoint segments into box bounds.
      auto add2ndPair = [&](value_type fa, value_type fb, bool evalAtRight, value_type rhsHi,
                            bool hasHi, value_type rhsLo, bool hasLo, value_type pos) -> bool {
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

        const value_type chi = evalAtRight ? 1.0 : 0.0;

        // Static check at rest (b = 0) on endpoint segments (and fold 0->c_1 when !useEpQuintic).
        if (isFirst || isLast) {
          const value_type tol = detail::kRelativeZero;
          if (!interiorSeg) {
            if (fa == 0.0) {
              const Eigen::Index varIdx = isFirst ? 0 : (n - 1);
              if (hasHi && !applyBox1D(varIdx, fb * xRef, rhsHi, pos)) return false;
              if (hasLo && !applyBox1D(varIdx, -fb * xRef, rhsLo, pos)) return false;
              return true;
            }
            const value_type ap = (fa * inv2h + chi * fb) * xRef;
            const value_type am = (-fa * inv2h + (1.0 - chi) * fb) * xRef;
            const value_type coeff = isFirst ? ap : am;
            const Eigen::Index varIdx = isFirst ? 0 : (n - 1);
            if (useEpQuintic) {
              if (hasHi && rhsHi < -tol * std::max<value_type>(1.0, std::abs(rhsHi))) {
                failPos = pos;
                return false;
              }
              if (hasLo && rhsLo < -tol * std::max<value_type>(1.0, std::abs(rhsLo))) {
                failPos = pos;
                return false;
              }
              return true;
            }
            if (hasHi && !applyBox1D(varIdx, coeff, rhsHi, pos)) return false;
            if (hasLo && !applyBox1D(varIdx, -coeff, rhsLo, pos)) return false;
            return true;
          }
          // Free-endpoint clamped B-spline segment: also check rest feasibility (and fold 0 -> c_1
          // if !useEpQuintic) before emitting the interior control-point pair.
          if (useEpQuintic) {
            if (hasHi && rhsHi < -tol * std::max<value_type>(1.0, std::abs(rhsHi))) {
              failPos = pos;
              return false;
            }
            if (hasLo && rhsLo < -tol * std::max<value_type>(1.0, std::abs(rhsLo))) {
              failPos = pos;
              return false;
            }
          } else {
            const value_type inv2h0 = 1.5 / h;  // 0.5 / (h / 3)
            const value_type coeff0 = isFirst ? ((fa * inv2h0 + chi * fb) * xRef)
                                              : ((-fa * inv2h0 + (1.0 - chi) * fb) * xRef);
            const Eigen::Index varIdx = isFirst ? 0 : (n - 1);
            if (hasHi && !applyBox1D(varIdx, coeff0, rhsHi, pos)) return false;
            if (hasLo && !applyBox1D(varIdx, -coeff0, rhsLo, pos)) return false;
          }
        }

        if (fa == 0.0) {
          // Pure b bound on the evaluated endpoint node.
          const Eigen::Index varIdx = evalAtRight ? (segIdx + 1) : segIdx;
          if (hasHi && !applyBox1D(varIdx, fb * xRef, rhsHi, pos)) return false;
          if (hasLo && !applyBox1D(varIdx, -fb * xRef, rhsLo, pos)) return false;
          return true;
        }

        const value_type ap = (fa * inv2h + chi * fb) * xRef;
        const value_type am = (-fa * inv2h + (1.0 - chi) * fb) * xRef;
        segPruner.addPair(am, ap, rhsHi, hasHi, rhsLo, hasLo);
        return true;
      };

      // Helper: add exact smooth 2-sample ToolAccelerationNorm^2 constraint
      // ||p' * (b_{k+1} - b_k)/(2h) + p'' * b_end||^2 <= lim^2.
      auto addToolAccNorm = [&](const Eigen::Vector3d& d1, const Eigen::Vector3d& d2,
                                bool evalAtRight, value_type lim, value_type pos) -> bool {
        if (!std::isfinite(lim)) {
          if (lim < 0.0) {
            failPos = pos;
            return false;
          }
          return true;
        }
        if (!(lim > 0.0)) {
          failPos = pos;
          return false;
        }
        const value_type invLim = 1.0 / lim;
        const Eigen::Vector3d wm =
            ((-inv2h) * d1 + (evalAtRight ? Eigen::Vector3d::Zero() : d2)) * (xRef * invLim);
        const Eigen::Vector3d wp =
            ((inv2h)*d1 + (evalAtRight ? d2 : Eigen::Vector3d::Zero())) * (xRef * invLim);
        if (!interiorSeg) {
          if (isFirst) {
            if (useEpQuintic) return true;
            const value_type nrm = wp.norm();
            if (nrm > 0.0) {
              const value_type bnd = 1.0 / nrm;
              prob.xUpper[0] = std::min(prob.xUpper[0], bnd);
              if (segCacheOut) segCacheOut->boxUpds.push_back({0, false, bnd});
            }
            return true;
          }
          if (isLast) {
            if (useEpQuintic) return true;
            const value_type nrm = wm.norm();
            if (nrm > 0.0) {
              const value_type bnd = 1.0 / nrm;
              prob.xUpper[n - 1] = std::min(prob.xUpper[n - 1], bnd);
              if (segCacheOut)
                segCacheOut->boxUpds.push_back({static_cast<int32_t>(n - 1), false, bnd});
            }
            return true;
          }
        }
        const value_type q0 = wm.squaredNorm();
        const value_type q1 = wm.dot(wp);
        const value_type q2 = wp.squaredNorm();
        if (q0 > 0.0 || q2 > 0.0) {
          prob.quad2Idx.push_back(segIdx);
          prob.quad2Q0.push_back(q0);
          prob.quad2Q1.push_back(q1);
          prob.quad2Q2.push_back(q2);
          ++prob.nQuad2;
          if (segCacheOut) {
            segCacheOut->quad2Q0.push_back(q0);
            segCacheOut->quad2Q1.push_back(q1);
            segCacheOut->quad2Q2.push_back(q2);
          }
        }
        return true;
      };

      for (std::size_t c = 0; c < m_constraints.size(); ++c) {
        const LinearConstraint& lc = *m_constraints[c];
        if (lc.order() != 2) continue;
        const value_type ks0 = limitScale(c, k), ks1 = limitScale(c, k + 1);
        const value_type kappa = std::min(ks0, ks1) * modelTight;

        if (detail::exactCast<constraint::JointVelocity>(lc)) continue;

        if (const auto* acc = detail::exactCast<constraint::JointAcceleration>(lc)) {
          acc->limitsInto(sMid, tLo, tHi);
          const bool posDep = lc.isPositionDependent();
          Vector sLo, sHi;
          if (posDep) {
            sLo.resize(dof);
            sHi.resize(dof);
          }
          for (int side = 0; side < 2; ++side) {
            const Eigen::Index node = k + side;
            const std::size_t uNode = static_cast<std::size_t>(node);
            const Vector& dq = m_dq[uNode];
            Vector ddqSide;
            if (hasDdqJumps) ddqSide = m_path->evalSingle(side == 0 ? sL : sR, 2);
            const Vector& ddq = hasDdqJumps ? ddqSide : m_ddq[uNode];
            if (posDep) {
              acc->limitsInto(side == 0 ? sL : sR, sLo, sHi);
              sLo = sLo.cwiseMax(tLo);
              sHi = sHi.cwiseMin(tHi);
            }
            const Vector& useLo = posDep ? sLo : tLo;
            const Vector& useHi = posDep ? sHi : tHi;
            for (Eigen::Index j = 0; j < dof; ++j) {
              const value_type rHi = useHi[j] > 0.0 ? kappa * useHi[j] : useHi[j];
              const value_type rLo = useLo[j] < 0.0 ? kappa * (-useLo[j]) : -useLo[j];
              if (!add2ndPair(dq[j], ddq[j], side != 0, rHi, std::isfinite(useHi[j]), rLo,
                              std::isfinite(useLo[j]), g[node]))
                return ReturnCode::ERR_FAIL_CONTROLLABLE;
            }
          }
          continue;
        }

        if (m_torqueCurve && m_torqueCurve->ready() && m_torqueCurve->constraintId() == c) {
          const auto loc0 = m_torqueCurve->locate(k, 0.0);
          const auto loc1 = m_torqueCurve->locate(k, h);
          for (std::size_t blk = 0; blk < m_torqueCurve->numBlocks(); ++blk) {
            detail::TorqueCurve::Coefficients c0, c1;
            m_torqueCurve->evalBlock(loc0, blk, &c0, nullptr);
            m_torqueCurve->evalBlock(loc1, blk, &c1, nullptr);
            const auto& lim = m_torqueCurve->limits(k, blk);
            const Eigen::Index nb = m_torqueCurve->blockCount(blk);
            for (Eigen::Index j = 0; j < nb; ++j) {
              const bool hasHi = (lim.hiMask & (1u << j)) != 0;
              const bool hasLo = (lim.loMask & (1u << j)) != 0;
              if (!hasHi && !hasLo) continue;
              const value_type rHi0 = hasHi ? scaledHeadroom(kappa, lim.upper[j], c0.c[j]) : infty;
              const value_type rLo0 =
                  hasLo ? scaledHeadroom(kappa, -lim.lower[j], -c0.c[j]) : infty;
              if (!add2ndPair(c0.a[j], c0.b[j], false, rHi0, hasHi, rLo0, hasLo, g[k]))
                return ReturnCode::ERR_FAIL_CONTROLLABLE;
              const value_type rHi1 = hasHi ? scaledHeadroom(kappa, lim.upper[j], c1.c[j]) : infty;
              const value_type rLo1 =
                  hasLo ? scaledHeadroom(kappa, -lim.lower[j], -c1.c[j]) : infty;
              if (!add2ndPair(c1.a[j], c1.b[j], true, rHi1, hasHi, rLo1, hasLo, g[k + 1]))
                return ReturnCode::ERR_FAIL_CONTROLLABLE;
            }
          }
          continue;
        }

        if (m_toolCurves && m_toolCurves->find(c)) {
          if (m_toolCurves->quantity(c) != detail::ToolCurve::kAcceleration) continue;
          const auto& curve = *m_toolCurves->find(c);
          detail::ToolCurve::Point pt0, pt1;
          curve.evalAt(k, 0.0, 0.0, pt0);
          curve.evalAt(k, 1.0, h, pt1);
          if (m_toolCurves->isBox(c)) {
            const auto* box = curve.box(detail::ToolCurve::kAcceleration);
            Eigen::Vector3d lo3, hi3, loL, hiL, loR, hiR;
            const Eigen::Index mc = box->count();
            box->limitsInto(sMid, lo3.head(mc), hi3.head(mc));
            const bool posDep = lc.isPositionDependent();
            if (posDep) {
              box->limitsInto(sL, loL.head(mc), hiL.head(mc));
              box->limitsInto(sR, loR.head(mc), hiR.head(mc));
              loL.head(mc) = loL.head(mc).cwiseMax(lo3.head(mc));
              hiL.head(mc) = hiL.head(mc).cwiseMin(hi3.head(mc));
              loR.head(mc) = loR.head(mc).cwiseMax(lo3.head(mc));
              hiR.head(mc) = hiR.head(mc).cwiseMin(hi3.head(mc));
            }
            const Eigen::Vector3d& uLoL = posDep ? loL : lo3;
            const Eigen::Vector3d& uHiL = posDep ? hiL : hi3;
            const Eigen::Vector3d& uLoR = posDep ? loR : lo3;
            const Eigen::Vector3d& uHiR = posDep ? hiR : hi3;
            for (Eigen::Index j = 0; j < mc; ++j) {
              const value_type rHiL = uHiL[j] > 0.0 ? kappa * uHiL[j] : uHiL[j];
              const value_type rLoL = uLoL[j] < 0.0 ? kappa * (-uLoL[j]) : -uLoL[j];
              const value_type rHiR = uHiR[j] > 0.0 ? kappa * uHiR[j] : uHiR[j];
              const value_type rLoR = uLoR[j] < 0.0 ? kappa * (-uLoR[j]) : -uLoR[j];
              if (!add2ndPair(pt0.d1[j], pt0.d2[j], false, rHiL, std::isfinite(uHiL[j]), rLoL,
                              std::isfinite(uLoL[j]), g[k]) ||
                  !add2ndPair(pt1.d1[j], pt1.d2[j], true, rHiR, std::isfinite(uHiR[j]), rLoR,
                              std::isfinite(uLoR[j]), g[k + 1]))
                return ReturnCode::ERR_FAIL_CONTROLLABLE;
            }
          } else if (curve.acceleration()) {
            const value_type limMid = curve.acceleration()->limitAt(sMid);
            const value_type limL =
                kappa * (lc.isPositionDependent()
                             ? std::min(limMid, curve.acceleration()->limitAt(sL))
                             : limMid);
            const value_type limR =
                kappa * (lc.isPositionDependent()
                             ? std::min(limMid, curve.acceleration()->limitAt(sR))
                             : limMid);
            if (!addToolAccNorm(pt0.d1, pt0.d2, false, limL, g[k]) ||
                !addToolAccNorm(pt1.d1, pt1.d2, true, limR, g[k + 1]))
              return ReturnCode::ERR_FAIL_CONTROLLABLE;
          }
          continue;
        }

        // General non-curve 2nd-order constraints from m_params (strict mode torque/tool, custom).
        for (const ConstraintParams& p : m_params) {
          if (p.cid != c) continue;
          if (p.hasUbounds) {
            for (int side = 0; side < 2; ++side) {
              const Eigen::Index node = k + side;
              const std::size_t uNode = static_cast<std::size_t>(node);
              const value_type kn = limitScale(c, node) * modelTight;
              const value_type uHi = kn * p.ubound[uNode][1];
              const value_type uLo = kn * p.ubound[uNode][0];
              if (!add2ndPair(1.0, 0.0, side != 0, uHi,
                              uHi<kUBoundInactive, -uLo, uLo> - kUBoundInactive, g[node]))
                return ReturnCode::ERR_FAIL_CONTROLLABLE;
            }
          }
          if (!p.hasLinear()) continue;
          const Eigen::Index nr = p.G.rows();
          // If position-dependent ComponentwiseConstraint steps at k or k+1, evaluate exact
          // segment-interior limits at sMid so we don't bleed the tighter side across a step.
          Vector midG;
          const bool useMidG = lc.isPositionDependent() &&
                               (m_limitSteps->stepsAt(k) || m_limitSteps->stepsAt(k + 1));
          if (useMidG) {
            if (const auto* box = dynamic_cast<const constraint::ComponentwiseConstraint*>(&lc)) {
              const Eigen::Index mc = box->count();
              if (nr == 2 * mc) {
                Vector bLo(mc), bHi(mc);
                box->limitsInto(sMid, bLo, bHi);
                midG.resize(nr);
                midG << bHi, -bLo;
              }
            }
          }
          for (int side = 0; side < 2; ++side) {
            const Eigen::Index node = k + side;
            const value_type kn = useMidG ? kappa : (limitScale(c, node) * modelTight);
            const value_type* fa = p.Fa.col(node).data();
            const value_type* fb = p.Fb.col(node).data();
            const value_type* fc = p.hasStaticFc() ? p.Fc.col(node).data() : nullptr;
            const value_type* gv = (midG.size() == nr) ? midG.data() : p.G.col(node).data();
            bool splitPaired = false, adjPaired = false;
            detectPairedColumn(fa, fb, nr, splitPaired, adjPaired);
            if (splitPaired || adjPaired) {
              const Eigen::Index half = nr / 2;
              for (Eigen::Index r = 0; r < half; ++r) {
                const Eigen::Index r1 = splitPaired ? r : (2 * r);
                const Eigen::Index r2 = splitPaired ? (r + half) : (2 * r + 1);
                const value_type rHi = scaledHeadroom(kn, gv[r1], fc ? fc[r1] : 0.0);
                const value_type rLo = scaledHeadroom(kn, gv[r2], fc ? fc[r2] : 0.0);
                if (!add2ndPair(fa[r1], fb[r1], side != 0, rHi, true, rLo, true, g[node]))
                  return ReturnCode::ERR_FAIL_CONTROLLABLE;
              }
            } else {
              for (Eigen::Index r = 0; r < nr; ++r) {
                const value_type rhs = scaledHeadroom(kn, gv[r], fc ? fc[r] : 0.0);
                if (!add2ndPair(fa[r], fb[r], side != 0, rhs, true, infty, false, g[node]))
                  return ReturnCode::ERR_FAIL_CONTROLLABLE;
              }
            }
          }
        }
      }

      if (interiorSeg) {
        const std::size_t uSeg = static_cast<std::size_t>(segIdx);
        prob.lattice.fwdBegin[uSeg] = prob.lattice.fwdM.size();
        prob.lattice.bwdBegin[uSeg] = prob.lattice.bwdM.size();
        segPruner.pruneAndEmit(
            prob.xLower[segIdx], prob.xUpper[segIdx], prob.xLower[segIdx + 1],
            prob.xUpper[segIdx + 1],
            [&](value_type am, value_type ap, value_type rhsHi, value_type rhsLo) {
              const value_type mag = std::abs(am) + std::abs(ap);
              const value_type invHi =
                  1.0 / (rhsHi > 0.0 ? rhsHi : std::max<value_type>({std::abs(rhsHi), mag, 1e-12}));
              const value_type invLo =
                  1.0 / (rhsLo > 0.0 ? rhsLo : std::max<value_type>({std::abs(rhsLo), mag, 1e-12}));
              prob.linPIdx.push_back(segIdx);
              prob.linPAm.push_back(am);
              prob.linPAp.push_back(ap);
              prob.linPRhsHi.push_back(rhsHi);
              prob.linPRhsLo.push_back(rhsLo);
              prob.linPInvHi.push_back(invHi);
              prob.linPInvLo.push_back(invLo);
              ++prob.nLinP;
              if (segCacheOut) {
                segCacheOut->linPAm.push_back(am);
                segCacheOut->linPAp.push_back(ap);
                segCacheOut->linPRhsHi.push_back(rhsHi);
                segCacheOut->linPRhsLo.push_back(rhsLo);
                segCacheOut->linPInvHi.push_back(invHi);
                segCacheOut->linPInvLo.push_back(invLo);
              }
            },
            [&](value_type am, value_type ap, value_type rhs) {
              const value_type mag = std::abs(am) + std::abs(ap);
              const value_type inv =
                  1.0 / (rhs > 0.0 ? rhs : std::max<value_type>({std::abs(rhs), mag, 1e-12}));
              prob.lin1Idx.push_back(segIdx);
              prob.lin1Am.push_back(am);
              prob.lin1Ap.push_back(ap);
              prob.lin1Rhs.push_back(rhs);
              prob.lin1Inv.push_back(inv);
              ++prob.nLin1;
              if (segCacheOut) {
                segCacheOut->lin1Am.push_back(am);
                segCacheOut->lin1Ap.push_back(ap);
                segCacheOut->lin1Rhs.push_back(rhs);
                segCacheOut->lin1Inv.push_back(inv);
              }
            },
            [&](value_type m, value_type cVal) {
              prob.lattice.fwdM.push_back(m);
              prob.lattice.fwdC.push_back(cVal);
              if (segCacheOut) {
                segCacheOut->fwdM.push_back(m);
                segCacheOut->fwdC.push_back(cVal);
              }
            },
            [&](value_type m, value_type cVal) {
              prob.lattice.bwdM.push_back(m);
              prob.lattice.bwdC.push_back(cVal);
              if (segCacheOut) {
                segCacheOut->bwdM.push_back(m);
                segCacheOut->bwdC.push_back(cVal);
              }
            });
      }
    }
    if (useSegCache) {
      for (std::size_t c = 0; c < m_constraints.size(); ++c) {
        if (m_constraints[c]->order() != 2) continue;
        for (Eigen::Index k = 0; k <= N; ++k) m_retryCache.segLimitScale[c][k] = limitScale(c, k);
      }
    }

    // In B-spline mode, add exact 3-sample knot 2nd-order rows at limit-step knots so 0.5*B'(g_k)
    // respects the tighter side immediately without smearing across step discontinuities.
    if (useBSpline && m_limitSteps) {
      auto pushStepLin3 = [&](Eigen::Index varIdx, value_type am, value_type a0, value_type ap,
                              value_type rhs, value_type pos) -> bool {
        if (!std::isfinite(rhs)) {
          if (rhs < 0.0) {
            failPos = pos;
            return false;
          }
          return true;
        }
        const value_type amS = (varIdx > 0) ? am : 0.0;
        const value_type apS = (varIdx + 1 < n) ? ap : 0.0;
        const value_type mag = std::abs(amS) + std::abs(a0) + std::abs(apS);
        if (!(mag > 0.0)) {
          if (rhs < -detail::kRelativeZero * std::max<value_type>(1.0, std::abs(rhs))) {
            failPos = pos;
            return false;
          }
          return true;
        }
        const value_type inv =
            1.0 / (rhs > 0.0 ? rhs : std::max<value_type>({std::abs(rhs), mag, 1e-12}));
        prob.lin3Idx.push_back(static_cast<int32_t>(varIdx));
        prob.lin3Am.push_back(amS);
        prob.lin3A0.push_back(a0);
        prob.lin3Ap.push_back(apS);
        prob.lin3Rhs.push_back(rhs);
        prob.lin3Inv.push_back(inv);
        ++prob.nLin3;
        return true;
      };
      for (Eigen::Index k = 1; k < N; ++k) {
        if (!m_limitSteps->stepsAt(k)) continue;
        const Eigen::Index varIdx = bsOff0 + (k - 1);
        const BSplineKnotWeights bw = bsplineKnotWeights(m_deltas, k, bsOff0 != 0, bsOffN != 0);
        const value_type sL = g[k] - detail::kOneSidedOffset * m_deltas[k - 1];
        const value_type sR = g[k] + detail::kOneSidedOffset * m_deltas[k];
        auto emitKnot2nd = [&](value_type fa, value_type fb, value_type rHi, bool hasHi,
                               value_type rLo, bool hasLo) -> bool {
          const value_type am = (0.5 * fa * bw.dM + fb * bw.wM) * xRef;
          const value_type a0 = (0.5 * fa * bw.d0 + fb * bw.w0) * xRef;
          const value_type ap = (0.5 * fa * bw.dP + fb * bw.wP) * xRef;
          if (hasHi && !pushStepLin3(varIdx, am, a0, ap, rHi, g[k])) return false;
          if (hasLo && !pushStepLin3(varIdx, -am, -a0, -ap, rLo, g[k])) return false;
          return true;
        };
        for (std::size_t c = 0; c < m_constraints.size(); ++c) {
          const LinearConstraint& lc = *m_constraints[c];
          if (lc.order() != 2 || isPureXBound(c)) continue;
          const value_type kL = std::min(limitScale(c, k - 1), limitScale(c, k)) * modelTight;
          const value_type kR = std::min(limitScale(c, k), limitScale(c, k + 1)) * modelTight;
          if (const auto* acc = detail::exactCast<constraint::JointAcceleration>(lc)) {
            const Vector& dq = m_dq[static_cast<std::size_t>(k)];
            const Vector& ddq = m_ddq[static_cast<std::size_t>(k)];
            for (int side = 0; side < 2; ++side) {
              const value_type kp = (side == 0) ? kL : kR;
              acc->limitsInto(side == 0 ? sL : sR, tLo, tHi);
              for (Eigen::Index j = 0; j < dof; ++j) {
                const value_type rHi = tHi[j] > 0.0 ? kp * tHi[j] : tHi[j];
                const value_type rLo = tLo[j] < 0.0 ? kp * (-tLo[j]) : -tLo[j];
                if (!emitKnot2nd(dq[j], ddq[j], rHi, std::isfinite(tHi[j]), rLo,
                                 std::isfinite(tLo[j])))
                  return ReturnCode::ERR_FAIL_CONTROLLABLE;
              }
            }
          } else if (m_torqueCurve && m_torqueCurve->ready() &&
                     m_torqueCurve->constraintId() == c) {
            for (int side = 0; side < 2; ++side) {
              const Eigen::Index seg = (side == 0) ? (k - 1) : k;
              const value_type u = (side == 0) ? m_deltas[k - 1] : 0.0;
              const value_type kp = (side == 0) ? kL : kR;
              const auto loc = m_torqueCurve->locate(seg, u);
              for (std::size_t blk = 0; blk < m_torqueCurve->numBlocks(); ++blk) {
                detail::TorqueCurve::Coefficients coef;
                m_torqueCurve->evalBlock(loc, blk, &coef, nullptr);
                const auto& lim = m_torqueCurve->limits(seg, blk);
                const Eigen::Index nb = m_torqueCurve->blockCount(blk);
                for (Eigen::Index j = 0; j < nb; ++j) {
                  const bool hasHi = (lim.hiMask & (1u << j)) != 0;
                  const bool hasLo = (lim.loMask & (1u << j)) != 0;
                  if (!hasHi && !hasLo) continue;
                  const value_type rHi =
                      hasHi ? scaledHeadroom(kp, lim.upper[j], coef.c[j]) : infty;
                  const value_type rLo =
                      hasLo ? scaledHeadroom(kp, -lim.lower[j], -coef.c[j]) : infty;
                  if (!emitKnot2nd(coef.a[j], coef.b[j], rHi, hasHi, rLo, hasLo))
                    return ReturnCode::ERR_FAIL_CONTROLLABLE;
                }
              }
            }
          } else if (m_toolCurves && m_toolCurves->find(c) &&
                     m_toolCurves->quantity(c) == detail::ToolCurve::kAcceleration &&
                     m_toolCurves->isBox(c)) {
            const auto& curve = *m_toolCurves->find(c);
            detail::ToolCurve::Point pt;
            curve.evalAt(k, 0.0, 0.0, pt);
            const auto* box = curve.box(detail::ToolCurve::kAcceleration);
            Eigen::Vector3d lo3, hi3;
            const Eigen::Index mc = box->count();
            for (int side = 0; side < 2; ++side) {
              const value_type kp = (side == 0) ? kL : kR;
              box->limitsInto(side == 0 ? sL : sR, lo3.head(mc), hi3.head(mc));
              for (Eigen::Index j = 0; j < mc; ++j) {
                const value_type rHi = hi3[j] > 0.0 ? kp * hi3[j] : hi3[j];
                const value_type rLo = lo3[j] < 0.0 ? kp * (-lo3[j]) : -lo3[j];
                if (!emitKnot2nd(pt.d1[j], pt.d2[j], rHi, std::isfinite(hi3[j]), rLo,
                                 std::isfinite(lo3[j])))
                  return ReturnCode::ERR_FAIL_CONTROLLABLE;
              }
            }
          } else {
            const value_type kp = std::min(kL, kR);
            for (const ConstraintParams& p : m_params) {
              if (p.cid != c || !p.hasLinear()) continue;
              const Eigen::Index nr = p.G.rows();
              const value_type* fa = p.Fa.col(k).data();
              const value_type* fb = p.Fb.col(k).data();
              const value_type* fc = p.hasStaticFc() ? p.Fc.col(k).data() : nullptr;
              const value_type* gv = p.G.col(k).data();
              for (Eigen::Index r = 0; r < nr; ++r) {
                const value_type rhs = scaledHeadroom(kp, gv[r], fc ? fc[r] : 0.0);
                if (!emitKnot2nd(fa[r], fb[r], rhs, true, infty, false))
                  return ReturnCode::ERR_FAIL_CONTROLLABLE;
              }
            }
          }
        }
      }
    }
    if (n >= 1) {
      prob.lattice.fwdBegin[static_cast<std::size_t>(n - 1)] = prob.lattice.fwdM.size();
      prob.lattice.bwdBegin[static_cast<std::size_t>(n - 1)] = prob.lattice.bwdM.size();
    }

    // Re-verify box feasibility after folding endpoint 2nd-order bounds.
    for (Eigen::Index i = 0; i < n; ++i) {
      if (prob.xLower[i] > prob.xUpper[i] * (1.0 + detail::kRelTol) + detail::kAbsTol) {
        const Eigen::Index gk = std::clamp<Eigen::Index>(i - bsOff0 + 1, 0, N);
        failPos = g[gk];
        m_messages << "Infeasible second-order constraint at s = " << g[gk] << ".\n";
        return ReturnCode::ERR_FAIL_CONTROLLABLE;
      }
      if (!(prob.xUpper[i] > 0.0)) {
        const Eigen::Index gk = std::clamp<Eigen::Index>(i - bsOff0 + 1, 0, N);
        failPos = g[gk];
        m_messages << "The constraints leave no positive path velocity at s = " << g[gk]
                   << " (check for a zero limit on a moving joint).\n";
        return ReturnCode::ERR_FAIL_CONTROLLABLE;
      }
    }

    // Set lattice upper caps B (with Appendix B-C s^{4/3} envelope cap and clamped-end cap).
    prob.lattice.B = prob.xUpper;
    if (std::isfinite(endCapStart)) {
      if (bsOff0) {
        prob.lattice.B[0] = std::min(prob.lattice.B[0], 0.40 * endCapStart);
        prob.lattice.B[1] = std::min(prob.lattice.B[1], 0.83 * endCapStart);
      } else {
        prob.lattice.B[0] = std::min(prob.lattice.B[0], 0.83 * endCapStart);
      }
    }
    if (std::isfinite(endCapEnd)) {
      if (bsOffN) {
        prob.lattice.B[n - 1] = std::min(prob.lattice.B[n - 1], 0.40 * endCapEnd);
        prob.lattice.B[n - 2] = std::min(prob.lattice.B[n - 2], 0.83 * endCapEnd);
      } else {
        prob.lattice.B[n - 1] = std::min(prob.lattice.B[n - 1], 0.83 * endCapEnd);
      }
    }
    if (std::isfinite(clampedCap0) && clampedCap0 > 0.0)
      prob.lattice.B[0] = std::min(prob.lattice.B[0], clampedCap0);
    if (std::isfinite(clampedCapN) && clampedCapN > 0.0)
      prob.lattice.B[n - 1] = std::min(prob.lattice.B[n - 1], clampedCapN);
    if (recordCache) {
      m_retryCache.w = prob.w;
      m_retryCache.xLower = prob.xLower;
      m_retryCache.xUpper = prob.xUpper;
      m_retryCache.linPIdx = prob.linPIdx;
      m_retryCache.linPAm = prob.linPAm;
      m_retryCache.linPAp = prob.linPAp;
      m_retryCache.linPRhsHi = prob.linPRhsHi;
      m_retryCache.linPRhsLo = prob.linPRhsLo;
      m_retryCache.linPInvHi = prob.linPInvHi;
      m_retryCache.linPInvLo = prob.linPInvLo;
      m_retryCache.lin1Idx = prob.lin1Idx;
      m_retryCache.lin1Am = prob.lin1Am;
      m_retryCache.lin1Ap = prob.lin1Ap;
      m_retryCache.lin1Rhs = prob.lin1Rhs;
      m_retryCache.lin1Inv = prob.lin1Inv;
      m_retryCache.lin3Idx = prob.lin3Idx;
      m_retryCache.lin3Am = prob.lin3Am;
      m_retryCache.lin3A0 = prob.lin3A0;
      m_retryCache.lin3Ap = prob.lin3Ap;
      m_retryCache.lin3Rhs = prob.lin3Rhs;
      m_retryCache.lin3Inv = prob.lin3Inv;
      m_retryCache.quad2Idx = prob.quad2Idx;
      m_retryCache.quad2Q0 = prob.quad2Q0;
      m_retryCache.quad2Q1 = prob.quad2Q1;
      m_retryCache.quad2Q2 = prob.quad2Q2;
      m_retryCache.lattice2nd = prob.lattice;
    }
  }  // end Phase 1 (box + 2nd-order)

  // 3. Three-sample 3rd-order constraints at interior knots k = 1 .. N - 1.
  if (thirdOrder && canReuse && m_retryCache.canScale3rd) {
    prob.nlPIdx = m_retryCache.nlPIdx;
    prob.nlPCm = m_retryCache.nlPCm;
    prob.nlPC0 = m_retryCache.nlPC0;
    prob.nlPCp = m_retryCache.nlPCp;
    prob.nlPE = m_retryCache.nlPE;
    prob.nlPRhsHi = m_retryCache.nlPRhsHi;
    prob.nlPRhsLo = m_retryCache.nlPRhsLo;
    prob.nlPInvHi = m_retryCache.nlPInvHi;
    prob.nlPInvLo = m_retryCache.nlPInvLo;
    prob.nNlP = static_cast<Eigen::Index>(prob.nlPIdx.size());

    prob.nl1Idx = m_retryCache.nl1Idx;
    prob.nl1Cm = m_retryCache.nl1Cm;
    prob.nl1C0 = m_retryCache.nl1C0;
    prob.nl1Cp = m_retryCache.nl1Cp;
    prob.nl1E = m_retryCache.nl1E;
    prob.nl1Rhs = m_retryCache.nl1Rhs;
    prob.nl1Inv = m_retryCache.nl1Inv;
    prob.nl1Sign = m_retryCache.nl1Sign;
    prob.nNl1 = static_cast<Eigen::Index>(prob.nl1Idx.size());

    prob.quad3Idx = m_retryCache.quad3Idx;
    prob.quad3Qmm = m_retryCache.quad3Qmm;
    prob.quad3Q00 = m_retryCache.quad3Q00;
    prob.quad3Qpp = m_retryCache.quad3Qpp;
    prob.quad3Qm0 = m_retryCache.quad3Qm0;
    prob.quad3Qmp = m_retryCache.quad3Qmp;
    prob.quad3Q0p = m_retryCache.quad3Q0p;
    prob.nQuad3 = static_cast<Eigen::Index>(prob.quad3Idx.size());

    prob.lattice.axes = m_retryCache.latticeAxes;

    auto scaleRatio = [&](const RowScaleTag& tag) -> value_type {
      const std::size_t c = tag.cid;
      if (!cidDirty[c]) return 1.0;
      const Vector& baseS = m_retryCache.baseLimitScale[c];
      const value_type sOld = std::min({baseS[tag.k0], baseS[tag.k1], baseS[tag.k2]});
      const value_type sNew =
          std::min({limitScale(c, tag.k0), limitScale(c, tag.k1), limitScale(c, tag.k2)});
      return (sOld > 0.0 && sNew != sOld) ? (sNew / sOld) : 1.0;
    };

    for (std::size_t r = 0; r < m_retryCache.nlPTags.size(); ++r) {
      const value_type ratio = scaleRatio(m_retryCache.nlPTags[r]);
      if (ratio == 1.0) continue;
      if (prob.nlPRhsHi[r] > 0.0) {
        prob.nlPRhsHi[r] *= ratio;
        prob.nlPInvHi[r] /= ratio;
      }
      if (prob.nlPRhsLo[r] > 0.0) {
        prob.nlPRhsLo[r] *= ratio;
        prob.nlPInvLo[r] /= ratio;
      }
    }
    for (std::size_t r = 0; r < m_retryCache.nl1Tags.size(); ++r) {
      const value_type ratio = scaleRatio(m_retryCache.nl1Tags[r]);
      if (ratio == 1.0) continue;
      if (prob.nl1Rhs[r] > 0.0) {
        prob.nl1Rhs[r] *= ratio;
        prob.nl1Inv[r] /= ratio;
      }
    }
    for (std::size_t r = 0; r < m_retryCache.quad3Tags.size(); ++r) {
      const value_type ratio = scaleRatio(m_retryCache.quad3Tags[r]);
      if (ratio == 1.0) continue;
      const value_type invR2 = 1.0 / (ratio * ratio);
      prob.quad3Qmm[r] *= invR2;
      prob.quad3Q00[r] *= invR2;
      prob.quad3Qpp[r] *= invR2;
      prob.quad3Qm0[r] *= invR2;
      prob.quad3Qmp[r] *= invR2;
      prob.quad3Q0p[r] *= invR2;
    }
  } else if (thirdOrder) {
    // Check static JointJerk validity (lo <= hi, non-zero jerk on moving joints).
    if (!m_jointJerkConstraints.empty()) {
      Vector lo(dof), hi(dof);
      for (std::size_t c : m_jointJerkConstraints) {
        const auto& jc = static_cast<const constraint::JointJerk&>(*m_constraints[c]);
        for (Eigen::Index k = 0; k < N; ++k) {
          jc.limitsInto(g[k] + 0.5 * m_deltas[k], lo, hi);
          if ((lo.array() > hi.array()).any()) {
            failPos = g[k];
            m_messages << "CertTOPP: infeasible joint jerk limits.\n";
            return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
          }
          for (Eigen::Index j = 0; j < dof; ++j)
            if (lo[j] == 0.0 && hi[j] == 0.0 &&
                (m_dq[static_cast<std::size_t>(k)][j] != 0.0 ||
                 m_dq[static_cast<std::size_t>(k + 1)][j] != 0.0)) {
              failPos = g[k];
              m_messages << "Joint " << j << " moves but its jerk limit is zero.\n";
              return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
            }
        }
      }

      // Initialize lattice axis structures for regular N-side JointJerk constraints.
      prob.lattice.axes.resize(static_cast<std::size_t>(dof));
      for (Eigen::Index p = 0; p < dof; ++p) {
        auto& ax = prob.lattice.axes[static_cast<std::size_t>(p)];
        ax.isReg.assign(static_cast<std::size_t>(n), 0);
        ax.cm.assign(static_cast<std::size_t>(n), 0.0);
        ax.c0.assign(static_cast<std::size_t>(n), 0.0);
        ax.cp.assign(static_cast<std::size_t>(n), 0.0);
        ax.J.assign(static_cast<std::size_t>(n), 0.0);
        ax.dqAbs.resize(static_cast<std::size_t>(n + 2));
        for (Eigen::Index idx = 0; idx < n + 2; ++idx) {
          const Eigen::Index gk = std::clamp<Eigen::Index>(idx - bsOff0, 0, N);
          ax.dqAbs[static_cast<std::size_t>(idx)] = std::abs(m_dq[static_cast<std::size_t>(gk)][p]);
        }
      }
    }

    auto pushNlPair = [&](int32_t i, value_type cm, value_type c0, value_type cp, value_type e,
                          value_type rHi, bool hasHi, value_type rLo, bool hasLo, value_type pos,
                          const RowScaleTag& tag) -> bool {
      if (hasHi && !std::isfinite(rHi)) {
        if (rHi < 0.0) {
          failPos = pos;
          return false;
        }
        hasHi = false;
      }
      if (hasLo && !std::isfinite(rLo)) {
        if (rLo < 0.0) {
          failPos = pos;
          return false;
        }
        hasLo = false;
      }
      if (!hasHi && !hasLo) return true;
      const value_type cmStore = (i > 0) ? cm : 0.0;
      const value_type cpStore = (i + 1 < n) ? cp : 0.0;
      const value_type mag = std::abs(cmStore) + std::abs(c0) + std::abs(cpStore) + std::abs(e);
      if (!(mag > 0.0)) {
        if ((hasHi && rHi < -detail::kRelativeZero) || (hasLo && rLo < -detail::kRelativeZero)) {
          failPos = pos;
          return false;
        }
        return true;
      }
      if (hasHi && hasLo) {
        const value_type invHi =
            1.0 / (rHi > 0.0 ? rHi : std::max<value_type>({std::abs(rHi), mag, 1e-12}));
        const value_type invLo =
            1.0 / (rLo > 0.0 ? rLo : std::max<value_type>({std::abs(rLo), mag, 1e-12}));
        prob.nlPIdx.push_back(i);
        prob.nlPCm.push_back(cmStore);
        prob.nlPC0.push_back(c0);
        prob.nlPCp.push_back(cpStore);
        prob.nlPE.push_back(e);
        prob.nlPRhsHi.push_back(rHi);
        prob.nlPRhsLo.push_back(rLo);
        prob.nlPInvHi.push_back(invHi);
        prob.nlPInvLo.push_back(invLo);
        if (recordCache && canScale3rd) m_retryCache.nlPTags.push_back(tag);
        ++prob.nNlP;
      } else {
        const bool isHi = hasHi;
        const value_type rhs = isHi ? rHi : rLo;
        const value_type inv =
            1.0 / (rhs > 0.0 ? rhs : std::max<value_type>({std::abs(rhs), mag, 1e-12}));
        prob.nl1Idx.push_back(i);
        prob.nl1Cm.push_back(cmStore);
        prob.nl1C0.push_back(c0);
        prob.nl1Cp.push_back(cpStore);
        prob.nl1E.push_back(e);
        prob.nl1Rhs.push_back(rhs);
        prob.nl1Inv.push_back(inv);
        prob.nl1Sign.push_back(isHi ? 1.0 : -1.0);
        if (recordCache && canScale3rd) m_retryCache.nl1Tags.push_back(tag);
        ++prob.nNl1;
      }
      return true;
    };

    Vector jLoL(dof), jHiL(dof), jLoR(dof), jHiR(dof);
    for (Eigen::Index k = 1; k < N; ++k) {
      const Eigen::Index km = k - 1;
      const Eigen::Index varIdx = bsOff0 + km;
      const std::size_t uk = static_cast<std::size_t>(k);
      const std::size_t ukm = static_cast<std::size_t>(km);
      const std::size_t uVar = static_cast<std::size_t>(varIdx);
      const int32_t i32 = static_cast<int32_t>(varIdx);
      const value_type hm = m_deltas[km], hp = m_deltas[k];
      const value_type Dm = hm * (hm + hp);
      const value_type D0 = hm * hp;
      const value_type Dp = hp * (hm + hp);
      const BSplineKnotWeights bw = useBSpline
                                        ? bsplineKnotWeights(m_deltas, k, bsOff0 != 0, bsOffN != 0)
                                        : BSplineKnotWeights{};

      auto make3rd = [&](value_type Fa, value_type Fb, value_type Fc, value_type& cm,
                         value_type& c0, value_type& cp) {
        if (useBSpline) {
          cm = (0.5 * Fa * bw.eM + 0.5 * Fb * bw.dM + Fc * bw.wM) * xRef32;
          c0 = (0.5 * Fa * bw.e0 + 0.5 * Fb * bw.d0 + Fc * bw.w0) * xRef32;
          cp = (0.5 * Fa * bw.eP + 0.5 * Fb * bw.dP + Fc * bw.wP) * xRef32;
        } else {
          cm = ((Fa - 0.5 * Fb * hp) / Dm) * xRef32;
          c0 = ((-Fa + 0.5 * Fb * (hp - hm)) / D0 + Fc) * xRef32;
          cp = ((Fa + 0.5 * Fb * hm) / Dp) * xRef32;
        }
      };

      const value_type sL = g[k] - detail::kOneSidedOffset * hm;
      const value_type sR = g[k] + detail::kOneSidedOffset * hp;
      // Appendix B-C boundary margin at the first/last interior knot where b ~ s^{4/3}
      // creates ~9.6% velocity-ratio overshoot between sqrt(c_2) and h_1/T_1 in QuinticSpline.
      const value_type epJerkMargin = (useBSpline && limitsEnforced() &&
                                       ((k == 1 && bsOff0 != 0) || (k == N - 1 && bsOffN != 0)))
                                          ? 0.91
                                          : 1.0;

      // 3a. JointJerk (with exact sign-normalized sigma and regular N-side lattice recording).
      if (!m_jointJerkConstraints.empty()) {
        jLoL.setConstant(-infty);
        jHiL.setConstant(infty);
        jLoR.setConstant(-infty);
        jHiR.setConstant(infty);
        for (std::size_t c : m_jointJerkConstraints) {
          const auto& jc = static_cast<const constraint::JointJerk&>(*m_constraints[c]);
          const value_type kL =
              std::min(limitScale(c, k - 1), limitScale(c, k)) * modelTight * epJerkMargin;
          const value_type kR =
              std::min(limitScale(c, k), limitScale(c, k + 1)) * modelTight * epJerkMargin;
          jc.limitsInto(sL, tLo, tHi);
          for (Eigen::Index p = 0; p < dof; ++p) {
            jLoL[p] = std::max(jLoL[p], tLo[p] < 0 ? kL * tLo[p] : tLo[p]);
            jHiL[p] = std::min(jHiL[p], tHi[p] > 0 ? kL * tHi[p] : tHi[p]);
          }
          jc.limitsInto(sR, tLo, tHi);
          for (Eigen::Index p = 0; p < dof; ++p) {
            jLoR[p] = std::max(jLoR[p], tLo[p] < 0 ? kR * tLo[p] : tLo[p]);
            jHiR[p] = std::min(jHiR[p], tHi[p] > 0 ? kR * tHi[p] : tHi[p]);
          }
        }
        const Vector& dq = m_dq[uk];
        const Vector& ddq = m_ddq[uk];
        const Vector& dddL = m_dddqEnd[ukm];
        const Vector& dddR = m_dddqStart[uk];
        for (Eigen::Index p = 0; p < dof; ++p) {
          const value_type sig = (dq[p] >= 0.0) ? 1.0 : -1.0;
          const value_type fa = sig * dq[p];  // >= 0
          const value_type fb = sig * 3.0 * ddq[p];
          const value_type dRef =
              std::max({std::abs(dddL[p]), std::abs(dddR[p]), value_type(1e-300)});
          const bool dddJumps =
              std::abs(dddL[p] - dddR[p]) > 1e-10 * dRef || m_limitSteps->stepsAt(k);
          const uint16_t jCid = static_cast<uint16_t>(m_jointJerkConstraints.front());
          const RowScaleTag tagBoth{jCid, static_cast<int32_t>(k - 1), static_cast<int32_t>(k),
                                    static_cast<int32_t>(k + 1)};
          const RowScaleTag tagL{jCid, static_cast<int32_t>(k - 1), static_cast<int32_t>(k),
                                 static_cast<int32_t>(k)};
          const RowScaleTag tagR{jCid, static_cast<int32_t>(k), static_cast<int32_t>(k + 1),
                                 static_cast<int32_t>(k + 1)};
          auto mapSides = [&](value_type lo, value_type hi, value_type& rP, bool& hasP,
                              value_type& rN, bool& hasN) {
            // Since we multiplied ell by sig: sig * qddd <= sig_hi -> P-side, -sig * qddd <= -sig_lo -> N-side.
            if (sig > 0.0) {
              rP = hi;
              hasP = std::isfinite(hi);
              rN = -lo;
              hasN = std::isfinite(lo);
            } else {
              rP = -lo;
              hasP = std::isfinite(lo);
              rN = hi;
              hasN = std::isfinite(hi);
            }
          };

          value_type cm, c0, cp;
          if (!dddJumps) {
            const value_type lo = std::max(jLoL[p], jLoR[p]);
            const value_type hi = std::min(jHiL[p], jHiR[p]);
            value_type rP = infty, rN = infty;
            bool hasP = false, hasN = false;
            mapSides(lo, hi, rP, hasP, rN, hasN);
            make3rd(fa, fb, sig * dddR[p], cm, c0, cp);
            if (!pushNlPair(i32, cm, c0, cp, 0.0, rP, hasP, rN, hasN, g[k], tagBoth))
              return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
            if (hasN && rN > 0.0 && cm > 0.0 && cp > 0.0 && c0 < 0.0) {
              auto& ax = prob.lattice.axes[static_cast<std::size_t>(p)];
              ax.isReg[uVar] = 1;
              ax.cm[uVar] = cm;
              ax.c0[uVar] = c0;
              ax.cp[uVar] = cp;
              ax.J[uVar] = rN;
            }
          } else {
            value_type rPL = infty, rNL = infty, rPR = infty, rNR = infty;
            bool hasPL = false, hasNL = false, hasPR = false, hasNR = false;
            mapSides(jLoL[p], jHiL[p], rPL, hasPL, rNL, hasNL);
            mapSides(jLoR[p], jHiR[p], rPR, hasPR, rNR, hasNR);
            value_type cmL, c0L, cpL, cmR, c0R, cpR;
            make3rd(fa, fb, sig * dddL[p], cmL, c0L, cpL);
            make3rd(fa, fb, sig * dddR[p], cmR, c0R, cpR);
            if (!pushNlPair(i32, cmL, c0L, cpL, 0.0, rPL, hasPL, rNL, hasNL, g[k], tagL) ||
                !pushNlPair(i32, cmR, c0R, cpR, 0.0, rPR, hasPR, rNR, hasNR, g[k], tagR))
              return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
            // Record tighter regular N-side for lattice warm start.
            const bool regL = hasNL && rNL > 0.0 && cmL > 0.0 && cpL > 0.0 && c0L < 0.0;
            const bool regR = hasNR && rNR > 0.0 && cmR > 0.0 && cpR > 0.0 && c0R < 0.0;
            if (regL || regR) {
              auto& ax = prob.lattice.axes[static_cast<std::size_t>(p)];
              ax.isReg[uVar] = 1;
              if (regR && (!regL || rNR <= rNL)) {
                ax.cm[uVar] = cmR;
                ax.c0[uVar] = c0R;
                ax.cp[uVar] = cpR;
                ax.J[uVar] = rNR;
              } else {
                ax.cm[uVar] = cmL;
                ax.c0[uVar] = c0L;
                ax.cp[uVar] = cpL;
                ax.J[uVar] = rNL;
              }
            }
          }
        }
      }

      // 3b. Surrogate-backed general third-order constraints (TorqueCurve rate, ToolCurve jerk).
      for (std::size_t c : m_generalThirdOrderConstraints) {
        const value_type kL =
            std::min(limitScale(c, k - 1), limitScale(c, k)) * modelTight * epJerkMargin;
        const value_type kR =
            std::min(limitScale(c, k), limitScale(c, k + 1)) * modelTight * epJerkMargin;
        const uint16_t cid16 = static_cast<uint16_t>(c);
        const RowScaleTag tagBoth{cid16, static_cast<int32_t>(k - 1), static_cast<int32_t>(k),
                                  static_cast<int32_t>(k + 1)};
        const RowScaleTag tagL{cid16, static_cast<int32_t>(k - 1), static_cast<int32_t>(k),
                               static_cast<int32_t>(k)};
        const RowScaleTag tagR{cid16, static_cast<int32_t>(k), static_cast<int32_t>(k + 1),
                               static_cast<int32_t>(k + 1)};
        const bool stepHere = m_limitSteps->stepsAt(k);

        if (onTorqueRate(c)) {
          for (std::size_t blk = 0; blk < m_torqueCurve->numBlocks(); ++blk) {
            const auto& rcL = m_torqueCurve->rateEnd(km, blk);
            const auto& rcR = m_torqueCurve->rateStart(k, blk);
            const auto& limL = m_torqueCurve->rateLimits(km, blk);
            const auto& limR = m_torqueCurve->rateLimits(k, blk);
            const Eigen::Index nb = m_torqueCurve->blockCount(blk);
            for (Eigen::Index j = 0; j < nb; ++j) {
              const bool hiL = (limL.hiMask & (1u << j)) != 0;
              const bool loL = (limL.loMask & (1u << j)) != 0;
              const bool hiR = (limR.hiMask & (1u << j)) != 0;
              const bool loR = (limR.loMask & (1u << j)) != 0;
              if (!hiL && !loL && !hiR && !loR) continue;
              const value_type ref =
                  std::max({std::abs(rcL.a[j]), std::abs(rcR.a[j]), std::abs(rcL.p[j]),
                            std::abs(rcR.p[j]), std::abs(rcL.q[j]), std::abs(rcR.q[j]),
                            std::abs(rcL.r[j]), std::abs(rcR.r[j]), value_type(1e-300)});
              const bool jumps = stepHere || std::abs(rcL.a[j] - rcR.a[j]) > 1e-10 * ref ||
                                 std::abs(rcL.p[j] - rcR.p[j]) > 1e-10 * ref ||
                                 std::abs(rcL.q[j] - rcR.q[j]) > 1e-10 * ref ||
                                 std::abs(rcL.r[j] - rcR.r[j]) > 1e-10 * ref;
              if (!jumps) {
                const bool hasHi = hiL || hiR;
                const bool hasLo = loL || loR;
                const value_type rHi =
                    std::min(hiL ? kL * limL.upper[j] : infty, hiR ? kR * limR.upper[j] : infty);
                const value_type rLo = std::min(loL ? kL * (-limL.lower[j]) : infty,
                                                loR ? kR * (-limR.lower[j]) : infty);
                value_type cm, c0, cp;
                make3rd(rcR.a[j], rcR.p[j], rcR.q[j], cm, c0, cp);
                if (!pushNlPair(i32, cm, c0, cp, rcR.r[j] * xRef12, rHi, hasHi, rLo, hasLo, g[k],
                                tagBoth))
                  return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
              } else {
                value_type cm, c0, cp;
                if (hiL || loL) {
                  make3rd(rcL.a[j], rcL.p[j], rcL.q[j], cm, c0, cp);
                  if (!pushNlPair(i32, cm, c0, cp, rcL.r[j] * xRef12,
                                  hiL ? kL * limL.upper[j] : infty, hiL,
                                  loL ? kL * (-limL.lower[j]) : infty, loL, g[k], tagL))
                    return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
                }
                if (hiR || loR) {
                  make3rd(rcR.a[j], rcR.p[j], rcR.q[j], cm, c0, cp);
                  if (!pushNlPair(i32, cm, c0, cp, rcR.r[j] * xRef12,
                                  hiR ? kR * limR.upper[j] : infty, hiR,
                                  loR ? kR * (-limR.lower[j]) : infty, loR, g[k], tagR))
                    return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
                }
              }
            }
          }
        } else if (onToolCurve(c)) {
          const auto& curve = *m_toolCurves->find(c);
          detail::ToolCurve::Point ptL, ptR;
          curve.evalAt(km, 1.0, hm, ptL);
          curve.evalAt(k, 0.0, 0.0, ptR);
          const value_type ref = std::max(
              {ptL.d3.cwiseAbs().maxCoeff(), ptR.d3.cwiseAbs().maxCoeff(),
               ptL.d2.cwiseAbs().maxCoeff(), ptR.d2.cwiseAbs().maxCoeff(), value_type(1e-300)});
          const bool ptJumps = stepHere || (ptL.d3 - ptR.d3).cwiseAbs().maxCoeff() > 1e-10 * ref ||
                               (ptL.d2 - ptR.d2).cwiseAbs().maxCoeff() > 1e-10 * ref;

          if (m_toolCurves->isBox(c)) {
            const auto* box = curve.box(detail::ToolCurve::kJerk);
            Eigen::Vector3d loL, hiL, loR, hiR;
            const Eigen::Index mc = box->count();
            box->limitsInto(sL, loL.head(mc), hiL.head(mc));
            box->limitsInto(sR, loR.head(mc), hiR.head(mc));
            for (Eigen::Index j = 0; j < mc; ++j) {
              const value_type rHiL = hiL[j] > 0.0 ? kL * hiL[j] : hiL[j];
              const value_type rLoL = loL[j] < 0.0 ? kL * (-loL[j]) : -loL[j];
              const value_type rHiR = hiR[j] > 0.0 ? kR * hiR[j] : hiR[j];
              const value_type rLoR = loR[j] < 0.0 ? kR * (-loR[j]) : -loR[j];
              if (!ptJumps) {
                const value_type rHi = std::min(rHiL, rHiR);
                const value_type rLo = std::min(rLoL, rLoR);
                value_type cm, c0, cp;
                make3rd(ptR.d1[j], 3.0 * ptR.d2[j], ptR.d3[j], cm, c0, cp);
                if (!pushNlPair(i32, cm, c0, cp, 0.0, rHi, std::isfinite(rHi), rLo,
                                std::isfinite(rLo), g[k], tagBoth))
                  return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
              } else {
                value_type cm, c0, cp;
                make3rd(ptL.d1[j], 3.0 * ptL.d2[j], ptL.d3[j], cm, c0, cp);
                if (!pushNlPair(i32, cm, c0, cp, 0.0, rHiL, std::isfinite(hiL[j]), rLoL,
                                std::isfinite(loL[j]), g[k], tagL))
                  return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
                make3rd(ptR.d1[j], 3.0 * ptR.d2[j], ptR.d3[j], cm, c0, cp);
                if (!pushNlPair(i32, cm, c0, cp, 0.0, rHiR, std::isfinite(hiR[j]), rLoR,
                                std::isfinite(loR[j]), g[k], tagR))
                  return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
              }
            }
          } else if (curve.jerk()) {
            // Exact smooth 3-sample quadratic norm^2 constraint (1 row instead of 32 polyhedron pairs!).
            const value_type limL = kL * curve.jerk()->limitAt(sL);
            const value_type limR = kR * curve.jerk()->limitAt(sR);
            auto pushQuad3 = [&](const detail::ToolCurve::Point& pt, value_type lim,
                                 const RowScaleTag& tag) -> bool {
              if (!std::isfinite(lim)) {
                if (lim < 0.0) {
                  failPos = g[k];
                  return false;
                }
                return true;
              }
              if (!(lim > 0.0)) {
                failPos = g[k];
                return false;
              }
              const value_type invLim = 1.0 / lim;
              Eigen::Vector3d wm, w0, wp;
              for (int d = 0; d < 3; ++d) {
                value_type cm, c0, cp;
                make3rd(pt.d1[d], 3.0 * pt.d2[d], pt.d3[d], cm, c0, cp);
                wm[d] = (varIdx > 0) ? (cm * invLim) : 0.0;
                w0[d] = c0 * invLim;
                wp[d] = (varIdx + 1 < n) ? (cp * invLim) : 0.0;
              }
              const value_type qmm = wm.squaredNorm();
              const value_type q00 = w0.squaredNorm();
              const value_type qpp = wp.squaredNorm();
              if (qmm > 0.0 || q00 > 0.0 || qpp > 0.0) {
                prob.quad3Idx.push_back(i32);
                prob.quad3Qmm.push_back(qmm);
                prob.quad3Q00.push_back(q00);
                prob.quad3Qpp.push_back(qpp);
                prob.quad3Qm0.push_back(wm.dot(w0));
                prob.quad3Qmp.push_back(wm.dot(wp));
                prob.quad3Q0p.push_back(w0.dot(wp));
                if (recordCache && canScale3rd) m_retryCache.quad3Tags.push_back(tag);
                ++prob.nQuad3;
              }
              return true;
            };
            if (!ptJumps) {
              if (!pushQuad3(ptR, std::min(limL, limR), tagBoth))
                return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
            } else {
              if (!pushQuad3(ptL, limL, tagL) || !pushQuad3(ptR, limR, tagR))
                return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
            }
          }
        }
      }

      // 3c. Non-curve general third-order constraints from m_thirdOrderParams.
      if (!m_thirdOrderParams.empty()) {
        const std::size_t sideL = static_cast<std::size_t>(2 * km + 1);
        const std::size_t sideR = static_cast<std::size_t>(2 * k);
        for (const ThirdOrderParams& tp : m_thirdOrderParams) {
          const value_type kL = std::min(limitScale(tp.cid, k - 1), limitScale(tp.cid, k)) *
                                modelTight * epJerkMargin;
          const value_type kR = std::min(limitScale(tp.cid, k), limitScale(tp.cid, k + 1)) *
                                modelTight * epJerkMargin;
          const bool differs = thirdOrderVectorsDiffer(tp.Fa[sideL], tp.Fa[sideR]) ||
                               thirdOrderVectorsDiffer(tp.Fb[sideL], tp.Fb[sideR]) ||
                               thirdOrderVectorsDiffer(tp.Fc[sideL], tp.Fc[sideR]) ||
                               thirdOrderVectorsDiffer(tp.Fe[sideL], tp.Fe[sideR]) ||
                               thirdOrderVectorsDiffer(tp.Fd[sideL], tp.Fd[sideR]) ||
                               thirdOrderVectorsDiffer(tp.G[sideL], tp.G[sideR]);
          auto emitSide = [&](std::size_t sIdx, value_type ks) -> bool {
            const Vector &Fa = tp.Fa[sIdx], &Fb = tp.Fb[sIdx], &Fc = tp.Fc[sIdx], &Fe = tp.Fe[sIdx],
                         &Fd = tp.Fd[sIdx], &G = tp.G[sIdx];
            const Eigen::Index nr = G.size();
            const Eigen::Index half = nr / 2;
            bool splitPaired = (nr >= 2 && (nr % 2 == 0));
            if (splitPaired) {
              for (Eigen::Index r = 0; r < half; ++r)
                if (Fa[r] != -Fa[r + half] || Fb[r] != -Fb[r + half] || Fc[r] != -Fc[r + half] ||
                    Fe[r] != -Fe[r + half]) {
                  splitPaired = false;
                  break;
                }
            }
            if (splitPaired) {
              for (Eigen::Index r = 0; r < half; ++r) {
                const bool hasHi = std::isfinite(G[r]);
                const bool hasLo = std::isfinite(G[r + half]);
                if (!hasHi && G[r] < 0.0) {
                  failPos = g[k];
                  return false;
                }
                if (!hasLo && G[r + half] < 0.0) {
                  failPos = g[k];
                  return false;
                }
                if (!hasHi && !hasLo) continue;
                value_type cm, c0, cp;
                make3rd(Fa[r], Fb[r], Fc[r], cm, c0, cp);
                const value_type rHi = hasHi ? scaledHeadroom(ks, G[r], Fd[r]) : infty;
                const value_type rLo =
                    hasLo ? scaledHeadroom(ks, G[r + half], Fd[r + half]) : infty;
                if (!pushNlPair(i32, cm, c0, cp, Fe[r] * xRef12, rHi, hasHi, rLo, hasLo, g[k],
                                RowScaleTag{}))
                  return false;
              }
            } else {
              for (Eigen::Index r = 0; r < nr; ++r) {
                if (!std::isfinite(G[r])) {
                  if (G[r] < 0.0) {
                    failPos = g[k];
                    return false;
                  }
                  continue;
                }
                value_type cm, c0, cp;
                make3rd(Fa[r], Fb[r], Fc[r], cm, c0, cp);
                const value_type rhs = scaledHeadroom(ks, G[r], Fd[r]);
                if (!pushNlPair(i32, cm, c0, cp, Fe[r] * xRef12, rhs, true, infty, false, g[k],
                                RowScaleTag{}))
                  return false;
              }
            }
            return true;
          };
          if (!differs) {
            if (!emitSide(sideR, std::min(kL, kR))) return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
          } else {
            if (!emitSide(sideL, kL) || !emitSide(sideR, kR))
              return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
          }
        }
      }
    }
    if (recordCache && canScale3rd) {
      m_retryCache.nlPIdx = prob.nlPIdx;
      m_retryCache.nlPCm = prob.nlPCm;
      m_retryCache.nlPC0 = prob.nlPC0;
      m_retryCache.nlPCp = prob.nlPCp;
      m_retryCache.nlPE = prob.nlPE;
      m_retryCache.nlPRhsHi = prob.nlPRhsHi;
      m_retryCache.nlPRhsLo = prob.nlPRhsLo;
      m_retryCache.nlPInvHi = prob.nlPInvHi;
      m_retryCache.nlPInvLo = prob.nlPInvLo;
      m_retryCache.nl1Idx = prob.nl1Idx;
      m_retryCache.nl1Cm = prob.nl1Cm;
      m_retryCache.nl1C0 = prob.nl1C0;
      m_retryCache.nl1Cp = prob.nl1Cp;
      m_retryCache.nl1E = prob.nl1E;
      m_retryCache.nl1Rhs = prob.nl1Rhs;
      m_retryCache.nl1Inv = prob.nl1Inv;
      m_retryCache.nl1Sign = prob.nl1Sign;
      m_retryCache.quad3Idx = prob.quad3Idx;
      m_retryCache.quad3Qmm = prob.quad3Qmm;
      m_retryCache.quad3Q00 = prob.quad3Q00;
      m_retryCache.quad3Qpp = prob.quad3Qpp;
      m_retryCache.quad3Qm0 = prob.quad3Qm0;
      m_retryCache.quad3Qmp = prob.quad3Qmp;
      m_retryCache.quad3Q0p = prob.quad3Q0p;
      m_retryCache.latticeAxes = prob.lattice.axes;
    }
  }

  // On B-spline enforcement retries, correct the systematic valley underestimate where
  // B(g_k) > c_k causes sqrt(x_i) in PentadiagonalIPM to under-report sqrt(B(g_k)).
  if (thirdOrder && useBSpline && limitsEnforced() && m_solveIndex >= 1 && m_prevN == n &&
      m_prevX.size() == n) {
    Vector valleyScale = Vector::Ones(n);
    bool anyValley = false;
    for (Eigen::Index k = 1; k < N; ++k) {
      const Eigen::Index varIdx = bsOff0 + (k - 1);
      const value_type c0 = m_prevX[varIdx];
      if (!(c0 > 0.0)) continue;
      const value_type cM = (varIdx > 0) ? m_prevX[varIdx - 1] : 0.0;
      const value_type cP = (varIdx + 1 < n) ? m_prevX[varIdx + 1] : 0.0;
      const BSplineKnotWeights bw = bsplineKnotWeights(m_deltas, k, bsOff0 != 0, bsOffN != 0);
      const value_type bKnot = bw.wM * cM + bw.w0 * c0 + bw.wP * cP;
      if (bKnot > 1.001 * c0) {
        valleyScale[varIdx] = std::max<value_type>(0.85, std::sqrt(c0 / bKnot));
        anyValley = true;
      }
    }
    if (anyValley) {
      for (Eigen::Index r = 0; r < prob.nNlP; ++r) {
        const std::size_t ur = static_cast<std::size_t>(r);
        const value_type vs = valleyScale[prob.nlPIdx[ur]];
        if (vs == 1.0) continue;
        if (prob.nlPRhsHi[ur] > 0.0) {
          prob.nlPRhsHi[ur] *= vs;
          prob.nlPInvHi[ur] /= vs;
        }
        if (prob.nlPRhsLo[ur] > 0.0) {
          prob.nlPRhsLo[ur] *= vs;
          prob.nlPInvLo[ur] /= vs;
        }
      }
      for (Eigen::Index r = 0; r < prob.nNl1; ++r) {
        const std::size_t ur = static_cast<std::size_t>(r);
        const value_type vs = valleyScale[prob.nl1Idx[ur]];
        if (vs == 1.0) continue;
        if (prob.nl1Rhs[ur] > 0.0) {
          prob.nl1Rhs[ur] *= vs;
          prob.nl1Inv[ur] /= vs;
        }
      }
      for (Eigen::Index r = 0; r < prob.nQuad3; ++r) {
        const std::size_t ur = static_cast<std::size_t>(r);
        const value_type vs = valleyScale[prob.quad3Idx[ur]];
        if (vs == 1.0) continue;
        const value_type invVs2 = 1.0 / (vs * vs);
        prob.quad3Qmm[ur] *= invVs2;
        prob.quad3Q00[ur] *= invVs2;
        prob.quad3Qpp[ur] *= invVs2;
        prob.quad3Qm0[ur] *= invVs2;
        prob.quad3Qmp[ur] *= invVs2;
        prob.quad3Q0p[ur] *= invVs2;
      }
    }
  }

  // 4. Optional endpoint QuinticSpline constraints on [g_0, g_1] and [g_{N-1}, g_N].
  if (useEpQuintic) {
    if (canReuse && !anyEpDirty) {
      prob.epSamples = m_retryCache.epSamples;
      prob.epRows = m_retryCache.epRows;
      prob.nEp = static_cast<Eigen::Index>(prob.epRows.size());
      for (std::size_t r = 0; r < m_retryCache.epLin1Idx.size(); ++r) {
        prob.lin1Idx.push_back(m_retryCache.epLin1Idx[r]);
        prob.lin1Am.push_back(m_retryCache.epLin1Am[r]);
        prob.lin1Ap.push_back(m_retryCache.epLin1Ap[r]);
        prob.lin1Rhs.push_back(m_retryCache.epLin1Rhs[r]);
        prob.lin1Inv.push_back(m_retryCache.epLin1Inv[r]);
        ++prob.nLin1;
      }
      for (std::size_t r = 0; r < m_retryCache.epLin3Idx.size(); ++r) {
        prob.lin3Idx.push_back(m_retryCache.epLin3Idx[r]);
        prob.lin3Am.push_back(m_retryCache.epLin3Am[r]);
        prob.lin3A0.push_back(m_retryCache.epLin3A0[r]);
        prob.lin3Ap.push_back(m_retryCache.epLin3Ap[r]);
        prob.lin3Rhs.push_back(m_retryCache.epLin3Rhs[r]);
        prob.lin3Inv.push_back(m_retryCache.epLin3Inv[r]);
        ++prob.nLin3;
      }
    } else {
      const std::size_t lin1Before = prob.lin1Idx.size();
      const std::size_t lin3Before = prob.lin3Idx.size();
      if (!addEndpointQuinticConstraints(prob, true, failPos)) {
        m_messages << "CertTOPP: infeasible endpoint constraint at start interval.\n";
        return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
      }
      if (!addEndpointQuinticConstraints(prob, false, failPos)) {
        m_messages << "CertTOPP: infeasible endpoint constraint at end interval.\n";
        return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
      }
      if (recordCache) {
        m_retryCache.epSamples = prob.epSamples;
        m_retryCache.epRows = prob.epRows;
        m_retryCache.epLin1Idx.assign(
            prob.lin1Idx.begin() + static_cast<std::ptrdiff_t>(lin1Before), prob.lin1Idx.end());
        m_retryCache.epLin1Am.assign(prob.lin1Am.begin() + static_cast<std::ptrdiff_t>(lin1Before),
                                     prob.lin1Am.end());
        m_retryCache.epLin1Ap.assign(prob.lin1Ap.begin() + static_cast<std::ptrdiff_t>(lin1Before),
                                     prob.lin1Ap.end());
        m_retryCache.epLin1Rhs.assign(
            prob.lin1Rhs.begin() + static_cast<std::ptrdiff_t>(lin1Before), prob.lin1Rhs.end());
        m_retryCache.epLin1Inv.assign(
            prob.lin1Inv.begin() + static_cast<std::ptrdiff_t>(lin1Before), prob.lin1Inv.end());
        m_retryCache.epLin3Idx.assign(
            prob.lin3Idx.begin() + static_cast<std::ptrdiff_t>(lin3Before), prob.lin3Idx.end());
        m_retryCache.epLin3Am.assign(prob.lin3Am.begin() + static_cast<std::ptrdiff_t>(lin3Before),
                                     prob.lin3Am.end());
        m_retryCache.epLin3A0.assign(prob.lin3A0.begin() + static_cast<std::ptrdiff_t>(lin3Before),
                                     prob.lin3A0.end());
        m_retryCache.epLin3Ap.assign(prob.lin3Ap.begin() + static_cast<std::ptrdiff_t>(lin3Before),
                                     prob.lin3Ap.end());
        m_retryCache.epLin3Rhs.assign(
            prob.lin3Rhs.begin() + static_cast<std::ptrdiff_t>(lin3Before), prob.lin3Rhs.end());
        m_retryCache.epLin3Inv.assign(
            prob.lin3Inv.begin() + static_cast<std::ptrdiff_t>(lin3Before), prob.lin3Inv.end());
      }
    }
  }
  if (recordCache) m_retryCache.valid = true;

  // 5. Dynamic interior/knot violation constraints collected by handleViolation() on retries.
  if (!m_extraSamples.empty()) {
    if (!addExtraViolationConstraints(prob, failPos)) {
      m_messages << "CertTOPP: infeasible interior violation constraint at s = " << failPos
                 << ".\n";
      return hasThirdOrderConstraints() ? ReturnCode::ERR_FAIL_JERK_REFINEMENT
                                        : ReturnCode::ERR_FAIL_CONTROLLABLE;
    }
  }

  return ReturnCode::OK;
}

bool CertTOPPCore::extractGridProfile(const Problem& prob, const Vector& x) {
  const Vector& g = m_data.gridpoints;
  const Eigen::Index N = m_N;
  const Eigen::Index N1 = N + 1;

  Vector& xOut = m_data.path_velocities_squared;
  Vector& aOut = m_data.path_accelerations;
  xOut.resize(N1);
  xOut[0] = 0.0;
  xOut[N] = 0.0;

  if (prob.useBSpline) {
    aOut.resize(N1);
    for (Eigen::Index k = 1; k < N; ++k) {
      const Eigen::Index varIdx = prob.bsOff0 + (k - 1);
      const auto bw = bsplineKnotWeights(m_deltas, k, prob.bsOff0 != 0, prob.bsOffN != 0);
      const value_type bM = (varIdx > 0) ? (prob.xRef * x[varIdx - 1]) : 0.0;
      const value_type b0 = prob.xRef * x[varIdx];
      const value_type bP = (varIdx + 1 < prob.n) ? (prob.xRef * x[varIdx + 1]) : 0.0;
      xOut[k] = std::max<value_type>(0.0, bw.wM * bM + bw.w0 * b0 + bw.wP * bP);
      aOut[k] = 0.5 * (bw.dM * bM + bw.d0 * b0 + bw.dP * bP);
    }
    aOut[0] = prob.zeroEndA0 ? 0.0 : (xOut[1] / (2.0 * m_deltas[0]));
    aOut[N] = prob.zeroEndAN ? 0.0 : (-xOut[N - 1] / (2.0 * m_deltas[N - 1]));
    vegam::detail::limitPathAccelerations(g, xOut, aOut);
    if (prob.zeroEndA0) aOut[0] = 0.0;
    if (prob.zeroEndAN) aOut[N] = 0.0;
    try {
      m_validatedTrajectory = makeParameterizer();
    } catch (const std::invalid_argument&) {
      aOut = vegam::detail::computePathAccelerations(g, xOut, prob.zeroEndA0 || prob.zeroEndAN);
      vegam::detail::limitPathAccelerations(g, xOut, aOut);
      if (prob.zeroEndA0) aOut[0] = 0.0;
      if (prob.zeroEndAN) aOut[N] = 0.0;
      try {
        m_validatedTrajectory = makeParameterizer();
      } catch (const std::invalid_argument& err) {
        m_validatedTrajectory.reset();
        m_messages << "CertTOPP: " << err.what() << '\n';
        return false;
      }
    }
    return true;
  }

  for (Eigen::Index i = 0; i < prob.n; ++i)
    xOut[i + 1] = std::max<value_type>(0.0, prob.xRef * x[i]);

  if (!constantAccelerationOutput()) {
    aOut = vegam::detail::computePathAccelerations(g, xOut, false);
    if (prob.zeroEndA0) aOut[0] = 0.0;
    if (prob.zeroEndAN) aOut[N] = 0.0;
    if (m_limitSteps) {
      for (Eigen::Index k = 1; k < N; ++k) {
        if (!m_limitSteps->stepsAt(k)) continue;
        const value_type aL = (xOut[k] - xOut[k - 1]) / (2.0 * m_deltas[k - 1]);
        const value_type aR = (xOut[k + 1] - xOut[k]) / (2.0 * m_deltas[k]);
        if (aL * aR <= 0.0) {
          aOut[k] = 0.0;
        } else {
          const value_type mag = std::min(std::abs(aL), std::abs(aR));
          aOut[k] = std::copysign(std::min(std::abs(aOut[k]), mag), aOut[k]);
        }
      }
    }
    vegam::detail::limitPathAccelerations(g, xOut, aOut);
    if (prob.zeroEndA0) aOut[0] = 0.0;
    if (prob.zeroEndAN) aOut[N] = 0.0;
    try {
      m_validatedTrajectory = makeParameterizer();
    } catch (const std::invalid_argument& err) {
      m_validatedTrajectory.reset();
      m_messages << "CertTOPP: " << err.what() << '\n';
      return false;
    }
  } else {
    aOut.resize(0);
  }
  return true;
}

ReturnCode CertTOPPCore::solveDirect() {
  m_validatedTrajectory.reset();
  clearCertificate();
  m_failedStage = -1;
  m_startVelocityInfeasible = false;

  if (m_solveIndex == 0) {
    m_extraSamples.clear();
    m_extraHead.assign(static_cast<std::size_t>(m_N) + 1, -1);
    m_appliedExtraSamples = 0;
    m_extraEpThetas[0].clear();
    m_extraEpThetas[1].clear();
    m_appliedEpThetas[0] = 0;
    m_appliedEpThetas[1] = 0;
    m_prevLimitScale.clear();
  }

  Problem prob;
  value_type failPos = m_data.gridpoints[0];
  ReturnCode rc = buildProblem(prob, failPos);
  if (rc != ReturnCode::OK) {
    m_data.failure_position = failPos;
    if (rc == ReturnCode::ERR_FAIL_FORWARD_PASS) m_startVelocityInfeasible = true;
    return rc;
  }

  Vector x;
  bool solvedLocally = false;
  bool haveCertDuals = false;
  IPM::DualState certDuals;

  // On enforcement retries on the same grid, attempt fast decoupled local-window pentadiagonal
  // IPM solves around only the newly tightened / dynamically constrained knots.
  if (m_solveIndex > 0 && m_prevN == prob.n && m_prevX.size() == prob.n && prob.n >= 28 &&
      m_prevLimitScale.size() == m_constraints.size()) {
    const Eigen::Index n = prob.n;
    const Eigen::Index N = m_N;
    std::vector<uint8_t> dirtyVar(static_cast<std::size_t>(n), 0);
    auto markVar = [&](Eigen::Index v) {
      if (v >= 0 && v < n) dirtyVar[static_cast<std::size_t>(v)] = 1;
    };
    for (std::size_t c = 0; c < m_constraints.size(); ++c) {
      if (m_prevLimitScale[c].size() != N + 1) continue;
      for (Eigen::Index k = 0; k <= N; ++k) {
        if (limitScale(c, k) == m_prevLimitScale[c][k]) continue;
        const Eigen::Index v = std::clamp<Eigen::Index>(prob.bsOff0 + k - 1, 0, n - 1);
        markVar(v);
        if (k <= 1) {
          markVar(0);
          markVar(1);
        }
        if (k >= N - 1) {
          markVar(n - 1);
          markVar(n - 2);
        }
      }
    }
    for (std::size_t ei = m_appliedExtraSamples; ei < m_extraSamples.size(); ++ei) {
      const ExtraSample& es = m_extraSamples[ei];
      const Eigen::Index kNode = es.isKnot2nd ? es.k : (es.useRightKnot ? (es.k + 1) : es.k);
      markVar(std::clamp<Eigen::Index>(prob.bsOff0 + kNode - 1, 0, n - 1));
    }
    if (m_extraEpThetas[0].size() > m_appliedEpThetas[0]) {
      markVar(0);
      markVar(1);
      markVar(2);
    }
    if (m_extraEpThetas[1].size() > m_appliedEpThetas[1]) {
      markVar(n - 1);
      markVar(n - 2);
      markVar(n - 3);
    }

    constexpr Eigen::Index kPad = 6;
    std::vector<std::pair<Eigen::Index, Eigen::Index>> windows;
    for (Eigen::Index i = 0; i < n; ++i) {
      if (!dirtyVar[static_cast<std::size_t>(i)]) continue;
      Eigen::Index L = std::max<Eigen::Index>(0, i - kPad);
      Eigen::Index U = std::min<Eigen::Index>(n - 1, i + kPad);
      if (L <= 3) L = 0;
      if (U >= n - 4) U = n - 1;
      if (!windows.empty() && L <= windows.back().second + 5) {
        windows.back().second = std::max(windows.back().second, U);
      } else {
        windows.emplace_back(L, U);
      }
    }

    Eigen::Index totalWinVars = 0;
    for (const auto& win : windows) totalWinVars += (win.second - win.first + 1);

    if (!windows.empty() && totalWinVars <= static_cast<Eigen::Index>(0.65 * n)) {
      Vector xLocal = m_prevX * (m_prevXRef / prob.xRef);
      bool allOk = (xLocal.array() > 0.0).all() && xLocal.allFinite();
      IPM::Options winOpts;
      winOpts.max_iterations = m_options.max_iterations;
      winOpts.tolerance = std::max<value_type>(m_options.tolerance, 1e-12);
      winOpts.initial_gamma0 = std::max<value_type>(2.0 * winOpts.tolerance, 2e-4);
      winOpts.compute_certificate = false;

      std::vector<IPM::Problem> subs;
      std::vector<Vector> xSubs;
      if (allOk) allOk = IPM::extractWindowProblems(prob, xLocal, windows, subs);
      if (allOk) {
        xSubs.resize(windows.size());
        for (std::size_t w = 0; w < windows.size(); ++w) {
          const Eigen::Index L = windows[w].first;
          const Eigen::Index m = windows[w].second - L + 1;
          xSubs[w] = xLocal.segment(L, m);
          if (!m_ipm.solvePhaseI(subs[w], xSubs[w], xSubs[w])) {
            allOk = false;
            break;
          }
        }
      }
      for (std::size_t w = 0; allOk && w < windows.size(); ++w) {
        const auto st = m_ipm.solve(subs[w], xSubs[w], winOpts);
        if (st == IPM::Status::InitialInfeasible || st == IPM::Status::NumericalFailure) {
          allOk = false;
          break;
        }
        const Eigen::Index L = windows[w].first;
        const Eigen::Index m = windows[w].second - L + 1;
        xLocal.segment(L, m) = xSubs[w];
      }
      if (allOk) {
        x = std::move(xLocal);
        solvedLocally = true;
      }
    }
  }

  if (!solvedLocally) {
    value_type warmScale = 0.0;
    if (!findInitialFeasible(prob, x, failPos, warmScale)) {
      m_data.failure_position = failPos;
      m_messages << "CertTOPP: no feasible timing profile found (worst violation near s = "
                 << failPos << ").\n";
      return hasThirdOrderConstraints() ? ReturnCode::ERR_FAIL_JERK_REFINEMENT
                                        : ReturnCode::ERR_FAIL_CONTROLLABLE;
    }

    IPM::Options ipmOpts;
    ipmOpts.max_iterations = m_options.max_iterations;
    ipmOpts.tolerance = std::max<value_type>(m_options.tolerance, 1e-12);
    const value_type coldGamma0 = prob.hasTorque ? (ipmOpts.tolerance >= 1e-4 ? 0.1 : 1.0) : 1e-2;
    if (warmScale >= 0.90) {
      ipmOpts.initial_gamma0 = std::max<value_type>(2.0 * ipmOpts.tolerance, 2e-4);
    } else if (warmScale >= 0.70) {
      ipmOpts.initial_gamma0 =
          std::min<value_type>(coldGamma0, std::max<value_type>(10.0 * ipmOpts.tolerance, 2e-3));
    } else {
      ipmOpts.initial_gamma0 = coldGamma0;
    }
    ipmOpts.compute_certificate = false;

    const bool wantCert = (prob.nEp == 0 && prob.fixedLeft == 0.0 && prob.fixedRight == 0.0);
    const auto status = m_ipm.solve(prob, x, ipmOpts, wantCert ? &certDuals : nullptr);
    if (status == IPM::Status::InitialInfeasible) {
      m_messages << "CertTOPP: initial point is not strictly feasible.\n";
      return hasThirdOrderConstraints() ? ReturnCode::ERR_FAIL_JERK_REFINEMENT
                                        : ReturnCode::ERR_FAIL_CONTROLLABLE;
    }
    haveCertDuals = wantCert;
  }

  m_prevX = x;
  m_prevN = prob.n;
  m_prevXRef = prob.xRef;
  m_prevLimitScale.resize(m_constraints.size());
  for (std::size_t c = 0; c < m_constraints.size(); ++c) {
    m_prevLimitScale[c].resize(m_N + 1);
    for (Eigen::Index k = 0; k <= m_N; ++k) m_prevLimitScale[c][k] = limitScale(c, k);
  }
  m_appliedExtraSamples = m_extraSamples.size();
  m_appliedEpThetas[0] = m_extraEpThetas[0].size();
  m_appliedEpThetas[1] = m_extraEpThetas[1].size();

  if (!extractGridProfile(prob, x)) return ReturnCode::ERR_FAIL_JERK_REFINEMENT;

  // Check for unbounded velocity (matching AlgorithmCore::solveSecondOrder).
  const Vector& xPhys = m_data.path_velocities_squared;
  const value_type cap = m_xCap * (1.0 - 1e-6);
  for (Eigen::Index i = 1; i < m_N; ++i) {
    if (xPhys[i] < cap) continue;
    bool bounded = false;
    for (const ConstraintParams& p : m_params)
      bounded =
          bounded || (p.hasXbounds && std::isfinite(p.xbound[static_cast<std::size_t>(i)][1]));
    if (bounded) continue;
    if (!dynamic_cast<const PiecewisePolyPath*>(m_path.get()) &&
        std::all_of(m_dq.begin(), m_dq.end(), [](const Vector& dq) { return dq.isZero(0); }))
      throw std::invalid_argument(
          "The custom path has zero first derivative at every gridpoint. If it holds one "
          "configuration over the entire interval, set is_constant = True in Python or "
          "override isConstant() to return true in C++. Otherwise, check the path derivatives "
          "and refine the grid to capture the motion.");
    std::ostringstream oss;
    oss << "No constraint bounds the path velocity at s = " << m_data.gridpoints[i]
        << " (gridpoint " << i
        << "): the fastest motion there is infinitely fast. Add a velocity or an acceleration "
           "limit on a joint that moves there.";
    throw std::invalid_argument(oss.str());
  }

  for (Eigen::Index i = 0; i < m_N; ++i) {
    const value_type both = xPhys[i] + xPhys[i + 1];
    if (both > 1e-14 * m_xScale && std::isfinite(both)) continue;
    m_messages << "The constraints leave no positive path velocity between gridpoints " << i
               << " and " << i + 1 << " (s = " << m_data.gridpoints[i] << " to "
               << m_data.gridpoints[i + 1]
               << "). Check for a zero limit on a quantity that must change there.\n";
    m_data.failure_position = m_data.gridpoints[i];
    return ReturnCode::ERR_FAIL_CONTROLLABLE;
  }

  if (haveCertDuals) {
    std::lock_guard<std::mutex> lock(m_certMutex);
    m_certSnapshot =
        CertSnapshot{static_cast<IPM::Problem&&>(std::move(prob)), x, std::move(certDuals)};
    m_certGrid = m_data.gridpoints;
    m_certXPhys = m_data.path_velocities_squared;
    m_certComputed = false;
    m_certificate.reset();
  }

  return ReturnCode::OK;
}

}  // namespace algorithm
}  // namespace vegam
