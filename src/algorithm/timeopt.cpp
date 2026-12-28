// TimeOpt fixed-path timing optimizer (Sundaralingam et al., "cuRoboV2-Fast",
// arXiv:2611.06913, Section III-C).
//
// Represents squared path speed x_r(s) = sd^2 as a clamped cubic B-spline
//   x_r(s) = sum_{l=0}^{L-1} B_l(s) r_l
// and solves the minimum-duration timing problem under sampled velocity,
// acceleration, torque, jerk, torque-rate, tool, and custom constraints using a
// banded primal-dual predictor-corrector interior-point method.

#include "algorithm/timeopt_core.hpp"

#include "algorithm/limit_steps.hpp"
#include "algorithm/tool_curve.hpp"
#include "algorithm/toppra3_core.hpp"
#include "algorithm/torque_curve.hpp"
#include "constraint/bounds_helpers.hpp"
#include "constraint/raw_params.hpp"
#include "exact_type.hpp"
#include "log_internal.hpp"
#include "parameterizer/quintic_helpers.hpp"
#include "tolerances.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vegam/constraint/joint_acceleration.hpp>
#include <vegam/constraint/joint_jerk.hpp>
#include <vegam/constraint/joint_torque.hpp>
#include <vegam/constraint/joint_torque_rate.hpp>
#include <vegam/constraint/joint_velocity.hpp>
#include <vegam/geometric_path/piecewise_poly_path.hpp>
#include <vegam/parameterizer/const_accel.hpp>
#include <vegam/parameterizer/quintic_spline.hpp>

namespace vegam {
namespace algorithm {

namespace {

constexpr value_type kUBoundInactive = 1e11;
constexpr value_type kSampleSpacing = 0.02;
constexpr value_type kEndGammaMax =
    2.0 / 3.0;  // Exact S-curve monotonicity/jerk ratio a1 <= 2/3 x1/D
constexpr value_type kModelMargin = 2e-3;
constexpr value_type kFastLimitMargin = 6e-3;
constexpr int kEndpointRefinement = 6;
constexpr int kFastEndpointRefinement = 5;

#if defined(__GNUC__) || defined(__clang__)
#define VEGAM_TO_RESTRICT __restrict__
#elif defined(_MSC_VER)
#define VEGAM_TO_RESTRICT __restrict
#else
#define VEGAM_TO_RESTRICT
#endif

// Add symmetric rank-1 outer product w * g * g^T into lower-triangular banded H (stride 4)
// starting at column `col`.
inline void addSymRank1(value_type* H, Eigen::Index col, value_type w, const value_type g[4]) {
  value_type* h0 = H + col * 4;
  const value_type g0 = g[0], g1 = g[1], g2 = g[2], g3 = g[3];
  const value_type w0 = w * g0, w1 = w * g1, w2 = w * g2, w3 = w * g3;
  h0[0] += w0 * g0;
  h0[4 + 1] += w1 * g0;
  h0[4 + 0] += w1 * g1;
  h0[8 + 2] += w2 * g0;
  h0[8 + 1] += w2 * g1;
  h0[8 + 0] += w2 * g2;
  h0[12 + 3] += w3 * g0;
  h0[12 + 2] += w3 * g1;
  h0[12 + 1] += w3 * g2;
  h0[12 + 0] += w3 * g3;
}

// Add symmetric outer product w * (u * v^T + v * u^T) into lower-triangular banded H (stride 4).
inline void addSymRank2(value_type* H, Eigen::Index col, value_type w, const value_type u[4],
                        const value_type v[4]) {
  value_type* h0 = H + col * 4;
  for (int i = 0; i < 4; ++i) {
    const value_type wi_u = w * u[i], wi_v = w * v[i];
    for (int j = 0; j <= i; ++j) h0[i * 4 + (i - j)] += wi_u * v[j] + wi_v * u[j];
  }
}

// Vectorized accumulation of linear constraint rows sharing colStart = `col`:
//   H += sum_r (lam[r] / m[r]) * a[r] * a[r]^T
//   rDual += sum_r lam[r] * a[r]
inline void accumulateLinearGroupAndDual(
    const value_type* VEGAM_TO_RESTRICT a0, const value_type* VEGAM_TO_RESTRICT a1,
    const value_type* VEGAM_TO_RESTRICT a2, const value_type* VEGAM_TO_RESTRICT a3,
    const value_type* VEGAM_TO_RESTRICT lam, const value_type* VEGAM_TO_RESTRICT m, Eigen::Index r0,
    Eigen::Index r1, value_type* VEGAM_TO_RESTRICT H, value_type* VEGAM_TO_RESTRICT rDual) {
  value_type c00 = 0, c10 = 0, c11 = 0, c20 = 0, c21 = 0, c22 = 0, c30 = 0, c31 = 0, c32 = 0,
             c33 = 0;
  value_type d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#pragma omp simd reduction(+ : c00, c10, c11, c20, c21, c22, c30, c31, c32, c33, d0, d1, d2, d3)
  for (Eigen::Index r = r0; r < r1; ++r) {
    const value_type lr = lam[r];
    const value_type dr = lr / m[r];
    const value_type v0 = a0[r], v1 = a1[r], v2 = a2[r], v3 = a3[r];
    d0 += lr * v0;
    d1 += lr * v1;
    d2 += lr * v2;
    d3 += lr * v3;
    const value_type w0 = dr * v0, w1 = dr * v1, w2 = dr * v2, w3 = dr * v3;
    c00 += w0 * v0;
    c10 += w1 * v0;
    c11 += w1 * v1;
    c20 += w2 * v0;
    c21 += w2 * v1;
    c22 += w2 * v2;
    c30 += w3 * v0;
    c31 += w3 * v1;
    c32 += w3 * v2;
    c33 += w3 * v3;
  }
  H[0] += c00;
  H[4 + 1] += c10;
  H[4 + 0] += c11;
  H[8 + 2] += c20;
  H[8 + 1] += c21;
  H[8 + 0] += c22;
  H[12 + 3] += c30;
  H[12 + 2] += c31;
  H[12 + 1] += c32;
  H[12 + 0] += c33;
  rDual[0] += d0;
  rDual[1] += d1;
  rDual[2] += d2;
  rDual[3] += d3;
}

inline value_type dot4(const value_type a[4], const value_type* x) {
  return a[0] * x[0] + a[1] * x[1] + a[2] * x[2] + a[3] * x[3];
}

// Evaluate QuinticSpline kinematics (sd, sdd_signed, sddd) and their partial derivatives
// with respect to (x_end, a_signed) on an endpoint interval of length D with rest-end
// v0 = 0, a0 = (zeroA0 ? 0 : x / (2 D)) and interior end (v1 = sqrt(x), a1 = a_signed).
struct EndpointKinematics {
  value_type sd = 0, sdd = 0, sddd = 0;
  value_type dsd_dx = 0, dsd_da = 0;
  value_type dsdd_dx = 0, dsdd_da = 0;
  value_type dsddd_dx = 0, dsddd_da = 0;
  bool valid = false;
};

EndpointKinematics evalEndpointQuintic(value_type D, value_type theta, value_type x, value_type a,
                                       bool zeroA0 = true) {
  EndpointKinematics out;
  if (!(x > 0.0) || !(D > 0.0)) return out;
  const value_type a0 = zeroA0 ? 0.0 : (0.5 * x / D);
  const value_type da0_dx = zeroA0 ? 0.0 : (0.5 / D);
  const value_type disc = (zeroA0 ? 0.25 : (5.0 / 12.0)) * x - (a * D) / 3.0;
  if (!(disc > 1e-18 * x)) return out;
  const value_type ddisc_dx = zeroA0 ? 0.25 : (5.0 / 12.0);
  const value_type v = std::sqrt(x);
  const value_type q = std::sqrt(disc);
  const value_type denom = 0.5 * v + q;
  if (!(denom > 0.0)) return out;
  const value_type T = (2.0 * D) / denom;
  const value_type T2 = T * T;
  const value_type invT = 1.0 / T;
  const value_type invT2 = invT * invT;
  const value_type invT3 = invT2 * invT;

  const value_type dv_dx = 0.5 / v;
  const value_type ddenom_dx = 0.25 / v + 0.5 * ddisc_dx / q;
  const value_type ddenom_da = -D / (6.0 * q);
  const value_type dT_dx = -(T / denom) * ddenom_dx;
  const value_type dT_da = -(T / denom) * ddenom_da;

  const value_type vT = v * T;
  const value_type a0T2 = a0 * T2;
  const value_type a1T2 = a * T2;
  const value_type dvT_dx = dv_dx * T + v * dT_dx;
  const value_type dvT_da = v * dT_da;
  const value_type da0T2_dx = da0_dx * T2 + 2.0 * a0 * T * dT_dx;
  const value_type da0T2_da = 2.0 * a0 * T * dT_da;
  const value_type da1T2_dx = 2.0 * a * T * dT_dx;
  const value_type da1T2_da = T2 + 2.0 * a * T * dT_da;

  // P2 = 0.5 a0 T^2
  // P3 = 10 D - 4 vT - 1.5 a0 T^2 + 0.5 a1 T^2
  // P4 = -15 D + 7 vT + 1.5 a0 T^2 - a1 T^2
  // P5 = 6 D - 3 vT - 0.5 a0 T^2 + 0.5 a1 T^2 (vanishes identically when T solves intervalDuration)
  const value_type th = theta, th2 = th * th, th3 = th2 * th, th4 = th3 * th;
  const value_type P2 = 0.5 * a0T2;
  const value_type P3 = 10.0 * D - 4.0 * vT - 1.5 * a0T2 + 0.5 * a1T2;
  const value_type P4 = -15.0 * D + 7.0 * vT + 1.5 * a0T2 - a1T2;
  const value_type P5 = 6.0 * D - 3.0 * vT - 0.5 * a0T2 + 0.5 * a1T2;

  const value_type dP2_dx = 0.5 * da0T2_dx;
  const value_type dP2_da = 0.5 * da0T2_da;
  const value_type dP3_dx = -4.0 * dvT_dx - 1.5 * da0T2_dx + 0.5 * da1T2_dx;
  const value_type dP3_da = -4.0 * dvT_da - 1.5 * da0T2_da + 0.5 * da1T2_da;
  const value_type dP4_dx = 7.0 * dvT_dx + 1.5 * da0T2_dx - da1T2_dx;
  const value_type dP4_da = 7.0 * dvT_da + 1.5 * da0T2_da - da1T2_da;
  const value_type dP5_dx = -3.0 * dvT_dx - 0.5 * da0T2_dx + 0.5 * da1T2_dx;
  const value_type dP5_da = -3.0 * dvT_da - 0.5 * da0T2_da + 0.5 * da1T2_da;

  const value_type Nv = 2.0 * P2 * th + 3.0 * P3 * th2 + 4.0 * P4 * th3 + 5.0 * P5 * th4;
  const value_type dNv_dx =
      2.0 * dP2_dx * th + 3.0 * dP3_dx * th2 + 4.0 * dP4_dx * th3 + 5.0 * dP5_dx * th4;
  const value_type dNv_da =
      2.0 * dP2_da * th + 3.0 * dP3_da * th2 + 4.0 * dP4_da * th3 + 5.0 * dP5_da * th4;

  const value_type Na = 2.0 * P2 + 6.0 * P3 * th + 12.0 * P4 * th2 + 20.0 * P5 * th3;
  const value_type dNa_dx =
      2.0 * dP2_dx + 6.0 * dP3_dx * th + 12.0 * dP4_dx * th2 + 20.0 * dP5_dx * th3;
  const value_type dNa_da =
      2.0 * dP2_da + 6.0 * dP3_da * th + 12.0 * dP4_da * th2 + 20.0 * dP5_da * th3;

  const value_type Nj = 6.0 * P3 + 24.0 * P4 * th + 60.0 * P5 * th2;
  const value_type dNj_dx = 6.0 * dP3_dx + 24.0 * dP4_dx * th + 60.0 * dP5_dx * th2;
  const value_type dNj_da = 6.0 * dP3_da + 24.0 * dP4_da * th + 60.0 * dP5_da * th2;

  out.sd = Nv * invT;
  out.dsd_dx = (dNv_dx - out.sd * dT_dx) * invT;
  out.dsd_da = (dNv_da - out.sd * dT_da) * invT;

  out.sdd = Na * invT2;
  out.dsdd_dx = (dNa_dx - 2.0 * out.sdd * T * dT_dx) * invT2;
  out.dsdd_da = (dNa_da - 2.0 * out.sdd * T * dT_da) * invT2;

  out.sddd = Nj * invT3;
  out.dsddd_dx = (dNj_dx - 3.0 * out.sddd * T2 * dT_dx) * invT3;
  out.dsddd_da = (dNj_da - 3.0 * out.sddd * T2 * dT_da) * invT3;
  out.valid = std::isfinite(out.sd) && std::isfinite(out.sdd) && std::isfinite(out.sddd);
  return out;
}

// Compute maximum fraction-to-boundary step alpha in (0, 1] keeping v + alpha * dv >= (1 - tau) * v.
inline value_type maxStepPositive(value_type v, value_type dv, value_type tau) {
  if (dv >= 0.0) return 1.0;
  const value_type a = (-tau * v) / dv;
  return a < 1.0 ? a : 1.0;
}

}  // namespace

TimeOptCore::TimeOptCore(const GeometricPathPtr& path, LinearConstraintPtrs constraints)
    : AlgorithmCore(path, std::move(constraints)) {
  if (!m_inputError.empty()) return;
  try {
    const bool isPoly = dynamic_cast<const PiecewisePolyPath*>(m_path.get()) != nullptr;
    for (std::size_t c = 0; c < m_constraints.size(); ++c) {
      const LinearConstraint& lc = *m_constraints[c];
      if (isPoly &&
          (vegam::detail::isToolConstraint(lc) ||
           detail::isAnyExactType<constraint::JointTorque, constraint::JointTorqueRate>(lc)))
        m_hasCurveConstraints = true;
      if (lc.order() < 3) continue;
      if (lc.order() > 3)
        throw std::invalid_argument("TimeOpt only supports second- and third-order constraints.");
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

TimeOptCore::~TimeOptCore() = default;

void TimeOptCore::configureAlgorithm(const PlanOptions& options) {
  setTimeOptOptions(options.timeopt);
}

void TimeOptCore::setTimeOptOptions(const TimeOptOptions& options) {
  if (options.max_iterations < 1)
    throw std::invalid_argument("TimeOpt: max_iterations must be at least 1.");
  if (!std::isfinite(options.tolerance) || options.tolerance < 0)
    throw std::invalid_argument("TimeOpt: tolerance must be finite and nonnegative.");
  if (options.num_control_points != 0 && options.num_control_points < 4)
    throw std::invalid_argument("TimeOpt: num_control_points must be 0 (auto) or at least 4.");
  if (options.samples_per_span < 0)
    throw std::invalid_argument("TimeOpt: samples_per_span must be nonnegative.");
  const bool oldFast = fastMode(), newFast = options.tolerance >= 5e-4;
  if (options != m_options) {
    m_options = options;
    if (oldFast != newFast)
      invalidateGrid();
    else {
      m_initialized = false;
      invalidateResult();
    }
  }
}

void TimeOptCore::initLimitScale(std::size_t cid, Vector& scale) const {
  const Eigen::Index N1 = m_data.gridpoints.size();
  const bool tightenInit =
      fastMode() && limitsEnforced() && hasThirdOrderConstraints() && !isPureXBound(cid) && N1 > 1;
  scale.setConstant(N1, tightenInit ? (1.0 - kFastLimitMargin) : 1.0);
}

Vector TimeOptCore::defaultGridpoints() const {
  return Toppra3Core::proposeGridpoints(*m_path, fastMode() ? 10 : 14,
                                        m_limitSteps->anyContinuous()
                                            ? kContinuousLimitIntervals
                                            : (hasThirdOrderConstraints() ? 40 : 50));
}

Vector TimeOptCore::refineGridpoints(const Vector& input) const {
  Vector g = input;
  // Preserve PiecewisePolyPath breakpoints so internal path knots are timing/sample knots.
  if (const auto* pp = dynamic_cast<const PiecewisePolyPath*>(m_path.get())) {
    const auto& breaks = pp->breakpoints();
    std::vector<value_type> merged{g[0]};
    merged.reserve(static_cast<std::size_t>(g.size()) + breaks.size());
    std::size_t b = 0;
    for (Eigen::Index i = 1; i < g.size(); ++i) {
      const value_type prev = merged.back();
      const value_type next = g[i];
      const value_type tol = 0.15 * (next - prev);
      while (b < breaks.size() && breaks[b] < next) {
        const value_type pt = breaks[b++];
        if (pt > prev + tol && pt < next - tol) merged.push_back(pt);
      }
      merged.push_back(next);
    }
    g = Eigen::Map<const Vector>(merged.data(), static_cast<Eigen::Index>(merged.size()));
  }
  // Geometric endpoint refinement for third-order constraints (or S-curve accuracy).
  if (hasThirdOrderConstraints() && g.size() >= 2) {
    const int ep = fastMode() ? kFastEndpointRefinement : kEndpointRefinement;
    const Eigen::Index n = g.size();
    const value_type d0 = g[1] - g[0], d1 = g[n - 1] - g[n - 2];
    std::vector<value_type> out{g[0]};
    out.reserve(static_cast<std::size_t>(n + 2 * ep));
    auto appendInterior = [&](value_type pt) {
      if (pt > out.back() && pt < g[n - 1]) out.push_back(pt);
    };
    for (int l = ep; l > 0; --l) appendInterior(g[0] + std::ldexp(d0, -l));
    for (Eigen::Index i = 1; i + 1 < n; ++i) appendInterior(g[i]);
    for (int l = 1; l <= ep; ++l) appendInterior(g[n - 1] - std::ldexp(d1, -l));
    out.push_back(g[n - 1]);
    g = Eigen::Map<const Vector>(out.data(), static_cast<Eigen::Index>(out.size()));
  }
  return g;
}

bool TimeOptCore::zeroDerivativeEnd(Eigen::Index e) const {
  const Vector& g = m_data.gridpoints;
  return m_dq[static_cast<std::size_t>(e)].cwiseAbs().maxCoeff() <=
         1e-6 * (g[m_N] - g[0]) * m_ddq[static_cast<std::size_t>(e)].cwiseAbs().maxCoeff();
}

bool TimeOptCore::onToolCurve(std::size_t cid) const {
  return m_toolCurves && hasThirdOrderConstraints() && m_toolCurves->find(cid);
}

bool TimeOptCore::onTorqueRate(std::size_t cid) const {
  return m_torqueCurve && m_torqueCurve->ready() && m_torqueCurve->hasRate() &&
         m_torqueCurve->rateId() == cid;
}

void TimeOptCore::evaluateThirdOrderConstraints(
    const vegam::detail::PathDerivativeCache& pathData) {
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

value_type TimeOptCore::stationaryRowRatio(std::size_t cid, Eigen::Index i) const {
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

void TimeOptCore::checkModelRows(const Parameterizer& trajectory, std::size_t cid,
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

bool TimeOptCore::handleViolation(std::size_t c, Eigen::Index k, value_type theta, value_type r) {
  (void)c;
  if (theta <= kSampleSpacing || theta >= 1.0 - kSampleSpacing) return false;
  if (static_cast<Eigen::Index>(m_extraFractions.size()) != m_N) return false;
  for (value_type ex : m_extraFractions[static_cast<std::size_t>(k)])
    if (std::abs(ex - theta) < kSampleSpacing) return false;
  if (static_cast<Eigen::Index>(m_pendingFractions.size()) != m_N)
    m_pendingFractions.assign(static_cast<std::size_t>(m_N), {0.0, 0.0});
  auto& slot = m_pendingFractions[static_cast<std::size_t>(k)];
  if (r > slot.second) slot = {theta, r};
  // Still allow AlgorithmCore to tighten limit scale alongside adding the extra sample.
  return false;
}

ParameterizerPtr TimeOptCore::makeParameterizer() const {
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

value_type TimeOptCore::currentDuration() const {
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

void TimeOptCore::mapToFreeControls(Eigen::Index span, Eigen::Index nFree,
                                    const std::array<value_type, 4>& full, Eigen::Index& colStart,
                                    std::array<value_type, 4>& mapped) {
  colStart = std::clamp<Eigen::Index>(span - 1, 0, nFree - 4);
  mapped = {0.0, 0.0, 0.0, 0.0};
  for (int j = 0; j < 4; ++j) {
    const Eigen::Index ctrl = span + j;
    if (ctrl <= 0 || ctrl >= nFree + 1) continue;  // fixed rest endpoints r_0 = r_{L-1} = 0
    const Eigen::Index freeIdx = ctrl - 1;
    mapped[static_cast<std::size_t>(freeIdx - colStart)] = full[static_cast<std::size_t>(j)];
  }
}

ReturnCode TimeOptCore::buildProblem(Problem& prob, bool& staticInfeasible, value_type& failPos) {
  staticInfeasible = false;
  failPos = m_data.gridpoints[0];

  const Vector& g = m_data.gridpoints;
  const Eigen::Index N = m_N;
  const Eigen::Index N1 = N + 1;
  const value_type s0 = g[0], s1 = g[N], S = s1 - s0;
  if (!(S > 0.0)) return ReturnCode::ERR_INVALID_INPUT;
  const value_type invS = 1.0 / S;
  const value_type invS2 = invS * invS;

  prob.xRef = (std::isfinite(m_xScale) && m_xScale > 0.0) ? m_xScale : 1.0;
  prob.sSpan = S;
  const bool thirdOrder = hasThirdOrderConstraints();
  const bool useQuintic = !constantAccelerationOutput();
  prob.zeroEndA0 =
      thirdOrder && useQuintic && m_options.zero_end_acceleration && !zeroDerivativeEnd(0);
  prob.zeroEndAN =
      thirdOrder && useQuintic && m_options.zero_end_acceleration && !zeroDerivativeEnd(N);

  // Merge any pending extra sample fractions from previous enforcement pass.
  if (m_solveIndex == 0 || m_cachedGridSize != N1) {
    m_extraFractions.assign(static_cast<std::size_t>(N), {});
    m_pendingFractions.clear();
    m_cachedGridSize = N1;
    m_prevR.resize(0);
    m_prevNFree = 0;
  } else if (static_cast<Eigen::Index>(m_pendingFractions.size()) == N) {
    for (Eigen::Index k = 0; k < N; ++k) {
      const auto [frac, ratio] = m_pendingFractions[static_cast<std::size_t>(k)];
      if (ratio > 0.0 && frac > kSampleSpacing && frac < 1.0 - kSampleSpacing)
        m_extraFractions[static_cast<std::size_t>(k)].push_back(frac);
    }
    m_pendingFractions.clear();
  }

  // Build normalized timing knot vector in [0, 1]. Ensure at least 3 spans (nFree >= 4).
  Vector normBreaks;
  if (m_options.num_control_points > 0) {
    const Eigen::Index M = std::max<Eigen::Index>(3, m_options.num_control_points - 3);
    normBreaks = Vector::LinSpaced(M + 1, 0.0, 1.0);
  } else if (N >= 3) {
    normBreaks.resize(N1);
    for (Eigen::Index i = 0; i < N1; ++i) normBreaks[i] = (g[i] - s0) * invS;
    normBreaks[0] = 0.0;
    normBreaks[N] = 1.0;
  } else {
    normBreaks = Vector::LinSpaced(4, 0.0, 1.0);
  }
  prob.spline.init(normBreaks);
  const Eigen::Index L = prob.spline.numControls();
  const Eigen::Index nFree = L - 2;  // r_1 .. r_{L-2}
  prob.nFree = nFree;
  prob.rUpper.setConstant(nFree, m_xCap / prob.xRef);

  auto evalBasis = [&](value_type sPhys, Eigen::Index& colStart, std::array<value_type, 4>& b,
                       std::array<value_type, 4>& dbPhys, std::array<value_type, 4>& ddbPhys) {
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
  };

  // Pre-check rest-to-rest feasibility at endpoints (x_0 = 0, x_N = 0).
  const value_type absXTol = detail::kAbsTol * prob.xRef;
  for (const ConstraintParams& p : m_params) {
    if (!p.hasXbounds) continue;
    const value_type kN = limitScale(p.cid, N);
    const value_type loN = kN * kN * p.xbound[static_cast<std::size_t>(N)][0];
    const value_type hiN = kN * kN * p.xbound[static_cast<std::size_t>(N)][1];
    if (loN > absXTol || hiN < -absXTol) {
      staticInfeasible = true;
      failPos = g[N];
      m_messages << "Zero end velocity violates the velocity bounds at the end of the path.\n";
      return ReturnCode::ERR_FAIL_CONTROLLABLE;
    }
    const value_type k0 = limitScale(p.cid, 0);
    const value_type lo0 = k0 * k0 * p.xbound[0][0];
    const value_type hi0 = k0 * k0 * p.xbound[0][1];
    if (lo0 > absXTol || hi0 < -absXTol) {
      staticInfeasible = true;
      failPos = g[0];
      m_messages << "Zero start velocity violates the velocity bounds at the start of the path.\n";
      return ReturnCode::ERR_FAIL_FORWARD_PASS;
    }
  }

  // -------------------------------------------------------------------------
  // 1. Objective quadrature samples: f(r) = sum w_q / sqrt(x(s_q))
  // -------------------------------------------------------------------------
  static constexpr value_type kGL2[2] = {0.21132486540518713, 0.7886751345948129};
  prob.obj.clear();
  prob.obj.reserve(static_cast<std::size_t>(2 * N));
  for (Eigen::Index k = 0; k < N; ++k) {
    const value_type h = m_deltas[k];
    if (k == 0) {
      if (prob.zeroEndA0) {
        Eigen::Index cs = 0;
        std::array<value_type, 4> b, db, ddb;
        evalBasis(g[1], cs, b, db, ddb);
        prob.obj.push_back({cs, b, 3.0 * h * invS});
      } else {
        for (int q = 0; q < 2; ++q) {
          const value_type eta = kGL2[q];
          Eigen::Index cs = 0;
          std::array<value_type, 4> b, db, ddb;
          evalBasis(g[0] + h * eta * eta, cs, b, db, ddb);
          prob.obj.push_back({cs, b, h * eta * invS});
        }
      }
    } else if (k == N - 1) {
      if (prob.zeroEndAN) {
        Eigen::Index cs = 0;
        std::array<value_type, 4> b, db, ddb;
        evalBasis(g[N - 1], cs, b, db, ddb);
        prob.obj.push_back({cs, b, 3.0 * h * invS});
      } else {
        for (int q = 0; q < 2; ++q) {
          const value_type eta = kGL2[q];
          Eigen::Index cs = 0;
          std::array<value_type, 4> b, db, ddb;
          evalBasis(g[N] - h * eta * eta, cs, b, db, ddb);
          prob.obj.push_back({cs, b, h * eta * invS});
        }
      }
    } else {
      for (int q = 0; q < 2; ++q) {
        Eigen::Index cs = 0;
        std::array<value_type, 4> b, db, ddb;
        evalBasis(g[k] + h * kGL2[q], cs, b, db, ddb);
        prob.obj.push_back({cs, b, 0.5 * h * invS});
      }
    }
  }

  // -------------------------------------------------------------------------
  // 2. Linear inequality rows (2nd-order constraints + endpoint compatibility)
  // -------------------------------------------------------------------------
  std::vector<LinearRow> linRows;
  linRows.reserve(static_cast<std::size_t>(N1) * 16);

  auto pushLinearRow = [&](Eigen::Index colStart, const std::array<value_type, 4>& a,
                           value_type rhs, value_type pos) -> bool {
    if (!std::isfinite(rhs)) {
      if (rhs < 0.0) {
        staticInfeasible = true;
        failPos = pos;
        return false;
      }
      return true;  // +infty bound is inactive
    }
    const value_type aNorm =
        std::max({std::abs(a[0]), std::abs(a[1]), std::abs(a[2]), std::abs(a[3])});
    if (!(aNorm > 0.0)) {
      if (rhs < -detail::kRelativeZero * std::max<value_type>(1.0, std::abs(rhs))) {
        staticInfeasible = true;
        failPos = pos;
        return false;
      }
      return true;
    }
    const value_type scale = std::max({aNorm, std::abs(rhs), value_type(1e-300)});
    const value_type invScale = 1.0 / scale;
    linRows.push_back({colStart,
                       {a[0] * invScale, a[1] * invScale, a[2] * invScale, a[3] * invScale},
                       rhs * invScale});
    return true;
  };

  // Pre-evaluate basis at all gridpoints g[0..N].
  std::vector<Eigen::Index> gridCol(static_cast<std::size_t>(N1));
  std::vector<std::array<value_type, 4>> gridB(static_cast<std::size_t>(N1));
  std::vector<std::array<value_type, 4>> gridDb(static_cast<std::size_t>(N1));
  std::vector<std::array<value_type, 4>> gridDdb(static_cast<std::size_t>(N1));
  for (Eigen::Index i = 0; i < N1; ++i) {
    const std::size_t ui = static_cast<std::size_t>(i);
    evalBasis(g[i], gridCol[ui], gridB[ui], gridDb[ui], gridDdb[ui]);
  }

  // Tightening safety factor for discretized model (zero when enforcement is disabled).
  const value_type modelTight = limitsEnforced() ? (1.0 - kModelMargin) : 1.0;

  // Gridpoint 2nd-order constraints (velocity, acceleration, torque, tool, custom) and local
  // static velocity/curvature envelope `gridEnv` (scaled by prob.xRef) for warm initialization.
  Vector gridEnv = Vector::Constant(N1, m_xCap / prob.xRef);
  for (Eigen::Index i = 0; i < N1; ++i) {
    const std::size_t ui = static_cast<std::size_t>(i);
    const Eigen::Index cs = gridCol[ui];
    const auto& b = gridB[ui];
    const auto& db = gridDb[ui];

    value_type xLo = 0.0, xHi = m_xCap;
    value_type uLo = -infty, uHi = infty;
    value_type xCurv = m_xCap;
    for (const ConstraintParams& p : m_params) {
      const value_type kappa = limitScale(p.cid, i);
      if (p.hasXbounds) {
        xLo = std::max(xLo, kappa * kappa * p.xbound[ui][0]);
        xHi = std::min(xHi, kappa * kappa * p.xbound[ui][1]);
      }
      if (p.hasUbounds) {
        uLo = std::max(uLo, kappa * p.ubound[ui][0]);
        uHi = std::min(uHi, kappa * p.ubound[ui][1]);
      }
      if (p.hasLinear()) {
        // At rest endpoints when QuinticSpline endpoint rows handle [g_0, g_1] / [g_{N-1}, g_N],
        // skip linear 2nd-order rows using the B-spline slope 0.5 x'(g_0) because QuinticSpline
        // uses a_0 = 0 (zeroEndA) or a_0 = x_1 / (2 d_0); still check static feasibility (Fc <= G).
        const bool skipEndpointU = thirdOrder && useQuintic && N >= 2 && (i == 0 || i == N);
        const Eigen::Index nr = p.G.rows();
        const value_type* fa = p.Fa.col(i).data();
        const value_type* fb = p.Fb.col(i).data();
        const value_type* fc = p.hasStaticFc() ? p.Fc.col(i).data() : nullptr;
        const value_type* gv = p.G.col(i).data();
        for (Eigen::Index r = 0; r < nr; ++r) {
          const value_type fcv = fc ? fc[r] : 0.0;
          const value_type rhs = scaledHeadroom(kappa * modelTight, gv[r], fcv);
          if (fb[r] > 0.0 && rhs > 0.0 && std::isfinite(rhs)) xCurv = std::min(xCurv, rhs / fb[r]);
          if (skipEndpointU) {
            if (rhs < -detail::kRelativeZero *
                          std::max<value_type>({1.0, std::abs(gv[r]), std::abs(fcv)})) {
              staticInfeasible = true;
              failPos = g[i];
              m_messages << "Static constraint exceeds limit at path endpoint s = " << g[i]
                         << ".\n";
              return ReturnCode::ERR_FAIL_CONTROLLABLE;
            }
            continue;
          }
          std::array<value_type, 4> a;
          const value_type cA = 0.5 * fa[r] * prob.xRef;
          const value_type cB = fb[r] * prob.xRef;
          for (int d = 0; d < 4; ++d)
            a[static_cast<std::size_t>(d)] =
                cA * db[static_cast<std::size_t>(d)] + cB * b[static_cast<std::size_t>(d)];
          if (!pushLinearRow(cs, a, rhs, g[i])) {
            m_messages << "Infeasible second-order constraint at s = " << g[i] << ".\n";
            return ReturnCode::ERR_FAIL_CONTROLLABLE;
          }
        }
      }
    }
    if (xLo > xHi * (1.0 + detail::kRelTol) + absXTol) {
      staticInfeasible = true;
      failPos = g[i];
      m_messages << "Empty velocity bounds at gridpoint " << i << ".\n";
      return ReturnCode::ERR_FAIL_CONTROLLABLE;
    }
    if (i > 0 && i < N) {
      if (xHi <= 0.0) {
        staticInfeasible = true;
        failPos = g[i];
        m_messages << "The constraints leave no positive path velocity at gridpoint " << i
                   << " (s = " << g[i]
                   << "). Check for a zero limit on a quantity that must change there.\n";
        return ReturnCode::ERR_FAIL_CONTROLLABLE;
      }
      gridEnv[i] = std::min(xHi, xCurv) / prob.xRef;
      if (std::isfinite(xHi)) {
        std::array<value_type, 4> a;
        for (int d = 0; d < 4; ++d)
          a[static_cast<std::size_t>(d)] = b[static_cast<std::size_t>(d)] * prob.xRef;
        if (!pushLinearRow(cs, a, xHi, g[i])) return ReturnCode::ERR_FAIL_CONTROLLABLE;
      }
      if (xLo > 0.0) {
        std::array<value_type, 4> a;
        for (int d = 0; d < 4; ++d)
          a[static_cast<std::size_t>(d)] = -b[static_cast<std::size_t>(d)] * prob.xRef;
        if (!pushLinearRow(cs, a, -xLo, g[i])) return ReturnCode::ERR_FAIL_CONTROLLABLE;
      }
    }
    const bool skipU = thirdOrder && useQuintic && N >= 2 && (i == 0 || i == N);
    if (!skipU) {
      if (uLo > uHi + detail::kAbsTol * std::max<value_type>(1.0, std::abs(uHi))) {
        staticInfeasible = true;
        failPos = g[i];
        m_messages << "Empty path acceleration bounds at gridpoint " << i << ".\n";
        return ReturnCode::ERR_FAIL_CONTROLLABLE;
      }
      if (uHi < kUBoundInactive) {
        std::array<value_type, 4> a;
        for (int d = 0; d < 4; ++d)
          a[static_cast<std::size_t>(d)] = 0.5 * db[static_cast<std::size_t>(d)] * prob.xRef;
        if (!pushLinearRow(cs, a, uHi * modelTight, g[i])) return ReturnCode::ERR_FAIL_CONTROLLABLE;
      }
      if (uLo > -kUBoundInactive) {
        std::array<value_type, 4> a;
        for (int d = 0; d < 4; ++d)
          a[static_cast<std::size_t>(d)] = -0.5 * db[static_cast<std::size_t>(d)] * prob.xRef;
        if (!pushLinearRow(cs, a, -uLo * modelTight, g[i]))
          return ReturnCode::ERR_FAIL_CONTROLLABLE;
      }
    }
  }

  // Sample `gridEnv` onto free-control Greville abscissae for local envelope initialization.
  prob.rEnv.resize(nFree);
  if (N >= 2) {
    gridEnv[0] = gridEnv[1];
    gridEnv[N] = gridEnv[N - 1];
    // Propagate tight curvature caps to neighbors via a light min-pass so B-spline support
    // anticipates sharp blend corners without collapsing the entire trajectory.
    Vector envWork = gridEnv;
    for (int pass = 0; pass < 2; ++pass) {
      Vector next = envWork;
      for (Eigen::Index i = 1; i < N; ++i)
        next[i] = std::min(envWork[i], std::min(envWork[i - 1], envWork[i + 1]) * 1.5);
      envWork = std::move(next);
    }
    for (Eigen::Index j = 0; j < nFree; ++j) {
      const value_type u =
          std::clamp(prob.spline.greville(j + 1), value_type(0.0), value_type(1.0));
      const value_type sPhys = s0 + u * S;
      const auto it = std::upper_bound(g.data() + 1, g.data() + N, sPhys);
      const Eigen::Index k = std::clamp<Eigen::Index>(it - g.data() - 1, 0, N - 1);
      const value_type t =
          m_deltas[k] > 0.0 ? std::clamp((sPhys - g[k]) / m_deltas[k], 0.0, 1.0) : 0.0;
      const value_type val = (1.0 - t) * envWork[k] + t * envWork[k + 1];
      prob.rEnv[j] = (std::isfinite(val) && val > 0.0) ? std::min(val, prob.rUpper[j]) : 1.0;
    }
  } else {
    prob.rEnv.setOnes();
  }

  // Interior samples for 2nd-order built-in constraints (JointVelocity, JointAcceleration,
  // TorqueCurve, ToolCurve) plus both sides of C1 internal path knots where q'' may jump.
  bool anyPosDep = false;
  for (const LinearConstraintPtr& lc : m_constraints)
    if (lc && lc->isPositionDependent()) {
      anyPosDep = true;
      break;
    }
  const int subSamples =
      m_options.samples_per_span > 0 ? m_options.samples_per_span : (anyPosDep ? 4 : 2);
  // Collect interior sample positions (s, interval k) for cheap built-in constraints.
  struct MidSample {
    Eigen::Index k;
    value_type s;
    Eigen::Index cs;
    std::array<value_type, 4> b, db, ddb;
  };
  std::vector<MidSample> midSamples;
  midSamples.reserve(static_cast<std::size_t>(N) * static_cast<std::size_t>(subSamples));
  for (Eigen::Index k = 0; k < N; ++k) {
    const value_type sA = g[k], h = m_deltas[k];
    // Add interior uniform sub-samples in (0, 1).
    for (int m = 1; m < subSamples; ++m) {
      const value_type frac = value_type(m) / subSamples;
      MidSample ms;
      ms.k = k;
      ms.s = sA + frac * h;
      evalBasis(ms.s, ms.cs, ms.b, ms.db, ms.ddb);
      midSamples.push_back(ms);
    }
    // Add any extra violation fractions discovered by limit enforcement.
    for (value_type frac : m_extraFractions[static_cast<std::size_t>(k)]) {
      MidSample ms;
      ms.k = k;
      ms.s = sA + frac * h;
      evalBasis(ms.s, ms.cs, ms.b, ms.db, ms.ddb);
      midSamples.push_back(ms);
    }
  }

  // Check if path may have C1 q'' jumps at breakpoints (only possible when !thirdOrder).
  std::vector<MidSample> leftKnotSamples;
  if (!thirdOrder) {
    if (const auto* pp = dynamic_cast<const PiecewisePolyPath*>(m_path.get())) {
      value_type maxDdq = 0.0;
      for (const Vector& d : m_ddq) maxDdq = std::max(maxDdq, d.cwiseAbs().maxCoeff());
      if (pp->numSegments() > 1 &&
          pp->derivativeJump(2) > 1e-6 * std::max(maxDdq, value_type(1e-300))) {
        for (Eigen::Index k = 0; k + 1 < N; ++k) {
          MidSample ms;
          ms.k = k;
          ms.s = g[k + 1] - detail::kOneSidedOffset * m_deltas[k];
          evalBasis(ms.s, ms.cs, ms.b, ms.db, ms.ddb);
          leftKnotSamples.push_back(ms);
        }
      }
    }
  }

  const bool epQuintic0 = thirdOrder && useQuintic && N >= 2;
  const bool epQuinticN = thirdOrder && useQuintic && N >= 2;

  // Evaluate built-in JointVelocity & JointAcceleration & TorqueCurve & ToolCurve at midSamples.
  auto evalBuiltIn2ndAt = [&](const std::vector<MidSample>& list) -> bool {
    if (list.empty()) return true;
    const Eigen::Index M = static_cast<Eigen::Index>(list.size());
    Vector sVec(M);
    for (Eigen::Index m = 0; m < M; ++m) sVec[m] = list[static_cast<std::size_t>(m)].s;
    const Vectors dqs = m_path->eval(sVec, 1);
    const Vectors ddqs = m_path->eval(sVec, 2);
    const Eigen::Index dof = m_path->dof();
    Vector lo(dof), hi(dof);

    for (std::size_t c = 0; c < m_constraints.size(); ++c) {
      const LinearConstraint& lc = *m_constraints[c];
      if (lc.order() != 2) continue;
      if (const auto* vel = detail::exactCast<constraint::JointVelocity>(lc)) {
        for (Eigen::Index m = 0; m < M; ++m) {
          const MidSample& ms = list[static_cast<std::size_t>(m)];
          const value_type kappa = std::min(limitScale(c, ms.k), limitScale(c, ms.k + 1));
          vel->limitsInto(ms.s, lo, hi);
          const Bound xb =
              detail::ConstraintAccess::velocityBound(dqs[static_cast<std::size_t>(m)], lo, hi);
          if (std::isfinite(xb[1])) {
            std::array<value_type, 4> a;
            for (int d = 0; d < 4; ++d)
              a[static_cast<std::size_t>(d)] = ms.b[static_cast<std::size_t>(d)] * prob.xRef;
            if (!pushLinearRow(ms.cs, a, kappa * kappa * xb[1], ms.s)) return false;
          }
          if (xb[0] > 0.0) {
            std::array<value_type, 4> a;
            for (int d = 0; d < 4; ++d)
              a[static_cast<std::size_t>(d)] = -ms.b[static_cast<std::size_t>(d)] * prob.xRef;
            if (!pushLinearRow(ms.cs, a, -kappa * kappa * xb[0], ms.s)) return false;
          }
        }
      } else if (const auto* acc = detail::exactCast<constraint::JointAcceleration>(lc)) {
        for (Eigen::Index m = 0; m < M; ++m) {
          const MidSample& ms = list[static_cast<std::size_t>(m)];
          if ((ms.k == 0 && epQuintic0) || (ms.k == N - 1 && epQuinticN)) continue;
          const value_type kappa =
              std::min(limitScale(c, ms.k), limitScale(c, ms.k + 1)) * modelTight;
          acc->limitsInto(ms.s, lo, hi);
          const Vector& dq = dqs[static_cast<std::size_t>(m)];
          const Vector& ddq = ddqs[static_cast<std::size_t>(m)];
          for (Eigen::Index j = 0; j < dof; ++j) {
            std::array<value_type, 4> aPos, aNeg;
            const value_type cA = 0.5 * dq[j] * prob.xRef;
            const value_type cB = ddq[j] * prob.xRef;
            for (int d = 0; d < 4; ++d) {
              const value_type v =
                  cA * ms.db[static_cast<std::size_t>(d)] + cB * ms.b[static_cast<std::size_t>(d)];
              aPos[static_cast<std::size_t>(d)] = v;
              aNeg[static_cast<std::size_t>(d)] = -v;
            }
            if (std::isfinite(hi[j]))
              if (!pushLinearRow(ms.cs, aPos, hi[j] > 0 ? kappa * hi[j] : hi[j], ms.s))
                return false;
            if (std::isfinite(lo[j]))
              if (!pushLinearRow(ms.cs, aNeg, lo[j] < 0 ? kappa * (-lo[j]) : -lo[j], ms.s))
                return false;
          }
        }
      } else if (m_torqueCurve && m_torqueCurve->ready() && m_torqueCurve->constraintId() == c) {
        const detail::TorqueCurve& tc = *m_torqueCurve;
        for (Eigen::Index m = 0; m < M; ++m) {
          const MidSample& ms = list[static_cast<std::size_t>(m)];
          if ((ms.k == 0 && epQuintic0) || (ms.k == N - 1 && epQuinticN)) continue;
          const value_type kappa =
              std::min(limitScale(c, ms.k), limitScale(c, ms.k + 1)) * modelTight;
          const auto loc = tc.locate(ms.k, ms.s - g[ms.k]);
          for (std::size_t blk = 0; blk < tc.numBlocks(); ++blk) {
            detail::TorqueCurve::Coefficients coef;
            tc.evalBlock(loc, blk, &coef, nullptr);
            const auto& lim = tc.limits(ms.k, blk);
            const Eigen::Index nb = tc.blockCount(blk);
            for (Eigen::Index j = 0; j < nb; ++j) {
              std::array<value_type, 4> aPos, aNeg;
              const value_type cA = 0.5 * coef.a[j] * prob.xRef;
              const value_type cB = coef.b[j] * prob.xRef;
              for (int d = 0; d < 4; ++d) {
                const value_type v = cA * ms.db[static_cast<std::size_t>(d)] +
                                     cB * ms.b[static_cast<std::size_t>(d)];
                aPos[static_cast<std::size_t>(d)] = v;
                aNeg[static_cast<std::size_t>(d)] = -v;
              }
              if (lim.hiMask & (1u << j)) {
                const value_type rhs = scaledHeadroom(kappa, lim.upper[j], coef.c[j]);
                if (!pushLinearRow(ms.cs, aPos, rhs, ms.s)) return false;
              }
              if (lim.loMask & (1u << j)) {
                const value_type rhs = scaledHeadroom(kappa, -lim.lower[j], -coef.c[j]);
                if (!pushLinearRow(ms.cs, aNeg, rhs, ms.s)) return false;
              }
            }
          }
        }
      } else if (m_toolCurves && m_toolCurves->find(c)) {
        const detail::ToolCurve& curve = *m_toolCurves->find(c);
        const auto qty = m_toolCurves->quantity(c);
        const bool isBox = m_toolCurves->isBox(c);
        if (qty == detail::ToolCurve::kVelocity || qty == detail::ToolCurve::kAcceleration) {
          for (Eigen::Index m = 0; m < M; ++m) {
            const MidSample& ms = list[static_cast<std::size_t>(m)];
            if (qty == detail::ToolCurve::kAcceleration &&
                ((ms.k == 0 && epQuintic0) || (ms.k == N - 1 && epQuinticN)))
              continue;
            const value_type kappa = std::min(limitScale(c, ms.k), limitScale(c, ms.k + 1));
            detail::ToolCurve::Point pt;
            curve.eval(ms.k, ms.s - g[ms.k], pt);
            if (qty == detail::ToolCurve::kVelocity) {
              value_type xHi = infty;
              if (isBox) {
                const auto* box = curve.box(detail::ToolCurve::kVelocity);
                Eigen::Vector3d lo3, hi3;
                const Eigen::Index mc = box->count();
                box->limitsInto(ms.s, lo3.head(mc), hi3.head(mc));
                for (Eigen::Index j = 0; j < mc; ++j) {
                  const value_type v = pt.d1[j];
                  if (v > 0.0 && std::isfinite(hi3[j])) {
                    const value_type lim = hi3[j] > 0.0 ? kappa * hi3[j] : hi3[j];
                    if (lim <= 0.0) {
                      staticInfeasible = true;
                      failPos = ms.s;
                      return false;
                    }
                    const value_type ratio = lim / v;
                    xHi = std::min(xHi, ratio * ratio);
                  } else if (v < 0.0 && std::isfinite(lo3[j])) {
                    const value_type lim = lo3[j] < 0.0 ? kappa * (-lo3[j]) : -lo3[j];
                    if (lim <= 0.0) {
                      staticInfeasible = true;
                      failPos = ms.s;
                      return false;
                    }
                    const value_type ratio = lim / (-v);
                    xHi = std::min(xHi, ratio * ratio);
                  }
                }
              } else if (curve.velocity()) {
                const value_type lim = kappa * curve.velocity()->limitAt(ms.s);
                const value_type nrm2 = pt.d1.squaredNorm();
                if (std::isfinite(lim) && nrm2 > 0.0) xHi = (lim * lim) / nrm2;
              }
              if (std::isfinite(xHi)) {
                std::array<value_type, 4> a;
                for (int d = 0; d < 4; ++d)
                  a[static_cast<std::size_t>(d)] = ms.b[static_cast<std::size_t>(d)] * prob.xRef;
                if (!pushLinearRow(ms.cs, a, xHi, ms.s)) return false;
              }
            } else {
              // Tool acceleration (linear in r: d1 * (0.5 x') + d2 * x).
              const value_type kAcc = kappa * modelTight;
              if (isBox) {
                const auto* box = curve.box(detail::ToolCurve::kAcceleration);
                Eigen::Vector3d lo3, hi3;
                const Eigen::Index mc = box->count();
                box->limitsInto(ms.s, lo3.head(mc), hi3.head(mc));
                for (Eigen::Index j = 0; j < mc; ++j) {
                  std::array<value_type, 4> aPos, aNeg;
                  const value_type cA = 0.5 * pt.d1[j] * prob.xRef;
                  const value_type cB = pt.d2[j] * prob.xRef;
                  for (int d = 0; d < 4; ++d) {
                    const value_type v = cA * ms.db[static_cast<std::size_t>(d)] +
                                         cB * ms.b[static_cast<std::size_t>(d)];
                    aPos[static_cast<std::size_t>(d)] = v;
                    aNeg[static_cast<std::size_t>(d)] = -v;
                  }
                  if (std::isfinite(hi3[j]))
                    if (!pushLinearRow(ms.cs, aPos, hi3[j] > 0.0 ? kAcc * hi3[j] : hi3[j], ms.s))
                      return false;
                  if (std::isfinite(lo3[j]))
                    if (!pushLinearRow(ms.cs, aNeg, lo3[j] < 0.0 ? kAcc * (-lo3[j]) : -lo3[j],
                                       ms.s))
                      return false;
                }
              } else if (curve.acceleration()) {
                const value_type lim = kAcc * curve.acceleration()->limitAt(ms.s);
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
                      std::array<value_type, 4> aPos, aNeg;
                      for (int d = 0; d < 4; ++d) {
                        const value_type v = (0.5 * fa * ms.db[static_cast<std::size_t>(d)] +
                                              fb * ms.b[static_cast<std::size_t>(d)]) *
                                             prob.xRef;
                        aPos[static_cast<std::size_t>(d)] = v;
                        aNeg[static_cast<std::size_t>(d)] = -v;
                      }
                      if (!pushLinearRow(ms.cs, aPos, lim, ms.s)) return false;
                      if (!pushLinearRow(ms.cs, aNeg, lim, ms.s)) return false;
                    } else {
                      const Eigen::Vector3d e2 = perp / nPerp;
                      const auto& poly = detail::ToolCurve::unitPolygon2D();
                      const value_type rhs = lim * poly.radius;
                      const value_type d1e1 = e1.dot(pt.d1), d1e2 = e2.dot(pt.d1);
                      const value_type d2e1 = e1.dot(pt.d2), d2e2 = e2.dot(pt.d2);
                      for (Eigen::Index f = 0; f < poly.normals.rows(); ++f) {
                        const value_type nx = poly.normals(f, 0), ny = poly.normals(f, 1);
                        const value_type cA = 0.5 * (nx * d1e1 + ny * d1e2) * prob.xRef;
                        const value_type cB = (nx * d2e1 + ny * d2e2) * prob.xRef;
                        std::array<value_type, 4> aPos, aNeg;
                        for (int d = 0; d < 4; ++d) {
                          const value_type v = cA * ms.db[static_cast<std::size_t>(d)] +
                                               cB * ms.b[static_cast<std::size_t>(d)];
                          aPos[static_cast<std::size_t>(d)] = v;
                          aNeg[static_cast<std::size_t>(d)] = -v;
                        }
                        if (!pushLinearRow(ms.cs, aPos, rhs, ms.s)) return false;
                        if (!pushLinearRow(ms.cs, aNeg, rhs, ms.s)) return false;
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
    return true;
  };
  if (!evalBuiltIn2ndAt(midSamples) || !evalBuiltIn2ndAt(leftKnotSamples)) {
    m_messages << "Infeasible second-order constraint inside interval.\n";
    return ReturnCode::ERR_FAIL_CONTROLLABLE;
  }

  // Endpoint QuinticSpline monotonicity/domain rows on [g_0, g_1] and [g_{N-1}, g_N]:
  //   zeroEndA0:  0 <= a_1 <= (2/3) x_1 / d_0
  //  !zeroEndA0:  a_1 <= x_1 / d_0   (ensures QuinticSpline discriminant 5/12 x - a_1 d_0/3 > 0)
  // and symmetrically at g_{N-1}.
  if (epQuintic0) {
    const value_type d0 = m_deltas[0];
    const Eigen::Index cs = gridCol[1];
    const auto& b1 = gridB[1];
    const auto& db1 = gridDb[1];
    const value_type gammaMax = prob.zeroEndA0 ? kEndGammaMax : value_type(1.0);
    std::array<value_type, 4> aHi, aLo;
    for (int d = 0; d < 4; ++d) {
      const std::size_t ud = static_cast<std::size_t>(d);
      aHi[ud] = (0.5 * db1[ud] - (gammaMax / d0) * b1[ud]) * prob.xRef;
      aLo[ud] = -0.5 * db1[ud] * prob.xRef;
    }
    pushLinearRow(cs, aHi, 0.0, g[1]);
    if (prob.zeroEndA0) pushLinearRow(cs, aLo, 0.0, g[1]);
  }
  if (epQuinticN) {
    const value_type dLast = m_deltas[N - 1];
    const std::size_t idx = static_cast<std::size_t>(N - 1);
    const Eigen::Index cs = gridCol[idx];
    const auto& bE = gridB[idx];
    const auto& dbE = gridDb[idx];
    const value_type gammaMax = prob.zeroEndAN ? kEndGammaMax : value_type(1.0);
    std::array<value_type, 4> aHi, aLo;
    for (int d = 0; d < 4; ++d) {
      const std::size_t ud = static_cast<std::size_t>(d);
      aHi[ud] = (-0.5 * dbE[ud] - (gammaMax / dLast) * bE[ud]) * prob.xRef;
      aLo[ud] = 0.5 * dbE[ud] * prob.xRef;
    }
    pushLinearRow(cs, aHi, 0.0, g[N - 1]);
    if (prob.zeroEndAN) pushLinearRow(cs, aLo, 0.0, g[N - 1]);
  }

  // Group linear rows by colStart into contiguous SoA arrays for SIMD accumulation.
  const Eigen::Index numGroups = nFree - 3;
  prob.nLin = static_cast<Eigen::Index>(linRows.size());
  prob.linGroupBegin.assign(static_cast<std::size_t>(numGroups + 1), 0);
  for (const LinearRow& row : linRows)
    ++prob.linGroupBegin[static_cast<std::size_t>(row.colStart + 1)];
  for (Eigen::Index grp = 0; grp < numGroups; ++grp)
    prob.linGroupBegin[static_cast<std::size_t>(grp + 1)] +=
        prob.linGroupBegin[static_cast<std::size_t>(grp)];
  std::vector<Eigen::Index> cursor(prob.linGroupBegin.begin(), prob.linGroupBegin.end() - 1);
  for (int d = 0; d < 4; ++d) prob.linA[d].resize(static_cast<std::size_t>(prob.nLin));
  prob.linRhs.resize(static_cast<std::size_t>(prob.nLin));
  for (const LinearRow& row : linRows) {
    const std::size_t dst =
        static_cast<std::size_t>(cursor[static_cast<std::size_t>(row.colStart)]++);
    for (int d = 0; d < 4; ++d) prob.linA[d][dst] = row.a[static_cast<std::size_t>(d)];
    prob.linRhs[dst] = row.rhs;
  }

  // -------------------------------------------------------------------------
  // 3. Nonlinear third-order constraints (jerk, torque rate, tool jerk, custom)
  // -------------------------------------------------------------------------
  prob.nlSamples.clear();
  prob.nlPairs.clear();
  prob.nNl = 0;
  prob.epSamples.clear();
  prob.epRows.clear();
  prob.nEp = 0;

  if (thirdOrder) {
    const Eigen::Index dof = m_path->dof();
    const value_type xRef32 = prob.xRef * std::sqrt(prob.xRef);
    const value_type xRef12 = std::sqrt(prob.xRef);

    // Check JointJerk static feasibility (lo <= hi and moving joint with zero jerk limit).
    if (!m_jointJerkConstraints.empty()) {
      Vector lo(dof), hi(dof);
      for (std::size_t c : m_jointJerkConstraints) {
        const auto& jc = static_cast<const constraint::JointJerk&>(*m_constraints[c]);
        for (Eigen::Index k = 0; k < N; ++k) {
          jc.limitsInto(g[k] + 0.5 * m_deltas[k], lo, hi);
          if ((lo.array() > hi.array()).any()) {
            staticInfeasible = true;
            failPos = g[k];
            m_messages << "TimeOpt: infeasible joint jerk limits.\n";
            return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
          }
          for (Eigen::Index j = 0; j < dof; ++j)
            if (lo[j] == 0.0 && hi[j] == 0.0 &&
                (m_dq[static_cast<std::size_t>(k)][j] != 0.0 ||
                 m_dq[static_cast<std::size_t>(k + 1)][j] != 0.0)) {
              staticInfeasible = true;
              failPos = g[k];
              m_messages << "Joint " << j << " moves but its jerk limit is zero.\n";
              return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
            }
        }
      }
    }

    auto addNlPair = [&](const std::array<value_type, 4>& pRaw, value_type eRaw,
                         value_type rhsHiRaw, bool hasHi, value_type rhsLoRaw, bool hasLo,
                         value_type pos) -> bool {
      if (hasHi && !std::isfinite(rhsHiRaw)) {
        if (rhsHiRaw < 0.0) {
          staticInfeasible = true;
          failPos = pos;
          return false;
        }
        hasHi = false;
      }
      if (hasLo && !std::isfinite(rhsLoRaw)) {
        if (rhsLoRaw < 0.0) {
          staticInfeasible = true;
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
          staticInfeasible = true;
          failPos = pos;
          return false;
        }
        return true;
      }
      value_type scale = std::max({pNorm, std::abs(eRaw), value_type(1e-300)});
      if (hasHi) scale = std::max(scale, std::abs(rhsHiRaw));
      if (hasLo) scale = std::max(scale, std::abs(rhsLoRaw));
      const value_type invScale = 1.0 / scale;
      NonlinearRowPair pair;
      for (int d = 0; d < 4; ++d)
        pair.p[static_cast<std::size_t>(d)] = pRaw[static_cast<std::size_t>(d)] * invScale;
      pair.e = eRaw * invScale;
      pair.rhsHi = hasHi ? rhsHiRaw * invScale : infty;
      pair.rhsLo = hasLo ? rhsLoRaw * invScale : infty;
      pair.hasHi = hasHi;
      pair.hasLo = hasLo;
      prob.nlPairs.push_back(pair);
      prob.nNl += (hasHi ? 1 : 0) + (hasLo ? 1 : 0);
      return true;
    };

    // Helper: add all third-order rows at one strictly interior point `s` of interval `k`.
    Vector jLo(dof), jHi(dof);
    auto addIntervalPoint3rd =
        [&](Eigen::Index k, value_type s, Eigen::Index cs, const std::array<value_type, 4>& b,
            const std::array<value_type, 4>& db, const std::array<value_type, 4>& ddb,
            const Vector& dq, const Vector& ddq, const Vector& dddq,
            int sideFlag /* 0=start, 1=end, -1=interior */) -> bool {
      const std::size_t rowBegin = prob.nlPairs.size();

      // 1. JointJerk constraints (combined tightly across all JointJerk constraints).
      if (!m_jointJerkConstraints.empty()) {
        jLo.setConstant(-infty);
        jHi.setConstant(infty);
        Vector tLo(dof), tHi(dof);
        for (std::size_t c : m_jointJerkConstraints) {
          const auto& jc = static_cast<const constraint::JointJerk&>(*m_constraints[c]);
          const value_type kappa =
              (sideFlag == 0   ? limitScale(c, k)
               : sideFlag == 1 ? limitScale(c, k + 1)
                               : std::min(limitScale(c, k), limitScale(c, k + 1))) *
              modelTight;
          jc.limitsInto(s, tLo, tHi);
          for (Eigen::Index j = 0; j < dof; ++j) {
            jLo[j] = std::max(jLo[j], tLo[j] < 0 ? kappa * tLo[j] : tLo[j]);
            jHi[j] = std::min(jHi[j], tHi[j] > 0 ? kappa * tHi[j] : tHi[j]);
          }
        }
        for (Eigen::Index j = 0; j < dof; ++j) {
          const value_type cA = 0.5 * dq[j] * xRef32;
          const value_type cB = 1.5 * ddq[j] * xRef32;
          const value_type cC = dddq[j] * xRef32;
          std::array<value_type, 4> p;
          for (int d = 0; d < 4; ++d) {
            const std::size_t ud = static_cast<std::size_t>(d);
            p[ud] = cA * ddb[ud] + cB * db[ud] + cC * b[ud];
          }
          if (!addNlPair(p, 0.0, jHi[j], std::isfinite(jHi[j]), -jLo[j], std::isfinite(jLo[j]), s))
            return false;
        }
      }

      // 2. Surrogate-backed general third-order constraints (TorqueCurve rate, ToolCurve jerk).
      for (std::size_t c : m_generalThirdOrderConstraints) {
        const value_type kappa =
            (sideFlag == 0   ? limitScale(c, k)
             : sideFlag == 1 ? limitScale(c, k + 1)
                             : std::min(limitScale(c, k), limitScale(c, k + 1))) *
            modelTight;
        if (onTorqueRate(c)) {
          const detail::TorqueCurve& tc = *m_torqueCurve;
          const auto loc = tc.locate(k, s - g[k]);
          for (std::size_t blk = 0; blk < tc.numBlocks(); ++blk) {
            detail::TorqueCurve::RateCoefficients rc;
            tc.evalBlock(loc, blk, nullptr, nullptr, &rc, nullptr);
            const auto& lim = tc.rateLimits(k, blk);
            const Eigen::Index nb = tc.blockCount(blk);
            for (Eigen::Index j = 0; j < nb; ++j) {
              const value_type cA = 0.5 * rc.a[j] * xRef32;
              const value_type cB = 0.5 * rc.p[j] * xRef32;
              const value_type cC = rc.q[j] * xRef32;
              std::array<value_type, 4> p;
              for (int d = 0; d < 4; ++d) {
                const std::size_t ud = static_cast<std::size_t>(d);
                p[ud] = cA * ddb[ud] + cB * db[ud] + cC * b[ud];
              }
              const bool hasHi = (lim.hiMask & (1u << j)) != 0;
              const bool hasLo = (lim.loMask & (1u << j)) != 0;
              if (!addNlPair(p, rc.r[j] * xRef12, hasHi ? kappa * lim.upper[j] : infty, hasHi,
                             hasLo ? kappa * (-lim.lower[j]) : infty, hasLo, s))
                return false;
            }
          }
        } else if (onToolCurve(c)) {
          const detail::ToolCurve& curve = *m_toolCurves->find(c);
          detail::ToolCurve::Point pt;
          curve.eval(k, s - g[k], pt);
          if (m_toolCurves->isBox(c)) {
            const auto* box = curve.box(detail::ToolCurve::kJerk);
            Eigen::Vector3d lo3, hi3;
            const Eigen::Index m = box->count();
            box->limitsInto(s, lo3.head(m), hi3.head(m));
            for (Eigen::Index j = 0; j < m; ++j) {
              const value_type cA = 0.5 * pt.d1[j] * xRef32;
              const value_type cB = 1.5 * pt.d2[j] * xRef32;
              const value_type cC = pt.d3[j] * xRef32;
              std::array<value_type, 4> p;
              for (int d = 0; d < 4; ++d) {
                const std::size_t ud = static_cast<std::size_t>(d);
                p[ud] = cA * ddb[ud] + cB * db[ud] + cC * b[ud];
              }
              if (!addNlPair(p, 0.0, hi3[j] > 0 ? kappa * hi3[j] : hi3[j], std::isfinite(hi3[j]),
                             lo3[j] < 0 ? kappa * (-lo3[j]) : -lo3[j], std::isfinite(lo3[j]), s))
                return false;
            }
          } else if (curve.jerk()) {
            const value_type lim = kappa * curve.jerk()->limitAt(s);
            if (std::isfinite(lim)) {
              const auto& poly = detail::ToolCurve::unitPolyhedron3D();
              const value_type rhs = lim * poly.radius;
              for (Eigen::Index f = 0; f < poly.normals.rows(); ++f) {
                const Eigen::Vector3d nrm = poly.normals.row(f).transpose();
                const value_type fa = nrm.dot(pt.d1), fb = 3.0 * nrm.dot(pt.d2),
                                 fc = nrm.dot(pt.d3);
                const value_type cA = 0.5 * fa * xRef32;
                const value_type cB = 0.5 * fb * xRef32;
                const value_type cC = fc * xRef32;
                std::array<value_type, 4> p;
                for (int d = 0; d < 4; ++d) {
                  const std::size_t ud = static_cast<std::size_t>(d);
                  p[ud] = cA * ddb[ud] + cB * db[ud] + cC * b[ud];
                }
                // unitPolyhedron3D() stores one normal per antipodal pair -> enforce both +/- sides.
                if (!addNlPair(p, 0.0, rhs, true, rhs, true, s)) return false;
              }
            }
          }
        }
      }

      // 3. Non-curve general third-order constraints evaluated at interval endpoints.
      if (sideFlag == 0 || sideFlag == 1) {
        for (const ThirdOrderParams& tp : m_thirdOrderParams) {
          const value_type kappa =
              (sideFlag == 0 ? limitScale(tp.cid, k) : limitScale(tp.cid, k + 1)) * modelTight;
          const std::size_t idx = static_cast<std::size_t>(2 * k + sideFlag);
          const Vector &Fa = tp.Fa[idx], &Fb = tp.Fb[idx], &Fc = tp.Fc[idx], &Fe = tp.Fe[idx],
                       &Fd = tp.Fd[idx], &G = tp.G[idx];
          for (Eigen::Index r = 0; r < G.size(); ++r) {
            if (!std::isfinite(G[r])) {
              if (G[r] < 0.0) {
                staticInfeasible = true;
                failPos = s;
                return false;
              }
              continue;
            }
            const value_type rhs = scaledHeadroom(kappa, G[r], Fd[r]);
            const value_type cA = 0.5 * Fa[r] * xRef32;
            const value_type cB = 0.5 * Fb[r] * xRef32;
            const value_type cC = Fc[r] * xRef32;
            std::array<value_type, 4> p;
            for (int d = 0; d < 4; ++d) {
              const std::size_t ud = static_cast<std::size_t>(d);
              p[ud] = cA * ddb[ud] + cB * db[ud] + cC * b[ud];
            }
            if (!addNlPair(p, Fe[r] * xRef12, rhs, true, infty, false, s)) return false;
          }
        }
      }

      if (prob.nlPairs.size() > rowBegin)
        prob.nlSamples.push_back({cs, b, rowBegin, prob.nlPairs.size()});
      return true;
    };

    // Add third-order constraints at gridpoints. Always emit g_k+ (k > 0); only also emit
    // g_{k+1}- when q''' jumps across g_{k+1}, a limit step occurs there, or non-curve
    // third-order interval params are present (avoids duplicating identical interior rows).
    const bool hasNonCurve3rd = !m_thirdOrderParams.empty();
    for (Eigen::Index k = 0; k < N; ++k) {
      const std::size_t uk = static_cast<std::size_t>(k);
      // Start side g_k+ (skip k == 0 since x(g_0) = 0; handled by endpoint QuinticSpline rows)
      if (k > 0) {
        if (!addIntervalPoint3rd(k, g[k] + detail::kOneSidedOffset * m_deltas[k], gridCol[uk],
                                 gridB[uk], gridDb[uk], gridDdb[uk], m_dq[uk], m_ddq[uk],
                                 m_dddqStart[uk], 0)) {
          m_messages << "TimeOpt: infeasible third-order constraint at s = " << g[k] << ".\n";
          return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
        }
      }
      // End side g_{k+1}- (skip k == N - 1 since x(g_N) = 0; skip k == 0 if epQuintic0)
      if (k + 1 < N && !(k == 0 && epQuintic0)) {
        const std::size_t uk1 = static_cast<std::size_t>(k + 1);
        const value_type dddRef =
            std::max({m_dddqEnd[uk].cwiseAbs().maxCoeff(), m_dddqStart[uk1].cwiseAbs().maxCoeff(),
                      value_type(1e-300)});
        const bool dddJumps =
            (m_dddqEnd[uk] - m_dddqStart[uk1]).cwiseAbs().maxCoeff() > 1e-10 * dddRef;
        const bool needLeftSide = hasNonCurve3rd || dddJumps || m_limitSteps->stepsAt(k + 1);
        if (needLeftSide) {
          if (!addIntervalPoint3rd(k, g[k + 1] - detail::kOneSidedOffset * m_deltas[k],
                                   gridCol[uk1], gridB[uk1], gridDb[uk1], gridDdb[uk1], m_dq[uk1],
                                   m_ddq[uk1], m_dddqEnd[uk], 1)) {
            m_messages << "TimeOpt: infeasible third-order constraint at s = " << g[k + 1] << ".\n";
            return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
          }
        }
      }
    }

    // Add interior midSamples for third-order constraints (skip end intervals handled by epQuintic).
    if (!midSamples.empty()) {
      std::vector<std::size_t> activeIdx;
      activeIdx.reserve(midSamples.size());
      for (std::size_t m = 0; m < midSamples.size(); ++m) {
        const Eigen::Index k = midSamples[m].k;
        if ((k == 0 && epQuintic0) || (k == N - 1 && epQuinticN)) continue;
        activeIdx.push_back(m);
      }
      if (!activeIdx.empty()) {
        const Eigen::Index M = static_cast<Eigen::Index>(activeIdx.size());
        Vector sVec(M);
        for (Eigen::Index i = 0; i < M; ++i)
          sVec[i] = midSamples[activeIdx[static_cast<std::size_t>(i)]].s;
        const Vectors dqs = m_path->eval(sVec, 1);
        const Vectors ddqs = m_path->eval(sVec, 2);
        const Vectors dddqs = m_path->eval(sVec, 3);
        for (Eigen::Index i = 0; i < M; ++i) {
          const MidSample& ms = midSamples[activeIdx[static_cast<std::size_t>(i)]];
          const std::size_t ui = static_cast<std::size_t>(i);
          if (!addIntervalPoint3rd(ms.k, ms.s, ms.cs, ms.b, ms.db, ms.ddb, dqs[ui], ddqs[ui],
                                   dddqs[ui], -1)) {
            m_messages << "TimeOpt: infeasible third-order constraint inside interval " << ms.k
                       << ".\n";
            return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
          }
        }
      }
    }

    // Add exact QuinticSpline endpoint 2nd-order and 3rd-order constraints for [g_0, g_1]
    // and [g_{N-1}, g_N] grouped into EndpointSamples (one evalEndpointQuintic per theta).
    auto addEndpointQuinticRows = [&](bool isStart) -> bool {
      const Eigen::Index k = isStart ? 0 : (N - 1);
      const Eigen::Index knotIdx = isStart ? 1 : (N - 1);
      const std::size_t uKnot = static_cast<std::size_t>(knotIdx);
      const bool zeroA0 = isStart ? prob.zeroEndA0 : prob.zeroEndAN;
      const value_type D = m_deltas[k];
      const Eigen::Index cs = gridCol[uKnot];
      std::array<value_type, 4> bx, ba;
      const value_type aSign = isStart ? 0.5 : -0.5;
      for (int d = 0; d < 4; ++d) {
        const std::size_t ud = static_cast<std::size_t>(d);
        bx[ud] = gridB[uKnot][ud] * prob.xRef;
        ba[ud] = aSign * gridDb[uKnot][ud] * prob.xRef;
      }

      // Time fractions theta from the rest end (0 = rest end, 1 = interior knot), plus any
      // violation fractions reported by limit enforcement on interval k.
      std::vector<value_type> thetas = {0.0, 0.35, 0.5, 0.65, 1.0};
      for (value_type frac : m_extraFractions[static_cast<std::size_t>(k)]) {
        const value_type th = isStart ? frac : (1.0 - frac);
        if (th > 0.02 && th < 0.98) thetas.push_back(th);
      }
      const std::size_t nTh = thetas.size();
      Vector sV(static_cast<Eigen::Index>(nTh));
      for (std::size_t ti = 0; ti < nTh; ++ti) {
        const value_type th = thetas[ti];
        if (th <= 0.0)
          sV[static_cast<Eigen::Index>(ti)] =
              isStart ? (g[0] + detail::kOneSidedOffset * D) : (g[N] - detail::kOneSidedOffset * D);
        else if (th >= 1.0)
          sV[static_cast<Eigen::Index>(ti)] = isStart ? (g[1] - detail::kOneSidedOffset * D)
                                                      : (g[N - 1] + detail::kOneSidedOffset * D);
        else
          sV[static_cast<Eigen::Index>(ti)] = isStart ? (g[0] + th * D) : (g[N] - th * D);
      }
      const Vectors dqs = m_path->eval(sV, 1);
      const Vectors ddqs = m_path->eval(sV, 2);
      const Vectors dddqs = m_path->eval(sV, 3);
      const value_type sddSign = isStart ? 1.0 : -1.0;

      auto pushEp2nd = [&](value_type Fa, value_type Fb, value_type rhs, value_type pos) -> bool {
        if (!std::isfinite(rhs)) {
          if (rhs < 0.0) {
            staticInfeasible = true;
            failPos = pos;
            return false;
          }
          return true;
        }
        const value_type mag = std::abs(Fa) * (prob.xRef / D) + std::abs(Fb) * prob.xRef;
        if (!(mag > 0.0)) {
          if (rhs < -detail::kRelativeZero * std::max<value_type>(1.0, std::abs(rhs))) {
            staticInfeasible = true;
            failPos = pos;
            return false;
          }
          return true;
        }
        const value_type scale = std::max({std::abs(rhs), mag, value_type(1e-300)});
        const value_type invScale = 1.0 / scale;
        prob.epRows.push_back(
            {true, sddSign * Fa * invScale, Fb * invScale, 0.0, 0.0, rhs * invScale});
        ++prob.nEp;
        return true;
      };

      auto pushEp3rd = [&](value_type Fa, value_type Fb, value_type Fc, value_type Fe,
                           value_type rhs, value_type pos) -> bool {
        if (!std::isfinite(rhs)) {
          if (rhs < 0.0) {
            staticInfeasible = true;
            failPos = pos;
            return false;
          }
          return true;
        }
        const value_type mag = std::abs(Fa) * (xRef32 / (D * D)) + std::abs(Fb) * (xRef32 / D) +
                               std::abs(Fc) * xRef32 + std::abs(Fe) * xRef12;
        if (!(mag > 0.0)) {
          if (rhs < -detail::kRelativeZero * std::max<value_type>(1.0, std::abs(rhs))) {
            staticInfeasible = true;
            failPos = pos;
            return false;
          }
          return true;
        }
        const value_type scale = std::max({std::abs(rhs), mag, value_type(1e-300)});
        const value_type invScale = 1.0 / scale;
        prob.epRows.push_back({false, Fa * invScale, sddSign * Fb * invScale, Fc * invScale,
                               Fe * invScale, rhs * invScale});
        ++prob.nEp;
        return true;
      };

      Vector tLo(dof), tHi(dof);
      for (std::size_t ti = 0; ti < nTh; ++ti) {
        const value_type th = thetas[ti];
        const value_type sp = sV[static_cast<Eigen::Index>(ti)];
        const std::size_t rowBegin = prob.epRows.size();

        // 2nd-order QuinticSpline constraints at interior time fractions (and at th == 0 when
        // !zeroA0 so a_0 = x/(2D) respects acceleration/torque/tool limits at the rest end).
        if ((th > 0.0 && th < 1.0) || (!zeroA0 && th == 0.0)) {
          for (std::size_t c = 0; c < m_constraints.size(); ++c) {
            const LinearConstraint& lc = *m_constraints[c];
            if (lc.order() != 2) continue;
            const value_type kappa = std::min(limitScale(c, k), limitScale(c, k + 1)) * modelTight;
            if (const auto* acc = detail::exactCast<constraint::JointAcceleration>(lc)) {
              acc->limitsInto(sp, tLo, tHi);
              for (Eigen::Index j = 0; j < dof; ++j) {
                const value_type fa = dqs[ti][j], fb = ddqs[ti][j];
                if (std::isfinite(tHi[j]))
                  if (!pushEp2nd(fa, fb, tHi[j] > 0.0 ? kappa * tHi[j] : tHi[j], sp)) return false;
                if (std::isfinite(tLo[j]))
                  if (!pushEp2nd(-fa, -fb, tLo[j] < 0.0 ? kappa * (-tLo[j]) : -tLo[j], sp))
                    return false;
              }
            } else if (m_torqueCurve && m_torqueCurve->ready() &&
                       m_torqueCurve->constraintId() == c) {
              const detail::TorqueCurve& tc = *m_torqueCurve;
              const auto loc = tc.locate(k, sp - g[k]);
              for (std::size_t blk = 0; blk < tc.numBlocks(); ++blk) {
                detail::TorqueCurve::Coefficients coef;
                tc.evalBlock(loc, blk, &coef, nullptr);
                const auto& lim = tc.limits(k, blk);
                const Eigen::Index nb = tc.blockCount(blk);
                for (Eigen::Index j = 0; j < nb; ++j) {
                  if (lim.hiMask & (1u << j)) {
                    const value_type rhs = scaledHeadroom(kappa, lim.upper[j], coef.c[j]);
                    if (!pushEp2nd(coef.a[j], coef.b[j], rhs, sp)) return false;
                  }
                  if (lim.loMask & (1u << j)) {
                    const value_type rhs = scaledHeadroom(kappa, -lim.lower[j], -coef.c[j]);
                    if (!pushEp2nd(-coef.a[j], -coef.b[j], rhs, sp)) return false;
                  }
                }
              }
            } else if (m_toolCurves && m_toolCurves->find(c) &&
                       m_toolCurves->quantity(c) == detail::ToolCurve::kAcceleration) {
              const detail::ToolCurve& curve = *m_toolCurves->find(c);
              detail::ToolCurve::Point pt;
              curve.eval(k, sp - g[k], pt);
              if (m_toolCurves->isBox(c)) {
                const auto* box = curve.box(detail::ToolCurve::kAcceleration);
                Eigen::Vector3d lo3, hi3;
                const Eigen::Index mc = box->count();
                box->limitsInto(sp, lo3.head(mc), hi3.head(mc));
                for (Eigen::Index j = 0; j < mc; ++j) {
                  if (std::isfinite(hi3[j]))
                    if (!pushEp2nd(pt.d1[j], pt.d2[j], hi3[j] > 0.0 ? kappa * hi3[j] : hi3[j], sp))
                      return false;
                  if (std::isfinite(lo3[j]))
                    if (!pushEp2nd(-pt.d1[j], -pt.d2[j], lo3[j] < 0.0 ? kappa * (-lo3[j]) : -lo3[j],
                                   sp))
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
                      if (!pushEp2nd(fa, fb, lim, sp)) return false;
                      if (!pushEp2nd(-fa, -fb, lim, sp)) return false;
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
                        if (!pushEp2nd(fa, fb, rhs, sp)) return false;
                        if (!pushEp2nd(-fa, -fb, rhs, sp)) return false;
                      }
                    }
                  }
                }
              }
            } else {
              // Fallback for general/custom 2nd-order linear constraints (or non-curve torque/tool).
              for (const ConstraintParams& p : m_params) {
                if (p.cid != c || !p.hasLinear()) continue;
                const Eigen::Index node = (th < 0.5) ? (isStart ? 0 : N) : knotIdx;
                const Eigen::Index nr = p.G.rows();
                const value_type* fa = p.Fa.col(node).data();
                const value_type* fb = p.Fb.col(node).data();
                const value_type* fc = p.hasStaticFc() ? p.Fc.col(node).data() : nullptr;
                const value_type* gv = p.G.col(node).data();
                for (Eigen::Index r = 0; r < nr; ++r) {
                  const value_type rhs = scaledHeadroom(kappa, gv[r], fc ? fc[r] : 0.0);
                  if (!pushEp2nd(fa[r], fb[r], rhs, sp)) return false;
                }
              }
            }
          }
        }

        // 3rd-order QuinticSpline constraints at rest end (0), midpoint (0.5), interior knot (1),
        // and any extra violation fractions.
        if (th == 0.0 || th == 0.5 || th == 1.0 || ti >= 5) {
          if (!m_jointJerkConstraints.empty()) {
            jLo.setConstant(-infty);
            jHi.setConstant(infty);
            for (std::size_t c : m_jointJerkConstraints) {
              const auto& jc = static_cast<const constraint::JointJerk&>(*m_constraints[c]);
              const value_type kappa =
                  std::min(limitScale(c, k), limitScale(c, k + 1)) * modelTight;
              jc.limitsInto(sp, tLo, tHi);
              for (Eigen::Index j = 0; j < dof; ++j) {
                jLo[j] = std::max(jLo[j], tLo[j] < 0 ? kappa * tLo[j] : tLo[j]);
                jHi[j] = std::min(jHi[j], tHi[j] > 0 ? kappa * tHi[j] : tHi[j]);
              }
            }
            for (Eigen::Index j = 0; j < dof; ++j) {
              const value_type fa = dqs[ti][j], fb = 3.0 * ddqs[ti][j], fc = dddqs[ti][j];
              if (std::isfinite(jHi[j]))
                if (!pushEp3rd(fa, fb, fc, 0.0, jHi[j], sp)) return false;
              if (std::isfinite(jLo[j]))
                if (!pushEp3rd(-fa, -fb, -fc, 0.0, -jLo[j], sp)) return false;
            }
          }
          // Surrogate-backed general 3rd-order constraints (TorqueCurve rate, ToolCurve jerk).
          for (std::size_t c : m_generalThirdOrderConstraints) {
            const value_type kappa = std::min(limitScale(c, k), limitScale(c, k + 1)) * modelTight;
            if (onTorqueRate(c)) {
              const detail::TorqueCurve& tc = *m_torqueCurve;
              const auto loc = tc.locate(k, sp - g[k]);
              for (std::size_t blk = 0; blk < tc.numBlocks(); ++blk) {
                detail::TorqueCurve::RateCoefficients rc;
                tc.evalBlock(loc, blk, nullptr, nullptr, &rc, nullptr);
                const auto& lim = tc.rateLimits(k, blk);
                const Eigen::Index nb = tc.blockCount(blk);
                for (Eigen::Index j = 0; j < nb; ++j) {
                  if (lim.hiMask & (1u << j))
                    if (!pushEp3rd(rc.a[j], rc.p[j], rc.q[j], rc.r[j], kappa * lim.upper[j], sp))
                      return false;
                  if (lim.loMask & (1u << j))
                    if (!pushEp3rd(-rc.a[j], -rc.p[j], -rc.q[j], -rc.r[j], kappa * (-lim.lower[j]),
                                   sp))
                      return false;
                }
              }
            } else if (onToolCurve(c)) {
              const detail::ToolCurve& curve = *m_toolCurves->find(c);
              detail::ToolCurve::Point pt;
              curve.eval(k, sp - g[k], pt);
              if (m_toolCurves->isBox(c)) {
                const auto* box = curve.box(detail::ToolCurve::kJerk);
                Eigen::Vector3d lo3, hi3;
                const Eigen::Index m = box->count();
                box->limitsInto(sp, lo3.head(m), hi3.head(m));
                for (Eigen::Index j = 0; j < m; ++j) {
                  if (std::isfinite(hi3[j]))
                    if (!pushEp3rd(pt.d1[j], 3.0 * pt.d2[j], pt.d3[j], 0.0,
                                   hi3[j] > 0.0 ? kappa * hi3[j] : hi3[j], sp))
                      return false;
                  if (std::isfinite(lo3[j]))
                    if (!pushEp3rd(-pt.d1[j], -3.0 * pt.d2[j], -pt.d3[j], 0.0,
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
                    const value_type fa = nrm.dot(pt.d1), fb = 3.0 * nrm.dot(pt.d2),
                                     fc = nrm.dot(pt.d3);
                    if (!pushEp3rd(fa, fb, fc, 0.0, rhs, sp)) return false;
                    if (!pushEp3rd(-fa, -fb, -fc, 0.0, rhs, sp)) return false;
                  }
                }
              }
            }
          }
          // Non-curve general 3rd-order constraints at interval ends.
          if (th == 0.0 || th == 1.0) {
            const int side = (isStart ? (th == 0.0 ? 0 : 1) : (th == 0.0 ? 1 : 0));
            const std::size_t idx = static_cast<std::size_t>(2 * k + side);
            for (const ThirdOrderParams& tp : m_thirdOrderParams) {
              const value_type kappa =
                  std::min(limitScale(tp.cid, k), limitScale(tp.cid, k + 1)) * modelTight;
              const Vector &Fa = tp.Fa[idx], &Fb = tp.Fb[idx], &Fc = tp.Fc[idx], &Fe = tp.Fe[idx],
                           &Fd = tp.Fd[idx], &G = tp.G[idx];
              for (Eigen::Index r = 0; r < G.size(); ++r) {
                const value_type rhs = scaledHeadroom(kappa, G[r], Fd[r]);
                if (!pushEp3rd(Fa[r], Fb[r], Fc[r], Fe[r], rhs, sp)) return false;
              }
            }
          }
        }
        if (prob.epRows.size() > rowBegin)
          prob.epSamples.push_back(
              {isStart, zeroA0, cs, bx, ba, D, th, rowBegin, prob.epRows.size()});
      }
      return true;
    };

    if (epQuintic0 && !addEndpointQuinticRows(true)) {
      m_messages << "TimeOpt: infeasible third-order constraint at start interval.\n";
      return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
    }
    if (epQuinticN && !addEndpointQuinticRows(false)) {
      m_messages << "TimeOpt: infeasible third-order constraint at end interval.\n";
      return ReturnCode::ERR_FAIL_JERK_REFINEMENT;
    }
  }

  return ReturnCode::OK;
}

bool TimeOptCore::findInitialFeasible(const Problem& prob, Vector& r, bool& infeasible,
                                      value_type& failPos) {
  infeasible = false;
  failPos = m_data.gridpoints[0];
  const Eigen::Index nFree = prob.nFree;
  const Eigen::Index numGroups = nFree - 3;

  // Check if all linear & nonlinear RHS values are strictly positive (rest-feasible fast path).
  // Note: endpoint monotonicity rows have rhs == 0, which are homogeneous in r and satisfied
  // whenever the seed profile has 0 < a_1 < (2/3) x_1 / d_0 and 0 < -a_{N-1} < (2/3) x_{N-1} / d_{N-1}.
  bool hasNonPosRhs = false;
  for (Eigen::Index i = 0; i < prob.nLin; ++i) {
    if (prob.linRhs[static_cast<std::size_t>(i)] < 0.0) {
      hasNonPosRhs = true;
      break;
    }
  }
  if (!hasNonPosRhs) {
    for (const NonlinearRowPair& pr : prob.nlPairs) {
      if ((pr.hasHi && pr.rhsHi <= 0.0) || (pr.hasLo && pr.rhsLo <= 0.0)) {
        hasNonPosRhs = true;
        break;
      }
    }
  }
  if (!hasNonPosRhs) {
    for (const EndpointRow& ep : prob.epRows) {
      if (ep.rhs <= 0.0) {
        hasNonPosRhs = true;
        break;
      }
    }
  }

  // Construct a smooth positive seed profile rSeed using Greville abscissae:
  // g(u) = (4 u (1 - u))^p with p = 1.15 gives x(0)=x(1)=0 and strictly interior
  // endpoint slope a_1 / (x_1 / d_0) ~ 0.575 in (0, 2/3) for any grid grading!
  Vector rSeed(nFree);
  for (Eigen::Index j = 0; j < nFree; ++j) {
    const value_type u =
        std::clamp(prob.spline.greville(j + 1), value_type(1e-6), value_type(1.0 - 1e-6));
    const value_type arch = 4.0 * u * (1.0 - u);
    rSeed[j] = std::pow(std::max(arch, 1e-12), 1.15);
  }

  // Try warm-starting from previous enforcement solve if on the same grid and strictly feasible
  // after scaling.
  auto maxFeasibleScale = [&](const Vector& seed) -> value_type {
    value_type alphaMax = infty;
    for (Eigen::Index j = 0; j < nFree; ++j)
      if (seed[j] > 0.0 && std::isfinite(prob.rUpper[j]))
        alphaMax = std::min(alphaMax, prob.rUpper[j] / seed[j]);
    for (Eigen::Index grp = 0; grp < numGroups; ++grp) {
      const Eigen::Index r0 = prob.linGroupBegin[static_cast<std::size_t>(grp)];
      const Eigen::Index r1 = prob.linGroupBegin[static_cast<std::size_t>(grp + 1)];
      const value_type* rs = seed.data() + grp;
      for (Eigen::Index row = r0; row < r1; ++row) {
        const std::size_t ur = static_cast<std::size_t>(row);
        const value_type val = prob.linA[0][ur] * rs[0] + prob.linA[1][ur] * rs[1] +
                               prob.linA[2][ur] * rs[2] + prob.linA[3][ur] * rs[3];
        const value_type rhs = prob.linRhs[ur];
        if (rhs <= 0.0) {
          // Homogeneous constraint (e.g. endpoint monotonicity) must hold strictly on seed!
          if (!(val < -1e-14)) return 0.0;
        } else if (val > 0.0) {
          alphaMax = std::min(alphaMax, rhs / val);
        }
      }
    }
    for (const NonlinearSample& ns : prob.nlSamples) {
      const value_type* rs = seed.data() + ns.colStart;
      const value_type xi = dot4(ns.b.data(), rs);
      if (!(xi > 0.0)) return 0.0;
      const value_type si = std::sqrt(xi);
      for (std::size_t idx = ns.rowBegin; idx < ns.rowEnd; ++idx) {
        const NonlinearRowPair& pr = prob.nlPairs[idx];
        const value_type pDot = dot4(pr.p.data(), rs);
        auto boundAlpha = [&](value_type sign, value_type rhs) {
          if (!(rhs > 0.0)) {
            alphaMax = 0.0;
            return;
          }
          // Need: sqrt(alpha) * si * (alpha * sign * pDot + sign * e) < rhs.
          const value_type c3 = sign * pDot * si;
          const value_type c1 = sign * pr.e * si;
          if (c3 > 0.0) alphaMax = std::min(alphaMax, std::pow(0.5 * rhs / c3, 2.0 / 3.0));
          if (c1 > 0.0) {
            const value_type t = 0.5 * rhs / c1;
            alphaMax = std::min(alphaMax, t * t);
          }
        };
        if (pr.hasHi) boundAlpha(1.0, pr.rhsHi);
        if (pr.hasLo) boundAlpha(-1.0, pr.rhsLo);
      }
    }
    for (const EndpointSample& es : prob.epSamples) {
      const value_type* rs = seed.data() + es.colStart;
      const value_type x = dot4(es.bx.data(), rs);
      const value_type a = dot4(es.ba.data(), rs);
      const EndpointKinematics ek = evalEndpointQuintic(es.D, es.theta, x, a, es.zeroA0);
      if (!ek.valid) return 0.0;
      for (std::size_t idx = es.rowBegin; idx < es.rowEnd; ++idx) {
        const EndpointRow& ep = prob.epRows[idx];
        if (!(ep.rhs > 0.0)) return 0.0;
        if (ep.isSecondOrder) {
          // Homogeneous scaling: sdd ~ alpha, sd^2 ~ alpha.
          const value_type val = ep.Fa * ek.sdd + ep.Fb * ek.sd * ek.sd;
          if (val > 0.0) alphaMax = std::min(alphaMax, ep.rhs / val);
        } else {
          // Homogeneous scaling: sd ~ alpha^0.5, sdd ~ alpha, sddd ~ alpha^1.5.
          const value_type c3 =
              ep.Fa * ek.sddd + ep.Fb * ek.sd * ek.sdd + ep.Fc * ek.sd * ek.sd * ek.sd;
          const value_type c1 = ep.Fe * ek.sd;
          if (c3 > 0.0) alphaMax = std::min(alphaMax, std::pow(0.5 * ep.rhs / c3, 2.0 / 3.0));
          if (c1 > 0.0) {
            const value_type t = 0.5 * ep.rhs / c1;
            alphaMax = std::min(alphaMax, t * t);
          }
        }
      }
    }
    return alphaMax;
  };

  auto quickObj = [&](const Vector& rc) -> value_type {
    value_type f = 0.0;
    for (const ObjSample& os : prob.obj) {
      const value_type x = dot4(os.b.data(), rc.data() + os.span);
      if (!(x > 0.0)) return infty;
      f += os.w / std::sqrt(x);
    }
    return f;
  };

  if (!hasNonPosRhs) {
    // Prefer warm start from previous solve if available and feasible when scaled.
    if (m_solveIndex > 0 && m_prevNFree == nFree && m_prevR.size() == nFree) {
      Vector warm = m_prevR * (m_prevXRef / prob.xRef);
      const value_type aWarm = maxFeasibleScale(warm);
      if (std::isfinite(aWarm) && aWarm > 0.0) {
        r = warm * std::min<value_type>(0.85 * aWarm, 0.99);
        return true;
      }
    }
    Vector bestInit;
    value_type bestInitF = infty;
    const value_type aSeed = maxFeasibleScale(rSeed);
    if (std::isfinite(aSeed) && aSeed > 0.0) {
      bestInit = rSeed * (0.5 * aSeed);
      bestInitF = quickObj(bestInit);
    }
    // Also try a locally shaped seed following `prob.rEnv` (essential on long blended paths
    // where a single sharp corner would otherwise crush a uniform arch seed by 10^4x).
    // Smooth in log-space so r'' stays gentle, and only adopt when meaningfully shorter.
    if (prob.rEnv.size() == nFree && nFree >= 8) {
      Vector logEnv(nFree);
      const value_type envFloor = 1e-12 * std::max<value_type>(1e-300, prob.rEnv.maxCoeff());
      for (Eigen::Index j = 0; j < nFree; ++j)
        logEnv[j] = std::log(std::max(prob.rEnv[j], envFloor));
      const value_type l0 = logEnv.head(4).minCoeff();
      const value_type l1 = logEnv.tail(4).minCoeff();
      for (Eigen::Index j = 0; j < 4; ++j) logEnv[j] = l0;
      for (Eigen::Index j = nFree - 4; j < nFree; ++j) logEnv[j] = l1;
      for (int pass = 0; pass < 4; ++pass) {
        Vector sm = logEnv;
        for (Eigen::Index j = 4; j + 4 < nFree; ++j)
          sm[j] = 0.25 * logEnv[j - 1] + 0.5 * logEnv[j] + 0.25 * logEnv[j + 1];
        logEnv = std::move(sm);
      }
      Vector rEnvSeed(nFree);
      for (Eigen::Index j = 0; j < nFree; ++j) rEnvSeed[j] = rSeed[j] * std::exp(logEnv[j]);
      const value_type aEnv = maxFeasibleScale(rEnvSeed);
      if (std::isfinite(aEnv) && aEnv > 0.0) {
        Vector cand = rEnvSeed * (0.25 * aEnv);
        const value_type candF = quickObj(cand);
        if (candF < 0.7 * bestInitF) {
          bestInit = std::move(cand);
          bestInitF = candF;
        }
      }
    }
    if (bestInit.size() == nFree) {
      r = std::move(bestInit);
      return true;
    }
  }

  // General Phase-I feasibility solver (handles constraints that exclude rest at interior points,
  // e.g., x_min(s) > 0, asymmetric acceleration bounds, or gravity exceeding torque without motion).
  // Minimize smooth squared-hinge violation:
  //   Phi(r) = 0.5 * sum_j max(0, c_j(r) + eps)^2
  // via damped banded Gauss-Newton (reusing BandedCholesky4!).
  r = rSeed;
  const value_type epsTarget = 1e-4;
  std::vector<value_type> Hbuf(static_cast<std::size_t>(nFree) * 4, 0.0);
  Vector grad(nFree), dr(nFree);
  m_chol.resize(nFree);

  auto evalViol = [&](const Vector& rc, value_type& maxC, value_type& worstS, value_type& phi,
                      Vector* outGrad, std::vector<value_type>* outH) {
    maxC = -infty;
    worstS = m_data.gridpoints[0];
    phi = 0.0;
    if (outGrad) outGrad->setZero();
    if (outH) std::fill(outH->begin(), outH->end(), 0.0);

    for (Eigen::Index j = 0; j < nFree; ++j) {
      if (!(rc[j] > 0.0)) {
        maxC = infty;
        phi = infty;
        return;
      }
      const value_type cUb = rc[j] - prob.rUpper[j];
      if (cUb > maxC) maxC = cUb;
      if (cUb + epsTarget > 0.0) {
        const value_type v = cUb + epsTarget;
        phi += 0.5 * v * v;
        if (outGrad) (*outGrad)[j] += v;
        if (outH) (*outH)[static_cast<std::size_t>(j) * 4] += 1.0;
      }
    }

    for (Eigen::Index grp = 0; grp < numGroups; ++grp) {
      const Eigen::Index r0 = prob.linGroupBegin[static_cast<std::size_t>(grp)];
      const Eigen::Index r1 = prob.linGroupBegin[static_cast<std::size_t>(grp + 1)];
      const value_type* rs = rc.data() + grp;
      for (Eigen::Index row = r0; row < r1; ++row) {
        const std::size_t ur = static_cast<std::size_t>(row);
        const value_type a[4] = {prob.linA[0][ur], prob.linA[1][ur], prob.linA[2][ur],
                                 prob.linA[3][ur]};
        const value_type c = dot4(a, rs) - prob.linRhs[ur];
        if (c > maxC) {
          maxC = c;
          worstS = m_data.gridpoints[std::min<Eigen::Index>(grp + 1, m_N)];
        }
        const value_type v = c + epsTarget;
        if (v > 0.0) {
          phi += 0.5 * v * v;
          if (outGrad)
            for (int d = 0; d < 4; ++d) (*outGrad)[grp + d] += v * a[d];
          if (outH) addSymRank1(outH->data(), grp, 1.0, a);
        }
      }
    }

    for (const NonlinearSample& ns : prob.nlSamples) {
      const value_type* rs = rc.data() + ns.colStart;
      const value_type xi = dot4(ns.b.data(), rs);
      if (!(xi > 0.0)) {
        maxC = infty;
        phi = infty;
        return;
      }
      const value_type si = std::sqrt(xi);
      const value_type inv2s = 0.5 / si;
      for (std::size_t idx = ns.rowBegin; idx < ns.rowEnd; ++idx) {
        const NonlinearRowPair& pr = prob.nlPairs[idx];
        const value_type psi = dot4(pr.p.data(), rs) + pr.e;
        auto handleSide = [&](value_type sign, value_type rhs) {
          const value_type c = sign * si * psi - rhs;
          if (c > maxC) {
            maxC = c;
            worstS = m_data.gridpoints[std::min<Eigen::Index>(ns.colStart + 1, m_N)];
          }
          const value_type v = c + epsTarget;
          if (v > 0.0) {
            phi += 0.5 * v * v;
            if (outGrad || outH) {
              value_type g4[4];
              const value_type wB = sign * psi * inv2s;
              const value_type wP = sign * si;
              for (int d = 0; d < 4; ++d)
                g4[d] =
                    wP * pr.p[static_cast<std::size_t>(d)] + wB * ns.b[static_cast<std::size_t>(d)];
              if (outGrad)
                for (int d = 0; d < 4; ++d) (*outGrad)[ns.colStart + d] += v * g4[d];
              if (outH) addSymRank1(outH->data(), ns.colStart, 1.0, g4);
            }
          }
        };
        if (pr.hasHi) handleSide(1.0, pr.rhsHi);
        if (pr.hasLo) handleSide(-1.0, pr.rhsLo);
      }
    }

    for (const EndpointSample& es : prob.epSamples) {
      const value_type* rs = rc.data() + es.colStart;
      const value_type x = dot4(es.bx.data(), rs);
      const value_type a = dot4(es.ba.data(), rs);
      const EndpointKinematics ek = evalEndpointQuintic(es.D, es.theta, x, a, es.zeroA0);
      if (!ek.valid) {
        maxC = infty;
        phi = infty;
        return;
      }
      const value_type epPos = es.isStart ? m_data.gridpoints[0] : m_data.gridpoints[m_N];
      for (std::size_t idx = es.rowBegin; idx < es.rowEnd; ++idx) {
        const EndpointRow& ep = prob.epRows[idx];
        const value_type val = ep.isSecondOrder ? (ep.Fa * ek.sdd + ep.Fb * ek.sd * ek.sd)
                                                : (ep.Fa * ek.sddd + ep.Fb * ek.sd * ek.sdd +
                                                   ep.Fc * ek.sd * ek.sd * ek.sd + ep.Fe * ek.sd);
        const value_type c = val - ep.rhs;
        if (c > maxC) {
          maxC = c;
          worstS = epPos;
        }
        const value_type v = c + epsTarget;
        if (v > 0.0) {
          phi += 0.5 * v * v;
          if (outGrad || outH) {
            value_type dcdx = 0.0, dcda = 0.0;
            if (ep.isSecondOrder) {
              dcdx = ep.Fa * ek.dsdd_dx + 2.0 * ep.Fb * ek.sd * ek.dsd_dx;
              dcda = ep.Fa * ek.dsdd_da + 2.0 * ep.Fb * ek.sd * ek.dsd_da;
            } else {
              const value_type dcdsd = ep.Fb * ek.sdd + 3.0 * ep.Fc * ek.sd * ek.sd + ep.Fe;
              const value_type dcdsdd = ep.Fb * ek.sd;
              dcdx = ep.Fa * ek.dsddd_dx + dcdsd * ek.dsd_dx + dcdsdd * ek.dsdd_dx;
              dcda = ep.Fa * ek.dsddd_da + dcdsd * ek.dsd_da + dcdsdd * ek.dsdd_da;
            }
            value_type g4[4];
            for (int d = 0; d < 4; ++d)
              g4[d] = dcdx * es.bx[static_cast<std::size_t>(d)] +
                      dcda * es.ba[static_cast<std::size_t>(d)];
            if (outGrad)
              for (int d = 0; d < 4; ++d) (*outGrad)[es.colStart + d] += v * g4[d];
            if (outH) addSymRank1(outH->data(), es.colStart, 1.0, g4);
          }
        }
      }
    }
  };

  for (int it = 0; it < 40; ++it) {
    value_type maxC = 0, worstS = 0, phi = 0;
    evalViol(r, maxC, worstS, phi, &grad, &Hbuf);
    failPos = worstS;
    if (maxC < -1e-9) return true;  // strictly interior feasible point found!

    value_type reg = 1e-6;
    bool factored = false;
    for (int tries = 0; tries < 8; ++tries) {
      m_chol.loadFrom(Hbuf, reg);
      if (m_chol.factorize(1e-16)) {
        factored = true;
        break;
      }
      reg *= 10.0;
    }
    if (!factored) break;
    dr = -grad;
    m_chol.solveInPlace(dr);

    value_type alpha = 1.0;
    for (Eigen::Index j = 0; j < nFree; ++j)
      alpha = std::min(alpha, maxStepPositive(r[j], dr[j], 0.95));
    bool accepted = false;
    for (int ls = 0; ls < 16; ++ls) {
      Vector rTrial = r + alpha * dr;
      value_type maxCT = 0, worstST = 0, phiT = 0;
      evalViol(rTrial, maxCT, worstST, phiT, nullptr, nullptr);
      if (phiT < phi) {
        r = std::move(rTrial);
        accepted = true;
        break;
      }
      alpha *= 0.5;
    }
    if (!accepted) break;
  }

  value_type maxC = 0, worstS = 0, phi = 0;
  evalViol(r, maxC, worstS, phi, nullptr, nullptr);
  failPos = worstS;
  if (maxC < -1e-12) return true;
  infeasible = true;
  return false;
}

ReturnCode TimeOptCore::solveIPM(const Problem& prob, Vector& r) {
  const Eigen::Index n = prob.nFree;
  const Eigen::Index numGroups = n - 3;
  const Eigen::Index nLin = prob.nLin;
  const Eigen::Index nNl = prob.nNl;
  const Eigen::Index nEp = prob.nEp;
  const Eigen::Index mTotal = nLin + nNl + nEp;
  const Eigen::Index nComp = mTotal + 2 * n;  // mTotal inequalities + n lower + n upper bounds

  // Margins and positive Lagrange multipliers.
  Vector mLin(nLin), lamLin(nLin);
  Vector mNl(nNl), lamNl(nNl);
  Vector mEp(nEp), lamEp(nEp);
  Vector zLo(n), zHi(n);

  // Per-iteration scratch buffers.
  Vector gradF(n), rDual(n), rhs(n), drAff(n), dr(n);
  Vector dmLinAff(nLin), dlamLinAff(nLin), dmLin(nLin), dlamLin(nLin);
  Vector dmNlAff(nNl), dlamNlAff(nNl), dmNl(nNl), dlamNl(nNl);
  Vector dmEpAff(nEp), dlamEpAff(nEp), dmEp(nEp), dlamEp(nEp);
  Vector dzLoAff(n), dzHiAff(n), dzLo(n), dzHi(n);
  std::vector<value_type> Hgn(static_cast<std::size_t>(n) * 4);
  std::vector<value_type> Hexact(static_cast<std::size_t>(n) * 4);

  // Cache of nonlinear constraint gradients (4 values per scalar nonlinear inequality).
  std::vector<std::array<value_type, 4>> nlGrad(static_cast<std::size_t>(nNl));
  std::vector<Eigen::Index> nlCol(static_cast<std::size_t>(nNl));
  std::vector<std::array<value_type, 4>> epGrad(static_cast<std::size_t>(nEp));
  std::vector<Eigen::Index> epCol(static_cast<std::size_t>(nEp));

  m_chol.resize(n);

  // Evaluate objective f(r) and optionally gradient/Hessian; returns false if any x_q <= 0.
  auto evalObjective = [&](const Vector& rc, value_type& fOut, Vector* gOut,
                           std::vector<value_type>* Hout) -> bool {
    fOut = 0.0;
    if (gOut) gOut->setZero();
    for (const ObjSample& os : prob.obj) {
      const value_type* rs = rc.data() + os.span;
      const value_type x = dot4(os.b.data(), rs);
      if (!(x > 0.0)) return false;
      const value_type invSqrt = 1.0 / std::sqrt(x);
      const value_type fTerm = os.w * invSqrt;
      fOut += fTerm;
      if (gOut) {
        const value_type invX = 1.0 / x;
        const value_type gScale = -0.5 * fTerm * invX;
        value_type* gDst = gOut->data() + os.span;
        for (int d = 0; d < 4; ++d) gDst[d] += gScale * os.b[static_cast<std::size_t>(d)];
        if (Hout) {
          const value_type hScale = 0.75 * fTerm * invX * invX;
          addSymRank1(Hout->data(), os.span, hScale, os.b.data());
        }
      }
    }
    return std::isfinite(fOut);
  };

  // Evaluate linear constraint margins at `rc`; returns false if any margin <= minMargin.
  auto evalLinearMargins = [&](const Vector& rc, Vector& ml, value_type minMargin) -> bool {
    for (Eigen::Index grp = 0; grp < numGroups; ++grp) {
      const Eigen::Index r0 = prob.linGroupBegin[static_cast<std::size_t>(grp)];
      const Eigen::Index r1 = prob.linGroupBegin[static_cast<std::size_t>(grp + 1)];
      const value_type* rs = rc.data() + grp;
      const value_type r0v = rs[0], r1v = rs[1], r2v = rs[2], r3v = rs[3];
      for (Eigen::Index row = r0; row < r1; ++row) {
        const std::size_t ur = static_cast<std::size_t>(row);
        const value_type m = prob.linRhs[ur] - (prob.linA[0][ur] * r0v + prob.linA[1][ur] * r1v +
                                                prob.linA[2][ur] * r2v + prob.linA[3][ur] * r3v);
        if (!(m > minMargin)) return false;
        ml[row] = m;
      }
    }
    return true;
  };

  // Evaluate nonlinear (interior 3rd-order + grouped endpoint QuinticSpline) margins at `rc`.
  auto evalNonlinearMargins = [&](const Vector& rc, Vector& mnl, Vector& mep,
                                  value_type minMargin) -> bool {
    Eigen::Index nlIdx = 0;
    for (const NonlinearSample& ns : prob.nlSamples) {
      const value_type* rs = rc.data() + ns.colStart;
      const value_type xi = dot4(ns.b.data(), rs);
      if (!(xi > 0.0)) return false;
      const value_type si = std::sqrt(xi);
      for (std::size_t idx = ns.rowBegin; idx < ns.rowEnd; ++idx) {
        const NonlinearRowPair& pr = prob.nlPairs[idx];
        const value_type psi = dot4(pr.p.data(), rs) + pr.e;
        const value_type val = si * psi;
        if (pr.hasHi) {
          const value_type m = pr.rhsHi - val;
          if (!(m > minMargin)) return false;
          mnl[nlIdx++] = m;
        }
        if (pr.hasLo) {
          const value_type m = pr.rhsLo + val;
          if (!(m > minMargin)) return false;
          mnl[nlIdx++] = m;
        }
      }
    }
    Eigen::Index epIdx = 0;
    for (const EndpointSample& es : prob.epSamples) {
      const value_type* rs = rc.data() + es.colStart;
      const value_type x = dot4(es.bx.data(), rs);
      const value_type a = dot4(es.ba.data(), rs);
      const EndpointKinematics ek = evalEndpointQuintic(es.D, es.theta, x, a, es.zeroA0);
      if (!ek.valid) return false;
      for (std::size_t idx = es.rowBegin; idx < es.rowEnd; ++idx) {
        const EndpointRow& ep = prob.epRows[idx];
        const value_type val = ep.isSecondOrder ? (ep.Fa * ek.sdd + ep.Fb * ek.sd * ek.sd)
                                                : (ep.Fa * ek.sddd + ep.Fb * ek.sd * ek.sdd +
                                                   ep.Fc * ek.sd * ek.sd * ek.sd + ep.Fe * ek.sd);
        const value_type m = ep.rhs - val;
        if (!(m > minMargin)) return false;
        mep[epIdx++] = m;
      }
    }
    return true;
  };

  auto checkVarBounds = [&](const Vector& rc, value_type minMargin) -> bool {
    for (Eigen::Index j = 0; j < n; ++j)
      if (!(rc[j] > minMargin) || !(prob.rUpper[j] - rc[j] > minMargin)) return false;
    return true;
  };

  // Initialize margins & perfectly centered dual multipliers (scale-invariant in fCur).
  value_type fCur = 0.0;
  if (!evalObjective(r, fCur, &gradF, nullptr) || !checkVarBounds(r, 0.0) ||
      !evalLinearMargins(r, mLin, 0.0) || !evalNonlinearMargins(r, mNl, mEp, 0.0)) {
    m_messages << "TimeOpt: initial point is not strictly feasible.\n";
    return hasThirdOrderConstraints() ? ReturnCode::ERR_FAIL_JERK_REFINEMENT
                                      : ReturnCode::ERR_FAIL_CONTROLLABLE;
  }

  const value_type mu0 = std::max<value_type>(
      1e-300, 0.25 * fCur / static_cast<value_type>(std::max<Eigen::Index>(nComp, 1)));
  for (Eigen::Index i = 0; i < nLin; ++i) lamLin[i] = mu0 / mLin[i];
  for (Eigen::Index i = 0; i < nNl; ++i) lamNl[i] = mu0 / mNl[i];
  for (Eigen::Index i = 0; i < nEp; ++i) lamEp[i] = mu0 / mEp[i];
  for (Eigen::Index j = 0; j < n; ++j) {
    zLo[j] = mu0 / r[j];
    const value_type vHi = prob.rUpper[j] - r[j];
    zHi[j] = std::isfinite(vHi) ? (mu0 / vHi) : 0.0;
  }

  // Track the shortest strictly feasible iterate (per paper Sec. III-C).
  Vector bestR = r;
  value_type bestF = fCur;
  value_type prevF = infty;
  int smallGainCount = 0;

  const value_type tol = std::max<value_type>(m_options.tolerance, 1e-10);
  const int maxIter = m_options.max_iterations;
  const bool hasNonlinear = (nNl + nEp) > 0;
  constexpr value_type kTau = 0.995;

  Vector rTrial(n), mLinT(nLin), mNlT(nNl), mEpT(nEp);

  m_lastIterations = 0;
  for (int iter = 0; iter < maxIter; ++iter) {
    m_lastIterations = iter + 1;

    // 1. Evaluate objective gradient, Hessian, and constraint derivatives / Hessians + dual residual.
    std::fill(Hgn.begin(), Hgn.end(), 0.0);
    if (!evalObjective(r, fCur, &gradF, &Hgn)) break;
    if (fCur < bestF) {
      bestF = fCur;
      bestR = r;
    }

    // Current complementarity mu.
    value_type compSum = 0.0;
    for (Eigen::Index i = 0; i < nLin; ++i) compSum += mLin[i] * lamLin[i];
    for (Eigen::Index i = 0; i < nNl; ++i) compSum += mNl[i] * lamNl[i];
    for (Eigen::Index i = 0; i < nEp; ++i) compSum += mEp[i] * lamEp[i];
    for (Eigen::Index j = 0; j < n; ++j) {
      compSum += r[j] * zLo[j];
      const value_type vHi = prob.rUpper[j] - r[j];
      if (std::isfinite(vHi)) compSum += vHi * zHi[j];
    }
    const value_type mu = compSum / static_cast<value_type>(nComp);

    // Dual stationarity residual rDual = gradF - zLo + zHi + J^T * lam.
    rDual = gradF;
    for (Eigen::Index j = 0; j < n; ++j) {
      rDual[j] -= zLo[j];
      value_type diagAdd = zLo[j] / r[j];
      const value_type vHi = prob.rUpper[j] - r[j];
      if (std::isfinite(vHi)) {
        rDual[j] += zHi[j];
        diagAdd += zHi[j] / vHi;
      }
      Hgn[static_cast<std::size_t>(j) * 4] += diagAdd;
    }

    // Linear constraint Gauss-Newton contributions + dual residual (single fused SIMD pass).
    for (Eigen::Index grp = 0; grp < numGroups; ++grp) {
      const Eigen::Index r0 = prob.linGroupBegin[static_cast<std::size_t>(grp)];
      const Eigen::Index r1 = prob.linGroupBegin[static_cast<std::size_t>(grp + 1)];
      if (r0 == r1) continue;
      accumulateLinearGroupAndDual(prob.linA[0].data(), prob.linA[1].data(), prob.linA[2].data(),
                                   prob.linA[3].data(), lamLin.data(), mLin.data(), r0, r1,
                                   Hgn.data() + grp * 4, rDual.data() + grp);
    }

    // Nonlinear constraint Jacobians + Gauss-Newton & exact Hessian + dual residual.
    if (hasNonlinear) std::fill(Hexact.begin(), Hexact.end(), 0.0);
    {
      Eigen::Index nlIdx = 0;
      for (const NonlinearSample& ns : prob.nlSamples) {
        const value_type* rs = r.data() + ns.colStart;
        const value_type xi = dot4(ns.b.data(), rs);
        const value_type si = std::sqrt(xi);
        const value_type inv2s = 0.5 / si;
        const value_type inv4s3 = 0.25 / (xi * si);
        for (std::size_t idx = ns.rowBegin; idx < ns.rowEnd; ++idx) {
          const NonlinearRowPair& pr = prob.nlPairs[idx];
          const value_type psi = dot4(pr.p.data(), rs) + pr.e;
          auto accumSide = [&](value_type sign) {
            const Eigen::Index row = nlIdx++;
            const std::size_t ur = static_cast<std::size_t>(row);
            nlCol[ur] = ns.colStart;
            const value_type wP = sign * si;
            const value_type wB = sign * psi * inv2s;
            const value_type lam = lamNl[row];
            value_type g4[4];
            for (int d = 0; d < 4; ++d) {
              const std::size_t ud = static_cast<std::size_t>(d);
              g4[d] = wP * pr.p[ud] + wB * ns.b[ud];
              nlGrad[ur][ud] = g4[d];
              rDual[ns.colStart + d] += lam * g4[d];
            }
            const value_type wGN = lam / mNl[row];
            addSymRank1(Hgn.data(), ns.colStart, wGN, g4);
            // Exact constraint Hessian: lam * (sign/(2s)(p b^T + b p^T) - sign*psi/(4 s^3) b b^T)
            addSymRank2(Hexact.data(), ns.colStart, lam * sign * inv2s, pr.p.data(), ns.b.data());
            addSymRank1(Hexact.data(), ns.colStart, -lam * sign * psi * inv4s3, ns.b.data());
          };
          if (pr.hasHi) accumSide(1.0);
          if (pr.hasLo) accumSide(-1.0);
        }
      }
      Eigen::Index epIdx = 0;
      for (const EndpointSample& es : prob.epSamples) {
        const value_type* rs = r.data() + es.colStart;
        const value_type x = dot4(es.bx.data(), rs);
        const value_type a = dot4(es.ba.data(), rs);
        const EndpointKinematics ek = evalEndpointQuintic(es.D, es.theta, x, a, es.zeroA0);
        for (std::size_t idx = es.rowBegin; idx < es.rowEnd; ++idx) {
          const Eigen::Index e = epIdx++;
          const std::size_t ue = static_cast<std::size_t>(e);
          epCol[ue] = es.colStart;
          const EndpointRow& ep = prob.epRows[idx];
          value_type dcdx = 0.0, dcda = 0.0;
          if (ep.isSecondOrder) {
            dcdx = ep.Fa * ek.dsdd_dx + 2.0 * ep.Fb * ek.sd * ek.dsd_dx;
            dcda = ep.Fa * ek.dsdd_da + 2.0 * ep.Fb * ek.sd * ek.dsd_da;
          } else {
            const value_type dcdsd = ep.Fb * ek.sdd + 3.0 * ep.Fc * ek.sd * ek.sd + ep.Fe;
            const value_type dcdsdd = ep.Fb * ek.sd;
            dcdx = ep.Fa * ek.dsddd_dx + dcdsd * ek.dsd_dx + dcdsdd * ek.dsdd_dx;
            dcda = ep.Fa * ek.dsddd_da + dcdsd * ek.dsd_da + dcdsdd * ek.dsdd_da;
          }
          const value_type lam = lamEp[e];
          value_type g4[4];
          for (int d = 0; d < 4; ++d) {
            const std::size_t ud = static_cast<std::size_t>(d);
            g4[d] = dcdx * es.bx[ud] + dcda * es.ba[ud];
            epGrad[ue][ud] = g4[d];
            rDual[es.colStart + d] += lam * g4[d];
          }
          addSymRank1(Hgn.data(), es.colStart, lam / mEp[e], g4);
        }
      }
    }

    // Check KKT convergence: require BOTH small complementarity gap AND Euler-weighted dual
    // stationarity. Because f(r) = sum w_q x_q^{-1/2} is homogeneous of degree -1/2,
    // sum_j (-gradF_j) * r_j == 0.5 * f(r) identically, so sum_j |rDual_j| * r_j / (0.5 * f)
    // is exactly 1.0 when lam = 0 and measures relative dual error weighted by duration impact
    // without letting a single slow corner drown out fast segments.
    const value_type relGap = compSum / std::max<value_type>(1e-300, std::abs(fCur));
    value_type dualEnergy = 0.0;
    for (Eigen::Index j = 0; j < n; ++j) dualEnergy += std::abs(rDual[j]) * r[j];
    const value_type relDual = dualEnergy / std::max<value_type>(1e-300, 0.5 * std::abs(fCur));
    const value_type dualTol = std::max<value_type>(4.0 * tol, 1e-4);
    if (iter > 0) {
      const value_type relGain = (prevF - fCur) / std::max<value_type>(1e-300, std::abs(prevF));
      if (relGap <= tol && relDual <= dualTol) break;
      if (relGain >= 0.0 && relGain <= 0.05 * tol && relGap <= 5.0 * tol &&
          relDual <= 5.0 * dualTol) {
        if (++smallGainCount >= 2) break;
      } else {
        smallGainCount = 0;
      }
    }
    prevF = fCur;

    // 2. Banded Cholesky factorization (try exact Lagrangian Hessian first; fall back to
    // guaranteed-SPD Gauss-Newton if indefinite). Reused for BOTH predictor and corrector!
    value_type diagScale = 0.0;
    for (Eigen::Index j = 0; j < n; ++j)
      diagScale = std::max(diagScale, std::abs(Hgn[static_cast<std::size_t>(j) * 4]));
    diagScale = std::max<value_type>(diagScale, 1e-300);
    const value_type baseReg = 1e-12 * diagScale;

    auto factorizeGN = [&]() -> bool {
      value_type reg = baseReg;
      for (int tries = 0; tries < 8; ++tries) {
        m_chol.loadFrom(Hgn, reg);
        if (m_chol.factorize(1e-18 * diagScale)) return true;
        reg = std::max(reg * 100.0, 1e-10 * diagScale);
      }
      return false;
    };

    bool factored = false;
    bool usedExact = false;
    if (hasNonlinear) {
      for (std::size_t i = 0; i < Hexact.size(); ++i) Hexact[i] += Hgn[i];
      m_chol.loadFrom(Hexact, baseReg);
      factored = m_chol.factorize(1e-18 * diagScale);
      usedExact = factored;
    }
    if (!factored) factored = factorizeGN();
    if (!factored) break;

    // 3. Predictor (affine-scaling direction targeting m_j * lam_j = 0).
    // Exact algebraic cancellation for strictly feasible iterates gives H * drAff = -gradF.
    drAff = -gradF;
    m_chol.solveInPlace(drAff);
    if (!drAff.allFinite()) break;

    // Recover affine margin & dual steps and compute max affine step lengths.
    value_type apAff = 1.0, adAff = 1.0;
    for (Eigen::Index j = 0; j < n; ++j) {
      const value_type drj = drAff[j];
      apAff = std::min(apAff, maxStepPositive(r[j], drj, 1.0));
      dzLoAff[j] = -zLo[j] - (zLo[j] / r[j]) * drj;
      adAff = std::min(adAff, maxStepPositive(zLo[j], dzLoAff[j], 1.0));
      const value_type vHi = prob.rUpper[j] - r[j];
      if (std::isfinite(vHi)) {
        apAff = std::min(apAff, maxStepPositive(vHi, -drj, 1.0));
        dzHiAff[j] = -zHi[j] + (zHi[j] / vHi) * drj;
        adAff = std::min(adAff, maxStepPositive(zHi[j], dzHiAff[j], 1.0));
      } else {
        dzHiAff[j] = 0.0;
      }
    }
    for (Eigen::Index grp = 0; grp < numGroups; ++grp) {
      const Eigen::Index r0 = prob.linGroupBegin[static_cast<std::size_t>(grp)];
      const Eigen::Index r1 = prob.linGroupBegin[static_cast<std::size_t>(grp + 1)];
      const value_type d0 = drAff[grp], d1 = drAff[grp + 1], d2 = drAff[grp + 2],
                       d3 = drAff[grp + 3];
      for (Eigen::Index row = r0; row < r1; ++row) {
        const std::size_t ur = static_cast<std::size_t>(row);
        const value_type gdr = prob.linA[0][ur] * d0 + prob.linA[1][ur] * d1 +
                               prob.linA[2][ur] * d2 + prob.linA[3][ur] * d3;
        const value_type dm = -gdr;
        const value_type dl = -lamLin[row] + (lamLin[row] / mLin[row]) * gdr;
        dmLinAff[row] = dm;
        dlamLinAff[row] = dl;
        apAff = std::min(apAff, maxStepPositive(mLin[row], dm, 1.0));
        adAff = std::min(adAff, maxStepPositive(lamLin[row], dl, 1.0));
      }
    }
    for (Eigen::Index row = 0; row < nNl; ++row) {
      const std::size_t ur = static_cast<std::size_t>(row);
      const value_type gdr = dot4(nlGrad[ur].data(), drAff.data() + nlCol[ur]);
      const value_type dm = -gdr;
      const value_type dl = -lamNl[row] + (lamNl[row] / mNl[row]) * gdr;
      dmNlAff[row] = dm;
      dlamNlAff[row] = dl;
      apAff = std::min(apAff, maxStepPositive(mNl[row], dm, 1.0));
      adAff = std::min(adAff, maxStepPositive(lamNl[row], dl, 1.0));
    }
    for (Eigen::Index e = 0; e < nEp; ++e) {
      const std::size_t ue = static_cast<std::size_t>(e);
      const value_type gdr = dot4(epGrad[ue].data(), drAff.data() + epCol[ue]);
      const value_type dm = -gdr;
      const value_type dl = -lamEp[e] + (lamEp[e] / mEp[e]) * gdr;
      dmEpAff[e] = dm;
      dlamEpAff[e] = dl;
      apAff = std::min(apAff, maxStepPositive(mEp[e], dm, 1.0));
      adAff = std::min(adAff, maxStepPositive(lamEp[e], dl, 1.0));
    }

    // Mehrotra centering parameter sigma = (mu_aff / mu)^3, safeguarded against premature
    // barrier collapse while dual stationarity is not yet achieved.
    value_type compAff = 0.0;
    for (Eigen::Index j = 0; j < n; ++j) {
      compAff += (r[j] + apAff * drAff[j]) * (zLo[j] + adAff * dzLoAff[j]);
      const value_type vHi = prob.rUpper[j] - r[j];
      if (std::isfinite(vHi)) compAff += (vHi - apAff * drAff[j]) * (zHi[j] + adAff * dzHiAff[j]);
    }
    for (Eigen::Index i = 0; i < nLin; ++i)
      compAff += (mLin[i] + apAff * dmLinAff[i]) * (lamLin[i] + adAff * dlamLinAff[i]);
    for (Eigen::Index i = 0; i < nNl; ++i)
      compAff += (mNl[i] + apAff * dmNlAff[i]) * (lamNl[i] + adAff * dlamNlAff[i]);
    for (Eigen::Index i = 0; i < nEp; ++i)
      compAff += (mEp[i] + apAff * dmEpAff[i]) * (lamEp[i] + adAff * dlamEpAff[i]);
    const value_type muAff = std::max<value_type>(0.0, compAff / static_cast<value_type>(nComp));
    const value_type ratio =
        mu > 0.0 ? std::clamp(muAff / mu, value_type(0.0), value_type(1.0)) : 0.0;
    value_type sigma = std::clamp(ratio * ratio * ratio, value_type(1e-4), value_type(0.95));
    if (relDual > 0.5 && apAff > 0.9)
      sigma = std::max<value_type>(sigma, 0.25);
    else if (relDual > 0.2)
      sigma = std::max<value_type>(sigma, 0.1);
    const value_type sigmaMu = sigma * mu;

    // 4. Corrector (reusing the cached Cholesky factor!).
    auto solveCorrector = [&](value_type crossWeight) -> bool {
      rhs = -gradF;
      for (Eigen::Index j = 0; j < n; ++j) {
        rhs[j] += (sigmaMu - crossWeight * drAff[j] * dzLoAff[j]) / r[j];
        const value_type vHi = prob.rUpper[j] - r[j];
        if (std::isfinite(vHi)) rhs[j] -= (sigmaMu - crossWeight * (-drAff[j]) * dzHiAff[j]) / vHi;
      }
      for (Eigen::Index grp = 0; grp < numGroups; ++grp) {
        const Eigen::Index r0 = prob.linGroupBegin[static_cast<std::size_t>(grp)];
        const Eigen::Index r1 = prob.linGroupBegin[static_cast<std::size_t>(grp + 1)];
        value_type t0 = 0, t1 = 0, t2 = 0, t3 = 0;
        for (Eigen::Index row = r0; row < r1; ++row) {
          const std::size_t ur = static_cast<std::size_t>(row);
          const value_type w =
              -(sigmaMu - crossWeight * dmLinAff[row] * dlamLinAff[row]) / mLin[row];
          t0 += w * prob.linA[0][ur];
          t1 += w * prob.linA[1][ur];
          t2 += w * prob.linA[2][ur];
          t3 += w * prob.linA[3][ur];
        }
        rhs[grp + 0] += t0;
        rhs[grp + 1] += t1;
        rhs[grp + 2] += t2;
        rhs[grp + 3] += t3;
      }
      for (Eigen::Index row = 0; row < nNl; ++row) {
        const std::size_t ur = static_cast<std::size_t>(row);
        const value_type w = -(sigmaMu - crossWeight * dmNlAff[row] * dlamNlAff[row]) / mNl[row];
        const Eigen::Index cs = nlCol[ur];
        for (int d = 0; d < 4; ++d) rhs[cs + d] += w * nlGrad[ur][static_cast<std::size_t>(d)];
      }
      for (Eigen::Index e = 0; e < nEp; ++e) {
        const std::size_t ue = static_cast<std::size_t>(e);
        const value_type w = -(sigmaMu - crossWeight * dmEpAff[e] * dlamEpAff[e]) / mEp[e];
        const Eigen::Index cs = epCol[ue];
        for (int d = 0; d < 4; ++d) rhs[cs + d] += w * epGrad[ue][static_cast<std::size_t>(d)];
      }

      dr = rhs;
      m_chol.solveInPlace(dr);
      if (!dr.allFinite()) return false;

      // Recover corrector dual directions.
      for (Eigen::Index j = 0; j < n; ++j) {
        const value_type drj = dr[j];
        dzLo[j] = -zLo[j] + (sigmaMu - crossWeight * drAff[j] * dzLoAff[j] - zLo[j] * drj) / r[j];
        const value_type vHi = prob.rUpper[j] - r[j];
        dzHi[j] = std::isfinite(vHi)
                      ? (-zHi[j] +
                         (sigmaMu - crossWeight * (-drAff[j]) * dzHiAff[j] + zHi[j] * drj) / vHi)
                      : 0.0;
      }
      for (Eigen::Index grp = 0; grp < numGroups; ++grp) {
        const Eigen::Index r0 = prob.linGroupBegin[static_cast<std::size_t>(grp)];
        const Eigen::Index r1 = prob.linGroupBegin[static_cast<std::size_t>(grp + 1)];
        const value_type d0 = dr[grp], d1 = dr[grp + 1], d2 = dr[grp + 2], d3 = dr[grp + 3];
        for (Eigen::Index row = r0; row < r1; ++row) {
          const std::size_t ur = static_cast<std::size_t>(row);
          const value_type gdr = prob.linA[0][ur] * d0 + prob.linA[1][ur] * d1 +
                                 prob.linA[2][ur] * d2 + prob.linA[3][ur] * d3;
          dmLin[row] = -gdr;
          dlamLin[row] = -lamLin[row] + (sigmaMu - crossWeight * dmLinAff[row] * dlamLinAff[row] +
                                         lamLin[row] * gdr) /
                                            mLin[row];
        }
      }
      for (Eigen::Index row = 0; row < nNl; ++row) {
        const std::size_t ur = static_cast<std::size_t>(row);
        const value_type gdr = dot4(nlGrad[ur].data(), dr.data() + nlCol[ur]);
        dmNl[row] = -gdr;
        dlamNl[row] =
            -lamNl[row] +
            (sigmaMu - crossWeight * dmNlAff[row] * dlamNlAff[row] + lamNl[row] * gdr) / mNl[row];
      }
      for (Eigen::Index e = 0; e < nEp; ++e) {
        const std::size_t ue = static_cast<std::size_t>(e);
        const value_type gdr = dot4(epGrad[ue].data(), dr.data() + epCol[ue]);
        dmEp[e] = -gdr;
        dlamEp[e] = -lamEp[e] +
                    (sigmaMu - crossWeight * dmEpAff[e] * dlamEpAff[e] + lamEp[e] * gdr) / mEp[e];
      }
      return true;
    };

    // 5. Fraction-to-the-boundary + nonlinear backtracking line search.
    const bool refreshLinExact = ((iter & 15) == 15);
    auto tryStep = [&](value_type crossWeight, value_type& apOut, value_type& adOut) -> bool {
      if (!solveCorrector(crossWeight)) return false;
      value_type apMax = 1.0, adMax = 1.0;
      for (Eigen::Index j = 0; j < n; ++j) {
        apMax = std::min(apMax, maxStepPositive(r[j], dr[j], kTau));
        adMax = std::min(adMax, maxStepPositive(zLo[j], dzLo[j], kTau));
        const value_type vHi = prob.rUpper[j] - r[j];
        if (std::isfinite(vHi)) {
          apMax = std::min(apMax, maxStepPositive(vHi, -dr[j], kTau));
          adMax = std::min(adMax, maxStepPositive(zHi[j], dzHi[j], kTau));
        }
      }
      for (Eigen::Index i = 0; i < nLin; ++i) {
        apMax = std::min(apMax, maxStepPositive(mLin[i], dmLin[i], kTau));
        adMax = std::min(adMax, maxStepPositive(lamLin[i], dlamLin[i], kTau));
      }
      for (Eigen::Index i = 0; i < nNl; ++i) {
        apMax = std::min(apMax, maxStepPositive(mNl[i], dmNl[i], kTau));
        adMax = std::min(adMax, maxStepPositive(lamNl[i], dlamNl[i], kTau));
      }
      for (Eigen::Index i = 0; i < nEp; ++i) {
        apMax = std::min(apMax, maxStepPositive(mEp[i], dmEp[i], kTau));
        adMax = std::min(adMax, maxStepPositive(lamEp[i], dlamEp[i], kTau));
      }

      value_type ap = apMax;
      for (int bt = 0; bt < 24; ++bt) {
        rTrial = r + ap * dr;
        value_type fTrial = 0.0;
        if (checkVarBounds(rTrial, 0.0) && evalNonlinearMargins(rTrial, mNlT, mEpT, 0.0) &&
            evalObjective(rTrial, fTrial, nullptr, nullptr)) {
          bool linOk = true;
          if (nLin > 0) {
            if (refreshLinExact) {
              linOk = evalLinearMargins(rTrial, mLinT, 0.0);
            } else {
              mLinT = mLin + ap * dmLin;
              if (!(mLinT.minCoeff() > 0.0)) linOk = evalLinearMargins(rTrial, mLinT, 0.0);
            }
          }
          if (linOk) {
            apOut = ap;
            // Couple dual step proportionally when nonlinear backtracking reduces ap < apMax,
            // preventing multipliers from collapsing ahead of the primal iterate.
            adOut = (ap < apMax && apMax > 0.0) ? (adMax * (ap / apMax)) : adMax;
            return true;
          }
        }
        ap *= 0.5;
      }
      return false;
    };

    value_type ap = 0.0, ad = 0.0;
    bool stepped = tryStep(1.0, ap, ad);
    if (!stepped || (hasNonlinear && ap < 1e-3)) {
      // Fallback to pure centered direction (no cross term) reusing the exact same Cholesky factor.
      value_type ap2 = 0.0, ad2 = 0.0;
      if (tryStep(0.0, ap2, ad2) && (!stepped || ap2 > ap)) {
        stepped = true;
        ap = ap2;
        ad = ad2;
      } else if (stepped) {
        // Re-solve with crossWeight=1 to restore dr, dz, dlam, rTrial, m*T.
        tryStep(1.0, ap, ad);
      }
    }
    if (usedExact && (!stepped || ap < 1e-4) && factorizeGN()) {
      value_type ap3 = 0.0, ad3 = 0.0;
      if (tryStep(0.0, ap3, ad3) && (!stepped || ap3 > ap)) {
        stepped = true;
        ap = ap3;
        ad = ad3;
      } else if (stepped) {
        m_chol.loadFrom(Hexact, baseReg);
        if (m_chol.factorize(1e-18 * diagScale)) tryStep(1.0, ap, ad);
      }
    }
    if (!stepped) break;

    // 6. Update primal & dual iterates.
    const value_type stepNorm = ap * dr.cwiseAbs().maxCoeff();
    const value_type rNorm = std::max<value_type>(1e-300, r.cwiseAbs().maxCoeff());
    r = rTrial;
    mLin = mLinT;
    mNl = mNlT;
    mEp = mEpT;
    lamLin += ad * dlamLin;
    lamNl += ad * dlamNl;
    lamEp += ad * dlamEp;
    zLo += ad * dzLo;
    zHi += ad * dzHi;

    // Floor tiny multipliers gently (scale-invariant in mu) to avoid complementarity collapse.
    const value_type lamFloor = 1e-16 * mu;
    lamLin = lamLin.cwiseMax(lamFloor);
    lamNl = lamNl.cwiseMax(lamFloor);
    lamEp = lamEp.cwiseMax(lamFloor);
    zLo = zLo.cwiseMax(lamFloor);
    for (Eigen::Index j = 0; j < n; ++j)
      if (std::isfinite(prob.rUpper[j])) zHi[j] = std::max(zHi[j], lamFloor);

    if (stepNorm <= 1e-12 * rNorm && relGap <= 10.0 * tol && relDual <= 5.0 * dualTol) break;
  }

  // Retain the shortest strictly feasible iterate.
  value_type fFinal = 0.0;
  if (evalObjective(r, fFinal, nullptr, nullptr) && fFinal < bestF) {
    bestF = fFinal;
    bestR = r;
  }
  r = bestR;
  return ReturnCode::OK;
}

bool TimeOptCore::extractGridProfile(const Problem& prob, const Vector& r) {
  const Vector& g = m_data.gridpoints;
  const Eigen::Index N = m_N;
  const Eigen::Index N1 = N + 1;
  const value_type s0 = g[0], S = prob.sSpan, invS = 1.0 / S;

  Vector& xOut = m_data.path_velocities_squared;
  Vector& aOut = m_data.path_accelerations;
  xOut.resize(N1);
  aOut.resize(N1);

  xOut[0] = 0.0;
  xOut[N] = 0.0;
  for (Eigen::Index k = 0; k < N1; ++k) {
    const value_type u = std::clamp((g[k] - s0) * invS, value_type(0.0), value_type(1.0));
    const detail::CubicBSplineSample smp = prob.spline.eval(u);
    Eigen::Index cs = 0, csDb = 0;
    std::array<value_type, 4> b, db;
    mapToFreeControls(smp.span, prob.nFree, smp.b, cs, b);
    mapToFreeControls(smp.span, prob.nFree, smp.db, csDb, db);
    const value_type* rs = r.data() + cs;
    if (k > 0 && k < N) xOut[k] = std::max<value_type>(0.0, prob.xRef * dot4(b.data(), rs));
    aOut[k] = 0.5 * prob.xRef * invS * dot4(db.data(), rs);
  }
  if (!constantAccelerationOutput() && N >= 2) {
    aOut[0] = prob.zeroEndA0 ? 0.0 : (xOut[1] / (2.0 * m_deltas[0]));
    aOut[N] = prob.zeroEndAN ? 0.0 : (-xOut[N - 1] / (2.0 * m_deltas[N - 1]));
  } else {
    if (prob.zeroEndA0) aOut[0] = 0.0;
    if (prob.zeroEndAN) aOut[N] = 0.0;
  }

  // Verify QuinticSpline monotonicity; apply mild local acceleration limiting only on any
  // interval where B-spline curvature causes a QuinticSpline velocity dip.
  if (!constantAccelerationOutput()) {
    vegam::detail::limitPathAccelerations(g, xOut, aOut);
    if (prob.zeroEndA0) aOut[0] = 0.0;
    if (prob.zeroEndAN) aOut[N] = 0.0;
    try {
      m_validatedTrajectory = makeParameterizer();
    } catch (const std::invalid_argument&) {
      // Fallback: recompute consistent path accelerations from xOut directly.
      aOut = vegam::detail::computePathAccelerations(g, xOut, prob.zeroEndA0 || prob.zeroEndAN);
      if (prob.zeroEndA0) aOut[0] = 0.0;
      if (prob.zeroEndAN) aOut[N] = 0.0;
      try {
        m_validatedTrajectory = makeParameterizer();
      } catch (const std::invalid_argument& err) {
        m_validatedTrajectory.reset();
        m_messages << "TimeOpt: " << err.what() << '\n';
        return false;
      }
    }
  }
  return true;
}

ReturnCode TimeOptCore::solveDirect() {
  m_validatedTrajectory.reset();
  m_failedStage = -1;
  m_startVelocityInfeasible = false;

  Problem prob;
  bool staticInfeasible = false;
  value_type failPos = m_data.gridpoints[0];
  ReturnCode rc = buildProblem(prob, staticInfeasible, failPos);
  if (rc != ReturnCode::OK) {
    m_data.failure_position = failPos;
    if (rc == ReturnCode::ERR_FAIL_FORWARD_PASS) m_startVelocityInfeasible = true;
    return rc;
  }

  Vector r;
  bool infeasible = false;
  if (!findInitialFeasible(prob, r, infeasible, failPos)) {
    m_data.failure_position = failPos;
    m_messages << "TimeOpt: no feasible timing profile found (worst violation near s = " << failPos
               << ").\n";
    return hasThirdOrderConstraints() ? ReturnCode::ERR_FAIL_JERK_REFINEMENT
                                      : ReturnCode::ERR_FAIL_CONTROLLABLE;
  }

  rc = solveIPM(prob, r);
  if (rc != ReturnCode::OK) return rc;

  // Save solution for warm-starting enforcement retries on the same grid.
  m_prevR = r;
  m_prevNFree = prob.nFree;
  m_prevXRef = prob.xRef;

  if (!extractGridProfile(prob, r)) return ReturnCode::ERR_FAIL_JERK_REFINEMENT;

  // Check for unbounded velocity (matching AlgorithmCore::solveSecondOrder check).
  const Vector& x = m_data.path_velocities_squared;
  const value_type cap = m_xCap * (1.0 - 1e-6);
  for (Eigen::Index i = 1; i < m_N; ++i) {
    if (x[i] < cap) continue;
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

  // Check that every interval has positive speed.
  for (Eigen::Index i = 0; i < m_N; ++i) {
    const value_type both = x[i] + x[i + 1];
    if (both > 1e-14 * m_xScale && std::isfinite(both)) continue;
    m_messages << "The constraints leave no positive path velocity between gridpoints " << i
               << " and " << i + 1 << " (s = " << m_data.gridpoints[i] << " to "
               << m_data.gridpoints[i + 1] << ").\n";
    m_data.failure_position = m_data.gridpoints[i];
    return ReturnCode::ERR_FAIL_CONTROLLABLE;
  }

  return ReturnCode::OK;
}

}  // namespace algorithm
}  // namespace vegam
