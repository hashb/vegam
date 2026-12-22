// Portions of this file (LinearConstraint) are derived from toppra
// (https://github.com/hungpham2511/toppra).
// Copyright (c) 2017 Hung Pham, MIT License; the license text is in the NOTICE
// file at the root of this repository.
// Modified for vegam.

#include <vegam/constraint.hpp>

#include "constraint/limit_ratios.hpp"
#include "constraint/path_derivative_cache.hpp"
#include "constraint/raw_params.hpp"
#include "parameterizer_internal.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vegam/geometric_path.hpp>
#include <vegam/parameterizer.hpp>

namespace vegam {

namespace {

void allocateLinearPart(std::size_t N, Eigen::Index k, Eigen::Index m, bool constantF, Vectors& a,
                        Vectors& b, Vectors& c, Matrices& F, Vectors& g) {
  a.assign(N, Vector(m));
  b.assign(N, Vector(m));
  c.assign(N, Vector(m));
  const std::size_t nF = constantF ? 1 : N;
  F.assign(nF, Matrix(k, m));
  g.assign(nF, Vector(k));
}

thread_local const detail::PathDerivativeCache* t_pathData = nullptr;

value_type maxRatioEntry(const Eigen::Ref<const Vector>& ratios) {
  if (ratios.size() == 0) return 0;
  value_type r = ratios[0];
  for (Eigen::Index j = 0; j < ratios.size(); ++j) {
    if (std::isnan(ratios[j])) return ratios[j];
    r = std::max(r, ratios[j]);
  }
  return r;
}

}  // namespace

namespace detail {

const Vectors& PathDerivativeCache::eval(int order) const {
  if (order < 0 || order > 2)
    throw std::invalid_argument("PathDerivativeCache supports orders 0 through 2.");
  if (!m_cached[order]) {
    m_values[order] = m_path.eval(m_gridpoints, order);
    m_cached[order] = &m_values[order];
  }
  return *m_cached[order];
}

PathDerivativeCacheScope::PathDerivativeCacheScope(const PathDerivativeCache* cache)
    : m_previous(t_pathData) {
  t_pathData = cache;
}

PathDerivativeCacheScope::~PathDerivativeCacheScope() { t_pathData = m_previous; }

const PathDerivativeCache& activePathDerivatives(const PathDerivativeCache& local) {
  return t_pathData && t_pathData->covers(local) ? *t_pathData : local;
}

}  // namespace detail

std::ostream& LinearConstraint::print(std::ostream& os) const {
  if (order() == 3) {
    const Eigen::Index rows = nbThirdOrderRows();
    if (rows > 0) return os << "    Order: 3 (" << rows << " rows)\n";
    return os << "    Order: 3\n";
  }
  std::vector<const char*> parts;
  if (hasLinearInequalities()) parts.push_back("linear inequalities");
  if (hasUbounds()) parts.push_back("bounds on u");
  if (hasXbounds()) parts.push_back("bounds on x");
  if (parts.empty()) return os << "    Order: " << order() << "\n";
  os << "    Has ";
  for (std::size_t i = 0; i < parts.size(); ++i) os << (i ? ", " : "") << parts[i];
  return os << "\n";
}

void detail::ConstraintAccess::computeRawParams(const LinearConstraint& lc,
                                                const GeometricPath& path, const Vector& gridpoints,
                                                Vectors& a, Vectors& b, Vectors& c, Matrices& F,
                                                Vectors& g, Bounds& ubound, Bounds& xbound) {
  const std::size_t N = gridpoints.size();
  if (N == 0) throw std::invalid_argument("Empty gridpoints.");
  if (lc.m_k > 0) allocateLinearPart(N, lc.m_k, lc.m_m, lc.constantF(), a, b, c, F, g);
  if (lc.m_hasUbounds) ubound.assign(N, Bound(-infty, infty));
  if (lc.m_hasXbounds) xbound.assign(N, Bound(0, infty));
  lc.computeParamsImpl(path, gridpoints, a, b, c, F, g, ubound, xbound);
}

namespace {

// Ratio between a value and limits [lower, upper] that exclude zero
// (lower > 0 or upper < 0), which hold the value away from zero as well.
value_type ratioExcludingZero(value_type v, value_type lower, value_type upper) {
  if (std::isnan(v)) return v;
  if (lower > 0) return v > 0 ? std::max(v / upper, lower / v) : infty;
  return v < 0 ? std::max(v / lower, upper / v) : infty;
}

// Limit ratio assuming lower <= 0 <= upper; returns 0 when v == 0 and propagates NaN.
inline value_type ratioAroundZero(value_type v, value_type lower, value_type upper) {
  if (v > 0) return upper > 0 ? v / upper : infty;
  if (v < 0) return lower < 0 ? v / lower : infty;
  return v;
}

}  // namespace

bool LinearConstraint::limitsExcludeZero(const Vector& lower, const Vector& upper) {
  return (lower.array() > 0).any() || (upper.array() < 0).any();
}

// Fast path for bounds containing zero; fix up zero-excluding components in a second pass.
void LinearConstraint::boxRatios(const Eigen::Ref<const Vector>& value, const Vector& lower,
                                 const Vector& upper, bool excludeZero, Eigen::Ref<Vector> ratios) {
  const Eigen::Index n = value.size();
  if (lower.size() != n || upper.size() != n || ratios.size() != n)
    throw std::invalid_argument("Limit ratios: value and bounds must have the same size.");
  for (Eigen::Index j = 0; j < n; ++j) ratios[j] = ratioAroundZero(value[j], lower[j], upper[j]);
  if (excludeZero)
    for (Eigen::Index j = 0; j < n; ++j)
      if (lower[j] > 0 || upper[j] < 0)
        ratios[j] = ratioExcludingZero(value[j], lower[j], upper[j]);
}

value_type detail::maxLimitRatioAt(const LinearConstraint& constraint, value_type s,
                                   const Vector& q, const Vector& qd, const Vector& qdd,
                                   const Vector& qddd, Matrix& ratios) {
  constraint.limitRatios(Eigen::Map<const Vector>(&s, 1), q, qd, qdd, qddd, ratios);
  detail::hasPhysicalRatios(ratios, 1);
  return maxRatioEntry(ratios.col(0));
}

void LinearConstraint::limitRatios(const Eigen::Ref<const Vector>& s,
                                   const Eigen::Ref<const Matrix>& /*q*/,
                                   const Eigen::Ref<const Matrix>& /*qd*/,
                                   const Eigen::Ref<const Matrix>& /*qdd*/,
                                   const Eigen::Ref<const Matrix>& /*qddd*/, Matrix& ratios) const {
  ratios.setConstant(1, s.size(), -1);
}

Matrix LinearConstraint::limitRatios(const Parameterizer& traj, const Vector& times) const {
  const Eigen::Index n = times.size();
  if (n == 0) return Matrix(0, 0);
  const unsigned mask = requiredDerivatives() & kNeedAllDerivatives;
  Matrix q((mask & kNeedQ) ? traj.configSize() : 0, n);
  Matrix qd((mask & kNeedQd) ? traj.dof() : 0, n);
  Matrix qdd((mask & kNeedQdd) ? traj.dof() : 0, n);
  Matrix qddd((mask & kNeedQddd) ? traj.dof() : 0, n);
  Vector s;
  detail::evalDerivativesMasked(traj, times, mask, q, qd, qdd, qddd, &s);
  if (s.size() != n) {
    if (isPositionDependent())
      throw std::logic_error(
          "LinearConstraint::limitRatios: position-dependent constraint requires a trajectory "
          "that provides path positions.");
    s = Vector::Zero(n);
  }
  Matrix ratios;
  limitRatios(s, q, qd, qdd, qddd, ratios);
  detail::hasPhysicalRatios(ratios, n);
  return ratios;
}

value_type LinearConstraint::maxLimitRatio(const Parameterizer& traj, int samplesPerSegment) const {
  if (samplesPerSegment < 1)
    throw std::invalid_argument(
        "LinearConstraint::maxLimitRatio: samplesPerSegment must be at least 1.");
  const Bound interval = traj.timeInterval();
  const value_type t0 = interval[0], t1 = interval[1];
  Vector times;
  if (!(t1 > t0)) {
    times.setConstant(1, t0);
  } else {
    Vector knots = traj.times();
    if (knots.size() < 2) {
      knots.resize(2);
      knots[0] = t0;
      knots[1] = t1;
    }
    std::vector<value_type> samples;
    samples.reserve(static_cast<std::size_t>((knots.size() - 1) * samplesPerSegment + 1));
    for (Eigen::Index k = 0; k + 1 < knots.size(); ++k) {
      const value_type a = knots[k], b = knots[k + 1];
      const value_type dt = b - a;
      if (!(dt > 0)) continue;
      for (int j = 0; j < samplesPerSegment; ++j)
        samples.push_back(a + (dt * j) / samplesPerSegment);
    }
    samples.push_back(knots[knots.size() - 1]);
    times = Eigen::Map<const Vector>(samples.data(), static_cast<Eigen::Index>(samples.size()));
  }
  const Matrix ratios = limitRatios(traj, times);
  return maxRatioEntry(Eigen::Map<const Vector>(ratios.data(), ratios.size()));
}

Bound LinearConstraint::velocityBound(const Vector& w, const Vector& lower, const Vector& upper) {
  value_type sdmin = -infty, sdmax = infty;
  for (Eigen::Index k = 0; k < w.size(); ++k) {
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

void LinearConstraint::computeThirdOrderParams(value_type, const Vector&, const Vector&,
                                               const Vector&, const Vector&, Vector& Fa, Vector& Fb,
                                               Vector& Fc, Vector& Fe, Vector& Fd,
                                               Vector& G) const {
  if (order() == 3)
    throw std::logic_error(
        "LinearConstraint: third-order constraints must implement "
        "computeThirdOrderParams.");
  Fa.resize(0);
  Fb.resize(0);
  Fc.resize(0);
  Fe.resize(0);
  Fd.resize(0);
  G.resize(0);
}

void LinearConstraint::computeThirdOrderIntervalParams(
    const GeometricPath&, const Vector& gridpoints, const Vectors& q, const Vectors& dq,
    const Vectors& ddq, const Vectors& dddqStart, const Vectors& dddqEnd, Vectors& Fa, Vectors& Fb,
    Vectors& Fc, Vectors& Fe, Vectors& Fd, Vectors& G) const {
  const std::size_t N = gridpoints.size() > 0 ? gridpoints.size() - 1 : 0;
  if (q.size() != N + 1 || dq.size() != N + 1 || ddq.size() != N + 1 || dddqStart.size() != N ||
      dddqEnd.size() != N)
    throw std::invalid_argument(
        "computeThirdOrderIntervalParams: mismatched path derivative array sizes.");
  const std::size_t n2 = 2 * N;
  Fa.resize(n2);
  Fb.resize(n2);
  Fc.resize(n2);
  Fe.resize(n2);
  Fd.resize(n2);
  G.resize(n2);
  for (std::size_t k = 0; k < N; ++k) {
    const std::size_t i0 = 2 * k, i1 = 2 * k + 1;
    if (k > 0 && dddqStart[k] == dddqEnd[k - 1]) {
      Fa[i0] = Fa[i0 - 1];
      Fb[i0] = Fb[i0 - 1];
      Fc[i0] = Fc[i0 - 1];
      Fe[i0] = Fe[i0 - 1];
      Fd[i0] = Fd[i0 - 1];
      G[i0] = G[i0 - 1];
    } else {
      computeThirdOrderParams(gridpoints[k], q[k], dq[k], ddq[k], dddqStart[k], Fa[i0], Fb[i0],
                              Fc[i0], Fe[i0], Fd[i0], G[i0]);
    }
    computeThirdOrderParams(gridpoints[k + 1], q[k + 1], dq[k + 1], ddq[k + 1], dddqEnd[k], Fa[i1],
                            Fb[i1], Fc[i1], Fe[i1], Fd[i1], G[i1]);
  }
}

}  // namespace vegam
