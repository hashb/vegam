#include <vegam/parameterizer/quintic_spline.hpp>

#include "parameterizer/quintic_helpers.hpp"
#include "parameterizer_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace vegam {
namespace detail {

Vector computePathAccelerations(const Vector& gridpoints, const Vector& x,
                                std::optional<value_type> first, std::optional<value_type> last) {
  const Eigen::Index N = gridpoints.size() - 1;
  Vector a(N + 1);
  for (Eigen::Index k = 1; k < N; ++k) {
    const value_type h1 = gridpoints[k] - gridpoints[k - 1];
    const value_type h2 = gridpoints[k + 1] - gridpoints[k];
    const value_type dxds = -h2 / (h1 * (h1 + h2)) * x[k - 1] + (h2 - h1) / (h1 * h2) * x[k] +
                            h1 / (h2 * (h1 + h2)) * x[k + 1];
    a[k] = 0.5 * dxds;
  }
  a[0] = first ? *first : (x[1] - x[0]) / (2 * (gridpoints[1] - gridpoints[0]));
  a[N] = last ? *last : (x[N] - x[N - 1]) / (2 * (gridpoints[N] - gridpoints[N - 1]));
  limitPathAccelerations(gridpoints, x, a);
  return a;
}

Vector computePathAccelerations(const Vector& gridpoints, const Vector& x,
                                bool zeroEndAcceleration) {
  const std::optional<value_type> ends = zeroEndAcceleration ? std::optional(0.0) : std::nullopt;
  return computePathAccelerations(gridpoints, x, ends, ends);
}

void limitPathAccelerations(const Vector& gridpoints, const Vector& x, Vector& a,
                            std::vector<char> limited) {
  // Replace accelerations on intervals whose cubic velocity profile fails or dips below 0
  // with the min-magnitude adjacent mean acceleration (0 across sign changes).
  const Eigen::Index N = gridpoints.size() - 1;
  auto mean = [&](Eigen::Index k) {
    return (x[k + 1] - x[k]) / (2 * (gridpoints[k + 1] - gridpoints[k]));
  };
  auto limit = [&](Eigen::Index e) {
    if (e == 0 || e == N) return;  // preserve boundary accelerations
    const value_type u0 = mean(e - 1), u1 = mean(e);
    a[e] = u0 * u1 <= 0 ? 0 : (std::abs(u0) < std::abs(u1) ? u0 : u1);
  };
  auto consistent = [&](Eigen::Index k) {
    const value_type v0 = std::sqrt(std::max(x[k], 0.0));
    const value_type v1 = std::sqrt(std::max(x[k + 1], 0.0));
    const value_type beta = 0.5 * (v0 + v1);
    if (!(beta > 0)) return true;
    const value_type D = gridpoints[k + 1] - gridpoints[k];
    const value_type disc = beta * beta + (a[k] - a[k + 1]) * D / 3;
    if (!(disc >= 0)) return false;
    const value_type T = 2 * D / (beta + std::sqrt(disc));
    return v0 + a[k] * T / 3 >= 0 && v1 - a[k + 1] * T / 3 >= 0;
  };
  limited.resize(N + 1, 0);
  for (Eigen::Index e = 0; e <= N; ++e)
    if (limited[e]) limit(e);
  for (bool changed = true; changed;) {
    changed = false;
    for (Eigen::Index k = 0; k < N; ++k) {
      if (consistent(k)) continue;
      for (Eigen::Index e : {k, k + 1}) {
        if (limited[e]) continue;
        limited[e] = 1;
        changed = true;
        limit(e);
      }
    }
  }
}

value_type intervalDuration(value_type ds, value_type v0, value_type v1, value_type a0,
                            value_type a1) {
  const value_type alpha = (a0 - a1) / 12, beta = (v0 + v1) / 2;
  const value_type disc = beta * beta + 4 * alpha * ds;
  if (disc >= 0) {
    const value_type denom = beta + std::sqrt(disc);
    if (denom > 0) return 2 * ds / denom;
  }
  // Inconsistent accelerations: use the duration at which the discriminant
  // vanishes (the largest duration of a consistent profile).
  if (beta > 0) return 2 * ds / beta;
  return infty;
}

}  // namespace detail

namespace parameterizer {

namespace {

using Bernstein4 = std::array<value_type, 5>;

// Whether the quartic with Bernstein coefficients b on [0, 1] stays above -tol: the
// coefficients bound the polynomial, and b[0], b[4] are its values at the ends.
bool staysAbove(const Bernstein4& b, value_type tol, int depth) {
  if (*std::min_element(b.begin(), b.end()) >= -tol) return true;
  if (b[0] < -tol || b[4] < -tol) return false;
  if (depth == 0) return true;
  Bernstein4 left, right, w = b;
  for (int r = 0; r < 5; ++r) {  // de Casteljau split at 1/2
    left[r] = w[0];
    right[4 - r] = w[4 - r];
    for (int i = 0; i < 4 - r; ++i) w[i] = 0.5 * (w[i] + w[i + 1]);
  }
  return staysAbove(left, tol, depth - 1) && staysAbove(right, tol, depth - 1);
}

}  // namespace

QuinticSpline::QuinticSpline(GeometricPathPtr path, const Vector& gridpoints, const Vector& vs,
                             bool zeroEndAcceleration)
    : Parameterizer(std::move(path), gridpoints, vs) {
  m_as = detail::computePathAccelerations(m_gridpoints, m_vs.cwiseAbs2(), zeroEndAcceleration);
  computeCoefficients();
}

QuinticSpline::QuinticSpline(GeometricPathPtr path, const Vector& gridpoints, const Vector& vs,
                             const Vector& accelerations)
    : Parameterizer(std::move(path), gridpoints, vs), m_as(accelerations) {
  if (m_as.size() != m_gridpoints.size())
    throw std::invalid_argument("QuinticSpline: accelerations must have the size of gridpoints.");
  computeCoefficients();
}

QuinticSpline QuinticSpline::fromSquaredVelocities(GeometricPathPtr path, const Vector& gridpoints,
                                                   const Vector& vsquared,
                                                   bool zeroEndAcceleration) {
  return QuinticSpline(std::move(path), gridpoints, velocitiesFromSquared(vsquared),
                       zeroEndAcceleration);
}

QuinticSpline QuinticSpline::fromSquaredVelocities(GeometricPathPtr path, const Vector& gridpoints,
                                                   const Vector& vsquared,
                                                   const Vector& accelerations) {
  return QuinticSpline(std::move(path), gridpoints, velocitiesFromSquared(vsquared), accelerations);
}

void QuinticSpline::computeCoefficients() {
  const Eigen::Index N = m_gridpoints.size() - 1;
  m_ts.resize(N + 1);
  m_coeffs.resize(N, 6);
  m_ts[0] = 0;
  for (Eigen::Index k = 0; k < N; ++k) {
    const value_type D = m_gridpoints[k + 1] - m_gridpoints[k];
    const value_type v0 = m_vs[k], v1 = m_vs[k + 1];
    const value_type a0 = m_as[k], a1 = m_as[k + 1];
    const value_type T = detail::intervalDuration(D, v0, v1, a0, a1);
    m_ts[k + 1] = m_ts[k] + T;
    const value_type T2 = T * T, T3 = T2 * T;
    m_coeffs.row(k) << m_gridpoints[k], v0, 0.5 * a0,
        (20 * D - (8 * v1 + 12 * v0) * T - (3 * a0 - a1) * T2) / (2 * T3),
        (-30 * D + (14 * v1 + 16 * v0) * T + (3 * a0 - 2 * a1) * T2) / (2 * T3 * T),
        (12 * D - 6 * (v1 + v0) * T + (a1 - a0) * T2) / (2 * T3 * T2);
    if (!std::isfinite(T)) continue;  // caught by Parameterizer::validate() via non-finite m_ts
    // The path velocity c1 + 2 c2 t + ... + 5 c5 t^4 must not be negative, or s(t) moves
    // backward. In u = t / T its power coefficients are p[i] = (i + 1) c[i + 1] T^i.
    const auto c = m_coeffs.row(k);
    std::array<value_type, 5> p{};
    value_type Ti = 1;
    for (int i = 0; i < 5; ++i, Ti *= T) p[i] = (i + 1) * c[i + 1] * Ti;
    static constexpr value_type kBinomial4[5] = {1, 4, 6, 4, 1};
    Bernstein4 b{};
    for (int j = 0; j < 5; ++j) {
      value_type binom = 1;  // C(j, i)
      for (int i = 0; i <= j; ++i) {
        b[j] += binom / kBinomial4[i] * p[i];
        binom = binom * (j - i) / (i + 1);
      }
    }
    const value_type scale = std::max({std::abs(v0), std::abs(v1), std::abs(D) / T});
    if (!staysAbove(b, 1e-9 * scale, 40))
      throw std::invalid_argument(
          "QuinticSpline: s(t) decreases in interval " + std::to_string(k) +
          "; the accelerations are inconsistent with the velocities and gridpoints.");
  }
}

void QuinticSpline::evalPathPositionImpl(const Vector& times, Vector& s, Vector& sd, Vector& sdd,
                                         Vector& sddd) const {
  const Eigen::Index n = times.size();
  s.resize(n);
  sd.resize(n);
  sdd.resize(n);
  sddd.resize(n);
  Eigen::Index k = 0;
  for (Eigen::Index j = 0; j < n; ++j) {
    const value_type t = times[j];
    k = findInterval(t, k);
    evalInInterval(k, t, s[j], sd[j], sdd[j], sddd[j]);
  }
}

void QuinticSpline::evalPathPositionSingleImpl(value_type time, value_type& s, value_type& sd,
                                               value_type& sdd, value_type& sddd) const {
  evalInInterval(findInterval(time), time, s, sd, sdd, sddd);
}

void QuinticSpline::evalInInterval(Eigen::Index k, value_type t, value_type& s, value_type& sd,
                                   value_type& sdd, value_type& sddd) const {
  const value_type dur = duration();
  const value_type tol = detail::endpointTimeTolerance(dur);
  if (t < -tol || t > dur + tol) {
    s = m_gridpoints[t < 0 ? 0 : m_gridpoints.size() - 1];
    sd = sdd = sddd = 0;
    return;
  }
  if (t < 0)
    t = 0;
  else if (t > dur)
    t = dur;
  const value_type x = t - m_ts[k];
  const auto c = m_coeffs.row(k);
  s = c[0] + x * (c[1] + x * (c[2] + x * (c[3] + x * (c[4] + x * c[5]))));
  // The constructed profile is monotone. Horner evaluation at rest can
  // leave a small negative residual that violates one-sided velocity limits.
  sd = std::max(c[1] + x * (2 * c[2] + x * (3 * c[3] + x * (4 * c[4] + x * 5 * c[5]))), 0.0);
  sdd = 2 * c[2] + x * (6 * c[3] + x * (12 * c[4] + x * 20 * c[5]));
  sddd = 6 * c[3] + x * (24 * c[4] + x * 60 * c[5]);
  // Preserve the final one-sided jerk, but use the exact boundary conditions
  // and keep roundoff near rest inside the polynomial path's domain.
  if (t == m_ts[k + 1]) {
    s = m_gridpoints[k + 1];
    sd = m_vs[k + 1];
    sdd = m_as[k + 1];
  } else {
    s = std::clamp(s, m_gridpoints[k], m_gridpoints[k + 1]);
  }
}

bool QuinticSpline::validateImpl() const { return m_coeffs.allFinite(); }

}  // namespace parameterizer

void detail::ParameterizerAccess::evalQuintic(const parameterizer::QuinticSpline& qs,
                                              const Eigen::Ref<const Vector>& times,
                                              const Eigen::Index* intervals,
                                              PathPositionScratch& scratch) {
  const Eigen::Index n = times.size();
  scratch.s.resize(n);
  scratch.sd.resize(n);
  scratch.sdd.resize(n);
  scratch.sddd.resize(n);
  const value_type* const tIn = times.data();
  value_type* const sOut = scratch.s.data();
  value_type* const sdOut = scratch.sd.data();
  value_type* const sddOut = scratch.sdd.data();
  value_type* const sdddOut = scratch.sddd.data();
  const value_type dur = qs.duration();
  const value_type tol = detail::endpointTimeTolerance(dur);
  const value_type* const ts = qs.m_ts.data();
  const value_type* const gp = qs.m_gridpoints.data();
  const value_type* const vs = qs.m_vs.data();
  const value_type* const as = qs.m_as.data();
  const Eigen::Index lastG = qs.m_gridpoints.size() - 1;
  for (Eigen::Index j = 0; j < n;) {
    const Eigen::Index k = intervals[j];
    const value_type t0 = ts[k], t1 = ts[k + 1];
    const value_type g0 = gp[k], g1 = gp[k + 1];
    const value_type* const c = qs.m_coeffs.row(k).data();
    const value_type c0 = c[0], c1 = c[1], c2 = c[2], c3 = c[3], c4 = c[4], c5 = c[5];
    const value_type c2_2 = 2 * c2, c3_3 = 3 * c3, c4_4 = 4 * c4, c5_5 = 5 * c5;
    const value_type c3_6 = 6 * c3, c4_12 = 12 * c4, c5_20 = 20 * c5;
    const value_type c4_24 = 24 * c4, c5_60 = 60 * c5;
    do {
      value_type t = tIn[j];
      if (t < -tol || t > dur + tol) {
        sOut[j] = gp[t < 0 ? 0 : lastG];
        sdOut[j] = sddOut[j] = sdddOut[j] = 0;
      } else {
        if (t < 0)
          t = 0;
        else if (t > dur)
          t = dur;
        const value_type x = t - t0;
        const value_type sVal = c0 + x * (c1 + x * (c2 + x * (c3 + x * (c4 + x * c5))));
        const value_type sdVal = c1 + x * (c2_2 + x * (c3_3 + x * (c4_4 + x * c5_5)));
        sddOut[j] = c2_2 + x * (c3_6 + x * (c4_12 + x * c5_20));
        sdddOut[j] = c3_6 + x * (c4_24 + x * c5_60);
        if (t == t1) {
          sOut[j] = g1;
          sdOut[j] = vs[k + 1];
          sddOut[j] = as[k + 1];
        } else {
          sOut[j] = std::clamp(sVal, g0, g1);
          sdOut[j] = sdVal > 0.0 ? sdVal : 0.0;
        }
      }
      ++j;
    } while (j < n && intervals[j] == k);
  }
}

void detail::ParameterizerAccess::evalQuinticSingle(const parameterizer::QuinticSpline& qs,
                                                    value_type time, Eigen::Index interval,
                                                    value_type& s, value_type& sd, value_type& sdd,
                                                    value_type& sddd) {
  qs.evalInInterval(interval, time, s, sd, sdd, sddd);
}

}  // namespace vegam
