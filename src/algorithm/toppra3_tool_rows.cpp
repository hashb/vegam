// Tool acceleration and jerk limits (both norm and componentwise) in the TOPPRA3 model, from the
// tool curves.
//
// Norm rows rotate a small inscribed polytope so a vertex aligns with the current iterate W,
// eliminating inradius conservatism at W while remaining strictly inside the Euclidean ball. Box
// rows linearize each component directly. Most samples need no row at all: one trust-region test
// skips inactive samples.
#include "algorithm/toppra3_core.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <limits>

#include "algorithm/tool_curve.hpp"
#include "algorithm/toppra3_subproblem.hpp"
#include "algorithm/toppra3_types.hpp"
#include "tolerances.hpp"

namespace vegam {
namespace algorithm {

namespace {
using V3 = Eigen::Vector3d;
using vegam::detail::NormFaces;
using vegam::detail::ToolCurve;

template <typename Constraint>
void limitAndSlope(const Constraint& constraint, bool constant, value_type s, value_type s0,
                   value_type s1, value_type& limit, value_type& slope) {
  limit = constraint.limitAt(constant ? 0.5 * (s0 + s1) : s);
  slope = 0;
  if (constant) return;
  const value_type change = constraint.limitAt(s1) - constraint.limitAt(s0);
  if (std::isfinite(change)) slope = change / (s1 - s0);
}

void boxLimitsAndSlopes(const constraint::ComponentwiseConstraint& constraint, bool constant,
                        value_type s, value_type s0, value_type s1, Vector& lo, Vector& hi,
                        Vector& dLo, Vector& dHi) {
  const Eigen::Index m = constraint.count();
  lo.resize(m);
  hi.resize(m);
  dLo.setZero(m);
  dHi.setZero(m);
  constraint.limitsInto(constant ? 0.5 * (s0 + s1) : s, lo, hi);
  if (constant) return;
  Vector lo0(m), hi0(m), lo1(m), hi1(m);
  constraint.limitsInto(s0, lo0, hi0);
  constraint.limitsInto(s1, lo1, hi1);
  const value_type invH = 1.0 / (s1 - s0);
  for (Eigen::Index j = 0; j < m; ++j) {
    if (const value_type ch = lo1[j] - lo0[j]; std::isfinite(ch)) dLo[j] = ch * invH;
    if (const value_type ch = hi1[j] - hi0[j]; std::isfinite(ch)) dHi[j] = ch * invH;
  }
}

value_type sampleOffset(value_type theta, value_type pos, value_type D) {
  return theta <= 0 ? 0 : theta >= 1 ? D : vegam::detail::insideInterval(pos, D);
}

}  // namespace

const std::vector<const ToolCurve*>& Toppra3Core::toolCurves() const {
  static const std::vector<const ToolCurve*> none;
  return m_toolCurves && hasThirdOrderConstraints() ? m_toolCurves->ready() : none;
}

bool Toppra3Core::onToolCurve(std::size_t cid) const {
  return m_toolCurves && hasThirdOrderConstraints() && m_toolCurves->find(cid);
}

bool Toppra3Core::hasToolJerkCurve() const {
  const auto& curves = toolCurves();
  return std::any_of(curves.begin(), curves.end(), [](const ToolCurve* t) { return t->hasJerk(); });
}

// Adds the faces of |W + M dz| <= R + g . dz, with dz = z - zbar, that the trust region reaches.
// Rotates the inscribed polytope so a vertex (+e1) points along W whenever W is nonzero, giving
// zero inradius loss at the current iterate while staying strictly inside the Euclidean ball.
void Toppra3Core::addNormRows(Subproblem& sp, Eigen::Index k, const IntervalModel& m,
                              const NormRow& row, const NormFaces& faces) {
  if (!std::isfinite(row.R)) return;
  std::array<value_type, 4> mid, half;
  sp.trustBox(m_colOf, m_lb, m_ub, k, m.zbar, mid, half);
  V3 center = row.W;
  value_type reach = 0, least = row.R;
  for (int w = 0; w < 4; ++w) {
    center += mid[w] * row.M[w];
    reach += half[w] * row.M[w].norm();
    least += mid[w] * row.g[w] - half[w] * std::abs(row.g[w]);
  }
  const value_type largest = center.norm() + reach;
  if (largest <= least) return;

  // Align +e1 with W (projected into the 2D plane when row.frame is planar) so a polytope vertex
  // sits on W at exact radius R.
  Eigen::Matrix3d frame = row.frame;
  const value_type wNorm = row.W.norm();
  if (wNorm > 1e-12 * largest) {
    const bool is3D = !frame.row(2).isZero(0);
    if (is3D) {
      const V3 u1 = row.W / wNorm;
      V3 u2 = frame.row(1).transpose() - frame.row(1).dot(u1) * u1;
      if (u2.squaredNorm() <= 1e-12) u2 = u1.unitOrthogonal();
      u2.normalize();
      frame.row(0) = u1;
      frame.row(1) = u2;
      frame.row(2) = u1.cross(u2);
    } else if (!frame.row(1).isZero(0)) {
      const value_type x0 = frame.row(0).dot(row.W), y0 = frame.row(1).dot(row.W);
      const value_type pNorm = std::hypot(x0, y0);
      if (pNorm > 1e-12 * largest) {
        const value_type cs = x0 / pNorm, sn = y0 / pNorm;
        const V3 r0 = frame.row(0), r1 = frame.row(1);
        frame.row(0) = cs * r0 + sn * r1;
        frame.row(1) = -sn * r0 + cs * r1;
      }
    }
  }

  constexpr Eigen::Index kBlock = 32;
  using Block = Eigen::Array<value_type, Eigen::Dynamic, 1, Eigen::ColMajor, kBlock, 1>;
  const value_type scale = row.R > 0 ? row.R : largest;
  const V3 lw = frame * row.W;
  std::array<V3, 4> lm;
  for (int w = 0; w < 4; ++w) lm[w] = frame * row.M[w];
  const Eigen::Index count = faces.normals.rows();
  const auto x = faces.normals.col(0).array(), y = faces.normals.col(1).array(),
             z = faces.normals.col(2).array();
  const Block h = x * lw[0] + y * lw[1] + z * lw[2] - row.R * faces.radius;
  Block over = h;
  std::array<Block, 4> d;
  for (int w = 0; w < 4; ++w) {
    d[w] = x * lm[w][0] + y * lm[w][1] + z * lm[w][2] - row.g[w] * faces.radius;
    over += d[w] * mid[w] + d[w].abs() * half[w];
  }
  for (Eigen::Index r = 0; r < count; ++r) {
    const value_type slack = row.keep > 0 ? std::max<value_type>(0, row.keep * h[r]) : 0;
    if (over[r] <= slack) continue;
    std::array<value_type, 4> c;
    value_type rhs = slack - h[r];
    for (int w = 0; w < 4; ++w) {
      c[w] = d[w][r];
      rhs += c[w] * m.zbar[w];
    }
    addSubproblemRow(sp, 2 * k, c, rhs, scale);
  }
}

void Toppra3Core::addToolRows(Subproblem& sp, Eigen::Index k, const SampleModel& s,
                              const IntervalModel& m) {
  const value_type D = m.D, T = m.T, theta = s.point.theta;
  const value_type s0 = m_data.gridpoints[k], s1 = m_data.gridpoints[k + 1];
  const value_type u = sampleOffset(theta, s.pos, D), lam = u / D;
  const value_type sd = s.sd, sdd = s.sdd, sd2 = sd * sd;
  constexpr value_type kTight = 1 - kFeasibilityTolerance;
  auto scaleOf = [&](std::size_t cid, value_type& slope) {
    const value_type a = limitScale(cid, k), b = limitScale(cid, k + 1);
    slope = (b - a) / D;
    return a + lam * (b - a);
  };
  std::array<value_type, 4> mid, half;
  sp.trustBox(m_colOf, m_lb, m_ub, k, m.zbar, mid, half);
  Vector lo, hi, dLo, dHi;

  auto emitBoxRows = [&](const constraint::ComponentwiseConstraint& box, std::size_t cid,
                         const V3& W, const std::array<V3, 4>& M, bool thirdOrder) {
    boxLimitsAndSlopes(box, m_limitSteps->constantInIntervals(cid), s0 + u, s0, s1, lo, hi, dLo,
                       dHi);
    value_type scaleSlope;
    const value_type scale = scaleOf(cid, scaleSlope);
    for (Eigen::Index j = 0; j < box.count(); ++j) {
      for (const value_type sign : {1.0, -1.0}) {
        const value_type G = sign > 0 ? hi[j] : -lo[j];
        if (std::isinf(G)) {
          if (G < 0) sp.infeasible = true;
          continue;
        }
        const value_type dG = sign > 0 ? dHi[j] : -dLo[j];
        value_type room = 0, rowScale = 0;
        if (thirdOrder) {
          thirdOrderRowEnd(scale, kTight, G, 0, room, rowScale);
          room += (sp.params.relax - 1) * rowScale;
          rowScale *= T;
        } else {
          room = G > 0 ? kTight * scale * G : G;
          rowScale = G > 0 ? scale * G : std::max<value_type>(std::abs(scale * G), 1.0);
        }
        const value_type relaxMul = thirdOrder ? sp.params.relax : 1.0;
        const value_type dRoom = G > 0 ? relaxMul * kTight * (scale * dG + scaleSlope * G) : dG;
        const value_type excess = sign * W[j] - (thirdOrder ? T * room : room);
        const value_type slack =
            (!thirdOrder && sp.relaxOthers)
                ? std::max({0.0, sp.params.interiorKeep * excess, (sp.params.relax - 1) * rowScale})
                : 0.0;
        std::array<value_type, 4> row;
        value_type largest = excess, rhs = slack - excess;
        for (int w = 0; w < 4; ++w) {
          row[w] = sign * M[w][j] - (thirdOrder ? room * m.g[w] : 0) -
                   (s.interior ? (thirdOrder ? T * dRoom : dRoom) * s.ds[w] : 0);
          largest += row[w] * mid[w] + std::abs(row[w]) * half[w];
          rhs += row[w] * m.zbar[w];
        }
        if (largest > slack) addSubproblemRow(sp, 2 * k, row, rhs, rowScale);
      }
    }
  };

  for (const ToolCurve* curve : toolCurves()) {
    if (!curve->hasAcceleration()) continue;  // speed limits bound x at the gridpoints
    ToolCurve::Point p;
    curve->eval(k, u, p);
    const value_type n1 = p.d1.norm(), n2 = p.d2.norm();
    V3 e1;
    if (n1 > 1e-12 * n2 * D)
      e1 = p.d1 / n1;
    else if (n2 > 0)
      e1 = p.d2 / n2;
    else if (const value_type n3 = p.d3.norm(); n3 > 0)
      e1 = p.d3 / n3;
    else
      e1 = V3::UnitX();

    // Acceleration constraints (norm and/or componentwise), sharing W and M.
    if (theta < 1 || k == m_N - 1 || curve->jumpsAt(k + 1) || m_limitSteps->stepsAt(k + 1)) {
      const V3 W = p.d1 * sdd + p.d2 * sd2;
      const V3 along = p.d2 * sdd + p.d3 * sd2;
      std::array<V3, 4> M;
      for (int w = 0; w < 4; ++w) {
        M[w] = p.d1 * s.dsdd[w] + p.d2 * (2 * sd * s.dsd[w]);
        if (s.interior) M[w] += along * s.ds[w];
      }
      if (curve->acceleration()) {
        NormRow row;
        value_type rawR, slope, scaleSlope;
        const std::size_t cid = curve->constraintId(ToolCurve::kAcceleration);
        limitAndSlope(*curve->acceleration(), m_limitSteps->constantInIntervals(cid), s0 + u, s0,
                      s1, rawR, slope);
        const value_type scale = scaleOf(cid, scaleSlope);
        row.R = kTight * scale * rawR;
        row.keep = sp.relaxOthers ? sp.params.interiorKeep : 0;
        row.W = W;
        row.M = M;
        const value_type dR =
            s.interior && std::isfinite(rawR) ? kTight * (scale * slope + scaleSlope * rawR) : 0;
        for (int w = 0; w < 4; ++w) row.g[w] = dR * s.ds[w];
        row.frame.setZero();
        row.frame.row(0) = e1;
        const V3 e2 = p.d2 - p.d2.dot(e1) * e1;
        if (e2.norm() > 1e-9 * p.d2.norm()) row.frame.row(1) = e2.normalized();
        addNormRows(sp, k, m, row, ToolCurve::unitPolygon2D());
      }
      if (curve->accelerationBox())
        emitBoxRows(*curve->accelerationBox(), curve->boxConstraintId(ToolCurve::kAcceleration), W,
                    M, false);
    }

    // Jerk constraints (norm and/or componentwise), sharing W and M.
    if (curve->hasJerk()) {
      const value_type b3 = 3 * sd * sdd, sd3 = sd2 * sd;
      const V3 rest = p.d2 * b3 + p.d3 * sd3;
      const V3 along = p.d2 * s.Nbar + T * (p.d3 * b3 + p.d4 * sd3);
      const V3 W = p.d1 * s.Nbar + T * rest;
      std::array<V3, 4> M;
      for (int w = 0; w < 4; ++w) {
        M[w] = p.d1 * s.dN[w] + rest * m.g[w] + p.d2 * (3 * T * (s.dsd[w] * sdd + sd * s.dsdd[w])) +
               p.d3 * (3 * T * sd2 * s.dsd[w]);
        if (s.interior) M[w] += along * s.ds[w];
      }
      if (curve->jerk()) {
        NormRow row;
        value_type rawR, slope, scaleSlope;
        const std::size_t cid = curve->constraintId(ToolCurve::kJerk);
        limitAndSlope(*curve->jerk(), m_limitSteps->constantInIntervals(cid), s0 + u, s0, s1, rawR,
                      slope);
        const value_type scale = scaleOf(cid, scaleSlope), factor = kTight * sp.params.relax;
        const value_type R = factor * scale * rawR;
        row.R = R * T;
        row.keep = 0;
        row.W = W;
        row.M = M;
        const value_type dR = s.interior && std::isfinite(rawR)
                                  ? T * factor * (scale * slope + scaleSlope * rawR)
                                  : 0;
        for (int w = 0; w < 4; ++w) row.g[w] = R * m.g[w] + dR * s.ds[w];
        const V3& normal = curve->planeNormal(k);
        const bool planar = !normal.isZero(0);
        V3 e1j = e1, e2;
        if (planar) {
          e2 = normal.cross(e1j);
          if (e2.squaredNorm() <= 1e-12) {
            e1j = normal.unitOrthogonal();
            e2 = normal.cross(e1j);
          }
        } else {
          int axis = 0;
          curve->d1(k).cwiseAbs().minCoeff(&axis);
          if (std::abs(e1j[axis]) > 0.9) e1j.cwiseAbs().minCoeff(&axis);
          e2 = V3::Unit(axis) - e1j[axis] * e1j;
        }
        e2.normalize();
        row.frame.row(0) = e1j;
        row.frame.row(1) = e2;
        // Leave row(2) zero when planar so addNormRows rotates strictly inside the plane.
        row.frame.row(2) = planar ? V3::Zero() : V3(e1j.cross(e2));
        addNormRows(sp, k, m, row,
                    planar ? ToolCurve::unitPolygon2D() : ToolCurve::unitPolyhedron3D());
      }
      if (curve->jerkBox())
        emitBoxRows(*curve->jerkBox(), curve->boxConstraintId(ToolCurve::kJerk), W, M, true);
    }
  }
}

void Toppra3Core::toolViolation(Eigen::Index k, value_type theta, value_type pos, value_type sd,
                                value_type sdd, value_type sddd, value_type& acceleration,
                                value_type& jerk) const {
  acceleration = jerk = -infty;
  const value_type D = m_deltas[k], u = sampleOffset(theta, pos, D), lam = u / D;
  constexpr value_type kTight = 1 - kFeasibilityTolerance;
  auto overNorm = [&](std::size_t cid, value_type norm, const auto& constraint) {
    const value_type a = limitScale(cid, k), b = limitScale(cid, k + 1);
    const value_type at = m_limitSteps->constantInIntervals(cid) ? 0.5 * D : u;
    const value_type R = (a + lam * (b - a)) * constraint.limitAt(m_data.gridpoints[k] + at);
    if (std::isinf(R)) return -infty;
    return R > 0 ? norm / R - kTight : norm;
  };
  Vector lo, hi;
  auto overBox = [&](std::size_t cid, const V3& val, const constraint::ComponentwiseConstraint& box,
                     bool thirdOrder) {
    const Eigen::Index m = box.count();
    lo.resize(m);
    hi.resize(m);
    const value_type scale =
        limitScale(cid, k) + lam * (limitScale(cid, k + 1) - limitScale(cid, k));
    box.limitsInto(m_data.gridpoints[k] + (m_limitSteps->constantInIntervals(cid) ? 0.5 * D : u),
                   lo, hi);
    value_type worst = -infty;
    for (Eigen::Index j = 0; j < m; ++j)
      for (const value_type sign : {1.0, -1.0}) {
        const value_type G = sign > 0 ? hi[j] : -lo[j];
        if (std::isinf(G)) {
          if (G < 0) return infty;
          continue;
        }
        value_type room = G > 0 ? kTight * scale * G : G;
        value_type rScale = G > 0 ? scale * G : std::max<value_type>(std::abs(scale * G), 1.0);
        if (thirdOrder) thirdOrderRowEnd(scale, kTight, G, 0, room, rScale);
        worst = std::max(worst, (sign * val[j] - room) / rScale);
      }
    return worst;
  };
  for (const ToolCurve* curve : toolCurves()) {
    if (!curve->hasAcceleration()) continue;
    V3 v, a, j;
    curve->values(k, u, sd, sdd, sddd, v, a, j);
    if (curve->acceleration())
      acceleration = std::max(acceleration, overNorm(curve->constraintId(ToolCurve::kAcceleration),
                                                     a.norm(), *curve->acceleration()));
    if (curve->accelerationBox())
      acceleration =
          std::max(acceleration, overBox(curve->boxConstraintId(ToolCurve::kAcceleration), a,
                                         *curve->accelerationBox(), false));
    if (curve->jerk())
      jerk =
          std::max(jerk, overNorm(curve->constraintId(ToolCurve::kJerk), j.norm(), *curve->jerk()));
    if (curve->jerkBox())
      jerk = std::max(
          jerk, overBox(curve->boxConstraintId(ToolCurve::kJerk), j, *curve->jerkBox(), true));
  }
}

}  // namespace algorithm
}  // namespace vegam
