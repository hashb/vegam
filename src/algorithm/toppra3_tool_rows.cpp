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

void boxLimitsAndSlopes(const constraint::ComponentwiseConstraint& box, bool constant, value_type s,
                        value_type s0, value_type s1, V3& lo, V3& hi, V3& dLo, V3& dHi) {
  const Eigen::Index m = box.count();
  dLo.setZero();
  dHi.setZero();
  box.limitsInto(constant ? 0.5 * (s0 + s1) : s, lo.head(m), hi.head(m));
  if (constant) return;
  V3 lo0, hi0, lo1, hi1;
  box.limitsInto(s0, lo0.head(m), hi0.head(m));
  box.limitsInto(s1, lo1.head(m), hi1.head(m));
  const value_type invH = 1.0 / (s1 - s0);
  for (Eigen::Index j = 0; j < m; ++j) {
    if (const value_type ch = lo1[j] - lo0[j]; std::isfinite(ch)) dLo[j] = ch * invH;
    if (const value_type ch = hi1[j] - hi0[j]; std::isfinite(ch)) dHi[j] = ch * invH;
  }
}

value_type sampleOffset(value_type theta, value_type pos, value_type D) {
  return theta <= 0 ? 0 : theta >= 1 ? D : vegam::detail::insideInterval(pos, D);
}

value_type evalNormLimit(const ToolCurve& curve, ToolCurve::Quantity qty, Eigen::Index k,
                         value_type s0, value_type D, value_type u, bool constant) {
  return curve.hasCachedNorm(qty) ? curve.cachedNormLimit(qty, k)
                                  : curve.normLimitAt(qty, s0 + (constant ? 0.5 * D : u));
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
// Rotates the inscribed polytope so a vertex (+e1) points along W whenever W is nonzero.
void Toppra3Core::addNormRows(Subproblem& sp, Eigen::Index k, const IntervalModel& m,
                              const NormRow& row, const NormFaces& faces) {
  if (!std::isfinite(row.R)) return;
  V3 center = row.W;
  value_type reach = 0, least = row.R;
  for (int w = 0; w < 4; ++w) {
    center += m.dzMid[w] * row.M[w];
    reach += m.dzHalf[w] * row.M[w].norm();
    least += m.dzMid[w] * row.g[w] - m.dzHalf[w] * std::abs(row.g[w]);
  }
  const value_type largest = center.norm() + reach;
  if (largest <= least) return;

  Eigen::Matrix3d frame = row.frame;
  const value_type wNorm = row.W.norm();
  if (wNorm > 1e-12 * largest) {
    if (!frame.row(2).isZero(0)) {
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
  const auto x = faces.normals.col(0).array(), y = faces.normals.col(1).array(),
             z = faces.normals.col(2).array();
  const Block h = x * lw[0] + y * lw[1] + z * lw[2] - row.R * faces.radius;
  Block midVal = h, over = h;
  std::array<Block, 4> d;
  for (int w = 0; w < 4; ++w) {
    d[w] = x * lm[w][0] + y * lm[w][1] + z * lm[w][2] - row.g[w] * faces.radius;
    const Block dm = d[w] * m.dzMid[w];
    midVal += dm;
    over += dm + d[w].abs() * m.dzHalf[w];
  }
  for (Eigen::Index r = 0; r < faces.normals.rows(); ++r) {
    const value_type slack = row.keep > 0 ? std::max<value_type>(0, row.keep * h[r]) : 0;
    if (over[r] <= slack) continue;
    std::array<value_type, 4> c;
    value_type rhs = slack - h[r];
    for (int w = 0; w < 4; ++w) {
      c[w] = d[w][r];
      rhs += c[w] * m.zbar[w];
    }
    emitPreScreenedRow(sp, k, c, rhs, slack - midVal[r], scale);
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

  auto emitNorm = [&](const ToolCurve& curve, ToolCurve::Quantity qty, const V3& W,
                      const std::array<V3, 4>& M, const Eigen::Matrix3d& frame,
                      const NormFaces& faces, bool thirdOrder) {
    const std::size_t cid = curve.constraintId(qty);
    const bool constant = curve.hasCachedNorm(qty) || m_limitSteps->constantInIntervals(cid);
    const value_type rawR = evalNormLimit(curve, qty, k, s0, D, u, constant);
    const value_type ch = constant ? 0.0 : curve.normLimitAt(qty, s1) - curve.normLimitAt(qty, s0);
    const value_type slope = std::isfinite(ch) ? ch / D : 0.0;
    value_type scaleSlope;
    const value_type scale = scaleOf(cid, scaleSlope);
    const value_type factor = thirdOrder ? kTight * sp.params.relax : kTight;
    const value_type R = factor * scale * rawR;
    const value_type dR =
        s.interior && std::isfinite(rawR)
            ? (thirdOrder ? T : 1.0) * factor * (scale * slope + scaleSlope * rawR)
            : 0.0;
    NormRow row{W,  M,     thirdOrder ? R * T : R,
                {}, frame, (!thirdOrder && sp.relaxOthers) ? sp.params.interiorKeep : 0.0};
    for (int w = 0; w < 4; ++w) row.g[w] = (thirdOrder ? R * m.g[w] : 0.0) + dR * s.ds[w];
    addNormRows(sp, k, m, row, faces);
  };

  auto emitBox = [&](const ToolCurve& curve, ToolCurve::Quantity qty, const V3& W,
                     const std::array<V3, 4>& M, bool thirdOrder) {
    const constraint::ComponentwiseConstraint& box = *curve.box(qty);
    const std::size_t cid = curve.boxConstraintId(qty);
    V3 loBuf, hiBuf, dLo = V3::Zero(), dHi = V3::Zero();
    const V3 *lo = &loBuf, *hi = &hiBuf;
    if (curve.hasCachedBox(qty)) {
      const ToolCurve::BoxLimit& e = curve.cachedBoxLimit(qty, k);
      lo = &e.lo;
      hi = &e.hi;
    } else {
      boxLimitsAndSlopes(box, m_limitSteps->constantInIntervals(cid), s0 + u, s0, s1, loBuf, hiBuf,
                         dLo, dHi);
    }
    value_type scaleSlope;
    const value_type scale = scaleOf(cid, scaleSlope);
    const value_type tight = (!thirdOrder && !s.interior) ? 1.0 : kTight;
    for (Eigen::Index j = 0; j < box.count(); ++j) {
      for (const value_type sign : {1.0, -1.0}) {
        const value_type G = sign > 0 ? (*hi)[j] : -(*lo)[j];
        if (std::isinf(G)) {
          if (G < 0) sp.infeasible = true;
          continue;
        }
        const value_type dG = sign > 0 ? dHi[j] : -dLo[j];
        value_type room = G > 0 ? tight * scale * G : G;
        value_type rowScale = G > 0 ? scale * G : std::max<value_type>(std::abs(scale * G), 1.0);
        if (thirdOrder) {
          thirdOrderRowEnd(scale, kTight, G, 0, room, rowScale);
          room += (sp.params.relax - 1) * rowScale;
          rowScale *= T;
        }
        const value_type relaxMul = thirdOrder ? sp.params.relax : 1.0;
        const value_type dRoom = G > 0 ? relaxMul * tight * (scale * dG + scaleSlope * G) : dG;
        const value_type excess = sign * W[j] - (thirdOrder ? T * room : room);
        const value_type slack =
            (!thirdOrder && sp.relaxOthers)
                ? std::max({0.0, sp.params.interiorKeep * excess, (sp.params.relax - 1) * rowScale})
                : 0.0;
        std::array<value_type, 4> row;
        for (int w = 0; w < 4; ++w)
          row[w] = sign * M[w][j] - (thirdOrder ? room * m.g[w] : 0) -
                   (s.interior ? (thirdOrder ? T * dRoom : dRoom) * s.ds[w] : 0);
        emitScreenedRow(sp, k, m, row, excess, slack, rowScale);
      }
    }
  };

  for (const ToolCurve* curve : toolCurves()) {
    if (!curve->hasAcceleration()) continue;
    ToolCurve::Point p;
    curve->eval(k, u, p);
    const value_type n1 = p.d1.norm(), n2 = p.d2.norm();
    const V3 e1 = n1 > 1e-12 * n2 * D      ? V3(p.d1 / n1)
                  : n2 > 0                 ? V3(p.d2 / n2)
                  : p.d3.squaredNorm() > 0 ? V3(p.d3.normalized())
                                           : V3::UnitX();

    if (theta < 1 || k == m_N - 1 || curve->jumpsAt(k + 1) || m_limitSteps->stepsAt(k + 1)) {
      const V3 W = p.d1 * sdd + p.d2 * sd2, along = p.d2 * sdd + p.d3 * sd2;
      std::array<V3, 4> M;
      for (int w = 0; w < 4; ++w) {
        M[w] = p.d1 * s.dsdd[w] + p.d2 * (2 * sd * s.dsd[w]);
        if (s.interior) M[w] += along * s.ds[w];
      }
      if (curve->acceleration()) {
        Eigen::Matrix3d frame = Eigen::Matrix3d::Zero();
        frame.row(0) = e1;
        const V3 e2 = p.d2 - p.d2.dot(e1) * e1;
        if (e2.norm() > 1e-9 * n2) {
          frame.row(1) = e2.normalized();
        } else if (s.interior) {
          const V3 e3 = p.d3 - p.d3.dot(e1) * e1;
          if (e3.norm() > 1e-9 * p.d3.norm()) frame.row(1) = e3.normalized();
        }
        emitNorm(*curve, ToolCurve::kAcceleration, W, M, frame, ToolCurve::unitPolygon2D(), false);
      }
      if (curve->accelerationBox()) emitBox(*curve, ToolCurve::kAcceleration, W, M, false);
    }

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
        Eigen::Matrix3d frame;
        frame.row(0) = e1j;
        frame.row(1) = e2;
        frame.row(2) = planar ? V3::Zero() : V3(e1j.cross(e2));
        emitNorm(*curve, ToolCurve::kJerk, W, M, frame,
                 planar ? ToolCurve::unitPolygon2D() : ToolCurve::unitPolyhedron3D(), true);
      }
      if (curve->jerkBox()) emitBox(*curve, ToolCurve::kJerk, W, M, true);
    }
  }
}

void Toppra3Core::toolViolation(Eigen::Index k, value_type theta, value_type pos, value_type sd,
                                value_type sdd, value_type sddd, value_type& acceleration,
                                value_type& jerk) const {
  acceleration = jerk = -infty;
  const value_type D = m_deltas[k], u = sampleOffset(theta, pos, D), lam = u / D,
                   s0 = m_data.gridpoints[k];
  constexpr value_type kTight = 1 - kFeasibilityTolerance;
  auto scaleAt = [&](std::size_t cid) {
    return limitScale(cid, k) + lam * (limitScale(cid, k + 1) - limitScale(cid, k));
  };
  auto overNorm = [&](const ToolCurve& curve, ToolCurve::Quantity qty, value_type norm) {
    const std::size_t cid = curve.constraintId(qty);
    const value_type R = scaleAt(cid) * evalNormLimit(curve, qty, k, s0, D, u,
                                                      m_limitSteps->constantInIntervals(cid));
    return std::isinf(R) ? -infty : (R > 0 ? norm / R - kTight : norm);
  };
  auto overBox = [&](const ToolCurve& curve, ToolCurve::Quantity qty, const V3& val,
                     bool thirdOrder) {
    const constraint::ComponentwiseConstraint& box = *curve.box(qty);
    const std::size_t cid = curve.boxConstraintId(qty);
    const Eigen::Index m = box.count();
    const value_type scale = scaleAt(cid);
    V3 loBuf, hiBuf;
    const V3 *lo = &loBuf, *hi = &hiBuf;
    if (curve.hasCachedBox(qty)) {
      const ToolCurve::BoxLimit& e = curve.cachedBoxLimit(qty, k);
      lo = &e.lo;
      hi = &e.hi;
    } else {
      box.limitsInto(s0 + (m_limitSteps->constantInIntervals(cid) ? 0.5 * D : u), loBuf.head(m),
                     hiBuf.head(m));
    }
    const value_type tight = (!thirdOrder && (theta <= 0 || theta >= 1)) ? 1.0 : kTight;
    value_type worst = -infty;
    for (Eigen::Index j = 0; j < m; ++j)
      for (const value_type sign : {1.0, -1.0}) {
        const value_type G = sign > 0 ? (*hi)[j] : -(*lo)[j];
        if (std::isinf(G)) {
          if (G < 0) return infty;
          continue;
        }
        value_type room = G > 0 ? tight * scale * G : G;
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
      acceleration = std::max(acceleration, overNorm(*curve, ToolCurve::kAcceleration, a.norm()));
    if (curve->accelerationBox())
      acceleration = std::max(acceleration, overBox(*curve, ToolCurve::kAcceleration, a, false));
    if (curve->jerk()) jerk = std::max(jerk, overNorm(*curve, ToolCurve::kJerk, j.norm()));
    if (curve->jerkBox()) jerk = std::max(jerk, overBox(*curve, ToolCurve::kJerk, j, true));
  }
}

}  // namespace algorithm
}  // namespace vegam
