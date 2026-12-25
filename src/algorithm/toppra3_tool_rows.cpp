// Tool acceleration and jerk limits (norm and componentwise) in the TOPPRA3 model, from ToolCurve.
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

value_type sampleOffset(value_type theta, value_type pos, value_type D) {
  return theta <= 0 ? 0 : theta >= 1 ? D : vegam::detail::insideInterval(pos, D);
}

value_type evalNormLimit(const ToolCurve& curve, ToolCurve::Quantity qty, Eigen::Index k,
                         value_type s) {
  return curve.hasCachedNorm(qty) ? curve.cachedNormLimit(qty, k) : curve.normLimitAt(qty, s);
}

template <class OnSide>
void forEachToolBoxSide(const ToolCurve& curve, ToolCurve::Quantity qty, Eigen::Index k,
                        value_type s, value_type s0, value_type s1, bool needSlope,
                        value_type scale, value_type tight, value_type kTight, bool thirdOrder,
                        value_type relax, bool& infeasible, OnSide&& onSide) {
  V3 loBuf, hiBuf, dLo = V3::Zero(), dHi = V3::Zero();
  const V3 *lo, *hi;
  const Eigen::Index m = curve.box(qty)->count();
  if (curve.hasCachedBox(qty)) {
    const ToolCurve::BoxLimit& e = curve.cachedBoxLimit(qty, k);
    lo = &e.lo;
    hi = &e.hi;
  } else {
    const constraint::ComponentwiseConstraint& box = *curve.box(qty);
    box.limitsInto(s, loBuf.head(m), hiBuf.head(m));
    lo = &loBuf;
    hi = &hiBuf;
    if (needSlope) {
      V3 lo0, hi0, lo1, hi1;
      box.limitsInto(s0, lo0.head(m), hi0.head(m));
      box.limitsInto(s1, lo1.head(m), hi1.head(m));
      const value_type invH = 1.0 / (s1 - s0);
      for (Eigen::Index j = 0; j < m; ++j) {
        if (const value_type ch = lo1[j] - lo0[j]; std::isfinite(ch)) dLo[j] = ch * invH;
        if (const value_type ch = hi1[j] - hi0[j]; std::isfinite(ch)) dHi[j] = ch * invH;
      }
    }
  }
  for (Eigen::Index j = 0; j < m; ++j)
    for (const value_type sign : {1.0, -1.0}) {
      const value_type G = sign > 0 ? (*hi)[j] : -(*lo)[j];
      if (std::isinf(G)) {
        if (G < 0) infeasible = true;
        continue;
      }
      value_type room = G > 0 ? (thirdOrder ? kTight : tight) * scale * G : G;
      const value_type rowScale =
          thirdOrder ? (room > 0 ? room : std::max<value_type>(std::abs(G), 1.0))
                     : (G > 0 ? std::max(scale * G, std::numeric_limits<value_type>::min())
                              : std::max<value_type>(std::abs(scale * G), 1.0));
      if (thirdOrder) room += (relax - 1) * rowScale;
      onSide(j, sign, G, sign > 0 ? dHi[j] : -dLo[j], room, rowScale);
    }
}

V3 baseAxis(const ToolCurve::Point& p, value_type D, value_type& n2Out) {
  const value_type n1 = p.d1.norm(), n2 = n2Out = p.d2.norm();
  return n1 > 1e-12 * n2 * D      ? V3(p.d1 / n1)
         : n2 > 0                 ? V3(p.d2 / n2)
         : p.d3.squaredNorm() > 0 ? V3(p.d3.normalized())
                                  : V3::UnitX();
}

void alignFrameToW(Eigen::Matrix3d& frame, const V3& W, value_type largest) {
  const value_type wNorm = W.norm();
  if (!(wNorm > 1e-12 * largest)) return;
  if (!frame.row(2).isZero(0)) {
    const V3 u1 = W / wNorm;
    V3 u2 = frame.row(1).transpose() - frame.row(1).dot(u1) * u1;
    if (u2.squaredNorm() <= 1e-12) u2 = u1.unitOrthogonal();
    u2.normalize();
    frame.row(0) = u1;
    frame.row(1) = u2;
    frame.row(2) = u1.cross(u2);
  } else if (!frame.row(1).isZero(0)) {
    const value_type x0 = frame.row(0).dot(W), y0 = frame.row(1).dot(W), pNorm = std::hypot(x0, y0);
    if (pNorm > 1e-12 * largest) {
      const value_type cs = x0 / pNorm, sn = y0 / pNorm;
      const V3 r0 = frame.row(0), r1 = frame.row(1);
      frame.row(0) = cs * r0 + sn * r1;
      frame.row(1) = -sn * r0 + cs * r1;
    }
  }
}

}  // namespace

const std::vector<const ToolCurve*>& Toppra3Core::toolCurves() const {
  static const std::vector<const ToolCurve*> none;
  return m_toolCurves && hasThirdOrderConstraints() ? m_toolCurves->ready() : none;
}

bool Toppra3Core::onToolCurve(std::size_t cid) const {
  return m_toolCurves && hasThirdOrderConstraints() && m_toolCurves->find(cid);
}

void Toppra3Core::addToolRows(Subproblem& sp, Eigen::Index k, const SampleModel& s,
                              const IntervalModel& m) {
  const value_type D = m.D, T = m.T, theta = s.point.theta;
  const value_type s0 = m_data.gridpoints[k], s1 = m_data.gridpoints[k + 1];
  const value_type u = sampleOffset(theta, s.pos, D), lam = u / D;
  const value_type sd = s.sd, sdd = s.sdd, sd2 = sd * sd, kTight = 1 - modelMargin();
  auto scaleOf = [&](std::size_t cid, value_type& slope) {
    const value_type a = limitScale(cid, k), b = limitScale(cid, k + 1);
    slope = (b - a) / D;
    return a + lam * (b - a);
  };
  auto emitNorm = [&](const ToolCurve& curve, ToolCurve::Quantity qty, const V3& W,
                      const std::array<V3, 4>& M, const V3& center, const V3& compHalf,
                      const NormFaces& faces, bool thirdOrder, auto&& makeFrame) {
    const value_type rawR = evalNormLimit(curve, qty, k, s0 + u);
    value_type scaleSlope;
    const value_type scale = scaleOf(curve.constraintId(qty), scaleSlope);
    const value_type factor = thirdOrder ? kTight * sp.params.relax : kTight;
    const value_type R = factor * scale * rawR, rhsR = thirdOrder ? R * T : R;
    if (!std::isfinite(rhsR)) return;
    const value_type ch =
        curve.hasCachedNorm(qty) ? 0.0 : curve.normLimitAt(qty, s1) - curve.normLimitAt(qty, s0);
    const value_type dR = s.interior && std::isfinite(rawR)
                              ? (thirdOrder ? T : 1.0) * factor *
                                    (scale * (std::isfinite(ch) ? ch / D : 0.0) + scaleSlope * rawR)
                              : 0.0;
    std::array<value_type, 4> g;
    value_type least = dR == 0 ? (thirdOrder ? R * m.Tmin : rhsR) : rhsR;
    for (int w = 0; w < 4; ++w) {
      g[w] = (thirdOrder ? R * m.g[w] : 0.0) + dR * s.ds[w];
      if (dR != 0) least += m.dzMid[w] * g[w] - m.dzHalf[w] * std::abs(g[w]);
    }
    if (center.cwiseAbs().sum() + compHalf.sum() <= least) return;
    value_type reach = 0;
    for (int w = 0; w < 4; ++w) reach += m.dzHalf[w] * M[w].norm();
    const value_type largest = center.norm() + reach;
    if (largest <= least) return;

    Eigen::Matrix3d frame = makeFrame();
    alignFrameToW(frame, W, largest);
    const value_type rowScale = rhsR > 0 ? rhsR : largest;
    const value_type keep = (!thirdOrder && sp.relaxOthers) ? sp.params.interiorKeep : 0.0;
    const V3 lw = frame * W, lc = frame * center;
    std::array<V3, 4> lm;
    std::array<value_type, 4> gr;
    for (int w = 0; w < 4; ++w) {
      lm[w] = frame * M[w];
      gr[w] = g[w] * faces.radius;
    }
    const value_type rBase = rhsR * faces.radius, faceLeast = least * faces.radius;
    const value_type *nx = faces.normals.col(0).data(), *ny = faces.normals.col(1).data(),
                     *nz = faces.normals.col(2).data();
    for (Eigen::Index r = 0; r < faces.normals.rows(); ++r) {
      const value_type xr = nx[r], yr = ny[r], zr = nz[r];
      if (keep == 0 && xr * lc[0] + yr * lc[1] + zr * lc[2] + reach <= faceLeast) continue;
      const value_type hr = xr * lw[0] + yr * lw[1] + zr * lw[2] - rBase;
      const value_type slack = keep > 0 ? std::max<value_type>(0, keep * hr) : 0;
      std::array<value_type, 4> d;
      for (int w = 0; w < 4; ++w) d[w] = xr * lm[w][0] + yr * lm[w][1] + zr * lm[w][2] - gr[w];
      sp.emitScreened(k, m, d, hr, slack, rowScale);
    }
  };
  auto emitBox = [&](const ToolCurve& curve, ToolCurve::Quantity qty, const V3& W,
                     const std::array<V3, 4>& M, const V3& center, const V3& compHalf,
                     bool thirdOrder) {
    value_type scaleSlope;
    const value_type scale = scaleOf(curve.boxConstraintId(qty), scaleSlope);
    const value_type tight = (!thirdOrder && !s.interior) ? 1.0 : kTight;
    const value_type relaxMul = thirdOrder ? sp.params.relax : 1.0,
                     tMin = thirdOrder ? m.Tmin : 1.0;
    forEachToolBoxSide(
        curve, qty, k, s0 + u, s0, s1, s.interior, scale, tight, kTight, thirdOrder,
        sp.params.relax, sp.infeasible,
        [&](Eigen::Index j, value_type sign, value_type G, value_type dG, value_type room,
            value_type rowScale) {
          if (thirdOrder) rowScale *= T;
          const value_type dRoom = G > 0 ? relaxMul * tight * (scale * dG + scaleSlope * G) : dG;
          if ((!s.interior || dRoom == 0) && tMin > 0 &&
              sign * center[j] + compHalf[j] <= room * tMin)
            return;
          const value_type excess = sign * W[j] - (thirdOrder ? T * room : room);
          const value_type slack = (!thirdOrder && sp.relaxOthers)
                                       ? std::max({0.0, sp.params.interiorKeep * excess,
                                                   (sp.params.relax - 1) * rowScale})
                                       : 0.0;
          std::array<value_type, 4> row;
          for (int w = 0; w < 4; ++w)
            row[w] = sign * M[w][j] - (thirdOrder ? room * m.g[w] : 0) -
                     (s.interior ? (thirdOrder ? T * dRoom : dRoom) * s.ds[w] : 0);
          sp.emitScreened(k, m, row, excess, slack, rowScale);
        });
  };
  auto computeBox = [&](const V3& W, const std::array<V3, 4>& M, V3& center, V3& compHalf) {
    center = W;
    compHalf.setZero();
    for (int w = 0; w < 4; ++w) {
      center += m.dzMid[w] * M[w];
      compHalf += m.dzHalf[w] * M[w].cwiseAbs();
    }
  };

  for (const ToolCurve* curve : toolCurves()) {
    if (!curve->hasAcceleration()) continue;
    const bool doAcc =
        theta < 1 || k == m_N - 1 || curve->jumpsAt(k + 1) || m_limitSteps->stepsAt(k + 1);
    const bool doJerk = curve->hasJerk();
    if (!doAcc && !doJerk) continue;
    ToolCurve::Point p;
    curve->evalAt(k, theta, u, p);

    if (doAcc) {
      const V3 W = p.d1 * sdd + p.d2 * sd2;
      const V3 along = s.interior ? V3(p.d2 * sdd + p.d3 * sd2) : V3::Zero();
      std::array<V3, 4> M = {V3::Zero(), V3::Zero(), V3::Zero(), V3::Zero()};
      const int w0 = s.interior ? 0 : (theta <= 0 ? 0 : 2), w1 = s.interior ? 4 : w0 + 2;
      for (int w = w0; w < w1; ++w)
        M[w] = p.d1 * s.dsdd[w] + p.d2 * (2 * sd * s.dsd[w]) + along * s.ds[w];
      V3 center, compHalf;
      computeBox(W, M, center, compHalf);
      if (curve->acceleration()) {
        emitNorm(*curve, ToolCurve::kAcceleration, W, M, center, compHalf,
                 ToolCurve::unitPolygon2D(), false, [&] {
                   value_type n2 = 0;
                   const V3 e1 = baseAxis(p, D, n2), e2 = p.d2 - p.d2.dot(e1) * e1;
                   Eigen::Matrix3d frame = Eigen::Matrix3d::Zero();
                   frame.row(0) = e1;
                   if (e2.norm() > 1e-9 * n2)
                     frame.row(1) = e2.normalized();
                   else if (const V3 e3 = p.d3 - p.d3.dot(e1) * e1;
                            s.interior && e3.norm() > 1e-9 * p.d3.norm())
                     frame.row(1) = e3.normalized();
                   return frame;
                 });
      }
      if (curve->box(ToolCurve::kAcceleration))
        emitBox(*curve, ToolCurve::kAcceleration, W, M, center, compHalf, false);
    }

    if (doJerk) {
      const value_type b3 = 3 * sd * sdd, sd3 = sd2 * sd;
      const V3 rest = p.d2 * b3 + p.d3 * sd3, W = p.d1 * s.Nbar + T * rest;
      std::array<V3, 4> M;
      if (s.interior) {
        const V3 along = p.d2 * s.Nbar + T * (p.d3 * b3 + p.d4 * sd3);
        const V3 dJdsd = p.d2 * (3 * T * sdd) + p.d3 * (3 * T * sd2), dJdsdd = p.d2 * (3 * T * sd);
        for (int w = 0; w < 4; ++w)
          M[w] = p.d1 * s.dN[w] + rest * m.g[w] + dJdsd * s.dsd[w] + dJdsdd * s.dsdd[w] +
                 along * s.ds[w];
      } else {
        for (int w = 0; w < 4; ++w) M[w] = p.d1 * s.dN[w] + rest * m.g[w];
        const int iw = theta <= 0 ? 0 : 2;
        M[iw] += (p.d2 * (3 * T * sdd) + p.d3 * (3 * T * sd2)) * s.dsd[iw];
        M[iw + 1] += p.d2 * (3 * T * sd);
      }
      V3 center, compHalf;
      computeBox(W, M, center, compHalf);
      if (curve->jerk()) {
        const V3& normal = curve->planeNormal(k);
        const bool planar = !normal.isZero(0);
        emitNorm(*curve, ToolCurve::kJerk, W, M, center, compHalf,
                 planar ? ToolCurve::unitPolygon2D() : ToolCurve::unitPolyhedron3D(), true, [&] {
                   value_type n2 = 0;
                   V3 e1j = baseAxis(p, D, n2), e2;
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
                   return frame;
                 });
      }
      if (curve->box(ToolCurve::kJerk))
        emitBox(*curve, ToolCurve::kJerk, W, M, center, compHalf, true);
    }
  }
}

void Toppra3Core::toolViolation(Eigen::Index k, value_type theta, value_type pos, value_type sd,
                                value_type sdd, value_type sddd, bool needAcceleration,
                                value_type& acceleration, value_type& jerk) const {
  acceleration = jerk = -infty;
  const value_type D = m_deltas[k], u = sampleOffset(theta, pos, D), lam = u / D,
                   s0 = m_data.gridpoints[k], kTight = 1 - modelMargin();
  auto scaleAt = [&](std::size_t cid) {
    return limitScale(cid, k) + lam * (limitScale(cid, k + 1) - limitScale(cid, k));
  };
  auto overNorm = [&](const ToolCurve& curve, ToolCurve::Quantity qty, value_type norm) {
    const value_type R = scaleAt(curve.constraintId(qty)) * evalNormLimit(curve, qty, k, s0 + u);
    return std::isinf(R) ? -infty : (R > 0 ? norm / R - kTight : norm);
  };
  auto overBox = [&](const ToolCurve& curve, ToolCurve::Quantity qty, const V3& val,
                     bool thirdOrder) {
    bool infeasible = false;
    value_type worst = -infty;
    const value_type tight = (!thirdOrder && (theta <= 0 || theta >= 1)) ? 1.0 : kTight;
    forEachToolBoxSide(
        curve, qty, k, s0 + u, s0, s0 + D, false, scaleAt(curve.boxConstraintId(qty)), tight,
        kTight, thirdOrder, 1.0, infeasible,
        [&](Eigen::Index j, value_type sign, value_type, value_type, value_type room,
            value_type rScale) { worst = std::max(worst, (sign * val[j] - room) / rScale); });
    return infeasible ? infty : worst;
  };
  for (const ToolCurve* curve : toolCurves()) {
    if (!curve->hasAcceleration() || (!needAcceleration && !curve->hasJerk())) continue;
    V3 v, a, j;
    ToolCurve::Point p;
    curve->evalAt(k, theta, u, p);
    ToolCurve::valuesAt(p, sd, sdd, sddd, v, a, j);
    if (needAcceleration) {
      if (curve->acceleration())
        acceleration = std::max(acceleration, overNorm(*curve, ToolCurve::kAcceleration, a.norm()));
      if (curve->box(ToolCurve::kAcceleration))
        acceleration = std::max(acceleration, overBox(*curve, ToolCurve::kAcceleration, a, false));
    }
    if (curve->jerk()) jerk = std::max(jerk, overNorm(*curve, ToolCurve::kJerk, j.norm()));
    if (curve->box(ToolCurve::kJerk))
      jerk = std::max(jerk, overBox(*curve, ToolCurve::kJerk, j, true));
  }
}

}  // namespace algorithm
}  // namespace vegam
