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

const ToolCurve::BoxLimit& loadToolBoxLimits(const ToolCurve& curve, ToolCurve::Quantity qty,
                                             Eigen::Index k, value_type s, value_type s0,
                                             value_type s1, ToolCurve::BoxLimit& scratch,
                                             V3* dLo = nullptr, V3* dHi = nullptr) {
  if (dLo) dLo->setZero();
  if (dHi) dHi->setZero();
  if (curve.hasCachedBox(qty)) return curve.cachedBoxLimit(qty, k);
  const constraint::ComponentwiseConstraint& box = *curve.box(qty);
  scratch.fill(box, s);
  if (dLo && dHi) {
    const Eigen::Index m = box.count();
    V3 lo0, hi0, lo1, hi1;
    box.limitsInto(s0, lo0.head(m), hi0.head(m));
    box.limitsInto(s1, lo1.head(m), hi1.head(m));
    const value_type invH = 1.0 / (s1 - s0);
    for (Eigen::Index j = 0; j < m; ++j) {
      if (const value_type ch = lo1[j] - lo0[j]; std::isfinite(ch)) (*dLo)[j] = ch * invH;
      if (const value_type ch = hi1[j] - hi0[j]; std::isfinite(ch)) (*dHi)[j] = ch * invH;
    }
  }
  return scratch;
}

V3 baseAxis(const ToolCurve::Point& p, value_type D, value_type& n2Out) {
  const value_type n1 = p.d1.norm(), n2 = n2Out = p.d2.norm();
  return n1 > 1e-12 * n2 * D      ? V3(p.d1 / n1)
         : n2 > 0                 ? V3(p.d2 / n2)
         : p.d3.squaredNorm() > 0 ? V3(p.d3.normalized())
                                  : V3::UnitX();
}

void alignFrame2D(Eigen::Matrix3d& frame, const V3& W, value_type largest) {
  if (frame.row(1).isZero(0)) return;
  const value_type x0 = frame.row(0).dot(W), y0 = frame.row(1).dot(W), pNorm = std::hypot(x0, y0);
  if (!(pNorm > 1e-12 * largest)) return;
  const value_type cs = x0 / pNorm, sn = y0 / pNorm;
  const V3 r0 = frame.row(0), r1 = frame.row(1);
  frame.row(0) = cs * r0 + sn * r1;
  frame.row(1) = -sn * r0 + cs * r1;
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
                      const std::array<V3, 4>& M, int w0, int w1, const V3& center,
                      const V3& compHalf, const NormFaces& faces, bool is2D, bool thirdOrder,
                      auto&& makeFrame) {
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
    const bool hasG = thirdOrder || dR != 0;
    std::array<value_type, 4> g{};
    value_type gMid = 0, gHalf = 0;
    if (hasG) {
      for (int w = 0; w < 4; ++w) {
        g[w] = (thirdOrder ? R * m.g[w] : 0.0) + dR * s.ds[w];
        gMid += m.dzMid[w] * g[w];
        gHalf += m.dzHalf[w] * std::abs(g[w]);
      }
    }
    const value_type least = rhsR + gMid - gHalf;
    if (center.cwiseAbs().sum() + compHalf.sum() <= least) return;
    value_type reach = 0;
    for (int w = w0; w < w1; ++w) reach += m.dzHalf[w] * M[w].norm();
    const value_type largest = center.norm() + reach;
    if (largest <= least) return;

    Eigen::Matrix3d frame;
    if (const value_type wNorm = is2D ? 0.0 : W.norm(); !is2D && wNorm > 1e-12 * largest) {
      const V3 u1 = W / wNorm, u2 = u1.unitOrthogonal().normalized();
      frame.row(0) = u1;
      frame.row(1) = u2;
      frame.row(2) = u1.cross(u2);
    } else {
      frame = makeFrame();
      if (is2D) alignFrame2D(frame, W, largest);
    }

    const value_type rowScale = rhsR > 0 ? rhsR : largest;
    const value_type keep = (!thirdOrder && sp.relaxOthers) ? sp.params.interiorKeep : 0.0;
    const bool fastOnly = sp.fastActive && keep == 0;
    const V3 lc = frame * center, lw = fastOnly ? V3::Zero() : V3(frame * W);
    std::array<V3, 4> lm;
    std::array<value_type, 4> gr{};
    for (int w = w0; w < w1; ++w) lm[w] = frame * M[w];
    if (hasG)
      for (int w = 0; w < 4; ++w) gr[w] = g[w] * faces.radius;
    const value_type rBase = rhsR * faces.radius, rMid = (rhsR + gMid) * faces.radius,
                     reachAll = reach + gHalf * faces.radius;
    const value_type *nx = faces.normals.col(0).data(), *ny = faces.normals.col(1).data(),
                     *nz = faces.normals.col(2).data();
    for (Eigen::Index r = 0; r < faces.normals.rows(); ++r) {
      const value_type xr = nx[r], yr = ny[r], zr = is2D ? 0.0 : nz[r];
      auto dot = [&](const V3& v) {
        return is2D ? (xr * v[0] + yr * v[1]) : (xr * v[0] + yr * v[1] + zr * v[2]);
      };
      const value_type cProj = dot(lc);
      const bool hitP = keep > 0 || cProj - rMid + reachAll > 0;
      const bool hitN = keep > 0 || -cProj - rMid + reachAll > 0;
      if (!hitP && !hitN) continue;
      std::array<value_type, 4> base{};
      for (int w = w0; w < w1; ++w) base[w] = dot(lm[w]);
      const value_type wProj = fastOnly ? 0.0 : dot(lw);
      auto emitPairSide = [&](value_type sign) {
        const value_type midVal = sign * cProj - rMid;
        std::array<value_type, 4> d{};
        for (int w = w0; w < w1; ++w) d[w] = sign * base[w];
        if (hasG)
          for (int w = 0; w < 4; ++w) d[w] -= gr[w];
        if (fastOnly) {
          sp.emitScreenedFast(d, m, midVal, rowScale);
        } else {
          const value_type halfVal = Subproblem::absDot4(d, m.dzHalf);
          const value_type hr = sign * wProj - rBase;
          const value_type slack = keep > 0 ? std::max<value_type>(0, keep * hr) : 0;
          if (midVal + halfVal > slack)
            sp.emitPreScreened(k, m, d, hr, slack, slack - midVal, rowScale);
        }
      };
      if (hitP) emitPairSide(1.0);
      if (hitN) emitPairSide(-1.0);
    }
  };
  auto emitBox = [&](const ToolCurve& curve, ToolCurve::Quantity qty, const V3& W,
                     const std::array<V3, 4>& M, int w0, int w1, const V3& center,
                     const V3& compHalf, bool thirdOrder) {
    value_type scaleSlope;
    const value_type scale = scaleOf(curve.boxConstraintId(qty), scaleSlope);
    const value_type tight = (!thirdOrder && !s.interior) ? 1.0 : kTight;
    ToolCurve::BoxLimit scratch;
    V3 dLo, dHi;
    const ToolCurve::BoxLimit& lim =
        loadToolBoxLimits(curve, qty, k, s0 + u, s0, s1, scratch, s.interior ? &dLo : nullptr,
                          s.interior ? &dHi : nullptr);
    if (lim.infeasible) sp.infeasible = true;
    const Eigen::Index count = curve.box(qty)->count();
    for (Eigen::Index j = 0; j < count; ++j) {
      const bool hiOk = (lim.hiMask & (1u << j)) != 0, loOk = (lim.loMask & (1u << j)) != 0;
      if (!hiOk && !loOk) continue;
      std::array<value_type, 4> d{};
      for (int w = w0; w < w1; ++w) d[w] = M[w][j];
      auto emitSide = [&](value_type sign, value_type G, value_type dG) {
        if (!thirdOrder) {
          sp.emitBox2ndSide(k, s, m, sign, W[j], d, center[j], compHalf[j], G, 0, 0,
                            s.interior ? dG : 0.0, scale, s.interior ? scaleSlope : 0.0, tight);
        } else {
          const value_type base = G > 0 ? kTight * scale * G : G;
          const value_type sc = base > 0 ? base : std::max<value_type>(std::abs(G), 1.0);
          const value_type dRoom =
              s.interior ? (G > 0 ? sp.params.relax * kTight * (scale * dG + scaleSlope * G) : dG)
                         : 0.0;
          sp.emitBox3rdSide(k, s, m, sign, W[j], d, center[j], base + (sp.params.relax - 1) * sc,
                            sc, dRoom);
        }
      };
      if (hiOk) emitSide(1.0, lim.hi[j], dHi[j]);
      if (loOk) emitSide(-1.0, -lim.lo[j], -dLo[j]);
    }
  };
  auto computeBox = [&](const V3& W, const std::array<V3, 4>& M, int w0, int w1, V3& center,
                        V3& compHalf) {
    center = W;
    compHalf.setZero();
    for (int w = w0; w < w1; ++w) {
      center += m.dzMid[w] * M[w];
      compHalf += m.dzHalf[w] * M[w].cwiseAbs();
    }
  };

  for (const ToolCurve* curve : toolCurves()) {
    const bool doAcc =
        curve->hasAcceleration() &&
        (theta < 1 || k == m_N - 1 || curve->jumpsAt(k + 1) || m_limitSteps->stepsAt(k + 1));
    const bool doJerk = curve->hasJerk();
    if (!doAcc && !doJerk) continue;
    ToolCurve::Point p;
    curve->evalAt(k, theta, u, p);

    if (doAcc) {
      const V3 W = p.d1 * sdd + p.d2 * sd2;
      const V3 along = s.interior ? V3(p.d2 * sdd + p.d3 * sd2) : V3::Zero();
      std::array<V3, 4> M;
      const int w0 = s.interior ? 0 : (theta <= 0 ? 0 : 2), w1 = s.interior ? 4 : w0 + 2;
      for (int w = w0; w < w1; ++w)
        M[w] = p.d1 * s.dsdd[w] + p.d2 * (2 * sd * s.dsd[w]) + along * s.ds[w];
      V3 center, compHalf;
      computeBox(W, M, w0, w1, center, compHalf);
      if (curve->acceleration()) {
        emitNorm(*curve, ToolCurve::kAcceleration, W, M, w0, w1, center, compHalf,
                 ToolCurve::unitPolygon2D(), true, false, [&] {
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
        emitBox(*curve, ToolCurve::kAcceleration, W, M, w0, w1, center, compHalf, false);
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
        M[iw + 1] += p.d2 * (3 * T * sd * m.scale[iw + 1]);
      }
      V3 center, compHalf;
      computeBox(W, M, 0, 4, center, compHalf);
      if (curve->jerk()) {
        const V3& normal = curve->planeNormal(k);
        const bool planar = !normal.isZero(0);
        emitNorm(*curve, ToolCurve::kJerk, W, M, 0, 4, center, compHalf,
                 planar ? ToolCurve::unitPolygon2D() : ToolCurve::unitPolyhedron3D(), planar, true,
                 [&] {
                   value_type n2 = 0;
                   V3 e1j = baseAxis(p, D, n2), e2;
                   if (planar) {
                     e2 = normal.cross(e1j);
                     if (e2.squaredNorm() <= 1e-12) {
                       e1j = normal.unitOrthogonal();
                       e2 = normal.cross(e1j);
                     }
                   } else {
                     e2 = e1j.unitOrthogonal();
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
        emitBox(*curve, ToolCurve::kJerk, W, M, 0, 4, center, compHalf, true);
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
  auto overNorm = [&](const ToolCurve& curve, ToolCurve::Quantity qty, value_type normSq) {
    const value_type R = scaleAt(curve.constraintId(qty)) * evalNormLimit(curve, qty, k, s0 + u);
    if (std::isinf(R)) return R < 0 ? infty : -infty;
    if (R > 0) {
      const value_type lim = kTight * R;
      if (normSq <= lim * lim) return value_type(0);
      return std::sqrt(normSq) / R - kTight;
    }
    return std::sqrt(normSq);
  };
  auto overBox = [&](const ToolCurve& curve, ToolCurve::Quantity qty, const V3& val,
                     bool thirdOrder) {
    const value_type sc = scaleAt(curve.boxConstraintId(qty));
    const value_type tight = (!thirdOrder && (theta <= 0 || theta >= 1)) ? 1.0 : kTight;
    const Eigen::Index count = curve.box(qty)->count();
    ToolCurve::BoxLimit scratch;
    const ToolCurve::BoxLimit& lim = loadToolBoxLimits(curve, qty, k, s0 + u, s0, s0 + D, scratch);
    if (lim.infeasible) return infty;
    value_type worst = -infty;
    for (Eigen::Index j = 0; j < count; ++j) {
      if (lim.hiMask & (1u << j))
        worst = std::max(worst, evalBoxSideViolation(val[j], lim.hi[j], 0, sc, tight, thirdOrder));
      if (lim.loMask & (1u << j))
        worst =
            std::max(worst, evalBoxSideViolation(-val[j], -lim.lo[j], 0, sc, tight, thirdOrder));
    }
    return worst;
  };
  const value_type sd2 = sd * sd, b3 = 3 * sd * sdd, sd3 = sd2 * sd;
  for (const ToolCurve* curve : toolCurves()) {
    const bool doAcc = needAcceleration && curve->hasAcceleration();
    const bool doJerk = curve->hasJerk();
    if (!doAcc && !doJerk) continue;
    ToolCurve::Point p;
    curve->evalAt(k, theta, u, p);
    if (doAcc) {
      const V3 a = p.d1 * sdd + p.d2 * sd2;
      if (curve->acceleration())
        acceleration =
            std::max(acceleration, overNorm(*curve, ToolCurve::kAcceleration, a.squaredNorm()));
      if (curve->box(ToolCurve::kAcceleration))
        acceleration = std::max(acceleration, overBox(*curve, ToolCurve::kAcceleration, a, false));
    }
    if (doJerk) {
      const V3 j = p.d1 * sddd + p.d2 * b3 + p.d3 * sd3;
      if (curve->jerk()) jerk = std::max(jerk, overNorm(*curve, ToolCurve::kJerk, j.squaredNorm()));
      if (curve->box(ToolCurve::kJerk))
        jerk = std::max(jerk, overBox(*curve, ToolCurve::kJerk, j, true));
    }
  }
}

}  // namespace algorithm
}  // namespace vegam
