// Tool acceleration and jerk limits in the TOPPRA3 model, from the tool curves.
//
// The rows are the faces of polytopes inscribed in the norm balls, as in ToolAccelerationNorm and
// ToolJerkNorm, but linearized at the exact position of each sample. Most samples need no face at
// all: one test on the norm shows that no point of the trust region reaches the limit.
#include "algorithm/toppra3_core.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>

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

// The limit of `constraint` at path position s, and its slope over the grid interval [s0, s1].
// `constant` tells that the limit does not change inside the interval. It can step at the ends.
template <typename Constraint>
void limitAndSlope(const Constraint& constraint, bool constant, value_type s, value_type s0,
                   value_type s1, value_type& limit, value_type& slope) {
  limit = constraint.limitAt(constant ? 0.5 * (s0 + s1) : s);
  slope = 0;
  if (constant) return;
  const value_type change = constraint.limitAt(s1) - constraint.limitAt(s0);
  if (std::isfinite(change)) slope = change / (s1 - s0);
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
  return std::any_of(curves.begin(), curves.end(), [](const ToolCurve* t) { return t->jerk(); });
}

// Adds the faces of |W + M dz| <= R + g . dz, with dz = z - zbar, that the trust region reaches.
void Toppra3Core::addNormRows(Subproblem& sp, Eigen::Index k, const IntervalModel& m,
                              const NormRow& row, const NormFaces& faces) {
  if (!std::isfinite(row.R)) return;
  std::array<value_type, 4> mid, half;  // center and half width of dz
  V3 center = row.W;
  value_type reach = 0, least = row.R;
  for (int w = 0; w < 4; ++w) {
    const Eigen::Index col = m_colOf[2 * k + w];
    mid[w] = col < 0 ? 0 : 0.5 * (m_lb[col] + m_ub[col]) - m.zbar[w];
    half[w] = col < 0 ? 0 : 0.5 * (m_ub[col] - m_lb[col]);
    center += mid[w] * row.M[w];
    reach += half[w] * row.M[w].norm();
    least += mid[w] * row.g[w] - half[w] * std::abs(row.g[w]);
  }
  const value_type largest = center.norm() + reach;
  if (largest <= least) return;

  // Evaluate the faces in blocks of fixed size, which the compiler vectorizes.
  constexpr Eigen::Index kBlock = 64;
  using Block = Eigen::Array<value_type, Eigen::Dynamic, 1, Eigen::ColMajor, kBlock, 1>;
  const value_type scale = row.R > 0 ? row.R : largest;
  const V3 lw = row.frame * row.W;
  std::array<V3, 4> lm;
  for (int w = 0; w < 4; ++w) lm[w] = row.frame * row.M[w];
  for (Eigen::Index first = 0; first < faces.normals.rows(); first += kBlock) {
    const Eigen::Index count = std::min(kBlock, faces.normals.rows() - first);
    const auto x = faces.normals.col(0).segment(first, count).array(),
               y = faces.normals.col(1).segment(first, count).array(),
               z = faces.normals.col(2).segment(first, count).array();
    const Block h = x * lw[0] + y * lw[1] + z * lw[2] - row.R * faces.radius;
    Block over = h;  // largest value of the row in the trust region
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
}

void Toppra3Core::addToolRows(Subproblem& sp, Eigen::Index k, const SampleModel& s,
                              const IntervalModel& m) {
  const value_type D = m.D, T = m.T, theta = s.point.theta;
  const value_type s0 = m_data.gridpoints[k], s1 = m_data.gridpoints[k + 1];
  const value_type u = theta <= 0   ? 0
                       : theta >= 1 ? D
                                    : vegam::detail::insideInterval(s.pos, D),
                   lam = u / D;
  const value_type sd = s.sd, sdd = s.sdd, sd2 = sd * sd;
  constexpr value_type kTight = 1 - kFeasibilityTolerance;
  auto scaleOf = [&](std::size_t cid) {
    const value_type a = limitScale(cid, k), b = limitScale(cid, k + 1);
    return (a + lam * (b - a)) * kTight;
  };
  for (const ToolCurve* curve : toolCurves()) {
    if (!curve->acceleration()) continue;  // the speed limit bounds x at the gridpoints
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
    NormRow row;

    // The end of an interval is the start of the next one, unless p'' or a limit jumps there.
    if (theta < 1 || k == m_N - 1 || curve->jumpsAt(k + 1) || m_limitSteps->stepsAt(k + 1)) {
      value_type slope;
      const std::size_t cid = curve->constraintId(ToolCurve::kAcceleration);
      limitAndSlope(*curve->acceleration(), m_limitSteps->constantInIntervals(cid), s0 + u, s0, s1,
                    row.R, slope);
      const value_type scale = scaleOf(cid);
      row.R *= scale;
      row.keep = sp.relaxOthers ? sp.params.interiorKeep : 0;
      row.W = p.d1 * sdd + p.d2 * sd2;
      const V3 along = p.d2 * sdd + p.d3 * sd2;
      for (int w = 0; w < 4; ++w) {
        row.M[w] = p.d1 * s.dsdd[w] + p.d2 * (2 * sd * s.dsd[w]);
        if (s.interior) row.M[w] += along * s.ds[w];
        row.g[w] = s.interior ? scale * slope * s.ds[w] : 0;
      }
      // In the plane of p' and p'', with a vertex along the path.
      row.frame.setZero();
      row.frame.row(0) = e1;
      const V3 e2 = p.d2 - p.d2.dot(e1) * e1;
      if (e2.norm() > 1e-9 * p.d2.norm()) row.frame.row(1) = e2.normalized();
      addNormRows(sp, k, m, row, curve->accelerationFaces(sp.params.coarse));
    }

    if (curve->jerk()) {
      // Multiplied by the interval duration T, as the path jerk is linear in 1 / T.
      value_type R, slope;
      const std::size_t cid = curve->constraintId(ToolCurve::kJerk);
      limitAndSlope(*curve->jerk(), m_limitSteps->constantInIntervals(cid), s0 + u, s0, s1, R,
                    slope);
      const value_type scale = scaleOf(cid) * sp.params.relax;
      R *= scale;
      row.R = R * T;
      row.keep = 0;
      const value_type b3 = 3 * sd * sdd, sd3 = sd2 * sd;
      const V3 rest = p.d2 * b3 + p.d3 * sd3;  // the jerk without the p' sddd term
      const V3 along = p.d2 * s.Nbar + T * (p.d3 * b3 + p.d4 * sd3);
      row.W = p.d1 * s.Nbar + T * rest;
      for (int w = 0; w < 4; ++w) {
        row.M[w] = p.d1 * s.dN[w] + rest * m.g[w] +
                   p.d2 * (3 * T * (s.dsd[w] * sdd + sd * s.dsdd[w])) +
                   p.d3 * (3 * T * sd2 * s.dsd[w]);
        row.g[w] = R * m.g[w];
        if (s.interior) {
          row.M[w] += along * s.ds[w];
          row.g[w] += T * scale * slope * s.ds[w];
        }
      }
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
        // Fixed axis across the interval, so that the frame turns smoothly as the sample moves.
        int axis = 0;
        curve->d1(k).cwiseAbs().minCoeff(&axis);
        if (std::abs(e1j[axis]) > 0.9) e1j.cwiseAbs().minCoeff(&axis);
        e2 = V3::Unit(axis) - e1j[axis] * e1j;
      }
      e2.normalize();
      row.frame.row(0) = e1j;
      row.frame.row(1) = e2;
      row.frame.row(2) = e1j.cross(e2);
      addNormRows(sp, k, m, row, curve->jerkFaces(planar, sp.params.coarse));
    }
  }
}

void Toppra3Core::toolViolation(Eigen::Index k, value_type theta, value_type pos, value_type sd,
                                value_type sdd, value_type sddd, value_type& acceleration,
                                value_type& jerk) const {
  acceleration = jerk = -infty;
  const value_type D = m_deltas[k];
  const value_type u = theta <= 0   ? 0
                       : theta >= 1 ? D
                                    : vegam::detail::insideInterval(pos, D),
                   lam = u / D;
  auto over = [&](std::size_t cid, value_type norm, const auto& constraint) {
    const value_type a = limitScale(cid, k), b = limitScale(cid, k + 1);
    const value_type at = m_limitSteps->constantInIntervals(cid) ? 0.5 * D : u;
    const value_type R = (a + lam * (b - a)) * constraint.limitAt(m_data.gridpoints[k] + at);
    if (std::isinf(R)) return -infty;
    return R > 0 ? norm / R - (1 - kFeasibilityTolerance) : norm;
  };
  for (const ToolCurve* curve : toolCurves()) {
    if (!curve->acceleration()) continue;
    value_type norms[3];
    curve->norms(k, u, sd, sdd, sddd, norms);
    acceleration =
        std::max(acceleration, over(curve->constraintId(ToolCurve::kAcceleration),
                                    norms[ToolCurve::kAcceleration], *curve->acceleration()));
    if (curve->jerk())
      jerk = std::max(jerk, over(curve->constraintId(ToolCurve::kJerk), norms[ToolCurve::kJerk],
                                 *curve->jerk()));
  }
}

}  // namespace algorithm
}  // namespace vegam
