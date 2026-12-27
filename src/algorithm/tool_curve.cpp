#include "algorithm/tool_curve.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>

#include "algorithm/limit_steps.hpp"
#include "constraint/norm_polytope.hpp"
#include "exact_type.hpp"
#include "tolerances.hpp"

namespace vegam {
namespace detail {

namespace {
using V3 = Eigen::Vector3d;
constexpr value_type kMaxError = 1e-4, kPlanarTolerance = 1e-9;
constexpr int kMaxSplits = 8;
constexpr std::size_t kMaxPieces = 32;

bool sameVec(const V3& u, const V3& v) {
  return (u - v).norm() <= 1e-6 * std::max(u.norm(), v.norm());
}

bool readVec(const Vector& v, Eigen::Index& size, V3& out) {
  if (size == 0) size = v.size();
  if (v.size() != size || v.size() < 1 || v.size() > 3 || !v.allFinite()) return false;
  out.setZero();
  out.head(v.size()) = v;
  return true;
}

NormFaces regularPolygon(int sides) {
  NormFaces f;
  f.normals.setZero(sides, 3);
  const value_type step = 2 * constraint::kPi / sides;
  for (int i = 0; i < sides; ++i) {
    f.normals(i, 0) = std::cos((i + 0.5) * step);
    f.normals(i, 1) = std::sin((i + 0.5) * step);
  }
  f.radius = std::cos(0.5 * step);
  return f;
}

value_type boxLimitScale(const constraint::ComponentwiseConstraint& c, value_type s) {
  V3 lo = V3::Zero(), hi = V3::Zero();
  const Eigen::Index m = c.count();
  c.limitsInto(s, lo.head(m), hi.head(m));
  value_type out = infty;
  for (Eigen::Index j = 0; j < m; ++j) {
    if (hi[j] > 0 && std::isfinite(hi[j])) out = std::min(out, hi[j]);
    if (lo[j] < 0 && std::isfinite(lo[j])) out = std::min(out, -lo[j]);
  }
  return out;
}

template <class F>
bool forEachProbePos(const PiecewisePolyPath& path, F&& f) {
  const Bound I = path.pathInterval();
  for (const value_type frac : {0.17, 0.5, 0.83})
    if (!f(I[0] + frac * (I[1] - I[0]))) return false;
  for (std::size_t i = 0; i + 1 < path.breakpoints().size(); ++i)
    if (!f(0.5 * (path.breakpoints()[i] + path.breakpoints()[i + 1]))) return false;
  return true;
}
}  // namespace

bool isToolConstraint(const LinearConstraint& c) noexcept {
  using namespace constraint;
  return isAnyExactType<ToolVelocityNorm, ToolAccelerationNorm, ToolJerkNorm, ToolVelocity,
                        ToolAcceleration, ToolJerk>(c);
}

bool ToolCurve::BoxLimit::fill(const constraint::ComponentwiseConstraint& box, value_type s) {
  *this = {};
  const Eigen::Index m = box.count();
  box.limitsInto(s, lo.head(m), hi.head(m));
  bool fast = true;
  auto parse = [&](Eigen::Index j, value_type v, value_type& inv, unsigned& mask) {
    if (std::isinf(v))
      infeasible = infeasible || v < 0;
    else
      mask |= (1u << j);
    if (v < 0 || std::fpclassify(v) == FP_SUBNORMAL)
      fast = false;
    else
      inv = v > 0 ? 1.0 / v : infty;
  };
  for (Eigen::Index j = 0; j < m; ++j) {
    parse(j, hi[j], invHi[j], hiMask);
    parse(j, -lo[j], invLo[j], loMask);
    invLo[j] = -invLo[j];
  }
  return fast && !infeasible;
}

NormFaces ToolCurve::inscribedPolygon(int sides) { return regularPolygon(sides); }

const NormFaces& ToolCurve::unitPolygon2D() {
  static const NormFaces poly = [] {
    NormFaces f = regularPolygon(8);
    f.normals.conservativeResize(4, Eigen::NoChange);
    return f;
  }();
  return poly;
}

const NormFaces& ToolCurve::unitPolyhedron3D() {
  static const NormFaces poly = [] {
    NormFaces f;
    Matrix normals;
    constraint::buildInscribed3DPolyhedron(12, normals, f.radius);
    std::vector<Eigen::Index> keep;
    for (Eigen::Index i = 0; i < normals.rows(); ++i) {
      bool opp = false;
      for (Eigen::Index k : keep)
        if ((normals.row(i) + normals.row(k)).squaredNorm() < 1e-12) opp = true;
      if (!opp) keep.push_back(i);
    }
    f.normals.resize(static_cast<Eigen::Index>(keep.size()), 3);
    for (std::size_t i = 0; i < keep.size(); ++i)
      f.normals.row(static_cast<Eigen::Index>(i)) = normals.row(keep[i]);
    return f;
  }();
  return poly;
}

value_type ToolCurve::normLimitAt(Quantity q, value_type s) const {
  return q == kVelocity ? velocity()->limitAt(s)
                        : (q == kAcceleration ? acceleration()->limitAt(s) : jerk()->limitAt(s));
}

bool ToolCurve::add(const LinearConstraint& c, std::size_t id, const Probe& probe) {
  auto take = [&](Quantity q, bool isBox, const auto& x, auto&& probeFn) {
    if ((isBox ? static_cast<const void*>(m_box[q]) : m_norm[q]) ||
        (m_hasAxes && m_axes != x.axes()))
      return false;
    const auto* bc = isBox ? static_cast<const constraint::ComponentwiseConstraint*>(&c) : nullptr;
    if (bc && (bc->count() < 1 || bc->count() > 3)) return false;
    bool gotProbe = false;
    Eigen::Index pSize = 0;
    V3 pVel[Probe::kMax] = {V3::Zero(), V3::Zero(), V3::Zero()};
    if (x.axes().empty()) {
      if (probe.count == 0) {
        if (m_hasAxes) return false;
      } else {
        gotProbe = true;
        for (int i = 0; i < probe.count && gotProbe; ++i) try {
            gotProbe = ::vegam::detail::readVec(probeFn(i), pSize, pVel[i]);
          } catch (...) {
            gotProbe = false;
          }
        if (m_hasAxes && (!m_hasProbe || !gotProbe || pSize != m_probeSize)) return false;
        for (int i = 0; m_hasAxes && i < probe.count; ++i)
          if (!sameVec(pVel[i], m_probeVel[i])) return false;
      }
    }
    if (isBox) {
      m_box[q] = bc;
      m_boxId[q] = id;
    } else {
      m_norm[q] = &c;
      m_id[q] = id;
    }
    if (!m_hasAxes) {
      m_axes = x.axes();
      m_hasAxes = true;
      m_hasProbe = gotProbe;
      m_probeSize = pSize;
      if (gotProbe) std::copy_n(pVel, probe.count, m_probeVel);
    }
    return true;
  };
  auto match = [&](auto* tag, Quantity q, bool isBox) {
    using T = std::remove_pointer_t<decltype(tag)>;
    const auto* xp = exactCast<T>(c);
    return xp && take(q, isBox, *xp, [&](int i) {
             if constexpr (std::is_same_v<T, constraint::ToolVelocity> ||
                           std::is_same_v<T, constraint::ToolVelocityNorm>)
               return xp->toolVelocity(probe.q[i], probe.dq[i]);
             else if constexpr (std::is_same_v<T, constraint::ToolAcceleration> ||
                                std::is_same_v<T, constraint::ToolAccelerationNorm>)
               return xp->toolAcceleration(probe.q[i], probe.zero, probe.dq[i]);
             else
               return xp->toolJerk(probe.q[i], probe.zero, probe.zero, probe.dq[i]);
           });
  };
  using namespace constraint;
  return match(static_cast<ToolVelocityNorm*>(nullptr), kVelocity, false) ||
         match(static_cast<ToolAccelerationNorm*>(nullptr), kAcceleration, false) ||
         match(static_cast<ToolJerkNorm*>(nullptr), kJerk, false) ||
         match(static_cast<ToolVelocity*>(nullptr), kVelocity, true) ||
         match(static_cast<ToolAcceleration*>(nullptr), kAcceleration, true) ||
         match(static_cast<ToolJerk*>(nullptr), kJerk, true);
}

bool ToolCurve::readVec(const Vector& v, V3& out) {
  return ::vegam::detail::readVec(v, m_components, out);
}

Vector ToolCurve::evalRaw(Quantity q, bool isBox, const Vector& pos, const Vector& dq,
                          const Vector& ddq, const Vector& dddq) const {
  if (q == kVelocity)
    return isBox ? static_cast<const constraint::ToolVelocity*>(m_box[kVelocity])
                       ->toolVelocity(pos, dq)
                 : velocity()->toolVelocity(pos, dq);
  if (q == kAcceleration)
    return isBox ? static_cast<const constraint::ToolAcceleration*>(m_box[kAcceleration])
                       ->toolAcceleration(pos, dq, ddq)
                 : acceleration()->toolAcceleration(pos, dq, ddq);
  return isBox
             ? static_cast<const constraint::ToolJerk*>(m_box[kJerk])->toolJerk(pos, dq, ddq, dddq)
             : jerk()->toolJerk(pos, dq, ddq, dddq);
}

bool ToolCurve::callVel(const Vector& q, const Vector& dq, V3& out) {
  if (hasVelocity()) return readVec(evalRaw(kVelocity, !velocity(), q, dq, dq, dq), out);
  if (hasAcceleration())
    return readVec(evalRaw(kAcceleration, !acceleration(), q, m_zero, dq, m_zero), out);
  return readVec(evalRaw(kJerk, !jerk(), q, m_zero, m_zero, dq), out);
}

bool ToolCurve::callAccFromJrk(const Vector& q, const Vector& dq, const Vector& ddq,
                               const Vector& dddq, const V3& jrkVal, V3& out) {
  // For (sd=1, sdd=1, sddd=0): j(q, q', q'+q'', 3q''+q''') = 3 p'' + p'''.
  m_qddScratch = dq + ddq;
  m_qdddScratch = 3 * ddq + dddq;
  V3 jPlus;
  if (!callJrk(q, dq, m_qddScratch, m_qdddScratch, jPlus)) return false;
  out = (1.0 / 3.0) * (jPlus - jrkVal);
  return true;
}

void ToolCurve::updateIntervalLimits(const Vector& grid, const LimitSteps* steps) {
  const std::size_t N = static_cast<std::size_t>(grid.size()) - 1;
  auto midAt = [&](std::size_t k, bool constant) {
    const Eigen::Index ik = static_cast<Eigen::Index>(k);
    return constant ? grid[0] : 0.5 * (grid[ik] + grid[ik + 1]);
  };
  for (int qi = 0; qi < 3; ++qi) {
    const auto q = static_cast<Quantity>(qi);
    m_normCache[qi].clear();
    m_boxCache[qi].clear();
    m_boxFastRecip[qi] = false;
    if (const LinearConstraint* nc = m_norm[qi]) {
      const bool constant = !nc->isPositionDependent();
      if (constant || (steps && steps->constantInIntervals(m_id[qi]))) {
        m_normCache[qi].resize(constant ? 1 : N);
        for (std::size_t k = 0; k < m_normCache[qi].size(); ++k)
          m_normCache[qi][k] = normLimitAt(q, midAt(k, constant));
      }
    }
    if (const constraint::ComponentwiseConstraint* bc = m_box[qi]) {
      const bool constant = !bc->isPositionDependent();
      if (constant || (steps && steps->constantInIntervals(m_boxId[qi]))) {
        m_boxCache[qi].resize(constant ? 1 : N);
        bool fast = true;
        for (std::size_t k = 0; k < m_boxCache[qi].size(); ++k)
          fast = m_boxCache[qi][k].fill(*bc, midAt(k, constant)) && fast;
        m_boxFastRecip[qi] = fast;
      }
    }
  }
}

value_type ToolCurve::limitScaleAt(Quantity q, value_type s) const {
  value_type out = infty;
  if (m_norm[q])
    out = std::min(out, m_normCache[q].size() == 1 ? m_normCache[q][0] : normLimitAt(q, s));
  if (m_box[q]) out = std::min(out, boxLimitScale(*m_box[q], s));
  return out;
}

bool ToolCurve::build(const PiecewisePolyPath& path, const LimitSteps* steps) {
  m_components = 0;
  m_zero.setZero(path.dof());
  m_q.resize(path.configSize());
  for (Vector* v : {&m_dq, &m_ddq, &m_dddq, &m_side, &m_qddScratch, &m_qdddScratch})
    v->resize(path.dof());
  if (!restsWithoutMotion(path)) return false;
  m_curve.pieces.clear();
  Node n0, n1;
  return buildCurveSpans(
      path, steps, kMaxPieces, n0, n1,
      [&](value_type s, value_type hB, value_type hA, Node& n) {
        return evaluateNode(path, s, hB, hA, n);
      },
      [&](value_type s0, value_type s1, const Node& a, const Node& b, std::size_t maxP) {
        return addPieces(path, s0, s1, a, b, 0, maxP);
      });
}

bool ToolCurve::setGrid(const PiecewisePolyPath& path, const Vector& grid,
                        const LimitSteps* steps) {
  if (m_rejected) return false;
  m_ready = false;
  if (!m_built) {
    m_built = build(path, steps);
    if (!m_built) {
      m_rejected = true;
      return false;
    }
  }
  updateIntervalLimits(grid, steps);
  const std::size_t n = static_cast<std::size_t>(grid.size()), N = n - 1;
  m_curve.mapToGrid(grid);
  m_nodes.resize(n);
  for (std::size_t i = 0; i < n; ++i) {
    const Eigen::Index ik = static_cast<Eigen::Index>(i);
    Point ptAfter;
    const auto locAfter =
        i < N ? m_curve.locate(ik, 0)
              : m_curve.locate(static_cast<Eigen::Index>(N - 1), grid[ik] - grid[ik - 1]);
    evalPiece(locAfter.piece->c, locAfter.u, ptAfter, false);
    m_nodes[i] = {ptAfter.d1, {ptAfter.d2, ptAfter.d2}, {ptAfter.d3, ptAfter.d3}};
    if (i > 0 && i < N) {
      const auto locBefore = m_curve.locate(ik - 1, grid[ik] - grid[ik - 1]);
      if (locBefore.piece != locAfter.piece) {
        Point ptBefore;
        evalPiece(locBefore.piece->c, locBefore.u, ptBefore, false);
        m_nodes[i].d3[kBefore] = ptBefore.d3;
        if ((ptBefore.d2 - ptAfter.d2).norm() > kCurveJumpTol * (1 + ptAfter.d2.norm()))
          m_nodes[i].d2[kBefore] = ptBefore.d2;
      }
    }
  }
  m_normal.assign(N, V3::Zero());
  if (jerk())
    for (std::size_t k = 0; k < N; ++k)
      findPlane(k, grid[static_cast<Eigen::Index>(k) + 1] - grid[static_cast<Eigen::Index>(k)]);
  return (m_ready = true);
}

bool ToolCurve::evaluateNode(const PiecewisePolyPath& path, value_type s, value_type hBefore,
                             value_type hAfter, Node& out) {
  path.evalInto(s, 0, m_q);
  path.evalInto(s, 1, m_dq);
  if (!callVel(m_q, m_dq, out.d1)) return false;
  out.d2[kBefore] = out.d2[kAfter] = out.d3[kBefore] = out.d3[kAfter] = V3::Zero();
  if (!hasAcceleration() && !hasJerk()) return true;
  path.evalInto(s, 2, m_ddq);
  const value_type h = std::max(hBefore, hAfter);
  const value_type before = s - kOneSidedOffset * hBefore, after = s + kOneSidedOffset * hAfter;
  path.evalInto(after, 3, m_dddq);
  const bool curvatureJumps = pathDerivativeJumps(path, 2, s, hBefore, hAfter, m_ddq,
                                                  h * m_dddq.cwiseAbs().maxCoeff(), m_side);
  auto evalSide = [&](Side side, bool needJrk) {
    if (hasAcceleration())
      return callAcc(m_q, m_dq, m_ddq, out.d2[side]) &&
             (!needJrk || callJrk(m_q, m_dq, m_ddq, m_dddq, out.d3[side]));
    return callJrk(m_q, m_dq, m_ddq, m_dddq, out.d3[side]) &&
           callAccFromJrk(m_q, m_dq, m_ddq, m_dddq, out.d3[side], out.d2[side]);
  };
  if (curvatureJumps) path.evalInto(after, 2, m_ddq);
  const bool evalAfter = hasAcceleration() || hAfter > 0;
  if (evalAfter && !evalSide(kAfter, hasJerk() && hAfter > 0)) return false;
  out.d2[kBefore] = out.d2[kAfter];
  out.d3[kBefore] = out.d3[kAfter];
  if (hasAcceleration() && !hasJerk())
    return !curvatureJumps || callAcc(m_q, m_dq, m_side, out.d2[kBefore]);
  if (hBefore > 0 && (hAfter <= 0 || curvatureJumps ||
                      pathDerivativeJumps(path, 3, s, hBefore, hAfter, m_dddq, 0, m_side))) {
    path.evalInto(before, 2, m_ddq);
    path.evalInto(before, 3, m_dddq);
    if (!evalSide(kBefore, true)) return false;
  }
  if (!evalAfter) {
    out.d2[kAfter] = out.d2[kBefore];
    out.d3[kAfter] = out.d3[kBefore];
  }
  return true;
}

bool ToolCurve::addPieces(const PiecewisePolyPath& path, value_type s0, value_type s1,
                          const Node& n0, const Node& n1, int splits, std::size_t maxPieces,
                          const V3* midVel) {
  const value_type h = s1 - s0;
  Piece piece;
  piece.start = s0;
  V3* const c = piece.c;
  const V3 &f0 = n0.d1, &f1 = n1.d1, &g0 = n0.d2[kAfter], &g1 = n1.d2[kBefore];
  value_type check = 0.1;
  Node node{};
  unsigned midGot = 0;
  V3 qVel[2] = {V3::Zero(), V3::Zero()};
  bool haveQuarters = false;
  if (hasJerk()) {
    const V3 &e0 = n0.d3[kAfter], &e1 = n1.d3[kBefore];
    const V3 a = f1 - f0 - h * g0 - (h * h / 2) * e0, b = h * (g1 - g0 - h * e0),
             d = (h * h / 2) * (e1 - e0);
    const value_type h3 = h * h * h;
    c[0] = f0;
    c[1] = g0;
    c[2] = e0 / 2;
    c[3] = (10 * a - 4 * b + d) / h3;
    c[4] = (-15 * a + 7 * b - 2 * d) / (h3 * h);
    c[5] = (6 * a - 3 * b + d) / (h3 * h * h);
    check = 0.5;
  } else if (hasAcceleration()) {
    V3 fm, gm;
    const value_type mid = s0 + 0.5 * h;
    path.evalInto(mid, 0, m_q);
    path.evalInto(mid, 1, m_dq);
    path.evalInto(mid, 2, m_ddq);
    if (!callVel(m_q, m_dq, fm) || !callAcc(m_q, m_dq, m_ddq, gm)) return false;
    node = {fm, {gm, gm}, {V3::Zero(), V3::Zero()}};
    midGot = 7u;
    const value_type m = h / 2, m2 = m * m;
    const V3 a = fm - f0, b = f1 - fm;
    const V3 e1 = m * gm - 2 * a + m * g0, e2 = (a + b) / 2 - m * gm, e3 = m * g1 - 2 * b + m * gm;
    const V3 k1 = (e2 - e1) / 2, k2 = (e3 - e2) / 2, l = (k2 - k1) / 2;
    c[0] = f0;
    c[1] = g0;
    c[2] = (a - m * g0 - e1 + k1 - 2 * l) / m2;
    c[3] = (e1 - 2 * k1 + 5 * l) / (m2 * m);
    c[4] = (k1 - 4 * l) / (m2 * m2);
    c[5] = l / (m2 * m2 * m);
  } else {
    V3 f[5] = {f0, V3::Zero(), V3::Zero(), V3::Zero(), f1};
    for (int j = 1; j < 4; ++j) {
      if (j == 2 && midVel) {
        f[2] = *midVel;
        continue;
      }
      path.evalInto(s0 + 0.25 * j * h, 0, m_q);
      path.evalInto(s0 + 0.25 * j * h, 1, m_dq);
      if (!callVel(m_q, m_dq, f[j])) return false;
    }
    qVel[0] = f[1];
    qVel[1] = f[3];
    haveQuarters = true;
    node = {f[2], {V3::Zero(), V3::Zero()}, {V3::Zero(), V3::Zero()}};
    midGot = 7u;
    fitQuartic5(f[0], f[1], f[2], f[3], f[4], 4 / h, c[0], c[1], c[2], c[3], c[4]);
    c[5].setZero();
  }
  if (matches(path, piece, s0, check * h, h, check == 0.5 ? &node : nullptr,
              check == 0.5 ? &midGot : nullptr) &&
      (hasAcceleration() || hasJerk() || matches(path, piece, s0, (1 - check) * h, h))) {
    m_curve.pieces.push_back(piece);
    return true;
  }
  if (splits == kMaxSplits || m_curve.pieces.size() > maxPieces) return false;
  const value_type mid = s0 + 0.5 * h;
  return (midGot == 7u || evaluateNode(path, mid, h / 2, h / 2, node)) &&
         addPieces(path, s0, mid, n0, node, splits + 1, maxPieces,
                   haveQuarters ? &qVel[0] : nullptr) &&
         addPieces(path, mid, s1, node, n1, splits + 1, maxPieces,
                   haveQuarters ? &qVel[1] : nullptr);
}

bool ToolCurve::matches(const PiecewisePolyPath& path, const Piece& piece, value_type start,
                        value_type u, value_type h, Node* midOut, unsigned* midGot) {
  const value_type s = start + u;
  path.evalInto(s, 0, m_q);
  path.evalInto(s, 1, m_dq);
  Point p;
  evalPiece(piece.c, u, p);
  V3 exact;
  if (!callVel(m_q, m_dq, exact)) return false;
  if (midOut) {
    midOut->d1 = exact;
    *midGot |= 1u;
  }
  const value_type vExact = exact.norm();
  const value_type speed =
      vExact +
      1e-3 * std::min(h, 0.025 * (path.pathInterval()[1] - path.pathInterval()[0])) * p.d2.norm();
  if ((exact - p.d1).norm() > kMaxError * speed) return false;
  if (!hasAcceleration() && !hasJerk()) return true;
  path.evalInto(s, 2, m_ddq);
  value_type ratio = 0;
  if (hasVelocity())
    if (const value_type limit = limitScaleAt(kVelocity, s); limit > 0 && std::isfinite(limit))
      ratio = vExact / limit;
  auto close = [&](const V3& ex, const V3& approx, value_type limit, int order) {
    const value_type atLim = std::isfinite(limit) ? std::pow(ratio, order + 1) * limit : 0;
    return (ex - approx).norm() <=
           kMaxError * std::max(ex.norm(), atLim) + 1e-12 * speed / std::pow(h, order);
  };
  auto recordSide = [&](V3(Node::*sides)[2], unsigned bit, const V3& val) {
    if (midOut) {
      (midOut->*sides)[kBefore] = (midOut->*sides)[kAfter] = val;
      *midGot |= bit;
    }
  };
  if (hasAcceleration()) {
    if (!callAcc(m_q, m_dq, m_ddq, exact)) return false;
    recordSide(&Node::d2, 2u, exact);
    if (!close(exact, p.d2, limitScaleAt(kAcceleration, s), 1)) return false;
    if (!hasJerk()) return true;
  }
  path.evalInto(s, 3, m_dddq);
  V3 exactJrk;
  if (!callJrk(m_q, m_dq, m_ddq, m_dddq, exactJrk)) return false;
  recordSide(&Node::d3, 4u, exactJrk);
  if (!close(exactJrk, p.d3, limitScaleAt(kJerk, s), 2)) return false;
  if (hasAcceleration()) return true;
  if (!callAccFromJrk(m_q, m_dq, m_ddq, m_dddq, exactJrk, exact)) return false;
  recordSide(&Node::d2, 2u, exact);
  return (exact - p.d2).norm() <=
         kMaxError * std::max(exact.norm(), h * exactJrk.norm()) + 1e-12 * speed / h;
}

void ToolCurve::findPlane(std::size_t k, value_type h) {
  const std::size_t first = m_curve.firstPiece[k];
  const value_type end = m_curve.grid[static_cast<Eigen::Index>(k) + 1];
  const value_type endLim = end - 1e-12 * h;
  std::size_t last = first + 1;
  while (last < m_curve.pieces.size() && m_curve.pieces[last].start < endLim) ++last;
  auto forEachTerm = [&](auto&& f) {
    for (std::size_t p = first; p < last; ++p) {
      const value_type span = std::max(h, end - m_curve.pieces[p].start);
      value_type scale = 1;
      for (const V3& c : m_curve.pieces[p].c) {
        f(V3(scale * c));
        scale *= span;
      }
    }
  };
  V3 longest = V3::Zero(), normal = V3::Zero();
  forEachTerm([&](const V3& v) {
    if (v.squaredNorm() > longest.squaredNorm()) longest = v;
  });
  const value_type size = longest.norm();
  if (!(size > 0)) return;
  forEachTerm([&](const V3& v) {
    if (const V3 n = longest.cross(v); n.squaredNorm() > normal.squaredNorm()) normal = n;
  });
  normal = normal.norm() > kPlanarTolerance * size * size ? V3(normal.normalized())
                                                          : V3(longest.unitOrthogonal());
  bool planar = true;
  forEachTerm(
      [&](const V3& v) { planar = planar && std::abs(normal.dot(v)) <= kPlanarTolerance * size; });
  if (planar) m_normal[k] = normal;
}

bool ToolCurve::restsWithoutMotion(const PiecewisePolyPath& path) {
  const Bound I = path.pathInterval();
  const Vector zero = Vector::Zero(path.dof());
  value_type sBest = I[0];
  Vector q = path.evalSingle(I[0], 0), dq = path.evalSingle(I[0], 1);
  auto has = [&](Quantity qty, bool isBox) {
    return isBox ? static_cast<const void*>(m_box[qty]) != nullptr : m_norm[qty] != nullptr;
  };
  auto checkRaw = [&](Quantity qty, bool isBox, const Vector& p, const Vector& d1, const Vector& d2,
                      const Vector& d3,
                      V3& out) { return readVec(evalRaw(qty, isBox, p, d1, d2, d3), out); };
  V3 tmp = V3::Zero();
  for (Quantity qty : {kAcceleration, kJerk})
    for (bool isBox : {false, true})
      if (has(qty, isBox) && !(checkRaw(qty, isBox, q, zero, zero, zero, tmp) && tmp.isZero(0)))
        return false;

  int checked = 0;
  const bool ok = forEachProbePos(path, [&](value_type s) {
    if (checked++ >= 3 && !dq.isZero(0)) return true;
    const Vector qs = path.evalSingle(s, 0), dqs = path.evalSingle(s, 1);
    if (dqs.squaredNorm() > dq.squaredNorm()) {
      sBest = s;
      q = qs;
      dq = dqs;
    }
    const bool pairA = has(kAcceleration, false) && has(kAcceleration, true),
               pairJ = has(kJerk, false) && has(kJerk, true);
    const Vector ddqs = (pairA || pairJ) ? path.evalSingle(s, 2) : zero;
    const Vector dddqs = pairJ ? path.evalSingle(s, 3) : zero;
    for (Quantity qty : {kVelocity, kAcceleration, kJerk}) {
      if (!has(qty, false) || !has(qty, true)) continue;
      V3 u, v;
      if (!checkRaw(qty, false, qs, dqs, ddqs, dddqs, u) ||
          !checkRaw(qty, true, qs, dqs, ddqs, dddqs, v) || !sameVec(u, v))
        return false;
    }
    return true;
  });
  if (!ok) return false;
  if ((!hasAcceleration() && !hasJerk()) || dq.isZero(0)) return true;
  V3 va, v;
  if (hasAcceleration() ? !callAcc(q, zero, dq, va) : !callJrk(q, zero, zero, dq, va)) return false;
  for (Quantity qty : {kVelocity, kAcceleration, kJerk})
    for (bool isBox : {false, true})
      if (has(qty, isBox) &&
          (!checkRaw(qty, isBox, q, qty == kVelocity ? dq : zero, qty == kAcceleration ? dq : zero,
                     qty == kJerk ? dq : zero, v) ||
           !sameVec(v, va)))
        return false;
  if (!hasAcceleration() && hasJerk()) {
    const Vector ddq = path.evalSingle(sBest, 2), dddq = path.evalSingle(sBest, 3);
    V3 j1, j2, jPlus, jMinus;
    if (!callJrk(q, dq, ddq, dddq, j1) || !callJrk(q, 2 * dq, 4 * ddq, 8 * dddq, j2) ||
        !callJrk(q, dq, dq + ddq, 3 * ddq + dddq, jPlus) ||
        !callJrk(q, dq, ddq - dq, dddq - 3 * ddq, jMinus))
      return false;
    const value_type refScale = std::max({j1.norm(), jPlus.norm(), jMinus.norm(), va.norm()});
    return (j2 - 8 * j1).norm() <= 1e-5 * std::max(j2.norm(), 8 * refScale) &&
           (jPlus + jMinus - 2 * j1).norm() <= 1e-5 * refScale;
  }
  return true;
}

std::unique_ptr<ToolCurves> ToolCurves::create(const LinearConstraintPtrs& constraints,
                                               const GeometricPath& path, const LimitSteps* steps) {
  const auto* pp = dynamic_cast<const PiecewisePolyPath*>(&path);
  if (!pp || path.configSize() != path.dof() ||
      std::none_of(constraints.begin(), constraints.end(),
                   [](const LinearConstraintPtr& p) { return isToolConstraint(*p); }))
    return nullptr;
  ToolCurve::Probe probe;
  probe.zero.setZero(path.dof());
  forEachProbePos(*pp, [&](value_type s) {
    if (probe.count >= ToolCurve::Probe::kMax) return false;
    if (const Vector dqs = pp->evalSingle(s, 1); !dqs.isZero(0)) {
      probe.q[probe.count] = pp->evalSingle(s, 0);
      probe.dq[probe.count++] = dqs;
    }
    return true;
  });

  std::vector<ToolCurve> curves;
  for (std::size_t c = 0; c < constraints.size(); ++c) {
    const bool added = std::any_of(curves.begin(), curves.end(),
                                   [&](ToolCurve& t) { return t.add(*constraints[c], c, probe); });
    if (ToolCurve t; !added && t.add(*constraints[c], c, probe)) curves.push_back(std::move(t));
  }
  curves.erase(
      std::remove_if(curves.begin(), curves.end(), [](const ToolCurve& t) { return !t.usable(); }),
      curves.end());
  if (curves.empty()) return nullptr;
  std::unique_ptr<ToolCurves> out(new ToolCurves());
  out->m_path = pp;
  out->m_steps = steps;
  out->m_curves = std::move(curves);
  out->m_bindings.resize(constraints.size());
  return out;
}

void ToolCurves::setGrid(const Vector& grid) {
  if (onGrid(grid)) return;
  m_grid = grid;
  m_ready.clear();
  std::fill(m_bindings.begin(), m_bindings.end(), Binding{});
  for (ToolCurve& t : m_curves) {
    if (!t.setGrid(*m_path, grid, m_steps)) continue;
    const std::size_t ci = m_ready.size();
    m_ready.push_back(&t);
    for (int q = 0; q < 3; ++q) {
      const auto qty = static_cast<ToolCurve::Quantity>(q);
      if (t.m_norm[q]) m_bindings[t.m_id[q]] = {&t, ci, qty, false};
      if (t.m_box[q]) m_bindings[t.m_boxId[q]] = {&t, ci, qty, true};
    }
  }
}

}  // namespace detail
}  // namespace vegam
