#include "algorithm/tool_curve.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <typeinfo>

#include "constraint/norm_polytope.hpp"
#include "tolerances.hpp"

namespace vegam {
namespace detail {

namespace {

using V3 = Eigen::Vector3d;

constexpr value_type kMaxError = 1e-4;
constexpr value_type kPlanarTolerance = 1e-9;
constexpr int kMaxSplits = 5;          // halvings of a grid interval
constexpr std::size_t kMaxPieces = 8;  // per gridpoint, on average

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

}  // namespace

NormFaces ToolCurve::inscribedPolygon(int sides) { return regularPolygon(sides); }

const NormFaces& ToolCurve::unitPolygon2D() {
  static const NormFaces poly = regularPolygon(8);
  return poly;
}

const NormFaces& ToolCurve::unitPolyhedron3D() {
  static const NormFaces poly = [] {
    NormFaces f;
    Matrix normals;
    constraint::buildInscribed3DPolyhedron(12, normals, f.radius);
    f.normals = normals;
    return f;
  }();
  return poly;
}

value_type ToolCurve::normLimitAt(Quantity q, value_type s) const {
  if (q == kVelocity) return velocity()->limitAt(s);
  if (q == kAcceleration) return acceleration()->limitAt(s);
  return jerk()->limitAt(s);
}

bool ToolCurve::add(const LinearConstraint& c, std::size_t id, const Probe& probe) {
  auto take = [&](Quantity q, bool isBox, const auto& x, auto&& probeFn) {
    const void* existing = isBox ? static_cast<const void*>(m_box[q]) : m_norm[q];
    if (existing || (m_hasAxes && m_axes != x.axes())) return false;
    if (isBox) {
      const auto& box = static_cast<const constraint::ComponentwiseConstraint&>(c);
      if (box.count() < 1 || box.count() > 3) return false;
    }
    // Explicit axes (e.g. kLinear / kAngular) group by axes and verify consistency in setGrid().
    // Empty axes can represent distinct frames (e.g. linear vs angular 3D callbacks), so
    // disambiguate them via Jacobian probes at up to 3 moving points and reject invalid callbacks
    // immediately so they never poison a valid curve.
    bool gotProbe = false;
    Eigen::Index pSize = 0;
    V3 pVel[Probe::kMax] = {V3::Zero(), V3::Zero(), V3::Zero()};
    if (x.axes().empty()) {
      if (probe.count == 0) {
        if (m_hasAxes) return false;
      } else {
        gotProbe = true;
        for (int i = 0; i < probe.count && gotProbe; ++i) {
          try {
            gotProbe = readVec(probeFn(i), pSize, pVel[i]);
          } catch (...) {
            gotProbe = false;
          }
        }
        if (m_hasAxes) {
          if (!m_hasProbe || !gotProbe || pSize != m_probeSize) return false;
          for (int i = 0; i < probe.count; ++i)
            if (!sameVec(pVel[i], m_probeVel[i])) return false;
        }
      }
    }
    if (isBox) {
      m_box[q] = static_cast<const constraint::ComponentwiseConstraint*>(&c);
      m_boxId[q] = id;
    } else {
      m_norm[q] = &c;
      m_id[q] = id;
    }
    if (!m_hasAxes) {
      m_axes = x.axes();
      m_hasAxes = true;
      if (gotProbe) {
        m_hasProbe = true;
        m_probeSize = pSize;
        for (int i = 0; i < probe.count; ++i) m_probeVel[i] = pVel[i];
      }
    }
    return true;
  };
  // Exact types: a derived constraint may override anything.
  if (typeid(c) == typeid(constraint::ToolVelocityNorm)) {
    const auto& x = static_cast<const constraint::ToolVelocityNorm&>(c);
    return take(kVelocity, false, x,
                [&](int i) { return x.toolVelocity(probe.q[i], probe.dq[i]); });
  }
  if (typeid(c) == typeid(constraint::ToolAccelerationNorm)) {
    const auto& x = static_cast<const constraint::ToolAccelerationNorm&>(c);
    return take(kAcceleration, false, x,
                [&](int i) { return x.toolAcceleration(probe.q[i], probe.zero, probe.dq[i]); });
  }
  if (typeid(c) == typeid(constraint::ToolJerkNorm)) {
    const auto& x = static_cast<const constraint::ToolJerkNorm&>(c);
    return take(kJerk, false, x,
                [&](int i) { return x.toolJerk(probe.q[i], probe.zero, probe.zero, probe.dq[i]); });
  }
  if (typeid(c) == typeid(constraint::ToolVelocity)) {
    const auto& x = static_cast<const constraint::ToolVelocity&>(c);
    return take(kVelocity, true, x, [&](int i) { return x.toolVelocity(probe.q[i], probe.dq[i]); });
  }
  if (typeid(c) == typeid(constraint::ToolAcceleration)) {
    const auto& x = static_cast<const constraint::ToolAcceleration&>(c);
    return take(kAcceleration, true, x,
                [&](int i) { return x.toolAcceleration(probe.q[i], probe.zero, probe.dq[i]); });
  }
  if (typeid(c) == typeid(constraint::ToolJerk)) {
    const auto& x = static_cast<const constraint::ToolJerk&>(c);
    return take(kJerk, true, x,
                [&](int i) { return x.toolJerk(probe.q[i], probe.zero, probe.zero, probe.dq[i]); });
  }
  return false;
}

bool ToolCurve::read(const Vector& v, V3& out) { return readVec(v, m_components, out); }

bool ToolCurve::callVelocity(const Vector& q, const Vector& dq, V3& out) {
  if (velocity()) return read(velocity()->toolVelocity(q, dq), out);
  if (velocityBox()) return read(velocityBox()->toolVelocity(q, dq), out);
  const Vector zero = Vector::Zero(dq.size());
  if (acceleration()) return read(acceleration()->toolAcceleration(q, zero, dq), out);
  return read(accelerationBox()->toolAcceleration(q, zero, dq), out);
}

bool ToolCurve::callAcceleration(const Vector& q, const Vector& dq, const Vector& ddq, V3& out) {
  if (acceleration()) return read(acceleration()->toolAcceleration(q, dq, ddq), out);
  return read(accelerationBox()->toolAcceleration(q, dq, ddq), out);
}

bool ToolCurve::callJerk(const Vector& q, const Vector& dq, const Vector& ddq, const Vector& dddq,
                         V3& out) {
  if (jerk()) return read(jerk()->toolJerk(q, dq, ddq, dddq), out);
  return read(jerkBox()->toolJerk(q, dq, ddq, dddq), out);
}

value_type ToolCurve::limitScaleAt(Quantity q, value_type s) const {
  value_type out = infty;
  if (m_norm[q]) out = std::min(out, normLimitAt(q, s));
  if (m_box[q]) out = std::min(out, boxLimitScale(*m_box[q], s));
  return out;
}

bool ToolCurve::setGrid(const PiecewisePolyPath& path, const Vector& grid) {
  const std::size_t n = static_cast<std::size_t>(grid.size()), N = n - 1;
  const bool hadGrid = m_ready;
  m_ready = false;
  if (!hadGrid) {
    m_components = 0;
    if (!restsWithoutMotion(path)) return false;
    m_q.resize(path.configSize());
    for (Vector* v : {&m_dq, &m_ddq, &m_dddq, &m_side}) v->resize(path.dof());
  }
  std::vector<Node> oldNodes(n);
  std::vector<Piece> oldPieces;
  std::vector<std::size_t> oldFirst(N, 0);
  oldPieces.reserve(N);
  oldNodes.swap(m_nodes);
  oldPieces.swap(m_pieces);
  oldFirst.swap(m_firstPiece);
  const std::vector<Eigen::Index> old =
      hadGrid ? matchGridNodes(m_grid, grid) : std::vector<Eigen::Index>(n, -1);
  const Vector h = grid.tail(grid.size() - 1) - grid.head(grid.size() - 1);
  for (std::size_t i = 0; i < n; ++i) {
    const Eigen::Index k = static_cast<Eigen::Index>(i);
    if (old[i] >= 0)
      m_nodes[i] = oldNodes[static_cast<std::size_t>(old[i])];
    else if (!evaluateNode(path, grid[k], i > 0 ? h[k - 1] : 0, i < N ? h[k] : 0, m_nodes[i]))
      return false;
  }

  m_normal.assign(N, V3::Zero());
  std::size_t b = 0;
  for (std::size_t k = 0; k < N; ++k) {
    const Eigen::Index i = static_cast<Eigen::Index>(k);
    m_firstPiece[k] = m_pieces.size();
    if (old[k] >= 0 && old[k + 1] == old[k] + 1) {
      const std::size_t o = static_cast<std::size_t>(old[k]);
      std::size_t pEnd = oldFirst[o] + 1;
      const value_type oEnd = m_grid[static_cast<Eigen::Index>(o) + 1];
      while (pEnd < oldPieces.size() && oldPieces[pEnd].start < oEnd) ++pEnd;
      m_pieces.insert(m_pieces.end(), oldPieces.begin() + static_cast<std::ptrdiff_t>(oldFirst[o]),
                      oldPieces.begin() + static_cast<std::ptrdiff_t>(pEnd));
    } else if (!forEachBreakpointSpan(
                   path, grid[i], grid[i + 1], b, m_nodes[k], m_nodes[k + 1],
                   [&](value_type s, value_type hb, value_type ha, Node& out) {
                     return evaluateNode(path, s, hb, ha, out);
                   },
                   [&](value_type s0, value_type s1, const Node& n0, const Node& n1) {
                     return addPieces(path, s0, s1, n0, n1, 0);
                   })) {
      return false;
    }
  }
  m_grid = grid;
  if (jerk())
    for (std::size_t k = 0; k < N; ++k) findPlane(k, h[static_cast<Eigen::Index>(k)]);
  m_ready = true;
  return true;
}

bool ToolCurve::evaluateNode(const PiecewisePolyPath& path, value_type s, value_type hBefore,
                             value_type hAfter, Node& out) {
  path.evalInto(s, 0, m_q);
  path.evalInto(s, 1, m_dq);
  if (!callVelocity(m_q, m_dq, out.d1)) return false;
  out.d2[kBefore] = out.d2[kAfter] = out.d3[kBefore] = out.d3[kAfter] = V3::Zero();
  if (!hasAcceleration()) return true;
  path.evalInto(s, 2, m_ddq);
  const value_type h = std::max(hBefore, hAfter);
  const value_type before = s - kOneSidedOffset * hBefore, after = s + kOneSidedOffset * hAfter;
  path.evalInto(after, 3, m_dddq);
  const bool curvatureJumps = pathDerivativeJumps(path, 2, s, hBefore, hAfter, m_ddq,
                                                  h * m_dddq.cwiseAbs().maxCoeff(), m_side);
  if (curvatureJumps) {
    if (!callAcceleration(m_q, m_dq, m_side, out.d2[kBefore])) return false;
    path.evalInto(after, 2, m_ddq);
  }
  if (!callAcceleration(m_q, m_dq, m_ddq, out.d2[kAfter])) return false;
  if (!curvatureJumps) out.d2[kBefore] = out.d2[kAfter];
  if (!hasJerk()) return true;
  if (hAfter > 0 && !callJerk(m_q, m_dq, m_ddq, m_dddq, out.d3[kAfter])) return false;
  if (hBefore > 0) {
    if (hAfter > 0 && !curvatureJumps &&
        !pathDerivativeJumps(path, 3, s, hBefore, hAfter, m_dddq, 0, m_side)) {
      out.d3[kBefore] = out.d3[kAfter];
    } else {
      path.evalInto(before, 2, m_ddq);
      path.evalInto(before, 3, m_dddq);
      if (!callJerk(m_q, m_dq, m_ddq, m_dddq, out.d3[kBefore])) return false;
    }
  }
  return true;
}

bool ToolCurve::addPieces(const PiecewisePolyPath& path, value_type s0, value_type s1,
                          const Node& n0, const Node& n1, int splits) {
  const value_type h = s1 - s0;
  Piece piece;
  piece.start = s0;
  V3* const c = piece.c;
  const V3 &f0 = n0.d1, &f1 = n1.d1, &g0 = n0.d2[kAfter], &g1 = n1.d2[kBefore];
  value_type check = 0.1;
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
    if (!callVelocity(m_q, m_dq, fm) || !callAcceleration(m_q, m_dq, m_ddq, gm)) return false;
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
      path.evalInto(s0 + 0.25 * j * h, 0, m_q);
      path.evalInto(s0 + 0.25 * j * h, 1, m_dq);
      if (!callVelocity(m_q, m_dq, f[j])) return false;
    }
    for (int order = 1; order < 5; ++order)
      for (int j = 4; j >= order; --j) f[j] = (f[j] - f[j - 1]) / order;
    const value_type m = h / 4, m2 = m * m;
    c[0] = f0;
    c[1] = (f[1] - f[2] + 2 * f[3] - 6 * f[4]) / m;
    c[2] = (f[2] - 3 * f[3] + 11 * f[4]) / m2;
    c[3] = (f[3] - 6 * f[4]) / (m2 * m);
    c[4] = f[4] / (m2 * m2);
    c[5].setZero();
  }
  if (matches(path, piece, s0, check * h, h)) {
    m_pieces.push_back(piece);
    return true;
  }
  if (splits == kMaxSplits || m_pieces.size() > kMaxPieces * m_nodes.size()) return false;
  const value_type mid = s0 + 0.5 * h;
  Node node;
  return evaluateNode(path, mid, h / 2, h / 2, node) &&
         addPieces(path, s0, mid, n0, node, splits + 1) &&
         addPieces(path, mid, s1, node, n1, splits + 1);
}

bool ToolCurve::matches(const PiecewisePolyPath& path, const Piece& piece, value_type start,
                        value_type u, value_type h) {
  const value_type s = start + u;
  path.evalInto(s, 0, m_q);
  path.evalInto(s, 1, m_dq);
  Point p;
  evalPiece(piece.c, u, p);
  const value_type speed = p.d1.norm() + h * p.d2.norm();
  V3 exact;
  if (!callVelocity(m_q, m_dq, exact) || (exact - p.d1).norm() > kMaxError * speed) return false;
  if (!hasAcceleration()) return true;
  path.evalInto(s, 2, m_ddq);
  value_type ratio = 0;
  if (hasVelocity()) {
    const value_type limit = limitScaleAt(kVelocity, s);
    if (limit > 0 && std::isfinite(limit)) ratio = speed / limit;
  }
  auto close = [&](const V3& approx, value_type limit, int order) {
    const value_type rounding = 1e-12 * speed / std::pow(h, order);
    const value_type atSpeedLimit = std::isfinite(limit) ? std::pow(ratio, order + 1) * limit : 0;
    return (exact - approx).norm() <= kMaxError * std::max(exact.norm(), atSpeedLimit) + rounding;
  };
  if (!callAcceleration(m_q, m_dq, m_ddq, exact) || !close(p.d2, limitScaleAt(kAcceleration, s), 1))
    return false;
  if (!hasJerk()) return true;
  path.evalInto(s, 3, m_dddq);
  return callJerk(m_q, m_dq, m_ddq, m_dddq, exact) && close(p.d3, limitScaleAt(kJerk, s), 2);
}

void ToolCurve::findPlane(std::size_t k, value_type h) {
  const std::size_t first = m_firstPiece[k];
  const value_type end = m_grid[static_cast<Eigen::Index>(k) + 1];
  std::size_t last = first + 1;
  while (last < m_pieces.size() && m_pieces[last].start < end) ++last;
  auto forEachTerm = [&](auto&& f) {
    for (std::size_t p = first; p < last; ++p) {
      value_type scale = 1;
      for (const V3& c : m_pieces[p].c) {
        f(V3(scale * c));
        scale *= h;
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
  Vector q = path.evalSingle(I[0], 0), dq = path.evalSingle(I[0], 1);
  V3 tmp = V3::Zero();
  auto restZero = [&](const Vector& v) { return read(v, tmp) && tmp.isZero(0); };
  if (acceleration() && !restZero(acceleration()->toolAcceleration(q, zero, zero))) return false;
  if (accelerationBox() && !restZero(accelerationBox()->toolAcceleration(q, zero, zero)))
    return false;
  if (jerk() && !restZero(jerk()->toolJerk(q, zero, zero, zero))) return false;
  if (jerkBox() && !restZero(jerkBox()->toolJerk(q, zero, zero, zero))) return false;

  auto pairMatches = [&](const Vector& a, const Vector& b) {
    V3 u, v;
    return read(a, u) && read(b, v) && sameVec(u, v);
  };
  auto checkPairAt = [&](value_type s) {
    const Vector qs = path.evalSingle(s, 0), dqs = path.evalSingle(s, 1);
    if (dqs.squaredNorm() > dq.squaredNorm()) {
      q = qs;
      dq = dqs;
    }
    if (velocity() && velocityBox() &&
        !pairMatches(velocity()->toolVelocity(qs, dqs), velocityBox()->toolVelocity(qs, dqs)))
      return false;
    if (acceleration() && accelerationBox()) {
      const Vector ddqs = path.evalSingle(s, 2);
      if (!pairMatches(acceleration()->toolAcceleration(qs, dqs, ddqs),
                       accelerationBox()->toolAcceleration(qs, dqs, ddqs)))
        return false;
    }
    if (jerk() && jerkBox()) {
      const Vector ddqs = path.evalSingle(s, 2), dddqs = path.evalSingle(s, 3);
      if (!pairMatches(jerk()->toolJerk(qs, dqs, ddqs, dddqs),
                       jerkBox()->toolJerk(qs, dqs, ddqs, dddqs)))
        return false;
    }
    return true;
  };
  for (const value_type frac : {0.17, 0.5, 0.83})
    if (!checkPairAt(I[0] + frac * (I[1] - I[0]))) return false;
  if (dq.isZero(0)) {
    const auto& breaks = path.breakpoints();
    for (std::size_t i = 0; i + 1 < breaks.size() && dq.isZero(0); ++i)
      if (!checkPairAt(0.5 * (breaks[i] + breaks[i + 1]))) return false;
  }
  if (!hasAcceleration() || dq.isZero(0)) return true;
  V3 va, v;
  if (!callAcceleration(q, zero, dq, va)) return false;
  auto ok = [&](const Vector& out) { return read(out, v) && sameVec(v, va); };
  return (!velocity() || ok(velocity()->toolVelocity(q, dq))) &&
         (!velocityBox() || ok(velocityBox()->toolVelocity(q, dq))) &&
         (!(acceleration() && accelerationBox()) ||
          ok(accelerationBox()->toolAcceleration(q, zero, dq))) &&
         (!jerk() || ok(jerk()->toolJerk(q, zero, zero, dq))) &&
         (!jerkBox() || ok(jerkBox()->toolJerk(q, zero, zero, dq)));
}

void ToolCurve::values(Eigen::Index k, value_type u, value_type sd, value_type sdd, value_type sddd,
                       V3& vel, V3& acc, V3& jrk) const {
  const V3* c = locate(k, u);
  const value_type sd2 = sd * sd, b3 = 3 * sd * sdd, sd3 = sd2 * sd;
  for (int i = 0; i < 3; ++i) {
    const value_type c0 = c[0][i], c1 = c[1][i], c2 = c[2][i], c3 = c[3][i], c4 = c[4][i],
                     c5 = c[5][i];
    const value_type p1 = c0 + u * (c1 + u * (c2 + u * (c3 + u * (c4 + u * c5))));
    const value_type p2 = c1 + u * (2 * c2 + u * (3 * c3 + u * (4 * c4 + 5 * u * c5)));
    const value_type p3 = 2 * c2 + u * (6 * c3 + u * (12 * c4 + 20 * u * c5));
    vel[i] = p1 * sd;
    acc[i] = p1 * sdd + p2 * sd2;
    jrk[i] = p1 * sddd + p2 * b3 + p3 * sd3;
  }
}

std::unique_ptr<ToolCurves> ToolCurves::create(const LinearConstraintPtrs& constraints,
                                               const GeometricPath& path) {
  const auto* pp = dynamic_cast<const PiecewisePolyPath*>(&path);
  if (!pp || path.configSize() != path.dof()) return nullptr;
  const Bound I = pp->pathInterval();
  ToolCurve::Probe probe;
  probe.zero.setZero(path.dof());
  auto tryProbe = [&](value_type s) {
    if (probe.count >= ToolCurve::Probe::kMax) return;
    const Vector dqs = pp->evalSingle(s, 1);
    if (dqs.isZero(0)) return;
    probe.q[probe.count] = pp->evalSingle(s, 0);
    probe.dq[probe.count] = dqs;
    ++probe.count;
  };
  for (const value_type frac : {0.17, 0.5, 0.83}) tryProbe(I[0] + frac * (I[1] - I[0]));
  if (probe.count < ToolCurve::Probe::kMax) {
    const auto& breaks = pp->breakpoints();
    for (std::size_t i = 0; i + 1 < breaks.size() && probe.count < ToolCurve::Probe::kMax; ++i)
      tryProbe(0.5 * (breaks[i] + breaks[i + 1]));
  }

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
    if (!t.setGrid(*m_path, grid)) continue;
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
