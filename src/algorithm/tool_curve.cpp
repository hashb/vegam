#include "algorithm/tool_curve.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <type_traits>
#include <typeinfo>

#include "constraint/norm_polytope.hpp"
#include "tolerances.hpp"

namespace vegam {
namespace detail {

namespace {

using V3 = Eigen::Vector3d;

// Largest accepted interpolation error, relative to the limit at the highest path speed that the
// tool speed limit allows. Well below the tolerance of the limit check.
constexpr value_type kMaxError = 1e-4;
constexpr value_type kPlanarTolerance = 1e-9;
constexpr int kMaxSplits = 5;           // halvings of a grid interval
constexpr std::size_t kMaxPieces = 8;   // per gridpoint, on average
constexpr value_type kMinPiece = 1e-6;  // between breakpoints, relative to the interval
constexpr int kCoarseAccelerationFaces = 8;
constexpr int kCoarseJerkFaces = 12;

NormFaces polygon(int sides) {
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

NormFaces polyhedron(int faces) {
  NormFaces f;
  Matrix normals;
  constraint::buildInscribed3DPolyhedron(faces, normals, f.radius);
  f.normals = normals;
  return f;
}

}  // namespace

const NormFaces& ToolCurve::accelerationFaces(bool coarse) const {
  static const NormFaces few = polygon(kCoarseAccelerationFaces);
  return coarse && m_accelerationFaces.normals.rows() > few.normals.rows() ? few
                                                                           : m_accelerationFaces;
}

const NormFaces& ToolCurve::jerkFaces(bool planar, bool coarse) const {
  static const NormFaces few = polyhedron(kCoarseJerkFaces);
  static const NormFaces fewPlanar = polygon(kCoarseJerkFaces);
  const NormFaces& full = planar ? m_planarJerkFaces : m_jerkFaces;
  const NormFaces& reduced = planar ? fewPlanar : few;
  return coarse && full.normals.rows() > reduced.normals.rows() ? reduced : full;
}

bool ToolCurve::add(const LinearConstraint& c, std::size_t id) {
  // Exact types: a derived constraint may override anything.
  auto sameAxes = [&](const auto& x) {
    return (!m_velocity || m_velocity->axes() == x.axes()) &&
           (!m_acceleration || m_acceleration->axes() == x.axes()) &&
           (!m_jerk || m_jerk->axes() == x.axes());
  };
  auto take = [&](const auto*& slot, Quantity quantity) {
    const auto& x = static_cast<std::remove_reference_t<decltype(*slot)>&>(c);
    if (slot || !sameAxes(x)) return false;
    slot = &x;
    m_id[quantity] = id;
    return true;
  };
  if (typeid(c) == typeid(constraint::ToolVelocityNorm)) return take(m_velocity, kVelocity);
  if (typeid(c) == typeid(constraint::ToolAccelerationNorm))
    return take(m_acceleration, kAcceleration);
  if (typeid(c) == typeid(constraint::ToolJerkNorm)) return take(m_jerk, kJerk);
  return false;
}

// A jerk function alone does not give p' and p'' separately.
bool ToolCurve::usable() const { return m_acceleration || (m_velocity && !m_jerk); }

bool ToolCurve::read(const Vector& v, V3& out) {
  if (m_components == 0) m_components = v.size();
  if (v.size() != m_components || v.size() < 1 || v.size() > 3 || !v.allFinite()) return false;
  out.setZero();
  out.head(v.size()) = v;
  return true;
}

bool ToolCurve::callVelocity(const Vector& q, const Vector& dq, V3& out) {
  if (m_velocity) return read(m_velocity->toolVelocity(q, dq), out);
  return read(m_acceleration->toolAcceleration(q, Vector::Zero(dq.size()), dq), out);
}

bool ToolCurve::callAcceleration(const Vector& q, const Vector& dq, const Vector& ddq, V3& out) {
  return read(m_acceleration->toolAcceleration(q, dq, ddq), out);
}

bool ToolCurve::callJerk(const Vector& q, const Vector& dq, const Vector& ddq, const Vector& dddq,
                         V3& out) {
  return read(m_jerk->toolJerk(q, dq, ddq, dddq), out);
}

bool ToolCurve::setGrid(const PiecewisePolyPath& path, const Vector& grid) {
  const std::size_t n = static_cast<std::size_t>(grid.size()), N = n - 1;
  const Eigen::Index nOld = m_ready ? m_grid.size() : 0;
  m_ready = false;
  if (nOld == 0) {
    m_components = 0;
    if (!restsWithoutMotion(path)) return false;
    m_q.resize(path.configSize());
    for (Vector* v : {&m_dq, &m_ddq, &m_dddq, &m_side}) v->resize(path.dof());
  }
  std::vector<Node> oldNodes(n);
  std::vector<Piece> oldPieces;
  std::vector<std::size_t> oldFirst(1, 0);
  oldPieces.reserve(N);
  oldFirst.reserve(n);
  oldNodes.swap(m_nodes);
  oldPieces.swap(m_pieces);
  oldFirst.swap(m_firstPiece);
  std::vector<Eigen::Index> old(n, -1);  // index in the previous grid
  for (Eigen::Index i = 0, o = 0; i < grid.size(); ++i) {
    while (o < nOld && m_grid[o] < grid[i]) ++o;
    if (o < nOld && m_grid[o] == grid[i]) old[static_cast<std::size_t>(i)] = o;
  }
  const Vector h = grid.tail(grid.size() - 1) - grid.head(grid.size() - 1);
  for (std::size_t i = 0; i < n; ++i) {
    const Eigen::Index k = static_cast<Eigen::Index>(i);
    if (old[i] >= 0)
      m_nodes[i] = oldNodes[static_cast<std::size_t>(old[i])];
    else if (!evaluateNode(path, grid[k], i > 0 ? h[k - 1] : 0, i < N ? h[k] : 0, m_nodes[i]))
      return false;
  }

  m_normal.assign(N, V3::Zero());
  const std::vector<value_type>& breaks = path.breakpoints();
  std::size_t b = 0;
  for (std::size_t k = 0; k < N; ++k) {
    const Eigen::Index i = static_cast<Eigen::Index>(k);
    if (old[k] >= 0 && old[k + 1] == old[k] + 1) {
      const std::size_t o = static_cast<std::size_t>(old[k]);
      m_pieces.insert(m_pieces.end(), oldPieces.begin() + static_cast<std::ptrdiff_t>(oldFirst[o]),
                      oldPieces.begin() + static_cast<std::ptrdiff_t>(oldFirst[o + 1]));
    } else {
      // Pieces between the breakpoints inside the interval.
      const value_type end = grid[i + 1], gap = kMinPiece * h[i];
      value_type start = grid[i];
      Node node = m_nodes[k];
      while (b < breaks.size() && breaks[b] <= start + gap) ++b;
      for (; b < breaks.size() && breaks[b] < end - gap; ++b) {
        if (breaks[b] <= start + gap) continue;
        Node next;
        if (!evaluateNode(path, breaks[b], breaks[b] - start, end - breaks[b], next) ||
            !addPieces(path, grid[i], start, breaks[b], node, next, 0))
          return false;
        start = breaks[b];
        node = next;
      }
      if (!addPieces(path, grid[i], start, end, node, m_nodes[k + 1], 0)) return false;
    }
    m_firstPiece.push_back(m_pieces.size());
    if (m_jerk) findPlane(k, h[i]);
  }
  m_grid = grid;
  m_ready = true;
  return true;
}

bool ToolCurve::evaluateNode(const PiecewisePolyPath& path, value_type s, value_type hBefore,
                             value_type hAfter, Node& out) {
  path.evalInto(s, 0, m_q);
  path.evalInto(s, 1, m_dq);
  if (!callVelocity(m_q, m_dq, out.d1)) return false;
  out.d2[kBefore] = out.d2[kAfter] = out.d3[kBefore] = out.d3[kAfter] = V3::Zero();
  if (!m_acceleration) return true;
  // One-sided derivatives share a call unless the path has a jump here.
  constexpr value_type kSame = 1e-8;
  path.evalInto(s, 2, m_ddq);
  const value_type h = std::max(hBefore, hAfter);
  const value_type before = s - kOneSidedOffset * hBefore, after = s + kOneSidedOffset * hAfter;
  auto jumps = [&](int order, const Vector& value, value_type change) {
    path.evalInto(before, order, m_side);
    return hBefore > 0 && hAfter > 0 &&
           (m_side - value).cwiseAbs().maxCoeff() > kSame * (value.cwiseAbs().maxCoeff() + change);
  };
  path.evalInto(after, 3, m_dddq);
  const bool curvatureJumps = jumps(2, m_ddq, h * m_dddq.cwiseAbs().maxCoeff());
  if (curvatureJumps) {
    if (!callAcceleration(m_q, m_dq, m_side, out.d2[kBefore])) return false;
    path.evalInto(after, 2, m_ddq);
  }
  if (!callAcceleration(m_q, m_dq, m_ddq, out.d2[kAfter])) return false;
  if (!curvatureJumps) out.d2[kBefore] = out.d2[kAfter];
  if (!m_jerk) return true;
  if (hAfter > 0 && !callJerk(m_q, m_dq, m_ddq, m_dddq, out.d3[kAfter])) return false;
  if (hBefore > 0) {
    if (hAfter > 0 && !curvatureJumps && !jumps(3, m_dddq, 0)) {
      out.d3[kBefore] = out.d3[kAfter];
    } else {
      path.evalInto(before, 2, m_ddq);
      path.evalInto(before, 3, m_dddq);
      if (!callJerk(m_q, m_dq, m_ddq, m_dddq, out.d3[kBefore])) return false;
    }
  }
  return true;
}

// Interpolates [s0, s1], inside the interval that starts at `origin` and without breakpoints
// strictly inside. Splits it in halves until the interpolant matches the kinematics functions.
bool ToolCurve::addPieces(const PiecewisePolyPath& path, value_type origin, value_type s0,
                          value_type s1, const Node& n0, const Node& n1, int splits) {
  const value_type h = s1 - s0;
  Piece piece;
  piece.offset = s0 - origin;
  V3* const c = piece.c;
  const V3 &f0 = n0.d1, &f1 = n1.d1, &g0 = n0.d2[kAfter], &g1 = n1.d2[kBefore];
  value_type check;  // where the interpolation error peaks, as a fraction of the piece
  if (m_jerk) {
    // p', p'' and p''' at both ends.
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
  } else if (m_acceleration) {
    // p' and p'' at both ends and the midpoint: Newton's form in x = 2 u / h on 0, 0, 1, 1, 2, 2.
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
    check = 0.1;
  } else {
    // p' at five equidistant points: Newton's form in x = 4 u / h on 0, 1, 2, 3, 4.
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
    check = 0.1;
  }
  if (matches(path, piece, s0, check * h, h)) {
    m_pieces.push_back(piece);
    return true;
  }
  if (splits == kMaxSplits || m_pieces.size() > kMaxPieces * m_nodes.size()) return false;
  const value_type mid = s0 + 0.5 * h;
  Node node;
  return evaluateNode(path, mid, h / 2, h / 2, node) &&
         addPieces(path, origin, s0, mid, n0, node, splits + 1) &&
         addPieces(path, origin, mid, s1, node, n1, splits + 1);
}

// Compares a piece that starts at `start` and has length h with calls of the kinematics functions
// at distance u. Also catches functions in a moving frame, of different tool points, or that are
// not derivatives of each other.
bool ToolCurve::matches(const PiecewisePolyPath& path, const Piece& piece, value_type start,
                        value_type u, value_type h) {
  const value_type s = start + u;
  path.evalInto(s, 0, m_q);
  path.evalInto(s, 1, m_dq);
  Point p;
  evalPiece(piece.c, u, p);
  // Size of the tool velocity per unit path speed around this point.
  const value_type speed = p.d1.norm() + h * p.d2.norm();
  V3 exact;
  if (!callVelocity(m_q, m_dq, exact) || (exact - p.d1).norm() > kMaxError * speed) return false;
  if (!m_acceleration) return true;
  path.evalInto(s, 2, m_ddq);
  value_type ratio = 0;  // to the tool speed limit, per unit path speed
  if (m_velocity) {
    const value_type limit = m_velocity->limitAt(s);
    if (limit > 0) ratio = speed / limit;
  }
  auto close = [&](const V3& approx, value_type limit, int order) {
    // The rounding error of the interpolant grows with 1 / h^order.
    const value_type rounding = 1e-12 * speed / std::pow(h, order);
    const value_type atSpeedLimit = std::isfinite(limit) ? std::pow(ratio, order + 1) * limit : 0;
    return (exact - approx).norm() <= kMaxError * std::max(exact.norm(), atSpeedLimit) + rounding;
  };
  if (!callAcceleration(m_q, m_dq, m_ddq, exact) || !close(p.d2, m_acceleration->limitAt(s), 1))
    return false;
  if (!m_jerk) return true;
  path.evalInto(s, 3, m_dddq);
  return callJerk(m_q, m_dq, m_ddq, m_dddq, exact) && close(p.d3, m_jerk->limitAt(s), 2);
}

// Finds the plane that contains all the polynomial coefficients of interval k, if there is one.
void ToolCurve::findPlane(std::size_t k, value_type h) {
  const std::size_t first = m_firstPiece[k], last = m_firstPiece[k + 1];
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
  // Gravity or another term at rest is not part of the curve. Also check that the velocity,
  // acceleration and jerk functions share the same Jacobian J(q) q' (i.e. same link and frame).
  const Bound I = path.pathInterval();
  const Vector zero = Vector::Zero(path.dof());
  Vector q = path.evalSingle(I[0], 0);
  V3 a = V3::Zero(), j = V3::Zero();
  if ((m_acceleration && !callAcceleration(q, zero, zero, a)) ||
      (m_jerk && !callJerk(q, zero, zero, zero, j)) || !a.isZero(0) || !j.isZero(0))
    return false;
  if (!m_acceleration || (!m_velocity && !m_jerk)) return true;
  Vector dq = path.evalSingle(I[0], 1);
  for (const value_type frac : {0.25, 0.5, 0.75}) {
    const value_type s = I[0] + frac * (I[1] - I[0]);
    const Vector candidate = path.evalSingle(s, 1);
    if (candidate.squaredNorm() > dq.squaredNorm()) {
      q = path.evalSingle(s, 0);
      dq = candidate;
    }
  }
  if (dq.isZero(0)) return true;
  V3 va;
  if (!callAcceleration(q, zero, dq, va)) return false;
  auto same = [](const V3& u, const V3& v) {
    return (u - v).norm() <= 1e-6 * std::max(u.norm(), v.norm());
  };
  if (m_velocity) {
    V3 vv;
    if (!read(m_velocity->toolVelocity(q, dq), vv) || !same(vv, va)) return false;
  }
  if (m_jerk) {
    V3 vj;
    if (!callJerk(q, zero, zero, dq, vj) || !same(vj, va)) return false;
  }
  return true;
}

void ToolCurve::norms(Eigen::Index k, value_type u, value_type sd, value_type sdd, value_type sddd,
                      value_type* out) const {
  const V3* c = locate(k, u);
  const value_type sd2 = sd * sd, b3 = 3 * sd * sdd, sd3 = sd2 * sd;
  value_type v2 = 0, a2 = 0, j2 = 0;
  for (int i = 0; i < 3; ++i) {
    const value_type c0 = c[0][i], c1 = c[1][i], c2 = c[2][i], c3 = c[3][i], c4 = c[4][i],
                     c5 = c[5][i];
    const value_type p1 = c0 + u * (c1 + u * (c2 + u * (c3 + u * (c4 + u * c5))));
    const value_type p2 = c1 + u * (2 * c2 + u * (3 * c3 + u * (4 * c4 + 5 * u * c5)));
    const value_type p3 = 2 * c2 + u * (6 * c3 + u * (12 * c4 + 20 * u * c5));
    const value_type v = p1 * sd, a = p1 * sdd + p2 * sd2, j = p1 * sddd + p2 * b3 + p3 * sd3;
    v2 += v * v;
    a2 += a * a;
    j2 += j * j;
  }
  out[kVelocity] = std::sqrt(v2);
  out[kAcceleration] = std::sqrt(a2);
  out[kJerk] = std::sqrt(j2);
}

std::unique_ptr<ToolCurves> ToolCurves::create(const LinearConstraintPtrs& constraints,
                                               const GeometricPath& path) {
  const auto* pp = dynamic_cast<const PiecewisePolyPath*>(&path);
  if (!pp || path.configSize() != path.dof()) return nullptr;
  std::unique_ptr<ToolCurves> out(new ToolCurves());
  std::vector<ToolCurve> curves;
  for (std::size_t c = 0; c < constraints.size(); ++c) {
    const bool added = std::any_of(curves.begin(), curves.end(),
                                   [&](ToolCurve& t) { return t.add(*constraints[c], c); });
    if (ToolCurve t; !added && t.add(*constraints[c], c)) curves.push_back(std::move(t));
  }
  curves.erase(
      std::remove_if(curves.begin(), curves.end(), [](const ToolCurve& t) { return !t.usable(); }),
      curves.end());
  if (curves.empty()) return nullptr;
  for (ToolCurve& t : curves) {
    if (t.m_acceleration) t.m_accelerationFaces = polygon(t.m_acceleration->directions());
    if (t.m_jerk) {
      t.m_planarJerkFaces = polygon(t.m_jerk->directions());
      t.m_jerkFaces.normals = t.m_jerk->m_normals3D;
      t.m_jerkFaces.radius = t.m_jerk->m_rho3D;
    }
  }
  out->m_path = pp;
  out->m_curves = std::move(curves);
  out->m_curveOf.assign(constraints.size(), nullptr);
  out->m_quantityOf.assign(constraints.size(), ToolCurve::kVelocity);
  return out;
}

void ToolCurves::setGrid(const Vector& grid) {
  if (onGrid(grid)) return;
  m_grid = grid;
  m_ready.clear();
  std::fill(m_curveOf.begin(), m_curveOf.end(), nullptr);
  for (ToolCurve& t : m_curves) {
    if (!t.setGrid(*m_path, grid)) continue;
    m_ready.push_back(&t);
    auto cover = [&](const void* constraint, ToolCurve::Quantity quantity) {
      if (!constraint) return;
      m_curveOf[t.constraintId(quantity)] = &t;
      m_quantityOf[t.constraintId(quantity)] = quantity;
    };
    cover(t.velocity(), ToolCurve::kVelocity);
    cover(t.acceleration(), ToolCurve::kAcceleration);
    cover(t.jerk(), ToolCurve::kJerk);
  }
}

}  // namespace detail
}  // namespace vegam
