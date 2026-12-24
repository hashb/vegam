#include "algorithm/torque_curve.hpp"

#include <algorithm>
#include <cmath>
#include <typeinfo>

#include "tolerances.hpp"

namespace vegam {
namespace detail {

namespace {

// Largest accepted interpolation error, relative to the torque limits, for a motion that reaches a
// limit. Well below the tolerance of the limit check.
constexpr value_type kMaxError = 2e-4;
// Where the error of the quadratic interpolant peaks, as a fraction of the piece.
constexpr value_type kCheckAt = 0.2113;
constexpr int kMaxSplits = 5;          // halvings of a grid interval
constexpr std::size_t kMaxPieces = 8;  // per gridpoint, on average, for at least kMinNodes
constexpr std::size_t kMinNodes = 64;
constexpr value_type kMinPiece = 1e-6;  // between breakpoints, relative to the interval
constexpr value_type kNoLimit = 1e30;   // stands for an infinite torque limit

}  // namespace

std::unique_ptr<TorqueCurve> TorqueCurve::create(const LinearConstraintPtrs& constraints,
                                                 const GeometricPath& path) {
  const auto* pp = dynamic_cast<const PiecewisePolyPath*>(&path);
  const Eigen::Index dof = path.dof();
  if (!pp || path.configSize() != dof || dof < 1 || dof > kMaxDof) return nullptr;
  std::unique_ptr<TorqueCurve> out(new TorqueCurve());
  for (std::size_t i = 0; i < constraints.size(); ++i) {
    // Exact types: a derived constraint may override anything.
    const LinearConstraint& c = *constraints[i];
    if (typeid(c) == typeid(constraint::JointVelocity)) {
      const auto& velocity = static_cast<const constraint::JointVelocity&>(c);
      if (velocity.dof() == dof) out->m_velocities.push_back(&velocity);
    } else if (typeid(c) == typeid(constraint::JointTorque)) {
      const auto& torque = static_cast<const constraint::JointTorque&>(c);
      if (out->m_torque || torque.isPositionDependent() || torque.dof() != dof) return nullptr;
      out->m_torque = &torque;
      out->m_id = i;
    }
  }
  if (!out->m_torque) return nullptr;

  Vector lower(dof), upper(dof);
  out->m_torque->limitsInto(path.pathInterval()[0], lower, upper);
  if (!(lower.maxCoeff() < 0) || !(upper.minCoeff() > 0)) return nullptr;
  out->m_lower.setConstant(-kNoLimit);
  out->m_upper.setConstant(kNoLimit);
  out->m_lower.head(dof) = lower.array().max(-kNoLimit);
  out->m_upper.head(dof) = upper.array().min(kNoLimit);
  out->m_invLower = out->m_lower.inverse();
  out->m_invUpper = out->m_upper.inverse();

  out->m_path = pp;
  out->m_dof = dof;
  out->m_zero.setZero(dof);
  for (Vector* v : {&out->m_q, &out->m_dq, &out->m_ddq, &out->m_side, &out->m_qd, &out->m_qdd,
                    &out->m_velocityLower, &out->m_velocityUpper})
    v->resize(dof);
  return out;
}

void TorqueCurve::setGrid(const Vector& grid) {
  if (m_rejected || onGrid(grid)) return;
  m_ready = rebuild(grid);
  m_rejected = !m_ready;  // another grid would fail in the same way
}

bool TorqueCurve::rebuild(const Vector& grid) {
  const std::size_t n = static_cast<std::size_t>(grid.size()), N = n - 1;
  const Eigen::Index nOld = m_ready ? m_grid.size() : 0;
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
    const std::size_t node = static_cast<std::size_t>(i);
    while (o < nOld && m_grid[o] < grid[i]) ++o;
    if (o < nOld && m_grid[o] == grid[i]) {
      old[node] = o;
      m_nodes[node] = oldNodes[static_cast<std::size_t>(o)];
    } else if (!evaluateNode(grid[i], i > 0 ? grid[i] - grid[i - 1] : 0,
                             node < N ? grid[i + 1] - grid[i] : 0, m_nodes[node])) {
      return false;
    }
  }

  const std::vector<value_type>& breaks = m_path->breakpoints();
  std::size_t b = 0;
  for (std::size_t k = 0; k < N; ++k) {
    if (old[k] >= 0 && old[k + 1] == old[k] + 1) {
      const std::size_t o = static_cast<std::size_t>(old[k]);
      m_pieces.insert(m_pieces.end(), oldPieces.begin() + static_cast<std::ptrdiff_t>(oldFirst[o]),
                      oldPieces.begin() + static_cast<std::ptrdiff_t>(oldFirst[o + 1]));
    } else {
      // Pieces between the breakpoints inside the interval, where q'' has kinks.
      const Eigen::Index i = static_cast<Eigen::Index>(k);
      const value_type end = grid[i + 1], gap = kMinPiece * (end - grid[i]);
      value_type start = grid[i];
      Node node = m_nodes[k];
      while (b < breaks.size() && breaks[b] <= start + gap) ++b;
      for (; b < breaks.size() && breaks[b] < end - gap; ++b) {
        if (breaks[b] <= start + gap) continue;
        Node next;
        if (!evaluateNode(breaks[b], breaks[b] - start, end - breaks[b], next) ||
            !addPieces(grid[i], start, breaks[b], node, next, infty, 0))
          return false;
        start = breaks[b];
        node = next;
      }
      if (!addPieces(grid[i], start, end, node, m_nodes[k + 1], infty, 0)) return false;
    }
    m_firstPiece.push_back(m_pieces.size());
  }
  m_grid = grid;
  return true;
}

// Interpolates [s0, s1], inside the interval that starts at `origin` and without breakpoints
// strictly inside. Splits it in halves until the interpolant matches the inverse dynamics for
// squared path speeds up to `maxX`.
bool TorqueCurve::addPieces(value_type origin, value_type s0, value_type s1, const Node& n0,
                            const Node& n1, value_type maxX, int splits) {
  const value_type h = s1 - s0, middle = s0 + h / 2;
  Node nm;
  if (!evaluateNode(middle, 0, 0, nm)) return false;
  Piece piece;
  piece.offset = s0 - origin;
  auto fit = [&](Joints Coefficients::*x, const Joints& f0, const Joints& fm, const Joints& f1) {
    piece.k[0].*x = f0;
    piece.k[1].*x = (4 * fm - 3 * f0 - f1) / h;
    piece.k[2].*x = 2 * (f0 - 2 * fm + f1) / (h * h);
  };
  fit(&Coefficients::a, n0.a, nm.a, n1.a);
  fit(&Coefficients::b, n0.b[kAfter], nm.b[kAfter], n1.b[kBefore]);
  fit(&Coefficients::c, n0.c, nm.c, n1.c);
  // The largest path acceleration and squared path speed whose torques stay within the limits.
  auto largest = [&](const Joints& f0, const Joints& fm, const Joints& f1) {
    const Joints size = f0.abs().max(fm.abs()).max(f1.abs());
    value_type out = infty;
    for (Eigen::Index j = 0; j < m_dof; ++j)
      if (size[j] > 0) out = std::min(out, (m_upper[j] - m_lower[j]) / (2 * size[j]));
    return out;
  };
  const value_type sdd = largest(n0.a, nm.a, n1.a);
  const value_type x = std::min(maxX, largest(n0.b[kAfter], nm.b[kAfter], n1.b[kBefore]));
  // The leading error of the interpolant has opposite signs at the two positions. With opposite
  // path accelerations, the errors of a and b add up in one of the two comparisons.
  if (matches(piece, s0, kCheckAt * h, sdd, x) && matches(piece, s0, (1 - kCheckAt) * h, -sdd, x)) {
    m_pieces.push_back(piece);
    return true;
  }
  if (splits == kMaxSplits || m_pieces.size() >= kMaxPieces * std::max(m_nodes.size(), kMinNodes))
    return false;
  // One half can allow much higher speeds than the other, e.g. where q'' rises from zero at the
  // start of a blend. A motion that gets through both only gains 2 sdd h on the way.
  const value_type halfX = x + 2 * sdd * h;
  return addPieces(origin, s0, middle, n0, nm, halfX, splits + 1) &&
         addPieces(origin, middle, s1, nm, n1, halfX, splits + 1);
}

// Compares a piece that starts at path position `start` with the inverse dynamics at distance u, for
// path acceleration `sdd` and squared path speed `x`, or less if a joint speed limit is lower.
bool TorqueCurve::matches(const Piece& piece, value_type start, value_type u, value_type sdd,
                          value_type x) {
  evaluatePath(start + u);
  for (const constraint::JointVelocity* velocity : m_velocities) {
    velocity->limitsInto(start + u, m_velocityLower, m_velocityUpper);
    for (Eigen::Index j = 0; j < m_dof; ++j) {
      if (m_dq[j] == 0) continue;
      const value_type sd = (m_dq[j] > 0 ? m_velocityUpper[j] : m_velocityLower[j]) / m_dq[j];
      x = std::min(x, sd * sd);
    }
  }
  if (!std::isfinite(sdd)) sdd = 0;
  if (!std::isfinite(x)) x = 0;
  m_qd = std::sqrt(x) * m_dq;
  m_qdd = sdd * m_dq + x * m_ddq;
  Joints exact;
  if (!call(m_q, m_qd, m_qdd, exact)) return false;
  auto at = [&](Joints Coefficients::*f) -> Joints {
    return piece.k[0].*f + u * (piece.k[1].*f + u * (piece.k[2].*f));
  };
  const Joints tau = at(&Coefficients::a) * sdd + at(&Coefficients::b) * x + at(&Coefficients::c);
  return ((exact - tau).abs() <= (kMaxError / 2) * (m_upper - m_lower)).all();
}

void TorqueCurve::evaluatePath(value_type s) {
  m_path->evalInto(s, 0, m_q);
  m_path->evalInto(s, 1, m_dq);
  m_path->evalInto(s, 2, m_ddq);
}

// The same three calls as JointTorque, and one more where q'' jumps. The distances to the
// neighbors on both sides are zero at the ends of the path and where q'' cannot jump.
bool TorqueCurve::evaluateNode(value_type s, value_type hBefore, value_type hAfter, Node& out) {
  evaluatePath(s);
  if (!call(m_q, m_zero, m_zero, out.c) || !call(m_q, m_zero, m_dq, out.a)) return false;
  bool jumps = false;
  if (hBefore > 0 && hAfter > 0) {
    // Far below any jump that matters, and above the change of a smooth q'' over the offset.
    constexpr value_type kSame = 1e-8;
    const value_type after = s + kOneSidedOffset * hAfter;
    m_path->evalInto(after, 3, m_side);
    const value_type size =
        m_ddq.cwiseAbs().maxCoeff() + std::max(hBefore, hAfter) * m_side.cwiseAbs().maxCoeff();
    m_path->evalInto(s - kOneSidedOffset * hBefore, 2, m_side);
    m_path->evalInto(after, 2, m_ddq);
    jumps = (m_side - m_ddq).cwiseAbs().maxCoeff() > kSame * size;
    if (jumps && !call(m_q, m_dq, m_side, out.b[kBefore])) return false;
  }
  if (!call(m_q, m_dq, m_ddq, out.b[kAfter])) return false;
  if (!jumps) out.b[kBefore] = out.b[kAfter];
  out.a -= out.c;
  for (Joints& b : out.b) b -= out.c;
  return true;
}

bool TorqueCurve::call(const Vector& q, const Vector& qd, const Vector& qdd, Joints& out) {
  m_torque->computeInverseDynamics(q, qd, qdd, m_tau);
  if (m_tau.size() != m_dof || !m_tau.allFinite()) return false;
  out.setZero();
  out.head(m_dof) = m_tau.array();
  return true;
}

// The piece of interval k at distance u, which becomes the distance from the start of the piece.
const TorqueCurve::Piece& TorqueCurve::locate(Eigen::Index k, value_type& u) const {
  const std::size_t end = m_firstPiece[static_cast<std::size_t>(k) + 1];
  std::size_t p = m_firstPiece[static_cast<std::size_t>(k)];
  while (p + 1 < end && u >= m_pieces[p + 1].offset) ++p;
  u -= m_pieces[p].offset;
  return m_pieces[p];
}

void TorqueCurve::eval(Eigen::Index k, value_type u, Coefficients& value,
                       Coefficients& slope) const {
  const Piece& piece = locate(k, u);
  auto at = [&](Joints Coefficients::*x) {
    const Joints &k0 = piece.k[0].*x, &k1 = piece.k[1].*x, &k2 = piece.k[2].*x;
    value.*x = k0 + u * (k1 + u * k2);
    slope.*x = k1 + (2 * u) * k2;
  };
  at(&Coefficients::a);
  at(&Coefficients::b);
  at(&Coefficients::c);
}

void TorqueCurve::ratios(Eigen::Index k, value_type u, value_type sd, value_type sdd,
                         value_type* out) const {
  const Piece& piece = locate(k, u);
  const value_type x = sd * sd;
  Joints t[3];
  for (int i = 0; i < 3; ++i) t[i] = piece.k[i].a * sdd + piece.k[i].b * x + piece.k[i].c;
  const Joints tau = t[0] + u * (t[1] + u * t[2]);
  const Joints ratio = (tau * m_invUpper).max(tau * m_invLower);
  for (Eigen::Index j = 0; j < m_dof; ++j) out[j] = ratio[j];
}

}  // namespace detail
}  // namespace vegam
