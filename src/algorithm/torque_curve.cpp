#include "algorithm/torque_curve.hpp"

#include <algorithm>
#include <cmath>
#include <typeinfo>

#include "algorithm/curve_grid.hpp"
#include "algorithm/limit_steps.hpp"
#include "tolerances.hpp"

namespace vegam {
namespace detail {

namespace {

// Largest accepted interpolation error, relative to the torque limits, for a motion that reaches a
// limit. Well below the tolerance of the limit check.
constexpr value_type kMaxError = 2e-4;
// Where the error of the quadratic interpolant peaks, as a fraction of the piece.
constexpr value_type kCheckAt = 0.2113;
// The same for the torque rate, whose interpolant loses one order of accuracy.
constexpr value_type kMaxRateError = 5e-4;
// Where a quartic interpolant is checked: its error peaks here, and that of its derivative at the
// ends of the piece.
constexpr value_type kCheckQuarticAt = 0.09;
constexpr value_type kCheckRateAt = 0.025;
constexpr int kMaxSplits = 5;          // halvings of a grid interval
constexpr std::size_t kMaxPieces = 8;  // per gridpoint, on average, for at least kMinNodes
constexpr std::size_t kMinNodes = 64;
constexpr value_type kNoLimit = 1e30;  // stands for an infinite limit

}  // namespace

// The limits at a path position. False unless they are on both sides of zero.
template <class Constraint>
bool TorqueCurve::limitsAt(const Constraint& constraint, value_type s, Limits& out) {
  Vector lo(constraint.dof()), hi(constraint.dof());
  constraint.limitsInto(s, lo, hi);
  if (!(lo.maxCoeff() < 0) || !(hi.minCoeff() > 0)) return false;
  out.lower.setConstant(-kNoLimit);
  out.upper.setConstant(kNoLimit);
  out.range.setConstant(infty);
  out.span.setConstant(infty);
  for (Eigen::Index j = 0; j < lo.size(); ++j) {
    out.lower[j] = std::max(lo[j], -kNoLimit);
    out.upper[j] = std::min(hi[j], kNoLimit);
    out.range[j] = std::min(hi[j], -lo[j]);
    const bool both = out.lower[j] > -kNoLimit && out.upper[j] < kNoLimit;
    out.span[j] = both ? 0.5 * (out.upper[j] - out.lower[j]) : out.range[j];
  }
  out.invLower = out.lower.inverse();
  out.invUpper = out.upper.inverse();
  return true;
}

// Whether the curve can cover a constraint. Moves its limits to `limits` if they are constant.
template <class Constraint>
bool TorqueCurve::usable(const Constraint* constraint, std::size_t id,
                         IntervalLimits& limits) const {
  if (constraint->dof() != m_path->dof()) return false;
  limits.each.resize(1);
  if (!constraint->isPositionDependent())
    return limitsAt(*constraint, m_path->pathInterval()[0], limits.each[0]);
  if (!m_steps || !m_steps->onlySteps(id)) return false;
  for (const value_type s : m_steps->zones(id))
    if (!limitsAt(*constraint, s, limits.each[0])) return false;
  return true;
}

std::unique_ptr<TorqueCurve> TorqueCurve::create(const LinearConstraintPtrs& constraints,
                                                 const GeometricPath& path,
                                                 const LimitSteps* steps) {
  const auto* pp = dynamic_cast<const PiecewisePolyPath*>(&path);
  const Eigen::Index dof = path.dof();
  if (!pp || path.configSize() != dof || dof < 1 || dof > kMaxDof) return nullptr;
  std::unique_ptr<TorqueCurve> out(new TorqueCurve());
  int torques = 0, rates = 0;
  for (std::size_t i = 0; i < constraints.size(); ++i) {
    // Exact types: a derived constraint may override anything.
    const LinearConstraint& c = *constraints[i];
    if (typeid(c) == typeid(constraint::JointTorque)) {
      out->m_torque = static_cast<const constraint::JointTorque*>(&c);
      out->m_id = i;
      ++torques;
    } else if (typeid(c) == typeid(constraint::JointTorqueRate)) {
      out->m_rate = static_cast<const constraint::JointTorqueRate*>(&c);
      out->m_rateId = i;
      ++rates;
    } else if (typeid(c) == typeid(constraint::JointVelocity)) {
      const auto& velocity = static_cast<const constraint::JointVelocity&>(c);
      if (velocity.dof() == dof) out->m_velocities.push_back(&velocity);
    } else if (typeid(c) == typeid(constraint::JointAcceleration)) {
      const auto& acceleration = static_cast<const constraint::JointAcceleration&>(c);
      if (acceleration.dof() == dof) out->m_accelerations.push_back(&acceleration);
    } else if (typeid(c) == typeid(constraint::JointJerk)) {
      const auto& jerk = static_cast<const constraint::JointJerk&>(c);
      if (jerk.dof() == dof) out->m_jerks.push_back(&jerk);
    }
  }
  out->m_path = pp;
  out->m_steps = steps;
  for (Joints* v : {&out->m_range, &out->m_span, &out->m_rateRange}) v->setConstant(infty);
  if (torques != 1 || !out->usable(out->m_torque, out->m_id, out->m_limits)) out->dropTorque();
  if (rates != 1 || !out->usable(out->m_rate, out->m_rateId, out->m_rateLimits) ||
      (!out->m_torque && !out->m_rate->inverseDynamics()))
    out->dropRate();
  if (!out->m_torque && !out->m_rate) return nullptr;

  out->m_dof = dof;
  out->m_zero.setZero(dof);
  for (Vector* v : {&out->m_q, &out->m_dq, &out->m_ddq, &out->m_dddq, &out->m_side, &out->m_qd,
                    &out->m_qdd, &out->m_qddd, &out->m_limitLower, &out->m_limitUpper})
    v->resize(dof);
  return out;
}

void TorqueCurve::dropTorque() {
  m_range.setConstant(infty);
  m_span.setConstant(infty);
  m_torque = nullptr;
  m_id = kNone;
}

void TorqueCurve::dropRate() {
  m_rateRange.setConstant(infty);
  m_rate = nullptr;
  m_rateId = kNone;
}

void TorqueCurve::setGrid(const Vector& grid) {
  if (m_rejected || onGrid(grid)) return;
  const bool torqueVaries = m_torque && m_torque->isPositionDependent(),
             rateVaries = m_rate && m_rate->isPositionDependent();
  if ((torqueVaries && !m_steps->constantInIntervals(m_id)) ||
      (rateVaries && !m_steps->constantInIntervals(m_rateId))) {
    m_ready = false;
    return;
  }
  auto update = [&](const auto* constraint, IntervalLimits& limits) {
    limits.each.resize(static_cast<std::size_t>(grid.size()) - 1);
    for (std::size_t k = 0; k < limits.each.size(); ++k) {
      const Eigen::Index i = static_cast<Eigen::Index>(k);
      limitsAt(*constraint, 0.5 * (grid[i] + grid[i + 1]), limits.each[k]);
    }
  };
  if (torqueVaries) update(m_torque, m_limits);
  if (rateVaries) update(m_rate, m_rateLimits);
  m_ready = rebuild(grid);
  if (!m_ready && m_torque && m_rate) {
    // The rate can fail alone, e.g. if its function does not belong to these torques.
    dropRate();
    m_ready = rebuild(grid);
  }
  m_rejected = !m_ready;  // another grid would fail in the same way
}

bool TorqueCurve::rebuild(const Vector& grid) {
  const std::size_t n = static_cast<std::size_t>(grid.size()), N = n - 1;
  const bool hadGrid = m_ready;
  std::vector<Node> oldNodes(n);
  std::vector<char> oldExact(n, 0);
  std::vector<value_type> oldStarts;
  std::vector<Coefficients> oldTerms;
  std::vector<std::size_t> oldFirst(N, 0);
  oldStarts.reserve(N);
  oldTerms.reserve(N * termCount());
  oldNodes.swap(m_nodes);
  oldExact.swap(m_nodeExact);
  oldStarts.swap(m_pieceStarts);
  oldTerms.swap(m_terms);
  oldFirst.swap(m_firstPiece);
  const std::vector<Eigen::Index> old =
      hadGrid ? matchGridNodes(m_grid, grid) : std::vector<Eigen::Index>(n, -1);
  std::vector<char> nodeReady(n, 0);
  for (std::size_t node = 0; node < n; ++node) {
    if (old[node] >= 0) {
      const std::size_t o = static_cast<std::size_t>(old[node]);
      m_nodes[node] = oldNodes[o];
      m_nodeExact[node] = oldExact[o];
      nodeReady[node] = 1;
    }
  }
  auto ensureNode = [&](std::size_t node) {
    if (m_nodeExact[node]) return true;
    const Eigen::Index i = static_cast<Eigen::Index>(node);
    if (!evaluateNode(grid[i], i > 0 ? grid[i] - grid[i - 1] : 0,
                      node < N ? grid[i + 1] - grid[i] : 0, m_nodes[node]))
      return false;
    m_nodeExact[node] = 1;
    nodeReady[node] = 1;
    return true;
  };

  // On dense grids, merge consecutive smooth intervals (without breakpoints or limit steps) into
  // wider pieces scaled to the enclosing spline segment, and evaluate interior gridpoints from the
  // verified interpolant.
  const auto& breaks = m_path->breakpoints();
  const value_type segFraction = m_rate ? 0.5 : 0.125;
  const std::size_t nTerms = termCount();
  std::size_t b = 0, lastOldPiece = kNone;
  for (std::size_t k = 0; k < N;) {
    if (old[k] >= 0 && old[k + 1] == old[k] + 1) {
      const std::size_t o = static_cast<std::size_t>(old[k]);
      std::size_t pBegin = oldFirst[o];
      std::size_t pEnd = pBegin + 1;
      const value_type oEnd = m_grid[static_cast<Eigen::Index>(o) + 1];
      while (pEnd < oldStarts.size() && oldStarts[pEnd] < oEnd) ++pEnd;
      if (pBegin == lastOldPiece) {
        m_firstPiece[k] = m_pieceStarts.size() - 1;
        ++pBegin;
      } else {
        m_firstPiece[k] = m_pieceStarts.size();
        const value_type sk = grid[static_cast<Eigen::Index>(k)];
        if (oldStarts[pBegin] < sk) {
          // Re-center a merged chunk's piece at grid[k] so m_pieceStarts stays strictly increasing
          // even after an earlier interval of the same chunk was refined.
          const value_type d = sk - oldStarts[pBegin];
          Coefficients shifted[kQuarticTerms];
          for (std::size_t i = 0; i < nTerms; ++i) shifted[i] = oldTerms[pBegin * nTerms + i];
          for (std::size_t step = 0; step < nTerms; ++step)
            for (std::size_t i = nTerms - 1; i > step; --i) {
              shifted[i - 1].a += d * shifted[i].a;
              shifted[i - 1].b += d * shifted[i].b;
              shifted[i - 1].c += d * shifted[i].c;
            }
          m_pieceStarts.push_back(sk);
          m_terms.insert(m_terms.end(), shifted, shifted + nTerms);
          ++pBegin;
        }
      }
      if (pBegin < pEnd) {
        m_pieceStarts.insert(m_pieceStarts.end(),
                             oldStarts.begin() + static_cast<std::ptrdiff_t>(pBegin),
                             oldStarts.begin() + static_cast<std::ptrdiff_t>(pEnd));
        m_terms.insert(m_terms.end(),
                       oldTerms.begin() + static_cast<std::ptrdiff_t>(pBegin * nTerms),
                       oldTerms.begin() + static_cast<std::ptrdiff_t>(pEnd * nTerms));
      }
      lastOldPiece = pEnd - 1;
      ++k;
      continue;
    }
    lastOldPiece = kNone;

    const Eigen::Index ik = static_cast<Eigen::Index>(k);
    const std::size_t kEnd =
        smoothChunkEnd(grid, breaks, b, k, !hadGrid, segFraction,
                       [&](Eigen::Index i) { return m_steps && m_steps->stepsAt(i); });
    if (!ensureNode(k) || !ensureNode(kEnd)) return false;
    if (m_torque) {
      m_range = m_limits.at(ik).range;
      m_span = m_limits.at(ik).span;
    }
    if (m_rate) m_rateRange = m_rateLimits.at(ik).range;
    const std::size_t chunkStart = m_pieceStarts.size();
    if (kEnd == k + 1) {
      if (!forEachBreakpointSpan(
              *m_path, grid[ik], grid[ik + 1], b, m_nodes[k], m_nodes[k + 1],
              [&](value_type s, value_type hb, value_type ha, Node& out) {
                return evaluateNode(s, hb, ha, out);
              },
              [&](value_type s0, value_type s1, const Node& n0, const Node& n1) {
                return addPieces(s0, s1, n0, n1, infty, 0);
              }))
        return false;
    } else if (!addPieces(grid[ik], grid[static_cast<Eigen::Index>(kEnd)], m_nodes[k],
                          m_nodes[kEnd], infty, 0)) {
      return false;
    }
    std::size_t p = chunkStart;
    for (std::size_t i = k; i < kEnd; ++i) {
      const value_type si = grid[static_cast<Eigen::Index>(i)];
      while (p + 1 < m_pieceStarts.size() && m_pieceStarts[p + 1] <= si) ++p;
      m_firstPiece[i] = p;
      if (i > k && !nodeReady[i]) {
        const Coefficients* terms = &m_terms[p * termCount()];
        const value_type u = si - m_pieceStarts[p];
        auto evalPoly = [&](Joints Coefficients::* x) -> Joints {
          const Joints &k0 = terms[0].*x, &k1 = terms[1].*x, &k2 = terms[2].*x;
          if (!m_rate) return k0 + u * (k1 + u * k2);
          return k0 + u * (k1 + u * (k2 + u * (terms[3].*x + u * terms[4].*x)));
        };
        m_nodes[i].a = evalPoly(&Coefficients::a);
        m_nodes[i].b[kBefore] = m_nodes[i].b[kAfter] = evalPoly(&Coefficients::b);
        m_nodes[i].c = evalPoly(&Coefficients::c);
        nodeReady[i] = 1;
      }
    }
    k = kEnd;
  }
  m_grid = grid;
  return true;
}

// Interpolates [s0, s1], without breakpoints strictly inside. Splits it in halves until the
// interpolant matches the constraints for squared path speeds up to `maxX`. `middle` holds the
// values in the middle, if they are known.
bool TorqueCurve::addPieces(value_type s0, value_type s1, const Node& n0, const Node& n1,
                            value_type maxX, int splits, const Node* middle) {
  const value_type h = s1 - s0, sm = s0 + h / 2;
  Node nm, quarters[2];
  if (middle)
    nm = *middle;
  else if (!evaluateNode(sm, 0, 0, nm))
    return false;
  Coefficients terms[kQuarticTerms];
  if (m_rate) {
    if (!evaluateNode(s0 + h / 4, 0, 0, quarters[0]) ||
        !evaluateNode(s0 + 3 * h / 4, 0, 0, quarters[1]))
      return false;
    const value_type r = 4 / h;
    auto fit = [&](Joints Coefficients::* x, const Joints& f0, const Joints& f1, const Joints& f2,
                   const Joints& f3, const Joints& f4) {
      terms[0].*x = f0;
      terms[1].*x = (-25 * f0 + 48 * f1 - 36 * f2 + 16 * f3 - 3 * f4) * (r / 12);
      terms[2].*x = (35 * f0 - 104 * f1 + 114 * f2 - 56 * f3 + 11 * f4) * (r * r / 24);
      terms[3].*x = (-5 * f0 + 18 * f1 - 24 * f2 + 14 * f3 - 3 * f4) * (r * r * r / 12);
      terms[4].*x = (f0 - 4 * f1 + 6 * f2 - 4 * f3 + f4) * (r * r * r * r / 24);
    };
    fit(&Coefficients::a, n0.a, quarters[0].a, nm.a, quarters[1].a, n1.a);
    fit(&Coefficients::b, n0.b[kAfter], quarters[0].b[kAfter], nm.b[kAfter], quarters[1].b[kAfter],
        n1.b[kBefore]);
    fit(&Coefficients::c, n0.c, quarters[0].c, nm.c, quarters[1].c, n1.c);
  } else {
    auto fit = [&](Joints Coefficients::* x, const Joints& f0, const Joints& fm, const Joints& f1) {
      terms[0].*x = f0;
      terms[1].*x = (4 * fm - 3 * f0 - f1) / h;
      terms[2].*x = 2 * (f0 - 2 * fm + f1) / (h * h);
    };
    fit(&Coefficients::a, n0.a, nm.a, n1.a);
    fit(&Coefficients::b, n0.b[kAfter], nm.b[kAfter], n1.b[kBefore]);
    fit(&Coefficients::c, n0.c, nm.c, n1.c);
  }
  // The largest path acceleration and squared path speed whose torques stay within the limits.
  const Joints aSize = n0.a.abs().max(nm.a.abs()).max(n1.a.abs());
  const Joints bSize = n0.b[kAfter].abs().max(nm.b[kAfter].abs()).max(n1.b[kBefore].abs());
  const Joints cSize = n0.c.abs().max(nm.c.abs()).max(n1.c.abs());
  auto largest = [&](const Joints& size) {
    value_type out = infty;
    for (Eigen::Index j = 0; j < m_dof; ++j)
      if (size[j] > 0 && std::isfinite(m_span[j])) out = std::min(out, m_span[j] / size[j]);
    return out;
  };
  const value_type sdd = largest(aSize);
  const value_type x = std::min(maxX, largest(bSize));
  // The leading error of the interpolant (of its derivative for the rate) has opposite signs at the
  // two positions. With opposite path accelerations, the errors of a and b add up in one of the two
  // comparisons. Checking the second position at half speed (0.25 x) also catches non-quadratic
  // velocity terms (e.g. viscous friction) when the speed limit happens to give x = 1.
  bool accurate;
  if (m_rate)
    accurate = (!m_torque || matches(terms, s0, kCheckQuarticAt * h, sdd, x)) &&
               matchesRate(terms, s0, kCheckRateAt * h, h, sdd, x, aSize, bSize, cSize) &&
               matchesRate(terms, s0, (1 - kCheckRateAt) * h, h, -sdd, x, aSize, bSize, cSize);
  else
    accurate = matches(terms, s0, kCheckAt * h, sdd, x) &&
               matches(terms, s0, (1 - kCheckAt) * h, -sdd, x, 0.25);
  if (accurate) {
    m_pieceStarts.push_back(s0);
    m_terms.insert(m_terms.end(), terms, terms + termCount());
    return true;
  }
  if (splits == kMaxSplits ||
      m_pieceStarts.size() >= kMaxPieces * std::max(m_nodes.size(), kMinNodes))
    return false;
  // One half can allow much higher speeds than the other, e.g. where q'' rises from zero at the
  // start of a blend. A motion that gets through both only gains 2 sdd h on the way.
  const value_type halfX = x + 2 * sdd * h;
  return addPieces(s0, sm, n0, nm, halfX, splits + 1, m_rate ? &quarters[0] : nullptr) &&
         addPieces(sm, s1, nm, n1, halfX, splits + 1, m_rate ? &quarters[1] : nullptr);
}

// The largest x for which `direction * x` stays within the looser one of the two limits of each
// joint, in all `constraints`.
template <class Constraints>
value_type TorqueCurve::largestWithin(const Constraints& constraints, value_type s,
                                      const Vector& direction) {
  value_type out = infty;
  for (const auto* c : constraints) {
    c->limitsInto(s, m_limitLower, m_limitUpper);
    for (Eigen::Index j = 0; j < m_dof; ++j) {
      if (direction[j] == 0) continue;
      out = std::min(out, std::max(m_limitUpper[j], -m_limitLower[j]) / std::abs(direction[j]));
    }
  }
  return out;
}

// Compares a piece that starts at path position `start` with the inverse dynamics at distance u, for
// path acceleration `sdd` and squared path speed `x` (scaled by `xScale`), or less if a joint speed
// limit is lower.
bool TorqueCurve::matches(const Coefficients* terms, value_type start, value_type u, value_type sdd,
                          value_type x, value_type xScale) {
  evaluatePath(start + u);
  for (const constraint::JointVelocity* velocity : m_velocities) {
    velocity->limitsInto(start + u, m_limitLower, m_limitUpper);
    for (Eigen::Index j = 0; j < m_dof; ++j) {
      if (m_dq[j] == 0) continue;
      const value_type sd = (m_dq[j] > 0 ? m_limitUpper[j] : m_limitLower[j]) / m_dq[j];
      x = std::min(x, sd * sd);
    }
  }
  if (!std::isfinite(sdd)) sdd = 0;
  if (!std::isfinite(x)) x = 0;
  auto checkAt = [&](value_type xAt) {
    m_qd = std::sqrt(xAt) * m_dq;
    m_qdd = sdd * m_dq + xAt * m_ddq;
    Joints exact;
    if (!call(m_q, m_qd, m_qdd, exact)) return false;
    return ((exact - torques(terms, u, sdd, xAt)).abs() <= kMaxError * m_range).all();
  };
  if (!checkAt(x * xScale)) return false;
  // When m_rate is present there is only one matches() call per piece; if x is close to 1 (where
  // evaluateNode() extracted b), also test at half speed so non-quadratic velocity terms cannot
  // slip through.
  if (m_rate && xScale == 1 && x > 0.5 && x < 1.5) return checkAt(0.25 * x);
  return true;
}

// Compares the torque rate of a piece with the constraint, as in matches(). The motion is as fast as
// each limit allows on its own, up to a factor of two where two terms can cancel out, and starts
// from the path acceleration `sdd` and squared path speed `x` that the torques allow.
bool TorqueCurve::matchesRate(const Coefficients* terms, value_type start, value_type u,
                              value_type h, value_type sdd, value_type x, const Joints& aSize,
                              const Joints& bSize, const Joints& cSize) {
  const value_type s = start + u;
  evaluatePath(s);
  m_path->evalInto(s, 3, m_dddq);
  RateCoefficients f;
  rateCoefficients(terms, u, f, nullptr);
  constexpr value_type kDerivNoise = 1e-11;
  auto alone = [&](const Joints& coefficient, const Joints& floor) {
    value_type out = infty;
    for (Eigen::Index j = 0; j < m_dof; ++j)
      if (std::abs(coefficient[j]) > floor[j])
        out = std::min(out, m_rateRange[j] / std::abs(coefficient[j]));
    return out;
  };
  const Joints pFloor = kDerivNoise * (aSize / h + bSize);
  const Joints qFloor = kDerivNoise * (bSize / h);
  const Joints rFloor = kDerivNoise * (cSize / h);
  auto finite = [](value_type v) { return std::isfinite(v) ? v : 0; };
  const value_type sd = finite(std::min({std::sqrt(x), largestWithin(m_velocities, s, m_dq),
                                         std::sqrt(2 * largestWithin(m_accelerations, s, m_ddq)),
                                         std::cbrt(alone(f.q, qFloor)), alone(f.r, rFloor)}));
  const value_type size =
      finite(std::min({std::abs(sdd), 2 * largestWithin(m_accelerations, s, m_dq),
                       sd > 0 ? alone(f.p, pFloor) / sd : infty}));
  sdd = std::copysign(size, sdd);
  const value_type sddd =
      finite(std::min(2 * largestWithin(m_jerks, s, m_dq), alone(f.a, kDerivNoise * aSize)));
  m_qd = sd * m_dq;
  m_qdd = sdd * m_dq + (sd * sd) * m_ddq;
  m_qddd = sddd * m_dq + (3 * sd * sdd) * m_ddq + (sd * sd * sd) * m_dddq;
  m_rate->computeInverseDynamicsDot(m_q, m_qd, m_qdd, m_qddd, m_tauDot);
  const Joints rate = f.at(sd, sdd, sddd);
  return ((m_tauDot.array() - rate.head(m_dof)).abs() <= kMaxRateError * m_rateRange.head(m_dof))
      .all();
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
    const value_type after = s + kOneSidedOffset * hAfter;
    m_path->evalInto(after, 3, m_side);
    const value_type change = std::max(hBefore, hAfter) * m_side.cwiseAbs().maxCoeff();
    m_path->evalInto(after, 2, m_ddq);
    jumps = pathDerivativeJumps(*m_path, 2, s, hBefore, hAfter, m_ddq, change, m_side);
    if (jumps && !call(m_q, m_dq, m_side, out.b[kBefore])) return false;
  }
  if (!call(m_q, m_dq, m_ddq, out.b[kAfter])) return false;
  if (!jumps) out.b[kBefore] = out.b[kAfter];
  out.a -= out.c;
  for (Joints& b : out.b) b -= out.c;
  return true;
}

bool TorqueCurve::call(const Vector& q, const Vector& qd, const Vector& qdd, Joints& out) {
  if (m_torque)
    m_torque->computeInverseDynamics(q, qd, qdd, m_tau);
  else
    m_tau = m_rate->inverseDynamics()(q, qd, qdd);
  if (m_tau.size() != m_dof || !m_tau.allFinite()) return false;
  out.setZero();
  out.head(m_dof) = m_tau.array();
  return true;
}

// The terms of the piece of interval k at distance u, which becomes the distance from the start of
// the piece.
const TorqueCurve::Coefficients* TorqueCurve::locate(Eigen::Index k, value_type& u) const {
  const std::size_t p = locateCurvePiece(
      m_grid, m_firstPiece, m_pieceStarts.size(),
      [&](std::size_t idx) { return m_pieceStarts[idx]; }, k, u);
  return &m_terms[p * termCount()];
}

void TorqueCurve::eval(Eigen::Index k, value_type u, Coefficients& value,
                       Coefficients& slope) const {
  const Coefficients* terms = locate(k, u);
  for (Joints Coefficients::* x : {&Coefficients::a, &Coefficients::b, &Coefficients::c}) {
    const Joints &k0 = terms[0].*x, &k1 = terms[1].*x, &k2 = terms[2].*x;
    if (!m_rate) {
      value.*x = k0 + u * (k1 + u * k2);
      slope.*x = k1 + (2 * u) * k2;
      continue;
    }
    const Joints &k3 = terms[3].*x, &k4 = terms[4].*x;
    value.*x = k0 + u * (k1 + u * (k2 + u * (k3 + u * k4)));
    slope.*x = k1 + u * (2 * k2 + u * (3 * k3 + (4 * u) * k4));
  }
}

TorqueCurve::Joints TorqueCurve::torques(const Coefficients* terms, value_type u, value_type sdd,
                                         value_type x) const {
  auto at = [&](int i) -> Joints { return terms[i].a * sdd + terms[i].b * x + terms[i].c; };
  if (!m_rate) return at(0) + u * (at(1) + u * at(2));
  return at(0) + u * (at(1) + u * (at(2) + u * (at(3) + u * at(4))));
}

void TorqueCurve::ratios(Eigen::Index k, value_type u, value_type sd, value_type sdd,
                         value_type* out) const {
  const Coefficients* terms = locate(k, u);
  const Joints tau = torques(terms, u, sdd, sd * sd);
  const Joints ratio = (tau * m_limits.at(k).invUpper).max(tau * m_limits.at(k).invLower);
  for (Eigen::Index j = 0; j < m_dof; ++j) out[j] = ratio[j];
}

// The coefficients of the rate at distance u of a piece, and their slopes unless `slope` is null.
void TorqueCurve::rateCoefficients(const Coefficients* terms, value_type u, RateCoefficients& value,
                                   RateCoefficients* slope) {
  // Value, first and second derivative.
  auto at = [&](Joints Coefficients::* x, Joints& f, Joints& d, Joints& dd) {
    const Joints &k0 = terms[0].*x, &k1 = terms[1].*x, &k2 = terms[2].*x, &k3 = terms[3].*x,
                 &k4 = terms[4].*x;
    f = k0 + u * (k1 + u * (k2 + u * (k3 + u * k4)));
    d = k1 + u * (2 * k2 + u * (3 * k3 + (4 * u) * k4));
    dd = 2 * k2 + u * (6 * k3 + (12 * u) * k4);
  };
  Joints da, dda, b, db, ddb, c, dc, ddc;
  at(&Coefficients::a, value.a, da, dda);
  at(&Coefficients::b, b, db, ddb);
  at(&Coefficients::c, c, dc, ddc);
  value.p = da + 2 * b;
  value.q = db;
  value.r = dc;
  if (!slope) return;
  slope->a = da;
  slope->p = dda + 2 * db;
  slope->q = ddb;
  slope->r = ddc;
}

void TorqueCurve::evalRate(Eigen::Index k, value_type u, RateCoefficients& value,
                           RateCoefficients& slope) const {
  const Coefficients* terms = locate(k, u);
  rateCoefficients(terms, u, value, &slope);
}

void TorqueCurve::rateRatios(Eigen::Index k, value_type u, value_type sd, value_type sdd,
                             value_type sddd, value_type* out) const {
  const Coefficients* terms = locate(k, u);
  RateCoefficients f;
  rateCoefficients(terms, u, f, nullptr);
  const Joints rate = f.at(sd, sdd, sddd);
  const Joints ratio = (rate * m_rateLimits.at(k).invUpper).max(rate * m_rateLimits.at(k).invLower);
  for (Eigen::Index j = 0; j < m_dof; ++j) out[j] = ratio[j];
}

}  // namespace detail
}  // namespace vegam
