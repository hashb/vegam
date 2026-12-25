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

constexpr value_type kMaxError = 2e-4;
constexpr value_type kMaxRateError = 5e-4;
constexpr value_type kCheckQuarticAt = 0.09;
constexpr value_type kCheckRateAt = 0.025;
constexpr int kMaxSplits = 5;
constexpr std::size_t kMaxPieces = 8;
constexpr std::size_t kMinNodes = 64;
constexpr value_type kNoLimit = 1e30;

void shiftTerms(const TorqueCurve::Coefficients* src, value_type d,
                TorqueCurve::Coefficients* dst) {
  std::copy_n(src, TorqueCurve::kTerms, dst);
  for (std::size_t step = 0; step < TorqueCurve::kTerms; ++step)
    for (std::size_t i = TorqueCurve::kTerms - 1; i > step; --i) {
      dst[i - 1].a += d * dst[i].a;
      dst[i - 1].b += d * dst[i].b;
      dst[i - 1].c += d * dst[i].c;
    }
}

inline void evalField(const TorqueCurve::Coefficients* t, value_type u,
                      TorqueCurve::Joints TorqueCurve::Coefficients::*x, TorqueCurve::Joints* val,
                      TorqueCurve::Joints* d1 = nullptr, TorqueCurve::Joints* d2 = nullptr) {
  const auto &k0 = t[0].*x, &k1 = t[1].*x, &k2 = t[2].*x, &k3 = t[3].*x, &k4 = t[4].*x;
  if (val) *val = k0 + u * (k1 + u * (k2 + u * (k3 + u * k4)));
  if (d1) *d1 = k1 + u * (2 * k2 + u * (3 * k3 + (4 * u) * k4));
  if (d2) *d2 = 2 * k2 + u * (6 * k3 + (12 * u) * k4);
}

}  // namespace

template <class Constraint>
bool TorqueCurve::limitsAt(const Constraint& constraint, value_type s, Limits& out) {
  const Eigen::Index dof = constraint.dof();
  Eigen::Matrix<value_type, kMaxDof, 1> lo, hi;
  constraint.limitsInto(s, lo.head(dof), hi.head(dof));
  if (!(lo.head(dof).maxCoeff() < 0) || !(hi.head(dof).minCoeff() > 0)) return false;
  out.lower.setConstant(-kNoLimit);
  out.upper.setConstant(kNoLimit);
  out.range.setConstant(infty);
  out.span.setConstant(infty);
  for (Eigen::Index j = 0; j < dof; ++j) {
    out.lower[j] = std::max(lo[j], -kNoLimit);
    out.upper[j] = std::min(hi[j], kNoLimit);
    out.range[j] = std::min(hi[j], -lo[j]);
    out.span[j] = (out.lower[j] > -kNoLimit && out.upper[j] < kNoLimit)
                      ? 0.5 * (out.upper[j] - out.lower[j])
                      : out.range[j];
  }
  out.invLower = out.lower.inverse();
  out.invUpper = out.upper.inverse();
  return true;
}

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
      if (const auto& v = static_cast<const constraint::JointVelocity&>(c); v.dof() == dof)
        out->m_velocities.push_back(&v);
    } else if (typeid(c) == typeid(constraint::JointAcceleration)) {
      if (const auto& a = static_cast<const constraint::JointAcceleration&>(c); a.dof() == dof)
        out->m_accelerations.push_back(&a);
    } else if (typeid(c) == typeid(constraint::JointJerk)) {
      if (const auto& j = static_cast<const constraint::JointJerk&>(c); j.dof() == dof)
        out->m_jerks.push_back(&j);
    }
  }
  out->m_path = pp;
  out->m_steps = steps;
  for (Joints* v : {&out->m_range, &out->m_span, &out->m_rateRange}) v->setConstant(infty);
  if (torques != 1 || !out->usable(out->m_torque, out->m_id, out->m_limits)) {
    out->m_torque = nullptr;
    out->m_id = kNone;
  }
  if (rates != 1 || !out->usable(out->m_rate, out->m_rateId, out->m_rateLimits) ||
      (!out->m_torque && !out->m_rate->inverseDynamics())) {
    out->m_rate = nullptr;
    out->m_rateId = kNone;
  }
  if (!out->m_torque && !out->m_rate) return nullptr;

  out->m_dof = dof;
  out->m_zero.setZero(dof);
  for (Vector* v : {&out->m_q, &out->m_dq, &out->m_ddq, &out->m_dddq, &out->m_side, &out->m_qd,
                    &out->m_qdd, &out->m_qddd, &out->m_limitLower, &out->m_limitUpper})
    v->resize(dof);
  return out;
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
    for (std::size_t k = 0; k < limits.each.size(); ++k)
      limitsAt(*constraint,
               0.5 * (grid[static_cast<Eigen::Index>(k)] + grid[static_cast<Eigen::Index>(k) + 1]),
               limits.each[k]);
  };
  if (torqueVaries) update(m_torque, m_limits);
  if (rateVaries) update(m_rate, m_rateLimits);
  m_ready = rebuild(grid);
  if (!m_ready && m_torque && m_rate) {
    m_rateRange.setConstant(infty);
    m_rate = nullptr;
    m_rateId = kNone;
    m_ready = rebuild(grid);
  }
  m_rejected = !m_ready;
}

bool TorqueCurve::rebuild(const Vector& grid) {
  const std::size_t n = static_cast<std::size_t>(grid.size()), N = n - 1;
  const bool hadGrid = m_ready;
  const auto oldNodes = std::move(m_nodes);
  const auto oldExact = std::move(m_nodeExact);
  const auto oldStarts = std::move(m_pieceStarts);
  const auto oldTerms = std::move(m_terms);
  const auto oldFirst = std::move(m_firstPiece);
  m_nodes.resize(n);
  m_nodeExact.assign(n, 0);
  m_firstPiece.assign(N, 0);
  m_pieceStarts.clear();
  m_terms.clear();
  m_pieceStarts.reserve(N);
  m_terms.reserve(N * kTerms);

  const std::vector<Eigen::Index> old =
      hadGrid ? matchGridNodes(m_grid, grid) : std::vector<Eigen::Index>(n, -1);
  std::vector<char> nodeReady(n, 0);
  for (std::size_t i = 0; i < n; ++i) {
    if (old[i] < 0) continue;
    const std::size_t o = static_cast<std::size_t>(old[i]);
    m_nodes[i] = oldNodes[o];
    m_nodeExact[i] = oldExact[o];
    nodeReady[i] = 1;
  }
  auto ensureNode = [&](std::size_t i) {
    if (m_nodeExact[i]) return true;
    const Eigen::Index k = static_cast<Eigen::Index>(i);
    if (!evaluateNode(grid[k], i > 0 ? grid[k] - grid[k - 1] : 0, i < N ? grid[k + 1] - grid[k] : 0,
                      m_nodes[i]))
      return false;
    m_nodeExact[i] = nodeReady[i] = 1;
    return true;
  };

  const auto& breaks = m_path->breakpoints();
  constexpr value_type segFraction = 0.5;
  std::size_t b = 0, lastOldPiece = kNone;
  for (std::size_t k = 0; k < N;) {
    if (old[k] >= 0 && old[k + 1] == old[k] + 1) {
      const std::size_t o = static_cast<std::size_t>(old[k]);
      std::size_t pBegin = oldFirst[o], pEnd = pBegin + 1;
      const value_type oEnd = m_grid[static_cast<Eigen::Index>(o) + 1];
      while (pEnd < oldStarts.size() && oldStarts[pEnd] < oEnd) ++pEnd;
      if (pBegin == lastOldPiece) {
        m_firstPiece[k] = m_pieceStarts.size() - 1;
        ++pBegin;
      } else {
        m_firstPiece[k] = m_pieceStarts.size();
        const value_type sk = grid[static_cast<Eigen::Index>(k)];
        if (oldStarts[pBegin] < sk) {
          Coefficients shifted[kTerms];
          shiftTerms(&oldTerms[pBegin * kTerms], sk - oldStarts[pBegin], shifted);
          m_pieceStarts.push_back(sk);
          m_terms.insert(m_terms.end(), shifted, shifted + kTerms);
          ++pBegin;
        }
      }
      if (pBegin < pEnd) {
        m_pieceStarts.insert(m_pieceStarts.end(),
                             oldStarts.begin() + static_cast<std::ptrdiff_t>(pBegin),
                             oldStarts.begin() + static_cast<std::ptrdiff_t>(pEnd));
        m_terms.insert(m_terms.end(),
                       oldTerms.begin() + static_cast<std::ptrdiff_t>(pBegin * kTerms),
                       oldTerms.begin() + static_cast<std::ptrdiff_t>(pEnd * kTerms));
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
    const bool ok = kEnd == k + 1
                        ? forEachBreakpointSpan(
                              *m_path, grid[ik], grid[ik + 1], b, m_nodes[k], m_nodes[k + 1],
                              [&](value_type s, value_type hb, value_type ha, Node& out) {
                                return evaluateNode(s, hb, ha, out);
                              },
                              [&](value_type s0, value_type s1, const Node& n0, const Node& n1) {
                                return addPieces(s0, s1, n0, n1, infty, 0);
                              })
                        : addPieces(grid[ik], grid[static_cast<Eigen::Index>(kEnd)], m_nodes[k],
                                    m_nodes[kEnd], infty, 0);
    if (!ok) return false;
    std::size_t p = chunkStart;
    for (std::size_t i = k; i < kEnd; ++i) {
      const value_type si = grid[static_cast<Eigen::Index>(i)];
      while (p + 1 < m_pieceStarts.size() && m_pieceStarts[p + 1] <= si) ++p;
      m_firstPiece[i] = p;
      if (i > k && !nodeReady[i]) {
        const Coefficients* terms = &m_terms[p * kTerms];
        const value_type u = si - m_pieceStarts[p];
        evalField(terms, u, &Coefficients::a, &m_nodes[i].a);
        evalField(terms, u, &Coefficients::b, &m_nodes[i].b[kAfter]);
        m_nodes[i].b[kBefore] = m_nodes[i].b[kAfter];
        evalField(terms, u, &Coefficients::c, &m_nodes[i].c);
        nodeReady[i] = 1;
      }
    }
    k = kEnd;
  }
  m_grid = grid;
  m_noSplits = true;
  for (std::size_t k = 0; k < N; ++k) {
    const std::size_t next = m_firstPiece[k] + 1;
    if (next < m_pieceStarts.size() &&
        m_pieceStarts[next] < grid[static_cast<Eigen::Index>(k) + 1]) {
      m_noSplits = false;
      break;
    }
  }
  if (m_rate) {
    m_rateStart.resize(N);
    m_rateEnd.resize(N);
    for (std::size_t k = 0; k < N; ++k) {
      const Eigen::Index ik = static_cast<Eigen::Index>(k);
      evalRate(ik, 0, m_rateStart[k]);
      evalRate(ik, grid[ik + 1] - grid[ik], m_rateEnd[k]);
    }
  } else {
    m_rateStart.clear();
    m_rateEnd.clear();
  }
  return true;
}

bool TorqueCurve::addPieces(value_type s0, value_type s1, const Node& n0, const Node& n1,
                            value_type maxX, int splits, const Node* middle) {
  const value_type h = s1 - s0, sm = s0 + h / 2;
  Node nm, quarters[2];
  if (middle)
    nm = *middle;
  else if (!evaluateNode(sm, 0, 0, nm))
    return false;
  if (!evaluateNode(s0 + h / 4, 0, 0, quarters[0]) ||
      !evaluateNode(s0 + 3 * h / 4, 0, 0, quarters[1]))
    return false;
  Coefficients terms[kTerms];
  const value_type r = 4 / h;
  auto fit = [&](Joints Coefficients::*x, const Joints& f0, const Joints& f1, const Joints& f2,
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
  const Joints aSize = n0.a.abs().max(nm.a.abs()).max(n1.a.abs());
  const Joints bSize = n0.b[kAfter].abs().max(nm.b[kAfter].abs()).max(n1.b[kBefore].abs());
  const Joints cSize = n0.c.abs().max(nm.c.abs()).max(n1.c.abs());
  auto largest = [&](const Joints& size) {
    value_type out = infty;
    for (Eigen::Index j = 0; j < m_dof; ++j)
      if (size[j] > 0 && std::isfinite(m_span[j])) out = std::min(out, m_span[j] / size[j]);
    return out;
  };
  const value_type sdd = largest(aSize), x = std::min(maxX, largest(bSize));
  const bool accurate =
      m_rate ? ((!m_torque || matches(terms, s0, kCheckQuarticAt * h, sdd, x)) &&
                matchesRate(terms, s0, kCheckRateAt * h, h, sdd, x, aSize, bSize, cSize) &&
                matchesRate(terms, s0, (1 - kCheckRateAt) * h, h, -sdd, x, aSize, bSize, cSize))
             : (matches(terms, s0, kCheckQuarticAt * h, sdd, x) &&
                matches(terms, s0, (1 - kCheckQuarticAt) * h, -sdd, x, 0.25));
  if (accurate) {
    m_pieceStarts.push_back(s0);
    m_terms.insert(m_terms.end(), terms, terms + kTerms);
    return true;
  }
  if (splits == kMaxSplits ||
      m_pieceStarts.size() >= kMaxPieces * std::max(m_nodes.size(), kMinNodes))
    return false;
  const value_type halfX = x + 2 * sdd * h;
  return addPieces(s0, sm, n0, nm, halfX, splits + 1, &quarters[0]) &&
         addPieces(sm, s1, nm, n1, halfX, splits + 1, &quarters[1]);
}

template <class Constraints>
value_type TorqueCurve::largestWithin(const Constraints& constraints, value_type s,
                                      const Vector& direction) {
  value_type out = infty;
  for (const auto* c : constraints) {
    c->limitsInto(s, m_limitLower, m_limitUpper);
    for (Eigen::Index j = 0; j < m_dof; ++j)
      if (direction[j] != 0)
        out = std::min(out, std::max(m_limitUpper[j], -m_limitLower[j]) / std::abs(direction[j]));
  }
  return out;
}

bool TorqueCurve::matches(const Coefficients* terms, value_type start, value_type u, value_type sdd,
                          value_type x, value_type xScale) {
  const value_type s = start + u;
  m_path->evalInto(s, 0, m_q);
  m_path->evalInto(s, 1, m_dq);
  m_path->evalInto(s, 2, m_ddq);
  for (const constraint::JointVelocity* velocity : m_velocities) {
    velocity->limitsInto(s, m_limitLower, m_limitUpper);
    for (Eigen::Index j = 0; j < m_dof; ++j)
      if (m_dq[j] != 0) {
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
    return call(m_q, m_qd, m_qdd, exact) &&
           ((exact - torques(terms, u, sdd, xAt)).abs() <= kMaxError * m_range).all();
  };
  if (!checkAt(x * xScale)) return false;
  if (m_rate && xScale == 1 && x > 0.5 && x < 1.5) return checkAt(0.25 * x);
  return true;
}

bool TorqueCurve::matchesRate(const Coefficients* terms, value_type start, value_type u,
                              value_type h, value_type sdd, value_type x, const Joints& aSize,
                              const Joints& bSize, const Joints& cSize) {
  const value_type s = start + u;
  m_path->evalInto(s, 0, m_q);
  m_path->evalInto(s, 1, m_dq);
  m_path->evalInto(s, 2, m_ddq);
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
  auto finite = [](value_type v) { return std::isfinite(v) ? v : 0; };
  const value_type sd = finite(std::min({std::sqrt(x), largestWithin(m_velocities, s, m_dq),
                                         std::sqrt(2 * largestWithin(m_accelerations, s, m_ddq)),
                                         std::cbrt(alone(f.q, kDerivNoise * (bSize / h))),
                                         alone(f.r, kDerivNoise * (cSize / h))}));
  const value_type size =
      finite(std::min({std::abs(sdd), 2 * largestWithin(m_accelerations, s, m_dq),
                       sd > 0 ? alone(f.p, kDerivNoise * (aSize / h + bSize)) / sd : infty}));
  sdd = std::copysign(size, sdd);
  const value_type sddd =
      finite(std::min(2 * largestWithin(m_jerks, s, m_dq), alone(f.a, kDerivNoise * aSize)));
  m_qd = sd * m_dq;
  m_qdd = sdd * m_dq + (sd * sd) * m_ddq;
  m_qddd = sddd * m_dq + (3 * sd * sdd) * m_ddq + (sd * sd * sd) * m_dddq;
  m_rate->computeInverseDynamicsDot(m_q, m_qd, m_qdd, m_qddd, m_tauDot);
  return ((m_tauDot.array() - f.at(sd, sdd, sddd).head(m_dof)).abs() <=
          kMaxRateError * m_rateRange.head(m_dof))
      .all();
}

bool TorqueCurve::evaluateNode(value_type s, value_type hBefore, value_type hAfter, Node& out) {
  m_path->evalInto(s, 0, m_q);
  m_path->evalInto(s, 1, m_dq);
  m_path->evalInto(s, 2, m_ddq);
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

const TorqueCurve::Coefficients* TorqueCurve::locate(Eigen::Index k, value_type& u) const {
  if (m_noSplits) {
    const std::size_t p = m_firstPiece[static_cast<std::size_t>(k)];
    u += m_grid[k] - m_pieceStarts[p];
    return &m_terms[p * kTerms];
  }
  return &m_terms[locateCurvePiece(
                      m_grid, m_firstPiece, m_pieceStarts.size(),
                      [&](std::size_t idx) { return m_pieceStarts[idx]; }, k, u) *
                  kTerms];
}

void TorqueCurve::eval(Eigen::Index k, value_type u, Coefficients& value,
                       Coefficients* slope) const {
  const Coefficients* terms = locate(k, u);
  for (Joints Coefficients::*x : {&Coefficients::a, &Coefficients::b, &Coefficients::c})
    evalField(terms, u, x, &(value.*x), slope ? &(slope->*x) : nullptr);
}

TorqueCurve::Joints TorqueCurve::torques(const Coefficients* terms, value_type u, value_type sdd,
                                         value_type x) const {
  auto at = [&](int i) -> Joints { return terms[i].a * sdd + terms[i].b * x + terms[i].c; };
  return at(0) + u * (at(1) + u * (at(2) + u * (at(3) + u * at(4))));
}

void TorqueCurve::evalRatios(Eigen::Index k, value_type u, value_type sd, value_type sdd,
                             value_type sddd, value_type* torqueOut, value_type* rateOut) const {
  const Coefficients* terms = locate(k, u);
  const value_type x = sd * sd;
  auto tAt = [&](int i) -> Joints { return terms[i].a * sdd + terms[i].b * x + terms[i].c; };
  const Joints t1 = tAt(1), t2 = tAt(2), t3 = tAt(3), t4 = tAt(4);
  if (torqueOut) {
    const Joints tau = tAt(0) + u * (t1 + u * (t2 + u * (t3 + u * t4)));
    const Limits& lim = m_limits.at(k);
    const Joints ratio = (tau * lim.invUpper).max(tau * lim.invLower);
    for (Eigen::Index j = 0; j < m_dof; ++j) torqueOut[j] = ratio[j];
  }
  if (rateOut) {
    // d(tau)/dt = sd * d(tau)/ds + a(u) * sddd + 2 * b(u) * sd * sdd.
    const Joints dTauDs = t1 + u * (2 * t2 + u * (3 * t3 + (4 * u) * t4));
    const value_type twoSdSdd = 2 * sd * sdd;
    auto wAt = [&](int i) -> Joints { return terms[i].a * sddd + terms[i].b * twoSdSdd; };
    const Joints w = wAt(0) + u * (wAt(1) + u * (wAt(2) + u * (wAt(3) + u * wAt(4))));
    const Joints rate = sd * dTauDs + w;
    const Limits& lim = m_rateLimits.at(k);
    const Joints ratio = (rate * lim.invUpper).max(rate * lim.invLower);
    for (Eigen::Index j = 0; j < m_dof; ++j) rateOut[j] = ratio[j];
  }
}

void TorqueCurve::rateCoefficients(const Coefficients* terms, value_type u, RateCoefficients& value,
                                   RateCoefficients* slope) {
  if (u == 0) {
    value = {terms[0].a, terms[1].a + 2 * terms[0].b, terms[1].b, terms[1].c};
    if (slope) *slope = {terms[1].a, 2 * (terms[2].a + terms[1].b), 2 * terms[2].b, 2 * terms[2].c};
    return;
  }
  Joints da, dda, b;
  evalField(terms, u, &Coefficients::a, &value.a, &da, slope ? &dda : nullptr);
  evalField(terms, u, &Coefficients::b, &b, &value.q, slope ? &slope->q : nullptr);
  evalField(terms, u, &Coefficients::c, nullptr, &value.r, slope ? &slope->r : nullptr);
  value.p = da + 2 * b;
  if (slope) {
    slope->a = da;
    slope->p = dda + 2 * value.q;
  }
}

void TorqueCurve::evalRate(Eigen::Index k, value_type u, RateCoefficients& value,
                           RateCoefficients* slope) const {
  rateCoefficients(locate(k, u), u, value, slope);
}

}  // namespace detail
}  // namespace vegam
