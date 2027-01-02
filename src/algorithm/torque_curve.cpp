// Fits polynomials to the joint torques along the path, so that the solvers and the output
// verification need not call the inverse dynamics at every sample. The header has the equations.
//
// The torque is tau = a(s) sdd + b(s) sd^2 + c(s). evaluateNode() gets the three coefficients at
// one position from three calls of the inverse dynamics tau(q, qd, qdd):
//   c = tau(q, 0, 0),  a = tau(q, 0, q') - c,  b = tau(q, q', q'') - c.
// build() fits them once per path, separately on each span between path breakpoints, where b can
// jump, and limit steps. addPieces() puts a quartic through five equally spaced points.
//
// matches() and matchesRate() then call the functions between these points, for motions that
// reach the limits, and compare. If the error is above kMaxError (torque) or kMaxRateError
// (torque rate) of the limit, the piece is halved, up to kMaxSplits times. Functions that do not
// have the form above, such as those with friction, keep failing. Their curve is not used, and
// the constraints call them directly. If only the rate fails, the torque stays on the curve.
#include "algorithm/torque_curve.hpp"

#include <algorithm>
#include <cmath>

#include "algorithm/limit_steps.hpp"
#include "exact_type.hpp"
#include "tolerances.hpp"

namespace vegam {
namespace detail {

namespace {
// Where a piece is checked, as a fraction of its length from either end. The error of a quartic
// through five equally spaced points is largest at about 0.09. The error of its derivative, which
// the torque rate uses, is largest at the ends.
constexpr value_type kMaxError = 2e-4, kMaxRateError = 5e-4, kCheckQuarticAt = 0.09,
                     kCheckRateAt = 0.025;
constexpr int kMaxSplits = 8;
constexpr std::size_t kMaxPieces = 32;
}  // namespace

template <class Constraint>
bool TorqueCurve::limitsAt(const Constraint& constraint, value_type s, LimitBlock* out) const {
  const Eigen::Index dof = constraint.dof();
  m_limitLower.resize(dof);
  m_limitUpper.resize(dof);
  constraint.limitsInto(s, m_limitLower, m_limitUpper);
  if (!(m_limitLower.maxCoeff() < 0) || !(m_limitUpper.minCoeff() > 0)) return false;
  for (std::size_t b = 0; b < m_blocks; ++b) {
    LimitBlock& lb = out[b];
    lb = {Joints::Zero(),
          Joints::Zero(),
          Joints::Zero(),
          Joints::Zero(),
          Joints::Constant(infty),
          Joints::Constant(infty),
          0,
          0};
    auto setBound = [&](Eigen::Index i, value_type v, value_type& dst, value_type& inv,
                        unsigned& mask) {
      if (std::fpclassify(v) == FP_SUBNORMAL) return false;
      if (std::isfinite(v)) {
        dst = v;
        inv = 1.0 / v;
        if (!std::isfinite(inv)) return false;
        mask |= (1u << i);
      }
      return true;
    };
    const Eigen::Index j0 = static_cast<Eigen::Index>(b) * kBlockSize, nb = blockCount(b);
    for (Eigen::Index i = 0; i < nb; ++i) {
      const value_type lo = m_limitLower[j0 + i], hi = m_limitUpper[j0 + i];
      if (!setBound(i, lo, lb.lower[i], lb.invLower[i], lb.loMask) ||
          !setBound(i, hi, lb.upper[i], lb.invUpper[i], lb.hiMask))
        return false;
      lb.range[i] = std::min(hi, -lo);
      lb.span[i] = (std::isfinite(lo) && std::isfinite(hi)) ? 0.5 * (hi - lo) : lb.range[i];
    }
  }
  return true;
}

template <class Constraint>
bool TorqueCurve::usable(const Constraint* constraint, std::size_t id,
                         IntervalLimits& limits) const {
  if (constraint->dof() != m_path->dof()) return false;
  limits.blocks = m_blocks;
  limits.each.resize(m_blocks);
  if (!constraint->isPositionDependent())
    return limitsAt(*constraint, m_path->pathInterval()[0], limits.each.data());
  if (!m_steps || !m_steps->onlySteps(id)) return false;
  for (const value_type s : m_steps->zones(id))
    if (!limitsAt(*constraint, s, limits.each.data())) return false;
  return true;
}

std::unique_ptr<TorqueCurve> TorqueCurve::create(const LinearConstraintPtrs& constraints,
                                                 const GeometricPath& path,
                                                 const LimitSteps* steps) {
  const auto* pp = dynamic_cast<const PiecewisePolyPath*>(&path);
  const Eigen::Index dof = path.dof();
  if (!pp || path.configSize() != dof || dof < 1) return nullptr;
  std::unique_ptr<TorqueCurve> out(new TorqueCurve());
  out->m_dof = dof;
  out->m_blocks = static_cast<std::size_t>((dof + kBlockSize - 1) / kBlockSize);
  out->m_path = pp;
  out->m_steps = steps;
  int torques = 0, rates = 0;
  for (std::size_t i = 0; i < constraints.size(); ++i) {
    const LinearConstraint& c = *constraints[i];
    if (const auto* t = dynamic_cast<const constraint::JointTorque*>(&c)) {
      out->m_torque = t;
      out->m_id = i;
      ++torques;
    } else if (const auto* r = dynamic_cast<const constraint::JointTorqueRate*>(&c)) {
      out->m_rate = r;
      out->m_rateId = i;
      ++rates;
    } else if (const auto* v = exactCast<constraint::JointVelocity>(c)) {
      if (v->dof() == dof) out->m_velocities.push_back(v);
    } else if (const auto* a = exactCast<constraint::JointAcceleration>(c)) {
      if (a->dof() == dof) out->m_accelerations.push_back(a);
    } else if (const auto* j = exactCast<constraint::JointJerk>(c)) {
      if (j->dof() == dof) out->m_jerks.push_back(j);
    }
  }
  if (torques != 1 && rates != 1) return nullptr;
  out->m_range.assign(out->m_blocks, Joints::Constant(infty));
  out->m_span.assign(out->m_blocks, Joints::Constant(infty));
  out->m_rateRange.assign(out->m_blocks, Joints::Constant(infty));
  out->m_coefSize.resize(out->m_blocks);
  out->m_rateEvalBuf.resize(out->m_blocks);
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
  const std::size_t N = static_cast<std::size_t>(grid.size()) - 1;
  auto update = [&](const auto* constraint, IntervalLimits& limits) {
    limits.blocks = m_blocks;
    limits.each.resize(N * m_blocks);
    for (std::size_t k = 0; k < N; ++k)
      if (!limitsAt(
              *constraint,
              0.5 * (grid[static_cast<Eigen::Index>(k)] + grid[static_cast<Eigen::Index>(k) + 1]),
              limits.each.data() + k * m_blocks))
        return false;
    return true;
  };
  if ((torqueVaries && !update(m_torque, m_limits)) ||
      (rateVaries && !update(m_rate, m_rateLimits))) {
    m_ready = false;
    return;
  }
  if (!m_built) {
    m_built = build();
    if (!m_built && m_torque && m_rate) {
      std::fill(m_rateRange.begin(), m_rateRange.end(), Joints::Constant(infty));
      m_rate = nullptr;
      m_rateId = kNone;
      m_built = build();
    }
    if (!m_built) {
      m_ready = false;
      m_rejected = true;
      return;
    }
  }
  mapToGrid(grid);
  m_ready = true;
}

bool TorqueCurve::build() {
  m_curve.pieces.clear();
  m_pieceBlocks.clear();
  std::vector<LimitBlock> spanLim(m_blocks);
  Node n0(m_blocks), n1(m_blocks);
  return buildCurveSpans(
      *m_path, m_steps, kMaxPieces, n0, n1,
      [&](value_type s, value_type hB, value_type hA, Node& n) {
        return evaluateNode(s, hB, hA, n);
      },
      [&](value_type s0, value_type s1, const Node& a, const Node& b, std::size_t maxP) {
        const value_type mid = 0.5 * (s0 + s1);
        auto loadSpan = [&](const auto* c, const IntervalLimits& lim, auto&& copy) {
          if (!c) return true;
          const LimitBlock* lb = lim.each.data();
          if (c->isPositionDependent()) {
            if (!limitsAt(*c, mid, spanLim.data())) return false;
            lb = spanLim.data();
          }
          for (std::size_t blk = 0; blk < m_blocks; ++blk) copy(blk, lb[blk]);
          return true;
        };
        return loadSpan(m_torque, m_limits,
                        [&](std::size_t blk, const LimitBlock& lb) {
                          m_range[blk] = lb.range;
                          m_span[blk] = lb.span;
                        }) &&
               loadSpan(
                   m_rate, m_rateLimits,
                   [&](std::size_t blk, const LimitBlock& lb) { m_rateRange[blk] = lb.range; }) &&
               addPieces(s0, s1, a, b, infty, 0, maxP);
      });
}

void TorqueCurve::mapToGrid(const Vector& grid) {
  const std::size_t n = static_cast<std::size_t>(grid.size()), N = n - 1;
  m_curve.mapToGrid(grid);
  m_nodes.resize(n * m_blocks);
  for (std::size_t i = 0; i < n; ++i) {
    const Eigen::Index ik = static_cast<Eigen::Index>(i);
    const Location loc =
        i < N ? locate(ik, 0) : locate(static_cast<Eigen::Index>(N - 1), grid[ik] - grid[ik - 1]);
    const bool hasBefore = i > 0 && i < N;
    const Location locBefore = hasBefore ? locate(ik - 1, grid[ik] - grid[ik - 1]) : loc;
    const bool splitNode = hasBefore && locBefore.piece != loc.piece;
    for (std::size_t blk = 0; blk < m_blocks; ++blk) {
      const Coefficients* terms = pieceTerms(*loc.piece, blk);
      NodeBlock& dst = m_nodes[i * m_blocks + blk];
      evalField(terms, loc.u, &Coefficients::a, &dst.a);
      evalField(terms, loc.u, &Coefficients::b, &dst.b[kAfter]);
      if (splitNode)
        evalField(pieceTerms(*locBefore.piece, blk), locBefore.u, &Coefficients::b,
                  &dst.b[kBefore]);
      else
        dst.b[kBefore] = dst.b[kAfter];
      evalField(terms, loc.u, &Coefficients::c, &dst.c);
    }
  }
  m_rateStart.resize(m_rate ? N * m_blocks : 0);
  m_rateEnd.resize(m_rate ? N * m_blocks : 0);
  for (std::size_t k = 0; m_rate && k < N; ++k) {
    const Eigen::Index ik = static_cast<Eigen::Index>(k);
    const Location loc0 = locate(ik, 0), loc1 = locate(ik, grid[ik + 1] - grid[ik]);
    for (std::size_t blk = 0; blk < m_blocks; ++blk) {
      evalBlock(loc0, blk, nullptr, nullptr, &m_rateStart[k * m_blocks + blk], nullptr);
      evalBlock(loc1, blk, nullptr, nullptr, &m_rateEnd[k * m_blocks + blk], nullptr);
    }
  }
}

bool TorqueCurve::addPieces(value_type s0, value_type s1, const Node& n0, const Node& n1,
                            value_type maxX, int splits, std::size_t maxPieces,
                            const Node* middle) {
  const value_type h = s1 - s0, sm = s0 + h / 2;
  Node nm, quarters[2];
  if (middle)
    nm = *middle;
  else if (!evaluateNode(sm, 0, 0, nm))
    return false;
  if (!evaluateNode(s0 + h / 4, 0, 0, quarters[0]) ||
      !evaluateNode(s0 + 3 * h / 4, 0, 0, quarters[1]))
    return false;
  const std::size_t off = m_pieceBlocks.size();
  m_pieceBlocks.resize(off + m_blocks);
  const Piece piece{s0, off};
  const value_type r = 4 / h;
  value_type sdd = infty, x = maxX;
  for (std::size_t blk = 0; blk < m_blocks; ++blk) {
    Coefficients* const terms = m_pieceBlocks[off + blk].c;
    auto fit = [&](Joints Coefficients::*field, const Joints& f0, const Joints& f1,
                   const Joints& f2, const Joints& f3, const Joints& f4) {
      fitQuartic5(f0, f1, f2, f3, f4, r, terms[0].*field, terms[1].*field, terms[2].*field,
                  terms[3].*field, terms[4].*field);
    };
    fit(&Coefficients::a, n0[blk].a, quarters[0][blk].a, nm[blk].a, quarters[1][blk].a, n1[blk].a);
    fit(&Coefficients::b, n0[blk].b[kAfter], quarters[0][blk].b[kAfter], nm[blk].b[kAfter],
        quarters[1][blk].b[kAfter], n1[blk].b[kBefore]);
    fit(&Coefficients::c, n0[blk].c, quarters[0][blk].c, nm[blk].c, quarters[1][blk].c, n1[blk].c);
    Coefficients& sz = m_coefSize[blk];
    sz.a = n0[blk].a.abs().max(nm[blk].a.abs()).max(n1[blk].a.abs());
    sz.b = n0[blk].b[kAfter].abs().max(nm[blk].b[kAfter].abs()).max(n1[blk].b[kBefore].abs());
    if (m_rate) sz.c = n0[blk].c.abs().max(nm[blk].c.abs()).max(n1[blk].c.abs());
    const Eigen::Index nb = blockCount(blk);
    for (Eigen::Index i = 0; i < nb; ++i)
      if (std::isfinite(m_span[blk][i])) {
        if (sz.a[i] > 0) sdd = std::min(sdd, m_span[blk][i] / sz.a[i]);
        if (sz.b[i] > 0) x = std::min(x, m_span[blk][i] / sz.b[i]);
      }
  }
  // Check the stricter derivative match before torque value match to save calls on splitting spans.
  const bool accurate = m_rate ? (matchesRate(piece, s0, kCheckRateAt * h, h, sdd, x) &&
                                  matchesRate(piece, s0, (1 - kCheckRateAt) * h, h, -sdd, x) &&
                                  (!m_torque || matches(piece, s0, kCheckQuarticAt * h, sdd, x)))
                               : (matches(piece, s0, kCheckQuarticAt * h, sdd, x) &&
                                  matches(piece, s0, (1 - kCheckQuarticAt) * h, -sdd, x, 0.75));
  if (accurate) {
    m_curve.pieces.push_back(piece);
    return true;
  }
  m_pieceBlocks.resize(off);
  if (splits == kMaxSplits || m_curve.pieces.size() >= maxPieces) return false;
  const value_type halfX = x + 2 * sdd * h;
  return addPieces(s0, sm, n0, nm, halfX, splits + 1, maxPieces, &quarters[0]) &&
         addPieces(sm, s1, nm, n1, halfX, splits + 1, maxPieces, &quarters[1]);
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

bool TorqueCurve::matches(const Piece& piece, value_type start, value_type u, value_type sdd,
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
    if (!evalTau(m_q, m_qd, m_qdd)) return false;
    for (std::size_t blk = 0; blk < m_blocks; ++blk) {
      const Coefficients* terms = pieceTerms(piece, blk);
      auto at = [&](int i) -> Joints { return terms[i].a * sdd + terms[i].b * xAt + terms[i].c; };
      const Joints approx = at(0) + u * (at(1) + u * (at(2) + u * (at(3) + u * at(4))));
      const Eigen::Index j0 = static_cast<Eigen::Index>(blk) * kBlockSize, nb = blockCount(blk);
      if (!((m_tau.segment(j0, nb).array() - approx.head(nb)).abs() <=
            kMaxError * m_range[blk].head(nb))
               .all())
        return false;
    }
    return true;
  };
  if (!checkAt(x * xScale)) return false;
  return !(m_rate && xScale == 1 && x > 0.5 && x < 1.5) || checkAt(0.25 * x);
}

bool TorqueCurve::matchesRate(const Piece& piece, value_type start, value_type u, value_type h,
                              value_type sdd, value_type x) {
  const value_type s = start + u;
  m_path->evalInto(s, 0, m_q);
  m_path->evalInto(s, 1, m_dq);
  m_path->evalInto(s, 2, m_ddq);
  m_path->evalInto(s, 3, m_dddq);
  auto& f = m_rateEvalBuf;
  constexpr value_type kDerivNoise = 1e-11;
  value_type aloneQ = infty, aloneR = infty, aloneP = infty, aloneA = infty;
  auto accumAlone = [&](const Joints& coef, const Joints& floor, std::size_t blk, value_type& out) {
    const Eigen::Index nb = blockCount(blk);
    for (Eigen::Index i = 0; i < nb; ++i)
      if (std::abs(coef[i]) > floor[i])
        out = std::min(out, m_rateRange[blk][i] / std::abs(coef[i]));
  };
  for (std::size_t blk = 0; blk < m_blocks; ++blk) {
    evalTerms(pieceTerms(piece, blk), u, nullptr, nullptr, &f[blk], nullptr);
    const Coefficients& sz = m_coefSize[blk];
    accumAlone(f[blk].q, kDerivNoise * (sz.b / h), blk, aloneQ);
    accumAlone(f[blk].r, kDerivNoise * (sz.c / h), blk, aloneR);
    accumAlone(f[blk].p, kDerivNoise * (sz.a / h + sz.b), blk, aloneP);
    accumAlone(f[blk].a, kDerivNoise * sz.a, blk, aloneA);
  }
  auto finite = [](value_type v) { return std::isfinite(v) ? v : 0; };
  const value_type sd = finite(std::min({std::sqrt(x), largestWithin(m_velocities, s, m_dq),
                                         std::sqrt(2 * largestWithin(m_accelerations, s, m_ddq)),
                                         std::cbrt(aloneQ), aloneR}));
  sdd = std::copysign(finite(std::min({std::abs(sdd), 2 * largestWithin(m_accelerations, s, m_dq),
                                       sd > 0 ? aloneP / sd : infty})),
                      sdd);
  const value_type sddd = finite(std::min(2 * largestWithin(m_jerks, s, m_dq), aloneA));
  m_qd = sd * m_dq;
  m_qdd = sdd * m_dq + (sd * sd) * m_ddq;
  m_qddd = sddd * m_dq + (3 * sd * sdd) * m_ddq + (sd * sd * sd) * m_dddq;
  m_rate->computeInverseDynamicsDot(m_q, m_qd, m_qdd, m_qddd, m_tauDot);
  if (m_tauDot.size() != m_dof || !m_tauDot.allFinite()) return false;
  for (std::size_t blk = 0; blk < m_blocks; ++blk) {
    const Eigen::Index j0 = static_cast<Eigen::Index>(blk) * kBlockSize, nb = blockCount(blk);
    const Joints approx = f[blk].at(sd, sdd, sddd);
    if (!((m_tauDot.segment(j0, nb).array() - approx.head(nb)).abs() <=
          kMaxRateError * m_rateRange[blk].head(nb))
             .all())
      return false;
  }
  return true;
}

bool TorqueCurve::evalTau(const Vector& q, const Vector& qd, const Vector& qdd) {
  if (m_torque)
    m_torque->computeInverseDynamics(q, qd, qdd, m_tau);
  else
    m_tau = m_rate->inverseDynamics()(q, qd, qdd);
  return m_tau.size() == m_dof && m_tau.allFinite();
}

bool TorqueCurve::evaluateNode(value_type s, value_type hBefore, value_type hAfter, Node& out) {
  out.resize(m_blocks);
  m_path->evalInto(s, 0, m_q);
  m_path->evalInto(s, 1, m_dq);
  m_path->evalInto(s, 2, m_ddq);
  auto store = [&](const Vector& qd, const Vector& qdd, auto&& pick) {
    if (!evalTau(m_q, qd, qdd)) return false;
    for (std::size_t blk = 0; blk < m_blocks; ++blk) {
      const Eigen::Index j0 = static_cast<Eigen::Index>(blk) * kBlockSize, nb = blockCount(blk);
      Joints& dst = pick(out[blk]);
      dst.setZero();
      dst.head(nb) = m_tau.segment(j0, nb).array();
    }
    return true;
  };
  if (!store(m_zero, m_zero, [](NodeBlock& b) -> Joints& { return b.c; }) ||
      !store(m_zero, m_dq, [](NodeBlock& b) -> Joints& { return b.a; }))
    return false;
  bool jumps = false;
  if (hBefore > 0 && hAfter > 0) {
    const value_type after = s + kOneSidedOffset * hAfter;
    m_path->evalInto(after, 3, m_side);
    const value_type change = std::max(hBefore, hAfter) * m_side.cwiseAbs().maxCoeff();
    m_path->evalInto(after, 2, m_ddq);
    jumps = pathDerivativeJumps(*m_path, 2, s, hBefore, hAfter, m_ddq, change, m_side);
    if (jumps && !store(m_dq, m_side, [](NodeBlock& b) -> Joints& { return b.b[kBefore]; }))
      return false;
  }
  if (!store(m_dq, m_ddq, [](NodeBlock& b) -> Joints& { return b.b[kAfter]; })) return false;
  for (std::size_t blk = 0; blk < m_blocks; ++blk) {
    if (!jumps) out[blk].b[kBefore] = out[blk].b[kAfter];
    out[blk].a -= out[blk].c;
    for (Joints& b : out[blk].b) b -= out[blk].c;
  }
  return true;
}

void TorqueCurve::evalRatios(Eigen::Index k, value_type u, value_type sd, value_type sdd,
                             value_type sddd, value_type* torqueOut, value_type* rateOut) const {
  const auto loc = m_curve.locate(k, u);
  u = loc.u;
  const value_type x = sd * sd, twoSdSdd = 2 * sd * sdd;
  const std::size_t limBase = torqueOut ? m_limits.base(k) : 0;
  const std::size_t rateBase = rateOut ? m_rateLimits.base(k) : 0;
  for (std::size_t blk = 0; blk < m_blocks; ++blk) {
    const Coefficients* terms = pieceTerms(*loc.piece, blk);
    const Eigen::Index j0 = static_cast<Eigen::Index>(blk) * kBlockSize, nb = blockCount(blk);
    auto tAt = [&](int i) -> Joints { return terms[i].a * sdd + terms[i].b * x + terms[i].c; };
    const Joints t1 = tAt(1), t2 = tAt(2), t3 = tAt(3), t4 = tAt(4);
    if (torqueOut) {
      const Joints tau = tAt(0) + u * (t1 + u * (t2 + u * (t3 + u * t4)));
      const LimitBlock& lim = m_limits.each[limBase + blk];
      const Joints ratio = (tau * lim.invUpper).max(tau * lim.invLower);
      for (Eigen::Index i = 0; i < nb; ++i) torqueOut[j0 + i] = ratio[i];
    }
    if (rateOut) {
      const Joints dTauDs = t1 + u * (2 * t2 + u * (3 * t3 + (4 * u) * t4));
      auto wAt = [&](int i) -> Joints { return terms[i].a * sddd + terms[i].b * twoSdSdd; };
      const Joints rate =
          sd * dTauDs + (wAt(0) + u * (wAt(1) + u * (wAt(2) + u * (wAt(3) + u * wAt(4)))));
      const LimitBlock& lim = m_rateLimits.each[rateBase + blk];
      const Joints ratio = (rate * lim.invUpper).max(rate * lim.invLower);
      for (Eigen::Index i = 0; i < nb; ++i) rateOut[j0 + i] = ratio[i];
    }
  }
}

void TorqueCurve::evalRatiosBatch(const Eigen::Index* segs, const value_type* s,
                                  const value_type* gridpoints, const value_type* sd,
                                  const value_type* sdd, const value_type* sddd, std::size_t count,
                                  value_type* torqueOut, value_type* rateOut) const {
  const std::size_t stride = static_cast<std::size_t>(m_dof);
  if (m_blocks == 1) {
    const Eigen::Index nb = m_dof;
    const std::size_t nPieces = m_curve.pieces.size();
    for (std::size_t i = 0; i < count;) {
      const Eigen::Index k = segs[i];
      const std::size_t firstP = m_curve.firstPiece[static_cast<std::size_t>(k)];
      std::size_t p = firstP;
      value_type pieceEnd = infty;
      if (!m_curve.singlePiece) {
        const value_type segEnd = gridpoints[k + 1] - 1e-12 * (gridpoints[k + 1] - gridpoints[k]);
        while (p + 1 < nPieces && m_curve.pieces[p + 1].start <= s[i] &&
               m_curve.pieces[p + 1].start < segEnd)
          ++p;
        if (p + 1 < nPieces && m_curve.pieces[p + 1].start < segEnd)
          pieceEnd = m_curve.pieces[p + 1].start;
      }
      const Piece& piece = m_curve.pieces[p];
      const value_type pStart = piece.start;
      const bool checkStart = !m_curve.singlePiece && p != firstP;
      const Coefficients* terms = pieceTerms(piece, 0);
      const LimitBlock* tLim = torqueOut ? &m_limits.each[m_limits.base(k)] : nullptr;
      const LimitBlock* rLim = rateOut ? &m_rateLimits.each[m_rateLimits.base(k)] : nullptr;
      do {
        const value_type u = s[i] - pStart;
        const value_type sdi = sd[i], sddi = sdd[i], x = sdi * sdi;
        auto tAt = [&](int m) -> Joints { return terms[m].a * sddi + terms[m].b * x + terms[m].c; };
        const Joints t1 = tAt(1), t2 = tAt(2), t3 = tAt(3), t4 = tAt(4);
        if (tLim) {
          const Joints tau = tAt(0) + u * (t1 + u * (t2 + u * (t3 + u * t4)));
          const Joints ratio = (tau * tLim->invUpper).max(tau * tLim->invLower);
          value_type* dst = torqueOut + i * stride;
          for (Eigen::Index j = 0; j < nb; ++j) dst[j] = ratio[j];
        }
        if (rLim) {
          const value_type sdddi = sddd ? sddd[i] : 0.0, twoSdSdd = 2 * sdi * sddi;
          const Joints dTauDs = t1 + u * (2 * t2 + u * (3 * t3 + (4 * u) * t4));
          auto wAt = [&](int m) -> Joints { return terms[m].a * sdddi + terms[m].b * twoSdSdd; };
          const Joints rate =
              sdi * dTauDs + (wAt(0) + u * (wAt(1) + u * (wAt(2) + u * (wAt(3) + u * wAt(4)))));
          const Joints ratio = (rate * rLim->invUpper).max(rate * rLim->invLower);
          value_type* dst = rateOut + i * stride;
          for (Eigen::Index j = 0; j < nb; ++j) dst[j] = ratio[j];
        }
        ++i;
      } while (i < count && segs[i] == k && s[i] < pieceEnd && (!checkStart || s[i] >= pStart));
    }
    return;
  }
  for (std::size_t i = 0; i < count; ++i) {
    const Eigen::Index k = segs[i];
    evalRatios(k, s[i] - gridpoints[k], sd[i], sdd[i], sddd ? sddd[i] : 0.0,
               torqueOut ? torqueOut + i * stride : nullptr,
               rateOut ? rateOut + i * stride : nullptr);
  }
}

}  // namespace detail
}  // namespace vegam
