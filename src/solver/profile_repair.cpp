#include "solver/profile_repair.hpp"

#include "solver/band3_cholesky.hpp"
#include "solver/interval_kinematics.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace vegam {
namespace solver {
namespace {

// d . (x_k, a_k, x_{k+1}, a_{k+1}) <= rhs + share * excess, relative to the limit. Share is 1 for a
// limit, and 0 for a condition that always has to hold.
struct Row {
  Eigen::Index knot;
  std::array<value_type, 4> d;
  value_type rhs;
  value_type share = 1;
};

constexpr int kBand = Band3Cholesky::kBand;
// The linear program stops looking for more room at this distance from the limits.
constexpr value_type kRoom = 0.1;

// The rows of the limits with the velocities v in the jerk.
void collectRows(const QuinticProblem& problem, const Vector& v, const Vector& xFloor,
                 std::vector<Row>& rows) {
  rows.clear();
  const Eigen::Index N = problem.N;
  value_type xMax = 0.0;
  for (Eigen::Index k = 0; k <= N; ++k) xMax = std::max(xMax, v[k] * v[k]);
  const value_type aScale =
      std::max<value_type>(xMax / std::max<value_type>(problem.deltas.sum(), 1e-12), 1e-6);
  auto push = [&](Eigen::Index knot, const std::array<value_type, 4>& d, value_type scale,
                  value_type rhs) {
    rows.push_back({knot, {d[0] * scale, d[1] * scale, d[2] * scale, d[3] * scale}, rhs * scale});
  };
  // The ball |w| <= R around faces of a polyhedron, for w = p . u with rows u of (x, a).
  auto pushBall = [&](Eigen::Index knot, const std::array<std::array<value_type, 4>, 3>& w,
                      value_type invR2) {
    const value_type invR = std::sqrt(invR2), corner = 1 / std::sqrt(3.0);
    for (int i = 0; i < 3; ++i)
      for (const value_type sign : {1.0, -1.0})
        push(knot, w[static_cast<std::size_t>(i)], sign * invR, sign / invR);
    for (const value_type s0 : {1.0, -1.0})
      for (const value_type s1 : {1.0, -1.0})
        for (const value_type s2 : {1.0, -1.0}) {
          std::array<value_type, 4> d{};
          for (std::size_t i = 0; i < 4; ++i)
            d[i] = corner * (s0 * w[0][i] + s1 * w[1][i] + s2 * w[2][i]);
          push(knot, d, invR, 1 / invR);
        }
  };
  for (Eigen::Index k = 0; k <= N; ++k) {
    const std::size_t uk = static_cast<std::size_t>(k);
    // The last knot is the right end of the last interval.
    const Eigen::Index knot = std::min(k, N - 1);
    const std::size_t at = k == N ? 2 : 0;
    auto atKnot = [&](value_type byX, value_type byA) {
      std::array<value_type, 4> d{};
      d[at] = byX;
      d[at + 1] = byA;
      return d;
    };
    if (problem.freeX[uk]) {
      if (xFloor[k] > 0) push(knot, atKnot(-1, 0), 0.5 / xFloor[k], -xFloor[k]);
      if (std::isfinite(problem.xHi[k])) {
        if (problem.xHi[k] > 0)
          push(knot, atKnot(1, 0), 1 / problem.xHi[k], problem.xHi[k]);
        else
          rows.push_back({knot, {0, 0, 0, 0}, -1.0, 1.0});
      }
      if (problem.xLo[k] > 0) push(knot, atKnot(-1, 0), 1 / problem.xLo[k], -problem.xLo[k]);
    }
    if (problem.freeA[uk]) {
      const value_type aHi = problem.aHi[k], aLo = problem.aLo[k];
      if (std::isfinite(aHi)) {
        const value_type aNorm = std::max<value_type>(std::abs(aHi), aScale);
        push(knot, atKnot(0, 1), 1 / aNorm, aHi);
      }
      if (std::isfinite(aLo)) {
        const value_type aNorm = std::max<value_type>(std::abs(aLo), aScale);
        push(knot, atKnot(0, -1), 1 / aNorm, -aLo);
      }
    }
    for (std::uint32_t r = problem.knotBox2Begin[uk]; r < problem.knotBox2End[uk]; ++r) {
      const FlatBox2& b = problem.knotBox2[r];
      if (b.invHi > 0) push(knot, atKnot(b.b, b.a), b.invHi, b.hi);
      if (b.invLo > 0) push(knot, atKnot(-b.b, -b.a), b.invLo, b.lo);
    }
    for (std::uint32_t r = problem.knotNorm2Begin[uk]; r < problem.knotNorm2End[uk]; ++r) {
      const FlatNorm2& n = problem.knotNorm2[r];
      if (n.invR2 > 0)
        pushBall(knot,
                 {atKnot(n.p2[0], n.p1[0]), atKnot(n.p2[1], n.p1[1]), atKnot(n.p2[2], n.p1[2])},
                 n.invR2);
      else
        rows.push_back({knot, {0, 0, 0, 0}, -1.0, 1.0});
    }
  }
  for (Eigen::Index k = 0; k < N; ++k) {
    const std::size_t uk = static_cast<std::size_t>(k);
    const value_type h = problem.deltas[k], mean = 0.5 * (v[k] + v[k + 1]);
    // Keeps x(s) positive, and with it the motion going forward: lower bounds for the values at the
    // knots and for the control points of the cubic, relative to the values at both knots.
    const value_type xPair = v[k] * v[k] + v[k + 1] * v[k + 1];
    if (xPair > 0) {
      constexpr value_type kLeast = 0.02;
      const value_type scale = 1 / xPair, slope = 2 * h / 3;
      if (problem.freeX[uk]) {
        push(k, {kLeast - 1, 0, kLeast, 0}, scale, 0);
        push(k, {kLeast - 1, -slope, kLeast, 0}, scale, 0);
      }
      if (problem.freeX[uk + 1]) {
        push(k, {kLeast, 0, kLeast - 1, 0}, scale, 0);
        push(k, {kLeast, 0, kLeast - 1, slope}, scale, 0);
      }
      // A free acceleration at an end at rest leads away from it, or toward it.
      if (!problem.freeX[uk] && problem.freeA[uk]) push(k, {0, -slope, kLeast, 0}, scale, 0);
      if (!problem.freeX[uk + 1] && problem.freeA[uk + 1]) push(k, {kLeast, 0, 0, slope}, scale, 0);
    }
    for (std::uint32_t p = problem.sampleBegin[uk]; p < problem.sampleBegin[uk + 1]; ++p) {
      const FlatSample& sample = problem.samples[p];
      const value_type theta = sample.basis.theta;
      if (theta > 0 && theta < 1) continue;
      const bool left = theta <= 0;
      const std::size_t at = left ? 0 : 2;
      const value_type sd = std::max(left ? v[k] : v[k + 1], 0.5 * mean);
      // sddd = sd x''(s) / 2 at that end, and there sd sdd = sd a and sd^3 = sd x.
      const value_type byX = (left ? -3 : 3) * sd / (h * h);
      const std::array<value_type, 4> jerk{byX, (left ? -4 : 2) * sd / h, -byX,
                                           (left ? -2 : 4) * sd / h};
      auto combine = [&](value_type a, value_type b, value_type c) {
        std::array<value_type, 4> d{};
        for (std::size_t i = 0; i < 4; ++i) d[i] = a * jerk[i];
        d[at] += c * sd;
        d[at + 1] += b * sd;
        return d;
      };
      for (std::uint32_t r = sample.box3Begin; r < sample.box3End; ++r) {
        const FlatBox3& b = problem.sampBox3[r];
        if (b.invHi > 0) push(k, combine(b.a, b.b, b.c), b.invHi, b.hi - b.e * sd);
        if (b.invLo > 0) push(k, combine(-b.a, -b.b, -b.c), b.invLo, b.lo + b.e * sd);
      }
      for (std::uint32_t r = sample.norm3Begin; r < sample.norm3End; ++r) {
        const FlatNorm3& n = problem.sampNorm3[r];
        if (n.invR2 > 0)
          pushBall(k,
                   {combine(n.p1[0], 3 * n.p2[0], n.p3[0]), combine(n.p1[1], 3 * n.p2[1], n.p3[1]),
                    combine(n.p1[2], 3 * n.p2[2], n.p3[2])},
                   n.invR2);
        else
          rows.push_back({k, {0, 0, 0, 0}, -1.0, 1.0});
      }
    }
  }
}

// The rows of the limits linearized at the profile z, where they hold exactly. False if z is not a
// forward motion. `radius` bounds the relative change of the profile.
bool linearizeRows(const QuinticProblem& problem, const Vector& z, const Vector& xFloor,
                   value_type radius, std::vector<Row>& rows) {
  rows.clear();
  const Eigen::Index N = problem.N;
  value_type xMax = 0.0;
  for (Eigen::Index k = 0; k <= N; ++k) xMax = std::max(xMax, z[2 * k]);
  const value_type aScale =
      std::max<value_type>(xMax / std::max<value_type>(problem.deltas.sum(), 1e-12), 1e-6);
  // c: the relative excess at z, d: its derivatives.
  auto push = [&](Eigen::Index knot, value_type c, const std::array<value_type, 4>& d,
                  value_type share = 1) {
    Row row{knot, d, -c, share};
    value_type reach = 0;  // largest change for the allowed change of the profile
    for (int i = 0; i < 4; ++i) {
      const value_type value = z[2 * knot + i], di = d[static_cast<std::size_t>(i)];
      row.rhs += di * value;
      reach += std::abs(di) * radius * (i % 2 == 0 ? value : std::max(std::abs(value), aScale));
    }
    if (c + reach > -kRoom) rows.push_back(row);
  };
  auto require = [&](Eigen::Index knot, value_type c, const std::array<value_type, 4>& d) {
    push(knot, c, d, 0);
  };
  for (Eigen::Index k = 0; k <= N; ++k) {
    const std::size_t uk = static_cast<std::size_t>(k);
    const Eigen::Index knot = std::min(k, N - 1);
    const std::size_t at = k == N ? 2 : 0;
    const value_type x = z[2 * k], a = z[2 * k + 1];
    auto atKnot = [&](value_type c, value_type byX, value_type byA, value_type share = 1) {
      std::array<value_type, 4> d{};
      d[at] = byX;
      d[at + 1] = byA;
      push(knot, c, d, share);
    };
    auto requireAtKnot = [&](value_type c, value_type byX, value_type byA) {
      atKnot(c, byX, byA, 0);
    };
    if (problem.freeX[uk]) {
      if (xFloor[k] > 0) requireAtKnot(0.5 - x / xFloor[k], -1 / xFloor[k], 0);
      if (std::isfinite(problem.xHi[k])) {
        if (problem.xHi[k] > 0)
          atKnot(x / problem.xHi[k] - 1, 1 / problem.xHi[k], 0);
        else
          atKnot(1.0, 0, 0);
      }
      if (problem.xLo[k] > 0) atKnot(1 - x / problem.xLo[k], -1 / problem.xLo[k], 0);
      if (x > 0) {
        const value_type scale = 1 / (radius * x);
        requireAtKnot(-1, scale, 0);
        requireAtKnot(-1, -scale, 0);
      }
    }
    if (problem.freeA[uk]) {
      const value_type aLo = problem.aLo[k], aHi = problem.aHi[k];
      if (std::isfinite(aHi)) {
        const value_type aNorm = std::max<value_type>(std::abs(aHi), aScale);
        atKnot((a - aHi) / aNorm, 0, 1 / aNorm);
      }
      if (std::isfinite(aLo)) {
        const value_type aNorm = std::max<value_type>(std::abs(aLo), aScale);
        atKnot((aLo - a) / aNorm, 0, -1 / aNorm);
      }
      const value_type scale = 1 / (radius * std::max(std::abs(a), aScale));
      requireAtKnot(-1, 0, scale);
      requireAtKnot(-1, 0, -scale);
    }
    for (std::uint32_t r = problem.knotBox2Begin[uk]; r < problem.knotBox2End[uk]; ++r) {
      const FlatBox2& b = problem.knotBox2[r];
      const value_type f = b.a * a + b.b * x;
      if (b.invHi > 0) atKnot((f - b.hi) * b.invHi, b.b * b.invHi, b.a * b.invHi);
      if (b.invLo > 0) atKnot((-f - b.lo) * b.invLo, -b.b * b.invLo, -b.a * b.invLo);
    }
    for (std::uint32_t r = problem.knotNorm2Begin[uk]; r < problem.knotNorm2End[uk]; ++r) {
      const FlatNorm2& n = problem.knotNorm2[r];
      if (!(n.invR2 > 0)) {
        atKnot(1.0, 0, 0);
        continue;
      }
      value_type square = 0, byX = 0, byA = 0;
      for (int i = 0; i < 3; ++i) {
        const value_type w = n.p1[i] * a + n.p2[i] * x;
        square += w * w;
        byX += w * n.p2[i];
        byA += w * n.p1[i];
      }
      const value_type norm = std::sqrt(square), invR = std::sqrt(n.invR2);
      if (norm > 0) atKnot(norm * invR - 1, byX * invR / norm, byA * invR / norm);
    }
  }
  for (Eigen::Index k = 0; k < N; ++k) {
    const std::size_t uk = static_cast<std::size_t>(k);
    IntervalKinematicsX kin;
    if (!kin.compute(problem.deltas[k], z[2 * k], z[2 * k + 1], z[2 * k + 2], z[2 * k + 3], k > 0,
                     k + 1 < N))
      return false;
    std::array<value_type, 4> p1, p2;
    for (std::size_t i = 0; i < 4; ++i) {
      p1[i] = kin.a0 / 3 * kin.gTx[i];
      p2[i] = -kin.a1 / 3 * kin.gTx[i];
    }
    p1[0] += kin.iv0;
    p1[1] += kin.T / 3;
    p2[2] += kin.iv1;
    p2[3] -= kin.T / 3;
    // Conditions for a forward motion, see IntervalKinematicsX::computePrimalFromV().
    {
      constexpr value_type kLeast = 0.01;
      const value_type perV = 1 / (2 * kin.beta), perSquare = 1 / (kin.beta * kin.beta),
                       byA = problem.deltas[k] / 3 * perSquare;
      auto scaled = [](std::array<value_type, 4> d, value_type factor) {
        for (value_type& value : d) value *= factor;
        return d;
      };
      // Halfway to the condition if it is close already.
      auto above = [&](value_type value) { return std::min(kLeast, 0.5 * value) - value; };
      // At a free end, the start can miss it. Then it counts as an excess.
      auto forward = [&](value_type value, const std::array<value_type, 4>& d) {
        push(k, above(value), d, value > 0 ? 0 : 1);
      };
      if (k > 0 || problem.freeX[0] || problem.freeA[0] || z[0] > 0 || z[1] != 0)
        forward(kin.P1 * perV, scaled(p1, -perV));
      if (k + 1 < N || problem.freeX[uk + 1] || problem.freeA[uk + 1] || z[2 * N] > 0 ||
          z[2 * N + 1] != 0)
        forward(kin.P2 * perV, scaled(p2, -perV));
      const value_type byV = 4 * problem.deltas[k] * kin.alpha * perSquare / kin.beta;
      require(k, above(kin.M * kin.M * perSquare), {byV * kin.iv0, -byA, byV * kin.iv1, byA});
    }
    if (problem.velW0.size() == N && (problem.velW0[k] > 0 || problem.velW1[k] > 0)) {
      const value_type w0 = problem.velW0[k], w1 = problem.velW1[k];
      auto bound = [&](value_type byV0, value_type byP1, value_type byP2, value_type byV1) {
        std::array<value_type, 4> d;
        for (std::size_t i = 0; i < 4; ++i) d[i] = byP1 * p1[i] + byP2 * p2[i];
        d[0] += byV0 * kin.iv0;
        d[2] += byV1 * kin.iv1;
        push(k, byV0 * kin.v0 + byP1 * kin.P1 + byP2 * kin.P2 + byV1 * kin.v1 - 1, d);
      };
      bound(0.25 * w1, 0.75 * w0, 0, 0);
      bound(0, 0.5 * w1, 0.5 * w0, 0);
      bound(0, 0, 0.75 * w1, 0.25 * w0);
    }
    for (std::uint32_t p = problem.sampleBegin[uk]; p < problem.sampleBegin[uk + 1]; ++p) {
      const FlatSample& sample = problem.samples[p];
      value_type sd, sdd, sddd, byV[3][4], J[3][4];
      kin.evalSample(sample.basis, sd, sdd, sddd);
      kin.sampleJacobian(sample.basis, byV, J);
      const value_type sd2 = sd * sd;
      // c + the sum of g[r] times the change of (sd, sdd, sddd)[r].
      auto add = [&](value_type c, value_type bySd, value_type bySdd, value_type bySddd) {
        std::array<value_type, 4> d;
        for (std::size_t i = 0; i < 4; ++i)
          d[i] = bySd * J[0][i] + bySdd * J[1][i] + bySddd * J[2][i];
        push(k, c, d);
      };
      if (sample.vMin > 0) add(1 - sd / sample.vMin, -1 / sample.vMin, 0, 0);
      if (std::isfinite(sample.vMax)) {
        if (sample.vMax > 0)
          add(sd / sample.vMax - 1, 1 / sample.vMax, 0, 0);
        else
          add(1.0, 0, 0, 0);
      }
      for (std::uint32_t r = sample.box2Begin; r < sample.box2End; ++r) {
        const FlatBox2& b = problem.sampBox2[r];
        const value_type f = b.a * sdd + b.b * sd2, g = 2 * b.b * sd;
        if (b.invHi > 0) add((f - b.hi) * b.invHi, g * b.invHi, b.a * b.invHi, 0);
        if (b.invLo > 0) add((-f - b.lo) * b.invLo, -g * b.invLo, -b.a * b.invLo, 0);
      }
      for (std::uint32_t r = sample.box3Begin; r < sample.box3End; ++r) {
        const FlatBox3& b = problem.sampBox3[r];
        const value_type f = b.a * sddd + b.b * sd * sdd + b.c * sd2 * sd + b.e * sd,
                         g = b.b * sdd + 3 * b.c * sd2 + b.e;
        if (b.invHi > 0) add((f - b.hi) * b.invHi, g * b.invHi, b.b * sd * b.invHi, b.a * b.invHi);
        if (b.invLo > 0)
          add((-f - b.lo) * b.invLo, -g * b.invLo, -b.b * sd * b.invLo, -b.a * b.invLo);
      }
      auto addNorm = [&](const std::array<value_type, 3>& w, value_type invR2,
                         const std::array<std::array<value_type, 3>, 3>& by) {
        if (!(invR2 > 0)) {
          add(1.0, 0, 0, 0);
          return;
        }
        const value_type norm = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
        if (!(norm > 0)) return;
        const value_type invR = std::sqrt(invR2);
        std::array<value_type, 3> g{};
        for (std::size_t r = 0; r < 3; ++r)
          for (std::size_t i = 0; i < 3; ++i) g[r] += w[i] * by[r][i] * invR / norm;
        add(norm * invR - 1, g[0], g[1], g[2]);
      };
      for (std::uint32_t r = sample.norm2Begin; r < sample.norm2End; ++r) {
        const FlatNorm2& n = problem.sampNorm2[r];
        std::array<value_type, 3> w;
        std::array<std::array<value_type, 3>, 3> by{};
        for (std::size_t i = 0; i < 3; ++i) {
          w[i] = n.p1[i] * sdd + n.p2[i] * sd2;
          by[0][i] = 2 * n.p2[i] * sd;
          by[1][i] = n.p1[i];
        }
        addNorm(w, n.invR2, by);
      }
      for (std::uint32_t r = sample.norm3Begin; r < sample.norm3End; ++r) {
        const FlatNorm3& n = problem.sampNorm3[r];
        std::array<value_type, 3> w;
        std::array<std::array<value_type, 3>, 3> by{};
        for (std::size_t i = 0; i < 3; ++i) {
          w[i] = n.p1[i] * sddd + 3 * n.p2[i] * sd * sdd + n.p3[i] * sd2 * sd;
          by[0][i] = 3 * n.p2[i] * sdd + 3 * n.p3[i] * sd2;
          by[1][i] = 3 * n.p2[i] * sd;
          by[2][i] = n.p1[i];
        }
        addNorm(w, n.invR2, by);
      }
    }
  }
  return true;
}

value_type product(const Row& row, const Vector& z) {
  const value_type* p = z.data() + 2 * row.knot;
  return row.d[0] * p[0] + row.d[1] * p[1] + row.d[2] * p[2] + row.d[3] * p[3];
}

// The largest excess over the limits, at least -kRoom.
value_type largestExcess(const std::vector<Row>& rows, const Vector& z) {
  value_type worst = -kRoom;
  for (const Row& row : rows)
    if (row.share > 0) worst = std::max(worst, product(row, z) - row.rhs);
  return worst;
}

// min t subject to the rows with the excess t and t >= -kRoom, by a primal-dual interior-point
// method. Returns the largest excess of the result.
value_type minimizeExcess(const std::vector<Row>& rows, const std::vector<char>& isFree,
                          value_type tolerance, Vector& z) {
  constexpr int kMaxIterations = 40;
  constexpr value_type kStepShare = 0.99, kProximal = 1e-9;
  // Of the many profiles with about the same excess, a small term picks one close to the start.
  const value_type stay = 300 * tolerance / static_cast<value_type>(z.size());
  const Vector start = z;
  Vector stiffness(z.size());
  for (Eigen::Index k = 0; 2 * k < z.size(); ++k) {
    const Eigen::Index left = std::max<Eigen::Index>(k - 1, 0),
                       right = std::min<Eigen::Index>(k + 1, z.size() / 2 - 1);
    const value_type x = std::max(z[2 * k], 1e-3 * (z[2 * left] + z[2 * right])),
                     a = std::abs(z[2 * left + 1]) + std::abs(z[2 * k + 1]) +
                         std::abs(z[2 * right + 1]);
    stiffness[2 * k] = x > 1e-100 ? std::min<value_type>(stay / (x * x), 1e30) : 0;
    stiffness[2 * k + 1] = a > 1e-100 ? std::min<value_type>(stay / (a * a), 1e30) : 0;
  }
  const std::size_t M = rows.size();
  const Eigen::Index n = z.size();
  const Eigen::Index last = static_cast<Eigen::Index>(M);
  // The last entry is that of t >= -kRoom.
  using Array = Eigen::Array<value_type, Eigen::Dynamic, 1>;
  Array slack(last + 1), inverse(last + 1), multiplier(last + 1), slackStep(last + 1),
      multiplierStep(last + 1), target(last + 1);
  const value_type worst = largestExcess(rows, z);
  value_type t = worst + 0.1 * (1 + std::abs(worst));
  for (std::size_t i = 0; i < M; ++i) {
    const value_type s = rows[i].share * t + rows[i].rhs - product(rows[i], z);
    if (!(s > 0.0) || !std::isfinite(s)) return worst;
    slack[static_cast<Eigen::Index>(i)] = s;
  }
  slack[last] = t + kRoom;
  if (!(slack[last] > 0.0) || !std::isfinite(slack[last])) return worst;
  value_type mu = (t + kRoom) / static_cast<value_type>(M + 1);
  multiplier = mu / slack;

  Band3Cholesky chol;
  chol.resize(n);
  std::vector<value_type> H;
  Vector column(n), rhs(n), byT(n), step(n);
  for (int it = 0; it < kMaxIterations; ++it) {
    if (static_cast<value_type>(M + 1) * mu < tolerance) break;
    inverse = slack.inverse();
    H.assign(static_cast<std::size_t>(n) * kBand, 0.0);
    column.setZero();
    value_type corner = multiplier[last] * inverse[last];
    for (std::size_t i = 0; i < M; ++i) {
      const Row& row = rows[i];
      const Eigen::Index ei = static_cast<Eigen::Index>(i), first = 2 * row.knot;
      const value_type w = multiplier[ei] * inverse[ei];
      corner += w * row.share;
      value_type* out = H.data() + static_cast<std::size_t>(first) * kBand;
      for (std::size_t r = 0; r < 4; ++r, out += kBand) {
        const value_type wd = w * row.d[r];
        column[first + static_cast<Eigen::Index>(r)] += wd * row.share;
        for (std::size_t c = 0; c <= r; ++c) out[r - c] += wd * row.d[c];
      }
    }
    for (Eigen::Index j = 0; j < n; ++j) {
      value_type* row = H.data() + static_cast<std::size_t>(j) * kBand;
      if (!isFree[static_cast<std::size_t>(j)]) {
        column[j] = 0;
        for (int o = 1; o < kBand; ++o) row[o] = 0;
        for (int o = 1; o < kBand && j + o < n; ++o)
          H[static_cast<std::size_t>(j + o) * kBand + static_cast<std::size_t>(o)] = 0;
        row[0] = 1;
      } else {
        row[0] += kProximal * row[0] + stiffness[j] + 1e-300;
      }
    }
    bool factored = chol.computeScaling(H);
    if (factored) {
      chol.loadScaled(H, 1e-12, true);
      factored = chol.factorize(1e-15);
    }
    if (!factored) break;
    byT = column;
    chol.solveScaledInPlace(byT);
    const value_type schur = std::max(corner - column.dot(byT), 1e-14 * corner);
    // Newton step to the products slack * multiplier = target.
    value_type dt = 0;
    auto solveFor = [&] {
      rhs.setZero();
      value_type rhsT = target[last] * inverse[last] - 1;
      for (std::size_t i = 0; i < M; ++i) {
        const Row& row = rows[i];
        const value_type m =
            target[static_cast<Eigen::Index>(i)] * inverse[static_cast<Eigen::Index>(i)];
        rhsT += m * row.share;
        value_type* out = rhs.data() + 2 * row.knot;
        for (std::size_t r = 0; r < 4; ++r) out[r] -= m * row.d[r];
      }
      for (Eigen::Index j = 0; j < n; ++j) {
        rhs[j] -= stiffness[j] * (z[j] - start[j]);
        if (!isFree[static_cast<std::size_t>(j)]) rhs[j] = 0;
      }
      step = rhs;
      chol.solveScaledInPlace(step);
      dt = (rhsT + column.dot(step)) / schur;
      step += dt * byT;
      for (std::size_t i = 0; i < M; ++i)
        slackStep[static_cast<Eigen::Index>(i)] = rows[i].share * dt - product(rows[i], step);
      slackStep[last] = dt;
      multiplierStep = (target - multiplier * slackStep) * inverse - multiplier;
    };
    // The steps that keep the slacks and multipliers positive.
    auto largestStep = [&](const Array& value, const Array& change) {
      const value_type shrink = -(change / value).minCoeff();
      return shrink > kStepShare ? kStepShare / shrink : 1.0;
    };
    // Mehrotra: first without centering, then with as much as that step asks for.
    target.setZero();
    solveFor();
    value_type primal = largestStep(slack, slackStep),
               dual = largestStep(multiplier, multiplierStep);
    const value_type affine = ((slack + primal * slackStep) * (multiplier + dual * multiplierStep))
                                  .mean(),
                     share = std::clamp(affine / mu, 0.0, 1.0), sigma = share * share * share;
    target = std::max(sigma, 1e-3) * mu - slackStep * multiplierStep;
    solveFor();
    if (!std::isfinite(dt) || !step.allFinite()) break;
    primal = largestStep(slack, slackStep);
    dual = largestStep(multiplier, multiplierStep);
    slack += primal * slackStep;
    multiplier += dual * multiplierStep;
    mu = (slack * multiplier).mean();
    z += primal * step;
    t += primal * dt;
  }
  return t;
}

// Keeps the velocity positive. From rest and with limited jerk, x grows with the 4/3 power of the
// distance.
Vector lowestProfile(const QuinticProblem& problem, const Vector& x) {
  const Eigen::Index N = problem.N;
  const value_type length = std::max<value_type>(problem.deltas.sum(), 1e-12);
  const value_type highest = std::max<value_type>(x.maxCoeff(), 0.0);
  Vector lowest(N + 1);
  if (!(highest > 0.0)) {
    lowest.setZero();
    return lowest;
  }
  value_type s = 0;
  for (Eigen::Index k = 0; k <= N; ++k) {
    value_type share = 1;
    if (x[0] <= 0) share = std::min(share, s / length);
    if (x[N] <= 0) share = std::min(share, (length - s) / length);
    lowest[k] = 1e-6 * highest * std::pow(std::max(share, 1e-12), 4.0 / 3);
    if (k < N) s += problem.deltas[k];
  }
  return lowest;
}

// The unknowns of the linear programs: (x_k, a_k) of all knots.
struct Unknowns {
  Vector z;
  std::vector<char> isFree;

  Unknowns(const QuinticProblem& problem, const Vector& x, const Vector& a)
      : z(2 * x.size()), isFree(static_cast<std::size_t>(2 * x.size())) {
    for (Eigen::Index k = 0; k < x.size(); ++k) {
      z[2 * k] = x[k];
      z[2 * k + 1] = a[k];
      isFree[static_cast<std::size_t>(2 * k)] = problem.freeX[static_cast<std::size_t>(k)];
      isFree[static_cast<std::size_t>(2 * k + 1)] = problem.freeA[static_cast<std::size_t>(k)];
    }
  }
  void raise(Vector& next, const Vector& lowest) const {
    for (Eigen::Index k = 0; k < lowest.size(); ++k)
      if (isFree[static_cast<std::size_t>(2 * k)]) next[2 * k] = std::max(next[2 * k], lowest[k]);
  }
  void copyTo(Vector& x, Vector& a) const {
    for (Eigen::Index k = 0; k < x.size(); ++k) {
      if (isFree[static_cast<std::size_t>(2 * k)]) x[k] = z[2 * k];
      if (isFree[static_cast<std::size_t>(2 * k + 1)]) a[k] = z[2 * k + 1];
    }
  }
};

}  // namespace

value_type approximateProfile(const QuinticProblem& problem, Vector& x, Vector& a) {
  if (problem.N <= 0) return infty;
  constexpr int kRounds = 4;
  const Vector xFloor = lowestProfile(problem, x);
  Unknowns unknowns(problem, x, a);
  Vector v = x.cwiseMax(xFloor).cwiseSqrt();
  std::vector<Row> rows;
  collectRows(problem, v, xFloor, rows);
  value_type excess = infty;
  for (int round = 0; round < kRounds; ++round) {
    excess = minimizeExcess(rows, unknowns.isFree, 1e-3, unknowns.z);
    if (!unknowns.z.allFinite()) return infty;
    unknowns.raise(unknowns.z, xFloor);
    for (Eigen::Index k = 0; k <= problem.N; ++k)
      v[k] = std::sqrt(std::max(unknowns.z[2 * k], xFloor[k]));
    collectRows(problem, v, xFloor, rows);
    // Good enough once the new velocities leave most of the room.
    const value_type actual = largestExcess(rows, unknowns.z);
    if (actual < 0.5 * std::min(excess, -1e-4)) break;
  }
  unknowns.copyTo(x, a);
  return excess;
}

value_type profileExcess(const QuinticProblem& problem, const Vector& x, const Vector& a) {
  if (problem.N <= 0) return infty;
  std::vector<Row> rows;
  const Unknowns unknowns(problem, x, a);
  return linearizeRows(problem, unknowns.z, lowestProfile(problem, x), 1, rows)
             ? largestExcess(rows, unknowns.z)
             : infty;
}

value_type repairProfile(const QuinticProblem& problem, Vector& x, Vector& a, value_type room) {
  if (problem.N <= 0) return infty;
  constexpr int kRounds = 40;
  constexpr value_type kLargestRadius = 0.3, kSmallestRadius = 1e-3;
  const Vector xFloor = lowestProfile(problem, x);
  Unknowns unknowns(problem, x, a);
  unknowns.raise(unknowns.z, xFloor);
  value_type radius = kLargestRadius;
  std::vector<Row> rows, nextRows;
  if (!linearizeRows(problem, unknowns.z, xFloor, radius, rows)) return infty;
  value_type excess = largestExcess(rows, unknowns.z);
  for (int round = 0; round < kRounds && excess > -room && radius > kSmallestRadius; ++round) {
    Vector next = unknowns.z;
    const value_type predicted = minimizeExcess(
        rows, unknowns.isFree, std::clamp((excess < 0 ? -0.1 : 1e-2) * excess, 1e-5, 1e-3), next);
    if (!next.allFinite()) break;
    unknowns.raise(next, xFloor);
    const bool valid = linearizeRows(problem, next, xFloor, radius, nextRows);
    const value_type actual = valid ? largestExcess(nextRows, next) : infty;
    if (actual < excess) {
      const value_type gain = excess - actual;
      unknowns.z = next;
      excess = actual;
      rows.swap(nextRows);
      if (excess < 0 && gain < 0.1 * std::abs(excess)) break;
      radius = gain > 0.5 * (excess + gain - predicted) ? std::min(3 * radius, kLargestRadius)
                                                        : 0.3 * radius;
    } else {
      if (excess - predicted < 1e-5) break;
      radius *= 0.3;
    }
    if (!linearizeRows(problem, unknowns.z, xFloor, radius, rows)) break;
  }
  unknowns.copyTo(x, a);
  return excess;
}

}  // namespace solver
}  // namespace vegam
