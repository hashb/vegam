#ifndef VEGAM_SRC_ALGORITHM_TIMEOPT_PRUNER_HPP
#define VEGAM_SRC_ALGORITHM_TIMEOPT_PRUNER_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include "tolerances.hpp"
#include "vegam/vegam.hpp"

namespace vegam {
namespace algorithm {
namespace timeopt_detail {

// Certified bounds on X_0 = x^{3/2} and |X_1| = |3 sqrt(x) u| from the exact 2D (x, u) feasible
// polygon at a single sample point s.
struct Bounds2D {
  value_type xMaxFeas = infty;
  value_type M0 = infty;
  value_type M1 = infty;
};

// Exact 2D convex-envelope pruner for linear second-order constraints fa * u + fb * x <= rhs on
// x in [xLo, xHi]. Eliminates all provably redundant half-planes while preserving antipodal pairs
// when both sides remain active, and computes tight (xMaxFeas, M0, M1) bounds for third-order
// dominated-joint pruning.
struct Pruner2D {
  struct OrigPair {
    value_type fa, fb, rhsHi, rhsLo;
  };
  struct OrigOne {
    value_type fa, fb, rhs;
  };
  struct Line2D {
    value_type m, c;
    int idx;
    int8_t side;  // 0 = pair hi, 1 = pair lo, -1 = standalone
  };

  value_type xLo = 0.0;
  value_type xHi = infty;
  bool hasXLo = false;
  bool hasXHi = false;

  std::vector<OrigPair> pairs;
  std::vector<OrigOne> ones;
  std::vector<Line2D> upperLines;  // u <= m * x + c
  std::vector<Line2D> lowerLines;  // -u <= m * x + c
  std::vector<uint8_t> pairKeep;
  std::vector<uint8_t> oneKeep;
  std::vector<Line2D> envU, envV;
  std::vector<value_type> envUX, envVX;
  std::vector<int> bypassOnes;
  std::vector<std::pair<int, int8_t>> bypassPairs;

  void reset(value_type initXLo, value_type initXHi) {
    xLo = initXLo;
    xHi = initXHi;
    hasXLo = false;
    hasXHi = false;
    pairs.clear();
    ones.clear();
    upperLines.clear();
    lowerLines.clear();
    clearBypass();
  }

  void tightenX(value_type lo, bool useLo, value_type hi, bool useHi) {
    if (useLo && lo > 0.0) {
      xLo = std::max(xLo, lo);
      hasXLo = true;
    }
    if (useHi && std::isfinite(hi)) {
      xHi = std::min(xHi, hi);
      hasXHi = true;
    }
  }

  bool pushLine(value_type fa, value_type fb, value_type rhs, int idx, int8_t side) {
    if (fa > 0.0) {
      const value_type m = -fb / fa;
      const value_type c = rhs / fa;
      if (std::isfinite(m) && std::isfinite(c)) {
        upperLines.push_back({m, c, idx, side});
        return true;
      }
      return false;
    }
    const value_type aPos = -fa;
    const value_type m = fb / fa;
    const value_type c = rhs / aPos;
    if (std::isfinite(m) && std::isfinite(c)) {
      lowerLines.push_back({m, c, idx, side});
      return true;
    }
    return false;
  }

  bool addOne(value_type fa, value_type fb, value_type rhs) {
    if (!std::isfinite(rhs)) return rhs > 0.0;
    if (fa == 0.0) {
      if (fb > 0.0) {
        xHi = std::min(xHi, rhs / fb);
        hasXHi = true;
      } else if (fb < 0.0) {
        xLo = std::max(xLo, rhs / fb);
        hasXLo = true;
      } else if (rhs < -detail::kRelativeZero * std::max<value_type>(1.0, std::abs(rhs))) {
        return false;
      }
      return true;
    }
    const int idx = static_cast<int>(ones.size());
    ones.push_back({fa, fb, rhs});
    if (!pushLine(fa, fb, rhs, idx, -1)) bypassOnes.push_back(idx);
    return true;
  }

  bool addPair(value_type fa, value_type fb, value_type rhsHi, bool hasHi, value_type rhsLo,
               bool hasLo) {
    if (hasHi && !std::isfinite(rhsHi)) {
      if (rhsHi < 0.0) return false;
      hasHi = false;
    }
    if (hasLo && !std::isfinite(rhsLo)) {
      if (rhsLo < 0.0) return false;
      hasLo = false;
    }
    if (!hasHi && !hasLo) return true;
    if (fa == 0.0) {
      if (hasHi && !addOne(0.0, fb, rhsHi)) return false;
      if (hasLo && !addOne(0.0, -fb, rhsLo)) return false;
      return true;
    }
    if (hasHi && hasLo) {
      const int idx = static_cast<int>(pairs.size());
      pairs.push_back({fa, fb, rhsHi, rhsLo});
      if (!pushLine(fa, fb, rhsHi, idx, 0)) bypassPairs.push_back({idx, 0});
      if (!pushLine(-fa, -fb, rhsLo, idx, 1)) bypassPairs.push_back({idx, 1});
      return true;
    }
    if (hasHi) return addOne(fa, fb, rhsHi);
    return addOne(-fa, -fb, rhsLo);
  }

  static void buildLowerEnvelope(std::vector<Line2D>& lines, value_type lo, value_type hi,
                                 std::vector<Line2D>& env, std::vector<value_type>& envX) {
    env.clear();
    envX.clear();
    if (lines.empty()) return;
    if (hi <= lo) {
      std::size_t best = 0;
      value_type bestVal = lines[0].m * lo + lines[0].c;
      for (std::size_t i = 1; i < lines.size(); ++i) {
        const value_type v = lines[i].m * lo + lines[i].c;
        if (v < bestVal) {
          bestVal = v;
          best = i;
        }
      }
      env.push_back(lines[best]);
      envX.push_back(-infty);
      return;
    }
    std::sort(lines.begin(), lines.end(), [](const Line2D& a, const Line2D& b) {
      if (a.m != b.m) return a.m > b.m;
      return a.c < b.c;
    });
    const value_type xMid = 0.5 * (lo + hi);
    for (const Line2D& ln : lines) {
      bool handled = false;
      while (!env.empty()) {
        const Line2D& top = env.back();
        const value_type dm = top.m - ln.m;
        if (dm == 0.0) {
          handled = true;
          break;
        }
        const value_type xInt = (ln.c - top.c) / dm;
        if (!std::isfinite(xInt)) {
          if (ln.m * xMid + ln.c < top.m * xMid + top.c) {
            env.pop_back();
            envX.pop_back();
            continue;
          }
          handled = true;
          break;
        }
        if (env.size() >= 2 && xInt <= envX.back()) {
          env.pop_back();
          envX.pop_back();
          continue;
        }
        env.push_back(ln);
        envX.push_back(xInt);
        handled = true;
        break;
      }
      if (!handled) {
        env.push_back(ln);
        envX.push_back(-infty);
      }
    }
  }

  static value_type maxAbsLinSqrt(value_type m, value_type c, value_type a, value_type b) {
    auto eval = [&](value_type x) {
      return std::abs(m * x + c) * std::sqrt(std::max<value_type>(x, 0.0));
    };
    value_type best = std::max(eval(a), eval(b));
    if (m != 0.0) {
      const value_type xStar = -c / (3.0 * m);
      if (xStar > a && xStar < b) best = std::max(best, eval(xStar));
    }
    return best;
  }

  void clearBypass() {
    bypassOnes.clear();
    bypassPairs.clear();
  }

  // Intersect upper (envU) and lower (envV) envelopes on [domLo, domHi] to clip the feasible
  // x-interval and compute tight (xMaxFeas, M0, M1) bounds.
  void intersectEnvelopes(value_type domLo, value_type domHi, value_type& clipLo,
                          value_type& clipHi, Bounds2D& bounds) const {
    std::size_t iu = 0, iv = 0;
    while (iu + 1 < envU.size() && envUX[iu + 1] <= domLo) ++iu;
    while (iv + 1 < envV.size() && envVX[iv + 1] <= domLo) ++iv;
    value_type xCur = domLo;
    bool hasFeas = false;
    value_type xMinF = domHi, xMaxF = domLo, maxUSqrtX = 0.0;
    while (xCur < domHi) {
      const value_type xNU = (iu + 1 < envU.size()) ? envUX[iu + 1] : domHi;
      const value_type xNV = (iv + 1 < envV.size()) ? envVX[iv + 1] : domHi;
      const value_type xNext = std::min({domHi, xNU, xNV});
      if (xNext > xCur) {
        const Line2D& lu = envU[iu];
        const Line2D& lv = envV[iv];
        const value_type u0 = lu.m * xCur + lu.c, u1 = lu.m * xNext + lu.c;
        const value_type v0 = lv.m * xCur + lv.c, v1 = lv.m * xNext + lv.c;
        const value_type g0 = u0 + v0, g1 = u1 + v1;
        const value_type gScale =
            std::max({std::abs(u0), std::abs(u1), std::abs(v0), std::abs(v1), value_type(1.0)});
        const value_type gTol = 1e-9 * gScale;
        value_type fa = 1.0, fb = 0.0;
        if (g0 >= -gTol && g1 >= -gTol) {
          fa = xCur;
          fb = xNext;
        } else if (g0 >= -gTol || g1 >= -gTol) {
          const value_type denom = g0 - g1;
          const value_type xCross =
              (denom != 0.0) ? std::clamp(xCur + (xNext - xCur) * (g0 + gTol) / denom, xCur, xNext)
                             : 0.5 * (xCur + xNext);
          if (g0 >= -gTol) {
            fa = xCur;
            fb = xCross;
          } else {
            fa = xCross;
            fb = xNext;
          }
        }
        if (fb >= fa) {
          hasFeas = true;
          xMinF = std::min(xMinF, fa);
          xMaxF = std::max(xMaxF, fb);
          maxUSqrtX = std::max(maxUSqrtX, maxAbsLinSqrt(lu.m, lu.c, fa, fb));
          maxUSqrtX = std::max(maxUSqrtX, maxAbsLinSqrt(lv.m, lv.c, fa, fb));
        }
      }
      if (xNext >= domHi) break;
      const bool advU = (iu + 1 < envU.size() && xNU <= xNext);
      const bool advV = (iv + 1 < envV.size() && xNV <= xNext);
      if (advU) ++iu;
      if (advV) ++iv;
      if (xNext > xCur)
        xCur = xNext;
      else if (!advU && !advV)
        break;
    }
    if (hasFeas) {
      const value_type padFeas = 1e-6 * std::max<value_type>(1.0, domHi - domLo);
      clipLo = std::max(domLo, xMinF - padFeas);
      clipHi = std::min(domHi, xMaxF + padFeas);
      bounds.xMaxFeas = std::max<value_type>(xMaxF, 0.0);
      bounds.M0 = bounds.xMaxFeas * std::sqrt(bounds.xMaxFeas);
      bounds.M1 = 3.0 * maxUSqrtX;
    }
  }

  static std::array<value_type, 4> combineBasis2nd(value_type fa, value_type fb, value_type xRef,
                                                   const std::array<value_type, 4>& b,
                                                   const std::array<value_type, 4>& db) {
    const value_type cA = 0.5 * fa * xRef;
    const value_type cB = fb * xRef;
    std::array<value_type, 4> a;
    for (int d = 0; d < 4; ++d) {
      const std::size_t ud = static_cast<std::size_t>(d);
      a[ud] = cA * db[ud] + cB * b[ud];
    }
    return a;
  }

  template <class Sink>
  bool pruneAndEmit(Eigen::Index cs, const std::array<value_type, 4>& b,
                    const std::array<value_type, 4>& db, value_type xRef, value_type pos,
                    bool emitX, bool fixedZeroX, Sink& sink, Bounds2D& bounds) {
    const value_type domLo = fixedZeroX ? 0.0 : std::max<value_type>(xLo, 0.0);
    const value_type domHi = fixedZeroX ? 0.0 : xHi;
    buildLowerEnvelope(upperLines, domLo, domHi, envU, envUX);
    buildLowerEnvelope(lowerLines, domLo, domHi, envV, envVX);

    const value_type padBase =
        1e-9 * std::max<value_type>(1.0, std::max<value_type>(domHi - domLo, 0.0));
    value_type clipLo = domLo - padBase;
    value_type clipHi = domHi + padBase;

    bounds.xMaxFeas = std::max<value_type>(domHi, 0.0);
    bounds.M0 =
        std::isfinite(bounds.xMaxFeas) ? bounds.xMaxFeas * std::sqrt(bounds.xMaxFeas) : infty;
    bounds.M1 = infty;

    if (!fixedZeroX && std::isfinite(domHi) && domHi > domLo && !envU.empty() && !envV.empty())
      intersectEnvelopes(domLo, domHi, clipLo, clipHi, bounds);

    pairKeep.assign(pairs.size(), 0);
    oneKeep.assign(ones.size(), 0);
    auto markEnv = [&](const std::vector<Line2D>& env, const std::vector<value_type>& envX) {
      const std::size_t k = env.size();
      for (std::size_t t = 0; t < k; ++t) {
        const value_type segLo = envX[t];
        const value_type segHi = (t + 1 < k) ? envX[t + 1] : infty;
        if (segHi >= clipLo && segLo <= clipHi) {
          const Line2D& ln = env[t];
          if (ln.side < 0)
            oneKeep[static_cast<std::size_t>(ln.idx)] = 1;
          else
            pairKeep[static_cast<std::size_t>(ln.idx)] |= static_cast<uint8_t>(1u << ln.side);
        }
      }
    };
    markEnv(envU, envUX);
    markEnv(envV, envVX);
    for (int idx : bypassOnes) oneKeep[static_cast<std::size_t>(idx)] = 1;
    for (const auto& [idx, side] : bypassPairs)
      pairKeep[static_cast<std::size_t>(idx)] |= static_cast<uint8_t>(1u << side);
    clearBypass();

    for (std::size_t i = 0; i < pairs.size(); ++i) {
      const uint8_t mask = pairKeep[i];
      if (!mask) continue;
      const OrigPair& pr = pairs[i];
      const auto a = combineBasis2nd(pr.fa, pr.fb, xRef, b, db);
      if (!sink.pushLinearPair(cs, a, pr.rhsHi, (mask & 1u) != 0, pr.rhsLo, (mask & 2u) != 0, pos))
        return false;
    }
    for (std::size_t i = 0; i < ones.size(); ++i) {
      if (!oneKeep[i]) continue;
      const OrigOne& o = ones[i];
      const auto a = combineBasis2nd(o.fa, o.fb, xRef, b, db);
      if (!sink.pushLinearRow(cs, a, o.rhs, pos)) return false;
    }
    if (emitX && (hasXHi || hasXLo)) {
      std::array<value_type, 4> a;
      for (int d = 0; d < 4; ++d)
        a[static_cast<std::size_t>(d)] = b[static_cast<std::size_t>(d)] * xRef;
      if (!sink.pushLinearPair(cs, a, xHi, hasXHi && std::isfinite(xHi), -xLo, hasXLo && xLo > 0.0,
                               pos))
        return false;
    }
    return true;
  }
};

}  // namespace timeopt_detail
}  // namespace algorithm
}  // namespace vegam

#endif  // VEGAM_SRC_ALGORITHM_TIMEOPT_PRUNER_HPP
