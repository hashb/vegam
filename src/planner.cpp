#include <vegam/planner.hpp>

#include "algorithm/zuegig_internal.hpp"
#include "constraint/raw_params.hpp"
#include "exact_type.hpp"
#include "log_internal.hpp"
#include "planner_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vegam/algorithm/toppra.hpp>
#include <vegam/algorithm/toppra3.hpp>
#include <vegam/constraint/joint_acceleration.hpp>
#include <vegam/constraint/joint_jerk.hpp>
#include <vegam/constraint/joint_velocity.hpp>

namespace vegam {

namespace {

std::unique_ptr<PathParameterizationAlgorithm> makeSolver(
    const GeometricPathPtr& path, const LinearConstraintPtrs& constraints, const PathState& start,
    const PathState& end, const PlanOptions& options, bool useThirdOrder) {
  switch (options.algorithm) {
    case PlanOptions::Algorithm::Auto:
      if (useThirdOrder)
        return std::make_unique<algorithm::TOPPRA3>(path, constraints, start, end, options);
      return std::make_unique<algorithm::TOPPRA>(path, constraints, start, end, options);
    case PlanOptions::Algorithm::TOPPRA:
      return std::make_unique<algorithm::TOPPRA>(path, constraints, start, end, options);
    case PlanOptions::Algorithm::TOPPRA3:
      return std::make_unique<algorithm::TOPPRA3>(path, constraints, start, end, options);
  }
  return nullptr;
}

value_type lerpScale(value_type x, value_type s0, value_type s1, value_type v0, value_type v1) {
  if (s1 <= s0 || v0 == v1) return v1;
  const value_type ds = s1 - s0;
  const value_type w =
      std::isfinite(ds) ? (x - s0) / ds : (0.5 * x - 0.5 * s0) / (0.5 * s1 - 0.5 * s0);
  return (1 - w) * v0 + w * v1;
}

value_type piecewiseLinearRightLimit(const value_type* kp, const value_type* kv, Eigen::Index nk,
                                     value_type x, value_type tol) {
  if (x >= kp[nk - 1] - tol) return kv[nk - 1];
  const Eigen::Index hi = static_cast<Eigen::Index>(std::upper_bound(kp, kp + nk, x + tol) - kp);
  if (hi == 0) return kv[0];
  const Eigen::Index lo = hi - 1;
  if (std::abs(kp[lo] - x) <= tol) return kv[lo];
  return lerpScale(x, kp[lo], kp[hi], kv[lo], kv[hi]);
}

value_type piecewiseLinearLeftLimit(const value_type* kp, const value_type* kv, Eigen::Index nk,
                                    value_type x, value_type tol) {
  if (x <= kp[0] + tol) return kv[0];
  const Eigen::Index hi = static_cast<Eigen::Index>(std::lower_bound(kp, kp + nk, x - tol) - kp);
  if (hi == nk) return kv[nk - 1];
  if (std::abs(kp[hi] - x) <= tol) return kv[hi];
  return lerpScale(x, kp[hi - 1], kp[hi], kv[hi - 1], kv[hi]);
}

value_type minScaleOnSegment(const Vector& positions, const Vector& factors, value_type s_lo,
                             value_type s_hi) {
  const value_type* kp = positions.data();
  const value_type* kv = factors.data();
  const Eigen::Index nk = positions.size();
  const value_type tol = 1e-12 * std::max(value_type(1), s_hi - s_lo);
  value_type min_val = std::min(piecewiseLinearRightLimit(kp, kv, nk, s_lo, tol),
                                piecewiseLinearLeftLimit(kp, kv, nk, s_hi, tol));
  for (Eigen::Index i = 0; i < nk; ++i) {
    if (kp[i] > s_lo + tol && kp[i] < s_hi - tol) min_val = std::min(min_val, kv[i]);
  }
  return min_val;
}

// Rounding error between a waypoint and the position of a state that count as the same, relative to
// the position but at least to 1
constexpr value_type kSamePositionTolerance = 1e-9;

PlanResult solveWaypoints(const Vectors& waypoints, const LinearConstraintPtrs& constraints,
                          const JointState& start, const JointState& end,
                          const ZuegigOptions& options, std::exception_ptr& cause);

void verifyWaypointsTrajectory(const Parameterizer& traj, const LinearConstraintPtrs& constraints,
                               std::size_t numSegments, bool movingEnds,
                               ParameterizationData& data) {
  const Eigen::Index dof = traj.dof();
  const value_type T = traj.duration();
  const bool anyPosDep =
      std::any_of(constraints.begin(), constraints.end(),
                  [](const LinearConstraintPtr& c) { return c && c->isPositionDependent(); });
  std::vector<value_type> sampleT, sampleS;
  if (data.stationary || !(T > 0)) {
    sampleT.push_back(0);
    sampleS.push_back(0);
    if (anyPosDep) {
      for (std::size_t k = 0; k < numSegments; ++k) {
        sampleT.push_back(0);
        sampleS.push_back((static_cast<value_type>(k) + value_type(0.5)) /
                          static_cast<value_type>(numSegments));
      }
    }
  } else {
    const Vector wpT = traj.waypointTimes();
    const Vector& knots = traj.times();
    const value_type knotTol = value_type(1e-12) * std::max(value_type(1), T);
    const bool useWp = static_cast<std::size_t>(wpT.size()) == numSegments + 1;
    const value_type targetSegSamples =
        anyPosDep ? std::max<value_type>(16, value_type(400) / static_cast<value_type>(numSegments))
                  : value_type(0);
    auto appendSubInterval = [&](value_type a, value_type b, std::size_t k, value_type segStart,
                                 value_type segDt) {
      const value_type dt = b - a;
      if (!(dt > knotTol)) return;
      int steps = 4;
      if (anyPosDep) {
        const value_type needed = std::ceil(targetSegSamples * (dt / segDt));
        steps = std::clamp(static_cast<int>(needed), 4, 64);
      }
      const value_type eps = value_type(1e-9) * dt;
      const value_type t0 =
          (a <= knotTol) ? value_type(0) : std::max(a + eps, std::nextafter(a, b));
      const value_type t1 = (b >= T - knotTol) ? T : std::min(b - eps, std::nextafter(b, a));
      if (!(t1 >= t0)) return;
      for (int i = 0; i <= steps; ++i) {
        const value_type frac = static_cast<value_type>(i) / static_cast<value_type>(steps);
        const value_type t = (i == steps) ? t1 : std::clamp(t0 + frac * (t1 - t0), t0, t1);
        const value_type u =
            std::clamp((t - segStart) / segDt, value_type(1e-9), value_type(1) - value_type(1e-9));
        const value_type s =
            useWp ? (static_cast<value_type>(k) + u) / static_cast<value_type>(numSegments) : u;
        sampleT.push_back(t);
        sampleS.push_back(s);
      }
    };
    if (useWp) {
      Eigen::Index ki = 0;
      for (std::size_t k = 0; k < numSegments; ++k) {
        const value_type segStart = wpT[static_cast<Eigen::Index>(k)];
        const value_type segEnd = wpT[static_cast<Eigen::Index>(k + 1)];
        const value_type segDt = segEnd - segStart;
        if (!(segDt > knotTol)) continue;
        while (ki < knots.size() && knots[ki] <= segStart + knotTol) ++ki;
        value_type cur = segStart;
        while (ki < knots.size() && knots[ki] < segEnd - knotTol) {
          appendSubInterval(cur, knots[ki], k, segStart, segDt);
          cur = knots[ki];
          ++ki;
        }
        appendSubInterval(cur, segEnd, k, segStart, segDt);
      }
    } else {
      for (Eigen::Index k = 0; k + 1 < knots.size(); ++k)
        appendSubInterval(knots[k], knots[k + 1], 0, 0, T);
    }
    if (sampleT.empty()) {
      sampleT.push_back(0);
      sampleS.push_back(0);
    }
  }

  const Eigen::Index M = static_cast<Eigen::Index>(sampleT.size());
  const Vector tVec = Eigen::Map<const Vector>(sampleT.data(), M);
  const Vector sVec = Eigen::Map<const Vector>(sampleS.data(), M);
  Matrix Q(dof, M), Qd(dof, M), Qdd(dof, M), Qddd(dof, M);
  traj.evalDerivatives(tVec, Q, Qd, Qdd, Qddd);

  Matrix ratios;
  bool anyRatio = false, sawNaN = false;
  value_type maxRatio = 0, startMax = 0, endMax = 0, interiorMax = 0;
  int limitingConstraint = -1;
  value_type limitingPosition = 0;
  for (std::size_t i = 0; i < constraints.size(); ++i) {
    constraints[i]->limitRatios(sVec, Q, Qd, Qdd, Qddd, ratios);
    if (ratios.cols() != M || ratios.rows() == 0) continue;
    for (Eigen::Index c = 0; c < M; ++c) {
      for (Eigen::Index r = 0; r < ratios.rows(); ++r) {
        const value_type val = ratios(r, c);
        if (std::isnan(val)) {
          sawNaN = true;
          maxRatio = val;
          limitingConstraint = static_cast<int>(i);
          limitingPosition = sVec[c];
          anyRatio = true;
          break;
        }
        if (val < 0) continue;
        anyRatio = true;
        if (c == 0 && val > startMax) startMax = val;
        if (c == M - 1 && val > endMax) endMax = val;
        if (c > 0 && c < M - 1 && val > interiorMax) interiorMax = val;
        if (limitingConstraint < 0 || val > maxRatio) {
          maxRatio = val;
          limitingConstraint = static_cast<int>(i);
          limitingPosition = sVec[c];
        }
      }
      if (sawNaN) break;
    }
    if (sawNaN) break;
  }

  if (!anyRatio) {
    data.limits_satisfied = true;
    return;
  }
  data.max_limit_ratio = maxRatio;
  data.limiting_constraint = limitingConstraint;
  data.limiting_position = limitingPosition;
  if (movingEnds) {
    value_type endExcess = 0;
    if (std::isfinite(startMax) && std::isfinite(endMax)) {
      endExcess =
          std::clamp(std::max(startMax, endMax) - value_type(1), value_type(0), value_type(1e-3));
    }
    data.limits_satisfied =
        !sawNaN && std::isfinite(maxRatio) && interiorMax <= value_type(1) + value_type(5e-4) &&
        std::max(startMax, endMax) <= value_type(1) + value_type(5e-4) + endExcess;
  } else {
    data.limits_satisfied =
        !sawNaN && std::isfinite(maxRatio) && maxRatio <= value_type(1) + value_type(5e-4);
  }
  if (!data.limits_satisfied) {
    data.warnings.push_back(
        "planWaypoints: verified trajectory exceeds constraint limits (max_limit_ratio=" +
        std::to_string(maxRatio) + ").");
  }
}

}  // namespace

PlanOptions fastPlanOptions() { return PlanOptions{}; }

PlanOptions strictPlanOptions() {
  PlanOptions options;
  options.fast_mode = false;
  options.enforcement.max_iterations = 15;
  options.enforcement.tolerance = 1e-4;
  options.enforcement.grid_refinements = 5;
  options.enforcement.samples_per_segment = 32;
  options.toppra3.max_iterations = 80;
  options.toppra3.tolerance = 1e-4;
  return options;
}

PlanResult plan(const GeometricPathPtr& path, const LinearConstraintPtrs& constraints,
                const PlanOptions& options) {
  return plan(path, constraints, PathState{}, PathState{}, options);
}

PlanResult plan(const GeometricPathPtr& path, const LinearConstraintPtrs& constraints,
                const PathState& start, const PathState& end, const PlanOptions& options) {
  std::exception_ptr cause;
  return detail::planWithCause(path, constraints, start, end, options, cause);
}

PlanResult detail::planWithCause(const GeometricPathPtr& path,
                                 const LinearConstraintPtrs& constraints, const PathState& start,
                                 const PathState& end, const PlanOptions& options,
                                 std::exception_ptr& cause) {
  cause = nullptr;
  PlanResult result;
  auto fail = [&](ReturnCode status, const char* message) {
    cause = std::current_exception();
    result.trajectory = nullptr;
    result.best_attempt = nullptr;
    result.data = ParameterizationData();
    result.data.status = status;
    result.data.message = message;
    VEGAM_LOG_WARN("plan: " << toString(status) << ": " << message);
  };
  try {
    bool thirdOrder = false;
    for (const LinearConstraintPtr& c : constraints) {
      if (!c) continue;
      thirdOrder = thirdOrder || (c->order() > 2);
    }

    std::unique_ptr<PathParameterizationAlgorithm> algo =
        makeSolver(path, constraints, start, end, options, thirdOrder);
    if (!algo) {
      fail(ReturnCode::ERR_INVALID_INPUT, "Unknown planning algorithm.");
      return result;
    }
    algo->computePathParameterization();
    cause = detail::lastException(*algo);
    result.data = algo->parameterizationData();
    result.trajectory = algo->makeParameterizer();
    result.best_attempt = algo->makeBestAttempt();
  } catch (const std::exception& e) {
    // Not expected: the solvers report errors as status codes.
    fail(ReturnCode::ERR_UNKNOWN, e.what());
  } catch (...) {
    fail(ReturnCode::ERR_UNKNOWN, "plan: unknown exception.");
  }
  return result;
}

PlanResult planWaypoints(const Vectors& waypoints, const LinearConstraintPtrs& constraints,
                         const ZuegigOptions& options) {
  return planWaypoints(waypoints, constraints, JointState{}, JointState{}, options);
}

PlanResult planWaypoints(const Vectors& waypoints, const LinearConstraintPtrs& constraints,
                         const JointState& start, const JointState& end,
                         const ZuegigOptions& options) {
  std::exception_ptr cause;
  return detail::planWaypointsWithCause(waypoints, constraints, start, end, options, cause);
}

PlanResult detail::planWaypointsWithCause(const Vectors& waypoints,
                                          const LinearConstraintPtrs& constraints,
                                          const JointState& start, const JointState& end,
                                          const ZuegigOptions& options, std::exception_ptr& cause) {
  if (start.position.size() == 0 && end.position.size() == 0)
    return solveWaypoints(waypoints, constraints, start, end, options, cause);
  // A waypoint at the position of a state is the same one. Rounding errors would otherwise
  // leave a very short segment, which a moving joint passes in almost no time.
  const auto same = [&](const Vector& q, const Vector& position) {
    if (q.size() != position.size()) return false;
    const value_type tol = std::min(options.duplicate_tolerance, options.max_path_deviation);
    return ((q - position).array().abs() <=
            (kSamePositionTolerance * position.array().abs().max(1)).max(tol))
        .all();
  };
  Vectors all = waypoints;
  if (start.position.size() > 0) {
    const bool replace = !all.empty() && same(all.front(), start.position);
    if (replace) all.front() = start.position;
    // Two equal positions remain two poses
    if (!replace || (all.size() == 1 && end.position.size() == 0))
      all.insert(all.begin(), start.position);
  }
  if (end.position.size() > 0) {
    const bool replace = !all.empty() && same(all.back(), end.position);
    if (replace && (all.size() > 1 || start.position.size() == 0)) all.back() = end.position;
    if (!replace || all.size() == 1) all.push_back(end.position);
  }
  return solveWaypoints(all, constraints, start, end, options, cause);
}

namespace {

PlanResult solveWaypoints(const Vectors& waypoints, const LinearConstraintPtrs& constraints,
                          const JointState& start, const JointState& end,
                          const ZuegigOptions& options, std::exception_ptr& cause) {
  cause = nullptr;
  const auto start_time = std::chrono::steady_clock::now();
  auto elapsed = [&]() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();
  };

  PlanResult result;
  auto fail = [&](ReturnCode status, const std::string& message) {
    cause = std::current_exception();
    result.trajectory = nullptr;
    result.best_attempt = nullptr;
    result.data = ParameterizationData();
    result.data.status = status;
    result.data.message = message;
    result.data.compute_time = elapsed();
    VEGAM_LOG_WARN("planWaypoints: " << toString(status) << ": " << message);
  };

  if (waypoints.size() < 2 || waypoints.front().size() == 0) {
    fail(ReturnCode::ERR_INVALID_INPUT, "planWaypoints requires at least two nonempty poses.");
    return result;
  }
  // Before the sizes of the constraints, which would blame those
  const Vector& start_ref =
      (end.position.size() > 0 && waypoints.size() > 2) ? waypoints[1] : waypoints.back();
  const Vector& end_ref =
      (start.position.size() > 0 && waypoints.size() > 2) ? waypoints[1] : waypoints.front();
  for (const auto& [name, position, other] : {std::tuple("start", &start.position, &start_ref),
                                              std::tuple("end", &end.position, &end_ref)})
    if (position->size() > 0 && position->size() != other->size()) {
      fail(ReturnCode::ERR_INVALID_INPUT, "The position of the " + std::string(name) +
                                              " state has " + std::to_string(position->size()) +
                                              " values, but the waypoints have " +
                                              std::to_string(other->size()) + ".");
      return result;
    }
  const Eigen::Index dof = waypoints.front().size();
  const std::size_t S = waypoints.size() - 1;

  bool has_v = false, has_a = false, has_j = false;
  Vectors v_min(S), v_max(S), a_min(S), a_max(S), j_lo(S), j_hi(S);
  Vector seg_lo(dof), seg_hi(dof), tmp_lo(dof), tmp_hi(dof);
  constexpr value_type kSampleFractions[9] = {1e-9,  0.125, 0.25,  0.375,     0.5,
                                              0.625, 0.75,  0.875, 1.0 - 1e-9};

  auto merge = [&](bool seen, Vectors& lo, Vectors& hi, std::size_t k, const Vector& c_lo,
                   const Vector& c_hi) {
    if (!seen) {
      lo[k] = c_lo;
      hi[k] = c_hi;
    } else {
      lo[k] = lo[k].cwiseMax(c_lo);
      hi[k] = hi[k].cwiseMin(c_hi);
    }
  };

  auto intersect = [&](const constraint::ComponentwiseConstraint& cc, const char* name, bool& seen,
                       Vectors& lo, Vectors& hi) -> bool {
    if (cc.count() != dof) {
      fail(ReturnCode::ERR_INVALID_INPUT, std::string(name) +
                                              " constraint size does not match waypoint dof (" +
                                              std::to_string(dof) + ").");
      return false;
    }
    if (!cc.isPositionDependent()) {
      const auto c_lo = cc.lowerLimit();
      const auto c_hi = cc.upperLimit();
      if (!c_lo || !c_hi) {
        fail(ReturnCode::ERR_INVALID_INPUT,
             std::string("planWaypoints requires valid ") + name + " bounds.");
        return false;
      }
      for (std::size_t k = 0; k < S; ++k) merge(seen, lo, hi, k, *c_lo, *c_hi);
    } else if (detail::ConstraintAccess::hasScalePoints(cc)) {
      for (std::size_t k = 0; k < S; ++k) {
        const value_type s_lo = static_cast<value_type>(k) / static_cast<value_type>(S);
        const value_type s_hi = static_cast<value_type>(k + 1) / static_cast<value_type>(S);
        const value_type scale =
            minScaleOnSegment(detail::ConstraintAccess::scalePositions(cc),
                              detail::ConstraintAccess::scaleFactors(cc), s_lo, s_hi);
        detail::ConstraintAccess::writeScaledBounds(cc, scale, seg_lo, seg_hi);
        merge(seen, lo, hi, k, seg_lo, seg_hi);
      }
    } else {
      for (std::size_t k = 0; k < S; ++k) {
        const value_type s_lo = static_cast<value_type>(k) / static_cast<value_type>(S);
        const value_type s_hi = static_cast<value_type>(k + 1) / static_cast<value_type>(S);
        for (int i = 0; i < 9; ++i) {
          const value_type s = s_lo + kSampleFractions[i] * (s_hi - s_lo);
          cc.limitsInto(s, tmp_lo, tmp_hi);
          if (i == 0) {
            seg_lo = tmp_lo;
            seg_hi = tmp_hi;
          } else {
            seg_lo = seg_lo.cwiseMax(tmp_lo);
            seg_hi = seg_hi.cwiseMin(tmp_hi);
          }
        }
        merge(seen, lo, hi, k, seg_lo, seg_hi);
      }
    }
    seen = true;
    return true;
  };

  try {
    for (const LinearConstraintPtr& c : constraints) {
      if (!c) {
        fail(ReturnCode::ERR_INVALID_INPUT, "planWaypoints received a null constraint.");
        return result;
      }
      // Exact types: a subclass could override its limits, which are read from the base here.
      if (const auto* vel = detail::exactCast<constraint::JointVelocity>(*c)) {
        if (!intersect(*vel, "JointVelocity", has_v, v_min, v_max)) return result;
      } else if (const auto* acc = detail::exactCast<constraint::JointAcceleration>(*c)) {
        if (!intersect(*acc, "JointAcceleration", has_a, a_min, a_max)) return result;
      } else if (const auto* jrk = detail::exactCast<constraint::JointJerk>(*c)) {
        if (!intersect(*jrk, "JointJerk", has_j, j_lo, j_hi)) return result;
      } else {
        fail(ReturnCode::ERR_INVALID_INPUT,
             "planWaypoints only supports JointVelocity, JointAcceleration, and JointJerk "
             "constraints, and no subclasses of them.");
        return result;
      }
    }
  } catch (const std::invalid_argument& e) {
    cause = std::current_exception();
    fail(ReturnCode::ERR_INVALID_INPUT, e.what());
    return result;
  } catch (const std::exception& e) {
    cause = std::current_exception();
    fail(ReturnCode::ERR_UNKNOWN, e.what());
    return result;
  } catch (...) {
    cause = std::current_exception();
    fail(ReturnCode::ERR_UNKNOWN, "planWaypoints: unknown exception.");
    return result;
  }

  if (!has_v) {
    fail(ReturnCode::ERR_INVALID_INPUT, "planWaypoints requires a JointVelocity constraint.");
    return result;
  }
  if (!has_a) {
    fail(ReturnCode::ERR_INVALID_INPUT, "planWaypoints requires a JointAcceleration constraint.");
    return result;
  }
  if (!has_j) {
    fail(ReturnCode::ERR_INVALID_INPUT, "planWaypoints requires a JointJerk constraint.");
    return result;
  }

  for (std::size_t k = 0; k < S; ++k) {
    if (!v_min[k].allFinite() || !v_max[k].allFinite() || v_min[k].maxCoeff() >= 0 ||
        v_max[k].minCoeff() <= 0) {
      fail(ReturnCode::ERR_INVALID_INPUT,
           "planWaypoints requires finite JointVelocity bounds with lower < 0 < upper.");
      return result;
    }
    if (!a_min[k].allFinite() || !a_max[k].allFinite() || a_min[k].maxCoeff() >= 0 ||
        a_max[k].minCoeff() <= 0) {
      fail(ReturnCode::ERR_INVALID_INPUT,
           "planWaypoints requires finite JointAcceleration bounds with lower < 0 < upper.");
      return result;
    }
    if (!j_lo[k].allFinite() || !j_hi[k].allFinite() || j_lo[k].maxCoeff() >= 0 ||
        j_hi[k].minCoeff() <= 0) {
      fail(ReturnCode::ERR_INVALID_INPUT,
           "planWaypoints requires finite JointJerk bounds with lower < 0 < upper.");
      return result;
    }
    for (Eigen::Index d = 0; d < dof; ++d) {
      if (std::abs(j_lo[k][d] + j_hi[k][d]) > 1e-12 * std::max(1.0, j_hi[k][d])) {
        fail(ReturnCode::ERR_INVALID_INPUT,
             "planWaypoints requires symmetric JointJerk bounds (lower == -upper).");
        return result;
      }
    }
  }

  try {
    result = detail::solveZuegig(waypoints, v_min, v_max, a_min, a_max, j_hi, start, end, options);
  } catch (const std::invalid_argument& e) {
    fail(ReturnCode::ERR_INVALID_INPUT, e.what());
    return result;
  } catch (const std::runtime_error& e) {
    fail(ReturnCode::ERR_FAIL_FEASIBLE, e.what());
    return result;
  } catch (const std::exception& e) {
    fail(ReturnCode::ERR_UNKNOWN, e.what());
    return result;
  } catch (...) {
    fail(ReturnCode::ERR_UNKNOWN, "planWaypoints: unknown exception.");
    return result;
  }

  try {
    const ParameterizerPtr& verifyTraj =
        result.trajectory ? result.trajectory : result.best_attempt;
    if (verifyTraj) {
      auto hasNonZero = [](const Vector& v) { return v.size() > 0 && (v.array() != 0).any(); };
      const bool movingEnds = hasNonZero(start.velocity) || hasNonZero(start.acceleration) ||
                              hasNonZero(end.velocity) || hasNonZero(end.acceleration);
      verifyWaypointsTrajectory(*verifyTraj, constraints, S, movingEnds, result.data);
    }
  } catch (const std::invalid_argument& e) {
    fail(ReturnCode::ERR_INVALID_INPUT, e.what());
    return result;
  } catch (const std::exception& e) {
    fail(ReturnCode::ERR_UNKNOWN, e.what());
    return result;
  } catch (...) {
    fail(ReturnCode::ERR_UNKNOWN, "planWaypoints: unknown exception.");
    return result;
  }
  result.data.compute_time = elapsed();
  if (!result.ok())
    VEGAM_LOG_WARN("planWaypoints: " << toString(result.status()) << ": " << result.data.message);
  return result;
}

}  // namespace

}  // namespace vegam
