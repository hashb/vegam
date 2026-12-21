#include <vegam/planner.hpp>

#include "algorithm/core.hpp"
#include "algorithm/toppra3_core.hpp"
#include "log_internal.hpp"
#include "planner_internal.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <memory>
#include <vector>
#include <vegam/algorithm/toppra.hpp>
#include <vegam/algorithm/toppra3.hpp>
#include <vegam/geometric_path/piecewise_poly_path.hpp>

namespace vegam {

namespace {

constexpr value_type kMicroSegmentRatio = 1e-5;
constexpr int kPositionDependentMinIntervals = 120;
constexpr const char* kMicroSegmentWarning =
    "plan: collapsed near-duplicate waypoint(s) forming a microscopic segment (< 1e-5 of path "
    "length) after third-order solve failed.";

bool hasMicroSegment(const PiecewisePolyPath& pp) {
  const std::vector<value_type>& breaks = pp.breakpoints();
  if (breaks.size() < 3) return false;
  const value_type length = breaks.back() - breaks.front();
  if (!(length > 0) || !std::isfinite(length)) return false;
  const value_type threshold = kMicroSegmentRatio * length;
  for (std::size_t i = 0; i + 1 < breaks.size(); ++i) {
    if (breaks[i + 1] - breaks[i] < threshold) return true;
  }
  return false;
}

PiecewisePolyPathPtr reparameterizeLinear(const PiecewisePolyPath& pp, value_type s0,
                                          value_type s1) {
  const Bound oldI = pp.pathInterval();
  const value_type oldSpan = oldI[1] - oldI[0];
  const value_type newSpan = s1 - s0;
  if (!(oldSpan > 0) || !(newSpan > 0) || !std::isfinite(oldSpan) || !std::isfinite(newSpan)) {
    return nullptr;
  }
  const value_type scale = oldSpan / newSpan;
  const std::size_t nSeg = pp.numSegments();
  Matrices coeffs;
  coeffs.reserve(nSeg);
  for (std::size_t seg = 0; seg < nSeg; ++seg) {
    Matrix c = pp.segmentCoefficients(seg);
    const Eigen::Index deg = c.rows() - 1;
    for (Eigen::Index r = 0; r <= deg; ++r) {
      c.row(r) *= std::pow(scale, static_cast<value_type>(deg - r));
    }
    coeffs.push_back(std::move(c));
  }
  const std::vector<value_type>& oldBreaks = pp.breakpoints();
  std::vector<value_type> newBreaks;
  newBreaks.reserve(oldBreaks.size());
  for (std::size_t i = 0; i < oldBreaks.size(); ++i) {
    newBreaks.push_back(s0 + (oldBreaks[i] - oldI[0]) / scale);
  }
  newBreaks.front() = s0;
  newBreaks.back() = s1;

  const Vector& oldWp = pp.waypointPositions();
  Vector newWp(oldWp.size());
  for (Eigen::Index i = 0; i < oldWp.size(); ++i) {
    const value_type mapped = s0 + (oldWp[i] - oldI[0]) / scale;
    newWp[i] = std::min(s1, std::max(s0, mapped));
  }
  if (newWp.size() >= 2) {
    newWp[0] = s0;
    newWp[newWp.size() - 1] = s1;
  }
  return std::make_shared<PiecewisePolyPath>(coeffs, std::move(newBreaks), std::move(newWp));
}

PiecewisePolyPathPtr cleanMicroSegmentPath(const PiecewisePolyPath& pp) {
  if (!hasMicroSegment(pp)) return nullptr;
  const int deg = pp.degree();
  if (deg != 6 && deg != 3) return nullptr;
  const Vector& wpPos = pp.waypointPositions();
  const Eigen::Index M = wpPos.size();
  if (M < 2) return nullptr;

  const std::vector<value_type>& breaks = pp.breakpoints();
  const value_type s0 = breaks.front();
  const value_type s1 = breaks.back();
  const value_type L = s1 - s0;
  const std::size_t nSeg = pp.numSegments();

  Vectors recovered(static_cast<std::size_t>(M));
  recovered[0] = pp.evalSingle(s0, 0);
  recovered[static_cast<std::size_t>(M - 1)] = pp.evalSingle(s1, 0);
  value_type tolEst = 0;

  for (Eigen::Index k = 1; k + 1 < M; ++k) {
    if (deg == 6) {
      const auto it = std::upper_bound(breaks.begin(), breaks.end(), wpPos[k]);
      std::size_t seg =
          it == breaks.begin() ? 0 : static_cast<std::size_t>((it - breaks.begin()) - 1);
      if (seg >= nSeg) seg = nSeg - 1;
      const auto c = pp.segmentCoefficients(seg);
      if (c.rows() == 7 && c.topRows(5).cwiseAbs().maxCoeff() > 0) {
        const value_type segLen = breaks[seg + 1] - breaks[seg];
        const value_type h = 0.5 * segLen;
        Vector corner = c.row(6).transpose() + h * c.row(5).transpose();
        if (segLen >= kMicroSegmentRatio * L) {
          const value_type dev = (pp.evalSingle(breaks[seg] + h, 0) - corner).cwiseAbs().maxCoeff();
          tolEst = std::max(tolEst, dev);
        }
        recovered[static_cast<std::size_t>(k)] = std::move(corner);
      } else {
        recovered[static_cast<std::size_t>(k)] = pp.evalSingle(wpPos[k], 0);
      }
    } else {
      recovered[static_cast<std::size_t>(k)] = pp.evalSingle(wpPos[k], 0);
    }
  }

  value_type polyLen = 0;
  for (std::size_t i = 0; i + 1 < recovered.size(); ++i) {
    polyLen += (recovered[i + 1] - recovered[i]).norm();
  }
  const value_type dupTol = std::max<value_type>(1e-6 * std::max<value_type>(1.0, polyLen), 1e-6);
  Vectors cleaned = removeDuplicateWaypoints(recovered, dupTol);
  if (cleaned.size() >= recovered.size()) return nullptr;
  if (cleaned.size() == 1) cleaned.push_back(cleaned[0]);

  PiecewisePolyPathPtr rebuilt;
  if (deg == 6) {
    const value_type tol =
        tolEst > 1e-9 ? tolEst
                      : std::min<value_type>(1e-2, 0.1 * std::max<value_type>(polyLen, 1e-6));
    rebuilt = PiecewisePolyPath::blendedWaypoints(cleaned, tol);
  } else {
    rebuilt = PiecewisePolyPath::cubicSpline(cleaned, Vector(),
                                             {BoundaryCond::Clamped, BoundaryCond::Clamped});
  }
  if (!rebuilt) return nullptr;
  const Bound rb = rebuilt->pathInterval();
  if (rb[1] > rb[0]) {
    PiecewisePolyPathPtr mapped = reparameterizeLinear(*rebuilt, s0, s1);
    if (mapped) return mapped;
  }
  return rebuilt;
}

std::unique_ptr<PathParameterizationAlgorithm> makeSolver(const GeometricPathPtr& path,
                                                          const LinearConstraintPtrs& constraints,
                                                          const PlanOptions& options,
                                                          bool useThirdOrder) {
  switch (options.algorithm) {
    case PlanOptions::Algorithm::Auto:
      if (useThirdOrder) return std::make_unique<algorithm::TOPPRA3>(path, constraints, options);
      return std::make_unique<algorithm::TOPPRA>(path, constraints, options);
    case PlanOptions::Algorithm::TOPPRA:
      return std::make_unique<algorithm::TOPPRA>(path, constraints, options);
    case PlanOptions::Algorithm::TOPPRA3:
      return std::make_unique<algorithm::TOPPRA3>(path, constraints, options);
  }
  return nullptr;
}

void applyPositionDependentGrid(const GeometricPathPtr& path, PlanOptions& options,
                                bool positionDependent, bool thirdOrder) {
  if (options.gridpoints.size() != 0 || options.intervals != 0 || !positionDependent || !path ||
      path->dof() <= 0) {
    return;
  }
  try {
    const Bound I = path->pathInterval();
    if (!(I[1] > I[0]) || !std::isfinite(I[0]) || !std::isfinite(I[1])) return;
    const bool useThirdOrder = options.algorithm == PlanOptions::Algorithm::TOPPRA3 ||
                               (options.algorithm == PlanOptions::Algorithm::Auto && thirdOrder);
    if (useThirdOrder) {
      options.gridpoints =
          algorithm::Toppra3Core::proposeGridpoints(*path, 15, kPositionDependentMinIntervals);
    } else {
      options.gridpoints =
          detail::AlgorithmCore::proposeGridpoints(*path, 1e-4, kPositionDependentMinIntervals);
    }
  } catch (...) {
    options.gridpoints.resize(0);
  }
}

}  // namespace

PlanOptions defaultPlanOptions() {
  PlanOptions options;
  options.enforcement.max_iterations = 5;
  options.enforcement.tolerance = 5e-4;
  options.enforcement.grid_refinements = 2;
  options.toppra3.max_iterations = 30;
  options.toppra3.tolerance = 5e-4;
  return options;
}

PlanResult plan(const GeometricPathPtr& path, const LinearConstraintPtrs& constraints,
                const PlanOptions& options) {
  std::exception_ptr cause;
  return detail::planWithCause(path, constraints, options, cause);
}

PlanResult detail::planWithCause(const GeometricPathPtr& path,
                                 const LinearConstraintPtrs& constraints,
                                 const PlanOptions& options, std::exception_ptr& cause) {
  cause = nullptr;
  PlanResult result;
  auto fail = [&](ReturnCode status, const char* message) {
    cause = std::current_exception();
    result.trajectory = nullptr;
    result.data = ParameterizationData();
    result.data.status = status;
    result.data.message = message;
    VEGAM_LOG_WARN("plan: " << toString(status) << ": " << message);
  };
  try {
    bool thirdOrder = false;
    bool positionDependent = false;
    for (const LinearConstraintPtr& c : constraints) {
      if (!c) continue;
      thirdOrder = thirdOrder || (c->order() == 3);
      positionDependent = positionDependent || c->isPositionDependent();
    }
    PlanOptions effectiveOptions = options;
    applyPositionDependentGrid(path, effectiveOptions, positionDependent, thirdOrder);

    std::unique_ptr<PathParameterizationAlgorithm> algo =
        makeSolver(path, constraints, effectiveOptions, thirdOrder);
    if (!algo) {
      fail(ReturnCode::ERR_INVALID_INPUT, "Unknown planning algorithm.");
      return result;
    }
    algo->computePathParameterization();
    cause = detail::lastException(*algo);
    result.data = algo->parameterizationData();
    result.trajectory = algo->makeParameterizer();

    if (result.data.status == ReturnCode::ERR_FAIL_JERK_REFINEMENT ||
        result.data.status == ReturnCode::ERR_FAIL_FORWARD_PASS) {
      if (const auto* pp = dynamic_cast<const PiecewisePolyPath*>(path.get());
          pp && hasMicroSegment(*pp)) {
        PiecewisePolyPathPtr cleanedPath;
        try {
          cleanedPath = cleanMicroSegmentPath(*pp);
        } catch (...) {
          cleanedPath = nullptr;
        }
        if (cleanedPath) {
          PlanOptions retryOptions = options;
          applyPositionDependentGrid(cleanedPath, retryOptions, positionDependent, thirdOrder);
          std::unique_ptr<PathParameterizationAlgorithm> retryAlgo =
              makeSolver(cleanedPath, constraints, retryOptions, thirdOrder);
          if (retryAlgo) {
            retryAlgo->computePathParameterization();
            if (retryAlgo->parameterizationData().status == ReturnCode::OK) {
              cause = nullptr;
              result.data = retryAlgo->parameterizationData();
              result.trajectory = retryAlgo->makeParameterizer();
              result.data.warnings.push_back(kMicroSegmentWarning);
              if (!result.data.message.empty() && result.data.message.back() != '\n')
                result.data.message.push_back('\n');
              result.data.message += kMicroSegmentWarning;
              result.data.message.push_back('\n');
              VEGAM_LOG_WARN(kMicroSegmentWarning);
            }
          }
        }
      }
    }
  } catch (const std::exception& e) {
    // Not expected: the solvers report errors as status codes.
    fail(ReturnCode::ERR_UNKNOWN, e.what());
  } catch (...) {
    fail(ReturnCode::ERR_UNKNOWN, "plan: unknown exception.");
  }
  return result;
}

}  // namespace vegam
