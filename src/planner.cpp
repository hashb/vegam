#include <vegam/planner.hpp>

#include "algorithm/core.hpp"
#include "algorithm/toppra3_core.hpp"
#include "log_internal.hpp"
#include "planner_internal.hpp"

#include <cmath>
#include <exception>
#include <memory>
#include <stdexcept>
#include <vegam/algorithm/toppra.hpp>
#include <vegam/algorithm/toppra3.hpp>

namespace vegam {

namespace {

constexpr int kPositionDependentMinIntervals = 100;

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
      const int perSeg = options.toppra3.tolerance >= 5e-4 ? 10 : 15;
      options.gridpoints =
          algorithm::Toppra3Core::proposeGridpoints(*path, perSeg, kPositionDependentMinIntervals);
    } else {
      options.gridpoints =
          detail::AlgorithmCore::proposeGridpoints(*path, 1e-4, kPositionDependentMinIntervals + 1);
    }
  } catch (const std::invalid_argument&) {
    options.gridpoints.resize(0);
  }
}

}  // namespace

PlanOptions fastPlanOptions() {
  PlanOptions options;
  options.enforcement.max_iterations = 5;
  options.enforcement.tolerance = 5e-4;
  options.enforcement.grid_refinements = 2;
  options.toppra3.max_iterations = 30;
  options.toppra3.tolerance = 5e-4;
  return options;
}

PlanOptions strictPlanOptions() {
  PlanOptions options;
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
  } catch (const std::exception& e) {
    // Not expected: the solvers report errors as status codes.
    fail(ReturnCode::ERR_UNKNOWN, e.what());
  } catch (...) {
    fail(ReturnCode::ERR_UNKNOWN, "plan: unknown exception.");
  }
  return result;
}

}  // namespace vegam
