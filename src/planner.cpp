#include <vegam/planner.hpp>

#include "log_internal.hpp"
#include "planner_internal.hpp"

#include <exception>
#include <memory>
#include <vegam/algorithm/certtopp.hpp>
#include <vegam/algorithm/toppra.hpp>
#include <vegam/algorithm/toppra3.hpp>

namespace vegam {

namespace {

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
    case PlanOptions::Algorithm::CertTOPP:
      return std::make_unique<algorithm::CertTOPP>(path, constraints, options);
  }
  return nullptr;
}

}  // namespace

PlanOptions fastPlanOptions() {
  PlanOptions options;
  options.fast_mode = true;
  options.enforcement.max_iterations = 5;
  options.enforcement.tolerance = 5e-4;
  options.enforcement.grid_refinements = 2;
  options.toppra3.max_iterations = 30;
  options.toppra3.tolerance = 5e-4;
  options.certtopp.max_iterations = 80;
  options.certtopp.tolerance = 5e-4;
  return options;
}

PlanOptions strictPlanOptions() {
  PlanOptions options;
  options.fast_mode = false;
  options.enforcement.max_iterations = 15;
  options.enforcement.tolerance = 1e-4;
  options.enforcement.grid_refinements = 5;
  options.enforcement.samples_per_segment = 32;
  options.toppra3.max_iterations = 80;
  options.toppra3.tolerance = 1e-4;
  options.certtopp.max_iterations = 150;
  options.certtopp.tolerance = 1e-6;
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
    for (const LinearConstraintPtr& c : constraints) {
      if (!c) continue;
      thirdOrder = thirdOrder || (c->order() == 3);
    }

    std::unique_ptr<PathParameterizationAlgorithm> algo =
        makeSolver(path, constraints, options, thirdOrder);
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
