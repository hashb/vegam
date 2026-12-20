#include <vegam/planner.hpp>

#include "log_internal.hpp"
#include "planner_internal.hpp"

#include <exception>
#include <memory>
#include <vegam/algorithm/toppra.hpp>
#include <vegam/algorithm/toppra3.hpp>

namespace vegam {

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
    for (const LinearConstraintPtr& c : constraints)
      thirdOrder = thirdOrder || (c && c->order() == 3);
    std::unique_ptr<PathParameterizationAlgorithm> algo;
    switch (options.algorithm) {
      case PlanOptions::Algorithm::Auto:
        if (thirdOrder)
          algo = std::make_unique<algorithm::TOPPRA3>(path, constraints, options);
        else
          algo = std::make_unique<algorithm::TOPPRA>(path, constraints, options);
        break;
      case PlanOptions::Algorithm::TOPPRA:
        algo = std::make_unique<algorithm::TOPPRA>(path, constraints, options);
        break;
      case PlanOptions::Algorithm::TOPPRA3:
        algo = std::make_unique<algorithm::TOPPRA3>(path, constraints, options);
        break;
    }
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
