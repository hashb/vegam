// The public algorithm classes, which forward to their implementation
// (detail::AlgorithmCore and its subclasses).

#include <algorithm>
#include <utility>
#include <vegam/algorithm.hpp>
#include <vegam/algorithm/toppra.hpp>
#include <vegam/algorithm/toppra3.hpp>

#include "algorithm/core.hpp"
#include "algorithm/toppra3_core.hpp"
#include "algorithm/toppra_core.hpp"

namespace vegam {

PathParameterizationAlgorithm::PathParameterizationAlgorithm(
    std::unique_ptr<detail::AlgorithmCore> core)
    : m_core(std::move(core)) {}
PathParameterizationAlgorithm::PathParameterizationAlgorithm(
    PathParameterizationAlgorithm&&) noexcept = default;
PathParameterizationAlgorithm& PathParameterizationAlgorithm::operator=(
    PathParameterizationAlgorithm&&) noexcept = default;
PathParameterizationAlgorithm::~PathParameterizationAlgorithm() = default;

const PlanOptions& PathParameterizationAlgorithm::options() const { return m_core->options(); }
const Vector& PathParameterizationAlgorithm::gridpoints() const { return m_core->gridpoints(); }
const ParameterizationData& PathParameterizationAlgorithm::parameterizationData() const {
  return m_core->parameterizationData();
}
ReturnCode PathParameterizationAlgorithm::computePathParameterization() {
  return m_core->computePathParameterization();
}
ReturnCode PathParameterizationAlgorithm::computeFeasibleSets() {
  return m_core->computeFeasibleSets();
}
ParameterizerPtr PathParameterizationAlgorithm::makeParameterizer() const {
  if (m_core->parameterizationData().status != ReturnCode::OK) return nullptr;
  return m_core->makeParameterizer();
}
ParameterizerPtr PathParameterizationAlgorithm::makeBestAttempt() const {
  const ReturnCode status = m_core->parameterizationData().status;
  if (status != ReturnCode::ERR_LIMITS_NOT_SATISFIED && status != ReturnCode::ERR_TARGET_DURATION)
    return nullptr;
  return m_core->makeParameterizer();
}
const LinearConstraintPtrs& PathParameterizationAlgorithm::constraints() const {
  return m_core->constraints();
}
const GeometricPathPtr& PathParameterizationAlgorithm::path() const { return m_core->path(); }

std::exception_ptr detail::lastException(const PathParameterizationAlgorithm& algorithm) {
  return algorithm.m_core->lastException();
}

namespace algorithm {

namespace {
template <class Core>
std::unique_ptr<detail::AlgorithmCore> makeCore(const GeometricPathPtr& path,
                                                LinearConstraintPtrs constraints,
                                                const PathState& start, const PathState& end,
                                                const PlanOptions& options) {
  auto core = std::make_unique<Core>(path, std::move(constraints));
  core->configureOrRecordError(start, end, options);
  return core;
}

std::unique_ptr<detail::AlgorithmCore> makeToppraCore(const GeometricPathPtr& path,
                                                      LinearConstraintPtrs constraints,
                                                      const PathState& start, const PathState& end,
                                                      const PlanOptions& options) {
  // A spline between moving ends may have to be optimized itself, which only Toppra3Core can.
  // Without third-order constraints it is the same algorithm.
  const bool moving =
      start.velocity != 0 || start.acceleration != 0 || end.velocity != 0 || end.acceleration != 0;
  std::exception_ptr orderError;
  const bool spline = options.output == OutputType::QuinticSpline && moving && [&] {
    try {
      return std::none_of(constraints.begin(), constraints.end(),
                          [](const LinearConstraintPtr& c) { return c && c->order() != 2; });
    } catch (...) {
      orderError = std::current_exception();
      return false;
    }
  }();
  if (orderError) {
    auto core = std::make_unique<ToppraCore>(path, std::move(constraints), true);
    core->recordInitException(orderError);
    core->configureOrRecordError(start, end, options);
    return core;
  }
  if (!spline) return makeCore<ToppraCore>(path, std::move(constraints), start, end, options);
  auto core = std::make_unique<Toppra3Core>(path, std::move(constraints), true);
  core->configureOrRecordError(start, end, options);
  return core;
}
}  // namespace

TOPPRA::TOPPRA(const GeometricPathPtr& path, LinearConstraintPtrs constraints,
               const PlanOptions& options)
    : TOPPRA(path, std::move(constraints), PathState{}, PathState{}, options) {}
TOPPRA::TOPPRA(const GeometricPathPtr& path, LinearConstraintPtrs constraints,
               const PathState& start, const PathState& end, const PlanOptions& options)
    : PathParameterizationAlgorithm(
          makeToppraCore(path, std::move(constraints), start, end, options)) {}

TOPPRA3::TOPPRA3(const GeometricPathPtr& path, LinearConstraintPtrs constraints,
                 const PlanOptions& options)
    : TOPPRA3(path, std::move(constraints), PathState{}, PathState{}, options) {}
TOPPRA3::TOPPRA3(const GeometricPathPtr& path, LinearConstraintPtrs constraints,
                 const PathState& start, const PathState& end, const PlanOptions& options)
    : PathParameterizationAlgorithm(
          makeCore<Toppra3Core>(path, std::move(constraints), start, end, options)) {}

}  // namespace algorithm
}  // namespace vegam
