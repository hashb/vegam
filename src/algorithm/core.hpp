// Ideas from intrinsic-core (https://github.com/intrinsic-ai/intrinsic-core):
// per-stage constraint rows in pre-allocated buffers and iterative limit enforcement.
// No code from intrinsic-core is included.

#ifndef VEGAM_SRC_ALGORITHM_CORE_HPP
#define VEGAM_SRC_ALGORITHM_CORE_HPP

#include <algorithm>
#include <array>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <vegam/algorithm.hpp>

#include "constraint/path_derivative_cache.hpp"

namespace vegam {

namespace solver {
class LP2D;
using RowsX3 = Eigen::Matrix<value_type, Eigen::Dynamic, 3, Eigen::RowMajor>;
}  // namespace solver

namespace detail {
class LimitSteps;
class OutputSamples;
class ToolCurve;
class ToolCurves;
class TorqueCurve;

inline value_type weightedQuantileSorted(const std::vector<std::pair<value_type, value_type>>& vw,
                                         value_type total, value_type quantile) {
  const value_type target = quantile * total;
  value_type acc = 0;
  for (const auto& [v, w] : vw) {
    acc += w;
    if (acc >= target) return v;
  }
  return vw.back().first;
}

inline value_type weightedQuantile(std::vector<std::pair<value_type, value_type>>& vw,
                                   value_type quantile) {
  std::sort(vw.begin(), vw.end());
  value_type total = 0;
  for (const auto& p : vw) total += p.second;
  return weightedQuantileSorted(vw, total, quantile);
}

struct EnforcementTuning {
  value_type margin = 3e-3;
  int velocity_window = 1;
  int acceleration_window = 2;
  int jerk_window = 3;
  int local_resolve_window = 2;
};

class MessageLog {
 public:
  template <class T>
  MessageLog& operator<<(const T& value) {
    std::ostringstream os;
    os << value;
    m_text += os.str();
    return *this;
  }
  MessageLog& operator<<(const char* text) {
    m_text += text;
    return *this;
  }
  MessageLog& operator<<(const std::string& text) {
    m_text += text;
    return *this;
  }
  MessageLog& operator<<(char c) {
    m_text += c;
    return *this;
  }
  const std::string& str() const { return m_text; }
  void clear() { m_text.clear(); }

 private:
  std::string m_text;
};

/// Pimpl implementation of PathParameterizationAlgorithm (see ToppraCore, Toppra3Core).
class AlgorithmCore {
 public:
  void configure(const PlanOptions& options);
  void configureOrRecordError(const PathState& start, const PathState& end,
                              const PlanOptions& options);
  void recordInitException(std::exception_ptr error) {
    if (!error || !m_inputError.empty() || !m_unknownError.empty()) return;
    try {
      std::rethrow_exception(error);
    } catch (const std::invalid_argument& e) {
      m_inputError = e.what();
      if (m_inputError.empty()) m_inputError = "Invalid input.";
    } catch (const std::exception& e) {
      m_unknownError = e.what();
      if (m_unknownError.empty()) m_unknownError = "Unknown exception.";
      m_initException = std::move(error);
    } catch (...) {
      m_unknownError = "Unknown exception.";
      m_initException = std::move(error);
    }
  }
  /// Takes the states of plan() and cuts the path at their positions.
  void setEndStates(const PathState& start, const PathState& end);
  std::exception_ptr lastException() const { return m_lastException; }
  const PlanOptions& options() const { return m_planOptions; }

  void setIntervals(int intervals) {
    if (intervals < 0) throw std::invalid_argument("intervals must not be negative.");
    if (intervals > 1000000)
      throw std::invalid_argument("At most one million grid intervals are supported.");
    m_requestedN = intervals;
    m_gridpointsInput.resize(0);
    invalidateGrid();
  }
  void setGridpoints(const Vector& gridpoints);
  const Vector& gridpoints() const {
    return m_data.gridpoints.size() > 0 ? m_data.gridpoints : m_gridpointsInput;
  }
  const ParameterizationData& parameterizationData() const { return m_data; }
  ReturnCode computePathParameterization();
  ReturnCode computeFeasibleSets();
  void setLimitEnforcement(const LimitEnforcementOptions& options);
  /// Interpolation error at which bisecting a PiecewisePolyPath stops. Its seed already follows the
  /// segments of the path, so this can be looser than the 1e-4 of other paths.
  static constexpr double kMaxGridError = 2.5e-4;
  static Vector proposeGridpoints(const GeometricPath& path, int minNbPoints = 100,
                                  double maxErrThreshold = kMaxGridError);
  /// How often refineGridpoints() halves an interval next to an end of the path or a limit step.
  static constexpr int kGridHalvings = 4;
  int enforcementSolves() const { return m_enforcementSolves; }
  void setEnforcementTuning(const EnforcementTuning& tuning) {
    m_tuning = tuning;
    invalidateResult();
  }
  void setTargetDuration(value_type duration) {
    if (!std::isfinite(duration) || duration < 0)
      throw std::invalid_argument("The target duration must be finite and not negative.");
    if (duration != m_targetDuration) {
      m_targetDuration = duration;
      invalidateResult();
    }
  }
  void setCycleTime(value_type dt) {
    if (!std::isfinite(dt) || dt < 0)
      throw std::invalid_argument("The cycle time must be finite and not negative.");
    if (dt != m_cycleTime) {
      m_cycleTime = dt;
      invalidateResult();
    }
  }
  virtual ParameterizerPtr makeParameterizer() const = 0;
  virtual value_type currentDuration() const = 0;
  void setOutputType(OutputType type) {
    if (type != OutputType::Default && type != OutputType::QuinticSpline &&
        type != OutputType::ConstAccel)
      throw std::invalid_argument("Unknown trajectory output type.");
    if (type != m_outputType) {
      m_outputType = type;
      invalidateResult();
    }
  }
  const LinearConstraintPtrs& constraints() const { return m_constraints; }
  const GeometricPathPtr& path() const { return m_path; }
  virtual ~AlgorithmCore();

 protected:
  AlgorithmCore(const GeometricPathPtr& path, LinearConstraintPtrs constraints);

  template <class Compute>
  ReturnCode reportStatus(Compute&& compute);
  ReturnCode computeUnchecked();
  ReturnCode computeFeasibleSetsUnchecked();

  void restoreSolution(ParameterizationData data);
  void invalidateResult() {
    m_data = {};
    m_messages.clear();
    m_stagesCompiled = false;
    m_seedExcludedStart = false;
    m_validatedTrajectory.reset();
  }
  void invalidateGrid() {
    m_adaptedGrid.resize(0);
    m_activeGrid.resize(0);
    m_gridRefinement = 0;
    m_initialGridReady = false;
    m_initialized = false;
    invalidateResult();
  }
  void ensureDataSized();
  void resetDiagnostics();
  void preparePathAndGrid();
  void evaluateSecondOrderConstraints();
  bool fastMode() const { return m_fastMode; }
  void setFastMode(bool fast) {
    if (fast != m_fastMode) {
      m_fastMode = fast;
      invalidateGrid();
    }
  }
  bool interpolatesConstraints() const { return m_fastMode; }
  virtual bool recheckCurveGrid() { return false; }
  void prepareCurves();
  struct ConstraintParams;
  ConstraintParams toolCurveParams(std::size_t c, const ToolCurve& curve) const;
  ConstraintParams torqueCurveParams() const;
  void estimateVelocityScale();
  void initialize();
  virtual void configureAlgorithm(const PlanOptions&) {}
  virtual void evaluateThirdOrderConstraints(const PathDerivativeCache&) {}
  virtual Vector defaultGridpoints() const;
  static constexpr int kContinuousLimitIntervals = 100;
  virtual void initLimitScale(std::size_t /*cid*/, Vector& scale) const {
    scale.setOnes(m_data.gridpoints.size());
  }
  virtual Vector refineGridpoints(const Vector& gridpoints) const;
  virtual bool constantAccelerationOutput() const {
    return m_outputType != OutputType::QuinticSpline;
  }
  virtual int requiredPathContinuity() const { return 1; }

  /// Whether the motion starts or ends in a given state that is not rest. Scaling time would
  /// change it.
  bool hasMovingEnd() const { return isMoving(m_start) || isMoving(m_end); }
  static bool isMoving(const PathState& state) {
    return state.velocity > 0 || state.acceleration != 0;
  }
  value_type startX() const { return m_start.velocity * m_start.velocity; }
  value_type endX() const { return m_end.velocity * m_end.velocity; }
  bool canScaleTime() const { return m_enforcement.uniform_slowdown && !hasMovingEnd(); }
  /// The path acceleration that the output has at the start (0) or end (1) of the path, unset
  /// where the solver chooses it.
  virtual std::optional<value_type> fixedEndAcceleration(int end) const {
    return (end == 0 ? m_start : m_end).acceleration;
  }
  /// Throws std::invalid_argument if a limit excludes a given state.
  void checkEndStates();
  /// Accepted excess of a limit next to a moving end: that of the enforcement, of a given state, or
  /// the tolerance of moving ends.
  value_type endTolerance() const;
  /// Accepted excess of a limit at path position s.
  value_type limitTolerance(value_type s) const {
    return hasMovingEnd() && endRelief(s) > 0 ? endTolerance() : m_enforcement.tolerance;
  }
  /// Accepts a solution between moving ends that exceeds the limits only slightly, next to them.
  bool acceptMovingEndTolerance();
  /// Leaves the first and last interval room to start and end with the given acceleration.
  void boundEndAccelerations();
  /// Path length over which the motion can settle from a given state.
  value_type settleDistance(int end) const;
  void initLimitScales();
  /// How much a safety margin must be dropped at path position s because of a given state nearby:
  /// 1 at a moving end, falling to 0 over the distance in which the motion can settle.
  value_type endRelief(value_type s) const;
  /// Whether the start velocity lies just outside what the grid says can be controlled.
  bool excludesStart(ReturnCode rc) const;
  /// Whether the limits just before a moving end leave no velocity from which to reach it.
  bool excludesEnd(ReturnCode rc) const;
  /// Uses more of the limit tolerance near the start (0) or the end (1). False when all is used.
  bool allowToleranceNear(int end);
  /// Whether a given end state can be why a solve with tightened limits failed.
  bool tightenedTooMuch(ReturnCode rc) const;
  void loosenLimitScales(value_type fraction);
  template <class Solve>
  ReturnCode solveOrLoosen(Solve&& solve);
  void stretchTime(value_type c);
  void sampleTrajectory(const Parameterizer& trajectory, bool incremental = false);
  ParameterizerPtr sampleOutput(bool incremental = false);
  bool isPureXBound(std::size_t cid) const;
  ReturnCode applyTargetDuration();
  value_type requestedDuration(value_type optimal) const;
  bool pathIsStationary() const;
  ReturnCode computeStationary();
  void reportOutputWarnings();
  virtual value_type stationaryRowRatio(std::size_t cid, Eigen::Index i) const;
  static value_type staticRowRatio(const Eigen::Ref<const Vector>& lhs,
                                   const Eigen::Ref<const Vector>& rhs);
  ParameterizerPtr makeStationaryParameterizer() const;
  // Keeps the largest ratio for the diagnostics, and in `largest` the one that exceeds its
  // tolerance the most, as a ratio that is fine up to 1 + m_enforcement.tolerance.
  void noteLimitRatio(std::size_t c, value_type s, value_type r, value_type& largest) {
    largest = std::max(largest, r - (limitTolerance(s) - m_enforcement.tolerance));
    if (r > m_worstRatio || m_worstConstraint < 0) {
      m_worstRatio = r;
      m_worstConstraint = static_cast<int>(c);
      m_worstPosition = s;
    }
  }
  void recordLimitingSample(value_type ratio) {
    if (m_worstConstraint >= 0) {
      m_data.max_limit_ratio = ratio;
      m_data.limiting_constraint = m_worstConstraint;
      m_data.limiting_position = m_worstPosition;
    } else {
      m_data.max_limit_ratio.reset();
      m_data.limiting_constraint.reset();
      m_data.limiting_position.reset();
    }
  }
  ReturnCode computeImpl();
  bool hasLostHeadroom() const;
  virtual value_type velocityDipThreshold() const { return 1e-6; }
  std::vector<Eigen::Index> findVelocityDips(value_type threshold) const;
  std::vector<Eigen::Index> findVelocityDips() const {
    return findVelocityDips(velocityDipThreshold());
  }
  bool slowDownAndRecord(value_type largest);
  bool markIntervalsForRefinement(ReturnCode rc, const std::vector<Eigen::Index>& dips,
                                  bool forTarget, std::vector<char>& markData) const;
  value_type slowDownToLimits(value_type largest = std::numeric_limits<value_type>::infinity());
  value_type requiredStretch(const Parameterizer& trajectory, value_type largest,
                             value_type* reached = nullptr);

  void compileStages();
  ReturnCode computeControllableSets();
  virtual bool usesReachability() const { return true; }
  /// Whether the algorithm can also optimize a QuinticSpline output itself, without jerk limits.
  virtual bool canOptimizeSpline() const { return false; }
  virtual bool handlesSecondOrderDirectly(std::size_t /*cid*/) const { return false; }
  virtual ReturnCode solveDirect() { return ReturnCode::ERR_UNKNOWN; }
  virtual ReturnCode computeForwardPass() = 0;
  virtual ReturnCode refine() { return ReturnCode::OK; }
  ReturnCode solveSecondOrder();
  ReturnCode enforceLimits();
  value_type checkAndTightenLimits(const Parameterizer& trajectory, bool tighten);
  virtual void checkModelRows(const Parameterizer& trajectory, std::size_t cid, value_type& worst);
  virtual bool handleViolation(std::size_t, Eigen::Index, value_type, value_type) { return false; }

  virtual bool boundVelocityBetweenGridpoints() const { return limitsEnforced(); }
  bool limitsEnforced() const { return m_enforcement.enabled && m_enforcement.max_iterations > 0; }
  value_type limitScale(std::size_t c, Eigen::Index i) const { return m_limitScale[c][i]; }
  static value_type scaledHeadroom(value_type scale, value_type g, value_type fc) {
    const value_type h = g - fc;
    return h > 0 ? scale * h : h;
  }
  value_type headroomRatio(std::size_t c, value_type s, const Vector& q, const Vector& qd,
                           const Vector& qdd, const Vector& qddd, value_type r);
  Vector adaptBaseGrid(const std::vector<char>& markData, bool globalBisect,
                       Eigen::Index* bisectedCount = nullptr) const;
  static Vector bisectGrid(const Eigen::Ref<const Vector>& grid, std::vector<char> marked,
                           Eigen::Index* bisectedCount = nullptr);
  bool forwardStep(Eigen::Index i, value_type x, value_type x_next_min, value_type x_next_max,
                   value_type& u) const;

  struct AccelerationInterval;
  struct ConstraintParams {
    std::size_t cid;
    Matrix Fa, Fb, Fc, G;
    Bounds ubound, xbound;
    bool hasUbounds = false, hasXbounds = false, constantF = true;
    bool hasLinear() const { return G.rows() > 0; }
    bool hasStaticFc() const { return Fc.rows() > 0; }
  };

  int m_worstConstraint = -1;
  value_type m_worstRatio = 0;
  value_type m_worstPosition = std::numeric_limits<value_type>::quiet_NaN();
  bool m_stationary = false;
  value_type m_stationaryDuration = 0;
  std::vector<char> m_hasStaticPart;
  Vector m_scaledQd, m_scaledQdd, m_scaledQddd, m_tightenFactor;
  Matrix m_ratioScratch;
  std::vector<Eigen::Index> m_tightenWorst;

  const LinearConstraintPtrs m_constraints;
  GeometricPathPtr m_path;
  std::string m_inputError;
  std::string m_unknownError;
  std::exception_ptr m_initException;
  std::exception_ptr m_lastException;
  detail::MessageLog m_messages;
  ParameterizationData m_data;
  Vector m_gridpointsInput, m_initialGrid, m_baseGrid, m_adaptedGrid, m_activeGrid;
  int m_requestedN = 0, m_N = 0, m_gridRefinement = 0;
  std::vector<char> m_violatedIntervals;
  Eigen::Index m_failedStage = -1;
  bool m_startVelocityInfeasible = false, m_seedExcludedStart = false, m_initialGridReady = false;
  value_type m_targetDuration = 0, m_cycleTime = 0, m_xScale = 1, m_xCap = 1e6;
  PathState m_start, m_end;
  std::array<value_type, 2> m_endAccelerationScale{infty, infty};
  std::array<value_type, 2> m_endRatio{1, 1};  // limit ratios of the given states, at least 1
  std::array<value_type, 2> m_settleDistance{0, 0};
  bool m_splineBetweenEnds = false;                 // whether the spline itself is optimized
  bool m_looseNearEnds = false;                     // whether to use the tolerance of moving ends
  std::array<value_type, 2> m_raiseNearEnds{0, 0};  // how much the scales there exceed 1
  // Excess over the limits that the search for a motion between moving ends could not remove
  value_type m_startExcess = 0;
  PlanOptions m_planOptions;
  LimitEnforcementOptions m_enforcement;
  EnforcementTuning m_tuning;
  int m_solveIndex = 0, m_enforcementSolves = 0;
  value_type m_pendingStretch = 0;

  Vector m_deltas;
  Vectors m_dq, m_ddq;
  bool m_initialized = false;
  std::vector<ConstraintParams> m_params;
  std::vector<Vector> m_limitScale;

  solver::RowsX3 m_stageRows;
  std::vector<Eigen::Index> m_stageRowOffset, m_stageNbRows;
  std::vector<char> m_stageCoeffInfeasible, m_stageInfeasible, m_stageRestFeasible, m_stageDirty;
  bool m_stagesCompiled = false, m_compiledBetween = false, m_anyStageExcludesRest = false,
       m_needSecondOrderResolve = false, m_computingFeasibleSets = false;
  Bounds m_xBounds, m_uBounds;

  OutputType m_outputType = OutputType::Default;
  bool m_fastMode = false;
  std::unique_ptr<detail::OutputSamples> m_samples;
  std::unique_ptr<detail::LimitSteps> m_limitSteps;
  std::unique_ptr<detail::ToolCurves> m_toolCurves;
  std::unique_ptr<detail::TorqueCurve> m_torqueCurve;
  std::unique_ptr<solver::LP2D> m_lp2d, m_lp2dMin;
  ParameterizerPtr m_validatedTrajectory;

  struct CoarseSolution;
  bool targetMissed(value_type targetGain) const;
  bool canRefineGrid(ReturnCode rc) const;
  bool refineGridOnce(ReturnCode& rc, value_type& targetGain);
  bool bisectMarkedIntervals(const std::vector<char>& markData, bool globalBisect,
                             const CoarseSolution& coarse, Eigen::Index& bisected);
  bool refinementIsBetter(ReturnCode refined, value_type refinedDuration,
                          const CoarseSolution& coarse) const;
  void explainRefinement(const CoarseSolution& coarse, value_type refinedDuration,
                         Eigen::Index bisected, bool forTarget, value_type& targetGain);
  void restoreGridSolution(ParameterizationData data, Vector grid, MessageLog messages);
  void useAdaptedGrid(Vector grid);
  ReturnCode finishComputation(ReturnCode rc);
};

}  // namespace detail
}  // namespace vegam

#endif  // VEGAM_SRC_ALGORITHM_CORE_HPP
