// Ideas from intrinsic-core (https://github.com/intrinsic-ai/intrinsic-core):
// per-stage constraint rows in pre-allocated buffers and the iterative limit
// enforcement.
// No code from intrinsic-core is included.

#ifndef VEGAM_SRC_ALGORITHM_CORE_HPP
#define VEGAM_SRC_ALGORITHM_CORE_HPP

#include <algorithm>
#include <exception>
#include <limits>
#include <memory>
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
  std::sort(vw.begin(), vw.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  value_type total = 0;
  for (const auto& p : vw) total += p.second;
  return weightedQuantileSorted(vw, total, quantile);
}

/// Fixed tuning of the limit enforcement. Not part of LimitEnforcementOptions: the
/// defaults are the only supported values, and tests override them through the core.
struct EnforcementTuning {
  value_type margin = 3e-3;      // extra tightening margin above the measured overshoot
  int velocity_window = 1;       // neighbor gridpoint radius for velocity tightening
  int acceleration_window = 2;   // neighbor gridpoint radius for second-order tightening
  int jerk_window = 3;           // neighbor gridpoint radius for third-order tightening
  int local_resolve_window = 2;  // TOPPRA3: gridpoint radius for local re-solves (0 = full)
};

/// Copyable string builder with `<<` streaming (unlike std::stringstream).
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
  /// Apply and validate all options. Throws std::invalid_argument on invalid options.
  /// The individual setters below remain for the implementation and white-box tests.
  void configure(const PlanOptions& options);
  /// configure() for the public classes: invalid input is recorded, not thrown, and the
  /// computations then return ERR_INVALID_INPUT.
  void configureOrRecordError(const PlanOptions& options);
  /// Exception behind the last ERR_INVALID_INPUT or ERR_UNKNOWN, if any.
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

  static Vector proposeGridpoints(const GeometricPath& path, double maxErrThreshold = 1e-4,
                                  int minNbPoints = 100);

  /// Number of limit-enforcement solves run during the last computation (internal / tests).
  int enforcementSolves() const { return m_enforcementSolves; }

  /// Override the fixed enforcement tuning (tests only).
  void setEnforcementTuning(const EnforcementTuning& tuning) {
    m_tuning = tuning;
    invalidateResult();
  }

  void setTargetDuration(value_type duration) {
    validateTargetDuration(duration);
    if (duration != m_targetDuration) {
      m_targetDuration = duration;
      invalidateResult();
    }
  }

  void setCycleTime(value_type dt) {
    validateCycleTime(dt);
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

  static void validateTargetDuration(value_type duration) {
    if (!std::isfinite(duration) || duration < 0)
      throw std::invalid_argument("The target duration must be finite and not negative.");
  }

  static void validateCycleTime(value_type dt) {
    if (!std::isfinite(dt) || dt < 0)
      throw std::invalid_argument("The cycle time must be finite and not negative.");
  }

  void resetRefinement() {}

  /// Run a computation, turning its exceptions into status codes and publishing
  /// the messages in m_data.message.
  template <class Compute>
  ReturnCode reportStatus(Compute&& compute);
  ReturnCode computeUnchecked();
  ReturnCode computeFeasibleSetsUnchecked();

  void restoreSolution(ParameterizationData data);
  void invalidateResult() {
    m_data = {};
    m_messages.clear();
    m_stagesCompiled = false;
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
  // Whether to evaluate the tool norm and joint torque constraints from interpolants (see
  // ToolCurves and TorqueCurve). Their error is too large for tighter tolerances, and only the
  // limit check makes up for their setup here.
  virtual bool interpolatesConstraints() const {
    return limitsEnforced() && m_enforcement.tolerance >= 5e-4;
  }
  void prepareCurves();
  struct ConstraintParams;
  // Parameters of tool norm constraint `c` at the gridpoints, from its curve.
  ConstraintParams toolCurveParams(std::size_t c, const ToolCurve& curve) const;
  // Parameters of the joint torque constraint at the gridpoints, from its curve.
  ConstraintParams torqueCurveParams() const;
  void estimateVelocityScale();

  void initialize();
  /// Check and apply the options specific to the algorithm (called first by configure()).
  virtual void configureAlgorithm(const PlanOptions&) {}
  virtual void evaluateThirdOrderConstraints(const PathDerivativeCache&) {}
  virtual Vector defaultGridpoints() const;
  // Fewest intervals of the default grid if the limits change continuously along the path.
  static constexpr int kContinuousLimitIntervals = 100;
  virtual void initLimitScale(std::size_t /*cid*/, Vector& scale) const {
    scale.setOnes(m_data.gridpoints.size());
  }
  virtual Vector refineGridpoints(const Vector& gridpoints) const { return gridpoints; }
  virtual bool constantAccelerationOutput() const {
    return m_outputType != OutputType::QuinticSpline;
  }
  virtual int requiredPathContinuity() const { return 1; }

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
  int m_worstConstraint = -1;
  value_type m_worstPosition = std::numeric_limits<value_type>::quiet_NaN();
  void noteLimitRatio(std::size_t c, value_type s, value_type r, value_type& largest) {
    if (r > largest || m_worstConstraint < 0) {
      largest = std::max(largest, r);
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
  // Squared speed relative to the slower of the two neighboring knots.
  virtual value_type velocityDipThreshold() const { return 1e-6; }
  virtual std::vector<Eigen::Index> liftedVelocityStops() const { return {}; }
  std::vector<Eigen::Index> findVelocityDips(value_type threshold) const;
  std::vector<Eigen::Index> findVelocityDips() const {
    return findVelocityDips(velocityDipThreshold());
  }
  bool slowDownAndRecord(value_type largest);
  bool markIntervalsForRefinement(ReturnCode rc, const std::vector<Eigen::Index>& dips,
                                  bool forTarget, std::vector<char>& markData) const;
  bool m_stationary = false;
  value_type m_stationaryDuration = 0;
  value_type slowDownToLimits(value_type largest = std::numeric_limits<value_type>::infinity());
  value_type requiredStretch(const Parameterizer& trajectory, value_type largest,
                             value_type* reached = nullptr);

  void compileStages();
  ReturnCode computeControllableSets();
  virtual ReturnCode computeForwardPass() = 0;
  virtual ReturnCode refine() { return ReturnCode::OK; }
  ReturnCode solveSecondOrder();
  virtual Vector refineForwardGrid() const { return {}; }
  ReturnCode enforceLimits(bool refineForward = false);
  value_type checkAndTightenLimits(const Parameterizer& trajectory, bool tighten);
  virtual void checkModelRows(const Parameterizer& trajectory, std::size_t cid, value_type& worst);

  virtual bool handleViolation(std::size_t c, Eigen::Index k, value_type theta, value_type r) {
    static_cast<void>(c);
    static_cast<void>(k);
    static_cast<void>(theta);
    static_cast<void>(r);
    return false;
  }

  virtual bool boundVelocityBetweenGridpoints() const { return limitsEnforced(); }
  bool limitsEnforced() const { return m_enforcement.enabled && m_enforcement.max_iterations > 0; }
  value_type limitScale(std::size_t c, Eigen::Index i) const { return m_limitScale[c][i]; }

  // Scale positive dynamic headroom (g - fc) only, preserving static loads like gravity.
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

  // Per-gridpoint coefficients of Fa u + Fb x + Fc <= G (enforcement scales
  // positive headroom G - Fc via scaledHeadroom()). Stored column-major (k x N1);
  // Fc is left empty (0 x 0) when all static entries are zero.
  struct ConstraintParams {
    std::size_t cid;
    Matrix Fa, Fb, Fc, G;
    Bounds ubound, xbound;
    bool hasUbounds = false, hasXbounds = false;
    bool constantF = true;
    bool hasLinear() const { return G.rows() > 0; }
    bool hasStaticFc() const { return Fc.rows() > 0; }
  };
  std::vector<char> m_hasStaticPart;
  Vector m_scaledQd, m_scaledQdd, m_scaledQddd;
  Matrix m_ratioScratch;  // limit ratios of one sample
  Vector m_tightenFactor;
  std::vector<Eigen::Index> m_tightenWorst;

  const LinearConstraintPtrs m_constraints;
  GeometricPathPtr m_path;
  std::string m_inputError;  // invalid input found at construction (empty if none)
  std::exception_ptr m_lastException;
  detail::MessageLog m_messages;
  ParameterizationData m_data;
  Vector m_gridpointsInput;
  Vector m_initialGrid;  // grid before adaptive refinement
  Vector m_baseGrid, m_adaptedGrid, m_activeGrid;
  int m_requestedN = 0;
  int m_N = 0;
  int m_gridRefinement = 0;  // Bisection passes spent, including discarded grids.
  std::vector<char> m_violatedIntervals;
  Eigen::Index m_failedStage = -1;
  bool m_startVelocityInfeasible = false;
  value_type m_targetDuration = 0;
  bool m_initialGridReady = false;
  value_type m_cycleTime = 0;
  value_type m_xScale = 1;    // typical squared path velocity for unit-invariant tolerances
  value_type m_xCap = 1e6;    // upper cap keeping unbounded stages finite
  PlanOptions m_planOptions;  // as passed to configure()
  LimitEnforcementOptions m_enforcement;
  EnforcementTuning m_tuning;
  int m_solveIndex = 0;
  int m_enforcementSolves = 0;

  Vector m_deltas;
  Vectors m_dq, m_ddq;
  bool m_initialized = false;

  std::vector<ConstraintParams> m_params;
  std::vector<Vector> m_limitScale;  // [constraint][gridpoint]

  solver::RowsX3 m_stageRows;
  std::vector<Eigen::Index> m_stageRowOffset;
  std::vector<Eigen::Index> m_stageNbRows;
  std::vector<char> m_stageCoeffInfeasible;
  std::vector<char> m_stageInfeasible;
  std::vector<char> m_stageRestFeasible;
  std::vector<char> m_stageDirty;
  bool m_stagesCompiled = false;
  bool m_compiledBetween = false;
  bool m_anyStageExcludesRest = false;
  Bounds m_xBounds, m_uBounds;
  Vector m_xUpperAtGridpoints;  // un-capped gridpoint upper bounds on x

  OutputType m_outputType = OutputType::Default;
  std::unique_ptr<detail::OutputSamples> m_samples;
  std::unique_ptr<detail::LimitSteps> m_limitSteps;  // of m_constraints along m_path
  // Null: every constraint calls its functions.
  std::unique_ptr<detail::ToolCurves> m_toolCurves;
  std::unique_ptr<detail::TorqueCurve> m_torqueCurve;

  std::unique_ptr<solver::LP2D> m_lp2d;
  std::unique_ptr<solver::LP2D> m_lp2dMin;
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
