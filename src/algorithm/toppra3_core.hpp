#ifndef VEGAM_SRC_ALGORITHM_TOPPRA3_CORE_HPP
#define VEGAM_SRC_ALGORITHM_TOPPRA3_CORE_HPP

#include <Eigen/Core>
#include <array>
#include <memory>
#include <vector>

#include "algorithm/limit_steps.hpp"
#include "algorithm/toppra_core.hpp"

namespace vegam {
class PiecewisePolyPath;
namespace solver {
class BandedLP;
}  // namespace solver
namespace algorithm {

std::vector<char> classifyCurvedSegments(const PiecewisePolyPath& path);

Vector refinePathGridpoints(const GeometricPath& path, const Vector& input, const Vector& baseGrid,
                            const detail::LimitSteps* limitSteps, bool filterSmooth, int ep0,
                            int ep1);

class Toppra3Core : public ToppraCore {
 public:
  Toppra3Core(const GeometricPathPtr& path, LinearConstraintPtrs constraints);
  ~Toppra3Core() override;

  void setTOPPRA3Options(const TOPPRA3Options& options);

  ParameterizerPtr makeParameterizer() const override;
  value_type currentDuration() const override;

  // Cumulative LP calls, including retries and fallbacks across refinement passes.
  std::size_t lpSolves() const { return m_lpSolves; }
  std::size_t localLpSolves() const { return m_localLpSolves; }

  static Vector proposeGridpoints(const GeometricPath& path, int intervalsPerSegment = 15,
                                  int minIntervals = 40, int maxIntervals = 0);

  // Fixed SLP tuning (not part of TOPPRA3Options; see docs/design.md).
  static constexpr value_type kContinuationFactor = 4.0;        // per-step divisor (strict)
  static constexpr value_type kFastContinuationFactor = 10.0;   // per-step divisor (fast mode)
  static constexpr value_type kCurveContinuationFactor = 14.0;  // per-step divisor (curve fast)
  static constexpr value_type kTrustRegion = 0.5;               // initial relative radius
  static constexpr value_type kMaxTrustRegion = 1.0;            // cap on the relative radius
  static constexpr value_type kMinTrustRegion = 1e-4;           // stopping floor on relative radius
  // Subproblem constraint margin (factor 1 - modelMargin()) and SLP acceptance threshold.
  static constexpr value_type kCurveModelMargin = 2e-3;
  static constexpr value_type kFeasibilityTolerance = 5e-3;
  static constexpr value_type kLimitMargin = 1e-2;
  static constexpr value_type kCurveLimitMargin = 4.5e-3;
  static constexpr int kFastIntervalsPerSegment = 10;  // sparser grid in fast mode
  static constexpr int kCurveIntervalsPerSegment = 7;  // sparser grid with tool/torque curves
  static constexpr int kFastLocalResolveWindow = 6;    // wider local re-solve in fast mode
  static constexpr int kFastEndpointJerkSamples = 3;   // flat end-interval samples in fast mode
  static constexpr int kCurveEndpointJerkSamples = 5;  // end-interval samples with curves
  static constexpr int kFastEndpointRefinement = 6;    // fewer endpoint levels in fast mode
  static constexpr int kCurveEndpointRefinement = 5;   // endpoint levels with curves
  static constexpr int kJerkSamples = 3;               // collocation points per interior interval
  static constexpr int kEndpointJerkSamples = 17;      // collocation points on end intervals
  // The next step of each gridpoint stays within this multiple of the last step around it, or
  // within the minimum radius.
  static constexpr value_type kLocalRadiusFactor = 2.0;
  static constexpr value_type kMinLocalRadius = 0.1;
  static constexpr value_type kJerkRegularization = 3e-4;
  static constexpr value_type kAccelerationRegularization = 1.2e-3;
  static constexpr int kEndpointRefinement = 8;

  // Test-only overrides for fixed internal SLP tuning.
  void setEndpointRefinement(int levels) {
    m_endpointRefinement = levels;
    m_customEndpointRefinement = true;
    m_initialized = false;
    invalidateResult();
  }
  void setRegularization(value_type jerk, value_type acceleration) {
    m_jerkRegularization = jerk;
    m_accelerationRegularization = acceleration;
    m_customRegularization = true;
    invalidateResult();
  }

 protected:
  void configureAlgorithm(const PlanOptions& options) override;
  void evaluateThirdOrderConstraints(const detail::PathDerivativeCache& pathData) override;
  void checkModelRows(const Parameterizer& trajectory, std::size_t cid, value_type& worst) override;
  value_type stationaryRowRatio(std::size_t cid, Eigen::Index i) const override;
  bool fastMode() const { return m_options.tolerance >= 5e-4; }
  bool fastSolve() const { return fastMode() && !m_strictFallback; }
  bool curveMode() const {
    return interpolatesConstraints() && m_hasCurveConstraints &&
           !(m_limitSteps && m_limitSteps->anyContinuous());
  }
  bool curveSolve() const {
    return fastSolve() && (torqueCurve() || !toolCurves().empty()) &&
           !(m_limitSteps && m_limitSteps->anyContinuous());
  }
  int endpointRefinement() const {
    return m_customEndpointRefinement
               ? m_endpointRefinement
               : (curveMode() ? kCurveEndpointRefinement
                              : (fastMode() ? kFastEndpointRefinement : kEndpointRefinement));
  }
  value_type modelMargin() const { return curveMode() ? kCurveModelMargin : kFeasibilityTolerance; }
  void initLimitScale(std::size_t cid, Vector& scale) const override {
    const Eigen::Index N1 = m_data.gridpoints.size();
    const value_type margin = curveMode() ? kCurveLimitMargin : kLimitMargin;
    scale.setConstant(N1, (fastMode() && limitsEnforced() && hasThirdOrderConstraints() &&
                           !isPureXBound(cid) && N1 > 1)
                              ? (1 - margin)
                              : 1.0);
  }
  Vector defaultGridpoints() const override {
    return proposeGridpoints(
        *m_path,
        curveMode() ? kCurveIntervalsPerSegment : (fastMode() ? kFastIntervalsPerSegment : 15),
        m_limitSteps->anyContinuous() ? kContinuousLimitIntervals : 40);
  }
  Vector refineGridpoints(const Vector& gridpoints) const override;
  Vector refineForwardGrid(bool& countRefinement) const override;
  bool constantAccelerationOutput() const override {
    return m_outputType == OutputType::ConstAccel;
  }
  int requiredPathContinuity() const override { return hasThirdOrderConstraints() ? 2 : 1; }
  value_type velocityDipThreshold() const override {
    // A velocity-only warm start can lift a coarse-grid stop slightly above
    // zero. Still try bisection below about 3% of both neighboring speeds.
    return hasThirdOrderConstraints() ? 1e-3 : ToppraCore::velocityDipThreshold();
  }
  std::vector<Eigen::Index> liftedVelocityStops() const override;
  bool boundVelocityBetweenGridpoints() const override {
    return hasThirdOrderConstraints() || ToppraCore::boundVelocityBetweenGridpoints();
  }
  ReturnCode refine() override;
  ReturnCode refineImpl(bool allowLocal);
  bool interpolatesConstraints() const override {
    return fastMode() && m_enforcement.tolerance >= 5e-4;
  }
  bool recheckCurveGrid() override {
    if (!curveMode() || torqueCurve() || !toolCurves().empty()) return false;
    m_hasCurveConstraints = false;
    m_initialGridReady = false;
    return true;
  }
  struct RefinementState;
  void initializeWarmStart(Vector& xbest, Vector& abest,
                           std::vector<value_type>* initViolations = nullptr,
                           value_type* initThirdOrderViolation = nullptr);
  void setLocalRadii(const Vector& x, const Vector& a, const Vector& x0, const Vector& a0);
  ReturnCode runContinuationPhase(RefinementState& st, value_type tolV, value_type tolT);
  ReturnCode runOptimizationPhase(RefinementState& st, value_type tolV, value_type tolT);
  bool restrictToChanges(const Vector& x, const Vector& a,
                         value_type* thirdOrderViolation = nullptr,
                         const std::vector<value_type>* precomputedViolations = nullptr);
  bool handleViolation(std::size_t c, Eigen::Index k, value_type theta, value_type r) override;
  bool needsSecondOrderResolve(std::size_t c, value_type factor) const override {
    if (!curveSolve() || !hasThirdOrderConstraints() || factor > 1.05) return true;
    for (const ConstraintParams& p : m_params)
      if (p.cid == c) return p.hasXbounds || p.hasUbounds;
    return true;
  }
  value_type duration(const Vector& x, const Vector& a) const;
  value_type objective(const Vector& x, const Vector& a) const;
  value_type modelViolation(const Vector& x, const Vector& a, bool interior,
                            std::vector<value_type>* perInterval = nullptr,
                            value_type* thirdOrderOnly = nullptr) const;
  value_type velocityHullViolation(const Vector& x, const Vector& a) const;
  value_type velocityHullViolation(Eigen::Index k, value_type v0, value_type v1, value_type a0,
                                   value_type a1, value_type T) const;

  // Internal types are defined in src/algorithm/toppra3_types.hpp.
  struct ProfilePoint;
  static ProfilePoint makePoint(value_type theta);
  ReturnCode prepareRefinementModel();
  void buildVelocityHulls();

  struct ThirdOrderConstraintParams;
  struct VelocityHullEntry;

  // Reduce positive headroom only; shrinking a negative headroom would relax the constraint.
  static value_type tightenedHeadroom(value_type scaleLimit, value_type tight, value_type g,
                                      value_type fd) {
    const value_type head = scaledHeadroom(scaleLimit, g, fd);
    return head > 0 ? tight * head : head;
  }
  static void thirdOrderRowEnd(value_type scaleLimit, value_type tight, value_type g, value_type fd,
                               value_type& rhs, value_type& scale);
  // Local floor relative to neighboring gridpoints (a global floor exceeds x in refined end
  // intervals).
  value_type xFloor(const Vector& x, Eigen::Index k) const {
    value_type m = x[k];
    if (k > 0) m = std::max(m, x[k - 1]);
    if (k < m_N) m = std::max(m, x[k + 1]);
    return std::max(1e-12 * m_xScale, 1e-6 * m);
  }
  value_type flooredX(const Vector& x, Eigen::Index k) const {
    return (k == 0 || k == m_N) ? std::max(x[k], 0.0) : std::max(x[k], xFloor(x, k));
  }

  struct PathDerivatives;
  PathDerivatives pathDerivativesAt(Eigen::Index k, Eigen::Index p) const;
  void prepareInteriorCache(const Vector& x, const Vector& a, bool useFloor,
                            bool needConstraints) const;
  template <bool NeedDerivs = true, typename F>
  void forEachInteriorRow(Eigen::Index k, Eigen::Index interiorIdx, value_type sd, value_type sdd,
                          F&& f) const;
  template <typename F>
  void forEachVelocityHullRow(Eigen::Index k, value_type v0, value_type v1, value_type T,
                              F&& f) const;
  struct ThirdOrderRow;
  template <typename F>
  void forEachThirdOrderBound(Eigen::Index k, Eigen::Index iv, bool startSide, bool intervalScale,
                              F&& visit) const;
  template <typename F>
  bool forEachThirdOrderRow(Eigen::Index k, value_type lam, value_type relax, F&& f,
                            std::optional<std::size_t> originalConstraint = {}) const;
  struct SubproblemParams;
  bool solveSubproblem(const Vector& xbar, const Vector& abar, const SubproblemParams& params,
                       Vector& xnew, Vector& anew);
  bool solveSubproblemChecked(const Vector& xbar, const Vector& abar,
                              const SubproblemParams& params, Vector& xnew, Vector& anew);
  struct Subproblem;
  struct IntervalModel;
  struct SampleModel;
  void setSubproblemBounds(Subproblem& sp);
  void addSubproblemRow(Subproblem& sp, Eigen::Index g0, const std::array<value_type, 4>& c,
                        value_type rhs, value_type rowScale);
  void addKnotRows(Subproblem& sp, Eigen::Index k);
  IntervalModel linearizeInterval(const Subproblem& sp, Eigen::Index k);
  void setPathJerkModels(Eigen::Index k, const IntervalModel& m);
  void addVelocityHullRows(Subproblem& sp, Eigen::Index k, const IntervalModel& m);
  SampleModel sampleModel(Eigen::Index k, Eigen::Index p, const IntervalModel& m) const;
  void addInteriorRows(Subproblem& sp, Eigen::Index k, const SampleModel& s,
                       const IntervalModel& m);
  void addDirectBoxRows(Subproblem& sp, Eigen::Index k, const SampleModel& s,
                        const IntervalModel& m);
  void addThirdOrderRows(Subproblem& sp, Eigen::Index k, const SampleModel& s,
                         const IntervalModel& m);
  const std::vector<const vegam::detail::ToolCurve*>& toolCurves() const;
  bool onToolCurve(std::size_t cid) const;
  const vegam::detail::TorqueCurve* torqueCurve() const;
  bool onTorqueCurve(std::size_t cid) const;
  bool onTorqueRate(std::size_t cid) const;
  void addToolRows(Subproblem& sp, Eigen::Index k, const SampleModel& s, const IntervalModel& m);
  void toolViolation(Eigen::Index k, value_type theta, value_type pos, value_type sd,
                     value_type sdd, value_type sddd, bool needAcceleration,
                     value_type& acceleration, value_type& jerk) const;
  bool hasNonCurveThirdOrder() const { return !m_thirdOrderParams.empty(); }
  bool intervalFree(Eigen::Index k) const {
    return m_colOf[2 * k] >= 0 || m_colOf[2 * k + 1] >= 0 || m_colOf[2 * k + 2] >= 0 ||
           m_colOf[2 * k + 3] >= 0;
  }
  void addRegularizationCost(const Subproblem& sp, value_type weight);
  void addElasticPenalties(value_type regWeight);

  TOPPRA3Options m_options;
  value_type m_jerkRegularization = kJerkRegularization;
  value_type m_accelerationRegularization = kAccelerationRegularization;
  bool m_customRegularization = false;
  int m_endpointRefinement = kEndpointRefinement;
  bool m_customEndpointRefinement = false;
  value_type m_regularizationTime = 1;
  Vector m_jerkWeight, m_accelWeight;
  Vector m_previousX, m_previousA;
  std::vector<Eigen::Index> m_liftedStops;
  std::vector<Vector> m_previousLimitScale;
  std::vector<char> m_newSampleIntervals;
  bool m_localResolve = false;
  Vector m_localRadius;  // trust region radius per gridpoint (empty: no local limit)
  bool m_strictFallback = false;
  bool m_hasCurveConstraints = false;
  std::size_t m_lpSolves = 0, m_localLpSolves = 0;
  bool hasThirdOrderConstraints() const {
    return !m_jointJerkConstraints.empty() || !m_generalThirdOrderConstraints.empty();
  }
  std::vector<std::size_t> m_jointJerkConstraints;
  std::vector<std::size_t> m_generalThirdOrderConstraints;
  std::vector<ThirdOrderConstraintParams> m_thirdOrderParams;
  bool m_hasLinearThirdOrder = false;

  Vectors m_dddqStart, m_dddqEnd;  // one-sided q''' at interval starts and ends
  std::vector<ProfilePoint> m_points;
  std::vector<Eigen::Index> m_pointBegin;
  std::vector<Eigen::Index> m_interiorBegin;
  std::vector<Eigen::Index> m_interiorOfPoint;
  std::vector<Eigen::Index> m_interiorInterval;
  struct DirectAccelEval;
  struct InteriorConstraintEval;
  struct InteriorCache;
  std::unique_ptr<InteriorCache> m_interiorCache;
  std::vector<std::vector<value_type>> m_extraSamples;
  std::vector<std::array<std::pair<value_type, value_type>, 2>> m_pendingSamples;
  bool m_samplesDirty = true;
  void initialPoint(Vector& x, Vector& a) const;
  bool zeroDerivativeEnd(Eigen::Index e) const;
  void buildSamplePoints();
  Eigen::Matrix<value_type, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> m_jlo,
      m_jhi;  // (N, dof) combined scaled jerk bounds per interval
  struct KnotRow;
  std::vector<KnotRow> m_knotRows;
  std::vector<std::size_t> m_knotRowBegin;
  std::vector<VelocityHullEntry> m_velocityHulls;
  std::vector<Eigen::Index> m_velocityHullBegin;
  std::vector<std::array<value_type, 5>> m_pathJerkStart, m_pathJerkEnd, m_ripple;

  struct ElasticRow;
  std::vector<Eigen::Index> m_colOf;  // LP column for x_k (2k) and a_k (2k+1), -1 if fixed
  std::vector<ElasticRow> m_elasticRows;
  std::unique_ptr<solver::BandedLP> m_lp;
  Vector m_lb, m_ub, m_scale, m_f, m_z;
};

}  // namespace algorithm
}  // namespace vegam

#endif  // VEGAM_SRC_ALGORITHM_TOPPRA3_CORE_HPP
