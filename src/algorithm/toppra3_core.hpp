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
namespace detail {
struct NormFaces;
}  // namespace detail
namespace solver {
class BandedLP;
}  // namespace solver
namespace algorithm {

std::vector<char> classifyCurvedSegments(const PiecewisePolyPath& path);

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
  static constexpr value_type kContinuationFactor = 4.0;       // per-step divisor (strict)
  static constexpr value_type kFastContinuationFactor = 10.0;  // per-step divisor (fast mode)
  static constexpr value_type kTrustRegion = 0.5;              // initial relative radius
  static constexpr value_type kMaxTrustRegion = 1.0;           // cap on the relative radius
  static constexpr value_type kMinTrustRegion = 1e-4;  // stopping floor on the relative radius
  // Relative margin (factor 1 - kFeasibilityTolerance) for subproblem feasibility and SLP
  // acceptance threshold tolV.
  static constexpr value_type kFeasibilityTolerance = 5e-3;
  // Relative margin (factor 1 - kLimitMargin = 0.99) applied via initialLimitScale(cid) to
  // second- and third-order (non-pure-velocity) constraints when fast mode and limit enforcement
  // are active so inter-sample overshoots stay below 100% and avoid extra enforcement re-solves.
  static constexpr value_type kLimitMargin = 1e-2;
  static constexpr int kFastIntervalsPerSegment = 10;  // sparser grid in fast mode
  static constexpr int kFastLocalResolveWindow = 6;    // wider local re-solve in fast mode
  static constexpr int kFastEndpointJerkSamples = 3;   // flat interior/end samples in fast mode
  static constexpr int kFastEndpointRefinement = 6;    // fewer endpoint levels in fast mode
  static constexpr int kJerkSamples = 3;               // collocation points per interior interval
  static constexpr int kEndpointJerkSamples = 17;      // collocation points on end intervals
  // Tuning of fast mode with tool or torque curves, whose rows are a large part of the programs.
  static constexpr value_type kCurveContinuationFactor = 14.0;  // per-step divisor
  static constexpr int kCurveEndpointJerkSamples = 5;           // samples on end intervals
  // Above this third-order violation with tool jerk limits, continuation steps solve loosely and
  // skip interior samples away from the path ends.
  static constexpr value_type kCoarseViolation = 1.1;
  static constexpr value_type kCoarseLpTolerance = 1e-1;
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
  // Whether to use the tuning for tool and torque curves. Without them, it does not save time.
  bool curveSolve() const { return fastSolve() && (!toolCurves().empty() || torqueCurve()); }
  value_type initialLimitScale(std::size_t cid) const override {
    if (!(fastMode() && limitsEnforced() && hasThirdOrderConstraints())) return 1;
    const LinearConstraint& lc = *m_constraints[cid];
    if (lc.order() == 2) {
      bool pureXBound = !lc.hasLinearInequalities() && lc.hasXbounds() && !lc.hasUbounds();
      for (const ConstraintParams& p : m_params) {
        if (p.cid == cid) {
          pureXBound = !p.hasLinear() && p.hasXbounds && !p.hasUbounds;
          break;
        }
      }
      if (pureXBound) return 1;
    }
    return 1 - kLimitMargin;
  }
  Vector defaultGridpoints() const override {
    return proposeGridpoints(*m_path, fastMode() ? kFastIntervalsPerSegment : 15,
                             m_limitSteps->anyContinuous() ? kContinuousLimitIntervals : 40);
  }
  Vector refineGridpoints(const Vector& gridpoints) const override;
  Vector refineForwardGrid() const override;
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
  template <typename F>
  void forEachInteriorRow(Eigen::Index k, Eigen::Index interiorIdx, value_type sd, value_type sdd,
                          F&& f) const;
  template <typename F>
  void forEachVelocityHullRow(Eigen::Index k, value_type v0, value_type v1, value_type T,
                              F&& f) const;
  struct ThirdOrderRow;
  template <typename F>
  bool forEachThirdOrderRow(Eigen::Index k, value_type lam, value_type relax, F&& f,
                            std::optional<std::size_t> originalConstraint = {}) const;
  struct SubproblemParams;
  bool solveSubproblem(const Vector& xbar, const Vector& abar, const SubproblemParams& params,
                       Vector& xnew, Vector& anew);
  struct Subproblem;
  struct IntervalModel;
  struct SampleModel;
  void setSubproblemBounds(Subproblem& sp);
  void addSubproblemRow(Subproblem& sp, Eigen::Index g0, const std::array<value_type, 4>& c,
                        value_type rhs, value_type rowScale);
  void addKnotRows(Subproblem& sp);
  IntervalModel linearizeInterval(const Subproblem& sp, Eigen::Index k);
  void setPathJerkModels(Eigen::Index k, const IntervalModel& m);
  void addVelocityHullRows(Subproblem& sp, Eigen::Index k, const IntervalModel& m);
  SampleModel sampleModel(Eigen::Index k, Eigen::Index p, const IntervalModel& m) const;
  void addInteriorRows(Subproblem& sp, Eigen::Index k, const SampleModel& s,
                       const IntervalModel& m);
  void addJointJerkRows(Subproblem& sp, Eigen::Index k, const SampleModel& s,
                        const IntervalModel& m);
  void addThirdOrderRows(Subproblem& sp, Eigen::Index k, const SampleModel& s,
                         const IntervalModel& m);
  // Tool norm limits, from the tool curves (src/algorithm/toppra3_tool_rows.cpp).
  const std::vector<const vegam::detail::ToolCurve*>& toolCurves() const;
  bool onToolCurve(std::size_t cid) const;
  bool hasToolJerkCurve() const;
  // Joint torque limits, from the torque curve (src/algorithm/toppra3_torque_rows.cpp).
  const vegam::detail::TorqueCurve* torqueCurve() const;  // null if there is none
  bool onTorqueCurve(std::size_t cid) const;
  void addTorqueRows(Subproblem& sp, Eigen::Index k, const SampleModel& s, const IntervalModel& m);
  // Largest violation of the torque limits at a sample, relative to the limits.
  value_type torqueViolation(Eigen::Index k, value_type pos, value_type sd, value_type sdd) const;
  // The same for the torque rate limits. The samples include the ends of the interval (theta 0 and
  // 1), where the coefficients can jump.
  bool onTorqueRate(std::size_t cid) const;
  void addTorqueRateRows(Subproblem& sp, Eigen::Index k, const SampleModel& s,
                         const IntervalModel& m);
  value_type torqueRateViolation(Eigen::Index k, value_type theta, value_type pos, value_type sd,
                                 value_type sdd, value_type sddd) const;
  // The rows of JointTorqueRate at both ends of each interval.
  void torqueRateParams(ThirdOrderConstraintParams& p) const;
  struct NormRow;
  void addToolRows(Subproblem& sp, Eigen::Index k, const SampleModel& s, const IntervalModel& m);
  void addNormRows(Subproblem& sp, Eigen::Index k, const IntervalModel& m, const NormRow& row,
                   const vegam::detail::NormFaces& faces);
  // Largest relative violations at one sample (-infty if there is no such limit).
  void toolViolation(Eigen::Index k, value_type theta, value_type pos, value_type sd,
                     value_type sdd, value_type sddd, value_type& acceleration,
                     value_type& jerk) const;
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
  struct InteriorConstraintEval;
  struct InteriorCache;
  std::unique_ptr<InteriorCache> m_interiorCache;
  std::vector<std::vector<value_type>> m_extraSamples;
  std::vector<std::pair<value_type, value_type>> m_pendingSamples;
  bool m_samplesDirty = true;
  void initialPoint(Vector& x, Vector& a) const;
  bool zeroDerivativeEnd(Eigen::Index e) const;
  void buildSamplePoints();
  Eigen::Matrix<value_type, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> m_jlo,
      m_jhi;  // (N, dof) combined scaled jerk bounds per interval
  struct KnotRow;
  std::vector<KnotRow> m_knotRows;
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
