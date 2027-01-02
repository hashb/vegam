#ifndef VEGAM_SRC_ALGORITHM_TOPPRA3_CORE_HPP
#define VEGAM_SRC_ALGORITHM_TOPPRA3_CORE_HPP

#include <Eigen/Core>
#include <array>
#include <memory>
#include <optional>
#include <vector>

#include "algorithm/limit_steps.hpp"
#include "algorithm/toppra_core.hpp"
#include "solver/quintic_ipm.hpp"

namespace vegam {
class PiecewisePolyPath;
namespace constraint {
class ComponentwiseConstraint;
class JointAcceleration;
class JointJerk;
class JointVelocity;
}  // namespace constraint
namespace algorithm {

std::vector<char> classifyCurvedSegments(const PiecewisePolyPath& path);

Vector refinePathGridpoints(const GeometricPath& path, const Vector& input, const Vector& baseGrid,
                            const detail::LimitSteps* limitSteps, bool filterSmooth, int ep0,
                            int ep1);

/// Third-order time-optimal path parameterization core.
/// With third-order constraints, optimizes QuinticSpline nodal (x_k, a_k)
/// directly via solver::QuinticIPM (band-3/band-5 primal-dual barrier IPM);
/// otherwise delegates to ToppraCore reachability.
class Toppra3Core : public ToppraCore {
 public:
  /// With asToppra, without third-order constraints: starts from the grid of TOPPRA.
  Toppra3Core(const GeometricPathPtr& path, LinearConstraintPtrs constraints,
              bool asToppra = false);
  ~Toppra3Core() override;

  void setTOPPRA3Options(const TOPPRA3Options& options);

  ParameterizerPtr makeParameterizer() const override;
  value_type currentDuration() const override;

  // Cumulative direct IPM solves (full + local) and iterations across retries/refinements.
  std::size_t ipmSolves() const { return m_ipmSolves; }
  std::size_t localIpmSolves() const { return m_localIpmSolves; }
  std::size_t ipmIterations() const { return m_ipmIterations; }

  static Vector proposeGridpoints(const GeometricPath& path, int intervalsPerSegment = 15,
                                  int minIntervals = 40, int maxIntervals = 0);

  static constexpr int kFastIntervalsPerSegment = 10;
  static constexpr int kCurveIntervalsPerSegment = 6;
  static constexpr int kEndpointRefinement = 8;
  static constexpr int kFastEndpointRefinement = 6;
  static constexpr int kCurveEndpointRefinement = 5;

  // Test-only override for endpoint refinement depth.
  void setEndpointRefinement(int levels) {
    m_endpointRefinement = levels;
    m_customEndpointRefinement = true;
    m_initialized = false;
    invalidateResult();
  }

 protected:
  void configureAlgorithm(const PlanOptions& options) override;
  bool usesReachability() const override { return !solvesDirectly(); }
  bool canOptimizeSpline() const override;
  bool handlesSecondOrderDirectly(std::size_t cid) const override;
  ReturnCode solveDirect() override { return refine(); }
  void evaluateThirdOrderConstraints(const detail::PathDerivativeCache& pathData) override;
  void checkModelRows(const Parameterizer& trajectory, std::size_t cid, value_type& worst) override;
  value_type stationaryRowRatio(std::size_t cid, Eigen::Index i) const override;
  bool handleViolation(std::size_t c, Eigen::Index k, value_type theta, value_type r) override;
  bool recheckCurveGrid() override {
    if (!curveMode() || torqueCurve() || !toolCurves().empty()) return false;
    m_hasCurveConstraints = false;
    m_initialGridReady = false;
    return true;
  }

  bool curveMode() const {
    return interpolatesConstraints() && m_hasCurveConstraints &&
           !(m_limitSteps && m_limitSteps->anyContinuous());
  }
  int endpointRefinement() const {
    return m_customEndpointRefinement
               ? m_endpointRefinement
               : (curveMode() ? kCurveEndpointRefinement
                              : (fastMode() ? kFastEndpointRefinement : kEndpointRefinement));
  }
  static constexpr value_type kLimitMargin = 4.5e-3;
  static constexpr int kFastLocalResolveWindow = 3;

  void initLimitScale(std::size_t cid, Vector& scale) const override {
    const Eigen::Index N1 = m_data.gridpoints.size();
    const bool apply =
        fastMode() && limitsEnforced() && solvesDirectly() && !isPureXBound(cid) && N1 > 1;
    scale.setConstant(N1, apply ? (1.0 - kLimitMargin) : 1.0);
  }
  Vector defaultGridpoints() const override {
    if (m_asToppra && !solvesDirectly()) return ToppraCore::defaultGridpoints();
    const int minIv = m_limitSteps->anyContinuous() ? kContinuousLimitIntervals : 40;
    return proposeGridpoints(
        *m_path,
        curveMode() ? kCurveIntervalsPerSegment : (fastMode() ? kFastIntervalsPerSegment : 15),
        minIv);
  }
  Vector refineGridpoints(const Vector& gridpoints) const override;
  bool constantAccelerationOutput() const override {
    return m_outputType == OutputType::ConstAccel;
  }
  int requiredPathContinuity() const override { return solvesDirectly() ? 2 : 1; }
  value_type velocityDipThreshold() const override {
    return solvesDirectly() ? 1e-3 : ToppraCore::velocityDipThreshold();
  }
  bool boundVelocityBetweenGridpoints() const override {
    return solvesDirectly() || ToppraCore::boundVelocityBetweenGridpoints();
  }
  ReturnCode refine() override;
  std::optional<value_type> fixedEndAcceleration(int end) const override;
  Vector estimatePathAccelerations(const Vector& gridpoints, const Vector& x) const;

  bool solvesDirectly() const {
    return !m_jointJerkConstraints.empty() || !m_generalThirdOrderConstraints.empty() ||
           m_splineBetweenEnds;
  }
  const std::vector<const vegam::detail::ToolCurve*>& toolCurves() const;
  bool onToolCurve(std::size_t cid) const;
  const vegam::detail::TorqueCurve* torqueCurve() const;
  bool onTorqueCurve(std::size_t cid) const;
  bool onTorqueRate(std::size_t cid) const;
  bool zeroDerivativeEnd(Eigen::Index e) const;
  value_type duration(const Vector& x, const Vector& a) const;
  value_type modelMargin() const;
  /// Scale of a limit at path position s with the given safety margin, which given end states do
  /// not leave room for.
  value_type tightened(value_type margin, value_type s) const;

 private:
  bool m_asToppra = false;

  struct ThirdOrderParams {
    std::size_t cid = 0;
    Vectors Fa, Fb, Fc, Fe, Fd, G;
  };

  struct BoxLimitTable {
    std::size_t cid = 0;
    const constraint::ComponentwiseConstraint* box = nullptr;
    bool constant = false;
    bool constantInIntervals = false;
    Matrix knotLo, knotHi;  // (dof, 1) if constant, else (dof, N+1) when constantInIntervals
    Matrix ivLo, ivHi;      // (dof, 1) if constant, else (dof, N) when constantInIntervals
  };

  struct GenericInteriorParam {
    std::size_t paramIdx = 0;
    bool constantF = true;
    bool hasLinear = false;
    bool hasXbounds = false;
    Vectors Fa, Fb, Fc, G;  // indexed by interior sample index [0..nInterior)
    Bounds xbound;          // indexed by interior sample index [0..nInterior)
  };

  struct GenericThirdInterior {
    std::size_t paramIdx = 0;
    Vectors Fa, Fb, Fc, Fe, Fd, G;
  };

  void buildSamplePoints();
  ReturnCode prepareModel(bool sameGrid, bool clearExtraSamples = true);
  void buildFlatProblem(const Vector* refX = nullptr, const Vector* refA = nullptr,
                        bool incremental = false, const std::vector<char>* extraIvDirty = nullptr);
  ReturnCode buildInitialGuess(Vector& x, Vector& a, bool& restFeasible) const;
  void localCaps(Vector& v, Vector& aCap, Vector& jCap) const;
  void sweepFromEnd(int end, const Vector& aCap, const Vector& jCap, Vector& x) const;
  bool findStartBetweenEnds(Vector& x, Vector& a, value_type& excess);
  ReturnCode startBetweenEnds(Vector& x, Vector& a);
  bool coarseWarmStart(Vector& x, Vector& a, bool& restFeasible, value_type& gFineOut);
  bool relaxedStart(const solver::QuinticIPM::Options& options, Vector& x, Vector& a);
  ReturnCode seedFromSecondOrder(Vector& x, Vector& a);
  void refreshGenericInterior(const Vector* x, const Vector* a, bool sameGrid,
                              const std::vector<char>* extraIvDirty = nullptr);
  ReturnCode solveQuinticIpm();

  TOPPRA3Options m_options;
  int m_endpointRefinement = kEndpointRefinement;
  bool m_customEndpointRefinement = false;
  bool m_hasCurveConstraints = false;

  std::vector<std::size_t> m_jointVelConstraints;
  std::vector<std::size_t> m_jointAccConstraints;
  std::vector<std::size_t> m_jointJerkConstraints;
  std::vector<std::size_t> m_generalThirdOrderConstraints;
  std::vector<ThirdOrderParams> m_thirdOrderParams;
  Vectors m_dddqStart, m_dddqEnd;

  // Per-grid cached model data.
  const PiecewisePolyPath* m_polyPath = nullptr;
  std::vector<std::size_t> m_polySeg;
  std::vector<solver::QuinticBasis> m_samples;
  std::vector<Eigen::Index> m_sampleBegin;
  std::vector<Eigen::Index> m_interiorOfSample;
  Eigen::Index m_numInteriorSamples = 0;
  std::vector<std::vector<value_type>> m_extraSamples;
  std::vector<std::array<std::pair<value_type, value_type>, 3>> m_pendingSamples;
  bool m_samplesDirty = true;

  std::vector<BoxLimitTable> m_velTables, m_accTables, m_jrkTables;
  std::vector<GenericInteriorParam> m_genericInterior;
  std::vector<GenericThirdInterior> m_genericThirdInterior;
  Vector m_genericInteriorS;
  std::vector<Eigen::Index> m_genericInteriorIvBegin;
  Vector m_vLo, m_vHi, m_aLo, m_aHi;
  std::vector<char> m_intervalSampleAdded;
  bool m_freeA0 = false, m_freeAN = false;
  value_type m_vScale = 1.0;

  // Flat precomputed problem + cached previous solution for O(|W|) local warm retries.
  solver::QuinticProblem m_problem, m_prevProblem, m_coarseProb;
  solver::QuinticIPM::ActiveSet m_fullWS, m_retryWS;
  bool m_hasRetryWS = false;
  Vector m_previousX, m_previousA;
  std::vector<Vector> m_previousLimitScale;
  solver::QuinticIPM m_ipm, m_coarseIpm;
  std::size_t m_ipmSolves = 0, m_localIpmSolves = 0, m_ipmIterations = 0;
};

}  // namespace algorithm
}  // namespace vegam

#endif  // VEGAM_SRC_ALGORITHM_TOPPRA3_CORE_HPP
