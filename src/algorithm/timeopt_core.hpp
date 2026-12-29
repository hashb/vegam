#ifndef VEGAM_SRC_ALGORITHM_TIMEOPT_CORE_HPP
#define VEGAM_SRC_ALGORITHM_TIMEOPT_CORE_HPP

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "algorithm/bspline_basis.hpp"
#include "algorithm/core.hpp"
#include "solver/banded_cholesky.hpp"

namespace vegam {
namespace algorithm {

/// Internal implementation of algorithm::TimeOpt (Sundaralingam et al., arXiv:2611.06913).
class TimeOptCore : public detail::AlgorithmCore {
 public:
  TimeOptCore(const GeometricPathPtr& path, LinearConstraintPtrs constraints);
  ~TimeOptCore() override;

  void setTimeOptOptions(const TimeOptOptions& options);

  ParameterizerPtr makeParameterizer() const override;
  value_type currentDuration() const override;

  /// Number of primal-dual Newton iterations performed in the last direct solve.
  int lastIterations() const { return m_lastIterations; }

 protected:
  bool usesReachability() const override { return false; }
  ReturnCode computeForwardPass() override { return ReturnCode::OK; }
  ReturnCode solveDirect() override;

  void configureAlgorithm(const PlanOptions& options) override;
  void evaluateThirdOrderConstraints(const detail::PathDerivativeCache& pathData) override;
  void checkModelRows(const Parameterizer& trajectory, std::size_t cid, value_type& worst) override;
  value_type stationaryRowRatio(std::size_t cid, Eigen::Index i) const override;

  Vector defaultGridpoints() const override;
  Vector refineGridpoints(const Vector& gridpoints) const override;
  bool constantAccelerationOutput() const override {
    return m_outputType == OutputType::ConstAccel;
  }
  int requiredPathContinuity() const override { return hasThirdOrderConstraints() ? 2 : 1; }
  bool handleViolation(std::size_t c, Eigen::Index k, value_type theta, value_type r) override;
  void initLimitScale(std::size_t cid, Vector& scale) const override;

 private:
  bool hasThirdOrderConstraints() const {
    return !m_jointJerkConstraints.empty() || !m_generalThirdOrderConstraints.empty();
  }
  bool zeroDerivativeEnd(Eigen::Index e) const;
  bool onToolCurve(std::size_t cid) const;
  bool onTorqueRate(std::size_t cid) const;

  struct ThirdOrderParams {
    std::size_t cid;
    Vectors Fa, Fb, Fc, Fe, Fd, G;
  };

  // Sample point for the TimeOpt objective f(r) = sum w_q / sqrt(x(s_q)).
  struct ObjSample {
    Eigen::Index span;
    std::array<value_type, 4> b;  // basis weights on free controls (0 if control is fixed)
    value_type w;
  };

  // One-sided linear inequality: sum_{d=0}^3 a[d] * r[colStart + d] <= rhs.
  struct LinearRow {
    Eigen::Index colStart;
    std::array<value_type, 4> a;
    value_type rhs;
  };

  // Two-sided paired linear inequality sharing `a`: -rhsLo <= a^T r <= rhsHi.
  struct LinearPairRow {
    Eigen::Index colStart;
    std::array<value_type, 4> a;
    value_type rhsHi;
    value_type rhsLo;
  };

  // Staging structures for nonlinear 3rd-order rows before colStart-grouped SoA packing.
  struct StagedNlSample {
    Eigen::Index colStart;
    std::array<value_type, 4> b;
    std::size_t pairBegin;
    std::size_t pairEnd;
    std::size_t oneBegin;
    std::size_t oneEnd;
  };

  struct StagedNlPair {
    std::array<value_type, 4> p;
    value_type e = 0.0;
    value_type rhsHi = infty;
    value_type rhsLo = infty;
  };

  struct StagedNlOne {
    std::array<value_type, 4> p;
    value_type e = 0.0;
    value_type rhs = infty;
    value_type sign = 1.0;
  };

  // Shared endpoint QuinticSpline evaluation point (isStart, theta) grouping multiple rows.
  struct EndpointSample {
    bool isStart = true;  // true: [g_0, g_1] using (x_1, a_1); false: [g_{N-1}, g_N]
    bool zeroA0 = true;   // true: a0 = 0 at rest end; false: a0 = x / (2 D) at rest end
    Eigen::Index colStart = 0;
    std::array<value_type, 4> bx{};  // x_end = bx^T r
    std::array<value_type, 4> ba{};  // a_signed = ba^T r (>= 0)
    value_type D = 0.0;              // interval length
    value_type theta = 0.0;          // time fraction in [0, 1] (0 = rest end, 1 = interior knot)
    std::size_t rowBegin = 0;
    std::size_t rowEnd = 0;
  };

  // Scalar 2nd- or 3rd-order row evaluated at its owning EndpointSample.
  struct EndpointRow {
    bool isSecondOrder = false;  // true: Fa*sdd + Fb*sd^2 <= rhs; false: 3rd-order
    value_type Fa = 0.0, Fb = 0.0, Fc = 0.0, Fe = 0.0;
    value_type rhs = infty;
  };

  // Precomputed problem data for one TimeOpt solve (in scaled r coordinates).
  struct Problem {
    Eigen::Index nFree = 0;
    value_type xRef = 1.0;   // physical x = xRef * scaled_x
    value_type sSpan = 1.0;  // physical s_1 - s_0
    bool zeroEndA0 = false;
    bool zeroEndAN = false;
    detail::ClampedCubicBSpline spline;
    std::vector<ObjSample> obj;

    // Paired linear rows (-rhsLo <= a^T r <= rhsHi) sorted by colStart in SoA layout.
    std::vector<Eigen::Index> linPGroupBegin;
    std::vector<int32_t> linPCol;
    std::vector<value_type> linPA[4];
    std::vector<value_type> linPRhsHi;
    std::vector<value_type> linPRhsLo;
    Eigen::Index nLinP = 0;

    // One-sided linear rows (a^T r <= rhs) sorted by colStart in SoA layout.
    std::vector<Eigen::Index> lin1GroupBegin;
    std::vector<int32_t> lin1Col;
    std::vector<value_type> lin1A[4];
    std::vector<value_type> lin1Rhs;
    Eigen::Index nLin1 = 0;

    // Nonlinear 3rd-order samples sorted by colStart in SoA layout.
    std::vector<Eigen::Index> nlSmpGroupBegin;
    std::vector<int32_t> nlSmpCol;
    std::vector<value_type> nlSmpB[4];
    std::vector<Eigen::Index> nlSmpPBegin;
    std::vector<Eigen::Index> nlSmpPEnd;
    std::vector<Eigen::Index> nlSmp1Begin;
    std::vector<Eigen::Index> nlSmp1End;
    Eigen::Index nNlSmp = 0;

    // Paired nonlinear rows (-rhsLo <= sqrt(x) * (p^T r + e) <= rhsHi) in colStart SoA layout.
    std::vector<Eigen::Index> nlPGroupBegin;
    std::vector<int32_t> nlPCol;
    std::vector<int32_t> nlPSmp;
    std::vector<value_type> nlPB[4];
    std::vector<value_type> nlPP[4];
    std::vector<value_type> nlPE;
    std::vector<value_type> nlPRhsHi;
    std::vector<value_type> nlPRhsLo;
    Eigen::Index nNlP = 0;

    // One-sided nonlinear rows (sign * sqrt(x) * (p^T r + e) <= rhs) in colStart SoA layout.
    std::vector<Eigen::Index> nl1GroupBegin;
    std::vector<int32_t> nl1Col;
    std::vector<int32_t> nl1Smp;
    std::vector<value_type> nl1B[4];
    std::vector<value_type> nl1P[4];
    std::vector<value_type> nl1E;
    std::vector<value_type> nl1Rhs;
    std::vector<value_type> nl1Sign;
    Eigen::Index nNl1 = 0;

    // Endpoint QuinticSpline samples & rows (2nd- and 3rd-order).
    std::vector<EndpointSample> epSamples;
    std::vector<EndpointRow> epRows;
    Eigen::Index nEp = 0;

    // Variable upper bounds, static speed envelope, and 2nd-order forward-backward sweep seed
    // on free controls (scaled by xRef).
    Vector rUpper;
    Vector rEnv;
    Vector rSweep;
  };

  struct BuildContext;
  struct RetryCache;

  ReturnCode buildProblem(Problem& prob, bool& staticInfeasible, value_type& failPos);
  ReturnCode initSplineAndObjective(BuildContext& ctx);
  ReturnCode addGridSecondOrderConstraints(BuildContext& ctx);
  void buildLocalSpeedEnvelope(BuildContext& ctx) const;
  void collectInteriorSamples(BuildContext& ctx);
  ReturnCode addQuarterPointVelocityRows(BuildContext& ctx);
  bool addBuiltInSecondOrderRows(BuildContext& ctx, bool useLeftKnots);
  void addEndpointMonotonicityRows(BuildContext& ctx);
  static void packLinearRows(BuildContext& ctx);
  ReturnCode addThirdOrderConstraints(BuildContext& ctx);
  bool addThirdOrderAtPoint(BuildContext& ctx, Eigen::Index k, value_type s, Eigen::Index cs,
                            const std::array<value_type, 4>& b, const std::array<value_type, 4>& db,
                            const std::array<value_type, 4>& ddb, const Vector& dq,
                            const Vector& ddq, const Vector& dddq, std::size_t boundsIdx,
                            bool fromMidBounds, int sideFlag);
  static void packNonlinearRows(BuildContext& ctx);
  bool addEndpointQuinticConstraints(BuildContext& ctx, bool isStart);

  bool findInitialFeasible(const Problem& prob, Vector& r, bool& infeasible, value_type& failPos,
                           bool& closeStart, bool allowCoarse = true);
  bool tryCoarseWarmStart(const Problem& fineProb, Vector& rRefined);
  ReturnCode solveIPM(const Problem& prob, Vector& r, bool closeStart, value_type tolOverride = 0.0,
                      int maxIterOverride = 0);
  bool extractGridProfile(const Problem& prob, const Vector& r);
  void polishQuinticAccelerations(const Vector& xOut, Vector& aOut) const;

  // Map a B-spline span + 4 basis values onto free-control column window [colStart, colStart+4).
  static void mapToFreeControls(Eigen::Index span, Eigen::Index nFree,
                                const std::array<value_type, 4>& full, Eigen::Index& colStart,
                                std::array<value_type, 4>& mapped);

  TimeOptOptions m_options;
  std::vector<std::size_t> m_jointJerkConstraints;
  std::vector<std::size_t> m_generalThirdOrderConstraints;
  std::vector<ThirdOrderParams> m_thirdOrderParams;
  Vectors m_dddqStart, m_dddqEnd;
  bool m_hasCurveConstraints = false;
  int m_lastIterations = 0;

  // Extra violation fractions added by handleViolation for subsequent enforcement passes.
  std::vector<std::vector<value_type>> m_extraFractions;
  std::vector<std::vector<value_type>> m_sampledFractions;
  std::vector<std::array<std::pair<value_type, value_type>, 2>> m_pendingFractions;
  Eigen::Index m_cachedGridSize = 0;

  // Cached previous solution for warm-starting enforcement retries on the same grid.
  Vector m_prevR;
  Eigen::Index m_prevNFree = 0;
  value_type m_prevXRef = 1.0;

  // Cached geometry and per-node/per-interval constraint rows reused across same-grid retries.
  std::unique_ptr<RetryCache> m_retryCache;

  solver::BandedCholesky4 m_chol;
};

}  // namespace algorithm
}  // namespace vegam

#endif  // VEGAM_SRC_ALGORITHM_TIMEOPT_CORE_HPP
