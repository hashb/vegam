#ifndef VEGAM_SRC_ALGORITHM_CERTTOPP_CORE_HPP
#define VEGAM_SRC_ALGORITHM_CERTTOPP_CORE_HPP

#include <cstdint>
#include <mutex>
#include <optional>
#include <vector>
#include <vegam/algorithm/certtopp.hpp>

#include "algorithm/core.hpp"
#include "solver/pentadiagonal_ipm.hpp"

namespace vegam {
namespace algorithm {

/// Internal implementation of algorithm::CertTOPP (Chen & Ding, arXiv:2612.21150).
class CertTOPPCore : public detail::AlgorithmCore {
 public:
  CertTOPPCore(const GeometricPathPtr& path, LinearConstraintPtrs constraints);
  ~CertTOPPCore() override;

  void setCertTOPPOptions(const CertTOPPOptions& options);
  std::optional<OptimalityCertificate> certificate() const;

  ParameterizerPtr makeParameterizer() const override;
  value_type currentDuration() const override;

 protected:
  bool usesReachability() const override { return false; }
  ReturnCode computeForwardPass() override { return ReturnCode::OK; }
  ReturnCode solveDirect() override;

  void configureAlgorithm(const PlanOptions& options) override;
  void evaluateThirdOrderConstraints(const detail::PathDerivativeCache& pathData) override;
  void checkModelRows(const Parameterizer& trajectory, std::size_t cid, value_type& worst) override;
  bool handleViolation(std::size_t c, Eigen::Index k, value_type theta, value_type r) override;
  value_type stationaryRowRatio(std::size_t cid, Eigen::Index i) const override;

  Vector defaultGridpoints() const override;
  Vector refineGridpoints(const Vector& gridpoints) const override;
  bool constantAccelerationOutput() const override {
    return m_outputType == OutputType::ConstAccel;
  }
  int requiredPathContinuity() const override { return hasThirdOrderConstraints() ? 2 : 1; }
  void initLimitScale(std::size_t cid, Vector& scale) const override;

 private:
  using IPM = solver::PentadiagonalIPM;

  bool hasThirdOrderConstraints() const {
    return !m_jointJerkConstraints.empty() || !m_generalThirdOrderConstraints.empty();
  }
  bool zeroDerivativeEnd(Eigen::Index e) const;
  bool onToolCurve(std::size_t cid) const;
  bool onTorqueRate(std::size_t cid) const;
  bool hasTorqueConstraint() const;

  struct ThirdOrderParams {
    std::size_t cid;
    Vectors Fa, Fb, Fc, Fe, Fd, G;
  };

  /// Lattice-structured subset of Problem (P) used by Appendix A greatest-element warm start.
  struct LatticeData {
    Eigen::Index n = 0;  // interior nodes N - 1
    Vector B;            // finite upper caps (scaled)

    // Pruned 2-sample monotone forward lines on interior segment k in [0, n-2]:
    //   x[k+1] <= m * x[k] + c   (m >= 0, c >= 0)
    std::vector<std::size_t> fwdBegin;
    std::vector<value_type> fwdM, fwdC;

    // Pruned 2-sample monotone backward lines on interior segment k in [0, n-2]:
    //   x[k] <= m * x[k+1] + c   (m >= 0, c >= 0)
    std::vector<std::size_t> bwdBegin;
    std::vector<value_type> bwdM, bwdC;

    // Per-axis regular N-side jerk constraints (c- > 0, c+ > 0, c0 < 0, J > 0) for the O(N)
    // single-axis lower convex hull and multi-axis policy iteration (Appendix A.B-C).
    struct AxisJerk {
      std::vector<uint8_t> isReg;             // size n
      std::vector<value_type> cm, c0, cp, J;  // size n (scaled)
      std::vector<value_type> dqAbs;          // size n + 2 (grid indices 0..N)
    };
    std::vector<AxisJerk> axes;
  };

  struct Problem : IPM::Problem {
    value_type xRef = 1.0;  // physical b = xRef * x
    bool zeroEndA0 = false;
    bool zeroEndAN = false;
    bool hasTorque = false;
    bool useBSpline = false;
    Eigen::Index bsOff0 = 0;  // 1 if free c_1 at start (zeroEndA0), else 0 (c_1 = alpha0 * c_2)
    Eigen::Index bsOffN = 0;  // 1 if free c_{N+1} at end (zeroEndAN), else 0
    LatticeData lattice;
  };

  struct BSplineKnotWeights {
    value_type wM = 0.0, w0 = 1.0, wP = 0.0;  // B(g_k)   = wM b_{k-1} + w0 b_k + wP b_{k+1}
    value_type dM = 0.0, d0 = 0.0, dP = 0.0;  // B'(g_k)  = dM b_{k-1} + d0 b_k + dP b_{k+1}
    value_type eM = 0.0, e0 = 0.0, eP = 0.0;  // B''(g_k) = eM b_{k-1} + e0 b_k + eP b_{k+1}
  };
  static BSplineKnotWeights bsplineKnotWeights(const Vector& deltas, Eigen::Index k,
                                               bool freeStart = true, bool freeEnd = true);
  static value_type grevilleDelta(const Vector& deltas, Eigen::Index k);

  ReturnCode buildProblem(Problem& prob, value_type& failPos);
  bool addEndpointQuinticConstraints(Problem& prob, bool isStart, value_type& failPos) const;
  bool addExtraViolationConstraints(Problem& prob, value_type& failPos) const;

  // Implemented in certtopp_init.cpp (Section IV + Appendix A + Lemma 2 + Phase-I fallback).
  static void forwardBackwardSweep(const LatticeData& lat, Vector& b);
  static void singleAxisHullPass(const LatticeData::AxisJerk& ax, const Vector& rho, Vector& b);
  static void solveFrozenLattice(const LatticeData& lat, const Vector& rho, const Vector& cap,
                                 Vector& out, int maxPolicySteps = 20);
  static Vector computeLatticeUpperBound(const LatticeData& lat);
  static bool hasNonPositiveRhs(const Problem& prob);
  static value_type maxFeasibleScale(const Problem& prob, const Vector& seed);
  bool findInitialFeasible(const Problem& prob, Vector& x, value_type& failPos,
                           value_type& warmScale);

  bool extractGridProfile(const Problem& prob, const Vector& x);
  void clearCertificate();

  struct CertSnapshot {
    IPM::Problem prob;
    Vector x;
    IPM::DualState duals;
  };

  CertTOPPOptions m_options;
  std::vector<std::size_t> m_jointJerkConstraints;
  std::vector<std::size_t> m_generalThirdOrderConstraints;
  std::vector<ThirdOrderParams> m_thirdOrderParams;
  Vectors m_dddqStart, m_dddqEnd;

  // Cached previous solution & limit scales for warm-starting and local-window retries.
  Vector m_prevX;
  Eigen::Index m_prevN = 0;
  value_type m_prevXRef = 1.0;
  std::vector<Vector> m_prevLimitScale;

  // Dynamic interior/knot violation samples collected by handleViolation() on the current grid.
  struct ExtraSample {
    std::size_t cid = 0;
    Eigen::Index k = 0;      // interval [g_k, g_{k+1}], or knot k when isKnot2nd is true
    value_type frac = 0.0;   // path fraction in (0, 1), or 0 when isKnot2nd is true
    bool isKnot2nd = false;  // true => exact 3-sample B-spline 2nd-order row at knot k
    bool hasDir = false;     // true => outer-approximation unit direction for ToolAccNorm
    Eigen::Vector3d dir = Eigen::Vector3d::Zero();
    int32_t next = -1;  // singly-linked list index per interval/knot in m_extraHead
    int solveIdx = -1;
    value_type ratio = 0.0;
    bool useRightKnot = false;
    value_type d2Alpha = 1.0;  // linear-B'' ratio B''(sEval) / B''(g_{kNode}) in [0, 1]
  };
  std::vector<ExtraSample> m_extraSamples;
  std::vector<int32_t> m_extraHead;
  std::size_t m_appliedExtraSamples = 0;
  std::vector<value_type> m_extraEpThetas[2];
  std::size_t m_appliedEpThetas[2] = {0, 0};

  // Same-grid 3-phase retry cache (skips rebuilding unchanged 2nd-order segments, 3rd-order rows,
  // and endpoint constraints during enforcement tightening retries).
  struct RowScaleTag {
    uint16_t cid = 0;
    int32_t k0 = 0;
    int32_t k1 = 0;
    int32_t k2 = 0;  // k2 == k1 for 2-knot min; k2 = k+1 for 3-knot continuous interior min
  };
  struct Seg2ndCache {
    value_type xLo0 = 0.0, xHi0 = infty, xLo1 = 0.0, xHi1 = infty;
    struct BoxUpd {
      int32_t varIdx = 0;
      bool isLower = false;
      value_type bound = infty;
    };
    std::vector<BoxUpd> boxUpds;
    std::vector<value_type> linPAm, linPAp, linPRhsHi, linPRhsLo, linPInvHi, linPInvLo;
    std::vector<value_type> lin1Am, lin1Ap, lin1Rhs, lin1Inv;
    std::vector<value_type> quad2Q0, quad2Q1, quad2Q2;
    std::vector<value_type> fwdM, fwdC, bwdM, bwdC;
  };
  struct RetryCache {
    bool valid = false;
    Eigen::Index gridN = 0;
    value_type xRef = 1.0;
    bool useBSpline = false;
    bool useEpQuintic = false;
    bool zeroEndA0 = false;
    bool zeroEndAN = false;
    bool canScale3rd = false;
    Eigen::Index bsOff0 = 0;
    Eigen::Index bsOffN = 0;
    std::vector<Vector> baseLimitScale;
    std::vector<Vector> segLimitScale;
    Vector midVelXHi;
    std::vector<Seg2ndCache> seg2nd;

    // Phase 1 (objective + box + 2nd-order)
    Vector w, xLower, xUpper;
    std::vector<int32_t> linPIdx, lin1Idx, lin3Idx, quad2Idx;
    std::vector<value_type> linPAm, linPAp, linPRhsHi, linPRhsLo, linPInvHi, linPInvLo;
    std::vector<value_type> lin1Am, lin1Ap, lin1Rhs, lin1Inv;
    std::vector<value_type> lin3Am, lin3A0, lin3Ap, lin3Rhs, lin3Inv;
    std::vector<value_type> quad2Q0, quad2Q1, quad2Q2;
    LatticeData lattice2nd;

    // Phase 2 (3rd-order)
    std::vector<int32_t> nlPIdx, nl1Idx, quad3Idx;
    std::vector<value_type> nlPCm, nlPC0, nlPCp, nlPE, nlPRhsHi, nlPRhsLo, nlPInvHi, nlPInvLo;
    std::vector<value_type> nl1Cm, nl1C0, nl1Cp, nl1E, nl1Rhs, nl1Inv, nl1Sign;
    std::vector<value_type> quad3Qmm, quad3Q00, quad3Qpp, quad3Qm0, quad3Qmp, quad3Q0p;
    std::vector<RowScaleTag> nlPTags, nl1Tags, quad3Tags;
    std::vector<LatticeData::AxisJerk> latticeAxes;

    // Phase 3 (endpoints + endpoint monotonicity rows)
    std::vector<IPM::EpSample> epSamples;
    std::vector<IPM::EpRow> epRows;
    std::vector<int32_t> epLin1Idx, epLin3Idx;
    std::vector<value_type> epLin1Am, epLin1Ap, epLin1Rhs, epLin1Inv;
    std::vector<value_type> epLin3Am, epLin3A0, epLin3Ap, epLin3Rhs, epLin3Inv;
  };
  RetryCache m_retryCache;

  IPM m_ipm;
  mutable std::mutex m_certMutex;
  mutable bool m_certComputed = false;
  mutable std::optional<OptimalityCertificate> m_certificate;
  mutable std::optional<CertSnapshot> m_certSnapshot;
  Vector m_certGrid;
  Vector m_certXPhys;
};

}  // namespace algorithm
}  // namespace vegam

#endif  // VEGAM_SRC_ALGORITHM_CERTTOPP_CORE_HPP
