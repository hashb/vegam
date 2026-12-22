// Portions of this file (the LinearConstraint canonical form) are derived
// from toppra
// (https://github.com/hungpham2511/toppra).
// Copyright (c) 2017 Hung Pham, MIT License; the license text is in the NOTICE
// file at the root of this repository.
// Modified for vegam.

#ifndef VEGAM_CONSTRAINT_HPP
#define VEGAM_CONSTRAINT_HPP

#include <ostream>
#include <typeinfo>
#include <vegam/vegam.hpp>

namespace vegam {

namespace detail {
struct ConstraintAccess;
}  // namespace detail

/// Canonical linear constraint interface (modeled on toppra, extended for third-order
/// constraints and output limit verification). Limits may vary with path position s; keep
/// the constraint object and callback state immutable while a solver references it.
///
/// Second-order canonical form at gridpoint s_i (u = sdd, x = sd^2):
///   `a_i u + b_i x + c_i = v_i`, `F_i v_i <= g_i`,
///   `xbound_i[0] <= x <= xbound_i[1]`, `ubound_i[0] <= u <= ubound_i[1]`.
class LinearConstraint {
 public:
  LinearConstraint(const LinearConstraint&) = default;
  LinearConstraint& operator=(const LinearConstraint&) = delete;

  /// Whether `F` and `g` are the same at every gridpoint.
  bool constantF() const { return m_constantF; }
  Eigen::Index nbConstraints() const { return m_k; }  ///< Rows of `F` (inequalities).
  Eigen::Index nbVariables() const { return m_m; }    ///< Size of `v` (columns of `F`).
  /// Whether the constraint has rows `F_i v <= g_i`.
  virtual bool hasLinearInequalities() const { return nbConstraints() > 0; }
  virtual bool hasUbounds() const { return m_hasUbounds; }  ///< Whether it bounds `u = sdd`.
  virtual bool hasXbounds() const { return m_hasXbounds; }  ///< Whether it bounds `x = sd^2`.

  /// Constraint order: 2 (velocity/acceleration/torque) or 3 (jerk/torque-rate).
  virtual int order() const { return 2; }
  /// Number of third-order inequality rows (0 for a second-order constraint).
  virtual Eigen::Index nbThirdOrderRows() const { return 0; }

  /// For order() == 3: evaluate `Fa sddd + Fb (sd sdd) + Fc sd^3 + Fe sd + Fd <= G` at path
  /// position `s` (limits may vary with `s`).
  virtual void computeThirdOrderParams(value_type s, const Vector& q, const Vector& dq,
                                       const Vector& ddq, const Vector& dddq, Vector& Fa,
                                       Vector& Fb, Vector& Fc, Vector& Fe, Vector& Fd,
                                       Vector& G) const;

  /// For order() == 3: evaluate one-sided rows at both ends of every interval (size 2 * N:
  /// index 2*k is interval start, 2*k+1 is interval end).
  virtual void computeThirdOrderIntervalParams(const GeometricPath& path, const Vector& gridpoints,
                                               const Vectors& q, const Vectors& dq,
                                               const Vectors& ddq, const Vectors& dddqStart,
                                               const Vectors& dddqEnd, Vectors& Fa, Vectors& Fb,
                                               Vectors& Fc, Vectors& Fe, Vectors& Fd,
                                               Vectors& G) const;

  /// Whether the constraint has a static (motion-independent) part, such as gravity, at the
  /// `gridpoints` of `path`. Override it when the static part does not show in the
  /// canonical coefficients (a nonzero `F c` is detected without it). Default: false.
  virtual bool hasStaticPart(const GeometricPath& /*path*/, const Vector& /*gridpoints*/) const {
    return false;
  }

  /// Limit ratios of a batch of samples: column `i` of `q..qddd` is the sample at path
  /// position `s[i]`. Set `ratios` to one row per bounded quantity and one column per sample,
  /// with non-negative entries (1.0 = on the bound). The default sets a single row of
  /// negative entries, which asks the solvers to check the discretized model only.
  virtual void limitRatios(const Eigen::Ref<const Vector>& s, const Eigen::Ref<const Matrix>& q,
                           const Eigen::Ref<const Matrix>& qd, const Eigen::Ref<const Matrix>& qdd,
                           const Eigen::Ref<const Matrix>& qddd, Matrix& ratios) const;

  /// Limit ratios along `traj` at `times` (rows = quantities, cols = times.size()).
  Matrix limitRatios(const Parameterizer& traj, const Vector& times) const;

  /// Largest limit ratio along `traj`, sampled at `samplesPerSegment` points per trajectory
  /// interval (NaN if any ratio is NaN; negative if the constraint has no limit ratios).
  /// Narrow changes between samples can be missed.
  value_type maxLimitRatio(const Parameterizer& traj, int samplesPerSegment = 16) const;

  /// Bitmask of trajectory derivatives read by `limitRatios()`.
  enum DerivativeMask : unsigned {
    kNeedQ = 1u << 0,
    kNeedQd = 1u << 1,
    kNeedQdd = 1u << 2,
    kNeedQddd = 1u << 3,
    kNeedAllDerivatives = kNeedQ | kNeedQd | kNeedQdd | kNeedQddd,
  };

  /// Bitmask of derivatives (`q`, `qd`, `qdd`, `qddd`) read by `limitRatios()`. Unneeded
  /// derivatives may be passed with 0 rows and `s.size()` columns during enforcement.
  virtual unsigned requiredDerivatives() const { return kNeedAllDerivatives; }

  /// Whether limits vary with path position `s` (default true for custom subclasses).
  virtual bool isPositionDependent() const { return true; }

  /// Write a description of the constraint (also used by `operator<<`).
  virtual std::ostream& print(std::ostream& os) const;

  virtual ~LinearConstraint() = default;

 protected:
  LinearConstraint(Eigen::Index k, Eigen::Index m, bool constantF, bool uBound, bool xBound)
      : m_k(k), m_m(m), m_constantF(constantF), m_hasUbounds(uBound), m_hasXbounds(xBound) {}

  virtual void computeParamsImpl(const GeometricPath& path, const Vector& gridpoints, Vectors& a,
                                 Vectors& b, Vectors& c, Matrices& F, Vectors& g, Bounds& ubound,
                                 Bounds& xbound) const = 0;

  /// Componentwise ratio of `value` to [lower, upper] into `ratios` (of the size of `value`;
  /// handles bounds excluding zero if set).
  static void boxRatios(const Eigen::Ref<const Vector>& value, const Vector& lower,
                        const Vector& upper, bool excludeZero, Eigen::Ref<Vector> ratios);

  /// Ratio of a norm `value` to its `limit`.
  static value_type normRatio(value_type value, value_type limit) {
    return value == 0 ? value_type(0) : limit > 0 ? value / limit : infty;
  }

  static bool limitsExcludeZero(const Vector& lower, const Vector& upper);

  /// Bounds on x = sd^2 for `lower <= w * sd <= upper`. Returns `(infty, 0)` when infeasible.
  static Bound velocityBound(const Vector& w, const Vector& lower, const Vector& upper);

  Eigen::Index m_k, m_m;
  bool m_constantF, m_hasUbounds, m_hasXbounds;

 private:
  friend struct detail::ConstraintAccess;  // The solvers evaluate computeParamsImpl through it.
};

inline std::ostream& operator<<(std::ostream& os, const LinearConstraint& lc) {
  return lc.print(os);
}

}  // namespace vegam

#endif  // VEGAM_CONSTRAINT_HPP
