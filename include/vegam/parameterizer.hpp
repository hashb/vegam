// Portions of this file (the Parameterizer interface) are derived from toppra
// (https://github.com/hungpham2511/toppra).
// Copyright (c) 2017 Hung Pham, MIT License; the license text is in the NOTICE
// file at the root of this repository.
// Modified for vegam.

#ifndef VEGAM_PARAMETERIZER_HPP
#define VEGAM_PARAMETERIZER_HPP

#include <vegam/geometric_path.hpp>
#include <vegam/state.hpp>
#include <vegam/vegam.hpp>

namespace vegam {

/// Output time-parameterized trajectory mapping time `t` in `[0, duration()]` to `q(t)`.
///
/// Evaluation accepts a small endpoint tolerance `tol = 1e-9 * max(duration(), 1)`: times in
/// `[-tol, duration() + tol]` clamp to `[0, duration()]`, preserving non-zero endpoint derivatives
/// on moving-end trajectories. Times strictly outside `[-tol, duration() + tol]` hold the start
/// or end position with zero derivatives (`qd = qdd = qddd = 0`).
///
/// Built-in parameterizers (ConstAccel, CubicSpline, QuinticSpline, Stationary) are immutable after
/// construction: concurrent read-only evaluation is lock-free and thread-safe. For real-time
/// control loops, use tryEvalDerivativesSingle() or tryEvalInto() (or evalDerivativesSingle() /
/// evalInto() when exceptions on programmer error are acceptable) with pre-sized buffers; keep
/// dropping the final ParameterizerPtr reference off the real-time thread so deallocation runs
/// outside the control loop.
class VEGAM_EXPORT Parameterizer {
 public:
  /// Construct from path velocities `vs` (sd = ds/dt) at `gridpoints`.
  Parameterizer(GeometricPathPtr path, const Vector& gridpoints, const Vector& vs);
  virtual ~Parameterizer() = default;

  /// @name Joint-space evaluation
  /// @{
  /// Derivative of the given order (0 = position) of q at time `t`.
  Vector evalSingle(value_type t, int order = 0) const;
  /// Non-allocating single-time, single-order evaluation into pre-sized `out`
  /// (configSize for order 0, dof for orders 1 to 3). Zero heap allocations for
  /// PiecewisePolyPath (any dof), and for allocation-free custom paths (orders 0 to 1 for any
  /// dof; orders 2 to 3 for dof <= 64). Throws std::invalid_argument on invalid `t`, `order`,
  /// or output size.
  void evalInto(value_type t, int order, Eigen::Ref<Vector> out) const;
  /// Derivative of the given order of q at each of `times`.
  Vectors eval(const Vector& times, int order = 0) const;
  /// Evaluate into columns of out, one per time (configSize rows for order 0, dof otherwise).
  void evalColumns(const Vector& times, int order, Eigen::Ref<Matrix> out) const;

  /// Evaluate q, qd, qdd, qddd at `times`, sharing path evaluations across orders.
  void evalDerivatives(const Vector& times, Vectors& q, Vectors& qd, Vectors& qdd,
                       Vectors& qddd) const;
  /// Column-matrix variant; optional `positions` receives s(t).
  void evalDerivatives(const Vector& times, Eigen::Ref<Matrix> q, Eigen::Ref<Matrix> qd,
                       Eigen::Ref<Matrix> qdd, Eigen::Ref<Matrix> qddd,
                       Vector* positions = nullptr) const;
  /// Single-time evaluation into pre-sized buffers (zero heap allocations for built-in
  /// parameterizers with PiecewisePolyPath or any allocation-free GeometricPath::evalInto).
  /// Throws std::invalid_argument on non-finite `t` or output buffer size mismatch.
  void evalDerivativesSingle(value_type t, Eigen::Ref<Vector> q, Eigen::Ref<Vector> qd,
                             Eigen::Ref<Vector> qdd, Eigen::Ref<Vector> qddd) const;
  /// Non-throwing real-time variant of evalInto(). Returns false without modifying `out` if
  /// `t` is non-finite, `order` is outside [0, 3], `out` has the wrong size, or evaluation fails
  /// (e.g., a custom subclass throws or produces non-finite values). Optional `intervalHint`
  /// accelerates sequential ticks to O(1) and is updated on success with the resolved interval.
  bool tryEvalInto(value_type t, int order, Eigen::Ref<Vector> out,
                   Eigen::Index* intervalHint = nullptr) const noexcept;
  /// Non-throwing real-time variant of evalDerivativesSingle(). Returns false without modifying
  /// outputs if `t` is non-finite, any buffer has the wrong size, or evaluation fails (e.g., a
  /// custom subclass throws or produces non-finite values). Optional `intervalHint` accelerates
  /// sequential ticks to O(1) and is updated on success with the resolved interval.
  bool tryEvalDerivativesSingle(value_type t, Eigen::Ref<Vector> q, Eigen::Ref<Vector> qd,
                                Eigen::Ref<Vector> qdd, Eigen::Ref<Vector> qddd,
                                Eigen::Index* intervalHint = nullptr) const noexcept;

  /// Position, velocity and acceleration at time `t` in `[0, duration()]` (with endpoint
  /// tolerance `tol = 1e-9 * max(duration(), 1)` clamped to `[0, duration()]`), for example as the
  /// start of a new planWaypoints() motion. Throws std::invalid_argument outside `[-tol, T + tol]`.
  JointState jointState(value_type t) const;

  /// Time grid used by sampleAtCycle, including the final sample.
  Vector cycleTimes(value_type dt) const;
  /// Sample from zero to duration() in steps of `dt` seconds. If the duration falls
  /// between ticks, the last sample is at duration() and the final step is shorter.
  /// Throws std::invalid_argument for requests exceeding one million samples.
  void sampleAtCycle(value_type dt, Vector& times, Vectors& q, Vectors& qd, Vectors& qdd,
                     Vectors& qddd) const;
  /// @}

  /// @name Path position s(t)
  /// @{
  /// Path position s(t) and its time derivatives sd, sdd, sddd at `times`.
  void evalPathPosition(const Vector& times, Vector& s, Vector& sd, Vector& sdd,
                        Vector& sddd) const;
  /// evalPathPosition() at a single time.
  void evalPathPositionSingle(value_type t, value_type& s, value_type& sd, value_type& sdd,
                              value_type& sddd) const;
  /// State along the path at time `t` in `[0, duration()]` (with endpoint tolerance
  /// `tol = 1e-9 * max(duration(), 1)` clamped to `[0, duration()]`), for example as the start of
  /// a new plan() motion on the same path. Throws std::invalid_argument outside `[-tol, T + tol]`.
  PathState pathState(value_type t) const;
  /// Earliest time at which s(t) reaches `s`.
  value_type timeAtPathPosition(value_type s) const { return timeAtPathPositionImpl(s); }
  /// timeAtPathPosition() of each of `positions`.
  Vector timesAtPathPositions(const Vector& positions) const;
  /// @}

  /// Arrival times [s] at each gridpoint in gridpoints().
  const Vector& times() const { return m_ts; }
  /// Arrival times [s] at the path's input waypoints. Empty if the path has none, or if the motion
  /// covers only a part of it: use timeAtPathPosition() then.
  Vector waypointTimes() const;
  /// Total duration [s].
  value_type duration() const { return m_ts[m_ts.size() - 1]; }
  Bound timeInterval() const { return Bound(0, duration()); }  ///< [0, duration()].

  int configSize() const { return m_configSize; }  ///< Size of a configuration q(t).
  int dof() const { return m_dof; }                ///< Size of the derivatives of q(t).
  const GeometricPathPtr& geometricPath() const { return m_path; }  ///< Path followed.
  /// Gridpoints (path positions) of the parameterization.
  const Vector& gridpoints() const { return m_gridpoints; }
  /// Path velocities at the gridpoints.
  const Vector& pathVelocities() const { return m_vs; }

  /// Whether the trajectory is well formed (finite times, increasing).
  bool validate() const;

 protected:
  /// @name Subclass hooks
  /// @{
  /// Required: s(t) and its time derivatives at `times` (resize the outputs).
  virtual void evalPathPositionImpl(const Vector& times, Vector& s, Vector& sd, Vector& sdd,
                                    Vector& sddd) const = 0;
  /// Optional: s(t) at one time. The default evaluates a batch of one.
  virtual void evalPathPositionSingleImpl(value_type t, value_type& s, value_type& sd,
                                          value_type& sdd, value_type& sddd) const;
  /// Optional: inverse of s(t). The default bisects between gridpoint times.
  virtual value_type timeAtPathPositionImpl(value_type s) const;
  /// Optional: extra checks for validate().
  virtual bool validateImpl() const { return true; }
  /// @}

  Eigen::Index findInterval(value_type t) const;
  Eigen::Index findInterval(value_type t, Eigen::Index hint) const;

  static Vector velocitiesFromSquared(const Vector& vsquared);

  int m_configSize = 0;
  int m_dof = 0;
  GeometricPathPtr m_path;
  Vector m_gridpoints;
  Vector m_vs;  // path velocities sd_k = sqrt(x_k)
  Vector m_ts;  // arrival times at the gridpoints; subclass constructors fill it
};

}  // namespace vegam

#endif  // VEGAM_PARAMETERIZER_HPP
