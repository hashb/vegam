//! Timing of robot paths, from rest to rest or between moving states, using vegam's C++ planner.
//!
//! ```
//! use vegam::{plan, Constraint, Path};
//!
//! let path = Path::cubic_spline(&[[0.0, 0.0], [1.0, 0.5]])?;
//! let limits = [
//!     Constraint::joint_velocity(&[2.0; 2])?,
//!     Constraint::joint_acceleration(&[5.0; 2])?,
//!     Constraint::joint_jerk(&[30.0; 2])?,
//! ];
//! let result = plan(&path, &limits)?;
//! let samples = result.trajectory.sample_at_cycle(0.004)?;
//! assert_eq!(samples[0].q, [0.0, 0.0]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#[path = "ffi.rs"]
mod bridge;
mod constraints;

use bridge::ffi;
use constraints::{Callback, LimitFn};
use cxx::SharedPtr;
use std::fmt;

pub use constraints::Constraint;
pub use cxx::Exception as Error;
pub use ffi::{
    JointState, LimitEnforcementOptions, PathSmoothingOptions, Sample, Toppra3Options,
    ZuegigOptions,
};

/// Boundary condition applied at both ends of a cubic spline.
#[derive(Clone, Copy, Debug, Default, Hash, PartialEq, Eq)]
pub enum BoundaryCond {
    /// Continuous third derivative across the second and penultimate knots.
    #[default]
    NotAKnot,
    /// Zero first derivative at both endpoints.
    Clamped,
    /// Zero second derivative at both endpoints.
    Natural,
}

impl From<BoundaryCond> for ffi::BoundaryCond {
    fn from(bc: BoundaryCond) -> Self {
        match bc {
            BoundaryCond::NotAKnot => Self::NotAKnot,
            BoundaryCond::Clamped => Self::Clamped,
            BoundaryCond::Natural => Self::Natural,
        }
    }
}

/// Time-parameterization solver selected by [`plan`].
#[derive(Clone, Copy, Debug, Default, Hash, PartialEq, Eq)]
pub enum Algorithm {
    /// Use TOPPRA3 if any third-order constraint is present, TOPPRA otherwise.
    #[default]
    Auto,
    /// Second-order TOPP-RA solver.
    Toppra,
    /// Third-order jerk-limited TOPPRA3 solver.
    Toppra3,
}

impl From<Algorithm> for ffi::Algorithm {
    fn from(alg: Algorithm) -> Self {
        match alg {
            Algorithm::Auto => Self::Auto,
            Algorithm::Toppra => Self::Toppra,
            Algorithm::Toppra3 => Self::Toppra3,
        }
    }
}

impl From<ffi::Algorithm> for Algorithm {
    fn from(alg: ffi::Algorithm) -> Self {
        match alg {
            ffi::Algorithm::Auto => Self::Auto,
            ffi::Algorithm::Toppra => Self::Toppra,
            ffi::Algorithm::Toppra3 => Self::Toppra3,
            _ => Self::Auto,
        }
    }
}

/// Output trajectory parameterization type.
#[derive(Clone, Copy, Debug, Default, Hash, PartialEq, Eq)]
pub enum OutputType {
    /// Constant path acceleration for TOPPRA, quintic spline for TOPPRA3.
    #[default]
    Default,
    /// Constant path acceleration per grid interval.
    ConstAccel,
    /// C2 quintic time parameterization with continuous joint accelerations.
    QuinticSpline,
}

impl From<OutputType> for ffi::OutputType {
    fn from(output: OutputType) -> Self {
        match output {
            OutputType::Default => Self::Default,
            OutputType::ConstAccel => Self::ConstAccel,
            OutputType::QuinticSpline => Self::QuinticSpline,
        }
    }
}

impl From<ffi::OutputType> for OutputType {
    fn from(output: ffi::OutputType) -> Self {
        match output {
            ffi::OutputType::Default => Self::Default,
            ffi::OutputType::ConstAccel => Self::ConstAccel,
            ffi::OutputType::QuinticSpline => Self::QuinticSpline,
            _ => Self::Default,
        }
    }
}

/// Outcome of a planning call.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum ReturnCode {
    /// Planning succeeded.
    Ok,
    /// Unexpected failure (for example, an error or panic in a callback).
    Unknown,
    /// Constraints are infeasible along the path during the backward pass.
    FailControllable,
    /// Forward integration pass failed.
    FailForwardPass,
    /// Nothing computed yet.
    Uninitialized,
    /// Computing the feasible sets failed.
    FailFeasible,
    /// Jerk refinement found no profile satisfying third-order limits.
    FailJerkRefinement,
    /// Output still exceeds limits after enforcement; inspect `PlanError::best_attempt`.
    LimitsNotSatisfied,
    /// Requested duration is shorter than `minimum_duration`.
    TargetDuration,
    /// Invalid path, constraint, or option value.
    InvalidInput,
}

impl From<ffi::ReturnCode> for ReturnCode {
    fn from(code: ffi::ReturnCode) -> Self {
        match code {
            ffi::ReturnCode::Ok => Self::Ok,
            ffi::ReturnCode::Unknown => Self::Unknown,
            ffi::ReturnCode::FailControllable => Self::FailControllable,
            ffi::ReturnCode::FailForwardPass => Self::FailForwardPass,
            ffi::ReturnCode::Uninitialized => Self::Uninitialized,
            ffi::ReturnCode::FailFeasible => Self::FailFeasible,
            ffi::ReturnCode::FailJerkRefinement => Self::FailJerkRefinement,
            ffi::ReturnCode::LimitsNotSatisfied => Self::LimitsNotSatisfied,
            ffi::ReturnCode::TargetDuration => Self::TargetDuration,
            ffi::ReturnCode::InvalidInput => Self::InvalidInput,
            _ => Self::Unknown,
        }
    }
}

/// Planning settings. [`plan`] uses [`PlanOptions::default`] (same as [`PlanOptions::fast`]);
/// pass custom options with [`plan_with`].
#[derive(Clone, Debug, PartialEq)]
pub struct PlanOptions {
    /// Auto selects TOPPRA3 when any constraint is third order.
    pub algorithm: Algorithm,
    /// Explicit increasing path positions, including both endpoints.
    pub gridpoints: Vec<f64>,
    /// Uniform intervals. Leave at zero for automatic or explicit grids.
    pub intervals: i32,
    pub enforcement: LimitEnforcementOptions,
    pub toppra3: Toppra3Options,
    /// Target duration in seconds. Zero requests the fastest trajectory.
    pub duration: f64,
    /// Round duration up to a multiple of this period in seconds (zero disables).
    pub cycle_time: f64,
    pub output: OutputType,
    /// Enable fast-mode solver heuristics and torque/tool curve interpolation
    /// (`true` in [`PlanOptions::default`] and [`PlanOptions::fast`], `false` in [`PlanOptions::strict`]).
    pub fast_mode: bool,
}

impl PlanOptions {
    /// Return default fast-balanced planning options (equivalent to [`PlanOptions::default`]).
    #[must_use]
    pub fn fast() -> Self {
        ffi::fast_plan_options().into()
    }

    /// Return strict planning options prioritizing strict continuous-output
    /// limit adherence and solver convergence over solve speed.
    #[must_use]
    pub fn strict() -> Self {
        ffi::strict_plan_options().into()
    }

    #[must_use]
    pub fn with_algorithm(mut self, algorithm: Algorithm) -> Self {
        self.algorithm = algorithm;
        self
    }

    #[must_use]
    pub fn with_gridpoints(mut self, gridpoints: Vec<f64>) -> Self {
        self.gridpoints = gridpoints;
        self
    }

    #[must_use]
    pub fn with_intervals(mut self, intervals: i32) -> Self {
        self.intervals = intervals;
        self
    }

    #[must_use]
    pub fn with_enforcement(mut self, enforcement: LimitEnforcementOptions) -> Self {
        self.enforcement = enforcement;
        self
    }

    #[must_use]
    pub fn with_toppra3(mut self, toppra3: Toppra3Options) -> Self {
        self.toppra3 = toppra3;
        self
    }

    #[must_use]
    pub fn with_duration(mut self, duration: f64) -> Self {
        self.duration = duration;
        self
    }

    #[must_use]
    pub fn with_cycle_time(mut self, cycle_time: f64) -> Self {
        self.cycle_time = cycle_time;
        self
    }

    #[must_use]
    pub fn with_output(mut self, output: OutputType) -> Self {
        self.output = output;
        self
    }

    #[must_use]
    pub fn with_fast_mode(mut self, fast_mode: bool) -> Self {
        self.fast_mode = fast_mode;
        self
    }

    fn to_raw(&self) -> ffi::RawPlanOptions {
        ffi::RawPlanOptions {
            algorithm: self.algorithm.into(),
            gridpoints: self.gridpoints.clone(),
            intervals: self.intervals,
            enforcement: self.enforcement.clone(),
            toppra3: self.toppra3.clone(),
            duration: self.duration,
            cycle_time: self.cycle_time,
            output: self.output.into(),
            fast_mode: self.fast_mode,
        }
    }
}

impl From<ffi::RawPlanOptions> for PlanOptions {
    fn from(raw: ffi::RawPlanOptions) -> Self {
        Self {
            algorithm: raw.algorithm.into(),
            gridpoints: raw.gridpoints,
            intervals: raw.intervals,
            enforcement: raw.enforcement,
            toppra3: raw.toppra3,
            duration: raw.duration,
            cycle_time: raw.cycle_time,
            output: raw.output.into(),
            fast_mode: raw.fast_mode,
        }
    }
}

/// State along the path at the start or the end of a [`plan_between`] motion. The default is at
/// rest at the start or the end of the path. [`Trajectory::path_state`] returns the state of a
/// trajectory.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PathState {
    /// Path position. `None` is the start or the end of the path.
    pub position: Option<f64>,
    /// Path velocity ds/dt, not negative.
    pub velocity: f64,
    /// Path acceleration d²s/dt².
    pub acceleration: f64,
}

impl PathState {
    fn to_raw(self) -> ffi::RawPathState {
        ffi::RawPathState {
            position: ffi::OptionalValue {
                present: self.position.is_some(),
                value: self.position.unwrap_or_default(),
            },
            velocity: self.velocity,
            acceleration: self.acceleration,
        }
    }
}

fn rows(points: &[impl AsRef<[f64]>]) -> Vec<ffi::Row<'_>> {
    points
        .iter()
        .map(|p| ffi::Row { values: p.as_ref() })
        .collect()
}

/// An immutable geometric path. Clones share ownership of the native path
/// and can be shared across threads.
#[derive(Clone)]
pub struct Path(SharedPtr<ffi::GeometricPath>);

// SAFETY: `vegam::GeometricPath` instances created by this crate are immutable
// after construction and `std::shared_ptr` reference counting is atomic.
unsafe impl Send for Path {}
unsafe impl Sync for Path {}

impl fmt::Debug for Path {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Path")
            .field("dof", &self.dof())
            .field("interval", &self.interval())
            .finish()
    }
}

impl Path {
    fn from_raw(ptr: SharedPtr<ffi::GeometricPath>) -> Self {
        assert!(!ptr.is_null(), "native path pointer was null");
        Self(ptr)
    }

    /// Interpolate waypoints with a not-a-knot cubic spline on [0, 1].
    pub fn cubic_spline(points: &[impl AsRef<[f64]>]) -> Result<Self, Error> {
        Self::cubic_spline_with(points, &[], BoundaryCond::NotAKnot)
    }

    /// Use the given boundary condition at both ends. Empty positions select
    /// normalized chord lengths, otherwise supply one increasing position per row.
    pub fn cubic_spline_with(
        points: &[impl AsRef<[f64]>],
        positions: &[f64],
        bc: BoundaryCond,
    ) -> Result<Self, Error> {
        ffi::cubic_spline(&rows(points), positions, bc.into()).map(Self::from_raw)
    }

    /// Interpolate waypoints and their specified derivatives dq/ds.
    pub fn cubic_hermite_spline(
        points: &[impl AsRef<[f64]>],
        derivatives: &[impl AsRef<[f64]>],
        positions: &[f64],
    ) -> Result<Self, Error> {
        ffi::cubic_hermite(&rows(points), &rows(derivatives), positions).map(Self::from_raw)
    }

    /// Join straight segments with smooth blends. Supply one positive
    /// tolerance for all joints or one per joint.
    pub fn blended_waypoints(
        points: &[impl AsRef<[f64]>],
        tolerance: &[f64],
    ) -> Result<Self, Error> {
        ffi::blended_waypoints(&rows(points), tolerance).map(Self::from_raw)
    }

    /// Number of joints.
    pub fn dof(&self) -> usize {
        ffi::path_dof(&self.0)
    }

    /// Starting and ending path positions.
    pub fn interval(&self) -> [f64; 2] {
        ffi::interval(&self.0)
    }

    /// Exact attained per-joint `(lower, upper)` position range over
    /// [`Self::interval`], computed analytically per segment (not sampled).
    pub fn bounds(&self) -> (Vec<f64>, Vec<f64>) {
        let b = ffi::path_bounds(&self.0).expect("Rust Path is always a PiecewisePolyPath");
        (b.lower, b.upper)
    }

    /// Original waypoint positions, possibly coincident. Empty if unavailable.
    pub fn waypoint_positions(&self) -> Vec<f64> {
        ffi::waypoint_positions(&self.0)
    }

    /// Evaluate q(s) for order zero or a derivative with respect to s.
    pub fn eval(&self, s: f64, order: i32) -> Result<Vec<f64>, Error> {
        ffi::path_eval(&self.0, s, order)
    }

    /// Smooth the path within a tube around it, keeping its endpoints and end
    /// derivatives. Supply one tolerance for all joints or one per joint; zero
    /// keeps a joint exact. Plan on the returned path to round corners.
    pub fn smooth(&self, tolerance: &[f64], options: &PathSmoothingOptions) -> Result<Self, Error> {
        ffi::smooth_path(&self.0, tolerance, options).map(Self::from_raw)
    }
}

/// An owned time-parameterized path. Cloning shares the native trajectory
/// and can be shared across threads.
///
/// Evaluation uses endpoint tolerance `tol = 1e-9 * max(duration, 1)`: times in
/// `[-tol, duration + tol]` clamp to `[0, duration]` (preserving moving-end derivatives),
/// while times strictly outside hold the endpoint position with zero derivatives.
#[derive(Clone)]
pub struct Trajectory(SharedPtr<ffi::Parameterizer>);

// SAFETY: `vegam::Parameterizer` instances returned by `plan()` are immutable
// after construction and `std::shared_ptr` reference counting is atomic.
unsafe impl Send for Trajectory {}
unsafe impl Sync for Trajectory {}

impl fmt::Debug for Trajectory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Trajectory")
            .field("dof", &self.dof())
            .field("duration", &self.duration())
            .finish()
    }
}

impl Trajectory {
    fn from_raw(ptr: SharedPtr<ffi::Parameterizer>) -> Self {
        assert!(!ptr.is_null(), "native trajectory pointer was null");
        Self(ptr)
    }

    /// Number of joints.
    pub fn dof(&self) -> usize {
        ffi::traj_dof(&self.0)
    }

    /// Total duration in seconds.
    pub fn duration(&self) -> f64 {
        ffi::duration(&self.0)
    }

    /// Underlying geometric path followed by the trajectory.
    pub fn geometric_path(&self) -> Path {
        Path::from_raw(ffi::geometric_path(&self.0))
    }

    /// Arrival times at the parameterization gridpoints.
    pub fn times(&self) -> Vec<f64> {
        ffi::times(&self.0)
    }

    /// Arrival times in seconds at the path's input waypoints (empty if unavailable).
    pub fn waypoint_times(&self) -> Vec<f64> {
        ffi::waypoint_times(&self.0)
    }

    /// Evaluate position, velocity, acceleration or jerk (orders 0 to 3).
    pub fn eval(&self, time: f64, order: i32) -> Result<Vec<f64>, Error> {
        ffi::eval(&self.0, time, order)
    }

    /// Write a single position, velocity, acceleration, or jerk (orders 0 to 3) into `out`
    /// (length [`Self::dof`]).
    pub fn eval_into(&self, time: f64, order: i32, out: &mut [f64]) -> Result<(), Error> {
        ffi::eval_into(&self.0, time, order, out)
    }

    /// Write a single joint state to reusable buffers, each of length [`Self::dof`].
    pub fn eval_derivatives_into(
        &self,
        time: f64,
        q: &mut [f64],
        qd: &mut [f64],
        qdd: &mut [f64],
        qddd: &mut [f64],
    ) -> Result<(), Error> {
        ffi::eval_derivatives_into(&self.0, time, q, qd, qdd, qddd)
    }

    /// Non-throwing real-time variant of [`Self::eval_into`]. Returns `false` without modifying
    /// `out` if `time` is non-finite, `order` is outside `0..=3`, `out` has the wrong length, or
    /// evaluation fails. Optional `interval_hint` accelerates sequential ticks to O(1) and is
    /// updated on success.
    pub fn try_eval_into(
        &self,
        time: f64,
        order: i32,
        out: &mut [f64],
        interval_hint: Option<&mut usize>,
    ) -> bool {
        match interval_hint {
            Some(h) => {
                let mut hint = (*h).min(isize::MAX as usize) as isize;
                let ok = ffi::try_eval_into(&self.0, time, order, out, &mut hint);
                if ok && hint >= 0 {
                    *h = hint as usize;
                }
                ok
            }
            None => {
                let mut hint = -1isize;
                ffi::try_eval_into(&self.0, time, order, out, &mut hint)
            }
        }
    }

    /// Non-throwing real-time variant of [`Self::eval_derivatives_into`]. Returns `false` without
    /// modifying outputs if `time` is non-finite, any buffer has the wrong length, or evaluation
    /// fails. Optional `interval_hint` accelerates sequential ticks to O(1) and is updated on
    /// success.
    pub fn try_eval_derivatives_into(
        &self,
        time: f64,
        q: &mut [f64],
        qd: &mut [f64],
        qdd: &mut [f64],
        qddd: &mut [f64],
        interval_hint: Option<&mut usize>,
    ) -> bool {
        match interval_hint {
            Some(h) => {
                let mut hint = (*h).min(isize::MAX as usize) as isize;
                let ok = ffi::try_eval_derivatives_into(&self.0, time, q, qd, qdd, qddd, &mut hint);
                if ok && hint >= 0 {
                    *h = hint as usize;
                }
                ok
            }
            None => {
                let mut hint = -1isize;
                ffi::try_eval_derivatives_into(&self.0, time, q, qd, qdd, qddd, &mut hint)
            }
        }
    }

    /// Evaluate position through jerk at each supplied time in seconds.
    pub fn eval_derivatives(&self, times: &[f64]) -> Result<Vec<Sample>, Error> {
        ffi::eval_derivatives(&self.0, times)
    }

    /// Sample at period dt in seconds, including both endpoints. The final
    /// step can be shorter. At most one million samples are allowed.
    pub fn sample_at_cycle(&self, dt: f64) -> Result<Vec<Sample>, Error> {
        ffi::sample_at_cycle(&self.0, dt)
    }

    /// Joint state at one time in seconds, to continue this trajectory with
    /// [`plan_waypoints_between`]. Times within `1e-9 * max(duration, 1)` of `[0, duration]`
    /// clamp to the interval; times further outside are an error.
    pub fn joint_state(&self, time: f64) -> Result<JointState, Error> {
        ffi::joint_state(&self.0, time)
    }

    /// State along the path at one time in seconds, to continue this trajectory on the same path
    /// with [`plan_between`]. Times within `1e-9 * max(duration, 1)` of `[0, duration]` clamp to
    /// the interval; times further outside are an error.
    pub fn path_state(&self, time: f64) -> Result<PathState, Error> {
        let raw = ffi::path_state(&self.0, time)?;
        Ok(PathState {
            position: raw.position.into(),
            velocity: raw.velocity,
            acceleration: raw.acceleration,
        })
    }

    /// Earliest time in seconds when the trajectory reaches path position s.
    pub fn time_at_path_position(&self, s: f64) -> Result<f64, Error> {
        ffi::time_at_path_position(&self.0, s)
    }
}

impl Default for PlanOptions {
    fn default() -> Self {
        ffi::default_options().into()
    }
}

impl Default for LimitEnforcementOptions {
    fn default() -> Self {
        ffi::default_options().enforcement
    }
}

impl Default for PathSmoothingOptions {
    fn default() -> Self {
        ffi::default_smoothing()
    }
}

impl Default for Toppra3Options {
    fn default() -> Self {
        ffi::default_options().toppra3
    }
}

impl ZuegigOptions {
    #[must_use]
    pub fn with_max_path_deviation(mut self, max_path_deviation: f64) -> Self {
        self.max_path_deviation = max_path_deviation;
        self
    }

    #[must_use]
    pub fn with_duplicate_tolerance(mut self, duplicate_tolerance: f64) -> Self {
        self.duplicate_tolerance = duplicate_tolerance;
        self
    }

    #[must_use]
    pub fn with_lower_bound(mut self, lower_bound: Vec<f64>) -> Self {
        self.lower_bound = lower_bound;
        self
    }

    #[must_use]
    pub fn with_upper_bound(mut self, upper_bound: Vec<f64>) -> Self {
        self.upper_bound = upper_bound;
        self
    }

    #[must_use]
    pub fn with_duration(mut self, duration: f64) -> Self {
        self.duration = duration;
        self
    }

    #[must_use]
    pub fn with_cycle_time(mut self, cycle_time: f64) -> Self {
        self.cycle_time = cycle_time;
        self
    }

    #[must_use]
    pub fn with_smoothing_steps(mut self, smoothing_steps: i32) -> Self {
        self.smoothing_steps = smoothing_steps;
        self
    }
}

impl Default for ZuegigOptions {
    fn default() -> Self {
        ffi::default_zuegig_options()
    }
}

/// Native solver diagnostics. Optional values are absent when unavailable.
#[derive(Debug, Clone, PartialEq)]
pub struct Diagnostics {
    pub gridpoints: Vec<f64>,
    pub path_velocities_squared: Vec<f64>,
    pub path_accelerations: Vec<f64>,
    pub max_limit_ratio: Option<f64>,
    /// True when verification ran and all checked limits held.
    pub limits_satisfied: bool,
    pub time_scaling: f64,
    /// Minimum duration in seconds before target duration and controller cycle adjustments.
    pub minimum_duration: Option<f64>,
    pub stationary: bool,
    /// Zero-based index in the constraint slice.
    pub limiting_constraint: Option<usize>,
    pub limiting_position: Option<f64>,
    pub failure_position: Option<f64>,
    pub compute_time: f64,
    pub warnings: Vec<String>,
    /// Error and diagnostic messages, including the remedies applied.
    pub message: String,
}

impl Default for Diagnostics {
    fn default() -> Self {
        Self {
            gridpoints: Vec::new(),
            path_velocities_squared: Vec::new(),
            path_accelerations: Vec::new(),
            max_limit_ratio: None,
            limits_satisfied: false,
            time_scaling: 1.0,
            minimum_duration: None,
            stationary: false,
            limiting_constraint: None,
            limiting_position: None,
            failure_position: None,
            compute_time: 0.0,
            warnings: Vec::new(),
            message: String::new(),
        }
    }
}

impl From<ffi::OptionalValue> for Option<f64> {
    fn from(v: ffi::OptionalValue) -> Self {
        v.present.then_some(v.value)
    }
}

/// A successful plan: the trajectory and solver diagnostics.
#[derive(Debug)]
pub struct Plan {
    /// Time-parameterized trajectory.
    pub trajectory: Trajectory,
    /// Solver diagnostics, limit-check summary and messages.
    pub data: Diagnostics,
}

/// A failed solve. Its `best_attempt`, if any, can exceed limits or miss a
/// requested duration and is provided for inspection only.
#[derive(Debug)]
pub struct PlanError {
    /// Native failure status code.
    pub status: ReturnCode,
    /// Solver diagnostics gathered before failure, including the message.
    pub data: Box<Diagnostics>,
    /// Best attempt on [`ReturnCode::LimitsNotSatisfied`] or [`ReturnCode::TargetDuration`].
    pub best_attempt: Option<Trajectory>,
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = self.data.message.trim_end();
        if msg.is_empty() {
            write!(f, "{:?}", self.status)
        } else {
            write!(f, "{:?}: {msg}", self.status)
        }
    }
}

impl std::error::Error for PlanError {}

fn plan_from_raw(r: ffi::RawResult) -> Result<Plan, PlanError> {
    let status: ReturnCode = r.status.into();
    let data = Diagnostics {
        gridpoints: r.gridpoints,
        path_velocities_squared: r.path_velocities_squared,
        path_accelerations: r.path_accelerations,
        max_limit_ratio: r.max_limit_ratio.into(),
        limits_satisfied: r.limits_satisfied,
        time_scaling: r.time_scaling,
        minimum_duration: r.minimum_duration.into(),
        stationary: r.stationary,
        limiting_constraint: r.limiting_constraint.try_into().ok(),
        limiting_position: r.limiting_position.into(),
        failure_position: r.failure_position.into(),
        compute_time: r.compute_time,
        warnings: r.warnings,
        message: r.message,
    };
    if status != ReturnCode::Ok {
        return Err(PlanError {
            status,
            data: Box::new(data),
            best_attempt: (!r.trajectory.is_null()).then(|| Trajectory::from_raw(r.trajectory)),
        });
    }
    if r.trajectory.is_null() {
        return Err(PlanError {
            status: ReturnCode::Unknown,
            data: Box::new(Diagnostics {
                message: "Native planner returned Ok without a trajectory.".into(),
                ..data
            }),
            best_attempt: None,
        });
    }
    Ok(Plan {
        trajectory: Trajectory::from_raw(r.trajectory),
        data,
    })
}

fn bridge_error(err: Error) -> PlanError {
    PlanError {
        status: ReturnCode::Unknown,
        data: Box::new(Diagnostics {
            message: err.to_string(),
            ..Diagnostics::default()
        }),
        best_attempt: None,
    }
}

/// Plan a rest-to-rest move using [`PlanOptions::fast`] defaults.
/// Use [`plan_with`] to pass custom [`PlanOptions`].
pub fn plan(path: &Path, constraints: &[Constraint]) -> Result<Plan, PlanError> {
    plan_with(path, constraints, &PlanOptions::fast())
}

/// Plan a rest-to-rest move with explicit [`PlanOptions`]. Solver failures retain
/// the native status and diagnostics.
pub fn plan_with(
    path: &Path,
    constraints: &[Constraint],
    options: &PlanOptions,
) -> Result<Plan, PlanError> {
    plan_between(
        path,
        constraints,
        &PathState::default(),
        &PathState::default(),
        options,
    )
}

/// Like [`plan_with`], but the motion starts and ends with the given states along the path.
///
/// States outside the limits return [`ReturnCode::InvalidInput`]. So does a target `duration` or
/// `cycle_time` with a start or end that moves. When no motion between the states stays within the
/// limits, the code is that of the failed solve. TOPPRA with its default
/// [`OutputType::ConstAccel`] ignores the acceleration of the states.
///
/// ```
/// use vegam::{plan, plan_between, Constraint, Path, PathState, PlanOptions};
///
/// let path = Path::cubic_spline(&[[0.0, 0.0], [0.5, 1.0], [1.0, 0.0]])?;
/// let limits = [
///     Constraint::joint_velocity(&[2.0, 2.0])?,
///     Constraint::joint_acceleration(&[5.0, 5.0])?,
/// ];
/// let running = plan(&path, &limits)?.trajectory;
/// // Plan again from 0.3 s on, without stopping.
/// let start = running.path_state(0.3)?;
/// let next = plan_between(&path, &limits, &start, &PathState::default(), &PlanOptions::fast())?;
/// assert!((next.trajectory.duration() - (running.duration() - 0.3)).abs() < 0.01);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn plan_between(
    path: &Path,
    constraints: &[Constraint],
    start: &PathState,
    end: &PathState,
    options: &PlanOptions,
) -> Result<Plan, PlanError> {
    let r = ffi::solve(
        &path.0,
        constraints,
        &start.to_raw(),
        &end.to_raw(),
        &options.to_raw(),
    )
    .map_err(bridge_error)?;
    plan_from_raw(r)
}

/// Plan a rest-to-rest trajectory interpolating `points` (backed by zuegig)
/// using default [`ZuegigOptions`].
///
/// Accepts constant or position-dependent (stepped, scaled, or varying) joint
/// velocity and acceleration constraints (symmetric or asymmetric with
/// `lower < 0 < upper`) and symmetric joint jerk constraints. Multiple constraints
/// of the same type are intersected. Per-waypoint arrival times are available via
/// [`Trajectory::waypoint_times`].
///
/// Position-dependent limits are best effort, see the
/// [zuegig guide](https://docs.vegam.fyi/guide/zuegig.html#position-dependent-limits). Post-solve
/// verification populates `data.limits_satisfied` and `data.max_limit_ratio`; if a
/// position-dependent limit is violated, `plan_waypoints` still returns `Ok` with a warning, so
/// check `data.limits_satisfied`.
pub fn plan_waypoints(
    points: &[impl AsRef<[f64]>],
    constraints: &[Constraint],
) -> Result<Plan, PlanError> {
    plan_waypoints_with(points, constraints, &ZuegigOptions::default())
}

/// Plan a rest-to-rest trajectory interpolating `points` with explicit
/// [`ZuegigOptions`]. Invalid or unsupported constraints return
/// [`ReturnCode::InvalidInput`]; a target duration shorter than
/// `minimum_duration` returns [`ReturnCode::TargetDuration`] with the unscaled
/// trajectory as the best attempt.
pub fn plan_waypoints_with(
    points: &[impl AsRef<[f64]>],
    constraints: &[Constraint],
    options: &ZuegigOptions,
) -> Result<Plan, PlanError> {
    let rest = JointState::default();
    plan_waypoints_between(points, constraints, &rest, &rest, options)
}

/// Like [`plan_waypoints_with`], but the motion starts and ends with the given joint states.
///
/// A state with a position is added before the first or after the last waypoint, or replaces that
/// waypoint if it is at the same position. States outside the velocity or acceleration limits, or
/// within them but certain to cross one, return [`ReturnCode::InvalidInput`]. So does a target
/// `duration` or `cycle_time` with a start or end that moves. [`ReturnCode::FailFeasible`] means
/// that no motion was found.
///
/// ```
/// use vegam::{plan_waypoints, plan_waypoints_between, Constraint, JointState, ZuegigOptions};
///
/// let limits = [
///     Constraint::joint_velocity(&[2.0, 2.0])?,
///     Constraint::joint_acceleration(&[5.0, 5.0])?,
///     Constraint::joint_jerk(&[50.0, 50.0])?,
/// ];
/// let running = plan_waypoints(&[[0.0, 0.0], [1.0, 0.5]], &limits)?.trajectory;
/// // Head for a new goal from 0.3 s on, without stopping.
/// let start = running.joint_state(0.3)?;
/// let goal = [[0.2, 0.9]];
/// let rest = JointState::default();
/// let next = plan_waypoints_between(&goal, &limits, &start, &rest, &ZuegigOptions::default())?;
/// assert_eq!(next.trajectory.joint_state(0.0)?.position, start.position);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn plan_waypoints_between(
    points: &[impl AsRef<[f64]>],
    constraints: &[Constraint],
    start: &JointState,
    end: &JointState,
    options: &ZuegigOptions,
) -> Result<Plan, PlanError> {
    let r = ffi::plan_waypoints(&rows(points), constraints, start, end, options)
        .map_err(bridge_error)?;
    plan_from_raw(r)
}
