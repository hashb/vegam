use crate::{Callback, Constraint, LimitFn};

#[cxx::bridge(namespace = "vegam::bindings")]
pub mod ffi {
    struct Row<'a> {
        values: &'a [f64],
    }

    enum BoundaryCond {
        NotAKnot,
        Clamped,
        Natural,
    }

    #[repr(i32)]
    enum Algorithm {
        Auto,
        #[rust_name = "Toppra"]
        TOPPRA,
        #[rust_name = "Toppra3"]
        TOPPRA3,
    }

    #[namespace = "vegam"]
    #[repr(i32)]
    enum OutputType {
        Default,
        ConstAccel,
        QuinticSpline,
    }

    #[namespace = "vegam"]
    #[repr(i32)]
    enum ReturnCode {
        #[rust_name = "Ok"]
        OK,
        #[rust_name = "Unknown"]
        ERR_UNKNOWN,
        #[rust_name = "FailControllable"]
        ERR_FAIL_CONTROLLABLE,
        #[rust_name = "FailForwardPass"]
        ERR_FAIL_FORWARD_PASS,
        #[rust_name = "Uninitialized"]
        ERR_UNINITIALIZED,
        #[rust_name = "FailFeasible"]
        ERR_FAIL_FEASIBLE,
        #[rust_name = "FailJerkRefinement"]
        ERR_FAIL_JERK_REFINEMENT,
        #[rust_name = "LimitsNotSatisfied"]
        ERR_LIMITS_NOT_SATISFIED,
        #[rust_name = "TargetDuration"]
        ERR_TARGET_DURATION,
        #[rust_name = "InvalidInput"]
        ERR_INVALID_INPUT,
    }

    /// Sampled limit checks and remedies applied to the output trajectory.
    #[derive(Clone, Debug, PartialEq)]
    struct LimitEnforcementOptions {
        enabled: bool,
        max_iterations: i32,
        tolerance: f64,
        grid_refinements: i32,
        uniform_slowdown: bool,
        samples_per_segment: i32,
    }

    /// Third-order refinement settings for the jerk-limited solver.
    #[derive(Clone, Debug, PartialEq)]
    struct Toppra3Options {
        max_iterations: i32,
        tolerance: f64,
        zero_end_acceleration: bool,
        stop_at_first_valid: bool,
    }

    /// Optional position bounds and solver settings for path smoothing.
    #[derive(Clone, Debug, PartialEq)]
    struct PathSmoothingOptions {
        samples: i32,
        max_iterations: i32,
        tolerance: f64,
        lower_bound: Vec<f64>,
        upper_bound: Vec<f64>,
    }

    /// Options for [`plan_waypoints`] and [`plan_waypoints_with`].
    #[derive(Clone, Debug, PartialEq)]
    struct ZuegigOptions {
        max_path_deviation: f64,
        duplicate_tolerance: f64,
        lower_bound: Vec<f64>,
        upper_bound: Vec<f64>,
        duration: f64,
        cycle_time: f64,
        smoothing_steps: i32,
    }

    /// Joint state at the start or the end of a [`plan_waypoints_between`] motion. Empty
    /// fields are zero, and an empty position is the first or last waypoint.
    /// [`Trajectory::joint_state`] returns the state of a trajectory.
    #[derive(Clone, Debug, Default, PartialEq)]
    struct JointState {
        /// One position per joint, added before the first or after the last waypoint.
        position: Vec<f64>,
        /// One velocity per joint.
        velocity: Vec<f64>,
        /// One acceleration per joint.
        acceleration: Vec<f64>,
    }

    struct RawPathState {
        position: OptionalValue,
        velocity: f64,
        acceleration: f64,
    }

    struct RawPlanOptions {
        algorithm: Algorithm,
        gridpoints: Vec<f64>,
        intervals: i32,
        enforcement: LimitEnforcementOptions,
        toppra3: Toppra3Options,
        duration: f64,
        cycle_time: f64,
        output: OutputType,
        fast_mode: bool,
    }

    enum Kind {
        Velocity,
        Acceleration,
        Jerk,
        Torque,
        TorqueRate,
        ToolVelocity,
        ToolAcceleration,
        ToolJerk,
        ToolVelocityNorm,
        ToolAccelerationNorm,
        ToolJerkNorm,
    }

    struct OptionalValue {
        present: bool,
        value: f64,
    }

    struct PathBounds {
        lower: Vec<f64>,
        upper: Vec<f64>,
    }

    struct RawResult {
        status: ReturnCode,
        message: String,
        trajectory: SharedPtr<Parameterizer>,
        gridpoints: Vec<f64>,
        path_velocities_squared: Vec<f64>,
        path_accelerations: Vec<f64>,
        max_limit_ratio: OptionalValue,
        limits_satisfied: bool,
        time_scaling: f64,
        minimum_duration: OptionalValue,
        stationary: bool,
        limiting_constraint: i32,
        limiting_position: OptionalValue,
        failure_position: OptionalValue,
        compute_time: f64,
        warnings: Vec<String>,
    }

    /// Joint state at one time. Each vector contains one value per joint.
    #[derive(Debug, Clone, PartialEq)]
    struct Sample {
        /// Seconds from the start of the trajectory.
        time: f64,
        /// Path position.
        s: f64,
        /// Joint positions.
        q: Vec<f64>,
        /// Joint velocities.
        qd: Vec<f64>,
        /// Joint accelerations.
        qdd: Vec<f64>,
        /// Joint jerks.
        qddd: Vec<f64>,
    }

    extern "Rust" {
        type Constraint;
        fn native(self: &Constraint) -> &SharedPtr<LinearConstraint>;
        type LimitFn;
        fn limits_at(self: &LimitFn, s: f64) -> Result<Vec<f64>>;
        type Callback;
        fn evaluate(
            self: &Callback,
            q: &[f64],
            qd: &[f64],
            qdd: &[f64],
            qddd: &[f64],
        ) -> Result<Vec<f64>>;
    }

    unsafe extern "C++" {
        include!("bridge.hpp");
        type Algorithm;
        #[namespace = "vegam"]
        type GeometricPath;
        #[namespace = "vegam"]
        type LinearConstraint;
        #[namespace = "vegam"]
        type Parameterizer;
        #[namespace = "vegam"]
        type OutputType;
        #[namespace = "vegam"]
        type ReturnCode;

        fn cubic_spline(
            points: &[Row],
            positions: &[f64],
            bc: BoundaryCond,
        ) -> Result<SharedPtr<GeometricPath>>;
        fn cubic_hermite(
            points: &[Row],
            derivatives: &[Row],
            positions: &[f64],
        ) -> Result<SharedPtr<GeometricPath>>;
        fn blended_waypoints(points: &[Row], tolerance: &[f64])
            -> Result<SharedPtr<GeometricPath>>;
        fn path_dof(path: &GeometricPath) -> usize;
        fn interval(path: &GeometricPath) -> [f64; 2];
        fn path_bounds(path: &GeometricPath) -> Result<PathBounds>;
        fn waypoint_positions(path: &GeometricPath) -> Vec<f64>;
        fn path_eval(path: &GeometricPath, s: f64, order: i32) -> Result<Vec<f64>>;
        fn smooth_path(
            path: &SharedPtr<GeometricPath>,
            tolerance: &[f64],
            options: &PathSmoothingOptions,
        ) -> Result<SharedPtr<GeometricPath>>;
        fn default_smoothing() -> PathSmoothingOptions;

        fn joint_limit(
            kind: Kind,
            lower: &[f64],
            upper: &[f64],
        ) -> Result<SharedPtr<LinearConstraint>>;
        fn varying_joint_limit(
            kind: Kind,
            dof: i32,
            callback: Box<LimitFn>,
        ) -> Result<SharedPtr<LinearConstraint>>;
        fn model_limit(
            kind: Kind,
            limits: &[f64],
            callback: Box<Callback>,
        ) -> Result<SharedPtr<LinearConstraint>>;
        fn constraint_order(constraint: &LinearConstraint) -> i32;
        fn default_options() -> RawPlanOptions;
        fn fast_plan_options() -> RawPlanOptions;
        fn strict_plan_options() -> RawPlanOptions;
        fn default_zuegig_options() -> ZuegigOptions;
        fn solve(
            path: &SharedPtr<GeometricPath>,
            constraints: &[Constraint],
            start: &RawPathState,
            end: &RawPathState,
            options: &RawPlanOptions,
        ) -> Result<RawResult>;
        fn plan_waypoints(
            points: &[Row],
            constraints: &[Constraint],
            start: &JointState,
            end: &JointState,
            options: &ZuegigOptions,
        ) -> Result<RawResult>;

        fn traj_dof(traj: &Parameterizer) -> usize;
        fn duration(traj: &Parameterizer) -> f64;
        fn geometric_path(traj: &Parameterizer) -> SharedPtr<GeometricPath>;
        fn times(traj: &Parameterizer) -> Vec<f64>;
        fn waypoint_times(traj: &Parameterizer) -> Vec<f64>;
        fn eval(traj: &Parameterizer, time: f64, order: i32) -> Result<Vec<f64>>;
        fn eval_into(traj: &Parameterizer, time: f64, order: i32, out: &mut [f64]) -> Result<()>;
        fn eval_derivatives_into(
            traj: &Parameterizer,
            time: f64,
            q: &mut [f64],
            qd: &mut [f64],
            qdd: &mut [f64],
            qddd: &mut [f64],
        ) -> Result<()>;
        fn try_eval_into(
            traj: &Parameterizer,
            time: f64,
            order: i32,
            out: &mut [f64],
            has_hint: bool,
            hint: &mut isize,
        ) -> bool;
        fn try_eval_derivatives_into(
            traj: &Parameterizer,
            time: f64,
            q: &mut [f64],
            qd: &mut [f64],
            qdd: &mut [f64],
            qddd: &mut [f64],
            has_hint: bool,
            hint: &mut isize,
        ) -> bool;
        fn eval_derivatives(traj: &Parameterizer, times: &[f64]) -> Result<Vec<Sample>>;
        fn sample_at_cycle(traj: &Parameterizer, dt: f64) -> Result<Vec<Sample>>;
        fn joint_state(traj: &Parameterizer, time: f64) -> Result<JointState>;
        fn path_state(traj: &Parameterizer, time: f64) -> Result<RawPathState>;
        fn time_at_path_position(traj: &Parameterizer, s: f64) -> Result<f64>;
    }
}
