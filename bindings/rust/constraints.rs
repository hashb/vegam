use crate::{
    ffi::{self, Kind},
    Error,
};
use cxx::SharedPtr;
use std::{
    any::Any,
    fmt,
    panic::{catch_unwind, AssertUnwindSafe},
};

type Model = dyn Fn(&[f64], &[f64], &[f64], &[f64]) -> Result<Vec<f64>, String> + Send + Sync;
pub(crate) struct Callback(Box<Model>);

pub(crate) struct LimitFn(Box<dyn Fn(f64) -> Result<Vec<f64>, String> + Send + Sync>);

fn panic_message(kind: &str, payload: Box<dyn Any + Send>) -> String {
    if let Some(msg) = payload.downcast_ref::<&str>() {
        format!("Rust {kind} callback panicked: {msg}")
    } else if let Some(msg) = payload.downcast_ref::<String>() {
        format!("Rust {kind} callback panicked: {msg}")
    } else {
        format!("Rust {kind} callback panicked")
    }
}

impl LimitFn {
    pub(crate) fn limits_at(&self, s: f64) -> Result<Vec<f64>, String> {
        catch_unwind(AssertUnwindSafe(|| (self.0)(s)))
            .unwrap_or_else(|payload| Err(panic_message("limit", payload)))
    }
}

impl Callback {
    pub(crate) fn evaluate(
        &self,
        q: &[f64],
        qd: &[f64],
        qdd: &[f64],
        qddd: &[f64],
    ) -> Result<Vec<f64>, String> {
        // Unwinding through CXX would abort the process. Report a failed
        // callback through the same channel as an explicit model error.
        catch_unwind(AssertUnwindSafe(|| (self.0)(q, qd, qdd, qddd)))
            .unwrap_or_else(|payload| Err(panic_message("model", payload)))
    }
}

/// A joint or tool constraint. Clones share ownership of the native constraint
/// and can be shared across threads. Model callbacks must be `Send + Sync`,
/// are owned by the constraint, and run synchronously during planning.
#[derive(Clone)]
pub struct Constraint(SharedPtr<ffi::LinearConstraint>);

// SAFETY: `vegam::LinearConstraint` instances constructed by this crate are
// immutable after construction, all owned Rust callbacks are `Send + Sync`,
// and `std::shared_ptr` reference counting is atomic.
unsafe impl Send for Constraint {}
unsafe impl Sync for Constraint {}

impl fmt::Debug for Constraint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Constraint")
            .field("order", &ffi::constraint_order(&self.0))
            .finish_non_exhaustive()
    }
}

impl Constraint {
    fn from_raw(ptr: SharedPtr<ffi::LinearConstraint>) -> Self {
        assert!(!ptr.is_null(), "native constraint pointer was null");
        Self(ptr)
    }

    pub(crate) fn native(&self) -> &SharedPtr<ffi::LinearConstraint> {
        &self.0
    }

    fn symmetric(kind: Kind, limit: &[f64]) -> Result<Self, Error> {
        let lower: Vec<_> = limit.iter().map(|x| -x).collect();
        ffi::joint_limit(kind, &lower, limit).map(Self::from_raw)
    }

    /// Symmetric velocity limits, one per joint.
    pub fn joint_velocity(limit: &[f64]) -> Result<Self, Error> {
        Self::symmetric(Kind::Velocity, limit)
    }

    /// Symmetric acceleration limits, one per joint.
    pub fn joint_acceleration(limit: &[f64]) -> Result<Self, Error> {
        Self::symmetric(Kind::Acceleration, limit)
    }

    /// Symmetric jerk limits, one per joint. Selects TOPPRA3 in automatic mode.
    pub fn joint_jerk(limit: &[f64]) -> Result<Self, Error> {
        Self::symmetric(Kind::Jerk, limit)
    }

    /// Signed lower and upper velocity limits per joint.
    pub fn joint_velocity_bounds(lower: &[f64], upper: &[f64]) -> Result<Self, Error> {
        ffi::joint_limit(Kind::Velocity, lower, upper).map(Self::from_raw)
    }

    /// Signed lower and upper acceleration limits per joint.
    pub fn joint_acceleration_bounds(lower: &[f64], upper: &[f64]) -> Result<Self, Error> {
        ffi::joint_limit(Kind::Acceleration, lower, upper).map(Self::from_raw)
    }

    /// Signed lower and upper jerk limits per joint.
    pub fn joint_jerk_bounds(lower: &[f64], upper: &[f64]) -> Result<Self, Error> {
        ffi::joint_limit(Kind::Jerk, lower, upper).map(Self::from_raw)
    }

    fn varying(
        kind: Kind,
        dof: usize,
        limits: impl Fn(f64) -> Result<Vec<f64>, String> + Send + Sync + 'static,
    ) -> Result<Self, Error> {
        let dof = i32::try_from(dof).unwrap_or(-1);
        ffi::varying_joint_limit(kind, dof, Box::new(LimitFn(Box::new(limits)))).map(Self::from_raw)
    }

    /// Symmetric per-joint velocity limits as a function of path position.
    pub fn joint_velocity_varying(
        dof: usize,
        limits: impl Fn(f64) -> Result<Vec<f64>, String> + Send + Sync + 'static,
    ) -> Result<Self, Error> {
        Self::varying(Kind::Velocity, dof, limits)
    }

    /// Symmetric per-joint acceleration limits as a function of path position.
    pub fn joint_acceleration_varying(
        dof: usize,
        limits: impl Fn(f64) -> Result<Vec<f64>, String> + Send + Sync + 'static,
    ) -> Result<Self, Error> {
        Self::varying(Kind::Acceleration, dof, limits)
    }

    /// Symmetric per-joint jerk limits as a function of path position.
    pub fn joint_jerk_varying(
        dof: usize,
        limits: impl Fn(f64) -> Result<Vec<f64>, String> + Send + Sync + 'static,
    ) -> Result<Self, Error> {
        Self::varying(Kind::Jerk, dof, limits)
    }

    fn model(
        kind: Kind,
        limits: &[f64],
        model: impl Fn(&[f64], &[f64], &[f64], &[f64]) -> Result<Vec<f64>, String>
            + Send
            + Sync
            + 'static,
    ) -> Result<Self, Error> {
        ffi::model_limit(kind, limits, Box::new(Callback(Box::new(model)))).map(Self::from_raw)
    }

    /// Symmetric joint torque limits with inverse dynamics (q, qd, qdd).
    pub fn joint_torque(
        limits: &[f64],
        model: impl Fn(&[f64], &[f64], &[f64]) -> Result<Vec<f64>, String> + Send + Sync + 'static,
    ) -> Result<Self, Error> {
        Self::model(Kind::Torque, limits, move |q, qd, qdd, _| model(q, qd, qdd))
    }

    /// Symmetric torque rate limits with differentiated dynamics (q, qd, qdd, qddd).
    pub fn joint_torque_rate(
        limits: &[f64],
        model: impl Fn(&[f64], &[f64], &[f64], &[f64]) -> Result<Vec<f64>, String>
            + Send
            + Sync
            + 'static,
    ) -> Result<Self, Error> {
        Self::model(Kind::TorqueRate, limits, model)
    }

    /// Symmetric tool velocity limits per component. The model takes (q, qd).
    pub fn tool_velocity(
        limits: &[f64],
        model: impl Fn(&[f64], &[f64]) -> Result<Vec<f64>, String> + Send + Sync + 'static,
    ) -> Result<Self, Error> {
        Self::model(Kind::ToolVelocity, limits, move |q, qd, _, _| model(q, qd))
    }

    /// Symmetric tool acceleration limits per component. The model takes (q, qd, qdd).
    pub fn tool_acceleration(
        limits: &[f64],
        model: impl Fn(&[f64], &[f64], &[f64]) -> Result<Vec<f64>, String> + Send + Sync + 'static,
    ) -> Result<Self, Error> {
        Self::model(Kind::ToolAcceleration, limits, move |q, qd, qdd, _| {
            model(q, qd, qdd)
        })
    }

    /// Symmetric tool jerk limits per component. The model takes (q, qd, qdd, qddd).
    pub fn tool_jerk(
        limits: &[f64],
        model: impl Fn(&[f64], &[f64], &[f64], &[f64]) -> Result<Vec<f64>, String>
            + Send
            + Sync
            + 'static,
    ) -> Result<Self, Error> {
        Self::model(Kind::ToolJerk, limits, model)
    }

    /// Euclidean tool velocity norm limit. The model returns velocity components.
    pub fn tool_velocity_norm(
        limit: f64,
        model: impl Fn(&[f64], &[f64]) -> Result<Vec<f64>, String> + Send + Sync + 'static,
    ) -> Result<Self, Error> {
        Self::model(Kind::ToolVelocityNorm, &[limit], move |q, qd, _, _| {
            model(q, qd)
        })
    }

    /// Euclidean tool acceleration limit. The model must return a fixed
    /// number of acceleration components at every evaluation.
    pub fn tool_acceleration_norm(
        limit: f64,
        model: impl Fn(&[f64], &[f64], &[f64]) -> Result<Vec<f64>, String> + Send + Sync + 'static,
    ) -> Result<Self, Error> {
        Self::model(
            Kind::ToolAccelerationNorm,
            &[limit],
            move |q, qd, qdd, _| model(q, qd, qdd),
        )
    }

    /// Euclidean tool jerk limit. The model must return a fixed
    /// number of jerk components at every evaluation.
    pub fn tool_jerk_norm(
        limit: f64,
        model: impl Fn(&[f64], &[f64], &[f64], &[f64]) -> Result<Vec<f64>, String>
            + Send
            + Sync
            + 'static,
    ) -> Result<Self, Error> {
        Self::model(Kind::ToolJerkNorm, &[limit], model)
    }
}
