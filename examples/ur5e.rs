//! Feed Phyz inverse dynamics and world-frame tool kinematics into vegam.
//! Run with cargo run --release --example ur5e.
use phyz_math::{DVec, SpatialInertia, SpatialTransformExt, Vec3};
use phyz_model::{Model, State};
use phyz_rigid::{forward_kinematics, forward_kinematics_acc, rnea};
use std::{error::Error, sync::Arc};
use vegam::{plan_with, BoundaryCond, Constraint, Path, PlanOptions};

const URDF: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/ur5e/ur5e.urdf");
const TOOL_SPEED: f64 = 1.0; // m/s per axis
const TOOL_ACCEL: f64 = 4.0; // m/s² per axis

struct Arm {
    model: Model,
    tool: usize,
}

impl Arm {
    fn load(payload_kg: f64) -> Result<Self, Box<dyn Error>> {
        let mut model = phyz_urdf::load_file(URDF, &Default::default())?.model;
        let tool = model.body_index("tool0").ok_or("Missing tool0 frame")?;
        // The URDF defines tool0 as a massless fixed link at the payload origin.
        model.bodies[tool].inertia = SpatialInertia::point_mass(payload_kg, Vec3::zero());
        Ok(Self { model, tool })
    }

    fn state(&self, q: &[f64], qd: &[f64]) -> State {
        let mut state = self.model.default_state();
        state.q.as_mut_slice().copy_from_slice(q);
        state.v.as_mut_slice().copy_from_slice(qd);
        state
    }

    fn torque(&self, q: &[f64], qd: &[f64], qdd: &[f64]) -> Vec<f64> {
        rnea(&self.model, &self.state(q, qd), &DVec::from_slice(qdd)).into_vec()
    }

    fn velocity(&self, q: &[f64], qd: &[f64]) -> Vec3 {
        let (frames, velocities) = forward_kinematics(&self.model, &self.state(q, qd));
        frames[self.tool].body_to_world_dir(velocities[self.tool].linear)
    }

    fn acceleration(&self, q: &[f64], qd: &[f64], qdd: &[f64]) -> Vec3 {
        let fk = forward_kinematics_acc(&self.model, &self.state(q, qd), &DVec::from_slice(qdd));
        // Convert spatial acceleration to the linear acceleration of the tool origin.
        fk.xforms[self.tool].body_to_world_dir(fk.classical_linear_accel(self.tool))
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let arm = Arc::new(Arm::load(5.0)?);
    let points = [
        [0.0, -1.57, 1.57, -1.57, -1.57, 0.0],
        [0.8, -1.2, 1.9, -2.2, -1.2, 0.5],
        [1.6, -0.9, 1.2, -1.9, -1.8, 1.0],
        [2.2, -1.5, 0.8, -0.9, -1.4, 1.5],
        [2.8, -2.0, 1.4, -1.0, -1.6, 2.0],
    ];
    let path =
        Path::cubic_spline_with(&points, &[0.0, 0.25, 0.5, 0.75, 1.0], BoundaryCond::Clamped)?;
    let joints = arm.model.joints.iter().filter(|joint| joint.ndof() > 0);
    let mut velocity = Vec::new();
    let mut torque = Vec::new();
    for joint in joints {
        velocity.push(joint.velocity_limit.ok_or("Missing velocity limit")?);
        torque.push(0.8 * joint.effort_limit.ok_or("Missing effort limit")?);
    }

    // Each owned callback shares the same immutable robot model.
    let dynamics = arm.clone();
    let speed = arm.clone();
    let accel = arm.clone();
    let limits = [
        Constraint::joint_velocity(&velocity)?,
        Constraint::joint_acceleration(&[15.0; 6])?,
        Constraint::joint_jerk(&[150.0; 6])?,
        Constraint::joint_torque(&torque, move |q, v, a| Ok(dynamics.torque(q, v, a)))?,
        Constraint::tool_velocity(&[TOOL_SPEED; 3], move |q, v| {
            Ok(speed.velocity(q, v).as_array().to_vec())
        })?,
        Constraint::tool_acceleration(&[TOOL_ACCEL; 3], move |q, v, a| {
            Ok(accel.acceleration(q, v, a).as_array().to_vec())
        })?,
    ];
    let options = PlanOptions {
        intervals: 100,
        ..PlanOptions::for_plan()
    };
    println!("UR5e with 5 kg payload       time [s]   torque/limit   max axis speed [m/s]   max axis accel [m/s²]");
    for (name, count) in [
        ("Joint limits", 3),
        ("+ torque", 4),
        ("+ torque and tool limits", 6),
    ] {
        let traj = plan_with(&path, &limits[..count], &options)?.trajectory;
        let times: Vec<_> = (0..=2000)
            .map(|i| traj.duration() * i as f64 / 2000.0)
            .collect();
        let (mut ratio, mut speed, mut accel) = (0.0_f64, 0.0_f64, 0.0_f64);
        for sample in traj.eval_derivatives(&times)? {
            let (q, v, a) = (&sample.q, &sample.qd, &sample.qdd);
            for (tau, max) in arm.torque(q, v, a).iter().zip(&torque) {
                ratio = ratio.max(tau.abs() / max);
            }
            speed = speed.max(arm.velocity(q, v).abs().max_element());
            accel = accel.max(arm.acceleration(q, v, a).abs().max_element());
        }
        println!(
            "{name:26}  {:8.3}   {ratio:12.3}   {speed:19.3}   {accel:20.3}",
            traj.duration()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn payload_torques_match_the_tool_jacobian() {
        let empty = Arm::load(0.0).unwrap();
        let loaded = Arm::load(5.0).unwrap();
        let q = [0.8, -1.2, 1.9, -2.2, -1.2, 0.5];
        let static_torque = |arm: &Arm| arm.torque(&q, &[0.0; 6], &[0.0; 6]);
        let (with, without) = (static_torque(&loaded), static_torque(&empty));
        for i in 0..6 {
            let mut axis = [0.0; 6];
            axis[i] = 1.0;
            let expected = -5.0 * loaded.velocity(&q, &axis).dot(loaded.model.gravity);
            assert!((with[i] - without[i] - expected).abs() < 1e-9);
        }
    }

    #[test]
    fn tool_derivatives_match_forward_kinematics() {
        let arm = Arm::load(5.0).unwrap();
        let q = [0.8, -1.2, 1.9, -2.2, -1.2, 0.5];
        let v = [0.5, -0.3, 0.2, 0.1, -0.5, 0.8];
        let a = [0.1, 0.2, -0.3, 0.7, 0.9, -1.0];
        let position = |t: f64| {
            let pos: [f64; 6] = std::array::from_fn(|i| q[i] + t * v[i] + 0.5 * t * t * a[i]);
            let (frames, _) = forward_kinematics(&arm.model, &arm.state(&pos, &[0.0; 6]));
            frames[arm.tool].pos
        };
        let h = 1e-4;
        let speed = (position(h) - position(-h)) / (2.0 * h);
        let accel = (position(h) - 2.0 * position(0.0) + position(-h)) / (h * h);
        assert!((arm.velocity(&q, &v) - speed).norm() < 1e-7);
        assert!((arm.acceleration(&q, &v, &a) - accel).norm() < 1e-6);
    }
}
