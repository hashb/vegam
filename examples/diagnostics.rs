//! Inspect a successful plan, an infeasible torque limit and invalid input.
use vegam::{plan, BoundaryCond, Constraint, Path, PlanOptions, ReturnCode};

// Vertical two-link arm with point masses at the ends of the links.
fn inverse_dynamics(q: &[f64], qd: &[f64], qdd: &[f64]) -> Result<Vec<f64>, String> {
    let (m1, m2, l1, l2, g) = (3.0, 2.0, 0.5, 0.4, 9.81);
    let (s2, c2) = q[1].sin_cos();
    let m11 = m1 * l1 * l1 + m2 * (l1 * l1 + l2 * l2 + 2.0 * l1 * l2 * c2);
    let m12 = m2 * (l2 * l2 + l1 * l2 * c2);
    let m22 = m2 * l2 * l2;
    let h = m2 * l1 * l2 * s2;
    let gravity2 = m2 * g * l2 * (q[0] + q[1]).cos();
    let gravity1 = (m1 + m2) * g * l1 * q[0].cos() + gravity2;
    let tau1 = m11 * qdd[0] + m12 * qdd[1] - h * (2.0 * qd[0] * qd[1] + qd[1].powi(2)) + gravity1;
    let tau2 = m12 * qdd[0] + m22 * qdd[1] + h * qd[0].powi(2) + gravity2;
    Ok(vec![tau1, tau2])
}

fn limits(shoulder_torque: f64) -> Result<[Constraint; 3], vegam::Error> {
    Ok([
        Constraint::joint_velocity(&[2.0, 2.5])?,
        Constraint::joint_acceleration(&[10.0, 10.0])?,
        Constraint::joint_torque(&[shoulder_torque, 10.0], inverse_dynamics)?,
    ])
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let points = [[-1.4, 0.3], [0.0, 0.5], [1.2, -0.4]];
    let path = Path::cubic_spline_with(&points, &[0.0, 0.5, 1.0], BoundaryCond::Clamped)?;
    let options = PlanOptions::default();

    let result = plan(&path, &limits(35.0)?, &options)?;
    let data = result.data;
    println!(
        "Planned a {:.3} s move in {:.1} ms",
        result.trajectory.duration(),
        data.compute_time * 1000.0,
    );
    if let (Some(index), Some(s), Some(ratio)) = (
        data.limiting_constraint,
        data.limiting_position,
        data.max_limit_ratio,
    ) {
        let name = ["joint velocity", "joint acceleration", "joint torque"][index];
        println!("Limited by {name} at s = {s:.3}, peak ratio {ratio:.4}");
    }
    if !data.message.trim().is_empty() {
        println!("{}", data.message.trim());
    }

    // Gravity alone requires about 32 N m of shoulder torque.
    match plan(&path, &limits(25.0)?, &options) {
        Err(err) if err.status == ReturnCode::FailControllable => {
            if let Some(s) = err.data.failure_position {
                println!("The 25 N m shoulder limit is infeasible at s = {s:.3}");
            }
            println!("{err}");
        }
        Err(err) => return Err(err.into()),
        Ok(_) => return Err("Expected the shoulder torque limit to be infeasible".into()),
    }

    // Three velocity limits for a two-joint arm are an input error.
    let invalid = [Constraint::joint_velocity(&[2.0; 3])?];
    match plan(&path, &invalid, &options) {
        Err(err) if err.status == ReturnCode::InvalidInput => println!("{err}"),
        Err(err) => return Err(err.into()),
        Ok(_) => return Err("Expected a dimension mismatch".into()),
    }
    Ok(())
}
