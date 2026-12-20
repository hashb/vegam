//! Limit a shared wrist drive and the arm's kinetic energy using Rust callbacks.
use vegam::{plan, BoundaryCond, Constraint, Path, PlanOptions, Trajectory};

const ACCEL: f64 = 4.0;
const ENERGY: f64 = 2.0;
const JERK: f64 = 25.0;

// Joints four and five share a motor.
fn wrist(x: &[f64]) -> f64 {
    x[3] + x[4]
}

// 1/2 vᵀ M(q) v for the example's mass matrix, including shoulder-elbow coupling.
fn kinetic_energy(q: &[f64], v: &[f64]) -> f64 {
    let reach = 1.0 + 0.5 * q[2].cos();
    let diagonal = [2.0 * reach * reach, 2.5 * reach, 0.8, 0.1, 0.1, 0.05];
    let uncoupled: f64 = diagonal.iter().zip(v).map(|(m, x)| 0.5 * m * x * x).sum();
    uncoupled + 0.3 * q[2].cos() * v[1] * v[2]
}

fn peak_ratios(traj: &Trajectory) -> Result<[f64; 3], vegam::Error> {
    let times: Vec<_> = (0..=5000)
        .map(|i| traj.duration() * (i as f64 / 5000.0))
        .collect();
    let mut peak = [0.0_f64; 3];
    for state in traj.eval_derivatives(&times)? {
        peak[0] = peak[0].max(wrist(&state.qdd).abs() / ACCEL);
        peak[1] = peak[1].max(kinetic_energy(&state.q, &state.qd) / ENERGY);
        peak[2] = peak[2].max(wrist(&state.qddd).abs() / JERK);
    }
    Ok(peak)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let points = [
        [0.0, -1.2, 1.4, -1.6, -1.5, 0.0],
        [0.6, -1.0, 1.0, -1.2, -1.2, 0.4],
        [1.2, -0.6, 0.4, -1.4, -1.0, 0.9],
        [1.6, -0.9, 0.9, -1.8, -1.4, 1.2],
    ];
    let path = Path::cubic_spline_with(
        &points,
        &[0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0],
        BoundaryCond::Clamped,
    )?;
    let limits = [
        Constraint::joint_velocity(&[2.0; 6])?,
        Constraint::joint_acceleration(&[6.0; 6])?,
        Constraint::joint_jerk(&[60.0; 6])?,
        // A tool callback can also describe motion in a coupled joint coordinate.
        Constraint::tool_acceleration(&[ACCEL], |_, _, a| Ok(vec![wrist(a)]))?,
        // sqrt(E) scales linearly with path velocity, so a velocity norm bounds energy.
        Constraint::tool_velocity_norm(ENERGY.sqrt(), |q, v| {
            Ok(vec![kinetic_energy(q, v).sqrt()])
        })?,
        Constraint::tool_jerk(&[JERK], |_, _, _, j| Ok(vec![wrist(j)]))?,
    ];
    let options = PlanOptions::default();
    let reference = plan(&path, &limits[..3], &options)?.trajectory;
    let constrained = plan(&path, &limits, &options)?.trajectory;
    let before = peak_ratios(&reference)?;
    let after = peak_ratios(&constrained)?;
    println!("                          Joint limits    With custom limits");
    println!(
        "Duration [s]              {:12.3}    {:18.3}",
        reference.duration(),
        constrained.duration()
    );
    for (i, name) in ["Wrist acceleration", "Kinetic energy", "Wrist jerk"]
        .iter()
        .enumerate()
    {
        println!("{name:20} ratio {:11.4}    {:18.4}", before[i], after[i]);
    }
    Ok(())
}
