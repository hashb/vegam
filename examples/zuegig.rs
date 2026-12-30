//! Optimize a 6-DOF multi-waypoint trajectory using `vegam::plan_waypoints()`.
use vegam::{plan_waypoints, plan_waypoints_with, Constraint, Plan, ZuegigOptions};

const VELOCITY: [f64; 6] = [2.0; 6];
const ACCELERATION: [f64; 6] = [5.0; 6];
const JERK: [f64; 6] = [30.0; 6];

fn report(label: &str, result: &Plan) -> Result<(), Box<dyn std::error::Error>> {
    let duration = result.trajectory.duration();
    let samples = result.trajectory.sample_at_cycle(duration / 1000.0)?;
    let (mut vmax, mut amax, mut jmax) = (0.0_f64, 0.0_f64, 0.0_f64);
    for s in &samples {
        for d in 0..6 {
            vmax = vmax.max(s.qd[d].abs() / VELOCITY[d]);
            amax = amax.max(s.qdd[d].abs() / ACCELERATION[d]);
            jmax = jmax.max(s.qddd[d].abs() / JERK[d]);
        }
    }
    println!("{label}: {duration:.3} s");
    println!(
        "  waypoint times: {:.3?} s",
        result.trajectory.waypoint_times()
    );
    println!("  max |v|/vlim = {vmax:.4}, max |a|/alim = {amax:.4}, max |j|/jlim = {jmax:.4}");
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let waypoints: Vec<[f64; 6]> = (0..6)
        .map(|i| {
            std::array::from_fn(|j| {
                (0.7 * i as f64 + 0.4 * j as f64).sin() * (1.0 + 0.1 * j as f64)
            })
        })
        .collect();
    let constraints = [
        Constraint::joint_velocity(&VELOCITY)?,
        Constraint::joint_acceleration(&ACCELERATION)?,
        Constraint::joint_jerk(&JERK)?,
    ];

    let free = plan_waypoints(&waypoints, &constraints)?;
    report("plan_waypoints (unconstrained)", &free)?;

    let opts = ZuegigOptions::default()
        .with_max_path_deviation(0.05)
        .with_cycle_time(0.004);
    let bounded = plan_waypoints_with(&waypoints, &constraints, &opts)?;
    report(
        "plan_waypoints (max_path_deviation=0.05, cycle_time=0.004)",
        &bounded,
    )?;
    Ok(())
}
