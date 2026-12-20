//! Compare the same six-joint moves as examples/waypoints.py.
use std::f64::consts::PI;
use vegam::{plan, BoundaryCond, Constraint, Path, PlanOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let points = [
        [-1.2, -1.9, 2.0, -1.7, -1.57, 0.0],
        [-0.5, -1.3, 1.5, -1.8, -1.57, 0.6],
        [0.4, -1.1, 1.1, -1.6, -1.57, 1.2],
        [1.2, -1.8, 2.1, -1.9, -1.57, 0.4],
    ];
    let positions = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0];
    let path = Path::cubic_spline_with(&points, &positions, BoundaryCond::Clamped)?;
    let limits = [
        Constraint::joint_velocity(&[PI; 6])?,
        Constraint::joint_acceleration(&[20.0; 6])?,
        Constraint::joint_jerk(&[150.0; 6])?,
    ];
    for (name, constraints) in [("TOPPRA", &limits[..2]), ("TOPPRA3", &limits[..])] {
        let traj = plan(&path, constraints, &PlanOptions::default())?.trajectory;
        let times: Vec<_> = positions
            .iter()
            .map(|&s| traj.time_at_path_position(s))
            .collect::<Result<_, _>>()?;
        println!(
            "{name} took {:.3} s, reaching waypoints at {times:.3?} s",
            traj.duration()
        );
    }
    Ok(())
}
