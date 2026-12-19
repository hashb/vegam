//! Compare stopping at each waypoint with rounding the corners in one move.
use std::f64::consts::PI;
use vegam::{plan, Constraint, Path, PlanOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let points = [
        [-1.1, -1.2, 2.1, -2.47, -1.57, 0.0],   // pick
        [-1.1, -1.75, 1.75, -1.57, -1.57, 0.0], // above the pick
        [0.9, -1.75, 1.75, -1.57, -1.57, 0.8],  // above the place
        [0.9, -1.2, 2.1, -2.47, -1.57, 0.8],    // place
    ];
    let limits = [
        Constraint::joint_velocity(&[PI; 6])?,
        Constraint::joint_acceleration(&[20.0; 6])?,
        Constraint::joint_jerk(&[150.0; 6])?,
    ];
    let options = PlanOptions::default();

    // Each separate plan starts and ends at rest.
    let mut stopped_duration = 0.0;
    for pair in points.windows(2) {
        let segment = Path::cubic_spline(pair)?;
        stopped_duration += plan(&segment, &limits, &options)?.trajectory.duration();
    }

    let tolerance = 0.05; // radians per joint
    let path = Path::blended_waypoints(&points, &[tolerance])?;
    let blended = plan(&path, &limits, &options)?.trajectory;
    let times: Vec<_> = path
        .waypoint_positions()
        .into_iter()
        .map(|s| blended.time_at_path_position(s))
        .collect::<Result<_, _>>()?;

    println!("Stopping at each waypoint took {stopped_duration:.3} s");
    println!(
        "Blending within {tolerance} rad took {:.3} s",
        blended.duration()
    );
    println!("Blend center times [s]  {times:.3?}");
    Ok(())
}
