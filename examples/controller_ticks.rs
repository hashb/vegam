//! Choose a feasible duration and sample at 250 Hz.
use vegam::{plan_with, Constraint, Path, PlanOptions, ReturnCode};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = Path::cubic_spline(&[
        [-0.6, -1.5, 1.7, -1.75, -1.57, 0.0],
        [0.6, -1.5, 1.7, -1.75, -1.57, 0.0],
    ])?;
    let limits = [
        Constraint::joint_velocity(&[2.0; 6])?,
        Constraint::joint_acceleration(&[6.0; 6])?,
        Constraint::joint_jerk(&[60.0; 6])?,
    ];

    // Deliberately request an infeasible move to find the minimum duration.
    let mut options = PlanOptions {
        duration: 0.1,
        ..PlanOptions::for_plan()
    };
    match plan_with(&path, &limits, &options) {
        Err(err) if err.status == ReturnCode::TargetDuration => {
            println!("{err}");
            let minimum = err
                .data
                .minimum_duration
                .ok_or("Missing minimum duration")?;
            println!("Minimum duration is {minimum:.3} s");
        }
        Err(err) => return Err(err.into()),
        Ok(_) => return Err("Expected the 0.1 s target to be too short".into()),
    }

    options.duration = 1.6;
    options.cycle_time = 0.004;
    let traj = plan_with(&path, &limits, &options)?.trajectory;
    let samples = traj.sample_at_cycle(options.cycle_time)?;
    // The first sample is at t = 0, before the first tick.
    let last = samples.last().ok_or("No controller samples")?;
    println!(
        "{} controller ticks, arriving at {:.3} s",
        samples.len() - 1,
        last.time
    );
    Ok(())
}
