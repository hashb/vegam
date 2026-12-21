//! Write 250 Hz setpoints to stdout or a file supplied as the first argument.
use std::{
    env,
    error::Error,
    fs::File,
    io::{self, BufWriter, Write},
};
use vegam::{plan_with, Constraint, Path, PlanOptions, Sample};

const PERIOD: f64 = 0.004;

fn main() -> Result<(), Box<dyn Error>> {
    let samples = setpoints()?;
    let destination: Box<dyn Write> = match env::args_os().nth(1) {
        Some(filename) => Box::new(File::create(filename)?),
        None => Box::new(io::stdout().lock()),
    };
    write_csv(BufWriter::new(destination), &samples)?;
    eprintln!("{} setpoints written", samples.len());
    Ok(())
}

fn setpoints() -> Result<Vec<Sample>, Box<dyn Error>> {
    let waypoints = [
        [0.0, -1.2, 1.4, -1.6, -1.5, 0.0],
        [0.6, -1.0, 1.0, -1.2, -1.2, 0.4],
        [1.2, -0.6, 0.4, -1.4, -1.0, 0.9],
        [1.6, -0.9, 0.9, -1.8, -1.4, 1.2],
    ];
    let path = Path::blended_waypoints(&waypoints, &[0.05])?;
    let limits = [
        Constraint::joint_velocity(&[2.0; 6])?,
        Constraint::joint_acceleration(&[8.0; 6])?,
        Constraint::joint_jerk(&[60.0; 6])?,
    ];
    let options = PlanOptions {
        cycle_time: PERIOD,
        ..PlanOptions::for_plan()
    };
    let result = plan_with(&path, &limits, &options)?;
    let traj = result.trajectory;
    let times: Vec<_> = path
        .waypoint_positions()
        .into_iter()
        .map(|s| traj.time_at_path_position(s))
        .collect::<Result<_, _>>()?;
    let samples = traj.sample_at_cycle(PERIOD)?;
    eprintln!(
        "{:.3} s ({} ticks), computed in {:.1} ms",
        traj.duration(),
        samples.len() - 1,
        result.data.compute_time * 1000.0
    );
    eprintln!("Waypoint times [s]  {times:.3?}");
    Ok(samples)
}

fn write_csv(mut out: impl Write, samples: &[Sample]) -> io::Result<()> {
    write!(out, "t")?;
    for prefix in ["q", "qd"] {
        for j in 1..=6 {
            write!(out, ",{prefix}{j}")?;
        }
    }
    writeln!(out)?;
    for sample in samples {
        write!(out, "{}", sample.time)?;
        for x in sample.q.iter().chain(&sample.qd) {
            write!(out, ",{x}")?;
        }
        writeln!(out)?;
    }
    out.flush()
}

#[test]
fn csv_has_one_setpoint_per_tick() {
    let mut csv = Vec::new();
    write_csv(&mut csv, &setpoints().unwrap()).unwrap();
    let mut lines = std::str::from_utf8(&csv).unwrap().lines();
    assert_eq!(
        lines.next(),
        Some("t,q1,q2,q3,q4,q5,q6,qd1,qd2,qd3,qd4,qd5,qd6")
    );
    let rows: Vec<_> = lines
        .map(|line| {
            line.split(',')
                .map(|x| x.parse::<f64>().unwrap())
                .collect::<Vec<_>>()
        })
        .collect();
    for (i, row) in rows.iter().enumerate() {
        assert_eq!(row.len(), 13);
        assert!((row[0] - i as f64 * PERIOD).abs() < 1e-9);
        assert!(row[7..].iter().all(|v| v.abs() <= 2.001));
    }
    for row in [&rows[0], rows.last().unwrap()] {
        assert!(row[7..].iter().all(|v| v.abs() < 1e-6));
    }
}
