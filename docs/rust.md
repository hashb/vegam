# Rust bindings

The `vegam` crate builds the C++ planner and links it statically. You need
Rust 1.88 or newer with Cargo, CMake 3.18 or newer, a C++17 compiler, and a
build tool such as Make, Ninja, or Visual Studio. CMake uses an installed Eigen
3.4 or 5.x, downloading a pinned copy if needed.

Run the examples below from the repository root (use Rust 1.94 or newer for
the examples and tests, which build the Phyz development dependencies). They
need no Python installation, simulator, or graphical display.

| Command | What it demonstrates |
|---|---|
| `cargo run --example waypoints` | Compare `TOPPRA` and `TOPPRA3` arrival times on a six-joint path. |
| `cargo run --example controller_ticks` | Recover from a target that's too short and sample at 250 Hz. |
| `cargo run --example stop_or_blend` | Compare stopping at corners with blending within `0.05 rad`. |
| `cargo run --example diagnostics` | Use a two-link torque model and distinguish infeasibility from invalid input. |
| `cargo run --example custom_constraints` | Limit shared wrist acceleration, kinetic energy, and wrist jerk with Rust closures. |
| `cargo run --example zuegig` | Plan free motion between waypoints with `plan_waypoints`. |
| `cargo run --release --example ur5e` | Plan motion with a payload using Phyz for inverse dynamics and tool kinematics. |

## Using vegam in another project

Install the `vegam` crate from crates.io:

```bash
cargo add vegam
```

To use a local checkout instead, add the repository root to that project's
`Cargo.toml` (adjust the relative path as needed):

```toml
[dependencies]
vegam = { path = "../vegam" }
```

For an offline build, first cache the Rust dependencies with `cargo fetch`.
Set `CMAKE_PREFIX_PATH` to an Eigen installation prefix or
`FETCHCONTENT_SOURCE_DIR_EIGEN` to an absolute path to an Eigen source tree.
With an installed Eigen, `VEGAM_FETCH_DEPENDENCIES=OFF` disables CMake
downloads. Cargo's `--offline` flag only affects Cargo.

## Quickstart: plan and sample a move

Each waypoint is a row of joint positions. Paths can be built from arrays,
vectors, or slices, and constraints take one limit per joint:

```rust
use vegam::{plan_with, Constraint, Path, PlanOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = Path::cubic_spline(&[[0.0, 0.0], [1.0, 0.5]])?;
    let limits = [
        Constraint::joint_velocity(&[2.0; 2])?,
        Constraint::joint_acceleration(&[5.0; 2])?,
        Constraint::joint_jerk(&[30.0; 2])?,
    ];
    let options = PlanOptions::fast().with_cycle_time(0.004);
    let result = plan_with(&path, &limits, &options)?;
    let traj = result.trajectory;
    println!("Duration {:.3} s", traj.duration());
    for sample in traj.sample_at_cycle(options.cycle_time)? {
        println!("{:.3} s  {:?}", sample.time, sample.q);
    }
    Ok(())
}
```

`Path::cubic_spline` uses chord-length spacing on `[0, 1]`. Use
`cubic_spline_with` for custom boundary conditions or explicit path positions
(pass `&[]` for positions to keep chord-length spacing, e.g. with
`BoundaryCond::Clamped`, and read them back with `path.waypoint_positions()`),
`cubic_hermite_spline` for specified tangents, and `blended_waypoints` for
straight segments with rounded corners. `path.smooth(&tolerance, &options)`
smooths a path within a per-joint tube before planning. Path position `s` and
time `t` [s] are distinct; `traj.time_at_path_position(s)` returns the arrival
time at `s`.

`Algorithm::Auto` selects `TOPPRA3` for jerk or torque-rate limits and
`TOPPRA` otherwise. Use `plan(&path, &limits)` for the default fast-balanced
settings (`PlanOptions::default()` == `PlanOptions::fast()`), or
`plan_with(&path, &limits, &options)` to pass explicit options
(`PlanOptions::strict()` for stricter verification and higher solver budgets).
Set `duration` to request a longer move or `cycle_time` to round up the
duration to controller ticks. The returned trajectory owns its path and remains
usable after the input objects are dropped.

`eval_derivatives(&times)` and `sample_at_cycle(dt)` return samples with time,
path position, and joint position, velocity, acceleration, and jerk (`q`, `qd`,
`qdd`, `qddd`). For a real-time controller loop, `try_eval_into` /
`try_eval_derivatives_into` (or throwing `eval_into` / `eval_derivatives_into`)
write into reusable slices of length `traj.dof()` with zero heap allocations on
valid inputs and accept an optional `interval_hint`.

`Path`, `Constraint`, `Trajectory`, `Plan`, and `PlanError` are `Send + Sync`,
so you can share immutable paths and constraints across planning threads and
move trajectories to a controller thread. Keep dropping retired `Trajectory`
handles off the real-time thread so deallocation runs outside the control loop.

If the path between the waypoints does not matter,
`plan_waypoints(&waypoints, &limits)` (or `plan_waypoints_with` and
`ZuegigOptions`) optimizes it along with the timing; see
[Zuegig waypoint planning](guide/zuegig.md). `traj.waypoint_times()` returns the
arrival time at each waypoint for both planners.

To start or end a motion while the robot moves, use `plan_between` or
`plan_waypoints_between` with the states of `traj.path_state(t)` or
`traj.joint_state(t)`; see [Moving start and end states](guide/end-states.md).

## Variable limits and robot models

Use the `_bounds` constructors for asymmetric joint limits. For joint velocity,
acceleration, or jerk limits that vary with path position, pass a closure
returning symmetric limits:

```rust
let speed = Constraint::joint_velocity_varying(2, |s| {
    Ok(vec![0.5 + (s - 0.5).abs(); 2])
})?;
```

Torque, torque-rate, and Cartesian tool limits take owned `Send + Sync` Rust
closures returning `Result<Vec<f64>, String>`. Supply rigid-body inverse
dynamics for torque and its time derivative for torque rate. For tool limits,
return the components to constrain in the same frame and units as the limits.
For example, a Cartesian stage whose first two joint velocities are its tool's
$x$ and $y$ velocities can be limited with:

```rust
let tool = Constraint::tool_velocity_norm(0.5, |_, qd| Ok(qd[..2].to_vec()))?;
```

The same `Constraint::tool_*` closures also let you express custom coupled,
energy, or kinematic limits directly in Rust (see
`cargo run --example custom_constraints`).

### UR5e with Phyz

Run `cargo run --release --example ur5e` to compare three plans for the same
five waypoints. The example uses [Phyz](https://github.com/muni-works/phyz) to
load `examples/ur5e/ur5e.urdf`, adds a 5 kg point mass at `tool0`, and shares
the model between Rust callbacks (Phyz is a development dependency, so your
application can choose any robot model library):

1. Plan with joint velocity, acceleration, and jerk limits.
2. Use [inverse dynamics](https://docs.rs/phyz-rigid/latest/phyz_rigid/) to
   limit each joint's torque to 80% of its URDF effort rating.
3. Use forward kinematics to compute the tool's linear velocity and
   acceleration, rotating both vectors into the world frame to limit motion
   along each axis to `1 m/s` and `4 m/s²`.

The table reports peaks over 2,001 samples. A torque ratio above `1` means at
least one sampled joint exceeded the configured torque limit. The speed and
acceleration columns show the largest absolute component over all three axes.

## Standalone CSV application

The separate Cargo project in `examples/rust_project` uses the checkout as a
path dependency. Write 250 Hz position and velocity setpoints to a file, or
omit the filename to write CSV to standard output:

```bash
cd examples/rust_project
cargo run --release -- setpoints.csv
```

## Errors and diagnostics

Path construction, constraint construction, and evaluation return
`Result<_, vegam::Error>`. Planning returns `Result<Plan, PlanError>`. Both
outcomes carry `data` with the solver grid, sampled limit checks, warnings, and
enforcement remedies. Sampled checks can miss peaks between samples. On
failure, inspect `status` and `data.message`. The optional `best_attempt` of
a `PlanError` is the best attempt, which can violate limits or miss the
requested duration.

Run `cargo doc --no-deps --open` for the Rust API reference. Rust supports
custom coupled, energy, and kinematic limits via `Constraint::tool_*` closures
(`examples/custom_constraints.rs`); arbitrary `LinearConstraint` subclasses and
reusable `TOPPRA` / `TOPPRA3` solver objects remain part of the C++ and Python
APIs.
