# Rust bindings

```bash
cargo add vegam
```

The `vegam` crate builds the C++ library and links it statically. Requirements:

- Rust 1.88 or newer
- CMake 3.18 or newer and a build tool such as Ninja or Make
- a C++17 compiler

CMake uses an installed Eigen 3.4 or 5.x, or downloads a pinned copy.

## Quickstart: plan and sample a move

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

Run `cargo doc --no-deps --open` for the full API.

## Paths

Each waypoint is a row of joint positions.

| Function | Path |
|---|---|
| `Path::cubic_spline` | $C^2$ cubic spline, chord-length spacing on `[0, 1]` |
| `Path::cubic_spline_with` | With explicit boundary conditions (such as `BoundaryCond::Clamped`) or path positions (`&[]` for chord length) |
| `Path::cubic_hermite_spline` | Cubic Hermite spline with specified tangents |
| `Path::blended_waypoints` | Straight segments with $C^2$ corner blends |
| `path.smooth(&tolerance, &options)` | Curvature smoothing within a per-joint tube |

`plan_waypoints` optimizes the geometry between waypoints along with the timing. See [Zuegig waypoint planning](guide/zuegig.md).

## Options

`plan(&path, &limits)` uses `PlanOptions::default()` (equivalent to `PlanOptions::fast()`).
`plan_with` takes explicit options, such as `PlanOptions::strict()` for denser verification and
higher solver budgets. See
[Fast and strict options](guide/diagnostics.md#fast-and-strict-options).

`duration` sets a target duration, and `cycle_time` rounds the duration up to an integer multiple
of the controller period.

## Reading the trajectory

- `eval_derivatives(&times)` and `sample_at_cycle(dt)` return samples with `time`,
  the path position, and `q`, `qd`, `qdd`, `qddd`.
- `time_at_path_position(s)` returns the arrival time at path position `s`.
- `waypoint_times()` returns the arrival time at each waypoint.
- `try_eval_into` / `try_eval_derivatives_into` (and throwing `eval_into` /
  `eval_derivatives_into`) are for real-time loops. They write one derivative order or all four
  (`q`, `qd`, `qdd`, `qddd`) into caller-provided slices of length `dof()` with an optional
  `interval_hint`, without heap allocation on valid inputs.

Paths, constraints, and trajectories are `Send + Sync`, so they can be shared across planning threads and moved to a
controller thread. Drop trajectories outside the real-time thread, because that deallocates.

To start or end a motion while the robot moves, use `plan_between` or
`plan_waypoints_between` with the states of `traj.path_state(t)` or
`traj.joint_state(t)`; see [Moving start and end states](guide/end-states.md).

## Variable limits and robot models

The `_bounds` constructors take asymmetric bounds. The `_varying` constructors take a closure that
returns symmetric bounds as a function of path position:

```rust
let speed = Constraint::joint_velocity_varying(2, |s| {
    Ok(vec![0.5 + (s - 0.5).abs(); 2])
})?;
```

Torque, torque-rate, and tool constraints take closures for the inverse dynamics, its time
derivative, or the forward kinematics. For a Cartesian stage whose first two joint velocities are the
$x$ and $y$ velocities of the tool:

```rust
let tool = Constraint::tool_velocity_norm(0.5, |_, qd| Ok(qd[..2].to_vec()))?;
```

The closures return `Result<Vec<f64>, String>` and must be `Send + Sync`. Torque
closures must compute rigid-body dynamics
[without friction](guide/constraints.md#torque-and-torque-rate).

The `Constraint::tool_*` closures can also express coupled, energy, or other kinematic constraints
(`examples/custom_constraints.rs`). `LinearConstraint` subclasses and direct use of the `TOPPRA` and
`TOPPRA3` solvers are only available in C++ and Python.

## Errors

Building a path or a constraint returns `Result<_, vegam::Error>`. Planning returns
`Result<Plan, PlanError>`. Both have a `data` field with the grid, limit checks, and warnings. On failure,
inspect `status` and `data.message`.

The optional `best_attempt` of a `PlanError` is the best attempt, for inspection only. It can violate
constraints.
[Errors and how to fix them](guide/diagnostics.md#errors-and-how-to-fix-them) lists
all return codes.

## Examples

Run these from a checkout of the repository. They need Rust 1.94 or newer.

| Command | What it shows |
|---|---|
| `cargo run --example waypoints` | `TOPPRA` vs. `TOPPRA3` on a 6-DOF spline |
| `cargo run --example controller_ticks` | Infeasible target duration, and sampling at 250 Hz |
| `cargo run --example stop_or_blend` | Corner blending vs. stopping |
| `cargo run --example diagnostics` | Torque constraint, infeasibility, and invalid input |
| `cargo run --example custom_constraints` | Coupled acceleration, kinetic energy, and coupled jerk with closures |
| `cargo run --example zuegig` | `plan_waypoints` |
| `cargo run --release --example ur5e` | Torque and tool constraints with Phyz |

`ur5e` plans through five waypoints with a 5 kg payload and three cumulative constraint sets: joint
velocity, acceleration, and jerk; joint torque at 80% of the URDF effort limits; and tool velocity and
acceleration of 1 m/s and 4 m/s² per world axis. Inverse dynamics and kinematics come from
[Phyz](https://github.com/muni-works/phyz), which is only a development dependency.

`examples/rust_project` is a standalone Cargo project that writes 250 Hz setpoints as CSV:

```bash
cd examples/rust_project
cargo run --release -- setpoints.csv
```

## Building from a checkout or offline

To use a checkout, point Cargo to it:

```toml
[dependencies]
vegam = { path = "../vegam" }
```

To build offline, run `cargo fetch` first. Then tell CMake where Eigen is: set
`CMAKE_PREFIX_PATH` to an installed copy, or `FETCHCONTENT_SOURCE_DIR_EIGEN` to its
source code. Cargo's `--offline` flag does not stop CMake from downloading.
`VEGAM_FETCH_DEPENDENCIES=OFF` does.
