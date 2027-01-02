# Zuegig waypoint planning

`plan_waypoints()` plans jerk-limited motion through waypoints without a fixed path, from rest to
rest or between [states you give](end-states.md). `plan()` parameterizes a fixed $q(s)$.
`plan_waypoints()` optimizes the waypoint velocities, accelerations, and arrival times jointly. The
geometry between waypoints is free, and durations can be shorter than for a spline through the same
waypoints.

```python
import numpy as np
from vegam import ZuegigOptions, constraint, plan_waypoints

waypoints = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
limits = [
    constraint.JointVelocity([2.0, 2.0]),
    constraint.JointAcceleration([5.0, 5.0]),
    constraint.JointJerk([40.0, 40.0]),
]
options = ZuegigOptions(max_path_deviation=0.05, cycle_time=0.004)
result = plan_waypoints(waypoints, limits, options=options)
assert result.ok, result.data.message
print(result.trajectory.duration, result.trajectory.waypoint_times)
```

The trajectory interpolates every waypoint exactly. It is a $C^2$ piecewise cubic in time, with
piecewise-constant jerk. The function returns the same `PlanResult` type as `plan()`, and is also
available in [C++](#c-example), [Rust](#rust-example), and
[WebAssembly](../wasm.md#waypoint-planning).

## Limitations

- Only `JointVelocity`, `JointAcceleration`, and `JointJerk` are supported. Use `plan()` for
  torque, tool, and custom constraints.
- Jerk bounds must be symmetric. Velocity and acceleration bounds can be asymmetric, with
  `lower < 0 < upper`.
- The problem is nonconvex, and the result is a local optimum.
- There is no collision checking. `max_path_deviation` bounds the deviation from the polyline
  through the waypoints.
- Post-solve verification checks the output trajectory on dense samples per
  spline interval and records `limits_satisfied`, `max_limit_ratio`,
  `limiting_constraint`, and `limiting_position` in `result.data`. Unlike
  `plan()`, it does not retry or slow down on a missed limit-function dip: it
  still returns `OK` with the trajectory, sets `limits_satisfied = False`,
  and appends a warning to `result.data.warnings`.

(position-dependent-limits)=

## Position-dependent limits

With $S + 1$ waypoints, segment $k$ covers the path positions $[k/S, (k+1)/S]$. Each segment gets
one constant bound per joint, the tightest one inside it. A slow zone affects every
segment that it overlaps. Support for bounds given as functions is best effort:

- **Scale points are exact.** With `scale=(positions, factors)` in Python,
  `Limits(...).scaled(positions, factors)` in C++, or `{ s, v }` in WebAssembly, the minimum over
  each segment is exact.
- **Functions are sampled** at 9 points per segment. A zone wider than an eighth of a segment is
  always found. A narrower one can be missed, and the trajectory then violates the bound although
  the status is `OK`. In that case, post-solve verification sets `limits_satisfied = False`
  (beyond `1 + 5e-4`, with up to `1e-3` extra allowance at moving endpoints) and records a warning.
  For a smooth function, the minimum can lie between two samples, which allows
  a small violation.

Use scale points for narrow slow zones. In Rust, varying limits are always functions.

## Options

| Option | Default | Meaning |
|---|---|---|
| `max_path_deviation` | $\infty$ | Maximum Euclidean deviation from the waypoint polyline in joint space |
| `duration` | `0` | Target duration [s], `0` for minimum time. Infeasible targets return `ERR_TARGET_DURATION` with `trajectory` set to `None` and the time-optimal trajectory in `best_attempt`. |
| `cycle_time` | `0` | Controller period [s] to round the duration up to, `0` for none |
| `lower_bound`, `upper_bound` | none | Joint position bounds |
| `duplicate_tolerance` | `0` | $L_\infty$ threshold for merging consecutive waypoints. `0` merges only exact duplicates. |
| `smoothing_steps` | `0` | Smoothing passes for joints that do not limit the duration, without increasing it |

## C++ example

```cpp
#include <vegam/all.hpp>

using namespace vegam;

Vectors waypoints;  // joint positions, one Vector per waypoint
// ... fill waypoints ...
const LinearConstraintPtrs constraints{
    std::make_shared<constraint::JointVelocity>(Vector::Constant(6, 3.14)),
    std::make_shared<constraint::JointAcceleration>(Vector::Constant(6, 20.0)),
    std::make_shared<constraint::JointJerk>(Vector::Constant(6, 150.0)),
};

PlanResult result = planWaypoints(
    waypoints, constraints,
    ZuegigOptions().withMaxPathDeviation(0.05).withCycleTime(0.004));
if (!result.ok()) {
  // Handle result.status() and result.data.message
}
const double duration = result.trajectory->duration();
const Vector arrivals = result.trajectory->waypointTimes();
Vector q = result.trajectory->evalSingle(0.5);  // position at t = 0.5 s
```

## Rust example

```rust
use vegam::{plan_waypoints_with, Constraint, ZuegigOptions};

let waypoints = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]];
let limits = [
    Constraint::joint_velocity(&[2.0; 2])?,
    Constraint::joint_acceleration(&[5.0; 2])?,
    Constraint::joint_jerk(&[40.0; 2])?,
];
let opts = ZuegigOptions::default()
    .with_max_path_deviation(0.05)
    .with_cycle_time(0.004);
let result = plan_waypoints_with(&waypoints, &limits, &opts)?;
println!("{} {:?}", result.trajectory.duration(), result.trajectory.waypoint_times());
```

## How it works

The solver is `zuegig` (`src/algorithm/zuegig`), a fork of
[Ruckig](https://github.com/pantor/ruckig)
([Berscheid & Kröger, 2021](../references.md#jerk-limited-waypoint-trajectories)) that adds
intermediate waypoints.

1. **Initial guess.** Start from waypoint velocities, accelerations $(v_k, a_k)$, and section
   durations $h_k$ that follow the polyline near the limits (need not be feasible). With 24 or more
   sections, start from the optimized motion through the corners and every fourth waypoint.
2. **Exact-limits optimization.** For a fixed duration, the states a section can connect form a
   convex set with a closed-form boundary (maximum velocity gain and maximum distance in that time).
   The optimizer uses those exact limits and their derivatives in a sequence of block-tridiagonal
   linear programs, linear in the waypoint count. Position bounds also limit the
   distance that a joint needs to turn around.
3. **Exact profiles and limits.** Compute and synchronize the exact third-order time-optimal
   profiles per section, and enforce position bounds and `max_path_deviation`. If the path exceeds
   `max_path_deviation`, repeat step 2 with a limit on distance from the polyline.
4. **Local-optima and line handling.** The problem is nonconvex. Between moving states, retry from
   other starts if a section takes much longer than along the polyline, and keep the shortest
   motion. Between rest states, if the path is more than 22% longer than the polyline, repeat with a
   detour penalty unless that makes the trajectory more than 10% slower. Collinear waypoints are
   solved as one joint (leaving the line only if more than 0.3% faster and allowed by `max_path_deviation`).
   With zero deviation, the motion stops at every corner. `smoothing_steps` relaxes non-limiting
   joints without increasing the duration.
5. **Output.** Convert the profiles directly to a `PiecewisePolyPath` in
   `parameterizer::CubicSpline`, with uniform time scaling when `duration` or `cycle_time` extends
   the minimum duration.

For the mathematical formulation, closed-form reachability, SLP solver, and realization details,
see [Zuegig: exact-limits waypoint optimization](zuegig-algorithm.md).

## Planning time

Median times for random waypoints and 1 to 8 joints, on one core of a cloud server:

| Waypoints | Between states at rest | With `max_path_deviation` |
|---|---|---|
| 3 to 8 | 0.5 ms | 1.3 ms |
| 9 to 16 | 2 ms | 6 ms |
| 17 to 40 | 9 ms | 50 ms |

Dense waypoints on drawn shapes, such as 200 on a spiral or a gear, take 10 to 30 ms.

Single problems can take several times as long, especially with moving states or a tight
`max_path_deviation`, where more than one start is needed. This makes the mean 1.5 to 2 times the
median, and 4 to 5 times with `max_path_deviation`.
