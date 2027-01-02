# Zuegig waypoint planning

Jointly optimize inter-waypoint joint-space motion and arrival times when you
do not need to follow a fixed geometric path.

`planWaypoints()` / `plan_waypoints()` is available in C++, Python, Rust, and
[WebAssembly](../wasm.md#waypoint-planning).

Unlike `plan()`, which parameterizes a fixed geometric path, `planWaypoints()`
is backed by `zuegig`'s exact jerk-limited multi-waypoint solver. It jointly
optimizes the waypoint velocities, accelerations, and section durations
directly against exact single-segment time-optimal profiles. Because the
inter-waypoint geometry is free, it can achieve shorter durations than
parameterizing a fixed spline through the same waypoints.

Properties of the solution:

- returns the same `PlanResult` / `Plan` and `Parameterizer` / `Trajectory`
  types as `plan()` (specifically `parameterizer::CubicSpline`, or
  `parameterizer::Stationary` when duration is zero);
- interpolates every waypoint exactly and reports each arrival time via
  `trajectory->waypointTimes()` / `trajectory.waypoint_times` /
  `trajectory.waypoint_times()`;
- starts and ends at rest (zero velocity and acceleration), or in the
  [states you give](end-states.md);
- is a $C^2$ cubic polynomial in time with piecewise-constant joint jerk;
- satisfies constant or position-dependent (stepped, scaled, or varying)
  `JointVelocity` and `JointAcceleration` constraints (symmetric or asymmetric
  with `lower < 0 < upper`) and symmetric `JointJerk` constraints, plus optional
  `max_path_deviation`, `lower_bound` / `upper_bound`, `duration`, and
  `cycle_time`. Position-dependent limits are
  [best effort](#position-dependent-limits).

## Position-dependent limits

With `S + 1` waypoints, segment `k = 0..S-1` between two waypoints covers the
positions `[k / S, (k + 1) / S]`. Each segment gets one constant limit per joint,
the tightest one found inside it, so a slow zone slows down every segment it
touches.

Support for limits that are given as functions is best effort:

- **Scale points are exact.** For limits scaled by points, such as
  `scale=(positions, factors)` in Python, `Limits(...).scaled(positions, factors)`
  in C++, or `{ s, v }` in WebAssembly, the tightest limit in each segment is found
  exactly.
- **Functions are sampled.** A function of the position is read at 9 points per
  segment: next to both ends and at every eighth in between. A slow zone that
  falls between two of these points is missed, and the motion can then exceed the
  limit there, although the status is `OK`. A zone wider than an eighth of a segment
  is always found. Where a function varies smoothly, its lowest value can lie between
  two points, so the motion can exceed the limit slightly.
- **Post-solve verification.** `planWaypoints()` verifies the returned
  trajectory against all constraints on dense samples per spline interval and
  populates `limits_satisfied`, `max_limit_ratio`, `limiting_constraint`, and
  `limiting_position` in `result.data`. If a narrow slow zone in a limit
  function was missed during solving and the sampled ratio exceeds `1 + 5e-4`
  (with up to `1e-3` additional allowance at moving endpoints),
  `planWaypoints()` still returns `OK` with the trajectory, sets
  `limits_satisfied = False`, and records a warning in `result.data.warnings`.

If a narrow slow zone matters, give it as scale points, or make it wider than an
eighth of a segment. In Rust, limits that vary are always functions.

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

## Python example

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

`planWaypoints()` delegates the solve to `zuegig` (`src/algorithm/zuegig`), a
fork of [Ruckig](https://github.com/pantor/ruckig)
([Berscheid & Kröger, 2021](../references.md#jerk-limited-waypoint-trajectories))
that adds intermediate waypoints:

1. The start is a guess of the velocities and accelerations $(v_k, a_k)$ at all
   waypoints and of all section durations $h_k$. It follows the polyline through the
   waypoints about as fast as the limits allow, and does not have to be possible.
   With 24 or more sections, it is instead the optimized motion through the corners
   and every fourth waypoint between them.
2. An optimizer improves all of these values at once. It rests on one observation:
   for a fixed duration, the states that a section can connect form a convex set, and
   its boundary has a closed form. The fastest way to gain velocity in that time gives
   a limit for $v_{k+1}$, and the fastest way to cover distance gives a limit for
   $p_{k+1}$. So the optimizer knows the exact limits of every section and their
   derivatives, without dividing it into pieces. It solves a sequence of linear
   programs. Their matrices are block tridiagonal in the waypoints, so
   the time for one is linear in the waypoint count. Position bounds become a limit on
   the distance that a joint needs to turn around.
3. The exact third-order time-optimal profiles of every section are synchronized
   for these states. Optional position bounds and polyline path deviation limits are
   enforced on the result. If it exceeds the path deviation, the second step is repeated
   with a limit on the distance from the polyline.
4. The problem is not convex, so the result is a local optimum. Between moving
   states, a section that takes much longer than along the polyline is a sign of a
   bad one. Then, the optimizer tries other starts, and the shortest motion wins.
   Between states at rest, if the resulting path is more than 22% longer than the
   polyline through the waypoints, the optimization is repeated with a higher cost on
   such detours, unless this makes the trajectory more than 10% longer in time.

   Waypoints on a straight line are planned as the motion of a single joint. If the
   joints can be more than 0.3% faster by leaving the line, they do, unless
   `max_path_deviation` forbids it. With zero
   allowed deviation, the motion stops at every corner, and the lines between the
   corners are solved separately. `smoothing_steps` relaxes joints that do not limit the
   duration, at no cost in time.
5. The profiles are converted directly into a `PiecewisePolyPath` wrapped in
   `parameterizer::CubicSpline` (with exact uniform time-scaling when `duration`
   or `cycle_time` extends the minimum duration).

## Options

| Option | Default | Meaning |
|---|---|---|
| `max_path_deviation` | `infty` | Maximum Euclidean deviation from the waypoint polyline (`>= 0`). |
| `duplicate_tolerance` | `0` | L-infinity threshold for collapsing consecutive near-duplicate waypoints (`0` collapses exact duplicates only). |
| `lower_bound` | `{}` | Optional per-joint lower position bounds (empty or size `dof`). |
| `upper_bound` | `{}` | Optional per-joint upper position bounds (empty or size `dof`). |
| `duration` | `0` | Target duration [s] (`0` = minimum time). Shorter targets return `ERR_TARGET_DURATION` with `trajectory` null and the unscaled trajectory in `best_attempt`. |
| `cycle_time` | `0` | Controller period [s] to quantize duration up to (`0` = none). |
| `smoothing_steps` | `0` | Zero-duration-cost slack-axis smoothing passes (`>= 0`). |

## Planning time

Median times for random waypoints and 1 to 8 joints, on one core of a cloud server:

| Waypoints | Between states at rest | With `max_path_deviation` |
|---|---|---|
| 3 to 8 | 0.5 ms | 1.3 ms |
| 9 to 16 | 2 ms | 6 ms |
| 17 to 40 | 9 ms | 50 ms |

Dense waypoints on drawn shapes, such as 200 on a spiral or a gear, take 10 to 30 ms.

Single problems can take several times as long, in particular with moving states or a
tight path deviation limit, where more than one start is needed. Therefore the mean is
1.5 to 2 times the median, and 4 to 5 times with `max_path_deviation`.

## Limitations

- Only `JointVelocity` and `JointAcceleration` bounds (symmetric or asymmetric
  with `lower < 0 < upper`) and symmetric `JointJerk` bounds (constant or
  position-dependent). Custom, Cartesian, and torque constraints are not
  supported.
- Position-dependent limits are [best effort](#position-dependent-limits).
- Collision checking is not performed.
- Global optimality is not guaranteed across non-convex multi-axis couplings.
