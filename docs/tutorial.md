# 5-step Python tutorial

This hands-on tutorial builds directly on [Getting started](getting-started.md).
In five short steps, you will go from moving a single joint to planning smooth,
blended, tick-aligned trajectories for a 6-DOF arm and diagnosing what limits
its speed.

Every snippet uses only `vegam` and `numpy`, and matches a runnable script in
`examples/`.

## Step 1: Move a 6-DOF arm through waypoints

Real robot motions usually pass through several poses (waypoints), not just a
start and end. Give `SplineInterpolator` a `(num_waypoints, dof)` array to
thread a smooth curve through all of them:

```python
import numpy as np
import vegam
from vegam import constraint

waypoints = np.array(
    [
        [-1.2, -1.9, 2.0, -1.7, -1.57, 0.0],
        [-0.5, -1.3, 1.5, -1.8, -1.57, 0.6],
        [0.4, -1.1, 1.1, -1.6, -1.57, 1.2],
        [1.2, -1.8, 2.1, -1.9, -1.57, 0.4],
    ]
)
path = vegam.SplineInterpolator(waypoints, bc_type="clamped")

limits = [
    constraint.JointVelocity(np.full(6, np.pi)),
    constraint.JointAcceleration(np.full(6, 20.0)),
]

result = vegam.plan(path, limits)
assert result.ok, result.data.message
traj = result.trajectory
print(f"Duration: {traj.duration:.3f} s")
print("Waypoint times:", np.round(traj.time_at_path_position(path.waypoint_positions), 3))
```

A few details worth noticing:

- **`bc_type="clamped"`** sets the slope $q'(s) = 0$ at both endpoints, which
  pairs cleanly with rest-to-rest motion and keeps the curve flat at the start
  and finish.
- **`path.waypoint_positions`** returns the path coordinate $s$ of each input
  waypoint—vegam spaces them automatically by the distance between waypoints on
  `[0, 1]`, so you rarely need to pass `path_positions` yourself.
- **`traj.time_at_path_position(...)`** converts those path coordinates into
  exact arrival timestamps in seconds—handy for triggering a gripper or camera
  right as the arm passes a waypoint.

## Step 2: Add jerk limits for smooth motion

With only velocity and acceleration limits, `vegam.plan` runs `TOPPRA`, which
can jump instantaneously between full acceleration and full braking. On real
hardware, those jumps excite vibration, wear gears, and spill liquids.

Add one line—`constraint.JointJerk`—and `vegam.plan` automatically switches to
`TOPPRA3`:

```python
jerk_limits = limits + [constraint.JointJerk(np.full(6, 150.0))]

smooth = vegam.plan(path, jerk_limits)
assert smooth.ok, smooth.data.message
print(f"TOPPRA3 duration: {smooth.trajectory.duration:.3f} s")
print("Waypoint times:", np.round(smooth.trajectory.time_at_path_position(path.waypoint_positions), 3))
```

Running `python -m examples.waypoints` compares the two plans side by side:

```text
TOPPRA: 1.043 s
Waypoint times: [0.    0.307 0.603 1.043]
TOPPRA3: 1.180 s
Waypoint times: [0.    0.372 0.669 1.18 ]
```

Watch the acceleration curve in the UR5e animation below: adding `JointJerk`
turns sharp vertical cliffs into smooth ramps for just ~0.14 s of extra time.

<div class="vviz" data-viz="ur5e"></div>

## Step 3: Round sharp corners without stopping

For pick-and-place moves, you often want straight lines (lift up, move across,
lower down) rather than a curvy spline that might swing past the corners. If
you plan each straight segment separately, the robot must brake to a complete
stop at every intermediate waypoint.

`BlendedPath` keeps the straight lines and inserts a smooth corner blend within
a per-joint `tolerance` (here `0.05` rad). The arm glides around each corner
without stopping—and every blend stays inside the convex hull of its corner and
neighbors, so it never overshoots past your waypoints.

```python
pick_place = np.array(
    [
        [-1.1, -1.2, 2.1, -2.47, -1.57, 0.0],  # pick
        [-1.1, -1.75, 1.75, -1.57, -1.57, 0.0],  # above the pick
        [0.9, -1.75, 1.75, -1.57, -1.57, 0.8],  # above the place
        [0.9, -1.2, 2.1, -2.47, -1.57, 0.8],  # place
    ]
)
blended_path = vegam.BlendedPath(pick_place, tolerance=0.05)

result = vegam.plan(blended_path, jerk_limits)
assert result.ok, result.data.message
print(f"Blended duration: {result.trajectory.duration:.3f} s")
print(
    "Times at blend centers:",
    np.round(result.trajectory.time_at_path_position(blended_path.waypoint_positions), 3),
)
```

Run `python -m examples.stop_or_blend` to see the difference:

```text
Stop at each waypoint: 2.092 s
Blend with 0.05 rad tolerance: 1.674 s
Times at the blend centers: [0.    0.489 1.185 1.674]
```

Blending saves over 0.4 s (about 20%) on this single pick-and-place move:

<div class="vviz" data-viz="example" data-example="stop_or_blend"></div>

## Step 4: Align with a real-time controller clock

Real robot controllers expect setpoints at a fixed rate—for instance, every
`4 ms` (`250 Hz`). You may also need a move to take an exact target duration
(for example, to synchronize two arms).

Set `duration` in the options to stretch a trajectory to a fixed time, and
`cycle_time` to round the final duration up to a whole multiple of your
controller period:

```python
# Try asking for a duration that is physically too short (0.1 s):
too_short = vegam.plan(path, jerk_limits, options=vegam.fast_plan_options(duration=0.1))
if not too_short.ok:
    print(f"{too_short.status.name}: minimum feasible is {too_short.data.minimum_duration:.3f} s")

# Request a feasible duration aligned to 4 ms (250 Hz) controller ticks:
options = vegam.fast_plan_options(duration=1.6, cycle_time=0.004)
on_time = vegam.plan(path, jerk_limits, options=options)
assert on_time.ok, on_time.data.message

times, q, qd, qdd, qddd = on_time.trajectory.sample_at_cycle(0.004)
print(f"{len(times) - 1} controller ticks, arriving at {times[-1]:.3f} s")
```

Run `python -m examples.controller_ticks` to see vegam reject the infeasible
`0.1 s` target gracefully, tell you the minimum achievable duration (`1.038 s`
on that straight-line move), and sample the `1.6 s` plan at exact 4 ms ticks:

```text
ERR_TARGET_DURATION: The target duration (0.1) is shorter than the time-optimal duration on 52 gridpoint intervals (1.03773).

Minimum duration: 1.038 s
400 controller ticks, arriving at 1.600 s
```

<div class="vviz" data-viz="example" data-example="controller_ticks"></div>

## Step 5: Check results and find what limited speed

When a trajectory feels slower than expected—or fails to plan—`result.data`
tells you exactly *why* and *where* along the path:

```python
result = vegam.plan(blended_path, jerk_limits)
data = result.data

if result.ok:
    print(f"OK: {result.trajectory.duration:.3f} s (solved in {1000 * data.compute_time:.1f} ms)")
    if data.limiting_constraint is not None:
        idx = data.limiting_constraint
        print(
            f"Tightest limit: {type(jerk_limits[idx]).__name__} "
            f"at s = {data.limiting_position:.3f} (ratio {data.max_limit_ratio:.4f})"
        )
else:
    where = f" at s = {data.failure_position:.3f}" if data.failure_position is not None else ""
    print(f"Failed ({result.status.name}){where}: {data.message}")
```

Key habits to take into production:

1. **Always check `result.ok` before executing `result.trajectory`.** On
   failure, `result.trajectory` is `None`; on `ERR_LIMITS_NOT_SATISFIED` and
   `ERR_TARGET_DURATION`, `result.best_attempt` holds the best attempt for
   inspection only—it may exceed a limit or miss your target time.
2. **Use `limiting_constraint` and `limiting_position`** to see which bound
   (velocity, acceleration, jerk, torque, or tool limit) is actually holding
   your robot back.
3. **Use `max_limit_ratio`** to confirm how close you came to the bound (`1.0`
   means right on the limit; up to `1.0005` passes under default tolerance, or
   `1.0001` with `strict_plan_options()`).

For a complete runnable example that includes a gravity-loaded torque failure
and live solver logs, run `python -m examples.diagnostics` (see
[Inspecting diagnostics, errors, and logs](examples.md#inspecting-diagnostics-errors-and-logs)).

## Where to go next

| Goal | Read next |
|---|---|
| See real physics payoffs (spilling liquid, suction cups, friction cones) | [MuJoCo UR5e gallery](mujoco-examples.md) |
| Choose between splines, blends, smoothing, and custom paths | [Paths and timing](guide/paths.md) |
| Add torque, Cartesian tool, path-varying, or custom limits | [Constraints](guide/constraints.md) |
| Handle every error code, tune options, or read solver logs | [Results, errors, and tuning](guide/diagnostics.md) |
| Migrate existing `toppra` scripts | [Porting from toppra](porting.md) |
| Understand the math and solver architecture | [How vegam works](guide/index.md) |
