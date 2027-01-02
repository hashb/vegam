# Python tutorial

Plan trajectories for a 6-DOF arm in five steps, using only `vegam` and `numpy`. The
snippets build on each other.

(step-1-move-a-6-dof-arm-through-waypoints)=

## Step 1: Interpolate waypoints

`SplineInterpolator` fits a cubic spline through a `(num_waypoints, dof)` array:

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

- `bc_type="clamped"` sets $q'(s) = 0$ at both ends, which suits rest-to-rest motion.
- The path positions of the waypoints default to normalized chord length on `[0, 1]`.
  `path.waypoint_positions` returns them.
- `time_at_path_position` evaluates the inverse $t(s)$. Here it gives the arrival time at
  each waypoint, for example to trigger a gripper or camera.

## Step 2: Limit jerk

A second-order solution has bang-bang acceleration, which excites structural vibration on
real hardware. Adding a `JointJerk` constraint makes the problem third-order, and `plan`
switches to `TOPPRA3`:

```python
jerk_limits = limits + [constraint.JointJerk(np.full(6, 150.0))]

smooth = vegam.plan(path, jerk_limits)
assert smooth.ok, smooth.data.message
print(f"Duration: {smooth.trajectory.duration:.3f} s")
```

Bounding the jerk increases the duration from 1.035 s to 1.180 s.
`python -m examples.waypoints` compares the two:

```text
TOPPRA: 1.035 s
Waypoint times: [0.    0.302 0.598 1.035]
TOPPRA3: 1.180 s
Waypoint times: [0.    0.372 0.669 1.18 ]
```

<div class="vviz" data-viz="ur5e"></div>

## Step 3: Blend corners

Pick-and-place motions are usually piecewise linear. A polyline is only $C^0$, so planning
it segment by segment means a full stop at every corner. `BlendedPath` replaces each corner
with a $C^2$ blend, here within 0.05 rad per joint:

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
```

This is 20% faster than stopping at the corners (`python -m examples.stop_or_blend`):

```text
Stop at each waypoint: 2.092 s
Blend with 0.05 rad tolerance: 1.674 s
Times at the blend centers: [0.    0.489 1.185 1.674]
```

<div class="vviz" data-viz="example" data-example="stop_or_blend"></div>

## Step 4: Align with the controller cycle

Adjust the final duration with these options:

- `duration` sets a fixed duration by uniform time scaling.
- `cycle_time` rounds the duration up to an integer multiple of the controller period, here
  4 ms (250 Hz).

```python
options = vegam.fast_plan_options(duration=1.6, cycle_time=0.004)
on_time = vegam.plan(path, jerk_limits, options=options)
assert on_time.ok, on_time.data.message

times, q, qd, qdd, qddd = on_time.trajectory.sample_at_cycle(0.004)
print(f"{len(times) - 1} controller ticks, arriving at {times[-1]:.3f} s")
```

```text
400 controller ticks, arriving at 1.600 s
```

A duration below the time-optimal one fails with `ERR_TARGET_DURATION`, and
`minimum_duration` reports the bound:

```python
too_short = vegam.plan(path, jerk_limits, options=vegam.fast_plan_options(duration=0.1))
if not too_short.ok:
    print(f"{too_short.status.name}: needs at least {too_short.data.minimum_duration:.3f} s")
```

`examples/controller_ticks.py` does the same for a point-to-point motion:

<div class="vviz" data-viz="example" data-example="controller_ticks"></div>

## Step 5: Find the limiting constraint

`result.data` reports the constraint with the highest limit ratio and its path position, or
the reason for a failure:

```python
result = vegam.plan(blended_path, jerk_limits)
data = result.data

if result.ok:
    limit = jerk_limits[data.limiting_constraint]
    print(f"Tightest limit: {type(limit).__name__} at s = {data.limiting_position:.3f}")
else:
    print(f"Failed ({result.status.name}): {data.message}")
```

```text
Tightest limit: JointVelocity at s = 1.694
```

A `BlendedPath` is parameterized by the Euclidean arc length of the polyline in joint space,
so $s$ is not normalized to `[0, 1]`.

:::{important}
On failure, `result.trajectory` is `None`. With `ERR_LIMITS_NOT_SATISFIED` and
`ERR_TARGET_DURATION`, `result.best_attempt` holds the best attempt for inspection only. It can
violate the constraints or miss the target duration. Execute a trajectory only if `result.ok` is
`True`.
:::

`python -m examples.diagnostics` shows an infeasible problem, where the shoulder torque limit
is below the static gravity load.

## Next steps

- [Paths and timing](guide/paths.md): splines, blends, smoothing, and
  gridpoints.
- [Constraints](guide/constraints.md): torque, Cartesian tool,
  path-varying, and custom constraints.
- [Results, errors, and tuning](guide/diagnostics.md): return codes,
  presets, and solver objects.
- [MuJoCo gallery](mujoco-examples.md): task-level constraints in physics
  simulation.
