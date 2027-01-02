# Moving start and end states

By default, every motion starts and ends at rest. To change a motion while the
robot moves, or to hand over to another motion without stopping, give
`plan()` and `plan_waypoints()` a start state, an end state, or both.

```python
import numpy as np
import vegam
from vegam import constraint

limits = [
    constraint.JointVelocity([2.0, 2.0]),
    constraint.JointAcceleration([5.0, 5.0]),
    constraint.JointJerk([40.0, 40.0]),
]
old = vegam.plan_waypoints(np.array([[0.0, 0.0], [1.0, 0.5], [2.0, 0.0]]), limits).trajectory

# After 0.3 s, a new target arrives. Continue from the state at that time:
new = vegam.plan_waypoints(np.array([[1.0, 1.5]]), limits, start=old.joint_state(0.3))
assert new.ok, new.data.message
```

The new trajectory starts with the position, velocity, and acceleration that the
old one has at 0.3 s, so the controller can switch between them at that time.

## Joint states and path states

`plan_waypoints()` and `plan()` take different states, because one moves freely
between waypoints and the other stays on a path:

| | `plan_waypoints()` | `plan()` |
|---|---|---|
| State | `JointState` | `PathState` |
| `position` | joint positions, or empty | position on the path, or unset |
| `velocity` | joint velocities | path velocity $\dot s \geq 0$ |
| `acceleration` | joint accelerations | path acceleration $\ddot s$ |
| From a trajectory | `joint_state(t)` | `path_state(t)` |

Everything that you leave out is zero, and a state that you leave out is at rest.

- **`JointState`.** With a position, the state is one more waypoint before the
  first or after the last one, so a single waypoint is enough, or none if both
  states have a position. A position equal to the first or last waypoint
  replaces it. Without a position, the velocity and acceleration apply to the
  first or last waypoint itself.
- **`PathState`.** With a position, the motion covers only the part of the path
  after the start position or before the end position. Path positions of the
  result are still those of the whole path. `gridpoints` have to span that part.
  `waypoint_times` is empty then: use `time_at_path_position()`.

```python
path = vegam.SplineInterpolator(np.array([[0.0, 0.0], [1.0, 0.5], [2.0, 0.0]]))
first = vegam.plan(path, limits).trajectory

# A person left the cell after 0.4 s: continue on the same path with a higher speed limit.
faster = [
    constraint.JointVelocity([3.0, 3.0]),
    constraint.JointAcceleration([5.0, 5.0]),
    constraint.JointJerk([40.0, 40.0]),
]
state = first.path_state(0.4)
second = vegam.plan(path, faster, start=state)

# Move over the middle of the path, and arrive there with a path velocity of 0.2:
middle = vegam.plan(
    path,
    limits,
    start=vegam.PathState(position=0.25),
    end=vegam.PathState(position=0.75, velocity=0.2),
)
```

`plan()` can only continue on the same path. For a new path that starts in the
direction of the motion, divide the joint velocity by the path derivative at its
start to get the path velocity. A path in another direction would need a jump in
velocity; use `plan_waypoints()` instead.

## Other languages

### C++

```cpp
using namespace vegam;

PlanResult next = planWaypoints(points, limits, old->jointState(0.3), JointState{});

PathState end;
end.velocity = 0.2;
PlanResult part = plan(path, limits, old->pathState(0.4), end, strictPlanOptions());
```

### Rust

```rust
let next = plan_waypoints_between(
    &points, &limits, &old.joint_state(0.3)?, &JointState::default(), &options)?;

let end = PathState { velocity: 0.2, ..PathState::default() };
let part = plan_between(&path, &limits, &old.path_state(0.4)?, &end, &options)?;
```

### JavaScript

```js
const next = vegam.planWaypoints(points, dof, limits, { start: old.jointState(0.3) });

const part = vegam.plan(path, limits, {
  start: old.pathState(0.4),
  end: { velocity: 0.2 },
});
```

## Which states are possible

A state must be inside the limits, and the limits must allow the motion to go on
from it:

| State | Result |
|---|---|
| Velocity or acceleration outside the limits | `ERR_INVALID_INPUT` |
| Inside, but about to cross a velocity limit, because the jerk limit does not allow the acceleration to drop in time | `ERR_INVALID_INPUT` (`plan_waypoints()`), or one of the errors below |
| No motion found between the states with `plan()` | `ERR_FAIL_CONTROLLABLE`, `ERR_FAIL_FORWARD_PASS`, `ERR_FAIL_JERK_REFINEMENT`, or `ERR_LIMITS_NOT_SATISFIED` |
| No motion found within `lower_bound`, `upper_bound`, or `max_path_deviation` | `ERR_FAIL_FEASIBLE` |
| `duration` or `cycle_time` together with a moving state | `ERR_INVALID_INPUT` |

The message names the state, the joint, and the limit. vegam does not brake a
state from outside the limits back into them. `duration` and `cycle_time` stretch
a motion in time, which would also slow down the states at its ends.

States of an earlier trajectory lie on its limits, give or take its tolerance.
Therefore, a state can exceed the limits by 0.1% with `plan_waypoints()` and by
0.2% with `plan()`. Near such a state, the motion can also exceed them: with
`plan_waypoints()` by 0.1%, and with `plan()` by 0.1% or by as much as the state
itself. With `plan()`, near means within about twice the distance that it takes to
stop. Everywhere else, the tolerance of the options applies.

With `plan()` and `TOPPRA`, the acceleration of a state has no effect, because
the acceleration of its trajectories jumps anyway. It counts for the quintic
spline output and for `TOPPRA3`. A state without velocity whose acceleration
points out of the motion, such as that of the last moment of a stop, is at rest.

## Keep the old motion if it is faster

States on a limit leave very little choice, which makes the problem harder than
between two states at rest. `plan()` still finds a motion as fast as the earlier
one almost every time. In the rare case that it finds none, keep the old motion.

`plan_waypoints()` settles for a slower motion more often. Every motion is valid,
but in our tests with random waypoints, continued from the middle of an earlier
motion:

- With a moving start or a moving end, most motions were as fast as the rest of
  the earlier one. A few in 100 were more than 10% longer, and the worst took
  2.4 times as long. With position bounds, 1 in 9 was more than 10% longer.
- With a moving start and a moving end, 1 in 8 was more than 10% longer. Motions
  of less than a few tenths of a second can take many times as long, because the
  solver takes a detour to match both states.

If the waypoints ahead did not change, compare the durations and keep the old
motion if it is faster, or if there is no new one:

```python
t = 0.3
replanned = vegam.plan_waypoints(np.array([[1.0, 0.5], [2.0, 0.0]]), limits, start=old.joint_state(t))
if replanned.ok and replanned.trajectory.duration < old.duration - t:
    old = replanned.trajectory
```
