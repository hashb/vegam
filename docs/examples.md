# Python examples

Run these from a repository checkout with vegam installed:

```bash
python -m examples.one_joint
```

| Example | Shows |
|---|---|
| [One joint](#one-joint-two-poses) | 1-DOF trapezoidal velocity profile |
| [Waypoints](#a-6-dof-path-through-waypoints) | `TOPPRA` vs. `TOPPRA3` on a cubic spline |
| [Controller cycle](#arrive-on-a-controller-tick) | `duration`, `cycle_time`, `sample_at_cycle`, `minimum_duration` |
| [Corner blending](#stop-or-blend-at-a-waypoint) | `BlendedPath` vs. stopping at corners |
| [Payload](#move-a-heavy-payload) | `JointTorque` with MuJoCo inverse dynamics |
| [Diagnostics and logs](#inspecting-diagnostics-errors-and-logs) | `ParameterizationData`, return codes, `log_handler` |
| [Custom constraints](#writing-custom-constraints-in-python) | `LinearConstraint` subclasses of second and third order |
| [Waypoint planning](#free-motion-between-waypoints) | `plan_waypoints` with and without a path deviation bound |

The [tutorial](tutorial.md) explains the first four. There are more examples with
[MuJoCo](mujoco-examples.md), in [C++ and ROS 2](cpp-examples.md), and in
[Rust](rust.md).

## One joint, two poses

Point-to-point motion of one joint under velocity and acceleration limits.

<div class="vviz" data-viz="example" data-example="one_joint"></div>

```{literalinclude} ../examples/one_joint.py
:language: python
```

## A 6-DOF path through waypoints

A clamped cubic spline through four waypoints, parameterized with second-order constraints
(`TOPPRA`) and with an added `JointJerk` constraint (`TOPPRA3`).

<div class="vviz" data-viz="ur5e"></div>

```{literalinclude} ../examples/waypoints.py
:language: python
```

## Arrive on a controller tick

A target duration of 0.1 s is infeasible and returns `minimum_duration`. A feasible one of 1.6 s is
aligned to a 4 ms cycle and sampled.

<div class="vviz" data-viz="example" data-example="controller_ticks"></div>

```{literalinclude} ../examples/controller_ticks.py
:language: python
```

## Stop or blend at a waypoint

A pick-and-place polyline, planned segment by segment with a stop at each corner, and as one
`BlendedPath` with $C^2$ corner blends.

<div class="vviz" data-viz="example" data-example="stop_or_blend"></div>

```{literalinclude} ../examples/stop_or_blend.py
:language: python
```

## Move a heavy payload

A UR5e carries 5 kg with its actuator torques clamped to 45% of their rating. Without `JointTorque`,
the shoulder torque saturates and the tool drifts off the path. MuJoCo provides the inverse
dynamics.

<div class="vviz" data-viz="torque"></div>

```{literalinclude} ../examples/mujoco_ur5e/heavy_payload.py
:language: python
```

Run it with `python -m examples.mujoco_ur5e.heavy_payload`. It needs
[MuJoCo](mujoco-examples.md#running-the-simulations-locally).

(inspecting-diagnostics-errors-and-logs)=

## Diagnostics, errors, and logs

Reads the limiting constraint of a feasible problem, then handles an infeasible one, where a 25 N m
limit on the shoulder is below the static gravity torque of about 32 N m. Core logs are forwarded to Python
`logging`. See
[Results, errors, and tuning](guide/diagnostics.md).

```{literalinclude} ../examples/diagnostics.py
:language: python
```

(writing-custom-constraints-in-python)=

## Custom constraints

Defines these `LinearConstraint` subclasses:

- `CoupledAcceleration` bounds $|w \cdot \ddot q|$ for a coupled wrist.
- `KineticEnergy` bounds $\frac{1}{2} \dot q^T M(q) \dot q$ with a direct bound on $x = \dot s^2$.
- `CoupledJerk` bounds $|w \cdot \dddot q|$, a third-order constraint.

See [Custom constraints](guide/constraints.md#custom-constraints) for the canonical form and array
shapes.

```{literalinclude} ../examples/custom_constraints.py
:language: python
```

## Free motion between waypoints

`plan_waypoints` optimizes the geometry between waypoints together with the timing. This script plans
a 6-DOF motion without a path constraint, and then with a maximum deviation of 0.05 rad from the
waypoint polyline and a 4 ms cycle time. See
[Zuegig waypoint planning](guide/zuegig.md).

```{literalinclude} ../examples/zuegig.py
:language: python
```
