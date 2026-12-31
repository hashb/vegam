# Python examples

Runnable Python scripts progressing from a single joint to torque limits,
diagnostics, and custom constraints. Run any of them from a repository checkout
once vegam is installed (`uv pip install .`):

```bash
python -m examples.one_joint
```

| Example | Feature shown | Script |
|---|---|---|
| [One joint, two poses](#one-joint-two-poses) | Minimal 1-DOF trapezoidal profile | `examples/one_joint.py` |
| [Six joints through waypoints](#six-joints-through-waypoints) | `TOPPRA` vs. `TOPPRA3` and `time_at_path_position` | `examples/waypoints.py` |
| [Arrive on a controller tick](#arrive-on-a-controller-tick) | `duration`, `cycle_time`, `sample_at_cycle`, `minimum_duration` | `examples/controller_ticks.py` |
| [Stop or blend at a waypoint](#stop-or-blend-at-a-waypoint) | `BlendedPath` vs. stopping at corners | `examples/stop_or_blend.py` |
| [Carry a heavy payload](#carry-a-heavy-payload) | `JointTorque` with MuJoCo inverse dynamics | `examples/mujoco_ur5e/heavy_payload.py` |
| [Inspecting diagnostics, errors, and logs](#inspecting-diagnostics-errors-and-logs) | `ParameterizationData`, `ReturnCode`, `log_handler` | `examples/diagnostics.py` |
| [Writing custom constraints in Python](#writing-custom-constraints-in-python) | `LinearConstraint` subclasses up to third order | `examples/custom_constraints.py` |
| [Free motion between waypoints](#free-motion-between-waypoints) | Experimental `plan_waypoints` and `waypoint_times` | `examples/zuegig.py` |

The first four scripts need only `vegam` and `numpy` (and are walked through
step by step in the [5-step Python tutorial](tutorial.md)). The animations
alongside them run interactively in the browser with Three.js using
trajectories computed during the documentation build.

Looking for more?

- Six physics-based constraint demos: [MuJoCo UR5e gallery](mujoco-examples.md).
- C++, Pinocchio, and ROS 2: [C++, Pinocchio, and ROS 2](cpp-examples.md).
- Rust equivalents (`cargo run --example waypoints`): [Rust bindings](rust.md).
- Migrating from `toppra`: [Porting from toppra](porting.md).

## One joint, two poses

Point-to-point motion of a single joint from `0.0` to `1.2` rad under velocity
and acceleration limits, evaluated via `eval_derivatives`. In the animation,
the scalar trajectory drives the UR5e base joint.

<div class="vviz" data-viz="example" data-example="one_joint"></div>

```{literalinclude} ../examples/one_joint.py
:language: python
```

## Six joints through waypoints

Construct a clamped cubic spline with `SplineInterpolator` and compare
second-order (`TOPPRA`) against jerk-limited (`TOPPRA3`) parameterization.
Adding `JointJerk` switches `vegam.plan` from `TOPPRA` to `TOPPRA3`, replacing
bang-bang acceleration jumps with continuous ramps. Waypoint arrival times
are recovered via `time_at_path_position`.

<div class="vviz" data-viz="ur5e"></div>

```{literalinclude} ../examples/waypoints.py
:language: python
```

## Arrive on a controller tick

Pass `duration` to stretch a trajectory to a fixed arrival time and
`cycle_time` to quantize duration up to an integer multiple of a controller
period (`4 ms` / `250 Hz` here). The first call intentionally requests an
infeasible `0.1 s` duration to illustrate recovering `minimum_duration` from
`result.data` before re-planning and sampling with `sample_at_cycle`.

<div class="vviz" data-viz="example" data-example="controller_ticks"></div>

```{literalinclude} ../examples/controller_ticks.py
:language: python
```

## Stop or blend at a waypoint

For polyline paths (e.g., pick-and-place moves), planning each segment
separately forces full stops at interior waypoints. `BlendedPath` inserts $C^2$
corner blends within a per-joint tolerance so the arm traverses corners without
stopping.

<div class="vviz" data-viz="example" data-example="stop_or_blend"></div>

```{literalinclude} ../examples/stop_or_blend.py
:language: python
```

## Carry a heavy payload

A UR5e carries a 5 kg payload with actuator torques clamped at 45% of rated
capacity. Under joint velocity and acceleration limits alone, shoulder torque
saturates and the tool drifts off the path; adding `JointTorque` (via MuJoCo
inverse dynamics) respects actuator limits and maintains tracking accuracy.

<div class="vviz" data-viz="torque"></div>

```{literalinclude} ../examples/mujoco_ur5e/heavy_payload.py
:language: python
```

Run it locally with `python -m examples.mujoco_ur5e.heavy_payload` (see
[Running the simulations locally](mujoco-examples.md#running-the-simulations-locally)
for MuJoCo setup and MP4 export).

## Inspecting diagnostics, errors, and logs

Demonstrates reading `result.data` (`limiting_constraint`, `limiting_position`,
`max_limit_ratio`, `message`) on success, handling infeasibility (25 N m
shoulder torque limit cannot support gravity) via `ReturnCode` and
`result.data.message`, and forwarding C++ core logs to Python `logging` via
`vegam.log_handler`. See [Results, errors, and tuning](guide/diagnostics.md).

```{literalinclude} ../examples/diagnostics.py
:language: python
```

## Writing custom constraints in Python

If you need a limit vegam does not ship out of the box, subclass
`vegam.constraint.LinearConstraint` and write vectorized NumPy callbacks. This
example implements three custom constraints alongside the built-in ones:

- `CoupledAcceleration`: bounds the combined acceleration of a coupled wrist
  ($|w \cdot \ddot q| \le \text{limit}$).
- `KineticEnergy`: caps total kinetic energy
  ($\frac{1}{2} \dot q^T M(q) \dot q \le E_{\max}$) via `xbound`.
- `CoupledJerk`: bounds coupled wrist jerk (third-order, handled by `TOPPRA3`).

See [Custom constraints](guide/constraints.md#custom-constraints) for the
coefficient equations and expected array shapes.

```{literalinclude} ../examples/custom_constraints.py
:language: python
```

## Free motion between waypoints

When only the waypoints matter and not the path between them, the experimental
`plan_waypoints` chooses the motion and the arrival times together. This example
plans a six-joint move twice: without a path limit, and then within `0.05 rad` of
the straight lines between the waypoints and aligned to a 4 ms controller clock.
See [Zuegig waypoint planning](guide/zuegig.md) for its options and limitations.

```{literalinclude} ../examples/zuegig.py
:language: python
```
