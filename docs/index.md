# vegam

vegam is a library for time-optimal path parameterization (TOPP). Given a geometric
path $q(s)$ in joint space, it computes the time parameterization $s(t)$ that
minimizes the duration of a rest-to-rest motion, subject to kinematic and dynamic
constraints.

It supports second- and third-order constraints: joint velocity, acceleration, jerk,
torque, and torque rate, and Cartesian tool velocity, acceleration, and jerk. You can
also write your own. vegam is a C++17 library whose only dependency is Eigen, with
bindings for Python, Rust, and WebAssembly.

vegam does not change the path or check it for collisions. It can come from a planner
such as MoveIt 2 or OMPL, or from waypoints. Motions start and end at rest by default,
or between [moving states](guide/end-states.md).

```bash
uv pip install pyvegam
```

```python
import numpy as np
import vegam
from vegam import constraint

# Geometric path: a C2 cubic spline through 6-DOF waypoints [rad].
waypoints = np.array(
    [
        [0.0, -1.2, 1.4, -1.6, -1.5, 0.0],
        [0.6, -1.0, 1.0, -1.2, -1.2, 0.4],
        [1.2, -0.6, 0.4, -1.4, -1.0, 0.9],
        [1.6, -0.9, 0.9, -1.8, -1.4, 1.2],
    ]
)
path = vegam.SplineInterpolator(waypoints, bc_type="clamped")

# Symmetric joint limits [rad/s, rad/s², rad/s³].
limits = [
    constraint.JointVelocity(2.0 * np.ones(6)),
    constraint.JointAcceleration(5.0 * np.ones(6)),
    constraint.JointJerk(30.0 * np.ones(6)),
]

result = vegam.plan(path, limits)
assert result.ok, result.data.message

# Sample q(t) and its first three time derivatives, each of shape (500, 6).
traj = result.trajectory
q, qd, qdd, qddd = traj.eval_derivatives(np.linspace(0, traj.duration, 500))
```

The animation compares two parameterizations of the same path: second-order
(`TOPPRA`), with discontinuous acceleration, and third-order (`TOPPRA3`), with bounded
jerk and a 14% longer duration.

<div class="vviz" data-viz="ur5e"></div>

## Where to go next

- **New to TOPP?** Read [Core concepts](concepts.md), then
  [Getting started](getting-started.md) and the [tutorial](tutorial.md).
- **Not sure vegam fits?** [Which tool should I use?](choosing-a-tool.md)
  compares it with toppra, Ruckig, and MoveIt 2.
- **Replanning while moving?** See [Moving start and end states](guide/end-states.md).
- **Already using toppra?** See [Porting from toppra](porting.md).
- **Planning failed, or the motion is slower than expected?** See
  [Results, errors, and tuning](guide/diagnostics.md).
- **Interested in the algorithms?** [How vegam works](guide/index.md) covers the
  reachability analysis, the interior-point solver, and limit enforcement.

```{toctree}
:hidden:
:caption: Start here

concepts
getting-started
tutorial
choosing-a-tool
```

```{toctree}
:hidden:
:caption: User guide

guide/paths
guide/constraints
guide/diagnostics
guide/zuegig
guide/end-states
porting
```

```{toctree}
:hidden:
:caption: Examples and languages

mujoco-examples
examples
cpp-examples
rust
wasm
```

```{toctree}
:hidden:
:caption: How it works

Overview <guide/index>
guide/parameterization
guide/toppra
guide/toppra3
guide/limit-enforcement
guide/zuegig-algorithm
design
references
```

```{toctree}
:hidden:
:caption: API reference

Overview <api/index>
api/python
api/cpp
```
