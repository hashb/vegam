# vegam

**Time-optimal path parameterization with jerk and torque-rate constraints.**

Given a geometric path $q(s)$ in joint space and kinematic or dynamic
constraints, **vegam** computes a rest-to-rest time parameterization $s(t)$
minimizing traversal duration subject to the limits.

Built on [TOPP-RA](https://arxiv.org/abs/1707.07239), vegam supports joint
velocity, acceleration, torque, torque-rate, and **jerk** limits alongside
Cartesian tool velocity, acceleration, and jerk limits. It is a C++17 library
whose only dependency is Eigen, with Python bindings modeled on
[toppra](https://github.com/hungpham2511/toppra), as well as Rust and
WebAssembly bindings.

```python
import numpy as np
import vegam
from vegam import constraint

waypoints = np.array(
    [
        [0.0, -1.2, 1.4, -1.6, -1.5, 0.0],
        [0.6, -1.0, 1.0, -1.2, -1.2, 0.4],
        [1.2, -0.6, 0.4, -1.4, -1.0, 0.9],
        [1.6, -0.9, 0.9, -1.8, -1.4, 1.2],
    ]
)
path = vegam.SplineInterpolator(waypoints)

limits = [
    constraint.JointVelocity(2.0 * np.ones(6)),
    constraint.JointAcceleration(5.0 * np.ones(6)),
    constraint.JointJerk(30.0 * np.ones(6)),
]

result = vegam.plan(path, limits)
assert result.ok, result.data.message
traj = result.trajectory
q, qd, qdd, qddd = traj.eval_derivatives(np.linspace(0, traj.duration, 500))
```

The diagram follows a call to `vegam.plan` from the input path through
optimization and sampled limit checks.

<div class="vviz" data-viz="pipeline"></div>

## Documentation map

Installation and quickstart
: [Getting started](getting-started.md) for Python and C++, the
  [Rust guide](rust.md), and the [WebAssembly guide](wasm.md).

Examples
: Short runnable scripts in [Examples](examples.md), side-by-side UR5e
  simulations in the [MuJoCo UR5e gallery](mujoco-examples.md), and
  [C++ and Pinocchio examples](cpp-examples.md).

User guide
: [Paths and timing](guide/paths.md),
  [Constraints](guide/constraints.md),
  [Results, errors, and tuning](guide/diagnostics.md), and the experimental
  [Waypoint solver](guide/waypoint-solver.md).

Migrating from toppra
: [Porting from toppra](porting.md) for `vegam.compat.toppra` and the native
  API mapping.

Algorithm and internals
: [How vegam works](guide/index.md) for TOPP-RA, TOPPRA3, and sampled limit
  enforcement, followed by [Design and internals](design.md) for solver
  formulation and benchmarks.

API reference
: [API overview](api/index.md), [Python API](api/python.rst), and
  [C++ API](api/cpp.rst).

```{toctree}
:hidden:
:caption: Start here

getting-started
examples
mujoco-examples
cpp-examples
```

```{toctree}
:hidden:
:caption: User guide

guide/paths
guide/constraints
guide/diagnostics
guide/waypoint-solver
porting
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
design
```

```{toctree}
:hidden:
:caption: API reference

Overview <api/index>
api/python
api/cpp
```
