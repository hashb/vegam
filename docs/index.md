# vegam

**Time-optimal path parameterization for robots. Fast. Smooth. Extensible.**

Suppose you have already found a safe, collision-free path for your robot—a
list of joint positions or a smooth curve connecting waypoints. That path
tells the robot *where* to go, not *how fast* to move.

**vegam** computes the fastest timing along that path, from rest to rest or
between [moving states](guide/end-states.md), while
respecting physical limits on joint velocity, acceleration, **jerk**, torque,
torque rate, and Cartesian tool motion. It is a self-contained C++17 library
whose only dependency is Eigen, with Python bindings modeled on
[toppra](https://github.com/hungpham2511/toppra), plus Rust, WebAssembly, and
ROS 2 support.

Install it with `uv pip install pyvegam`, then `import vegam`. See
[Getting started](getting-started.md#install) for C++, Rust, and other options.

```python
import numpy as np
import vegam
from vegam import constraint

# 1. Define a smooth path through 6-joint waypoints (where to go).
waypoints = np.array(
    [
        [0.0, -1.2, 1.4, -1.6, -1.5, 0.0],
        [0.6, -1.0, 1.0, -1.2, -1.2, 0.4],
        [1.2, -0.6, 0.4, -1.4, -1.0, 0.9],
        [1.6, -0.9, 0.9, -1.8, -1.4, 1.2],
    ]
)
path = vegam.SplineInterpolator(waypoints, bc_type="clamped")

# 2. Declare the robot's physical limits (how fast and smoothly it may move).
limits = [
    constraint.JointVelocity(2.0 * np.ones(6)),
    constraint.JointAcceleration(5.0 * np.ones(6)),
    constraint.JointJerk(30.0 * np.ones(6)),
]

# 3. Compute the fastest safe timing and sample it for your controller.
result = vegam.plan(path, limits)
assert result.ok, result.data.message
traj = result.trajectory
q, qd, qdd, qddd = traj.eval_derivatives(np.linspace(0, traj.duration, 500))
```

In the animation below, the same 6-DOF UR5e path is timed twice: first with
velocity and acceleration limits only (`TOPPRA`), and then with a joint jerk
limit added (`TOPPRA3`). Adding the jerk limit replaces abrupt acceleration
jumps with smooth ramps at a modest cost in total duration.

<div class="vviz" data-viz="ur5e"></div>

## Choose your path

The documentation is organized in five layers, from plain-English intuition at
the top to solver internals and research papers at the bottom. Start at the
layer that matches what you need today:

1. Start here *(new to path timing)*
: [Core concepts](concepts.md) explains paths, timing, velocity, acceleration,
  and jerk with no math prerequisites. [Getting started](getting-started.md)
  gets vegam installed and running your first 10-line trajectory in Python or
  C++. The [5-step tutorial](tutorial.md) walks through waypoints, jerk limits,
  corner blending, controller ticks, and reading diagnostics.
  [Which tool should I use?](choosing-a-tool.md) compares vegam with toppra,
  Ruckig, and MoveIt 2.

2. User guide *(building a real application)*
: [Paths and timing](guide/paths.md) for choosing splines, blends, smoothing,
  and cycle alignment; [Constraints](guide/constraints.md) for joint limits,
  torques, Cartesian tool bounds, path-varying zones, and custom constraints;
  [Results, errors, and tuning](guide/diagnostics.md) for status codes, logs,
  and solver options; [Zuegig waypoint planning](guide/zuegig.md);
  [Moving start and end states](guide/end-states.md) for changing a motion while
  the robot moves;
  and [Porting from toppra](porting.md).

3. Examples & integrations *(learn by running)*
: Side-by-side UR5e physics demos in the [MuJoCo UR5e gallery](mujoco-examples.md),
  short runnable scripts in [Python examples](examples.md),
  [C++, Pinocchio, and ROS 2](cpp-examples.md),
  [Rust bindings](rust.md), and [WebAssembly](wasm.md).

4. Deep dive & research *(math, internals, and papers)*
: [How vegam works](guide/index.md) introduces the three-phase pipeline,
  followed by [Path parameterization](guide/parameterization.md),
  [TOPP-RA](guide/toppra.md), [TOPPRA3](guide/toppra3.md), and
  [Limit enforcement](guide/limit-enforcement.md).
  [Design and internals](design.md) covers `QuinticIPM`, `LP2D`, gridpoint
  selection, and blending/smoothing algorithms.
  [Research references](references.md) collects the annotated bibliography and
  paper DOIs.

5. API reference *(exact signatures)*
: [API overview](api/index.md), [Python API](api/python.rst), and
  [C++ API](api/cpp.rst).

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
:caption: Examples & integrations

mujoco-examples
examples
cpp-examples
rust
wasm
```

```{toctree}
:hidden:
:caption: Deep dive & research

Overview <guide/index>
guide/parameterization
guide/toppra
guide/toppra3
guide/limit-enforcement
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
