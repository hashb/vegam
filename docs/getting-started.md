# Getting started

Install vegam and plan your first rest-to-rest trajectory in Python or C++.
If you are new to path parameterization concepts, read
[Core concepts](concepts.md) first (it takes about three minutes).

## Install

### Python

Install the `pyvegam` package from PyPI and import it as `vegam`. Prebuilt
wheels are available for Python 3.10+ on Linux (`x86-64` and `aarch64`), macOS
(Apple silicon), and Windows (`x86-64`).

```bash
uv pip install pyvegam
```

:::{important}
The package named `vegam` on PyPI is an unrelated project. Install `pyvegam`,
then `import vegam`.
:::

To build from a local repository checkout instead, you only need a C++17
compiler—CMake, Ninja, Eigen, and nanobind are fetched automatically when not
installed:

```bash
uv pip install .
```

### C++

vegam is a C++17 library whose only dependency is Eigen (3.4 or 5.x). CMake
uses an installed Eigen if found and otherwise downloads Eigen 3.4.0, so a
checkout builds with just CMake and a compiler:

```bash
cmake -S . -B build
cmake --build build -j
```

Link vegam into your own CMake project either as a subdirectory or after
installing it:

```cmake
add_subdirectory(vegam)              # or install vegam and use find_package(vegam REQUIRED)
target_link_libraries(my_app PRIVATE vegam::vegam)
```

On Ubuntu 24.04, prebuilt `.deb` packages for `x86_64`, `x86_64-v3` (requires
AVX2/FMA), and `aarch64` are attached to each
[GitHub Release](https://github.com/hashb/vegam/releases):

```bash
sudo apt install ./vegam_<version>_ubuntu24.04_<arch>.deb
```

For a ready-to-compile standalone project, see
[Standalone CMake project](cpp-examples.md#standalone-cmake-project).

### Other languages and frameworks

- **Rust:** see the [Rust bindings guide](rust.md) (`vegam` crate on crates.io).
- **JavaScript / Browser / Node.js:** see the [WebAssembly guide](wasm.md).
- **ROS 2:** see [ROS 2 integration](cpp-examples.md#ros-2-integration).

## Your first trajectory in Python

Let's start with the simplest possible move: sliding a single joint from
`0.0` rad to `1.2` rad with a maximum speed of `1.5` rad/s and a maximum
acceleration of `4.0` rad/s². (This is the runnable script
`examples/one_joint.py`.)

```python
import numpy as np
import vegam
from vegam import constraint

# 1. Where to go: a smooth path from 0.0 rad to 1.2 rad.
path = vegam.SplineInterpolator([0.0, 1.2])

# 2. Physical limits: one value per joint (here, just 1 joint).
limits = [
    constraint.JointVelocity([1.5]),
    constraint.JointAcceleration([4.0]),
]

# 3. Compute the fastest rest-to-rest timing.
result = vegam.plan(path, limits)
assert result.ok, result.data.message

# 4. Sample position, velocity, and acceleration along the trajectory.
traj = result.trajectory
times = np.linspace(0, traj.duration, 6)
q, qd, qdd, _ = traj.eval_derivatives(times)

print("time [s]  position [rad]  velocity [rad/s]  acceleration [rad/s²]")
print(np.round(np.column_stack([times, q, qd, qdd]), 3))
```

Running this prints a classic **trapezoidal velocity profile**—accelerate at
`+4.0` rad/s² up to `1.5` rad/s, cruise at `1.5` rad/s, then brake at
`-4.0` rad/s² to stop smoothly at `1.2` rad:

```text
time [s]  position [rad]  velocity [rad/s]  acceleration [rad/s²]
[[ 0.     0.     0.     4.   ]
 [ 0.235  0.11   0.94   4.   ]
 [ 0.47   0.424  1.5    0.   ]
 [ 0.705  0.776  1.5    0.   ]
 [ 0.94   1.09   0.94  -4.   ]
 [ 1.175  1.2    0.    -4.   ]]
```

In the animation below, that same scalar trajectory drives the base joint of a
simulated UR5e:

<div class="vviz" data-viz="example" data-example="one_joint"></div>

### Line-by-line walkthrough

- `SplineInterpolator([0.0, 1.2])` builds a geometric path $q(s)$ connecting
  the start pose to the end pose.
- `JointVelocity([1.5])` and `JointAcceleration([4.0])` define symmetric limits
  (`[-1.5, +1.5]` rad/s and `[-4.0, +4.0]` rad/s²). Because both limits are
  second-order, `vegam.plan` automatically selects `TOPPRA`.
- `vegam.plan(path, limits)` never raises an exception for invalid input or an
  infeasible problem. Always check `result.ok` before executing
  `result.trajectory`; on failure, inspect `result.status` and
  `result.data.message`.
- `traj.eval_derivatives(times)` returns four arrays `(q, qd, qdd, qddd)` with
  shape `(len(times), dof)`. Here we ignored `qddd` (jerk) because we did not
  limit it yet.

## Your first trajectory in C++

Include `<vegam/all.hpp>` and call `vegam::plan`. Just like in Python, it
selects `TOPPRA` or `TOPPRA3` automatically and does not throw; invalid inputs
and solver failures are returned in `result.status()` and
`result.data.message`.

```cpp
#include <iostream>
#include <vegam/all.hpp>

using namespace vegam;

int main() {
  const int dof = 6;
  const double rows[4][dof] = {
      {0.0, -1.2, 1.4, -1.6, -1.5, 0.0},
      {0.6, -1.0, 1.0, -1.2, -1.2, 0.4},
      {1.2, -0.6, 0.4, -1.4, -1.0, 0.9},
      {1.6, -0.9, 0.9, -1.8, -1.4, 1.2},
  };
  Vectors waypoints;
  for (const auto& row : rows) waypoints.push_back(Eigen::Map<const Vector>(row, dof));

  auto path = PiecewisePolyPath::cubicSpline(
      waypoints, {}, {BoundaryCond::Clamped, BoundaryCond::Clamped});

  LinearConstraintPtrs limits{
      std::make_shared<constraint::JointVelocity>(Vector::Constant(dof, 2.0)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(dof, 5.0)),
      std::make_shared<constraint::JointJerk>(Vector::Constant(dof, 30.0)),
  };

  PlanOptions options = fastPlanOptions().withCycleTime(0.004);

  PlanResult result = plan(path, limits, options);
  if (!result.ok()) {
    std::cerr << "Planning failed: " << result.data.message << "\n";
    return 1;
  }

  Vector times;
  Vectors q, qd, qdd, qddd;
  result.trajectory->sampleAtCycle(options.cycle_time, times, q, qd, qdd, qddd);
  std::cout << "Planned " << result.trajectory->duration() << " s ("
            << times.size() << " ticks)\n";
}
```

The `options` argument is optional (`plan(path, limits)` uses the defaults).
For C++20 designated initializers and direct solver reuse, see
[Results, errors, and tuning](guide/diagnostics.md#vegamplan-vs-algorithm-classes).

## What `OK` means

When `result.ok` is `True`, vegam has verified the output trajectory on dense
samples between gridpoints (plus discretized model checks for custom
constraints without a ratio callback) and confirmed every checked limit stays
within `1 + tolerance` (`1.0005` by default, or `1.0001` with
`strictPlanOptions()` / `strict_plan_options()`, where `1.0` is the limit).

Because verification is sample-based, very narrow peaks can occasionally fall
between samples. Slow zones wider than `0.5%` of the path are always enforced,
except for up to `0.25%` of the path inside each step edge; see
[Limit enforcement](guide/limit-enforcement.md#path-varying-limits) when using
narrow slow zones.

## Next steps

Follow the guided [5-step Python tutorial](tutorial.md) to move a 6-DOF robot
through waypoints, add jerk limits, round sharp corners, align with a 250 Hz
controller clock, and inspect what limited the robot's speed.
