# Getting started

Install vegam and plan a first trajectory in Python or C++. For terminology, see
[Core concepts](concepts.md).

## Install

### Python

```bash
uv pip install pyvegam
```

Install `pyvegam` and import it as `vegam`. Wheels are available for Python 3.10+ on
Linux (x86-64 and aarch64), macOS (Apple silicon), and Windows (x86-64).

:::{important}
The package named `vegam` on PyPI is an unrelated project.
:::

To build from a checkout, run `uv pip install .`. This needs a C++17 compiler. CMake,
Ninja, Eigen, and nanobind are fetched if they are not installed.

### C++

The only dependency is Eigen 3.4 or 5.x. If CMake does not find an installed Eigen, it
fetches 3.4.0.

```bash
cmake -S . -B build
cmake --build build -j
```

Link to it from your own CMake project as a subdirectory, or install it and use
`find_package(vegam REQUIRED)`:

```cmake
add_subdirectory(vegam)
target_link_libraries(my_app PRIVATE vegam::vegam)
```

Each [GitHub release](https://github.com/hashb/vegam/releases) has `.deb`
packages for Ubuntu 24.04 on `x86_64`, `x86_64-v3` (needs AVX2 and FMA), and
`aarch64`:

```bash
sudo apt install ./vegam_<version>_ubuntu24.04_<arch>.deb
```

[Standalone CMake project](cpp-examples.md#standalone-cmake-project) is a
complete template.

### Other languages

See [Rust](rust.md), [WebAssembly](wasm.md), and
[ROS 2](cpp-examples.md#ros-2-integration).

## Your first trajectory in Python

A point-to-point motion of one joint from 0 to 1.2 rad, limited to 1.5 rad/s and
4 rad/s² (`examples/one_joint.py`):

```python
import numpy as np
import vegam
from vegam import constraint

path = vegam.SplineInterpolator([0.0, 1.2])

limits = [
    constraint.JointVelocity([1.5]),  # one value per joint
    constraint.JointAcceleration([4.0]),
]

result = vegam.plan(path, limits)
assert result.ok, result.data.message

traj = result.trajectory
times = np.linspace(0, traj.duration, 6)
q, qd, qdd, _ = traj.eval_derivatives(times)

print("time [s]  position [rad]  velocity [rad/s]  acceleration [rad/s²]")
print(np.round(np.column_stack([times, q, qd, qdd]), 3))
```

The time-optimal solution is a trapezoidal velocity profile:

```text
time [s]  position [rad]  velocity [rad/s]  acceleration [rad/s²]
[[ 0.     0.     0.     4.   ]
 [ 0.235  0.11   0.94   4.   ]
 [ 0.47   0.424  1.5    0.   ]
 [ 0.705  0.776  1.5    0.   ]
 [ 0.94   1.09   0.94  -4.   ]
 [ 1.175  1.2    0.    -4.   ]]
```

<div class="vviz" data-viz="example" data-example="one_joint"></div>

- **Bounds.** A 1D array of shape `(dof,)` sets symmetric bounds. An array of shape
  `(dof, 2)` sets `[lower, upper]`.
- **Errors.** `plan` returns a status code for invalid input and infeasible problems
  instead of raising an exception. Check `result.ok` before you use `result.trajectory`.
  `result.status` and `result.data.message` describe the failure.
- **Sampling.** `eval_derivatives(times)` returns `(q, qd, qdd, qddd)`, each of shape
  `(len(times), dof)`.

The [tutorial](tutorial.md) continues with a 6-DOF arm, jerk limits, and corner blending.

## Your first trajectory in C++

`vegam::plan` has the same semantics: solver selection by constraint order, and status
codes instead of exceptions.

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

  // Quantize the duration to 4 ms controller cycles.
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

`plan(path, limits)` uses `fastPlanOptions()`. See
[Results, errors, and tuning](guide/diagnostics.md) for the option presets, and
[C++, Pinocchio, and ROS 2](cpp-examples.md) for longer examples.
