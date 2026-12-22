<div align="center">
  <h1 align="center">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/hashb/vegam/main/docs/_static/vegam-logo-dark.svg">
      <img src="https://raw.githubusercontent.com/hashb/vegam/main/docs/_static/vegam-logo.svg" alt="vegam" height="72">
    </picture>
  </h1>
  <h3 align="center">
    Time-optimal path parameterization for robots.
  </h3>
  <p align="center">
    <strong>Fast. Smooth. Extensible.</strong>
  </p>
</div>
<p align="center">
  <a href="https://github.com/hashb/vegam/actions/workflows/ci.yml">
    <img src="https://github.com/hashb/vegam/actions/workflows/ci.yml/badge.svg" alt="CI">
  </a>
  <a href="https://docs.vegam.fyi/">
    <img src="https://github.com/hashb/vegam/actions/workflows/docs.yml/badge.svg" alt="Docs">
  </a>
  <a href="https://pypi.org/project/pyvegam/">
    <img src="https://img.shields.io/pypi/v/pyvegam.svg" alt="PyPI">
  </a>
  <a href="https://crates.io/crates/vegam">
    <img src="https://img.shields.io/crates/v/vegam.svg" alt="crates.io">
  </a>
  <a href="https://github.com/hashb/vegam/issues">
    <img src="https://img.shields.io/github/issues/hashb/vegam.svg" alt="Issues">
  </a>
  <a href="#license">
    <img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg" alt="MIT OR Apache-2.0">
  </a>
</p>

> [!WARNING]
> Under active development. Expect breaking changes until version 0.1.0

vegam (VAY-gum, from Telugu వేగం, "speed") is a C++17 library 
(with Python, Rust, and WebAssembly bindings) for
time-optimal path parameterization (TOPP) of robot trajectories. Given a
geometric path $q(s)$ in joint space and kinematic or dynamic constraints,
vegam computes a rest-to-rest time parameterization $s(t)$ that minimizes
traversal duration while satisfying the constraints.

Building on [toppra](https://github.com/hungpham2511/toppra) (TOPP-RA), vegam
adds third-order constraints (joint jerk, Cartesian tool jerk, and joint torque
rate) via sequential linear programming (`TOPPRA3`), alongside joint velocity,
acceleration, and torque limits and Cartesian tool velocity and acceleration
limits. Its only C++ dependency is Eigen.

Documentation is published at [docs.vegam.fyi](https://docs.vegam.fyi/).


## Installation

For Python, install `pyvegam` from PyPI and import it as `vegam`. Wheels target
Python 3.10+ on Linux (x86-64 and aarch64), macOS (Apple silicon), and Windows
(x86-64).

```bash
uv pip install pyvegam
```

To build the Python module from a checkout, you need only a C++17 compiler;
CMake, Ninja, Eigen, and nanobind are downloaded when they are not installed.

```bash
uv pip install .
```

To build the C++ library and tests with CMake, run

```bash
cmake -S . -B build
cmake --build build -j
```

CMake uses an installed Eigen 3.4 or 5.x and otherwise downloads Eigen 3.4.0.
Add vegam to your CMake project either as a subdirectory or as an installed
package:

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

For Rust, the `vegam` crate builds the C++ planner with CMake and links it
statically; see the [Rust guide](https://docs.vegam.fyi/rust.html). For browser and Node.js builds
via Emscripten, see the [WebAssembly guide](https://docs.vegam.fyi/wasm.html).


## Tutorial

`vegam.plan` takes a path and a list of constraints. It selects `TOPPRA` when
all constraints are second-order (velocity, acceleration, torque) and
`TOPPRA3` when any third-order constraint (jerk, torque rate) is present.

### Planning a Trajectory in Python

```python
import numpy as np
import vegam
from vegam import constraint

# 1. Define a geometric path q(s) through 6-DOF waypoints.
waypoints = np.array(
    [
        [0.0, -1.2, 1.4, -1.6, -1.5, 0.0],
        [0.6, -1.0, 1.0, -1.2, -1.2, 0.4],
        [1.2, -0.6, 0.4, -1.4, -1.0, 0.9],
        [1.6, -0.9, 0.9, -1.8, -1.4, 1.2],
    ]
)
path = vegam.SplineInterpolator(waypoints, bc_type="clamped")

# 2. Define constraints: symmetric (dof,) or asymmetric (dof, 2) [lower, upper].
limits = [
    constraint.JointVelocity(2.0 * np.ones(6)),
    constraint.JointAcceleration(5.0 * np.ones(6)),
    constraint.JointJerk(30.0 * np.ones(6)),
]

# 3. Compute a rest-to-rest time parameterization.
result = vegam.plan(path, limits)
if not result.ok:
    raise RuntimeError(result.data.message)

traj = result.trajectory
print(f"Duration: {traj.duration:.3f} s")

# 4. Evaluate q, qd, qdd, qddd at sample times [s].
times = np.linspace(0, traj.duration, 500)
q, qd, qdd, qddd = traj.eval_derivatives(times)
```

`vegam.plan` never raises for invalid input or a failed solve: the status and
message are in `result.status` and `result.data.message`. On
`ERR_LIMITS_NOT_SATISFIED` and `ERR_TARGET_DURATION`, `result.trajectory` is the
best attempt, so check `result.ok` before executing it.

### Blending, Controller Ticks, and Path Smoothing

Common options are keyword arguments on `vegam.plan`:

```python
# Round sharp waypoint corners within a 0.01 rad per-joint tolerance:
blended = vegam.BlendedPath(waypoints, tolerance=0.01)
result = vegam.plan(blended, limits)
assert result.ok, result.data.message
traj = result.trajectory
waypoint_times = traj.time_at_path_position(blended.waypoint_positions)

# Quantize duration up to an integer multiple of 4 ms ticks (250 Hz controller):
result = vegam.plan(blended, limits, cycle_time=0.004)
assert result.ok, result.data.message
times, q, qd, qdd, qddd = result.trajectory.sample_at_cycle(0.004)

# Smooth an existing path within a per-joint deviation tube, then parameterize it:
smoothed_path = vegam.smooth_path(path, 0.05)
result = vegam.plan(smoothed_path, limits)
```

### Planning a Trajectory in C++

Include `<vegam/all.hpp>` and call `vegam::plan`. It does not throw; invalid
inputs and solver failures are reported via `result.status()` and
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

  auto path = PiecewisePolyPath::cubicSpline(waypoints, {}, {BoundaryCond::Clamped, BoundaryCond::Clamped});

  LinearConstraintPtrs limits{
      std::make_shared<constraint::JointVelocity>(Vector::Constant(dof, 2.0)),
      std::make_shared<constraint::JointAcceleration>(Vector::Constant(dof, 5.0)),
      std::make_shared<constraint::JointJerk>(Vector::Constant(dof, 30.0)),
  };

  PlanOptions options = defaultPlanOptions().withCycleTime(0.004);

  PlanResult result = plan(path, limits, options);
  if (!result.ok()) {
    std::cerr << "Planning failed: " << result.data.message << "\n";
    return 1;
  }

  Vector times;
  Vectors q, qd, qdd, qddd;
  result.trajectory->sampleAtCycle(options.cycle_time, times, q, qd, qdd, qddd);
  std::cout << "Planned " << result.trajectory->duration() << " s (" << times.size()
            << " ticks)\n";
}
```

### Constraints

| Constraint | Order | Limits |
| --- | --- | --- |
| `JointVelocity` | 2 | Joint velocity |
| `JointAcceleration` | 2 | Joint acceleration |
| `JointTorque` | 2 | Joint torque from an inverse dynamics model |
| `JointJerk` | 3 | Joint jerk |
| `JointTorqueRate` | 3 | Rate of change of joint torque |
| `ToolVelocity`, `ToolVelocityNorm` | 2 | Cartesian tool velocity, per axis or as a norm |
| `ToolAcceleration`, `ToolAccelerationNorm` | 2 | Cartesian tool acceleration, per axis or as a norm |
| `ToolJerk`, `ToolJerkNorm` | 3 | Cartesian tool jerk, per axis or as a norm |

Limits may be symmetric or asymmetric and may vary along the path. The torque
constraints take an inverse dynamics callback and the tool constraints take
tool kinematics callbacks; see [Constraints](https://docs.vegam.fyi/guide/constraints.html).

### Examples

The [6-DOF waypoint example](https://github.com/hashb/vegam/blob/main/examples/waypoints.py) parameterizes the same
spline twice: with joint velocity and acceleration limits (`TOPPRA`, ~1.04 s)
and with an added joint jerk limit (`TOPPRA3`, ~1.18 s).

```bash
python -m examples.waypoints   # Python
cargo run --example waypoints  # Rust
```

More runnable scripts are listed in [Examples](https://docs.vegam.fyi/examples.html), with
side-by-side UR5e simulations in the [MuJoCo UR5e gallery](https://docs.vegam.fyi/mujoco-examples.html).
New to path parameterization? Start with [Core concepts](https://docs.vegam.fyi/concepts.html) and
the [5-step Python tutorial](https://docs.vegam.fyi/tutorial.html). To migrate from toppra's
Python API, see [Porting from toppra](https://docs.vegam.fyi/porting.html). For the underlying
theory and papers, see [How vegam works](https://docs.vegam.fyi/guide/index.html) and
[Research references](https://docs.vegam.fyi/references.html).


## Development

See [CONTRIBUTING.md](https://github.com/hashb/vegam/blob/main/CONTRIBUTING.md) for how to run the C++, Python, and
Rust tests and build the documentation. The standalone benchmarks
live in [vegam_demos](https://github.com/hashb/vegam_demos/tree/main/benchmarks).


## License

vegam is licensed under either of

- [Apache License, Version 2.0](https://github.com/hashb/vegam/blob/main/LICENSE-APACHE)
- [MIT License](https://github.com/hashb/vegam/blob/main/LICENSE-MIT)

at your option.

Portions are derived from toppra, and some techniques follow ideas from
intrinsic-core; see [NOTICE](https://github.com/hashb/vegam/blob/main/NOTICE) for attribution.

Unless you explicitly state otherwise, any contribution intentionally
submitted for inclusion in vegam by you, as defined in the Apache-2.0 license,
shall be dual licensed as above, without any additional terms or conditions.
