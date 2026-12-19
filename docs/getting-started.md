# Getting started

Installation and minimal Python and C++ examples for rest-to-rest path
parameterization.

## Install

### Python

Install the `pyvegam` distribution and import it as `vegam`. The wheel builds
target Python 3.10+ on Linux (x86-64 and aarch64), macOS (Apple silicon), and
Windows (x86-64).

```bash
pip install pyvegam
```

To build from a local checkout, you need only a C++17 compiler: CMake, Ninja,
Eigen and nanobind are downloaded when they are not installed. Run either
command from the repository root.

```bash
pip install .
uv pip install .
```

### C++

vegam is a C++17 library whose only dependency is Eigen 3.4 or 5.x. CMake uses
an installed Eigen and otherwise downloads Eigen 3.4.0, so a checkout builds
with CMake and a compiler alone (`cmake -S . -B build && cmake --build build`).
Add it to your CMake project either as a subdirectory or as an installed package:

```cmake
add_subdirectory(vegam)              # or install vegam and use find_package(vegam REQUIRED)
target_link_libraries(my_app PRIVATE vegam::vegam)
```

For a complete standalone CMake project you can compile right away, see
[C++ and Pinocchio examples](cpp-examples.md#standalone-cmake-project).

## First trajectory in Python

{py:func}`vegam.plan` selects `TOPPRA` when all constraints are second-order
(velocity, acceleration, torque) and `TOPPRA3` when any third-order constraint
(jerk, torque rate) is present.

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

## First trajectory in C++

Include `<vegam/all.hpp>` and call `vegam::plan`. It selects `TOPPRA` or
`TOPPRA3` automatically and does not throw; invalid inputs and solver failures
are reported via `result.status()` and `result.data.message`.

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

  const Vector vlim = Vector::Constant(dof, 2.0);
  const Vector alim = Vector::Constant(dof, 5.0);
  const Vector jlim = Vector::Constant(dof, 30.0);

  LinearConstraintPtrs limits{
      std::make_shared<constraint::JointVelocity>(vlim),
      std::make_shared<constraint::JointAcceleration>(alim),
      std::make_shared<constraint::JointJerk>(jlim),
  };

  PlanOptions options;
  options.cycle_time = 0.004;  // Optional: align duration to 250 Hz controller ticks.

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

The options argument is optional: `plan(path, limits)` uses the defaults, and so do
`algorithm::TOPPRA(path, limits)` and `algorithm::TOPPRA3(path, limits)`. `PlanOptions`
and the option structs inside it are aggregates, so in C++20 you can name only the
fields you change, in the order they are declared:

```cpp
PlanResult result = plan(path, limits, {.cycle_time = 0.004});
algorithm::TOPPRA3 solver(path, limits, {.intervals = 100, .enforcement = {.tolerance = 1e-3}});
```

If you need direct access to the solver instance—for example, to inspect
controllable sets or to solve again with other timing—you can also construct
`algorithm::TOPPRA` or `algorithm::TOPPRA3` directly, with the same `PlanOptions`
(see
[Results, errors, and tuning](guide/diagnostics.md#vegamplan-vs-algorithm-classes)).

## What `OK` guarantees

Under default settings, `ReturnCode::OK` means the trajectory passed sampled
limit checks (and discretized model checks for custom constraints without a
physical ratio callback) within `1 + tolerance` (default `1.0001`, where `1` is
the bound). Because verification is sample-based, narrow peaks, short
reduced-speed zones, and violations adjacent to step changes in path-varying
limits can be missed; see
[Limit enforcement](guide/limit-enforcement.md#path-varying-limits).

On failure, `result.data` reports the failure status and message,
localized path position $s$ when available, and any applied enforcement
remedies (see [Results, errors, and tuning](guide/diagnostics.md)).

## Building the documentation

To build these docs locally from a repository checkout, install vegam, the
documentation packages, and `doxygen`:

```bash
pip install . -r docs/requirements.txt   # plus doxygen (apt/brew install doxygen)
sphinx-build -b html docs docs/_build/html
```

During the build, Sphinx runs Doxygen for the C++ API reference and executes
`docs/viz/generate.py` to generate the interactive diagrams and MuJoCo UR5e
videos using your installed copy of vegam. On Linux, headless video rendering
needs EGL (`apt install libegl1 libgl1-mesa-dri`), and the first build caches
the MuJoCo Menagerie UR5e model under `~/.cache/vegam`. Set
`VEGAM_DOCS_SKIP_VIZ=1` to skip regenerating animations on subsequent builds.

## Next steps

- Browse short runnable scripts with videos in [Examples](examples.md) and the
  [MuJoCo UR5e gallery](mujoco-examples.md).
- Learn how to blend corners, smooth paths, and align trajectories to controller
  ticks in [Paths and timing](guide/paths.md).
- Explore joint torque, Cartesian tool limits, path-varying bounds, and custom
  Python constraints in [Constraints](guide/constraints.md).
- Understand what happens inside the solver in [How vegam works](guide/index.md).
