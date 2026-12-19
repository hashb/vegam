# C++ and Pinocchio examples

Standalone CMake project, in-tree C++ comparison of `TOPPRA` vs. `TOPPRA3`,
and [Pinocchio](https://stack-of-tasks.github.io/pinocchio/) inverse dynamics
and tool kinematics integration in Python and C++.

## Standalone CMake project

The `examples/cpp_project` directory is a minimal, self-contained project that
plans a blended 6-DOF move through waypoints, quantizes it to a 250 Hz
controller clock, and streams the resulting setpoints as CSV. It either finds
an installed copy of vegam via `find_package(vegam)` or builds vegam directly
from a checkout with `-DVEGAM_SOURCE_DIR`:

```bash
cmake -S examples/cpp_project -B build-example -DVEGAM_SOURCE_DIR=$PWD
cmake --build build-example && ./build-example/plan_and_stream
```

### `CMakeLists.txt`

```{literalinclude} ../examples/cpp_project/CMakeLists.txt
:language: cmake
```

### `main.cpp`

```{literalinclude} ../examples/cpp_project/main.cpp
:language: cpp
```

## Comparing `TOPPRA` and `TOPPRA3` in C++

When building vegam itself, pass `-DVEGAM_BUILD_EXAMPLES=ON` to compile the
in-tree C++ examples. This program times the same 6-DOF spline twice—first with
`algorithm::TOPPRA` (velocity and acceleration only), then with
`algorithm::TOPPRA3` after adding `JointJerk`—and checks the peak derivative
ratios on 2,001 dense samples.

```{literalinclude} ../examples/jerk_limited_example.cpp
:language: cpp
```

## UR5e dynamics and tool limits with Pinocchio

vegam has no built-in dynamics or kinematics engine; robot models are supplied
via callbacks. Both scripts load a UR5e URDF with a 5 kg payload at `tool0` in
Pinocchio and layer three constraint sets:

1. Joint velocity, acceleration, and jerk.
2. Joint torque via RNEA (`pin.rnea` / `pinocchio::rnea`).
3. Linear tool velocity and classical tool acceleration along `x`, `y`, `z`.

### Python

Install Pinocchio (`pip install pin`) and run `python examples/ur5e_pinocchio.py`
(pass `--plot` to display the normalized limit curves):

```{literalinclude} ../examples/ur5e_pinocchio.py
:language: python
```

### C++

Configure CMake with `-DVEGAM_BUILD_PINOCCHIO_EXAMPLES=ON` to build
`vegam_ur5e_pinocchio`:

```{literalinclude} ../examples/ur5e_pinocchio.cpp
:language: cpp
```
