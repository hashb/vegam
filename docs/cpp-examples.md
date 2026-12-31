# C++, Pinocchio, and ROS 2

Standalone CMake project, in-tree C++ comparison of `TOPPRA` vs. `TOPPRA3`,
[Pinocchio](https://stack-of-tasks.github.io/pinocchio/) inverse dynamics and
tool kinematics in Python and C++, and a ROS 2 `JointTrajectory` publisher
node.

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
in-tree C++ examples. This program times the same 6-DOF spline twice—first
with `algorithm::TOPPRA` (velocity and acceleration only), then with
`algorithm::TOPPRA3` after adding `JointJerk`—and checks the peak derivative
ratios on 2,001 dense samples. Run it with `./build/vegam_example`.

```{literalinclude} ../examples/jerk_limited_example.cpp
:language: cpp
```

## Free motion between waypoints in C++

The same option builds `./build/vegam_zuegig_example`, which plans a six-joint
move with the experimental `planWaypoints()`. It chooses the motion between the
waypoints itself instead of following a fixed path; see
[Zuegig waypoint planning](guide/zuegig.md).

```{literalinclude} ../examples/zuegig_example.cpp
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

Install Pinocchio (`uv pip install pin`) and run
`python examples/ur5e_pinocchio.py` (pass `--plot` to display the normalized
limit curves):

```{literalinclude} ../examples/ur5e_pinocchio.py
:language: python
```

### C++

Configure CMake with `-DVEGAM_BUILD_PINOCCHIO_EXAMPLES=ON` to build
`vegam_ur5e_pinocchio`:

```{literalinclude} ../examples/ur5e_pinocchio.cpp
:language: cpp
```

## ROS 2 integration

The `examples/ros2/vegam_ros_example` package provides a ROS 2 node that plans
a blended, jerk-limited motion with `vegam::plan` and publishes it once as a
`trajectory_msgs/JointTrajectory` on `/joint_trajectory` (with transient-local
QoS so late subscribers still receive it). Its `CMakeLists.txt` shows how a
ROS 2 package consumes vegam via `find_package(vegam REQUIRED)` and
`vegam::vegam`.

### Build and run

`colcon` does not recurse into packages inside another package, so symlink
`examples/ros2/vegam_ros_example` next to `vegam` in your workspace:

```bash
cd ~/ros2_ws/src
git clone https://github.com/hashb/vegam.git vegam
ln -s vegam/examples/ros2/vegam_ros_example .
cd ~/ros2_ws
rosdep install --from-paths src --ignore-src -y
colcon build && colcon test && colcon test-result --verbose
source install/setup.bash

ros2 run vegam_ros_example plan_and_publish
# In another terminal:
ros2 topic echo --once --qos-durability transient_local /joint_trajectory
```

### Parameters

| Parameter | Default | Description |
|---|---|---|
| `joint_names` | `joint_1` … `joint_6` | Joint names in the published message |
| `waypoints` | 4 waypoints of 6 joints | Flat row-major positions [rad] |
| `max_velocity`, `max_acceleration`, `max_jerk` | `2.0`, `8.0`, `60.0` | Symmetric limits applied to every joint |
| `sample_period` | `0.01` | Time between trajectory points [s]; duration is quantized up to whole periods |
| `blend_tolerance` | `0.05` | Joint-space corner blend tolerance [rad] |

### Planning helper (`plan_trajectory.cpp`)

This self-contained function builds the blended path, calls `vegam::plan`, and
fills `trajectory_msgs::msg::JointTrajectory`:

```{literalinclude} ../examples/ros2/vegam_ros_example/src/plan_trajectory.cpp
:language: cpp
```
