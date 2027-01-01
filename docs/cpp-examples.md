# C++, Pinocchio, and ROS 2

A standalone CMake project, joint torque and tool constraints with
[Pinocchio](https://stack-of-tasks.github.io/pinocchio/), and a ROS 2 node.

## Standalone CMake project

`examples/cpp_project` plans a blended 6-DOF path and aligns the duration to a 250 Hz controller cycle. It
writes the setpoints as CSV. The project uses `find_package(vegam)`, or builds vegam from a checkout with
`-DVEGAM_SOURCE_DIR`:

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

Build vegam with `-DVEGAM_BUILD_EXAMPLES=ON` and run `./build/vegam_example`. It
parameterizes one spline with `algorithm::TOPPRA` and, after adding `JointJerk`, with
`algorithm::TOPPRA3`, and prints the peak limit ratios over 2,001 samples.

```{literalinclude} ../examples/jerk_limited_example.cpp
:language: cpp
```

## Free motion between waypoints in C++

The same option builds `./build/vegam_zuegig_example`. It calls `planWaypoints()`,
which optimizes the geometry between waypoints along with the timing. See
[Zuegig waypoint planning](guide/zuegig.md).

```{literalinclude} ../examples/zuegig_example.cpp
:language: cpp
```

## UR5e dynamics and tool limits with Pinocchio

vegam has no dynamics or kinematics engine. The robot model enters through callbacks. Both programs
load a UR5e URDF with a 5 kg payload at `tool0` and plan with three cumulative constraint sets:

1. Joint velocity, acceleration, and jerk.
2. Joint torque, with inverse dynamics from `pin.rnea` / `pinocchio::rnea`.
3. Linear tool velocity and classical acceleration along `x`, `y`, and `z`.

### Python

Install Pinocchio with `uv pip install pin`, then run
`python examples/ur5e_pinocchio.py`. `--plot` shows the normalized limit curves.

```{literalinclude} ../examples/ur5e_pinocchio.py
:language: python
```

### C++

Build with `-DVEGAM_BUILD_PINOCCHIO_EXAMPLES=ON` and run `vegam_ur5e_pinocchio`.

```{literalinclude} ../examples/ur5e_pinocchio.cpp
:language: cpp
```

## ROS 2 integration

`examples/ros2/vegam_ros_example` has a node that plans a blended, jerk-limited trajectory and publishes
it once on `/joint_trajectory` as a `trajectory_msgs/JointTrajectory`, with transient-local QoS. Its
`CMakeLists.txt` shows how to use vegam with `find_package(vegam REQUIRED)`.

### Build and run

`colcon` does not search inside packages, so symlink the example next to `vegam` in your workspace:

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
| `waypoints` | 4 waypoints of 6 joints | Flat row-major joint positions [rad] |
| `max_velocity`, `max_acceleration`, `max_jerk` | `2.0`, `8.0`, `60.0` | Symmetric limits for every joint |
| `sample_period` | `0.01` | Time between trajectory points [s]. The duration is rounded up to a multiple of it. |
| `blend_tolerance` | `0.05` | Per-joint corner blend tolerance [rad] |

### The planning function

`plan_trajectory.cpp` builds the path, plans, and fills in the message:

```{literalinclude} ../examples/ros2/vegam_ros_example/src/plan_trajectory.cpp
:language: cpp
```
