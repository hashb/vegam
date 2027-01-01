# `vegam_ros_example`

A ROS 2 node that plans a jerk-limited motion with vegam and publishes it once
as a `trajectory_msgs/JointTrajectory` on `joint_trajectory`, with positions,
velocities and accelerations every `sample_period` seconds. The topic is
latched (transient local), so a subscriber that starts later still gets it.

`src/plan_trajectory.cpp` holds the part to reuse: building the path,
planning with `vegam::plan` and filling the message. `CMakeLists.txt` shows
how a package finds vegam (`find_package(vegam REQUIRED)`, `vegam::vegam`).

## Build and run

colcon does not look for packages inside another package, so add this
directory to the workspace next to vegam, for example with a link:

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

## Parameters

| Name | Default | |
|---|---|---|
| `joint_names` | `joint_1` … `joint_6` | Joints of the trajectory |
| `waypoints` | 4 waypoints of 6 joints | Positions [rad], row after row (one row per waypoint) |
| `max_velocity`, `max_acceleration`, `max_jerk` | 2.0, 8.0, 60.0 | Limits of every joint |
| `sample_period` | 0.01 | Time between points [s]; the duration is a whole number of periods |
| `blend_tolerance` | 0.05 | How far the corners at the waypoints may be rounded [rad] |

For example, for two joints:

```bash
ros2 run vegam_ros_example plan_and_publish --ros-args \
  -p joint_names:="[shoulder, elbow]" -p waypoints:="[0.0, 0.0, 1.0, -0.5, 1.5, 0.5]"
```
