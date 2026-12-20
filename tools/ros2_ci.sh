#!/usr/bin/env bash
# Build and test vegam as a ROS 2 package with colcon, with the example node
# of examples/ros2/, and run that node. Runs in a ROS 2 image, e.g.:
#   docker run --rm -v "$PWD":/vegam:ro -w /vegam ros:jazzy tools/ros2_ci.sh
# Usage: tools/ros2_ci.sh [WORKSPACE]   (default: a new temporary directory)
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
ws=${1:-$(mktemp -d)}
mkdir -p "$ws"
cd "$ws"
# The packages: vegam (the repository root) and the example. colcon does not
# look for packages inside another package, so the example is a path of its own.
paths=("$repo" "$repo/examples/ros2")

set +u  # the ROS setup scripts read unset variables
source "/opt/ros/$ROS_DISTRO/setup.bash"
set -u

echo "::group::rosdep install"
apt-get update -qq
rosdep update --rosdistro "$ROS_DISTRO" -q
rosdep install --from-paths "${paths[@]}" --ignore-src --rosdistro "$ROS_DISTRO" -y
echo "::endgroup::"

echo "::group::colcon build"
# vegam's own C++ tests are already run in the main test jobs; build and test
# the ROS 2 package integration and example node here.
colcon build --base-paths "${paths[@]}" --event-handlers console_cohesion+ \
  --cmake-args -DVEGAM_BUILD_TESTS=OFF -DVEGAM_BUILD_EXAMPLES=OFF
echo "::endgroup::"

echo "::group::colcon test"
colcon test --base-paths "${paths[@]}" --packages-select vegam_ros_example \
  --event-handlers console_cohesion+ --ctest-args --output-on-failure --parallel 4
colcon test-result --verbose
echo "::endgroup::"

echo "::group::Run the example node"
set +u
source install/setup.bash
set -u
ros2 run vegam_ros_example plan_and_publish > node.log 2>&1 &
node=$!
trap 'kill "$node" 2>/dev/null || true' EXIT
timeout 60 ros2 topic echo --once --full-length --qos-durability transient_local \
  --qos-reliability reliable /joint_trajectory trajectory_msgs/msg/JointTrajectory > trajectory.yaml
# SIGTERM: a background job of a script ignores SIGINT.
kill "$node"
wait "$node" || true
cat node.log
head -n 20 trajectory.yaml
# The node logs "Planned ...: <duration> s, <n> points every ...".
published=$(sed -nE 's/.* ([0-9]+) points every .*/\1/p' node.log)
received=$(grep -c "time_from_start:" trajectory.yaml)
echo "Published $published points, received $received"
test -n "$published" && test "$received" -eq "$published" && test "$received" -gt 1
echo "::endgroup::"
