#!/usr/bin/env bash
# Build and test vegam as a ROS 2 package with colcon, with the example node
# of examples/ros2/, and run that node. With --deb, also build a Debian package
# with bloom, install it into /opt/ros/$ROS_DISTRO, and build/test the example
# node against the installed .deb (meant for CI containers, not host installs).
# Runs in a ROS 2 image, e.g.:
#   docker run --rm -v "$PWD":/vegam:ro -w /vegam ros:jazzy tools/ros2_ci.sh --deb
# Usage: tools/ros2_ci.sh [--deb] [WORKSPACE]   (default: a new temporary directory)

set -euo pipefail

build_deb=false
if [ "${1:-}" = --deb ]; then
  build_deb=true
  shift
fi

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
# VEGAM_FETCH_DEPENDENCIES=OFF verifies package.xml declares every dependency
# needed for offline ROS build farm builds and tests (Eigen and GoogleTest).
colcon build --base-paths "${paths[@]}" --event-handlers console_cohesion+ \
  --cmake-args -DVEGAM_FETCH_DEPENDENCIES=OFF -DVEGAM_BUILD_EXAMPLES=OFF
echo "::endgroup::"

echo "::group::colcon test"
colcon test --base-paths "${paths[@]}" --packages-select vegam vegam_ros_example \
  --event-handlers console_cohesion+ --ctest-args --output-on-failure --parallel "$(nproc)"
colcon test-result --verbose
echo "::endgroup::"

run_example_node() {
  local setup_script=$1
  set +u
  source "$setup_script"
  set -u
  ros2 run vegam_ros_example plan_and_publish > node.log 2>&1 &
  node=$!
  trap 'kill "$node" 2>/dev/null || true' EXIT
  timeout 60 ros2 topic echo --once --full-length --qos-durability transient_local \
    --qos-reliability reliable /joint_trajectory trajectory_msgs/msg/JointTrajectory > trajectory.yaml
  # SIGTERM: a background job of a script ignores SIGINT.
  kill "$node"
  wait "$node" || true
  trap - EXIT
  cat node.log
  head -n 20 trajectory.yaml
  # The node logs "Planned ...: <duration> s, <n> points every ...".
  published=$(sed -nE 's/.* ([0-9]+) points every .*/\1/p' node.log)
  received=$(grep -c "time_from_start:" trajectory.yaml)
  echo "Published $published points, received $received"
  test -n "$published" && test "$received" -eq "$published" && test "$received" -gt 1
}

echo "::group::Run the example node"
(run_example_node install/setup.bash)
echo "::endgroup::"

if [ "$build_deb" = true ]; then
  echo "::group::bloom Debian package"
  export DEBIAN_FRONTEND=noninteractive
  apt-get install -y -qq --no-install-recommends python3-bloom fakeroot debhelper
  # shellcheck disable=SC1091
  codename=$(. /etc/os-release && echo "$VERSION_CODENAME")
  deb_dir="$ws/deb"
  rm -rf "$deb_dir"
  mkdir -p "$deb_dir/vegam"
  tar -C "$repo" --exclude=.git --exclude=build --exclude='build-*' \
    --exclude=.venv --exclude=dist --exclude=.pytest_cache --exclude=.ruff_cache \
    -cf - . | tar -C "$deb_dir/vegam" -xf -
  (
    cd "$deb_dir/vegam"
    bloom-generate rosdebian --os-name ubuntu --os-version "$codename" --ros-distro "$ROS_DISTRO"
    # bloom generates debhelper compat 9 rules without --parallel, which forces
    # make -j1 even when DEB_BUILD_OPTIONS contains parallel=N.
    sed -i 's/^\([[:space:]]*\)dh_auto_build$/\1dh_auto_build --parallel/' debian/rules
    grep -q 'dh_auto_build --parallel' debian/rules
    # Run configure+build outside fakeroot so compiler launchers (e.g. sccache)
    # do not run under libfakeroot LD_PRELOAD, then package under fakeroot.
    DEB_BUILD_OPTIONS="nocheck parallel=$(nproc)" debian/rules build
    DEB_BUILD_OPTIONS="nocheck parallel=$(nproc)" fakeroot debian/rules binary
  )
  deb_pkg=$(ls "$deb_dir"/ros-"$ROS_DISTRO"-vegam_*.deb | head -n 1)
  dpkg-deb -I "$deb_pkg"
  dpkg-deb -c "$deb_pkg" | grep -E 'libvegam\.so|vegamConfig\.cmake|package\.xml'
  apt-get install -y "$deb_pkg"
  echo "::endgroup::"

  echo "::group::Build and test example against installed deb"
  deb_ws="$ws/deb_ws"
  mkdir -p "$deb_ws"
  (
    cd "$deb_ws"
    set +u
    source "/opt/ros/$ROS_DISTRO/setup.bash"
    set -u
    colcon build --base-paths "$repo/examples/ros2" --event-handlers console_cohesion+
    ldd install/vegam_ros_example/lib/vegam_ros_example/plan_and_publish | grep "libvegam\.so.*=> /opt/ros/$ROS_DISTRO/"
    colcon test --base-paths "$repo/examples/ros2" --packages-select vegam_ros_example \
      --event-handlers console_cohesion+ --ctest-args --output-on-failure --parallel "$(nproc)"
    colcon test-result --verbose
    run_example_node install/setup.bash
  )
  echo "::endgroup::"
fi
