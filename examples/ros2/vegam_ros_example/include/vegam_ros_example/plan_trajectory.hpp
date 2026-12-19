#ifndef VEGAM_ROS_EXAMPLE_PLAN_TRAJECTORY_HPP
#define VEGAM_ROS_EXAMPLE_PLAN_TRAJECTORY_HPP

#include <string>
#include <vector>

#include <trajectory_msgs/msg/joint_trajectory.hpp>

namespace vegam_ros_example {

/// Limits applied to every joint.
struct JointLimits {
  double max_velocity = 2.0;      ///< [rad/s]
  double max_acceleration = 8.0;  ///< [rad/s^2]
  double max_jerk = 60.0;         ///< [rad/s^3]
};

/// Plan the fastest jerk-limited motion through `waypoints` (one row per
/// waypoint, one entry per joint of `joint_names`), with the corners rounded
/// within `blend_tolerance` [rad], and sample it every `sample_period` [s] into
/// a JointTrajectory with positions, velocities and accelerations.
///
/// Throws std::invalid_argument for inconsistent inputs and std::runtime_error
/// when vegam finds no trajectory within the limits.
trajectory_msgs::msg::JointTrajectory planJointTrajectory(
    const std::vector<std::string>& joint_names, const std::vector<std::vector<double>>& waypoints,
    const JointLimits& limits, double sample_period, double blend_tolerance = 0.05);

}  // namespace vegam_ros_example

#endif  // VEGAM_ROS_EXAMPLE_PLAN_TRAJECTORY_HPP
