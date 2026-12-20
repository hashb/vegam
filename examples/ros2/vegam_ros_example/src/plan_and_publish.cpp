// Plan a jerk-limited motion with vegam and publish it once as a
// trajectory_msgs/JointTrajectory on `joint_trajectory`.
//
// The topic is latched (transient local), so a subscriber that starts later
// still gets the trajectory:
//   ros2 run vegam_ros_example plan_and_publish
//   ros2 topic echo --once --qos-durability transient_local /joint_trajectory
//
// Parameters: joint_names (string[]), waypoints (double[], row by row, one
// row per waypoint), max_velocity, max_acceleration, max_jerk (per joint),
// sample_period [s] and blend_tolerance [rad].
#include <memory>
#include <string>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>

#include "vegam_ros_example/plan_trajectory.hpp"

namespace vegam_ros_example {

class PlanAndPublish : public rclcpp::Node {
 public:
  PlanAndPublish() : Node("vegam_plan_and_publish") {
    const auto joint_names = declare_parameter<std::vector<std::string>>(
        "joint_names", {"joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"});
    const auto flat =
        declare_parameter<std::vector<double>>("waypoints", {0.0, -1.2, 1.4, -1.6, -1.5, 0.0,  //
                                                             0.6, -1.0, 1.0, -1.2, -1.2, 0.4,  //
                                                             1.2, -0.6, 0.4, -1.4, -1.0, 0.9,  //
                                                             1.6, -0.9, 0.9, -1.8, -1.4, 1.2});
    JointLimits limits;
    limits.max_velocity = declare_parameter("max_velocity", limits.max_velocity);
    limits.max_acceleration = declare_parameter("max_acceleration", limits.max_acceleration);
    limits.max_jerk = declare_parameter("max_jerk", limits.max_jerk);
    const double sample_period = declare_parameter("sample_period", 0.01);
    const double blend_tolerance = declare_parameter("blend_tolerance", 0.05);

    const std::size_t dof = joint_names.size();
    if (dof == 0 || flat.size() % dof != 0)
      throw std::invalid_argument("waypoints must hold a whole number of rows of " +
                                  std::to_string(dof) + " joint positions");
    std::vector<std::vector<double>> waypoints;
    for (std::size_t i = 0; i < flat.size(); i += dof)
      waypoints.emplace_back(flat.begin() + static_cast<std::ptrdiff_t>(i),
                             flat.begin() + static_cast<std::ptrdiff_t>(i + dof));

    const auto start = now();
    auto trajectory =
        planJointTrajectory(joint_names, waypoints, limits, sample_period, blend_tolerance);
    const double compute_ms = (now() - start).seconds() * 1e3;
    trajectory.header.stamp = now();

    const auto& end = trajectory.points.back().time_from_start;
    RCLCPP_INFO(get_logger(),
                "Planned %zu waypoints for %zu joints: %.3f s, %zu points every %.3f s "
                "(planned in %.1f ms)",
                waypoints.size(), dof, end.sec + end.nanosec * 1e-9, trajectory.points.size(),
                sample_period, compute_ms);

    publisher_ = create_publisher<trajectory_msgs::msg::JointTrajectory>(
        "joint_trajectory", rclcpp::QoS(1).reliable().transient_local());
    publisher_->publish(trajectory);
    RCLCPP_INFO(get_logger(), "Published on %s", publisher_->get_topic_name());
  }

 private:
  rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr publisher_;
};

}  // namespace vegam_ros_example

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<vegam_ros_example::PlanAndPublish>());
  rclcpp::shutdown();
  return 0;
}
