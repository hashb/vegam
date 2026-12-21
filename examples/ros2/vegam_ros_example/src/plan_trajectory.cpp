#include "vegam_ros_example/plan_trajectory.hpp"

#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>

#include <vegam/all.hpp>

namespace vegam_ros_example {

namespace {

builtin_interfaces::msg::Duration toDuration(double seconds) {
  builtin_interfaces::msg::Duration d;
  const auto ns = static_cast<std::int64_t>(std::llround(seconds * 1e9));
  d.sec = static_cast<std::int32_t>(ns / 1000000000);
  d.nanosec = static_cast<std::uint32_t>(ns % 1000000000);
  return d;
}

std::vector<double> toStd(const vegam::Vector& v) { return {v.data(), v.data() + v.size()}; }

}  // namespace

trajectory_msgs::msg::JointTrajectory planJointTrajectory(
    const std::vector<std::string>& joint_names, const std::vector<std::vector<double>>& waypoints,
    const JointLimits& limits, double sample_period, double blend_tolerance) {
  const auto dof = static_cast<Eigen::Index>(joint_names.size());
  if (dof == 0) throw std::invalid_argument("no joint names");
  if (waypoints.size() < 2) throw std::invalid_argument("need at least two waypoints");
  if (!(sample_period > 0)) throw std::invalid_argument("sample_period must be positive");

  vegam::Vectors points;
  for (const auto& row : waypoints) {
    if (static_cast<Eigen::Index>(row.size()) != dof)
      throw std::invalid_argument("each waypoint needs one position per joint");
    points.push_back(Eigen::Map<const vegam::Vector>(row.data(), dof));
  }

  const auto path = vegam::PiecewisePolyPath::blendedWaypoints(points, blend_tolerance);
  const vegam::LinearConstraintPtrs constraints{
      std::make_shared<vegam::constraint::JointVelocity>(
          vegam::Vector::Constant(dof, limits.max_velocity)),
      std::make_shared<vegam::constraint::JointAcceleration>(
          vegam::Vector::Constant(dof, limits.max_acceleration)),
      std::make_shared<vegam::constraint::JointJerk>(vegam::Vector::Constant(dof, limits.max_jerk)),
  };

  // The last sample lands on the end of the motion.
  const vegam::PlanOptions options = vegam::defaultPlanOptions().withCycleTime(sample_period);
  const vegam::PlanResult result = vegam::plan(path, constraints, options);
  if (!result.ok()) throw std::runtime_error("vegam could not plan: " + result.data.message);

  vegam::Vector times;
  vegam::Vectors q, qd, qdd, qddd;
  result.trajectory->sampleAtCycle(sample_period, times, q, qd, qdd, qddd);

  trajectory_msgs::msg::JointTrajectory msg;
  msg.joint_names = joint_names;
  msg.points.resize(static_cast<std::size_t>(times.size()));
  for (Eigen::Index k = 0; k < times.size(); ++k) {
    auto& point = msg.points[static_cast<std::size_t>(k)];
    const auto i = static_cast<std::size_t>(k);
    point.positions = toStd(q[i]);
    point.velocities = toStd(qd[i]);
    point.accelerations = toStd(qdd[i]);
    point.time_from_start = toDuration(times[k]);
  }
  return msg;
}

}  // namespace vegam_ros_example
