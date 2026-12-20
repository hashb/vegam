#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "vegam_ros_example/plan_trajectory.hpp"

using vegam_ros_example::JointLimits;
using vegam_ros_example::planJointTrajectory;

namespace {

double seconds(const builtin_interfaces::msg::Duration& d) { return d.sec + d.nanosec * 1e-9; }

const std::vector<std::string> kJoints{"a", "b", "c"};
const std::vector<std::vector<double>> kWaypoints{
    {0.0, 0.0, 0.0}, {0.5, -0.3, 1.0}, {1.0, 0.2, 0.5}};

}  // namespace

TEST(PlanJointTrajectory, StartsAndEndsAtRestOnTheWaypoints) {
  const auto msg = planJointTrajectory(kJoints, kWaypoints, JointLimits{}, 0.01);
  EXPECT_EQ(msg.joint_names, kJoints);
  ASSERT_GE(msg.points.size(), 2u);
  for (std::size_t j = 0; j < kJoints.size(); ++j) {
    EXPECT_NEAR(msg.points.front().positions[j], kWaypoints.front()[j], 1e-9);
    EXPECT_NEAR(msg.points.back().positions[j], kWaypoints.back()[j], 1e-9);
    EXPECT_NEAR(msg.points.front().velocities[j], 0.0, 1e-6);
    EXPECT_NEAR(msg.points.back().velocities[j], 0.0, 1e-6);
  }
}

TEST(PlanJointTrajectory, SamplesEveryPeriodWithinTheLimits) {
  JointLimits limits;
  limits.max_velocity = 1.0;
  limits.max_acceleration = 4.0;
  limits.max_jerk = 40.0;
  const double period = 0.004;
  const auto msg = planJointTrajectory(kJoints, kWaypoints, limits, period);
  for (std::size_t k = 0; k < msg.points.size(); ++k) {
    const auto& point = msg.points[k];
    EXPECT_NEAR(seconds(point.time_from_start), k * period, 1e-6);
    ASSERT_EQ(point.positions.size(), kJoints.size());
    ASSERT_EQ(point.velocities.size(), kJoints.size());
    ASSERT_EQ(point.accelerations.size(), kJoints.size());
    for (std::size_t j = 0; j < kJoints.size(); ++j) {
      EXPECT_LE(std::abs(point.velocities[j]), limits.max_velocity * (1 + 1e-3));
      EXPECT_LE(std::abs(point.accelerations[j]), limits.max_acceleration * (1 + 1e-3));
    }
  }
}

TEST(PlanJointTrajectory, RejectsInconsistentInputs) {
  EXPECT_THROW(planJointTrajectory(kJoints, {{0.0, 0.0}, {1.0, 1.0}}, JointLimits{}, 0.01),
               std::invalid_argument);
  EXPECT_THROW(planJointTrajectory(kJoints, {kWaypoints.front()}, JointLimits{}, 0.01),
               std::invalid_argument);
  EXPECT_THROW(planJointTrajectory(kJoints, kWaypoints, JointLimits{}, 0.0), std::invalid_argument);
}
