cmake_minimum_required(VERSION 3.16)
project(vegam_ros_example LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(trajectory_msgs REQUIRED)
# The CMake package installed by vegam (vegam::vegam, with Eigen).
find_package(vegam REQUIRED)

# Planning and conversion to a JointTrajectory message, without ROS nodes.
add_library(plan_trajectory STATIC src/plan_trajectory.cpp)
target_include_directories(plan_trajectory PUBLIC include)
target_link_libraries(plan_trajectory PUBLIC vegam::vegam ${trajectory_msgs_TARGETS})

add_executable(plan_and_publish src/plan_and_publish.cpp)
target_link_libraries(plan_and_publish PRIVATE plan_trajectory rclcpp::rclcpp)

install(TARGETS plan_and_publish DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_plan_trajectory test/test_plan_trajectory.cpp)
  target_link_libraries(test_plan_trajectory plan_trajectory)
endif()

ament_package()
