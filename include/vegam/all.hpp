// Convenience header including the whole vegam C++ API.
#ifndef VEGAM_ALL_HPP
#define VEGAM_ALL_HPP

#include <vegam/vegam.hpp>
#include <vegam/version.hpp>
#include <vegam/geometric_path.hpp>
#include <vegam/geometric_path/piecewise_poly_path.hpp>
#include <vegam/geometric_path/smoothing.hpp>
#include <vegam/constraint.hpp>
#include <vegam/constraint/limit_functions.hpp>
#include <vegam/constraint/joint_velocity.hpp>
#include <vegam/constraint/joint_acceleration.hpp>
#include <vegam/constraint/joint_torque.hpp>
#include <vegam/constraint/joint_torque_rate.hpp>
#include <vegam/constraint/joint_jerk.hpp>
#include <vegam/constraint/tool_velocity.hpp>
#include <vegam/constraint/tool_acceleration.hpp>
#include <vegam/constraint/tool_jerk.hpp>
#include <vegam/constraint/tool_velocity_norm.hpp>
#include <vegam/constraint/tool_acceleration_norm.hpp>
#include <vegam/constraint/tool_jerk_norm.hpp>
#include <vegam/algorithm.hpp>
#include <vegam/algorithm/toppra.hpp>
#include <vegam/algorithm/toppra3.hpp>
#include <vegam/state.hpp>
#include <vegam/planner.hpp>
#include <vegam/parameterizer.hpp>
#include <vegam/parameterizer/const_accel.hpp>
#include <vegam/parameterizer/cubic_spline.hpp>
#include <vegam/parameterizer/quintic_spline.hpp>
#include <vegam/parameterizer/stationary.hpp>

#endif  // VEGAM_ALL_HPP
