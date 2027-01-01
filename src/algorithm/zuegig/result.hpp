#pragma once

namespace vegam::detail::zuegig {

//! Status codes returned by the zuegig waypoint solver
enum Result {
  Working = 0,                             ///< Trajectory solved successfully
  ErrorInvalidInput = -100,                ///< A state at the start or at the end exceeds a limit
  ErrorPositionalLimits = -102,            ///< Trajectory exceeds position or path deviation limits
  ErrorExecutionTimeCalculation = -110,    ///< Error during extremal time calculation (Step 1)
  ErrorSynchronizationCalculation = -111,  ///< Error during synchronization calculation (Step 2)
};

}  // namespace vegam::detail::zuegig
