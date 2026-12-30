#pragma once


namespace zuegig {

//! Status codes returned by the zuegig waypoint solver
enum Result {
    Working = 0, ///< Trajectory solved successfully
    Error = -1, ///< Unclassified error
    ErrorPositionalLimits = -102, ///< Trajectory exceeds position or path deviation limits
    ErrorExecutionTimeCalculation = -110, ///< Error during extremal time calculation (Step 1)
    ErrorSynchronizationCalculation = -111, ///< Error during synchronization calculation (Step 2)
};

}
