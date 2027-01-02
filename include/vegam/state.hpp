#ifndef VEGAM_STATE_HPP
#define VEGAM_STATE_HPP

#include <optional>
#include <vegam/vegam.hpp>

namespace vegam {

/// Joint state at the start or at the end of a planWaypoints() motion. A default-constructed
/// state is at rest at the first or last waypoint. `Parameterizer::jointState(t)` returns the
/// state of a trajectory, to continue it with a new one.
struct JointState {
  /// Position, added before the first or after the last waypoint (size dof). When empty, the
  /// velocity and acceleration apply to the first or last waypoint itself.
  Vector position{};
  Vector velocity{};      ///< Velocity (size dof, or empty for zero).
  Vector acceleration{};  ///< Acceleration (size dof, or empty for zero).

  bool operator==(const JointState& other) const {
    const auto same = [](const Vector& a, const Vector& b) {
      return a.size() == b.size() && a == b;
    };
    return same(position, other.position) && same(velocity, other.velocity) &&
           same(acceleration, other.acceleration);
  }
  bool operator!=(const JointState& other) const { return !(*this == other); }
};

/// State along the path at the start or at the end of a plan() motion. A default-constructed
/// state is at rest at the start or at the end of the path. `Parameterizer::pathState(t)` returns
/// the state of a trajectory, to continue it with a new one on the same path.
struct PathState {
  /// Path position. When unset, the start or the end of the path interval.
  std::optional<value_type> position{};
  value_type velocity = 0;  ///< Path velocity ds/dt (>= 0).
  /// Path acceleration d2s/dt2. At zero velocity, one that points out of the motion (such as that
  /// of a stop before the start) counts as zero.
  value_type acceleration = 0;

  bool operator==(const PathState& other) const {
    return position == other.position && velocity == other.velocity &&
           acceleration == other.acceleration;
  }
  bool operator!=(const PathState& other) const { return !(*this == other); }
};

}  // namespace vegam

#endif  // VEGAM_STATE_HPP
