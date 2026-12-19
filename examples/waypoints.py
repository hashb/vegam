"""Compare second-order (TOPPRA) and jerk-limited (TOPPRA3) parameterization of a 6-DOF spline."""

import numpy as np

import vegam
from vegam import constraint

WAYPOINTS = np.array([
    [-1.2, -1.9, 2.0, -1.7, -1.57, 0.0],
    [-0.5, -1.3, 1.5, -1.8, -1.57, 0.6],
    [0.4, -1.1, 1.1, -1.6, -1.57, 1.2],
    [1.2, -1.8, 2.1, -1.9, -1.57, 0.4],
])  # fmt: skip
VELOCITY = np.full(6, np.pi)
ACCELERATION = np.full(6, 20.0)
JERK = np.full(6, 150.0)


def make_path():
    return vegam.SplineInterpolator(WAYPOINTS, np.linspace(0, 1, len(WAYPOINTS)), bc_type="clamped")


def joint_limits(jerk_limited=False):
    limits = [constraint.JointVelocity(VELOCITY), constraint.JointAcceleration(ACCELERATION)]
    if jerk_limited:
        limits.append(constraint.JointJerk(JERK))
    return limits


def compare():
    path = make_path()
    results = [vegam.plan(path, joint_limits(jerk_limited)) for jerk_limited in (False, True)]
    assert all(result.ok for result in results), [result.data.message for result in results]
    return tuple(result.trajectory for result in results)


if __name__ == "__main__":
    for name, trajectory in zip(("TOPPRA", "TOPPRA3"), compare(), strict=False):
        print(f"{name}: {trajectory.duration:.3f} s")
        print("Waypoint times:", np.round(trajectory.time_at_path_position(make_path().waypoint_positions), 3))
