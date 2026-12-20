"""Stop at each waypoint or traverse a blended path in one move."""

import numpy as np

import vegam
from vegam import constraint

WAYPOINTS = np.array([
    [-1.1, -1.2, 2.1, -2.47, -1.57, 0.0],  # pick
    [-1.1, -1.75, 1.75, -1.57, -1.57, 0.0],  # above the pick
    [0.9, -1.75, 1.75, -1.57, -1.57, 0.8],  # above the place
    [0.9, -1.2, 2.1, -2.47, -1.57, 0.8],  # place
])  # fmt: skip
TOLERANCE = 0.05  # rad per joint


def plan_trajectory(path, limits):
    result = vegam.plan(path, limits)  # reports failures as a status, never raises
    if not result.ok:
        raise RuntimeError(f"{result.status.name}: {result.data.message}")
    return result.trajectory


def compare():
    limits = [
        constraint.JointVelocity(np.full(6, np.pi)),
        constraint.JointAcceleration(np.full(6, 20.0)),
        constraint.JointJerk(np.full(6, 150.0)),
    ]
    segments = [
        plan_trajectory(vegam.SplineInterpolator(WAYPOINTS[i : i + 2]), limits) for i in range(len(WAYPOINTS) - 1)
    ]
    smooth_path = vegam.BlendedPath(WAYPOINTS, tolerance=TOLERANCE)
    blended = plan_trajectory(smooth_path, limits)
    return segments, smooth_path, blended


if __name__ == "__main__":
    segments, smooth_path, blended = compare()
    print(f"Stop at each waypoint: {sum(segment.duration for segment in segments):.3f} s")
    print(f"Blend with {TOLERANCE} rad tolerance: {blended.duration:.3f} s")
    print("Times at the blend centers:", np.round(blended.time_at_path_position(smooth_path.waypoint_positions), 3))
