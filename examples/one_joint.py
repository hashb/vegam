"""Parameterize a 1-DOF point-to-point path and sample its derivatives."""

import numpy as np

import vegam
from vegam import constraint


def plan_move():
    path = vegam.SplineInterpolator([0.0, 1.2])
    limits = [constraint.JointVelocity([1.5]), constraint.JointAcceleration([4.0])]
    result = vegam.plan(path, limits)
    assert result.ok, result.data.message
    return result.trajectory


if __name__ == "__main__":
    trajectory = plan_move()
    times = np.linspace(0, trajectory.duration, 6)
    q, qd, qdd, _ = trajectory.eval_derivatives(times)
    print("time [s]  position [rad]  velocity [rad/s]  acceleration [rad/s²]")
    print(np.round(np.column_stack([times, q, qd, qdd]), 3))
