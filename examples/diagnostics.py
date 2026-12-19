"""Find what limits a motion, and why planning fails: results, errors and logs."""

import logging

import numpy as np

import vegam
from vegam import constraint

WAYPOINTS = np.array([[-1.4, 0.3], [0.0, 0.5], [1.2, -0.4]])
VELOCITY = np.array([2.0, 2.5])
ACCELERATION = np.array([10.0, 10.0])


def inverse_dynamics(q, qd, qdd):
    """Torques of a vertical two-link arm with point masses at the link ends."""
    m1, m2, l1, l2, g = 3.0, 2.0, 0.5, 0.4, 9.81
    c2, s2 = np.cos(q[1]), np.sin(q[1])
    m11 = m1 * l1**2 + m2 * (l1**2 + l2**2 + 2 * l1 * l2 * c2)
    m12 = m2 * (l2**2 + l1 * l2 * c2)
    m22 = m2 * l2**2
    h = m2 * l1 * l2 * s2
    gravity2 = m2 * g * l2 * np.cos(q[0] + q[1])
    gravity1 = (m1 + m2) * g * l1 * np.cos(q[0]) + gravity2
    tau1 = m11 * qdd[0] + m12 * qdd[1] - h * (2 * qd[0] * qd[1] + qd[1] ** 2) + gravity1
    tau2 = m12 * qdd[0] + m22 * qdd[1] + h * qd[0] ** 2 + gravity2
    return np.array([tau1, tau2])


def limits(shoulder_torque):
    return [
        constraint.JointVelocity(VELOCITY),
        constraint.JointAcceleration(ACCELERATION),
        constraint.JointTorque(inverse_dynamics, [shoulder_torque, 10.0]),
    ]


def report():
    path = vegam.SplineInterpolator(WAYPOINTS, np.linspace(0, 1, len(WAYPOINTS)), bc_type="clamped")

    # With enough torque, result.data names the binding constraint and where it binds.
    strong = limits(35.0)
    result = vegam.plan(path, strong)
    data = result.data
    print(f"{result.status.name}: {result.trajectory.duration:.3f} s, computed in {1000 * data.compute_time:.1f} ms")
    if data.limiting_constraint is not None:
        name = type(strong[data.limiting_constraint]).__name__
        print(f"  Limited by {name} at s = {data.limiting_position:.3f}, peak limit ratio {data.max_limit_ratio:.4f}")
    if data.message.strip():
        print(f"  {data.message.strip()}")

    # Gravity alone needs about 32 N m at the shoulder, so 25 N m cannot hold the arm.
    weak = limits(25.0)
    failed = vegam.plan(path, weak)
    print(
        f"ok={failed.ok}, {failed.status.name} at s = {failed.data.failure_position:.3f}: {failed.data.message.strip()}"
    )

    # Invalid input is a status too: nothing is raised.
    invalid = vegam.plan(path, [constraint.JointVelocity([2.0, 2.0, 2.0])])
    print(f"{invalid.status.name}: {invalid.data.message.strip()}")
    return result, failed


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="  [vegam %(levelname)s] %(message)s")
    # Warnings already bridge to logging.getLogger("vegam"); lower the threshold to Info here.
    with vegam.log_handler(vegam.python_log_handler, vegam.LogLevel.Info):
        report()
