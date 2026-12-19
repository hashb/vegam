"""Tests of path-position-dependent limits."""

import math

import numpy as np
import pytest

import vegam as ta
import vegam.algorithm as algo
import vegam.constraint as constraint


class DynamicPlanar2R:
    """Planar 2R manipulator with realistic inertia, Coriolis, and gravity dynamics."""

    def __init__(self, l1=0.8, l2=0.6, m1=4.0, m2=2.5, g=9.81):
        self.l1, self.l2 = l1, l2
        self.m1, self.m2 = m1, m2
        self.lc1, self.lc2 = 0.5 * l1, 0.5 * l2
        self.I1 = m1 * l1**2 / 12.0
        self.I2 = m2 * l2**2 / 12.0
        self.g = g

    def mass_matrix(self, q):
        c2 = math.cos(q[1])
        m11 = (
            self.I1
            + self.I2
            + self.m1 * self.lc1**2
            + self.m2 * (self.l1**2 + self.lc2**2 + 2.0 * self.l1 * self.lc2 * c2)
        )
        m12 = self.I2 + self.m2 * (self.lc2**2 + self.l1 * self.lc2 * c2)
        m22 = self.I2 + self.m2 * self.lc2**2
        return np.array([[m11, m12], [m12, m22]], dtype=float)

    def inverse_dynamics(self, q, qd, qdd):
        s2 = math.sin(q[1])
        h = -self.m2 * self.l1 * self.lc2 * s2
        coriolis = np.array([h * (2.0 * qd[0] * qd[1] + qd[1] ** 2), -h * qd[0] ** 2], dtype=float)
        gravity = np.array(
            [
                (self.m1 * self.lc1 + self.m2 * self.l1) * self.g * math.cos(q[0])
                + self.m2 * self.lc2 * self.g * math.cos(q[0] + q[1]),
                self.m2 * self.lc2 * self.g * math.cos(q[0] + q[1]),
            ],
            dtype=float,
        )
        return self.mass_matrix(q) @ qdd + coriolis + gravity

    def elbow_jacobian(self, q):
        return np.array([[-self.l1 * math.sin(q[0]), 0.0], [self.l1 * math.cos(q[0]), 0.0]], dtype=float)

    def tcp_jacobian(self, q):
        s1, c1 = math.sin(q[0]), math.cos(q[0])
        s12, c12 = math.sin(q[0] + q[1]), math.cos(q[0] + q[1])
        return np.array(
            [[-self.l1 * s1 - self.l2 * s12, -self.l2 * s12], [self.l1 * c1 + self.l2 * c12, self.l2 * c12]],
            dtype=float,
        )

    def tcp_velocity(self, q, qd):
        return self.tcp_jacobian(q) @ qd

    def tcp_acceleration(self, q, qd, qdd):
        c1, s1 = math.cos(q[0]), math.sin(q[0])
        c12, s12 = math.cos(q[0] + q[1]), math.sin(q[0] + q[1])
        w1, w12 = qd[0], qd[0] + qd[1]
        cent = np.array(
            [-self.l1 * c1 * w1**2 - self.l2 * c12 * w12**2, -self.l1 * s1 * w1**2 - self.l2 * s12 * w12**2]
        )
        return self.tcp_jacobian(q) @ qdd + cent


def zone_weight(s, start, end, ramp=0.0):
    """1 inside [start, end], easing to 0 over ``ramp`` outside it (quintic)."""
    if start <= s <= end:
        return 1.0
    d = start - s if s < start else s - end
    if not ramp > 0 or d >= ramp:
        return 0.0
    t = 1.0 - d / ramp
    return t**3 * (t * (6 * t - 15) + 10)


def zone_limit(default, zones):
    """Smallest of the zone limits ``(start, end, value, ramp)`` that apply at s."""

    def limit(s):
        return min([default] + [default + zone_weight(s, a, b, r) * (v - default) for a, b, v, r in zones])

    return limit


def straight_line(start, end):
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    ss = np.linspace(0.0, 1.0, 5)
    return ta.SplineInterpolator(start + np.outer(ss, end - start), ss, bc_type="natural")


def curved_path_2d():
    return ta.SplineInterpolator(
        np.array([[0.2, 0.4], [1.0, 1.3], [1.9, 0.5], [2.5, 1.4]]),
        np.linspace(0.0, 1.0, 4),
        bc_type="clamped",
    )


@pytest.mark.parametrize("cls", [algo.TOPPRA, algo.TOPPRA3])
def test_varying_limits_approach_and_retreat(cls):
    path = straight_line([0.0, 0.0], [2.0, 1.0])
    vnom = np.array([2.0, 2.0])
    anom = np.array([6.0, 6.0])
    jnom = np.array([40.0, 40.0])

    vel_scale = zone_limit(1.0, [(0.0, 0.15, 0.25, 0.05), (0.85, 1.0, 0.25, 0.05)])
    acc_scale = zone_limit(1.0, [(0.4, 0.6, 0.4, 0.05)])

    pc_vel = constraint.JointVelocity(vnom, scale=vel_scale)
    pc_acc = constraint.JointAcceleration(lambda s: anom * acc_scale(s), dof=2)
    assert pc_vel.is_position_dependent and pc_acc.is_position_dependent

    pcs = [pc_vel, pc_acc]
    if cls is algo.TOPPRA3:
        jerk_scale = zone_limit(1.0, [(0.0, 0.2, 0.3, 0.05), (0.8, 1.0, 0.3, 0.05)])
        pc_jerk = constraint.JointJerk(jnom, scale=jerk_scale)
        pcs.append(pc_jerk)

    instance = cls(path, pcs, ta.PlanOptions(gridpoints=np.linspace(0.0, 1.0, 121)))
    traj = instance.compute_trajectory()
    assert traj is not None and instance.problem_data.limits_satisfied

    ts = np.linspace(0.0, traj.duration, 5001)
    ss, _, _, _ = traj.eval_path_position(ts)
    qs, qds, qdds, qddds = traj.eval_derivatives(ts)

    max_vel_ratio = max(
        pc_vel.limit_ratios(s, q, qd, qdd, qddd).max()
        for s, q, qd, qdd, qddd in zip(ss, qs, qds, qdds, qddds, strict=False)
    )
    max_acc_ratio = max(
        pc_acc.limit_ratios(s, q, qd, qdd, qddd).max()
        for s, q, qd, qdd, qddd in zip(ss, qs, qds, qdds, qddds, strict=False)
    )
    assert max_vel_ratio <= 1.0 + 3e-3
    assert max_acc_ratio <= 1.0 + 3e-3
    if cls is algo.TOPPRA3:
        max_jerk_ratio = max(
            pc_jerk.limit_ratios(s, q, qd, qdd, qddd).max()
            for s, q, qd, qdd, qddd in zip(ss, qs, qds, qdds, qddds, strict=False)
        )
        assert max_jerk_ratio <= 1.0 + 3e-3

    # Slow inside approach/retreat, fast outside.
    in_slow = (ss <= 0.15) | (ss >= 0.85)
    in_fast = (ss >= 0.30) & (ss <= 0.70)
    assert np.max(np.abs(qds[in_slow, 0])) <= 0.5 * (1.0 + 3e-3)
    assert np.max(np.abs(qds[in_fast, 0])) >= 1.7


def test_varying_tool_velocity_and_acceleration_norm():
    arm = DynamicPlanar2R()
    path = curved_path_2d()
    v_zone = zone_limit(1.2, [(0.35, 0.65, 0.25, 0.05)])
    a_zone = zone_limit(4.0, [(0.35, 0.65, 1.2, 0.05)])

    pc_tv = constraint.ToolVelocityNorm(arm.tcp_velocity, v_zone)
    pc_ta = constraint.ToolAccelerationNorm(arm.tcp_acceleration, a_zone)
    pcs = [
        constraint.JointVelocity(4.0 * np.ones(2)),
        constraint.JointAcceleration(12.0 * np.ones(2)),
        pc_tv,
        pc_ta,
    ]
    instance = algo.TOPPRA(path, pcs, ta.PlanOptions(gridpoints=np.linspace(0.0, 1.0, 121)))
    traj = instance.compute_trajectory()
    assert traj is not None and instance.problem_data.limits_satisfied

    ts = np.linspace(0.0, traj.duration, 5001)
    ss, _, _, _ = traj.eval_path_position(ts)
    qs, qds, qdds, qddds = traj.eval_derivatives(ts)
    ratios_v = [
        pc_tv.limit_ratios(s, q, qd, qdd, qddd).max()
        for s, q, qd, qdd, qddd in zip(ss, qs, qds, qdds, qddds, strict=False)
    ]
    ratios_a = [
        pc_ta.limit_ratios(s, q, qd, qdd, qddd).max()
        for s, q, qd, qdd, qddd in zip(ss, qs, qds, qdds, qddds, strict=False)
    ]
    assert max(ratios_v) <= 1.0 + 3e-3
    assert max(ratios_a) <= 1.0 + 3e-3
