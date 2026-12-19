"""Tests of the tool (Cartesian) velocity and acceleration constraints."""

import numpy as np
import pytest

import vegam as ta
import vegam.algorithm as algo
import vegam.constraint as constraint


def random_path(dof=4, n=6, seed=0):
    rng = np.random.default_rng(seed)
    return ta.SplineInterpolator(rng.standard_normal((n, dof)), np.linspace(0, 1, n), bc_type="clamped")


class Planar2R:
    """Planar 2R arm: tip position in the plane (axis 0 = x, axis 1 = y)."""

    def __init__(self, l1=1.0, l2=0.7):
        self.l1, self.l2 = l1, l2

    def jacobian(self, q):
        s1, c1 = np.sin(q[0]), np.cos(q[0])
        s12, c12 = np.sin(q[0] + q[1]), np.cos(q[0] + q[1])
        return np.array(
            [[-self.l1 * s1 - self.l2 * s12, -self.l2 * s12], [self.l1 * c1 + self.l2 * c12, self.l2 * c12]]
        )

    def velocity(self, q, qd):
        return self.jacobian(q) @ qd

    def acceleration(self, q, qd, qdd):
        c1, s1 = np.cos(q[0]), np.sin(q[0])
        c12, s12 = np.cos(q[0] + q[1]), np.sin(q[0] + q[1])
        w1, w12 = qd[0], qd[0] + qd[1]
        centripetal = np.array(
            [-self.l1 * c1 * w1**2 - self.l2 * c12 * w12**2, -self.l1 * s1 * w1**2 - self.l2 * s12 * w12**2]
        )
        return self.jacobian(q) @ qdd + centripetal

    def jerk(self, q, qd, qdd, qddd):
        c1, s1 = np.cos(q[0]), np.sin(q[0])
        c12, s12 = np.cos(q[0] + q[1]), np.sin(q[0] + q[1])
        w1, w12 = qd[0], qd[0] + qd[1]
        a1, a12 = qdd[0], qdd[0] + qdd[1]
        j1, j12 = qddd[0], qddd[0] + qddd[1]
        jx = -self.l1 * (s1 * j1 + 3 * c1 * w1 * a1 - s1 * w1**3) - self.l2 * (
            s12 * j12 + 3 * c12 * w12 * a12 - s12 * w12**3
        )
        jy = self.l1 * (c1 * j1 - 3 * s1 * w1 * a1 - c1 * w1**3) + self.l2 * (
            c12 * j12 - 3 * s12 * w12 * a12 - c12 * w12**3
        )
        return np.array([jx, jy])


class TwoLinkDynamics:
    """Nonlinear 2-DOF manipulator with configuration-dependent inertia and gravity."""

    def __init__(self):
        self.m1, self.m2 = 2.0, 1.5
        self.l1, self.lc1, self.lc2 = 0.8, 0.4, 0.35
        self.I1, self.I2, self.g = 0.4, 0.25, 9.81
        self.alpha = self.I1 + self.I2 + self.m1 * self.lc1**2 + self.m2 * (self.l1**2 + self.lc2**2)
        self.beta = self.m2 * self.l1 * self.lc2
        self.delta = self.I2 + self.m2 * self.lc2**2
        self.g1 = (self.m1 * self.lc1 + self.m2 * self.l1) * self.g
        self.g2 = self.m2 * self.lc2 * self.g

    def tau(self, q, qd, qdd):
        c2, s2 = np.cos(q[1]), np.sin(q[1])
        M11 = self.alpha + 2 * self.beta * c2
        M12 = self.delta + self.beta * c2
        M22 = self.delta
        h = -self.beta * s2
        t1 = (
            M11 * qdd[0]
            + M12 * qdd[1]
            + h * (2 * qd[0] * qd[1] + qd[1] ** 2)
            + self.g1 * np.cos(q[0])
            + self.g2 * np.cos(q[0] + q[1])
        )
        t2 = M12 * qdd[0] + M22 * qdd[1] - h * qd[0] ** 2 + self.g2 * np.cos(q[0] + q[1])
        return np.array([t1, t2])

    def tau_dot(self, q, qd, qdd, qddd):
        c2, s2 = np.cos(q[1]), np.sin(q[1])
        M11 = self.alpha + 2 * self.beta * c2
        M12 = self.delta + self.beta * c2
        M22 = self.delta
        h = -self.beta * s2
        hd = -self.beta * c2 * qd[1]
        dg1 = -self.g1 * np.sin(q[0]) * qd[0] - self.g2 * np.sin(q[0] + q[1]) * (qd[0] + qd[1])
        dg2 = -self.g2 * np.sin(q[0] + q[1]) * (qd[0] + qd[1])
        td1 = (
            M11 * qddd[0]
            + M12 * qddd[1]
            + h * (4 * qd[1] * qdd[0] + 2 * qd[0] * qdd[1] + 3 * qd[1] * qdd[1])
            + hd * (2 * qd[0] * qd[1] + qd[1] ** 2)
            + dg1
        )
        td2 = M12 * qddd[0] + M22 * qddd[1] + h * (qd[1] * qdd[0] - 2 * qd[0] * qdd[0]) - hd * qd[0] ** 2 + dg2
        return np.array([td1, td2])


def tool_maxima(arm, traj, n=10001):
    ts = np.linspace(0, traj.duration, n)
    q, qd, qdd = (traj(ts, order) for order in range(3))
    v = np.array([arm.velocity(a, b) for a, b in zip(q, qd, strict=False)])
    a = np.array([arm.acceleration(a, b, c) for a, b, c in zip(q, qd, qdd, strict=False)])
    return np.max(np.abs(v), axis=0), np.max(np.abs(a), axis=0)


def test_identity_kinematics_match_joint_constraints():
    path = random_path()
    vlim, alim, jlim = np.ones(4), 2.5 * np.ones(4), 20 * np.ones(4)
    grid = np.linspace(0, 1, 101)
    joint = [constraint.JointVelocity(vlim), constraint.JointAcceleration(alim)]
    tool = [
        constraint.ToolVelocity(lambda q, qd: qd, vlim),
        constraint.ToolAcceleration(lambda q, qd, qdd: qdd, alim),
    ]
    for cls, extra in [(algo.TOPPRA, []), (algo.TOPPRA3, [constraint.JointJerk(jlim)])]:
        ref = cls(path, joint + extra, ta.PlanOptions(gridpoints=grid)).compute_trajectory()
        got = cls(path, tool + extra, ta.PlanOptions(gridpoints=grid)).compute_trajectory()
        assert got is not None
        assert ref is not None
        assert got.duration == pytest.approx(ref.duration, rel=1e-9)
    # Per-axis asymmetric limits on a subset of the axes.
    vsub = np.array([[-0.5, 1.0], [-1.0, 0.7]])
    sub = [
        constraint.ToolVelocity(lambda q, qd: qd, vsub, axes=[3, 1]),
        constraint.ToolAcceleration(lambda q, qd, qdd: qdd, alim[:2], axes=(3, 1)),
    ]
    vjoint = np.array([[-1e6, 1e6], [-1.0, 0.7], [-1e6, 1e6], [-0.5, 1.0]])
    ajoint = np.array([[-1e6, 1e6], [-2.5, 2.5], [-1e6, 1e6], [-2.5, 2.5]])
    ref = algo.TOPPRA(
        path, [constraint.JointVelocity(vjoint), constraint.JointAcceleration(ajoint)], ta.PlanOptions(gridpoints=grid)
    ).compute_trajectory()
    got = algo.TOPPRA(path, sub, ta.PlanOptions(gridpoints=grid)).compute_trajectory()
    assert got is not None and ref is not None
    assert got.duration == pytest.approx(ref.duration, rel=1e-9)


def test_axes_names(expect_invalid_input):
    c = constraint.ToolVelocity(lambda q, qd: qd, np.ones(3), axes=["x", "y", "z"])
    assert c.axes == [0, 1, 2]
    assert constraint.ToolVelocity(lambda q, qd: qd, [1.0], axes=0).axes == [0]
    assert constraint.ToolVelocity(lambda q, qd: qd, [1.0], axes="0").axes == [0]
    c = constraint.ToolAcceleration(lambda q, qd, qdd: qdd, np.ones(2), axes="rx, 5")
    assert c.axes == [3, 5]
    assert constraint.ToolVelocity(lambda q, qd: qd, np.ones(2)).axes == []
    with pytest.raises(ValueError, match="empty"):
        constraint.ToolVelocity(lambda q, qd: qd, np.ones(2), axes="")
    with pytest.raises(ValueError, match="empty"):
        constraint.ToolVelocity(lambda q, qd: qd, np.ones(2), axes=[])
    with pytest.raises(ValueError, match="Duplicate"):
        constraint.ToolVelocity(lambda q, qd: qd, np.ones(2), axes="x x")
    with pytest.raises(ValueError, match="Duplicate"):
        constraint.ToolVelocityNorm(lambda q, qd: qd, 1.0, axes=[0, 0])
    with pytest.raises(TypeError):
        constraint.ToolVelocity(lambda q, qd: qd, [1.0], axes=True)
    with pytest.raises(ValueError):
        constraint.ToolVelocity(lambda q, qd: qd, np.ones(1), axes=["u"])
    with pytest.raises(ValueError):  # one limit per axis
        constraint.ToolVelocity(lambda q, qd: qd, np.ones(2), axes=["x"])
    with pytest.raises(ValueError):
        constraint.ToolAcceleration(lambda q, qd, qdd: qdd, np.ones(2), axes=[0, -1])
    # Mismatch between the kinematics output and the limits is found on use.
    c = constraint.ToolVelocity(lambda q, qd: qd, np.ones(2))
    with pytest.raises(ValueError):
        c.limit_ratios(0.0, np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)).max()
    path = random_path(dof=3)
    expect_invalid_input(algo.TOPPRA(path, [c], ta.PlanOptions(gridpoints=np.linspace(0, 1, 11))))
    assert "Axes: 0, 1, 2" in repr(constraint.ToolVelocity(lambda q, qd: qd, np.ones(3), axes="x y z"))


def test_planar_arm_selected_axes():
    arm = Planar2R()
    path = ta.SplineInterpolator(
        np.array([[0.2, 0.4], [1.0, 1.2], [1.8, 0.5], [2.6, 1.5]]), np.linspace(0, 1, 4), bc_type="clamped"
    )
    grid = np.linspace(0, 1, 101)
    vmax, amax = 0.8, 3.0
    joint = [
        constraint.JointVelocity(3 * np.ones(2)),
        constraint.JointAcceleration(10 * np.ones(2)),
        constraint.JointJerk(100 * np.ones(2)),
    ]
    x_only = joint + [
        constraint.ToolVelocity(arm.velocity, [vmax], axes="x"),
        constraint.ToolAcceleration(arm.acceleration, [amax], axes=[0]),
    ]
    xy = joint + [
        constraint.ToolVelocity(arm.velocity, vmax * np.ones(2), axes="x y"),
        constraint.ToolAcceleration(arm.acceleration, amax * np.ones(2)),
    ]
    trajs = []
    for pcs in (joint, x_only, xy):
        instance = algo.TOPPRA3(path, pcs, ta.PlanOptions(gridpoints=grid))
        traj = instance.compute_trajectory()
        assert traj is not None and instance.problem_data.limits_satisfied
        trajs.append(traj)
    (vj, aj), (vx, ax), (vxy, axy) = (tool_maxima(arm, t) for t in trajs)
    tol = 1 + 2e-3
    assert vj[0] > vmax * tol or aj[0] > amax * tol  # the tool limits bind
    assert trajs[1].duration > 1.01 * trajs[0].duration
    assert vx[0] <= vmax * tol and ax[0] <= amax * tol
    assert vx[1] > vmax * tol or ax[1] > amax * tol  # y is free
    assert np.all(vxy <= vmax * tol) and np.all(axy <= amax * tol)
    assert trajs[2].duration > 1.01 * trajs[1].duration
    # limit_ratio reports the tool quantities.
    q, qd, qdd = trajs[2](0.3), trajs[2](0.3, 1), trajs[2](0.3, 2)
    assert xy[3].limit_ratios(0.0, q, qd, qdd, np.zeros(2)).max() == pytest.approx(
        np.max(np.abs(arm.velocity(q, qd))) / vmax
    )
    assert isinstance(xy[4], constraint.ToolAcceleration)
    np.testing.assert_allclose(xy[4].tool_acceleration(q, qd, qdd), arm.acceleration(q, qd, qdd))


def tool_norms(arm, traj, n=20001):
    ts = np.linspace(0, traj.duration, n)
    q, qd, qdd = (traj(ts, order) for order in range(3))
    v = np.array([arm.velocity(a, b) for a, b in zip(q, qd, strict=False)])
    a = np.array([arm.acceleration(a, b, c) for a, b, c in zip(q, qd, qdd, strict=False)])
    return np.linalg.norm(v, axis=1).max(), np.linalg.norm(a, axis=1).max()


@pytest.mark.parametrize("cls", [algo.TOPPRA, algo.TOPPRA3])
def test_norm_limits_on_a_planar_arm(cls):
    arm = Planar2R()
    path = ta.SplineInterpolator(
        np.array([[0.2, 0.4], [1.0, 1.2], [1.8, 0.5], [2.6, 1.5]]), np.linspace(0, 1, 4), bc_type="clamped"
    )
    grid = np.linspace(0, 1, 201)
    vmax, amax = 0.8, 1.5
    joint = [
        constraint.JointVelocity(3 * np.ones(2)),
        constraint.JointAcceleration(10 * np.ones(2)),
    ]
    if cls is algo.TOPPRA3:
        joint.append(constraint.JointJerk(100 * np.ones(2)))

    def box(scale):
        return joint + [
            constraint.ToolVelocity(arm.velocity, scale * vmax * np.ones(2)),
            constraint.ToolAcceleration(arm.acceleration, scale * amax * np.ones(2)),
        ]

    norm = joint + [
        constraint.ToolVelocityNorm(arm.velocity, vmax, axes="x y"),
        constraint.ToolAccelerationNorm(arm.acceleration, amax),
    ]
    instance = cls(path, norm, ta.PlanOptions(gridpoints=grid))
    traj = instance.compute_trajectory()
    assert traj is not None and instance.problem_data.limits_satisfied
    v, a = tool_norms(arm, traj)
    assert 0.99 * vmax <= v <= vmax * (1 + 2e-3)
    assert 0.97 * amax <= a <= amax * (1 + 2e-3)
    # Between the per-axis limits that contain the disk and those inside it.
    outer = cls(path, box(1), ta.PlanOptions(gridpoints=grid)).compute_trajectory()
    inner = cls(path, box(np.sqrt(0.5)), ta.PlanOptions(gridpoints=grid)).compute_trajectory()
    assert 1.01 * outer.duration < traj.duration < 0.99 * inner.duration
    v_box, a_box = tool_norms(arm, outer)
    assert v_box > 1.2 * vmax  # what the per-axis limits allow along a diagonal
    # limit_ratio reports the norms.
    q, qd, qdd = traj(0.3), traj(0.3, 1), traj(0.3, 2)
    assert norm[-2].limit_ratios(0.0, q, qd, qdd, np.zeros(2)).max() == pytest.approx(
        np.linalg.norm(arm.velocity(q, qd)) / vmax
    )
    assert norm[-1].limit_ratios(0.0, q, qd, qdd, np.zeros(2)).max() == pytest.approx(
        np.linalg.norm(arm.acceleration(q, qd, qdd)) / amax
    )


def test_norm_limits_on_a_straight_tool_motion():
    start, end = np.array([0.1, 0.2, 0.3]), np.array([0.5, -0.1, 0.3])
    path = ta.SplineInterpolator(
        start + np.outer(np.linspace(0, 1, 5), end - start), np.linspace(0, 1, 5), bc_type="natural"
    )
    distance, vmax, amax = np.linalg.norm(end - start), 0.4, 2.0
    grid = np.linspace(0, 1, 201)

    def twist(q, qd):  # 6D, linear part first
        return np.concatenate([qd, [7.0, 8.0, 9.0]])

    def acceleration(q, qd, qdd):
        return np.concatenate([qdd, [7.0, 8.0, 9.0]])

    pcs = [
        constraint.ToolVelocityNorm(twist, vmax, axes="x y z"),
        constraint.ToolAccelerationNorm(acceleration, amax, axes=[0, 1, 2]),
    ]
    traj = algo.TOPPRA(path, pcs, ta.PlanOptions(gridpoints=grid)).compute_trajectory()
    # Accelerate, cruise and brake at the limits.
    assert traj is not None
    assert traj.duration == pytest.approx(distance / vmax + vmax / amax, rel=2e-3)

    # The acceleration felt by what the tool carries includes gravity, which
    # leaves sqrt(limit^2 - g^2) to a horizontal motion.
    g, felt = 9.81, 12.0
    carried = constraint.ToolAccelerationNorm(lambda q, qd, qdd: qdd + np.array([0, 0, g]), felt)
    traj = algo.TOPPRA(path, [carried], ta.PlanOptions(gridpoints=grid)).compute_trajectory()
    assert traj is not None
    assert traj.duration == pytest.approx(2 * np.sqrt(distance / np.sqrt(felt**2 - g**2)), rel=2e-3)
    below_gravity = constraint.ToolAccelerationNorm(lambda q, qd, qdd: qdd + np.array([0, 0, g]), 5.0)
    instance = algo.TOPPRA(path, [below_gravity], ta.PlanOptions(gridpoints=grid))
    assert instance.compute_trajectory() is None
    assert instance.problem_data.status == ta.ReturnCode.ERR_FAIL_CONTROLLABLE


def test_norm_limit_arguments():
    speed = constraint.ToolVelocityNorm(lambda q, qd: qd, 0.25, axes="x y z")
    assert speed.axes == [0, 1, 2] and speed.limit == 0.25
    assert not hasattr(speed, "vmax") and not hasattr(speed, "tool_vel")
    acc = constraint.ToolAccelerationNorm(lambda q, qd, qdd: qdd, 2.0, axes="x, y", directions=32)
    assert acc.axes == [0, 1] and acc.limit == 2.0 and acc.directions == 32
    assert not hasattr(acc, "amax") and not hasattr(acc, "sides")
    assert constraint.ToolAccelerationNorm(lambda q, qd, qdd: qdd, 2.0).directions == 16
    assert "Speed limit: 0.25" in repr(speed) and "Directions: 32" in repr(acc)
    with pytest.raises(ValueError, match="one number"):
        constraint.ToolVelocityNorm(lambda q, qd: qd, [1.0, 1.0, 1.0])  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="one number"):
        constraint.ToolAccelerationNorm(lambda q, qd, qdd: qdd, np.ones(3))  # ty: ignore[invalid-argument-type]
    for bad in (-1.0, float("nan")):
        with pytest.raises(ValueError):
            constraint.ToolVelocityNorm(lambda q, qd: qd, bad)
        with pytest.raises(ValueError):
            constraint.ToolAccelerationNorm(lambda q, qd, qdd: qdd, bad)
    for directions in (2, 5):
        with pytest.raises(ValueError, match="directions"):
            constraint.ToolAccelerationNorm(lambda q, qd, qdd: qdd, 1.0, directions=directions)
    with pytest.raises(ValueError):
        constraint.ToolVelocityNorm(lambda q, qd: qd, 1.0, axes=["u"])
    # An axis that the kinematics does not return is found on use.
    c = constraint.ToolVelocityNorm(lambda q, qd: qd, 1.0, axes="x rz")
    with pytest.raises(ValueError):
        c.limit_ratios(0.0, np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)).max()


def test_tool_jerk_and_norm_on_planar_arm():
    arm = Planar2R()
    path = ta.SplineInterpolator(
        np.array([[0.2, 0.4], [1.0, 1.2], [1.8, 0.5], [2.5, 1.4]]),
        np.linspace(0, 1, 4),
        bc_type="clamped",
    )
    grid = np.linspace(0, 1, 101)
    base = [
        constraint.JointVelocity(2.5 * np.ones(2)),
        constraint.JointAcceleration(8.0 * np.ones(2)),
    ]
    jmax = 15.0
    pc_x = constraint.ToolJerk(arm.jerk, [jmax], axes="x")
    pc_xy = constraint.ToolJerk(arm.jerk, jmax * np.ones(2), axes="x y")
    pc_norm = constraint.ToolJerkNorm(arm.jerk, jmax, axes="x y")
    pc_inner = constraint.ToolJerk(arm.jerk, jmax * np.sqrt(0.5) * np.ones(2))
    assert pc_x.order == 3 and pc_norm.order == 3 and pc_norm.directions == 32
    assert not hasattr(pc_x, "tool_jerk_fn") and not hasattr(pc_norm, "tool_jerk_fn")

    inst_x = algo.TOPPRA3(path, base + [pc_x], ta.PlanOptions(gridpoints=grid))
    inst_xy = algo.TOPPRA3(path, base + [pc_xy], ta.PlanOptions(gridpoints=grid))
    inst_norm = algo.TOPPRA3(path, base + [pc_norm], ta.PlanOptions(gridpoints=grid))
    inst_inner = algo.TOPPRA3(path, base + [pc_inner], ta.PlanOptions(gridpoints=grid))
    t_x = inst_x.compute_trajectory()
    t_xy = inst_xy.compute_trajectory()
    t_norm = inst_norm.compute_trajectory()
    t_inner = inst_inner.compute_trajectory()
    for inst, traj in [(inst_x, t_x), (inst_xy, t_xy), (inst_norm, t_norm), (inst_inner, t_inner)]:
        assert traj is not None and inst.problem_data.limits_satisfied

    assert t_norm is not None
    ts = np.linspace(0, t_norm.duration, 5001)
    q, qd, qdd, qddd = t_norm.eval_derivatives(ts)
    norms = np.array([np.linalg.norm(arm.jerk(a, b, c, d)) for a, b, c, d in zip(q, qd, qdd, qddd, strict=False)])
    assert 0.97 * jmax <= norms.max() <= jmax * (1 + 2e-3)
    assert t_xy is not None
    assert t_x is not None
    assert t_xy.duration > t_x.duration * 1.005
    assert t_inner is not None
    assert t_xy.duration * 1.005 < t_norm.duration < t_inner.duration * 0.995

    # Check tool_jerk() and limit_ratio() methods.
    q0, qd0, qdd0, qddd0 = t_norm.eval_derivatives(0.3 * t_norm.duration)
    np.testing.assert_allclose(pc_xy.tool_jerk(q0, qd0, qdd0, qddd0), arm.jerk(q0, qd0, qdd0, qddd0))
    assert pc_norm.limit_ratios(0.0, q0, qd0, qdd0, qddd0).max() == pytest.approx(
        np.linalg.norm(arm.jerk(q0, qd0, qdd0, qddd0)) / jmax
    )


def test_joint_torque_rate_analytic_and_fd_and_combined():
    arm = Planar2R()
    dyn = TwoLinkDynamics()
    path = ta.SplineInterpolator(
        np.array([[0.2, 0.4], [1.0, 1.2], [1.8, 0.5], [2.5, 1.4]]),
        np.linspace(0, 1, 4),
        bc_type="clamped",
    )
    grid = np.linspace(0, 1, 101)
    base = [
        constraint.JointVelocity(2.5 * np.ones(2)),
        constraint.JointAcceleration(8.0 * np.ones(2)),
    ]
    td_lim = np.array([120.0, 50.0])
    pc_analytic = constraint.JointTorqueRate.from_inverse_dynamics_dot(dyn.tau_dot, td_lim)
    pc_fd = constraint.JointTorqueRate.from_inverse_dynamics(dyn.tau, td_lim)
    assert pc_analytic.order == 3 and pc_fd.order == 3
    assert pc_analytic.dof == 2 and pc_fd.dof == 2

    inst_a = algo.TOPPRA3(path, base + [pc_analytic], ta.PlanOptions(gridpoints=grid))
    inst_f = algo.TOPPRA3(path, base + [pc_fd], ta.PlanOptions(gridpoints=grid))
    ta_traj = inst_a.compute_trajectory()
    tf_traj = inst_f.compute_trajectory()
    assert ta_traj is not None and inst_a.problem_data.limits_satisfied
    assert tf_traj is not None and inst_f.problem_data.limits_satisfied
    assert tf_traj.duration == pytest.approx(ta_traj.duration, rel=2e-3)

    ts = np.linspace(0, ta_traj.duration, 5001)
    max_r = pc_analytic.limit_ratios(ta_traj, ts).max()
    assert 0.95 <= max_r <= 1.0 + 2e-3
    q, qd, qdd, qddd = ta_traj.eval_derivatives(ts)
    np.testing.assert_allclose(
        pc_fd.torque_rate(q[100], qd[100], qdd[100], qddd[100]),
        dyn.tau_dot(q[100], qd[100], qdd[100], qddd[100]),
        atol=1e-4,
    )

    # Combine all constraints together in TOPPRA3.
    combined = base + [
        constraint.JointTorque(dyn.tau, 60.0 * np.ones(2)),
        constraint.JointJerk(40.0 * np.ones(2)),
        constraint.ToolVelocityNorm(arm.velocity, 1.5),
        constraint.ToolAccelerationNorm(arm.acceleration, 5.0),
        constraint.ToolJerkNorm(arm.jerk, 20.0),
        pc_analytic,
    ]
    inst_all = algo.TOPPRA3(path, combined, ta.PlanOptions(gridpoints=grid))
    traj_all = inst_all.compute_trajectory()
    assert traj_all is not None and inst_all.problem_data.limits_satisfied
    assert inst_all.problem_data.max_limit_ratio is not None
    assert inst_all.problem_data.max_limit_ratio <= 1.0 + 1e-3


def test_third_order_constraint_validation_and_toppra_rejection(expect_invalid_input):
    path = random_path(dof=2)
    id_jerk = lambda q, qd, qdd, qddd: qddd
    id_dyn = lambda q, qd, qdd: qdd

    # Positional calls on JointTorqueRate raise TypeError (use from_inverse_dynamics[_dot] or keywords).
    with pytest.raises(TypeError):
        constraint.JointTorqueRate(np.ones(2), id_dyn)  # ty: ignore[too-many-positional-arguments, missing-argument]
    with pytest.raises(TypeError):
        constraint.JointTorqueRate(id_dyn, np.ones(2))  # ty: ignore[too-many-positional-arguments, missing-argument]
    with pytest.raises(TypeError):
        constraint.JointTorqueRate(np.ones(2), inv_dyn=id_dyn)  # ty: ignore[too-many-positional-arguments, missing-argument]

    # TOPPRA rejects all third-order constraints.
    for pc in [
        constraint.ToolJerk(id_jerk, np.ones(2)),
        constraint.ToolJerkNorm(id_jerk, 5.0),
        constraint.JointTorqueRate(inv_dyn_dot=id_jerk, tau_dot_lim=np.ones(2)),
        constraint.JointTorqueRate(inv_dyn=id_dyn, tau_dot_lim=np.ones(2)),
    ]:
        expect_invalid_input(algo.TOPPRA(path, [pc]), "Use TOPPRA3")

    # Argument validation.
    with pytest.raises(ValueError):
        constraint.ToolJerk(id_jerk, np.ones(2), axes=["x"])
    with pytest.raises(ValueError):
        constraint.ToolJerkNorm(id_jerk, -1.0)
    with pytest.raises(ValueError):
        constraint.ToolJerkNorm(id_jerk, float("nan"))
    with pytest.raises(ValueError, match="directions"):
        constraint.ToolJerkNorm(id_jerk, 1.0, directions=4)
    with pytest.raises(ValueError, match="directions"):
        constraint.ToolJerkNorm(id_jerk, 1.0, directions=7)
    with pytest.raises(ValueError):
        constraint.JointTorqueRate(tau_dot_lim=np.ones(2))
    with pytest.raises(ValueError):
        constraint.JointTorqueRate(inv_dyn_dot=id_jerk, inv_dyn=id_dyn, tau_dot_lim=np.ones(2))
    assert "ToolJerk" in repr(constraint.ToolJerk(id_jerk, np.ones(2), axes="x y"))
    assert "Directions: 32" in repr(constraint.ToolJerkNorm(id_jerk, 2.0))
    assert "JointTorqueRate" in repr(constraint.JointTorqueRate(inv_dyn_dot=id_jerk, tau_dot_lim=np.ones(2)))
