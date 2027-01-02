"""Jerk-limited parameterization tests."""

import numpy as np
import pytest

import vegam as ta
import vegam.algorithm as algo
import vegam.constraint as constraint


def s_curve_time(L, v, a, j):
    """Time of a rest-to-rest jerk-limited motion over a distance L."""

    def accel_time(vp):
        return vp / a + a / j if vp >= a * a / j else 2 * np.sqrt(vp / j)

    if L >= v * accel_time(v):
        return accel_time(v) + L / v
    lo, hi = 0.0, v
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid * accel_time(mid) > L:
            hi = mid
        else:
            lo = mid
    return 2 * accel_time(lo)


def max_ratios(traj, lims, n=20001):
    ts = np.linspace(0, traj.duration, n)
    return [np.max(np.abs(traj(ts, order)) / lim) for order, lim in zip((1, 2, 3), lims, strict=False)]


def test_s_curve_is_near_optimal():
    q0, q1 = np.zeros(2), np.array([1.5, 0.75])
    path = ta.SplineInterpolator(np.stack([q0, q1]), [0, 1])
    vlim, alim, jlim = np.ones(2), 2 * np.ones(2), 8 * np.ones(2)
    instance = algo.TOPPRA3(
        path,
        [
            constraint.JointVelocity(vlim),
            constraint.JointAcceleration(alim),
            constraint.JointJerk(jlim),
        ],
        ta.PlanOptions(gridpoints=np.linspace(0, 1, 201)),
    )
    traj = instance.compute_trajectory()
    optimal = s_curve_time(1.0, 1 / 1.5, 2 / 1.5, 8 / 1.5)
    assert traj is not None
    assert optimal * (1 - 1e-3) <= traj.duration <= optimal * 1.02
    assert max(max_ratios(traj, (vlim, alim, jlim))) <= 1 + 1e-3
    assert instance.problem_data.limits_satisfied


@pytest.mark.parametrize("seed", range(4))
def test_limits_on_random_paths(seed):
    rng = np.random.default_rng(seed)
    dof = 6
    path = ta.SplineInterpolator(rng.standard_normal((6, dof)), np.linspace(0, 1, 6), bc_type="clamped")
    vlim = rng.uniform(1, 2, dof)
    alim = rng.uniform(2, 6, dof)
    jlim = rng.uniform(10, 40, dof)
    pcs = [constraint.JointVelocity(vlim), constraint.JointAcceleration(alim)]
    # TOPP-RA on 100 intervals is a few percent slower than the time-optimal
    # second-order trajectory, which a fine grid approaches.
    second_order = algo.TOPPRA(path, pcs, ta.PlanOptions(gridpoints=np.linspace(0, 1, 10001))).compute_trajectory()
    assert second_order is not None
    t2 = second_order.duration
    instance = algo.TOPPRA3(path, pcs + [constraint.JointJerk(jlim)], ta.PlanOptions(gridpoints=np.linspace(0, 1, 101)))
    traj = instance.compute_trajectory()
    assert traj is not None and traj.validate()
    assert traj.duration >= t2
    assert max(max_ratios(traj, (vlim, alim, jlim))) <= 1 + 2e-3
    # Starts and stops at rest with zero acceleration and follows the path.
    for t, s in [(0.0, 0.0), (traj.duration, 1.0)]:
        np.testing.assert_allclose(traj(t, 1), 0, atol=1e-9)
        np.testing.assert_allclose(traj(t, 2), 0, atol=1e-9)
        np.testing.assert_allclose(traj(t), path(s), atol=1e-9)
    ts = np.linspace(0, traj.duration, 301)
    s, sd, _, _ = traj.eval_path_position(ts)
    np.testing.assert_allclose(traj(ts), path(s), atol=1e-12)
    assert np.all(sd >= -1e-9)


@pytest.mark.parametrize("seed", range(4))
def test_high_jerk_limits(seed):
    # The path acceleration of the output is a quadratic of time on each
    # interval: with large jerk limits, it used to peak far above the
    # acceleration limits between the gridpoints (and the limit enforcement
    # then slowed the trajectory down more as the jerk limits grew).
    rng = np.random.default_rng(seed)
    dof = 6
    path = ta.SplineInterpolator(rng.standard_normal((6, dof)), np.linspace(0, 1, 6), bc_type="clamped")
    vlim = rng.uniform(1, 2, dof)
    alim = rng.uniform(2, 6, dof)
    jlim = rng.uniform(10, 40, dof)
    pcs = [constraint.JointVelocity(vlim), constraint.JointAcceleration(alim)]
    second_order = algo.TOPPRA(path, pcs, ta.PlanOptions(gridpoints=np.linspace(0, 1, 10001))).compute_trajectory()
    assert second_order is not None
    t2 = second_order.duration
    durations = []
    for scale in (1, 10, 100, 1000):
        instance = algo.TOPPRA3(
            path, pcs + [constraint.JointJerk(scale * jlim)], ta.PlanOptions(gridpoints=np.linspace(0, 1, 101))
        )
        traj = instance.compute_trajectory()
        assert traj is not None
        assert max(max_ratios(traj, (vlim, alim, scale * jlim))) <= 1 + 2e-3
        durations.append(traj.duration)
    # Larger jerk limits never slow the trajectory down (up to the accuracy
    # of the sequential linear programming), and approach the second-order
    # time-optimal duration.
    assert all(b <= a * (1 + 2e-3) for a, b in zip(durations, durations[1:], strict=False))
    assert t2 <= durations[-1] <= 1.02 * t2


@pytest.mark.parametrize("load", [-1.0, -0.999, 0.999, 1.0])
def test_static_torque_near_limit_does_not_block_refinement(load):
    # The fourth joint stays still under a gravity load near (or exactly at)
    # its torque limit. Tightening the entire torque limit by 0.5% used to
    # make the interior subproblems infeasible and prevent the other joints'
    # velocity and acceleration overshoots from being corrected.
    waypoints = np.c_[np.random.default_rng(3).standard_normal((6, 3)), np.zeros(6)]
    path = ta.SplineInterpolator(waypoints, np.linspace(0, 1, 6), bc_type="clamped")

    def inverse_dynamics(q, qd, qdd):
        torque = 0.001 * qdd.copy()
        torque[-1] = load + qdd[-1]
        return torque

    limits = (np.full(4, 2.0), np.full(4, 5.0), np.full(4, 30.0))
    torque_limits = np.array([1000.0, 1000.0, 1000.0, 1.0])
    instance = algo.TOPPRA3(
        path,
        [
            constraint.JointVelocity(limits[0]),
            constraint.JointAcceleration(limits[1]),
            constraint.JointJerk(limits[2]),
            constraint.JointTorque(inverse_dynamics, torque_limits),
        ],
        ta.PlanOptions(gridpoints=np.linspace(0, 1, 101)),
    )
    traj = instance.compute_trajectory()
    assert traj is not None and instance.problem_data.limits_satisfied
    assert max(max_ratios(traj, limits)) <= 1 + 2e-3
    ts = np.linspace(0, traj.duration, 20001)
    q, qd, qdd, _ = traj.eval_derivatives(ts)
    torques = np.array([inverse_dynamics(*sample) for sample in zip(q, qd, qdd, strict=False)])
    assert np.max(np.abs(torques) / torque_limits) <= 1 + 1e-9


def test_options_and_data():
    path = ta.SplineInterpolator(np.random.default_rng(7).standard_normal((5, 3)), np.linspace(0, 1, 5))
    options = ta.TOPPRA3Options(max_iterations=5)
    instance = algo.TOPPRA3(
        path,
        [
            constraint.JointVelocity(np.ones(3)),
            constraint.JointAcceleration(3 * np.ones(3)),
            constraint.JointJerk(20 * np.ones(3)),
        ],
        ta.PlanOptions(
            gridpoints=np.linspace(0, 1, 51),
            toppra3=options,
            enforcement=ta.LimitEnforcementOptions(max_iterations=0),
            fast_mode=False,
        ),
    )
    traj = instance.compute_trajectory()
    data = instance.problem_data
    # The gridpoints include all breakpoints with nonzero q''' jump (a
    # not-a-knot spline is C3 at its first and last interior knots, 0.25 and
    # 0.75) and the 8 geometric halving levels on each end interval.
    for s in path.breakpoints:
        if s == path.breakpoints[0] or s == path.breakpoints[-1]:
            assert s in data.gridpoints
        elif np.max(np.abs(path(s + 1e-9, 3) - path(s - 1e-9, 3))) > 1e-6:
            assert np.any(np.isclose(data.gridpoints, s, atol=1e-12))
    assert 51 + 2 * 8 <= len(data.gridpoints) <= 53 + 2 * 8
    assert np.all(np.diff(data.gridpoints) > 0)
    assert data.path_accelerations.shape == data.gridpoints.shape
    assert isinstance(traj, ta.parameterizer.QuinticSpline)
    np.testing.assert_allclose(traj.path_accelerations, data.path_accelerations)


@pytest.mark.parametrize("intervals", [100, 200])
@pytest.mark.parametrize("jerk_limit", [150.0, 15000.0])
@pytest.mark.parametrize("deviation", [0.0, 0.01])
def test_realistic_trajectory_does_not_chatter_at_grid_knots(intervals, jerk_limit, deviation):
    # UR5e joint configurations from the robot example. Limit-only tests
    # miss chatter: alternating knot accelerations can satisfy every limit.
    waypoints = np.array(
        [
            [0.0, -1.57, 1.57, -1.57, -1.57, 0.0],
            [0.8, -1.2, 1.9, -2.2, -1.2, 0.5],
            [1.6, -0.9, 1.2, -1.9, -1.8, 1.0],
            [2.2, -1.5, 0.8, -0.9, -1.4, 1.5],
            [2.8, -2.0, 1.4, -1.0, -1.6, 2.0],
        ]
    )
    breaks = np.linspace(0, 1, len(waypoints))
    path = ta.SplineInterpolator(waypoints, breaks, bc_type="clamped")
    limits = (np.full(6, 2.0), np.full(6, 15.0), np.full(6, jerk_limit))
    pcs = [
        constraint.JointVelocity(limits[0]),
        constraint.JointAcceleration(limits[1]),
        constraint.JointJerk(limits[2]),
    ]
    grid = np.linspace(0, 1, intervals + 1)
    instance = algo.TOPPRA3(
        ta.smooth_path(path, deviation, grid) if deviation else path,
        pcs,
        ta.strict_plan_options(gridpoints=grid),
    )
    traj = instance.compute_trajectory()
    assert traj is not None and instance.problem_data.limits_satisfied
    assert max(max_ratios(traj, limits)) <= 1 + 2e-3
    times = traj.times
    # The artificial joint jerk jump is q' * delta(sddd). Known
    # geometric jumps delta(q''') * sd^3 are excluded, including those
    # at every gridpoint when a cubic smoothing correction is added.
    eps = 1e-7 * np.minimum(np.diff(times)[:-1], np.diff(times)[1:])
    jplus = traj.eval_path_position(times[1:-1] + eps)[3]
    jminus = traj.eval_path_position(times[1:-1] - eps)[3]
    ss = instance.problem_data.gridpoints[1:-1]
    jumps = instance.path(ss, 1) * (jplus - jminus)[:, None]
    jump_sum = np.abs(jumps / limits[2]).max(axis=1).sum()
    # The jerk of the regularized trajectory is nearly continuous: the sum
    # over all knots of its jumps is about one jerk limit.
    assert jump_sum < 1.5


@pytest.mark.parametrize("vmax", [1e-2, 1e-3])
@pytest.mark.parametrize("case", ["clamped", "natural", "not-a-knot", "reversal"])
def test_velocity_limit_far_below_the_other_limits(case, vmax):
    # Slow, precise motions: the acceleration and jerk limits let the robot
    # reach the velocity limit within a small fraction of a gridpoint
    # interval, and the output is the velocity-limited motion itself. The
    # velocity used to bulge between the gridpoints, by factors that only
    # the uniform slow-down fallback removed (up to 200 on these problems).
    if case == "reversal":
        # One joint going back and forth: the bound on the path velocity is
        # infinite where it reverses.
        waypoints = np.array([[0.0], [0.5], [-0.3], [0.4], [0.0]])
        path = ta.SplineInterpolator(waypoints, np.linspace(0, 1, 5), "clamped")
    else:
        waypoints = np.random.default_rng(5).uniform(-1, 1, (6, 3))
        path = ta.SplineInterpolator(waypoints, np.linspace(0, 1, 6), case)
    dof = path.dof
    limits = (np.full(dof, vmax), np.full(dof, 15.0), np.full(dof, 300.0))
    pcs = [
        constraint.JointVelocity(limits[0]),
        constraint.JointAcceleration(limits[1]),
        constraint.JointJerk(limits[2]),
    ]
    instance = algo.TOPPRA3(path, pcs, ta.strict_plan_options())
    traj = instance.compute_trajectory()
    data = instance.problem_data
    assert traj is not None and data.limits_satisfied
    assert data.time_scaling == 1
    assert max(max_ratios(traj, limits)) <= 1 + 2e-3
    # The path is never followed backward.
    sd = traj.eval_path_position(np.linspace(0, traj.duration, 20001))[1]
    assert sd.min() >= -1e-9 * sd.max()
    # Duration of the motion that follows the velocity limits exactly.
    ss = np.linspace(0, 1, 200001)
    lower = np.mean((np.abs(path(ss, 1)) / limits[0]).max(axis=1))
    assert lower * (1 - 1e-3) <= traj.duration <= 1.02 * lower


def test_slow_tool_speed_limit():
    # The same regime with a limit on the tool speed of a planar 2R arm.
    l1, l2 = 1.0, 0.7

    def tool_velocity(q, qd):
        s1, c1 = np.sin(q[0]), np.cos(q[0])
        s12, c12 = np.sin(q[0] + q[1]), np.cos(q[0] + q[1])
        jacobian = np.array([[-l1 * s1 - l2 * s12, -l2 * s12], [l1 * c1 + l2 * c12, l2 * c12]])
        return jacobian @ qd

    path = ta.SplineInterpolator(
        np.array([[0.2, 0.4], [1.0, 1.2], [1.8, 0.5], [2.6, 1.5]]), np.linspace(0, 1, 4), bc_type="clamped"
    )
    vmax = 2e-3  # 2 mm/s
    limits = (np.full(2, 3.0), np.full(2, 15.0), np.full(2, 300.0))
    pcs = [
        constraint.JointVelocity(limits[0]),
        constraint.JointAcceleration(limits[1]),
        constraint.JointJerk(limits[2]),
        constraint.ToolVelocityNorm(tool_velocity, vmax),
    ]
    instance = algo.TOPPRA3(path, pcs)
    traj = instance.compute_trajectory()
    data = instance.problem_data
    assert traj is not None and data.limits_satisfied
    assert data.time_scaling == 1
    ts = np.linspace(0, traj.duration, 20001)
    speed = np.array([np.linalg.norm(tool_velocity(q, qd)) for q, qd in zip(traj(ts), traj(ts, 1), strict=False)])
    assert speed.max() <= vmax * (1 + 2e-3)
    # At the limit except while starting and stopping: the duration is the
    # length of the tool path divided by the limit.
    ss = np.linspace(0, 1, 20001)
    length = np.mean([np.linalg.norm(tool_velocity(q, dq)) for q, dq in zip(path(ss), path(ss, 1), strict=False)])
    assert length / vmax * (1 - 1e-3) <= traj.duration <= 1.02 * length / vmax


def test_smoothing_within_a_deviation_tube():
    rng = np.random.default_rng(3)
    dof = 6
    path = ta.SplineInterpolator(rng.standard_normal((6, dof)), np.linspace(0, 1, 6), bc_type="clamped")
    vlim, alim, jlim = 2.0 * np.ones(dof), 5.0 * np.ones(dof), 30.0 * np.ones(dof)
    pcs = [
        constraint.JointVelocity(vlim),
        constraint.JointAcceleration(alim),
        constraint.JointJerk(jlim),
    ]
    durations = []
    for tol in (0.0, 0.1):
        grid = np.linspace(0, 1, 101)
        instance = algo.TOPPRA3(ta.smooth_path(path, tol, grid), pcs, ta.PlanOptions(gridpoints=grid))
        traj = instance.compute_trajectory()
        assert instance.problem_data.limits_satisfied
        assert max(max_ratios(traj, (vlim, alim, jlim))) <= 1 + 2e-3
        assert traj is not None
        durations.append(traj.duration)
        ts = np.linspace(0, traj.duration, 301)
        s = traj.eval_path_position(ts)[0]
        assert np.max(np.abs(traj(ts) - path(s))) <= tol + 1e-6
        np.testing.assert_allclose(traj(0.0), path(0.0), atol=1e-12)
        np.testing.assert_allclose(traj(traj.duration), path(1.0), atol=1e-12)
    assert durations[1] < 0.97 * durations[0]
    smooth = ta.smooth_path(path, np.full(dof, 0.05))
    ss = np.linspace(0, 1, 501)
    assert np.max(np.abs(smooth(ss) - path(ss))) <= 0.05 + 1e-6

    # Joint position bounds in PathSmoothingOptions keep smooth_path and
    # TOPPRA3 inside [lower_bound, upper_bound] everywhere.
    arch = ta.SplineInterpolator(
        np.array([[0.0], [0.85], [0.98], [0.98], [0.85], [0.0]]),
        np.linspace(0, 1, 6),
        bc_type=((1, [5.0]), (1, [-5.0])),
    )
    opts = ta.PathSmoothingOptions(lower_bound=[0.0], upper_bound=[1.0])
    bounded = ta.smooth_path(arch, np.array([0.4]), np.linspace(0, 1, 21), opts)
    qs = bounded(np.linspace(0, 1, 4001))
    assert qs.min() >= -1e-9 and qs.max() <= 1.0 + 1e-9
    opts.lower_bound = None
    assert opts.lower_bound is None
    opts.lower_bound = [0.0]
    grid = np.linspace(0, 1, 21)
    inst = algo.TOPPRA3(
        ta.smooth_path(arch, 0.4, grid, opts),
        [
            constraint.JointVelocity([2.0]),
            constraint.JointAcceleration([5.0]),
            constraint.JointJerk([30.0]),
        ],
        ta.PlanOptions(gridpoints=grid),
    )
    traj = inst.compute_trajectory()
    assert traj is not None and inst.problem_data.limits_satisfied
    q_traj = traj(np.linspace(0, traj.duration, 2001))
    assert q_traj.min() >= -1e-9 and q_traj.max() <= 1.0 + 1e-9


def test_target_duration(expect_invalid_input):
    rng = np.random.default_rng(5)
    path = ta.SplineInterpolator(rng.uniform(-1, 1, (6, 4)), np.linspace(0, 1, 6))
    lims = (1.5 * np.ones(4), 6 * np.ones(4), 60 * np.ones(4))
    cs = [
        constraint.JointVelocity(lims[0]),
        constraint.JointAcceleration(lims[1]),
        constraint.JointJerk(lims[2]),
    ]
    instance = algo.TOPPRA3(path, cs)
    fast = instance.compute_trajectory()
    assert fast is not None
    T = fast.duration
    assert instance.problem_data.minimum_duration == pytest.approx(T, rel=1e-12)

    # Two devices that must arrive together: both take the duration of the slower.
    slower = algo.TOPPRA3(path, cs, ta.PlanOptions(duration=1.5 * T))
    slow = slower.compute_trajectory()
    pd = slower.problem_data
    assert pd.status == ta.ReturnCode.OK
    assert slow is not None
    assert slow.duration == pytest.approx(1.5 * T, rel=1e-9)
    assert pd.minimum_duration == pytest.approx(T, rel=1e-9)
    assert pd.limits_satisfied and pd.time_scaling == 1
    ts = np.linspace(0, T, 50)
    np.testing.assert_allclose(slow(1.5 * ts), fast(ts), atol=1e-8)
    rv, ra, rj = max_ratios(slow, lims)
    assert rv <= 1.001 / 1.5 and ra <= 1.001 / 1.5**2 and rj <= 1.001 / 1.5**3

    # Shorter than the limits allow: no trajectory, and the duration they allow.
    hurried = algo.TOPPRA3(path, cs, ta.PlanOptions(duration=0.5 * T))
    assert hurried.compute_trajectory() is None
    pd = hurried.problem_data
    assert pd.status == ta.ReturnCode.ERR_TARGET_DURATION
    assert pd.minimum_duration == pytest.approx(T, rel=1e-9)
    assert "shorter" in hurried.problem_data.message

    for invalid in (-1.0, float("nan")):
        expect_invalid_input(algo.TOPPRA3(path, cs, ta.PlanOptions(duration=invalid)), "target duration")

    # The second-order algorithm, through compute_parameterization.
    optimal = algo.TOPPRA(path, cs[:2]).compute_trajectory()
    assert optimal is not None
    T2 = optimal.duration
    second = algo.TOPPRA(path, cs[:2], ta.PlanOptions(duration=3 * T2))
    data2 = second.compute_parameterization()
    assert data2.status == ta.ReturnCode.OK
    stretched = second.compute_trajectory()
    assert stretched is not None
    assert stretched.duration == pytest.approx(3 * T2, rel=1e-9)


@pytest.mark.parametrize("dt", [0.001, 0.004])
def test_cycle_time_quantization(dt, expect_invalid_input):
    rng = np.random.default_rng(13)
    path = ta.SplineInterpolator(rng.uniform(-1, 1, (6, 4)), np.linspace(0, 1, 6))
    lims = (1.5 * np.ones(4), 6 * np.ones(4), 60 * np.ones(4))
    cs = [
        constraint.JointVelocity(lims[0]),
        constraint.JointAcceleration(lims[1]),
        constraint.JointJerk(lims[2]),
    ]

    base = algo.TOPPRA3(path, cs)
    assert base.options.cycle_time == 0.0
    optimal = base.compute_trajectory()
    assert optimal is not None
    T_opt = optimal.duration

    quant = algo.TOPPRA3(path, cs, ta.PlanOptions(cycle_time=dt))
    assert quant.options.cycle_time == pytest.approx(dt)
    traj = quant.compute_trajectory()
    pd = quant.problem_data
    assert traj is not None and pd.limits_satisfied and pd.time_scaling == 1
    assert pd.minimum_duration == pytest.approx(T_opt, rel=1e-9)
    steps = traj.duration / dt
    assert steps == pytest.approx(round(steps), abs=1e-9)
    assert traj.duration >= T_opt * (1 - 1e-12)
    assert max(max_ratios(traj, lims)) <= 1 + 2e-3

    times, q, qd, qdd, qddd = traj.sample_at_cycle(dt)
    K = int(round(steps))
    assert len(times) == K + 1
    np.testing.assert_allclose(times, np.arange(K + 1) * dt, atol=1e-12)
    np.testing.assert_allclose(q[-1], path(1.0), atol=1e-12)
    np.testing.assert_allclose(qd[-1], 0.0, atol=1e-9)
    np.testing.assert_allclose(qdd[-1], 0.0, atol=1e-9)
    assert qddd.shape == (K + 1, 4)

    # Target duration shorter than optimal still fails with ERR_TARGET_DURATION.
    hurried = algo.TOPPRA3(path, cs, ta.PlanOptions(cycle_time=dt, duration=0.5 * T_opt))
    assert hurried.compute_trajectory() is None
    assert hurried.problem_data.status == ta.ReturnCode.ERR_TARGET_DURATION

    # Unaligned target duration snaps up to the next integer multiple of dt.
    k_base = int(np.ceil(1.5 * T_opt / dt))
    snapped = algo.TOPPRA3(path, cs, ta.PlanOptions(cycle_time=dt, duration=(k_base + 0.3) * dt)).compute_trajectory()
    assert snapped is not None
    assert snapped.duration == pytest.approx((k_base + 1) * dt, abs=1e-9)

    # TOPPRA also supports cycle_time.
    second = algo.TOPPRA(path, cs[:2], ta.PlanOptions(cycle_time=dt))
    traj2 = second.compute_trajectory()
    assert traj2 is not None and second.problem_data.limits_satisfied
    assert traj2.duration / dt == pytest.approx(round(traj2.duration / dt), abs=1e-9)

    for invalid in (-0.001, float("nan"), float("inf")):
        expect_invalid_input(algo.TOPPRA3(path, cs, ta.PlanOptions(cycle_time=invalid)), "cycle time")


def test_scalar_tolerance_in_smooth_path():
    rng = np.random.default_rng(11)
    path = ta.SplineInterpolator(rng.uniform(-1, 1, (5, 3)), np.linspace(0, 1, 5), bc_type="clamped")
    ss = np.linspace(0, 1, 51)
    from_vec = ta.smooth_path(path, np.full(3, 0.05))
    for tol in (0.05, np.float64(0.05)):
        from_scalar = ta.smooth_path(path, tol)
        np.testing.assert_allclose(from_scalar(ss), from_vec(ss), atol=1e-12)
    blended_vec = ta.PiecewisePolyPath.blended_waypoints([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], np.array([0.05, 0.05]))
    blended_scalar = ta.PiecewisePolyPath.blended_waypoints([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], 0.05)
    np.testing.assert_allclose(blended_scalar.waypoint_positions, blended_vec.waypoint_positions, atol=1e-12)
    assert blended_scalar.length == pytest.approx(blended_vec.length)


def test_straight_path_with_a_short_final_step():
    path = ta.SplineInterpolator([0.0, 1.0, 2.0, 2.001])
    limits = [constraint.JointVelocity([1]), constraint.JointAcceleration([2]), constraint.JointJerk([10])]
    result = ta.plan(path, limits)
    assert result.data.limits_satisfied
    np.testing.assert_allclose(result.trajectory(result.trajectory.duration), [2.001])
