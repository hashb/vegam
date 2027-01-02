"""Public constraint interfaces and independent checks of position-dependent limits."""

import math

import numpy as np
import pytest

import vegam
from vegam import constraint as c


def last_derivative(*args):
    return args[-1]


def torque_rate(limit, **kwargs):
    return c.JointTorqueRate.from_inverse_dynamics_dot(last_derivative, limit, **kwargs)


@pytest.mark.parametrize(
    "make,size_kw",
    [
        (c.JointVelocity, "dof"),
        (c.JointAcceleration, "dof"),
        (c.JointJerk, "dof"),
        (lambda bound, **kw: c.JointTorque(last_derivative, bound, **kw), "dof"),
        (torque_rate, "dof"),
        (lambda bound, **kw: c.ToolVelocity(last_derivative, bound, **kw), "count"),
        (lambda bound, **kw: c.ToolAcceleration(last_derivative, bound, **kw), "count"),
        (lambda bound, **kw: c.ToolJerk(last_derivative, bound, **kw), "count"),
    ],
)
def test_component_limits_share_callback_and_scale_forms(make, size_kw):
    lo, hi = np.array([-2.0, -6.0]), np.array([4.0, 3.0])

    def scale(s):
        return 0.5 if 2.4 <= s <= 2.6 else 1.0

    def bounds(s):
        return lo * scale(s), hi * scale(s)

    for limit in [make(bounds, **{size_kw: 2}), make(np.column_stack([lo, hi]), scale=scale)]:
        assert limit.is_position_dependent
        assert limit.lower is None and limit.upper is None
        for s in (2.2, 2.5):
            np.testing.assert_allclose(limit.limits_at(s), [lo * scale(s), hi * scale(s)])
        with pytest.raises(AttributeError):
            limit.limit_breakpoints = [2.4, 2.6]
    with pytest.raises(ValueError, match="scale"):
        make(bounds, **{size_kw: 2}, scale=scale)
    # Missing size keyword gives a clean, constraint-appropriate error message.
    with pytest.raises(ValueError, match=size_kw):
        make(bounds)


@pytest.mark.parametrize(
    "make",
    [
        lambda cap, **kw: c.ToolVelocityNorm(last_derivative, cap, **kw),
        lambda cap, **kw: c.ToolAccelerationNorm(last_derivative, cap, **kw),
        lambda cap, **kw: c.ToolJerkNorm(last_derivative, cap, **kw),
    ],
)
def test_scalar_limits_share_callback_and_scale_forms(make):
    def scale(s):
        return 0.25 if 2.4 <= s <= 2.6 else 1.0

    def cap(s):
        return 4 * scale(s)

    for limit in (make(cap), make(4, scale=scale)):
        assert limit.is_position_dependent
        assert limit.limit is None
        assert limit.limit_at(2.1) == 4
        assert limit.limit_at(2.5) == 1
    fixed = make(4)
    assert not fixed.is_position_dependent and fixed.limit == 4.0
    assert make(lambda s: 2 * s).limit_at(2.5) == 5
    with pytest.raises(ValueError, match="scale"):
        make(cap, scale=scale)
    # Infinite nominal limit stays infinite even when scale(s) == 0 (never inf * 0 -> NaN).
    inf_limit = make(np.inf, scale=lambda s: 0.0)
    assert math.isinf(inf_limit.limit_at(0.5)) and inf_limit.limit_at(0.5) > 0
    # Negative or NaN nominal limits are rejected eagerly even when scale= is passed.
    for bad_nominal in (-1.0, np.nan):
        with pytest.raises(ValueError):
            make(bad_nominal, scale=lambda s: -1.0)
    # Negative or non-finite scale factors are rejected on evaluation.
    for bad_scale in (-0.5, np.nan, np.inf):
        lim = make(4.0, scale=lambda s, f=bad_scale: f)
        with pytest.raises(ValueError):
            lim.limit_at(0.5)


@pytest.mark.parametrize("make,order", [(c.ToolVelocity, 1), (c.ToolAcceleration, 2), (c.ToolJerk, 3)])
def test_signed_tool_bounds_follow_selected_axis_order(make, order):
    limit = make(last_derivative, lambda s: [[-s, 2 * s], [-4 * s, s]], axes="z x")
    derivatives = [np.zeros(3) for _ in range(4)]
    derivatives[order] = np.array([2.0, 1000.0, -4.0])
    np.testing.assert_allclose(limit.limit_ratios(2.0, *derivatives), [2.0, 1.0])


@pytest.mark.parametrize(
    "make,order,nominal",
    [
        (lambda f: c.JointAcceleration(lambda s: [f(s)], dof=1), 2, 1.5),
        (lambda f: c.JointAcceleration([1.5], scale=lambda s: f(s) / 1.5), 2, 1.5),
        (lambda f: c.ToolVelocity(last_derivative, lambda s: [f(s)], axes="x"), 1, 0.5),
        (lambda f: c.ToolAcceleration(last_derivative, lambda s: [f(s)], axes="x"), 2, 1.5),
        (lambda f: c.ToolJerk(last_derivative, lambda s: [f(s)], axes="x"), 3, 8),
        (lambda f: c.ToolJerkNorm(last_derivative, f), 3, 8),
        (lambda f: torque_rate(lambda s: [f(s)], dof=1), 3, 8),
        (lambda f: c.JointTorqueRate.from_inverse_dynamics(last_derivative, lambda s: [f(s)], dof=1), 3, 8),
    ],
)
def test_planned_trajectory_respects_varying_limits(make, order, nominal):
    # q(s) = s makes measured joint position an independent witness of path progress.
    path = vegam.SplineInterpolator([[2.0], [3.0]], [2, 3])
    cap = lambda s: nominal * (s - 1)
    limit = make(cap)
    limits = [c.JointVelocity([3.0]), c.JointAcceleration([6.0]), limit]
    result = vegam.plan(path, limits, options=vegam.fast_plan_options(intervals=24))
    assert result.ok, result.data.message
    traj = result.trajectory
    ts = np.linspace(0, traj.duration, 4001)
    s = traj(ts, 0)[:, 0]
    ratio = np.abs(traj(ts, order)[:, 0]) / cap(s)
    assert 0.98 < ratio.max() < 1.002
    # A fixed global minimum would make the fast part of the trajectory unreachable.
    assert np.abs(traj(ts, order)[:, 0]).max() > 1.1 * nominal


@pytest.mark.parametrize(
    "make",
    [
        lambda cap: c.JointAcceleration(lambda s: [cap(s)], dof=1),
        lambda cap: c.JointAcceleration([1.5], scale=lambda s: cap(s) / 1.5),
    ],
)
def test_toppra3_varying_joint_acceleration_matches_tool_acceleration(make):
    # q(s) = s over [2, 3]: loosening limit cap(s) = 1.5 * (s - 1) should not be
    # throttled to cap(2) at interior samples under TOPPRA3.
    path = vegam.SplineInterpolator([[2.0], [3.0]], [2, 3])
    cap = lambda s: 1.5 * (s - 1)
    common = [c.JointVelocity([3.0]), c.JointJerk([50.0])]
    joint_res = vegam.plan(path, [*common, make(cap)], options=vegam.fast_plan_options(intervals=24))
    tool_lim = c.ToolAcceleration(last_derivative, lambda s: [cap(s)], axes="x")
    tool_res = vegam.plan(path, [*common, tool_lim], options=vegam.fast_plan_options(intervals=24))
    assert joint_res.ok and tool_res.ok
    assert joint_res.trajectory.duration == pytest.approx(tool_res.trajectory.duration, rel=1e-3)

    # Tightening limit without limit enforcement must still be respected at interior samples
    # (before the fix, interior points used the s=0 limit and reached ~4x overshoot).
    cap_tight = lambda s: 4.0 - 1.8 * s
    path2 = vegam.SplineInterpolator([[0.0], [2.0]], [0, 2])
    alg = vegam.algorithm.TOPPRA3(
        path2,
        [c.JointVelocity([10.0]), make(cap_tight), c.JointJerk([50.0])],
        vegam.PlanOptions(
            gridpoints=np.linspace(0, 2, 11),
            enforcement=vegam.LimitEnforcementOptions(max_iterations=0, grid_refinements=0, uniform_slowdown=False),
        ),
    )
    traj = alg.compute_trajectory()
    assert traj is not None
    ts = np.linspace(0, traj.duration, 2001)
    s = traj(ts, 0)[:, 0]
    ratio = np.abs(traj(ts, 2)[:, 0]) / cap_tight(s)
    assert ratio.max() < 1.05


def test_invalid_varying_bounds_are_rejected_at_the_position_where_they_occur():
    path = vegam.SplineInterpolator([[2.0], [3.0]], [2, 3])
    for invalid in (
        lambda s: [1.0] if s < 2.5 else [1.0, 2.0],
        lambda s: [[-1.0, 1.0]] if s < 2.5 else [[2.0, 1.0]],
        lambda s: [1.0] if s < 2.5 else [-1.0],
    ):
        jerk = c.ToolJerk(last_derivative, invalid, axes="x")
        result = vegam.plan(path, [c.JointVelocity([1.0]), jerk], options=vegam.fast_plan_options(intervals=12))
        assert result.status == vegam.ReturnCode.ERR_INVALID_INPUT
    for cls in (c.JointVelocity, c.JointAcceleration, c.JointJerk):
        with pytest.raises(ValueError):
            cls([-1.0, 2.0])
        with pytest.raises(ValueError):
            cls([np.nan, 2.0])
    norm = c.ToolJerkNorm(last_derivative, lambda s: np.nan)
    with pytest.raises(ValueError):
        norm.limit_at(2.5)


def test_scale_accepts_points_tuple_and_pairs():
    pos = np.array([0.0, 0.2, 0.3, 0.7, 0.7, 1.0])
    fac = np.array([0.3, 0.3, 1.0, 1.0, 0.5, 0.5])
    pairs = np.column_stack([pos, fac])
    expected = {0.0: 0.3, 0.25: 0.65, 0.5: 1.0, 0.7: 0.5, 1.2: 0.5}

    for scale_spec in ((pos, fac), pairs, list(zip(pos.tolist(), fac.tolist(), strict=True))):
        vel = c.JointVelocity([2.0, 4.0], scale=scale_spec)
        acc = c.JointAcceleration([5.0, 10.0], scale=scale_spec)
        tn = c.ToolVelocityNorm(last_derivative, 4.0, scale=scale_spec)
        assert vel.is_position_dependent and acc.is_position_dependent and tn.is_position_dependent
        for s, f in expected.items():
            np.testing.assert_allclose(vel.limits_at(s)[1], [2.0 * f, 4.0 * f])
            np.testing.assert_allclose(acc.limits_at(s)[1], [5.0 * f, 10.0 * f])
            assert tn.limit_at(s) == pytest.approx(4.0 * f)

    path = vegam.SplineInterpolator([[0.0, 0.0], [1.0, -0.5], [2.0, 0.5]], [0.0, 0.5, 1.0])
    fn = lambda s: float(np.interp(s, [0.0, 0.2, 0.3, 0.8, 1.0], [0.3, 0.3, 1.0, 1.0, 0.3]))
    pts = ([0.0, 0.2, 0.3, 0.8, 1.0], [0.3, 0.3, 1.0, 1.0, 0.3])
    r_fn = vegam.plan(
        path,
        [c.JointVelocity([2.0, 2.0], scale=fn), c.JointAcceleration([6.0, 6.0], scale=fn)],
        options=vegam.fast_plan_options(intervals=40),
    )
    r_pts = vegam.plan(
        path,
        [c.JointVelocity([2.0, 2.0], scale=pts), c.JointAcceleration([6.0, 6.0], scale=pts)],
        options=vegam.fast_plan_options(intervals=40),
    )
    assert r_fn.ok and r_pts.ok
    assert r_pts.trajectory.duration == pytest.approx(r_fn.trajectory.duration, rel=1e-9)

    # NumPy callable without explicit float() cast produces identical result to scalar callable.
    vec_fn = lambda s: np.interp(s, pts[0], pts[1])
    r_vec = vegam.plan(
        path,
        [c.JointVelocity([2.0, 2.0], scale=vec_fn), c.JointAcceleration([6.0, 6.0], scale=vec_fn)],
        options=vegam.fast_plan_options(intervals=40),
    )
    assert r_vec.ok
    assert r_vec.trajectory.duration == pytest.approx(r_fn.trajectory.duration, rel=1e-9)

    # Invalid point specs raise ValueError.
    for bad in (123, [1.0, 2.0], ([0.0, 1.0], [1.0]), ([1.0, 0.0], [1.0, 1.0]), ([0.0, 1.0], [1.0, -0.1])):
        with pytest.raises(ValueError):
            c.JointVelocity([1.0], scale=bad)


def test_scale_scalar_callable_edge_cases():
    path = vegam.SplineInterpolator([[0.0, 0.0], [1.0, 2.0], [2.0, 0.0]], [0.0, 0.5, 1.0])
    acc = c.JointAcceleration([2.0, 2.0])

    def assert_float(s: float) -> float:
        assert isinstance(s, float)
        return 0.5 if s < 0.5 else 1.0

    def uses_float_method(s: float) -> float:
        return 0.5 if s.is_integer() else 1.0

    def in_place_branch(s: float) -> float:
        s -= 0.5
        return 0.5 if s < 0.0 else 1.0

    def in_place_alias(s: float) -> float:
        orig = s
        s -= 0.5
        return 0.5 + 0.5 * (orig - s)

    ref_branch = vegam.plan(path, [c.JointVelocity([1.0, 1.0], scale=lambda s: 0.5 if s < 0.5 else 1.0), acc])
    ref_is_int = vegam.plan(
        path, [c.JointVelocity([1.0, 1.0], scale=lambda s: 0.5 if float(s) in (0.0, 1.0) else 1.0), acc]
    )
    ref_alias = vegam.plan(path, [c.JointVelocity([1.0, 1.0], scale=lambda s: 0.75), acc])
    assert ref_branch.ok and ref_is_int.ok and ref_alias.ok

    for fn, ref in (
        (assert_float, ref_branch),
        (uses_float_method, ref_is_int),
        (in_place_branch, ref_branch),
        (in_place_alias, ref_alias),
    ):
        res = vegam.plan(path, [c.JointVelocity([1.0, 1.0], scale=fn), acc])
        assert res.ok
        assert res.trajectory.duration == pytest.approx(ref.trajectory.duration, rel=1e-9)

    # Genuine runtime errors in scalar scale callbacks must still fail planning.
    def always_fails(s: float) -> float:
        raise RuntimeError(f"bad s={s}")

    bad_res = vegam.plan(path, [c.JointVelocity([1.0, 1.0], scale=always_fails), acc])
    assert not bad_res.ok

    # NaN path position on scale points raises ValueError instead of crashing.
    vel_pts = c.JointVelocity([2.0, 2.0], scale=([0.0, 1.0], [0.5, 1.0]))
    with pytest.raises(ValueError):
        vel_pts.limits_at(float("nan"))
    with pytest.raises(ValueError):
        vel_pts.limit_ratios(s=np.array([0.5, np.nan]), qd=np.ones((2, 2)))

    # Ambiguous 2-tuple of 2-tuples is rejected instead of silently misread.
    with pytest.raises(ValueError):
        c.JointVelocity([2.0], scale=((0.0, 0.5), (1.0, 1.0)))

    # Scalar callbacks that combine a ramp in s with a reduction over vectorized path(s)
    # must always receive scalar floats, not an ndarray probe.
    rng = np.random.default_rng(3)
    path6 = vegam.SplineInterpolator(np.cumsum(rng.uniform(-0.8, 0.8, (8, 6)), axis=0))
    slow_pose = path6(0.45)
    vlim6 = np.full(6, 3.0)

    def ramp_with_pose_zone(s: float) -> float:
        ramp = float(np.clip(0.2 + 4.0 * s, 0.0, 1.0))
        near = np.linalg.norm(path6(s) - slow_pose) < 0.5
        return ramp * (0.2 if near else 1.0)

    res_zone = vegam.plan(
        path6,
        [c.JointVelocity(vlim6, scale=ramp_with_pose_zone), c.JointAcceleration(np.full(6, 10.0))],
    )
    assert res_zone.ok
    t_dense = np.linspace(0.0, res_zone.trajectory.duration, 2001)
    s_dense = res_zone.trajectory.eval_path_position(t_dense)[0]
    qd_dense = res_zone.trajectory.eval_derivatives(t_dense)[1]
    true_ratio = max(
        float(np.max(np.abs(v) / (ramp_with_pose_zone(float(x)) * vlim6)))
        for x, v in zip(s_dense, qd_dense, strict=True)
    )
    assert true_ratio <= 1.005

    # np.vectorize without explicit otypes must still see scalar floats instead of inferring int dtype.
    vec_step = np.vectorize(lambda s: 0.3 if 0.4 < s < 0.6 else 1)
    ref_step = vegam.plan(
        path,
        [c.JointVelocity([1.0, 1.0], scale=lambda s: 0.3 if 0.4 < s < 0.6 else 1.0), acc],
    )
    res_step = vegam.plan(path, [c.JointVelocity([1.0, 1.0], scale=vec_step), acc])
    assert ref_step.ok and res_step.ok
    assert res_step.trajectory.duration == pytest.approx(ref_step.trajectory.duration, rel=1e-9)
