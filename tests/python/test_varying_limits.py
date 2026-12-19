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
    result = vegam.plan(path, limits, intervals=24)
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
    joint_res = vegam.plan(path, [*common, make(cap)], intervals=24)
    tool_lim = c.ToolAcceleration(last_derivative, lambda s: [cap(s)], axes="x")
    tool_res = vegam.plan(path, [*common, tool_lim], intervals=24)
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
        result = vegam.plan(path, [c.JointVelocity([1.0]), jerk], intervals=12)
        assert result.status == vegam.ReturnCode.ERR_INVALID_INPUT
    for cls in (c.JointVelocity, c.JointAcceleration, c.JointJerk):
        with pytest.raises(ValueError):
            cls([-1.0, 2.0])
        with pytest.raises(ValueError):
            cls([np.nan, 2.0])
    norm = c.ToolJerkNorm(last_derivative, lambda s: np.nan)
    with pytest.raises(ValueError):
        norm.limit_at(2.5)
