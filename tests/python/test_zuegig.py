"""Tests for vegam.plan_waypoints and parameterizer.CubicSpline."""

import pickle
from typing import Any

import numpy as np
import pytest

import vegam
from vegam import PlanResult, ZuegigOptions, constraint, plan_waypoints


def _distance_to_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    len2 = float(np.dot(ab, ab))
    if not (len2 > 0.0):
        return float(np.linalg.norm(p - a))
    u = float(np.clip(np.dot(p - a, ab) / len2, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + u * ab)))


def _limits(v, a, j):
    return [
        constraint.JointVelocity(v),
        constraint.JointAcceleration(a),
        constraint.JointJerk(j),
    ]


def test_plan_waypoints_exact_interpolation_and_cubic_spline():
    waypoints = np.array(
        [
            [0.0, 0.0, 2.0],
            [0.15, -0.1, 2.0],
            [1.2, 0.5, 2.0],
            [0.8, -0.4, 2.0],
            [-0.1, 0.0, 2.0],
        ]
    )
    v = np.array([2.0, 1.0, 3.0])
    a = np.array([4.0, 8.0, 5.0])
    j = np.array([40.0, 35.0, 50.0])

    result = plan_waypoints(waypoints, _limits(v, a, j))
    assert isinstance(result, PlanResult)
    assert result.ok and bool(result)
    assert result.status == vegam.ReturnCode.OK
    assert isinstance(result.trajectory, vegam.parameterizer.CubicSpline)
    assert result.data.limits_satisfied
    assert not result.data.stationary

    traj = result.trajectory
    times = traj.waypoint_times
    assert times.shape == (len(waypoints),)
    assert times[0] == 0.0
    assert times[-1] == pytest.approx(traj.duration, rel=1e-12)
    np.testing.assert_allclose(traj.eval(times), waypoints, atol=1e-8)

    _, _, qd, qdd, qddd = traj.sample_at_cycle(0.002)
    assert np.max(np.abs(qd) / v) <= 1.0 + 1e-6
    assert np.max(np.abs(qdd) / a) <= 1.0 + 1e-6
    assert np.max(np.abs(qddd) / j) <= 1.0 + 1e-6
    assert np.linalg.norm(traj.evald(0.0)) < 1e-8
    assert np.linalg.norm(traj.evald(traj.duration)) < 1e-8

    restored = pickle.loads(pickle.dumps(traj))
    assert isinstance(restored, vegam.parameterizer.CubicSpline)
    assert restored.duration == pytest.approx(traj.duration)
    np.testing.assert_allclose(restored.waypoint_times, times, atol=1e-12)


def test_waypoint_options_and_duration_and_cycle_time():
    opts = ZuegigOptions()
    assert opts == ZuegigOptions()
    assert not (opts != ZuegigOptions())
    opts.max_path_deviation = 0.05
    assert opts != ZuegigOptions()
    assert "max_path_deviation=0.05" in repr(opts)

    corner = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
    sym = _limits([2.0, 2.0], [5.0, 5.0], [40.0, 40.0])

    base_opts = ZuegigOptions(lower_bound=[-0.05, -0.05], upper_bound=[1.05, 1.05], max_path_deviation=0.05)
    bounded = plan_waypoints(corner, sym, options=base_opts)
    assert bounded.ok, bounded.data.message
    min_dur = bounded.trajectory.duration
    assert bounded.data.minimum_duration == pytest.approx(min_dur)

    _, q_b, _, _, _ = bounded.trajectory.sample_at_cycle(0.002)
    assert np.all(q_b >= -0.05 - 1e-5) and np.all(q_b <= 1.05 + 1e-5)
    for pt in q_b:
        dist = min(
            _distance_to_segment(pt, corner[0], corner[1]),
            _distance_to_segment(pt, corner[1], corner[2]),
        )
        assert dist <= 0.05 + 1e-5

    target = min_dur * 1.5
    timed_opts = ZuegigOptions(base_opts)
    timed_opts.duration, timed_opts.cycle_time = target, 0.004
    timed = plan_waypoints(corner, sym, options=timed_opts)
    assert timed.ok, timed.data.message
    assert timed.trajectory.duration >= target - 1e-12
    assert timed.trajectory.duration < target + 0.004 + 1e-12
    ticks = timed.trajectory.duration / 0.004
    assert ticks == pytest.approx(round(ticks), abs=1e-9)

    short = plan_waypoints(corner, sym, options=ZuegigOptions(duration=min_dur * 0.25))
    assert not short.ok
    assert short.status == vegam.ReturnCode.ERR_TARGET_DURATION
    assert short.trajectory is None
    assert isinstance(short.best_attempt, vegam.parameterizer.CubicSpline)
    assert short.best_attempt.duration == pytest.approx(short.data.minimum_duration)

    base_opts.lower_bound = None
    assert base_opts.lower_bound is None


def test_asymmetric_intersection_duplicates_and_plan_waypoint_times():
    poses = np.array([[0.0, 0.0], [1.2, -0.5], [0.2, 0.8], [1.0, 0.0]])
    v_lo1, v_hi1 = np.array([-1.0, -2.5]), np.array([2.5, 1.2])
    v_lo2, v_hi2 = np.array([-2.0, -0.8]), np.array([2.0, 2.0])
    a_lo, a_hi = np.array([-3.0, -6.0]), np.array([6.0, 3.0])
    j = np.array([35.0, 40.0])
    limits = [
        constraint.JointVelocity(np.column_stack([v_lo1, v_hi1])),
        constraint.JointVelocity(np.column_stack([v_lo2, v_hi2])),
        constraint.JointAcceleration(np.column_stack([a_lo, a_hi])),
        constraint.JointJerk(j),
    ]
    res = plan_waypoints(poses, limits)
    assert res.ok, res.data.message
    v_min, v_max = np.maximum(v_lo1, v_lo2), np.minimum(v_hi1, v_hi2)
    _, _, qd, qdd, qddd = res.trajectory.sample_at_cycle(0.002)
    assert np.all(qd >= v_min * (1.0 + 1e-5)) and np.all(qd <= v_max * (1.0 + 1e-5))
    assert np.all(qdd >= a_lo * (1.0 + 1e-5)) and np.all(qdd <= a_hi * (1.0 + 1e-5))
    assert np.all(np.abs(qddd) <= j * (1.0 + 1e-5))

    dup_poses = np.array([[0.0, 0.0], [0.5, 0.2], [0.50001, 0.19999], [1.0, 0.0]])
    dup = plan_waypoints(
        dup_poses, _limits([2.0, 2.0], [5.0, 5.0], [40.0, 40.0]), options=ZuegigOptions(duplicate_tolerance=1e-4)
    )
    assert dup.ok and dup.trajectory.waypoint_times[1] == dup.trajectory.waypoint_times[2]

    stat = plan_waypoints([[0.5, 0.5], [0.5, 0.5]], _limits([2.0, 2.0], [5.0, 5.0], [40.0, 40.0]))
    assert stat.ok and stat.data.stationary
    assert isinstance(stat.trajectory, vegam.parameterizer.Stationary)
    assert stat.trajectory.duration == 0.0
    np.testing.assert_array_equal(stat.trajectory.waypoint_times, [0.0, 0.0])

    spline = vegam.SplineInterpolator(poses, bc_type="clamped")
    planned = vegam.plan(spline, _limits([2.0, 2.0], [5.0, 5.0], [30.0, 30.0]))
    assert planned.ok, planned.data.message
    np.testing.assert_allclose(planned.trajectory.eval(planned.trajectory.waypoint_times), poses, atol=1e-8)


def test_plan_waypoints_stepped_and_varying_limits():
    segs = 9
    t = np.linspace(0.0, 1.0, segs + 1)
    poses = np.column_stack([1.2 * t, 0.4 * np.sin(np.pi * t), -0.6 * t])
    v, a, j = np.full(3, 2.5), np.full(3, 10.0), np.full(3, 80.0)
    step = ([0.0, 1.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0, 1.0], [0.3, 0.3, 1.0, 1.0, 0.3, 0.3])
    stepped = [
        constraint.JointVelocity(v, scale=step),
        constraint.JointAcceleration(a, scale=step),
        constraint.JointJerk(j, scale=step),
    ]
    res_step = plan_waypoints(poses, stepped)
    res_full = plan_waypoints(poses, _limits(v, a, j))
    res_slow = plan_waypoints(poses, _limits(0.3 * v, 0.3 * a, 0.3 * j))
    assert res_step.ok, res_step.data.message
    assert res_full.ok and res_slow.ok
    assert res_full.trajectory.duration < res_step.trajectory.duration < res_slow.trajectory.duration

    wp_t = res_step.trajectory.waypoint_times
    np.testing.assert_allclose(res_step.trajectory.eval(wp_t), poses, atol=1e-8)
    ts = np.linspace(0.0, res_step.trajectory.duration, 1001)
    _, qd, qdd, qddd = res_step.trajectory.eval_derivatives(ts)
    seg_idx = np.clip(np.searchsorted(wp_t[:-1], ts, side="right") - 1, 0, segs - 1)
    scales = np.where((seg_idx >= 3) & (seg_idx < 6), 1.0, 0.3)[:, None]
    assert np.max(np.abs(qd) / (scales * v)) <= 1.0001
    assert np.max(np.abs(qdd) / (scales * a)) <= 1.0001
    assert np.max(np.abs(qddd) / (scales * j)) <= 1.0001

    def ramp(s):
        return 0.5 + 0.5 * s

    smooth = [
        constraint.JointVelocity(v, scale=ramp),
        constraint.JointAcceleration(a, scale=ramp),
        constraint.JointJerk(j, scale=ramp),
    ]
    res_smooth = plan_waypoints(poses, smooth)
    assert res_smooth.ok, res_smooth.data.message
    assert res_smooth.data.limits_satisfied
    assert res_smooth.data.max_limit_ratio is not None

    # Narrow dip strictly between zuegig's 9 sample fractions (0.375 and 0.5) is reported.
    with pytest.warns(RuntimeWarning, match="max_limit_ratio"):
        dip = plan_waypoints(
            [[0.0, 0.0], [2.0, 2.0]],
            [
                constraint.JointVelocity([2.0, 2.0], scale=lambda s: 0.1 if 0.45 <= s <= 0.48 else 1.0),
                constraint.JointAcceleration([5.0, 5.0]),
                constraint.JointJerk([40.0, 40.0]),
            ],
        )
    assert dip.ok
    assert not dip.data.limits_satisfied
    assert dip.data.max_limit_ratio is not None and dip.data.max_limit_ratio > 1.5
    assert dip.data.limiting_position is not None and 0.45 <= dip.data.limiting_position <= 0.48


def test_plan_waypoints_returns_invalid_input_without_raising():
    poses = np.array([[0.0, 0.0], [1.0, 0.0]])
    vel = constraint.JointVelocity([2.0, 2.0])
    acc = constraint.JointAcceleration([5.0, 5.0])
    jrk = constraint.JointJerk([30.0, 30.0])
    varying = constraint.JointVelocity([2.0, 2.0], scale=lambda s: 0.0)
    tool = constraint.ToolVelocity(lambda q, qd: qd, [2.0, 2.0])
    asym_jrk = constraint.JointJerk([[-20.0, 30.0], [-20.0, 30.0]])

    for bad_res in [
        plan_waypoints(poses, [vel, acc]),
        plan_waypoints(poses, [vel, jrk]),
        plan_waypoints(poses, [acc, jrk]),
        plan_waypoints(poses, [varying, acc, jrk]),
        plan_waypoints(poses, [vel, acc, jrk, tool]),
        plan_waypoints(poses, [vel, acc, asym_jrk]),
        plan_waypoints([[0.0, 0.0]], [vel, acc, jrk]),
        plan_waypoints([[0.0, 0.0], [1.0]], [vel, acc, jrk]),
        plan_waypoints(poses, [vel, acc, jrk], options=ZuegigOptions(smoothing_steps=-1)),
        plan_waypoints(poses, [vel, acc, jrk], options=ZuegigOptions(duration=-0.1)),
        plan_waypoints(poses, [vel, acc, jrk], options=ZuegigOptions(cycle_time=-0.01)),
        plan_waypoints(poses, [vel, acc, jrk], options="invalid"),  # ty: ignore[invalid-argument-type]
    ]:
        assert not bad_res.ok and not bool(bad_res)
        assert bad_res.status == vegam.ReturnCode.ERR_INVALID_INPUT
        assert bad_res.trajectory is None
        assert bad_res.data.message


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
def test_interrupts_in_limit_functions_propagate(interrupt):
    def stop(s):
        raise interrupt

    limits = [
        constraint.JointVelocity(stop, dof=2),
        constraint.JointAcceleration([5.0, 5.0]),
        constraint.JointJerk([30.0, 30.0]),
    ]
    with pytest.raises(interrupt):
        plan_waypoints([[0.0, 0.0], [1.0, 0.5]], limits)


def test_other_errors_in_limit_functions_are_reported():
    def fail(s):
        raise RuntimeError("no limit here")

    limits = [
        constraint.JointVelocity(fail, dof=2),
        constraint.JointAcceleration([5.0, 5.0]),
        constraint.JointJerk([30.0, 30.0]),
    ]
    result = plan_waypoints([[0.0, 0.0], [1.0, 0.5]], limits)
    assert result.status == vegam.ReturnCode.ERR_UNKNOWN
    assert "no limit here" in result.data.message


def test_step_counts_must_be_integers():
    poses = [[0.0, 0.0], [1.0, 0.5]]
    limits = [
        constraint.JointVelocity([2.0, 2.0]),
        constraint.JointAcceleration([5.0, 5.0]),
        constraint.JointJerk([30.0, 30.0]),
    ]
    integers: list[Any] = [8, np.int64(8)]
    for good in integers:
        assert plan_waypoints(poses, limits, options=ZuegigOptions(smoothing_steps=good)).ok
    invalid: list[Any] = [2.9, "5", float("inf"), float("nan"), 10**12, 10**400]
    for bad in invalid:
        with pytest.raises((TypeError, OverflowError)):
            ZuegigOptions(smoothing_steps=bad)


@pytest.mark.parametrize("name", ["global_steps", "local_steps", "exact_steps"])
def test_removed_options_are_rejected(name):
    options: dict[str, Any] = {name: 8}
    with pytest.raises(TypeError):
        ZuegigOptions(**options)


@pytest.mark.parametrize("name", ["duration", "cycle_time", "max_path_deviation", "duplicate_tolerance"])
def test_numbers_must_not_be_text_or_overflow(name):
    invalid: list[Any] = ["5", 10**400]
    for bad in invalid:
        with pytest.raises((TypeError, OverflowError)):
            ZuegigOptions(**{name: bad})
