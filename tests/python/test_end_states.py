"""Motions that start or end moving: ``JointState``, ``PathState`` and ``start=``/``end=``."""

import copy
import pickle
from typing import Any

import numpy as np
import pytest

import vegam
from vegam import JointState, PathState, constraint

RNG = np.random.default_rng(3)
WAYPOINTS = RNG.uniform(-1, 1, (5, 4))
PATH = vegam.PiecewisePolyPath.cubic_spline(WAYPOINTS)
SECOND = [constraint.JointVelocity(np.full(4, 2.0)), constraint.JointAcceleration(np.full(4, 5.0))]
LIMITS = [*SECOND, constraint.JointJerk(np.full(4, 40.0))]


def assert_within_limits(trajectory, limits=(2.0, 5.0, 40.0), tolerance=2e-3):
    times = np.linspace(0, trajectory.duration, 4001)
    for order, limit in enumerate(limits, start=1):
        assert np.max(np.abs(trajectory(times, order))) <= limit * (1 + tolerance)


def assert_state(trajectory, time, state):
    np.testing.assert_allclose(trajectory(time), state.position, atol=1e-9)
    np.testing.assert_allclose(trajectory(time, 1), state.velocity, atol=1e-8)
    np.testing.assert_allclose(trajectory(time, 2), state.acceleration, atol=1e-7)


def test_plan_waypoints_continues_a_running_motion():
    first = vegam.plan_waypoints(WAYPOINTS, LIMITS).trajectory
    assert first is not None
    now = 0.3 * first.duration
    state = first.joint_state(now)
    assert_state(first, now, state)
    assert state.velocity is not None
    assert np.max(np.abs(state.velocity)) > 0.1

    target = [[0.5, -0.5, 0.2, 0.0]]
    result = vegam.plan_waypoints(target, LIMITS, start=state)
    assert result.ok, result.data.message
    assert_state(result.trajectory, 0.0, state)
    np.testing.assert_allclose(result.trajectory(result.trajectory.duration), target[0], atol=1e-9)
    np.testing.assert_allclose(result.trajectory(result.trajectory.duration, 1), 0, atol=1e-9)
    assert_within_limits(result.trajectory)
    # The state is a waypoint of the new motion.
    assert len(result.trajectory.waypoint_times) == 2


def test_position_errors_name_the_state_or_waypoint():
    options = vegam.ZuegigOptions(lower_bound=np.full(4, -2.0), upper_bound=np.full(4, 2.0))
    outside = np.array([0.0, 0.0, 3.0, 0.0])
    result = vegam.plan_waypoints(WAYPOINTS, LIMITS, start=JointState(outside), options=options)
    assert result.status == vegam.ReturnCode.ERR_INVALID_INPUT
    assert "The start state lies outside position bounds: joint 2 is at 3" in result.data.message
    points = np.array([WAYPOINTS[0], outside, WAYPOINTS[1]])
    result = vegam.plan_waypoints(points, LIMITS, options=options)
    assert result.status == vegam.ReturnCode.ERR_INVALID_INPUT
    assert "Waypoint 1 lies outside position bounds: joint 2 is at 3" in result.data.message

    result = vegam.plan_waypoints(WAYPOINTS, LIMITS, end=JointState(np.zeros(3)))
    assert result.status == vegam.ReturnCode.ERR_INVALID_INPUT
    assert "end state has 3 values, but the waypoints have 4" in result.data.message

    empty_result = vegam.plan_waypoints([], LIMITS, end=JointState(np.zeros(4)))
    assert empty_result.status == vegam.ReturnCode.ERR_INVALID_INPUT
    assert empty_result.trajectory is None


def test_plan_waypoints_ends_moving():
    velocity = np.array([0.5, -0.3, 0.0, 0.2])
    result = vegam.plan_waypoints(WAYPOINTS, LIMITS, end=JointState(velocity=velocity))
    assert result.ok, result.data.message
    assert_state(result.trajectory, 0.0, JointState(WAYPOINTS[0], np.zeros(4), np.zeros(4)))
    assert_state(result.trajectory, result.trajectory.duration, JointState(WAYPOINTS[-1], velocity, np.zeros(4)))
    assert_within_limits(result.trajectory)
    # A second motion picks it up without a stop.
    second = vegam.plan_waypoints(WAYPOINTS[::-1], LIMITS, start=JointState(velocity=velocity))
    assert second.ok, second.data.message
    assert_state(second.trajectory, 0.0, result.trajectory.joint_state(result.trajectory.duration))


@pytest.mark.parametrize("limits", [SECOND, LIMITS], ids=["second order", "jerk"])
@pytest.mark.parametrize("options", [None, vegam.strict_plan_options()], ids=["fast", "strict"])
def test_plan_continues_a_running_motion_on_the_path(limits, options):
    first = vegam.plan(PATH, limits, options=options).trajectory
    assert first is not None
    now = 0.4 * first.duration
    state = first.path_state(now)
    result = vegam.plan(PATH, limits, start=state, options=options)
    assert result.ok, result.data.message
    trajectory = result.trajectory
    np.testing.assert_allclose(trajectory(0.0), first(now), atol=1e-9)
    np.testing.assert_allclose(trajectory(0.0, 1), first(now, 1), atol=1e-8)
    if len(limits) == 3:
        np.testing.assert_allclose(trajectory(0.0, 2), first(now, 2), atol=1e-6)
    np.testing.assert_allclose(trajectory(trajectory.duration), WAYPOINTS[-1], atol=1e-9)
    assert trajectory.duration == pytest.approx(first.duration - now, rel=0.005)
    assert_within_limits(trajectory, (2.0, 5.0, 40.0)[: len(limits)])


def test_plan_ends_at_a_state_inside_the_path():
    end = PathState(position=0.6, velocity=0.2, acceleration=0.1)
    result = vegam.plan(PATH, LIMITS, end=end)
    assert result.ok, result.data.message
    last = result.trajectory.path_state(result.trajectory.duration)
    assert (last.position, last.velocity, last.acceleration) == pytest.approx((0.6, 0.2, 0.1))
    np.testing.assert_allclose(result.trajectory(result.trajectory.duration), PATH(0.6), atol=1e-9)
    rest = vegam.plan(PATH, LIMITS, start=last)
    assert rest.ok, rest.data.message
    assert_within_limits(rest.trajectory)


def test_solver_classes_take_the_states():
    state = PathState(position=0.25, velocity=0.1)
    for solver_class, limits in ((vegam.algorithm.TOPPRA, SECOND), (vegam.algorithm.TOPPRA3, LIMITS)):
        solver = solver_class(PATH, limits, start=state)
        trajectory = solver.compute_trajectory()
        assert trajectory is not None, solver.problem_data.message
        assert trajectory.path_state(0.0).position == pytest.approx(0.25)
        assert trajectory.path_state(0.0).velocity == pytest.approx(0.1)


def test_leaving_out_the_states_means_rest():
    cases: Any = ((vegam.plan, PATH, PathState()), (vegam.plan_waypoints, WAYPOINTS, JointState()))
    for plan, target, rest in cases:
        plain = plan(target, LIMITS).trajectory
        explicit = plan(target, LIMITS, start=rest, end=rest).trajectory
        assert plain.duration == explicit.duration
        times = np.linspace(0, plain.duration, 101)
        np.testing.assert_array_equal(plain(times), explicit(times))


def test_states_are_plain_values():
    joint = JointState(velocity=[1, 2])
    assert joint.position is None and joint.acceleration is None
    np.testing.assert_array_equal(joint.velocity, [1.0, 2.0])
    joint.position = [3.0, 4.0]
    joint.velocity = None
    assert joint == JointState([3, 4]) != JointState()
    assert repr(joint).startswith("JointState(position=[3, 4]")

    path = PathState(velocity=0.5)
    assert path.position is None and path.acceleration == 0
    path.position = 0.25
    assert path == PathState(0.25, 0.5) != PathState()
    assert repr(path) == "PathState(position=0.25, velocity=0.5, acceleration=0)"
    path.position = None
    states: Any = (joint, path)
    for state in states:
        for clone in (type(state)(state), copy.deepcopy(state), pickle.loads(pickle.dumps(state))):
            assert clone == state and clone is not state
    assert (JointState() == None) is False  # noqa: E711
    assert (JointState() != PathState()) is True
    assert (vegam.ZuegigOptions() == None) is False  # noqa: E711


def test_reports_what_is_wrong_with_a_state():
    cases: Any = (
        (PathState(velocity=100.0), "start"),
        (PathState(velocity=-0.1), "start"),
        (PathState(position=7.0), "start"),
        (JointState(), "path_state(time)"),
    )
    for state, message in cases:
        result = vegam.plan(PATH, LIMITS, start=state)
        assert result.status == vegam.ReturnCode.ERR_INVALID_INPUT
        assert message in result.data.message
    joint_cases: Any = (
        (JointState(velocity=[3.0, 0, 0, 0]), "end"),
        (JointState(velocity=[1.0]), "end"),
        (JointState(velocity=[1.99, 0, 0, 0], acceleration=[-5.0, 0, 0, 0]), "end"),
        (PathState(), "joint_state(time)"),
    )
    for state, message in joint_cases:
        result = vegam.plan_waypoints(WAYPOINTS, LIMITS, end=state)
        assert result.status == vegam.ReturnCode.ERR_INVALID_INPUT
        assert message in result.data.message


def test_target_durations_need_ends_at_rest():
    cases: Any = ({"duration": 9.0}, {"cycle_time": 0.004})
    for timing in cases:
        options = vegam.fast_plan_options(**timing)
        result = vegam.plan(PATH, LIMITS, end=PathState(velocity=0.1), options=options)
        assert result.status == vegam.ReturnCode.ERR_INVALID_INPUT
        assert "rest" in result.data.message
        result = vegam.plan_waypoints(
            WAYPOINTS, LIMITS, start=JointState(velocity=[0.1] * 4), options=vegam.ZuegigOptions(**timing)
        )
        assert result.status == vegam.ReturnCode.ERR_INVALID_INPUT
        assert "rest" in result.data.message


def test_states_of_a_trajectory_need_a_time_inside_it():
    trajectory = vegam.plan(PATH, LIMITS).trajectory
    assert trajectory is not None
    for time in (-0.1, trajectory.duration + 0.1, float("nan")):
        with pytest.raises(ValueError):
            trajectory.joint_state(time)
        with pytest.raises(ValueError):
            trajectory.path_state(time)
