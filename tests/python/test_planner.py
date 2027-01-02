"""vegam.plan, typed exceptions, structured diagnostics and paths that do not
move."""

from typing import Any

import numpy as np
import pytest

import vegam as ta
import vegam.algorithm as algo
import vegam.constraint as constraint


def joint_limits(dof, jerk=True):
    cs = [
        constraint.JointVelocity(np.full(dof, 2.0)),
        constraint.JointAcceleration(np.full(dof, 5.0)),
    ]
    if jerk:
        cs.append(constraint.JointJerk(np.full(dof, 30.0)))
    return cs


def random_path(dof=6, n=5, seed=1):
    rng = np.random.default_rng(seed)
    return ta.SplineInterpolator(rng.uniform(-1, 1, (n, dof)), np.linspace(0, 1, n), bc_type="clamped")


def test_plan_returns_trajectory_and_diagnostics():
    path = random_path()
    result = ta.plan(path, joint_limits(6))
    assert bool(result)
    assert result.ok and result.status == ta.ReturnCode.OK
    assert result.trajectory is not None
    assert result.trajectory.duration > 0
    data = result.data
    assert data.limits_satisfied and not data.stationary
    assert data.limiting_constraint is not None
    assert 0 <= data.limiting_constraint < 3
    assert data.limiting_position is not None
    assert 0 <= data.limiting_position <= 1
    assert data.failure_position is None
    assert data.minimum_duration == pytest.approx(result.trajectory.duration, rel=1e-12)
    assert data.compute_time > 0
    # plan() matches TOPPRA3 with fast_plan_options(), and explicit PlanOptions() matches struct defaults.
    traj = algo.TOPPRA3(path, joint_limits(6), ta.fast_plan_options()).compute_trajectory()
    assert traj is not None
    assert result.trajectory.duration == pytest.approx(traj.duration, rel=1e-12)
    raw_plan = ta.plan(path, joint_limits(6), options=ta.PlanOptions())
    raw_traj = algo.TOPPRA3(path, joint_limits(6)).compute_trajectory()
    assert raw_plan.ok and raw_traj is not None
    assert raw_plan.trajectory.duration == pytest.approx(raw_traj.duration, rel=1e-12)
    second = ta.plan(path, joint_limits(6, jerk=False), options=ta.fast_plan_options(intervals=80, cycle_time=0.004))
    assert second.ok
    assert second.trajectory.duration / 0.004 == pytest.approx(round(second.trajectory.duration / 0.004), abs=1e-6)


def test_plan_reports_invalid_input_as_a_status():
    path = random_path(dof=3)
    bad = [constraint.JointVelocity(np.ones(4)), constraint.JointAcceleration(np.ones(3))]
    result = ta.plan(path, bad)
    assert result.status == ta.ReturnCode.ERR_INVALID_INPUT
    assert not bool(result)
    assert not result.ok and result.trajectory is None
    assert "dof mismatch" in result.data.message
    # The algorithm classes report it the same way.
    instance = algo.TOPPRA(path, bad)
    assert instance.compute_trajectory() is None
    assert instance.problem_data.status == ta.ReturnCode.ERR_INVALID_INPUT
    assert "dof mismatch" in instance.problem_data.message

    # Options that cannot be built raise where they are built.
    for make in (ta.fast_plan_options, ta.strict_plan_options):
        with pytest.raises(ValueError, match="algorithm"):
            make(algorithm="fastest")
        with pytest.raises(ValueError, match="Cubic"):
            make(output="Cubic")
    bad_opts = ta.plan(path, joint_limits(3), options="not_options")
    assert bad_opts.status == ta.ReturnCode.ERR_INVALID_INPUT
    with pytest.raises(TypeError, match="duration"):
        ta.plan(path, joint_limits(3), duration=3.0)

    # PlanOptions and OutputType work directly with vegam.plan (without mutating caller options).
    opts = ta.PlanOptions()
    opts.intervals = 60
    opts.cycle_time = 0.004
    opts.output = ta.OutputType.QuinticSpline
    from_opts = ta.plan(path, joint_limits(3, jerk=False), options=opts)
    assert from_opts.ok and isinstance(from_opts.trajectory, ta.parameterizer.QuinticSpline)
    const_accel = ta.fast_plan_options(output="const_accel")
    other = ta.plan(path, joint_limits(3, jerk=False), options=const_accel)
    assert other.ok and isinstance(other.trajectory, ta.parameterizer.ConstAccel)


def test_failures_carry_the_diagnostics_and_the_best_attempt():
    path = random_path(seed=3, n=6)
    enforcement = ta.LimitEnforcementOptions()
    enforcement.max_iterations = 1
    enforcement.grid_refinements = 0
    enforcement.uniform_slowdown = False
    result = ta.plan(path, joint_limits(6), options=ta.fast_plan_options(intervals=6, enforcement=enforcement))
    assert result.status == ta.ReturnCode.ERR_LIMITS_NOT_SATISFIED
    assert result.trajectory is None and not result.ok
    assert result.best_attempt is not None
    assert result.data.max_limit_ratio is not None
    assert result.data.max_limit_ratio > 1
    assert result.data.limiting_constraint is not None
    assert result.data.limiting_constraint >= 0
    assert result.data.message

    # The algorithm API returns no trajectory on failure.
    instance = algo.TOPPRA3(
        path,
        joint_limits(6),
        ta.PlanOptions(
            gridpoints=np.linspace(0, 1, 7),
            enforcement=ta.LimitEnforcementOptions(max_iterations=1, grid_refinements=0, uniform_slowdown=False),
        ),
    )
    assert instance.compute_trajectory() is None
    assert instance.problem_data.status == ta.ReturnCode.ERR_LIMITS_NOT_SATISFIED
    assert instance.core.make_parameterizer() is None
    assert instance.core.make_best_attempt() is not None

    fast = algo.TOPPRA3(path, joint_limits(6), ta.PlanOptions(duration=1e-3))
    assert fast.compute_trajectory() is None
    assert fast.problem_data.status == ta.ReturnCode.ERR_TARGET_DURATION
    assert fast.problem_data.minimum_duration is not None
    assert fast.problem_data.minimum_duration > 1e-3


def test_slowdown_is_reported():
    path = random_path(seed=3, n=6)
    enforcement = ta.LimitEnforcementOptions(max_iterations=1, grid_refinements=0)
    result = ta.plan(path, joint_limits(6), options=ta.fast_plan_options(intervals=6, enforcement=enforcement))
    assert result.ok
    assert result.data.time_scaling > 1
    assert "slowed down uniformly" in result.data.message


def test_path_that_does_not_move():
    q = np.array([0.1, -0.4, 1.2])
    for path in (
        ta.SplineInterpolator(np.tile(q, (3, 1)), np.linspace(0, 1, 3)),
        ta.BlendedPath(np.tile(q, (3, 1)), tolerance=0.01),
    ):
        for cs in (joint_limits(3), joint_limits(3, jerk=False)):
            cls = algo.TOPPRA3 if len(cs) == 3 else algo.TOPPRA
            instance = cls(path, cs)
            traj = instance.compute_trajectory()
            assert traj is not None
            assert instance.problem_data.stationary
            assert traj.duration == 0
            qs, qd, qdd, qddd = traj.eval_derivatives(np.array([0.0]))
            np.testing.assert_array_equal(qs[0], q)
            assert not qd.any() and not qdd.any() and not qddd.any()
        held = algo.TOPPRA3(path, joint_limits(3), ta.PlanOptions(duration=0.5)).compute_trajectory()
        assert held is not None
        assert held.duration == 0.5
    result = ta.plan(ta.SplineInterpolator(np.tile(q, (3, 1)), np.linspace(0, 1, 3)), joint_limits(3))
    assert result.ok and result.data.stationary
    assert isinstance(result.trajectory, ta.parameterizer.Stationary)


@pytest.mark.parametrize("jerk", [False, True])
def test_constant_custom_path_explains_how_to_request_a_hold(jerk):
    class Hold(ta.GeometricPath):
        path_interval = (0.0, 1.0)

        def __call__(self, path_positions, order=0):
            s = path_positions
            return np.full(np.shape(s) + (1,), 0.25 if order == 0 else 0.0)

    limits = joint_limits(1, jerk)
    result = ta.plan(Hold(1), limits)
    assert result.status == ta.ReturnCode.ERR_INVALID_INPUT
    assert "is_constant = True" in result.data.message
    assert "Add a velocity" not in result.data.message

    class DeclaredHold(Hold):
        is_constant = True

    held = ta.plan(DeclaredHold(1), limits, options=ta.fast_plan_options(duration=0.5))
    assert held.data.stationary and held.data.limits_satisfied
    assert held.trajectory.duration == 0.5
    np.testing.assert_array_equal(held.trajectory([0, 0.5]), [[0.25], [0.25]])


def test_constructor_records_throwing_path_interval_as_unknown():
    class BadPyPath(ta.GeometricPath):
        def __init__(self):
            super().__init__(1)

        def __call__(self, path_positions, order=0):
            return np.zeros(np.shape(path_positions) + (1,))

        @property
        def path_interval(self):
            raise NotImplementedError("bad interval")

    bad = BadPyPath()
    for solver_cls in (algo.TOPPRA, algo.TOPPRA3):
        solver = solver_cls(bad, joint_limits(1, jerk=False), start=ta.PathState(position=0.0))
        data = solver.compute_parameterization()
        assert data.status == ta.ReturnCode.ERR_UNKNOWN
        assert "bad interval" in data.message


def test_motion_between_gridpoints_is_not_a_stationary_hold():
    class Bump(ta.GeometricPath):
        path_interval = (0.0, 1.0)
        # A unit excursion in [0, 1/8], flat at every gridpoint and midpoint.
        curve = np.polynomial.Polynomial([0, 32, -256]) ** 4

        def __call__(self, path_positions, order=0):
            s = np.asarray(path_positions)
            return np.where(s < 0.125, self.curve.deriv(order)(s), 0.0)[..., None]

    path = Bump(1)
    assert path.eval(1 / 16)[0] == pytest.approx(1.0)
    result = ta.plan(path, joint_limits(1, jerk=False), options=ta.fast_plan_options(intervals=4))
    assert result.status == ta.ReturnCode.ERR_INVALID_INPUT
    assert result.trajectory is None and not result.data.stationary
    assert "refine the grid" in result.data.message


def test_log_handler_receives_core_messages(caplog):
    path = random_path(dof=2)
    infeasible = [
        constraint.JointVelocity(np.stack([np.full(2, 0.5), np.ones(2)], 1)),
        constraint.JointAcceleration(np.ones(2)),
    ]
    # By default, C++ core warnings bridge to Python's logging.getLogger("vegam").
    assert ta.get_log_handler() == (ta.python_log_handler, ta.LogLevel.Warning)
    with caplog.at_level("WARNING", logger="vegam"):
        result = ta.plan(path, infeasible)
    assert not result.ok
    assert any("ERR_FAIL" in rec.message for rec in caplog.records)

    caplog.clear()
    with caplog.at_level("WARNING", logger="vegam"):
        assert algo.TOPPRA(path, infeasible).compute_trajectory() is None
    assert len(caplog.records) == 1
    assert "ERR_FAIL" in caplog.records[0].message

    # Context manager installs a custom handler and restores the previous one on exit.
    messages = []
    with ta.log_handler(lambda level, msg: messages.append((level, msg))):
        assert ta.get_log_handler()[0] is not ta.python_log_handler
        result = ta.plan(path, infeasible)
        assert not result.ok
        assert any(level == ta.LogLevel.Warning and "ERR_FAIL" in msg for level, msg in messages)
        count = len(messages)
        with ta.log_handler(None):
            assert ta.get_log_handler()[0] is None
            ta.plan(path, infeasible)
            assert len(messages) == count
    assert ta.get_log_handler() == (ta.python_log_handler, ta.LogLevel.Warning)


def test_third_order_const_accel_is_available_with_a_warning():
    line = ta.SplineInterpolator([0, 1], [0, 1])
    limits = joint_limits(1)
    default = ta.plan(line, limits)
    assert default.ok and not default.data.warnings
    assert isinstance(default.trajectory, ta.Parameterizer)
    assert isinstance(default.trajectory, ta.parameterizer.QuinticSpline)
    with pytest.warns(RuntimeWarning, match="ConstAccel.*acceleration jumps"):
        result = ta.plan(line, limits, options=ta.fast_plan_options(intervals=10, output="ConstAccel"))
    assert result.ok and isinstance(result.trajectory, ta.parameterizer.ConstAccel)
    assert isinstance(result.trajectory, ta.Parameterizer)
    assert len(result.data.warnings) == 1

    # Reconstructing from ParameterizationData works directly with path_velocities
    # or from_squared_velocities(path_velocities_squared).
    d = default.data
    rebuilt = ta.parameterizer.QuinticSpline(line, d.gridpoints, d.path_velocities, d.path_accelerations)
    rebuilt_sq = ta.parameterizer.QuinticSpline.from_squared_velocities(
        line, d.gridpoints, d.path_velocities_squared, d.path_accelerations
    )
    assert rebuilt.duration == pytest.approx(default.trajectory.duration, rel=1e-12)
    assert rebuilt_sq.duration == pytest.approx(default.trajectory.duration, rel=1e-12)
    rebuilt_ca = ta.parameterizer.ConstAccel.from_squared_velocities(
        line, result.data.gridpoints, result.data.path_velocities_squared
    )
    assert rebuilt_ca.duration == pytest.approx(result.trajectory.duration, rel=1e-12)

    instance = algo.TOPPRA3(line, limits, ta.PlanOptions(output=ta.OutputType.ConstAccel))
    with pytest.warns(RuntimeWarning, match="ConstAccel"):
        assert instance.compute_trajectory() is not None
    assert len(instance.problem_data.warnings) == 1
    instance = algo.TOPPRA3(line, limits, ta.PlanOptions(output=ta.OutputType.QuinticSpline))
    assert instance.compute_trajectory() is not None
    assert not instance.problem_data.warnings


@pytest.mark.parametrize("deviation", [[0, 0.01], [0, 0]])
def test_fixed_joint_position_bound_applies_between_gridpoints(deviation):
    # q0 = 4*s*(1-s) reaches 1 inside the only interval. Both endpoints fit.
    path = ta.PiecewisePolyPath([np.array([[-4.0, 0.0], [4.0, 1.0], [0.0, 0.0]])], [0, 1])
    smoothing = ta.PathSmoothingOptions()
    smoothing.upper_bound = [0.5, 1.0]
    with pytest.raises(ValueError, match="position bounds"):
        ta.smooth_path(path, deviation, np.linspace(0, 1, 2), smoothing)

    smoothing.upper_bound = [1, 1]
    smoothed = ta.smooth_path(path, deviation, np.linspace(0, 1, 17), smoothing)
    ok = ta.plan(smoothed, joint_limits(2, jerk=False), options=ta.fast_plan_options(intervals=16))
    assert ok.ok, ok.data.message
    assert smoothed(0.5)[0] == pytest.approx(1)


def test_fixed_joint_quartic_position_peak_close_to_endpoint():
    # q(s) = 0.0002*s^2 - s^4 has an interior maximum at s = 0.01.
    path = ta.PiecewisePolyPath([np.array([[-1.0], [0.0], [0.0002], [0.0], [0.0]])], [0, 1])
    bounds = ta.PathSmoothingOptions()
    bounds.lower_bound = [-1e12]
    bounds.upper_bound = [0]
    assert path(0.01)[0] == pytest.approx(1e-8)
    with pytest.raises(ValueError, match="position bounds"):
        ta.smooth_path(path, [0], samples=np.array([0.0, 1.0]), options=bounds)


def test_a_feasible_target_duration_is_reached_on_bisected_gridpoints():
    # q(s) = s with unit limits: accelerate for 1 s and brake for 1 s, a 2 s
    # triangular profile that can be stretched to 2.02 s. The switch falls
    # inside the middle interval of three, which loses time around it
    # (2.04124 s): the gridpoints are bisected before the target is rejected.
    line = ta.SplineInterpolator([0, 1], [0, 1])
    limits = [constraint.JointVelocity([1]), constraint.JointAcceleration([1])]
    result = ta.plan(line, limits, options=ta.fast_plan_options(intervals=3, duration=2.02))
    assert result.ok, result.data.message
    assert result.trajectory.duration == pytest.approx(2.02)
    assert len(result.data.gridpoints) > 4
    assert "bisected" in result.data.message
    # A target the limits exclude is still rejected, with the duration
    # reached on the gridpoints used.
    result = ta.plan(line, limits, options=ta.fast_plan_options(intervals=3, duration=1.9))
    assert result.status == ta.ReturnCode.ERR_TARGET_DURATION
    assert "time-optimal duration on" in result.data.message
    assert result.data.minimum_duration is not None
    assert result.data.minimum_duration >= 2 * (1 - 1e-9)


def test_small_slowdown_does_not_skip_target_duration_refinement():
    # With 3 enforcement iterations on 8 intervals, limit enforcement leaves a
    # tiny excess removed by a small uniform slow-down (~4.2206 s, factor
    # ~1.00008), while a finer grid hits 4.2 s. The small slow-down must still
    # check targetMissed() and bisect to hit 4.2 s.
    waypoints = [
        [0.69, -0.678, 0.115],
        [-0.264, -0.57, -0.228],
        [-0.144, 0.223, 0.473],
        [-0.969, -0.492, 0.208],
        [-0.833, 0.996, 0.665],
    ]
    path = ta.SplineInterpolator(waypoints, np.linspace(0, 1, len(waypoints)))
    limits = [
        constraint.JointVelocity([2] * 3),
        constraint.JointAcceleration([4] * 3),
        constraint.JointJerk([20] * 3),
    ]
    result = ta.plan(
        path,
        limits,
        options=ta.fast_plan_options(
            intervals=8,
            duration=4.2,
            enforcement=ta.LimitEnforcementOptions(max_iterations=3),
            toppra3=ta.TOPPRA3Options(tolerance=1e-4),
        ),
    )
    assert result.ok, result.data.message
    assert result.trajectory.duration == pytest.approx(4.2)
    assert len(result.data.gridpoints) > 9
    assert "bisected" in result.data.message


def test_silent_option_ignores_and_guards():
    path = random_path(dof=3, n=4, seed=7)
    second = joint_limits(3, jerk=False)

    # Conflicting gridpoints and intervals passed together.
    with pytest.raises(ValueError, match="not both"):
        ta.fast_plan_options(gridpoints=np.linspace(0, 1, 11), intervals=20)

    # toppra3 options are ignored whenever TOPPRA solves.
    t3 = ta.TOPPRA3Options(max_iterations=25)
    assert ta.plan(path, second, options=ta.fast_plan_options(toppra3=t3)).ok
    assert ta.plan(path, second, options=ta.fast_plan_options(algorithm="toppra", toppra3=t3)).ok

    # Negative smooth_path tolerance rejected.
    with pytest.raises(ValueError):
        ta.smooth_path(path, -0.05)

    # Direct algorithm validation as a status.
    for invalid in (
        ta.PlanOptions(gridpoints=[0.0]),
        ta.PlanOptions(gridpoints=np.linspace(0, 1, 11), intervals=20),
        ta.PlanOptions(intervals=-5),
        ta.PlanOptions(cycle_time=-0.004),
    ):
        rejected = algo.TOPPRA(path, second, invalid)
        assert rejected.compute_trajectory() is None
        assert rejected.problem_data.status == ta.ReturnCode.ERR_INVALID_INPUT
        assert rejected.compute_parameterization().status == ta.ReturnCode.ERR_INVALID_INPUT
    # The class is the algorithm: options.algorithm is ignored.
    other = algo.TOPPRA(path, second, ta.PlanOptions(algorithm=ta.PlanOptions.Algorithm.TOPPRA3))
    assert other.compute_trajectory() is not None
    instance = algo.TOPPRA(path, second, ta.PlanOptions(cycle_time=0.004))
    assert instance.core.make_parameterizer() is None
    assert instance.make_parameterizer() is None
    assert instance.make_best_attempt() is None
    traj = instance.compute_trajectory()
    assert traj is not None and instance.problem_data.status == ta.ReturnCode.OK
    assert instance.make_parameterizer() is not None
    assert instance.make_best_attempt() is None
    # A failing target duration keeps the best attempt.
    too_fast = algo.TOPPRA(path, second, ta.PlanOptions(duration=1e-4, cycle_time=0.01))
    assert too_fast.compute_trajectory() is None
    assert too_fast.make_parameterizer() is None
    assert too_fast.make_best_attempt() is not None
    assert too_fast.core.make_parameterizer() is None
    assert too_fast.core.make_best_attempt() is not None
    assert too_fast.problem_data.status == ta.ReturnCode.ERR_TARGET_DURATION

    # PlanOptions accepts string aliases matching fast_plan_options() / strict_plan_options().
    aliased = ta.PlanOptions(algorithm="toppra3", output="const_accel")
    assert aliased.algorithm == ta.PlanOptions.Algorithm.TOPPRA3
    assert aliased.output == ta.OutputType.ConstAccel
    aliased.algorithm = "toppra"
    aliased.output = "quintic_spline"
    assert aliased.algorithm == ta.PlanOptions.Algorithm.TOPPRA
    assert aliased.output == ta.OutputType.QuinticSpline
    with pytest.raises((ValueError, TypeError)):
        aliased.algorithm = "bogus"
    with pytest.raises((ValueError, TypeError)):
        aliased.output = "bogus"
    with pytest.raises((ValueError, TypeError)):
        ta.PlanOptions(algorithm="bogus")
    with pytest.raises((ValueError, TypeError)):
        ta.PlanOptions(output="bogus")
    with pytest.raises(TypeError):
        ta.fast_plan_options(fast_mode="false")


def test_numeric_options_reject_text_fractions_and_overflow():
    path = random_path(dof=2, n=4, seed=7)
    limits = joint_limits(2, jerk=False)
    integers: list[Any] = [50, 50.0, np.int64(50), np.float64(50)]
    for good in integers:
        result = ta.plan(path, limits, options=ta.fast_plan_options(intervals=good))
        assert result.ok
        assert ta.fast_plan_options(intervals=good).intervals == 50
    invalid: dict[str, list[Any]] = {
        "intervals": [2.9, "5", float("inf"), float("nan"), 10**12, 10**400],
        "duration": ["5", 10**400],
        "cycle_time": ["5", 10**400],
    }
    for name, bad in [(name, bad) for name, values in invalid.items() for bad in values]:
        with pytest.raises((TypeError, ValueError, OverflowError)):
            result = ta.plan(path, limits, options=ta.fast_plan_options(**{name: bad}))
            # Only the plan knows that 10**12 intervals are too many.
            raise (
                ValueError(result.data.message) if result.status == ta.ReturnCode.ERR_INVALID_INPUT else AssertionError
            )
    with pytest.raises(ValueError, match="intervals must be an integer"):
        ta.fast_plan_options(intervals=2.9)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="intervals must be a number"):
        ta.strict_plan_options(intervals="5")  # ty: ignore[invalid-argument-type]


class LogTransportError(RuntimeError):
    pass


def test_a_failing_log_handler_does_not_change_the_planner_status():
    def fail_to_log(level, message):
        raise LogTransportError("log transport unavailable")

    line = ta.SplineInterpolator([0, 1], [0, 1])
    with ta.log_handler(fail_to_log):
        result = ta.plan(line, [constraint.JointVelocity([1])], options=ta.fast_plan_options(intervals=-1))
    assert result.status == ta.ReturnCode.ERR_INVALID_INPUT
    assert result.trajectory is None


@pytest.mark.parametrize("method", ["pickle", "deepcopy"])
def test_paths_and_trajectories_round_trip(method):
    import copy
    import pickle

    def round_trip(obj):
        return copy.deepcopy(obj) if method == "deepcopy" else pickle.loads(pickle.dumps(obj))

    paths = [
        random_path(dof=2),
        ta.BlendedPath([[0, 0], [1, 0], [1, 1]], 0.1),
        ta.PiecewisePolyPath.cubic_spline([np.zeros(2), np.ones(2)]),
    ]
    for path in paths:
        clone = round_trip(path)
        assert type(clone) is type(path)
        np.testing.assert_array_equal(clone.waypoint_positions, path.waypoint_positions)
        np.testing.assert_array_equal(clone(path.breakpoints), path(path.breakpoints))
        if hasattr(path, "waypoints"):
            np.testing.assert_array_equal(clone.waypoints, path.waypoints)
            assert not np.shares_memory(clone.waypoints, path.waypoints)

    path = paths[0]
    trajectories = [ta.plan(path, joint_limits(2, jerk)).trajectory for jerk in (True, False)]
    trajectories.append(ta.parameterizer.Stationary(ta.SplineInterpolator([1, 1]), 0.25))
    for trajectory in trajectories:
        clone = round_trip(trajectory)
        assert type(clone) is type(trajectory)
        np.testing.assert_array_equal(clone.times, trajectory.times)
        times = np.linspace(0, trajectory.duration, 25)
        np.testing.assert_allclose(clone.eval_derivatives(times), trajectory.eval_derivatives(times))


def test_fast_plan_options_and_recovery():
    # Struct defaults match fast_plan_options().
    raw = ta.PlanOptions()
    assert raw == ta.fast_plan_options()
    assert raw.fast_mode is True
    assert raw.enforcement.max_iterations == 5
    assert raw.enforcement.tolerance == pytest.approx(5e-4)
    assert raw.enforcement.grid_refinements == 2
    assert raw.toppra3.max_iterations == 50
    assert raw.toppra3.tolerance == pytest.approx(1e-3)

    # fast_plan_options() returns a fresh fast-balanced copy each call.
    p = ta.fast_plan_options()
    assert p.fast_mode is True
    assert p.enforcement.max_iterations == 5
    assert p.enforcement.tolerance == pytest.approx(5e-4)
    assert p.enforcement.grid_refinements == 2
    assert p.toppra3.max_iterations == 50
    assert p.toppra3.tolerance == pytest.approx(1e-3)
    p.enforcement.max_iterations = 99
    assert ta.fast_plan_options().enforcement.max_iterations == 5

    # fast_plan_options accepts keyword overrides while keeping preset defaults.
    custom = ta.fast_plan_options(
        cycle_time=0.004,
        intervals=80,
        algorithm="toppra3",
        output="QuinticSpline",
        duration=2.0,
        fast_mode=False,
    )
    assert custom.cycle_time == pytest.approx(0.004)
    assert custom.intervals == 80
    assert custom.algorithm == ta.PlanOptions.Algorithm.TOPPRA3
    assert custom.output == ta.OutputType.QuinticSpline
    assert custom.duration == pytest.approx(2.0)
    assert custom.fast_mode is False
    assert custom.enforcement.max_iterations == 5
    assert custom.toppra3.max_iterations == 50
    assert ta.fast_plan_options(gridpoints=[]).gridpoints is None
    with pytest.raises(ValueError, match="gridpoints or intervals"):
        ta.fast_plan_options(gridpoints=[0.0, 1.0], intervals=10)

    # Exact 4-waypoint BlendedPath with a 4.43e-9 rad near-duplicate final segment recovers cleanly.
    waypoints = np.array(
        [
            [-2.30809143357843, -0.902173403561783],
            [-1.80068080838772, 0.0661203687149378],
            [-1.14145345862876, -0.818522665510496],
            [-1.14145345537546, -0.818522662507036],
        ]
    )
    limits = [
        constraint.JointVelocity([1.810085, 1.346463]),
        constraint.JointAcceleration([6.765948, 8.427436]),
        constraint.JointJerk([59.35232, 99.38513]),
    ]
    clean_path = ta.BlendedPath(waypoints, 0.02)
    clean_result = ta.plan(clean_path, limits, options=ta.fast_plan_options(algorithm="toppra3"))
    assert clean_result.ok, clean_result.data.message
    assert clean_result.data.warnings == []
    assert clean_result.trajectory is not None
    s0, s1 = clean_path.path_interval
    np.testing.assert_allclose(clean_result.trajectory(0.0), clean_path(s0), atol=1e-7)
    np.testing.assert_allclose(clean_result.trajectory(clean_result.trajectory.duration), clean_path(s1), atol=1e-7)
    t_end = clean_result.trajectory.time_at_path_position(float(s1))
    assert np.isfinite(t_end)
    assert t_end == pytest.approx(clean_result.trajectory.duration, abs=1e-6)

    # Sharp path-varying slowdown zone stays within dense limits.
    ks = np.array([0.0, 0.25, 0.30, 0.70, 0.75, 1.0])
    kv = np.array([1.0, 1.0, 0.17518, 0.17518, 1.0, 1.0])
    scale = lambda s: float(np.interp(s, ks, kv))
    v_path = random_path(dof=5, n=4, seed=17)
    vmax = np.full(5, 2.0)
    amax = np.full(5, 6.0)
    jmax = np.full(5, 50.0)
    v_lims = [
        constraint.JointVelocity(vmax, scale=scale),
        constraint.JointAcceleration(amax, scale=scale),
        constraint.JointJerk(jmax, scale=scale),
    ]
    v_res = ta.plan(v_path, v_lims)
    assert v_res.ok, v_res.data.message
    ts = np.linspace(0.0, v_res.trajectory.duration, 2001)
    _, qd, qdd, _ = v_res.trajectory.eval_derivatives(ts)
    s_vals = v_res.trajectory.eval_path_position(ts)[0]
    sc = np.interp(s_vals, ks, kv)[:, None]
    assert np.max(np.abs(qd) / (vmax * sc)) <= 1.005
    assert np.max(np.abs(qdd) / (amax * sc)) <= 1.005


def test_strict_plan_options():
    # Struct defaults match fast_plan_options() identically.
    assert ta.PlanOptions() == ta.fast_plan_options()
    assert ta.PlanOptions().fast_mode is True
    assert ta.PlanOptions().enforcement.samples_per_segment == 4
    assert ta.PlanOptions().toppra3.max_iterations == 50
    assert ta.PlanOptions().toppra3.tolerance == pytest.approx(1e-3)

    # strict_plan_options() returns a fresh copy with higher budgets and denser verification.
    c = ta.strict_plan_options()
    assert c.fast_mode is False
    assert c.enforcement.enabled is True
    assert c.enforcement.max_iterations == 15
    assert c.enforcement.tolerance == pytest.approx(1e-4)
    assert c.enforcement.grid_refinements == 5
    assert c.enforcement.uniform_slowdown is True
    assert c.enforcement.samples_per_segment == 32
    assert c.toppra3.max_iterations == 80
    assert c.toppra3.tolerance == pytest.approx(1e-4)
    assert c.toppra3.zero_end_acceleration is True
    c.enforcement.samples_per_segment = 128
    assert ta.strict_plan_options().enforcement.samples_per_segment == 32

    # Keyword overrides match fast_plan_options semantics.
    custom = ta.strict_plan_options(
        cycle_time=0.004,
        intervals=80,
        algorithm="toppra3",
        output="QuinticSpline",
        duration=2.0,
        fast_mode=True,
    )
    assert custom.cycle_time == pytest.approx(0.004)
    assert custom.intervals == 80
    assert custom.algorithm == ta.PlanOptions.Algorithm.TOPPRA3
    assert custom.output == ta.OutputType.QuinticSpline
    assert custom.duration == pytest.approx(2.0)
    assert custom.fast_mode is True
    assert custom.enforcement.max_iterations == 15
    assert custom.enforcement.samples_per_segment == 32
    assert custom.toppra3.max_iterations == 80
    with pytest.raises(ValueError, match="gridpoints or intervals"):
        ta.strict_plan_options(gridpoints=[0.0, 1.0], intervals=10)

    # fast_mode kwarg overrides the preset on vegam.plan() for TOPPRA3.
    path = random_path(dof=3, n=6, seed=7)
    r_fast = ta.plan(path, joint_limits(3, True), options=ta.fast_plan_options(algorithm="toppra3", fast_mode=True))
    r_strict = ta.plan(path, joint_limits(3, True), options=ta.fast_plan_options(algorithm="toppra3", fast_mode=False))
    assert r_fast.ok and r_strict.ok
    assert len(r_fast.data.gridpoints) < len(r_strict.data.gridpoints)

    # Validation rejects non-positive samples_per_segment.
    bad = ta.plan(
        path,
        joint_limits(3, True),
        options=ta.fast_plan_options(enforcement=ta.LimitEnforcementOptions(samples_per_segment=0)),
    )
    assert bad.status == ta.ReturnCode.ERR_INVALID_INPUT

    # Planning with strict_plan_options() succeeds cleanly.
    res = ta.plan(path, joint_limits(3, True), options=ta.strict_plan_options())
    assert res.ok, res.data.message
    assert res.data.limits_satisfied
    assert res.data.max_limit_ratio is not None
    assert res.data.max_limit_ratio <= 1.0 + ta.strict_plan_options().enforcement.tolerance

    # Optional vector properties/params default to None and accept None uniformly.
    assert ta.PlanOptions().gridpoints is None
    opts_g = ta.PlanOptions(gridpoints=np.linspace(0, 1, 5))
    assert opts_g.gridpoints is not None and len(opts_g.gridpoints) == 5
    opts_g.gridpoints = None
    assert opts_g.gridpoints is None
    assert ta.ZuegigOptions().lower_bound is None and ta.ZuegigOptions().upper_bound is None
    assert ta.PathSmoothingOptions().lower_bound is None and ta.PathSmoothingOptions().upper_bound is None
    assert ta.BlendedWaypointsOptions().lower_bound is None and ta.BlendedWaypointsOptions().upper_bound is None
    assert len(path.propose_gridpoints(initial_gridpoints=None)) >= 100
    assert ta.smooth_path(path, 0.05, samples=None).dof == 3


def _scurve_min_duration(distance: float, vmax: float, amax: float, jmax: float) -> float:
    """Exact 1D rest-to-rest jerk-limited S-curve minimum duration."""
    tj = amax / jmax
    if vmax / amax >= tj:
        if distance >= vmax * (vmax / amax + tj):
            return distance / vmax + vmax / amax + tj
        if distance >= 2.0 * amax * tj * tj:
            ta = 0.5 * (-3.0 * tj + float(np.sqrt(9.0 * tj * tj - 4.0 * (2.0 * tj * tj - distance / amax))))
            return 2.0 * ta + 4.0 * tj
        return 4.0 * (distance / (2.0 * jmax)) ** (1.0 / 3.0)
    tj_v = float(np.sqrt(vmax / jmax))
    if distance >= 2.0 * vmax * tj_v:
        return distance / vmax + 2.0 * tj_v
    return 4.0 * (distance / (2.0 * jmax)) ** (1.0 / 3.0)


def test_fast_mode_straight_line_near_optimal():
    """Fast mode stays near analytic S-curve duration and preserves 100% velocity limits."""
    rng = np.random.default_rng(42)
    for i in range(256):
        start, end = rng.normal(0, 4, (2, 3))
        v, a, j = rng.uniform(0.08, 16, (3, 3))
        path = ta.SplineInterpolator([start, end])
        cs = [
            constraint.JointVelocity(v),
            constraint.JointAcceleration(a),
            constraint.JointJerk(j),
        ]
        res = ta.plan(path, cs)
        assert res.ok and res.data.limits_satisfied, f"case {i}: {res.data.message}"
        dist = np.abs(end - start)
        opt = _scurve_min_duration(
            1.0,
            float(np.min(v / dist)),
            float(np.min(a / dist)),
            float(np.min(j / dist)),
        )
        ratio = res.trajectory.duration / opt
        assert 0.999 <= ratio <= 1.02, f"case {i}: {res.trajectory.duration:.6f}s / {opt:.6f}s = {ratio:.5f}"
        if i == 3:
            # Velocity-cruise-limited case: pure velocity limits stay at 1.0 (not 0.99).
            ts = np.linspace(0.0, res.trajectory.duration, 2001)
            v_peak = float(np.max(np.abs(res.trajectory(ts, 1)) / v))
            assert v_peak >= 0.999, f"case 3 v_peak={v_peak:.5f}"
            assert ratio <= 1.005, f"case 3 ratio={ratio:.5f}"
