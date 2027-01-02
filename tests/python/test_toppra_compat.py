"""vegam.compat.toppra runs code written against toppra's API."""

import logging

import numpy as np
import pytest

import vegam
import vegam.compat.toppra as ta
import vegam.compat.toppra.algorithm as algo
import vegam.compat.toppra.constraint as constraint


def problem(seed=0, dof=4):
    rng = np.random.default_rng(seed)
    ss = np.linspace(0, 1, 7)
    way = rng.standard_normal((7, dof))
    vlim = rng.uniform(0.5, 2, dof)
    alim = rng.uniform(1, 5, dof)
    return ss, way, np.stack([-vlim, vlim], 1), np.stack([-alim, alim], 1)


def toppra_script(toppra, seed, parametrizer):
    """Run the same client code against toppra and vegam."""
    ss, way, vlim, alim = problem(seed)
    path = toppra.SplineInterpolator(ss, way)
    pc_vel = toppra.constraint.JointVelocityConstraint(vlim)
    pc_acc = toppra.constraint.JointAccelerationConstraint(
        alim, discretization_scheme=toppra.constraint.DiscretizationType.Interpolation
    )
    instance = toppra.algorithm.TOPPRA([pc_vel, pc_acc], path, solver_wrapper="seidel", parametrizer=parametrizer)
    sdd, sd, v, K = instance.compute_parameterization(0, 0, return_data=True)
    traj = instance.compute_trajectory(0, 0)
    return instance, (sdd, sd, v, K), traj


def peak_ratios(traj, vlim, alim):
    ts = np.linspace(0, traj.duration, 20001)
    return np.max(np.abs(traj(ts, 1)) / vlim[:, 1]), np.max(np.abs(traj(ts, 2)) / alim[:, 1])


@pytest.mark.parametrize(
    "parametrizer, expected",
    [
        (None, ta.ParametrizeSpline),
        ("ParametrizeSpline", ta.ParametrizeSpline),
        ("ParametrizeConstAccel", ta.ParametrizeConstAccel),
        ("QuinticSpline", ta.QuinticSpline),
    ],
)
def test_toppra_script_runs(parametrizer, expected):
    instance, (sdd, sd, v, K), traj = toppra_script(ta, 0, parametrizer)
    N = len(instance.gridpoints) - 1
    assert sdd.shape == (N,) and sd.shape == (N + 1,) and v is None and K.shape == (N + 1, 2)
    data = instance.problem_data
    assert data.return_code == algo.ParameterizationReturnCode.Ok
    np.testing.assert_allclose(data.sd_vec, sd)
    native = instance.vegam.problem_data
    x = np.maximum(native.path_velocities_squared, 0)
    np.testing.assert_allclose(data.sdd_vec, np.diff(x) / (2 * np.diff(native.gridpoints)))
    np.testing.assert_allclose(data.sdd_vec, sdd)
    np.testing.assert_allclose(data.K, K)
    np.testing.assert_allclose(data.gridpoints, instance.gridpoints)
    _, way, _, _ = problem(0)
    np.testing.assert_allclose(traj(traj.path_interval[0]), way[0], atol=1e-9)
    np.testing.assert_allclose(traj(traj.duration), way[-1], atol=1e-9)
    assert isinstance(traj, expected)


def test_cubic_spline_handles_zero_speed_and_nearly_coincident_knots():
    path = ta.SplineInterpolator([0, 1], [0, 1])
    traj = ta.ParametrizeSpline(path, [0, 0.25, 0.25 + 1e-10, 0.5, 1], [0, 0, 1, 1, 0])
    np.testing.assert_allclose(traj.ss_waypoints, [0, 5, 5.25, 6.25])
    np.testing.assert_allclose(traj.waypoints[:, 0], [0, 0.25, 0.5, 1])


def test_native_cubic_keeps_times_and_endpoint_velocities():
    path = ta.SplineInterpolator([0, 0.7, 1], [[0, 1], [0.5, -0.2], [1, 0]])
    grid = np.array([0.0, 0.25, 0.25 + 5e-10, 0.6, 1.0])
    speeds = np.array([0.5, 1.0, 1.0, 0.8, 0.25])
    dt = np.diff(grid) / ((speeds[1:] + speeds[:-1]) / 2)
    keep = np.r_[True, dt >= 1e-8]
    times = np.r_[0.0, np.cumsum(dt)][keep]
    traj = ta.ParametrizeSpline(path, grid, speeds)
    np.testing.assert_allclose(traj.ss_waypoints, times, rtol=0, atol=1e-12)
    np.testing.assert_allclose(traj.waypoints, path(grid[keep]), rtol=0, atol=1e-12)
    np.testing.assert_allclose(traj(times[[0, -1]], 1), path([0, 1], 1) * speeds[[0, -1], None])
    with pytest.raises(ValueError, match="same length"):
        ta.ParametrizeSpline(path, [], [])
    with pytest.raises(ValueError, match="one-dimensional"):
        ta.ParametrizeSpline(path, grid[:, None], speeds)
    with pytest.raises(ValueError, match="at least|same size"):
        ta.ParametrizeSpline(path, [0.0, 0.0], [1.0, 1.0])


def test_cubic_wraps_spline_subclass_overriding_call():
    class ShiftedSpline(ta.SplineInterpolator):
        def __call__(self, path_positions, order=0):
            s = path_positions
            values = super().__call__(s, order)
            return values + 1.0 if order == 0 else values

    path = ShiftedSpline([0, 0.5, 1], [[0, 1], [0.5, 0], [1, -1]])
    grid = np.linspace(0, 1, 11)
    traj = ta.ParametrizeSpline(path, grid, np.ones_like(grid))
    np.testing.assert_allclose(traj.waypoints, path(grid), atol=1e-12)
    np.testing.assert_allclose(traj(traj.ss_waypoints), path(grid), atol=1e-12)


def test_cubic_samples_custom_paths_in_one_batch():
    class Line:
        dof = 1
        path_interval = (0, 1)

        def __init__(self):
            self.calls = []

        def __call__(self, path_positions, order=0):
            s = path_positions
            self.calls.append((np.size(s), order))
            return np.ones_like(s) if order else np.asarray(s)

    path = Line()
    grid = np.linspace(0, 1, 101)
    traj = ta.ParametrizeSpline(path, grid, np.ones_like(grid))
    assert path.calls == [(101, 0), (1, 1), (1, 1)]
    np.testing.assert_array_equal(traj.waypoints[:, 0], grid)
    np.testing.assert_allclose(traj(grid, 1), 1)


def test_default_grid_is_fixed():
    path = ta.SplineInterpolator([0, 12], [0, 1])
    instance = algo.TOPPRA([constraint.JointVelocityConstraint([1])], path)
    assert instance.grid_selection == "toppra"
    assert not instance.limit_enforcement.enabled
    assert instance.limit_enforcement.grid_refinements == 0
    grid = algo.toppra_gridpoints(path)
    assert np.diff(grid).max() <= 0.05
    np.testing.assert_allclose(instance.gridpoints, grid, rtol=0, atol=1e-12)
    assert isinstance(instance.compute_trajectory(), ta.ParametrizeSpline)
    assert instance.problem_data.gridpoints is not None
    np.testing.assert_allclose(instance.problem_data.gridpoints, grid, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "ss", [np.linspace(0, 1, 7), np.linspace(0, 12, 7), np.array([0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8])]
)
def test_grid_matches_toppra(ss):
    toppra = pytest.importorskip("toppra")
    _, way, vlim, _ = problem(1)
    path = ta.SplineInterpolator(ss, way)
    instance = algo.TOPPRA([constraint.JointVelocityConstraint(vlim)], path)
    reference = toppra.algorithm.TOPPRA(
        [toppra.constraint.JointVelocityConstraint(vlim)], toppra.SplineInterpolator(ss, way)
    )
    np.testing.assert_allclose(instance.gridpoints, reference.gridpoints)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("parametrizer", ["ParametrizeConstAccel", "ParametrizeSpline"])
def test_same_script_as_toppra(seed, parametrizer):
    toppra = pytest.importorskip("toppra")
    ref, (_, sd_ref, _, _), traj_ref = toppra_script(toppra, seed, parametrizer)
    instance, (_, sd, _, _), traj = toppra_script(ta, seed, parametrizer)
    np.testing.assert_allclose(instance.gridpoints, ref.gridpoints)
    np.testing.assert_allclose(sd, sd_ref, atol=1e-5)
    assert traj.duration == pytest.approx(traj_ref.duration, rel=1e-5)
    _, _, vlim, alim = problem(seed)
    np.testing.assert_allclose(peak_ratios(traj, vlim, alim), peak_ratios(traj_ref, vlim, alim), rtol=1e-3)
    u = np.linspace(0, 1, 2001)
    np.testing.assert_allclose(traj(u * traj.duration), traj_ref(u * traj_ref.duration), atol=1e-4)


@pytest.mark.parametrize("parametrizer", ["ParametrizeConstAccel", "QuinticSpline"])
def test_limit_enforcement_override(parametrizer):
    ss, way, vlim, alim = problem(0)
    path = ta.SplineInterpolator(ss, way)
    cs = [constraint.JointVelocityConstraint(vlim), constraint.JointAccelerationConstraint(alim)]
    unchecked = algo.TOPPRA(cs, path, parametrizer=parametrizer).compute_trajectory()
    instance = algo.TOPPRA(cs, path, parametrizer=parametrizer, limit_enforcement=True)
    assert instance.limit_enforcement.enabled and instance.limit_enforcement.max_iterations > 0
    assert instance.limit_enforcement.grid_refinements == 0
    traj = instance.compute_trajectory()
    assert instance.vegam.problem_data.limits_satisfied
    assert instance.problem_data.gridpoints is not None
    np.testing.assert_allclose(instance.problem_data.gridpoints, algo.toppra_gridpoints(path))
    assert max(peak_ratios(traj, vlim, alim)) <= 1 + 1e-3
    assert max(peak_ratios(unchecked, vlim, alim)) > 1 + 1e-4
    assert traj is not None
    assert unchecked is not None
    assert traj.duration >= unchecked.duration


def test_limit_enforcement_options_are_used_as_given():
    path = ta.SplineInterpolator([0, 1], [0, 1])
    cs = [constraint.JointVelocityConstraint([1])]
    opts = vegam.LimitEnforcementOptions(max_iterations=4, grid_refinements=1)
    instance = algo.TOPPRA(cs, path, limit_enforcement=opts)
    assert instance.limit_enforcement == opts
    with pytest.raises(TypeError):
        algo.TOPPRA(cs, path, limit_enforcement="on")


def test_limit_enforcement_warns_only_for_cubic_output(caplog):
    path = ta.SplineInterpolator([0, 1], [0, 1])
    cs = [constraint.JointVelocityConstraint([1])]
    with caplog.at_level(logging.WARNING, logger=algo.__name__):
        algo.TOPPRA(cs, path, parametrizer="QuinticSpline", limit_enforcement=True)
        assert not caplog.records
        algo.TOPPRA(cs, path, limit_enforcement=True)
    assert "ParametrizeSpline" in caplog.text


def test_grid_selection_override():
    ss, way, vlim, alim = problem(2)
    path = ta.SplineInterpolator(ss, way)
    cs = [constraint.JointVelocityConstraint(vlim), constraint.JointAccelerationConstraint(alim)]
    instance = algo.TOPPRA(cs, path, grid_selection="vegam")
    assert instance.grid_selection == "vegam"
    np.testing.assert_allclose(instance.gridpoints, vegam._vegam._default_gridpoints(path, False))
    # All genuine breakpoints with a nonzero q''' jump are preserved (not-a-knot
    # interior knots at the first and last interior positions are C3).
    for s in ss:
        if s == ss[0] or s == ss[-1]:
            assert s in instance.gridpoints
        else:
            jump = np.max(np.abs(path(s + 1e-9, 3) - path(s - 1e-9, 3)))
            if jump > 1e-6:
                assert np.any(np.isclose(instance.gridpoints, s, atol=1e-12))
    assert not set(ss[1:-1]) <= set(algo.toppra_gridpoints(path))
    assert instance.limit_enforcement.grid_refinements == vegam.LimitEnforcementOptions().grid_refinements
    assert not instance.limit_enforcement.enabled
    assert instance.compute_trajectory() is not None
    with pytest.raises(ValueError):
        algo.TOPPRA(cs, path, grid_selection="fine")
    grid = np.linspace(0, 1, 51)
    np.testing.assert_allclose(algo.TOPPRA(cs, path, gridpoints=grid, grid_selection="vegam").gridpoints, grid)


def test_vegam_overrides_match_native_api():
    ss, way, vlim, alim = problem(3)
    path = ta.SplineInterpolator(ss, way)
    cs = [constraint.JointVelocityConstraint(vlim), constraint.JointAccelerationConstraint(alim)]
    compat = algo.TOPPRA(
        cs, path, parametrizer="QuinticSpline", limit_enforcement=True, grid_selection="vegam"
    ).compute_trajectory()
    native = vegam.algorithm.TOPPRA(
        path, cs, vegam.PlanOptions(output=vegam.OutputType.QuinticSpline)
    ).compute_trajectory()
    assert compat is not None
    assert native is not None
    assert compat.duration == pytest.approx(native.duration, rel=1e-12)


@pytest.mark.parametrize("parametrizer", [None, "ParametrizeConstAccel", "QuinticSpline"])
def test_boundary_velocities(parametrizer):
    ss, way, vlim, alim = problem(2)
    path = ta.SplineInterpolator(ss, way)
    cs = [constraint.JointVelocityConstraint(vlim), constraint.JointAccelerationConstraint(alim)]
    instance = algo.TOPPRA(cs, path, parametrizer=parametrizer)
    rest = instance.compute_trajectory()
    sd_start, sd_end = (0.2 * np.min(np.max(vlim, axis=-1) / np.abs(path(s, 1))) for s in (ss[0], ss[-1]))
    moving = instance.compute_trajectory(sd_start, sd_end)
    assert rest is not None and moving is not None
    assert moving.duration < rest.duration
    np.testing.assert_allclose(moving(0, 1), sd_start * path(ss[0], 1), atol=1e-9)
    np.testing.assert_allclose(moving(moving.duration, 1), sd_end * path(ss[-1], 1), atol=1e-9)
    _, sd_vec, _ = instance.compute_parameterization(sd_start, sd_end)
    assert sd_vec is not None
    assert (sd_vec[0], sd_vec[-1]) == pytest.approx((sd_start, sd_end))
    # The velocities belong to the call, not to the solver.
    again = instance.compute_trajectory()
    assert again is not None and again.duration == pytest.approx(rest.duration, rel=1e-12)
    with pytest.raises(ValueError):
        instance.compute_parameterization(-1, 0)
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            instance.compute_parameterization(bad, 0)
        with pytest.raises(ValueError):
            instance.compute_parameterization(0, bad)


def test_desired_duration_needs_ends_at_rest():
    ss, way, vlim, _ = problem(2)
    instance = algo.TOPPRAsd([constraint.JointVelocityConstraint(vlim)], ta.SplineInterpolator(ss, way))
    instance.set_desired_duration(100.0)
    solver, ends = instance._vegam, instance._ends
    with pytest.raises(NotImplementedError):
        instance.compute_trajectory(0.1, 0)
    assert instance._vegam is solver and instance._ends == ends
    trajectory = instance.compute_trajectory()
    assert trajectory is not None and trajectory.duration == pytest.approx(100.0)


def test_unknown_arguments_are_rejected():
    ss, way, vlim, alim = problem(3)
    path = ta.SplineInterpolator(ss, way)
    with pytest.raises(ValueError):
        constraint.JointAccelerationConstraint(alim, discretization_scheme=2)
    with pytest.raises(ValueError):
        algo.TOPPRA([constraint.JointVelocityConstraint(vlim)], path, parametrizer="ParametrizeCubic")
    with pytest.raises(ValueError):
        algo.TOPPRA([constraint.JointVelocityConstraint(vlim)], path, gridpoints=np.linspace(0, 0.5, 11))


def test_failure_returns_none():
    ss, way, vlim, alim = problem(4)
    path = ta.SplineInterpolator(ss, way)
    instance = algo.TOPPRAsd([constraint.JointVelocityConstraint(vlim)], path)
    optimal = algo.TOPPRA([constraint.JointVelocityConstraint(vlim)], path).compute_trajectory()
    assert optimal is not None
    instance.set_desired_duration(0.5 * optimal.duration)
    assert instance.compute_trajectory() is None
    assert instance.problem_data.return_code != algo.ParameterizationReturnCode.Ok


def test_stationary_path_preserves_duration():
    path = ta.SplineInterpolator([0, 1], [2, 2])
    cs = [constraint.JointVelocityConstraint([1])]
    rest = algo.TOPPRA(cs, path).compute_trajectory()
    assert rest is not None and rest.duration == 0
    instance = algo.TOPPRAsd(cs, path)
    instance.set_desired_duration(3)
    trajectory = instance.compute_trajectory()
    assert trajectory is not None
    assert trajectory.duration == 3
    np.testing.assert_allclose(trajectory([0, 1, 3]), [[2], [2], [2]])


def test_desired_duration():
    ss, way, vlim, alim = problem(5)
    path = ta.SplineInterpolator(ss, way)
    cs = [constraint.JointVelocityConstraint(vlim), constraint.JointAccelerationConstraint(alim)]
    optimal = algo.TOPPRA(cs, path).compute_trajectory()
    instance = algo.TOPPRAsd(cs, path)
    with pytest.raises(ValueError):
        instance.compute_parameterization(0, 0)
    with pytest.raises(ValueError):
        instance.compute_trajectory(0, 0)
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            instance.set_desired_duration(bad)
    assert optimal is not None
    instance.set_desired_duration(1.5 * optimal.duration)
    _, sd, _ = instance.compute_parameterization(0, 0)
    assert sd is not None
    traj = instance.compute_trajectory()
    assert isinstance(traj, ta.ParametrizeSpline)
    assert traj.duration == pytest.approx(1.5 * optimal.duration, rel=1e-3)


def test_joint_torque():
    ss, way, vlim, alim = problem(6, dof=2)
    path = ta.SplineInterpolator(ss, way)
    mass = np.array([2.0, 0.5])
    inv_dyn = lambda q, qd, qdd: mass * qdd + 0.1 * qd**2  # noqa: E731
    tau = constraint.JointTorqueConstraint(inv_dyn, 3 * mass, np.zeros(2))
    assert tau.discretization_type == constraint.DiscretizationType.Collocation
    traj = algo.TOPPRA([constraint.JointVelocityConstraint(vlim), tau], path).compute_trajectory()
    assert traj is not None and traj.duration > 0
    assert constraint.JointTorqueConstraint(inv_dyn, 3 * mass, None).dof == 2
    # vegam does not model friction: a nonzero fs_coef is rejected, not ignored.
    with pytest.raises(ValueError, match="friction"):
        constraint.JointTorqueConstraint(inv_dyn, 3 * mass, np.full(2, 0.05))


def test_compat_solver_exposes_read_only_constraints():
    instance, _, _ = toppra_script(ta, 0, "ParametrizeConstAccel")
    assert instance.constraints is instance.vegam.constraints
    with pytest.raises(TypeError):
        instance.constraints[0] = instance.constraints[1]
