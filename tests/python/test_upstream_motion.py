"""Rest-to-rest cases adapted to Vegam's fixed-path planner.

Sources: toppra 8a2a925, Ruckig 4b30fdc (test/test_target.cpp) and intrinsic-core
c51244a (intrinsic_motion_planning). tests/upstream.csv maps each upstream test to
the vegam test that covers it, or gives the reason it does not apply.
"""

from pathlib import Path

import numpy as np
import pytest

import vegam as vg
from vegam.constraint import JointAcceleration, JointJerk, JointVelocity


def check_motion(path, velocity, acceleration, jerk=None, **options):
    constraints = [JointVelocity(velocity), JointAcceleration(acceleration)]
    if jerk is not None:
        constraints.append(JointJerk(jerk))
    result = vg.plan(path, constraints, options=vg.fast_plan_options(**options))
    assert result.ok and result.data.limits_satisfied, result.data.message
    traj = result.trajectory
    ends = np.array([0.0, traj.duration])
    np.testing.assert_allclose(traj(ends), path(np.array(path.path_interval)), atol=1e-10, rtol=0)
    np.testing.assert_allclose(traj(ends, 1), 0, atol=1e-7)
    if jerk is not None:
        np.testing.assert_allclose(traj(ends, 2), 0, atol=1e-7)
    times = np.linspace(0.0, traj.duration, 10001)
    assert np.isfinite(traj(times)).all()
    scale = 1.0 + vg.fast_plan_options().enforcement.tolerance + 1e-4
    for order, limit in enumerate((velocity, acceleration, jerk), 1):
        if limit is not None:
            values = traj(times, order)
            bounds = np.asarray(limit)
            lower, upper = bounds.T if bounds.ndim == 2 else (-bounds, bounds)
            assert np.all(values >= lower * scale - 1e-10)
            assert np.all(values <= upper * scale + 1e-10)
    return traj


@pytest.mark.parametrize("kind", ["spline", "poly"])
def test_toppra_basic_retime(kind):
    rng = np.random.RandomState(1)
    if kind == "spline":
        path = vg.SplineInterpolator(rng.randn(5, 7), np.linspace(0, 1, 5))
    else:
        path = vg.PiecewisePolyPath([rng.randn(7, 3).T[::-1]], [0, 1])
    bounds = 10 * np.array([[-1, 1], [-1, 2], [-1, 4], [-3, 4], [-2, 4], [-3, 4], [-2, 5]])
    solver = vg.algorithm.TOPPRA(path, [JointVelocity(bounds), JointAcceleration(bounds)])
    data = solver.compute_parameterization()
    assert data.status == vg.ReturnCode.OK
    assert data.path_velocities.shape == data.gridpoints.shape
    np.testing.assert_array_equal(data.path_velocities[[0, -1]], 0)
    for sets in (data.controllable_sets, solver.compute_feasible_sets()):
        assert sets is not None
        assert np.all(np.isfinite(sets)) and np.all(sets >= 0)
    traj = solver.compute_trajectory()
    assert traj is not None
    np.testing.assert_allclose(traj(np.array([0, traj.duration]), 1), 0, atol=1e-7)


# (waypoints, velocity, acceleration, grids, requested durations)
ROBUSTNESS = {
    "small_joint_1": (
        np.repeat(
            np.array(
                [
                    -0.00038593,
                    0.00013093,
                    0.00064752,
                    0.00116383,
                    0.00167987,
                    0.00219563,
                    0.00271112,
                    0.00322633,
                    0.00374127,
                    0.00425594,
                ]
            )[:, None],
            3,
            axis=1,
        ),
        [100] * 3,
        [100] * 3,
        [51, 101],
        [0, 1],
    ),
    "small_joint_2": ([[0] * 3, [0, 1e-5, 0], [0] * 3], [100, 10000, 100], [100, 10000, 100], [51, 101], [0]),
    "small_joint_3": ([[0] * 3, [0, 1e-7, 0], [0] * 3], [100, 1000, 100], [100, 1000, 100], [51, 101], [0]),
    "issue26": (
        np.repeat(
            np.array(
                [
                    -3.85929168e-4,
                    -2.13610365e-4,
                    -4.13223272e-5,
                    1.30934967e-4,
                    3.03161539e-4,
                    4.75357412e-4,
                    6.47522605e-4,
                    8.19657141e-4,
                    9.91761041e-4,
                    1.16383433e-3,
                ]
            )[:, None],
            3,
            axis=1,
        ),
        [1000] * 3,
        [1000, 2000, 10000],
        [51, 101],
        [0, 1],
    ),
    "two_points_1": ([[0] * 3, [0, 1, 0]], [100] * 3, [100] * 3, [51, 101, 501], [0, 1]),
    "two_points_2": ([[0] * 3, [0, 1e-4, 0]], [100] * 3, [100] * 3, [51, 101, 1001], [0]),
}


@pytest.mark.parametrize(
    "case,n,duration",
    [(case, n, t) for case, (_, _, _, grids, durations) in ROBUSTNESS.items() for n in grids for t in durations],
)
def test_toppra_robustness(case, n, duration):
    points, v, a, _, _ = ROBUSTNESS[case]
    path = vg.SplineInterpolator(points, np.linspace(0, 1, len(points)), bc_type="clamped")
    traj = check_motion(path, v, a, gridpoints=np.linspace(0, 1, n), duration=duration)
    assert traj.duration > 0
    if duration:
        assert traj.duration == pytest.approx(duration)


def test_toppra_issue_198():
    rows = np.loadtxt(Path(__file__).with_name("toppra_issue_198.csv"), delimiter=",")
    path = vg.PiecewisePolyPath.cubic_hermite_spline(rows[:10], rows[10:20], np.linspace(0, 8.64159, 10))
    traj = check_motion(path, rows[20], rows[21:].T)
    # Include the original 50 instants in addition to the dense check.
    t = np.linspace(0, traj.duration, 50)
    assert np.all(np.abs(traj(t, 1)) < rows[20] * 1.001)
    assert np.all(traj(t, 2) > rows[21] * 1.001)
    assert np.all(traj(t, 2) < rows[22] * 1.001)


def test_toppra_complete_example():
    path = vg.PiecewisePolyPath.cubic_hermite_spline([[0, 0], [1, 2], [2, 0]], [[0, 0], [1, 1], [0, 0]], [0, 1, 2])
    traj = check_motion(path, [1, 0.5], [[-0.05, 0.2], [-0.1, 0.3]])
    for order in range(3):
        assert traj(np.linspace(0, traj.duration, 11), order).shape == (11, 2)


@pytest.mark.parametrize("limits_seed", [0, 1])
@pytest.mark.parametrize("path_seed", [1, 2])
def test_toppra_desired_duration(limits_seed, path_seed):
    rng = np.random.RandomState(limits_seed)
    path = vg.SplineInterpolator(np.random.RandomState(path_seed).randn(5, 5), np.linspace(0, 1, 5))
    traj = check_motion(path, 5 * rng.rand(5) + 0.1, 20 * rng.rand(5) + 0.1, duration=50)
    assert traj.duration == pytest.approx(50)
    s, sd, *_ = traj.eval_path_position(traj.times)
    assert np.sum(2 * np.diff(s) / (sd[1:] + sd[:-1])) == pytest.approx(50, abs=1e-3)


@pytest.mark.parametrize("n", [101, 501, 1001])
def test_toppra_tiny_reversal(n):
    path = vg.SplineInterpolator([0, 1e-8, 0], [0, 0.5, 1])
    traj = check_motion(path, [10], [4], gridpoints=np.linspace(0, 1, n))
    assert 0 < traj.duration < 9e-4
    np.testing.assert_allclose(traj(traj.time_at_path_position(0.5)), [1e-8], atol=1e-15)


@pytest.fixture
def toppra_cubic():
    return vg.SplineInterpolator([[0, 0], [1, 3], [2, 4], [0, 0]], [0, 1, 2, 3])


def test_toppra_issue_230(toppra_cubic):
    np.testing.assert_allclose(toppra_cubic(0.5), [0.3125, 1.5625])
    grid = np.linspace(0, 3, 10)
    x = np.array([0, 0.1, 0.2, 0.3, 0.5, 0.5, 0.3, 0.2, 0.1, 0])
    traj = vg.parameterizer.ConstAccel.from_squared_velocities(toppra_cubic, grid, x)
    # At an interior knot, acceleration comes from the following interval.
    u = np.diff(x) / (2 * np.diff(grid))
    expected = toppra_cubic(grid, 1) * np.append(u, u[-1])[:, None] + toppra_cubic(grid, 2) * x[:, None]
    np.testing.assert_allclose(traj(traj.times, 2), expected, atol=1e-10)
    for t, acc in zip(traj.times, expected, strict=True):
        np.testing.assert_allclose(traj(t, 2), acc, atol=1e-10)
    np.testing.assert_allclose(traj(traj.times), toppra_cubic(grid), atol=1e-10)
    np.testing.assert_allclose(traj(traj.times, 1), toppra_cubic(grid, 1) * np.sqrt(x[:, None]), atol=1e-10)


def test_toppra_hermite_grid():
    points = [[0, 0], [1, 1], [0, 2]]
    derivatives = [[1, 1], [0, 0], [1, 2]]
    path = vg.PiecewisePolyPath.cubic_hermite_spline(points, derivatives, [0, 0.5, 1])
    np.testing.assert_allclose(path([0, 0.5, 1]), points)
    np.testing.assert_allclose(path([0, 0.5, 1], 1), derivatives)
    expected = [0, 0.19341564, 0.48559671, 0.77777778, 0.97119342, 0.96021948, 0.7037037, 0.3484225, 0.05898491, 0]
    np.testing.assert_allclose(path(np.linspace(0, 1, 10))[:, 0], expected, atol=1e-8)
    for invalid in ([0], [0, -0.1, 1], [0, 0.1, 0.9]):
        with pytest.raises(ValueError):
            path.propose_gridpoints(initial_gridpoints=invalid)
    grid = path.propose_gridpoints(initial_gridpoints=[0, 0.1, 1])
    assert np.all(np.diff(grid) > 0) and np.isin([0, 0.1, 1], grid).all()


@pytest.mark.parametrize("start,end", [(0, 1), (1.5, 2.7)])
def test_toppra_grid(start, end):
    path = vg.SplineInterpolator([[0, 0.3, 0.5], [1, 2, 3], [0, 0.1, 0.2], [0, 0.5, 0]], np.linspace(start, end, 4))
    for grid in (
        path.propose_gridpoints(0.01),
        path.propose_gridpoints(1, min_nb_points=100),
        path.propose_gridpoints(max_iteration=2),
    ):
        np.testing.assert_array_equal(grid[[0, -1]], [start, end])
        assert len(grid) >= 100 and np.all(np.diff(grid) > 0) and float(np.max(np.diff(grid))) < 0.05


def test_toppra_polynomial():
    path = vg.PiecewisePolyPath([np.array([[0, 5], [3, 4], [2, 3], [1, -2]])], [0, 1])
    s = np.array([0, 0.5, 1])
    np.testing.assert_allclose(path(s), [[1, -2], [2.75, 1.125], [6, 10]])
    np.testing.assert_allclose(path(s, 1), [[2, 3], [5, 10.75], [8, 26]])
    np.testing.assert_allclose(path(s, 2), [[6, 8], [6, 23], [6, 38]])


@pytest.mark.parametrize("end,points,derivative", [(1, [[0, 1], [2, 3]], [2, 2]), (2, [[0, 1], [0, 3]], [0, 1])])
def test_toppra_two_knots(end, points, derivative):
    path = vg.SplineInterpolator(points, [0, end], bc_type="natural")
    np.testing.assert_allclose(path(end / 2, 1), derivative)
    np.testing.assert_allclose(path(0, 2), 0, atol=1e-12)


@pytest.mark.parametrize("dof", [1, 5])
def test_toppra_spline_shape(dof):
    path = vg.SplineInterpolator(np.tile([[1], [2], [3]], (1, dof)), [0, 0.3, 0.5])
    assert path.dof == dof
    np.testing.assert_array_equal(path.path_interval, [0, 0.5])
    for order in range(3):
        assert path(0, order).shape == (dof,)
        assert path(np.linspace(0, 0.5, 10), order).shape == (10, dof)


def test_toppra_reachable_speeds(toppra_cubic):
    """test_algorithm.cpp on the shared interpolation discretization."""
    ref = pytest.importorskip("toppra")
    grid = np.linspace(0, 3, 51)
    path = ref.SplineInterpolator([0, 1, 2, 3], [[0, 0], [1, 3], [2, 4], [0, 0]])
    limits = [
        ref.constraint.JointVelocityConstraint([1, 1]),
        ref.constraint.JointAccelerationConstraint(
            [0.2, 0.2], discretization_scheme=ref.constraint.DiscretizationType.Interpolation
        ),
    ]
    oracle = ref.algorithm.TOPPRA(limits, path, gridpoints=grid, solver_wrapper="seidel")
    _, sd, _, sets = oracle.compute_parameterization(0, 0, return_data=True)
    solver = vg.algorithm.TOPPRA(
        toppra_cubic,
        [JointVelocity([1, 1]), JointAcceleration([0.2, 0.2])],
        vg.PlanOptions(gridpoints=grid, enforcement=vg.LimitEnforcementOptions(max_iterations=0)),
    )
    data = solver.compute_parameterization()
    np.testing.assert_allclose(data.controllable_sets, sets, atol=1e-6)
    np.testing.assert_allclose(data.path_velocities**2, sd**2, atol=1e-6)
    feasible_sets = solver.compute_feasible_sets()
    assert feasible_sets is not None
    np.testing.assert_allclose(feasible_sets, oracle.compute_feasible_sets(), atol=1e-6)
    trajectory = solver.compute_trajectory()
    assert trajectory is not None
    assert trajectory.duration > 0
    np.testing.assert_allclose(trajectory([0, trajectory.duration]), [[0, 0], [0, 0]], atol=1e-10)


def test_toppra_piecewise_segments():
    coeff = np.repeat(np.array([[0], [1], [2], [3]]), 2, axis=1)
    path = vg.PiecewisePolyPath([coeff, coeff], [0, 1, 2])
    s = np.array([0.5, 1.2, 1.5])
    assert path.dof == 2
    np.testing.assert_array_equal(path.path_interval, [0, 2])
    for order, expected in enumerate(([4.25, 3.44, 4.25], [3, 2.4, 3], [2, 2, 2])):
        np.testing.assert_allclose(path(s, order), np.repeat(np.array(expected)[:, None], 2, axis=1))


@pytest.mark.parametrize("slope", [0.5, 2])
def test_toppra_simple_path(slope):
    path = vg.PiecewisePolyPath.cubic_hermite_spline([[0], [1], [1]], [[0], [slope], [0]], [0, 1, 2])
    np.testing.assert_allclose(path([0, 1, 2], 1)[:, 0], [0, slope, 0])
    np.testing.assert_allclose(path([0, 1, 2])[:, 0], [0, 1, 1])
    grid = np.linspace(0, 2, 200)
    assert np.max(np.abs(np.diff(path(grid, 1)[:, 0]))) < 0.1
    points = [[0, 0], [1, 2], [1, 2]]
    vector = vg.PiecewisePolyPath.cubic_hermite_spline(points, [[0, 0], [slope, 2 * slope], [0, 0]], [0, 1, 2])
    assert vector.dof == 2 and vector(grid, 1).shape == (200, 2)
    np.testing.assert_array_equal(vector.path_interval, [0, 2])
    np.testing.assert_allclose(vector([0, 1, 2]), points)


@pytest.mark.parametrize("dof", [1, 2, 6])
def test_toppra_joint_constraints(dof):
    if dof == 1:
        path = vg.PiecewisePolyPath([np.array([[3], [2], [1]])], [0, 1])
        v = a = [1]
    elif dof == 2:
        path = vg.PiecewisePolyPath([np.array([[0, 5], [3, 4], [2, -3], [1, -2]])], [0, 0.75])
        v = a = [[-1, 2], [-2, 2]]
    else:
        rng = np.random.RandomState(10)
        path = vg.SplineInterpolator(rng.randn(10, 6), np.linspace(0, 1, 10))
        a = rng.rand(6)
        v = 10 * a + 2
    check_motion(path, v, a)
    for constraint in (JointVelocity(v), JointAcceleration(a)):
        wrong = vg.SplineInterpolator([np.zeros(10), np.ones(10)])
        assert vg.plan(wrong, [constraint]).status == vg.ReturnCode.ERR_INVALID_INPUT


def test_toppra_varying_velocity():
    scipy = pytest.importorskip("scipy.interpolate")
    bounds = scipy.CubicSpline([0, 1, 2], [[[-1, 2]] * 2, [[-2, 3]] * 2, [[-1, 0]] * 2])
    constraint = JointVelocity(bounds, dof=2)
    path = vg.PiecewisePolyPath([np.array([[0, 5], [3, 4], [2, -3], [1, -2]])], [0, 2])
    for s in np.linspace(0, 2, 10):
        slope = path(s, 1)
        lower, upper = bounds(s).T
        np.testing.assert_allclose(constraint.limits_at(s), [lower, upper])
        # Largest feasible speed obtained from the signed joint inequalities.
        speed = min(np.where(slope > 0, upper, lower) / slope)
        if speed > 0:
            assert constraint.limit_ratios(s, path(s), slope * speed).max() == pytest.approx(1)


def test_toppra_second_order_dynamics():
    rng = np.random.RandomState(0)
    path = vg.SplineInterpolator(rng.randn(4, 2), [0, 1, 2, 4])

    def dynamics(q, qd, qdd):
        x, y = q
        mass = np.array([[np.sin(x), 0], [np.cos(y), x + y]])
        quadratic = np.array([[[np.sin(2 * x), 1], [0, 2]], [[0, 3], [y * y, x]]])
        return mass @ qdd + qd @ quadratic.dot(qd) + [x * y, 0]

    torque = vg.constraint.JointTorque(dynamics, [10, 20])
    result = vg.plan(path, [torque, JointVelocity([2, 2]), JointAcceleration([10, 10])])
    assert result.ok, result.data.message
    traj = result.trajectory
    t = np.linspace(0, traj.duration, 1001)
    for q, qd, qdd in zip(traj(t), traj(t, 1), traj(t, 2), strict=True):
        effort = dynamics(q, qd, qdd)
        assert np.all(np.abs(effort) <= np.array([10, 20]) * 1.0001)


@pytest.mark.parametrize(
    "start,end,limits,optimal,time,position",
    [
        ([0], [1], [1], 3.1748021039, 3.1748 / 2, [0.5]),
        ([0, -2, 0], [1, -3, 2], [1] * 3, 4, 1, [1 / 12, -2 - 1 / 12, 1 / 6]),
        ([0, -2, 0], [10, -3, 2], [10, 2, 1], 4, 1, [10 / 12, -2 - 1 / 12, 1 / 6]),
    ],
)
def test_ruckig_phase_motion(start, end, limits, optimal, time, position):
    path = vg.SplineInterpolator([start, end], [0, 1])
    traj = check_motion(path, limits, limits, limits)
    # TOPPRA3 approximates the analytic S-curve. Use Vegam's near-optimality
    # budget and allow 1% of each joint's travel at the reference instant.
    assert optimal * 0.999 <= traj.duration <= optimal * 1.02
    delta = np.subtract(end, start)
    assert np.all(np.abs(traj(time) - position) <= 0.01 * np.abs(delta) + 1e-10)
    progress = (traj(np.linspace(0, traj.duration, 101)) - start) / delta
    np.testing.assert_allclose(progress - progress[:, :1], 0, atol=1e-10)


@pytest.mark.parametrize("jerk_limited", [True, False])
def test_ruckig_random_straight_lines(jerk_limited):
    """Adapt position-random-3 and position-second-random-3 to rest-to-rest motion."""
    ruckig = pytest.importorskip("ruckig")
    rng = np.random.default_rng(42)
    solver = ruckig.Ruckig(1)
    for _ in range(256):
        start, end = rng.normal(0, 4, (2, 3))
        v, a, j = rng.uniform(0.08, 16, (3, 3))
        traj = check_motion(vg.SplineInterpolator([start, end]), v, a, j if jerk_limited else None)

        # q(s) = start + s * (end - start). Project onto s so Ruckig
        # optimizes the same path even when different joints bind each limit.
        distance = np.abs(end - start)
        motion = ruckig.InputParameter(1)
        motion.target_position = [1.0]
        motion.max_velocity = [min(v / distance)]
        motion.max_acceleration = [min(a / distance)]
        if jerk_limited:
            motion.max_jerk = [min(j / distance)]
        reference = ruckig.Trajectory(1)
        assert solver.calculate(motion, reference) == ruckig.Result.Working
        assert 0.999 <= traj.duration / reference.duration <= 1.02


@pytest.mark.parametrize("kind", ["high", "direction", "integer", "cycle"])
def test_ruckig_random_limits(kind):
    """Additional rest-to-rest variants from test_target.cpp."""
    rng = np.random.default_rng(42)
    for _ in range(64):
        start, end = rng.normal(0, 4, (2, 3))
        v, a, j = rng.uniform(0.08, 16, (3, 3))
        if kind == "high":
            v, a, j = rng.uniform(10, 1e6, (3, 3))
        elif kind == "direction":
            v = np.column_stack((rng.uniform(-16, -0.08, 3), v))
            a = np.column_stack((rng.uniform(-16, -0.08, 3), a))
        elif kind == "integer":
            start, end = rng.integers(-1, 2, (2, 3))
            v, a, j = rng.integers(1, 3, (3, 3))
        cycle = 0.005 if kind == "cycle" else None
        path = vg.SplineInterpolator([start, end], [0, 1])
        traj = check_motion(path, v, a, j, cycle_time=cycle)
        assert (traj.duration == 0) == np.array_equal(start, end)
        if cycle:
            assert traj.duration / cycle == pytest.approx(round(traj.duration / cycle), abs=1e-7, rel=0)
        np.testing.assert_allclose(traj(np.array([0, traj.duration])), [start, end], atol=1e-9)


@pytest.mark.parametrize("fixed", [True, False])
def test_ruckig_zero_limits(fixed):
    path = vg.SplineInterpolator([[0, -2, 0], [1, -3, 0 if fixed else 1]])
    result = vg.plan(path, [JointVelocity([1] * 3), JointAcceleration([1, 1, 0]), JointJerk([1, 1, 0])])
    assert result.ok == fixed
    if fixed:
        assert np.all(result.trajectory(np.linspace(0, result.trajectory.duration, 51))[:, 2] == 0)
    else:
        assert result.trajectory is None


UR_END = [1.13851, -1.06023, 1.04918, -0.658946, -1.29353, -0.322911]
UR_V = [0.6] * 3 + [0.4] * 3
HOME = [0, -2, 2, 0, 0, 0]
SERVICE_TARGET = [-0.9, 0.4, -0.1194, -0.705302, 0.673298, -1.554707]
UR = [1.27778, -1.58980, 1.81571, -1.78568, -1.57508, -0.28733]
AGILUS = np.array([-0.10, 0.48, -1.36, -0.77, 0.83, -1.0])
TARGET = [1.1916, -1.47557, 1.94578, -1.78062, -1.02402, -0.450498]


# Intrinsic's TOPP fixture runs each move with unbounded jerk (its OSS build)
# and with a jerk limit of 200 rad/s^3 (its jerk-limited solver).
@pytest.mark.parametrize(
    "points",
    [
        [UR, TARGET],
        [UR, TARGET, UR_END],
        [HOME, SERVICE_TARGET],
        [AGILUS, SERVICE_TARGET],
        [HOME, [1.1916, -1.47557, -1.94578, -1.78062, -1.02402, -0.450498], UR_END],
        [AGILUS, AGILUS + 1e-5],
        [AGILUS, AGILUS, TARGET],
        [AGILUS, AGILUS + 1e-3, TARGET],
    ],
    ids=[
        "single",
        "multiple",
        "service-single",
        "specified-start",
        "service-multiple",
        "near-hold",
        "duplicate",
        "close",
    ],
)
@pytest.mark.parametrize("jerk", [None, 200], ids=["unbounded-jerk", "jerk-200"])
def test_intrinsic_joint_move(points, jerk):
    path = vg.SplineInterpolator(points)
    traj = check_motion(path, UR_V, [2] * 6, None if jerk is None else [jerk] * 6)
    np.testing.assert_allclose(traj(np.array([0, traj.duration])), [points[0], points[-1]], atol=1e-9, rtol=0)
    assert traj.duration > 0


@pytest.mark.parametrize(
    "upper", [[4, 0.8, 2, 4, 4, 4], [4, 0.8, 1.9, 4, 4, 4], [1.2, 0.8, 2, 4, 4, 4], [4] * 5, [-4] * 6]
)
def test_intrinsic_position_limits(upper):
    path = vg.BlendedPath([UR, TARGET, UR_END], tolerance=0.01)
    opts = vg.PathSmoothingOptions()
    opts.lower_bound = [-3, -3, -2, -3, -3, -3]
    opts.upper_bound = upper
    # A zero deviation checks the position bounds of the path (on the default grid).
    grid = vg._vegam._default_gridpoints(path, False)
    if upper == [4, 0.8, 2, 4, 4, 4]:
        checked = vg.smooth_path(path, 0, grid, opts)
        result = vg.plan(checked, [JointVelocity(UR_V), JointAcceleration([2] * 6)])
        assert result.ok, result.data.message
        q = result.trajectory(np.linspace(0, result.trajectory.duration, 10001))
        assert opts.lower_bound is not None
        assert np.all(q >= opts.lower_bound) and np.all(q <= upper)
    else:
        with pytest.raises(ValueError):
            vg.smooth_path(path, 0, grid, opts)


def test_intrinsic_changing_acceleration():
    path = vg.SplineInterpolator([UR, TARGET, UR_END])
    split = path.waypoint_positions[1]
    acc = JointAcceleration([2] * 6, scale=lambda s: 1 if s <= split else 2)
    result = vg.plan(path, [JointVelocity(UR_V), acc])
    assert result.ok, result.data.message
    traj = result.trajectory
    t = np.linspace(0, traj.duration, 10001)
    s = traj.eval_path_position(t)[0]
    assert np.all(np.abs(traj(t, 2)) <= np.where(s <= split, 2, 4)[:, None] * 1.0001)
    np.testing.assert_allclose(traj(traj.duration), UR_END, atol=1e-8)


@pytest.mark.parametrize("cap", [0.6, 0, -0.6])
def test_intrinsic_cartesian_limits(cap):
    # Identity differential kinematics isolate the retimer from robot IK.
    path = vg.SplineInterpolator([UR, TARGET, UR_END])
    split = path.waypoint_positions[1]
    if cap < 0:
        with pytest.raises(ValueError):
            vg.constraint.ToolVelocityNorm(lambda q, qd: qd[:3], cap)
        return
    constraints = [JointVelocity(UR_V), JointAcceleration([2] * 6)]
    for axes, velocity, acceleration in [(slice(0, 3), cap, 2), (slice(3, 6), 1, 5)]:
        for make, bound in [
            (vg.constraint.ToolVelocityNorm, velocity),
            (vg.constraint.ToolAccelerationNorm, acceleration),
        ]:
            limit = make(
                lambda *args, axes=axes: args[-1][axes], lambda s, bound=bound: bound if s >= split else np.inf
            )
            constraints.append(limit)
    result = vg.plan(path, constraints)
    if not cap:
        assert not result.ok and result.trajectory is None
        return
    assert result.ok, result.data.message
    traj = result.trajectory
    times = np.linspace(traj.time_at_path_position(split), traj.duration, 10001)
    for order, translation, rotation in [(1, 0.6, 1), (2, 2, 5)]:
        values = traj(times, order)
        assert np.max(np.linalg.norm(values[:, :3], axis=1)) <= translation * 1.0001
        assert np.max(np.linalg.norm(values[:, 3:], axis=1)) <= rotation * 1.0001


def test_intrinsic_joint_inversion():
    path = vg.SplineInterpolator([UR, TARGET, UR], [0, 0.5, 1])
    traj = check_motion(path, UR_V, [2] * 6)
    assert traj.duration > 0
    turn = traj.time_at_path_position(0.5)
    np.testing.assert_allclose(traj(turn), TARGET, atol=1e-9)
    np.testing.assert_allclose(traj(turn, 1), 0, atol=1e-7)


def test_intrinsic_joint_curve():
    path = vg.BlendedPath([UR, TARGET, UR_END], tolerance=0.1)
    traj = check_motion(path, UR_V, [2] * 6)
    assert np.max(np.abs(traj(traj.time_at_path_position(path.waypoint_positions[1])) - TARGET)) <= 0.1 + 1e-12
