"""Behavior on inputs a production caller will eventually send."""

import numpy as np
import pytest

import vegam as ta
import vegam.algorithm as algo
import vegam.constraint as constraint
from vegam._vegam import _default_gridpoints as default_gridpoints


def limits(v, a, j=None):
    cs = [constraint.JointVelocity(v), constraint.JointAcceleration(a)]
    if j is not None:
        cs.append(constraint.JointJerk(j))
    return cs


def max_ratio(traj, lims, n=20001):
    ts = np.linspace(0, traj.duration, n)
    return max(np.max(np.abs(traj(ts, order)) / lim) for order, lim in zip((1, 2, 3), lims, strict=False))


def coarse_problem():
    """39 spline segments with one interval each: too coarse for one round
    of local tightening (``max_iterations=2``)."""
    rng = np.random.default_rng(2)
    waypoints = rng.uniform(-1, 1, (40, 6))
    path = ta.SplineInterpolator(waypoints, np.linspace(0, 1, 40), "clamped")
    lims = (np.full(6, 1.0), np.full(6, 10.0), np.full(6, 1000.0))
    return path, lims, np.linspace(0, 1, 40)


def test_toppra3_without_jerk_constraints():
    rng = np.random.default_rng(0)
    path = ta.SplineInterpolator(rng.uniform(-1, 1, (6, 3)), np.linspace(0, 1, 6), "clamped")
    v, a = np.full(3, 2.0), np.full(3, 5.0)
    instance = algo.TOPPRA3(path, limits(v, a), ta.PlanOptions(gridpoints=np.linspace(0, 1, 61)))
    traj = instance.compute_trajectory()
    assert traj is not None and instance.problem_data.limits_satisfied
    assert max_ratio(traj, (v, a)) <= 1 + 1e-3


@pytest.mark.parametrize("length", [1e-5, 1e-3, 1e4, 1e7])
def test_duration_does_not_depend_on_path_units(length):
    rng = np.random.default_rng(2)
    waypoints = rng.uniform(-1, 1, (6, 6))
    lims = (np.full(6, 2.0), np.full(6, 5.0), np.full(6, 30.0))
    durations = []
    for L in (1.0, length):
        # The default gridpoints as well: they follow the path interval.
        path = ta.SplineInterpolator(waypoints, np.linspace(0, L, 6), "clamped")
        instance = algo.TOPPRA3(path, limits(*lims))
        traj = instance.compute_trajectory()
        assert traj is not None
        assert len(instance.problem_data.gridpoints) < 400
        durations.append(traj.duration)
    assert durations[1] == pytest.approx(durations[0], rel=1e-3)


@pytest.mark.parametrize("slower", [1e-3, 1e3, 1e5])
def test_duration_scales_with_the_limits(slower):
    rng = np.random.default_rng(3)
    path = ta.SplineInterpolator(rng.uniform(-1, 1, (6, 6)), np.linspace(0, 1, 6), "clamped")
    v, a, j = np.full(6, 2.0), np.full(6, 5.0), np.full(6, 30.0)
    durations = []
    for k in (1.0, slower):
        instance = algo.TOPPRA3(
            path, limits(v / k, a / k**2, j / k**3), ta.PlanOptions(gridpoints=np.linspace(0, 1, 101))
        )
        traj = instance.compute_trajectory()
        assert traj is not None
        durations.append(traj.duration / k)
    assert durations[1] == pytest.approx(durations[0], rel=1e-3)


@pytest.mark.parametrize("cls", [algo.TOPPRA, algo.TOPPRA3])
def test_piecewise_linear_path_is_rejected_unless_blended(cls, expect_invalid_input):
    waypoints = np.array([[0.0, 0.0], [1.0, 0.2], [1.2, 1.0], [0.3, 1.4]])
    smooth = ta.SplineInterpolator(waypoints, np.arange(4.0), "natural")
    assert smooth.derivative_jump(1) < 1e-9 and smooth.derivative_jump(2) < 1e-9
    lims = (np.full(2, 1.0), np.full(2, 5.0), np.full(2, 50.0))
    cs = limits(*lims) if cls is algo.TOPPRA3 else limits(*lims[:2])
    # Straight segments between the waypoints, as a piecewise polynomial of
    # degree 1 (coefficients from the highest power).
    coefficients = [np.stack([waypoints[i + 1] - waypoints[i], waypoints[i]]) for i in range(3)]
    corners = ta.PiecewisePolyPath(coefficients, [0.0, 1.0, 2.0, 3.0])
    assert corners.derivative_jump(0) < 1e-12
    assert corners.derivative_jump(1) > 0.1
    instance = cls(corners, cs, ta.PlanOptions(gridpoints=np.linspace(0, 3, 121)))
    expect_invalid_input(instance, "first derivative of the path is discontinuous")
    grid = np.linspace(0, 3, 121)
    blended = cls(ta.smooth_path(corners, 0.02, grid), cs, ta.PlanOptions(gridpoints=grid))
    traj = blended.compute_trajectory()
    assert traj is not None
    ts = np.linspace(0, traj.duration, 20001)
    assert np.max(np.abs(np.diff(traj(ts, 1), axis=0))) <= 1.05 * 5.0 * ts[1]


def test_invalid_values_raise(expect_invalid_input):
    nan = float("nan")
    path = ta.SplineInterpolator([[0, 0], [1, 0.5], [0.5, 1]], [0, 0.5, 1], "clamped")
    one = np.ones(2)
    with pytest.raises(ValueError):
        constraint.JointVelocity([1.0, nan])
    with pytest.raises(ValueError):
        constraint.JointAcceleration([nan, 1.0])
    with pytest.raises(ValueError):
        constraint.JointJerk([1.0, nan])
    # Negative, crossed and missing limits, from toppra's and Ruckig's input checks.
    for make in (constraint.JointVelocity, constraint.JointAcceleration, constraint.JointJerk):
        for bad in ([1.0, -1.0], [[-1, -2], [-2, 2]], [1.2, None]):
            with pytest.raises(ValueError):
                make(bad)  # ty: ignore[invalid-argument-type]
    # Infinite limits mean no limit.
    instance = algo.TOPPRA3(path, limits([1.0, np.inf], [5.0, np.inf], [30.0, np.inf]))
    assert instance.compute_trajectory() is not None

    for bad in (lambda q, qd, qdd: np.zeros(3), lambda q, qd, qdd: np.full(2, nan)):
        torque = constraint.JointTorque(bad, np.stack([-5 * one, 5 * one], axis=1))
        instance = algo.TOPPRA(path, [constraint.JointVelocity(one), torque])
        expect_invalid_input(instance, "inverse dynamics returned")


def test_zero_limit_on_a_moving_joint_is_infeasible():
    path = ta.SplineInterpolator([[0, 0], [1, 0.5], [0.5, 1]], [0, 0.5, 1], "clamped")
    for cls, jerk in ((algo.TOPPRA, None), (algo.TOPPRA3, np.full(2, 30.0))):
        instance = cls(path, limits([1.0, 0.0], np.full(2, 5.0), jerk))
        assert instance.compute_trajectory() is None
        assert instance.problem_data.status == ta.ReturnCode.ERR_FAIL_CONTROLLABLE


def test_coarse_grid_is_refined():
    path, lims, grid = coarse_problem()
    instance = algo.TOPPRA3(
        path,
        limits(*lims),
        ta.strict_plan_options(
            gridpoints=grid,
            enforcement=ta.LimitEnforcementOptions(
                max_iterations=2, grid_refinements=3, uniform_slowdown=False, tolerance=1e-4
            ),
        ),
    )
    traj = instance.compute_trajectory()
    data = instance.problem_data
    assert traj is not None and data.limits_satisfied
    assert data.status == ta.ReturnCode.OK
    assert data.time_scaling == 1
    assert len(data.gridpoints) > 2 * len(grid)
    assert max_ratio(traj, lims) <= 1 + 2e-3


def test_small_excess_is_removed_by_a_small_slowdown():
    # After the solves allowed here, the output exceeds a limit by so little
    # that slowing down by less than 0.1% removes it: cheaper than doubling
    # the gridpoints.
    rng = np.random.default_rng(231)
    rng.integers(1, 7), rng.integers(4, 40)
    waypoints = rng.uniform(-1, 1, (23, 2)) * 10 ** rng.uniform(-1, 0.5)
    path = ta.SplineInterpolator(waypoints, np.linspace(0, 1, 23), "clamped")
    lims = (np.full(2, 3.0109474580482924), np.full(2, 2.969006047459732), np.full(2, 2227.545828728731))
    grid = np.linspace(0, 1, 55)
    instance = algo.TOPPRA3(
        path,
        limits(*lims),
        ta.strict_plan_options(
            gridpoints=grid,
            enforcement=ta.LimitEnforcementOptions(max_iterations=3, tolerance=1e-4, grid_refinements=3),
        ),
    )
    traj = instance.compute_trajectory()
    data = instance.problem_data
    assert traj is not None and data.limits_satisfied
    assert 1 < data.time_scaling <= 1.001
    assert len(data.gridpoints) < 2 * len(grid)
    assert max_ratio(traj, lims) <= 1 + 2e-3


def test_coarse_grid_without_refinement_is_slowed_down_or_reported():
    path, lims, grid = coarse_problem()
    strict = algo.TOPPRA3(
        path,
        limits(*lims),
        ta.PlanOptions(
            gridpoints=grid,
            enforcement=ta.LimitEnforcementOptions(max_iterations=2, grid_refinements=0, uniform_slowdown=False),
        ),
    )
    assert strict.compute_trajectory() is None
    data = strict.problem_data
    assert data.status == ta.ReturnCode.ERR_LIMITS_NOT_SATISFIED
    assert data.max_limit_ratio is not None
    assert not data.limits_satisfied and data.max_limit_ratio > 1 + 5e-4
    assert strict.compute_parameterization().status == ta.ReturnCode.ERR_LIMITS_NOT_SATISFIED

    slowed = algo.TOPPRA3(
        path,
        limits(*lims),
        ta.PlanOptions(gridpoints=grid, enforcement=ta.LimitEnforcementOptions(max_iterations=2, grid_refinements=0)),
    )
    traj = slowed.compute_trajectory()
    assert traj is not None and slowed.problem_data.limits_satisfied
    assert 1 < slowed.problem_data.time_scaling <= data.max_limit_ratio * (1 + 1e-3)
    assert 0.98 <= max_ratio(traj, lims) <= 1 + 2e-3


def test_slowdown_replaced_by_a_refinement_is_not_reported():
    # The coarse solve is slowed down by 1.00045 to satisfy limits, then
    # bisected to meet the tighter target duration; the discarded coarse
    # slow-down message must not appear in the refined result.
    rng = np.random.default_rng(231)
    rng.integers(1, 7), rng.integers(4, 40)  # the draws of the random test, in its order
    waypoints = rng.uniform(-1, 1, (23, 2)) * 10 ** rng.uniform(-1, 0.5)
    path = ta.SplineInterpolator(waypoints, np.linspace(0, 1, 23), "clamped")
    lims = (np.full(2, 3.0109474580482924), np.full(2, 2.969006047459732), np.full(2, 2227.545828728731))
    instance = algo.TOPPRA3(
        path,
        limits(*lims),
        ta.PlanOptions(
            gridpoints=np.linspace(0, 1, 55),
            duration=15.2,
            enforcement=ta.LimitEnforcementOptions(max_iterations=3),
        ),
    )
    traj = instance.compute_trajectory()
    data = instance.problem_data
    assert traj is not None and data.limits_satisfied
    assert len(data.gridpoints) > 55
    assert "bisected" in data.message
    assert (data.time_scaling > 1) == ("slowed down uniformly" in data.message)


def test_stress_case_with_a_tight_jerk_limit_on_one_joint():
    # Found by random stress testing: 39 spline segments on 100 intervals,
    # with a jerk limit of one joint only twice its acceleration limit, for
    # which the jerk refinement once found no feasible profile (the retry on
    # a finer grid that it needed then is tested in C++).
    rng = np.random.default_rng(98)
    rng.choice(4), rng.choice(6)  # the draws of the stress test, in its order
    amplitude = 10 ** rng.uniform(-3, 0.5)
    rng.choice(3)
    waypoints = rng.uniform(-1, 1, (40, 2)) * amplitude
    assert 0.95 < amplitude < 0.96
    path = ta.SplineInterpolator(waypoints, np.linspace(0, 1, 40), "natural")
    lims = (np.array([0.1003159, 0.11279793]), np.array([1.55213421, 0.62627802]), np.array([3.21318932, 58.53123952]))
    durations = []
    for grid in (np.linspace(0, 1, 101), None, np.linspace(0, 1, 1601)):
        instance = algo.TOPPRA3(path, limits(*lims), ta.PlanOptions(gridpoints=grid))
        traj = instance.compute_trajectory()
        data = instance.problem_data
        assert traj is not None and data.limits_satisfied
        assert data.time_scaling == 1
        assert max_ratio(traj, lims) <= 1 + 2e-3
        durations.append(traj.duration)
    # The motion is jerk-limited at every waypoint: the default gridpoints
    # (10 intervals per segment here) are within 2% of a grid four times
    # finer.
    assert durations[2] < durations[1] < 1.02 * durations[2]
    assert durations[1] < durations[0]


def test_default_gridpoints_follow_the_path_interval():
    waypoints = np.array([[0.0, 0.0], [1.0, 0.5], [0.5, 1.0], [0.0, 0.3]])
    path_counts = []
    toppra_counts = []
    for length in (1.0, 2000.0):
        path = ta.SplineInterpolator(waypoints, np.linspace(0, length, 4))
        path_counts.append(len(path.propose_gridpoints()))
        toppra_counts.append(len(default_gridpoints(path, False)))
    assert path_counts[0] == path_counts[1]
    assert toppra_counts[0] == toppra_counts[1]
    # An explicit maximum segment length is in units of the path parameter.
    assert len(path.propose_gridpoints(max_seg_length=1.0)) > 2000


def test_toppra3_default_gridpoints_follow_the_segments_of_the_path():
    rng = np.random.default_rng(4)
    waypoints = rng.uniform(-1, 1, (7, 6))
    lims = (np.full(6, 1.0), np.full(6, 5.0), np.full(6, 100.0))
    counts = []
    for length in (1.0, 2000.0):
        path = ta.SplineInterpolator(waypoints, np.linspace(0, length, 7))
        grid = default_gridpoints(path, True)
        # Compact, unit-invariant grid scaled by intrinsic turning (up to 15
        # intervals per segment, skipping not-a-knot zero-jump breakpoints).
        assert 40 <= len(grid) - 1 <= 90
        counts.append(len(grid) - 1)
        if length == 1.0:
            first_grid = grid
        else:
            np.testing.assert_allclose(grid / length, first_grid, atol=1e-12)
        instance = algo.TOPPRA3(path, limits(*lims), ta.strict_plan_options())
        np.testing.assert_allclose(instance.gridpoints, grid, rtol=1e-12)
        assert instance.compute_trajectory() is not None
        # Fixed endpoint refinement adds 8 geometric halving levels per end.
        used = len(instance.problem_data.gridpoints) - 1
        assert used == len(grid) - 1 + 16
        fast_instance = algo.TOPPRA3(path, limits(*lims))
        fast_grid = default_gridpoints(path, True, True)
        np.testing.assert_allclose(fast_instance.gridpoints, fast_grid, rtol=1e-12)
        assert len(fast_grid) <= len(grid)
        assert fast_instance.compute_trajectory() is not None
        assert len(fast_instance.problem_data.gridpoints) - 1 <= len(grid) - 1 + 12
    assert counts[0] == counts[1]
    # A straight move gets the minimum.
    line = ta.SplineInterpolator([[0.0, 0.0], [1.0, 2.0]], [0, 1])
    assert len(default_gridpoints(line, True)) - 1 == 40
    # Explicit intervals builds a uniform grid on the path interval.
    for cls, lim in ((algo.TOPPRA3, lims), (algo.TOPPRA, lims[:2])):
        uniform = cls(path, limits(*lim), ta.PlanOptions(intervals=200))
        assert len(uniform.gridpoints) >= 201
    # The default of TOPPRA is its curvature-adaptive proposal.
    second = algo.TOPPRA(path, limits(*lims[:2]))
    assert np.abs(grid[:, None] - second.gridpoints).min(axis=1).max() <= 1e-12 * grid[-1]
    assert len(second.gridpoints) >= 101
    np.testing.assert_allclose(second.gridpoints, default_gridpoints(path, False), rtol=1e-12)


def test_default_gridpoints_of_a_path_implemented_in_python():
    class Wave(ta.GeometricPath):
        """q = (sin(4 pi s), s): the derivative of the first joint goes from
        its peak to minus its peak four times, eight turns."""

        def __init__(self):
            super().__init__(2)

        def __call__(self, path_positions, order=0):
            s = np.asarray(path_positions, dtype=float)
            w = 4 * np.pi
            first = [np.sin(w * s), w * np.cos(w * s), -(w**2) * np.sin(w * s), -(w**3) * np.cos(w * s)][order]
            second = [s, np.ones_like(s), np.zeros_like(s), np.zeros_like(s)][order]
            return np.stack([first, second], axis=-1)

        @property
        def path_interval(self):
            return np.array([0.0, 1.0])

    path = Wave()
    grid = default_gridpoints(path, True)
    # 15 intervals per turn, and 15 more.
    assert abs(len(grid) - 1 - 15 * 9) <= 1
    np.testing.assert_allclose(np.diff(grid), 1 / (len(grid) - 1), rtol=1e-9)
    lims = (np.full(2, 1.0), np.full(2, 5.0), np.full(2, 100.0))
    instance = algo.TOPPRA3(path, limits(*lims))
    traj = instance.compute_trajectory()
    assert traj is not None and instance.problem_data.limits_satisfied
    fine = algo.TOPPRA3(path, limits(*lims), ta.PlanOptions(gridpoints=np.linspace(0, 1, 801))).compute_trajectory()
    assert fine is not None
    assert fine.duration < traj.duration < 1.01 * fine.duration


@pytest.mark.parametrize("parameterizer", ["ConstAccel", "QuinticSpline"])
def test_enforcement_is_on_by_default_and_checks_the_returned_trajectory(parameterizer):
    assert ta.LimitEnforcementOptions().max_iterations > 1
    rng = np.random.default_rng(5)
    path = ta.SplineInterpolator(rng.uniform(-1, 1, (12, 6)), np.linspace(0, 1, 12), "clamped")
    v, a = np.full(6, 1.0), np.full(6, 5.0)
    grid = np.linspace(0, 1, 101)
    raw = algo.TOPPRA(
        path,
        limits(v, a),
        ta.PlanOptions(
            gridpoints=grid,
            output=getattr(ta.OutputType, parameterizer),
            enforcement=ta.LimitEnforcementOptions(max_iterations=0),
        ),
    )
    unchecked = raw.compute_trajectory()
    assert max_ratio(unchecked, (v, a)) > 1.02
    instance = algo.TOPPRA(
        path, limits(v, a), ta.PlanOptions(gridpoints=grid, output=getattr(ta.OutputType, parameterizer))
    )
    traj = instance.compute_trajectory()
    assert instance.problem_data.limits_satisfied
    assert max_ratio(traj, (v, a)) <= 1 + 2e-3
    assert unchecked is not None
    assert traj is not None
    assert unchecked.duration <= traj.duration <= 1.25 * unchecked.duration


@pytest.mark.parametrize("jerk", [False, True])
def test_torque_limit_nearly_used_up_by_gravity(jerk):
    # Gravity alone takes up to 99.9% of the torque limits on the path: the
    # limit enforcement tightens the headroom it leaves, on finer gridpoints
    # where it has to be more than halved, without slowing the whole
    # trajectory down.
    inertia, gravity = np.array([2.0, 1.0, 0.5]), np.array([40.0, 15.0, 4.0])

    def inv_dyn(q, qd, qdd):
        return inertia * qdd + gravity * np.cos(q) + 0.3 * inertia * qd * np.roll(qd, 1)

    rng = np.random.default_rng(6)
    path = ta.SplineInterpolator(rng.uniform(-1.2, 1.2, (6, 3)), np.linspace(0, 1, 6))
    static = np.abs(gravity * np.cos(path(np.linspace(0, 1, 2001)))).max(axis=0)
    tau_max = static / 0.999
    constraints = [
        constraint.JointVelocity(3 * np.ones(3)),
        constraint.JointTorque(inv_dyn, tau_max),
    ]
    cls = algo.TOPPRA
    if jerk:
        constraints.append(constraint.JointJerk(400 * np.ones(3)))
        cls = algo.TOPPRA3
    instance = cls(path, constraints, ta.strict_plan_options(gridpoints=np.linspace(0, 1, 51)))
    traj = instance.compute_trajectory()
    assert traj is not None
    pd = instance.problem_data
    assert pd.limits_satisfied and pd.time_scaling == 1
    ts = np.linspace(0, traj.duration, 20001)
    tau = np.array([inv_dyn(*x) for x in zip(traj(ts), traj(ts, 1), traj(ts, 2), strict=False)])
    assert np.abs(tau / tau_max).max() <= 1 + 2e-4


def test_limit_ratios_of_each_bounded_quantity():
    # Joint 0 with limits around zero; the limits of the others exclude it.
    c = constraint.JointVelocity(np.array([[-1.0, 2.0], [0.5, 2.0], [-3.0, -1.0]]))
    zero = np.zeros(3)

    def ratios(*qd):
        each = c.limit_ratios(0.0, zero, np.array(qd, dtype=float), zero, zero)
        assert c.limit_ratios(0.0, zero, np.array(qd, dtype=float), zero, zero).max() == np.max(each)
        return each

    assert ratios(1, 1, -2) == pytest.approx([0.5, 0.5, 2 / 3])
    assert ratios(3, 0.25, -6) == pytest.approx([1.5, 2, 2])
    assert list(ratios(0, -1, 0)) == [0, np.inf, np.inf]
    # A constraint with one bounded quantity has one ratio.
    jerk = constraint.JointJerk(np.array([4.0]))
    assert jerk.limit_ratios(0.0, zero[:1], zero[:1], zero[:1], np.array([-6.0])) == pytest.approx([1.5])


@pytest.mark.parametrize(
    "make",
    [
        lambda path: algo.TOPPRA(path, []),
        lambda path: algo.TOPPRA3(path, []),
        lambda path: algo.TOPPRA(path, [constraint.JointVelocity(np.full(3, np.inf))]),
        # Jerk limits alone leave the path velocity unbounded when end accelerations are free.
        lambda path: algo.TOPPRA3(
            path,
            [constraint.JointJerk(np.full(3, 50.0))],
            options=ta.PlanOptions(toppra3=ta.TOPPRA3Options(zero_end_acceleration=False)),
        ),
    ],
)
def test_a_motion_that_no_constraint_bounds_is_an_error(make, expect_invalid_input):
    rng = np.random.default_rng(3)
    path = ta.SplineInterpolator(rng.uniform(-1, 1, (6, 3)), np.linspace(0, 1, 6))
    expect_invalid_input(make(path), "No constraint bounds the path velocity")
    # One limit that does is enough.
    bounded = algo.TOPPRA(path, [constraint.JointAcceleration(np.full(3, 5.0))]).compute_trajectory()
    assert bounded is not None and bounded.duration > 0.1
    # Tight-blend BlendedPath with acceleration limits only is also bounded.
    tight = ta.BlendedPath([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]], 1e-6)
    acc_only = algo.TOPPRA(tight, [constraint.JointAcceleration(np.full(2, 5.0))])
    traj = acc_only.compute_trajectory()
    assert traj is not None and acc_only.problem_data.limits_satisfied
    assert 5.5 < traj.duration < 6.0


def test_noisy_stationary_joint_does_not_inflate_custom_path_grid():
    class NoisyLine(ta.GeometricPath):
        def __init__(self):
            super().__init__(2)

        def __call__(self, path_positions, order=0):
            s = np.asarray(path_positions, dtype=float)
            if order == 0:
                return np.stack([s, np.zeros_like(s)], axis=-1)
            if order == 1:
                return np.stack([np.ones_like(s), 1e-15 * np.sin(1000.0 * s)], axis=-1)
            return np.zeros(s.shape + (2,))

        @property
        def path_interval(self):
            return np.array([0.0, 1.0])

    grid = default_gridpoints(NoisyLine(), True)
    assert len(grid) - 1 == 40


def test_peak_of_a_joint_next_to_another_at_its_limit():
    # In a blend of this path two joints take turns at the jerk limit: the
    # largest of their ratios has a kink there, and the peak of the joint
    # that takes over, 0.03% above the limit for 0.1 ms, lies next to it
    # between two samples of the limit check. The peaks are looked for
    # joint by joint.
    waypoints = np.random.default_rng(4).uniform(-1.5, 1.5, (8, 6))
    lims = (np.full(6, 2.0), np.full(6, 8.0), np.full(6, 80.0))
    instance = algo.TOPPRA3(ta.BlendedPath(waypoints, 1e-3), limits(*lims), ta.strict_plan_options())
    traj = instance.compute_trajectory()
    assert instance.problem_data.limits_satisfied
    assert max_ratio(traj, lims, 400001) <= 1 + 1.5e-4


def test_local_resolves_keep_the_limits():
    """The limit enforcement solves after the first one only re-solve near
    the changes. The output stays within the limits on dense samples."""
    rng = np.random.default_rng(3)
    waypoints = np.cumsum(rng.uniform(-0.15, 0.15, (40, 7)), axis=0)
    path = ta.BlendedPath(waypoints, tolerance=0.01)
    lims = (np.full(7, 2.0), np.full(7, 8.0), np.full(7, 100.0))
    instance = algo.TOPPRA3(path, limits(*lims))
    traj = instance.compute_trajectory()
    data = instance.problem_data
    assert traj is not None and data.limits_satisfied
    assert max_ratio(traj, lims) <= 1 + 3e-3


def test_limit_enforcement_enabled_and_verify_only():
    path, lims, grid = coarse_problem()
    disabled = algo.TOPPRA3(
        path, limits(*lims), ta.PlanOptions(gridpoints=grid, enforcement=ta.LimitEnforcementOptions(enabled=False))
    )
    assert disabled.compute_trajectory() is not None
    assert not disabled.problem_data.limits_satisfied
    assert disabled.problem_data.max_limit_ratio is None
    assert disabled.problem_data.limiting_constraint is None
    assert disabled.problem_data.limiting_position is None

    verify_only = algo.TOPPRA3(
        path,
        limits(*lims),
        ta.PlanOptions(
            gridpoints=grid,
            enforcement=ta.LimitEnforcementOptions(max_iterations=1, grid_refinements=0, uniform_slowdown=False),
        ),
    )
    assert verify_only.compute_trajectory() is None
    assert verify_only.problem_data.status == ta.ReturnCode.ERR_LIMITS_NOT_SATISFIED
    assert verify_only.problem_data.max_limit_ratio is not None
    assert verify_only.problem_data.max_limit_ratio > 1

    # With default grid_refinements and uniform_slowdown, max_iterations=1 still
    # checks each grid once and applies remedies rather than disabling enforcement.
    with_remedies = algo.TOPPRA3(
        path, limits(*lims), ta.PlanOptions(gridpoints=grid, enforcement=ta.LimitEnforcementOptions(max_iterations=1))
    )
    traj = with_remedies.compute_trajectory()
    assert traj is not None and with_remedies.problem_data.limits_satisfied
    assert len(with_remedies.problem_data.gridpoints) > len(grid) or with_remedies.problem_data.time_scaling > 1
    assert max_ratio(traj, lims) <= 1 + 2e-3
