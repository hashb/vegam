"""Tests of the toppra-compatible Python API."""

import importlib.metadata
import pathlib
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
import pytest

import vegam as ta
import vegam.algorithm as algo
import vegam.constraint as constraint


def random_path(dof=4, n=6, seed=0):
    rng = np.random.default_rng(seed)
    return ta.SplineInterpolator(rng.standard_normal((n, dof)), np.linspace(0, 1, n))


def test_spline_interpolator():
    ss = np.array([0, 0.3, 0.5, 1.0])
    way = np.array([[0, 1], [1, 0], [2, 2], [0, 0]], dtype=float)
    for bc in [
        "not-a-knot",
        "clamped",
        "natural",
        ((1, [1, 0]), (2, [0, 0])),
        ta.BoundaryCond("clamped"),
        ta.BoundaryCond(ta.BoundaryCond.Type.Clamped),
        (ta.BoundaryCond("clamped"), ta.BoundaryCond(2, [0.0, 0.0])),
    ]:
        path = ta.SplineInterpolator(way, ss, bc_type=bc)
        assert path.dof == 2
        assert isinstance(path, ta.GeometricPath)
        assert isinstance(path.breakpoints, np.ndarray)
        assert path.length == pytest.approx(1.0)
        assert not hasattr(path, "duration")
        assert not hasattr(path, "get_duration")
        assert not hasattr(path, "get_dof")
        np.testing.assert_allclose(path(ss), way, atol=1e-12)
        np.testing.assert_allclose(path.path_interval, [0, 1])
        assert path(0.4).shape == (2,)
        assert path(np.linspace(0, 1, 7), 2).shape == (7, 2)
        assert path.evalddd(0.4).shape == (2,)
    # Omitting path_positions defaults to normalized chord-length knots on [0, 1].
    auto = ta.SplineInterpolator(way, bc_type="clamped")
    np.testing.assert_allclose(auto.path_interval, [0, 1])
    np.testing.assert_allclose(auto(auto.waypoint_positions), way, atol=1e-12)
    with pytest.raises(ValueError):
        ta.SplineInterpolator(way, ss, bc_type=123)  # ty: ignore[invalid-argument-type]
    path = ta.SplineInterpolator(way, ss, bc_type="clamped")
    np.testing.assert_allclose(path(np.array([0.0, 1.0]), 1), 0, atol=1e-12)


def test_spline_from_strided_waypoints():
    way = np.arange(24.0).reshape(4, 6)[::-1, ::2]
    way.setflags(write=False)
    ss = np.array([0.0, 0.2, 0.8, 1.0])
    start = ta.BoundaryCond(1, [1.0, 2.0, 3.0])
    end = ta.BoundaryCond("natural")
    reference = ta.PiecewisePolyPath.cubic_spline(list(way), ss, start, end)
    path = ta.SplineInterpolator(way, ss, bc_type=(start, end))
    np.testing.assert_allclose(path.coefficients, reference.coefficients, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(path.waypoint_positions, ss)


def test_chord_length_spline_ends_exactly_at_one():
    # 49 * (1 / 49) != 1.0; the default knots must still end at exactly s = 1.
    for length in (49.0, 98.0, 103.0, 197.0):
        wp = np.array([[0.0], [length]])
        for path in (ta.SplineInterpolator(wp), ta.PiecewisePolyPath.cubic_spline(wp)):
            assert path.path_interval[1] == 1.0
            np.testing.assert_allclose(path(np.array([1.0]), 1), [[length]], rtol=1e-12)


def test_native_paths_refuse_reinitialization():
    # A trajectory may share the path's C++ object, so it must not be rebuilt in place.
    rng = np.random.default_rng(3)
    spline = ta.SplineInterpolator(rng.normal(size=(5, 3)))
    coefficients = spline.coefficients.copy()
    with pytest.raises(TypeError, match="already initialized"):
        spline.__init__(rng.normal(size=(7, 2)))
    assert spline.dof == 3
    np.testing.assert_array_equal(spline.coefficients, coefficients)
    blended = ta.BlendedPath(rng.normal(size=(5, 3)), 0.01)
    with pytest.raises(TypeError, match="already initialized"):
        blended.__init__(rng.normal(size=(5, 3)), 0.01)


def test_bulk_path_inputs_and_outputs_are_independent():
    rng = np.random.default_rng(72)
    wp = rng.normal(size=(19, 6))[::-2, ::2]
    wp.setflags(write=False)
    ss = np.linspace(0, 1, len(wp))
    spline = ta.PiecewisePolyPath.cubic_spline(wp, ss)
    coeff = np.asfortranarray(spline.coefficients)
    raw = ta.PiecewisePolyPath(coeff, ss)
    coeff[:] = 0
    np.testing.assert_allclose(raw(ss), wp, atol=1e-12)

    blend = ta.BlendedPath(wp, 0.1)
    reference = ta.PiecewisePolyPath.blended_waypoints(list(wp), 0.1)
    np.testing.assert_allclose(blend.coefficients, reference.coefficients, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(blend.waypoint_positions, reference.waypoint_positions, rtol=0, atol=1e-12)
    kept, indices = ta.remove_duplicate_waypoints(wp, return_indices=True)
    np.testing.assert_array_equal(kept, wp)
    np.testing.assert_array_equal(indices, np.arange(len(wp)))
    assert indices.dtype == np.intp

    samples = raw(ss)
    assert samples.flags.c_contiguous
    samples[:] = 0
    np.testing.assert_allclose(raw(ss), wp, atol=1e-12)

    with pytest.raises(TypeError):
        ta.PiecewisePolyPath.cubic_spline(None)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError):
        ta.PiecewisePolyPath(  # ty: ignore[no-matching-overload]
            waypoints=wp, path_positions=ss, bc_start=ta.BoundaryCond(), bc_end=ta.BoundaryCond()
        )

    # Degree-6 blended path evaluated via fused trajectory paths (including outside [0, duration]).
    traj = ta.parameterizer.ConstAccel(blend, np.linspace(0, blend.length, 21), np.ones(21))
    probe = np.array([-0.1, 0.0, 0.5 * traj.duration, traj.duration, traj.duration + 0.1])
    q, qd, qdd, qddd = traj.eval_derivatives(probe)
    for order, arr in enumerate((q, qd, qdd, qddd)):
        np.testing.assert_allclose(traj(probe, order), arr, atol=1e-12)
        for ti, row in zip(probe, arr, strict=False):
            np.testing.assert_allclose(traj(float(ti), order), row, atol=1e-12)


def test_spline_matches_scipy():
    scipy_interpolate = pytest.importorskip("scipy.interpolate")
    rng = np.random.default_rng(1)
    ss = np.sort(rng.uniform(0, 2, 7))
    way = rng.standard_normal((7, 3))
    ts = np.linspace(ss[0], ss[-1], 101)
    # The mixed end conditions are from toppra's test_cubic_spline.cpp.
    for bc in ["not-a-knot", "clamped", "natural", ("natural", "clamped")]:
        ref = scipy_interpolate.CubicSpline(ss, way, bc_type=bc)
        path = ta.SplineInterpolator(way, ss, bc_type=bc)
        for order in range(4):
            np.testing.assert_allclose(path(ts, order), ref(ts, order), atol=1e-9)


def test_segment():
    rng = np.random.default_rng(4)
    path = ta.SplineInterpolator(rng.standard_normal((6, 3)), np.linspace(0, 2, 6))
    part = path.segment(0.3, 1.7)
    np.testing.assert_allclose(part.path_interval, [0.3, 1.7])
    assert isinstance(part.breakpoints, np.ndarray)
    np.testing.assert_allclose(part.breakpoints, [0.3, 0.4, 0.8, 1.2, 1.6, 1.7])
    ss = np.linspace(0.3, 1.7, 57)
    for order in range(3):
        np.testing.assert_allclose(part(ss, order), path(ss, order), atol=1e-10)
    with pytest.raises(ValueError):
        path.segment(1.0, 0.5)
    with pytest.raises(ValueError):
        path.segment(0.5, 2.5)


def test_python_defined_path():
    assert not hasattr(ta, "AbstractGeometricPath")

    class Line(ta.GeometricPath):
        def __init__(self):
            super().__init__(2)

        def __call__(self, path_positions, order=0):
            s = np.asarray(path_positions, dtype=float)
            d = np.array([1.0, 0.5])
            if order == 0:
                return np.multiply.outer(s, d)
            if order == 1:
                return np.multiply.outer(np.ones_like(s), d)
            return np.multiply.outer(np.zeros_like(s), d)

        @property
        def path_interval(self):
            return np.array([0.0, 1.0])

    path = Line()
    assert path.length == pytest.approx(1.0)
    np.testing.assert_allclose(path.evalddd(0.5), [0.0, 0.0])
    vlim = np.array([1.0, 1.0])
    alim = np.array([2.0, 2.0])
    instance = algo.TOPPRA(
        path,
        [constraint.JointVelocity(vlim), constraint.JointAcceleration(alim)],
        ta.PlanOptions(gridpoints=np.linspace(0, 1, 201)),
    )
    traj = instance.compute_trajectory()
    # bang-coast-bang with sd <= 1, sdd <= 2 over a unit path
    assert traj is not None
    assert traj.duration == pytest.approx(1.5, rel=5e-3)

    # Unimplemented GeometricPath subclass raises NotImplementedError (not infinite recursion).
    class IncompletePath(ta.GeometricPath):
        def __init__(self):
            super().__init__(2)

    bad = IncompletePath()
    with pytest.raises(NotImplementedError):
        bad(0.5)
    with pytest.raises(NotImplementedError):
        _ = bad.path_interval


def test_single_joint_custom_path_accepts_scalar_and_flat_results():
    class Line(ta.GeometricPath):
        path_interval = (0.0, 1.0)

        def __call__(self, path_positions, order=0):
            s = path_positions
            if order == 0:
                return s
            return np.ones_like(s) if order == 1 else np.zeros_like(s)

    path = Line(1)
    np.testing.assert_array_equal(path.eval(0.25), [0.25])
    np.testing.assert_array_equal(path.evald(0.25), [1.0])
    for s in ([], [0.25], [0.0, 0.5, 1.0]):
        np.testing.assert_array_equal(path.eval(s), np.asarray(s)[:, None])
        np.testing.assert_array_equal(path.evald(s), np.ones((len(s), 1)))
    limits = [constraint.JointVelocity([1.0]), constraint.JointAcceleration([2.0])]
    result = ta.plan(path, limits)
    assert result.trajectory.duration == pytest.approx(1.5, rel=5e-3)
    np.testing.assert_allclose(result.trajectory([0, result.trajectory.duration]), [[0], [1]])


def test_custom_path_rejects_transposed_and_flattened_batches():
    class BadShape(ta.GeometricPath):
        def __call__(self, path_positions, order=0):
            s = path_positions
            return np.zeros((1, len(s))) if self.dof == 1 else np.zeros(len(s) * self.dof)

    for dof in (1, 2):
        with pytest.raises(ValueError, match="expected shape"):
            BadShape(dof).eval([0.0, 0.5, 1.0])


def test_default_gridpoints_match_the_cpp_algorithms():
    # Without gridpoints, the Python classes use the gridpoints that the C++
    # algorithms (and vegam.plan) choose, so that all three give one result.
    path = random_path(dof=6, n=6, seed=2)
    cons = [constraint.JointVelocity(2 * np.ones(6)), constraint.JointAcceleration(8 * np.ones(6))]
    instance = algo.TOPPRA(path, cons)
    assert instance.compute_trajectory() is not None
    core = ta._vegam.TOPPRA(path, cons)
    assert core.compute_path_parameterization() == ta.ReturnCode.OK
    np.testing.assert_allclose(
        instance.problem_data.gridpoints, core.parameterization_data.gridpoints, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        instance.problem_data.gridpoints, ta.plan(path, cons).data.gridpoints, rtol=0, atol=1e-12
    )
    jerk = cons + [constraint.JointJerk(80 * np.ones(6))]
    instance3 = algo.TOPPRA3(path, jerk)
    assert not isinstance(instance3, algo.TOPPRA)
    assert isinstance(instance3, algo.PathParameterizationAlgorithm)
    assert instance3.compute_trajectory() is not None
    core3 = ta._vegam.TOPPRA3(path, jerk)
    assert core3.compute_path_parameterization() == ta.ReturnCode.OK
    np.testing.assert_allclose(
        instance3.problem_data.gridpoints, core3.parameterization_data.gridpoints, rtol=0, atol=1e-12
    )


def test_compute_parameterization_outputs():
    path = random_path()
    vlim = np.ones(4)
    instance = algo.TOPPRA(path, [constraint.JointVelocity(vlim), constraint.JointAcceleration(2 * vlim)])
    data = instance.compute_parameterization()
    assert isinstance(data, ta.ParameterizationData)
    N = len(instance.gridpoints) - 1
    sd = data.path_velocities
    K = data.controllable_sets
    assert sd.shape == (N + 1,) and K.shape == (N + 1, 2)
    assert sd[0] == 0 and sd[-1] == 0
    assert data.status == ta.ReturnCode.OK
    assert np.all(sd**2 <= K[:, 1] + 1e-9)
    X = instance.compute_feasible_sets()
    assert X is not None
    assert X.shape == (N + 1, 2)
    assert np.all(K[:, 1] <= X[:, 1] + 1e-9)


def test_remove_duplicate_waypoints():
    wp = np.array([[0.0, 0], [0, 0], [1, 1], [1, 1 + 1e-9], [2, 0], [2, 1e-13]])
    kept, idx = ta.remove_duplicate_waypoints(wp, return_indices=True)
    np.testing.assert_array_equal(idx, [0, 2, 3, 4, 5])
    np.testing.assert_array_equal(kept, wp[idx])
    np.testing.assert_array_equal(ta.remove_duplicate_waypoints(wp, 1e-6), wp[[0, 2, 5]])
    # Per-joint tolerances.
    close = np.array([[0.0, 0], [0.05, 0.5], [1, 1]])
    assert len(ta.remove_duplicate_waypoints(close, [0.1, 1.0])) == 2
    assert len(ta.remove_duplicate_waypoints(close, [1.0, 0.1])) == 3
    # One-dimensional waypoints stay one-dimensional.
    np.testing.assert_array_equal(ta.remove_duplicate_waypoints([0.0, 0.0, 1.0, 1.0]), [0.0, 1.0])
    with pytest.raises(ValueError):
        ta.remove_duplicate_waypoints(wp, float("nan"))
    with pytest.raises(ValueError):
        ta.remove_duplicate_waypoints(wp, [0.1, 0.1, 0.1])

    # Filtering before a spline with explicit path positions removes the out-and-back.
    distinct = np.array([[0.0, 0, 0], [0.5, 0.2, -0.3], [1.0, 0.8, 0.1], [1.5, 0.3, 0.4]])
    repeated = np.array([distinct[0], distinct[1], distinct[1], distinct[2], distinct[2] + 1e-12, distinct[3]])
    s = np.arange(6.0)
    kept, idx = ta.remove_duplicate_waypoints(repeated, 1e-6, return_indices=True)
    path = ta.SplineInterpolator(kept, s[idx])
    np.testing.assert_allclose(path.waypoint_positions, [0, 1, 3, 5])
    expected = ta.SplineInterpolator(distinct, [0, 1, 3, 5])
    np.testing.assert_allclose(path(np.linspace(0, 5, 501)), expected(np.linspace(0, 5, 501)))
    # The path classes keep every waypoint they are given.
    np.testing.assert_allclose(ta.SplineInterpolator(repeated, s).waypoint_positions, s)


def test_duplicate_waypoints_are_one_point_of_the_chord_length_spline():
    # A planner repeating a waypoint (exactly or within rounding) used to send the
    # whole chord-length spline to uniform knots: it overshot and was slower to time.
    distinct = np.array([[0.0, 0, 0], [0.5, 0.2, -0.3], [1.0, 0.8, 0.1], [1.5, 0.3, 0.4]])
    repeated = np.array([distinct[0], distinct[1], distinct[1], distinct[2], distinct[2] + 1e-12, distinct[3]])
    reference = ta.SplineInterpolator(distinct)
    path = ta.SplineInterpolator(repeated)
    np.testing.assert_array_equal(path.waypoints, repeated)
    p = reference.waypoint_positions
    np.testing.assert_allclose(path.waypoint_positions, [p[0], p[1], p[1], p[2], p[2], p[3]], atol=1e-12)
    ss = np.linspace(0, 1, 1001)
    np.testing.assert_allclose(path(ss), reference(ss), atol=1e-9)
    np.testing.assert_allclose(path(1.0), repeated[-1], atol=1e-12)
    lims = [constraint.JointVelocity(np.ones(3)), constraint.JointAcceleration(3 * np.ones(3))]
    duration = ta.plan(path, lims).trajectory.duration
    assert duration == pytest.approx(ta.plan(reference, lims).trajectory.duration, rel=1e-6)


def test_feasible_sets_are_nonnegative():
    # toppra's test_simple_set_operations: on this path the minimum of x = sd^2
    # came out as -3.9e-20 from round-off in the scaled stage LP.
    np.random.seed(1)
    path = ta.SplineInterpolator(np.random.randn(5, 7), np.linspace(0, 1, 5))
    lim = np.array([[-1, 1], [-1, 2], [-1, 4], [-3, 4], [-2, 4], [-3, 4], [-2, 5]], dtype=float) * 10
    gridpoints = path.propose_gridpoints(max_err_threshold=1e-3, min_nb_points=100)
    constraints = [constraint.JointVelocity(lim), constraint.JointAcceleration(lim)]
    for enforce in (True, False):
        enforcement = ta.LimitEnforcementOptions(max_iterations=10 if enforce else 0)
        instance = algo.TOPPRA(path, constraints, ta.PlanOptions(gridpoints=gridpoints, enforcement=enforcement))
        X = instance.compute_feasible_sets()
        assert X is not None
        assert np.all(X >= 0)
        assert np.all(X[:, 0] <= X[:, 1])


@pytest.mark.parametrize("interval", [(0.0, 1.0), (1.5, 2.7)])
def test_min_nb_points_halves_every_interval(interval):
    # toppra's test_number_of_points_: with a loose error threshold, the grid of
    # 33 points is halved until it has at least 100, evenly along the path.
    waypoints = [[0, 0.3, 0.5], [1, 2, 3], [0.0, 0.1, 0.2], [0, 0.5, 0]]
    path = ta.SplineInterpolator(waypoints, np.linspace(*interval, 4))
    gridpoints = path.propose_gridpoints(1.0, min_nb_points=100)
    assert len(gridpoints) == 129
    np.testing.assert_allclose(np.diff(gridpoints), (interval[1] - interval[0]) / 128)


def test_infeasible_returns_none():
    path = random_path(seed=2)
    # Torque limit below gravity: infeasible.
    instance = algo.TOPPRA(path, [constraint.JointTorque(lambda q, qd, qdd: qdd + 10.0, np.ones(4))])
    assert instance.compute_trajectory() is None
    assert instance.problem_data.status != ta.ReturnCode.OK


def test_jerk_constraint_requires_toppra3(expect_invalid_input):
    path = random_path()
    expect_invalid_input(algo.TOPPRA(path, [constraint.JointJerk(np.ones(4))]), "Use TOPPRA3")


@pytest.mark.parametrize("parameterizer", ["ConstAccel", "QuinticSpline"])
def test_parameterizers(parameterizer):
    path = random_path(seed=3)
    vlim = np.ones(4)
    instance = algo.TOPPRA(
        path,
        [constraint.JointVelocity(vlim), constraint.JointAcceleration(2 * vlim)],
        ta.PlanOptions(output=getattr(ta.OutputType, parameterizer)),
    )
    traj = instance.compute_trajectory()
    assert traj is not None
    assert traj.validate()
    assert not isinstance(traj, ta.GeometricPath)
    assert not hasattr(traj, "path_interval")
    assert not hasattr(traj, "propose_gridpoints")
    assert not hasattr(traj, "get_times")
    np.testing.assert_allclose(traj.time_interval, [0.0, traj.duration])
    assert traj.times.shape == traj.gridpoints.shape
    np.testing.assert_allclose(traj(0.0), path(0.0), atol=1e-9)
    np.testing.assert_allclose(traj(traj.duration), path(1.0), atol=1e-9)
    ts = np.linspace(0, traj.duration, 501)
    assert traj(ts, 1).shape == (501, 4)
    assert traj.evalddd(ts).shape == (501, 4)
    # Scalar eval_path_position returns 4 floats matching array output.
    t_mid = 0.5 * traj.duration
    scalar_s = traj.eval_path_position(t_mid)
    array_s = traj.eval_path_position(np.array([t_mid]))
    assert len(scalar_s) == 4 and all(isinstance(v, float) for v in scalar_s)
    for sv, av in zip(scalar_s, array_s, strict=False):
        assert sv == pytest.approx(float(av[0]), abs=1e-12)


@pytest.mark.parametrize("parameterizer", ["ConstAccel", "QuinticSpline"])
def test_eval_derivatives_matches_individual_orders(parameterizer):
    path = random_path(seed=8)
    grid = np.linspace(0, 1, 11)
    speeds = np.r_[0.0, np.linspace(0.3, 0.5, 9), 0.0]
    traj = getattr(ta.parameterizer, parameterizer)(path, grid, speeds)
    # Include unsorted inputs, endpoints and clipping outside the time interval.
    ts = np.array([traj.duration + 0.1, 0.37 * traj.duration, -0.1, 0.0, traj.duration])
    for times in (ts, ts.tolist(), tuple(ts), ts[::-1], ts.astype(np.float32), []):
        derivatives = traj.eval_derivatives(times)
        assert isinstance(derivatives, tuple) and len(derivatives) == 4
        for order, values in enumerate(derivatives):
            assert isinstance(values, np.ndarray)
            assert values.shape == (len(times), path.dof)
            np.testing.assert_allclose(values, traj(np.asarray(times), order), atol=1e-10, rtol=1e-12)
    for t in (0, traj.duration, np.float32(0.25), np.array(0.25)):
        for order, values in enumerate(traj.eval_derivatives(t)):
            assert values.shape == (path.dof,)
            np.testing.assert_allclose(values, traj(float(t), order), atol=1e-10, rtol=1e-12)
    with pytest.raises(ValueError, match="scalar or a one-dimensional array"):
        traj.eval_derivatives(np.zeros((2, 2)))


def test_eval_derivatives_evaluates_python_path_once_per_order():
    class CountingPath(ta.GeometricPath):
        def __init__(self):
            super().__init__(2)
            self.calls = []

        def __call__(self, path_positions, order=0):
            s = path_positions
            self.calls.append(order)
            s = np.asarray(s)
            coeffs = ([0, 0, 1], [0, 2], [2], [0])[order]
            q = np.polynomial.polynomial.polyval(s, coeffs)
            return np.stack([q, 2 * q], axis=-1)

        @property
        def path_interval(self):
            return np.array([0.0, 1.0])

    path = CountingPath()
    traj = ta.parameterizer.QuinticSpline(path, [0, 0.5, 1], [0, 1, 0])
    ts = np.linspace(0, traj.duration, 17)
    expected = [traj(ts, order) for order in range(4)]
    path.calls.clear()
    np.testing.assert_allclose(traj(ts, 2), expected[2])
    assert path.calls == [1, 2]
    path.calls.clear()
    actual = traj.eval_derivatives(ts)
    assert path.calls == [0, 1, 2, 3]
    for values, reference in zip(actual, expected, strict=False):
        np.testing.assert_allclose(values, reference)
    path.calls.clear()
    assert all(values.shape == (0, 2) for values in traj.eval_derivatives([]))
    assert path.calls == []


def test_eval_derivatives_preserves_configuration_dimension():
    class NonVectorPath(ta.GeometricPath):
        def __init__(self):
            super().__init__(3, 2)

        def __call__(self, path_positions, order=0):
            s = np.asarray(path_positions, dtype=float)
            if s.ndim == 0:
                if order == 0:
                    return np.array([float(s), 2.0 * float(s), 1.0])
                return np.array([1.0, 2.0]) if order == 1 else np.zeros(2)
            if order == 0:
                return np.column_stack([s, 2.0 * s, np.ones_like(s)])
            if order == 1:
                return np.tile([1.0, 2.0], (len(s), 1))
            return np.zeros((len(s), 2))

        @property
        def path_interval(self):
            return np.array([0.0, 1.0])

    traj = ta.parameterizer.ConstAccel(NonVectorPath(), [0, 1], [1, 1])
    ts = np.array([0.1, 0.8])
    q, qd, qdd, qddd = traj.eval_derivatives(ts)
    np.testing.assert_allclose(q, np.column_stack([ts, 2 * ts, np.ones(2)]))
    np.testing.assert_allclose(traj(ts, 0), q)
    np.testing.assert_allclose(qd, [[1, 2], [1, 2]])
    np.testing.assert_allclose(qdd, np.zeros((2, 2)))
    np.testing.assert_allclose(qddd, np.zeros((2, 2)))
    assert [x.shape for x in traj.eval_derivatives(0.1)] == [(3,), (2,), (2,), (2,)]
    assert [x.shape for x in traj.eval_derivatives([])] == [(0, 3), (0, 2), (0, 2), (0, 2)]


def test_torque_constraint_identity_dynamics():
    path = random_path(seed=4)
    lim = 2 * np.ones(4)
    acc = algo.TOPPRA(path, [constraint.JointAcceleration(lim)])
    trq = algo.TOPPRA(path, [constraint.JointTorque(lambda q, qd, qdd: qdd, lim)])
    np.testing.assert_allclose(
        acc.compute_parameterization().path_velocities,
        trq.compute_parameterization().path_velocities,
        atol=1e-8,
    )


def test_blended_path_follows_the_lines_within_the_tolerance():
    rng = np.random.default_rng(3)
    waypoints = rng.uniform(-1, 1, (7, 4))
    lengths = np.linalg.norm(np.diff(waypoints, axis=0), axis=1)
    for tolerance in (1e-3, [0.05, 0.01, 0.2, 0.002]):
        path = ta.BlendedPath(waypoints, tolerance)
        assert path.dof == 4
        assert path.length == pytest.approx(lengths.sum())
        np.testing.assert_allclose(path.waypoint_positions, np.r_[0, np.cumsum(lengths)])
        np.testing.assert_array_equal(path.waypoints, waypoints)
        np.testing.assert_allclose(path(0), waypoints[0], atol=1e-14)
        np.testing.assert_allclose(path(path.length), waypoints[-1], atol=1e-12)
        # The deviation from the lines, which are parameterized by their
        # length like the path.
        ss = np.linspace(0, path.length, 20001)
        lines = np.stack([np.interp(ss, path.waypoint_positions, waypoints[:, j]) for j in range(4)], axis=1)
        deviation = np.abs(path(ss) - lines).max(axis=0)
        assert np.all(deviation <= np.broadcast_to(tolerance, 4) * (1 + 1e-9))
        # The path is closest to a waypoint in the middle of its blend, and
        # the joint that bounds a blend uses its tolerance.
        miss = np.abs(path(path.waypoint_positions[1:-1]) - waypoints[1:-1])
        assert np.all(miss <= np.broadcast_to(tolerance, 4) * (1 + 1e-9))
        assert (miss / np.broadcast_to(tolerance, 4)).max() == pytest.approx(1, rel=1e-6)
        # Smooth enough for a jerk-limited parameterization.
        for order in (0, 1, 2):
            assert path.derivative_jump(order) < 1e-9


def test_blended_path_arguments():
    line = ta.BlendedPath([[0.0, 0.0], [1.0, 2.0]], 0.01)
    assert len(line.breakpoints) == 2
    assert isinstance(line.breakpoints, np.ndarray)
    np.testing.assert_allclose(line(0.5 * line.length), [0.5, 1.0])
    # One joint: a list of positions.
    single = ta.BlendedPath([0.0, 1.0, 0.5], 0.01)
    assert single.dof == 1 and single.length == pytest.approx(1.5)
    # Without a bound, the blend of a single corner takes both lines whole.
    free = ta.BlendedPath([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], np.inf)
    assert len(free.breakpoints) == 2
    with pytest.raises(ValueError):
        ta.BlendedPath([[0.0, 0.0]], 0.01)
    # All the waypoints the same: a path that does not move, over [0, 1].
    still = ta.BlendedPath([[0.0, 0.0], [0.0, 0.0]], 0.01)
    assert still.length == pytest.approx(1.0)
    np.testing.assert_array_equal(still(0.5), [0.0, 0.0])
    with pytest.raises(ValueError):
        ta.BlendedPath([[0.0, 0.0], [1.0, 1.0]], 0.0)
    with pytest.raises(ValueError):
        ta.BlendedPath([[0.0, 0.0], [1.0, 1.0]], [0.1, 0.1, 0.1])
    with pytest.raises(ValueError):
        ta.BlendedPath([[0.0, 0.0], [1.0, np.nan]], 0.1)
    with pytest.raises(ValueError, match="tolerance is too small"):
        ta.BlendedPath([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], 1e-12)
    # Near-duplicate planner waypoints (1e-13 apart) are deduplicated cleanly.
    dedup = ta.BlendedPath([[0.0, 0.0], [1.0, 0.0], [1.0, 1e-13], [0.0, 1e-13]], 0.01)
    assert dedup.waypoint_positions[1] == dedup.waypoint_positions[2]
    np.testing.assert_allclose(dedup(0.0), [0.0, 0.0], atol=1e-14)
    np.testing.assert_allclose(dedup(dedup.length), [0.0, 1e-13], atol=1e-13)
    # Optional joint position bounds validate waypoints and keep blends inside.
    square = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    bounded = ta.BlendedPath(square, 0.2, lower_bound=[0.0, 0.0], upper_bound=[1.0, 1.0])
    qs = bounded(np.linspace(0.0, bounded.length, 2001))
    assert np.all(qs >= -1e-13) and np.all(qs <= 1.0 + 1e-13)
    with pytest.raises(ValueError):
        ta.BlendedPath([[0.0, 0.0], [1.1, 0.0], [1.0, 1.0]], 0.05, lower_bound=[0.0, 0.0], upper_bound=[1.0, 1.0])
    with pytest.raises(ValueError):
        ta.BlendedPath(square, 0.05, lower_bound=[1.0, 0.0], upper_bound=[0.0, 1.0])


def test_piecewise_poly_path_bounds():
    # Waypoints inside [0, 1] whose cubic spline overshoots joint 1 between knots.
    waypoints = [[0.0, 0.0], [0.5, 1.0], [1.0, 1.0], [1.5, 0.0]]
    spline = ta.SplineInterpolator(waypoints)
    lo, hi = spline.bounds()
    samples = spline(np.linspace(0.0, 1.0, 20001))
    np.testing.assert_allclose(lo, samples.min(axis=0), atol=1e-6)
    np.testing.assert_allclose(hi, samples.max(axis=0), atol=1e-6)
    assert hi[1] > 1.03

    q_min, q_max = np.array([0.0, 0.0]), np.array([1.5, 1.02])
    if np.any(lo < q_min) or np.any(hi > q_max):
        blended = ta.BlendedPath(waypoints, 0.05, lower_bound=q_min, upper_bound=q_max)
        b_lo, b_hi = blended.bounds()
        assert np.all(b_lo >= -1e-12) and np.all(b_hi <= np.array([1.5, 1.0]) + 1e-12)

    hermite = ta.PiecewisePolyPath.cubic_hermite_spline([[0.0, 0.0], [1.0, 0.0]], [[1.0, 4.0], [1.0, -4.0]], [0.0, 1.0])
    h_lo, h_hi = hermite.bounds()
    h_samples = hermite(np.linspace(0.0, 1.0, 20001))
    np.testing.assert_allclose(h_lo, h_samples.min(axis=0), atol=1e-6)
    np.testing.assert_allclose(h_hi, h_samples.max(axis=0), atol=1e-6)
    assert h_hi[1] > 0.9

    sub = spline.segment(0.2, 0.8)
    s_lo, s_hi = sub.bounds()
    s_samples = sub(np.linspace(0.2, 0.8, 20001))
    np.testing.assert_allclose(s_lo, s_samples.min(axis=0), atol=1e-6)
    np.testing.assert_allclose(s_hi, s_samples.max(axis=0), atol=1e-6)

    smoothed = ta.smooth_path(spline, 0.05)
    assert isinstance(smoothed, ta.PiecewisePolyPath)
    sm_lo, sm_hi = smoothed.bounds()
    sm_samples = smoothed(np.linspace(0.0, 1.0, 20001))
    np.testing.assert_allclose(sm_lo, sm_samples.min(axis=0), atol=1e-6)
    np.testing.assert_allclose(sm_hi, sm_samples.max(axis=0), atol=1e-6)

    path_1d = ta.SplineInterpolator([0.0, 1.0])
    lo_1d, hi_1d = path_1d.bounds()
    assert lo_1d.shape == (1,) and hi_1d.shape == (1,)
    np.testing.assert_allclose(lo_1d, [0.0], atol=1e-12)
    np.testing.assert_allclose(hi_1d, [1.0], atol=1e-12)


def test_spline_interpolator_rejects_non_finite():
    with pytest.raises(ValueError):
        ta.SplineInterpolator([[0.0], [0.5], [1.0]], [0.0, np.nan, 1.0])
    with pytest.raises(ValueError):
        ta.SplineInterpolator([[0.0], [np.nan], [1.0]], [0.0, 0.5, 1.0])
    with pytest.raises(ValueError):
        ta.SplineInterpolator([[0.0], [0.5], [1.0]], [0.0, 0.5, 1.0], bc_type=((1, [np.nan]), "natural"))


def test_blended_path_is_parameterized_within_the_limits():
    rng = np.random.default_rng(5)
    waypoints = rng.uniform(-1, 1, (6, 6))
    vlim, alim, jlim = np.full(6, 2.0), np.full(6, 8.0), np.full(6, 80.0)
    durations = []
    for tolerance in (1e-4, 1e-2, 0.2):
        path = ta.BlendedPath(waypoints, tolerance)
        for cls, n in ((algo.TOPPRA3, 3), (algo.TOPPRA, 2)):
            constraints = [
                constraint.JointVelocity(vlim),
                constraint.JointAcceleration(alim),
                constraint.JointJerk(jlim),
            ][:n]
            instance = cls(path, constraints)
            traj = instance.compute_trajectory()
            assert traj is not None
            assert instance.problem_data.limits_satisfied
            assert instance.problem_data.time_scaling <= 1 + 1e-3
            ts = np.linspace(0, traj.duration, 100001)
            q, qd, qdd, qddd = traj.eval_derivatives(ts)
            assert np.abs(qd / vlim).max() <= 1 + 1e-3
            assert np.abs(qdd / alim).max() <= 1 + 1e-3
            if n == 3:
                assert np.abs(qddd / jlim).max() <= 1 + 1e-3
                durations.append(traj.duration)
            np.testing.assert_allclose(q[0], waypoints[0], atol=1e-9)
            np.testing.assert_allclose(q[-1], waypoints[-1], atol=1e-9)
    assert durations[0] > durations[1] > durations[2]


def test_sample_at_cycle():
    rng = np.random.default_rng(29)
    dof = 3
    path = ta.SplineInterpolator(rng.uniform(-1, 1, (6, dof)), np.linspace(0, 1, 6), bc_type="clamped")
    cs = [
        constraint.JointVelocity(np.full(dof, 1.5)),
        constraint.JointAcceleration(np.full(dof, 4.0)),
        constraint.JointJerk(np.full(dof, 25.0)),
    ]
    instance = algo.TOPPRA3(path, cs, ta.PlanOptions(gridpoints=np.linspace(0, 1, 81)))
    traj = instance.compute_trajectory()
    assert traj is not None and instance.problem_data.limits_satisfied
    dt = 0.004
    times, q, qd, qdd, qddd = traj.sample_at_cycle(dt)
    k = int(np.ceil(traj.duration / dt))
    assert times.shape == (k + 1,)
    for a in (q, qd, qdd, qddd):
        assert a.shape == (k + 1, dof)
    np.testing.assert_allclose(times[:-1], np.arange(k) * dt, atol=1e-12)
    assert times[-1] == pytest.approx(traj.duration)
    np.testing.assert_allclose(q[0], path(0.0), atol=1e-12)
    np.testing.assert_allclose(q[-1], path(1.0), atol=1e-12)
    with pytest.raises(ValueError):
        traj.sample_at_cycle(0.0)
    with pytest.raises(ValueError):
        traj.sample_at_cycle(-0.001)


def test_blended_path_drops_waypoints_on_the_lines():
    rng = np.random.default_rng(4)
    corners = rng.uniform(-1, 1, (5, 3))
    dense = [corners[0]]
    for a, b in zip(corners[:-1], corners[1:], strict=False):
        dense += [a + (b - a) * k / 10 for k in range(1, 11)]
    dense = np.array(dense)
    reference = ta.BlendedPath(corners, tolerance=0.01)
    path = ta.BlendedPath(dense, tolerance=0.01)
    assert len(path.breakpoints) == len(reference.breakpoints)
    np.testing.assert_allclose(path.breakpoints, reference.breakpoints, rtol=0, atol=1e-12)
    # One path position per waypoint, at its projection on the line.
    assert len(path.waypoint_positions) == len(dense)
    np.testing.assert_allclose(path.waypoint_positions[::10], reference.waypoint_positions, atol=1e-12)
    assert np.all(np.diff(path.waypoint_positions) > 0)
    # collinear_tolerance=0 keeps them: a segment per line.
    every = ta.BlendedPath(dense, tolerance=0.01, collinear_tolerance=0)
    assert len(every.breakpoints) > 3 * len(reference.breakpoints)
    with pytest.raises(ValueError):
        ta.BlendedPath(dense, tolerance=0.01, collinear_tolerance=-1)
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            ta.BlendedPath(dense, tolerance=0.01, duplicate_tolerance=bad)
    step = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1e-10], [0.0, 1e-10]])
    deduped = ta.BlendedPath(step, tolerance=0.01, collinear_tolerance=0)
    assert len(deduped.waypoint_positions) == 4
    with pytest.raises(ValueError):
        ta.BlendedPath(step, tolerance=0.01, collinear_tolerance=0, duplicate_tolerance=0)
    opts = ta.BlendedWaypointsOptions(collinear_tolerance=0, duplicate_tolerance=0.01)
    by_opts = ta.BlendedPath(dense, tolerance=0.01, options=opts)
    assert len(by_opts.breakpoints) > 3 * len(reference.breakpoints)
    with pytest.raises(ValueError):
        ta.BlendedPath(dense, tolerance=0.01, collinear_tolerance=0, options=opts)
    with pytest.raises(ValueError):
        ta.BlendedPath(dense, tolerance=0.01, collinear_tolerance=1e-6, options=opts)
    with pytest.raises(TypeError):
        ta.BlendedPath(dense, tolerance=0.01, options="bad")  # ty: ignore[invalid-argument-type]


def test_time_at_path_position():
    rng = np.random.default_rng(5)
    path = ta.BlendedPath(rng.uniform(-1, 1, (6, 3)), tolerance=0.01)
    cs = [
        constraint.JointVelocity(np.full(3, 2.0)),
        constraint.JointAcceleration(np.full(3, 8.0)),
        constraint.JointJerk(np.full(3, 80.0)),
    ]
    traj = algo.TOPPRA3(path, cs).compute_trajectory()
    # The times at which the trajectory passes the waypoints.
    assert traj is not None
    times = traj.time_at_path_position(path.waypoint_positions)
    assert times.shape == (6,)
    assert times[0] == 0 and times[-1] == pytest.approx(traj.duration, rel=1e-12)
    assert np.all(np.diff(times) > 0)
    s, *_ = traj.eval_path_position(times)
    np.testing.assert_allclose(s, path.waypoint_positions, atol=1e-9)
    t = traj.time_at_path_position(0.5 * path.path_interval[1])
    assert isinstance(t, float) and 0 < t < traj.duration
    with pytest.raises(ValueError):
        traj.time_at_path_position(2 * path.path_interval[1])


def test_numpy_scalar_evaluation():
    path = ta.SplineInterpolator([[0.0, 1.0], [2.0, 3.0]], [0, 1])
    res = ta.plan(path, [constraint.JointVelocity([2, 2]), constraint.JointAcceleration([4, 4])])
    assert res.ok
    traj = res.trajectory
    for obj in (path, traj):
        for s in (np.float32(0.5), np.float64(0.5), np.int64(0), np.array(0.5)):
            ref = obj(float(s))
            assert obj(s).shape == (2,)
            np.testing.assert_allclose(obj(s), ref, atol=1e-12)
            np.testing.assert_allclose(obj.eval(s), ref, atol=1e-12)
            np.testing.assert_allclose(obj.evald(s), obj(float(s), 1), atol=1e-12)
            np.testing.assert_allclose(obj.evaldd(s), obj(float(s), 2), atol=1e-12)
            np.testing.assert_allclose(obj.evalddd(s), obj(float(s), 3), atol=1e-12)
        assert obj(np.array([], dtype=float)).shape == (0, 2)
        with pytest.raises(ValueError):
            obj(np.zeros((2, 2)))
        with pytest.raises(TypeError):
            obj(None)  # ty: ignore[invalid-argument-type]


def test_non_callable_constraint_callbacks_fail_eagerly():
    # The callbacks are deliberately of the wrong type.
    for make in (
        lambda: constraint.JointTorque(None, [1.0, 1.0]),  # ty: ignore[invalid-argument-type]
        lambda: constraint.JointTorqueRate(inv_dyn="not_callable", tau_dot_lim=[1.0, 1.0]),  # ty: ignore[invalid-argument-type]
        lambda: constraint.JointTorqueRate(inv_dyn_dot=123, tau_dot_lim=[1.0, 1.0]),  # ty: ignore[invalid-argument-type]
        lambda: constraint.JointTorqueRate.from_inverse_dynamics("not_callable", [1.0, 1.0]),  # ty: ignore[invalid-argument-type]
        lambda: constraint.JointTorqueRate.from_inverse_dynamics_dot(123, [1.0, 1.0]),  # ty: ignore[invalid-argument-type]
        lambda: constraint.ToolVelocity(None, [1.0, 1.0]),  # ty: ignore[invalid-argument-type]
        lambda: constraint.ToolAcceleration(123, [1.0, 1.0]),  # ty: ignore[invalid-argument-type]
        lambda: constraint.ToolJerk(None, [1.0, 1.0]),  # ty: ignore[invalid-argument-type]
        lambda: constraint.ToolVelocityNorm(None, 1.0),  # ty: ignore[invalid-argument-type]
        lambda: constraint.ToolAccelerationNorm(None, 1.0),  # ty: ignore[invalid-argument-type]
        lambda: constraint.ToolJerkNorm("bad", 1.0),  # ty: ignore[invalid-argument-type]
    ):
        with pytest.raises(ValueError, match="callable"):
            make()


def test_options_keyword_constructors_equality_and_repr():
    e1 = ta.LimitEnforcementOptions(enabled=False, max_iterations=4, tolerance=2e-4, samples_per_segment=32)
    e2 = ta.LimitEnforcementOptions(enabled=False, max_iterations=4, tolerance=2e-4, samples_per_segment=32)
    assert e1 == e2 and e1 != ta.LimitEnforcementOptions()
    assert e1 != ta.LimitEnforcementOptions(enabled=False, max_iterations=4, tolerance=2e-4, samples_per_segment=16)
    assert "max_iterations=4" in repr(e1) and "enabled=False" in repr(e1) and "samples_per_segment=32" in repr(e1)

    t1 = ta.TOPPRA3Options(max_iterations=30, tolerance=5e-4, zero_end_acceleration=False)
    t2 = ta.TOPPRA3Options(max_iterations=30, tolerance=5e-4, zero_end_acceleration=False)
    assert t1 == t2 and t1 != ta.TOPPRA3Options()
    assert "max_iterations=30" in repr(t1) and "zero_end_acceleration=False" in repr(t1)
    assert t1.stop_at_first_valid is False
    t3 = ta.TOPPRA3Options(t1)
    t3.stop_at_first_valid = True
    assert t3 != t1 and t3 == ta.TOPPRA3Options(
        max_iterations=30, tolerance=5e-4, zero_end_acceleration=False, stop_at_first_valid=True
    )
    assert "stop_at_first_valid=True" in repr(t3)

    s1 = ta.PathSmoothingOptions(samples=80, lower_bound=[-1.0, -1.0], upper_bound=[1.0, 1.0])
    s2 = ta.PathSmoothingOptions(samples=80, lower_bound=[-1.0, -1.0], upper_bound=[1.0, 1.0])
    assert s1 == s2 and s1 != ta.PathSmoothingOptions()
    assert "samples=80" in repr(s1)

    p1 = ta.PlanOptions(algorithm=ta.PlanOptions.Algorithm.TOPPRA3, intervals=50, duration=2.0, toppra3=t1)
    p2 = ta.PlanOptions(algorithm=ta.PlanOptions.Algorithm.TOPPRA3, intervals=50, duration=2.0, toppra3=t2)
    assert p1 == p2 and p1 != ta.PlanOptions()
    assert "TOPPRA3" in repr(p1) and "intervals=50" in repr(p1)

    b1 = ta.BlendedWaypointsOptions(collinear_tolerance=0.0, lower_bound=[-1.0])
    assert b1 == ta.BlendedWaypointsOptions(collinear_tolerance=0.0, lower_bound=[-1.0])
    assert b1 != ta.BlendedWaypointsOptions()
    assert "collinear_tolerance=0" in repr(b1)
    b2 = ta.BlendedWaypointsOptions(duplicate_tolerance=0.0)
    assert b2 == ta.BlendedWaypointsOptions(duplicate_tolerance=0.0)
    assert b2 != ta.BlendedWaypointsOptions()
    assert "duplicate_tolerance=0" in repr(b2)

    bc1 = ta.BoundaryCond(ta.BoundaryCond.Type.Clamped)
    assert bc1 == ta.BoundaryCond("clamped") and bc1 != ta.BoundaryCond("natural")
    assert "clamped" in repr(bc1)

    path = random_path(dof=2, n=4)
    res = ta.plan(path, [constraint.JointVelocity([2, 2]), constraint.JointAcceleration([5, 5])])
    assert "SplineInterpolator" in repr(path)
    assert "ConstAccel" in repr(res.trajectory)
    assert "ParameterizationData" in repr(res.data) and "status=OK" in repr(res.data)


def test_algorithm_properties(expect_invalid_input):
    path = random_path(dof=3, n=6, seed=9)
    cs = [
        constraint.JointVelocity(np.full(3, 2.0)),
        constraint.JointAcceleration(np.full(3, 6.0)),
        constraint.JointJerk(np.full(3, 50.0)),
    ]
    # Options are fixed at construction; options other than PlanOptions are rejected.
    with pytest.raises(TypeError):
        algo.TOPPRA3(path, cs, {"intervals": 20})  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError):
        algo.TOPPRA3(path, cs, intervals=20)  # ty: ignore[unknown-argument]
    options = ta.PlanOptions(gridpoints=np.linspace(0, 1, 21))
    inst = algo.TOPPRA3(path, cs, options)
    assert inst.options == options
    np.testing.assert_array_equal(inst.gridpoints, np.linspace(0, 1, 21))
    traj_coarse = inst.compute_trajectory()
    assert traj_coarse is not None
    t_opt = traj_coarse.duration
    # Timing is an option: a new solver with other options plans another duration.
    slow = algo.TOPPRA3(
        path, cs, ta.PlanOptions(gridpoints=options.gridpoints, duration=2.0 * t_opt, cycle_time=t_opt / 10)
    )
    data = slow.compute_parameterization()
    assert data.status == slow.core.parameterization_data.status == ta.ReturnCode.OK
    assert slow.core.make_parameterizer().duration == pytest.approx(2.0 * t_opt, rel=1e-6)
    invalid = algo.TOPPRA3(path, cs, ta.PlanOptions(gridpoints=options.gridpoints, duration=3.0 * t_opt, cycle_time=-1))
    expect_invalid_input(invalid, "cycle time")
    assert invalid.core.make_parameterizer() is None
    again = inst.compute_trajectory()
    assert again is not None and again.duration == pytest.approx(t_opt, rel=1e-6)


def test_constraint_batched_and_trajectory_limit_ratios():
    path = random_path(dof=3, n=5, seed=11)
    pc_v = constraint.JointVelocity([1.5, 2.0, 2.5])
    pc_a = constraint.JointAcceleration([4.0, 5.0, 6.0])
    res = ta.plan(path, [pc_v, pc_a])
    traj = res.trajectory
    ts = np.linspace(0, traj.duration, 201)
    q, qd, qdd, qddd = traj.eval_derivatives(ts)
    # Optional defaults on single and batched evaluation.
    np.testing.assert_allclose(
        pc_v.limit_ratios(qd=qd[50]), pc_v.limit_ratios(0.0, q[50], qd[50], qdd[50], qddd[50]), atol=1e-12
    )
    batch_rs = pc_v.limit_ratios(qd=qd)
    assert batch_rs.shape == (201, 3)
    # Trajectory helpers match batched evaluation, and max_limit_ratio works with default sampling.
    np.testing.assert_allclose(pc_v.limit_ratios(traj, ts), batch_rs, atol=1e-12)
    assert pc_v.max_limit_ratio(traj) == pytest.approx(float(batch_rs.max()), rel=1e-3)
    assert pc_v.max_limit_ratio(traj, samples_per_segment=32) == pytest.approx(float(batch_rs.max()), rel=1e-3)
    with pytest.raises(ValueError):
        pc_v.max_limit_ratio(traj, samples_per_segment=0)
    assert pc_v.limit_ratios(traj, 0.5 * traj.duration).shape == (3,)

    for mismatched_count in (2, 4):
        mismatched = constraint.JointVelocity(np.ones(mismatched_count))
        with pytest.raises(ValueError, match="value and bounds"):
            mismatched.limit_ratios(traj, ts)


def test_analytic_torque_rate_checks_acceleration_size():
    rate = constraint.JointTorqueRate(inv_dyn_dot=lambda *args: [0.0], tau_dot_lim=[1.0])
    with pytest.raises(ValueError, match="dof mismatch"):
        rate.torque_rate([0.0], [0.0], [], [0.0])


def test_log_handler_restores_overlapping_scopes():
    default = ta.get_log_handler()
    entered, leave = Event(), Event()

    def first(level, message):
        pass

    def second(level, message):
        pass

    def run():
        with ta.log_handler(second, ta.LogLevel.Debug):
            entered.set()
            assert leave.wait(timeout=5)

    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            with ta.log_handler(first):
                future = pool.submit(run)
                assert entered.wait(timeout=5)
            assert ta.get_log_handler() == (second, ta.LogLevel.Debug)
        finally:
            leave.set()
        future.result(timeout=5)
    assert ta.get_log_handler() == default


def test_default_spline_knots_near_duplicate_waypoints_and_zero_jerk_failure():
    # Near-duplicate waypoints are merged: the spline goes through one of them.
    for eps in (1e-9, 1e-12):
        wps = [[0.0], [1.0], [1.0 - eps], [2.0]]
        path = ta.SplineInterpolator(wps)
        np.testing.assert_allclose(path.waypoint_positions, [0, 0.5, 0.5, 1])
        q = path(np.linspace(0, 1, 1001))
        assert np.abs(q).max() <= 2.0 + 1e-12
        res = ta.plan(path, [constraint.JointVelocity([1.0]), constraint.JointAcceleration([1.0])])
        assert res.ok and res.trajectory.duration < 6.0

    # Zero symmetric limit prints 0 (never "-0").
    j0 = constraint.JointJerk([0.0, 1.0])
    assert "-0" not in repr(j0)
    assert j0.lower is not None
    assert not np.signbit(j0.lower[0])

    # Infeasible zero jerk limit returns failure cleanly instead of raising ValueError.
    line = ta.SplineInterpolator([[0.0, 0.0], [1.0, 1.0]])
    for bad_jerk in (
        constraint.JointJerk([0.0, 10.0]),
        constraint.ToolJerk(lambda q, qd, qdd, qddd: qddd, [0.0, 10.0]),
    ):
        cs = [constraint.JointVelocity([1.0, 1.0]), constraint.JointAcceleration([2.0, 2.0]), bad_jerk]
        res = ta.plan(line, cs)
        assert not res.ok
        assert res.status in (ta.ReturnCode.ERR_LIMITS_NOT_SATISFIED, ta.ReturnCode.ERR_FAIL_JERK_REFINEMENT)
        inst = ta.algorithm.TOPPRA3(line, cs)
        data = inst.compute_parameterization()
        assert data.status in (ta.ReturnCode.ERR_LIMITS_NOT_SATISFIED, ta.ReturnCode.ERR_FAIL_JERK_REFINEMENT)
        if isinstance(bad_jerk, constraint.JointJerk):
            unchecked = ta.PlanOptions(enforcement=ta.LimitEnforcementOptions(max_iterations=0))
            inst = ta.algorithm.TOPPRA3(line, cs, unchecked)
            assert inst.compute_parameterization().status == ta.ReturnCode.ERR_FAIL_JERK_REFINEMENT


def test_version_has_one_source():
    version = (pathlib.Path(__file__).resolve().parents[2] / "VERSION").read_text().strip()
    assert ta.__version__ == version
    assert importlib.metadata.version("pyvegam") == version


def test_algorithm_option_and_grid_snapshots():
    path = ta.SplineInterpolator([0.0, 1.0])
    opts = ta.PlanOptions(gridpoints=np.linspace(0, 1, 5))
    alg = algo.TOPPRA3(path, [constraint.JointVelocity([1])], opts)
    # The options are a snapshot: editing a copy changes nothing.
    alg.options.enforcement.tolerance = np.inf
    assert np.isfinite(alg.options.enforcement.tolerance)
    alg.options.toppra3.max_iterations = 1
    assert alg.options.toppra3.max_iterations != 1
    opts.intervals = 7
    assert alg.options.intervals == 0
    assert not np.shares_memory(opts.gridpoints, opts.gridpoints)
    old_grid = alg.core.gridpoints
    assert not np.shares_memory(old_grid, alg.core.gridpoints)
    assert alg.compute_trajectory() is not None
    np.testing.assert_array_equal(old_grid, np.linspace(0, 1, 5))
