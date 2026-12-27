"""Thread-safety and free-threaded Python checks for pyvegam."""

from __future__ import annotations

import concurrent.futures
import sys
import sysconfig

import numpy as np
from numpy.typing import ArrayLike, NDArray

import vegam
from vegam import algorithm, constraint


def _make_spline(dof: int, n_waypoints: int, seed: int) -> vegam.PiecewisePolyPath:
    rng = np.random.default_rng(seed)
    waypoints = rng.uniform(-1.0, 1.0, size=(n_waypoints, dof))
    positions = np.linspace(0.0, 1.0, n_waypoints)
    bc = vegam.BoundaryCond("clamped")
    return vegam.PiecewisePolyPath.cubic_spline(waypoints, positions, bc_start=bc, bc_end=bc)


def test_free_threaded_keeps_gil_disabled() -> None:
    """Importing vegam on a free-threaded build must not re-enable the GIL."""
    if sysconfig.get_config_var("Py_GIL_DISABLED"):
        is_gil_enabled = getattr(sys, "_is_gil_enabled", None)
        assert is_gil_enabled is not None
        assert not is_gil_enabled()


def test_concurrent_planning_shared_constraints() -> None:
    """Shared paths and constraints (with Python callbacks) match serial results across threads."""
    dof = 3

    def dynamics(q: np.ndarray, qd: np.ndarray, qdd: np.ndarray) -> np.ndarray:
        return qdd + 0.3 * qd + 2.0 * np.sin(q)

    def specific_force(q: np.ndarray, _qd: np.ndarray, qdd: np.ndarray) -> np.ndarray:
        f = qdd.copy()
        f[2] += 3.0 * np.cos(q[0])
        return f

    shared = [
        constraint.JointVelocity(np.full(dof, 2.0), scale=lambda s: 0.5 if 0.3 <= s <= 0.5 else 1.0),
        constraint.JointAcceleration(np.full(dof, 5.0)),
        constraint.JointJerk(np.full(dof, 50.0)),
        constraint.JointTorque(dynamics, np.full(dof, 8.0)),
        constraint.ToolAccelerationNorm(specific_force, 8.0),
    ]
    paths = [_make_spline(dof, 4, seed) for seed in range(1, 5)]
    opts = vegam.PlanOptions(intervals=30)

    def solve(path: vegam.PiecewisePolyPath) -> tuple[vegam.ReturnCode, float, float | None, np.ndarray]:
        res = vegam.plan(path, shared, options=opts)
        assert res.ok and res.trajectory is not None
        return (
            res.status,
            res.trajectory.duration,
            res.data.max_limit_ratio,
            res.data.path_velocities_squared,
        )

    serial = [solve(p) for p in paths]

    def worker(offset: int) -> list[tuple[vegam.ReturnCode, float, float | None, np.ndarray]]:
        out: list[tuple[vegam.ReturnCode, float, float | None, np.ndarray] | None] = [None] * len(paths)
        for k in range(len(paths)):
            idx = (k + offset) % len(paths)
            out[idx] = solve(paths[idx])
        return [r for r in out if r is not None]

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(worker, range(4)))

    for thread_res in results:
        for got, exp in zip(thread_res, serial, strict=True):
            assert got[0] == exp[0]
            assert got[1] == exp[1]
            assert got[2] == exp[2]
            np.testing.assert_array_equal(got[3], exp[3])


def test_concurrent_trajectory_evaluation() -> None:
    """Shared paths and planned trajectories evaluate identically across threads."""
    path = _make_spline(6, 8, seed=42)
    cons = [
        constraint.JointVelocity(np.full(6, 2.0)),
        constraint.JointAcceleration(np.full(6, 5.0)),
        constraint.JointJerk(np.full(6, 40.0)),
    ]
    res = vegam.plan(path, cons)
    assert res.ok and res.trajectory is not None
    traj = res.trajectory
    times = np.linspace(0.0, traj.duration, 200)
    expected = traj.eval_derivatives(times)

    def eval_worker(_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return traj.eval_derivatives(times)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        outputs = list(pool.map(eval_worker, range(8)))

    for got in outputs:
        for arr_got, arr_exp in zip(got, expected, strict=True):
            np.testing.assert_array_equal(arr_got, arr_exp)


def test_concurrent_custom_python_path_and_constraint() -> None:
    """Python GeometricPath and LinearConstraint subclasses run safely across threads."""

    class LinePath(vegam.GeometricPath):
        def __init__(self, start: np.ndarray, end: np.ndarray) -> None:
            super().__init__(len(start))
            self._start = start
            self._delta = end - start

        @property
        def path_interval(self) -> np.ndarray:
            return np.array([0.0, 1.0])

        def __call__(self, path_positions: float | ArrayLike, order: int = 0) -> NDArray[np.float64]:
            s = np.asarray(path_positions, dtype=float)
            if order == 0:
                if s.ndim == 0:
                    return self._start + float(s) * self._delta
                return self._start[None, :] + s[:, None] * self._delta[None, :]
            if order == 1:
                if s.ndim == 0:
                    return self._delta.copy()
                return np.broadcast_to(self._delta, (len(s), len(self._delta))).copy()
            if s.ndim == 0:
                return np.zeros_like(self._delta)
            return np.zeros((len(s), len(self._delta)))

    class MaxSpeedConstraint(constraint.LinearConstraint):
        def __init__(self, vmax: float) -> None:
            super().__init__(order=2, has_xbound=True)
            self._vmax = vmax

        def compute_xbound(self, path: vegam.GeometricPath, gridpoints: np.ndarray) -> np.ndarray:
            qs = path.evald(gridpoints)
            speed_sq = np.sum(qs * qs, axis=1)
            x_max = np.where(speed_sq > 0.0, (self._vmax**2) / speed_sq, np.inf)
            return np.column_stack([np.zeros_like(x_max), x_max])

    paths = [LinePath(np.zeros(3), np.array([1.0 + 0.1 * i, -0.5, 0.8])) for i in range(4)]
    custom = MaxSpeedConstraint(1.5)
    accel = constraint.JointAcceleration(np.full(3, 4.0))

    def solve(path: LinePath) -> float:
        solver = algorithm.TOPPRA(path, [custom, accel], vegam.PlanOptions(intervals=20))
        traj = solver.compute_trajectory()
        assert traj is not None
        assert solver.problem_data.status == vegam.ReturnCode.OK
        return traj.duration

    serial = [solve(p) for p in paths]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        got = list(pool.map(solve, paths))
    np.testing.assert_allclose(got, serial, rtol=0.0, atol=1e-12)


def test_concurrent_options_vector_mutation() -> None:
    """Concurrent reads and writes to mutable Eigen vector properties do not race."""
    plan_opts = vegam.PlanOptions()
    blend_opts = vegam.BlendedWaypointsOptions()
    grids = [np.linspace(0.0, 1.0, n) for n in (10, 25, 50, 100)]
    bounds = [np.full(n, -1.0) for n in (3, 6, 9, 12)]

    def writer(i: int) -> None:
        for k in range(100):
            g = grids[(i + k) % len(grids)]
            plan_opts.gridpoints = g
            read_g = plan_opts.gridpoints
            assert read_g.size in {0, 10, 25, 50, 100}

            b = bounds[(i + k) % len(bounds)]
            blend_opts.lower_bound = b if k % 2 == 0 else None
            read_b = blend_opts.lower_bound
            assert read_b.size in {0, 3, 6, 9, 12}

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(writer, range(4)))
