"""Cross-check of vegam's TOPP-RA with the original toppra package."""

import numpy as np
import pytest

import vegam as ta
import vegam.algorithm as algo
import vegam.constraint as constraint

toppra = pytest.importorskip("toppra")


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("dof", [2, 6])
@pytest.mark.parametrize("ends", [(0, 0), (0.3, 0.2)], ids=["rest", "moving"])
def test_same_parameterization_as_toppra(seed, dof, ends):
    rng = np.random.default_rng(seed)
    ss = np.linspace(0, 1, 7)
    way = rng.standard_normal((7, dof))
    vlim = rng.uniform(0.5, 2, dof)
    alim = rng.uniform(1, 5, dof)
    grid = np.linspace(0, 1, 151)

    path_ref = toppra.SplineInterpolator(ss, way)
    # `ends` are relative to the joint velocity limits.
    ends = [e * np.min(vlim / np.abs(path_ref(s, 1))) for e, s in zip(ends, (0, 1), strict=True)]
    ref = toppra.algorithm.TOPPRA(
        [
            toppra.constraint.JointVelocityConstraint(np.stack([-vlim, vlim], 1)),
            toppra.constraint.JointAccelerationConstraint(np.stack([-alim, alim], 1)),
        ],
        path_ref,
        gridpoints=grid,
        parametrizer="ParametrizeConstAccel",
    )
    _, sd_ref, _ = ref.compute_parameterization(*ends)

    path = ta.SplineInterpolator(way, ss)
    cs = [constraint.JointVelocity(vlim), constraint.JointAcceleration(alim)]
    start, end = (ta.PathState(velocity=sd) for sd in ends)
    options = ta.PlanOptions(gridpoints=grid, enforcement=ta.LimitEnforcementOptions(max_iterations=0))
    ours = algo.TOPPRA(path, cs, options, start=start, end=end)
    # toppra solves the discretized problem once and does not check its
    # output between the gridpoints: the same computation here.
    sd = ours.compute_parameterization().path_velocities
    np.testing.assert_allclose(sd, sd_ref, atol=1e-5)
    traj_ref = ref.compute_trajectory(*ends)
    traj = ours.compute_trajectory()
    assert traj is not None and traj_ref is not None
    # toppra types its trajectory as a path: its duration is the end of the path interval.
    assert traj.duration == pytest.approx(traj_ref.path_interval[1], rel=1e-5)

    # By default the output is checked and brought within its limits, at the
    # cost of a slightly longer trajectory.
    def worst(trajectory):
        ts = np.linspace(0, trajectory.duration, 20001)
        return max(np.max(np.abs(trajectory(ts, 1)) / vlim), np.max(np.abs(trajectory(ts, 2)) / alim))

    checked = algo.TOPPRA(path, cs, ta.PlanOptions(gridpoints=grid), start=start, end=end)
    safe = checked.compute_trajectory()
    assert checked.problem_data.limits_satisfied
    assert worst(safe) <= 1 + 2e-3
    assert safe is not None
    assert traj.duration <= safe.duration <= 1.25 * traj.duration
