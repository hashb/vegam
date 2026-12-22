"""Run a toppra script via vegam.compat.toppra, then migrate to vegam's native API.

Step 1 changes only imports (``toppra`` -> ``vegam.compat.toppra``) while keeping
toppra's rest-to-rest signatures. Step 2 adopts vegam's native API with symmetric
limits, jerk constraints, and typed exceptions. If toppra is installed, its
duration is printed for comparison.
"""

import numpy as np

rng = np.random.default_rng(9)
DOF = 6
WAYPOINTS = rng.standard_normal((5, DOF))
SS = np.linspace(0, 1, 5)
VELOCITY = rng.uniform(1.0, 3.0, DOF)
ACCELERATION = rng.uniform(2.0, 6.0, DOF)


def toppra_script(ta, algo, constraint):
    """The usual toppra example, unchanged: it runs on toppra or on vegam.compat.toppra."""
    path = ta.SplineInterpolator(SS, WAYPOINTS)
    pc_vel = constraint.JointVelocityConstraint(np.vstack((-VELOCITY, VELOCITY)).T)
    pc_acc = constraint.JointAccelerationConstraint(np.vstack((-ACCELERATION, ACCELERATION)).T)
    instance = algo.TOPPRA([pc_vel, pc_acc], path, parametrizer="ParametrizeConstAccel")
    return instance.compute_trajectory(0, 0)  # None on failure, as in toppra


def with_compat_layer():
    import vegam.compat.toppra as ta
    import vegam.compat.toppra.algorithm as algo
    import vegam.compat.toppra.constraint as constraint

    return toppra_script(ta, algo, constraint)


def with_native_api():
    import vegam
    from vegam import constraint

    path = vegam.SplineInterpolator(WAYPOINTS, SS)  # same knots as toppra; omit SS in new code
    limits = [constraint.JointVelocity(VELOCITY), constraint.JointAcceleration(ACCELERATION)]  # symmetric
    second_order = vegam.plan(path, limits)
    jerk_limited = vegam.plan(path, [*limits, constraint.JointJerk(10 * ACCELERATION)])
    assert second_order.ok and jerk_limited.ok  # vegam reports errors as a status, never raises
    return second_order.trajectory, jerk_limited.trajectory


def with_toppra():
    try:
        import toppra as ta
        import toppra.algorithm as algo
        import toppra.constraint as constraint
    except ImportError:
        return None
    return toppra_script(ta, algo, constraint)


if __name__ == "__main__":
    compat = with_compat_layer()
    native, jerk_limited = with_native_api()
    print(f"vegam.compat.toppra:       {compat.duration:.3f} s")
    print(f"vegam, native API:         {native.duration:.3f} s")
    print(f"vegam, with jerk limits:   {jerk_limited.duration:.3f} s")
    reference = with_toppra()
    if reference is not None:
        print(f"toppra:                    {reference.duration:.3f} s")
