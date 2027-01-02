"""Choose a feasible duration and sample at 250 Hz."""

import numpy as np

import vegam
from vegam import constraint

CYCLE_TIME = 0.004
DURATION = 1.6


def plan_move():
    path = vegam.SplineInterpolator(
        [[-0.6, -1.5, 1.7, -1.75, -1.57, 0.0], [0.6, -1.5, 1.7, -1.75, -1.57, 0.0]],
    )
    limits = [
        constraint.JointVelocity(np.full(6, 2.0)),
        constraint.JointAcceleration(np.full(6, 6.0)),
        constraint.JointJerk(np.full(6, 60.0)),
    ]
    too_short = vegam.plan(path, limits, options=vegam.fast_plan_options(duration=0.1))
    on_time = vegam.plan(path, limits, options=vegam.fast_plan_options(duration=DURATION, cycle_time=CYCLE_TIME))
    assert on_time.ok, on_time.data.message
    return too_short, on_time


if __name__ == "__main__":
    too_short, on_time = plan_move()
    print(f"{too_short.status.name}: {too_short.data.message}")
    print(f"Minimum duration: {too_short.data.minimum_duration:.3f} s")
    times, q, qd, qdd, qddd = on_time.trajectory.sample_at_cycle(CYCLE_TIME)
    print(f"{len(times) - 1} controller ticks, arriving at {times[-1]:.3f} s")
