"""Optimize a 6-DOF multi-waypoint trajectory using vegam.plan_waypoints()."""

import numpy as np

from vegam import PlanResult, ZuegigOptions, constraint, plan_waypoints

WAYPOINTS = np.array([[np.sin(0.7 * i + 0.4 * j) * (1.0 + 0.1 * j) for j in range(6)] for i in range(6)])
VELOCITY = np.full(6, 2.0)
ACCELERATION = np.full(6, 5.0)
JERK = np.full(6, 30.0)
CONSTRAINTS = [
    constraint.JointVelocity(VELOCITY),
    constraint.JointAcceleration(ACCELERATION),
    constraint.JointJerk(JERK),
]


def report(label: str, result: PlanResult) -> None:
    assert result.ok, result.data.message
    traj = result.trajectory
    ts = np.linspace(0.0, traj.duration, 1001)
    qd, qdd, qddd = traj.evald(ts), traj.evaldd(ts), traj.evalddd(ts)
    vmax = float(np.max(np.abs(qd) / VELOCITY))
    amax = float(np.max(np.abs(qdd) / ACCELERATION))
    jmax = float(np.max(np.abs(qddd) / JERK))
    print(f"{label}: {traj.duration:.3f} s")
    print(f"  waypoint times: {np.round(traj.waypoint_times, 3)} s")
    print(f"  max |v|/vlim = {vmax:.4f}, max |a|/alim = {amax:.4f}, max |j|/jlim = {jmax:.4f}")


if __name__ == "__main__":
    report("plan_waypoints (unconstrained)", plan_waypoints(WAYPOINTS, CONSTRAINTS))
    report(
        "plan_waypoints (max_path_deviation=0.05, cycle_time=0.004)",
        plan_waypoints(WAYPOINTS, CONSTRAINTS, options=ZuegigOptions(max_path_deviation=0.05, cycle_time=0.004)),
    )
