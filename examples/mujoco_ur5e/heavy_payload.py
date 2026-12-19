"""Compare two plans for an arm whose motors saturate at 45% of rated torque."""

import numpy as np

from vegam import constraint

from ..waypoints import VELOCITY, make_path
from .showcase import Comparison, Run, main, plan
from .ur5e import UR5e

TORQUE_FRACTION = 0.45


def compare(robot, path):
    baseline = [constraint.JointVelocity(VELOCITY), constraint.JointAcceleration(np.full(6, 40.0))]
    yield plan(path, baseline)
    yield plan(path, [*baseline, constraint.JointTorque(robot.inv_dyn, robot.torque_limit)])


def build():
    robot = UR5e(torque_fraction=TORQUE_FRACTION)
    runs = []
    for label, traj in zip(("Joint limits", "With joint torque limits"), compare(robot, make_path()), strict=False):
        samples = robot.simulate(traj)
        samples["value"] = 1000 * samples["error"]
        runs.append(Run(label, traj.duration, samples, f"{max(samples['value']):.1f} mm peak error"))
    yield Comparison("Carry a Heavy Payload", robot, tuple(runs), "Tool tracking error (mm)")


if __name__ == "__main__":
    main(build, __doc__)
