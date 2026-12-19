"""Reduce probe motion with a Cartesian jerk bound."""

import mujoco
import numpy as np

from vegam import constraint

from .showcase import TOOL, VISUAL, Comparison, Run, closeup, joint_limits, main, plan, setup_cell, tabletop_path
from .ur5e import UR5e

LENGTH = 0.20
TOLERANCE = 0.003  # m from the target
TARGET = np.array([-0.204, -0.263, 0.264])
JERK_LIMIT = 8.0
STIFFNESS = 5.0
DAMPING = 0.008
TIP = mujoco.mjtGeom.mjGEOM_SPHERE
ROD = mujoco.mjtGeom.mjGEOM_CAPSULE


def decorate(spec, mount):
    setup_cell(spec, mount)
    probe = mount.add_body(pos=np.asarray(TOOL) + [0, 0, 0.015])
    probe.add_joint(name="flex", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0], stiffness=STIFFNESS, damping=DAMPING)
    probe.add_geom(type=ROD, fromto=[0, 0, 0, 0, 0, LENGTH], size=[0.007, 0, 0],
                   rgba=[0.89, 0.45, 0.15, 1], mass=0.055, **VISUAL)  # fmt: skip
    probe.add_geom(type=TIP, size=[0.011, 0, 0], pos=[0, 0, LENGTH], rgba=[0.96, 0.3, 0.13, 1], mass=0.035, **VISUAL)
    probe.add_site(name="tip", pos=[0, 0, LENGTH])

    # A vertical crosshair slightly behind the tip so it stays visible.
    center = TARGET + [0.016, 0, 0]
    for direction, axis in enumerate(([0, 0.055, 0], [0, 0, 0.055])):
        spec.worldbody.add_geom(
            name=f"crosshair_{direction}", type=ROD, fromto=[*(center - axis), *(center + axis)],
            size=[0.0025, 0, 0], rgba=[0.12, 0.53, 0.54, 0.75], **VISUAL,
        )  # fmt: skip


def build():
    robot = UR5e(payload=0.2, decorate=decorate)
    path = tabletop_path([(-0.82, -1.8, 1.55), (-0.14, -1.8, 1.55), (0.86, -1.8, 1.55)])
    target = robot.tool_position(path(1.0)) - [0, 0, LENGTH + 0.015]
    # Align the nominal artwork to the undeformed tip at the endpoint.
    for direction in range(2):
        robot.model.geom(f"crosshair_{direction}").pos[:] += target - TARGET

    def error(model, data):
        tool = data.site("tool")
        nominal = tool.xpos + tool.xmat.reshape(3, 3)[:, 2] * (LENGTH + 0.015)
        tip = data.site("tip").xpos
        return 1000 * np.array([np.linalg.norm(tip - target), np.linalg.norm(tip - nominal)])

    baseline = joint_limits()
    bound = constraint.ToolJerkNorm(robot.tool_jerk, JERK_LIMIT, axes="x y z")
    times = (plan(path, baseline), plan(path, [*baseline, bound]))
    runs = []
    for label, traj in zip(("Joint limits", "With tool jerk cap"), times, strict=False):
        samples = robot.simulate(traj, hold=1.8, measure=error)
        target_error, samples["value"] = samples["value"].T
        invalid = np.flatnonzero(target_error > 1000 * TOLERANCE)
        last = invalid[-1] + 1 if len(invalid) else 0
        settled = max(traj.duration, samples["t"][last]) if last < len(samples["t"]) else None
        result = f"Ready at {settled:.2f} s" if settled is not None else "Still settling"
        runs.append(Run(label, traj.duration, samples, result))

    def inset(image, run, index):
        if run.samples["t"][index] > run.duration - 0.12:
            closeup(image, robot, run.samples["qpos"][index], (target, 0.19, 0, -3))

    yield Comparison("The Wobbling Probe", robot, tuple(runs), "Tip deflection (mm)", inset=inset)


if __name__ == "__main__":
    main(build, __doc__)
