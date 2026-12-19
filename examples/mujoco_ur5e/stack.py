"""Keep a stack on a level tray with a polyhedral acceleration constraint."""

import numpy as np

from vegam import constraint

from .showcase import (
    BOX,
    CONTACT,
    TOOL,
    Comparison,
    Run,
    closeup,
    free_at_tool,
    joint_limits,
    main,
    plan,
    setup_cell,
    tabletop_path,
)
from .ur5e import UR5e

TRAY = np.array(TOOL) + [0.14, 0, 0.052]
MU = 0.19
BLOCK_HEIGHT = 0.035
BLOCKS = ("teal", "amber", "coral")
COLORS = ([0.08, 0.63, 0.66, 1], [0.97, 0.71, 0.22, 1], [0.94, 0.35, 0.22, 1])


class TrayAcceleration(constraint.LinearConstraint):
    """Approximate the friction cone |a_xy| <= mu * (g + a_z) with eight linear rows."""

    def __init__(self, robot, mu):
        super().__init__(nb_constraints=8, nb_variables=3, constant_f=True)
        self.robot = robot
        self.mu = mu * np.cos(np.pi / 8)
        angle = np.arange(8) * np.pi / 4
        self.rows = np.column_stack((np.cos(angle), np.sin(angle), np.full(8, -self.mu)))
        self.bounds = np.full(8, self.mu * 9.81)

    def compute_constraint_params(self, path, s):
        q, qs, qss = (path(s, order) for order in range(3))
        a = np.array([self.robot.tool_velocity(p, tangent) for p, tangent in zip(q, qs, strict=False)])
        b = np.array([self.robot.tool_acceleration(*sample) for sample in zip(q, qs, qss, strict=False)])
        return a, b, np.zeros_like(a), self.rows, self.bounds, None, None

    def compute_limit_ratios(self, s, q, qd, qdd, qddd):
        acceleration = np.array([self.robot.tool_acceleration(*sample) for sample in zip(q, qd, qdd, strict=False)])
        return np.maximum(0.0, acceleration @ self.rows.T / self.bounds)


def decorate(spec, mount):
    setup_cell(spec, mount)
    mount.add_geom(type=BOX, pos=TRAY + [0, 0, 0.009], size=[0.12, 0.112, 0.009],
                   friction=[MU, 0.001, 0.0001], rgba=[0.16, 0.22, 0.26, 1], **CONTACT)  # fmt: skip
    for i, (name, color) in enumerate(zip(BLOCKS, COLORS, strict=False)):
        body = spec.worldbody.add_body(name=name, pos=[2, 0.2 * i, 1])
        body.add_freejoint(name=name)
        body.add_geom(type=BOX, size=[0.041, 0.041, BLOCK_HEIGHT / 2], rgba=color, mass=0.06,
                      friction=[MU, 0.001, 0.0001], **CONTACT)  # fmt: skip


def build():
    robot = UR5e(payload=0.3, decorate=decorate)
    path = tabletop_path([(-0.83, -1.55, 1.78), (-0.38, -1.47, 1.74), (0, -1.74, 1.67),
                          (0.56, -1.40, 1.84), (0.82, -1.49, 1.72)])  # fmt: skip
    offsets = np.array([TRAY - TOOL - [0, 0, (i + 0.5) * BLOCK_HEIGHT] for i in range(len(BLOCKS))])
    body_ids = [robot.model.body(name).id for name in BLOCKS]

    def initialize(model, data):
        for name, offset in zip(BLOCKS, offsets, strict=False):
            free_at_tool(model, data, name, offset)

    def displacement(model, data):
        tool = data.site("tool")
        positions = (data.xpos[body_ids] - tool.xpos) @ tool.xmat.reshape(3, 3)
        return 1000 * np.max(np.linalg.norm((positions - offsets)[:, :2], axis=1))

    baseline = joint_limits()
    cap = TrayAcceleration(robot, mu=0.70 * MU)
    runs = []
    for label, limits in (("Joint limits", baseline), ("With tray acceleration bound", [*baseline, cap])):
        traj = plan(path, limits)
        samples = robot.simulate(traj, hold=0.7, initialize=initialize, measure=displacement)
        runs.append(Run(label, traj.duration, samples, f"{max(samples['value']):.0f} mm peak slide"))

    def inset(image, run, index):
        pose = run.samples["qpos"][index]
        center = robot.tool_position(pose[: robot.dof]) + [0, TRAY[0], 0]
        closeup(image, robot, pose, (center, 0.52, 25, -53))

    yield Comparison("Stack on a Tray", robot, tuple(runs), "Maximum block slide (mm)", inset=inset)


if __name__ == "__main__":
    main(build, __doc__)
