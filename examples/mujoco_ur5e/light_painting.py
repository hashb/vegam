"""Paint with light: an even stroke needs an even tool speed.

A camera with an open shutter photographs a light on the tool while the arm
draws a spirograph. The photo collects light where the tool lingers, so the
stroke is bright where the tool is slow and faint where it is fast.
"""

import mujoco
import numpy as np

import vegam
from vegam import constraint

from .showcase import VISUAL, Comparison, Run, joint_limits, main, plan, setup_cell
from .ur5e import UR5e

SPEED = 0.4  # m/s
CENTER = np.array([-0.62, 0.0, 0.5])  # of the drawing, in a vertical plane facing the camera
SIZE = 0.21  # m, radius of the drawing
PEN = 0.09  # m, from the flange block to the light
SEED = np.array([0.0, -1.2, 1.2, 0.0, 1.57, 0.0])  # the tool points at the camera (-x)
VIEW = (CENTER + [0.1, 0, -0.03], 0.85, 0, -4)


def decorate(spec, mount):
    setup_cell(spec, mount)
    spec.delete(mount.geoms[0])  # a light pen instead of the payload block
    tool = spec.site("tool")
    mount.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.018, PEN / 2], pos=[0, 0, PEN / 2 - 0.06],
                   rgba=[0.12, 0.12, 0.14, 1], **VISUAL)  # fmt: skip
    spec.add_material(name="lamp", rgba=[1, 0.85, 0.5, 1], emission=1)
    mount.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.011, 0, 0], pos=[0, 0, PEN - 0.06],
                   material="lamp", **VISUAL)  # fmt: skip
    tool.pos = [0, 0, PEN - 0.06]
    # A dark studio: the shutter stays open for the whole move.
    spec.texture("sky").rgb1, spec.texture("sky").rgb2 = [0.05, 0.06, 0.08], [0.01, 0.01, 0.02]
    spec.texture("floor").rgb1, spec.texture("floor").rgb2 = [0.16, 0.16, 0.18], [0.13, 0.13, 0.15]
    spec.visual.headlight.ambient = [0.12, 0.12, 0.12]
    spec.visual.headlight.diffuse = [0.3, 0.3, 0.3]


def spirograph(n=600):
    """A hypotrochoid in the vertical plane x = CENTER[0]."""
    t = np.linspace(0, 6 * np.pi, n)
    u = 2 * np.cos(t) + 1.4 * np.cos(2 * t / 3)
    v = 2 * np.sin(t) - 1.4 * np.sin(2 * t / 3)
    scale = SIZE / np.max(np.hypot(u, v))
    return CENTER + scale * np.column_stack((np.zeros(n), u, v))


def inverse_kinematics(robot, points, q):
    """Joint positions that put the light on each point, with the tool orientation of SEED."""
    model, data = robot.model, mujoco.MjData(robot.model)
    site, dof = robot.tool, robot.dof

    def pose(q):
        data.qpos[:dof] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        return data.site_xpos[site].copy(), data.site_xmat[site].reshape(3, 3).copy()

    _, target = pose(SEED)
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    out = []
    for point in points:
        for _ in range(100):
            position, rotation = pose(q)
            error = np.zeros(6)
            error[:3] = point - position
            mujoco.mju_mat2Quat(quat := np.zeros(4), (target @ rotation.T).ravel())
            mujoco.mju_quat2Vel(error[3:], quat, 1.0)
            if np.linalg.norm(error) < 1e-7:
                break
            mujoco.mj_jacSite(model, data, jacp, jacr, site)
            jac = np.vstack((jacp, jacr))[:, :dof]
            q = q + jac.T @ np.linalg.solve(jac @ jac.T + 1e-6 * np.eye(6), error)
        out.append(q)
    return np.array(out)


def exposure(samples, run_duration):
    """Light per stroke segment: proportional to the time the tool spends on it, 1 at SPEED."""
    t, tool = samples["t"], samples["tool"]
    moving = t <= run_duration + 1e-9
    spacing = np.linalg.norm(np.diff(tool[moving], axis=0), axis=1)
    return np.diff(t[moving]) * SPEED / np.maximum(spacing, 1e-6)


def build():
    robot = UR5e(payload=0.2, decorate=decorate)
    points = spirograph()
    q = inverse_kinematics(robot, points, inverse_kinematics(robot, points[:1], SEED)[0])
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    path = vegam.SplineInterpolator(q, length / length[-1], bc_type="clamped")

    baseline = [*joint_limits(), constraint.JointJerk(np.full(6, 150.0))]
    even = constraint.ToolVelocityNorm(robot.tool_velocity, SPEED, axes="x y z")
    trajectories = plan(path, baseline), plan(path, [*baseline, even])
    runs, light = [], {}
    for label, traj in zip(("Joint limits", "With a tool speed limit"), trajectories, strict=False):
        samples = robot.simulate(traj, hold=0.6)
        speed = np.linalg.norm(np.gradient(samples["tool"], samples["t"], axis=0), axis=1)
        samples["value"] = speed
        drawing = speed[(samples["t"] > 0.15 * traj.duration) & (samples["t"] < 0.85 * traj.duration)]
        low, high = np.percentile(drawing, [5, 95])
        light[label] = exposure(samples, traj.duration)
        runs.append(Run(label, traj.duration, samples, f"Tool speed {low:.2f} to {high:.2f} m/s"))

    def stroke(run, index):
        tool, glow = run.samples["tool"], np.clip(0.7 * light[run.label] ** 1.5, 0.04, 1)
        shown = min(index, len(glow))
        return [
            ((tool[k], tool[k + 1]), (g, 0.62 * g**1.5, 0.25 * g**3, 1), 0.0045, 1.0)
            for k, g in zip(range(shown), glow[:shown], strict=False)
        ]

    yield Comparison("Paint with Light", robot, tuple(runs), "Tool speed (m/s)", SPEED, view=VIEW, traces=stroke)


if __name__ == "__main__":
    main(build, __doc__)
