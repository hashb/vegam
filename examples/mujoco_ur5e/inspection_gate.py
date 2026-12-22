"""Use a path-varying tool speed limit to control camera motion blur."""

import numpy as np
from PIL import Image

from vegam import constraint

from .showcase import (
    BOX,
    TOOL,
    VISUAL,
    Comparison,
    Run,
    joint_limits,
    main,
    paste_inset,
    plan,
    setup_cell,
    tabletop_path,
)
from .ur5e import UR5e

ZONE_HALF_WIDTH = 0.06  # path-position half-width around the middle waypoint
SPEED = 0.08  # m/s inside the inspection gate
FULL_SPEED = 2.5  # m/s away from the gate
RAMP = 0.02  # path length over which the cap returns to full speed
EXPOSURE = 0.048  # seconds, for both frames
PART_OFFSET = np.array([0.14, 0.0, 0.022]) + TOOL
PATTERN = (
    "1110101",
    "1011010",
    "1110011",
    "0011110",
    "1100111",
    "0100101",
    "1010110",
)


def decorate(spec, mount):
    setup_cell(spec, mount)
    part = mount.add_body(pos=PART_OFFSET)
    part.add_geom(type=BOX, size=[0.054, 0.054, 0.010], rgba=[0.94, 0.94, 0.88, 1], **VISUAL)
    for row, line in enumerate(PATTERN):
        for col, bit in enumerate(line):
            if bit == "1":
                part.add_geom(
                    type=BOX, size=[0.006, 0.006, 0.0005], pos=[(col - 3) * 0.012, (row - 3) * 0.012, -0.0105],
                    rgba=[0.05, 0.12, 0.17, 1], **VISUAL,
                )  # fmt: skip
    mount.add_geom(type=BOX, size=[0.057, 0.014, 0.008], pos=[0.075, 0, TOOL[2] + 0.03],
                   rgba=[0.24, 0.31, 0.35, 1], **VISUAL)  # fmt: skip
    spec.worldbody.add_geom(
        type=BOX,
        size=[0.14, 0.15, 0.02],
        pos=[-0.514, 0.0, 0.12],
        rgba=[0.17, 0.29, 0.33, 1],
        **VISUAL,
    )
    spec.worldbody.add_geom(
        type=BOX,
        size=[0.105, 0.055, 0.001],
        pos=[-0.514, 0.0, 0.141],
        rgba=[0.30, 0.77, 0.79, 1],
        **VISUAL,
    )
    spec.worldbody.add_camera(name="inspection", pos=[-0.514, 0.006, 0.63], fovy=18.0)


def build():
    robot = UR5e(payload=0.2, decorate=decorate)
    path = tabletop_path([(-0.82, -1.5, 1.7), (0, -1.5, 1.7), (0.9, -1.5, 1.7)])
    gate_s = float(path.waypoint_positions[1])
    zone = (gate_s - ZONE_HALF_WIDTH, gate_s + ZONE_HALF_WIDTH)

    def cap(s):
        # Hold SPEED across the whole zone and ramp back outside it. A step would
        # change between the solver's samples, where a violation can go unseen.
        distance = max(zone[0] - s, s - zone[1], 0.0)
        return SPEED + (FULL_SPEED - SPEED) * min(distance / RAMP, 1.0)

    gate = constraint.ToolVelocityNorm(robot.tool_velocity, cap, axes="x y z")
    baseline = joint_limits()
    trajectories = (plan(path, baseline), plan(path, [*baseline, gate]))
    runs, centers = [], {}
    for label, traj in zip(("Joint limits", "Local tool speed cap"), trajectories, strict=False):
        samples = robot.simulate(traj)
        t = samples["t"]
        speed = np.linalg.norm(np.gradient(samples["tool"], t, axis=0), axis=1)
        samples["value"] = speed
        center = float(traj.time_at_path_position(gate_s))
        centers[label] = center
        endpoints = [np.interp([center - EXPOSURE / 2, center + EXPOSURE / 2], t, col) for col in samples["tool"].T]
        smear = 1000 * np.linalg.norm(np.diff(endpoints, axis=1))
        runs.append(Run(label, traj.duration, samples, f"{smear:.1f} mm during exposure"))

    captures = {}

    def inset(image, run, index):
        t = run.samples["t"]
        center = centers[run.label]
        if t[index] < center + EXPOSURE / 2:
            return
        if run.label not in captures:
            exposures = np.linspace(center - EXPOSURE / 2, center + EXPOSURE / 2, 15)
            poses = np.column_stack([np.interp(exposures, t, q) for q in run.samples["qpos"].T])
            frames = [robot.render(pose, view="inspection") for pose in poses]
            blurred = Image.fromarray(np.rint(np.mean(frames, axis=0)).astype(np.uint8))
            left = (blurred.width - blurred.height) // 2
            captures[run.label] = blurred.crop((left, 0, left + blurred.height, blurred.height)).resize(
                (156, 156),
                Image.Resampling.LANCZOS,
            )
        paste_inset(image, captures[run.label])

    yield Comparison("The Inspection Gate", robot, tuple(runs), "Tool speed (m/s)", SPEED, inset=inset)


if __name__ == "__main__":
    main(build, __doc__)
