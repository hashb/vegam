"""Shared path, scene, and split-screen rendering for the MuJoCo examples."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import vegam
from vegam import constraint

from .ur5e import FRONT_VIEW, UR5e, write_video

FPS = 30
PLAYBACK_SPEED = 0.5
TOOL = (0.0, 0.0, 0.06)
BOX = mujoco.mjtGeom.mjGEOM_BOX
CONTACT = {"contype": 2, "conaffinity": 2}
VISUAL = {"contype": 0, "conaffinity": 0}

BASE_COLOR = (0.77, 0.25, 0.11)
LIMITED_COLOR = (0.06, 0.49, 0.54)
FONT = ImageFont.load_default(size=16)


def setup_cell(spec, mount):
    spec.geom("floor").contype = spec.geom("floor").conaffinity = 2
    floor = spec.texture("floor")
    floor.rgb1, floor.rgb2 = [0.91, 0.92, 0.92], [0.88, 0.90, 0.90]
    mount.geoms[0].rgba = [0.14, 0.19, 0.23, 1]


def tabletop_path(knots):
    """Joint-space spline with a level tool and a chosen wrist heading.

    Knots are (base, shoulder, elbow). Keeping the sum of the shoulder,
    elbow and wrist pitch fixed holds the tool vertical along the spline.
    """
    base, shoulder, elbow = np.asarray(knots).T
    pitch = -np.pi / 2 - shoulder - elbow
    wrist = np.full_like(base, -np.pi / 2)
    points = np.column_stack((base, shoulder, elbow, pitch, wrist, base))
    return vegam.SplineInterpolator(points, bc_type="clamped")


def joint_limits():
    return [constraint.JointVelocity(np.full(6, np.pi)), constraint.JointAcceleration(np.full(6, 20.0))]


def plan(path, limits, **kwargs):
    result = vegam.plan(path, limits, options=vegam.fast_plan_options(**kwargs))
    if not result.ok:
        raise RuntimeError(f"{result.status.name}: {result.data.message}")
    return result.trajectory


def free_at_tool(model, data, joint, offset):
    """Place a free body at a fixed offset from the tool, using the tool's rotation."""
    site = data.site("tool")
    rotation = site.xmat.reshape(3, 3)
    start = model.joint(joint).qposadr[0]
    data.qpos[start : start + 3] = site.xpos + rotation @ offset
    mujoco.mju_mat2Quat(data.qpos[start + 3 : start + 7], site.xmat)


@dataclass
class Run:
    label: str
    duration: float
    samples: dict
    result: str


@dataclass
class Comparison:
    label: str
    robot: UR5e
    runs: tuple
    measure: str
    threshold: float | None = None
    view: tuple = FRONT_VIEW
    inset: object = None
    traces: object = None  # (run, index) -> traces for UR5e.render


def frame_at(run, time):
    return min(np.searchsorted(run.samples["t"], time), len(run.samples["t"]) - 1)


def sticker(image, text, x, y, color=(0.12, 0.18, 0.23)):
    draw = ImageDraw.Draw(image)
    rgb = tuple(round(value * 255) for value in color)
    width = draw.textlength(text, font=FONT)
    draw.rounded_rectangle((x, y, x + width + 20, y + 28), radius=5, fill=rgb)
    draw.text((x + 10, y + 5), text, fill="white", font=FONT)


def split_screen(comparison):
    robot, runs = comparison.robot, comparison.runs
    end = max(run.samples["t"][-1] for run in runs)
    # Leave a full second of video for viewers to read the final results.
    for time in np.arange(0, end + 0.5, PLAYBACK_SPEED / FPS):
        panels = []
        for run, color in zip(runs, (BASE_COLOR, LIMITED_COLOR), strict=False):
            index = frame_at(run, time)
            pose = run.samples["qpos"][index]
            traces = comparison.traces(run, index) if comparison.traces is not None else ()
            image = Image.fromarray(robot.render(pose, view=comparison.view, traces=traces))
            sticker(image, run.label, 12, 12, color)
            if comparison.inset is not None:
                comparison.inset(image, run, index)
            if time >= run.samples["t"][-1]:
                sticker(image, f"{run.result}  |  {run.duration:.2f} s move", 12, robot.height - 40)
            panels.append(np.asarray(image))
        yield np.hstack(panels)


def closeup(image, robot, pose, view):
    inset = Image.fromarray(robot.render(pose, view=view)).resize((256, 144), Image.Resampling.LANCZOS)
    paste_inset(image, inset)


def paste_inset(image, inset):
    # Keep the bottom of the frame clear for the work surface and falling props.
    x, y = image.width - inset.width - 12, 12
    ImageDraw.Draw(image).rectangle((x - 2, y - 2, x + inset.width + 1, y + inset.height + 1), fill="#23313c")
    image.paste(inset, (x, y))


def main(build, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output", type=Path, help="write the split-screen MP4 to this path")
    args = parser.parse_args()
    for index, comparison in enumerate(build()):
        try:
            print(comparison.label)
            for run in comparison.runs:
                print(f"  {run.label}: {run.result}, motion {run.duration:.3f} s")
            if args.output:
                path = args.output if index == 0 else args.output.with_stem(f"{args.output.stem}-{index + 1}")
                path.parent.mkdir(parents=True, exist_ok=True)
                write_video(path, split_screen(comparison), fps=FPS)
                print(f"  Wrote {path}")
        finally:
            comparison.robot.close()
