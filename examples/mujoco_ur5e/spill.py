"""Compare how joint jerk limits affect a cup of simulated particles."""

import mujoco
import numpy as np

from vegam import constraint

from .showcase import (
    BOX,
    CONTACT,
    TOOL,
    VISUAL,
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

CUP = np.array(TOOL) + [0.137, 0, 0.062]  # cup base in the mount frame
CUP_RADIUS = 0.056
CUP_DEPTH = 0.062
PARTICLE_RADIUS = 0.0054
WALL_THICKNESS = 0.003
WALL_SEGMENTS = 32
JERK_LIMIT = 200.0  # rad/s³


def fill_particles():
    """Pack staggered hexagonal layers just below the rim."""
    pitch = 2.03 * PARTICLE_RADIUS
    row_step = np.sqrt(3) * pitch / 2
    layer_step = np.sqrt(2 / 3) * pitch
    rows = np.arange(-int(CUP_RADIUS / row_step), int(CUP_RADIUS / row_step) + 1)
    columns = np.arange(-int(CUP_RADIUS / pitch) - 1, int(CUP_RADIUS / pitch) + 2)
    i, j = np.meshgrid(columns, rows)
    xy = np.stack(((i + (j % 2) / 2) * pitch, j * row_step), axis=-1).reshape(-1, 2)
    layers = []
    for layer, depth in enumerate(np.arange(PARTICLE_RADIUS, CUP_DEPTH - PARTICLE_RADIUS, layer_step)):
        staggered = xy + (layer % 2) * np.array([pitch / 2, row_step / 3])
        inside = staggered[np.linalg.norm(staggered, axis=1) <= CUP_RADIUS - PARTICLE_RADIUS]
        layers.append(np.column_stack((inside, np.full(len(inside), -depth))))
    return np.vstack(layers)


def glass_shell(spec):
    """A smooth glass wall with a rounded lip, separate from contact geometry."""
    r, h, thickness = CUP_RADIUS, CUP_DEPTH, WALL_THICKNESS
    profile = [(r + thickness, 0), (r + thickness, -h), (r + 0.8 * thickness, -h - 0.001),
               (r + 0.2 * thickness, -h - 0.001), (r, -h), (r, 0)]  # fmt: skip
    sides = 64
    angles = np.arange(sides) * (2 * np.pi / sides)
    vertices = [(radius * np.cos(a), radius * np.sin(a), depth) for radius, depth in profile for a in angles]
    faces = []
    for i in range(len(profile)):
        for j in range(sides):
            a, b = i * sides + j, i * sides + (j + 1) % sides
            c, d = ((i + 1) % len(profile)) * sides + j, ((i + 1) % len(profile)) * sides + (j + 1) % sides
            faces.extend((a, c, b, b, c, d))
    spec.add_mesh(name="glass_shell", uservert=np.ravel(vertices), userface=faces, smoothnormal=True)


def decorate(spec, mount, particle_names):
    setup_cell(spec, mount)
    # Packed particles create many contacts. Normal-only contacts let them
    # move past one another and keep the sparse contact solve inexpensive.
    spec.option.solver = mujoco.mjtSolver.mjSOL_CG
    spec.option.iterations = 28
    tray = [0.098, 0, CUP[2] + 0.008]
    mount.add_geom(type=BOX, pos=tray, size=[0.128, 0.093, 0.008], rgba=[0.19, 0.24, 0.28, 1], **CONTACT)
    cup = mount.add_body(pos=CUP)
    cup.add_site(name="cup_base", size=[0.001, 0.001, 0.001], rgba=[0, 0, 0, 0])
    glass_shell(spec)
    cup.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="glass_shell", rgba=[0.62, 0.83, 0.87, 0.24], **VISUAL)
    # Independent panels keep the glass hollow for contact purposes.
    wall_radius = CUP_RADIUS + WALL_THICKNESS / 2
    wall_width = wall_radius * np.tan(np.pi / WALL_SEGMENTS)
    for theta in np.arange(WALL_SEGMENTS) * (2 * np.pi / WALL_SEGMENTS):
        x, y = wall_radius * np.cos(theta), wall_radius * np.sin(theta)
        cup.add_geom(
            type=BOX, pos=[x, y, -CUP_DEPTH / 2], size=[WALL_THICKNESS / 2, wall_width, CUP_DEPTH / 2],
            quat=[np.cos(theta / 2), 0, 0, np.sin(theta / 2)], group=3, **CONTACT,
        )  # fmt: skip
    for i, name in enumerate(particle_names):
        particle = spec.worldbody.add_body(name=name, pos=[2.1 + (i // 32) * 0.025, (i % 32) * 0.025, 1.0])
        particle.add_freejoint(name=name)
        particle.add_geom(
            type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[PARTICLE_RADIUS, 0, 0], density=1000,
            condim=1, priority=1, solref=[0.004, 1.0], solimp=[0.96, 0.995, 0.001, 0.5, 2],
            rgba=[0.04, 0.66 + 0.014 * (i % 4), 0.83, 1], **CONTACT,
        )  # fmt: skip


def build():
    particles = fill_particles()
    particle_names = tuple(f"particle_{i}" for i in range(len(particles)))
    robot = UR5e(payload=0.25, decorate=lambda spec, mount: decorate(spec, mount, particle_names))
    path = tabletop_path([(-0.83, -1.55, 1.9), (-0.47, -1.5, 1.53), (-0.17, -1.56, 1.9),
                          (0.33, -1.6, 1.53), (0.84, -1.53, 1.8)])  # fmt: skip
    body_ids = [robot.model.body(name).id for name in particle_names]

    def initialize(model, data):
        offset = CUP - TOOL
        for name, pos in zip(particle_names, particles, strict=False):
            free_at_tool(model, data, name, offset + pos)

    def escaped(model, data):
        cup = data.site("cup_base")
        positions = (data.xpos[body_ids] - cup.xpos) @ cup.xmat.reshape(3, 3)
        return np.count_nonzero(
            np.linalg.norm(positions[:, :2], axis=1) > CUP_RADIUS + WALL_THICKNESS + PARTICLE_RADIUS
        )

    baseline = joint_limits()
    limited = [*baseline, constraint.JointJerk(np.full(6, JERK_LIMIT))]
    fast, smooth = plan(path, baseline), plan(path, limited)
    matched = plan(path, baseline, duration=max(fast.duration, smooth.duration))

    def inset(image, run, index):
        pose = run.samples["qpos"][index]
        center = robot.tool_position(pose[: robot.dof]) + [0, CUP[0], TOOL[2] - CUP[2]]
        closeup(image, robot, pose, (center + [0, 0, 0.036], 0.29, 20, -20))

    def run(label, traj):
        samples = robot.simulate(traj, lead_in=0.25, hold=0.65, initialize=initialize, measure=escaped)
        count = int(max(samples["value"]))
        return Run(label, traj.duration, samples, f"Peak outside cup: {count}/{len(particles)}")

    limited_run = run("With joint jerk cap", smooth)
    for title, unconstrained in (("Fastest retiming", fast), ("Equal-duration replay", matched)):
        runs = run("Joint limits", unconstrained), limited_run
        yield Comparison(title, robot, runs, "Particles outside cup", inset=inset)


if __name__ == "__main__":
    main(build, __doc__)
