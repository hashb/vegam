"""Keep a carton attached to an OnRobot VGC10 with a suction wrench constraint.

Four equal-stiffness cups share vertical load and roll/pitch moments.
The breakaway weld is a simplified seal model for visualization.
"""

from pathlib import Path

import mujoco
import numpy as np

from vegam import constraint

from .showcase import (
    BOX,
    CONTACT,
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

MASS = 0.42
GRIPPER_MASS = 0.814  # kg, VGC10 datasheet
GRIPPER_MESHES = Path(__file__).resolve().parent / "assets" / "onrobot_vgc10"
CUP_MOUNT_Z = 0.105
CUP_TIP_Z = CUP_MOUNT_Z + 0.08430  # axial extent of the supplied cup mesh
VACUUM_DWELL = 0.35
HALF_SPAN = 0.034
CUPS = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]]) * HALF_SPAN
CENTER = np.array([0.022, 0.0, 0.067])  # carton center in the tool frame
HALF_HEIGHT = 0.067
PULL_LIMIT = 2.3  # N per cup
SHEAR_LIMIT = 1.0  # N per cup, at the vertices of a conservative diamond
CUP_COLOR = np.array([0.11, 0.38, 0.40, 1])
HIGH_LOAD_COLOR = np.array([0.95, 0.18, 0.10, 1])
CONVEYOR = (-0.3699, 0.2592, 0.0436)
SHELF = (-0.1684, -0.4204, 0.0728)


class SuctionWrench(constraint.LinearConstraint):
    def __init__(self, robot, margin=1.0):
        super().__init__(nb_constraints=8, nb_variables=3, constant_f=True)
        self.robot = robot
        # The upright tool swaps world x/y and points down along z.
        x, y = CUPS.T[::-1]
        offset = CENTER[[1, 0, 2]] * [1, 1, -1]
        moments = np.cross(offset, np.eye(3)).T
        normal = np.array([0, 0, 0.25]) + np.outer(y, moments[0]) / (y @ y) - np.outer(x, moments[1]) / (x @ x)
        shear = np.array([[1, 1, 0], [1, -1, 0], [-1, 1, 0], [-1, -1, 0]]) / 4
        self.rows = MASS * np.vstack((normal / PULL_LIMIT, shear / SHEAR_LIMIT))
        self.bounds = np.full(8, margin)
        self.gravity = np.array([0, 0, 9.81])

    def compute_constraint_params(self, path, s):
        q, qs, qss = (path(s, order) for order in range(3))
        a = np.array([self.robot.tool_velocity(p, tangent) for p, tangent in zip(q, qs, strict=False)])
        b = np.array([self.robot.tool_acceleration(*sample) for sample in zip(q, qs, qss, strict=False)])
        return a, b, np.broadcast_to(self.gravity, a.shape), self.rows, self.bounds, None, None

    def compute_limit_ratios(self, s, q, qd, qdd, qddd):
        acceleration = np.array([self.robot.tool_acceleration(*sample) for sample in zip(q, qd, qdd, strict=False)])
        return np.maximum(0.0, self.utilization(acceleration) / self.bounds)

    def utilization(self, acceleration):
        return (acceleration + self.gravity) @ self.rows.T


def decorate(spec, mount):
    setup_cell(spec, mount)
    spec.delete(mount.geoms[0])  # replace the generic payload block with the VGC10
    mount.pos = spec.site("attachment_site").pos
    mount.ipos = [0, 0, 0.044]
    mount.inertia = [0.0014, 0.0014, 0.0014]
    mount.mass = GRIPPER_MASS
    spec.site("tool").pos = [0, 0, CUP_TIP_Z]
    spec.add_mesh(name="vgc10_body", file=str(GRIPPER_MESHES / "base_link.stl"))
    spec.add_mesh(name="vgc10_cup", file=str(GRIPPER_MESHES / "suction_cup.stl"))
    mesh = mujoco.mjtGeom.mjGEOM_MESH
    mount.add_geom(type=mesh, meshname="vgc10_body", rgba=[0.26, 0.31, 0.34, 1], **VISUAL)
    mount.add_geom(type=BOX, pos=[0, 0, CUP_MOUNT_Z - 0.004], size=[0.054, 0.054, 0.004],
                   rgba=[0.49, 0.54, 0.56, 1], **VISUAL)  # fmt: skip
    for i, (x, y) in enumerate(CUPS):
        mount.add_geom(name=f"cup_{i}", type=mesh, meshname="vgc10_cup", pos=[x, y, CUP_MOUNT_Z],
                       rgba=CUP_COLOR, **VISUAL)  # fmt: skip

    carton = spec.worldbody.add_body(name="carton", pos=[2.2, 0, 1])
    carton.add_freejoint(name="carton")
    carton.add_site(name="carton_grasp", size=[0.001, 0.001, 0.001], rgba=[0, 0, 0, 0])
    carton.add_geom(name="carton_contact", type=BOX, size=[0.087, 0.071, HALF_HEIGHT], pos=CENTER, mass=MASS,
                    rgba=[0.83, 0.52, 0.24, 1], **CONTACT)  # fmt: skip
    carton.add_geom(type=BOX, size=[0.010, 0.0715, HALF_HEIGHT + 0.0005], pos=CENTER, mass=0,
                    rgba=[0.93, 0.78, 0.54, 1], **VISUAL)  # fmt: skip
    spec.add_equality(name="suction", type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_SITE,
                      name1="tool", name2="carton_grasp", solref=[0.003, 1])  # fmt: skip
    spec.worldbody.add_geom(name="conveyor", type=BOX, pos=CONVEYOR, size=[0.15, 0.15, 0.026],
                            rgba=[0.20, 0.25, 0.28, 1], **CONTACT)  # fmt: skip
    for side in (-1, 1):
        spec.worldbody.add_geom(type=BOX, pos=np.array(CONVEYOR) + [side * 0.146, 0, 0.007],
                                size=[0.004, 0.151, 0.022], rgba=[0.62, 0.67, 0.67, 1], **VISUAL)  # fmt: skip
    spec.worldbody.add_geom(name="shelf", type=BOX, pos=SHELF, size=[0.15, 0.15, 0.026],
                            rgba=[0.10, 0.41, 0.44, 1], **CONTACT)  # fmt: skip


def build():
    robot = UR5e(decorate=decorate)
    path = tabletop_path([(-0.88, -1.72, 1.95), (-0.66, -1.66, 1.56), (-0.12, -1.77, 1.55),
                          (0.64, -1.65, 1.68), (0.92, -1.65, 1.8)])  # fmt: skip
    seal = robot.model.equality("suction").id
    load = SuctionWrench(robot)
    planner_limit = SuctionWrench(robot, margin=0.87)
    prev_velocity, ratios = np.zeros(3), np.zeros(8)
    filtered_acc = np.zeros(3)
    drop_time = None
    release_time = 0.0

    def initialize(model, data):
        nonlocal drop_time
        drop_time = None
        free_at_tool(model, data, "carton", [0, 0, 0])
        data.eq_active[seal] = False
        prev_velocity.fill(0)
        filtered_acc.fill(0)

    def update(model, data):
        nonlocal drop_time
        velocity = robot.tool_velocity(data.qpos[: robot.dof], data.qvel[: robot.dof])
        acceleration = (velocity - prev_velocity) / model.opt.timestep
        # Suppress contact chatter faster than the simple seal model resolves.
        filtered_acc[:] += 0.14 * (acceleration - filtered_acc)
        ratios[:] = load.utilization(filtered_acc)
        prev_velocity[:] = velocity
        if VACUUM_DWELL - 0.05 <= data.time < VACUUM_DWELL and drop_time is None:
            data.eq_active[seal] = True
        if data.eq_active[seal]:
            if np.max(ratios) > 1:
                drop_time = data.time
                data.eq_active[seal] = False
            elif data.time >= release_time:
                data.eq_active[seal] = False

    def measure(model, data):
        return [np.max(ratios), *ratios[:4]]

    # Ease off the conveyor, then allow the normal joint acceleration limits.
    gentle_lift = lambda s: 0.16 + 0.84 * min(1.0, (s / 0.6) ** 2)
    baseline = [joint_limits()[0], constraint.JointAcceleration(np.full(6, 20.0), scale=gentle_lift)]
    placement_contact = {robot.model.geom("carton_contact").id, robot.model.geom("shelf").id}
    runs = []
    for label, limits in (("Joint limits", baseline), ("With suction wrench limits", [*baseline, planner_limit])):
        traj = plan(path, limits)
        release_time = VACUUM_DWELL + traj.duration + 0.20
        samples = robot.simulate(
            traj, lead_in=VACUUM_DWELL, hold=0.65, initialize=initialize, update=update, measure=measure
        )
        values = samples["value"]
        samples["value"], samples["cup_loads"] = values[:, 0], values[:, 1:]
        on_shelf = any(set(contact.geom) == placement_contact for contact in robot.data.contact)
        result = "Carton placed" if on_shelf else "Carton missed shelf"
        if drop_time is not None:
            result = f"Grasp broke at {drop_time:.2f} s"
        runs.append(Run(label, traj.duration, samples, result))

    def inset(image, run, index):
        pose = run.samples["qpos"][index]
        for i, ratio in enumerate(run.samples["cup_loads"][index]):
            stress = np.clip((ratio - 0.60) / 0.40, 0, 1)
            robot.model.geom(f"cup_{i}").rgba[:] = (1 - stress) * CUP_COLOR + stress * HIGH_LOAD_COLOR
        center = robot.tool_position(pose[: robot.dof]) + [0, 0, 0.025]
        closeup(image, robot, pose, (center, 0.53, 20, -8))
        for i in range(len(CUPS)):
            robot.model.geom(f"cup_{i}").rgba[:] = CUP_COLOR

    yield Comparison("Don’t Drop the Box", robot, tuple(runs), "Demand / suction limit", 1.0, inset=inset)


if __name__ == "__main__":
    main(build, __doc__)
