"""A UR5e simulated in MuJoCo, for the animated diagrams of the documentation.

The robot is the UR5e of MuJoCo Menagerie (BSD 3-Clause, copyright ROS-Industrial
Consortium, derived from Universal Robots' description), downloaded at a fixed commit. This module:

- loads it with a 5 kg payload at the tool, and its position servos replaced by
  torque motors that saturate at a given fraction of the rated joint torques;
- gives vegam the dynamics and kinematics of the same model (``inv_dyn`` for
  ``constraint.JointTorque``, ``tool_position``);
- simulates a vegam trajectory: computed-torque tracking at 1 kHz, the motor
  torques clamped at their limits;
- renders frames headless (``MUJOCO_GL=egl``) and writes MP4 videos.
"""

import os
import sys
import urllib.request
from pathlib import Path

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

MENAGERIE_COMMIT = "526cc497b73413ecd990200b926be9357c6e6b26"
MENAGERIE_URL = (
    "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{commit}/universal_robots_ur5e/{file}"
)
MESHES = [
    "base_0", "base_1", "shoulder_0", "shoulder_1", "shoulder_2", "upperarm_0", "upperarm_1", "upperarm_2",
    "upperarm_3", "forearm_0", "forearm_1", "forearm_2", "forearm_3", "wrist1_0", "wrist1_1", "wrist1_2",
    "wrist2_0", "wrist2_1", "wrist2_2", "wrist3",
]  # fmt: skip
FILES = ["ur5e.xml", "LICENSE"] + [f"assets/{name}.obj" for name in MESHES]

PAYLOAD_KG = 5.0  # the rated payload of the UR5e
# The workcell lies in front of the arm on the negative-x side of the base.
FRONT_VIEW = ((-0.36, -0.04, 0.32), 1.38, 24, -26)


def fetch_menagerie(directory=None):
    """The directory of Menagerie's UR5e, downloaded on first use.

    ``directory`` defaults to $VEGAM_MENAGERIE_DIR, else ~/.cache/vegam/menagerie/<commit>.
    """
    if directory is None:
        directory = (
            os.environ.get("VEGAM_MENAGERIE_DIR") or Path.home() / ".cache" / "vegam" / "menagerie" / MENAGERIE_COMMIT
        )
    root = Path(directory) / "universal_robots_ur5e"
    for file in FILES:
        target = root / file
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        url = MENAGERIE_URL.format(commit=MENAGERIE_COMMIT, file=file)
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
        target.with_suffix(target.suffix + ".part").write_bytes(data)
        target.with_suffix(target.suffix + ".part").rename(target)
    return root


class UR5e:
    """The UR5e scene: model, data for simulation, and data for vegam's callbacks."""

    def __init__(self, torque_fraction=1.0, payload=PAYLOAD_KG, directory=None, width=640, height=360, decorate=None):
        root = fetch_menagerie(directory)
        spec = mujoco.MjSpec.from_file(str(root / "ur5e.xml"))
        mount = self._scene(spec, payload, width, height)
        if decorate is not None:
            decorate(spec, mount)
        self.model = spec.compile()
        m = self.model
        m.opt.timestep = 0.001
        # Torque motors: force = ctrl, clamped at the limits.
        self.rated = m.actuator_forcerange[:, 1].copy()  # 150, 150, 150, 28, 28, 28 N m
        self.torque_limit = torque_fraction * self.rated
        m.actuator_gaintype[:] = mujoco.mjtGain.mjGAIN_FIXED
        m.actuator_gainprm[:] = 0
        m.actuator_gainprm[:, 0] = 1
        m.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_NONE
        m.actuator_biasprm[:] = 0
        m.actuator_ctrlrange[:] = np.stack([-self.torque_limit, self.torque_limit], axis=1)
        m.actuator_forcerange[:] = m.actuator_ctrlrange
        m.actuator_ctrllimited[:] = 1
        m.actuator_forcelimited[:] = 1
        self.data = mujoco.MjData(m)
        self._calc = mujoco.MjData(m)
        # Free props and their attachments belong to the simulation state.
        self._calc.eq_active[:] = 0
        self.tool = m.site("tool").id
        self.dof = m.nu
        self._render_data = mujoco.MjData(m)
        self._renderer = None
        self.width, self.height = width, height

    @staticmethod
    def _scene(spec, payload, width, height):
        spec.visual.global_.offwidth = max(width, 640)
        spec.visual.global_.offheight = max(height, 480)
        spec.visual.map.znear = 0.01
        spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
        spec.visual.headlight.diffuse = [0.5, 0.5, 0.5]
        spec.visual.headlight.specular = [0.0, 0.0, 0.0]
        texture, builtin = mujoco.mjtTexture, mujoco.mjtBuiltin
        spec.add_texture(name="sky", type=texture.mjTEXTURE_SKYBOX, builtin=builtin.mjBUILTIN_GRADIENT,
                         rgb1=[0.97, 0.97, 0.98], rgb2=[0.86, 0.88, 0.9], width=256, height=1536)  # fmt: skip
        spec.add_texture(name="floor", type=texture.mjTEXTURE_2D, builtin=builtin.mjBUILTIN_CHECKER,
                         rgb1=[0.93, 0.93, 0.93], rgb2=[0.86, 0.86, 0.86], width=300, height=300)  # fmt: skip
        material = spec.add_material(name="floor", texrepeat=[8, 8], reflectance=0.0)
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor"
        world = spec.worldbody
        world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.05], material="floor",
                       contype=0, conaffinity=0)  # fmt: skip
        world.add_light(
            pos=[0, 0, 3],
            dir=[0.2, 0.3, -1.0],
            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
            castshadow=False,
            diffuse=[0.45, 0.45, 0.45],
        )
        # A 5 kg block at the flange, with the tool point at its far end.
        flange = spec.body("wrist_3_link")
        block = flange.add_body(name="payload", pos=[0, 0.16, 0], quat=[-1, 1, 0, 0])
        block.mass = payload
        block.inertia = [0.012, 0.012, 0.008]
        block.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.045, 0.045, 0.06], rgba=[0.95, 0.6, 0.25, 1],
                       contype=0, conaffinity=0, group=2)  # fmt: skip
        block.add_site(name="tool", pos=[0, 0, 0.06])
        return block

    # ---------------------------------------------------------- for vegam

    def inv_dyn(self, q, qd, qdd):
        """Joint torques M(q) qdd + C(q, qd) qd + g(q) of the model (mj_inverse)."""
        d = self._calc
        dof = self.dof
        d.qpos[:dof], d.qvel[:dof], d.qacc[:dof] = q, qd, qdd
        mujoco.mj_inverse(self.model, d)
        return d.qfrc_inverse[:dof].copy()

    def tool_position(self, q):
        d = self._calc
        d.qpos[: self.dof] = q
        mujoco.mj_kinematics(self.model, d)
        return d.site_xpos[self.tool].copy()

    def tool_jacobian(self, q):
        d, m = self._calc, self.model
        d.qpos[: self.dof] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        jac = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jac, None, self.tool)
        return jac[:, : self.dof]

    def tool_velocity(self, q, qd):
        return self.tool_jacobian(q) @ qd

    def tool_acceleration(self, q, qd, qdd):
        return self.tool_jacobian(q) @ qdd + self._jacobian_derivative(q, qd) @ qd

    def _jacobian_derivative(self, q, direction):
        h = 1e-4 / max(1.0, np.linalg.norm(direction))
        return (self.tool_jacobian(q + h * direction) - self.tool_jacobian(q - h * direction)) / (2 * h)

    def tool_jerk(self, q, qd, qdd, qddd):
        jac = self.tool_jacobian(q)
        # Centered directional differences of the translational Jacobian.
        h = 1e-4 / max(1.0, np.linalg.norm(qd))
        plus, minus = self.tool_jacobian(q + h * qd), self.tool_jacobian(q - h * qd)
        first = (plus - minus) / (2 * h)
        second = (plus - 2 * jac + minus) / h**2
        return jac @ qddd + 3 * first @ qdd + (second + self._jacobian_derivative(q, qdd)) @ qd

    # ---------------------------------------------------------- simulation

    def simulate(self, traj, hold=0.4, every=1 / 120, initialize=None, update=None, measure=None, lead_in=0.0):
        """Track ``traj`` with computed torque plus PD, the torques clamped at the limits.

        Returns samples every ``every`` seconds: times, joint positions, motor
        torques, the torques the controller asked for, the tool position and
        the tool error [m] (distance to where the trajectory puts the tool).
        An optional scene can initialize its props, update them on each step,
        and measure a value at each recorded frame. Use ``lead_in`` seconds
        at the initial pose to let the scene settle before moving.
        """
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        q0, _, _, _ = traj.eval_derivatives(0.0)
        dof = self.dof
        d.qpos[:dof] = q0
        mujoco.mj_forward(m, d)
        if initialize is not None:
            initialize(m, d)
            mujoco.mj_forward(m, d)
        kp = np.array([4000.0, 4000.0, 4000.0, 800.0, 800.0, 800.0])
        kd = 2.0 * 0.7 * np.sqrt(kp * np.array([2.0, 2.0, 1.0, 0.1, 0.1, 0.1]))
        steps = int(round((lead_in + traj.duration + hold) / m.opt.timestep))
        stride = max(1, int(round(every / m.opt.timestep)))
        out = {"t": [], "q": [], "tau": [], "demand": [], "error": [], "tool": [], "qpos": [], "value": []}
        for k in range(steps + 1):
            move_time = d.time - lead_in
            q_ref, qd_ref, qdd_ref, _ = traj.eval_derivatives(min(max(move_time, 0.0), traj.duration))
            if move_time < 0.0 or move_time > traj.duration:
                qd_ref, qdd_ref = 0 * qd_ref, 0 * qdd_ref
            q, qd = d.qpos[:dof], d.qvel[:dof]
            demand = self.inv_dyn(q_ref, qd_ref, qdd_ref) + kp * (q_ref - q) + kd * (qd_ref - qd)
            d.ctrl[:] = np.clip(demand, -self.torque_limit, self.torque_limit)
            if update is not None:
                update(m, d)
            if k % stride == 0:
                out["t"].append(d.time)
                out["q"].append(q.copy())
                out["qpos"].append(d.qpos.copy())
                out["tau"].append(d.ctrl.copy())
                out["demand"].append(demand)
                tool = self.tool_position(q)
                out["tool"].append(tool)
                out["error"].append(np.linalg.norm(tool - self.tool_position(q_ref)))
                if measure is not None:
                    out["value"].append(measure(m, d))
            mujoco.mj_step(m, d)
        return {key: np.array(value) for key, value in out.items()}

    # ---------------------------------------------------------- rendering

    def render(self, q, view=None, traces=(), markers=()):
        """An RGB frame of the robot at ``q``.

        ``view`` is (lookat, distance, azimuth, elevation) of the camera,
        ``traces`` are (points, rgba) polylines, optionally followed by a width
        [m] and an emission (0 to 1), and ``markers`` are (point, rgba)
        spheres, in world coordinates.
        """
        camera = view
        if not isinstance(view, str):
            lookat, distance, azimuth, elevation = view or FRONT_VIEW
            camera = mujoco.MjvCamera()
            camera.lookat[:] = lookat
            camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, self.height, self.width, max_geom=20000)
            self._options = mujoco.MjvOption()
            self._options.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        d = self._render_data
        d.qpos[:] = q
        mujoco.mj_forward(self.model, d)
        r = self._renderer
        r.update_scene(d, camera=camera, scene_option=self._options)
        scene = r.scene

        def add(kind, size, pos, rgba):
            if scene.ngeom >= scene.maxgeom:
                return None
            g = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(g, kind, size, pos, np.eye(3).ravel(), np.asarray(rgba, dtype=np.float32))
            scene.ngeom += 1
            return g

        for points, rgba, *style in traces:
            width, emission = (*style, *(0.004, 0.0)[len(style) :])
            for a, b in zip(points[:-1], points[1:], strict=False):
                g = add(mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), rgba)
                if g is not None:
                    mujoco.mjv_connector(
                        g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, np.asarray(a, float), np.asarray(b, float)
                    )
                    g.emission = emission
        for point, rgba in markers:
            add(mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.014, 0, 0]), np.asarray(point, dtype=float), rgba)
        return r.render().copy()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


def write_video(path, frames, fps=30):
    """Write RGB frames to an H.264 MP4 (yuv420p, plays in every browser)."""
    import imageio.v2 as imageio

    with imageio.get_writer(
        str(path), fps=fps, codec="libx264", quality=None, pixelformat="yuv420p",
        ffmpeg_params=["-crf", "27", "-preset", "slow", "-movflags", "+faststart"], macro_block_size=8,
    ) as writer:  # fmt: skip
        for frame in frames:
            writer.append_data(frame)
