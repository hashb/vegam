"""Compute, with vegam, the data of the animated diagrams of the documentation.

    python docs/viz/generate.py OUTPUT_DIR

writes OUTPUT_DIR/viz-data/<name>.js, each defining
``window.VEGAM_VIZ_DATA[<name>]``, which docs/_static/viz/vegam-viz.js loads
on the pages that show the diagram (a script rather than JSON, so that the
pages also work when opened from disk). docs/conf.py runs it on every build,
so the diagrams always show what the installed vegam computes.

Non-contact UR5e scenes are simulated with the pure-NumPy UR5eModel in
docs/viz/ur5e_model.py and rendered interactively in the browser with Three.js
(no MuJoCo, EGL, Pillow, or ffmpeg needed). The three multi-body contact scenes
(spill, suction, stack) are copied from docs/viz/baked/, generated offline by
docs/viz/bake_mujoco.py.
"""

from __future__ import annotations

import json
import logging
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np

import vegam
import vegam.algorithm as algo
import vegam.constraint as constraint

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BAKED_DIR = HERE / "baked"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from examples import controller_ticks, one_joint, stop_or_blend  # noqa: E402
from examples.stop_or_blend import WAYPOINTS as BLEND_WAYPOINTS  # noqa: E402
from examples.waypoints import ACCELERATION as ALIM  # noqa: E402
from examples.waypoints import JERK as JLIM  # noqa: E402
from examples.waypoints import VELOCITY as VLIM  # noqa: E402
from examples.waypoints import WAYPOINTS, make_path  # noqa: E402
from ur5e_model import (  # noqa: E402
    BLEND_VIEW,
    FRONT_VIEW,
    PROBE_LENGTH,
    PROBE_POS,
    STOP_OR_BLEND_VIEW,
    UR5eModel,
    joint_limits,
    plan,
    tabletop_path,
)

SHOULDER = 1  # the joint shown in the plots: shoulder lift, which carries the most load
SLOW = 0.5  # playback speed relative to real time
ANIM_FPS = 30
TORQUE_FRACTION = 0.45
BAKED_DATASETS = ("example-spill", "example-suction", "example-stack")


def r(a, digits=5):
    """Round for a compact output (lists of floats; inf as null)."""
    a = np.asarray(a, dtype=float)
    out = np.round(a, digits).tolist()
    if a.ndim == 0:
        return None if not np.isfinite(a) else out

    def clean(v):
        if isinstance(v, list):
            return [clean(x) for x in v]
        return v if np.isfinite(v) else None

    return clean(out)


def _sample_indices(t: np.ndarray, fps: int = ANIM_FPS) -> np.ndarray:
    targets = np.arange(0.0, float(t[-1]), 1.0 / fps)
    idx = np.clip(np.searchsorted(t, targets, side="left"), 0, len(t) - 1)
    return np.unique(np.append(idx, len(t) - 1))


def _view_list(view) -> list:
    return [list(view[0]), float(view[1]), float(view[2]), float(view[3])]


def second_order():
    return [constraint.JointVelocity(VLIM), constraint.JointAcceleration(ALIM)]


def third_order():
    return second_order() + [constraint.JointJerk(JLIM)]


def stage_rows(path, g, i):
    """Rows (cu, cx, rhs, end) of `cu u + cx x <= rhs` of stage i, as vegam compiles them."""
    delta = g[i + 1] - g[i]
    qs, qss = path([g[i], g[i + 1]], 1), path([g[i], g[i + 1]], 2)
    rows = []
    for j in range(len(VLIM)):
        for sign in (1.0, -1.0):
            rows.append([sign * qs[0, j], sign * qss[0, j], ALIM[j], 0])
            rows.append([sign * (qs[1, j] + 2 * delta * qss[1, j]), sign * qss[1, j], ALIM[j], 1])
        for end, cu in ((0, 0.0), (1, 2 * delta)):
            if abs(qs[end, j]) > 1e-12:
                rows.append([cu, 1.0, (VLIM[j] / abs(qs[end, j])) ** 2, end])
    rows.append([0.0, -1.0, 0.0, 0])
    rows = [row for row in rows if abs(row[0]) + abs(row[1]) > 1e-12]
    return [[float(v) for v in row] for row in rows]


def phase_data():
    """The phase plane of TOPP-RA: feasible and controllable sets, forward pass, stage LPs."""
    path = make_path()
    n = 30
    g = np.linspace(0, 1, n + 1)
    instance = algo.TOPPRA(
        path,
        second_order(),
        vegam.PlanOptions(
            gridpoints=g, enforcement=vegam.LimitEnforcementOptions(max_iterations=0, grid_refinements=0)
        ),
    )
    traj = instance.compute_trajectory()
    assert traj is not None, instance.problem_data.message
    data = instance.problem_data
    feasible = algo.TOPPRA(
        path,
        second_order(),
        vegam.PlanOptions(
            gridpoints=g, enforcement=vegam.LimitEnforcementOptions(max_iterations=0, grid_refinements=0)
        ),
    )
    feasible.compute_feasible_sets()
    fine_g = np.linspace(0, 1, 401)
    fine = algo.TOPPRA(
        path,
        second_order(),
        vegam.PlanOptions(
            gridpoints=fine_g, enforcement=vegam.LimitEnforcementOptions(max_iterations=0, grid_refinements=0)
        ),
    )
    fine.compute_feasible_sets()
    stages = [stage_rows(path, g, i) for i in range(n)]
    return {
        "gridpoints": r(g),
        "controllable": r(data.controllable_sets),
        "feasible": r(feasible.problem_data.feasible_sets),
        "x": r(data.path_velocities_squared),
        "mvc": {"s": r(fine_g), "x": r(fine.problem_data.feasible_sets[:, 1])},
        "stages": stages,
        "duration": round(traj.duration, 4),
    }


def refine_data():
    """The SLP iterations of TOPPRA3, from the TOPP-RA warm start to convergence."""
    path = make_path()
    cons = third_order()

    def run(iterations):
        instance = algo.TOPPRA3(
            path,
            cons,
            vegam.PlanOptions(
                enforcement=vegam.LimitEnforcementOptions(max_iterations=0, grid_refinements=0),
                toppra3=vegam.TOPPRA3Options(max_iterations=iterations),
            ),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            instance.compute_trajectory()
        return instance

    def frame(g, x, a, label):
        x = np.maximum(np.asarray(x), 0)
        if a is None:
            traj = vegam.parameterizer.QuinticSpline(path, g, np.sqrt(x))
        else:
            traj = vegam.parameterizer.QuinticSpline(path, g, np.sqrt(x), accelerations=a)
        t = np.linspace(0, traj.duration, 240)
        _, _, _, qddd = traj.eval_derivatives(t)
        return {
            "label": label,
            "duration": round(traj.duration, 4),
            "sd": r(np.sqrt(x)),
            "u": r(t / traj.duration, 4),
            "jerk": r((qddd / JLIM)[:, :3].T, 3),
            "max_jerk": round(float(np.max(np.abs(qddd / JLIM))), 4),
        }

    final = run(50)
    g = final.problem_data.gridpoints
    warm = run(0).problem_data
    frames = [frame(g, warm.path_velocities_squared, None, "TOPP-RA warm start")]
    for k in range(1, 51):
        data = run(k).problem_data
        if len(data.path_velocities_squared) != len(g) or len(data.path_accelerations) != len(g):
            continue
        frames.append(frame(g, data.path_velocities_squared, data.path_accelerations, f"SLP iteration {k}"))
        if np.allclose(data.path_velocities_squared, final.problem_data.path_velocities_squared, rtol=1e-6, atol=1e-9):
            break
    return {"gridpoints": r(g), "frames": frames}


def ratio_curves(traj, n=1500):
    """Largest ratio of joint velocity and acceleration to their limits, on a common grid of s."""
    grid = np.linspace(0, 1, 401)
    t = np.linspace(0, traj.duration, n)
    _, qd, qdd, _ = traj.eval_derivatives(t)
    s, _, _, _ = traj.eval_path_position(t)
    cell = np.clip(np.searchsorted(grid, s), 0, len(grid) - 1)
    out = {"s": r(grid, 4)}
    for name, values in (("v", np.max(np.abs(qd) / VLIM, axis=1)), ("a", np.max(np.abs(qdd) / ALIM, axis=1))):
        peak = np.zeros(len(grid))
        np.maximum.at(peak, cell, values)
        out[name] = r(peak, 4)
    return out


def enforcement_data():
    """TOPPRA on a coarse grid: the output after each solve of the limit enforcement."""
    path = make_path()
    g = np.linspace(0, 1, 11)
    frames = []
    for solves in range(1, 11):
        instance = algo.TOPPRA(
            path,
            second_order(),
            vegam.PlanOptions(
                gridpoints=g,
                enforcement=vegam.LimitEnforcementOptions(
                    max_iterations=solves if solves > 1 else 0, grid_refinements=0, uniform_slowdown=False
                ),
            ),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            instance.compute_trajectory()
        data = instance.problem_data
        traj = vegam.parameterizer.ConstAccel(path, data.gridpoints, data.path_velocities)
        curves = ratio_curves(traj)
        frames.append({"solve": solves, "duration": round(traj.duration, 4), **curves})
        if solves > 1 and data.status == vegam.ReturnCode.OK:
            break
    return {"gridpoints": r(g), "frames": frames}


# ------------------------------------------------------------------ the UR5e


def tool_trace(robot: UR5eModel, path, n: int = 160):
    lo, hi = np.asarray(path.path_interval).reshape(-1)
    return r([robot.tool_position(q) for q in path(np.linspace(lo, hi, n))], 4)


def series(run: dict, traj, joint: int = SHOULDER) -> dict:
    """Samples of a simulated run for the plots (120 Hz)."""
    t = run["t"]
    out = {"t": r(t, 4), "error": r(1000 * run["error"], 3)}
    s, _, _, _ = traj.eval_path_position(np.minimum(t, traj.duration))
    out["s"] = r(s, 4)
    out["tau"] = r(run["tau"][:, joint], 3)
    _, _, qdd, _ = traj.eval_derivatives(np.minimum(t, traj.duration))
    qdd[t > traj.duration] = 0
    out["qdd"] = r(qdd[:, joint], 3)
    return out


def anim_data(run: dict, with_tool: bool = False) -> dict:
    idx = _sample_indices(run["t"])
    out = {"t": r(run["t"][idx], 4), "q": r(run["qfull"][idx], 4)}
    if with_tool:
        out["tool"] = r(run["tool"][idx], 4)
    return out


def planned_torque(robot: UR5eModel, traj, t: np.ndarray, joint: int = SHOULDER) -> np.ndarray:
    q, qd, qdd, _ = traj.eval_derivatives(np.minimum(t, traj.duration))
    qd[t > traj.duration] = 0
    qdd[t > traj.duration] = 0
    return np.array([robot.inv_dyn(*state)[joint] for state in zip(q, qd, qdd, strict=False)])


def ur5e_data():
    """The UR5e timed by TOPPRA (acceleration limits) and TOPPRA3 (and jerk limits)."""
    robot = UR5eModel()
    path = make_path()
    reference = tool_trace(robot, path)
    markers = [r(robot.tool_position(q), 4) for q in WAYPOINTS]
    out = {
        "slow": SLOW,
        "joint": SHOULDER,
        "torque_limit": float(robot.torque_limit[SHOULDER]),
        "alim": float(ALIM[SHOULDER]),
        "scene": {
            "type": "default",
            "view": _view_list(FRONT_VIEW),
            "reference": reference,
            "markers": markers,
            "trace": True,
            "toolOffset": [0.0, 0.0, 0.06],
        },
    }
    for name, cons in (("toppra", second_order()), ("toppra3", third_order())):
        result = vegam.plan(path, cons)
        assert result.ok, result.data.message
        traj = result.trajectory
        run = robot.simulate(traj)
        out[name] = {"duration": round(traj.duration, 4), **series(run, traj), "anim": anim_data(run, with_tool=True)}
    return out


def torque_data():
    """Motors limited to 45% of their rated torque: planned without and with JointTorque."""
    robot = UR5eModel(torque_fraction=TORQUE_FRACTION)
    path = make_path()
    reference = tool_trace(robot, path)
    baseline = [constraint.JointVelocity(VLIM), constraint.JointAcceleration(np.full(6, 40.0))]
    plans = (
        ("without", plan(path, baseline)),
        ("with", plan(path, [*baseline, constraint.JointTorque(robot.inv_dyn, robot.torque_limit)])),
    )
    out = {
        "slow": SLOW,
        "joint": SHOULDER,
        "torque_limit": float(robot.torque_limit[SHOULDER]),
        "fraction": TORQUE_FRACTION,
        "scene": {
            "type": "default",
            "view": _view_list(FRONT_VIEW),
            "reference": reference,
            "markers": [],
            "trace": True,
            "toolOffset": [0.0, 0.0, 0.06],
        },
    }
    for name, traj in plans:
        run = robot.simulate(traj)
        saturated = np.any(np.abs(run["demand"]) > robot.torque_limit * (1 + 1e-6), axis=1)
        out[name] = {
            "duration": round(traj.duration, 4),
            "max_error": round(1000 * float(run["error"].max()), 2),
            "saturated": round(float(saturated.mean()), 3),
            **series(run, traj),
            "need": r(planned_torque(robot, traj, run["t"]), 3),
            "anim": anim_data(run, with_tool=True),
        }
    return out


def blend_data():
    """Pick and place along straight lines with rounded corners, for three tolerances."""
    robot = UR5eModel()
    markers = [r(robot.tool_position(q), 4) for q in BLEND_WAYPOINTS]
    out = {
        "slow": SLOW,
        "cases": [],
        "scene": {
            "type": "default",
            "view": _view_list(BLEND_VIEW),
            "markers": markers,
            "trace": True,
            "toolOffset": [0.0, 0.0, 0.06],
        },
    }
    for tolerance in (0.005, 0.05, 0.2):
        path = vegam.BlendedPath(BLEND_WAYPOINTS, tolerance)
        traj = plan(path, third_order())
        run = robot.simulate_kinematic(traj)
        speed = np.linalg.norm(np.gradient(run["tool"], run["t"], axis=0), axis=1)
        out["cases"].append(
            {
                "tolerance": tolerance,
                "duration": round(traj.duration, 4),
                "t": r(run["t"], 4),
                "speed": r(speed, 4),
                "reference": tool_trace(robot, path),
                "anim": anim_data(run, with_tool=True),
            }
        )
    return out


def _example_run(label: str, duration: float, samples: dict, result: str, plot_keys, anim: dict) -> dict:
    values = {key: r(samples[key], 4) for key in ("t", *plot_keys)}
    return {"label": label, "result": result, "duration": r(duration, 4), **values, "anim": anim}


def one_joint_data():
    robot = UR5eModel()
    trajectory = one_joint.plan_move()
    start = np.array([-0.6, -1.5, 1.7, -1.75, -1.57, 0.0])

    class ArmJoint:
        duration = trajectory.duration

        def eval_derivatives(self, t):
            t_arr = np.atleast_1d(np.asarray(t, dtype=float))
            q, qd, qdd, qddd = trajectory.eval_derivatives(t_arr)
            pad = np.zeros((len(t_arr), 5))
            q_full = np.hstack([q, pad]) + start
            qd_full = np.hstack([qd, pad])
            qdd_full = np.hstack([qdd, pad])
            qddd_full = np.hstack([qddd, pad])
            if np.ndim(t) == 0:
                return q_full[0], qd_full[0], qdd_full[0], qddd_full[0]
            return q_full, qd_full, qdd_full, qddd_full

    samples = robot.simulate_kinematic(ArmJoint())
    t = samples["t"]
    q, qd, qdd, _ = trajectory.eval_derivatives(np.minimum(t, trajectory.duration))
    samples.update(q_scalar=q[:, 0], qd=qd[:, 0], qdd=np.where(t <= trajectory.duration, qdd[:, 0], 0))
    plots = [["q_scalar", "Position (rad)", None], ["qd", "Velocity (rad/s)", 1.5], ["qdd", "Acceleration (rad/s²)", 4]]
    run = _example_run(
        "Single-joint move",
        trajectory.duration,
        samples,
        "1.2 rad travelled",
        [p[0] for p in plots],
        anim_data(samples),
    )
    return {
        "slow": SLOW,
        "cases": [{"label": "Single-joint move", "runs": [run], "plots": plots}],
        "scene": {"type": "cell", "view": _view_list(FRONT_VIEW), "toolOffset": [0.0, 0.0, 0.06]},
    }


def controller_ticks_data():
    robot = UR5eModel()
    _, on_time = controller_ticks.plan_move()
    trajectory = on_time.trajectory
    times, _, _, _, _ = trajectory.sample_at_cycle(controller_ticks.CYCLE_TIME)
    samples = robot.simulate_kinematic(trajectory)
    samples["value"] = np.minimum(samples["t"], trajectory.duration) / trajectory.duration
    plots = [["value", "Elapsed move fraction", None]]
    run = _example_run(
        "250 Hz controller clock",
        trajectory.duration,
        samples,
        f"Arrived on tick {len(times) - 1}",
        ["value"],
        anim_data(samples),
    )
    return {
        "slow": SLOW,
        "cases": [{"label": "250 Hz controller clock", "runs": [run], "plots": plots}],
        "scene": {
            "type": "cell",
            "view": _view_list(FRONT_VIEW),
            "toolOffset": [0.0, 0.0, 0.06],
            "cycleTime": float(controller_ticks.CYCLE_TIME),
            "totalTicks": int(len(times) - 1),
        },
    }


def stop_or_blend_data():
    robot = UR5eModel()
    segments, path, blended = stop_or_blend.compare()
    boundaries = np.r_[0.0, np.cumsum([segment.duration for segment in segments])]

    class Stops:
        duration = float(boundaries[-1])

        def eval_derivatives(self, t):
            t_arr = np.atleast_1d(np.asarray(t, dtype=float))
            qs = np.empty((len(t_arr), 6))
            qds = np.empty_like(qs)
            qdds = np.empty_like(qs)
            qddds = np.empty_like(qs)
            for k, tk in enumerate(t_arr):
                i = min(int(np.searchsorted(boundaries, tk, side="right")) - 1, len(segments) - 1)
                q, qd, qdd, qddd = segments[i].eval_derivatives(float(tk - boundaries[i]))
                qs[k], qds[k], qdds[k], qddds[k] = q, qd, qdd, qddd
            if np.ndim(t) == 0:
                return qs[0], qds[0], qdds[0], qddds[0]
            return qs, qds, qdds, qddds

    runs = []
    for title, traj in (("Stop at waypoints", Stops()), ("Blend between waypoints", blended)):
        samples = robot.simulate_kinematic(traj)
        samples["value"] = np.linalg.norm(np.gradient(samples["tool"], samples["t"], axis=0), axis=1)
        runs.append(
            _example_run(
                title,
                traj.duration,
                samples,
                f"{traj.duration:.2f} s total",
                ["value"],
                anim_data(samples, with_tool=True),
            )
        )
    by_waypoint = [r(robot.tool_position(q), 4) for q in path.waypoints]
    return {
        "slow": SLOW,
        "cases": [
            {
                "label": "Stop or blend at a waypoint",
                "runs": runs,
                "plots": [["value", "Tool speed (m/s)", None]],
            }
        ],
        "scene": {
            "type": "cell",
            "view": _view_list(STOP_OR_BLEND_VIEW),
            "reference": by_waypoint,
            "markers": by_waypoint,
            "trace": True,
            "toolOffset": [0.0, 0.0, 0.06],
        },
    }


def inspection_gate_data():
    """Path-varying tool speed limit for camera motion blur."""
    zone_half_width = 0.06
    speed = 0.08
    full_speed = 2.5
    ramp = 0.02
    exposure = 0.048
    part_offset = [0.14, 0.0, 0.082]  # TOOL + [0.14, 0.0, 0.022]
    pattern = ("1110101", "1011010", "1110011", "0011110", "1100111", "0100101", "1010110")

    robot = UR5eModel()
    path = tabletop_path([(-0.82, -1.5, 1.7), (0, -1.5, 1.7), (0.9, -1.5, 1.7)])
    gate_s = float(path.waypoint_positions[1])
    zone = (gate_s - zone_half_width, gate_s + zone_half_width)

    def cap(s):
        distance = max(zone[0] - s, s - zone[1], 0.0)
        return speed + (full_speed - speed) * min(distance / ramp, 1.0)

    gate = constraint.ToolVelocityNorm(robot.tool_velocity, cap, axes="x y z")
    baseline = joint_limits()
    runs = []
    for label, traj in zip(
        ("Joint limits", "Local tool speed cap"),
        (plan(path, baseline), plan(path, [*baseline, gate])),
        strict=False,
    ):
        samples = robot.simulate_kinematic(traj)
        t = samples["t"]
        samples["value"] = np.linalg.norm(np.gradient(samples["tool"], t, axis=0), axis=1)
        center = float(traj.time_at_path_position(gate_s))
        endpoints = [np.interp([center - exposure / 2, center + exposure / 2], t, col) for col in samples["tool"].T]
        smear = 1000 * np.linalg.norm(np.diff(endpoints, axis=1))
        exposures = np.linspace(center - exposure / 2, center + exposure / 2, 15)
        exposure_poses = np.column_stack([np.interp(exposures, t, q) for q in samples["q"].T])
        anim = anim_data(samples)
        anim["exposurePoses"] = r(exposure_poses, 4)
        anim["captureTime"] = round(center + exposure / 2, 4)
        runs.append(_example_run(label, traj.duration, samples, f"{smear:.1f} mm during exposure", ["value"], anim))
    return {
        "slow": SLOW,
        "cases": [{"label": "The Inspection Gate", "runs": runs, "plots": [["value", "Tool speed (m/s)", speed]]}],
        "scene": {
            "type": "inspection_gate",
            "view": _view_list(FRONT_VIEW),
            "partOffset": part_offset,
            "pattern": list(pattern),
            "inspectionPos": [-0.514, 0.006, 0.63],
            "inspectionFovy": 18.0,
            "toolOffset": [0.0, 0.0, 0.06],
        },
    }


def light_painting_data():
    """Paint with light: constant tool speed produces an even spirograph exposure."""
    speed = 0.4
    center = np.array([-0.62, 0.0, 0.5])
    size = 0.21
    pen = 0.09
    seed = np.array([0.0, -1.2, 1.2, 0.0, 1.57, 0.0])
    view = (center + [0.1, 0, -0.03], 0.85, 0, -4)

    robot = UR5eModel(tool_offset=(0.0, 0.0, pen - 0.06))
    t_param = np.linspace(0, 6 * np.pi, 600)
    u = 2 * np.cos(t_param) + 1.4 * np.cos(2 * t_param / 3)
    v = 2 * np.sin(t_param) - 1.4 * np.sin(2 * t_param / 3)
    scale = size / np.max(np.hypot(u, v))
    points = center + scale * np.column_stack((np.zeros(len(t_param)), u, v))
    q0 = robot.inverse_kinematics(points[:1], seed)[0]
    q_ik = robot.inverse_kinematics(points, q0)
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    path = vegam.SplineInterpolator(q_ik, length / length[-1], bc_type="clamped")

    baseline = [*joint_limits(), constraint.JointJerk(np.full(6, 150.0))]
    even = constraint.ToolVelocityNorm(robot.tool_velocity, speed, axes="x y z")
    runs = []
    for label, traj in zip(
        ("Joint limits", "With a tool speed limit"),
        (plan(path, baseline), plan(path, [*baseline, even])),
        strict=False,
    ):
        samples = robot.simulate_kinematic(traj, hold=0.6)
        t, tool = samples["t"], samples["tool"]
        samples["value"] = np.linalg.norm(np.gradient(tool, t, axis=0), axis=1)
        drawing = samples["value"][(t > 0.15 * traj.duration) & (t < 0.85 * traj.duration)]
        low, high = np.percentile(drawing, [5, 95])
        moving = t <= traj.duration + 1e-9
        spacing = np.linalg.norm(np.diff(tool[moving], axis=0), axis=1)
        light = np.diff(t[moving]) * speed / np.maximum(spacing, 1e-6)
        glow = np.clip(0.7 * light**1.5, 0.04, 1.0)
        anim = anim_data(samples)
        # Keep stroke geometry at full 120 Hz for a crisp hypotrochoid ribbon.
        anim["strokeT"] = r(t[moving], 4)
        anim["strokePts"] = r(tool[moving], 4)
        anim["strokeGlow"] = r(glow, 3)
        runs.append(
            _example_run(label, traj.duration, samples, f"Tool speed {low:.2f} to {high:.2f} m/s", ["value"], anim)
        )
    return {
        "slow": SLOW,
        "cases": [{"label": "Paint with Light", "runs": runs, "plots": [["value", "Tool speed (m/s)", speed]]}],
        "scene": {
            "type": "light_painting",
            "view": _view_list(view),
            "dark": True,
            "pen": pen,
            "toolOffset": [0.0, 0.0, pen - 0.06],
        },
    }


def wobbling_probe_data():
    """Reduce spring-hinged probe ringing with a Cartesian jerk bound."""
    tolerance = 0.003
    jerk_limit = 8.0
    robot = UR5eModel(probe=True)
    path = tabletop_path([(-0.82, -1.8, 1.55), (-0.14, -1.8, 1.55), (0.86, -1.8, 1.55)])
    target = robot.tool_position(path(1.0)) - [0, 0, PROBE_LENGTH + 0.015]

    def error(model: UR5eModel, q: np.ndarray, _qd: np.ndarray):
        tool_p, tool_r = model.tool_pose(q)
        nominal = tool_p + tool_r[:, 2] * (PROBE_LENGTH + 0.015)
        tip = model.probe_tip_position(q)
        return 1000.0 * np.array([np.linalg.norm(tip - target), np.linalg.norm(tip - nominal)])

    baseline = joint_limits()
    bound = constraint.ToolJerkNorm(robot.tool_jerk, jerk_limit, axes="x y z")
    runs = []
    for label, traj in zip(
        ("Joint limits", "With tool jerk cap"),
        (plan(path, baseline), plan(path, [*baseline, bound])),
        strict=False,
    ):
        samples = robot.simulate(traj, hold=1.8, measure=error)
        target_error, samples["value"] = samples["value"].T
        invalid = np.flatnonzero(target_error > 1000.0 * tolerance)
        last = int(invalid[-1]) + 1 if len(invalid) else 0
        settled = max(traj.duration, float(samples["t"][last])) if last < len(samples["t"]) else None
        result = f"Ready at {settled:.2f} s" if settled is not None else "Still settling"
        anim = anim_data(samples)
        anim["insetStart"] = round(traj.duration - 0.12, 4)
        runs.append(_example_run(label, traj.duration, samples, result, ["value"], anim))
    return {
        "slow": SLOW,
        "cases": [{"label": "The Wobbling Probe", "runs": runs, "plots": [["value", "Tip deflection (mm)", None]]}],
        "scene": {
            "type": "wobbling_probe",
            "view": _view_list(FRONT_VIEW),
            "inset": "wobbling_probe",
            "probePos": PROBE_POS.tolist(),
            "probeLength": PROBE_LENGTH,
            "target": r(target, 5),
            "toolOffset": [0.0, 0.0, 0.06],
        },
    }


DATASETS = {
    "phase": phase_data,
    "refine": refine_data,
    "enforcement": enforcement_data,
    "ur5e": ur5e_data,
    "torque": torque_data,
    "blend": blend_data,
    "example-one_joint": one_joint_data,
    "example-controller_ticks": controller_ticks_data,
    "example-stop_or_blend": stop_or_blend_data,
    "example-inspection_gate": inspection_gate_data,
    "example-light_painting": light_painting_data,
    "example-wobbling_probe": wobbling_probe_data,
}


def main(output: str) -> None:
    logging.getLogger("vegam").setLevel(logging.ERROR)  # expected failures of partial runs
    out_root = Path(output)
    directory = out_root / "viz-data"
    directory.mkdir(parents=True, exist_ok=True)
    # Remove any legacy viz-media directory left over from older builds.
    legacy_media = out_root / "viz-media"
    if legacy_media.exists():
        shutil.rmtree(legacy_media)

    for name, builder in DATASETS.items():
        payload = json.dumps(builder(), separators=(",", ":"), allow_nan=False)
        script = f"(window.VEGAM_VIZ_DATA=window.VEGAM_VIZ_DATA||{{}})[{json.dumps(name)}]={payload};\n"
        (directory / f"{name}.js").write_text(script)
        print(f"viz data: {name}.js ({len(script) // 1024} KiB)", flush=True)

    for name in BAKED_DATASETS:
        src = BAKED_DIR / f"{name}.js"
        dst = directory / f"{name}.js"
        if not src.exists():
            raise FileNotFoundError(f"Missing baked dataset {src}; run python docs/viz/bake_mujoco.py")
        shutil.copyfile(src, dst)
        print(f"viz data (baked): {name}.js ({dst.stat().st_size // 1024} KiB)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
