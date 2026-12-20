"""Compute, with vegam, the data of the animated diagrams of the documentation.

    python docs/viz/generate.py OUTPUT_DIR

writes OUTPUT_DIR/viz-data/<name>.js, each defining
``window.VEGAM_VIZ_DATA[<name>]``, which docs/_static/viz/vegam-viz.js loads
on the pages that show the diagram (a script rather than JSON, so that the
pages also work when opened from disk). docs/conf.py runs it on every build,
so the diagrams always show what the installed vegam computes.

Robot trajectories are simulated with the UR5e from MuJoCo Menagerie and
rendered to videos in OUTPUT_DIR/viz-media/. The example programs live in
examples/.
"""

import json
import logging
import multiprocessing
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import vegam
import vegam.algorithm as algo
import vegam.constraint as constraint

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples import controller_ticks, one_joint, stop_or_blend  # noqa: E402
from examples.mujoco_ur5e import (  # noqa: E402
    heavy_payload,
    inspection_gate,
    light_painting,
    spill,
    stack,
    suction,
    wobbling_probe,
)
from examples.mujoco_ur5e.showcase import (  # noqa: E402
    FPS,
    Comparison,
    Run,
    split_screen,
    sticker,
)
from examples.mujoco_ur5e.showcase import PLAYBACK_SPEED as SLOW  # noqa: E402
from examples.mujoco_ur5e.ur5e import UR5e, fetch_menagerie, write_video  # noqa: E402
from examples.stop_or_blend import WAYPOINTS as BLEND_WAYPOINTS  # noqa: E402
from examples.waypoints import ACCELERATION as ALIM  # noqa: E402
from examples.waypoints import JERK as JLIM  # noqa: E402
from examples.waypoints import VELOCITY as VLIM  # noqa: E402
from examples.waypoints import WAYPOINTS, make_path  # noqa: E402

SHOULDER = 1  # the joint shown in the plots: shoulder lift, which carries the most load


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


def second_order():
    return [constraint.JointVelocity(VLIM), constraint.JointAcceleration(ALIM)]


def third_order():
    return second_order() + [constraint.JointJerk(JLIM)]


def stage_rows(path, g, i):
    """Rows (cu, cx, rhs, end) of `cu u + cx x <= rhs` of stage i, as vegam compiles them.

    TOPP-RA's interpolation discretization: the constraints hold at gridpoint i (end=0)
    for (u, x) and at gridpoint i + 1 (end=1) for (u, x + 2 delta u).
    """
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
    # A joint that does not move on the path (0 <= limit) adds no row.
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
            "jerk": r((qddd / JLIM)[:, :3].T, 3),  # the three large joints
            "max_jerk": round(float(np.max(np.abs(qddd / JLIM))), 4),
        }

    final = run(50)
    g = final.problem_data.gridpoints
    # Without SLP iterations, TOPPRA3 returns its TOPP-RA warm start (a separate
    # TOPPRA solve on the same grid differs from it by about 1%).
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
    # The largest value in each cell of the grid, so that peaks are kept.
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
                # Frame 1 disables checking (max_iterations=0); frames 2..10 run up to `solves` solves.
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

MEDIA = Path(".")


def tool_trace(robot, path, n=160):
    lo, hi = np.asarray(path.path_interval).reshape(-1)
    return [robot.tool_position(q) for q in path(np.linspace(lo, hi, n))]


def label(frame, text):
    """Draw a caption in the top-left corner of a frame."""
    from PIL import Image, ImageDraw, ImageFont

    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.load_default(size=22)
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    draw.text((16, 12), text, fill=(25, 25, 25), font=font)
    return np.asarray(image)


def render_runs(robot, runs, name, reference=None, markers=(), view=None):
    """Render simulated runs side by side, at half speed, into MEDIA/<name>.mp4.

    ``runs`` are (caption, samples of UR5e.simulate); the tool trace of each run
    is drawn as it goes, over the trace of the path (``reference``).
    """
    end = max(run["t"][-1] for _, run in runs)

    def frames():
        for time in np.arange(0, end + 1e-9, SLOW / FPS):
            row = []
            for caption, run in runs:
                k = min(np.searchsorted(run["t"], time), len(run["t"]) - 1)
                done = run["tool"][: k + 1 : 3].tolist() + [run["tool"][k].tolist()]
                traces = [(reference, (0.62, 0.62, 0.62, 1)), (done, (0.15, 0.45, 0.85, 1))]
                image = robot.render(run["q"][k], view=view, traces=traces, markers=markers)
                row.append(label(image, caption) if caption else image)
            yield np.hstack(row)

    write_video(MEDIA / f"{name}.mp4", frames(), fps=FPS)
    print(f"viz media: {name}.mp4")
    return f"{name}.mp4"


def series(run, traj, joint=SHOULDER):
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


def planned_torque(robot, traj, t, joint=SHOULDER):
    """The torque the trajectory needs at the times t (inverse dynamics, at rest after its end)."""
    q, qd, qdd, _ = traj.eval_derivatives(np.minimum(t, traj.duration))
    qd[t > traj.duration] = 0
    qdd[t > traj.duration] = 0
    return np.array([robot.inv_dyn(*state)[joint] for state in zip(q, qd, qdd, strict=False)])


def ur5e_data():
    """The UR5e timed by TOPPRA (acceleration limits) and TOPPRA3 (and jerk limits), simulated."""
    robot = UR5e()
    path = make_path()
    reference = tool_trace(robot, path)
    markers = [(robot.tool_position(q), (0.1, 0.1, 0.1, 1)) for q in WAYPOINTS]
    out = {
        "slow": SLOW,
        "joint": SHOULDER,
        "torque_limit": float(robot.torque_limit[SHOULDER]),
        "alim": float(ALIM[SHOULDER]),
    }
    runs = []
    for name, cons, caption in (("toppra", second_order(), "TOPPRA"), ("toppra3", third_order(), "TOPPRA3")):
        result = vegam.plan(path, cons)
        assert result.ok, result.data.message
        traj = result.trajectory
        run = robot.simulate(traj)
        runs.append((caption, run))
        out[name] = {"duration": round(traj.duration, 4), **series(run, traj)}
    out["video"] = render_runs(robot, runs, "ur5e_toppra_vs_toppra3", reference, markers)
    robot.close()
    return out


def torque_data():
    """Motors limited to 45% of their rated torque: planned without and with JointTorque, simulated."""
    robot = UR5e(torque_fraction=heavy_payload.TORQUE_FRACTION)
    path = make_path()
    reference = tool_trace(robot, path)
    cases = (("without", "Without torque limits"), ("with", "With JointTorque"))
    out = {
        "slow": SLOW,
        "joint": SHOULDER,
        "torque_limit": float(robot.torque_limit[SHOULDER]),
        "fraction": heavy_payload.TORQUE_FRACTION,
    }
    runs = []
    for (name, caption), traj in zip(cases, heavy_payload.compare(robot, path), strict=False):
        run = robot.simulate(traj)
        runs.append((caption, run))
        saturated = np.any(np.abs(run["demand"]) > robot.torque_limit * (1 + 1e-6), axis=1)
        out[name] = {
            "duration": round(traj.duration, 4),
            "max_error": round(1000 * float(run["error"].max()), 2),
            "saturated": round(float(saturated.mean()), 3),
            **series(run, traj),
            "need": r(planned_torque(robot, traj, run["t"]), 3),
        }
    out["video"] = render_runs(robot, runs, "ur5e_torque_limits", reference)
    robot.close()
    return out


BLEND_VIEW = ((-0.22, 0.0, 0.24), 1.45, 24, -34)


def blend_data():
    """Pick and place along straight lines with rounded corners, for three tolerances."""
    robot = UR5e()
    markers = [(robot.tool_position(q), (0.1, 0.1, 0.1, 1)) for q in BLEND_WAYPOINTS]
    out = {"slow": SLOW, "cases": []}
    for k, tolerance in enumerate((0.005, 0.05, 0.2)):
        path = vegam.BlendedPath(BLEND_WAYPOINTS, tolerance)
        result = vegam.plan(path, third_order())
        assert result.ok, result.data.message
        traj = result.trajectory
        run = robot.simulate(traj)
        tool = run["tool"]
        speed = np.linalg.norm(np.gradient(tool, run["t"], axis=0), axis=1)
        video = render_runs(robot, [("", run)], f"ur5e_blend_{k}", tool_trace(robot, path), markers, BLEND_VIEW)
        out["cases"].append(
            {
                "tolerance": tolerance,
                "duration": round(traj.duration, 4),
                "video": video,
                "t": r(run["t"], 4),
                "speed": r(speed, 4),
            }
        )
    robot.close()
    return out


def example_case(label, runs, video, plots):
    series = []
    keys = ["t", *(plot[0] for plot in plots)]
    for run in runs:
        values = {key: r(run.samples[key], 4) for key in keys}
        series.append({"label": run.label, "result": run.result, "duration": r(run.duration, 4), **values})
    return {"label": label, "runs": series, "plots": plots, "video": video}


def example_data(name, comparisons, plots=None):
    cases = []
    for i, comparison in enumerate(comparisons):
        video = f"example-{name}-{i}.mp4"
        try:
            write_video(MEDIA / video, split_screen(comparison), fps=FPS)
        finally:
            comparison.robot.close()
        print(f"viz media: {video}")
        case_plots = plots or [["value", comparison.measure, comparison.threshold]]
        cases.append(example_case(comparison.label, comparison.runs, video, case_plots))
    return {"slow": SLOW, "cases": cases}


def one_joint_data():
    robot = UR5e(payload=0.2)
    trajectory = one_joint.plan_move()
    start = np.array([-0.6, -1.5, 1.7, -1.75, -1.57, 0.0])

    class ArmJoint:
        duration = trajectory.duration

        def eval_derivatives(self, t):
            q, qd, qdd, qddd = (np.pad(v, (0, 5)) for v in trajectory.eval_derivatives(t))
            return start + q, qd, qdd, qddd

    samples = robot.simulate(ArmJoint())
    t = samples["t"]
    q, qd, qdd, _ = trajectory.eval_derivatives(np.minimum(t, trajectory.duration))
    samples.update(q_scalar=q[:, 0], qd=qd[:, 0], qdd=np.where(t <= trajectory.duration, qdd[:, 0], 0))
    run = Run("Single-joint move", trajectory.duration, samples, "1.2 rad travelled")
    plots = [["q_scalar", "Position (rad)", None], ["qd", "Velocity (rad/s)", 1.5], ["qdd", "Acceleration (rad/s²)", 4]]
    return example_data("one_joint", [Comparison(run.label, robot, (run,), "")], plots)


def controller_ticks_data():
    robot = UR5e(payload=0.2)
    _, on_time = controller_ticks.plan_move()
    trajectory = on_time.trajectory
    times, _, _, _, _ = trajectory.sample_at_cycle(controller_ticks.CYCLE_TIME)
    samples = robot.simulate(trajectory)
    samples["value"] = np.minimum(samples["t"], trajectory.duration) / trajectory.duration
    run = Run("250 Hz controller clock", trajectory.duration, samples, f"Arrived on tick {len(times) - 1}")

    def clock(image, run, index):
        tick = min(np.searchsorted(times, run.samples["t"][index], side="right") - 1, len(times) - 1)
        sticker(image, f"Tick {tick} / {len(times) - 1}", robot.width - 147, 12)

    return example_data(
        "controller_ticks", [Comparison(run.label, robot, (run,), "Elapsed move fraction", inset=clock)]
    )


def stop_or_blend_data():
    robot = UR5e(payload=0.2)
    segments, path, blended = stop_or_blend.compare()
    boundaries = np.r_[0.0, np.cumsum([segment.duration for segment in segments])]

    class Stops:
        duration = boundaries[-1]

        def eval_derivatives(self, t):
            i = min(np.searchsorted(boundaries, t, side="right") - 1, len(segments) - 1)
            return segments[i].eval_derivatives(t - boundaries[i])

    runs = []
    for title, traj in (("Stop at waypoints", Stops()), ("Blend between waypoints", blended)):
        samples = robot.simulate(traj)
        samples["value"] = np.linalg.norm(np.gradient(samples["tool"], samples["t"], axis=0), axis=1)
        runs.append(Run(title, traj.duration, samples, f"{traj.duration:.2f} s total"))
    by_waypoint = [robot.tool_position(q) for q in path.waypoints]
    markers = [(p, (0.18, 0.27, 0.31, 1)) for p in by_waypoint]
    video = render_runs(robot, [(run.label, run.samples) for run in runs], "example-stop_or_blend-0",
                        reference=by_waypoint, markers=markers, view=((-0.28, 0, 0.22), 1.6, 12, -74))  # fmt: skip
    robot.close()
    case = example_case("Stop or blend at a waypoint", runs, video, [["value", "Tool speed (m/s)", None]])
    return {"slow": SLOW, "cases": [case]}


# Ordered roughly heaviest-first so parallel workers finish together.
DATASETS = {
    "example-light_painting": lambda: example_data("light_painting", light_painting.build()),
    "example-spill": lambda: example_data("spill", spill.build()),
    "example-suction": lambda: example_data("suction", suction.build()),
    "example-stack": lambda: example_data("stack", stack.build()),
    "blend": blend_data,
    "ur5e": ur5e_data,
    "torque": torque_data,
    "example-inspection_gate": lambda: example_data("inspection_gate", inspection_gate.build()),
    "example-wobbling_probe": lambda: example_data("wobbling_probe", wobbling_probe.build()),
    "example-stop_or_blend": stop_or_blend_data,
    "example-one_joint": one_joint_data,
    "example-controller_ticks": controller_ticks_data,
    "phase": phase_data,
    "refine": refine_data,
    "enforcement": enforcement_data,
}


def _build_dataset(name, output):
    global MEDIA
    logging.getLogger("vegam").setLevel(logging.ERROR)  # expected failures of the partial runs
    MEDIA = Path(output) / "viz-media"
    directory = Path(output) / "viz-data"
    payload = json.dumps(DATASETS[name](), separators=(",", ":"), allow_nan=False)
    script = f"(window.VEGAM_VIZ_DATA=window.VEGAM_VIZ_DATA||{{}})[{json.dumps(name)}]={payload};\n"
    (directory / f"{name}.js").write_text(script)
    return name, len(script) // 1024


def main(output):
    (Path(output) / "viz-media").mkdir(parents=True, exist_ok=True)
    (Path(output) / "viz-data").mkdir(parents=True, exist_ok=True)
    fetch_menagerie()
    workers = min(os.cpu_count() or 1, 4)
    if workers <= 1:
        for name in DATASETS:
            _, size = _build_dataset(name, output)
            print(f"viz data: {name}.js ({size} KiB)", flush=True)
        return
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        futures = [pool.submit(_build_dataset, name, str(output)) for name in DATASETS]
        for future in as_completed(futures):
            name, size = future.result()
            print(f"viz data: {name}.js ({size} KiB)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
