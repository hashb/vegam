"""Bake the three multi-body contact MuJoCo gallery scenes to compact JS pose traces.

Opt-in offline script (requires ``mujoco`` and ``examples/mujoco_ur5e``; NOT run
during normal Sphinx docs builds):

    python docs/viz/bake_mujoco.py

Writes:
    docs/viz/baked/example-spill.js
    docs/viz/baked/example-suction.js
    docs/viz/baked/example-stack.js
"""

from __future__ import annotations

import base64
import json
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from examples.mujoco_ur5e import spill, stack, suction  # noqa: E402
from examples.mujoco_ur5e.showcase import PLAYBACK_SPEED as SLOW  # noqa: E402
from examples.mujoco_ur5e.showcase import TOOL  # noqa: E402
from examples.mujoco_ur5e.ur5e import FRONT_VIEW  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "baked"
ANIM_FPS = 30
PARTICLE_SCALE = 0.0005  # 0.5 mm resolution, range +-16.38 m in int16


def _round(a, digits: int = 4):
    arr = np.asarray(a, dtype=float)
    return np.round(arr, digits).tolist()


def _sample_indices(t: np.ndarray, fps: int = ANIM_FPS) -> np.ndarray:
    """Pick indices at roughly ``fps`` Hz, always including start and end."""
    t_end = float(t[-1])
    targets = np.arange(0.0, t_end, 1.0 / fps)
    idx = np.searchsorted(t, targets, side="left")
    idx = np.clip(idx, 0, len(t) - 1)
    idx = np.unique(np.append(idx, len(t) - 1))
    return idx


def _encode_particles(xyz_frames: np.ndarray) -> str:
    """Quantize (F, N, 3) positions to delta-encoded int16, zlib level 9, base64."""
    q = np.round(xyz_frames / PARTICLE_SCALE)
    if np.max(np.abs(q)) > 32767:
        raise ValueError(f"Particle coordinate overflows int16: max={np.max(np.abs(q)) * PARTICLE_SCALE:.3f} m")
    qi = q.astype(np.int32)
    delta = np.empty_like(qi, dtype="<i2")
    delta[0] = qi[0].astype("<i2")
    diff = qi[1:] - qi[:-1]
    if np.max(np.abs(diff)) > 32767:
        raise ValueError(f"Particle delta overflows int16: max={np.max(np.abs(diff))}")
    delta[1:] = diff.astype("<i2")
    return base64.b64encode(zlib.compress(delta.tobytes(), level=9)).decode("ascii")


def _write_dataset(name: str, payload: dict) -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    body = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    script = f"(window.VEGAM_VIZ_DATA=window.VEGAM_VIZ_DATA||{{}})[{json.dumps(name)}]={body};\n"
    out = OUT_DIR / f"{name}.js"
    out.write_text(script)
    size = len(script) // 1024
    print(f"baked {out.relative_to(ROOT)} ({size} KiB)", flush=True)
    return size


def bake_suction() -> None:
    comparisons = list(suction.build())
    comp = comparisons[0]
    try:
        runs_out = []
        for run in comp.runs:
            s = run.samples
            idx = _sample_indices(s["t"])
            qpos = s["qpos"][idx]
            runs_out.append(
                {
                    "label": run.label,
                    "result": run.result,
                    "duration": _round(run.duration, 4),
                    "t": _round(s["t"], 4),
                    "value": _round(s["value"], 4),
                    "anim": {
                        "t": _round(s["t"][idx], 4),
                        "q": _round(qpos[:, :6], 4),
                        "carton": _round(qpos[:, 6:13], 4),
                        "cupLoads": _round(s["cup_loads"][idx], 3),
                    },
                }
            )
    finally:
        comp.robot.close()

    payload = {
        "slow": SLOW,
        "cases": [
            {
                "label": comp.label,
                "runs": runs_out,
                "plots": [["value", comp.measure, comp.threshold]],
            }
        ],
        "scene": {
            "type": "suction",
            "view": [list(FRONT_VIEW[0]), FRONT_VIEW[1], FRONT_VIEW[2], FRONT_VIEW[3]],
            "inset": "suction",
            "conveyor": list(suction.CONVEYOR),
            "shelf": list(suction.SHELF),
            "cups": suction.CUPS.tolist(),
            "cupMountZ": suction.CUP_MOUNT_Z,
            "cupTipZ": suction.CUP_TIP_Z,
            "center": suction.CENTER.tolist(),
            "halfHeight": suction.HALF_HEIGHT,
            "cupColor": suction.CUP_COLOR.tolist(),
            "highLoadColor": suction.HIGH_LOAD_COLOR.tolist(),
            "toolOffset": [0.0, 0.0, suction.CUP_TIP_Z],
        },
    }
    _write_dataset("example-suction", payload)


def bake_stack() -> None:
    comparisons = list(stack.build())
    comp = comparisons[0]
    try:
        runs_out = []
        for run in comp.runs:
            s = run.samples
            idx = _sample_indices(s["t"])
            qpos = s["qpos"][idx]
            blocks = [_round(qpos[:, 6 + 7 * b : 6 + 7 * (b + 1)], 4) for b in range(len(stack.BLOCKS))]
            runs_out.append(
                {
                    "label": run.label,
                    "result": run.result,
                    "duration": _round(run.duration, 4),
                    "t": _round(s["t"], 4),
                    "value": _round(s["value"], 4),
                    "anim": {
                        "t": _round(s["t"][idx], 4),
                        "q": _round(qpos[:, :6], 4),
                        "blocks": blocks,
                    },
                }
            )
    finally:
        comp.robot.close()

    payload = {
        "slow": SLOW,
        "cases": [
            {
                "label": comp.label,
                "runs": runs_out,
                "plots": [["value", comp.measure, comp.threshold]],
            }
        ],
        "scene": {
            "type": "stack",
            "view": [list(FRONT_VIEW[0]), FRONT_VIEW[1], FRONT_VIEW[2], FRONT_VIEW[3]],
            "inset": "stack",
            "tray": stack.TRAY.tolist(),
            "blockHeight": stack.BLOCK_HEIGHT,
            "colors": [list(c) for c in stack.COLORS],
            "toolOffset": list(TOOL),
        },
    }
    _write_dataset("example-stack", payload)


def bake_spill() -> None:
    comparisons = list(spill.build())
    particle_blobs: dict[str, str] = {}
    seen_runs: dict[int, str] = {}
    cases_out = []
    n_particles = 0
    robot = comparisons[0].robot
    try:
        for comp in comparisons:
            runs_out = []
            for run in comp.runs:
                s = run.samples
                idx = _sample_indices(s["t"])
                qpos = s["qpos"][idx]
                key = seen_runs.get(id(run))
                if key is None:
                    key = str(len(particle_blobs))
                    seen_runs[id(run)] = key
                    n_particles = (qpos.shape[1] - 6) // 7
                    xyz = qpos[:, 6:].reshape(len(idx), n_particles, 7)[:, :, :3]
                    particle_blobs[key] = _encode_particles(xyz)
                runs_out.append(
                    {
                        "label": run.label,
                        "result": run.result,
                        "duration": _round(run.duration, 4),
                        "t": _round(s["t"], 4),
                        "value": _round(s["value"], 4),
                        "anim": {
                            "t": _round(s["t"][idx], 4),
                            "q": _round(qpos[:, :6], 4),
                            "particlesKey": key,
                            "particleFrames": len(idx),
                        },
                    }
                )
            cases_out.append(
                {
                    "label": comp.label,
                    "runs": runs_out,
                    "plots": [["value", comp.measure, comp.threshold]],
                }
            )
    finally:
        robot.close()

    payload = {
        "slow": SLOW,
        "cases": cases_out,
        "particles": {
            "count": n_particles,
            "scale": PARTICLE_SCALE,
            "format": "zlib-delta-i16-xyz",
            "blobs": particle_blobs,
        },
        "scene": {
            "type": "spill",
            "view": [list(FRONT_VIEW[0]), FRONT_VIEW[1], FRONT_VIEW[2], FRONT_VIEW[3]],
            "inset": "spill",
            "cup": spill.CUP.tolist(),
            "cupRadius": spill.CUP_RADIUS,
            "cupDepth": spill.CUP_DEPTH,
            "wallThickness": spill.WALL_THICKNESS,
            "particleRadius": spill.PARTICLE_RADIUS,
            "toolOffset": list(TOOL),
        },
    }
    _write_dataset("example-spill", payload)


def main() -> None:
    bake_suction()
    bake_stack()
    bake_spill()


if __name__ == "__main__":
    main()
