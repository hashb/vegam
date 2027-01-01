"""Duration regression baseline (A1) and demo path validation (A4).

Run directly with ``--update`` to rewrite ``tests/data/duration_baseline.json``:

    python tests/python/test_duration_baseline.py --update
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest

import vegam
from vegam import constraint

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PATHS_DIR = _REPO_ROOT / "tests" / "data" / "paths"
_BASELINE_PATH = _REPO_ROOT / "tests" / "data" / "duration_baseline.json"
_MAX_GROWTH = 0.005
_DEMO_LIMITS = (3.0, 14.0, 140.0)


@dataclass(frozen=True)
class BaselineCase:
    case_id: str
    waypoints: np.ndarray
    path_fn: Callable[[], Any]
    limits_fn: Callable[[], list[Any]]
    algorithm: Literal["auto", "toppra", "toppra3"] = "toppra3"
    cycle_time: float = 0.0
    intervals: int = 0
    is_demo: bool = False
    vmax: np.ndarray | None = None
    amax: np.ndarray | None = None
    jmax: np.ndarray | None = None


def _waypoints_sha256(wps: np.ndarray) -> str:
    arr = np.ascontiguousarray(wps, dtype="<f8")
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _find_demo_arrays(obj: Any, prefix: str = "") -> list[tuple[str, np.ndarray]]:
    found: list[tuple[str, np.ndarray]] = []
    if isinstance(obj, dict):
        for key, val in obj.items():
            sub = f"{prefix}.{key}" if prefix else key
            found.extend(_find_demo_arrays(val, sub))
    elif isinstance(obj, list) and obj:
        first = obj[0]
        if isinstance(first, list) and first and isinstance(first[0], (int, float)):
            widths = {len(row) for row in obj if isinstance(row, list)}
            if len(widths) == 1:
                cols = next(iter(widths))
                if len(obj) >= 5 and cols in (6, 7, 12):
                    found.append((prefix, np.asarray(obj, dtype=float)))
        else:
            for idx, val in enumerate(obj):
                found.extend(_find_demo_arrays(val, f"{prefix}[{idx}]"))
    return found


def load_demo_cases() -> list[BaselineCase]:
    """Load the 60 demo plans (30 waypoint arrays x spline/blended) from tests/data/paths."""
    cases: list[BaselineCase] = []
    v_lim, a_lim, j_lim = _DEMO_LIMITS
    for json_path in sorted(_PATHS_DIR.glob("*.json")):
        data = json.loads(json_path.read_text(encoding="utf-8"))
        stem = json_path.stem
        for key, wps in _find_demo_arrays(data):
            dof = int(wps.shape[1])
            vmax = np.full(dof, v_lim, dtype=float)
            amax = np.full(dof, a_lim, dtype=float)
            jmax = np.full(dof, j_lim, dtype=float)

            def _make_limits(v: np.ndarray = vmax, a: np.ndarray = amax, j: np.ndarray = jmax) -> list[Any]:
                return [
                    constraint.JointVelocity(v),
                    constraint.JointAcceleration(a),
                    constraint.JointJerk(j),
                ]

            cases.append(
                BaselineCase(
                    case_id=f"demo/{stem}:{key}:spline",
                    waypoints=wps,
                    path_fn=lambda w=wps: vegam.SplineInterpolator(w, bc_type="clamped"),
                    limits_fn=_make_limits,
                    algorithm="toppra3",
                    is_demo=True,
                    vmax=vmax,
                    amax=amax,
                    jmax=jmax,
                )
            )
            cases.append(
                BaselineCase(
                    case_id=f"demo/{stem}:{key}:blended",
                    waypoints=wps,
                    path_fn=lambda w=wps: vegam.BlendedPath(w, 0.005),
                    limits_fn=_make_limits,
                    algorithm="toppra3",
                    is_demo=True,
                    vmax=vmax,
                    amax=amax,
                    jmax=jmax,
                )
            )
    return cases


def _gen_hairpin_case(idx: int) -> BaselineCase:
    seed = 10_000 + idx
    rng = np.random.default_rng(seed)
    dof = int(rng.integers(2, 8))
    n_wp = int(rng.integers(4, 9))
    wps = rng.uniform(-1.5, 1.5, (n_wp, dof))
    mid = n_wp // 2
    wps[mid] = wps[mid - 2] + rng.normal(0.0, 0.01, dof)
    use_blend = bool(idx % 2 == 0)
    tol = float(rng.uniform(0.01, 0.08))
    algo = "toppra3" if idx % 3 != 0 else "toppra"
    vmax = rng.uniform(1.2, 3.5, dof)
    amax = rng.uniform(3.0, 12.0, dof)
    jmax = rng.uniform(30.0, 120.0, dof) if algo == "toppra3" else None

    def _path(w: np.ndarray = wps, ub: bool = use_blend, t: float = tol) -> Any:
        return vegam.BlendedPath(w, t) if ub else vegam.SplineInterpolator(w, bc_type="clamped")

    def _lims(v: np.ndarray = vmax, a: np.ndarray = amax, j: np.ndarray | None = jmax) -> list[Any]:
        out: list[Any] = [constraint.JointVelocity(v), constraint.JointAcceleration(a)]
        if j is not None:
            out.append(constraint.JointJerk(j))
        return out

    return BaselineCase(f"hairpin/{seed}", wps, _path, _lims, algorithm=algo, vmax=vmax, amax=amax, jmax=jmax)


def _gen_micro_motion_case(idx: int) -> BaselineCase:
    seed = 20_000 + idx
    rng = np.random.default_rng(seed)
    dof = int(rng.integers(2, 7))
    n_wp = int(rng.integers(3, 7))
    scale = float(10.0 ** rng.uniform(-5.0, -2.0))
    wps = np.cumsum(rng.uniform(-scale, scale, (n_wp, dof)), axis=0)
    algo = "toppra3" if idx % 2 == 0 else "toppra"
    vmax = rng.uniform(1.0, 4.0, dof)
    amax = rng.uniform(3.0, 12.0, dof)
    jmax = rng.uniform(30.0, 120.0, dof) if algo == "toppra3" else None

    def _lims(v: np.ndarray = vmax, a: np.ndarray = amax, j: np.ndarray | None = jmax) -> list[Any]:
        out: list[Any] = [constraint.JointVelocity(v), constraint.JointAcceleration(a)]
        if j is not None:
            out.append(constraint.JointJerk(j))
        return out

    return BaselineCase(
        f"micro/{seed}",
        wps,
        lambda w=wps: vegam.SplineInterpolator(w, bc_type="clamped"),
        _lims,
        algorithm=algo,
        vmax=vmax,
        amax=amax,
        jmax=jmax,
    )


def _gen_asymmetric_case(idx: int) -> BaselineCase:
    seed = 30_000 + idx
    rng = np.random.default_rng(seed)
    dof = int(rng.integers(3, 8))
    n_wp = int(rng.integers(4, 9))
    wps = rng.uniform(-1.5, 1.5, (n_wp, dof))
    v_lo = -rng.uniform(0.6, 2.5, dof)
    v_hi = rng.uniform(1.0, 3.5, dof)
    a_lo = -rng.uniform(3.0, 9.0, dof)
    a_hi = rng.uniform(4.0, 12.0, dof)
    j_lo = -rng.uniform(30.0, 100.0, dof)
    j_hi = rng.uniform(40.0, 140.0, dof)
    v_b = np.column_stack([v_lo, v_hi])
    a_b = np.column_stack([a_lo, a_hi])
    j_b = np.column_stack([j_lo, j_hi])
    algo = "toppra3" if idx % 2 == 0 else "toppra"

    def _lims(vb: np.ndarray = v_b, ab: np.ndarray = a_b, jb: np.ndarray = j_b, al: str = algo) -> list[Any]:
        out: list[Any] = [constraint.JointVelocity(vb), constraint.JointAcceleration(ab)]
        if al == "toppra3":
            out.append(constraint.JointJerk(jb))
        return out

    return BaselineCase(
        f"asymmetric/{seed}",
        wps,
        lambda w=wps: vegam.SplineInterpolator(w, bc_type="clamped"),
        _lims,
        algorithm=algo,
    )


def _gen_path_varying_case(idx: int) -> BaselineCase:
    seed = 40_000 + idx
    rng = np.random.default_rng(seed)
    dof = int(rng.integers(3, 8))
    n_wp = int(rng.integers(4, 10))
    wps = rng.uniform(-1.5, 1.5, (n_wp, dof))
    use_blend = bool(idx % 2 == 0)
    low = float(rng.uniform(0.15, 0.45))
    algo = "toppra3" if idx % 3 != 0 else "toppra"
    vmax = rng.uniform(1.5, 3.5, dof)
    amax = rng.uniform(4.0, 12.0, dof)
    jmax = rng.uniform(30.0, 120.0, dof) if algo == "toppra3" else None

    def _make_path(w: np.ndarray = wps, ub: bool = use_blend) -> Any:
        return vegam.BlendedPath(w, 0.03) if ub else vegam.SplineInterpolator(w, bc_type="clamped")

    def _make_lims(
        w: np.ndarray = wps,
        ub: bool = use_blend,
        lo: float = low,
        v: np.ndarray = vmax,
        a: np.ndarray = amax,
        j: np.ndarray | None = jmax,
    ) -> list[Any]:
        p = _make_path(w, ub)
        s0, s1 = (float(x) for x in p.path_interval)
        length = s1 - s0
        ks = np.array([s0, s0 + 0.25 * length, s0 + 0.30 * length, s0 + 0.70 * length, s0 + 0.75 * length, s1])
        kv = np.array([1.0, 1.0, lo, lo, 1.0, 1.0])
        scale_fn = lambda s, _ks=ks, _kv=kv: float(np.interp(float(s), _ks, _kv))
        out: list[Any] = [
            constraint.JointVelocity(v, scale=scale_fn),
            constraint.JointAcceleration(a, scale=scale_fn),
        ]
        if j is not None:
            out.append(constraint.JointJerk(j, scale=scale_fn))
        return out

    return BaselineCase(f"path_varying/{seed}", wps, _make_path, _make_lims, algorithm=algo)


def _gen_dense_smooth_case(idx: int) -> BaselineCase:
    seed = 50_000 + idx
    rng = np.random.default_rng(seed)
    dof = int(rng.integers(2, 7))
    n_wp = int(rng.integers(40, 100))
    t = np.linspace(0.0, 1.0, n_wp)
    amp = rng.uniform(-1.2, 1.2, dof)
    freq = rng.uniform(0.8, 2.2, dof)
    phase = rng.uniform(0.0, 3.14, dof)
    wps = amp[None, :] * np.sin(np.pi * t[:, None] * freq[None, :] + phase[None, :])
    algo = "toppra3" if idx % 2 == 0 else "toppra"
    vmax = rng.uniform(1.5, 3.5, dof)
    amax = rng.uniform(4.0, 14.0, dof)
    jmax = rng.uniform(30.0, 180.0, dof) if algo == "toppra3" else None

    def _lims(v: np.ndarray = vmax, a: np.ndarray = amax, j: np.ndarray | None = jmax) -> list[Any]:
        out: list[Any] = [constraint.JointVelocity(v), constraint.JointAcceleration(a)]
        if j is not None:
            out.append(constraint.JointJerk(j))
        return out

    return BaselineCase(
        f"dense_smooth/{seed}",
        wps,
        lambda w=wps: vegam.SplineInterpolator(w, bc_type="clamped"),
        _lims,
        algorithm=algo,
        vmax=vmax,
        amax=amax,
        jmax=jmax,
    )


def _gen_blended_bounded_case(idx: int) -> BaselineCase:
    seed = 60_000 + idx
    rng = np.random.default_rng(seed)
    dof = int(rng.integers(3, 8))
    n_wp = int(rng.integers(4, 10))
    lb = -rng.uniform(1.0, 2.0, dof)
    ub = rng.uniform(1.0, 2.0, dof)
    wps = rng.uniform(lb, ub, (n_wp, dof))
    tol = float(rng.uniform(0.01, 0.12))
    vmax = rng.uniform(1.2, 3.0, dof)
    amax = rng.uniform(4.0, 12.0, dof)
    jmax = rng.uniform(30.0, 120.0, dof)

    return BaselineCase(
        f"bounded_blended/{seed}",
        wps,
        lambda w=wps, t=tol, lo=lb, hi=ub: vegam.BlendedPath(w, t, lower_bound=lo, upper_bound=hi),
        lambda v=vmax, a=amax, j=jmax: [
            constraint.JointVelocity(v),
            constraint.JointAcceleration(a),
            constraint.JointJerk(j),
        ],
        algorithm="toppra3",
        vmax=vmax,
        amax=amax,
        jmax=jmax,
    )


def _gen_cycle_quantize_case(idx: int) -> BaselineCase:
    seed = 70_000 + idx
    rng = np.random.default_rng(seed)
    dof = 7
    n_wp = int(rng.integers(4, 10))
    wps = rng.uniform(-1.3, 1.3, (n_wp, dof))
    ct = 0.001 if idx % 2 == 0 else 0.004
    scale = float(rng.uniform(0.4, 1.0))
    vmax = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61]) * scale
    amax = np.array([15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0]) * scale
    jmax = np.array([7500.0, 3750.0, 5000.0, 6250.0, 7500.0, 10000.0, 10000.0]) * scale

    return BaselineCase(
        f"cycle_quantize/{seed}",
        wps,
        lambda w=wps: vegam.SplineInterpolator(w, bc_type="clamped"),
        lambda v=vmax, a=amax, j=jmax: [
            constraint.JointVelocity(v),
            constraint.JointAcceleration(a),
            constraint.JointJerk(j),
        ],
        algorithm="toppra3",
        cycle_time=ct,
        vmax=vmax,
        amax=amax,
        jmax=jmax,
    )


def _gen_stiff_ratio_case(idx: int) -> BaselineCase:
    seed = 80_000 + idx
    rng = np.random.default_rng(seed)
    dof = int(rng.integers(3, 7))
    n_wp = int(rng.integers(4, 9))
    wps = rng.uniform(-1.4, 1.4, (n_wp, dof))
    vmax = rng.uniform(0.5, 4.0, dof)
    amax = vmax * rng.uniform(2.0, 10.0, dof)
    jmax = amax * rng.uniform(8.0, 30.0, dof)
    algo = "toppra3" if idx % 2 == 0 else "toppra"

    def _lims(v: np.ndarray = vmax, a: np.ndarray = amax, j: np.ndarray = jmax, al: str = algo) -> list[Any]:
        out: list[Any] = [constraint.JointVelocity(v), constraint.JointAcceleration(a)]
        if al == "toppra3":
            out.append(constraint.JointJerk(j))
        return out

    return BaselineCase(
        f"stiff_ratio/{seed}",
        wps,
        lambda w=wps: vegam.SplineInterpolator(w, bc_type="clamped"),
        _lims,
        algorithm=algo,
        vmax=vmax,
        amax=amax,
        jmax=jmax if algo == "toppra3" else None,
    )


def _gen_noisy_action_chunk_case(idx: int) -> BaselineCase:
    seed = 90_000 + idx
    rng = np.random.default_rng(seed)
    dof = int(rng.choice([6, 7]))
    n_wp = int(rng.integers(20, 50))
    t = np.linspace(0.0, 1.0, n_wp)
    clean = np.column_stack(
        [
            rng.uniform(-1.0, 1.0) * np.sin(np.pi * t * rng.uniform(0.5, 1.8) + rng.uniform(0.0, 3.14))
            for _ in range(dof)
        ]
    )
    wps = clean + rng.normal(0.0, float(rng.uniform(0.005, 0.03)), clean.shape)
    smooth_tol = float(rng.uniform(0.02, 0.08))
    vmax = rng.uniform(1.5, 3.0, dof)
    amax = rng.uniform(4.0, 10.0, dof)
    jmax = rng.uniform(30.0, 120.0, dof)

    def _make_path(w: np.ndarray = wps, st: float = smooth_tol) -> Any:
        raw = vegam.SplineInterpolator(w, bc_type="clamped")
        # Match the waypoint count so the smoothing QP converges cleanly across GCC versions.
        return vegam.smooth_path(raw, st, options=vegam.PathSmoothingOptions(samples=len(w)))

    return BaselineCase(
        f"action_chunk/{seed}",
        wps,
        _make_path,
        lambda v=vmax, a=amax, j=jmax: [
            constraint.JointVelocity(v),
            constraint.JointAcceleration(a),
            constraint.JointJerk(j),
        ],
        algorithm="toppra3",
        vmax=vmax,
        amax=amax,
        jmax=jmax,
    )


def build_baseline_cases() -> list[BaselineCase]:
    """Assemble fixed baseline suite: 60 demo plans + 480 generated cases + 60 noisy action chunks."""
    cases = load_demo_cases()
    for i in range(60):
        cases.append(_gen_hairpin_case(i))
    for i in range(60):
        cases.append(_gen_micro_motion_case(i))
    for i in range(60):
        cases.append(_gen_asymmetric_case(i))
    for i in range(60):
        cases.append(_gen_path_varying_case(i))
    for i in range(60):
        cases.append(_gen_dense_smooth_case(i))
    for i in range(60):
        cases.append(_gen_blended_bounded_case(i))
    for i in range(60):
        cases.append(_gen_cycle_quantize_case(i))
    for i in range(60):
        cases.append(_gen_stiff_ratio_case(i))
    for i in range(60):
        cases.append(_gen_noisy_action_chunk_case(i))
    return cases


def _run_case(case: BaselineCase) -> tuple[dict[str, Any], Any]:
    path = case.path_fn()
    limits = case.limits_fn()
    res = vegam.plan(
        path,
        limits,
        options=vegam.fast_plan_options(algorithm=case.algorithm, cycle_time=case.cycle_time, intervals=case.intervals),
    )
    assert res.ok and res.trajectory is not None, f"{case.case_id} failed: {res.status} {res.data.message}"
    n_grid = int(len(res.data.gridpoints)) if res.data.gridpoints is not None else 0
    entry = {
        "id": case.case_id,
        "duration_s": round(float(res.trajectory.duration), 8),
        "time_scaling": round(float(res.data.time_scaling), 6),
        "intervals": max(0, n_grid - 1),
        "waypoints_sha256": _waypoints_sha256(case.waypoints),
    }
    return entry, res.trajectory


def check_duration_regressions(
    baseline: list[dict[str, Any]],
    current: list[dict[str, Any]],
    max_growth: float = _MAX_GROWTH,
) -> list[str]:
    """Compare current measurements against baseline; raise AssertionError on regressions or drift."""
    base_by_id = {c["id"]: c for c in baseline}
    cur_by_id = {c["id"]: c for c in current}

    missing = sorted(set(base_by_id) - set(cur_by_id))
    extra = sorted(set(cur_by_id) - set(base_by_id))
    if missing or extra:
        raise AssertionError(
            f"Baseline case mismatch (missing={len(missing)}, extra={len(extra)}); "
            "run `python tests/python/test_duration_baseline.py --update`."
        )

    hash_mismatches: list[str] = []
    regressions: list[tuple[float, str, float, float]] = []
    improvements: list[tuple[float, str, float, float]] = []

    for cid, base in base_by_id.items():
        cur = cur_by_id[cid]
        if cur["waypoints_sha256"] != base["waypoints_sha256"]:
            hash_mismatches.append(cid)
            continue
        b_dur = float(base["duration_s"])
        c_dur = float(cur["duration_s"])
        if b_dur <= 0.0:
            continue
        rel = (c_dur - b_dur) / b_dur
        if rel > max_growth:
            regressions.append((rel, cid, b_dur, c_dur))
        elif rel < -max_growth:
            improvements.append((rel, cid, b_dur, c_dur))

    if hash_mismatches:
        sample = ", ".join(hash_mismatches[:5])
        raise AssertionError(
            f"{len(hash_mismatches)} case(s) changed input waypoints ({sample}). "
            "NumPy RNG or data changed; run `python tests/python/test_duration_baseline.py --update`."
        )

    notes: list[str] = []
    if improvements:
        improvements.sort(key=lambda x: x[0])
        top = ", ".join(f"{cid} ({rel * 100:.2f}%)" for rel, cid, _, _ in improvements[:5])
        note = f"NOTE: {len(improvements)} trajectory/ies became shorter by > {max_growth * 100:.1f}%: {top}"
        print(note)
        notes.append(note)

    if regressions:
        regressions.sort(key=lambda x: x[0], reverse=True)
        lines = [f"Duration grew by more than {max_growth * 100:.2f}% on {len(regressions)} case(s):"]
        for rel, cid, b_dur, c_dur in regressions[:15]:
            lines.append(f"  {cid}: {b_dur:.6f}s -> {c_dur:.6f}s (+{rel * 100:.2f}%)")
        raise AssertionError("\n".join(lines))

    return notes


def _write_baseline(path: Path = _BASELINE_PATH) -> None:
    cases = build_baseline_cases()
    results = [_run_case(c)[0] for c in cases]
    payload = {
        "platform": f"{platform.system()} {platform.machine()}",
        "numpy_version": np.__version__,
        "vegam_version": getattr(vegam, "__version__", "unknown"),
        "cases": results,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(results)} cases to {path}")


def _polyline_length(wps: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(wps, axis=0), axis=1)))


def _speed_tv_ratio(qd: np.ndarray) -> float:
    speeds = np.linalg.norm(qd, axis=1)
    v_peak = float(np.max(speeds))
    if not (v_peak > 1e-9):
        return 0.0
    return float(np.sum(np.abs(np.diff(speeds)))) / (2.0 * v_peak)


def _count_aligned_reversals(wps: np.ndarray, traj: Any) -> int:
    wp_times = np.asarray(traj.waypoint_times, dtype=float)
    n_seg = len(wps) - 1
    rev_segs = 0
    for k in range(1, n_seg - 1):
        t0 = float(wp_times[k])
        t1 = float(wp_times[k + 1])
        dt = t1 - t0
        seg = wps[k + 1] - wps[k]
        seg_len = float(np.linalg.norm(seg))
        if not (dt > 1e-12 and seg_len > 1e-4):
            continue
        prev_ch = wps[k] - wps[k - 1]
        next_ch = wps[k + 2] - wps[k + 1]
        lp = float(np.linalg.norm(prev_ch))
        ln = float(np.linalg.norm(next_ch))
        if not (lp > 1e-9 and ln > 1e-9):
            continue
        d_prev = prev_ch / lp
        d_cur = seg / seg_len
        d_next = next_ch / ln
        if float(np.dot(d_prev, d_cur)) <= 0.85 or float(np.dot(d_cur, d_next)) <= 0.85:
            continue
        ts = np.linspace(t0, t1, 7)
        _, qd, _, _ = traj.eval_derivatives(ts)
        v_tol = max(0.05 * (seg_len / dt), 1e-3)
        if float(np.min(qd @ d_cur)) < -v_tol:
            rev_segs += 1
    return rev_segs


def test_demo_paths_ok_and_limits_satisfied() -> None:
    """A4: all 60 demo plans return OK and satisfy velocity, acceleration, and jerk limits."""
    demo_cases = load_demo_cases()
    assert len(demo_cases) == 60, f"Expected 60 demo plans, got {len(demo_cases)}"
    for case in demo_cases:
        _, traj = _run_case(case)
        t_end = float(traj.duration)
        ts = np.linspace(0.0, t_end, 1001)
        _, qd, qdd, qddd = traj.eval_derivatives(ts)
        assert case.vmax is not None and case.amax is not None and case.jmax is not None
        v_ratio = float(np.max(np.abs(qd) / case.vmax[None, :]))
        a_ratio = float(np.max(np.abs(qdd) / case.amax[None, :]))
        j_ratio = float(np.max(np.abs(qddd) / case.jmax[None, :]))
        assert v_ratio <= 1.005, f"{case.case_id}: v_ratio={v_ratio:.5f}"
        assert a_ratio <= 1.005, f"{case.case_id}: a_ratio={a_ratio:.5f}"
        assert j_ratio <= 1.005, f"{case.case_id}: j_ratio={j_ratio:.5f}"


def test_demo_paths_motion_quality() -> None:
    """All 60 TOPPRA3 demo plans stay free of speed chatter and blended arc bloat."""
    demo_cases = load_demo_cases()
    assert len(demo_cases) == 60
    for case in demo_cases:
        _, traj = _run_case(case)
        t_end = float(traj.duration)
        ts = np.linspace(0.0, t_end, max(1001, 4 * len(case.waypoints)))
        q, qd, _, _ = traj.eval_derivatives(ts)
        tv = _speed_tv_ratio(qd)
        max_tv = max(30.0, 12.0 * max(len(case.waypoints), 4))
        assert tv <= max_tv, f"{case.case_id}: tv_speed_ratio={tv:.2f} > {max_tv:.2f}"
        if case.case_id.endswith(":blended"):
            l_poly = _polyline_length(case.waypoints)
            if l_poly > 1e-9:
                l_traj = _polyline_length(q)
                arc_ratio = l_traj / l_poly
                assert arc_ratio <= 1.03, f"{case.case_id}: blended arc_ratio={arc_ratio:.4f}"


def test_demo_paths_zuegig_quality() -> None:
    """Run plan_waypoints across all 30 industrial demo waypoint arrays and verify motion quality."""
    demo_cases = load_demo_cases()
    spline_cases = [c for c in demo_cases if c.case_id.endswith(":spline")]
    blended_by_base = {c.case_id.removesuffix(":blended"): c for c in demo_cases if c.case_id.endswith(":blended")}
    assert len(spline_cases) == 30
    for case in spline_cases:
        base_id = case.case_id.removesuffix(":spline")
        wps = case.waypoints
        limits = case.limits_fn()
        res = vegam.plan_waypoints(wps, limits)
        assert res.ok and res.trajectory is not None, f"{base_id}: {res.status} {res.data.message}"
        traj = res.trajectory
        wp_times = np.asarray(traj.waypoint_times, dtype=float)
        assert wp_times.shape == (len(wps),)
        interp_err = float(np.max(np.abs(traj.eval(wp_times) - wps)))
        assert interp_err < 1e-6, f"{base_id}: interp_err={interp_err:.3e}"

        t_end = float(traj.duration)
        if t_end <= 0.0:
            continue
        ts = np.linspace(0.0, t_end, max(1001, 4 * len(wps)))
        q, qd, qdd, qddd = traj.eval_derivatives(ts)
        assert case.vmax is not None and case.amax is not None and case.jmax is not None
        assert float(np.max(np.abs(qd) / case.vmax[None, :])) <= 1.005, f"{base_id}: vel violation"
        assert float(np.max(np.abs(qdd) / case.amax[None, :])) <= 1.005, f"{base_id}: acc violation"
        assert float(np.max(np.abs(qddd) / case.jmax[None, :])) <= 1.005, f"{base_id}: jerk violation"

        rev_segs = _count_aligned_reversals(wps, traj)
        assert rev_segs == 0, f"{base_id}: rev_segs={rev_segs}"

        l_poly = _polyline_length(wps)
        if l_poly > 1e-9:
            arc_ratio = _polyline_length(q) / l_poly
            assert arc_ratio <= 1.25, f"{base_id}: arc_ratio={arc_ratio:.4f}"

        _, t3_traj = _run_case(blended_by_base[base_id])
        t3_dur = float(t3_traj.duration)
        assert t_end <= 1.65 * t3_dur + 0.1, f"{base_id}: zuegig={t_end:.4f}s vs toppra3(blended)={t3_dur:.4f}s"


@pytest.mark.skipif(
    sys.platform != "linux" or platform.machine().lower() not in ("x86_64", "amd64"),
    reason="Duration baseline is tracked on Linux x86-64 only.",
)
def test_duration_baseline() -> None:
    """A1: fail if any fixed baseline trajectory duration grows by more than 0.5%."""
    assert _BASELINE_PATH.is_file(), f"Missing baseline file: {_BASELINE_PATH}"
    baseline_data = json.loads(_BASELINE_PATH.read_text(encoding="utf-8"))
    cases = build_baseline_cases()
    current = [_run_case(c)[0] for c in cases]
    check_duration_regressions(baseline_data["cases"], current, max_growth=_MAX_GROWTH)


def test_duration_baseline_detects_one_percent_regression() -> None:
    """A1 meta-test: stretching a trajectory duration by 1% must fail the check."""
    base = [
        {
            "id": "demo/sample:spline",
            "duration_s": 2.0,
            "time_scaling": 1.0,
            "intervals": 40,
            "waypoints_sha256": "abc",
        },
    ]
    stretched = [
        {
            "id": "demo/sample:spline",
            "duration_s": 2.02,
            "time_scaling": 1.0,
            "intervals": 40,
            "waypoints_sha256": "abc",
        },
    ]
    with pytest.raises(AssertionError, match=r"\+1\.00%"):
        check_duration_regressions(base, stretched, max_growth=_MAX_GROWTH)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate or update vegam duration baseline.")
    parser.add_argument("--update", action="store_true", help="Rewrite tests/data/duration_baseline.json.")
    args = parser.parse_args()
    if args.update:
        _write_baseline()
        return 0
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
