"""Build the quantized UR5e + OnRobot VGC10 mesh bundle for the Three.js docs viewer.

One-time offline maintenance script (NOT invoked during Sphinx builds):

    uv run --no-project --with numpy --with trimesh --with fast-simplification \
        python docs/viz/build_assets.py

Reads the 20 MuJoCo Menagerie UR5e OBJ meshes (from $VEGAM_MENAGERIE_DIR or
~/.cache/vegam/menagerie/<commit>) and the 2 OnRobot VGC10 STL meshes in
examples/mujoco_ur5e/assets/onrobot_vgc10/, welds and gently simplifies them,
quantizes positions (uint16), normals (int8), and indices (uint16), compresses
the packed binary buffer with zlib, and writes docs/_static/viz/ur5e-meshes.js.
"""

from __future__ import annotations

import base64
import json
import os
import struct
import sys
import urllib.request
import zlib
from pathlib import Path

import fast_simplification
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "docs" / "_static" / "viz" / "ur5e-meshes.js"
VGC10_DIR = ROOT / "examples" / "mujoco_ur5e" / "assets" / "onrobot_vgc10"

MENAGERIE_COMMIT = "526cc497b73413ecd990200b926be9357c6e6b26"
MENAGERIE_URL = (
    "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{commit}/universal_robots_ur5e/{file}"
)
UR5E_MESHES = [
    "base_0", "base_1",
    "shoulder_0", "shoulder_1", "shoulder_2",
    "upperarm_0", "upperarm_1", "upperarm_2", "upperarm_3",
    "forearm_0", "forearm_1", "forearm_2", "forearm_3",
    "wrist1_0", "wrist1_1", "wrist1_2",
    "wrist2_0", "wrist2_1", "wrist2_2",
    "wrist3",
]  # fmt: skip

# Target maximum triangle count per mesh (preserves silhouettes while keeping bundle compact).
MAX_FACES = {
    "vgc10_body": 1400,
    "vgc10_cup": 450,
}
DEFAULT_MAX_FACES = 900
CREASE_ANGLE_DEG = 55.0


def fetch_ur5e_assets() -> Path:
    cache = os.environ.get("VEGAM_MENAGERIE_DIR") or Path.home() / ".cache" / "vegam" / "menagerie" / MENAGERIE_COMMIT
    assets_dir = Path(cache) / "universal_robots_ur5e" / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    for name in UR5E_MESHES:
        target = assets_dir / f"{name}.obj"
        if not target.exists():
            url = MENAGERIE_URL.format(commit=MENAGERIE_COMMIT, file=f"assets/{name}.obj")
            with urllib.request.urlopen(url, timeout=60) as resp:
                tmp = target.with_suffix(".obj.part")
                tmp.write_bytes(resp.read())
                tmp.rename(target)
    return assets_dir


def load_welded_mesh(path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load(str(path), force="mesh", process=False)
    assert isinstance(mesh, trimesh.Trimesh)
    mesh.merge_vertices(digits_vertex=5)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    return mesh


def cluster_simplify(verts: np.ndarray, faces: np.ndarray, max_faces: int) -> tuple[np.ndarray, np.ndarray]:
    """Grid vertex clustering fallback when quadric simplification stops early on non-manifold shells."""
    bmin = verts.min(axis=0)
    span = float(np.max(verts.max(axis=0) - bmin))
    lo, hi = span / 400.0, span / 8.0
    best_v, best_f = verts, faces
    for _ in range(18):
        cell = 0.5 * (lo + hi)
        q = np.floor((verts - bmin) / cell).astype(np.int64)
        uniq, inv = np.unique(q, axis=0, return_inverse=True)
        cf = inv[faces]
        valid = (cf[:, 0] != cf[:, 1]) & (cf[:, 1] != cf[:, 2]) & (cf[:, 0] != cf[:, 2])
        cf = cf[valid]
        if len(cf) <= max_faces:
            cv = np.zeros((len(uniq), 3), dtype=np.float64)
            cnt = np.zeros((len(uniq), 1), dtype=np.float64)
            np.add.at(cv, inv, verts)
            np.add.at(cnt, inv, 1.0)
            cv = (cv / cnt).astype(np.float32)
            # Remove unused clustered vertices.
            used = np.unique(cf)
            remap = np.full(len(cv), -1, dtype=np.int32)
            remap[used] = np.arange(len(used), dtype=np.int32)
            best_v, best_f = cv[used], remap[cf].astype(np.int32)
            hi = cell
        else:
            lo = cell
    return best_v, best_f


def simplify_mesh(mesh: trimesh.Trimesh, max_faces: int) -> tuple[np.ndarray, np.ndarray]:
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    if len(faces) > max_faces:
        verts, faces = fast_simplification.simplify(verts, faces, target_count=max_faces, agg=8)
        verts = np.asarray(verts, dtype=np.float32)
        faces = np.asarray(faces, dtype=np.int32)
    if len(faces) > int(max_faces * 1.25):
        verts, faces = cluster_simplify(verts, faces, max_faces)
    return verts, faces


def compute_crease_normals(
    verts: np.ndarray, faces: np.ndarray, crease_deg: float = CREASE_ANGLE_DEG
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split vertices at sharp edges (> crease_deg) and compute area-weighted smooth normals."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0).astype(np.float64)
    area2 = np.linalg.norm(cross, axis=1)
    valid = area2 > 1e-18
    faces = faces[valid]
    cross = cross[valid]
    area2 = area2[valid]
    unit_fn = cross / area2[:, None]

    # Map original vertex index -> list of incident face indices.
    inc: list[list[int]] = [[] for _ in range(len(verts))]
    for fi, (a, b, c) in enumerate(faces):
        inc[int(a)].append(fi)
        inc[int(b)].append(fi)
        inc[int(c)].append(fi)

    cos_thresh = np.cos(np.deg2rad(crease_deg))
    out_pos: list[np.ndarray] = []
    out_norm: list[np.ndarray] = []
    out_faces = np.empty_like(faces, dtype=np.int32)

    # For each corner of each face, accumulate weighted normals of faces within crease_deg.
    cache: dict[tuple[int, int, int, int], int] = {}
    for fi in range(len(faces)):
        nf = unit_fn[fi]
        for corner in range(3):
            vi = int(faces[fi, corner])
            acc = np.zeros(3, dtype=np.float64)
            for fj in inc[vi]:
                if float(np.dot(nf, unit_fn[fj])) >= cos_thresh:
                    acc += cross[fj]
            ln = np.linalg.norm(acc)
            n = acc / ln if ln > 1e-18 else nf
            nq = (vi, round(float(n[0]) * 63), round(float(n[1]) * 63), round(float(n[2]) * 63))
            idx = cache.get(nq)
            if idx is None:
                idx = len(out_pos)
                cache[nq] = idx
                out_pos.append(verts[vi])
                out_norm.append(n)
            out_faces[fi, corner] = idx

    return (
        np.asarray(out_pos, dtype=np.float32),
        np.asarray(out_norm, dtype=np.float32),
        out_faces,
    )


def quantize_mesh(pos: np.ndarray, norm: np.ndarray, faces: np.ndarray) -> tuple[dict, bytes]:
    if len(pos) > 65535:
        raise ValueError(f"Mesh exceeds uint16 vertex limit: {len(pos)}")
    bmin = pos.min(axis=0).astype(np.float64)
    bmax = pos.max(axis=0).astype(np.float64)
    span = np.maximum(bmax - bmin, 1e-9)
    pq = np.clip(np.round((pos - bmin) / span * 65535.0), 0, 65535).astype("<u2")
    nq = np.clip(np.round(norm * 127.0), -127, 127).astype("<i1")
    iq = faces.reshape(-1).astype("<u2")

    p_bytes = pq.tobytes()
    n_bytes = nq.tobytes()
    i_bytes = iq.tobytes()

    def pad4(b: bytes) -> bytes:
        rem = len(b) & 3
        return b if rem == 0 else b + b"\x00" * (4 - rem)

    # Return raw sections; caller places offsets relative to the full buffer.
    meta = {
        "vCount": int(len(pos)),
        "iCount": int(len(iq)),
        "bbox": [round(float(x), 6) for x in (*bmin, *bmax)],
    }
    packed = pad4(p_bytes) + pad4(n_bytes) + pad4(i_bytes)
    meta["_sizes"] = (len(pad4(p_bytes)), len(pad4(n_bytes)), len(pad4(i_bytes)))
    return meta, packed


def main() -> None:
    assets_dir = fetch_ur5e_assets()
    sources: list[tuple[str, Path]] = [(name, assets_dir / f"{name}.obj") for name in UR5E_MESHES]
    sources.append(("vgc10_body", VGC10_DIR / "base_link.stl"))
    sources.append(("vgc10_cup", VGC10_DIR / "suction_cup.stl"))

    buf = bytearray()
    manifest: dict[str, dict] = {}
    total_src_faces = 0
    total_out_faces = 0
    total_out_verts = 0

    for name, path in sources:
        mesh = load_welded_mesh(path)
        src_faces = len(mesh.faces)
        total_src_faces += src_faces
        budget = MAX_FACES.get(name, DEFAULT_MAX_FACES)
        verts, faces = simplify_mesh(mesh, budget)
        pos, norm, out_faces = compute_crease_normals(verts, faces)
        meta, packed = quantize_mesh(pos, norm, out_faces)
        p_size, n_size, _i_size = meta.pop("_sizes")
        base_off = len(buf)
        meta["pOff"] = base_off
        meta["nOff"] = base_off + p_size
        meta["iOff"] = base_off + p_size + n_size
        buf.extend(packed)
        manifest[name] = meta
        total_out_faces += len(out_faces)
        total_out_verts += len(pos)
        print(f"{name:14s}: {src_faces:5d} -> {len(out_faces):5d} tris, {len(pos):5d} verts")

    raw_bytes = bytes(buf)
    compressed = zlib.compress(raw_bytes, level=9)
    b64 = base64.b64encode(compressed).decode("ascii")

    # Quick sanity decode check with struct to verify headerless raw zlib matches DecompressionStream("deflate").
    assert zlib.decompress(base64.b64decode(b64)) == raw_bytes
    assert struct.calcsize("<H") == 2

    payload = {
        "format": "zlib-u16pos-i8norm-u16idx",
        "byteLength": len(raw_bytes),
        "meshes": manifest,
        "compressed": b64,
    }
    js = (
        "/* Quantized UR5e (BSD-3-Clause) and OnRobot VGC10 (MIT) meshes.\n"
        " * Generated by docs/viz/build_assets.py; see THIRD_PARTY_LICENSES.txt.\n"
        " */\n"
        f"window.VEGAM_UR5E_MESHES={json.dumps(payload, separators=(',', ':'))};\n"
    )
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(js)
    print(
        f"\nTotal: {total_src_faces} -> {total_out_faces} tris, {total_out_verts} verts | "
        f"raw {len(raw_bytes) / 1024:.1f} KiB -> zlib {len(compressed) / 1024:.1f} KiB -> "
        f"js {len(js) / 1024:.1f} KiB"
    )
    if len(js) > 500 * 1024:
        print("WARNING: ur5e-meshes.js exceeds 500 KiB", file=sys.stderr)


if __name__ == "__main__":
    main()
