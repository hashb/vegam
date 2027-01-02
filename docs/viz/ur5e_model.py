"""Pure-NumPy UR5e kinematics, dynamics, and RK4 simulation for the docs diagrams.

Matches the MuJoCo Menagerie UR5e parameters used by examples/mujoco_ur5e/ur5e.py
(including the attached payload block and optional spring-hinged wobbling probe)
without requiring MuJoCo, EGL, or OpenGL. Inner loops use scalar Python float
arithmetic instead of small-array NumPy calls so dynamics and planning stay fast.
"""

from __future__ import annotations

import math

import numpy as np

import vegam
from vegam import constraint

GRAVITY = np.array([0.0, 0.0, -9.81])
RATED_TORQUE = np.array([150.0, 150.0, 150.0, 28.0, 28.0, 28.0])
FRONT_VIEW = ((-0.36, -0.04, 0.32), 1.38, 24, -26)
BLEND_VIEW = ((-0.22, 0.0, 0.24), 1.45, 24, -34)
STOP_OR_BLEND_VIEW = ((-0.28, 0.0, 0.22), 1.6, 12, -74)

# Fixed mount frame on wrist_3_link (payload body in examples/mujoco_ur5e/ur5e.py).
MOUNT_POS = np.array([0.0, 0.16, 0.0])
MOUNT_QUAT = np.array([-1.0, 1.0, 0.0, 0.0]) / np.sqrt(2.0)

# Probe body (examples/mujoco_ur5e/wobbling_probe.py), attached to mount.
PROBE_POS = np.array([0.0, 0.0, 0.075])
PROBE_LENGTH = 0.20
PROBE_STIFFNESS = 5.0
PROBE_DAMPING = 0.008

# Computed-torque PD gains matching examples/mujoco_ur5e/ur5e.py.
KP = np.array([4000.0, 4000.0, 4000.0, 800.0, 800.0, 800.0])
KD = 2.0 * 0.7 * np.sqrt(KP * np.array([2.0, 2.0, 1.0, 0.1, 0.1, 0.1]))


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [w, x, y, z] to a 3x3 rotation matrix."""
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def mat_to_rotvec(r: np.ndarray) -> np.ndarray:
    """Log map SO(3) -> rotation vector in R^3."""
    trace = np.clip((np.trace(r) - 1.0) * 0.5, -1.0, 1.0)
    angle = np.arccos(trace)
    skew = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    if angle < 1e-8:
        return 0.5 * skew
    if np.pi - angle < 1e-5:
        diag = np.maximum(0.5 * (np.diag(r) + 1.0), 0.0)
        k = int(np.argmax(diag))
        axis = np.zeros(3)
        axis[k] = np.sqrt(diag[k])
        for j in range(3):
            if j != k:
                axis[j] = 0.5 * (r[k, j] + r[j, k]) / max(axis[k], 1e-12)
        axis /= np.linalg.norm(axis)
        if np.dot(axis, skew) < 0:
            axis = -axis
        return angle * axis
    return skew * (angle / (2.0 * np.sin(angle)))


def _combine_inertia(
    m1: float, c1: np.ndarray, i1: np.ndarray, m2: float, c2: np.ndarray, i2: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Combine two rigid bodies expressed in the same frame via the parallel-axis theorem."""
    m = m1 + m2
    c = (m1 * c1 + m2 * c2) / m
    d1, d2 = c1 - c, c2 - c
    eye = np.eye(3)
    i = i1 + m1 * (np.dot(d1, d1) * eye - np.outer(d1, d1)) + i2 + m2 * (np.dot(d2, d2) * eye - np.outer(d2, d2))
    return m, c, i


# Menagerie UR5e kinematic/inertial chain in body frames (base fixed at quat [0, 0, 0, -1]).
_BASE_ROT = quat_to_mat(np.array([0.0, 0.0, 0.0, -1.0]))
_MOUNT_ROT = quat_to_mat(MOUNT_QUAT)

_W3_I_LOCAL = (
    quat_to_mat(np.array([1.0, 0.0, 0.0, 1.0]))
    @ np.diag([1.32134e-4, 9.90863e-5, 9.90863e-5])
    @ quat_to_mat(np.array([1.0, 0.0, 0.0, 1.0])).T
)
# Compiled payload inertia from examples/mujoco_ur5e/ur5e.py (box geom mass from density).
_PAYLOAD_MASS = 0.972
_PAYLOAD_I_LOCAL = _MOUNT_ROT @ np.diag([0.0018225, 0.0018225, 0.0013122]) @ _MOUNT_ROT.T
_W3_MASS, _W3_COM, _W3_I = _combine_inertia(
    0.1889, np.array([0.0, 0.0771683, 0.0]), _W3_I_LOCAL, _PAYLOAD_MASS, MOUNT_POS, _PAYLOAD_I_LOCAL
)

_S2 = 1.0 / math.sqrt(2.0)
_UR5E_LINKS = [
    # (pos, quat, axis_is_z, armature, mass, com, inertia_3x3)
    (
        (0.0, 0.0, 0.163),
        (1.0, 0.0, 0.0, 0.0),
        True,
        0.1,
        3.7,
        (0.0, 0.0, 0.0),
        np.diag([0.0102675, 0.0102675, 0.00666]),
    ),
    (
        (0.0, 0.138, 0.0),
        (_S2, 0.0, _S2, 0.0),
        False,
        0.1,
        8.393,
        (0.0, 0.0, 0.2125),
        np.diag([0.133886, 0.133886, 0.0151074]),
    ),
    (
        (0.0, -0.131, 0.425),
        (1.0, 0.0, 0.0, 0.0),
        False,
        0.1,
        2.275,
        (0.0, 0.0, 0.196),
        np.diag([0.0311796, 0.0311796, 0.004095]),
    ),
    (
        (0.0, 0.0, 0.392),
        (_S2, 0.0, _S2, 0.0),
        False,
        0.1,
        1.219,
        (0.0, 0.127, 0.0),
        np.diag([0.0025599, 0.0025599, 0.0021942]),
    ),
    (
        (0.0, 0.127, 0.0),
        (1.0, 0.0, 0.0, 0.0),
        True,
        0.1,
        1.219,
        (0.0, 0.0, 0.1),
        np.diag([0.0025599, 0.0025599, 0.0021942]),
    ),
    (
        (0.0, 0.0, 0.1),
        (1.0, 0.0, 0.0, 0.0),
        False,
        0.1,
        _W3_MASS,
        (float(_W3_COM[0]), float(_W3_COM[1]), float(_W3_COM[2])),
        _W3_I,
    ),
]

_PROBE_POS_W3 = MOUNT_POS + _MOUNT_ROT @ PROBE_POS
_PROBE_LINK = (
    (float(_PROBE_POS_W3[0]), float(_PROBE_POS_W3[1]), float(_PROBE_POS_W3[2])),
    (float(MOUNT_QUAT[0]), float(MOUNT_QUAT[1]), float(MOUNT_QUAT[2]), float(MOUNT_QUAT[3])),
    False,
    0.1,  # inherited from childclass="ur5e" in MuJoCo ur5e.xml
    0.09,
    (0.0, 0.0, 0.125 / 0.9),
    np.diag([4.17243612e-4, 4.17243612e-4, 3.02948408e-6]),
)


def _rot_parent_to_child(r0: tuple[float, ...], is_z: bool, angle: float) -> tuple[float, ...]:
    """Compute r0 @ rot_axis(z or y, angle) as a flat 9-tuple (row-major)."""
    ca = math.cos(angle)
    sa = math.sin(angle)
    a00, a01, a02, a10, a11, a12, a20, a21, a22 = r0
    if is_z:
        return (
            a00 * ca + a01 * sa,
            -a00 * sa + a01 * ca,
            a02,
            a10 * ca + a11 * sa,
            -a10 * sa + a11 * ca,
            a12,
            a20 * ca + a21 * sa,
            -a20 * sa + a21 * ca,
            a22,
        )
    # y-axis rotation
    return (
        a00 * ca - a02 * sa,
        a01,
        a00 * sa + a02 * ca,
        a10 * ca - a12 * sa,
        a11,
        a10 * sa + a12 * ca,
        a20 * ca - a22 * sa,
        a21,
        a20 * sa + a22 * ca,
    )


def _mm9(a: tuple[float, ...], b: tuple[float, ...]) -> tuple[float, ...]:
    a00, a01, a02, a10, a11, a12, a20, a21, a22 = a
    b00, b01, b02, b10, b11, b12, b20, b21, b22 = b
    return (
        a00 * b00 + a01 * b10 + a02 * b20,
        a00 * b01 + a01 * b11 + a02 * b21,
        a00 * b02 + a01 * b12 + a02 * b22,
        a10 * b00 + a11 * b10 + a12 * b20,
        a10 * b01 + a11 * b11 + a12 * b21,
        a10 * b02 + a11 * b12 + a12 * b22,
        a20 * b00 + a21 * b10 + a22 * b20,
        a20 * b01 + a21 * b11 + a22 * b21,
        a20 * b02 + a21 * b12 + a22 * b22,
    )


def _matvec(m: tuple[float, ...], x: float, y: float, z: float) -> tuple[float, float, float]:
    return (
        m[0] * x + m[1] * y + m[2] * z,
        m[3] * x + m[4] * y + m[5] * z,
        m[6] * x + m[7] * y + m[8] * z,
    )


def _matvec_t(m: tuple[float, ...], x: float, y: float, z: float) -> tuple[float, float, float]:
    return (
        m[0] * x + m[3] * y + m[6] * z,
        m[1] * x + m[4] * y + m[7] * z,
        m[2] * x + m[5] * y + m[8] * z,
    )


_BASE_ROT9 = tuple(float(v) for v in _BASE_ROT.ravel())
_MOUNT_ROT9 = tuple(float(v) for v in _MOUNT_ROT.ravel())


class UR5eModel:
    """Pure-NumPy UR5e kinematic/dynamic model matching Menagerie ur5e.xml."""

    def __init__(
        self,
        torque_fraction: float = 1.0,
        tool_offset: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.06),
        probe: bool = False,
    ) -> None:
        self.arm_dof = 6
        self.probe = probe
        links = list(_UR5E_LINKS) + ([_PROBE_LINK] if probe else [])
        self.dof = len(links)
        self._pos = [lnk[0] for lnk in links]
        self._rot0 = [tuple(float(v) for v in quat_to_mat(np.asarray(lnk[1])).ravel()) for lnk in links]
        self._is_z = [lnk[2] for lnk in links]
        self._armature = [float(lnk[3]) for lnk in links]
        self._mass = [float(lnk[4]) for lnk in links]
        self._com = [lnk[5] for lnk in links]
        self._inertia = [tuple(float(v) for v in lnk[6].ravel()) for lnk in links]
        self.tool_offset = np.asarray(tool_offset, dtype=np.float64)
        self._tool_in_w3 = tuple(float(v) for v in (MOUNT_POS + _MOUNT_ROT @ self.tool_offset))
        self.rated = RATED_TORQUE.copy()
        self.torque_limit = torque_fraction * self.rated
        # Proper acceleration in base frame (opposing gravity).
        self._vd0 = _matvec_t(_BASE_ROT9, 0.0, 0.0, 9.81)

    # ---------------------------------------------------------- kinematics

    def _fk_arm_scalar(self, q) -> tuple[list[tuple[float, float, float]], list[tuple[float, ...]]]:
        px = py = pz = 0.0
        r = _BASE_ROT9
        origins: list[tuple[float, float, float]] = []
        rots: list[tuple[float, ...]] = []
        pos_list = self._pos
        rot0_list = self._rot0
        is_z_list = self._is_z
        for i in range(6):
            op = pos_list[i]
            dp = _matvec(r, op[0], op[1], op[2])
            px += dp[0]
            py += dp[1]
            pz += dp[2]
            r = _mm9(r, _rot_parent_to_child(rot0_list[i], is_z_list[i], float(q[i])))
            origins.append((px, py, pz))
            rots.append(r)
        return origins, rots

    def tool_pose(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World position and 3x3 rotation of the tool site."""
        origins, rots = self._fk_arm_scalar(q)
        w3p, w3r = origins[5], rots[5]
        tw = _matvec(w3r, self._tool_in_w3[0], self._tool_in_w3[1], self._tool_in_w3[2])
        mount_r = _mm9(w3r, _MOUNT_ROT9)
        return (
            np.array([w3p[0] + tw[0], w3p[1] + tw[1], w3p[2] + tw[2]], dtype=np.float64),
            np.array(mount_r, dtype=np.float64).reshape(3, 3),
        )

    def tool_position(self, q: np.ndarray) -> np.ndarray:
        origins, rots = self._fk_arm_scalar(q)
        w3p, w3r = origins[5], rots[5]
        tw = _matvec(w3r, self._tool_in_w3[0], self._tool_in_w3[1], self._tool_in_w3[2])
        return np.array([w3p[0] + tw[0], w3p[1] + tw[1], w3p[2] + tw[2]], dtype=np.float64)

    def probe_tip_position(self, q7: np.ndarray) -> np.ndarray:
        """World position of the spring-hinged probe tip (requires probe=True)."""
        if not self.probe:
            raise RuntimeError("probe_tip_position requires probe=True")
        origins, rots = self._fk_arm_scalar(q7)
        w3p, w3r = origins[5], rots[5]
        op = self._pos[6]
        dp = _matvec(w3r, op[0], op[1], op[2])
        rp = _mm9(w3r, _rot_parent_to_child(self._rot0[6], False, float(q7[6])))
        tip = _matvec(rp, 0.0, 0.0, PROBE_LENGTH)
        return np.array([w3p[0] + dp[0] + tip[0], w3p[1] + dp[1] + tip[1], w3p[2] + dp[2] + tip[2]])

    def _jac3_list(self, q) -> list[float]:
        origins, rots = self._fk_arm_scalar(q)
        w3p, w3r = origins[5], rots[5]
        tw = _matvec(w3r, self._tool_in_w3[0], self._tool_in_w3[1], self._tool_in_w3[2])
        tx, ty, tz = w3p[0] + tw[0], w3p[1] + tw[1], w3p[2] + tw[2]
        out = [0.0] * 18
        is_z_list = self._is_z
        for i in range(6):
            ri = rots[i]
            if is_z_list[i]:
                zx, zy, zz = ri[2], ri[5], ri[8]
            else:
                zx, zy, zz = ri[1], ri[4], ri[7]
            ox, oy, oz = origins[i]
            rx, ry, rz = tx - ox, ty - oy, tz - oz
            out[i] = zy * rz - zz * ry
            out[6 + i] = zz * rx - zx * rz
            out[12 + i] = zx * ry - zy * rx
        return out

    def tool_full_jacobian(self, q: np.ndarray) -> np.ndarray:
        """Analytical 6x6 world-aligned geometric Jacobian [Jv; Jw] at the tool site."""
        origins, rots = self._fk_arm_scalar(q)
        w3p, w3r = origins[5], rots[5]
        tw = _matvec(w3r, self._tool_in_w3[0], self._tool_in_w3[1], self._tool_in_w3[2])
        tx, ty, tz = w3p[0] + tw[0], w3p[1] + tw[1], w3p[2] + tw[2]
        jac = np.empty((6, 6), dtype=np.float64)
        for i in range(6):
            ri = rots[i]
            if self._is_z[i]:
                zx, zy, zz = ri[2], ri[5], ri[8]
            else:
                zx, zy, zz = ri[1], ri[4], ri[7]
            ox, oy, oz = origins[i]
            rx, ry, rz = tx - ox, ty - oy, tz - oz
            jac[0, i] = zy * rz - zz * ry
            jac[1, i] = zz * rx - zx * rz
            jac[2, i] = zx * ry - zy * rx
            jac[3, i] = zx
            jac[4, i] = zy
            jac[5, i] = zz
        return jac

    def tool_jacobian(self, q: np.ndarray) -> np.ndarray:
        return np.array(self._jac3_list(q), dtype=np.float64).reshape(3, 6)

    def tool_velocity(self, q: np.ndarray, qd: np.ndarray) -> np.ndarray:
        j = self._jac3_list(q)
        v0, v1, v2, v3, v4, v5 = float(qd[0]), float(qd[1]), float(qd[2]), float(qd[3]), float(qd[4]), float(qd[5])
        return np.array(
            [
                j[0] * v0 + j[1] * v1 + j[2] * v2 + j[3] * v3 + j[4] * v4 + j[5] * v5,
                j[6] * v0 + j[7] * v1 + j[8] * v2 + j[9] * v3 + j[10] * v4 + j[11] * v5,
                j[12] * v0 + j[13] * v1 + j[14] * v2 + j[15] * v3 + j[16] * v4 + j[17] * v5,
            ],
            dtype=np.float64,
        )

    def _jdot_v(self, q: list[float], d: list[float], v: list[float]) -> tuple[float, float, float]:
        norm = math.sqrt(sum(x * x for x in d))
        h = 1e-4 / max(1.0, norm)
        qp = [q[i] + h * d[i] for i in range(6)]
        qm = [q[i] - h * d[i] for i in range(6)]
        jp = self._jac3_list(qp)
        jm = self._jac3_list(qm)
        inv2h = 0.5 / h
        r0 = r1 = r2 = 0.0
        for i in range(6):
            vi = v[i]
            r0 += (jp[i] - jm[i]) * vi
            r1 += (jp[6 + i] - jm[6 + i]) * vi
            r2 += (jp[12 + i] - jm[12 + i]) * vi
        return r0 * inv2h, r1 * inv2h, r2 * inv2h

    def tool_acceleration(self, q: np.ndarray, qd: np.ndarray, qdd: np.ndarray) -> np.ndarray:
        ql = [float(q[i]) for i in range(6)]
        qdl = [float(qd[i]) for i in range(6)]
        j = self._jac3_list(ql)
        jdv = self._jdot_v(ql, qdl, qdl)
        a0, a1, a2, a3, a4, a5 = (float(qdd[i]) for i in range(6))
        return np.array(
            [
                j[0] * a0 + j[1] * a1 + j[2] * a2 + j[3] * a3 + j[4] * a4 + j[5] * a5 + jdv[0],
                j[6] * a0 + j[7] * a1 + j[8] * a2 + j[9] * a3 + j[10] * a4 + j[11] * a5 + jdv[1],
                j[12] * a0 + j[13] * a1 + j[14] * a2 + j[15] * a3 + j[16] * a4 + j[17] * a5 + jdv[2],
            ],
            dtype=np.float64,
        )

    def tool_jerk(self, q: np.ndarray, qd: np.ndarray, qdd: np.ndarray, qddd: np.ndarray) -> np.ndarray:
        ql = [float(q[i]) for i in range(6)]
        qdl = [float(qd[i]) for i in range(6)]
        qddl = [float(qdd[i]) for i in range(6)]
        qdddl = [float(qddd[i]) for i in range(6)]
        j0 = self._jac3_list(ql)
        norm = math.sqrt(sum(x * x for x in qdl))
        h = 1e-4 / max(1.0, norm)
        jp = self._jac3_list([ql[i] + h * qdl[i] for i in range(6)])
        jm = self._jac3_list([ql[i] - h * qdl[i] for i in range(6)])
        inv2h = 0.5 / h
        invh2 = 1.0 / (h * h)
        jd_qdd = self._jdot_v(ql, qddl, qdl)
        out = [jd_qdd[0], jd_qdd[1], jd_qdd[2]]
        for row in range(3):
            off = 6 * row
            s = 0.0
            for i in range(6):
                a = j0[off + i]
                p = jp[off + i]
                m = jm[off + i]
                first = (p - m) * inv2h
                second = (p - 2.0 * a + m) * invh2
                s += a * qdddl[i] + 3.0 * first * qddl[i] + second * qdl[i]
            out[row] += s
        return np.array(out, dtype=np.float64)

    def inverse_kinematics(self, points: np.ndarray, seed: np.ndarray) -> np.ndarray:
        """Damped least-squares IK matching the tool orientation of ``seed``."""
        _, target_r = self.tool_pose(seed)
        q = np.asarray(seed, dtype=np.float64).copy()
        out = []
        eye6 = 1e-6 * np.eye(6)
        for point in points:
            for _ in range(100):
                pos, rot = self.tool_pose(q)
                err = np.empty(6, dtype=np.float64)
                err[:3] = point - pos
                err[3:] = mat_to_rotvec(target_r @ rot.T)
                if np.linalg.norm(err) < 1e-7:
                    break
                jac = self.tool_full_jacobian(q)
                q = q + jac.T @ np.linalg.solve(jac @ jac.T + eye6, err)
            out.append(q.copy())
        return np.asarray(out, dtype=np.float64)

    # ------------------------------------------------------------ dynamics

    def _rnea(self, q, qd, qdd, include_passive: bool = True, use_gravity: bool = True) -> list[float]:
        """Scalar recursive Newton-Euler algorithm in body frames."""
        n = self.dof
        r_p2i: list[tuple[float, ...]] = [()] * n
        fx = [0.0] * n
        fy = [0.0] * n
        fz = [0.0] * n
        nx = [0.0] * n
        ny = [0.0] * n
        nz = [0.0] * n

        wx = wy = wz = 0.0
        wdx = wdy = wdz = 0.0
        if use_gravity:
            vdx, vdy, vdz = self._vd0
        else:
            vdx = vdy = vdz = 0.0

        pos_list = self._pos
        rot0_list = self._rot0
        is_z_list = self._is_z
        mass_list = self._mass
        com_list = self._com
        ine_list = self._inertia

        for i in range(n):
            rp = _rot_parent_to_child(rot0_list[i], is_z_list[i], float(q[i]))
            r_p2i[i] = rp
            px, py, pz = pos_list[i]
            # wd x p
            cx = wdy * pz - wdz * py
            cy = wdz * px - wdx * pz
            cz = wdx * py - wdy * px
            # w x p
            tx = wy * pz - wz * py
            ty = wz * px - wx * pz
            tz = wx * py - wy * px
            # vdp_parent = vd + wd x p + w x (w x p)
            ax = vdx + cx + (wy * tz - wz * ty)
            ay = vdy + cy + (wz * tx - wx * tz)
            az = vdz + cz + (wx * ty - wy * tx)

            # Rotate parent vectors into child frame (rp^T @ vec).
            wpx, wpy, wpz = _matvec_t(rp, wx, wy, wz)
            wdpx, wdpy, wdpz = _matvec_t(rp, wdx, wdy, wdz)
            vdx, vdy, vdz = _matvec_t(rp, ax, ay, az)

            qdi = float(qd[i])
            qddi = float(qdd[i])
            if is_z_list[i]:
                wx, wy, wz = wpx, wpy, wpz + qdi
                wdx = wdpx + wpy * qdi
                wdy = wdpy - wpx * qdi
                wdz = wdpz + qddi
            else:
                wx, wy, wz = wpx, wpy + qdi, wpz
                wdx = wdpx - wpz * qdi
                wdy = wdpy + qddi
                wdz = wdpz + wpx * qdi

            # a_com = vd + wd x c + w x (w x c)
            comx, comy, comz = com_list[i]
            c1x = wdy * comz - wdz * comy
            c1y = wdz * comx - wdx * comz
            c1z = wdx * comy - wdy * comx
            t1x = wy * comz - wz * comy
            t1y = wz * comx - wx * comz
            t1z = wx * comy - wy * comx
            m = mass_list[i]
            fix = m * (vdx + c1x + (wy * t1z - wz * t1y))
            fiy = m * (vdy + c1y + (wz * t1x - wx * t1z))
            fiz = m * (vdz + c1z + (wx * t1y - wy * t1x))
            fx[i], fy[i], fz[i] = fix, fiy, fiz

            ine = ine_list[i]
            iwx, iwy, iwz = _matvec(ine, wx, wy, wz)
            iwdx, iwdy, iwdz = _matvec(ine, wdx, wdy, wdz)
            nx[i] = iwdx + (wy * iwz - wz * iwy) + (comy * fiz - comz * fiy)
            ny[i] = iwdy + (wz * iwx - wx * iwz) + (comz * fix - comx * fiz)
            nz[i] = iwdz + (wx * iwy - wy * iwx) + (comx * fiy - comy * fix)

        tau = [0.0] * n
        arm = self._armature
        for i in range(n - 1, -1, -1):
            if is_z_list[i]:
                tau[i] = nz[i] + arm[i] * float(qdd[i])
            else:
                tau[i] = ny[i] + arm[i] * float(qdd[i])
            if i > 0:
                rp = r_p2i[i]
                fpx, fpy, fpz = _matvec(rp, fx[i], fy[i], fz[i])
                npx, npy, npz = _matvec(rp, nx[i], ny[i], nz[i])
                px, py, pz = pos_list[i]
                fx[i - 1] += fpx
                fy[i - 1] += fpy
                fz[i - 1] += fpz
                nx[i - 1] += npx + (py * fpz - pz * fpy)
                ny[i - 1] += npy + (pz * fpx - px * fpz)
                nz[i - 1] += npz + (px * fpy - py * fpx)

        if include_passive and self.probe:
            tau[6] += PROBE_STIFFNESS * float(q[6]) + PROBE_DAMPING * float(qd[6])
        return tau

    def inv_dyn(self, q: np.ndarray, qd: np.ndarray, qdd: np.ndarray) -> np.ndarray:
        """Inverse dynamics torque M(q) qdd + C(q, qd) qd + g(q) for the 6 arm joints."""
        if self.probe:
            q_full = [float(q[i]) if i < len(q) else 0.0 for i in range(self.dof)]
            qd_full = [float(qd[i]) if i < len(qd) else 0.0 for i in range(self.dof)]
            qdd_full = [float(qdd[i]) if i < len(qdd) else 0.0 for i in range(self.dof)]
            return np.array(self._rnea(q_full, qd_full, qdd_full, include_passive=True)[:6], dtype=np.float64)
        return np.array(self._rnea(q, qd, qdd, include_passive=False), dtype=np.float64)

    def mass_matrix(self, q) -> np.ndarray:
        """Symmetric joint-space inertia matrix M(q) including rotor armature."""
        n = self.dof
        zeros = [0.0] * n
        m = np.empty((n, n), dtype=np.float64)
        e = [0.0] * n
        for j in range(n):
            e[j] = 1.0
            col = self._rnea(q, zeros, e, include_passive=False, use_gravity=False)
            for i in range(n):
                m[i, j] = col[i]
            e[j] = 0.0
        return 0.5 * (m + m.T)

    def forward_dyn(self, q, qd, tau_arm: np.ndarray) -> np.ndarray:
        """Compute joint accelerations qdd given clamped 6-DOF arm torques."""
        n = self.dof
        rhs = np.zeros(n, dtype=np.float64)
        for i in range(6):
            rhs[i] = float(tau_arm[i])
        bias = self._rnea(q, qd, [0.0] * n, include_passive=True, use_gravity=True)
        for i in range(n):
            rhs[i] -= bias[i]
        return np.linalg.solve(self.mass_matrix(q), rhs)

    # ---------------------------------------------------------- simulation

    def simulate(self, traj, hold: float = 0.4, every: float = 1.0 / 120.0, dt: float = 0.002, measure=None) -> dict:
        """Integrate computed-torque + PD tracking with RK4 (ZOH torque per step)."""
        q0_arm, _, _, _ = traj.eval_derivatives(0.0)
        q = np.zeros(self.dof, dtype=np.float64)
        q[:6] = q0_arm
        qd = np.zeros(self.dof, dtype=np.float64)
        total = traj.duration + hold
        steps = int(round(total / dt))
        sample_times = np.arange(0.0, total + 1e-9, every)
        sample_idx = 0

        # Precompute reference trajectory on the controller grid in a single C++ call.
        step_times = np.minimum(np.arange(steps + 1) * dt, traj.duration)
        q_refs, qd_refs, qdd_refs, _ = traj.eval_derivatives(step_times)
        after = np.arange(steps + 1) * dt > traj.duration
        qd_refs[after] = 0.0
        qdd_refs[after] = 0.0

        out: dict[str, list] = {"t": [], "q": [], "qfull": [], "tau": [], "demand": [], "error": [], "tool": []}
        if measure is not None:
            out["value"] = []

        for k in range(steps + 1):
            t = k * dt
            q_ref = q_refs[k]
            qd_ref = qd_refs[k]
            qdd_ref = qdd_refs[k]
            demand = self.inv_dyn(q_ref, qd_ref, qdd_ref) + KP * (q_ref - q[:6]) + KD * (qd_ref - qd[:6])
            tau = np.clip(demand, -self.torque_limit, self.torque_limit)

            if sample_idx < len(sample_times) and t + 1e-9 >= sample_times[sample_idx]:
                tool = self.tool_position(q)
                out["t"].append(t)
                out["q"].append(q[:6].copy())
                out["qfull"].append(q.copy())
                out["tau"].append(tau)
                out["demand"].append(demand)
                out["tool"].append(tool)
                out["error"].append(float(np.linalg.norm(tool - self.tool_position(q_ref))))
                if measure is not None:
                    out["value"].append(measure(self, q, qd))
                sample_idx += 1
            if k == steps:
                break

            k1v = self.forward_dyn(q, qd, tau)
            k1q = qd
            k2v = self.forward_dyn(q + 0.5 * dt * k1q, qd + 0.5 * dt * k1v, tau)
            k2q = qd + 0.5 * dt * k1v
            k3v = self.forward_dyn(q + 0.5 * dt * k2q, qd + 0.5 * dt * k2v, tau)
            k3q = qd + 0.5 * dt * k2v
            k4v = self.forward_dyn(q + dt * k3q, qd + dt * k3v, tau)
            k4q = qd + dt * k3v
            q = q + (dt / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)
            qd = qd + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)

        return {key: np.asarray(val) for key, val in out.items()}

    def simulate_kinematic(self, traj, hold: float = 0.4, every: float = 1.0 / 120.0) -> dict:
        """Fast exact evaluation for purely kinematic scenes (no contact or saturation)."""
        total = traj.duration + hold
        t = np.arange(0.0, total + 1e-9, every)
        t_ref = np.minimum(t, traj.duration)
        q, _, _, _ = traj.eval_derivatives(t_ref)
        tool = np.array([self.tool_position(qi) for qi in q], dtype=np.float64)
        zeros = np.zeros_like(q)
        return {
            "t": t,
            "q": q,
            "qfull": q,
            "tau": zeros,
            "demand": zeros,
            "error": np.zeros(len(t)),
            "tool": tool,
        }


def tabletop_path(knots):
    """Joint-space spline with a level tool and a chosen wrist heading."""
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
