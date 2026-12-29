"""Robot constraints with fixed or path-dependent limits."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, SupportsFloat, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._vegam import (
    JointAcceleration as _CoreJointAcceleration,
)
from ._vegam import (
    JointJerk as _CoreJointJerk,
)
from ._vegam import (
    JointTorque as _CoreJointTorque,
)
from ._vegam import (
    JointTorqueRate as _CoreJointTorqueRate,
)
from ._vegam import (
    JointVelocity as _CoreJointVelocity,
)
from ._vegam import (
    Limits as _Limits,
)
from ._vegam import (
    LinearConstraint,
    _scaled_limits_batch,
)
from ._vegam import (
    ToolAcceleration as _CoreToolAcceleration,
)
from ._vegam import (
    ToolAccelerationNorm as _CoreToolAccelerationNorm,
)
from ._vegam import (
    ToolJerk as _CoreToolJerk,
)
from ._vegam import (
    ToolJerkNorm as _CoreToolJerkNorm,
)
from ._vegam import (
    ToolVelocity as _CoreToolVelocity,
)
from ._vegam import (
    ToolVelocityNorm as _CoreToolVelocityNorm,
)
from ._vegam import (
    scaled_limit as _scaled_limit,
)

__all__ = [
    "LinearConstraint",
    "SecondOrderParams",
    "ThirdOrderParams",
    "JointVelocity",
    "JointAcceleration",
    "JointTorque",
    "JointTorqueRate",
    "JointJerk",
    "ToolVelocity",
    "ToolAcceleration",
    "ToolJerk",
    "ToolVelocityNorm",
    "ToolAccelerationNorm",
    "ToolJerkNorm",
    "TOOL_AXES",
]

ToolAxisName = Literal["x", "y", "z", "rx", "ry", "rz", "wx", "wy", "wz"]
ToolAxesInput = int | str | Sequence[int | ToolAxisName | str] | None
ScalarLimitFn = Callable[[float], SupportsFloat]
ScaleSpec = ScalarLimitFn | tuple[ArrayLike, ArrayLike] | ArrayLike
VectorLimitFn = Callable[[float], ArrayLike | tuple[ArrayLike, ArrayLike]]
VectorLimitSpec = ArrayLike | VectorLimitFn
ScalarLimitSpec = float | ScalarLimitFn
ToolVelFn = Callable[[NDArray[np.float64], NDArray[np.float64]], ArrayLike]
ToolAccFn = Callable[[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]], ArrayLike]
ToolJerkFn = Callable[[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]], ArrayLike]
InvDynFn = Callable[[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]], ArrayLike]
InvDynDotFn = Callable[[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]], ArrayLike]

TOOL_AXES: dict[str, int] = {
    "x": 0,
    "y": 1,
    "z": 2,
    "rx": 3,
    "ry": 4,
    "rz": 5,
    "wx": 3,
    "wy": 4,
    "wz": 5,
}


@dataclass
class SecondOrderParams:
    """Named return type for ``LinearConstraint.compute_constraint_params``.

    All fields default to ``None``; supply ``(a, b, c, F, g)`` for linear
    inequalities ``F (a u + b x + c) <= g``, ``ubound`` for ``u = sdd`` bounds,
    and/or ``xbound`` for ``x = sd^2`` bounds.
    """

    a: ArrayLike | None = None
    b: ArrayLike | None = None
    c: ArrayLike | None = None
    F: ArrayLike | None = None
    g: ArrayLike | None = None
    ubound: ArrayLike | None = None
    xbound: ArrayLike | None = None


@dataclass
class ThirdOrderParams:
    """Named return type for ``LinearConstraint.compute_third_order_params``.

    Encodes ``Fa sddd + Fb (sd sdd) + Fc sd^3 + Fe sd + Fd <= G`` at each path
    position ``s``. ``Fe`` and ``Fd`` default to zero (``None``).
    """

    Fa: ArrayLike
    Fb: ArrayLike
    Fc: ArrayLike
    G: ArrayLike
    Fe: ArrayLike | None = None
    Fd: ArrayLike | None = None


def _constraint_tuple(constraints: Sequence[LinearConstraint]) -> tuple[LinearConstraint, ...]:
    items = tuple(constraints)
    for i, item in enumerate(items):
        if not isinstance(item, LinearConstraint):
            raise TypeError(f"constraints[{i}] must be a LinearConstraint, got {type(item).__name__}.")
    return items


def _bounds(lim: ArrayLike, name: str, *, check_order: bool = True) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """(dof, 2) array of [lower, upper] bounds, or (dof,) symmetric bounds."""
    arr = np.asarray(lim, dtype=float)
    if arr.ndim == 1:
        if check_order and (np.any(arr < 0) or np.any(np.isnan(arr))):
            raise ValueError(f"Bad {name}: symmetric limits must be non-negative and not NaN.")
        arr = np.stack([-arr, arr], axis=1)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"{name} must have shape (dof, 2) or (dof,), got {arr.shape}")
    if check_order and (np.any(np.isnan(arr)) or np.any(arr[:, 0] > arr[:, 1])):
        raise ValueError(f"Bad {name}: lower bounds must not exceed upper bounds.")
    return np.ascontiguousarray(arr[:, 0]), np.ascontiguousarray(arr[:, 1])


def _wrap_bounds_fn(fn: VectorLimitFn, name: str) -> Callable[[float], tuple[NDArray[np.float64], NDArray[np.float64]]]:
    """Wrap a Python callable ``s -> lim`` as ``s -> (lower, upper)``."""

    def _wrapped(s: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        res = fn(s)
        if isinstance(res, tuple) and len(res) == 2:
            lo = np.ascontiguousarray(np.asarray(res[0], dtype=float).reshape(-1))
            hi = np.ascontiguousarray(np.asarray(res[1], dtype=float).reshape(-1))
            return lo, hi
        # The native constraint validates ordering and dimension at this position.
        return _bounds(res, name, check_order=False)

    return _wrapped


def _wrap_scalar_fn(fn: ScalarLimitFn) -> Callable[[float], float]:
    """Wrap a Python scalar-limit callable ``s -> float``."""
    if not callable(fn):
        raise ValueError("A varying limit or scale must be a callable of path position s.")

    def _wrapped(s: float) -> float:
        return float(fn(s))

    return _wrapped


def _wrap_batch_scalar_fn(fn: ScalarLimitFn) -> Callable[[ArrayLike], NDArray[np.float64]]:
    """Call a Python scalar scale callable once per position, under a single GIL hold."""

    def _wrapped(s: ArrayLike) -> NDArray[np.float64]:
        arr = np.asarray(s, dtype=float)
        return np.fromiter((float(fn(float(x))) for x in arr), dtype=float, count=len(arr))

    return _wrapped


def _parse_scale_points(scale: Any) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Parse ``scale`` points as ``(positions, factors)`` or an ``(n, 2)`` array of ``(s, factor)`` pairs."""
    if isinstance(scale, tuple) and len(scale) == 2:
        if isinstance(scale[0], tuple) and isinstance(scale[1], tuple) and len(scale[0]) == 2 and len(scale[1]) == 2:
            raise ValueError(
                "A 2-tuple of 2-tuples is ambiguous between (positions, factors) and two (position, factor) pairs; "
                "pass ([s0, s1], [f0, f1]) for (positions, factors) or [(s0, f0), (s1, f1)] / np.array(...) for pairs."
            )
        try:
            pos = np.asarray(scale[0], dtype=float)
            fac = np.asarray(scale[1], dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "scale must be a callable of path position s, a (positions, factors) tuple, "
                "or an (n, 2) array of (position, factor) points."
            ) from exc
        if pos.ndim == 1 and fac.ndim == 1:
            return np.ascontiguousarray(pos), np.ascontiguousarray(fac)
    try:
        arr = np.asarray(scale, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "scale must be a callable of path position s, a (positions, factors) tuple, "
            "or an (n, 2) array of (position, factor) points."
        ) from exc
    if arr.ndim == 2 and arr.shape[1] == 2:
        return np.ascontiguousarray(arr[:, 0]), np.ascontiguousarray(arr[:, 1])
    raise ValueError(
        "scale must be a callable of path position s, a (positions, factors) tuple, "
        "or an (n, 2) array of (position, factor) points."
    )


def _wrap_vector_fn(fn: Callable[..., ArrayLike], name: str = "callback") -> Callable[..., NDArray[np.float64]]:
    """Wrap a Python vector-valued kinematics/dynamics callback as a flat float64 array."""
    if not callable(fn):
        raise ValueError(f"{name} must be callable, got {type(fn).__name__}.")

    def _wrapped(*args: Any) -> NDArray[np.float64]:
        return np.asarray(fn(*args), dtype=float).reshape(-1)

    return _wrapped


def _component_limits(
    limit: VectorLimitSpec,
    name: str,
    scale: ScaleSpec | None,
    size: int | None,
    *,
    size_hint: str,
) -> _Limits:
    """Return the native limits of a componentwise vector constraint."""
    if callable(limit):
        if scale is not None:
            raise ValueError(f"Cannot pass both a varying {name} and scale.")
        if size is None:
            raise ValueError(f"{size_hint} is required when {name} is a callable.")
        return _Limits(int(size), _wrap_bounds_fn(cast(VectorLimitFn, limit), name))
    limits = _Limits(*_bounds(limit, name))
    if scale is None:
        return limits
    if callable(scale):
        fn = cast(ScalarLimitFn, scale)
        return _scaled_limits_batch(limits, _wrap_scalar_fn(fn), _wrap_batch_scalar_fn(fn))
    pos, fac = _parse_scale_points(scale)
    return limits.scaled(pos, fac)


def _scalar_limit(
    value: ScalarLimitSpec,
    name: str,
    scale: ScaleSpec | None = None,
) -> float | Callable[[float], float]:
    """Return the native limit of a norm constraint: a number or a function of s."""
    if callable(value):
        if scale is not None:
            raise ValueError(f"Cannot pass both a varying {name} and scale.")
        return _wrap_scalar_fn(cast(ScalarLimitFn, value))
    arr = np.asarray(value, dtype=float)
    if arr.ndim != 0:
        raise ValueError(f"{name} must be one number or a scalar function of path position.")
    nominal = float(arr)
    if not (nominal >= 0):
        raise ValueError(f"Bad {name}: limit must be non-negative and not NaN.")
    if scale is None:
        return nominal
    if callable(scale):
        return _scaled_limit(nominal, _wrap_scalar_fn(cast(ScalarLimitFn, scale)))
    pos, fac = _parse_scale_points(scale)
    return _scaled_limit(nominal, pos, fac)


def _axes(axes: ToolAxesInput) -> list[int]:
    """Parse tool axis specification into a list of unique non-negative indices."""
    if axes is None:
        return []
    if isinstance(axes, bool):
        raise TypeError("axes must be an axis index, name, sequence of axes, or None; not bool.")
    if isinstance(axes, (int, np.integer)):
        return [int(axes)]
    if isinstance(axes, str):
        tokens: Sequence[Any] = axes.replace(",", " ").split()
        if not tokens:
            raise ValueError("axes must not be empty; pass None to select all axes.")
    else:
        tokens = list(axes)
        if not tokens:
            raise ValueError("axes must not be empty; pass None to select all axes.")
    out: list[int] = []
    seen = set()
    for ax in tokens:
        if isinstance(ax, bool):
            raise TypeError("Tool axis index must be an int or axis name, not bool.")
        if isinstance(ax, str):
            stripped = ax.strip()
            if stripped.lstrip("-").isdigit():
                idx = int(stripped)
            elif stripped in TOOL_AXES:
                idx = TOOL_AXES[stripped]
            else:
                raise ValueError(f"Unknown tool axis {ax!r}; use an index or one of {sorted(TOOL_AXES)}")
        elif isinstance(ax, (int, np.integer)):
            idx = int(ax)
        else:
            raise TypeError(f"Invalid tool axis {ax!r}; expected int or str.")
        if idx in seen:
            raise ValueError(f"Duplicate tool axis index {idx}.")
        seen.add(idx)
        out.append(idx)
    return out


class JointVelocity(_CoreJointVelocity):
    """Joint velocity constraint ``lower(s) <= dq/dt <= upper(s)``.

    ``vlim`` [joint units/s]: symmetric magnitudes ``(dof,)``, signed bounds
    ``(dof, 2)``, or a callable ``s -> bounds`` (requires ``dof``). Optional
    ``scale(s)`` multiplies fixed bounds by a non-negative scalar along ``s``.
    """

    __slots__ = ()

    def __init__(
        self,
        vlim: VectorLimitSpec,
        *,
        scale: ScaleSpec | None = None,
        dof: int | None = None,
    ) -> None:
        limits = _component_limits(vlim, "vlim", scale, dof, size_hint="dof")
        super().__init__(limits)


class JointAcceleration(_CoreJointAcceleration):
    """Joint acceleration constraint ``lower(s) <= d2q/dt2 <= upper(s)``.

    ``alim`` [joint units/s²]: symmetric magnitudes ``(dof,)``, signed bounds
    ``(dof, 2)``, or a callable ``s -> bounds`` (requires ``dof``). Optional
    ``scale(s)`` multiplies fixed bounds by a non-negative scalar along ``s``.
    """

    __slots__ = ()

    def __init__(
        self,
        alim: VectorLimitSpec,
        *,
        scale: ScaleSpec | None = None,
        dof: int | None = None,
    ) -> None:
        limits = _component_limits(alim, "alim", scale, dof, size_hint="dof")
        super().__init__(limits)


class JointJerk(_CoreJointJerk):
    """Third-order joint jerk constraint ``lower(s) <= d3q/dt3 <= upper(s)`` (requires TOPPRA3).

    ``jlim`` [joint units/s³]: symmetric magnitudes ``(dof,)``, signed bounds
    ``(dof, 2)``, or a callable ``s -> bounds`` (requires ``dof``). Optional
    ``scale(s)`` multiplies fixed bounds by a non-negative scalar along ``s``.
    """

    __slots__ = ()

    def __init__(
        self,
        jlim: VectorLimitSpec,
        *,
        scale: ScaleSpec | None = None,
        dof: int | None = None,
    ) -> None:
        limits = _component_limits(jlim, "jlim", scale, dof, size_hint="dof")
        super().__init__(limits)


class ToolVelocity(_CoreToolVelocity):
    """Per-axis Cartesian tool velocity constraint ``lower(s) <= v(q, qd) <= upper(s)``.

    ``vlim`` [m/s or rad/s]: symmetric ``(count,)``, signed ``(count, 2)``, or
    a callable ``s -> bounds`` (requires ``count`` or ``axes``). ``axes`` selects
    components of ``tool_vel(q, qd)`` by name or index; ``scale(s)`` scales fixed bounds.
    """

    __slots__ = ()

    def __init__(
        self,
        tool_vel: ToolVelFn,
        vlim: VectorLimitSpec,
        axes: ToolAxesInput = None,
        *,
        scale: ScaleSpec | None = None,
        count: int | None = None,
    ) -> None:
        selected = _axes(axes)
        n = count if count is not None else (len(selected) or None)
        limits = _component_limits(vlim, "vlim", scale, n, size_hint="count (or axes)")
        super().__init__(_wrap_vector_fn(tool_vel, "tool_vel"), limits, selected)


class ToolAcceleration(_CoreToolAcceleration):
    """Per-axis Cartesian tool acceleration constraint ``lower(s) <= a(q, qd, qdd) <= upper(s)``.

    ``alim`` [m/s² or rad/s²]: symmetric ``(count,)``, signed ``(count, 2)``, or
    a callable ``s -> bounds`` (requires ``count`` or ``axes``). ``axes`` selects
    components of ``tool_acc(q, qd, qdd)`` by name or index; ``scale(s)`` scales fixed bounds.
    """

    __slots__ = ()

    def __init__(
        self,
        tool_acc: ToolAccFn,
        alim: VectorLimitSpec,
        axes: ToolAxesInput = None,
        *,
        scale: ScaleSpec | None = None,
        count: int | None = None,
    ) -> None:
        selected = _axes(axes)
        n = count if count is not None else (len(selected) or None)
        limits = _component_limits(alim, "alim", scale, n, size_hint="count (or axes)")
        super().__init__(_wrap_vector_fn(tool_acc, "tool_acc"), limits, selected)


class ToolJerk(_CoreToolJerk):
    """Third-order per-axis tool jerk constraint ``lower(s) <= j(q, qd, qdd, qddd) <= upper(s)``
    (requires TOPPRA3).

    ``jlim`` [m/s³ or rad/s³]: symmetric ``(count,)``, signed ``(count, 2)``, or
    a callable ``s -> bounds`` (requires ``count`` or ``axes``). ``axes`` selects
    components of ``tool_jerk(q, qd, qdd, qddd)`` by name or index; ``scale(s)`` scales fixed bounds.
    """

    __slots__ = ()

    def __init__(
        self,
        tool_jerk: ToolJerkFn,
        jlim: VectorLimitSpec,
        axes: ToolAxesInput = None,
        *,
        scale: ScaleSpec | None = None,
        count: int | None = None,
    ) -> None:
        selected = _axes(axes)
        n = count if count is not None else (len(selected) or None)
        limits = _component_limits(jlim, "jlim", scale, n, size_hint="count (or axes)")
        super().__init__(_wrap_vector_fn(tool_jerk, "tool_jerk"), limits, selected)


class ToolVelocityNorm(_CoreToolVelocityNorm):
    """Euclidean norm tool velocity constraint ``|v(q, qd)|_2 <= vmax(s)``.

    ``vmax`` [tool units/s]: scalar or callable of path position ``s``. ``axes``
    selects compatible components of ``tool_vel(q, qd)``; ``scale(s)`` scales a fixed limit.
    """

    __slots__ = ()

    def __init__(
        self,
        tool_vel: ToolVelFn,
        vmax: ScalarLimitSpec,
        axes: ToolAxesInput = None,
        *,
        scale: ScaleSpec | None = None,
    ) -> None:
        limit = _scalar_limit(vmax, "vmax", scale)
        super().__init__(_wrap_vector_fn(tool_vel, "tool_vel"), limit, _axes(axes))


class ToolAccelerationNorm(_CoreToolAccelerationNorm):
    """Euclidean norm tool acceleration constraint ``|a(q, qd, qdd)|_2 <= amax(s)``.

    ``amax`` [tool units/s²]: scalar or callable of path position ``s``. ``axes``
    selects compatible components of ``tool_acc(q, qd, qdd)``; ``directions`` sets the
    inscribed polygon edge count (even, >= 4); ``scale(s)`` scales a fixed limit.
    """

    __slots__ = ()

    def __init__(
        self,
        tool_acc: ToolAccFn,
        amax: ScalarLimitSpec,
        axes: ToolAxesInput = None,
        directions: int = 16,
        *,
        scale: ScaleSpec | None = None,
    ) -> None:
        limit = _scalar_limit(amax, "amax", scale)
        super().__init__(_wrap_vector_fn(tool_acc, "tool_acc"), limit, _axes(axes), int(directions))


class ToolJerkNorm(_CoreToolJerkNorm):
    """Third-order Euclidean norm tool jerk constraint ``|j(q, qd, qdd, qddd)|_2 <= jmax(s)``
    (requires TOPPRA3).

    ``jmax`` [tool units/s³]: scalar or callable of path position ``s``. ``axes``
    selects compatible components of ``tool_jerk(q, qd, qdd, qddd)``; ``directions`` sets
    the inscribed polytope face count (even, >= 6); ``scale(s)`` scales a fixed limit.
    """

    __slots__ = ()

    def __init__(
        self,
        tool_jerk: ToolJerkFn,
        jmax: ScalarLimitSpec,
        axes: ToolAxesInput = None,
        directions: int = 32,
        *,
        scale: ScaleSpec | None = None,
    ) -> None:
        limit = _scalar_limit(jmax, "jmax", scale)
        super().__init__(_wrap_vector_fn(tool_jerk, "tool_jerk"), limit, _axes(axes), int(directions))


class JointTorque(_CoreJointTorque):
    """Joint torque constraint for rigid-body inverse dynamics ``tau = inv_dyn(q, qd, qdd)``.

    ``inv_dyn`` must compute ``M(q) qdd + C(q, qd) qd + g(q)`` (quadratic in ``qd``).
    Friction is not modeled: leave torque headroom for it in ``tau_lim``.

    ``tau_lim`` [N m or N]: symmetric ``(dof,)``, signed ``(dof, 2)``, or callable
    ``s -> bounds`` (requires ``dof``); ``scale(s)`` scales fixed bounds.
    """

    __slots__ = ()

    def __init__(
        self,
        inv_dyn: InvDynFn,
        tau_lim: VectorLimitSpec,
        *,
        scale: ScaleSpec | None = None,
        dof: int | None = None,
    ) -> None:
        limits = _component_limits(tau_lim, "tau_lim", scale, dof, size_hint="dof")
        super().__init__(_wrap_vector_fn(inv_dyn, "inv_dyn"), limits)


class JointTorqueRate(_CoreJointTorqueRate):
    """Third-order joint torque-rate constraint ``lower(s) <= d(tau)/dt <= upper(s)``
    (requires TOPPRA3).

    Construct via :meth:`from_inverse_dynamics` (finite-differenced ``inv_dyn(q, qd, qdd)``),
    :meth:`from_inverse_dynamics_dot` (analytic ``inv_dyn_dot(q, qd, qdd, qddd)``), or
    keyword-only ``inv_dyn`` / ``inv_dyn_dot`` with ``tau_dot_lim``.

    ``tau_dot_lim`` [N m/s or N/s]: symmetric ``(dof,)``, signed ``(dof, 2)``, or callable
    ``s -> bounds`` (requires ``dof``); ``scale(s)`` scales fixed bounds.
    """

    __slots__ = ()

    def __init__(
        self,
        *,
        inv_dyn: InvDynFn | None = None,
        inv_dyn_dot: InvDynDotFn | None = None,
        tau_dot_lim: VectorLimitSpec,
        scale: ScaleSpec | None = None,
        dof: int | None = None,
    ) -> None:
        if (inv_dyn_dot is None) == (inv_dyn is None):
            raise ValueError("JointTorqueRate: provide exactly one of inv_dyn_dot or inv_dyn.")
        limits = _component_limits(tau_dot_lim, "tau_dot_lim", scale, dof, size_hint="dof")
        if inv_dyn_dot is not None:
            super().__init__(limits, inverse_dynamics_dot=_wrap_vector_fn(inv_dyn_dot, "inv_dyn_dot"))
        else:
            assert inv_dyn is not None
            super().__init__(limits, inverse_dynamics=_wrap_vector_fn(inv_dyn, "inv_dyn"))

    @classmethod
    def from_inverse_dynamics(
        cls,
        inv_dyn: InvDynFn,
        tau_dot_lim: VectorLimitSpec,
        *,
        scale: ScaleSpec | None = None,
        dof: int | None = None,
    ) -> "JointTorqueRate":
        """Construct from ``inv_dyn(q, qd, qdd)`` (differentiated via finite differences)."""
        return cls(inv_dyn=inv_dyn, tau_dot_lim=tau_dot_lim, scale=scale, dof=dof)

    @classmethod
    def from_inverse_dynamics_dot(
        cls,
        inv_dyn_dot: InvDynDotFn,
        tau_dot_lim: VectorLimitSpec,
        *,
        scale: ScaleSpec | None = None,
        dof: int | None = None,
    ) -> "JointTorqueRate":
        """Construct from analytic ``inv_dyn_dot(q, qd, qdd, qddd)``."""
        return cls(inv_dyn_dot=inv_dyn_dot, tau_dot_lim=tau_dot_lim, scale=scale, dof=dof)
