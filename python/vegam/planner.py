"""Plan a trajectory and return its status, diagnostics, and optional output."""

import operator
import warnings
from collections.abc import Sequence
from typing import Any, Literal, TypeVar

import numpy as np
from numpy.typing import ArrayLike

from ._vegam import (
    GeometricPath,
    JointState,
    LimitEnforcementOptions,
    LinearConstraint,
    PathState,
    PlanOptions,
    PlanResult,
    TOPPRA3Options,
    ZuegigOptions,
    _invalid_plan_result,
    _plan_waypoints_with_cause,
    _plan_with_cause,
)
from ._vegam import (
    fast_plan_options as _fast_plan_options,
)
from ._vegam import (
    strict_plan_options as _strict_plan_options,
)
from .algorithm import ParameterizerOption, _parse_output_type
from .constraint import _constraint_tuple

__all__ = [
    "plan",
    "plan_waypoints",
    "fast_plan_options",
    "strict_plan_options",
    "JointState",
    "PathState",
    "PlanOptions",
    "PlanResult",
    "ZuegigOptions",
]

AlgorithmName = Literal["auto", "toppra", "toppra3"]
AlgorithmOption = AlgorithmName | PlanOptions.Algorithm
_ALGORITHMS = {
    "auto": PlanOptions.Algorithm.Auto,
    "toppra": PlanOptions.Algorithm.TOPPRA,
    "toppra3": PlanOptions.Algorithm.TOPPRA3,
}


def _parse_algorithm(algorithm: AlgorithmOption) -> PlanOptions.Algorithm:
    if isinstance(algorithm, PlanOptions.Algorithm):
        return algorithm
    if isinstance(algorithm, str):
        key = algorithm.strip().lower()
        if key in _ALGORITHMS:
            return _ALGORITHMS[key]
    raise ValueError(f"algorithm must be 'auto', 'toppra', 'toppra3', or PlanOptions.Algorithm, got {algorithm!r}")


def _number(name: str, value: Any) -> float:
    """Convert a numeric option, but not text that ``float()`` would parse."""
    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a number, got {value!r}")
    return float(value)


def _integer(name: str, value: Any) -> int:
    """Convert an integer option. Whole floats such as ``50.0`` are fine, ``int()`` would truncate others."""
    try:
        return operator.index(value)
    except TypeError:
        number = _number(name, value)
    if not number.is_integer():
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(number)


def _checked(result: PlanResult, cause: BaseException | None) -> PlanResult:
    """Raise an interrupt (KeyboardInterrupt, SystemExit) from a callback, and emit the warnings."""
    if cause is not None and not isinstance(cause, Exception):
        raise cause
    for message in result.data.warnings:
        warnings.warn(message, RuntimeWarning, stacklevel=3)
    return result


def _apply_plan_overrides(
    opts: PlanOptions,
    *,
    algorithm: AlgorithmOption | None = None,
    gridpoints: ArrayLike | None = None,
    intervals: int | None = None,
    enforcement: LimitEnforcementOptions | None = None,
    toppra3: TOPPRA3Options | None = None,
    duration: float | None = None,
    cycle_time: float | None = None,
    output: ParameterizerOption | None = None,
    fast_mode: bool | None = None,
) -> PlanOptions:
    if algorithm is not None:
        opts.algorithm = _parse_algorithm(algorithm)
    if output is not None:
        opts.output = _parse_output_type(output)
    if gridpoints is not None and intervals is not None:
        raise ValueError("specify either gridpoints or intervals, not both.")
    if gridpoints is not None:
        arr = np.asarray(gridpoints, dtype=float)
        opts.gridpoints = arr
        if arr.size > 0:
            opts.intervals = 0
    if intervals is not None:
        opts.intervals = _integer("intervals", intervals)
        opts.gridpoints = None
    if enforcement is not None:
        opts.enforcement = enforcement
    if toppra3 is not None:
        opts.toppra3 = toppra3
    if duration is not None:
        opts.duration = _number("duration", duration)
    if cycle_time is not None:
        opts.cycle_time = _number("cycle_time", cycle_time)
    if fast_mode is not None:
        if not isinstance(fast_mode, (bool, np.bool_)):
            raise TypeError(f"fast_mode must be a bool, got {type(fast_mode).__name__}")
        opts.fast_mode = bool(fast_mode)
    return opts


def fast_plan_options(
    *,
    algorithm: AlgorithmOption | None = None,
    gridpoints: ArrayLike | None = None,
    intervals: int | None = None,
    enforcement: LimitEnforcementOptions | None = None,
    toppra3: TOPPRA3Options | None = None,
    duration: float | None = None,
    cycle_time: float | None = None,
    output: ParameterizerOption | None = None,
    fast_mode: bool | None = None,
) -> PlanOptions:
    """Return a fresh :class:`PlanOptions` with the default fast-balanced settings.

    Equivalent to ``PlanOptions()`` (``fast_mode=True``, ``LimitEnforcementOptions(
    max_iterations=5, tolerance=5e-4, grid_refinements=2)``, and ``TOPPRA3Options(
    max_iterations=50, tolerance=1e-3)``).

    Keyword arguments set the :class:`PlanOptions` fields of the same name. ``algorithm`` and
    ``output`` also accept strings, such as ``"toppra3"`` and ``"ConstAccel"``.
    ``gridpoints`` and ``intervals`` are mutually exclusive.
    """
    return _apply_plan_overrides(
        _fast_plan_options(),
        algorithm=algorithm,
        gridpoints=gridpoints,
        intervals=intervals,
        enforcement=enforcement,
        toppra3=toppra3,
        duration=duration,
        cycle_time=cycle_time,
        output=output,
        fast_mode=fast_mode,
    )


def strict_plan_options(
    *,
    algorithm: AlgorithmOption | None = None,
    gridpoints: ArrayLike | None = None,
    intervals: int | None = None,
    enforcement: LimitEnforcementOptions | None = None,
    toppra3: TOPPRA3Options | None = None,
    duration: float | None = None,
    cycle_time: float | None = None,
    output: ParameterizerOption | None = None,
    fast_mode: bool | None = None,
) -> PlanOptions:
    """Return a fresh :class:`PlanOptions` prioritizing tightest limit adherence and convergence.

    Sets ``fast_mode=False``, ``LimitEnforcementOptions(max_iterations=15, tolerance=1e-4,
    grid_refinements=5, samples_per_segment=32)`` for ``enforcement``, and
    ``TOPPRA3Options(max_iterations=80, tolerance=1e-4)`` for ``toppra3``; trades extra
    verification and solver work for tighter continuous-output bounds and higher robustness
    on challenging paths.

    Keyword arguments set the :class:`PlanOptions` fields of the same name. ``algorithm`` and
    ``output`` also accept strings, such as ``"toppra3"`` and ``"ConstAccel"``.
    ``gridpoints`` and ``intervals`` are mutually exclusive.
    """
    return _apply_plan_overrides(
        _strict_plan_options(),
        algorithm=algorithm,
        gridpoints=gridpoints,
        intervals=intervals,
        enforcement=enforcement,
        toppra3=toppra3,
        duration=duration,
        cycle_time=cycle_time,
        output=output,
        fast_mode=fast_mode,
    )


_Options = TypeVar("_Options", PlanOptions, ZuegigOptions)
_State = TypeVar("_State", PathState, JointState)


def _checked_state(name: str, state: _State | None, cls: type[_State], method: str) -> _State:
    if state is None:
        return cls()
    if not isinstance(state, cls):
        raise TypeError(
            f"{name} must be a {cls.__name__}, such as trajectory.{method}(time), got {type(state).__name__}"
        )
    return state


def _checked_options(options: _Options, cls: type[_Options]) -> _Options:
    if not isinstance(options, cls):
        raise TypeError(f"options must be a {cls.__name__} instance, got {type(options).__name__}")
    return options


def plan(
    path: GeometricPath,
    constraints: Sequence[LinearConstraint],
    *,
    start: PathState | None = None,
    end: PathState | None = None,
    options: PlanOptions | None = None,
) -> PlanResult:
    """Plan a time parameterization of ``path`` subject to ``constraints``.

    The motion starts and ends at rest at the ends of the path, unless ``start`` or ``end``
    say otherwise. To continue a running trajectory on the same path from time ``t``::

        vegam.plan(path, constraints, start=trajectory.path_state(t))

    To let the trajectory deviate from a path with corners, smooth it first with
    :func:`vegam.smooth_path`.

    :param start: Position, velocity and acceleration along the path at the start of the
        motion. Its position defaults to the start of the path.
    :param end: The same at the end of the motion. Its position defaults to the end of the path.
    :param options: Settings of the solver. When ``None``, uses default :class:`PlanOptions`
        (the fast-balanced preset, same as :func:`vegam.fast_plan_options`). To change some of
        them, pass ``vegam.fast_plan_options(duration=3.0)``. :func:`vegam.strict_plan_options`
        is the slower and tighter preset.
    :returns: :class:`PlanResult` with the status, message and diagnostics in ``data``
        and the trajectory. Nothing is raised for invalid input or a failed solve:
        ``result.trajectory`` is ``None`` unless ``result.ok`` is ``True``; on
        ``ERR_LIMITS_NOT_SATISFIED`` and ``ERR_TARGET_DURATION``, the best attempt is in
        ``result.best_attempt``.

    States outside the limits are ``ERR_INVALID_INPUT``. So is a target ``duration`` or
    ``cycle_time`` with a start or end that moves. When no motion between the states stays
    within the limits, the status is that of the failed solve. ``TOPPRA`` with its default
    ``ConstAccel`` output ignores the acceleration of the states.
    """
    try:
        result, cause = _plan_with_cause(
            path,
            _constraint_tuple(constraints),
            _checked_state("start", start, PathState, "path_state"),
            _checked_state("end", end, PathState, "path_state"),
            _fast_plan_options() if options is None else _checked_options(options, PlanOptions),
        )
    except (ValueError, TypeError, OverflowError) as exc:
        return _invalid_plan_result(str(exc))
    return _checked(result, cause)


def plan_waypoints(
    waypoints: ArrayLike,
    constraints: Sequence[LinearConstraint],
    *,
    start: JointState | None = None,
    end: JointState | None = None,
    options: ZuegigOptions | None = None,
) -> PlanResult:
    """Plan a trajectory interpolating ``waypoints``.

    The motion starts at rest at the first waypoint and ends at rest at the last one, unless
    ``start`` or ``end`` say otherwise. To move on from time ``t`` of a running trajectory to
    new waypoints::

        vegam.plan_waypoints(new_waypoints, constraints, start=trajectory.joint_state(t))

    Backed by ``zuegig``: jointly optimizes inter-waypoint motion and arrival times rather
    than parameterizing a fixed geometric path.

    Accepts constant or position-dependent (stepped, scaled, or varying)
    :class:`~vegam.constraint.JointVelocity` and
    :class:`~vegam.constraint.JointAcceleration` constraints (symmetric or asymmetric
    with ``lower < 0 < upper``) and symmetric :class:`~vegam.constraint.JointJerk`
    constraints. Multiple constraints of the same type are intersected. Per-waypoint
    arrival times are available via ``result.trajectory.waypoint_times``.

    Position-dependent limits are best effort, see the `zuegig guide
    <https://docs.vegam.fyi/guide/zuegig.html#position-dependent-limits>`__. Post-solve
    verification populates ``result.data.limits_satisfied`` and
    ``result.data.max_limit_ratio``; if a position-dependent limit is violated,
    ``plan_waypoints()`` still returns ``OK`` with a warning, so check
    ``result.data.limits_satisfied``.

    :param waypoints: 2D array-like of joint positions, shape ``(num_waypoints, dof)``.
    :param constraints: Sequence of joint velocity, acceleration, and jerk constraints.
    :param start: Joint position, velocity and acceleration at the start of the motion. A
        position is added before the first waypoint, unless it is the same.
    :param end: The same at the end of the motion. A position is added after the last waypoint.
    :param options: Settings of the solver, such as
        ``ZuegigOptions(duration=3.0, max_path_deviation=0.05)``. Defaults to ``ZuegigOptions()``.
    :returns: :class:`PlanResult` with the status, message and diagnostics in ``data``
        and the trajectory. Nothing is raised for invalid input or a failed solve:
        ``result.trajectory`` is ``None`` unless ``result.ok`` is ``True``; on
        ``ERR_TARGET_DURATION``, the unscaled trajectory is in ``result.best_attempt``.

    States outside the velocity or acceleration limits, or within them but certain to cross
    one, are ``ERR_INVALID_INPUT``. So is a target ``duration`` or ``cycle_time`` with a start
    or end that moves. ``ERR_FAIL_FEASIBLE`` means that the solver found no motion.
    """
    try:
        result, cause = _plan_waypoints_with_cause(
            np.asarray(waypoints, dtype=float),
            _constraint_tuple(constraints),
            _checked_state("start", start, JointState, "joint_state"),
            _checked_state("end", end, JointState, "joint_state"),
            ZuegigOptions() if options is None else _checked_options(options, ZuegigOptions),
        )
    except (ValueError, TypeError, OverflowError) as exc:
        return _invalid_plan_result(str(exc))
    return _checked(result, cause)
