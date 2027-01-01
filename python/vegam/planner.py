"""Plan a trajectory and return its status, diagnostics, and optional output."""

import operator
import warnings
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from ._vegam import (
    GeometricPath,
    LimitEnforcementOptions,
    LinearConstraint,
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
        opts.gridpoints = np.asarray(gridpoints, dtype=float)
        if opts.gridpoints.size > 0:
            opts.intervals = 0
    if intervals is not None:
        opts.intervals = _integer("intervals", intervals)
        opts.gridpoints = np.empty(0, dtype=float)
    if enforcement is not None:
        opts.enforcement = enforcement
    if toppra3 is not None:
        opts.toppra3 = toppra3
    if duration is not None:
        opts.duration = _number("duration", duration)
    if cycle_time is not None:
        opts.cycle_time = _number("cycle_time", cycle_time)
    if fast_mode is not None:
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
    """Return a fresh :class:`PlanOptions` populated with :func:`vegam.plan`'s fast preset.

    Sets ``fast_mode=True``, ``LimitEnforcementOptions(max_iterations=5, tolerance=5e-4,
    grid_refinements=2)`` for ``enforcement``, and ``TOPPRA3Options(max_iterations=30,
    tolerance=5e-4)`` for ``toppra3``; struct defaults on ``PlanOptions()`` remain unchanged.

    Keyword arguments match :class:`PlanOptions` field names—specifically ``output``
    (unlike :func:`vegam.plan`'s ``parameterizer``)—with the same parsing and
    mutual-exclusion semantics as :func:`vegam.plan`.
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

    Keyword arguments match :class:`PlanOptions` field names—specifically ``output``
    (unlike :func:`vegam.plan`'s ``parameterizer``)—with the same parsing and
    mutual-exclusion semantics as :func:`vegam.plan`.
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


def plan(
    path: GeometricPath,
    constraints: Sequence[LinearConstraint],
    *,
    options: PlanOptions | None = None,
    algorithm: AlgorithmOption | None = None,
    gridpoints: ArrayLike | None = None,
    intervals: int | None = None,
    enforcement: LimitEnforcementOptions | None = None,
    toppra3: TOPPRA3Options | None = None,
    duration: float | None = None,
    cycle_time: float | None = None,
    parameterizer: ParameterizerOption | None = None,
    fast_mode: bool | None = None,
) -> PlanResult:
    """Plan a rest-to-rest time parameterization of ``path`` subject to ``constraints``.

    To let the trajectory deviate from a path with corners, smooth it first with
    :func:`vegam.smooth_path`.

    :param options: Base :class:`PlanOptions`; keyword arguments below override its fields.
        When ``None``, starts from :func:`vegam.fast_plan_options` (balanced leaning
        toward performance). Pass ``PlanOptions()`` explicitly to use the struct defaults.
    :param algorithm: ``"auto"`` selects ``TOPPRA3`` when any third-order constraint is
        present and ``TOPPRA`` otherwise. Also accepts ``"toppra"``, ``"toppra3"``,
        or :class:`PlanOptions.Algorithm`.
    :param gridpoints: Strictly increasing 1D path positions spanning ``path.path_interval``.
    :param intervals: Uniform grid interval count (mutually exclusive with ``gridpoints``).
        Omit both to use automatic geometry-aware gridpoint proposal, which has a gridpoint
        at each path position where limits step, and at least 100 intervals if limits change
        continuously along the path.
    :param enforcement: Continuous-output verification and tightening options. Because
        verification is sample-based, narrow peaks can fall between samples.
    :param toppra3: Third-order solver options for ``TOPPRA3``.
    :param duration: Target duration [s] (``0`` for minimum time).
    :param cycle_time: Controller cycle period [s] to quantize duration up to (``0`` disables).
    :param parameterizer: Output parameterizer (``"ConstAccel"`` default for ``TOPPRA``;
        ``"QuinticSpline"`` default for ``TOPPRA3`` for continuous joint acceleration on C2
        paths). ``"ConstAccel"`` can jump in acceleration across gridpoints.
    :param fast_mode: Enable fast-mode solver heuristics and torque/tool curve interpolation.
    :returns: :class:`PlanResult` with the status, message and diagnostics in ``data``
        and the trajectory. Nothing is raised for invalid input or a failed solve: check
        ``result.ok`` before executing ``result.trajectory``, which is the best attempt
        on ``ERR_LIMITS_NOT_SATISFIED`` and ``ERR_TARGET_DURATION``.
    """
    try:
        if options is None:
            opts = _fast_plan_options()
        elif isinstance(options, PlanOptions):
            opts = PlanOptions(options)
        else:
            raise TypeError(f"options must be a PlanOptions instance, got {type(options).__name__}")
        _apply_plan_overrides(
            opts,
            algorithm=algorithm,
            gridpoints=gridpoints,
            intervals=intervals,
            enforcement=enforcement,
            toppra3=toppra3,
            duration=duration,
            cycle_time=cycle_time,
            output=parameterizer,
            fast_mode=fast_mode,
        )
        result, cause = _plan_with_cause(path, _constraint_tuple(constraints), opts)
    except (ValueError, TypeError, OverflowError) as exc:
        return _invalid_plan_result(str(exc))
    return _checked(result, cause)


def plan_waypoints(
    waypoints: ArrayLike,
    constraints: Sequence[LinearConstraint],
    *,
    options: ZuegigOptions | None = None,
    max_path_deviation: float | None = None,
    duplicate_tolerance: float | None = None,
    lower_bound: ArrayLike | None = None,
    upper_bound: ArrayLike | None = None,
    duration: float | None = None,
    cycle_time: float | None = None,
    global_steps: int | None = None,
    local_steps: int | None = None,
    smoothing_steps: int | None = None,
) -> PlanResult:
    """Plan a rest-to-rest trajectory interpolating ``waypoints``.

    Backed by ``zuegig``'s interior-point solver, with a Bellman search as a fallback:
    jointly optimizes inter-waypoint motion and arrival times rather than parameterizing
    a fixed geometric path.

    Accepts constant or position-dependent (stepped, scaled, or varying)
    :class:`~vegam.constraint.JointVelocity` and
    :class:`~vegam.constraint.JointAcceleration` constraints (symmetric or asymmetric
    with ``lower < 0 < upper``) and symmetric :class:`~vegam.constraint.JointJerk`
    constraints. Multiple constraints of the same type are intersected. Per-waypoint
    arrival times are available via ``result.trajectory.waypoint_times``.

    Position-dependent limits are best effort, see the `zuegig guide
    <https://docs.vegam.fyi/guide/zuegig.html#position-dependent-limits>`__.

    :param waypoints: 2D array-like of joint positions, shape ``(num_waypoints, dof)``.
    :param constraints: Sequence of joint velocity, acceleration, and jerk constraints.
    :param options: Base :class:`ZuegigOptions`; keyword arguments below override its fields.
        When ``None``, starts from ``ZuegigOptions()``.
    :param max_path_deviation: Maximum Euclidean deviation from the waypoint polyline
        (``inf`` = unconstrained).
    :param duplicate_tolerance: L-infinity threshold for collapsing near-duplicate waypoints
        (``0`` collapses exact duplicates only).
    :param lower_bound: Optional per-joint lower position bounds (empty or size ``dof``).
    :param upper_bound: Optional per-joint upper position bounds (empty or size ``dof``).
    :param duration: Target duration [s] (``0`` for minimum time).
    :param cycle_time: Controller cycle period [s] to quantize duration up to (``0`` disables).
    :param global_steps: Global per-joint DP budget of the fallback search (``>= 0``).
    :param local_steps: Coupled local DP budget of the fallback search (``>= 0``).
    :param smoothing_steps: Zero-duration-cost slack-axis smoothing passes (``>= 0``).
    :returns: :class:`PlanResult` with the status, message and diagnostics in ``data``
        and the trajectory. Nothing is raised for invalid input or a failed solve: check
        ``result.ok`` before executing ``result.trajectory``, which is the best attempt on
        ``ERR_TARGET_DURATION``.
    """
    try:
        if options is None:
            opts = ZuegigOptions()
        elif isinstance(options, ZuegigOptions):
            opts = ZuegigOptions(options)
        else:
            raise TypeError(f"options must be a ZuegigOptions instance, got {type(options).__name__}")
        if max_path_deviation is not None:
            opts.max_path_deviation = _number("max_path_deviation", max_path_deviation)
        if duplicate_tolerance is not None:
            opts.duplicate_tolerance = _number("duplicate_tolerance", duplicate_tolerance)
        if lower_bound is not None:
            opts.lower_bound = np.asarray(lower_bound, dtype=float)
        if upper_bound is not None:
            opts.upper_bound = np.asarray(upper_bound, dtype=float)
        if duration is not None:
            opts.duration = _number("duration", duration)
        if cycle_time is not None:
            opts.cycle_time = _number("cycle_time", cycle_time)
        if global_steps is not None:
            opts.global_steps = _integer("global_steps", global_steps)
        if local_steps is not None:
            opts.local_steps = _integer("local_steps", local_steps)
        if smoothing_steps is not None:
            opts.smoothing_steps = _integer("smoothing_steps", smoothing_steps)
        result, cause = _plan_waypoints_with_cause(
            np.asarray(waypoints, dtype=float), _constraint_tuple(constraints), opts
        )
    except (ValueError, TypeError, OverflowError) as exc:
        return _invalid_plan_result(str(exc))
    return _checked(result, cause)
