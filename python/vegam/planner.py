"""Plan a trajectory and return its status, diagnostics, and optional output."""

import warnings
from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from ._vegam import (
    CertTOPPOptions,
    GeometricPath,
    LimitEnforcementOptions,
    LinearConstraint,
    PlanOptions,
    PlanResult,
    TOPPRA3Options,
    _invalid_plan_result,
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

__all__ = ["plan", "fast_plan_options", "strict_plan_options", "PlanOptions", "PlanResult"]

AlgorithmName = Literal["auto", "toppra", "toppra3", "certtopp"]
AlgorithmOption = AlgorithmName | PlanOptions.Algorithm
_ALGORITHMS = {
    "auto": PlanOptions.Algorithm.Auto,
    "toppra": PlanOptions.Algorithm.TOPPRA,
    "toppra3": PlanOptions.Algorithm.TOPPRA3,
    "certtopp": PlanOptions.Algorithm.CertTOPP,
}


def _parse_algorithm(algorithm: AlgorithmOption) -> PlanOptions.Algorithm:
    if isinstance(algorithm, PlanOptions.Algorithm):
        return algorithm
    if isinstance(algorithm, str):
        key = algorithm.strip().lower()
        if key in _ALGORITHMS:
            return _ALGORITHMS[key]
    raise ValueError(
        f"algorithm must be 'auto', 'toppra', 'toppra3', 'certtopp', or PlanOptions.Algorithm, got {algorithm!r}"
    )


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
    certtopp: CertTOPPOptions | None = None,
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
        opts.intervals = int(intervals)
        opts.gridpoints = np.empty(0, dtype=float)
    if enforcement is not None:
        opts.enforcement = enforcement
    if toppra3 is not None:
        opts.toppra3 = toppra3
    if duration is not None:
        opts.duration = float(duration)
    if cycle_time is not None:
        opts.cycle_time = float(cycle_time)
    if fast_mode is not None:
        opts.fast_mode = bool(fast_mode)
    if certtopp is not None:
        opts.certtopp = certtopp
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
    certtopp: CertTOPPOptions | None = None,
) -> PlanOptions:
    """Return a fresh :class:`PlanOptions` populated with :func:`vegam.plan`'s fast preset.

    Sets ``fast_mode=True``, ``LimitEnforcementOptions(max_iterations=5, tolerance=5e-4,
    grid_refinements=2)`` for ``enforcement``, ``TOPPRA3Options(max_iterations=30,
    tolerance=5e-4)`` for ``toppra3``, and ``CertTOPPOptions(max_iterations=80,
    tolerance=5e-4)`` for ``certtopp``; struct defaults on ``PlanOptions()`` remain unchanged.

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
        certtopp=certtopp,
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
    certtopp: CertTOPPOptions | None = None,
) -> PlanOptions:
    """Return a fresh :class:`PlanOptions` prioritizing tightest limit adherence and convergence.

    Sets ``fast_mode=False``, ``LimitEnforcementOptions(max_iterations=15, tolerance=1e-4,
    grid_refinements=5, samples_per_segment=32)`` for ``enforcement``,
    ``TOPPRA3Options(max_iterations=80, tolerance=1e-4)`` for ``toppra3``, and
    ``CertTOPPOptions(max_iterations=150, tolerance=1e-6)`` for ``certtopp``; trades extra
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
        certtopp=certtopp,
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
    certtopp: CertTOPPOptions | None = None,
) -> PlanResult:
    """Plan a rest-to-rest time parameterization of ``path`` subject to ``constraints``.

    To let the trajectory deviate from a path with corners, smooth it first with
    :func:`vegam.smooth_path`.

    :param options: Base :class:`PlanOptions`; keyword arguments below override its fields.
        When ``None``, starts from :func:`vegam.fast_plan_options` (balanced leaning
        toward performance). Pass ``PlanOptions()`` explicitly to use the struct defaults.
    :param algorithm: ``"auto"`` selects ``TOPPRA3`` when any third-order constraint is
        present and ``TOPPRA`` otherwise. Also accepts ``"toppra"``, ``"toppra3"``,
        ``"certtopp"``, or :class:`PlanOptions.Algorithm`.
    :param gridpoints: Strictly increasing 1D path positions spanning ``path.path_interval``.
    :param intervals: Uniform grid interval count (mutually exclusive with ``gridpoints``).
        Omit both to use automatic geometry-aware gridpoint proposal, which has a gridpoint
        at each path position where limits step, and at least 100 intervals if limits change
        continuously along the path.
    :param enforcement: Continuous-output verification and tightening options. Because
        verification is sample-based, narrow peaks can fall between samples.
    :param toppra3: Third-order SLP refinement options for ``TOPPRA3``.
    :param duration: Target duration [s] (``0`` for minimum time).
    :param cycle_time: Controller cycle period [s] to quantize duration up to (``0`` disables).
    :param parameterizer: Output parameterizer (``"ConstAccel"`` default for ``TOPPRA``;
        ``"QuinticSpline"`` default for ``TOPPRA3`` and ``CertTOPP`` for
        continuous joint acceleration on C2 paths). ``"ConstAccel"`` can jump in
        acceleration across gridpoints.
    :param fast_mode: Enable fast-mode solver heuristics and torque/tool curve interpolation.
    :param certtopp: Direct pentadiagonal IPM options for ``CertTOPP``.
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
            certtopp=certtopp,
        )
        result, cause = _plan_with_cause(path, _constraint_tuple(constraints), opts)
    except (ValueError, TypeError) as exc:
        cause = None
        result = _invalid_plan_result(str(exc))
    # Only an interrupt (KeyboardInterrupt, SystemExit) raised by a callback propagates.
    if cause is not None and not isinstance(cause, Exception):
        raise cause
    for message in result.data.warnings:
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    return result
