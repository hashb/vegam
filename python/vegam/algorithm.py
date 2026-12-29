"""Path parameterization algorithms (TOPPRA, TOPPRA3, and CertTOPP)."""

import warnings
from collections.abc import Sequence
from typing import ClassVar, Literal

import numpy as np
from numpy.typing import NDArray

from ._vegam import (
    TOPPRA as _CoreTOPPRA,
)
from ._vegam import (
    TOPPRA3 as _CoreTOPPRA3,
)
from ._vegam import (
    CertTOPP as _CoreCertTOPP,
)
from ._vegam import (
    GeometricPath,
    LinearConstraint,
    OptimalityCertificate,
    OutputType,
    ParameterizationData,
    Parameterizer,
    PlanOptions,
    ReturnCode,
    _default_gridpoints,
)
from ._vegam import (
    PathParameterizationAlgorithm as _CoreAlgorithm,
)
from .constraint import _constraint_tuple

__all__ = [
    "CertTOPP",
    "PathParameterizationAlgorithm",
    "TOPPRA",
    "TOPPRA3",
]

ParameterizerName = Literal["Default", "ConstAccel", "QuinticSpline", "const_accel", "quintic_spline"]
ParameterizerOption = ParameterizerName | OutputType

_OUTPUT_PARSE = {
    "default": OutputType.Default,
    "constaccel": OutputType.ConstAccel,
    "const_accel": OutputType.ConstAccel,
    "quinticspline": OutputType.QuinticSpline,
    "quintic_spline": OutputType.QuinticSpline,
}


def _parse_output_type(value: ParameterizerOption) -> OutputType:
    if isinstance(value, OutputType):
        return value
    if isinstance(value, str):
        key = value.strip().lower()
        if key in _OUTPUT_PARSE:
            return _OUTPUT_PARSE[key]
    raise ValueError(f"Unknown parameterizer {value!r}; expected 'ConstAccel', 'QuinticSpline', or OutputType.")


class PathParameterizationAlgorithm:
    """Base class for :class:`TOPPRA`, :class:`TOPPRA3`, and :class:`CertTOPP`.

    Configured once with :class:`vegam.PlanOptions` (``options.algorithm`` is ignored: the
    class is the algorithm). Reuse a solver with a fixed path,
    constraints and options; limits can vary with path position. Create a new solver to
    change the options, or if a constraint or its callback data changes.
    """

    _core_class: ClassVar[type[_CoreTOPPRA] | type[_CoreTOPPRA3] | type[_CoreCertTOPP]]
    _third_order: ClassVar[bool]

    def __init__(
        self,
        path: GeometricPath,
        constraints: Sequence[LinearConstraint],
        options: PlanOptions | None = None,
    ) -> None:
        if options is not None and not isinstance(options, PlanOptions):
            raise TypeError(f"options must be a PlanOptions instance, got {type(options).__name__}")
        self._constraints = _constraint_tuple(constraints)
        self._algo: _CoreAlgorithm = self._core_class(
            path, self._constraints, PlanOptions() if options is None else options
        )

    def _default_gridpoints(self) -> NDArray[np.float64]:
        return np.asarray(_default_gridpoints(self.path, self._third_order), dtype=float)

    @property
    def options(self) -> PlanOptions:
        """Copy of the :class:`vegam.PlanOptions` the solver was constructed with."""
        return self._algo.options

    @property
    def gridpoints(self) -> NDArray[np.float64]:
        """Gridpoints actually used (after solving, including adaptive refinement),
        or configured/proposed gridpoints before solving."""
        data = self.problem_data
        if data.gridpoints.size > 0:
            return np.array(data.gridpoints, dtype=float)
        configured = self._algo.gridpoints
        if configured.size > 0:
            return np.array(configured, dtype=float)
        intervals = self._algo.options.intervals
        if intervals > 0:
            lo, hi = self.path.path_interval
            return np.linspace(float(lo), float(hi), intervals + 1)
        return self._default_gridpoints()

    @property
    def path(self) -> GeometricPath:
        """Path passed to the constructor."""
        return self._algo.path

    @property
    def constraints(self) -> tuple[LinearConstraint, ...]:
        """Read-only tuple of constraints supplied at construction.

        Create a new solver to add, remove, replace, or modify constraints.
        Keep data used by custom callbacks fixed as well.
        """
        return self._constraints

    @property
    def problem_data(self) -> ParameterizationData:
        """Copy of :class:`vegam.ParameterizationData` from the last computation."""
        return self._algo.parameterization_data

    @property
    def core(self) -> _CoreAlgorithm:
        """The underlying C++ algorithm object."""
        return self._algo

    def _compute(self) -> ParameterizationData:
        self._algo.compute_path_parameterization()
        data = self._algo.parameterization_data
        for message in data.warnings:
            warnings.warn(message, RuntimeWarning, stacklevel=3)
        return data

    def compute_parameterization(self) -> ParameterizationData:
        """Compute a rest-to-rest parameterization, returning :class:`vegam.ParameterizationData`.

        Errors, including invalid input, are reported in ``data.status`` and
        ``data.message``; nothing is raised.
        """
        return self._compute()

    def compute_trajectory(self) -> Parameterizer | None:
        """Plan a rest-to-rest trajectory.

        Returns ``None`` unless the status is ``OK``; :attr:`problem_data` then holds the
        status and message. Nothing is raised for invalid input. To change the target
        duration or cycle time, construct a new solver with other :class:`vegam.PlanOptions`.
        """
        data = self._compute()
        if data.status != ReturnCode.OK:
            return None
        return self._algo.make_parameterizer()

    def compute_feasible_sets(self) -> NDArray[np.float64] | None:
        """Feasible sets of squared path velocities, shape ``(N + 1, 2)``."""
        code = self._algo.compute_feasible_sets()
        if code != ReturnCode.OK:
            return None
        return np.array(self._algo.parameterization_data.feasible_sets, dtype=float)


class TOPPRA(PathParameterizationAlgorithm):
    """Second-order TOPP-RA algorithm (default output: ``ConstAccel``)."""

    _core_class = _CoreTOPPRA
    _third_order = False


class TOPPRA3(PathParameterizationAlgorithm):
    """Jerk-limited time-optimal path parameterization (default output: ``QuinticSpline``)."""

    _core_class = _CoreTOPPRA3
    _third_order = True


class CertTOPP(PathParameterizationAlgorithm):
    """Direct pentadiagonal IPM timing optimizer with optimality certificates
    (default output: ``QuinticSpline``)."""

    _core_class = _CoreCertTOPP
    _third_order = True

    @property
    def certificate(self) -> OptimalityCertificate | None:
        """Global optimality certificate of the last discretized solve, or ``None``."""
        assert isinstance(self._algo, _CoreCertTOPP)
        return self._algo.certificate
