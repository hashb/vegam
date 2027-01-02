"""toppra's parameterization algorithms (``toppra.algorithm``) on vegam's TOPPRA."""

import enum
import logging
import math
from collections.abc import Sequence
from typing import Any, Literal, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ... import algorithm as _algorithm
from ..._vegam import (
    GeometricPath,
    LimitEnforcementOptions,
    LinearConstraint,
    OutputType,
    Parameterizer,
    PathState,
    PlanOptions,
    ReturnCode,
)
from ..._vegam import ParameterizationData as _NativeData
from ...parameterizer import QuinticSpline as _QuinticSpline
from . import ParametrizeConstAccel, ParametrizeSpline, QuinticSpline

__all__ = [
    "GridSelection",
    "ParameterizationAlgorithm",
    "ParameterizationData",
    "ParameterizationReturnCode",
    "TOPPRA",
    "TOPPRAsd",
    "toppra_gridpoints",
]

logger = logging.getLogger(__name__)

GridSelection = Literal["toppra", "vegam"]

# compute_parameterization: (sdd_vec, sd_vec, v_vec), and the controllable sets with return_data.
_Profile = tuple[NDArray[np.float64] | None, NDArray[np.float64] | None, None]
_ProfileWithSets = tuple[NDArray[np.float64] | None, NDArray[np.float64] | None, None, NDArray[np.float64]]

# The cubic spline uses the same speed profile as constant acceleration.
_PARAMETERIZERS: dict[str | None, OutputType] = {
    None: OutputType.ConstAccel,
    "ParametrizeSpline": OutputType.ConstAccel,
    "ParametrizeConstAccel": OutputType.ConstAccel,
    "QuinticSpline": OutputType.QuinticSpline,
}


def toppra_gridpoints(
    path: GeometricPath, max_err_threshold: float = 1e-3, min_nb_points: int = 100
) -> NDArray[np.float64]:
    """Propose toppra's grid with a maximum interval of 0.05 in path units."""
    return path.propose_gridpoints(
        max_err_threshold=max_err_threshold, max_seg_length=0.05, min_nb_points=min_nb_points
    )


def _enforcement_options(
    limit_enforcement: bool | LimitEnforcementOptions, grid_selection: GridSelection
) -> LimitEnforcementOptions:
    if isinstance(limit_enforcement, LimitEnforcementOptions):
        return limit_enforcement
    if not isinstance(limit_enforcement, (bool, np.bool_)):
        raise TypeError(
            f"limit_enforcement must be a bool or LimitEnforcementOptions, got {type(limit_enforcement).__name__}"
        )
    opts = LimitEnforcementOptions(enabled=bool(limit_enforcement))
    if grid_selection == "toppra":
        opts.grid_refinements = 0
    return opts


class ParameterizationReturnCode(enum.Enum):
    """Return codes from a parameterization attempt."""

    Ok = "Ok: Successful parameterization"
    ErrUnknown = "Error: Unknown issue"
    ErrShortPath = "Error: Input path is very short"
    FailUncontrollable = "Error: Instance is not controllable"
    ErrForwardPassFail = "Error: Forward pass fail. Numerical errors occured"


_RETURN_CODES = {
    ReturnCode.OK: ParameterizationReturnCode.Ok,
    ReturnCode.ERR_FAIL_CONTROLLABLE: ParameterizationReturnCode.FailUncontrollable,
    ReturnCode.ERR_FAIL_FORWARD_PASS: ParameterizationReturnCode.ErrForwardPassFail,
}


class ParameterizationData:
    """Output of the last parameterization: ``gridpoints`` (N+1,), ``sd_vec`` (N+1,),
    ``sdd_vec`` (N,), controllable sets ``K`` and feasible sets ``X`` (N+1, 2) of
    squared path velocities."""

    def __init__(self) -> None:
        self.return_code: ParameterizationReturnCode = ParameterizationReturnCode.ErrUnknown
        self.gridpoints: NDArray[np.float64] | None = None
        self.sd_vec: NDArray[np.float64] | None = None
        self.sdd_vec: NDArray[np.float64] | None = None
        self.K: NDArray[np.float64] | None = None
        self.X: NDArray[np.float64] | None = None

    def _update(self, data: _NativeData) -> None:
        self.return_code = _RETURN_CODES.get(data.status, ParameterizationReturnCode.ErrUnknown)
        self.gridpoints = data.gridpoints.copy()
        self.K = data.controllable_sets.copy()
        self.X = data.feasible_sets.copy() if data.feasible_sets.size else None
        if data.status == ReturnCode.OK:
            self.sd_vec, self.sdd_vec = data._toppra_profile()
        else:
            self.sd_vec = self.sdd_vec = None

    def __repr__(self) -> str:
        n = -1 if self.gridpoints is None else self.gridpoints.shape[0]
        return f"ParameterizationData(return_code:={self.return_code}, N={n:d})"


def _check_boundary_velocities(sd_start: float, sd_end: float) -> None:
    if not (math.isfinite(sd_start) and math.isfinite(sd_end)) or sd_start < 0 or sd_end < 0:
        raise ValueError(f"Path velocities must be finite and nonnegative: ({sd_start}, {sd_end})")


class ParameterizationAlgorithm:
    """Parameterization matching toppra 0.6 defaults.

    ``grid_selection="toppra"`` keeps the supplied or proposed grid fixed;
    ``"vegam"`` includes path breakpoints in proposed grids and enables adaptive
    refinement. ``limit_enforcement=True`` checks the native output between
    gridpoints (passing a ``LimitEnforcementOptions`` overrides all settings,
    including ``grid_refinements``).

    The default cubic ``"ParametrizeSpline"`` can exceed limits between
    gridpoints even when enforcement is enabled; select ``"ParametrizeConstAccel"``
    or ``"QuinticSpline"`` to verify the returned trajectory directly.
    """

    _vegam_class = _algorithm.TOPPRA

    def __init__(
        self,
        constraint_list: Sequence[LinearConstraint],
        path: GeometricPath,
        gridpoints: ArrayLike | None = None,
        parametrizer: str | None = None,
        gridpt_max_err_threshold: float = 1e-3,
        gridpt_min_nb_points: int = 100,
        *,
        limit_enforcement: bool | LimitEnforcementOptions = False,
        grid_selection: GridSelection = "toppra",
    ) -> None:
        if parametrizer not in _PARAMETERIZERS:
            raise ValueError(f"Unknown parameterizer {parametrizer}")
        if grid_selection not in ("toppra", "vegam"):
            raise ValueError(f"grid_selection must be 'toppra' or 'vegam', got {grid_selection!r}")
        if gridpoints is None and grid_selection == "toppra":
            gridpoints = toppra_gridpoints(path, gridpt_max_err_threshold, gridpt_min_nb_points)
        enforcement = _enforcement_options(limit_enforcement, grid_selection)
        self._toppra_spline = parametrizer in (None, "ParametrizeSpline")
        options = PlanOptions(output=_PARAMETERIZERS[parametrizer], enforcement=enforcement)
        if gridpoints is not None:
            options.gridpoints = np.asarray(gridpoints, dtype=float)
            # toppra validates the gridpoints at construction (vegam reports it as a status).
            lo, hi = path.path_interval
            grid = options.gridpoints
            if grid.ndim != 1 or grid.size < 2 or grid[0] != lo or grid[-1] != hi:
                raise ValueError("Invalid manually supplied gridpoints.")
            if np.any(np.diff(grid) <= 0):
                raise ValueError("Input gridpoints are not monotonically increasing.")
        self._vegam = self._vegam_class(path, constraint_list, options)
        self._grid_selection: GridSelection = grid_selection
        self._problem_data = ParameterizationData()
        self._problem_data.gridpoints = self._vegam.gridpoints
        self._duration: float | None = None
        self._ends: tuple[float, float] = (0.0, 0.0)
        if self._toppra_spline and enforcement.enabled and enforcement.max_iterations > 0:
            logger.warning(
                "Limit enforcement checks ConstAccel. The cubic ParametrizeSpline can still exceed limits "
                'between gridpoints. Use parametrizer="QuinticSpline" or "ParametrizeConstAccel" for checked output.'
            )

    @property
    def limit_enforcement(self) -> LimitEnforcementOptions:
        """Copy of vegam's limit enforcement settings (``enabled`` is False by default)."""
        return self._vegam.options.enforcement

    @property
    def grid_selection(self) -> GridSelection:
        """Grid policy used by this solver."""
        return self._grid_selection

    @property
    def vegam(self) -> _algorithm.PathParameterizationAlgorithm:
        """Underlying vegam solver and diagnostics."""
        return self._vegam

    @property
    def constraints(self) -> tuple[LinearConstraint, ...]:
        return self._vegam.constraints

    @property
    def path(self) -> GeometricPath:
        return self._vegam.path

    @property
    def gridpoints(self) -> NDArray[np.float64]:
        return self._vegam.gridpoints

    @property
    def problem_data(self) -> ParameterizationData:
        """Data of the last parameterization."""
        return self._problem_data

    def compute_feasible_sets(self) -> NDArray[np.float64] | None:
        """Feasible sets of squared path velocities, shape (N+1, 2)."""
        return self._vegam.compute_feasible_sets()

    def _rebuild(self, options: PlanOptions, ends: tuple[float, float]) -> None:
        # A vegam solver keeps the options and states it was constructed with.
        start, end = (PathState(velocity=sd) for sd in ends)
        self._vegam = self._vegam_class(self._vegam.path, self._vegam.constraints, options, start=start, end=end)
        self._ends = ends

    def _set_boundary_velocities(self, sd_start: float, sd_end: float) -> None:
        _check_boundary_velocities(sd_start, sd_end)
        if self._ends != (sd_start, sd_end):
            self._rebuild(self._vegam.options, (sd_start, sd_end))

    @overload
    def compute_parameterization(
        self, sd_start: float = 0, sd_end: float = 0, return_data: Literal[False] = False
    ) -> _Profile: ...
    @overload
    def compute_parameterization(
        self, sd_start: float, sd_end: float, return_data: Literal[True]
    ) -> _ProfileWithSets: ...
    @overload
    def compute_parameterization(
        self, sd_start: float = 0, sd_end: float = 0, *, return_data: Literal[True]
    ) -> _ProfileWithSets: ...
    @overload
    def compute_parameterization(
        self, sd_start: float = 0, sd_end: float = 0, return_data: bool = False
    ) -> _Profile | _ProfileWithSets: ...
    def compute_parameterization(
        self,
        sd_start: float = 0,
        sd_end: float = 0,
        return_data: bool = False,
    ) -> _Profile | _ProfileWithSets:
        """Compute the parameterization between the given path velocities at the ends, returning
        ``(sdd_vec, sd_vec, v_vec)``, and the controllable sets ``K`` with ``return_data``. ``v_vec`` is None, and so
        are ``sdd_vec`` and ``sd_vec`` on failure."""
        self._set_boundary_velocities(sd_start, sd_end)
        pd = self._problem_data
        pd._update(self._vegam.compute_parameterization())
        if return_data:
            assert pd.K is not None
            return pd.sdd_vec, pd.sd_vec, None, pd.K
        return pd.sdd_vec, pd.sd_vec, None

    def compute_trajectory(self, sd_start: float = 0, sd_end: float = 0) -> Parameterizer | ParametrizeSpline | None:
        """Compute the trajectory between the given path velocities at the ends, or return None
        on failure."""
        self._set_boundary_velocities(sd_start, sd_end)
        data = self._vegam.compute_parameterization()
        pd = self._problem_data
        pd._update(data)
        if data.status != ReturnCode.OK:
            logger.warning("Failed to parameterize path. Return code: %s", pd.return_code)
            return None
        if data.stationary:
            return self._vegam.core.make_parameterizer()
        assert pd.sd_vec is not None and pd.gridpoints is not None
        if self._vegam.options.output == OutputType.QuinticSpline:
            native = self._vegam.core.make_parameterizer()
            assert isinstance(native, _QuinticSpline)
            return QuinticSpline(self._vegam.path, pd.gridpoints, pd.sd_vec, native.path_accelerations)
        output = ParametrizeSpline if self._toppra_spline else ParametrizeConstAccel
        return output(self._vegam.path, pd.gridpoints, pd.sd_vec)


class TOPPRA(ParameterizationAlgorithm):
    """Time-optimal parameterization. The compatibility argument ``solver_wrapper`` is ignored."""

    def __init__(
        self,
        constraint_list: Sequence[LinearConstraint],
        path: GeometricPath,
        gridpoints: ArrayLike | None = None,
        solver_wrapper: str | None = None,
        parametrizer: str | None = None,
        **kwargs: Any,
    ) -> None:
        if solver_wrapper is not None:
            logger.info("vegam ignores solver_wrapper=%s", solver_wrapper)
        super().__init__(constraint_list, path, gridpoints=gridpoints, parametrizer=parametrizer, **kwargs)


class TOPPRAsd(TOPPRA):
    """Path parameterization of a desired duration (toppra's ``TOPPRAsd``)."""

    def set_desired_duration(self, desired_duration: float) -> None:
        """Set the duration of the parameterization, at least the time-optimal one."""
        if not (math.isfinite(desired_duration) and desired_duration > 0):
            raise ValueError("Desired duration must be finite and positive.")
        self._duration = float(desired_duration)
        options = self._vegam.options
        options.duration = self._duration
        self._rebuild(options, (0.0, 0.0))

    def _set_boundary_velocities(self, sd_start: float, sd_end: float) -> None:
        _check_boundary_velocities(sd_start, sd_end)
        if sd_start != 0 or sd_end != 0:
            raise NotImplementedError("vegam stretches motions to a duration only between ends at rest.")
        super()._set_boundary_velocities(sd_start, sd_end)

    @overload
    def compute_parameterization(
        self, sd_start: float = 0, sd_end: float = 0, return_data: Literal[False] = False, atol: float = 1e-5
    ) -> _Profile: ...
    @overload
    def compute_parameterization(
        self, sd_start: float, sd_end: float, return_data: Literal[True], atol: float = 1e-5
    ) -> _ProfileWithSets: ...
    @overload
    def compute_parameterization(
        self, sd_start: float = 0, sd_end: float = 0, *, return_data: Literal[True], atol: float = 1e-5
    ) -> _ProfileWithSets: ...
    @overload
    def compute_parameterization(
        self, sd_start: float = 0, sd_end: float = 0, return_data: bool = False, atol: float = 1e-5
    ) -> _Profile | _ProfileWithSets: ...
    def compute_parameterization(
        self,
        sd_start: float = 0,
        sd_end: float = 0,
        return_data: bool = False,
        atol: float = 1e-5,
    ) -> _Profile | _ProfileWithSets:
        """See :meth:`ParameterizationAlgorithm.compute_parameterization`; ``atol`` is ignored."""
        if self._duration is None:
            raise ValueError("Call set_desired_duration before compute_parameterization.")
        return super().compute_parameterization(sd_start, sd_end, return_data)

    def compute_trajectory(self, sd_start: float = 0, sd_end: float = 0) -> Parameterizer | ParametrizeSpline | None:
        """See :meth:`ParameterizationAlgorithm.compute_trajectory`."""
        if self._duration is None:
            raise ValueError("Call set_desired_duration before compute_trajectory.")
        return super().compute_trajectory(sd_start, sd_end)
