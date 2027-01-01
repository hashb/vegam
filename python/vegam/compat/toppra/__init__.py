"""toppra's Python API on top of vegam, for porting code written against toppra.

Import it in place of toppra::

    import vegam.compat.toppra as ta
    import vegam.compat.toppra.algorithm as algo
    import vegam.compat.toppra.constraint as constraint

The defaults follow toppra 0.6 with a fixed grid, no limit enforcement and
cubic spline output. See :class:`algorithm.ParameterizationAlgorithm` for
vegam's options. Only interpolation discretization is supported. ``TOPPRAsd``
stretches the time-optimal profile uniformly and only between ends at rest.
"""

import logging
from typing import Any, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ... import LogLevel, python_log_handler, set_log_handler
from ..._vegam import _init_toppra_spline
from ...interpolator import BoundaryCondInput, GeometricPath, PiecewisePolyPath
from ...interpolator import SplineInterpolator as _NativeSplineInterpolator
from ...parameterizer import ConstAccel as _ConstAccel
from ...parameterizer import QuinticSpline as _QuinticSpline

AbstractGeometricPath = GeometricPath


class SplineInterpolator(_NativeSplineInterpolator):
    """C2 cubic spline with toppra's ``(ss_waypoints, waypoints)`` argument order."""

    def __init__(
        self,
        ss_waypoints: ArrayLike,
        waypoints: ArrayLike,
        bc_type: BoundaryCondInput = "not-a-knot",
    ) -> None:
        super().__init__(waypoints, ss_waypoints, bc_type=bc_type)

    @property
    def ss_waypoints(self) -> NDArray[np.float64]:
        """Path positions of the waypoints (toppra's name for ``waypoint_positions``)."""
        return self.waypoint_positions

    @property
    def duration(self) -> float:
        return self.length

    def get_duration(self) -> float:
        return self.length

    def get_dof(self) -> int:
        return self.dof


class ParametrizeConstAccel(_ConstAccel):
    """ConstAccel trajectory with toppra's ``path_interval`` alias."""

    @property
    def path_interval(self) -> NDArray[np.float64]:
        return self.time_interval


class _ToppraPath(Protocol):
    """A path with toppra's interface, not derived from GeometricPath."""

    @property
    def dof(self) -> int: ...

    @property
    def path_interval(self) -> ArrayLike: ...

    def __call__(self, path_positions: Any, order: int = 0, /) -> Any: ...


class _CallablePath(GeometricPath):
    """Forward TOPPRA paths and Python overrides of native spline evaluation."""

    def __init__(self, path):
        super().__init__(getattr(path, "config_size", path.dof), path.dof)
        self._path = path

    @property
    def path_interval(self):
        return self._path.path_interval

    def __call__(self, path_positions, order=0):
        return self._path(path_positions, order)


class ParametrizeSpline(SplineInterpolator):
    """Cubic spline through the timed gridpoints with prescribed endpoint velocities."""

    def __init__(self, path: GeometricPath | _ToppraPath, gridpoints: ArrayLike, velocities: ArrayLike) -> None:
        if not isinstance(path, GeometricPath) or (
            # PiecewisePolyPath has no C++ trampoline, so Python __call__ overrides must be wrapped.
            isinstance(path, PiecewisePolyPath) and type(path).__call__ is not GeometricPath.__call__
        ):
            path = _CallablePath(path)
        self._waypoints: NDArray[np.float64] = _init_toppra_spline(self, path, gridpoints, velocities)

    @property
    def time_interval(self) -> NDArray[np.float64]:
        return self.path_interval


class QuinticSpline(_QuinticSpline):
    """vegam's path-following quintic with continuous joint accelerations."""

    @property
    def path_interval(self) -> NDArray[np.float64]:
        return self.time_interval


def setup_logging(level="WARN"):
    """Send vegam diagnostics to the console at a Python logging level."""
    logger = logging.getLogger("vegam")
    logger.setLevel(level)
    if not any(isinstance(handler, logging.StreamHandler) for handler in logger.handlers):
        logger.addHandler(logging.StreamHandler())
    threshold = logger.getEffectiveLevel()
    core_level = (
        LogLevel.Debug
        if threshold <= logging.DEBUG
        else (LogLevel.Info if threshold <= logging.INFO else LogLevel.Warning)
    )
    set_log_handler(python_log_handler, core_level)


from . import algorithm, constraint, interpolator  # noqa: E402

__all__ = [
    "AbstractGeometricPath",
    "ParametrizeConstAccel",
    "ParametrizeSpline",
    "QuinticSpline",
    "SplineInterpolator",
    "algorithm",
    "constraint",
    "interpolator",
    "setup_logging",
]
