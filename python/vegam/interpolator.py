"""Geometric paths."""

from collections.abc import Sequence
from typing import Literal, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._vegam import (
    BlendedWaypointsOptions,
    BoundaryCond,
    GeometricPath,
    PiecewisePolyPath,
    _init_blended_path,
    _init_cubic_spline,
)
from ._vegam import (
    unique_waypoint_indices as _unique_waypoint_indices,
)

__all__ = [
    "BlendedPath",
    "BlendedWaypointsOptions",
    "BoundaryCond",
    "GeometricPath",
    "PiecewisePolyPath",
    "SplineInterpolator",
    "remove_duplicate_waypoints",
]

BoundaryCondName = Literal["not-a-knot", "clamped", "natural"]
BoundaryCondSpec = BoundaryCondName | BoundaryCond | tuple[int, ArrayLike]
BoundaryCondInput = BoundaryCondSpec | tuple[BoundaryCondSpec, BoundaryCondSpec]


def _restore_polynomial(cls, coefficients, breakpoints, waypoint_positions):
    obj = cls.__new__(cls)
    PiecewisePolyPath.__init__(obj, coefficients, breakpoints, waypoint_positions)
    return obj


def _boundary_condition(bc: BoundaryCondSpec) -> BoundaryCond:
    if isinstance(bc, BoundaryCond):
        return bc
    if isinstance(bc, str):
        return BoundaryCond(bc)
    if isinstance(bc, (tuple, list)) and len(bc) == 2:
        order, values = bc
        return BoundaryCond(int(order), np.asarray(values, dtype=float))
    raise ValueError(f"Invalid boundary condition {bc!r}.")


def remove_duplicate_waypoints(
    waypoints: ArrayLike,
    tolerance: float | Sequence[float] | ArrayLike = 0.0,
    *,
    return_indices: bool = False,
) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.intp]]:
    """Remove consecutive duplicate and near-duplicate waypoints before path construction.

    A waypoint duplicates the start of its run when every joint lies within
    ``tolerance`` (scalar or per-joint; ``0`` removes exact repeats only). Each
    run collapses to its first waypoint, except the final run which keeps the
    last waypoint to preserve the goal configuration.

    Returns the retained waypoints (shape ``(m, dof)``, or ``(m,)`` for 1D
    input). With ``return_indices=True``, also returns their indices in
    ``waypoints`` to keep explicit ``path_positions`` aligned::

        kept, idx = vegam.remove_duplicate_waypoints(waypoints, 1e-6, return_indices=True)
        if len(kept) == 1:
            path = vegam.SplineInterpolator([kept[0], kept[0]])  # stationary hold
        else:
            path = vegam.SplineInterpolator(kept, path_positions[idx])
    """
    wp = np.asarray(waypoints, dtype=float)
    wp2 = wp.reshape(-1, 1) if wp.ndim == 1 else wp
    if wp2.ndim != 2:
        raise ValueError(f"waypoints must have shape (n, dof) or (n,), got {wp.shape}.")
    tol = np.atleast_1d(np.asarray(tolerance, dtype=float))
    indices = np.asarray(_unique_waypoint_indices(wp2, tol), dtype=np.intp)
    kept = wp[indices]
    return (kept, indices) if return_indices else kept


class SplineInterpolator(PiecewisePolyPath):
    """C2 cubic spline interpolating ``waypoints``.

    In almost all cases, omit ``path_positions``: vegam spaces the positions by
    the distance between waypoints (normalized chord length on ``[0, 1]``, with
    consecutive waypoints within 1e-6 of total path length sharing a position),
    and :attr:`waypoint_positions` returns them if needed later. Pass strictly
    increasing ``path_positions`` explicitly only when custom knot spacing is
    required. Filter repeated waypoints beforehand with
    :func:`remove_duplicate_waypoints`.
    """

    def __init__(
        self,
        waypoints: ArrayLike,
        path_positions: ArrayLike | None = None,
        bc_type: BoundaryCondInput = "not-a-knot",
    ) -> None:
        wp = np.asarray(waypoints, dtype=float)
        if wp.ndim == 1:
            wp = wp.reshape(-1, 1)
        ss = None if path_positions is None else np.asarray(path_positions, dtype=float)
        if wp.ndim != 2 or wp.shape[0] < 2 or wp.shape[1] == 0:
            raise ValueError(f"waypoints must have shape (n, dof) or (n,) with n >= 2, got {wp.shape}.")
        if ss is not None and ss.shape != (len(wp),):
            raise ValueError(
                f"SplineInterpolator(waypoints, path_positions) expects path_positions shape ({len(wp)},), "
                f"got {ss.shape}. Pass the waypoints first."
            )
        if isinstance(bc_type, (str, BoundaryCond)) or (
            isinstance(bc_type, (tuple, list)) and len(bc_type) == 2 and isinstance(bc_type[0], (int, np.integer))
        ):
            bc = _boundary_condition(cast(BoundaryCondSpec, bc_type))
            bcs = (bc, bc)
        elif isinstance(bc_type, (tuple, list)) and len(bc_type) == 2:
            pair = cast(tuple[BoundaryCondSpec, BoundaryCondSpec], bc_type)
            bcs = (_boundary_condition(pair[0]), _boundary_condition(pair[1]))
        else:
            raise ValueError(f"bc_type must be a string, BoundaryCond, or 2-tuple, got {bc_type!r}.")
        _init_cubic_spline(self, wp, ss, bcs[0], bcs[1])
        self._waypoints: NDArray[np.float64] = wp

    @property
    def waypoints(self) -> NDArray[np.float64]:
        """Input waypoints array of shape ``(n, dof)``."""
        return self._waypoints

    def __repr__(self) -> str:
        lo, hi = self.path_interval
        return f"SplineInterpolator(dof={self.dof}, waypoints={len(self._waypoints)}, interval=[{lo:g}, {hi:g}])"


class BlendedPath(PiecewisePolyPath):
    """Linear segments through ``waypoints`` with C2 corner blends bounded by per-joint ``tolerance``.

    ``tolerance`` must be strictly positive (scalar or length ``dof``; ``inf``
    limits blends by adjacent segment lengths only). Interior collinear corners
    within ``collinear_tolerance`` (default ``1e-6``) are pruned, and consecutive
    waypoints within ``duplicate_tolerance`` (default ``1e-6`` of total path
    length, capped by the minimum blend tolerance; ``0`` keeps the ``1e-12``
    floor) are collapsed. Pass a :class:`BlendedWaypointsOptions` instance via
    ``options`` instead of the individual tolerance/bound arguments if desired.
    """

    def __init__(
        self,
        waypoints: ArrayLike,
        tolerance: float | Sequence[float] | ArrayLike,
        lower_bound: ArrayLike | None = None,
        upper_bound: ArrayLike | None = None,
        collinear_tolerance: float | None = None,
        duplicate_tolerance: float | None = None,
        *,
        options: BlendedWaypointsOptions | None = None,
    ) -> None:
        wp = np.asarray(waypoints, dtype=float)
        if wp.ndim == 1:
            wp = wp.reshape(-1, 1)
        tol = np.atleast_1d(np.asarray(tolerance, dtype=float))
        if options is not None:
            if not isinstance(options, BlendedWaypointsOptions):
                raise TypeError(f"options must be a BlendedWaypointsOptions instance, got {type(options).__name__}")
            if (
                lower_bound is not None
                or upper_bound is not None
                or collinear_tolerance is not None
                or duplicate_tolerance is not None
            ):
                raise ValueError(
                    "Pass either options or individual lower_bound/upper_bound/"
                    "collinear_tolerance/duplicate_tolerance arguments, not both."
                )
            opts = options
        else:
            opts = BlendedWaypointsOptions(
                lower_bound=None if lower_bound is None else np.atleast_1d(np.asarray(lower_bound, dtype=float)),
                upper_bound=None if upper_bound is None else np.atleast_1d(np.asarray(upper_bound, dtype=float)),
                collinear_tolerance=1e-6 if collinear_tolerance is None else float(collinear_tolerance),
                duplicate_tolerance=1e-6 if duplicate_tolerance is None else float(duplicate_tolerance),
            )
        _init_blended_path(self, wp, tol, opts)
        self._waypoints: NDArray[np.float64] = wp
        self._tolerance: NDArray[np.float64] = tol

    @property
    def waypoints(self) -> NDArray[np.float64]:
        """Input waypoints array of shape ``(n, dof)``."""
        return self._waypoints

    @property
    def tolerance(self) -> NDArray[np.float64]:
        """Corner-blending tolerance array passed at construction."""
        return self._tolerance

    def __repr__(self) -> str:
        return f"BlendedPath(dof={self.dof}, waypoints={len(self._waypoints)}, length={self.length:g})"
