# Paths and timing

vegam takes a geometric path $q(s)$ in joint space and computes a rest-to-rest
time parameterization $s(t)$, with optional corner blending, bounded-deviation
smoothing, fixed duration, and controller cycle quantization.

## Path representations

| Python | C++ | Description |
|---|---|---|
| {py:class}`vegam.SplineInterpolator` | `PiecewisePolyPath::cubicSpline` | $C^2$ cubic spline interpolating waypoints (optional `path_positions`, normalized chord-length default) |
| {py:class}`vegam.BlendedPath` | `PiecewisePolyPath::blendedWaypoints` | Linear segments with $C^2$ corner blends within a per-joint tolerance |
| {py:class}`vegam.PiecewisePolyPath` | `PiecewisePolyPath` | General piecewise polynomial (`cubic_hermite_spline`, `segment`, raw coefficients) |
| {py:class}`vegam.GeometricPath` | `GeometricPath` | Abstract base class for analytic or procedural paths |

Use `SplineInterpolator` for smooth waypoint interpolation, `BlendedPath` for
polylines (e.g., RRT/PRM outputs or pick-and-place moves where spline overshoot
is unacceptable), `PiecewisePolyPath` for custom polynomials or Hermite splines,
and `GeometricPath` for analytic or IK-mapped curves.

:::{note}
`TOPPRA` requires continuous $q'(s)$ ($C^1$), and `TOPPRA3` with third-order
constraints requires continuous $q''(s)$ ($C^2$); derivative discontinuities at
breakpoints imply infinite acceleration or jerk. vegam checks this automatically
for `PiecewisePolyPath` inputs; round corners with `smooth_path` first.
:::

Built-in polynomial paths clamp to their endpoint configurations outside
`path_interval` and return zero derivatives there. `Parameterizer` outputs behave
identically outside `[0, duration]`.

## Custom paths

Subclass `GeometricPath` and implement `__call__(self, path_positions, order=0)`
(handling both scalar and 1D array inputs) and the `path_interval` property.
The output dimension `d` is `config_size` for `order=0` and `dof` for
`order >= 1`:

| Input `path_positions` | Return shape | Also accepted when `d = 1` |
|---|---|---|
| Scalar | `(d,)` | Scalar |
| 1D array of length `n` | `(n, d)` | `(n,)` |

If a custom path is stationary ($q(s) \equiv q_0$), set `is_constant = True` in
Python (or override `isConstant()` in C++). The planner checks rest feasibility
and returns a `Stationary` trajectory of the requested duration (default `0`).
A non-constant path whose tangent happens to vanish at every gridpoint is not
inferred as stationary; refine the grid to sample the motion instead.

## Duplicate waypoints

Repeated or near-duplicate waypoints at distinct path positions cause cubic
splines to overshoot or oscillate between identical poses. Filter them with
{py:func}`vegam.remove_duplicate_waypoints` (C++:
`vegam::removeDuplicateWaypoints`) using a scalar or per-joint tolerance. Each
consecutive run collapses to its first waypoint, except the final run which
keeps the last waypoint to preserve the goal configuration. Pass
`return_indices=True` to keep explicit `path_positions` aligned:

```python
kept, idx = vegam.remove_duplicate_waypoints(waypoints, 1e-6, return_indices=True)
if len(kept) == 1:
    path = vegam.SplineInterpolator([kept[0], kept[0]])  # stationary hold
else:
    path = vegam.SplineInterpolator(kept, path_positions[idx])
```

Path constructors retain all provided waypoints except for numerically
degenerate spacings: `SplineInterpolator(waypoints)` (chord-length default)
assigns a shared position to consecutive waypoints closer than $10^{-6}$ of
total path length, and `BlendedPath` merges waypoints within $10^{-12}$ of
total path length.

## Corner blending with `BlendedPath`

`BlendedPath` preserves straight-line segments between waypoints and inserts a
symmetric $C^2$ polynomial blend at each interior corner bounded by a per-joint
`tolerance`, avoiding full stops at corners without spline overshoot.

<div class="vviz" data-viz="blend"></div>

Each blend lies inside the convex hull of its corner and endpoints, preserving
joint position limits automatically (optionally verified via `lower_bound` and
`upper_bound`). Interior collinear waypoints within `collinear_tolerance`
(default `1e-6`) are pruned. Query arrival times at original waypoints / blend
centers via `time_at_path_position`:

```python
path = vegam.BlendedPath(waypoints, tolerance=0.01)
result = vegam.plan(path, constraints)
assert result.ok, result.data.message
waypoint_times = result.trajectory.time_at_path_position(path.waypoint_positions)
```

## Path smoothing with `smooth_path`

Smooth an existing path with `smooth_path` (C++: `smoothPath`) and plan on the
result. Smoothing minimizes discrete curvature $\|q''\|^2$ within the per-joint
deviation tube while preserving endpoint configurations and tangents. Pass
`samples` (for example the gridpoints you plan on) to choose where the tube is
enforced, and `PathSmoothingOptions` for position bounds:

```python
smoothed_path = vegam.smooth_path(path, 0.05)
result = vegam.plan(smoothed_path, constraints)
```

:::{important}
Both `BlendedPath` and `smooth_path` bound joint-space deviation at the same
path position $s$; Cartesian end-effector deviation requires a separate
kinematic check.

- `BlendedPath` requires strictly positive `tolerance` (`inf` limits blends by
  adjacent segment lengths alone).
- `smooth_path` requires finite, non-negative tolerances
  (`0` holds that joint exact).
:::

## Fixed duration and controller cycle time

The solver first computes the minimum-time parameterization on the active grid.
Two options adjust final duration:

- `duration=T`: uniformly scales time to $T$ seconds. If $T$ is shorter than
  the computed minimum duration, planning fails with `ERR_TARGET_DURATION` and
  reports the achieved minimum in `result.data.minimum_duration`.
- `cycle_time=dt`: rounds duration up to an integer multiple of `dt` seconds.
  When both `duration` and `cycle_time` are set, `duration` is checked first
  and then rounded up (e.g., `duration=2.001` with `cycle_time=0.004` yields
  `2.004 s` if feasible).

When limit enforcement is enabled, stretched trajectories are re-verified;
constraints that forbid slow motion (such as positive lower velocity bounds)
can fail with `ERR_LIMITS_NOT_SATISFIED`.

```python
# Fixed 4.0 s duration:
res = vegam.plan(path, constraints, duration=4.0)

# Quantize to a 250 Hz controller clock and sample every 4 ms:
result = vegam.plan(path, constraints, cycle_time=0.004)
assert result.ok, result.data.message
times, q, qd, qdd, qddd = result.trajectory.sample_at_cycle(0.004)
```

To evaluate derivatives at the exact terminal time, call
`traj.eval_derivatives(traj.duration)` directly; floating-point rounding on
fixed-step grids can place a tick past `duration`, where evaluation returns the
terminal configuration with zero derivatives.

## Discretization gridpoints

Omit `gridpoints` and `intervals` to use automatic geometry-aware gridpoint
proposal. Short blends require local resolution that coarse uniform grids can
miss, causing unnecessary enforcement slowdowns.

To specify an initial grid explicitly, pass `intervals=N` (uniform spacing) or
`gridpoints=...` (strictly increasing array spanning `path_interval`). Adaptive
refinement may insert additional gridpoints, and `TOPPRA3` snaps interior
gridpoints within `0.2` of an interval onto nearby `PiecewisePolyPath`
breakpoints to avoid sliver intervals. Inspect `result.data.gridpoints` for the
grid actually used. Even dense grids can miss narrow path-varying limit zones
between samples; see
[Limit enforcement](limit-enforcement.md#path-varying-limits).

For benchmarks of grid strategies, see
[Gridpoint selection](../design.md#gridpoint-selection).
