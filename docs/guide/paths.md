# Paths and timing

Choose how to represent your robot's geometric path $q(s)$, handle corners or
duplicate waypoints, align durations to a controller clock, and control the
solver discretization grid.

For an intuitive overview of paths vs. trajectories, see
[Core concepts](../concepts.md#path-vs-trajectory).

## Which path should I use?

| Scenario | Recommended choice | Python / C++ |
|---|---|---|
| Smooth free-space curve through waypoints | Cubic spline | {py:class}`vegam.SplineInterpolator` / `PiecewisePolyPath::cubicSpline` |
| Straight segments (pick-and-place, RRT/PRM) without stopping or spline overshoot | Corner-blended polyline | {py:class}`vegam.BlendedPath` / `PiecewisePolyPath::blendedWaypoints` |
| Existing path with sharp kinks or jerky curvature | Bounded-deviation smoothing | {py:func}`vegam.smooth_path` / `vegam::smoothPath` |
| Custom polynomials or explicit waypoint tangents | Piecewise polynomial / Hermite spline | {py:class}`vegam.PiecewisePolyPath` / `PiecewisePolyPath::cubicHermiteSpline` |
| Analytic or IK-mapped curve | Custom subclass | {py:class}`vegam.GeometricPath` / `vegam::GeometricPath` |
| Free inter-waypoint geometry (joint limits only) | Zuegig waypoint planner | `planWaypoints` / `plan_waypoints` ([details](zuegig.md)) |

:::{note}
**Smoothness requirements:** `TOPPRA` requires continuous first derivatives
$q'(s)$ ($C^1$), and `TOPPRA3` with third-order constraints requires continuous
second derivatives $q''(s)$ ($C^2$). Kinks imply infinite acceleration or jerk.
vegam checks this automatically for `PiecewisePolyPath` inputs; round corners
with `smooth_path` or `BlendedPath` first.
:::

Built-in polynomial paths clamp to their endpoint configurations outside
`path_interval` and return zero derivatives there. `Parameterizer` outputs
behave identically outside `[0, duration]`.

## Waypoint splines and boundary conditions

{py:class}`vegam.SplineInterpolator` (C++: `PiecewisePolyPath::cubicSpline`)
fits a $C^2$ cubic spline through your waypoints. In almost all cases, omit
`path_positions`: vegam spaces the positions automatically by the distance
between waypoints (normalized chord length on `[0, 1]`), and
`path.waypoint_positions` returns them if you need them later.

Use `bc_type="clamped"` for rest-to-rest moves that should start and finish
with zero tangent $q'(s) = 0$:

```python
path = vegam.SplineInterpolator(waypoints, bc_type="clamped")
waypoint_s = path.waypoint_positions  # path positions s of each input waypoint
```

A cubic spline can overshoot its waypoints, so a path through valid waypoints
(such as an OMPL path) can still leave the joint limits. Call `path.bounds()`
(C++: `PiecewisePolyPath::bounds()`) to get the exact per-joint `(lower, upper)`
range over any `PiecewisePolyPath`, and fall back to `BlendedPath` when needed:

```python
path = vegam.SplineInterpolator(waypoints)
lo, hi = path.bounds()
if np.any(lo < q_min) or np.any(hi > q_max):
    path = vegam.BlendedPath(waypoints, tolerance=0.05, lower_bound=q_min, upper_bound=q_max)
```

`bounds()` evaluates the exact polynomial extrema of every segment (no sampling)
and never modifies the path. It does not check collisions: a planner that checked
the straight segments between waypoints has not checked the spline.

For explicit tangents at every waypoint, use `PiecewisePolyPath.cubic_hermite_spline`
(C++: `PiecewisePolyPath::cubicHermiteSpline`).

## Corner blending with `BlendedPath`

`BlendedPath` keeps straight-line segments between waypoints and inserts a
symmetric $C^2$ polynomial blend at each interior corner bounded by a per-joint
`tolerance`. Unlike a cubic spline, it never overshoots past your waypoints,
and unlike separate point-to-point moves, the arm keeps moving through corners.

<div class="vviz" data-viz="blend"></div>

Every blend lies inside the convex hull of its corner and endpoints, so valid
waypoints automatically preserve joint position limits along the entire path
(optionally verified via `lower_bound` and `upper_bound`). Interior collinear
waypoints within `collinear_tolerance` (default `1e-6`) are pruned, and
consecutive waypoints within `duplicate_tolerance` (default `1e-6` of total
path length, capped by the minimum blend tolerance; `0` falls back to `1e-12`)
are collapsed. Recover
arrival times at the original waypoints / blend centers with
`time_at_path_position`:

```python
path = vegam.BlendedPath(waypoints, tolerance=0.01)
result = vegam.plan(path, constraints)
assert result.ok, result.data.message
waypoint_times = result.trajectory.time_at_path_position(path.waypoint_positions)
```

For the degree 4–6 blend math, see
[Blended paths and path smoothing](../design.md#blended-paths-and-path-smoothing).

## Path smoothing with `smooth_path`

When you already have a path—perhaps a noisy or piecewise-linear curve from a
planner—call `smooth_path` (C++: `smoothPath`) to relax it inside a per-joint
deviation tube before timing. Smoothing minimizes discrete curvature $\|q''\|^2$
while holding endpoint positions and tangents fixed:

```python
smoothed_path = vegam.smooth_path(path, 0.05)
result = vegam.plan(smoothed_path, constraints)
```

Pass `samples` (for example, the gridpoints you plan on) to control where the
tube is enforced, and `PathSmoothingOptions` for joint position bounds.

:::{important}
Both `BlendedPath` and `smooth_path` bound **joint-space** deviation at the
same path position $s$; Cartesian end-effector deviation requires a separate
kinematic check.

- `BlendedPath` requires strictly positive `tolerance` (`inf` limits blends by
  adjacent segment lengths alone).
- `smooth_path` requires finite, non-negative tolerances (`0` holds that joint
  exact).
:::

## Removing duplicate waypoints

Repeated or near-duplicate waypoints at distinct path positions cause cubic
splines to overshoot or oscillate between identical poses. Filter them with
{py:func}`vegam.remove_duplicate_waypoints` (C++:
`vegam::removeDuplicateWaypoints`) using a scalar or per-joint tolerance. Each
consecutive run collapses to its first waypoint, except the final run, which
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
total path length, and `BlendedPath` merges waypoints within
`duplicate_tolerance` (default `1e-6` of total path length, capped by the
minimum blend tolerance; `0` keeps the `1e-12` floor).

## Fixed duration and controller cycle time

By default, vegam computes the shortest feasible duration on the active grid.
Two options adjust the final timing:

- **`duration=T`**: uniformly stretches time to $T$ seconds. If $T$ is shorter
  than the achieved minimum duration, planning fails with `ERR_TARGET_DURATION`
  and reports the minimum in `result.data.minimum_duration`.
- **`cycle_time=dt`**: rounds duration up to an integer multiple of `dt`
  seconds. When both `duration` and `cycle_time` are set, `duration` is
  checked first and then rounded up (e.g., `duration=2.001` with
  `cycle_time=0.004` yields `2.004 s` if feasible).

When limit enforcement is enabled, stretched trajectories are re-verified;
constraints that forbid slow motion (such as positive lower velocity bounds)
can fail with `ERR_LIMITS_NOT_SATISFIED`. Both options need a motion from rest to
rest, not one with a [moving start or end](end-states.md).

```python
# Fixed 4.0 s duration:
res = vegam.plan(path, constraints, options=vegam.fast_plan_options(duration=4.0))

# Quantize to a 250 Hz controller clock and sample every 4 ms:
result = vegam.plan(path, constraints, options=vegam.fast_plan_options(cycle_time=0.004))
assert result.ok, result.data.message
times, q, qd, qdd, qddd = result.trajectory.sample_at_cycle(0.004)
```

To evaluate derivatives at the exact terminal time, call
`traj.eval_derivatives(traj.duration)` directly; floating-point rounding on
fixed-step grids can place a tick slightly past `duration`, where evaluation
returns the terminal configuration with zero derivatives.

## Discretization gridpoints

Omit `gridpoints` and `intervals` to use automatic geometry-aware gridpoint
proposal. Short blends require local resolution that coarse uniform grids can
miss, causing unnecessary enforcement slowdowns.

To specify an initial grid explicitly, pass `intervals=N` (uniform spacing) or
`gridpoints=...` (strictly increasing array spanning `path_interval`, or the part
of it between the positions of a [start and end state](end-states.md)). Adaptive
refinement may insert additional gridpoints, and `TOPPRA3` snaps interior
gridpoints within `0.2` of an interval onto nearby `PiecewisePolyPath`
breakpoints to avoid sliver intervals. Inspect `result.data.gridpoints` for the
grid actually used. The automatic grid also has a gridpoint at each step of
path-varying limits. A grid that you pass in does not get them, so include the
steps in `gridpoints` to plan faster. Zones of path-varying limits narrower than
`0.5%` of the path can be missed on any grid; see
[Limit enforcement](limit-enforcement.md#path-varying-limits).

For how the automatic grid is built, see
[Gridpoint selection](../design.md#gridpoint-selection).

## Custom and stationary paths

Subclass {py:class}`vegam.GeometricPath` and implement
`__call__(self, path_positions, order=0)` (handling both scalar and 1D array
inputs) plus the `path_interval` property. The output dimension `d` is
`config_size` for `order=0` and `dof` for `order >= 1`:

| Input `path_positions` | Return shape | Also accepted when `d = 1` |
|---|---|---|
| Scalar | `(d,)` | Scalar |
| 1D array of length `n` | `(n, d)` | `(n,)` |

If a custom path is stationary ($q(s) \equiv q_0$), set `is_constant = True` in
Python (or override `isConstant()` in C++). The planner checks rest feasibility
and returns a `Stationary` trajectory of the requested duration (default `0`).
A non-constant path whose tangent happens to vanish at every gridpoint is not
inferred as stationary; refine the grid to sample the motion instead.

## Next steps

With your path defined, explore all supported limits—from joint jerk and
motor torque to Cartesian tool bounds and custom constraints—in
[Constraints](constraints.md).
