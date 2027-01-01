# Paths and timing

How to represent the geometric path $q(s)$ and set the duration, and how to control the
discretization.

## Which path should I use?

| Input | Representation | C++ |
|---|---|---|
| Waypoints, smooth curve | {py:class}`vegam.SplineInterpolator` ($C^2$ cubic spline) | `PiecewisePolyPath::cubicSpline` |
| Waypoints, straight segments | {py:class}`vegam.BlendedPath` ($C^2$ corner blends) | `PiecewisePolyPath::blendedWaypoints` |
| Waypoints with tangents | `PiecewisePolyPath.cubic_hermite_spline` | `PiecewisePolyPath::cubicHermiteSpline` |
| Existing path with kinks or high curvature | {py:func}`vegam.smooth_path` | `smoothPath` |
| Polynomial coefficients | {py:class}`vegam.PiecewisePolyPath` | `PiecewisePolyPath` |
| Analytic or IK-based curve | {py:class}`vegam.GeometricPath` [subclass](#custom-paths) | `GeometricPath` |
| Waypoints with free geometry in between, joint limits only | {py:func}`vegam.plan_waypoints` ([guide](zuegig.md)) | `planWaypoints` |

:::{note}
`TOPPRA` requires a $C^1$ path and `TOPPRA3` a $C^2$ path. A discontinuity in $q'$ or $q''$
implies unbounded acceleration or jerk at nonzero path velocity. vegam checks this for
`PiecewisePolyPath` and returns `ERR_INVALID_INPUT`. It does not check custom paths.
:::

(waypoint-splines-and-boundary-conditions)=

## Cubic splines

```python
path = vegam.SplineInterpolator(waypoints, bc_type="clamped")
waypoint_s = path.waypoint_positions  # path position s of each waypoint
```

`bc_type="clamped"` sets $q'(s) = 0$ at both ends, which suits rest-to-rest motion. The
waypoint positions default to normalized chord length on `[0, 1]`. Pass `path_positions` only
if you need a specific parameterization.

A cubic spline can overshoot its waypoints, so a path through valid waypoints (such as an OMPL
path) can still leave the joint limits. Call `path.bounds()` (C++: `PiecewisePolyPath::bounds()`)
to get the exact per-joint `(lower, upper)` range over any `PiecewisePolyPath`, and fall back to
`BlendedPath` when needed:

```python
path = vegam.SplineInterpolator(waypoints)
lo, hi = path.bounds()
if np.any(lo < q_min) or np.any(hi > q_max):
    path = vegam.BlendedPath(waypoints, tolerance=0.05, lower_bound=q_min, upper_bound=q_max)
```

`bounds()` evaluates the exact polynomial extrema of every segment (no sampling) and never
modifies the path. It does not check collisions: a planner that checked the straight segments
between waypoints has not checked the spline.

Outside `path_interval`, polynomial paths hold the end configuration with zero derivatives.

(corner-blending-with-blendedpath)=

## Corner blending

`BlendedPath` keeps the straight segments between waypoints and replaces each interior corner
with a symmetric $C^2$ polynomial blend. `tolerance` bounds the deviation per joint:

```python
path = vegam.BlendedPath(waypoints, tolerance=0.01)
result = vegam.plan(path, constraints)
assert result.ok, result.data.message
waypoint_times = result.trajectory.time_at_path_position(path.waypoint_positions)
```

<div class="vviz" data-viz="blend"></div>

- Each blend lies in the convex hull of its corner and endpoints. If the waypoints satisfy
  the joint position limits, so does the whole path. Pass `lower_bound` and `upper_bound` to
  verify this.
- The path is parameterized by the Euclidean arc length of the polyline in joint space, so
  $s$ is not normalized to `[0, 1]`.
- `tolerance` must be positive. With `inf`, only the lengths of the adjacent segments bound
  the blend.
- Consecutive waypoints within `duplicate_tolerance` are merged, and interior waypoints that
  are collinear within `collinear_tolerance` are removed. Both default to `1e-6`.

[Blended paths and path smoothing](../design.md#blended-paths-and-path-smoothing) describes
the blend polynomials.

(path-smoothing-with-smooth-path)=

## Path smoothing

`smooth_path` minimizes the discrete integral of $\|q''\|^2$ within a per-joint deviation
tube around an existing path, such as the output of a sampling-based planner. Positions and
tangents at the ends are preserved:

```python
smoothed_path = vegam.smooth_path(path, 0.05)
result = vegam.plan(smoothed_path, constraints)
```

A tolerance of `0` holds that joint exact. `samples` sets where the tube is enforced, and
{py:class}`~vegam.PathSmoothingOptions` adds joint position bounds.

:::{important}
Both functions bound the **joint-space** deviation at equal path position. Check Cartesian
deviation with forward kinematics, and check the modified path for collisions again.
:::

## Duplicate waypoints

Near-duplicate waypoints at distinct path positions make a cubic spline oscillate. Filter them
with a scalar or per-joint tolerance:

```python
waypoints = vegam.remove_duplicate_waypoints(waypoints, 1e-6)
```

Each run of duplicates is reduced to its first waypoint, except the last run, which keeps the
goal configuration. With explicit `path_positions`, use the returned indices:

```python
kept, idx = vegam.remove_duplicate_waypoints(waypoints, 1e-6, return_indices=True)
path = vegam.SplineInterpolator(kept, path_positions[idx])
```

If only one waypoint remains, `SplineInterpolator([kept[0], kept[0]])` gives a stationary path.

(fixed-duration-and-controller-cycle-time)=

## Duration and cycle time

By default, the duration is the shortest one that is feasible on the grid.

- **`duration=T`** scales time uniformly to reach $T$ seconds. If $T$ is below the
  time-optimal duration, planning fails with `ERR_TARGET_DURATION`, and
  `result.data.minimum_duration` holds the bound.
- **`cycle_time=dt`** rounds the duration up to an integer multiple of `dt`.

With both, `duration` is applied first. A stretched trajectory is verified again, because
constraints with a positive lower velocity bound can forbid slow motion. Both options require
rest-to-rest motion, not a [moving start or end](end-states.md).

```python
result = vegam.plan(path, constraints, options=vegam.fast_plan_options(cycle_time=0.004))
assert result.ok, result.data.message
times, q, qd, qdd, qddd = result.trajectory.sample_at_cycle(0.004)
```

On a time grid of your own, floating-point rounding can place the last sample slightly past
the end, where all derivatives are zero. Evaluate at `traj.duration` for the terminal values.

(discretization-gridpoints)=

## Gridpoints

Omit `gridpoints` and `intervals` to use the automatic grid, which adapts to the path
geometry. A coarse uniform grid can miss a short blend, and limit enforcement then slows the
trajectory down more than necessary.

To set the initial grid, pass `intervals=N` for uniform spacing, or `gridpoints` as a strictly
increasing array that spans `path_interval` (or the part of it between the positions of a
[start and end state](end-states.md)):

- Adaptive refinement can still insert gridpoints, and `TOPPRA3` snaps gridpoints to nearby
  path breakpoints. `result.data.gridpoints` has the final grid.
- The automatic grid has a gridpoint at each step of a path-varying limit. Include these steps
  in your own grid, or planning takes longer.

See [Gridpoint selection](../design.md#gridpoint-selection) for the algorithm.

(custom-and-stationary-paths)=
(custom-paths)=

## Custom paths

Subclass {py:class}`vegam.GeometricPath` and define the `path_interval` property and
`__call__(self, path_positions, order=0)`, which returns $q$ or its derivative of that
order with respect to $s$:

| `path_positions` | Return shape |
|---|---|
| Scalar | `(d,)` |
| 1D array of length `n` | `(n, d)` |

Here `d` is `config_size` for `order=0` and `dof` for derivatives. For `d = 1`, the last
dimension can be omitted.

For a stationary path $q(s) \equiv q_0$, set `is_constant = True` (C++: override
`isConstant()`). The planner then checks that rest is feasible and returns a `Stationary`
trajectory. It does not infer this from a tangent that vanishes at every gridpoint.
