# Porting from toppra

Migrate existing Python scripts from
[toppra](https://github.com/hungpham2511/toppra) to vegam in two low-risk
steps: drop in `vegam.compat.toppra` first, then adopt the native API for jerk
and torque-rate limits, Cartesian tool limits, and `vegam.plan`.

Not sure whether to switch? See [Which tool should I use?](choosing-a-tool.md)

## Step 1: Drop-in compatibility (`vegam.compat.toppra`)

Replace
`import toppra as ta` with `import vegam.compat.toppra as ta`:

```python
import vegam.compat.toppra as ta
import vegam.compat.toppra.algorithm as algo
import vegam.compat.toppra.constraint as constraint
```

The compatibility layer preserves toppra's class names, argument order, and
method signatures. Differences from upstream toppra:

- `TOPPRAsd` needs `sd_start = sd_end = 0`; the other algorithms support moving
  ends.
- Discretization always uses toppra's interpolation scheme
  (`discretization_scheme` is accepted for compatibility).
- `solver_wrapper` is ignored (vegam uses its built-in `LP2D` solver).
- `TOPPRAsd` achieves the desired duration by uniformly time-scaling the
  time-optimal parameterization.
- `ta.interpolator.SplineInterpolator` and `ta.setup_logging("INFO")` are
  provided; `PolynomialPath`, OpenRAVE helpers, and `solverwrapper` are not.

### Defaults and overrides

`TOPPRA` and `TOPPRAsd` default to toppra 0.6 behavior. Each setting can be
overridden independently:

| Setting | Default (toppra 0.6) | vegam override |
|---|---|---|
| Gridpoints | Fixed grid, $\ge 100$ points, max segment length `0.05`, error threshold `1e-3` | `grid_selection="vegam"` includes path breakpoints, uses threshold `1e-4`, and enables adaptive refinement |
| Limit enforcement | Disabled | `limit_enforcement=True` enables continuous-output sampling and iterative tightening |
| Output parameterizer | `"ParametrizeSpline"` (cubic spline fitted to timed gridpoints) | `parametrizer="QuinticSpline"` or `"ParametrizeConstAccel"` (path-exact) |

:::{warning}
**`ParametrizeSpline` can exceed joint limits between gridpoints.** When using
cubic spline output, enforcement checks the underlying `ConstAccel` profile
rather than the fitted cubic spline. For verified output, enable
`limit_enforcement=True` with `parametrizer="QuinticSpline"` or
`"ParametrizeConstAccel"`.
:::

```python
instance = algo.TOPPRA(
    [pc_vel, pc_acc],
    path,
    parametrizer="QuinticSpline",
    limit_enforcement=True,
    grid_selection="vegam",
)
```

Passing explicit `gridpoints` overrides automatic grid proposal in both modes.
Passing a `vegam.LimitEnforcementOptions` instance to `limit_enforcement`
controls all enforcement parameters, including `grid_refinements`.

## Step 2: Move to the native API

Key differences from `vegam.compat.toppra`:

- **One-call planner (`vegam.plan`):** selects `TOPPRA` or `TOPPRA3` from
  constraint orders, supports `duration` and `cycle_time`, and reports errors
  as status codes (`result.status`, `result.data.message`), never as
  exceptions. Round sharp corners with `vegam.smooth_path` before planning.
- **Shorter constraint names and 1D symmetric bounds:** omit the `Constraint`
  suffix (`JointVelocity`, `JointAcceleration`, `JointTorque`) and pass shape
  `(dof,)` for symmetric bounds `[-lim, +lim]` (or `(dof, 2)` for asymmetric
  `[lower, upper]`).
- **Path-first argument order:**
  `SplineInterpolator(waypoints, path_positions=None, bc_type=...)` (omit
  `path_positions` in almost all cases so vegam spaces positions by the
  distance between waypoints, and read them back from
  `path.waypoint_positions`),
  `vegam.plan(path, constraints)`, `algorithm.TOPPRA(path, constraints, options)`,
  and `algorithm.TOPPRA3(path, constraints, options)`, where `options` is a
  `vegam.PlanOptions`.
- **States instead of velocities:** `compute_trajectory()` and
  `compute_parameterization() -> ParameterizationData` take no arguments. Pass
  `start=vegam.PathState(velocity=sd_start)` and `end=...` to `vegam.plan` or to
  the constructor of the algorithm; see
  [Moving start and end states](guide/end-states.md). Target duration and cycle time are `PlanOptions`
  fields.
- **Duplicate waypoint filtering:**
  `vegam.remove_duplicate_waypoints(waypoints, tolerance, return_indices=True)`.
- **Automatic gridpoints and limit enforcement:** enabled by default. To match
  toppra's raw grid output with the native API, pass
  `vegam.PlanOptions(gridpoints=vegam.compat.toppra.algorithm.toppra_gridpoints(path), enforcement=vegam.LimitEnforcementOptions(enabled=False, grid_refinements=0))`.
- **Consistent spelling:** native C++ and Python APIs standardize on
  `parameterization` (`compute_parameterization`, `ParameterizationData`);
  diagnostics and messages live on `instance.problem_data`.
- **Custom constraints:** subclass `vegam.constraint.LinearConstraint` and
  implement `compute_inequalities` / `compute_xbound` / `compute_ubound`, or
  `compute_constraint_params(path, gridpoints)` returning `SecondOrderParams`
  or `(a, b, c, F, g, ubound, xbound)`. See
  [Custom constraints](guide/constraints.md#custom-constraints).

## Name mapping

| toppra (Python) | vegam (Python) | vegam (C++) |
|---|---|---|
| `SplineInterpolator(ss, wp, bc_type)` | `vegam.SplineInterpolator(waypoints, path_positions=None, bc_type=...)` | `PiecewisePolyPath::cubicSpline` |
| `path.ss_waypoints` | `path.waypoint_positions` | `PiecewisePolyPath::waypointPositions` |
| — | `vegam.BlendedPath(waypoints, tolerance)` | `PiecewisePolyPath::blendedWaypoints` |
| `AbstractGeometricPath` | `vegam.GeometricPath` | `GeometricPath` |
| `JointVelocityConstraint`, `JointAccelerationConstraint` | `constraint.JointVelocity`, `constraint.JointAcceleration` | `constraint::JointVelocity`, `constraint::JointAcceleration` |
| `JointTorqueConstraint(inv_dyn, lim, fs)` | `constraint.JointTorque(inv_dyn, lim)` *(no friction term: leave headroom in `lim`)* | `constraint::JointTorque` |
| — | `constraint.JointJerk`, `constraint.JointTorqueRate` | `constraint::JointJerk`, `constraint::JointTorqueRate` |
| — | `constraint.Tool{Velocity,Acceleration,Jerk}[Norm]` | `constraint::Tool{Velocity,Acceleration,Jerk}[Norm]` |
| `algorithm.TOPPRA(cs, path, ...)` | `vegam.plan(path, cs)`, `algorithm.TOPPRA(path, cs)`, `algorithm.TOPPRA3(path, cs)` | `vegam::plan`, `algorithm::TOPPRA`, `algorithm::TOPPRA3` |
| `compute_parameterization(...)` | `compute_parameterization()` -> `ParameterizationData` | `computePathParameterization` + `parameterizationData` |
| `ParametrizeConstAccel`, `ParametrizeSpline` (cubic) | `parameterizer.ConstAccel`, `QuinticSpline`, `Stationary` | `parameterizer::{ConstAccel,QuinticSpline,Stationary}` |

## Side-by-side example

This script runs the same path through `vegam.compat.toppra`, the native API
(both second-order and jerk-limited), and—if installed—toppra itself. Run it
from a checkout with `python -m examples.port_from_toppra`:

```{literalinclude} ../examples/port_from_toppra.py
:language: python
```
