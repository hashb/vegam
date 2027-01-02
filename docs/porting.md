# Porting from toppra

Port [toppra](https://github.com/hungpham2511/toppra) scripts in two steps. The compatibility layer
runs them with changed imports. The native API adds third-order and Cartesian tool constraints, and
limit enforcement by default.

Not sure whether to switch? See [Which tool should I use?](choosing-a-tool.md)

(step-1-drop-in-compatibility-vegamcompattoppra)=

## Step 1: Compatibility layer

```python
import vegam.compat.toppra as ta
import vegam.compat.toppra.algorithm as algo
import vegam.compat.toppra.constraint as constraint
```

Class names, argument order, and method signatures match toppra. Differences:

- `TOPPRAsd` requires `sd_start = sd_end = 0`. The other algorithms support moving ends.
- `solver_wrapper` is ignored. The discretization is fixed to toppra's interpolation scheme.
- `TOPPRAsd` reaches the desired duration by uniform time scaling of the time-optimal solution.
- `PolynomialPath`, `solverwrapper`, and the OpenRAVE helpers are not provided.

### Enable limit enforcement

The defaults reproduce toppra 0.6, which enforces constraints only at gridpoints. To verify the
output between gridpoints:

```python
instance = algo.TOPPRA(
    [pc_vel, pc_acc],
    path,
    parametrizer="QuinticSpline",
    limit_enforcement=True,
    grid_selection="vegam",
)
```

| Argument | Default (toppra 0.6) | Effect of the value above |
|---|---|---|
| `limit_enforcement` | `False` | Samples the output trajectory and corrects violations |
| `parametrizer` | `"ParametrizeSpline"` | Path-exact output, as with `"ParametrizeConstAccel"` |
| `grid_selection` | `"toppra"`: fixed grid, error threshold `1e-3`, at least 100 points | Includes path breakpoints, error threshold `1e-4`, adaptive refinement |

:::{warning}
`ParametrizeSpline`, the default, fits a cubic spline to the timed gridpoints, and this spline can
violate joint limits in between. `limit_enforcement` then checks the underlying `ConstAccel` profile,
not the fitted spline. Use one of the path-exact parameterizers for verified output.
:::

## Step 2: Native API

- **One-call planning.** `vegam.plan(path, constraints)` selects the solver by constraint order
  and supports `duration` and `cycle_time` via `options`. It returns status codes instead of raising
  exceptions.
- **Argument order.** The path comes before the constraints, and `SplineInterpolator` takes
  `waypoints` before the optional `path_positions`, which default to normalized chord length.
- **Constraint names and bounds.** Names drop the `Constraint` suffix. Shape `(dof,)` sets symmetric
  bounds, and `(dof, 2)` sets `[lower, upper]`.
- **States instead of velocities.** `compute_trajectory()` and
  `compute_parameterization() -> ParameterizationData` take no arguments. Pass
  `start=vegam.PathState(velocity=sd_start)` and `end=...` to `vegam.plan()` or to the algorithm
  constructor. See [Moving start and end states](guide/end-states.md).
- **Spelling.** The native API uses `parameterization`, as in `compute_parameterization()`.
- **Limit enforcement and automatic gridpoints** are on by default. To reproduce toppra's raw grid
  solution:

  ```python
  options = vegam.PlanOptions(
      gridpoints=vegam.compat.toppra.algorithm.toppra_gridpoints(path),
      enforcement=vegam.LimitEnforcementOptions(enabled=False, grid_refinements=0),
  )
  ```

For custom constraints, see
[Custom constraints](guide/constraints.md#custom-constraints).

## Name mapping

| toppra (Python) | vegam (Python) | vegam (C++) |
|---|---|---|
| `SplineInterpolator(ss, wp, bc_type)` | `vegam.SplineInterpolator(waypoints, path_positions=None, bc_type=...)` | `PiecewisePolyPath::cubicSpline` |
| `path.ss_waypoints` | `path.waypoint_positions` | `PiecewisePolyPath::waypointPositions` |
| (none) | `vegam.BlendedPath(waypoints, tolerance)` | `PiecewisePolyPath::blendedWaypoints` |
| `AbstractGeometricPath` | `vegam.GeometricPath` | `GeometricPath` |
| `JointVelocityConstraint`, `JointAccelerationConstraint` | `constraint.JointVelocity`, `constraint.JointAcceleration` | `constraint::JointVelocity`, `constraint::JointAcceleration` |
| `JointTorqueConstraint(inv_dyn, lim, fs)` | `constraint.JointTorque(inv_dyn, lim)` (no friction term: reduce `lim` instead) | `constraint::JointTorque` |
| (none) | `constraint.JointJerk`, `constraint.JointTorqueRate` | `constraint::JointJerk`, `constraint::JointTorqueRate` |
| (none) | `constraint.Tool{Velocity,Acceleration,Jerk}[Norm]` | `constraint::Tool{Velocity,Acceleration,Jerk}[Norm]` |
| `algorithm.TOPPRA(cs, path, ...)` | `vegam.plan(path, cs)`, `algorithm.TOPPRA(path, cs)`, `algorithm.TOPPRA3(path, cs)` | `vegam::plan`, `algorithm::TOPPRA`, `algorithm::TOPPRA3` |
| `compute_parameterization(...)` | `compute_parameterization()` -> `ParameterizationData` | `computePathParameterization` + `parameterizationData` |
| `ParametrizeConstAccel`, `ParametrizeSpline` (cubic) | `parameterizer.ConstAccel`, `QuinticSpline`, `Stationary` | `parameterizer::{ConstAccel,QuinticSpline,Stationary}` |

## Side-by-side example

This script runs one path through the compatibility layer, the native API (second-order and
jerk-limited), and toppra, if installed. Run it with
`python -m examples.port_from_toppra`:

```{literalinclude} ../examples/port_from_toppra.py
:language: python
```
