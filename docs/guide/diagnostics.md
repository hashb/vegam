# Results, errors, and tuning

Return codes, diagnostics, option presets, and direct use of the solvers.

(what-ok-guarantees)=

## What `OK` means

`OK` means that the solver converged and the output trajectory passed limit enforcement. Every
limit ratio, sampled also between gridpoints, is at most $1 + \text{tolerance}$. The tolerance is
`5e-4` by default and `1e-4` for [strict options](#fast-and-strict-options).

The check is sample-based, which leaves two gaps:

- Peaks narrower than the sample spacing can be missed.
- Path-varying bounds are resolved to 0.25% of the path. See
  [Path-varying limits](limit-enforcement.md#path-varying-limits).

## Errors and how to fix them

`vegam.plan` reports a {py:class}`~vegam.ReturnCode` in `result.status` and the reason in
`result.data.message`. It does not raise exceptions, except for a `KeyboardInterrupt` or
`SystemExit` in a callback.

| Status | Meaning | Remedy |
|---|---|---|
| `OK` | Success, and all enabled checks passed | |
| `ERR_INVALID_INPUT` | Wrong shapes, non-finite values, a path that is not $C^1$ or $C^2$ as required, or unbounded path velocity | Read `message`. Smooth the path or add a velocity constraint. |
| `ERR_FAIL_CONTROLLABLE`, `ERR_FAIL_FORWARD_PASS` | The second-order problem is infeasible | Inspect `failure_position` for static torque above the limit or conflicting constraints. |
| `ERR_FAIL_JERK_REFINEMENT` | No feasible third-order profile was found | Inspect `failure_position`. Check $C^2$ continuity and the jerk and torque-rate bounds. |
| `ERR_LIMITS_NOT_SATISFIED` | The best attempt still violates a constraint | Inspect `limiting_constraint` and `limiting_position`. Smooth sharp corners, relax narrow slow zones, or increase `grid_refinements`. |
| `ERR_TARGET_DURATION` | `duration` is below the time-optimal duration | Use at least `result.data.minimum_duration`. |
| `ERR_FAIL_FEASIBLE` | `plan_waypoints()` did not find a motion, or `compute_feasible_sets()` did not find a feasible set | Relax the joint limits, position bounds, or `max_path_deviation`. |
| `ERR_UNKNOWN` | A user callback raised an exception | Read `message` and fix the callback. |

:::{important}
On any error, `result.trajectory` is `None` (C++: `nullptr`). With
`ERR_LIMITS_NOT_SATISFIED` and `ERR_TARGET_DURATION`, `result.best_attempt`
holds the best attempt for inspection only. It may violate a constraint or
miss the target duration. For all other errors (and `OK`), `best_attempt`
is `None`.
:::

(reading-parameterizationdata)=

## Diagnostics in `result.data`

The most useful fields of {py:class}`~vegam.ParameterizationData`:

| Field | Meaning |
|---|---|
| `limiting_constraint`, `limiting_position` | Index of the constraint with the highest limit ratio, and its path position |
| `max_limit_ratio` | That ratio. `1.0` is on the bound. |
| `failure_position` | Path position of the infeasibility, if localized |
| `minimum_duration` | Duration [s] before `duration` or `cycle_time` is applied |
| `time_scaling` | Uniform slowdown applied by limit enforcement, `1.0` for none |
| `gridpoints`, `path_velocities`, `path_accelerations` | Final grid and solution |
| `compute_time` | Wall-clock time [s] |
| `message`, `warnings` | Error and diagnostic messages, including applied corrections |

Fields that do not apply are `None`. `python -m examples.diagnostics` prints them for a feasible and
an infeasible problem.

(fast-mode-vs-strict-mode)=
(tuning-limit-enforcement)=
(tuning-toppra3)=

## Fast and strict options

`plan()` defaults to a preset tuned for solve time. The strict preset gives the tightest duration and
the densest verification, at a higher solve time:

```python
result = vegam.plan(path, limits, options=vegam.strict_plan_options())
```

In C++ this is `strictPlanOptions()`, and in Rust `PlanOptions::strict()`.

`PlanOptions()`, `fast_plan_options()`, `plan()`, and direct [solver objects](#solver-objects)
all share the same fast-balanced defaults:

| Setting | Default | `strict_plan_options()` |
|---|---:|---:|
| `fast_mode` | `True` | `False` |
| `enforcement.tolerance` | `5e-4` | `1e-4` |
| `enforcement.max_iterations` | `5` | `15` |
| `enforcement.grid_refinements` | `2` | `5` |
| `enforcement.samples_per_segment` | `4` | `32` |
| `toppra3.tolerance` | `1e-3` | `1e-4` |
| `toppra3.max_iterations` | `50` | `80` |

- **`fast_mode`** starts with a small safety margin and interpolates tool and torque callbacks along
  the path instead of evaluating them at every sample. See
  [Fast and strict mode](../design.md#fast-and-strict-mode).
- **`enforcement`** ({py:class}`~vegam.LimitEnforcementOptions`) sets the allowed violation
  (`tolerance`), the solves per grid (`max_iterations`), the bisection passes (`grid_refinements`),
  and the sampling density. `uniform_slowdown=False` disables the final time scaling, so that
  planning fails instead.
- **`toppra3`** ({py:class}`~vegam.TOPPRA3Options`) sets the convergence tolerance and iteration
  budget of the interior-point solver. Both values are passed verbatim to the solver without silent
  overrides. `stop_at_first_valid=True` stops at a relative gap of `3e-2`,
  which is faster but can give a slightly longer duration. `zero_end_acceleration=True` fixes
  $a_0 = a_N = 0$ at rest endpoints (unless $\|q'\| \approx 0$); a moving end keeps the acceleration
  of its [state](end-states.md).

To override single options of a preset:

```python
options = vegam.fast_plan_options()
options.enforcement.grid_refinements = 4
result = vegam.plan(path, limits, options=options)
```

In C++20, the option structs support designated initializers. Unset fields use the `PlanOptions()`
defaults, which match `fastPlanOptions()` and `plan()` (use `strictPlanOptions()` for strict
defaults):

```cpp
PlanResult result = plan(path, limits, {.cycle_time = 0.004});
```

(vegamplan-vs-algorithm-classes)=
(reusing-a-python-solver)=
(solver-objects)=

## Solver objects

Construct `TOPPRA` or `TOPPRA3` directly to select the algorithm, or to inspect intermediate data such
as the controllable sets:

```python
import vegam.algorithm as algo

solver = algo.TOPPRA3(path, limits)
traj = solver.compute_trajectory()
if traj is None:
    print(solver.problem_data.message)
```

- `compute_trajectory()` returns `None` on any error. `problem_data` holds the status and message.
  `make_best_attempt()` (C++: `makeBestAttempt()`) returns the best attempt on
  `ERR_LIMITS_NOT_SATISFIED` and `ERR_TARGET_DURATION` (`None` otherwise).
- Options are fixed at construction. `solver.options` returns a copy to modify and pass to a new
  solver.
- The solver caches path and constraint data, and cannot detect changes to data captured by
  callbacks. Construct a new solver when constraints change.

(capturing-solver-logs)=

## Logs

The C++ core logs at `Debug`, `Info`, and `Warning` level. Python forwards warnings to
`logging.getLogger("vegam")` by default. To include `Info`:

```python
import logging
import vegam

logging.basicConfig(level=logging.INFO)
with vegam.log_handler(vegam.python_log_handler, vegam.LogLevel.Info):
    result = vegam.plan(path, limits)
```

{py:func}`vegam.set_log_handler` sets the handler globally, and `None` disables
logging. In C++, use `vegam::setLogHandler`.
