# Results, errors, and tuning

Check `result.ok`, handle every return code, pinpoint which constraint limits
motion, reuse solver instances, tune enforcement or `TOPPRA3` options, and
capture C++ core logs.

## What `OK` guarantees

Under default settings, `ReturnCode::OK` means the output trajectory passed
sampled limit checks (and discretized model checks for custom constraints
without a ratio callback) within `1 + tolerance` (default `1.0005`, or
`1.0001` with `strictPlanOptions()` / `strict_plan_options()`, where `1` is the
bound). Because verification is sample-based, narrow peaks and
reduced-speed zones shorter than `0.5%` of the path can be missed, and the
looser limit may apply for up to `0.25%` of the path inside a step edge; see
[Limit enforcement](limit-enforcement.md#path-varying-limits).

## Return codes and how to fix them

Planning reports errors as status codes, never as exceptions: `vegam.plan`
reports a {py:class}`~vegam.ReturnCode` in `result.status`, and the algorithm
classes report it in `problem_data.status` (C++: the return value of
`computePathParameterization()`). Algorithm constructors accept any input;
invalid input makes the computation return `ERR_INVALID_INPUT`, with the reason
in `data.message`.

| `ReturnCode` | Meaning | `result.trajectory` | `result.best_attempt` | Recommended action |
|---|---|---|---|---|
| `OK` | Planning succeeded and enabled checks passed | Trajectory | `None` | Ready to execute |
| `ERR_LIMITS_NOT_SATISFIED` | Best attempt still exceeds a limit | `None` | Best attempt *(inspect only)* | Inspect `limiting_constraint` / `limiting_position`; increase `grid_refinements`, relax tight zones, or smooth sharp corners |
| `ERR_FAIL_CONTROLLABLE`, `ERR_FAIL_FORWARD_PASS` | Constraints are infeasible along the path | `None` | `None` | Inspect `failure_position`; check if gravity/static torque exceeds limits or constraints conflict |
| `ERR_FAIL_JERK_REFINEMENT` | Jerk refinement found no feasible profile | `None` | `None` | Check `failure_position` and path $C^2$ continuity; verify jerk/torque-rate limits can stop from the path geometry |
| `ERR_FAIL_FEASIBLE` | `plan_waypoints()` found no motion, or `compute_feasible_sets()` found no feasible set | `None` | `None` | Inspect `data.message`; relax the joint limits, position bounds, or `max_path_deviation` |
| `ERR_TARGET_DURATION` | Requested `duration` is below `minimum_duration` | `None` | Best attempt *(inspect only)* | Re-plan with `duration >= result.data.minimum_duration` (or omit `duration`) |
| `ERR_UNKNOWN` | Exception raised by a user callback | `None` | `None` | Inspect `data.message` and fix the exception inside your dynamics/kinematics/custom constraint callback |
| `ERR_INVALID_INPUT` | Invalid shapes, non-finite values, non-smooth path, or unbounded velocity | `None` | `None` | Read `data.message`; fix array dimensions, smooth $C^1$/$C^2$ kinks, or add a velocity limit |

On `ERR_LIMITS_NOT_SATISFIED` or `ERR_TARGET_DURATION`, `result.trajectory` is
`None` (C++: `nullptr`) and `result.best_attempt` holds the best attempt for
inspection only—it may exceed a limit or miss the target duration. Algorithm
classes return `None` from `compute_trajectory()` on every failure and expose
the same best attempt via `make_best_attempt()` (C++: `makeBestAttempt()`). A
`KeyboardInterrupt` or `SystemExit` raised by a Python callback still
propagates.

## Reading `ParameterizationData`

Both `result.data` (`vegam.plan`) and `instance.problem_data` (algorithm
classes) return {py:class}`~vegam.ParameterizationData`:

```python
result = vegam.plan(path, limits)
data = result.data

if result.ok:
    if data.limiting_constraint is not None:
        c_idx = data.limiting_constraint
        print(f"Bottleneck: {type(limits[c_idx]).__name__} at s = {data.limiting_position:.3f}")
        print(f"Peak limit ratio: {data.max_limit_ratio:.4f}")
    print(f"Solved in {1000 * data.compute_time:.1f} ms")
else:
    where = f" at s = {data.failure_position:.3f}" if data.failure_position is not None else ""
    print(f"Failed ({result.status.name}){where}: {data.message}")
```

Key fields:

- **`limiting_constraint`, `limiting_position`**: index into the constraints
  list and path position $s$ attaining `max_limit_ratio` (`None` when
  unchecked).
- **`max_limit_ratio`**: peak sampled or model limit ratio (`None` when checks
  are disabled or no checkable constraints exist); `OK` requires
  $\le 1 + \text{tolerance}$.
- **`failure_position`**: localized path position $s$ of infeasibility (`None`
  if not localized).
- **`minimum_duration`**: duration [s] achieved on the active grid before
  applying `duration` or `cycle_time` (reported on `ERR_TARGET_DURATION`).
- **`time_scaling`**: uniform slowdown factor applied by limit enforcement
  (default `1.0`; excludes user-requested duration or cycle rounding).
- **`stationary`**: `True` when a `Stationary` trajectory was produced.
- **`message`**: error and diagnostic messages, including applied remedies.
- **`warnings`**: non-fatal diagnostic warnings (emitted via Python `warnings`
  by `vegam.plan`).

See [Inspecting diagnostics, errors, and logs](../examples.md#inspecting-diagnostics-errors-and-logs)
for a runnable example.

## `vegam.plan` vs. algorithm classes

`vegam.plan` (C++: `vegam::plan`) selects `TOPPRA` or `TOPPRA3`
according to `PlanOptions.algorithm` (`Auto` by default, which picks `TOPPRA3`
when third-order constraints are present and `TOPPRA` otherwise) and returns a
`PlanResult` containing the trajectory and `ParameterizationData`.

Instantiate `algorithm.TOPPRA` or `algorithm.TOPPRA3`
directly when you want to reuse a fixed path and constraint set across solves,
or inspect `feasible_sets` (and `controllable_sets`, which is populated by
`TOPPRA` and pure second-order `TOPPRA3`; third-order `TOPPRA3` skips
reachability and leaves `controllable_sets` empty, exposing
`path_accelerations` instead). The class determines the
algorithm: each class ignores `PlanOptions.algorithm`, and `TOPPRA` ignores
`toppra3`.

```python
# One-shot planning (recommended for most code):
result = vegam.plan(path, limits)
if result.ok:
    traj = result.trajectory

# Direct algorithm instance for inspection or reuse:
import vegam.algorithm as algo

instance = algo.TOPPRA3(path, limits)
traj = instance.compute_trajectory()
if traj is None:
    print(instance.problem_data.message)
```

In C++20, `PlanOptions` and its nested option structs are aggregates, so you
can use designated initializers to specify only the fields you change (in
declaration order). `PlanOptions` defaults equal `fastPlanOptions()`, so
aggregate initialization and `fastPlanOptions()` use the same fast-balanced
defaults; use `strictPlanOptions()` for strict defaults:

```cpp
PlanResult result = plan(path, limits, {.cycle_time = 0.004});
PlanResult presetResult = plan(path, limits, fastPlanOptions().withCycleTime(0.004));
algorithm::TOPPRA3 solver(path, limits, {.intervals = 100, .enforcement = {.tolerance = 1e-3}});
```

## Reusing a Python solver

A solver is configured once with the {py:class}`~vegam.PlanOptions` passed to
its constructor (the same options as `plan()`), including target duration and
cycle time. Create a new solver to change options.

:::{important}
**Create a new solver when constraints or callback state change.** The solver
stores a read-only tuple of constraints passed at construction and cannot
detect mutations to data captured by callbacks.
:::

The `options` property returns a copy of the options:

```python
options = vegam.PlanOptions(
    enforcement=vegam.LimitEnforcementOptions(tolerance=5e-4),
    toppra3=vegam.TOPPRA3Options(max_iterations=60),
)
instance = algo.TOPPRA3(path, limits, options)
traj = instance.compute_trajectory()

next_options = instance.options  # a copy
next_options.duration = 2 * traj.duration
slower = algo.TOPPRA3(path, limits, next_options).compute_trajectory()
```

Calling `compute_feasible_sets()` updates `problem_data.feasible_sets` without
modifying the previous trajectory's velocity profile or status. It returns
`None` when a feasible set cannot be computed (`ERR_FAIL_FEASIBLE`, which
`plan()` never reports).

## Tuning limit enforcement

`PlanOptions()`, `fastPlanOptions()`, `plan()`, and direct `TOPPRA`/`TOPPRA3`
construction all share the same fast-balanced `LimitEnforcementOptions`
defaults (`max_iterations=5`, `grid_refinements=2`, `tolerance=5e-4`,
`uniform_slowdown=True`, `samples_per_segment=4`; `QuinticSpline` outputs raise
the floor to `10` for limits that are constant within grid intervals on cubic
paths when `tolerance >= 5e-4`, and `16` when limits change inside grid
intervals, for higher-degree or custom paths, or when `tolerance < 5e-4`).

When strict continuous-output verification and convergence matter more than
solve speed—for example on sharp path-varying limit ramps or complex smoothed
paths—use `strictPlanOptions()` in C++ (`vegam.strict_plan_options()`
in Python, `PlanOptions::strict()` in Rust), which sets
`enforcement(max_iterations=15, tolerance=1e-4, grid_refinements=5,
samples_per_segment=32)` and `toppra3(max_iterations=80, tolerance=1e-4)`:

```python
result = vegam.plan(path, limits, options=vegam.strict_plan_options())
```

```python
opts = vegam.LimitEnforcementOptions(
    max_iterations=10,
    grid_refinements=3,
    uniform_slowdown=True,
    tolerance=1e-4,
    samples_per_segment=4,
)

result = vegam.plan(path, limits, options=vegam.fast_plan_options(enforcement=opts))
```

Set `enabled=False` (or `max_iterations=0`) only when reproducing raw toppra
grid output. Setting `max_iterations=1` verifies the first solve per grid
without tightening retries (grid refinement and uniform slowdown still apply
unless set to `0` and `False`):

```python
unchecked = vegam.LimitEnforcementOptions(enabled=False)
instance = algo.TOPPRA(path, limits, vegam.PlanOptions(gridpoints=grid, enforcement=unchecked))
```

See [Limit enforcement](limit-enforcement.md) for how the verification loop
works internally.

## Tuning `TOPPRA3`

{py:class}`~vegam.TOPPRA3Options` configures the third-order direct
`QuinticSpline` IPM solver:

- **`max_iterations`** (default `50`, `80` in `strictPlanOptions()`) and
  **`tolerance`** (default `1e-3`, `1e-4` in `strictPlanOptions()`): direct
  IPM iteration budget and relative optimality convergence threshold. Both
  values are passed verbatim to the solver without silent overrides. `0` skips
  the jerk refinement, so limit enforcement slows down the second-order motion
  instead.
- **`zero_end_acceleration`** (default `True`): fixes path acceleration
  $a_0 = a_N = 0$ at rest endpoints, except where $\|q'\| \approx 0$ (where
  $\ddot q = q' \ddot s + q'' \dot s^2 = 0$ at rest regardless of $a$). A moving end keeps the acceleration of its
  [state](end-states.md).
- **`stop_at_first_valid`** (default `False`): stops the optimization at a
  relative gap of `3e-2` instead of `tolerance`. Planning is faster and the
  motion passes the same checks, but it can take slightly longer.

### Fast mode vs. strict mode

Setting `PlanOptions.fast_mode = True` (C++: `PlanOptions::fast_mode = true`,
the default in `PlanOptions()`, `fastPlanOptions()`, and `plan()`) enables
**fast mode** across `TOPPRA` and `TOPPRA3`, while `fast_mode = False` (used by
`strictPlanOptions()`) selects **strict mode**. Fast mode is controlled
explicitly by `fast_mode` rather than inferred from solver or enforcement
tolerances.

| Internal setting | Fast mode (`fast_mode = True`) | Strict mode (`fast_mode = False`) |
|---|---:|---:|
| Auto grid `intervalsPerSegment` | `10` (`6` with curves) | `15` |
| Endpoint grid refinement levels | `6` (`5` with curves, `8` where $q' = 0$) | `8` |
| Initial limit scale (with enforcement & 3rd-order limits) | `0.9955` (`1.0` velocity) | `1.0` |
| Local re-solve window (gridpoints) | `3` (up to `1` widening) | `4` (`6` for $N \ge 200$, up to `2` widenings) |
| Smoothness regularization & velocity hull | disabled (band-3) | quadratic acceleration bulge + $C^3$ knot jerk-jump penalty (band-5) + Bernstein velocity hull |
| Tool limits (`ToolCurve`) | interpolated tool motion | functions called at every sample |
| `JointTorque` limits (`TorqueCurve`) | interpolated torques | inverse dynamics called at every sample |
| `JointTorqueRate` limits (`TorqueCurve`) | from the interpolated torques | torque rate called at every sample |

Fast mode trades a small initial safety margin (`0.45%` on enforced
acceleration, torque, and jerk limits, with `0.05%` on knot velocity limits
inside the IPM while `limit_scale` stays at `1.0`), a higher default IPM
tolerance (`1e-3` vs. `1e-4` in `strictPlanOptions()`), and
interpolated torque/tool curves for substantially faster solves, while keeping
`limits_satisfied=True` through continuous output verification. If a local
re-solve fails to converge, `TOPPRA3` falls back to a full-grid warm retry
(and a cold start on the same grid if needed); remaining failures proceed to
adaptive grid bisection or uniform slowdown. Use `strictPlanOptions()` (or pass
`fast_mode=False`) when you want the tightest minimum duration, smoothness
regularization, and exact per-sample callbacks.

```python
result = vegam.plan(path, limits, options=vegam.fast_plan_options(fast_mode=False))
```

## Capturing solver logs

The C++ core emits diagnostic logs at `Debug`, `Info`, and `Warning` levels. In
Python, `vegam.python_log_handler` is installed at `LogLevel.Warning` by
default, forwarding messages to `logging.getLogger("vegam")`.

Use {py:func}`vegam.set_log_handler`, {py:func}`vegam.get_log_handler`, or the
{py:func}`vegam.log_handler` context manager (C++: `vegam::setLogHandler`),
passing `None` to disable logging:

```python
import logging
import vegam

logging.basicConfig(level=logging.INFO)
with vegam.log_handler(vegam.python_log_handler, vegam.LogLevel.Info):
    result = vegam.plan(path, limits)
```
