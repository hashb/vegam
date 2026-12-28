# Results, errors, and tuning

Check `result.ok`, handle every return code, pinpoint which constraint limits
motion, reuse solver instances, tune enforcement or `TOPPRA3` options, and
capture C++ core logs.

## What `OK` guarantees

Under default settings, `ReturnCode::OK` means the output trajectory passed
sampled limit checks (and discretized model checks for custom constraints
without a ratio callback) within `1 + tolerance` (default `1.0005` in `plan()`,
or `1.0001` with direct solver `PlanOptions` struct defaults, where `1`
is the bound). Because verification is sample-based, narrow peaks, short
reduced-speed zones, and violations adjacent to step changes in path-varying
limits can be missed; see
[Limit enforcement](limit-enforcement.md#path-varying-limits).

## Return codes and how to fix them

Planning reports errors as status codes, never as exceptions: `vegam.plan`
reports a {py:class}`~vegam.ReturnCode` in `result.status`, and the algorithm
classes report it in `problem_data.status` (C++: the return value of
`computePathParameterization()`). Algorithm constructors accept any input;
invalid input makes the computation return `ERR_INVALID_INPUT`, with the reason
in `data.message`.

| `ReturnCode` | Meaning | `result.trajectory` | `compute_trajectory()` | Recommended action |
|---|---|---|---|---|
| `OK` | Planning succeeded and enabled checks passed | Trajectory | Trajectory | Ready to execute |
| `ERR_LIMITS_NOT_SATISFIED` | Best attempt still exceeds a limit | Best attempt *(inspect only)* | `None` | Inspect `limiting_constraint` / `limiting_position`; increase `grid_refinements`, relax tight zones, or smooth sharp corners |
| `ERR_FAIL_CONTROLLABLE`, `ERR_FAIL_FORWARD_PASS` | Constraints are infeasible along the path | `None` | `None` | Inspect `failure_position`; check if gravity/static torque exceeds limits or constraints conflict |
| `ERR_FAIL_JERK_REFINEMENT` | Jerk refinement found no feasible profile | `None` | `None` | Check `failure_position` and path $C^2$ continuity; verify jerk/torque-rate limits can stop from the path geometry |
| `ERR_TARGET_DURATION` | Requested `duration` is below `minimum_duration` | Best attempt *(inspect only)* | `None` | Re-plan with `duration >= result.data.minimum_duration` (or omit `duration`) |
| `ERR_UNKNOWN` | Exception raised by a user callback | `None` | `None` | Inspect `data.message` and fix the exception inside your dynamics/kinematics/custom constraint callback |
| `ERR_INVALID_INPUT` | Invalid shapes, non-finite values, non-smooth path, or unbounded velocity | `None` | `None` | Read `data.message`; fix array dimensions, smooth $C^1$/$C^2$ kinks, or add a velocity limit |

On `ERR_LIMITS_NOT_SATISFIED` or `ERR_TARGET_DURATION`, `result.trajectory` is
the best attempt, for inspection only: **execute it only when `result.ok` is
`True`.** A `KeyboardInterrupt` or `SystemExit` raised by a Python callback
still propagates.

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

`vegam.plan` (C++: `vegam::plan`) selects `TOPPRA`, `TOPPRA3`, or `TimeOpt`
according to `PlanOptions.algorithm` (`Auto` by default, which picks `TOPPRA3`
when third-order constraints are present and `TOPPRA` otherwise) and returns a
`PlanResult` containing the trajectory and `ParameterizationData`.

Instantiate `algorithm.TOPPRA`, `algorithm.TOPPRA3`, or `algorithm.TimeOpt`
directly when you want to reuse a fixed path and constraint set across solves,
or inspect `controllable_sets` / `feasible_sets`. The class determines the
algorithm: each class ignores `PlanOptions.algorithm`, `TOPPRA` ignores
`toppra3` and `timeopt`, `TOPPRA3` ignores `timeopt`, and `TimeOpt` ignores
`toppra3`. See [TimeOpt](timeopt.md) for configuring
{py:class}`~vegam.TimeOptOptions`.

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
declaration order). Note that aggregate initialization starts from the struct
defaults, whereas `fastPlanOptions()` returns `plan()`'s preset:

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
`None` when a feasible set cannot be computed (`ERR_FAIL_FEASIBLE`, which only
this call reports).

## Tuning limit enforcement

`plan()` uses `fastPlanOptions()` (`max_iterations=5`,
`grid_refinements=2`, `tolerance=5e-4`, `uniform_slowdown=True`,
`samples_per_segment=4`), while the `LimitEnforcementOptions` struct default
(used by direct `TOPPRA`/`TOPPRA3` construction and explicit `PlanOptions()`)
is `max_iterations=10`, `grid_refinements=3`, `tolerance=1e-4`,
`uniform_slowdown=True`, `samples_per_segment=4` (`QuinticSpline` outputs raise
the floor to `8` for constant built-in joint limits, `10` for other constant
limits when `tolerance >= 5e-4`, and `16` for limits that change
inside grid intervals, higher-degree or custom paths, or `tolerance < 5e-4`).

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

result = vegam.plan(path, limits, enforcement=opts)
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

{py:class}`~vegam.TOPPRA3Options` configures the third-order SLP solver:

- **`max_iterations`** (`30` in `plan()`, struct default `50`, `80` in
  `strictPlanOptions()`) and **`tolerance`** (`5e-4` in `plan()`, struct
  default `1e-4`, `1e-4` in `strictPlanOptions()`): SLP iteration budget
  and relative objective convergence threshold.
- **`zero_end_acceleration`** (default `True`): fixes path acceleration
  $a_0 = a_N = 0$ at rest endpoints, except where $\|q'\| \approx 0$ (where
  $\ddot q = q' \ddot s + q'' \dot s^2 = 0$ at rest regardless of $a$).
- **`stop_at_first_valid`** (default `False`): stops at the first motion that
  meets all limits instead of shortening it further. Planning is faster and
  the motion passes the same checks, but it can take longer. On random UR5e
  paths with joint and tool limits it was 0.06% at the median and up to 9%;
  with only joint limits, up to 29%.

### Fast mode vs. strict mode

Setting `toppra3.tolerance >= 5e-4` enables **fast mode** automatically (used
by `plan()` / `fastPlanOptions()`), while `tolerance < 5e-4` selects
**strict mode** (used by `strictPlanOptions()` and direct
`TOPPRA3Options()` struct defaults). There is no separate API flag.

| Internal setting | Fast mode (`tolerance >= 5e-4`) | Strict mode (`tolerance < 5e-4`) |
|---|---:|---:|
| Auto grid `intervalsPerSegment` | `10` | `15` |
| Endpoint grid refinement levels | `6` | `8` |
| Initial limit scale (with enforcement & 3rd-order limits) | `0.99` (2nd/3rd-order), `1.0` (velocity) | `1.0` |
| Continuation divisor `kappa` | `10` | `4` |
| Continuation LP tolerance (`target > 1` / `target == 1`) | `1e-2` / `1e-3` | `1e-5` / `1e-6` |
| Optimization LP tolerance (intermediate) | `1e-4` | `1e-6` |
| Jerk-jump regularization (width-6 cost) | `3e-4` (6-wide Cholesky) | `3e-4` (6-wide Cholesky) |
| Local re-solve window (gridpoints) | `6` | `2` |
| Endpoint jerk collocation samples | `3` (flat) | `17` (geometric decay) |
| Tool norm limits (with `enforcement.tolerance >= 5e-4`) | interpolated tool motion | functions called at every sample |
| `JointTorque` limits (with `enforcement.tolerance >= 5e-4`) | interpolated torques | inverse dynamics called at every sample |
| `JointTorqueRate` limits (with `enforcement.tolerance >= 5e-4`) | from the interpolated torques | torque rate called at every sample |

With tool norm, `JointTorque` or `JointTorqueRate` limits, fast mode also uses
looser first solves; see [Solver settings with interpolated constraints](../design.md#solver-settings-with-interpolated-constraints).

Fast mode trades a small duration margin (typically ~0.2–0.4% from the `0.99`
initial scaling on acceleration and jerk limits, while velocity limits stay at
`1.0`) for roughly 3–4× faster solves while keeping jerk-jump smoothing and
`limits_satisfied=True` through continuous output verification. If a
fast-mode solve fails to converge on a difficult path, it automatically retries
that solve with strict SLP settings before falling back to grid bisection or
slowdown. Use `strictPlanOptions()` (or set `toppra3.tolerance=1e-4` and
`enforcement.tolerance=1e-4`) when you want the tightest minimum duration and
densest verification.

```python
toppra3 = vegam.TOPPRA3Options(max_iterations=30, tolerance=5e-4)
result = vegam.plan(path, limits, toppra3=toppra3)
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
