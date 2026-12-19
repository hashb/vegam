# Results, errors, and tuning

Inspect `result.status` to verify success and `result.data`
(`ParameterizationData`) for the message, the binding constraint, the failure
location, and the enforcement remedies. All diagnostics live in
`ParameterizationData`, for `vegam.plan` and the algorithm classes alike.

## `vegam.plan` vs. algorithm classes

`vegam.plan` (C++: `vegam::plan`) selects `TOPPRA` or `TOPPRA3` as
`PlanOptions.algorithm` says (`Auto` by default) and returns a `PlanResult`
containing the trajectory, the followed path, and the status and diagnostics
in `data`.

Instantiate `algorithm.TOPPRA` or `algorithm.TOPPRA3` directly when reusing a
fixed path and constraint set across solves, or inspecting `controllable_sets` /
`feasible_sets`. The class is the algorithm: the classes ignore
`PlanOptions.algorithm`, and `TOPPRA` ignores `PlanOptions.toppra3`.

```python
# One-shot planning:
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

## Reusing a Python solver

A solver is configured once, with the {py:class}`~vegam.PlanOptions` passed to its
constructor (the same options as `plan()`), including the target duration and
cycle time. Create a new solver for other options.

**Create a new solver when constraints or callback state change.** The solver
stores a read-only tuple of constraints passed at construction, and cannot
detect mutations to data captured by callbacks. Motor parameters on
`JointTorque` and `JointTorqueRate` are fixed at construction.

The `options` property returns a copy of the options:

```python
options = vegam.PlanOptions(
    enforcement=vegam.LimitEnforcementOptions(tolerance=5e-4),
    toppra3=vegam.TOPPRA3Options(max_iterations=60),
)
instance = algo.TOPPRA3(path, limits, options)
traj = instance.compute_trajectory()
options = instance.options  # a copy
options.duration = 2 * traj.duration
slower = algo.TOPPRA3(path, limits, options).compute_trajectory()
```

Calling `compute_feasible_sets()` updates `problem_data.feasible_sets` without
modifying the previous trajectory's velocity profile or status.

## Return codes

Planning reports errors as status codes, never as exceptions: `vegam.plan`
reports a {py:class}`~vegam.ReturnCode` in `result.status`, and the algorithm
classes in `problem_data.status` (C++: the return value of
`computePathParameterization()`). The constructors of the algorithm classes
accept any input; invalid input makes the computation return
`ERR_INVALID_INPUT`. The reason is in `data.message`.

| Outcome | `ReturnCode` | `result.trajectory` | `compute_trajectory()` |
|---|---|---|---|
| Planning succeeded and enabled checks passed | `OK` | Trajectory | Trajectory |
| Best attempt still exceeds a limit | `ERR_LIMITS_NOT_SATISFIED` | Best attempt | `None` |
| Constraints are infeasible along the path | `ERR_FAIL_CONTROLLABLE`, `ERR_FAIL_FORWARD_PASS`, `ERR_FAIL_FEASIBLE` | `None` | `None` |
| Jerk refinement found no feasible profile | `ERR_FAIL_JERK_REFINEMENT` | `None` | `None` |
| Requested `duration` is below `minimum_duration` | `ERR_TARGET_DURATION` | Best attempt | `None` |
| Exception raised by a user callback | `ERR_UNKNOWN` | `None` | `None` |
| Invalid shapes, non-finite values, non-smooth path, or unbounded velocity | `ERR_INVALID_INPUT` | `None` | `None` |

On `ERR_LIMITS_NOT_SATISFIED` or `ERR_TARGET_DURATION`, `result.trajectory` is
the best attempt, for inspection only: execute it only when `result.ok` is
`True`. A `KeyboardInterrupt` or `SystemExit` raised by a Python callback still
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

- `limiting_constraint`, `limiting_position`: index into the constraints list
  and path position $s$ attaining `max_limit_ratio` (`None` when unchecked).
- `max_limit_ratio`: peak sampled or model limit ratio (`None` when checks are
  disabled or no checkable constraints exist); `OK` requires
  $\le 1 + \text{tolerance}$.
- `failure_position`: localized path position $s$ of infeasibility (`None` if
  not localized).
- `minimum_duration`: duration [s] achieved on the active grid before applying
  `duration` or `cycle_time` (reported on `ERR_TARGET_DURATION`).
- `time_scaling`: uniform slowdown factor applied by limit enforcement
  (default `1.0`; excludes user-requested duration or cycle rounding).
- `stationary`: `True` when a `Stationary` trajectory was produced.
- `message`: error and diagnostic messages, including the remedies applied.
- `warnings`: non-fatal diagnostic warnings (emitted via Python `warnings` by
  `vegam.plan`).

See [Inspecting diagnostics, errors, and logs](../examples.md#inspecting-diagnostics-errors-and-logs)
for a runnable example.

## Tuning limit enforcement

Default enforcement runs up to `max_iterations=10` tightening solves per grid,
up to `grid_refinements=3` adaptive bisection passes, and `uniform_slowdown=True`
as a fallback. Configure via {py:class}`~vegam.LimitEnforcementOptions`:

```python
opts = vegam.LimitEnforcementOptions(
    max_iterations=10,
    grid_refinements=3,
    uniform_slowdown=True,
    tolerance=1e-4,
)

result = vegam.plan(path, limits, enforcement=opts)
```

Set `enabled=False` (or `max_iterations=0`) to disable output checks when
matching raw toppra grid output. Setting `max_iterations=1` verifies the first
solve per grid without tightening retries (grid refinement and uniform slowdown
still apply unless set to `0` and `False`):

```python
unchecked = vegam.LimitEnforcementOptions(enabled=False)
instance = algo.TOPPRA(path, limits, vegam.PlanOptions(gridpoints=grid, enforcement=unchecked))
```

See [Limit enforcement](limit-enforcement.md) for details on the verification
loop.

## Tuning `TOPPRA3`

{py:class}`~vegam.TOPPRA3Options` configures the third-order SLP solver:

- `max_iterations` (default `50`) and `tolerance` (default `1e-4`): SLP
  iteration budget and relative objective convergence threshold.
- `zero_end_acceleration` (default `True`): fixes path acceleration $a_0 = a_N = 0$
  at rest endpoints, except where $\|q'\| \approx 0$ (where
  $\ddot q = q' \ddot s + q'' \dot s^2 = 0$ at rest regardless of $a$).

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
