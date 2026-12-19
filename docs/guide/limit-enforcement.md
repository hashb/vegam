# Limit enforcement

Discretized solvers enforce constraints at gridpoints (and interior collocation
points in `TOPPRA3`), so inter-gridpoint peaks can still exceed physical bounds.

By default, vegam evaluates the output trajectory on a dense sample set and
computes dimensionless limit ratios against each constraint (or checks the
discretized model for custom constraints without a physical ratio callback).
Planning returns `ReturnCode::OK` only when every checked ratio is at most
$1 + \text{tolerance}$ (default `1e-4`).

<div class="vviz" data-viz="enforcement"></div>

In the example above, `TOPPRA` runs on a coarse 10-interval grid. The first
solve satisfies every constraint at the 11 gridpoints, yet joint acceleration
overshoots between them. Successive enforcement iterations tighten limits at
neighboring gridpoints and re-solve until all samples pass.

## Verification and correction loop

1. **Sample the output trajectory.** The sampler evaluates 16 base samples per
   grid interval, adds one-sided
   points on both sides of interior gridpoints, samples near polynomial
   breakpoints, and evaluates predicted parabolic peaks across consecutive
   samples.
2. **Tighten or insert collocation points.** When a limit ratio exceeds
   $1 + \text{tolerance}$, the solver tightens the bound at neighboring
   gridpoints and re-solves. In `TOPPRA3`, interior third-order violations (and
   large interior second-order violations) also insert the violating time
   fraction as a collocation point on that interval. Re-solves after the first
   one keep the profile fixed more than 2 gridpoints away from the changes.
3. **Refine the grid or scale time.** Persistent violations trigger up to
   `grid_refinements` rounds of local 2:1-graded bisection (default 3). As a
   last resort, `uniform_slowdown` stretches time by $c > 1$ (scaling
   $\dot q$ by $c^{-1}$, $\ddot q$ by $c^{-2}$, and $\dddot q$ by $c^{-3}$) and
   re-verifies all samples.

## Path-varying limits

**Because verification is sample-based, a plan can return `OK` even if a limit
is exceeded between samples.** For example, a speed cap dropping from `1.0` to
`0.05` over $s \in (0.501, 0.502)$ is invisible if no gridpoint or verification
sample lands inside that interval, and violations near step edges of wider
zones can be missed. Increasing grid density reduces
this risk, and ramping limits over a short transition distance keeps changes
visible to samples.

By default, `constraint.max_limit_ratio(trajectory)` also samples at regular
intervals per grid segment. To verify a specific path position $s$, map it with
`time_at_path_position`:

```python
t = trajectory.time_at_path_position(0.5015)
ratio = speed.limit_ratios(trajectory, [t]).max()
```

At an interior gridpoint, evaluation returns the outgoing (right-hand)
derivatives. To check both sides of an acceleration or jerk discontinuity,
also include a time slightly before the gridpoint.

## Configuration and custom constraints

Limit enforcement is configured via {py:class}`~vegam.LimitEnforcementOptions`
(`PlanOptions.enforcement`, for `plan()` and the algorithm classes); disable it with
`enabled=False` (or `max_iterations=0`) when reproducing raw toppra grid
output. Diagnostics (`max_limit_ratio`, `limiting_constraint`,
`limiting_position`, `time_scaling`) are recorded in
`result.data` (`instance.problem_data`). See
[Results, errors, and tuning](diagnostics.md#tuning-limit-enforcement).

For custom constraints, implement `compute_limit_ratios` to verify the physical
quantity on sampled trajectory states; if omitted, enforcement checks the
discretized model instead (see [Custom constraints](constraints.md#custom-constraints)).
