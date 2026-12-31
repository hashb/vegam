# Limit enforcement

Discretized solvers enforce constraints at gridpoints (and interior
collocation points in `TOPPRA3`), so inter-gridpoint peaks can still exceed
physical bounds. Phase 3 verifies the continuous output trajectory and applies
targeted corrections until every checked ratio is at most
$1 + \text{tolerance}$ (`5e-4` in `plan()`, struct default `1e-4`).

<div class="vviz" data-viz="enforcement"></div>

In the example above, `TOPPRA` runs on a coarse 10-interval grid. The first
solve satisfies every constraint at the 11 gridpoints, yet joint acceleration
overshoots between them. Successive enforcement iterations tighten limits at
neighboring gridpoints and re-solve until all samples pass.

## Verification and correction loop

Phase 3 runs when `enabled = true` and `max_iterations >= 1` (`5` in `plan()`,
struct default `10` solves per grid; `max_iterations = 1` verifies the first solve on each grid
without tightening retries while keeping grid refinement and uniform
slowdown):

1. **Sample the output trajectory.** `OutputSamples` evaluates
   `samples_per_segment` base samples per grid interval (`4` by default for
   `ConstAccel` on cubic `PiecewisePolyPath`, at least `10` for limits that are
   constant within grid intervals on cubic `QuinticSpline` when
   `tolerance >= 5e-4`, `16` for position-varying `QuinticSpline`, higher-degree
   or custom paths, and tolerances below `5e-4`, and `32` in
   `strictPlanOptions()`), one-sided samples on both sides of interior
   gridpoints, samples near polynomial breakpoints, and predicted parabolic
   peaks across consecutive samples. Physical checks evaluate joint/tool
   quantities on the output trajectory; custom constraints without
   `compute_limit_ratios` are checked against their discretized rows (see
   [Custom constraints](constraints.md#custom-constraints)).
2. **Targeted tightening and collocation insertion.** When a limit ratio
   exceeds $1 + \text{tolerance}$, `TOPPRA3` records up to 3 extra collocation
   fractions per interval (one per third of $[0, 1]$). On the first retry (and
   second retry for non-velocity second-order violations in strict mode), large
   interior violations (`r > 1.002`, or `r > 1.001` for non-curve third-order
   violations in strict mode) insert a collocation sample—or re-evaluate
   interior positions at the actual $s(\theta)$ when near an existing
   sample—instead of tightening neighboring knots. Other violations by factor
   $r$ tighten the bound by $1 / (r (1 + \text{margin}))$ (measured in headroom
   units when a static term is present), with a fixed margin of `3e-3`, at
   gridpoints up to 1 (velocity), 2 (second-order), or 3 (third-order)
   gridpoints away.
3. **Mode tolerances and local re-solves.** Under `PlanOptions` struct
   defaults (strict mode, `fast_mode = False`), initial limit scales start at
   `1.0`, `QuinticIPM` uses `TOPPRA3Options::tolerance` (default `1e-4`), and
   local re-solves unfreeze a radius of `4` gridpoints (`6` when $N \ge 200$)
   around violated or sample-added intervals (and `1` around tightened knots).
   Under fast mode (`fast_mode = True`, used by `plan()`), enforced second- and
   third-order limits start at `0.9955` (keeping velocity `limit_scale` at
   `1.0`, with a `5e-4` knot velocity cushion inside the IPM), IPM tolerance
   relaxes to `2e-3` on the first solve and `1e-3` on warm retries when
   `TOPPRA3Options::tolerance >= 1e-4`, and the local re-solve radius is `3`
   gridpoints. In both modes, a local re-solve runs when active intervals are
   at most `N / 3` (for $N \ge 100$) or `3N / 4` (for $N < 100$), restoring
   feasibility via damped Gauss-Newton Phase-I (widening blocking boundaries up
   to `1` time in fast mode / `2` times in strict mode) before solving the
   $O(|W|)$ active window. If local Phase-I or the local solve does not
   converge, `TOPPRA3` falls back to a full-grid warm retry (and a cold
   full-grid solve if the warm retry fails).
4. **Coarse-grid remedies (`LimitEnforcementOptions`).**
   - *Small uniform slowdown:* after 4 solves (before bisecting), if a uniform
     time scale $\le 1.001$ eliminates the residual overshoot, it is applied
     directly.
   - *Adaptive grid refinement* (`grid_refinements`, `2` in `plan()`, struct default `3`): affected
     intervals are bisected locally with 2:1 grading (or globally if a failure
     cannot be localized). Refinement is also triggered when static headroom
     was more than halved, an internal near-zero velocity dip appears, or a
     target duration is missed by $\le 10\%$. A refined solution is kept only
     if it improves on the coarser grid.
   - *Uniform slowdown* (`uniform_slowdown`, default `true`): as a final
     fallback, scales time by the minimum $c > 1$ bringing all samples within
     limits (scaling velocities by $c^{-1}$, accelerations by $c^{-2}$, and
     jerks by $c^{-3}$), then re-verifies all samples—since non-monotone terms
     such as gravity offsets or custom constraints can move.

## Numerical hygiene and edge cases

- **Unit invariance.** Stage tolerances and caps scale with `m_xScale` (an
  arc-length-weighted median squared path velocity across gridpoints).
  Durations remain invariant to ~9 significant digits across path intervals
  from `1e-5` to `1e7` and motion scales from `1e-3` to `1e5`.
- **Path smoothness checks.** `PiecewisePolyPath` inputs are verified via
  `derivativeJump`: `TOPPRA` requires continuous $q'$, and `TOPPRA3` with
  third-order constraints requires continuous $q''$.
- **Limits excluding zero.** Constraints with `lower > 0` or `upper < 0` are
  checked from both sides (`limit / value` between zero and the bound,
  $\infty$ on the opposite sign).

## Path-varying limits

Verification enforces path-varying limits with a path-position resolution
$\delta = 0.25\%$ of the path interval ($0.0025 \cdot (s_{\max} - s_{\min})$):

> At each position $s$, the limit that applies is the loosest limit found
> within $\delta$ of $s$. A plan violates its limits only if a value exceeds
> that limit by more than `tolerance`.

- **Narrow zones:** any zone wider than $2\delta$ ($0.5\%$ of the path) is
  always enforced. Missing a narrower zone is not a violation.
- **Step edges:** the trajectory may use the looser limit for up to $\delta$
  inside a discontinuous edge.
- **Coarse grids:** a coarse grid makes the plan slower, but does not excuse a
  violation—verification subdivides coarse intervals so consecutive samples
  stay within $2\delta$ along $s$.
- **Strict zones:** if a zone must be respected across its full width, widen it
  by $\delta$ on each side (or ramp transitions over a short distance, as in
  [The inspection gate](../mujoco-examples.md#the-inspection-gate)) so the
  original zone is fully covered.

By default, `constraint.max_limit_ratio(trajectory)` also samples at regular
intervals per grid segment, but evaluates the limit at each exact path position
without the $\delta$ step-edge allowance—so it may report a ratio above `1.0`
immediately inside a discontinuous slow-zone edge on a trajectory that `plan()`
accepted (use `samples_per_segment=16` or widen/ramp the zone if strict step
edges are required). To verify a specific path position $s$, map it with
`time_at_path_position`:

```python
t = trajectory.time_at_path_position(0.5015)
ratio = speed.limit_ratios(trajectory, [t]).max()
```

At an interior gridpoint, evaluation returns the outgoing (right-hand)
derivatives. To check both sides of an acceleration or jerk discontinuity,
also evaluate at a time slightly before the gridpoint.

### Speed: steps and ramps

Limits that only change in steps, such as slow zones with sharp edges, plan
about as fast as constant limits. The automatic grid has a gridpoint at each
step, so every interval has one limit and needs no extra samples. The steps are
found from the scale points (a repeated position is a step) and by sampling limit
functions of the built-in constraints. Limit functions are therefore called about
1000 times before the first solve, and about 50 more times for each step.

Limits that ramp up or down are slower: the grid gets at least 100 intervals and
the verification takes more samples. The same holds for custom constraints that
are position-dependent, and for steps on a grid that you pass in without a
gridpoint at each step.

## Configuration and custom constraints

Limit enforcement is configured via {py:class}`~vegam.LimitEnforcementOptions`
(`PlanOptions.enforcement`, for `plan()` and the algorithm classes); disable
it with `enabled=False` (or `max_iterations=0`) when reproducing raw toppra
grid output. Diagnostics (`max_limit_ratio`, `limiting_constraint`,
`limiting_position`, `time_scaling`) are recorded in `result.data`
(`instance.problem_data`); see
[Results, errors, and tuning](diagnostics.md#tuning-limit-enforcement).

For solver kernels, grid strategies, path blending/smoothing internals, and
benchmarks, continue to [Design and internals](../design.md).
