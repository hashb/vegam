# Limit enforcement

The solvers enforce constraints at gridpoints, and at interior collocation points in `TOPPRA3`.
Violations can still occur in between. Limit enforcement samples the continuous output trajectory and
corrects it until every limit ratio is at most $1 + \text{tolerance}$
([defaults](diagnostics.md#fast-and-strict-options)).

<div class="vviz" data-viz="enforcement"></div>

In this example, `TOPPRA` runs on a coarse grid of 10 intervals. The first solution satisfies the
acceleration constraint at all 11 gridpoints, but overshoots in between. Enforcement tightens the
bounds at neighboring gridpoints and re-solves until all samples pass.

(verification-and-correction-loop)=

## Verification and correction loop

1. **Sample the output.** Joint and tool quantities are evaluated on the trajectory itself, at regular
   samples, on both sides of each gridpoint, near path breakpoints, and at predicted parabolic peaks.
   Custom constraints are checked with their `compute_limit_ratios`, or else against their discretized
   rows.
2. **Tighten and re-solve.** A violation by a factor $r$ tightens the bound at neighboring gridpoints by
   slightly more than $r$. `TOPPRA3` can insert a collocation point at the violation instead, and
   re-solves only a local window if few intervals are affected.
3. **Refine the grid.** If violations remain, the affected intervals are bisected with 2:1 grading. The
   refined solution is kept only if it improves on the coarser grid.
4. **Scale time.** As a last resort, the trajectory is uniformly slowed down by the smallest $c > 1$ for
   which all samples pass. Velocities scale with $c^{-1}$, accelerations with $c^{-2}$, and jerks with
   $c^{-3}$. `result.data.time_scaling` reports the factor, and `uniform_slowdown=False` disables this
   step.

If violations remain, the status is `ERR_LIMITS_NOT_SATISFIED`. See
[Limit enforcement settings](../design.md#limit-enforcement-settings) for sampling densities and
thresholds.

## Path-varying limits

Path-varying limits are verified with a path-position resolution
$\delta = 0.0025\,(s_{\max} - s_{\min})$:

> At each position $s$, the limit that applies is the loosest limit found within $\delta$ of
> $s$.

- **Zones wider than $2\delta$ (0.5% of the path) are always enforced.** Narrower zones can be missed.
- **At a step edge, the looser limit can apply for up to $\delta$ inside the zone.** To enforce the full
  zone, widen it by $\delta$ on each side or ramp the limit outside it, as in
  [The inspection gate](../mujoco-examples.md#the-inspection-gate).
- **Coarse grids do not reduce the resolution.** Consecutive samples are at most $2\delta$ apart in $s$.

`constraint.max_limit_ratio(trajectory)` and `limit_ratios` evaluate the limit at the exact path
position, without the $\delta$ allowance. They can report a ratio above 1.0 just inside a step edge of an
accepted trajectory. To evaluate one path position:

```python
t = trajectory.time_at_path_position(0.5015)
ratio = speed.limit_ratios(trajectory, [t]).max()
```

At a gridpoint, this returns the right-hand derivatives. At a discontinuity in acceleration or jerk,
also evaluate slightly before it.

(speed-steps-and-ramps)=

### Solve time: steps and ramps

Piecewise-constant limits solve about as fast as constant ones. The automatic grid has a gridpoint at
each step, so every interval has one bound. Steps are located from repeated scale points, or by
sampling the limit function about 1000 times, plus about 50 calls per step.

Continuously varying limits are slower. They need at least 100 intervals and denser verification. The
same holds for position-dependent custom constraints, and for steps without a gridpoint on a
user-supplied grid.

(numerical-hygiene-and-edge-cases)=

## Bounds that exclude zero

Bounds with `lower > 0` or `upper < 0` make rest infeasible, and are verified from both sides. Uniform
time scaling can violate them, so a longer `duration` can also fail with `ERR_LIMITS_NOT_SATISFIED`.
