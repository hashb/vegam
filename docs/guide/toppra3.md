# TOPPRA3: jerk and torque-rate limits

Phase 2 extends time-optimal path parameterization to third-order
constraints—joint jerk, Cartesian tool jerk, and joint torque rate—which
depend on path jerk $\dddot s$ and nonlinear products of $\dot s$ and
$\ddot s$:

$$
\dddot q = q' \dddot s + 3 q'' \dot s \ddot s + q''' \dot s^3 .
$$

These terms are nonlinear in TOPP-RA's $(u, x)$ variables, and
`ConstAccel`'s piecewise-constant acceleration jumps across gridpoints
(infinite jerk). `TOPPRA3` warm-starts from the second-order `TOPPRA` profile
and refines it via banded sequential linear programming (SLP).

## Smooth quintic parameterization

At each gridpoint $s_k$, `TOPPRA3` optimizes squared path velocity
$x_k = \dot s_k^2$ and path acceleration $a_k = \ddot s_k$ jointly,
interleaved as $(x_0, a_0, x_1, a_1, \dots)$, so adjacent intervals share both
$\dot s_k$ and $\ddot s_k$.

On grid interval $[s_k, s_{k+1}]$ of length $\Delta_k = s_{k+1} - s_k$, the
path velocity $\dot s(t)$ is the unique cubic Hermite polynomial matching
$(\sqrt{x_k}, a_k)$ and $(\sqrt{x_{k+1}}, a_{k+1})$ over duration $T_k$.
Requiring $\int_0^{T_k} \dot s(t)\,\mathrm{d}t = \Delta_k$ yields the
closed-form interval duration

$$
T_k = \frac{2\,\Delta_k}{\beta + \sqrt{\beta^2 + 4 \alpha \Delta_k}}, \qquad
\beta = \frac{\sqrt{x_k} + \sqrt{x_{k+1}}}{2}, \qquad
\alpha = \frac{a_k - a_{k+1}}{12} .
$$

Integrating $\dot s(t)$ produces the default `parameterizer::QuinticSpline`
trajectory: $s(t)$ is $C^2$ (matching $s_k, \dot s_k, \ddot s_k$ at every
gridpoint), so on a $C^2$ geometric path $q(t)$ has continuous joint
acceleration and finite, piecewise-continuous jerk (jerk may jump across
gridpoints and path breakpoints).

## Linearized subproblem and regularization

Each SLP iteration linearizes the objective and constraints about the current
iterate within an adaptive trust region:

- **Third-order constraints.** Joint jerk and general third-order rows
  $F_a \dddot s + F_b (\dot s \ddot s) + F_c \dot s^3 + F_e \dot s + F_d \le G$
  are enforced at collocation points on every interval—3 per interior
  interval, and 17 decaying geometrically to 3 on the first and last
  intervals where jerk varies most rapidly. Substituting the closed-form
  expressions for $\dot s, \ddot s, \dddot s$ and sample position $s$ yields a
  tangent linearization $q' N + T_k P \le j_{\lim} T_k$ with second-order
  linearization error.
- **Continuous velocity hull.** `TOPPRA3` bounds the cubic path velocity over
  each interval using its four Bernstein control points
  $(v_0,\; v_0 + a_0 T/3,\; v_1 - a_1 T/3,\; v_1)$, linearizing $w(s)$ across
  the interval with curvature estimation to suppress inter-gridpoint velocity
  overshoot.
- **Exact second-order constraints.** Second-order bounds are enforced
  directly at gridpoints (using $a_k$) and interior collocation points via a
  batched derivative cache rather than inheriting Phase 1's interpolated stage
  rows or controllable sets (which would add discretization conservatism). For
  affine constraints with static loads such as gravity torque, feasibility
  tolerance is measured in positive dynamic headroom only.
- **L1 smoothness regularization.** Because interval durations depend on
  gridpoint accelerations only through differences $a_k - a_{k+1}$, an
  unregularized profile can oscillate at the grid period where jerk limits are
  slack. `TOPPRA3` adds L1 penalties $T + T_0\,(\lambda_j V + \lambda_a R)$:
  - $V$ (fixed weight `3e-4`): L1 total variation of joint jerk due to path
    jerk $\dddot s$ in units of the jerk limits (gridpoint jumps weighted
    `1.0`, interior ramps weighted `0.5`, excluding purely geometric
    $\Delta(q''') \dot s^3$ jumps at path breakpoints).
  - $R$ (fixed weight `1.2e-3`): L1 path-acceleration ripple (peak deviation of
    quadratic $\ddot s$ from linear interpolation between gridpoints).

  Unlike L2 penalties, L1 regularization suppresses chatter without rounding
  bang-bang switches and keeps every subproblem a banded LP.

Every interval constraint couples at most 4 consecutive variables and every L1
term couples at most 6, so [`solver::BandedLP`](../design.md#solver-banded-lp)
eliminates L1 auxiliary variables in closed form and executes each
interior-point step in $O(\text{rows} + N)$ time.

<div class="vviz" data-viz="refine"></div>

## Two-phase SLP loop

Refinement proceeds in two stages:

1. **Continuation to feasibility.** The second-order warm start typically
   violates third-order limits. The solver relaxes violated third-order bounds
   by the measured violation divided by a fixed factor of `4` per step until
   feasible.
2. **Duration minimization.** Once feasible, the solver minimizes total
   duration under the actual limits using an exact merit function
   $C\,(1 + \max(0, V - \text{tol}_V))$, adaptive trust-region updates,
   guarded backtracking (`1/2 .. 1/32`) on rejected near-convergent improving
   steps, and an elastic L1 hinge fallback if a hard subproblem is infeasible.

Typical trajectories converge in 3–5 LPs.

### Endpoint and breakpoint handling

Because rest-to-rest jerk-limited moves start with $s(t) - s_0 \propto t^3$
when $a_0 = 0$ and $\dddot s_0 > 0$, `TOPPRA3` geometrically halves the first
and last intervals (8 levels) and merges every `PiecewisePolyPath` breakpoint
(where $q'''$ jumps) into the grid, snapping interior gridpoints within `0.2`
of an interval onto the breakpoint to avoid sliver intervals.

At an endpoint where $q' = 0$ (e.g., a clamped spline with zero end tangent),
joint acceleration $\ddot q = q' a + q'' x$ vanishes at rest regardless of
$a$, so $a$ is left free and the initial profile is capped by the joint-space
S-curve $s(t) \propto t^{1.5}$. On a straight-line path, `TOPPRA3` matches the
closed-form 7-phase S-curve within 1%.

Because SLP optimizes a local trust-region approximation, excessively dense
grids (thousands of intervals) can slow convergence and slightly worsen
durations. Start from the default proposed grid and verify duration when
increasing resolution.

## Relation to jerk-constrained TOPP literature

Jerk-constrained time-optimal path parameterization has been studied through
several complementary lenses:

- [Consolini, Locatelli, & Minari (2022)](../references.md#jerk-constrained-topp-and-third-order-speed-planning)
  introduced a sequential algorithm for jerk-limited speed planning, and
  [Consolini & Locatelli (2024)](../references.md#jerk-constrained-topp-and-third-order-speed-planning)
  analyzed the nonconvexity of the minimum-time jerk-constrained problem.
- [Huang et al. (2023, S-TOPP)](../references.md#jerk-constrained-topp-and-third-order-speed-planning)
  proposed sampling-based time-optimal path parameterization with jerk
  constraints (and inspired the liquid-sloshing benchmark in
  [Don't spill the drink](../mujoco-examples.md#dont-spill-the-drink)).
- [Lee et al. (2024, ICRA)](../references.md#jerk-constrained-topp-and-third-order-speed-planning)
  evaluated jerk-constrained time-optimal trajectory planning performance on
  industrial manipulators.

`TOPPRA3` takes a direct banded-SLP approach over the exact `QuinticSpline`
parameterization with L1 total-variation regularization and closed-form
interior-point elimination—achieving millisecond-scale solves on typical
6- and 7-DOF arms with no external LP solver dependency.

## Using `TOPPRA3` directly

{py:func}`vegam.plan` selects `TOPPRA3` automatically whenever a third-order
constraint is present. Instantiate `TOPPRA3` directly to inspect intermediate
data or configure {py:class}`~vegam.TOPPRA3Options`:

```python
import vegam
import vegam.algorithm as algo

instance = algo.TOPPRA3(path, constraints)
traj = instance.compute_trajectory()  # returns parameterizer.QuinticSpline, or None

instance.problem_data.path_accelerations  # optimized path accelerations a_k at gridpoints

# Adjust SLP iteration budget or enable fast mode explicitly (fixed at construction):
fast = vegam.PlanOptions(fast_mode=True, toppra3=vegam.TOPPRA3Options(max_iterations=25, tolerance=5e-4))
instance = algo.TOPPRA3(path, constraints, fast)
```

Continue to Phase 3 in [Limit enforcement](limit-enforcement.md).
