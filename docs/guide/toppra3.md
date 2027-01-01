# TOPPRA3: jerk and torque-rate limits

`TOPPRA3` finds the fastest way to move a robot along a fixed path while
limiting jerk, which is how quickly acceleration changes. It limits joint jerk,
Cartesian tool jerk, and joint torque rate, together with the velocity,
acceleration, and torque limits that [TOPP-RA](toppra.md) handles.

Use it when sudden changes in acceleration would shake the arm, disturb the
payload, or trip the controller. Motions usually take longer than without a
jerk limit, and planning takes more time. You do not need to select it:
{py:func}`vegam.plan` uses `TOPPRA3` whenever a constraint limits jerk or torque
rate:

```python
import numpy as np
import vegam
from vegam import constraint

path = vegam.SplineInterpolator([[0.0, 0.0], [0.5, 0.8], [1.0, 0.2]], bc_type="clamped")
result = vegam.plan(
    path,
    [
        constraint.JointVelocity(2.0 * np.ones(2)),
        constraint.JointAcceleration(5.0 * np.ones(2)),
        constraint.JointJerk(30.0 * np.ones(2)),  # selects TOPPRA3
    ],
)
```

The rest of this page explains how it works. To choose jerk limits in practice,
start with the [tutorial](../tutorial.md).

## Why jerk needs a different solver

`TOPPRA3` is the second phase of [vegam's pipeline](index.md). Third-order
constraints depend on path jerk $\dddot s$ and nonlinear products of $\dot s$
and $\ddot s$:

$$
\dddot q = q' \dddot s + 3 q'' \dot s \ddot s + q''' \dot s^3 .
$$

These terms are nonlinear in TOPP-RA's $(u, x)$ variables, and
`ConstAccel`'s piecewise-constant acceleration jumps across gridpoints
(infinite jerk). When third-order constraints are present, `TOPPRA3` optimizes
the `QuinticSpline` nodal states directly with a banded nonlinear primal-dual
interior-point solver (`solver::QuinticIPM`), while delegating pure
second-order problems to `TOPPRA`.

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

## Direct band-3 nonlinear IPM

Instead of linearizing around an outer sequential linear program, `TOPPRA3`
packs all knot and collocation constraints into flat contiguous pools and
minimizes total duration $\sum_k T_k(x_k, a_k, x_{k+1}, a_{k+1})$ directly
with a primal-dual logarithmic barrier interior-point method. The approach is
inspired by [Chen & Ding (2026)](../references.md#jerk-constrained-topp-and-third-order-speed-planning),
who solve the discretized jerk-limited problem directly with a feasible
primal-dual interior-point method, banded Newton systems, and a warm start
scaled into strict feasibility. `TOPPRA3` applies these ideas to the exact
`QuinticSpline` kinematics, in both $x_k$ and $a_k$:

- **Exact second- and third-order constraints.** Second-order box limits
  (velocity, acceleration, torque, tool axis acceleration) are linear in
  $(x_k, a_k)$ at gridpoints. When `ToolCurve` is active (fast mode on
  `PiecewisePolyPath`), tool Euclidean norms (`ToolAccelerationNorm`,
  `ToolJerkNorm`) are enforced directly as smooth quadratic constraints without
  inscribed-polygon faces; strict mode and non-curve paths use canonical
  linearizations. Constraints are collocated at
  $\theta \in \{0, \tfrac{1}{3}, \tfrac{2}{3}, 1\}$ per interval when enforced
  (plus dense endpoint samples and dynamic violation samples inserted by limit
  enforcement). Refined grids in strict mode use
  $\theta \in \{0, \tfrac{1}{4}, \tfrac{1}{2}, \tfrac{3}{4}, 1\}$.
- **Band-3 / Band-5 Newton steps.** Every interval couples only
  $(x_k, a_k, x_{k+1}, a_{k+1})$, so the exact KKT Hessian has half-bandwidth 3
  (expanding to band-5 when strict mode enables the $C^3$ knot jerk-jump
  pseudo-Huber penalty) and solves in $O(N)$ time via `Band3Cholesky` /
  `Band5Cholesky` with Jacobi scaling and Gershgorin regularization fallback.
- **Exact time-scaling warm start & multigrid prolongation.** Any positive
  profile can be projected into strict interior feasibility in a single exact
  time-scaling step. When rest is infeasible, such as with positive lower
  velocity bounds or static gravity torque, `TOPPRA3` first solves without the
  limits that rest violates, then restores them with a damped Gauss-Newton
  Phase-I. If that first solve fails, Phase-I starts from the second-order
  `TOPPRA` profile. On long
  grids ($N \ge 100$), a 2-level coarse-to-fine solve prolongates an exact
  $C^2$ `QuinticSpline` warm start with zero additional robot callbacks.
- **Dynamic active working set & $O(|W|)$ local retries.** Large problems
  evaluate only near-active rows per Newton step and promote newly violated
  rows automatically. Enforcement retries update only modified knots/intervals
  and freeze unaffected regions into an $O(|W|)$ local window.

<div class="vviz" data-viz="refine"></div>

### Endpoint and breakpoint handling

Because rest-to-rest jerk-limited moves start with $s(t) - s_0 \propto t^3$
when $a_0 = 0$ and $\dddot s_0 > 0$, `TOPPRA3` geometrically halves the first
and last intervals (8 levels in strict mode; 6 in fast mode; 5 with curves, but
8 at an end where $q' = 0$) and
merges every `PiecewisePolyPath` breakpoint (where $q'''$ jumps) into the grid,
snapping interior gridpoints within `0.2` of an interval onto the breakpoint to
avoid sliver intervals.

At an endpoint where $q' = 0$ (e.g., a clamped spline with zero end tangent),
joint acceleration $\ddot q = q' a + q'' x$ vanishes at rest regardless of
$a$, so $a$ is left free. A [moving end](end-states.md) has the velocity and
acceleration of its state. Stretching a motion in time would change them, so the
optimizer then starts from a short sequence of linear programs instead of the
exact time scaling above. On a straight-line path, `TOPPRA3` matches the
closed-form 7-phase S-curve within 1%.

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
- [Chen & Ding (2026)](../references.md#jerk-constrained-topp-and-third-order-speed-planning)
  solve the nonconvex problem directly with an interior-point method over squared
  path velocities, whose Newton systems are pentadiagonal, and certify the global
  optimality of the discretized solution in linear time. Their solver inspired
  the one in `TOPPRA3`; vegam does not implement the optimality certificate.

`TOPPRA3` takes a direct band-3 nonlinear interior-point approach over the exact
`QuinticSpline` parameterization—achieving millisecond-scale solves on typical
6- and 7-DOF arms with no external LP/NLP solver dependency.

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

# Adjust IPM iteration budget or switch to strict mode (fixed at construction):
strict = vegam.PlanOptions(fast_mode=False, toppra3=vegam.TOPPRA3Options(max_iterations=80, tolerance=1e-4))
instance = algo.TOPPRA3(path, constraints, strict)
```

Continue to Phase 3 in [Limit enforcement](limit-enforcement.md).
