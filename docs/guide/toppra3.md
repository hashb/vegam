# TOPPRA3: jerk and torque-rate limits

`algorithm::TOPPRA3` solves TOPP with third-order constraints on joint jerk, tool jerk, and joint torque
rate. It also supports the second-order constraints of [TOPPRA](toppra.md). Bounding jerk and torque
rate reduces vibration, payload disturbance, and controller tracking errors, at the cost of a longer trajectory
and a longer solve.

{py:func}`vegam.plan` selects it when any constraint is third-order:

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

See [Path parameterization](parameterization.md) for the notation.

(why-jerk-needs-a-different-solver)=

## Why TOPP-RA does not extend to jerk

The third-order chain rule

$$
\dddot q = q' \dddot s + 3 q'' \dot s \ddot s + q''' \dot s^3 ,
$$

is nonlinear in the TOPP-RA variables $(u, x)$. The piecewise-constant $\ddot s$ of TOPP-RA also jumps at
gridpoints, which is an unbounded jerk.

(smooth-quintic-parameterization)=

## Quintic parameterization

The decision variables are the squared path velocity $x_k = \dot s_k^2$ and the path acceleration
$a_k = \ddot s_k$ at every gridpoint. Adjacent intervals share both, so $\ddot s$ is continuous.

On interval $k$, $\dot s(t)$ is the cubic Hermite polynomial through $(\sqrt{x_k}, a_k)$ and
$(\sqrt{x_{k+1}}, a_{k+1})$. The condition $\int_0^{T_k} \dot s\,\mathrm{d}t = \Delta_k = s_{k+1} - s_k$ gives the
interval duration in closed form:

$$
T_k = \frac{2\,\Delta_k}{\beta + \sqrt{\beta^2 + 4 \alpha \Delta_k}}, \qquad
\beta = \frac{\sqrt{x_k} + \sqrt{x_{k+1}}}{2}, \qquad
\alpha = \frac{a_k - a_{k+1}}{12} .
$$

The output is a `parameterizer::QuinticSpline` with $C^2$ $s(t)$. On a $C^2$ path, joint acceleration is
continuous, and jerk is finite and piecewise continuous, with jumps at gridpoints and path
breakpoints.

On a straight line, the duration is within 1% of the closed-form 7-phase S-curve.

(direct-band-3-nonlinear-ipm)=

## Direct banded interior-point method

`TOPPRA3` minimizes $\sum_k T_k(x_k, a_k, x_{k+1}, a_{k+1})$ directly with a primal-dual interior-point
method, without an outer sequential linearization. Constraints are collocated at relative positions
$\theta \in \{0, \tfrac13, \tfrac23, 1\}$ in each interval, or
$\{0, \tfrac14, \tfrac12, \tfrac34, 1\}$ on refined grids in strict mode.

<div class="vviz" data-viz="refine"></div>

- **Banded Newton steps.** Each interval couples only $(x_k, a_k, x_{k+1}, a_{k+1})$, so the KKT Hessian has
  half-bandwidth 3 and factorizes in $O(N)$.
- **Exact norm constraints.** In fast mode on a `PiecewisePolyPath`, tool acceleration and jerk norms are
  smooth quadratic constraints. Otherwise, they are
  [linearized with inscribed polytopes](../design.md#tool-norm-constraints).
- **Time-scaling warm start.** If rest is strictly feasible, uniform time scaling moves any positive
  profile into the strict interior in one step. If rest is infeasible, for example because of static
  gravity torque or a positive lower velocity bound, the solver first drops the constraints that rest
  violates and restores them with a damped Gauss-Newton Phase I.
- **Two-level multigrid.** For $N \ge 100$, a coarse-grid solution is prolongated to the full grid as a
  warm start, without additional model callbacks.
- **Grid grading.** A jerk-limited start from rest has $s(t) - s_0 \propto t^3$, so the first and last
  intervals are halved repeatedly. Path breakpoints, where $q'''$ jumps, are always gridpoints.

See [`solver::QuinticIPM`](../design.md#solver-quinticipm-and-toppra3-hot-paths) for the implementation.

A [moving end](end-states.md) keeps the velocity and acceleration of its state. Stretching a
motion in time would change them. With a moving end, the optimizer starts from a short sequence of
linear programs instead of uniform time scaling.

(relation-to-jerk-constrained-topp-literature)=

## Related work

The solver is inspired by
[Chen & Ding (2026)](../references.md#jerk-constrained-topp-and-third-order-speed-planning), who solve the
discretized nonconvex problem over squared path velocities with a pentadiagonal primal-dual
interior-point method, and certify global optimality in linear time. `TOPPRA3` applies the approach to
the exact `QuinticSpline` kinematics in both $x_k$ and $a_k$. It does not compute the certificate, so
its solution is a local optimum.

Other approaches are sequential optimization
([Consolini et al., 2022](../references.md#jerk-constrained-topp-and-third-order-speed-planning))
and sampling-based TOPP
([Huang et al., 2023](../references.md#jerk-constrained-topp-and-third-order-speed-planning)).
[Lee et al. (2024)](../references.md#jerk-constrained-topp-and-third-order-speed-planning) evaluate
jerk-constrained planning on industrial manipulators.

(using-toppra3-directly)=

## Using `TOPPRA3` directly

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
