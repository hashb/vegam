# Path parameterization

Time-optimal path parameterization (TOPP) decouples path geometry from timing:
a **geometric path** $q(s)$ maps scalar path position $s \in [s_0, s_N]$
(typically $[0, 1]$) to joint configuration, and a monotone **time
parameterization** $s(t)$ maps time $t \in [0, T]$ to path position. Composing
them produces the joint trajectory

$$
q(t) = q(s(t)) .
$$

The **path velocity** $\dot s = \mathrm{d}s/\mathrm{d}t \ge 0$ (in
$\mathrm{s}^{-1}$ for a normalized path) scales the local path tangent $q'(s)$
to yield joint velocities.

<div class="vviz" data-viz="ur5e"></div>

## Chain rule up to third order

Writing primes ($q', q'', q'''$) for path derivatives $\mathrm{d}/\mathrm{d}s$
and dots ($\dot q, \ddot q, \dddot q$) for time derivatives
$\mathrm{d}/\mathrm{d}t$, the chain rule gives

$$
\dot q = q' \dot s, \qquad
\ddot q = q' \ddot s + q'' \dot s^2, \qquad
\dddot q = q' \dddot s + 3 q'' \dot s \ddot s + q''' \dot s^3 .
$$

Because $q(s)$ is fixed, every joint-space and Cartesian derivative depends on
the single scalar function $s(t)$ and its time derivatives rather than on all
$n$ joint trajectories independently—reducing an $n$-DOF optimal control
problem to a 1D phase-plane problem. This decoupling originates with
[Bobrow, Dubowsky, & Gibson (1985)](../references.md#foundations-of-topp-and-topp-ra)
and [Shin & McKay (1985)](../references.md#foundations-of-topp-and-topp-ra).

## Canonical linear constraints

### Second-order form in $(u, x)$

Following TOPP-RA
([Pham & Pham, 2018](../references.md#foundations-of-topp-and-topp-ra)), define
**path acceleration** $u = \ddot s$ and **squared path velocity**
$x = \dot s^2$. Because $\mathrm{d}x/\mathrm{d}s = 2u$, $x(s)$ evolves linearly
in $s$ wherever $u$ is piecewise constant. At any fixed $s$, second-order
kinematic and rigid-body dynamic constraints reduce to linear inequalities in
$(u, x)$:

$$
F(s)\,\bigl(a(s)\,u + b(s)\,x + c(s)\bigr) \le g(s) .
$$

| Constraint | Canonical form in $(u, x)$ |
|---|---|
| Joint velocity $\lvert \dot q_j \rvert \le v_j$ | $(q'_j)^2 x \le v_j^2$ |
| Joint acceleration $\lvert \ddot q_j \rvert \le a_j$ | $-a_j \le q'_j u + q''_j x \le a_j$ |
| Joint torque $\tau = M(q)\ddot q + C(q, \dot q)\dot q + g(q)$ | $M q' u + \bigl(M q'' + C(q, q') q'\bigr) x + g$ within bounds |
| Tool velocity and acceleration | Same linear form through the tool Jacobian and its derivative |

### Third-order form in $(\dddot s, \dot s \ddot s, \dot s^3, \dot s)$

Third-order constraints—joint jerk, Cartesian tool jerk, and joint torque
rate—take the canonical form

$$
F_a(s)\,\dddot s + F_b(s)\,(\dot s \ddot s) + F_c(s)\,\dot s^3 + F_e(s)\,\dot s + F_d(s) \le G(s) .
$$

*(The linear $\dot s$ term captures motion-dependent rates proportional to
$\dot q$, such as the time derivative of static or configuration-dependent
forces in `JointTorqueRate`.)*

## Why third-order planning is fundamentally harder

Traversal duration over $s \in [s_0, s_N]$ is

$$
T = \int_{s_0}^{s_N} \frac{\mathrm{d}s}{\dot s(s)} = \int_{s_0}^{s_N} \frac{\mathrm{d}s}{\sqrt{x(s)}} .
$$

- **Second-order TOPP is convex.** As
  [Verscheure et al. (2009)](../references.md#foundations-of-topp-and-topp-ra)
  showed, minimizing $T$ over $x(s)$ and $u(s)$ with $x' = 2u$ and linear
  second-order inequalities is a convex optimization problem (since
  $1/\sqrt{x}$ is convex for $x > 0$). Minimizing $T$ is equivalent to
  maximizing $x(s)$ pointwise along the path while staying inside the set of
  states that can reach rest at $s_N$. [TOPP-RA](toppra.md) exploits this
  structure directly via backward reachability and a greedy forward pass.
- **Third-order TOPP is nonconvex.** Adding jerk or torque-rate bounds
  introduces the bilinear term $\dot s \ddot s$ and the cubic term $\dot s^3$
  alongside $\dddot s$. As analyzed by
  [Consolini & Locatelli (2024)](../references.md#jerk-constrained-topp-and-third-order-speed-planning),
  jerk-constrained minimum-time speed planning is not convex in general.
  [TOPPRA3](toppra3.md) therefore optimizes the `QuinticSpline` nodal states
  directly with a banded nonlinear primal-dual interior-point solver
  (`solver::QuinticIPM`), inspired by
  [Chen & Ding (2026)](../references.md#jerk-constrained-topp-and-third-order-speed-planning),
  using exact time-scaling and multigrid warm starts.
  When rest is infeasible, it starts from a solve without the limits that rest
  violates (or from a second-order seed if that fails) and restores feasibility
  with a Phase-I step.

## Querying the trajectory

A {py:class}`~vegam.Parameterizer` stores both $q(s)$ and $s(t)$ and exposes
joint derivatives, the scalar time parameterization $s(t)$, and its inverse
$t(s)$:

```python
result = vegam.plan(path, constraints)
assert result.ok, result.data.message
traj = result.trajectory

ts = np.linspace(0, traj.duration, 500)
q, qd, qdd, qddd = traj.eval_derivatives(ts)  # shape (500, dof)
s, sd, sdd, sddd = traj.eval_path_position(ts)  # s(t) and its time derivatives
t_mid = traj.time_at_path_position(0.5)  # arrival time [s] at s = 0.5
```

In C++, the corresponding `vegam::Parameterizer` methods are
`evalDerivatives`, `evalPathPosition`, and `timeAtPathPosition`.

### Real-time control loops in C++

Inside a control loop, use `tryEvalDerivativesSingle` (or `tryEvalInto` for one
derivative order). Both are `noexcept`, write into buffers that you size
beforehand, and do not allocate memory for the built-in trajectories on a
`PiecewisePolyPath`. On invalid input, such as a `NaN` time or a buffer of the
wrong size, they return `false` and leave the buffers unchanged:

```cpp
// Before the loop starts:
Vector q(traj->configSize()), qd(traj->dof()), qdd(traj->dof()), qddd(traj->dof());
Eigen::Index hint = 0;  // makes the lookup O(1) on sequential ticks

// On every tick:
if (!traj->tryEvalDerivativesSingle(t, q, qd, qdd, qddd, &hint)) {
  // handle the error
}
```

`evalDerivativesSingle` and `evalInto` do the same but throw
`std::invalid_argument` on invalid input. Release the last pointer to a
trajectory outside the real-time thread, since that frees memory. A custom
`GeometricPath` must override the single-point `evalInto` without allocating. In
Rust, use [`try_eval_derivatives_into` / `eval_derivatives_into`](../rust.md#quickstart-plan-and-sample-a-move)
(or single-order `try_eval_into` / `eval_into`).

## Next steps

Continue to Phase 1 in [TOPP-RA: reachability analysis](toppra.md).
