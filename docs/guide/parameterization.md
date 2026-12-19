# Path parameterization

Time-optimal path parameterization (TOPP) decouples path geometry from timing:
a **geometric path** $q(s)$ maps scalar path position $s \in [s_0, s_N]$
(typically $[0, 1]$) to joint configuration, and a monotone **time
parameterization** $s(t)$ maps time $t \in [0, T]$ to path position. Composing
them yields the time-parameterized joint trajectory

$$
q(t) = q(s(t)) .
$$

The **path velocity** $\dot s = \mathrm{d}s/\mathrm{d}t \ge 0$ (in
$\mathrm{s}^{-1}$ for a normalized path) scales the local path tangent $q'(s)$
to produce joint velocities.

<div class="vviz" data-viz="ur5e"></div>

## Canonical linear constraints in $(u, x)$

Writing primes ($q', q'', q'''$) for path derivatives $\mathrm{d}/\mathrm{d}s$
and dots ($\dot q, \ddot q, \dddot q$) for time derivatives
$\mathrm{d}/\mathrm{d}t$, the chain rule gives

$$
\dot q = q' \dot s, \qquad
\ddot q = q' \ddot s + q'' \dot s^2, \qquad
\dddot q = q' \dddot s + 3 q'' \dot s \ddot s + q''' \dot s^3 .
$$

Following TOPP-RA, define **path acceleration** $u = \ddot s$ and **squared
path velocity** $x = \dot s^2$. Since $\mathrm{d}x/\mathrm{d}s = 2u$, $x$
evolves linearly in $s$ under piecewise-constant $u$. At any fixed $s$,
second-order kinematic and rigid-body dynamic constraints reduce to linear
inequalities in $(u, x)$:

| Constraint | Form in $(u, x)$ |
|---|---|
| Joint velocity $\lvert \dot q_j \rvert \le v_j$ | $(q'_j)^2 x \le v_j^2$ |
| Joint acceleration $\lvert \ddot q_j \rvert \le a_j$ | $-a_j \le q'_j u + q''_j x \le a_j$ |
| Joint torque $\tau = M(q)\ddot q + C(q, \dot q)\dot q + g(q)$ | $M q' u + \bigl(M q'' + C(q, q') q'\bigr) x + g$ within bounds |
| Tool velocity and acceleration | Same linear form through the tool Jacobian and its derivative |

Third-order limits (joint jerk, tool jerk, joint torque rate) involve
$\dddot s$ and $\dot s \ddot s$ and are solved by [TOPPRA3](toppra3.md).

## Time optimality

Traversal duration over $s \in [s_0, s_N]$ is

$$
T = \int_{s_0}^{s_N} \frac{\mathrm{d}s}{\dot s(s)} = \int_{s_0}^{s_N} \frac{\mathrm{d}s}{\sqrt{x(s)}} .
$$

Minimizing $T$ is equivalent to maximizing $x(s)$ pointwise along the path
while remaining within the set of states from which the terminal boundary
condition $x(s_N) = 0$ is reachable. [TOPP-RA](toppra.md) computes these
controllable sets in a backward pass and selects the maximum admissible
control in a greedy forward pass.

## Querying the trajectory

A {py:class}`~vegam.Parameterizer` stores both $q(s)$ and $s(t)$ and supports
evaluating joint derivatives, the time parameterization $s(t)$ itself, and its
inverse $t(s)$:

```python
result = vegam.plan(path, constraints)
assert result.ok, result.data.message
traj = result.trajectory

ts = np.linspace(0, traj.duration, 500)
q, qd, qdd, qddd = traj.eval_derivatives(ts)  # shape (500, dof)
s, sd, sdd, sddd = traj.eval_path_position(ts)  # s(t) and its time derivatives
t_mid = traj.time_at_path_position(0.5)  # arrival time [s] at s = 0.5
```

In C++, the corresponding `vegam::Parameterizer` methods are `evalDerivatives`,
`evalPathPosition`, and `timeAtPathPosition`.
