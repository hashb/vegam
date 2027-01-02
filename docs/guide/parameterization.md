# Path parameterization

Notation, canonical constraint forms, and the convexity of second- and third-order TOPP.

A **geometric path** $q(s)$ maps the path position $s \in [s_0, s_N]$ to a joint configuration. A
monotone **time parameterization** $s(t)$ maps time to path position. Their composition is the joint
trajectory

$$
q(t) = q(s(t)) .
$$

With $q(s)$ fixed, all joint and tool derivatives depend only on the scalar function $s(t)$ and its
derivatives. This reduces the $n$-DOF optimal control problem to a phase-plane problem in
$(s, \dot s)$ ([Bobrow, Dubowsky, & Gibson, 1985](../references.md#foundations-of-topp-and-topp-ra);
[Shin & McKay, 1985](../references.md#foundations-of-topp-and-topp-ra)).

## Chain rule up to third order

Primes denote $\mathrm{d}/\mathrm{d}s$ and dots denote $\mathrm{d}/\mathrm{d}t$:

$$
\dot q = q' \dot s, \qquad
\ddot q = q' \ddot s + q'' \dot s^2, \qquad
\dddot q = q' \dddot s + 3 q'' \dot s \ddot s + q''' \dot s^3 .
$$

The same expansion applies to the tool position $p(s)$.

## Canonical linear constraints

### Second-order constraints

Define the **path acceleration** $u = \ddot s$ and the **squared path velocity**
$x = \dot s^2$, as in [Pham & Pham (2018)](../references.md#foundations-of-topp-and-topp-ra).
At fixed $s$, second-order kinematic and rigid-body dynamic constraints are linear in $(u, x)$:

$$
F(s)\,\bigl(a(s)\,u + b(s)\,x + c(s)\bigr) \le g(s) .
$$

| Constraint | Canonical form in $(u, x)$ |
|---|---|
| Joint velocity $\lvert \dot q_j \rvert \le v_j$ | $(q'_j)^2 x \le v_j^2$ |
| Joint acceleration $\lvert \ddot q_j \rvert \le a_j$ | $-a_j \le q'_j u + q''_j x \le a_j$ |
| Joint torque $\tau = M(q)\ddot q + C(q, \dot q)\dot q + g(q)$ | $M q' u + \bigl(M q'' + C(q, q') q'\bigr) x + g$ within bounds |
| Tool velocity and acceleration | Same linear form through the tool Jacobian and its derivative |

The variables are coupled by $\mathrm{d}x/\mathrm{d}s = 2u$, so $x(s)$ is piecewise linear for piecewise
constant $u$.

### Third-order constraints

Joint jerk, tool jerk, and torque rate take the form

$$
F_a(s)\,\dddot s + F_b(s)\,(\dot s \ddot s) + F_c(s)\,\dot s^3 + F_e(s)\,\dot s + F_d(s) \le G(s) .
$$

The linear $\dot s$ term covers rates of configuration-dependent quantities, such as the derivative of
the gravity torque in `JointTorqueRate`.

(why-third-order-planning-is-fundamentally-harder)=

## Why third-order TOPP is harder

The traversal time is

$$
T = \int_{s_0}^{s_N} \frac{\mathrm{d}s}{\dot s(s)} = \int_{s_0}^{s_N} \frac{\mathrm{d}s}{\sqrt{x(s)}} .
$$

**Second-order TOPP is convex**
([Verscheure et al., 2009](../references.md#foundations-of-topp-and-topp-ra)). The integrand
$1/\sqrt{x}$ is convex for $x > 0$, and the constraints are linear. Minimizing $T$ is equivalent to
maximizing $x(s)$ pointwise over the states from which rest at $s_N$ is reachable.
[TOPP-RA](toppra.md) exploits this with one backward and one forward pass.

**Third-order TOPP is nonconvex** in general
([Consolini & Locatelli, 2024](../references.md#jerk-constrained-topp-and-third-order-speed-planning)),
because of the bilinear term $\dot s \ddot s$ and the cubic term $\dot s^3$. A pointwise greedy choice of
$x$ is no longer optimal, so [TOPPRA3](toppra3.md) optimizes all gridpoint states jointly.

## Querying the trajectory

A {py:class}`~vegam.Parameterizer` evaluates $q(t)$, $s(t)$, their derivatives, and the inverse $t(s)$:

```python
result = vegam.plan(path, constraints)
assert result.ok, result.data.message
traj = result.trajectory

ts = np.linspace(0, traj.duration, 500)
q, qd, qdd, qddd = traj.eval_derivatives(ts)  # shape (500, dof)
s, sd, sdd, sddd = traj.eval_path_position(ts)  # s(t) and its time derivatives
t_mid = traj.time_at_path_position(0.5)  # arrival time [s] at s = 0.5
```

In C++, these methods are `evalDerivatives`, `evalPathPosition`, and
`timeAtPathPosition`.

### Real-time control loops in C++

`tryEvalDerivativesSingle` is `noexcept` and writes into preallocated buffers. It does not allocate for
the built-in trajectories on a `PiecewisePolyPath`. On invalid input, such as a `NaN` time or a buffer of
the wrong size, it returns `false` and leaves the buffers unchanged:

```cpp
// Before the loop starts:
Vector q(traj->configSize()), qd(traj->dof()), qdd(traj->dof()), qddd(traj->dof());
Eigen::Index hint = 0;  // makes the lookup O(1) on sequential ticks

// On every tick:
if (!traj->tryEvalDerivativesSingle(t, q, qd, qdd, qddd, &hint)) {
  // handle the error
}
```

- `tryEvalInto` does the same for one derivative order.
- `evalDerivativesSingle` and `evalInto` throw `std::invalid_argument` on invalid input instead.
- Release the last pointer to a trajectory outside the real-time thread, because that deallocates.
- A custom `GeometricPath` must override the single-point `evalInto` without allocating.

In Rust, use [`try_eval_derivatives_into` / `eval_derivatives_into`](../rust.md#reading-the-trajectory) (or single-order `try_eval_into` / `eval_into`).
