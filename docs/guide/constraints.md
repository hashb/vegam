# Constraints

Built-in joint, torque, and tool constraints, path-varying bounds, and custom constraints.

## Built-in constraints

The C++ classes have the same names in `vegam::constraint`. Both solvers handle second-order
constraints. Any third-order constraint selects `TOPPRA3`.

| Constraint | Order | Bounded quantity |
|---|---|---|
| {py:class}`~vegam.constraint.JointVelocity` | 2 | $\dot q$ |
| {py:class}`~vegam.constraint.JointAcceleration` | 2 | $\ddot q$ |
| {py:class}`~vegam.constraint.JointTorque` | 2 | $\tau = M(q)\ddot q + C(q, \dot q)\dot q + g(q)$ |
| {py:class}`~vegam.constraint.JointJerk` | 3 | $\dddot q$ |
| {py:class}`~vegam.constraint.JointTorqueRate` | 3 | $\dot \tau$ |
| {py:class}`~vegam.constraint.ToolVelocity`, {py:class}`~vegam.constraint.ToolAcceleration` | 2 | Components of the tool velocity or classical acceleration |
| {py:class}`~vegam.constraint.ToolJerk` | 3 | Components of the tool jerk |
| {py:class}`~vegam.constraint.ToolVelocityNorm`, {py:class}`~vegam.constraint.ToolAccelerationNorm` | 2 | Euclidean norm of the tool velocity or classical acceleration |
| {py:class}`~vegam.constraint.ToolJerkNorm` | 3 | Euclidean norm of the tool jerk |

Velocity has order 2 here because it bounds the squared path velocity $x = \dot s^2$, which is
a variable of the second-order problem.

(joint-kinematic-limits)=

## Joint velocity, acceleration, and jerk

Pass shape `(dof,)` for symmetric bounds, or `(dof, 2)` for `[lower, upper]`:

```python
import numpy as np
from vegam import constraint

limits = [
    constraint.JointVelocity(2.0 * np.ones(6)),
    constraint.JointAcceleration(np.column_stack([-4.0 * np.ones(6), 6.0 * np.ones(6)])),
    constraint.JointJerk(30.0 * np.ones(6)),
]
```

(robot-dynamics-torque-and-torque-rate)=

## Torque and torque rate

Fixed acceleration limits ignore configuration-dependent inertia, gravity, and payload. In this
simulation, a UR5e carries 5 kg with its actuator torques clamped to 45% of their rating.
Without `JointTorque`, the shoulder torque saturates and the tool drifts off the path:

<div class="vviz" data-viz="torque"></div>

vegam has no dynamics engine. Pass an inverse-dynamics callback, for example from Pinocchio,
MuJoCo, or RBDL:

```python
# inv_dyn(q, qd, qdd) -> tau, shape (dof,)
torque = constraint.JointTorque(inv_dyn, tau_lim)
```

:::{important}
Do not include friction in `inv_dyn`. The decomposition of $\tau$ into terms in $\ddot s$ and
$\dot s^2$ needs velocity terms that are quadratic in $\dot q$. Viscous friction is linear in
$\dot q$, and Coulomb friction depends on its sign. Reduce `tau_lim` by the expected friction
torque instead.
:::

Construct `JointTorqueRate` with `from_inverse_dynamics`, which differentiates `inv_dyn`
numerically, or with `from_inverse_dynamics_dot`, which takes an analytic
`inv_dyn_dot(q, qd, qdd, qddd)`.

[UR5e with Pinocchio](../cpp-examples.md#ur5e-dynamics-and-tool-limits-with-pinocchio)
is a complete example in Python and C++.

(cartesian-tool-limits)=

## Tool limits

Pass forward-kinematics callbacks that return the tool motion in the same frame and units as the
bounds:

```python
# tool_vel(q, qd) -> (6,), tool_acc(q, qd, qdd) -> (6,): linear, then angular
tool_v = constraint.ToolVelocity(tool_vel, [1.0, 1.0, 1.0], axes="x y z")
tool_a = constraint.ToolAccelerationNorm(tool_acc, 4.0, axes="x y z")
```

- Componentwise constraints take bounds of shape `(n,)` or `(n, 2)` for the `n` selected axes.
- `Norm` constraints take a scalar bound on the Euclidean norm of the selected axes.
- `axes` accepts `x`, `y`, `z` for linear and `rx`, `ry`, `rz` (or `wx`, `wy`, `wz`) for angular
  components, or integer indices.

(linearization-of-norm-constraints)=

### Linearization of norm constraints

With the `plan()` defaults on a `PiecewisePolyPath`, `TOPPRA3` usually enforces acceleration and
jerk norms exactly, as smooth quadratic constraints. `TOPPRA`, strict mode, and other path types
need linear inequalities, so the admissible disk or ball is replaced with an inscribed polytope:

- **`ToolVelocityNorm`** is always exact, because it is a bound on $x = \dot s^2$.
- **`ToolAccelerationNorm`** uses a regular polygon with `directions` edges. The default of 16
  has a maximum inradius gap of 1.9%.
- **`ToolJerkNorm`** uses a polyhedron with `directions` faces, 32 by default. Use 12, 26, 32,
  42, or 62. The gap does not shrink monotonically between these.

The approximation is conservative at the gridpoints. Limit enforcement evaluates the exact norm.

<div class="vviz" data-viz="norm"></div>

See [Tool norm constraints](../design.md#tool-norm-constraints) for the construction.

(path-varying-limits)=

## Path-varying limits

The bounds of every built-in constraint can depend on the path position $s$. Scale constant
bounds with `scale`:

```python
# Move at 30% speed in the middle of the path.
slow_zone = lambda s: 0.3 if 0.4 < s < 0.6 else 1.0
vel = constraint.JointVelocity(vlim, scale=slow_zone)
```

Or pass a callable that returns the bounds:

```python
# Approach at 0.25 m/s.
approach = constraint.ToolVelocityNorm(tool_vel, lambda s: 0.25 if s > 0.8 else 1.0, axes="x y z")
```

With a callable, joint constraints also need `dof=`, and componentwise tool constraints need
`count=` or `axes=`. `limits_at(s)` evaluates the bounds (`limit_at(s)` for norms). In C++, pass
`constraint::Limits(size, boundsFn)` or `Limits(...).scaled(scaleFn)`, and for norms a
`ScalarLimitFn` such as `scaledLimit(nominal, scaleFn)`.

:::{important}
Limit enforcement resolves path-varying bounds to $\delta = 0.25\%$ of the path. Zones wider than
$2\delta$ are always enforced, but the looser bound can apply for up to $\delta$ inside a step
edge. To cover a zone fully, widen it by $\delta$ on each side. See
[Path-varying limits](limit-enforcement.md#path-varying-limits).
:::

(custom-constraints-in-python)=

## Custom constraints

For other limits, such as coupled drives, kinetic energy, or contact wrenches, subclass
{py:class}`vegam.constraint.LinearConstraint` (C++: `vegam::LinearConstraint`). The gallery has
constraints for [suction cups](../mujoco-examples.md#dont-drop-the-box) and
[friction cones](../mujoco-examples.md#stack-on-a-tray).

Second-order constraints use toppra's canonical form. In the path acceleration $u = \ddot s$ and
the squared path velocity $x = \dot s^2$, the joint acceleration is $\ddot q = q' u + q'' x$, and a
constraint is a set of linear inequalities at each gridpoint:

$$
F\,(a\,u + b\,x + c) \le g .
$$

Callbacks receive all gridpoints at once, so that they can be vectorized. This example bounds the
combined acceleration of two coupled wrist joints:

```python
import numpy as np
import vegam
from vegam import constraint


class CoupledAcceleration(constraint.LinearConstraint):
    """Bound the combined acceleration |w . qdd| <= limit."""

    is_position_dependent = False  # the bound does not vary with s

    def __init__(self, weights, limit):
        # k = 2 inequality rows on m = 1 variable v = w . qdd = a u + b x + c
        super().__init__(nb_constraints=2, nb_variables=1, constant_f=True)
        self.weights = np.asarray(weights, dtype=float)
        self.limit = float(limit)

    def compute_inequalities(self, path, gridpoints):
        a = path(gridpoints, 1) @ self.weights
        b = path(gridpoints, 2) @ self.weights
        c = np.zeros_like(a)
        F = np.array([[1.0], [-1.0]])  # F (a u + b x + c) <= g
        g = np.array([self.limit, self.limit])
        return a, b, c, F, g

    def compute_limit_ratios(self, s, q, qd, qdd, qddd):
        # Evaluated on samples of the output trajectory; 1.0 is on the bound.
        return np.abs(qdd @ self.weights) / self.limit


result = vegam.plan(path, limits + [CoupledAcceleration([0, 0, 0, 1, 1, 0], 4.0)])
```

[`examples/custom_constraints.py`](../examples.md#writing-custom-constraints-in-python) has this
constraint, a kinetic energy bound, and a third-order constraint.

### Which method to implement

With `N` gridpoints, `m` variables (`nb_variables`), and `k` inequality rows (`nb_constraints`):

| Constraint | Method | Return values |
|---|---|---|
| Linear inequalities $F(a u + b x + c) \le g$ | `compute_inequalities(path, gridpoints)` | `a`, `b`, `c`: `(N, m)`; `F`: `(k, m)` or `(N, k, m)`; `g`: `(k,)` or `(N, k)` |
| Direct bounds on $u$ or $x$ | `compute_ubound`, `compute_xbound` | `(N, 2)`, `[lower, upper]` |
| Any combination of these | `compute_constraint_params(path, gridpoints)` | `SecondOrderParams(...)` or `(a, b, c, F, g, ubound, xbound)` |
| Third order | `compute_third_order_params(s, q, qs, qss, qsss)` | `ThirdOrderParams(...)` or `(Fa, Fb, Fc, Fe, Fd, G)` |

Third-order constraints have the canonical form

$$
F_a \dddot s + F_b \dot s \ddot s + F_c \dot s^3 + F_e \dot s + F_d \le G ,
\qquad \dddot q = q' \dddot s + 3 q'' \dot s \ddot s + q''' \dot s^3 .
$$

A constraint has one order. To bound a quantity and its rate, use two constraints.

(physical-verification-and-model-only-checks)=

### Verification on the output trajectory

`compute_limit_ratios(s, q, qd, qdd, qddd)` is optional but recommended. Limit enforcement calls it
on samples of the output trajectory. Return non-negative ratios such as $|y| / y_{\max}$, of shape
`(n,)` or `(n, quantities)`. Negative values and NaNs are rejected.

Without it, or if it returns `None` for every call, enforcement checks only the discretized
inequalities against the trajectory.

### Implementation notes

- Callbacks must be pure functions of their arguments. Solvers cache path derivatives and
  constraint coefficients, so create a [new solver](diagnostics.md#solver-objects) when captured
  data changes.
- Set `is_position_dependent = False` if the bounds do not vary with $s$. Planning is then faster.
- Set `has_static_part = True` if the quantity has a motion-independent term, such as gravity, that
  the coefficients do not show. A nonzero $F c$ is detected automatically.
- `constant_f=True` declares that `F` is the same at all gridpoints.

Rust supports custom limits through the `Constraint::tool_*` closures. See
[Rust bindings](../rust.md#variable-limits-and-robot-models).
