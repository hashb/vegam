# Constraints

vegam provides joint-space and Cartesian tool constraints up to third order
(jerk and torque rate), path-varying limits on all built-in constraints, and a
canonical `LinearConstraint` base class for custom constraints in C++ and
Python.

## Built-in constraints

A constraint's **order** determines solver selection. Both `TOPPRA` and
`TOPPRA3` accept second-order constraints (velocity constraints have order 2
because they bound squared path velocity $x = \dot s^2$ in the second-order
model). Any third-order constraint causes {py:func}`vegam.plan` to select
`TOPPRA3`. The C++ classes share the same names under `vegam::constraint`.

| Constraint | Order | Bounded quantity |
|---|---|---|
| {py:class}`~vegam.constraint.JointVelocity` | 2 | Joint velocity $\dot q$ |
| {py:class}`~vegam.constraint.JointAcceleration` | 2 | Joint acceleration $\ddot q$ |
| {py:class}`~vegam.constraint.JointTorque` | 2 | Joint torque $\tau = M(q)\ddot q + C(q, \dot q)\dot q + g(q)$ |
| {py:class}`~vegam.constraint.JointJerk` | 3 | Joint jerk $\dddot q$ |
| {py:class}`~vegam.constraint.JointTorqueRate` | 3 | Joint torque rate $\dot \tau$ (`from_inverse_dynamics[_dot]` or keyword-only `inv_dyn` / `inv_dyn_dot` + `tau_dot_lim`) |
| {py:class}`~vegam.constraint.ToolVelocity`, {py:class}`~vegam.constraint.ToolAcceleration` | 2 | Selected Cartesian components of tool velocity or classical acceleration |
| {py:class}`~vegam.constraint.ToolJerk` | 3 | Selected Cartesian components of tool jerk |
| {py:class}`~vegam.constraint.ToolVelocityNorm`, {py:class}`~vegam.constraint.ToolAccelerationNorm` | 2 | Euclidean norm of tool velocity or classical acceleration |
| {py:class}`~vegam.constraint.ToolJerkNorm` | 3 | Euclidean norm of tool jerk |

For $n$ bounded components ($n = \text{dof}$ for joint constraints, or the
number of selected axes for tool constraints), pass shape `(n,)` for symmetric
limits `[-lim, +lim]` or `(n, 2)` for signed `[lower, upper]` bounds.

## Robot-dependent constraints (torque and tool limits)

Supply inverse-dynamics or forward-kinematics callbacks from your robot model
library. Tool callbacks must return quantities in the same frame and units as
the limits.

```python
from vegam import constraint

# Dynamics callback: inv_dyn(q, qd, qdd) -> (dof,)
torque = constraint.JointTorque(inv_dyn, tau_lim)

# Tool callbacks: tool_vel(q, qd) -> (6,), tool_acc(q, qd, qdd) -> (6,)
tool_v = constraint.ToolVelocity(tool_vel, [1.0, 1.0, 1.0], axes="x y z")
tool_a = constraint.ToolAccelerationNorm(tool_acc, 4.0, axes="x y z")
```

For `Tool*` constraints, `axes` accepts space- or comma-separated names
(`x`, `y`, `z` for linear axes 0–2; `rx`, `ry`, `rz` or `wx`, `wy`, `wz` for
angular axes 3–5) or explicit integer indices.

:::{note}
`JointTorque` requires `inv_dyn(q, qd, qdd)` to compute rigid-body inverse
dynamics $M(q)\ddot q + C(q, \dot q)\dot q + g(q)$ whose velocity terms are
quadratic in $\dot q$. Do not fold friction into `inv_dyn`: a term that is
linear in $\dot q$ or depends on its sign breaks that decomposition. vegam does
not model friction, since it is rarely known well and drifts as the joints warm
up. Lower `tau_lim` by the friction torque you expect instead.
:::

### Torque saturation example

Fixed joint velocity and acceleration limits neglect configuration-dependent
inertia and gravity. Below, a UR5e carries a 5 kg payload with actuator torque
clamped at 45% of rated capacity. Without `JointTorque`, shoulder torque
saturates and the tool drifts off the path; adding `JointTorque` respects the
actuator limits and preserves tracking accuracy.

<div class="vviz" data-viz="torque"></div>

See [UR5e dynamics and tool limits with Pinocchio](../cpp-examples.md#ur5e-dynamics-and-tool-limits-with-pinocchio)
for complete Python and C++ callback setups.

## Path-varying limits

Every built-in constraint supports bounds as a function of path position $s$.
Pass a callable directly (with `dof=` on joint constraints or `count=` / `axes=`
on tool constraints), a scalar callable for norm constraints, or scale constant
bounds with `scale=fn`:

```python
# Cap speed to 30% over s in (0.4, 0.6):
slow_zone = lambda s: 0.3 if 0.4 < s < 0.6 else 1.0
vel = constraint.JointVelocity(vlim, scale=slow_zone)

# Cap linear tool speed on final approach:
approach = constraint.ToolVelocityNorm(tool_vel, lambda s: 0.25 if s > 0.8 else 1.0, axes="x y z")
```

**Narrow zones and step changes can fall between samples.** Because callbacks
are evaluated at gridpoints and verification samples, a short zone can be
skipped entirely and violations near step edges can be missed; see
[Limit enforcement](limit-enforcement.md#path-varying-limits).

Query evaluated limits at any path position with `limits_at(s)` (or
`limit_at(s)` on norm constraints). In C++, componentwise constraints take a
`constraint::Limits`: a vector (symmetric), `Limits(lower, upper)`,
`Limits(size, boundsFn)`, or `Limits(...).scaled(scaleFn)`. Norm constraints take
a number or a `ScalarLimitFn` such as `scaledLimit(nominal, scaleFn)`.

## Linearization of norm constraints

Euclidean norm limits $\|v\|_2 \le v_{\max}$ are converted to linear
inequalities as follows:

- `ToolVelocityNorm` is **exact**: $\|v'\|_2 \dot s \le v_{\max}$ maps directly
  to an upper bound on $x = \dot s^2$.
- `ToolAccelerationNorm` projects tool acceleration onto the 2D plane spanned
  by $(A, B)$ and inscribes a regular polygon of `directions` edges (default 16)
  inside the admissible disk.
- `ToolJerkNorm` projects tool jerk into its (at most 3D) span and inscribes a
  polyhedron of `directions` faces (default 32).

The inscribed polytope is an inner approximation (conservative at each
gridpoint), while output verification evaluates the exact Euclidean norm
between gridpoints. For 3D `ToolJerkNorm`, recommended `directions` counts are
12, 26, 32, 42, and 62 (increasing `directions` arbitrarily does not
monotonically shrink the inradius gap).

<div class="vviz" data-viz="norm"></div>

(custom-constraints-in-python)=

## Custom constraints

For application-specific constraints—such as coupled differential drives,
kinetic energy bounds, suction-cup wrench limits, or friction cones—subclass
{py:class}`vegam.constraint.LinearConstraint` in Python or
`vegam::LinearConstraint` in C++.

### Writing constraints in Python

Following toppra's canonical form, second-order constraints are expressed in
path acceleration $u = \ddot s$ and squared path velocity $x = \dot s^2$
($\ddot q = q' u + q'' x$), and third-order constraints in
$(\dddot s, \dot s \ddot s, \dot s^3, \dot s)$
($\dddot q = q' \dddot s + 3 q'' \dot s \ddot s + q''' \dot s^3$). Callbacks
receive the full array of gridpoints at once so they can be vectorized in NumPy:

```python
import numpy as np
import vegam
from vegam import constraint


class CoupledAcceleration(constraint.LinearConstraint):
    """Bound the combined acceleration |w . qdd| <= limit."""

    def __init__(self, weights, limit):
        # k = 2 inequality rows on m = 1 intermediate variable v = w . qdd = a u + b x + c.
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
        return np.abs(qdd @ self.weights) / self.limit


result = vegam.plan(path, limits + [CoupledAcceleration([0, 0, 0, 1, 1, 0], 4.0)])
```

Use one constraint instance per order (pass two instances if a model bounds
both a second-order quantity and its time rate). Here `N` is the number of
gridpoints, `m` is `nb_variables`, `k` is `nb_constraints`, and `n` is the
number of verification samples:

| Constraint kind | `super().__init__(...)` | Method to implement | Return values |
|---|---|---|---|
| Linear inequalities $F(a u + b x + c) \le g$ | `nb_constraints=k, nb_variables=m` (optional `constant_f=True`) | `compute_inequalities(path, gridpoints)` | `a, b, c` `(N, m)`; `F` `(k, m)` or `(N, k, m)`; `g` `(k,)` or `(N, k)` |
| Direct bounds on $u$ or $x$ | *(inferred automatically)* | `compute_ubound` / `compute_xbound` | `(N, 2)` `[lo, hi]` |
| Combined 2nd-order params | *(inferred or explicit flags)* | `compute_constraint_params(path, gridpoints)` | `SecondOrderParams(...)` or `(a, b, c, F, g, ubound, xbound)` |
| Third-order (`TOPPRA3`) $F_a \dddot s + F_b \dot s \ddot s + F_c \dot s^3 + F_e \dot s + F_d \le G$ | *(inferred `order=3`)* | `compute_third_order_params(s, q, qs, qss, qsss)` | `ThirdOrderParams(...)` or `(Fa, Fb, Fc, Fe, Fd, G)` (`Fe`, `Fd` optional) |
| Continuous output check (optional) | *(none extra)* | `compute_limit_ratios(s, q, qd, qdd, qddd)` | `(n, quantities)` or `(n,)`, where $\le 1$ satisfies limits |

### Physical verification and model-only checks

`compute_limit_ratios` must return **non-negative, dimensionless ratios**
(shape `(n,)` or `(n, k)` with $k \ge 1$, where `1.0` is on the bound, e.g.,
`|y| / b` for $|y| \le b$). Negative entries, NaNs, or mismatched shapes are
rejected. To check only the discretized model, omit `compute_limit_ratios` or
return `None` consistently across every call in the solve (switching between
arrays and `None` produces `ERR_INVALID_INPUT`).

Implementation notes:

- In `compute_constraint_params`, omit unused fields on `SecondOrderParams` (or
  pass `None` in the 7-tuple).
- Override `is_position_dependent` (property or class attribute) when the
  constraint is position-independent, and `has_static_part` (a class attribute,
  a property, or a method `has_static_part(path, gridpoints)`) when it includes a
  static term such as gravity that the coefficients do not show (a nonzero
  `F c` is detected without it).
- Leading `N` dimensions may be omitted for matrices/vectors constant across
  gridpoints.
- Solvers cache path derivatives and constraint coefficients on unchanged grids;
  callbacks must be pure functions of their inputs. When underlying constraint
  data changes, [construct a new solver](diagnostics.md#reusing-a-python-solver).
- Without `compute_limit_ratios`, enforcement verifies the discretized model
  against the output trajectory: for `ConstAccel`, interpolated inequalities
  are checked on both sides of interior gridpoints, while direct `ubound`
  constraints check the outgoing acceleration at interior gridpoints and the
  incoming acceleration at the final gridpoint. Third-order rows with finite
  bounds at both endpoints are interpolated and sampled across each interval; a
  $+\infty$ bound at one endpoint leaves the open interval unbounded while
  retaining the finite bound at the other endpoint.

For complete examples (`CoupledAcceleration`, `KineticEnergy`, `CoupledJerk`),
see [Writing custom constraints in Python](../examples.md#writing-custom-constraints-in-python).
