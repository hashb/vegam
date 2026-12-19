# TOPPRA3: jerk and torque-rate limits

Third-order constraints—joint jerk, Cartesian tool jerk, and joint torque
rate—depend on path jerk $\dddot s$ and nonlinear products of $\dot s$ and
$\ddot s$:

$$
\dddot q = q' \dddot s + 3 q'' \dot s \ddot s + q''' \dot s^3 .
$$

These terms are nonlinear in TOPP-RA's $(u, x)$ variables, and `ConstAccel`'s
piecewise-constant path acceleration has step discontinuities across gridpoints
(infinite jerk). `TOPPRA3` warm-starts from the second-order `TOPPRA` profile
and refines it via banded sequential linear programming (SLP).

## Smooth quintic parameterization

At each gridpoint $s_k$, `TOPPRA3` optimizes squared path velocity
$x_k = \dot s_k^2$ and path acceleration $a_k = \ddot s_k$ jointly, so adjacent
grid intervals share both $\dot s_k$ and $\ddot s_k$.

On grid interval $[s_k, s_{k+1}]$ of length $\Delta_k = s_{k+1} - s_k$, the
path velocity $\dot s(t)$ is the unique cubic Hermite polynomial matching
$(\sqrt{x_k}, a_k)$ and $(\sqrt{x_{k+1}}, a_{k+1})$ over duration $T_k$.
Requiring $\int_0^{T_k} \dot s(t)\,\mathrm{d}t = \Delta_k$ yields the
closed-form interval duration

$$
T_k = \frac{2 \Delta_k}{\beta + \sqrt{\beta^2 + 4 \alpha \Delta_k}}, \qquad
\beta = \frac{\sqrt{x_k} + \sqrt{x_{k+1}}}{2}, \qquad
\alpha = \frac{a_k - a_{k+1}}{12} .
$$

Integrating $\dot s(t)$ produces the default `QuinticSpline` parameterizer:
$s(t)$ is $C^2$ (matching $s_k, \dot s_k, \ddot s_k$ at every gridpoint), so on
a $C^2$ geometric path $q(t)$ has continuous joint acceleration and finite,
piecewise-continuous jerk (jerk may jump across gridpoints and path
breakpoints).

## Sequential linear programming

Each SLP iteration linearizes the objective and constraints about the current
iterate within an adaptive trust region, enforcing third-order constraints at
collocation points in each interval.

Because every interval constraint couples at most four consecutive variables
$(x_k, a_k, x_{k+1}, a_{k+1})$, `solver::BandedLP` executes each interior-point
step in $O(N)$ time in the number of gridpoints. Small L1 regularization terms
suppress grid-period chatter in acceleration and jerk where third-order bounds
are inactive without rounding bang-bang switches.

<div class="vviz" data-viz="refine"></div>

Refinement proceeds in two phases:

1. **Continuation to feasibility.** The second-order warm start typically
   violates third-order limits. The solver relaxes violated bounds and
   geometrically tightens the relaxation until a feasible profile is found.
2. **Duration minimization.** Once feasible, the solver minimizes total
   duration under the actual limits using an exact merit function and adaptive
   trust-region updates, typically converging in 3–5 LPs.

A rest-to-rest jerk-limited move starts with $s(t) - s_0 \propto t^3$ when
$a_0 = 0$ and $\dddot s_0 > 0$, which a uniform grid in $s$ resolves poorly.
`TOPPRA3` geometrically bisects the first and last intervals (8 levels) and
merges `PiecewisePolyPath`
breakpoints (where $q'''$ jumps) into the grid.

Because SLP optimizes a local trust-region approximation, excessively dense
grids (thousands of intervals) can slow convergence and yield longer durations.
Start from the default proposed grid and verify duration when increasing grid
resolution.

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

# Adjust SLP iteration budget or convergence tolerance: options are fixed at construction
fast = vegam.PlanOptions(toppra3=vegam.TOPPRA3Options(max_iterations=25, tolerance=5e-4))
instance = algo.TOPPRA3(path, constraints, fast)
```

For the full mathematical formulation, regularization weights, and banded LP
solver details, see
[Phase 2 in Design and internals](../design.md#phase-2-toppra3-jerk-refinement).
