# TimeOpt: B-spline primal-dual timing optimizer

`TimeOpt` is an alternative fixed-path timing optimizer based on Sundaralingam
et al. (*cuRoboV2-Fast*,
[arXiv:2611.06913](https://arxiv.org/abs/2611.06913), Section III-C).
Whereas [`TOPPRA3`](toppra3.md) runs a second-order `TOPPRA` reachability pass
and refines `(x_k, a_k)` via banded sequential linear programming, `TimeOpt`
optimizes a smooth B-spline squared-speed profile directly with a single banded
primal-dual interior-point solve, then projects it onto vegam's `QuinticSpline`
(or `ConstAccel`) output and verifies it with the same
[Limit enforcement](limit-enforcement.md) loop.

## Clamped cubic B-spline formulation

Over the normalized path coordinate $u = (s - s_0) / S \in [0, 1]$ with span
$S = s_N - s_0$, `TimeOpt` represents the squared path speed
$x(s) = \dot s(s)^2$ as a clamped cubic B-spline:

$$
x_r(s) = \sum_{l=0}^{L-1} B_l(u)\, r_l, \qquad r_0 = r_{L-1} = 0 .
$$

Pinning $r_0 = r_{L-1} = 0$ enforces rest-to-rest motion ($x(s_0) = x(s_N) = 0$)
and leaves $n = L - 2$ strictly positive free controls
$r = (r_1, \dots, r_{L-2})$. Differentiating $x_r(s)$ along the path gives the
path derivatives directly from the spline basis and its first two derivatives:

$$
\dot s(s) = \sqrt{x_r(s)}, \qquad
\ddot s(s) = \frac{1}{2}\,x_r'(s), \qquad
\dddot s(s) = \frac{1}{2}\,x_r''(s)\sqrt{x_r(s)} .
$$

Because $x_r(s)$ and $x_r'(s)$ are linear in $r$, every second-order constraint
is linear in $r$, and every third-order constraint factors cleanly into
$\sqrt{x_r(s)}$ times an affine function of $r$.

### Quadrature objective

Traversal time $T = \int_{s_0}^{s_N} \mathrm{d}s / \sqrt{x(s)}$ is approximated
as a convex sum over 2-point Gauss–Legendre quadrature nodes on interior grid
intervals plus exact endpoint weights matching the rest-end `QuinticSpline`
duration on the first and last intervals:

$$
f(r) = \sum_q \frac{w_q}{\sqrt{x_r(s_q)}} .
$$

## Constraints and exact row pruning

`TimeOpt` supports all second- and third-order vegam constraints: joint
velocity, acceleration, jerk, torque, and torque rate; Cartesian tool velocity,
acceleration, and jerk (componentwise and norm); stepped and continuous
path-varying limits; and custom `LinearConstraint` subclasses.

- **Second-order rows (linear).** Substituting $x = x_r(s)$ and
  $u = \tfrac{1}{2} x_r'(s)$ into $a(s)\,u + b(s)\,x + c(s) \le g(s)$ gives
  paired two-sided ($-\text{rhs}_{\text{lo}} \le a^\top r \le \text{rhs}_{\text{hi}}$)
  and one-sided ($a^\top r \le \text{rhs}$) linear inequalities, each touching
  at most 4 consecutive free controls.
- **Third-order rows (nonlinear).** Substituting $\dot s$, $\ddot s$, and
  $\dddot s$ into $F_a \dddot s + F_b \dot s \ddot s + F_c \dot s^3 + F_e \dot s + F_d \le G$
  yields

  $$
  \sqrt{x_r(s)}\,\bigl(p^\top r + e\bigr) \le \text{rhs},
  $$

  where $p$ is a linear combination of $B(u)$, $B'(u)$, and $B''(u)$.
- **Endpoint `QuinticSpline` rows.** At the first and last rest intervals
  ($[s_0, s_1]$ and $[s_{N-1}, s_N]$), a cubic B-spline in $s$ cannot represent
  the exact $s(t) \propto t^3$ cubic ramp of a zero-initial-acceleration
  `QuinticSpline`. `TimeOpt` enforces endpoint monotonicity
  ($a_1 \le \tfrac{2}{3} x_1 / \Delta_0$ when $a_0 = 0$, or
  $a_1 \le x_1 / \Delta_0$ otherwise) together with exact `QuinticSpline`
  second- and third-order rows at interior time fractions $\theta \in [0, 1]$
  so the projected trajectory respects limits right out of rest.
- **Exact 2D and 3D row pruning.** At every gridpoint and interior sample, an
  exact 2D convex-envelope pruner in $(x, u)$ discards redundant second-order
  half-planes while extracting tight local $(x_{\max}, \ddot s_{\min}, \ddot s_{\max})$
  bounds. For `JointJerk`, a 3D dominance check uses those exact bounds to
  discard joints certified to stay strictly inside their jerk bounds whenever
  the tighter joints are feasible. On 14-DOF paths this cuts the row count by
  roughly 3.5–4.5× without changing the feasible set.
- **Curve interpolation and fast-mode acceleration polish.** When
  `PlanOptions.fast_mode = True` (the default of `vegam.plan` /
  `fastPlanOptions()`), `TimeOpt` shares the same torque and tool curve
  interpolation as `TOPPRA3`. Before constructing `QuinticSpline` in fast mode,
  a constrained local Gauss–Seidel pass nudges interior knot accelerations $a_k$
  within exact second-order and monotonicity bounds to reduce artificial knot
  jerk jumps created when projecting the cubic-in-$s$ B-spline onto a
  quartic-in-$t$ `QuinticSpline`.

## Banded primal-dual interior-point solver

Because each cubic B-spline basis function has support over at most 4
consecutive controls, every objective and constraint gradient has bandwidth 4.
The Gauss–Newton normal matrix

$$
H(r, \lambda) = \nabla^2 f(r)
  + \sum_i \frac{\lambda_i}{m_i}\,\nabla c_i(r)\,\nabla c_i(r)^\top
$$

is symmetric positive definite with half-bandwidth 3 (4 entries per column) and
is factored in $O(L)$ time by a specialized width-4 $LDL^\top$ solver
(`BandedCholesky4`).

Each solve proceeds as follows:

1. **Warm-started interior initialization and Phase-I fallback.** On the first
   solve, a two-pass forward-backward kinematic sweep over the exact 2D
   velocity/acceleration envelopes seeds the profile; when third-order jerk
   heavily caps that sweep, a coarse-grid TimeOpt solve is projected into the
   fine B-spline space via exact Boehm knot refinement. Subsequent enforcement
   retries warm-start from the previous solution and reuse unchanged
   per-node/per-interval constraint rows and path derivatives. If no positive
   scale satisfies all constraints (for example under tight asymmetric gravity
   torque or coupling limits), a banded Phase-I slack-minimization IPM finds a
   strictly feasible starting point or diagnoses infeasibility.
2. **Flat SIMD SoA assembly and predictor-corrector steps.** Linear, nonlinear,
   and endpoint rows are packed into unified flat paired/one-sided
   structure-of-arrays (SoA) buffers sorted by starting column `colStart` and
   processed in 64-row L1-resident SIMD blocks for residuals, Gauss–Newton
   Hessian blocks, and affine/corrector steps.
3. **Barrier initialization and dual-lag guard.** Dual multipliers initialize
   from a scale-invariant per-variable barrier target, and the centering
   parameter enforces $\sigma \ge 0.5$ whenever complementarity drops ahead of
   dual stationarity, avoiding short-step stalls on high-DOF paths.

## Tuning `TimeOptOptions`

{py:class}`~vegam.TimeOptOptions` configures the B-spline timing solver:

- **`max_iterations`** (`100` in `fastPlanOptions()`, struct default `50`,
  `150` in `strictPlanOptions()`): maximum primal-dual interior-point
  iterations per solve.
- **`tolerance`** (`5e-4` in `fastPlanOptions()`, struct default `1e-4`,
  `1e-4` in `strictPlanOptions()`): relative convergence tolerance on the
  duality gap.
- **`num_control_points`** (default `0` = auto from the gridpoints; `>= 4`):
  number of clamped cubic B-spline controls $L$. When set explicitly, knots are
  resampled from the geometry-adapted grid by gridpoint index so endpoint
  grading and corner clustering are preserved.
- **`samples_per_span`** (default `0` = auto; `>= 1`): interior constraint
  samples per grid interval. Auto mode places midpoint samples plus targeted
  quarter-point velocity, endpoint shoulder, and discontinuity samples.
- **`zero_end_acceleration`** (default `True`): enforces zero path
  acceleration at rest endpoints when third-order constraints are present
  (left free where $\|q'\| \approx 0$).
- **`coarse_grid`** (default `False`): proposes a coarser automatic grid
  (`5` intervals per path segment and at least `20` in total, instead of `10`
  and `40`) when neither `gridpoints` nor `intervals` is set. Faster to solve,
  at the cost of slightly longer motions (typically ~0.5–2%).

Leaving `num_control_points=0` and `samples_per_span=0` is recommended for
almost all workloads. Because the banded Cholesky solve is $O(L)$ and exact row
pruning already removes redundant rows, capping `num_control_points` below the
grid size saves little factorization time while reducing corner flexibility
(typically adding 2–9% to motion duration on multi-waypoint paths); when you
want faster planning at a small duration trade-off, prefer `coarse_grid=True`.

### Fast mode vs. strict mode

Fast mode is controlled explicitly by `PlanOptions.fast_mode` (`True` in
`fastPlanOptions()`, `False` in `PlanOptions()` and `strictPlanOptions()`):

| Internal setting | Fast mode (`fast_mode = True`) | Strict mode (`fast_mode = False`) |
|---|---:|---:|
| Auto grid `intervalsPerSegment` (`coarse_grid = False` / `True`) | `10` / `5` | `14` / `5` |
| Auto grid minimum intervals (`coarse_grid = False` / `True`) | `40` / `20` | `40` / `20` |
| Endpoint grid refinement levels (3rd-order) | `5` | `6` |
| Initial limit margins (vel / 2nd-acc / 3rd-acc / jerk) | `0.15%` / `0.6%` / `2.2%` / `1.4%` | `0%` |
| Interior knot acceleration polish (`QuinticSpline`) | enabled | disabled |
| Torque & tool curve interpolation | enabled | exact callback calls |

## Choosing between `TOPPRA3` and `TimeOpt`

- **`TOPPRA3`** (the `Auto` default for third-order constraints) optimizes
  `(x_k, a_k)` directly in `QuinticSpline` coordinates with L1 jerk-smoothness
  regularization. It generally produces the shortest durations and smoothest
  jerk profiles on sharp multi-corner paths.
- **`TimeOpt`** skips the reachability pass and solves a single banded IPM per
  enforcement step. On higher-DOF paths (such as 14-DOF bimanual arms or dense
  action chunks), exact 2D/3D row pruning and vectorized SoA assembly make
  `TimeOpt` substantially faster than `TOPPRA3`; on 6-DOF arm paths in fast
  mode it is also faster while staying within roughly 0.5–1.5% of `TOPPRA3`'s
  duration (and matching it closely in strict mode).

## Using `TimeOpt`

Select `TimeOpt` through {py:func}`vegam.plan` or instantiate
{py:class}`vegam.algorithm.TimeOpt` directly:

```python
import vegam
import vegam.algorithm as algo

# One-shot planning via vegam.plan (fast preset):
result = vegam.plan(path, limits, algorithm="timeopt")
assert result.ok, result.data.message
traj = result.trajectory

# Strict preset with TimeOpt:
strict_opts = vegam.strict_plan_options(algorithm="timeopt")
strict_result = vegam.plan(path, limits, options=strict_opts)

# Direct algorithm instance with explicit fast_mode and TimeOptOptions:
opts = vegam.PlanOptions(
    fast_mode=True,
    timeopt=vegam.TimeOptOptions(max_iterations=100, tolerance=5e-4),
)
instance = algo.TimeOpt(path, limits, opts)
traj = instance.compute_trajectory()
```

In C++:

```cpp
#include <vegam/all.hpp>

vegam::PlanOptions opts =
    vegam::fastPlanOptions().withAlgorithm(vegam::PlanOptions::Algorithm::TimeOpt);
vegam::PlanResult result = vegam::plan(path, limits, opts);

// Or instantiate directly:
vegam::algorithm::TimeOpt solver(path, limits, opts);
if (solver.computePathParameterization() == vegam::ReturnCode::OK) {
  auto traj = solver.makeParameterizer();
}
```

Continue to Phase 3 in [Limit enforcement](limit-enforcement.md).
