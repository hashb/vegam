# Design and internals

Architecture, mathematical formulation, custom LP solvers, path blending and
smoothing, and benchmarks for vegam. For installation and usage, see
[Getting started](getting-started.md).

## Contents

- [Algorithm overview](#algorithm-overview)
  - [Phase 1: TOPP-RA (second-order)](#phase-1-topp-ra-second-order)
  - [Phase 2: TOPPRA3 jerk refinement](#phase-2-toppra3-jerk-refinement)
  - [Phase 3: Iterative limit enforcement and remedies](#phase-3-iterative-limit-enforcement-and-remedies)
- [Gridpoint selection](#gridpoint-selection)
- [Blended paths and path smoothing](#blended-paths-and-path-smoothing)
- [Robot-dependent constraints and static headroom](#robot-dependent-constraints-and-static-headroom)
- [Solver implementation](#solver-implementation)
- [Benchmarks](#benchmarks)

## Algorithm overview

vegam combines three phases into a self-contained C++17 solver with no external
LP, dynamics, or kinematics dependencies:

1. **Second-order TOPP-RA** (`algorithm::TOPPRA`) using high-throughput
   techniques based on ideas from
   [`intrinsic-ai/intrinsic-core`](https://github.com/intrinsic-ai/intrinsic-core):
   compile canonical
   constraints once into per-stage rows in preallocated buffers, solve backward
   stages with a specialized 2D LP solver (`solver::LP2D`), and solve the
   forward pass analytically in 1D.
2. **Third-order SLP refinement** (`algorithm::TOPPRA3`): warm-start from
   Phase 1 and jointly optimize gridpoint squared path velocities $x_k$ and
   path accelerations $a_k$ over the exact `QuinticSpline` model via banded
   sequential linear programming (`solver::BandedLP`).
3. **Iterative limit enforcement**: sample the continuous output trajectory
   between gridpoints, tighten violated limits or insert collocation points,
   and apply local grid refinement or uniform slowdown if needed.

### Phase 1: TOPP-RA (second-order)

Phase 1 computes the time-optimal second-order parameterization on gridpoints
$s_0 < s_1 < \dots < s_N$ in four steps:

1. **Stage compilation.** Path derivatives and second-order canonical
   coefficients $F_a u + F_b x + F_c \le g$ are evaluated once
   per gridpoint and compiled into per-stage rows `[coef_u, coef_x, rhs]` using
   toppra's interpolation discretization ($x_{i+1} = x_i + 2 \Delta_i u$).
2. **Inter-gridpoint velocity caps.** Enforcing velocity bounds only at
   gridpoints can leave inter-gridpoint overshoot because $x(s)$ is piecewise
   linear while $1 / w(s)^2$ is nonlinear. When limit enforcement or `TOPPRA3`
   is active, any gridpoint adjacent to a neighbor with a smaller bound $b_n$
   has its bound $b_i$ capped at $(3 - 2\sqrt{b_n / b_i})\, b_n$ (equal to
   $3 b_n$ when $b_i = \infty$, e.g., at a joint reversal). This keeps
   piecewise-linear $x(s)$ within the velocity limit whenever $w(s)$ is linear
   across the interval.
3. **Backward pass.** Each stage solves two 2D LPs with an allocation-free
   Seidel solver (`solver::LP2D`), warm-started from the active constraints of
   the previous stage. Lower controllable bounds are propagated whenever rest
   ($x = 0, u = 0$) is infeasible.
4. **Forward pass.** With $x_i$ fixed at each stage, maximizing $u_i$ reduces
   to a closed-form 1D bound intersection.

### Phase 2: TOPPRA3 jerk refinement

`TOPPRA3` optimizes squared path velocities $x_k = \dot s_k^2$ and path
accelerations $a_k = \ddot s_k$ jointly at every gridpoint, interleaved as
$(x_0, a_0, x_1, a_1, \dots)$. On interval $[s_k, s_{k+1}]$, path velocity
$\dot s(t)$ is the cubic Hermite polynomial matching $(\sqrt{x}, a)$ at both
ends; integrating it yields the `parameterizer::QuinticSpline` trajectory with
closed-form interval duration

$$
T_k = \frac{2\,\Delta_k}{\beta + \sqrt{\beta^2 + 4 \alpha \Delta_k}}, \qquad
\beta = \frac{\sqrt{x_k} + \sqrt{x_{k+1}}}{2}, \qquad
\alpha = \frac{a_k - a_{k+1}}{12} .
$$

Each SLP subproblem linearizes the objective and constraints about the current
iterate:

- **Third-order constraints.** Joint jerk
  $q''' \dot s^3 + 3 q'' \dot s \ddot s + q' \dddot s$ and general third-order
  rows $F_a \dddot s + F_b (\dot s \ddot s) + F_c \dot s^3 + F_e \dot s + F_d \le G$
  (tool jerk, tool jerk norm, joint torque rate) are enforced at collocation
  points on every interval—3 per interior interval, and 17 decaying
  geometrically to 3 on the first and last intervals where jerk varies most
  rapidly. Substituting the closed-form expressions for $\dot s$, $\ddot s$,
  $\dddot s$, and sample position $s$ yields a tangent linearization of
  $q' N + T_k P \le j_{\lim} T_k$ with second-order linearization error.
- **Continuous velocity hull.** `TOPPRA3` bounds the cubic path velocity over
  each interval via its four Bernstein control points
  $(v_0,\; v_0 + a_0 T/3,\; v_1 - a_1 T/3,\; v_1)$, linearizing $w(s)$ across
  the interval with curvature estimation to suppress inter-gridpoint velocity
  overshoot on velocity-limited motions.
- **Exact second-order constraints.** Second-order constraints are enforced
  directly at gridpoints (using $a_k$) and interior collocation points via a
  batched derivative cache rather than carrying over Phase 1's interpolated
  stage rows or controllable sets (which would add discretization conservatism).
  For affine constraints with static loads (such as gravity torque), feasibility
  tolerance is measured in positive dynamic headroom only.
- **L1 smoothness regularization.** Because interval durations depend on
  gridpoint accelerations only through differences $a_k - a_{k+1}$, an
  unregularized profile can oscillate at the grid period where jerk limits are
  slack. The objective adds L1 penalties $T + T_0\,(\lambda_j V + \lambda_a R)$:
  - $V$ (fixed weight `3e-4`): L1 total variation of joint jerk due to path
    jerk $\dddot s$ in units of the jerk limits (gridpoint jumps weighted `1.0`,
    interior ramps weighted `0.5`, excluding purely geometric
    $\Delta(q''') \dot s^3$ jumps at path breakpoints).
  - $R$ (fixed weight `1.2e-3`): L1 path-acceleration ripple (peak
    deviation of quadratic $\ddot s$ from linear interpolation between
    gridpoints).

  Unlike L2 penalties, L1 regularization suppresses chatter without rounding
  bang-bang switches and keeps every subproblem a banded LP.
- **Continuation, merit function, and banded solve.** Every constraint spans at
  most 4 consecutive variables and every L1 term spans at most 6.
  `solver::BandedLP` eliminates L1 auxiliary variables in closed form and
  solves each subproblem in $O(\text{rows} + N)$ time. Refinement runs in two
  stages:
  1. *Continuation:* relax violated third-order limits by the measured
     violation divided by a fixed factor of 4 per step until feasible.
  2. *Time optimization:* minimize total duration under the actual limits using
     an exact merit function $C\,(1 + \max(0, V - \text{tol}_V))$, adaptive
     trust-region updates, and an elastic L1 hinge fallback if a hard
     subproblem is infeasible.

  Typical trajectories converge in 3–5 LPs.

#### Endpoint and breakpoint handling

Because rest-to-rest jerk-limited moves start with $s(t) - s_0 \propto t^3$,
`TOPPRA3` geometrically halves the first and last intervals (8 levels) and
merges every `PiecewisePolyPath`
breakpoint (where $q'''$ jumps) into the grid, snapping interior gridpoints
within `0.2` of an interval onto the breakpoint to avoid sliver intervals.

At an endpoint where $q' = 0$ (e.g., a clamped spline with zero end tangent),
joint acceleration $\ddot q = q' a + q'' x$ vanishes at rest regardless of $a$,
so $a$ is left free and the initial profile is capped by the joint-space
S-curve $s(t) \propto t^{1.5}$. On a straight-line path, `TOPPRA3` matches the
closed-form 7-phase S-curve within 1%.

### Phase 3: Iterative limit enforcement and remedies

Phase 3 runs when `enabled = true` and `max_iterations >= 1` (default 10 solves
per grid; `max_iterations = 1` verifies the first solve on each grid without
tightening retries while retaining grid refinement and uniform slowdown):

1. **Sample the output trajectory.** `OutputSamples` evaluates 16 base samples
   per grid interval, one-sided
   samples on both sides of interior gridpoints, samples near polynomial
   breakpoints, and predicted parabolic peaks across consecutive samples.
   Physical checks evaluate joint/tool quantities on the output trajectory;
   custom constraints without `compute_limit_ratios` are checked against their
   discretized rows (see [Custom constraints](guide/constraints.md#custom-constraints)).
2. **Targeted tightening and sample insertion.** In `TOPPRA3`, third-order
   violations and large interior second-order violations insert the violating
   time fraction as a collocation point on that interval. Other violations by
   factor $r$ tighten the constraint by $1 / (r (1 + \text{margin}))$ (measured
   in headroom units when a static term is present), with a fixed margin of
   `3e-3`, at gridpoints up to 1 (velocity), 2 (second-order), or 3
   (third-order) gridpoints away.
3. **Intermediate tolerance and local re-solves.** Intermediate enforcement
   iterations use a looser SLP tolerance (`3e-4` vs `1e-4`). In `TOPPRA3`,
   re-solves freeze variables farther than 2 gridpoints from any tightened
   limit, inserted sample, warm-start drop, or nonzero model violation, falling
   back to a full-path solve if the local subproblem fails.
4. **Coarse-grid remedies (`LimitEnforcementOptions`).**
   - *Small uniform slowdown:* after 4 solves (before bisecting), if a uniform
     time scale $\le 1.001$ eliminates the residual overshoot, it is applied
     directly.
   - *Adaptive grid refinement* (`grid_refinements`, default 3): affected
     intervals are bisected locally with 2:1 grading (or globally if a failure
     cannot be localized). Refinement is also triggered when static headroom
     was more than halved, an internal near-zero velocity dip appears, or a
     target duration is missed by $\le 10\%$. A refined solution is kept only
     if it improves on the coarser grid.
   - *Uniform slowdown* (`uniform_slowdown`, default `true`): as a final
     fallback, scales time by the minimum $c > 1$ bringing all samples within
     limits (scaling velocities by $c^{-1}$, accelerations by $c^{-2}$, and
     jerks by $c^{-3}$), then re-verifies all samples, since terms that are not
     monotone in the speed (gravity offsets, custom constraints) can move.

#### Numerical hygiene and edge cases

- **Unit invariance.** Stage tolerances and caps scale with `m_xScale` (an
  arc-length-weighted median squared path velocity across gridpoints).
  Durations remain invariant to ~9 significant digits across path intervals
  from `1e-5` to `1e7` and motion scales from `1e-3` to `1e5`.
- **Path smoothness checks.** `PiecewisePolyPath` inputs are verified via
  `derivativeJump`: `TOPPRA` requires continuous $q'$, and `TOPPRA3` with
  third-order constraints requires continuous $q''$ (round corners with
  `smoothPath` first).
- **Limits excluding zero.** Constraints with `lower > 0` or `upper < 0` are
  checked from both sides (`limit / value` between zero and the bound, $\infty$
  on the opposite sign).

## Gridpoint selection

When neither explicit `gridpoints` nor `intervals` is specified, TOPPRA3
constructs a unit-invariant grid from path geometry:

- Each segment of a `PiecewisePolyPath` receives `intervalsPerSegment` (15)
  intervals, clamped globally to `[minIntervals, maxIntervals]` (`[40, 2000]`).
- Segments shorter than `15 / 400` of total path length receive intervals
  proportional to length or angular turn in $q'$ (whichever is larger), keeping
  tight blends resolved without oversampling dense splines.
- Adjacent intervals satisfy 2:1 grading, growing geometrically away from short
  blends.
- Generic `GeometricPath` subclasses estimate segments from turns of $q'$.

TOPPRA seeds toppra's interpolation-error bisection
(`GeometricPath::proposeGridpoints`, the one public gridpoint proposer) with the
TOPPRA3 grid for `PiecewisePolyPath` inputs so short blends are never skipped.

### Grid strategy comparison

Grid schemes benchmarked on three suites:

- **A:** 60 6- and 7-DOF arm motions (3–20 waypoints, $v \in [1.5, 3.5]$,
  $a \in [4, 15]$, $j \in [30, 900]$).
- **B:** 120 robustness problems (1–7 DOF, 2–40 waypoints, amplitudes from
  `1 mrad` to `3 rad`, limits spanning two orders of magnitude).
- **C:** Suite B with velocity limits divided by 10–1,000 (slow precision moves).

Excess duration is relative to the shortest trajectory found by any scheme
(`mean / p95 / max`); times are median full `compute_trajectory` runtimes
including limit enforcement with full-path re-solves (local re-solves off):

| Gridpoints | Intervals (A / B) | A: excess duration | A: time | B: excess duration | B: time | C: excess duration | C: time |
|---|---|---|---|---|---|---|---|
| **15 per segment (default)** | 120 / 215 | 0.16 / 0.28 / 0.4 % | 13 ms | 0.30 / 0.65 / 1.4 % | 14 ms | 0.57 / 1.19 / 1.7 % | 9 ms |
| 10 per segment | 82 / 155 | 0.32 / 0.47 / 0.8 % | 9 ms | 0.51 / 1.19 / 2.1 % | 10 ms | 1.08 / 2.16 / 3.3 % | 8 ms |
| 20 per segment | 159 / 300 | 0.13 / 0.35 / 0.8 % | 17 ms | 0.21 / 0.44 / 1.1 % | 20 ms | 0.34 / 0.81 / 1.2 % | 10 ms |
| 30 per segment | 238 / 425 | 0.07 / 0.17 / 0.2 % | 25 ms | 0.14 / 0.28 / 1.8 % | 26 ms | 0.16 / 0.36 / 0.5 % | 15 ms |
| Uniform, 100 | 100 / 100 | 0.30 / 1.00 / 1.2 % | 18 ms | 2.29 / 11.05 / 19.6 % | 15 ms | 3.83 / 16.05 / 21.2 % | 11 ms |
| Uniform, 200 | 200 / 200 | 0.14 / 0.41 / 0.8 % | 34 ms | 0.56 / 2.03 / 4.6 % | 24 ms | 1.18 / 4.97 / 7.8 % | 17 ms |
| Uniform, 400 | 400 / 400 | 0.05 / 0.15 / 0.2 % | 75 ms | 0.20 / 0.79 / 1.5 % | 53 ms | 0.32 / 1.37 / 2.0 % | 32 ms |
| Uniform, 800 | 800 / 800 | 0.02 / 0.15 / 0.2 % | 201 ms | 0.08 / 0.39 / 1.3 % | 119 ms | 0.08 / 0.36 / 0.5 % | 59 ms |
| toppra proposal (err 1e-3) | 264 / 369 | 0.10 / 0.29 / 0.5 % | 30 ms | 0.89 / 2.78 / 23.2 % | 19 ms | 1.47 / 7.70 / 26.9 % | 13 ms |
| toppra proposal (err 1e-4) | 817 / 1,086 | 0.02 / 0.13 / 0.3 % | 124 ms | 0.19 / 1.17 / 3.1 % | 36 ms | 0.22 / 1.37 / 2.7 % | 28 ms |
| Uniform in time, 100 | 100 / 100 | 0.30 / 1.04 / 1.3 % | 15 ms | 2.14 / 8.71 / 24.8 % | 14 ms | 6.06 / 21.67 / 28.6 % | 11 ms |
| Uniform in time, 200 | 200 / 200 | 0.12 / 0.36 / 0.5 % | 31 ms | 0.74 / 2.51 / 9.9 % | 26 ms | 2.65 / 8.95 / 15.7 % | 18 ms |
| Following path turns | 130 / 197 | 0.17 / 0.37 / 0.5 % | 16 ms | 0.51 / 1.86 / 5.7 % | 16 ms | 0.60 / 2.11 / 3.9 % | 9 ms |

Local re-solves (always on) reduce median runtime by a
further ~14% on default grids and up to 50% on long paths. Beyond ~100
intervals per segment, SLP convergence slows and durations can degrade.

## Blended paths and path smoothing

### Blended paths (`blendedWaypoints` / `BlendedPath`)

Each interior corner between straight segments is replaced by a symmetric
polynomial blend (degree 4 to 6) matching both lines with continuous $q'$ and
$q''$, parameterized by Euclidean arc length along the polyline:

- When bounded by `tolerance`, the degree-6 profile concentrates curvature at
  the midpoint (where jerk-limited speed is lowest), reaching
  $6.4 \cdot \text{tol} / |\Delta u|$ along each adjacent line and saving
  4–13% duration over a flatter degree-4 blend.
- When bounded by short adjacent segments, the blend interpolates smoothly
  toward the flatter degree-4 shape (saving 2–5% when acceleration binds).
- Every blend stays inside the convex hull of its corner and endpoints, so
  valid waypoints automatically guarantee joint position limits along the whole
  blended path.
- Near-duplicate and interior collinear waypoints (within `collinear_tolerance`,
  default `1e-6`, capped by blend tolerance) are collapsed so densely resampled
  planner output does not introduce spurious breakpoints.

6-DOF random waypoints ($v = 2$, $a = 8$, $j = 80$), mean duration over 6 paths
and median compute time on default gridpoints
([blended path benchmark](https://github.com/hashb/vegam-demos/blob/main/benchmarks/benchmark_blended_paths.py), aarch64):

| Path | 4 waypoints | 8 waypoints | 20 waypoints | 40 waypoints |
|---|---|---|---|---|
| Stopping at each waypoint | 4.19 s, 7 ms | 9.37 s, 16 ms | 24.55 s, 46 ms | 21.87 s, 119 ms |
| Blended, 1e-4 rad | 4.16 s, 11 ms | 9.32 s, 32 ms | 24.56 s, 115 ms | 21.66 s, 204 ms |
| Blended, 1e-3 rad | 4.11 s, 9 ms | 9.20 s, 29 ms | 24.07 s, 101 ms | 20.59 s, 276 ms |
| Blended, 0.01 rad | 3.97 s, 6 ms | 8.75 s, 24 ms | 22.83 s, 68 ms | 17.87 s, 202 ms |
| Blended, 0.05 rad | 3.80 s, 5 ms | 8.25 s, 14 ms | 21.42 s, 44 ms | 15.05 s, 109 ms |
| Blended, 0.2 rad | 3.49 s, 4 ms | 7.23 s, 10 ms | 18.50 s, 21 ms | 14.31 s, 59 ms |
| Blended, unbounded | 3.22 s, 4 ms | 6.52 s, 8 ms | 16.60 s, 19 ms | 14.31 s, 59 ms |
| Lines + `smoothPath`, 0.05 rad | 4.06 s, 9 ms | 9.24 s, 26 ms | 25.31 s, 187 ms | — |
| Lines + `smoothPath`, 0.2 rad | 3.45 s, 3 ms | 7.13 s, 8 ms | 18.43 s, 30 ms | — |
| Spline (0.1–0.9 rad off lines) | 3.81 s, 1 ms | 8.25 s, 4 ms | 21.46 s, 12 ms | 15.90 s, 45 ms |

Always stick with the default proposed gridpoints when using `BlendedPath`: a
blend shorter than a fixed uniform interval still gets caught by limit
enforcement, forcing unnecessary uniform slowdowns.

### Path smoothing (`smoothPath`)

`smoothPath` adds a clamped cubic deviation spline whose sample deviations
minimize the discrete integral of $\|q''\|^2$ subject to
$|d_k[j]| \le \text{tol}[j]$ (and optional joint position bounds
`[lower_bound, upper_bound]`), leaving endpoint positions and slopes unchanged.
Each joint decouples into a pentadiagonal box-constrained QP solved via
projected Newton with a Bertsekas Armijo line search.

- Cubic extrema are found analytically on every interval and rescaled if needed
  so deviation bounds hold continuously between samples.
- Original polynomial breakpoints are merged into the smoothing grid (dropping
  samples within `1e-3` of the local spacing of a breakpoint).
- For degree $\le 3$ `PiecewisePolyPath` inputs with $q'$ or $q''$ jumps, the
  affected joints are first replaced by a $C^2$ cubic baseline whose intervals
  are bisected until its exact distance to the input uses at most 25% of the
  deviation tube.
- Position bounds are verified continuously (exact polynomial extrema for
  polynomial outputs; 32 sub-samples plus golden-section refinement for custom
  evaluators) with iterative bound tightening and bisection fallback.

## Robot-dependent constraints and static headroom

### Static headroom scaling (gravity torques)

For affine constraints with a motion-independent static term $F_c$ (such as
gravity torque), slowing down only shrinks the dynamic terms—only the
**headroom** $g - F_c$ is available for motion. Limit enforcement therefore
scales headroom directly ($F_a u + F_b x \le \text{scale}\,(g - F_c)$) and
evaluates violation ratios in headroom units via root-finding on
$\lambda \mapsto \text{ratio}(\sqrt{\lambda}\,\dot q, \lambda\,\ddot q, \dots)$.
Whenever headroom drops below 50%, adaptive grid refinement bisects the
affected intervals.

20 random 3-DOF paths where gravity consumes up to 99.9% of torque capacity
(`TOPPRA3`, default gridpoints; parentheses show 50 uniform intervals),
comparing naive total-limit tightening against static-headroom scaling:

| Gravity / limit | Duration (total scaling) | Duration (headroom scaling) | Uniform slowdowns (total → headroom) |
|---|---|---|---|
| 50% | 3.019 s (3.026) | 3.018 s (3.026) | 0 (0) → 0 (0) |
| 90% | 5.162 s (5.212) | 5.138 s (5.182) | 0 (0) → 0 (0) |
| 97% | 7.327 s (7.580) | 7.213 s (7.370) | 0 (0) → 0 (0) |
| 99% | 9.663 s (10.006) | 9.121 s (9.358) | 0 (0) → 0 (0) |
| 99.9% | 12.372 s (15.340) | 12.168 s (12.303) | 2 (6) → 0 (0) |

### Tool norm constraints

- `ToolVelocityNorm` is exact: $x \le (\text{limit} / \|v'\|)^2$.
- `ToolAccelerationNorm` projects $A u + B x + C$ onto an orthonormal 2D frame
  $(e_1, e_2)$ spanning $(A, B)$ and inscribes a `directions`-gon (default 16,
  maximum inradius gap $1 - \cos(\pi / \text{directions}) = 1.9\%$, or $0.5\%$ at
  32) inside the admissible disk. When rest lies strictly inside the disk along
  $e_2$, the chord endpoints become polygon vertices so rest and pure
  tangential starts/stops remain exact.
- `ToolJerkNorm` decomposes $j = A \dddot s + B \dot s \ddot s + C \dot s^3 + E \dot s + D$
  into its (at most 3D) subspace. Planar spans use an inscribed 2D
  `directions`-gon with consistent arc splits across each interval; full 3D
  spans use an inscribed polyhedron (default 32 faces: truncated icosahedron,
  inradius `0.9226`, vertices aligned with $\pm A$) carried along a twist-free
  Bishop parallel-transport frame.

## Solver implementation

### `solver::BandedLP` (`src/solver/banded_lp.cpp`)

Roughly 85% of `TOPPRA3` runtime is spent inside `BandedLP`, a custom Mehrotra
predictor-corrector interior-point solver with up to 2 Gondzio multiple
centrality correctors and banded Cholesky factorization (`kWidth = 4` for
constraint rows, `kCostWidth = 6` for L1 cost terms):

- **Structure-of-Arrays (SoA) rows.** Rows are counting-sorted by start column
  `s` and stored in four separate arrays `m_a[0..3]`. Within each group sharing
  `s`, the matrix products $A x$, $A^T y$, and $A^T D A$ become contiguous SIMD
  loops (`#pragma omp simd` via `-fopenmp-simd`, without linking an OpenMP
  runtime).
- **Branchless step lengths and striped reductions.** `stepBound` performs an
  unconditional division (clamping non-negative denominators to `-min()`) so
  compilers vectorize without trapping on zero denominators. Min/max/sum
  reductions use 4-lane striped accumulators (`Lanes`) so Clang vectorizes even
  without `-ffinite-math-only`.
- **Closed-form L1 elimination.** Each $w |c^T x - d|$ term conceptually adds
  two rows and one auxiliary variable $t$ coupled only to those two rows.
  Eliminating $t$ analytically contributes
  $\frac{4 d_1 d_2}{d_1 + d_2} c c^T$ directly to the normal equations without
  growing the column count or bandwidth.

### `solver::LP2D` (`src/solver/lp2d.cpp`)

An allocation-free, warm-started incremental Seidel 2D LP solver operating on
pre-allocated buffers with rows normalized in scaled coordinates `y / scale`.
If repeated boundary updates exceed a linear scan budget (`4 * nrows`), the
remaining suffix is shuffled deterministically with `std::minstd_rand(0x5eed)`
to prevent worst-case quadratic behavior across platforms.

## Benchmarks

The [benchmark suite](https://github.com/hashb/vegam-demos/tree/main/benchmarks)
includes build instructions, scripts and a
[comparison with toppra Python and C++](https://github.com/hashb/vegam-demos/tree/main/benchmarks/toppra_comparison).

### C++ `TOPPRA` vs. `TOPPRA3`

Random 6-DOF cubic splines ($v_{\lim} = 2$, $a_{\lim} = 5$, $j_{\lim} = 30$)
measured on a single core of an Apple Silicon Linux aarch64 VM (GCC 15.2,
Release build):

| N | TOPPRA | TOPPRA3 (no enforcement) | TOPPRA3 (with enforcement) | T (2nd-order) | T (TOPPRA3) |
|---|---|---|---|---|---|
| 50 | 0.012 ms | 3.9 ms | 2.8 ms | 5.396 s | 5.227 s |
| 100 | 0.022 ms | 7.9 ms | 8.6 ms | 5.207 s | 5.206 s |
| 200 | 0.047 ms | 16.6 ms | 15.9 ms | 5.101 s | 5.198 s |
| 400 | 0.094 ms | 35.7 ms | 29.3 ms | 5.046 s | 5.196 s |

Enabling `-DVEGAM_NATIVE_ARCH=ON` adds another ~8–15% speedup on AVX2 x86-64
CPUs. From Python at `N = 100` without enforcement, vegam's `TOPPRA` runs in
0.13–0.19 ms versus 1.6–2.0 ms for toppra (Cython Seidel) with identical
durations.

On long paths (200 blended waypoints, 2,500 intervals, Intel Xeon 2.1 GHz),
local re-solves cut total runtime in half, from 4.2 s down to 2.1 s.

### Standard 100 random paths

100 random 6-DOF clamped cubic splines through 6 normally distributed
waypoints ($v_{\lim} = 2$, $a_{\lim} = 5$, $j_{\lim} = 30$), aarch64 Release
build, verified on 20,001 dense samples per trajectory:

| Gridpoints / segment | N | Time | Duration | $T / T_{50/\text{seg}}$ | 2nd-order $v$ overshoot | Success |
|---|---|---|---|---|---|---|
| 5 | 25 | 2.7 ± 0.8 ms | 7.35 ± 0.96 s | 1.013 ± 0.003 | 5.9 % | 100 % |
| **Default (15)** | 75 | 3.9 ± 1.1 ms | 7.27 ± 0.94 s | 1.002 ± 0.001 | 1.1 % | 100 % |
| 20 | 100 | 6.7 ± 1.5 ms | 7.27 ± 0.94 s | 1.001 ± 0.000 | 0.7 % | 100 % |
| 50 | 250 | 19.0 ± 2.8 ms | 7.26 ± 0.94 s | 1 | 0.1 % | 100 % |

### Robustness summary

Across 300 random problems (1–7 DOF, 2–40 waypoints, amplitudes from `1 mrad`
to `3 rad`, limits spanning two orders of magnitude, 4 grid choices) plus 300
slow-motion variants (velocity limits divided by 10–1,000, down to
`0.1 mrad/s`), 100% of trajectories satisfy every limit (peak dense violation
$\le 0.015\%$). Across 400 random splines using default gridpoints, zero
internal velocity stops occur.
