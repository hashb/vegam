# Design and internals

Low-level solver engineering, gridpoint selection, path blending and smoothing
algorithms, static headroom scaling, tool-norm polytopes, and performance
benchmarks. For the three-phase mathematical walkthrough, see
[How vegam works](guide/index.md); for installation and usage, see
[Getting started](getting-started.md).

## Solver implementation

vegam is a self-contained C++17 library whose only dependency is Eigen, with
no external LP, dynamics, or kinematics dependencies. All hot paths remain
single-TU portable C++17 (no OpenMP runtime, no arch-specific intrinsics, no
runtime ISA dispatch).

(solver-banded-lp)=

### `solver::BandedLP` (`src/solver/banded_lp.cpp`)

`BandedLP` is a custom
[Mehrotra (1992)](references.md#numerical-optimization-and-differential-geometry)
predictor-corrector interior-point solver with optional
[Gondzio (1996)](references.md#numerical-optimization-and-differential-geometry)
multiple centrality correctors (`TOPPRA3` uses `max_correctors = 0` by
default, falling back to 2 Gondzio correctors on `MaxIterations`). It exploits
the banded structure of both `TOPPRA3` and `WaypointSolver` (`kWidth = 4` for
constraint rows, `kCostWidth = 6` for L1 cost terms):

- **Unit-diagonal banded $LDL^T$ factorization.** Factorizes the normal matrix
  with unit-diagonal $L$, stored inverse diagonal `m_invD` (eliminating `sqrt`),
  contiguous transposed upper band `m_U`, and templated bandwidth (`<4>` vs.
  `<6>`) with sliding-register tree-reduced triangular solves and unrolled
  interior factorization.
- **Native variable box bounds.** `setVariableBounds(lb, ub)` handles box
  bounds natively instead of adding explicit bound rows to the sparse matrix.
- **Structure-of-Arrays (SoA) rows.** Rows are counting-sorted by start column
  `s` and stored in four separate arrays `m_a[0..3]`, making $A x$, $A^T y$,
  and $A^T D A$ contiguous SIMD loops (`#pragma omp simd` via `-fopenmp-simd`,
  without linking an OpenMP runtime).
- **Closed-form L1 elimination.** Each $w |c^T x - d|$ term conceptually adds
  two rows and one auxiliary variable $t$ coupled only to those two rows.
  Eliminating $t$ analytically contributes
  $\frac{4 d_1 d_2}{d_1 + d_2} c c^T$ directly to the normal equations without
  growing the column count or bandwidth, specialized for width-4 vs. width-6
  terms (choosing the `<4>` Cholesky whenever no width-6 term is active, such
  as `TOPPRA3` fast mode).
- **Branchless steps, fused passes, and striped reductions.** Predictor and
  corrector RHS / $A^T$ passes are fused, `affineStep` uses a single division,
  and reductions use 4-lane striped accumulators so Clang vectorizes even
  without `-ffinite-math-only`.
- **Warm starts and early exits.** Supports shifted primal-dual `WarmStart`
  (used per joint by `WaypointSolver`) and a feasibility-only early exit when
  `fnorm == 0 && K == 0`.
- **Robustness guards.** Rejects non-finite inputs (`b`, `f`, `x`) and
  overflow-to-NaN residuals with `Status::NumericalFailure` instead of
  returning `Optimal`. Opt-in `abort_on_divergence` lets stalling local
  re-solves bail out early into the full-path fallback.

### `HardConstraintRows` and `TOPPRA3` hot paths

- **Persistent row buffer reuse.** `HardConstraintRows` reuses allocated
  buffers across SLP iterations via `reset()` with native variable bounds,
  branchless 8-bucket midpoint/half-width dominance screening, online
  domination pre-screening, and an `addNormalized` fast path.
- **Vectorized joint-jerk screening.** `addJointJerkRows` uses a fixed 8-wide
  SoA layout for `dof <= 8` to screen upper and lower jerk rows together before
  emitting only active constraints.
- **Adaptive LP tolerances.** Strict mode (`tolerance < 5e-4`) runs
  continuation at `1e-5` and tightens to `1e-8` near convergence; fast mode
  (`tolerance >= 5e-4`, used by `plan()`) starts continuation at `1e-2`/`1e-3`,
  drops jerk-jump regularization so `BandedLP` stays in width-4 mode, scales
  initial enforced second- and third-order limits to `0.99` (leaving velocity
  limits at `1.0`), and widens the local re-solve window to `6` gridpoints.
- **Incremental interior caching.** `prepareInteriorCache()` caches pointwise
  `constantF || directJointAccel` constraints incrementally while keeping
  variable-frame constraints (such as `ToolAccelerationNorm`) consistent and
  tracking `canPatchRows` across jerk-only evaluations.
- **Local re-solves and guarded backtracking.** Fixed regions are skipped
  during local re-solves, and rejected near-convergent improving steps try
  guarded backtracking (`1/2 .. 1/32`).

(solver-lp2d)=

### `solver::LP2D` (`src/solver/lp2d.cpp`)

An allocation-free, warm-started incremental
[Seidel (1991)](references.md#numerical-optimization-and-differential-geometry)
2D LP solver operating on preallocated buffers with rows normalized in scaled
coordinates `y / scale` and overflow/underflow-guarded `sqrt`. If repeated
boundary updates exceed a linear scan budget (`4 * nrows`), the remaining
suffix is shuffled deterministically with `std::minstd_rand(0x5eed)` to
prevent worst-case quadratic behavior across platforms.

(interpolated-tool-motion)=

### Interpolated tool motion (`src/algorithm/tool_curve.cpp`)

Along a path, the tool velocity, acceleration and jerk only depend on the
derivatives $p', p'', p'''$ of the tool position. For the tool norm
constraints, `ToolCurve` calls the tool functions once per gridpoint, fits a
quintic to $p'$ in each interval and evaluates all model and verification
samples from it. The rows are then linearized at the exact sample position, and
one test on the norm skips samples whose trust region stays inside the limit.

- **Accuracy.** Every new interval is compared with one more call of the
  highest-order function inside it, with a tolerance of `1e-4`. Intervals are
  split at path breakpoints, and in halves where the comparison fails.
- **Scope.** Constraints with the same `axes` share a curve. Limits may vary
  along the path. It is used in fast mode and by the output verification of
  `TOPPRA`, for `enforcement.tolerance >= 5e-4` and `PiecewisePolyPath`.
- **Fallback.** Constraints call their functions at every sample, as in strict
  mode, when the functions do not describe one point in a fixed frame (such as
  an acceleration that includes gravity, or a velocity in the tool frame), when
  the comparison keeps failing, for subclasses of the constraints, and for a
  tool jerk limit without a tool acceleration limit on the same `axes`.

### Interpolated joint torques (`src/algorithm/torque_curve.cpp`)

Along a path, the torques of `JointTorque` are $\tau = a(s)\,\ddot s +
b(s)\,\dot s^2 + c(s)$ with $a = M q'$, $b = M q'' + C(q, q') q'$ and
$c = g(q)$. `TorqueCurve` evaluates $a$, $b$ and $c$ with three calls of the
inverse dynamics per gridpoint and three more in the middle of each interval,
and interpolates them with a parabola in between. The model of `TOPPRA3` and the
output verification take their samples from it.

- **Accuracy.** Each parabola is compared with two more calls, for motions that
  reach the torque limits or the joint speed limits, with a tolerance of `2e-4`
  of the torque limits. Intervals are split at path breakpoints, where $b$ can
  jump with $q''$, and in halves where the comparison fails.
- **Scope.** One `JointTorque` with limits on both sides of zero that are
  constant between gridpoints, on at most `8` joints. Like tool curves, it is used in fast mode and by the
  output verification of `TOPPRA`, for `enforcement.tolerance >= 5e-4` and
  `PiecewisePolyPath`.
- **Fallback.** The inverse dynamics are called at every sample, as in strict
  mode, for other torque constraints and their subclasses, and when the
  comparison keeps failing, such as for a function with friction.

The torque rates of `JointTorqueRate` come from the same curve:
$\dot\tau = a\,\dddot s + (a' + 2b)\,\dot s\,\ddot s + b'\,\dot s^3 + c'\,\dot s$.

- **Interpolant.** The derivatives lose one order of accuracy, so $a$, $b$ and
  $c$ are quartics with a rate limit, from nine calls of the inverse dynamics
  inside each interval. Each piece is compared with one call for the torques and
  two of the torque rate, with a tolerance of `5e-4` of the rate limits.
- **Scope.** One `JointTorqueRate` with such limits on both sides of zero.
  The inverse dynamics are those of the `JointTorque`, or of the
  `JointTorqueRate` itself if it is made from them. A rate limit with an
  analytic derivative therefore needs a `JointTorque` limit too.
- **Fallback.** If only the comparison of the rate fails, such as for functions
  that belong to different models, the torques stay on the curve and the rate
  function is called at every sample.

### Solver settings with interpolated constraints

With a tool or torque curve, the interpolated rows are the largest part of the
linear programs, and `TOPPRA3` in fast mode saves on them. Without one, none of
this applies:

- **Coarse first steps.** The first continuation steps, far from the limits,
  use an LP tolerance of `1e-1`, norm polytopes with `8` (acceleration) and
  `12` (jerk) faces and, with a tool jerk limit, no samples inside intervals
  away from the ends. A step that fails is repeated with the full model.
  Later steps divide the violation by `14`, with LP tolerances of `5e-2` and
  `5e-3` until the last steps.
- **Local trust radii.** Each gridpoint moves at most twice as far as the last
  step around it. Most of the profile settles early, and smaller boxes let the
  row screening drop more rows.
- **Loose first solves.** With a torque curve and no tool curve, solves that the
  output verification follows up stop at a duration change of `1e-2`, and their
  first optimization step uses an LP tolerance of `2e-2`.
- **Loose torque rates.** With a torque rate on the curve, those solves also
  accept violations of `1e-2` in the model instead of `5e-3`. The last solve and
  the output verification keep their tolerances.

## Gridpoint selection

When neither explicit `gridpoints` nor `intervals` is specified, `TOPPRA3`
constructs a unit-invariant grid from path geometry:

- Each segment of a `PiecewisePolyPath` receives `intervalsPerSegment` (`10`
  in fast mode, `15` in strict mode) intervals, with global floor
  `minIntervals` (`40`) and optional cap `maxIntervals` (default `0`, uncapped).
- Segments shorter than `15 / 400` of total path length receive intervals
  proportional to length or angular turn in $q'$ (whichever is larger),
  keeping tight blends resolved without oversampling dense splines.
- Adjacent intervals satisfy 2:1 grading, growing geometrically away from short
  blends.
- Path-varying limits that change in steps get a gridpoint at each step
  (`src/algorithm/limit_steps.cpp`): a gridpoint within `0.3` of an interval
  moves there, otherwise one is added. A step within `0.02` of an interval from a
  path breakpoint, another step or an end of the path is skipped. Each interval
  then has one limit, and the gridpoint takes the tighter side. Limits that change
  continuously raise the floor to `100` intervals instead.
- Generic `GeometricPath` subclasses estimate segments from turns of $q'$.

`TOPPRA` seeds toppra's interpolation-error bisection
(`GeometricPath::proposeGridpoints`, the one public gridpoint proposer) with
the `TOPPRA3` grid for `PiecewisePolyPath` inputs so short blends are never
skipped.

### Grid strategy comparison

The relative grid study below compares strategies on a common baseline across
three suites (local re-solves disabled):

- **A:** 60 6- and 7-DOF arm motions (3–20 waypoints, $v \in [1.5, 3.5]$,
  $a \in [4, 15]$, $j \in [30, 900]$).
- **B:** 120 robustness problems (1–7 DOF, 2–40 waypoints, amplitudes from
  `1 mrad` to `3 rad`, limits spanning two orders of magnitude).
- **C:** Suite B with velocity limits divided by 10–1,000 (slow precision
  moves).

Excess duration is relative to the shortest trajectory found by any scheme
(`mean / p95 / max`); times are median full `compute_trajectory` runtimes
including limit enforcement (pre-PR #7 baseline for relative comparison):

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
| toppra proposal (err `1e-3`) | 264 / 369 | 0.10 / 0.29 / 0.5 % | 30 ms | 0.89 / 2.78 / 23.2 % | 19 ms | 1.47 / 7.70 / 26.9 % | 13 ms |
| toppra proposal (err `1e-4`) | 817 / 1,086 | 0.02 / 0.13 / 0.3 % | 124 ms | 0.19 / 1.17 / 3.1 % | 36 ms | 0.22 / 1.37 / 2.7 % | 28 ms |
| Uniform in time, 100 | 100 / 100 | 0.30 / 1.04 / 1.3 % | 15 ms | 2.14 / 8.71 / 24.8 % | 14 ms | 6.06 / 21.67 / 28.6 % | 11 ms |
| Uniform in time, 200 | 200 / 200 | 0.12 / 0.36 / 0.5 % | 31 ms | 0.74 / 2.51 / 9.9 % | 26 ms | 2.65 / 8.95 / 15.7 % | 18 ms |
| Following path turns | 130 / 197 | 0.17 / 0.37 / 0.5 % | 16 ms | 0.51 / 1.86 / 5.7 % | 16 ms | 0.60 / 2.11 / 3.9 % | 9 ms |

Beyond ~100 intervals per segment, SLP convergence slows and durations can
degrade. Current absolute runtimes are reported in [Benchmarks](#benchmarks).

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
  valid waypoints automatically guarantee joint position limits along the
  whole blended path.
- Near-duplicate waypoints (within `duplicate_tolerance`, default `1e-6` of
  path length, capped by the minimum blend tolerance) and interior collinear
  waypoints (within `collinear_tolerance`, default `1e-6`, capped by blend
  tolerance) are collapsed so densely resampled planner output does not
  introduce spurious breakpoints.

6-DOF random waypoints ($v = 2$, $a = 8$, $j = 80$), mean duration over 6
paths and median compute time on default gridpoints (pre-PR #7 relative study;
[blended path benchmark](https://github.com/hashb/vegam_demos/blob/main/benchmarks/benchmark_blended_paths.py)):

| Path | 4 waypoints | 8 waypoints | 20 waypoints | 40 waypoints |
|---|---|---|---|---|
| Stopping at each waypoint | 4.19 s, 7 ms | 9.37 s, 16 ms | 24.55 s, 46 ms | 21.87 s, 119 ms |
| Blended, `1e-4 rad` | 4.16 s, 11 ms | 9.32 s, 32 ms | 24.56 s, 115 ms | 21.66 s, 204 ms |
| Blended, `1e-3 rad` | 4.11 s, 9 ms | 9.20 s, 29 ms | 24.07 s, 101 ms | 20.59 s, 276 ms |
| Blended, `0.01 rad` | 3.97 s, 6 ms | 8.75 s, 24 ms | 22.83 s, 68 ms | 17.87 s, 202 ms |
| Blended, `0.05 rad` | 3.80 s, 5 ms | 8.25 s, 14 ms | 21.42 s, 44 ms | 15.05 s, 109 ms |
| Blended, `0.2 rad` | 3.49 s, 4 ms | 7.23 s, 10 ms | 18.50 s, 21 ms | 14.31 s, 59 ms |
| Blended, unbounded | 3.22 s, 4 ms | 6.52 s, 8 ms | 16.60 s, 19 ms | 14.31 s, 59 ms |
| Lines + `smoothPath`, `0.05 rad` | 4.06 s, 9 ms | 9.24 s, 26 ms | 25.31 s, 187 ms | — |
| Lines + `smoothPath`, `0.2 rad` | 3.45 s, 3 ms | 7.13 s, 8 ms | 18.43 s, 30 ms | — |
| Spline (`0.1–0.9 rad` off lines) | 3.81 s, 1 ms | 8.25 s, 4 ms | 21.46 s, 12 ms | 15.90 s, 45 ms |

Always stick with the default proposed gridpoints when using `BlendedPath`: a
blend shorter than a fixed uniform interval still gets caught by limit
enforcement, forcing unnecessary uniform slowdowns.

### Path smoothing (`smoothPath`)

`smoothPath` adds a clamped cubic deviation spline whose sample deviations
minimize the discrete integral of $\|q''\|^2$ subject to
$|d_k[j]| \le \text{tol}[j]$ (and optional joint position bounds
`[lower_bound, upper_bound]`), leaving endpoint positions and slopes
unchanged. Each joint decouples into a pentadiagonal box-constrained QP solved
via projected Newton with a
[Bertsekas (1982)](references.md#numerical-optimization-and-differential-geometry)
Armijo line search.

- Cubic extrema are found analytically on every interval and rescaled if
  needed so deviation bounds hold continuously between samples.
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

- **`ToolVelocityNorm`** is exact: $x \le (\text{limit} / \|v'\|)^2$.
- **`ToolAccelerationNorm`** projects $A u + B x + C$ onto an orthonormal 2D
  frame $(e_1, e_2)$ spanning $(A, B)$ and inscribes a `directions`-gon
  (default 16, maximum inradius gap $1 - \cos(\pi / \text{directions}) = 1.9\%$,
  or $0.5\%$ at 32) inside the admissible disk. When rest lies strictly inside
  the disk along $e_2$, the chord endpoints become polygon vertices so rest
  and pure tangential starts/stops remain exact.
- **`ToolJerkNorm`** decomposes
  $j = A \dddot s + B \dot s \ddot s + C \dot s^3 + E \dot s + D$ into its
  (at most 3D) subspace. Planar spans use an inscribed 2D `directions`-gon
  with consistent arc splits across each interval; full 3D spans use an
  inscribed polyhedron (default 32 faces: truncated icosahedron, inradius
  `0.9226`, vertices aligned with $\pm A$) carried along a twist-free
  [Bishop (1975)](references.md#numerical-optimization-and-differential-geometry)
  parallel-transport frame.

## Benchmarks

The [benchmark suite](https://github.com/hashb/vegam_demos/tree/main/benchmarks)
includes build instructions, scripts, and a
[comparison with toppra Python and C++](https://github.com/hashb/vegam_demos/tree/main/benchmarks/toppra_comparison).

### Apple M4 Max (`aarch64`)

Measured with `bench_vegam 2` (Apple Clang, Release `-O3 -DNDEBUG`, median of
3 passes) comparing before and after the `BandedLP` / `TOPPRA3` optimization
pass:

| Workload | Before | Current | Speedup |
|---|---:|---:|---:|
| `TOPPRA3_N50_enf` | 2.64 ms | **1.28 ms** | **2.06×** |
| `TOPPRA3_N100_enf` | 5.45 ms | **2.30 ms** | **2.37×** |
| `TOPPRA3_N200_enf` | 15.68 ms | **4.39 ms** | **3.57×** |
| `TOPPRA3_N400_enf` | 23.48 ms | **8.09 ms** | **2.90×** |
| `SUITE30` (30 random 6/7-DOF, `30/30`) | 182.58 ms | **80.52 ms** | **2.27×** |
| `BLEND_w8` (`tol = 0.01 / 0.05`) | 23.63 / 14.03 ms | **6.84 / 4.81 ms** | **3.46× / 2.92×** |
| `BLEND_w20` (`tol = 0.01 / 0.05`) | 78.03 / 34.79 ms | **28.89 / 10.69 ms** | **2.70× / 3.25×** |
| `BLEND_w40` (`tol = 0.01 / 0.05`) | 179.47 / 70.11 ms | **65.79 / 22.96 ms** | **2.73× / 3.05×** |
| `LONG200_single` (200 blended waypoints) | 255.16 ms | **111.47 ms** | **2.29×** |
| `LONG200_enf` (200 blended waypoints) | 507.56 ms | **134.01 ms** | **3.79×** |
| `DYN3DOF` (`ok=1`, `sat=1`) | 153.22 ms | **123.50 ms** | **1.24×** |

Across the 56 `TOPPRA3` benchmarks in `vegam_demos`, median speedup is
**2.81×** geometric mean (range `1.69×–5.34×`) with identical success rates
and no duration regressions above `0.05%`.

(x86-64-intel-xeon-sapphire-rapids)=

### `x86_64` (Intel Xeon Sapphire Rapids)

Measured on a single GCP `c3-standard-4` instance (Intel Xeon Platinum 8481C,
GCC 13.3.0, portable SSE2 `-DVEGAM_NATIVE_ARCH=OFF`, median of 3 interleaved
passes):

| Workload | Before | Current | Speedup |
|---|---:|---:|---:|
| `TOPPRA_N400` | 0.40 ms | **0.35 ms** | **1.14×** |
| `TOPPRA3_N50_enf` | 6.45 ms | **3.49 ms** | **1.85×** |
| `TOPPRA3_N100_enf` | 12.31 ms | **5.95 ms** | **2.07×** |
| `TOPPRA3_N200_enf` | 32.21 ms | **12.46 ms** | **2.58×** |
| `TOPPRA3_N400_enf` | 50.48 ms | **22.24 ms** | **2.27×** |
| `SUITE30` (30 random 6/7-DOF, `30/30`) | 407.45 ms | **193.75 ms** | **2.10×** |
| `BLEND_w8` (`tol = 0.01 / 0.05`) | 49.48 / 29.45 ms | **15.90 / 11.00 ms** | **3.11× / 2.68×** |
| `BLEND_w20` (`tol = 0.01 / 0.05`) | 163.01 / 71.49 ms | **65.60 / 25.08 ms** | **2.48× / 2.85×** |
| `BLEND_w40` (`tol = 0.01 / 0.05`) | 393.40 / 153.51 ms | **152.64 / 52.74 ms** | **2.58× / 2.91×** |
| `LONG200_single` | 593.74 ms | **277.51 ms** | **2.14×** |
| `LONG200_enf` | 1186.42 ms | **332.80 ms** | **3.56×** |
| `WAYPOINT_w6 / w12 / w25` | 19.99 / 126.21 / 524.69 ms | **9.21 / 42.39 / 191.10 ms** | **2.17× / 2.98× / 2.75×** |
| `BLP_T3_n200 / n400 / n800` | 1.40 / 3.30 / 6.60 ms | **1.22 / 2.79 / 6.05 ms** | **1.15× / 1.18× / 1.09×** |
| `BLP_WP_n150 / n300_feas` | 0.14 / 0.27 ms | **0.013 / 0.026 ms** | **10.65× / 10.48×** |

:::{note}
**Portable SSE2 vs. `-DVEGAM_NATIVE_ARCH=ON`.** The default portable SSE2
build is already close to peak speed on `x86_64`. Enabling
`-DVEGAM_NATIVE_ARCH=ON` typically changes end-to-end runtime by only a few
percent—and can be slightly slower on some `x86_64` workloads (for instance,
`BLEND_w40` `tol = 0.01`: `158.84 ms` native vs. `152.64 ms` SSE2 on Sapphire
Rapids)—so leave it `OFF` unless you benchmark your specific workload.
:::

### Robustness summary

Across 300 random problems (1–7 DOF, 2–40 waypoints, amplitudes from `1 mrad`
to `3 rad`, limits spanning two orders of magnitude, 4 grid choices) plus 300
slow-motion variants (velocity limits divided by 10–1,000, down to
`0.1 mrad/s`), 100% of trajectories satisfy every limit (peak dense violation
$\le 0.015\%$). Across 400 random splines using default gridpoints, zero
internal velocity stops occur.

## Further reading

See [Research references](references.md) for the annotated bibliography
behind every algorithm and numerical solver cited on this page.
