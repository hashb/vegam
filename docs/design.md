# Design and internals

Low-level solver engineering, gridpoint selection, path blending and smoothing
algorithms, static headroom scaling, and tool-norm polytopes. For the three-phase mathematical walkthrough, see
[How vegam works](guide/index.md); for installation and usage, see
[Getting started](getting-started.md).

## Solver implementation

vegam is a self-contained C++17 library whose only dependency is Eigen, with
no external LP, dynamics, or kinematics dependencies. All hot paths remain
single-TU portable C++17 (no OpenMP runtime, no arch-specific intrinsics, no
runtime ISA dispatch).

### `solver::QuinticIPM` and `TOPPRA3` hot paths (`src/solver/quintic_ipm.cpp`)

When third-order constraints are present, `TOPPRA3` optimizes the exact
`QuinticSpline` nodal states $(x_k, a_k) = (\dot s_k^2, \ddot s_k)$ directly
in one nonlinear primal-dual barrier interior-point pass (no outer SLP loop and
no finite-difference proxy; second-order `TOPPRA` is only used as a starting
point for moving-end problems or as a fallback when standing still violates a
limit). The approach is inspired by the direct banded interior-point solver of
[Chen & Ding (2026)](references.md#jerk-constrained-topp-and-third-order-speed-planning):

- **Band-3 / Band-5 $LDL^T$ (`src/solver/band3_cholesky.hpp`).**
  Every interval couples only $(x_k, a_k, x_{k+1}, a_{k+1})$, so the exact
  Newton KKT Hessian has half-bandwidth 3 (`Band3Cholesky`)—or half-bandwidth 5
  (`Band5Cholesky`) when strict mode enables the $C^3$ knot jerk-jump
  pseudo-Huber penalty—and solves in $O(N)$ time with Jacobi diagonal scaling
  and Gershgorin indefinite regularization fallback.
- **Flat contiguous pools + dynamic active working set.** All knot and
  collocation constraints are packed into flat contiguous arrays (`FlatBox2`,
  `FlatNorm2`, `FlatBox3`, `FlatNorm3`). When `ToolCurve` is active (fast mode
  on `PiecewisePolyPath`), tool norm constraints use exact smooth Euclidean
  norms with no inscribed-polygon faces; strict mode also enables a quadratic
  acceleration bulge penalty and a Bernstein degree-4 velocity hull. For large
  problems (`totalRows > 400`), an active working set evaluates only
  near-active rows per Newton step and promotes newly violated rows with exact
  time-scaling/chord recovery.
- **Multigrid warm start & incremental local retries.** On long grids
  ($N \ge 100$), a 2-level coarse-to-fine solve (stride `N / 128`, between 4 and
  12, preserving all limit step knots, zero robot callbacks) prolongates an exact $C^2$ `QuinticSpline`
  warm start. Enforcement retries update only modified knots/intervals
  incrementally (`ActiveSet` carry-over) and restrict local fixes to an
  $O(|W|)$ active knot window.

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
derivatives $p', p'', p'''$ of the tool position. For the tool constraints
(componentwise and norm), `ToolCurve` samples the tool functions along the path,
fits polynomials to $p'$ and evaluates all model and verification samples from
them. `TOPPRA3` evaluates smooth Euclidean norms (`FlatNorm2` / `FlatNorm3`)
directly from the curve inside `QuinticIPM`, while `TOPPRA` compiles
second-order stage rows from it.

- **Fitting.** The curve is fitted once per path, on the spans between path
  breakpoints and limit steps, and then mapped to each grid. Refining the grid
  therefore calls no tool function again. Each piece is a quintic, or a quartic
  if only the tool velocity is limited.
- **Accuracy.** Every piece is compared with further calls of the tool functions
  inside it, with a tolerance of `1e-4`, and halved up to 8 times where the
  comparison fails.
- **Scope.** Constraints with the same `axes` share a curve. Componentwise
  constraints can have up to three components. Limits may vary along the path.
  It is used when `PlanOptions::fast_mode` is `true` and the path is a
  `PiecewisePolyPath`.
- **Fallback.** Constraints call their functions at every sample, as in strict
  mode, when the functions do not describe one point in a fixed frame (such as
  an acceleration that includes gravity, or a velocity in the tool frame), when
  the comparison keeps failing, and for subclasses of the constraints.

### Interpolated joint torques (`src/algorithm/torque_curve.cpp`)

Along a path, the torques of `JointTorque` are $\tau = a(s)\,\ddot s +
b(s)\,\dot s^2 + c(s)$ with $a = M q'$, $b = M q'' + C(q, q') q'$ and
$c = g(q)$. `TorqueCurve` evaluates $a$, $b$ and $c$ with three calls of the
inverse dynamics at five points of each piece and interpolates them with
quartics. The model of `TOPPRA` and `TOPPRA3` and the output verification take
their samples from it.

- **Fitting.** Like tool curves, it is fitted once per path on the spans between
  path breakpoints, where $b$ can jump with $q''$, and limit steps.
- **Accuracy.** Each piece is compared with further calls between the five
  points, for motions that reach the torque limits or the joint speed limits,
  with a tolerance of `2e-4` of the torque limits, and halved up to 8 times
  where the comparison fails.
- **Scope.** One `JointTorque` with limits on both sides of zero that are
  constant or change only in steps, with any number of joints. It is used when
  `PlanOptions::fast_mode` is `true` and the path is a `PiecewisePolyPath`.
- **Fallback.** The inverse dynamics are called at every sample, as in strict
  mode, for other torque constraints and their subclasses, and when the
  comparison keeps failing, such as for a function with friction.

The torque rates of `JointTorqueRate` come from the same curve:
$\dot\tau = a\,\dddot s + (a' + 2b)\,\dot s\,\ddot s + b'\,\dot s^3 + c'\,\dot s$.

- **Accuracy.** With a rate limit, each piece is also compared with two calls of
  the torque rate, with a tolerance of `5e-4` of the rate limits.
- **Scope.** One `JointTorqueRate` with such limits on both sides of zero.
  The inverse dynamics are those of the `JointTorque`, or of the
  `JointTorqueRate` itself if it is made from them. A rate limit with an
  analytic derivative therefore needs a `JointTorque` limit too.
- **Fallback.** If only the comparison of the rate fails, such as for functions
  that belong to different models, the torques stay on the curve and the rate
  function is called at every sample.

### Solver settings with interpolated constraints

With a tool or torque curve, `TOPPRA3` in fast mode starts from a coarser grid
(`kCurveIntervalsPerSegment = 6`) with fewer endpoint levels
(`kCurveEndpointRefinement = 5`, or 8 at an end where $q' = 0$), unless limits
change continuously along the path. Like every enforced fast-mode solve with
third-order limits, it applies an initial safety margin of
`kLimitMargin = 4.5e-3`, so the first `QuinticIPM` solve usually passes the
output verification without a retry or a grid refinement.

## Gridpoint selection

When neither explicit `gridpoints` nor `intervals` is specified, `TOPPRA3`
constructs a unit-invariant grid from path geometry:

- Each segment of a `PiecewisePolyPath` receives `intervalsPerSegment` (`10`
  in fast mode, `6` with curves, `15` in strict mode) intervals, with global
  floor `minIntervals` (`40`) and optional cap `maxIntervals` (default `0`,
  uncapped).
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
skipped. That seed already follows the path, so the bisection stops at an error
of `2.5e-4` there instead of `1e-4`, which saves about a third of the gridpoints.
Without limit enforcement it still goes to `1e-4`, because nothing would correct
what a coarser grid overshoots between gridpoints.
The intervals next to the ends of the path and to each limit step are then halved
`4` times toward that point, where the acceleration changes most.

## Blended paths and path smoothing

### Blended paths (`blendedWaypoints` / `BlendedPath`)

Each interior corner between straight segments is replaced by a symmetric
polynomial blend (degree 4 to 6) matching both lines with continuous $q'$ and
$q''$, parameterized by Euclidean arc length along the polyline:

- When bounded by `tolerance`, the degree-6 profile concentrates curvature at
  the midpoint (where jerk-limited speed is lowest), reaching
  $6.4 \cdot \text{tol} / |\Delta u|$ along each adjacent line. This is faster
  than a flatter degree-4 blend.
- When bounded by short adjacent segments, the blend interpolates smoothly
  toward the flatter degree-4 shape, which is faster when acceleration binds.
- Every blend stays inside the convex hull of its corner and endpoints, so
  valid waypoints automatically guarantee joint position limits along the
  whole blended path.
- Near-duplicate waypoints (within `duplicate_tolerance`, default `1e-6` of
  path length, capped by the minimum blend tolerance) and interior collinear
  waypoints (within `collinear_tolerance`, default `1e-6`, capped by blend
  tolerance) are collapsed so densely resampled planner output does not
  introduce spurious breakpoints.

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

### Tool norm constraints

In fast mode on `PiecewisePolyPath` with `ToolCurve` active, `TOPPRA3` enforces
`ToolAccelerationNorm` and `ToolJerkNorm` directly as smooth Euclidean norm
constraints (`FlatNorm2` / `FlatNorm3`) inside `QuinticIPM`. Otherwise
(`TOPPRA`, strict mode, or non-curve paths):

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

Current benchmarks, with build instructions, scripts and a comparison with
toppra, are in the [`vegam_demos`](https://github.com/hashb/vegam_demos/tree/main/benchmarks)
repository.

The default portable SSE2 build is already close to peak speed on `x86_64`, and
`-DVEGAM_NATIVE_ARCH=ON` can even be slower on some workloads. Leave it `OFF`
unless you benchmark your specific workload.

## Robustness testing

The fuzz harness (`tests/fuzz`) plans random problems and checks every result
independently against its limits. It covers 22 families of problems, from
1-joint micro-motions to 6-joint tool motions through singularities, with
constant and path-varying joint, torque, and tool limits. It runs on every pull
request with both `strictPlanOptions()` and `fastPlanOptions()`, and nightly with
new seeds.

These runs use `--skip-narrow-drops`, which leaves out one kind of problem: a
single slow zone that covers 0.1% to 5% of the path. Zones narrower than 0.5% can
be missed because of the
[verification resolution](guide/limit-enforcement.md#path-varying-limits). The
wider ones should always be enforced, but the flag skips these problems too.

## Further reading

See [Research references](references.md) for the annotated bibliography
behind every algorithm and numerical solver cited on this page.
