# Design and internals

Solver implementation, interpolated constraint models, gridpoint selection, limit enforcement
thresholds, and path blending and smoothing. For the formulation, see
[How vegam works](guide/index.md).

(solver-implementation)=

## Solvers

vegam is portable C++17 with Eigen as its only dependency. It has no external LP, NLP, dynamics, or
kinematics library, no threads, and no architecture-specific intrinsics.

(solver-quinticipm-and-toppra3-hot-paths)=

### `solver::QuinticIPM` (`src/solver/quintic_ipm.cpp`)

The primal-dual barrier interior-point solver of `TOPPRA3`. It optimizes the nodal states
$(x_k, a_k) = (\dot s_k^2, \ddot s_k)$ of the
[`QuinticSpline`](guide/toppra3.md#quintic-parameterization) directly, without an outer SLP loop or finite
differences.

- **Banded $LDL^T$** (`src/solver/band3_cholesky.hpp`). The KKT Hessian has half-bandwidth 3
  (`Band3Cholesky`). In strict mode, a pseudo-Huber penalty on jerk jumps at gridpoints increases it to 5
  (`Band5Cholesky`). Both factorize in $O(N)$ with Jacobi scaling, and fall back to Gershgorin
  regularization if the matrix is indefinite.
- **Constraint pools and working set.** Gridpoint and collocation constraints are packed into contiguous
  arrays (`FlatBox2`, `FlatNorm2`, `FlatBox3`, `FlatNorm3`). Above 400 rows, each Newton step evaluates
  only an active working set of near-active rows. Newly violated rows are promoted.
- **Coarse-grid warm start.** For $N \ge 100$, a coarse solve with stride $N / 128$, clamped to $[4, 12]$, is
  prolongated as a $C^2$ `QuinticSpline`. It keeps all limit steps and does not call the model.
  For moving-end problems, or when rest is infeasible and the relaxed solve fails, Phase I starts
  from the `TOPPRA` profile. Otherwise, when rest is infeasible, the solver first solves without
  the constraints that rest violates, then restores them with a damped Gauss-Newton Phase I.
- **Local re-solves.** Enforcement retries update only modified gridpoints and intervals, and freeze the
  states outside a window $W$, at $O(|W|)$ cost. This applies if at most $N/3$ intervals are affected
  ($3N/4$ for $N < 100$). If the local solve fails, a full-grid warm solve follows, then a cold one.

(solver-lp2d)=

### `solver::LP2D` (`src/solver/lp2d.cpp`)

An allocation-free, warm-started incremental LP solver for two variables
([Seidel, 1991](references.md#numerical-optimization-and-differential-geometry)), with rows normalized in
scaled coordinates. If boundary updates exceed a budget of `4 * nrows`, the remaining rows are shuffled
with a fixed seed. This avoids worst-case quadratic behavior and makes results deterministic across
platforms.

(solver-zuegig)=

### `zuegig` (`src/algorithm/zuegig/`)

Multi-waypoint jerk-limited optimizer used by `planWaypoints()`, adapted from
[Ruckig](references.md#jerk-limited-waypoint-trajectories). `waypoints_start.cpp` builds
path-following initial guesses, `reach.hpp` provides closed-form fixed-time reachability bounds and
adjoint gradients, `waypoints_exact.cpp` solves the trust-region cutting-plane SLP with structured
block-tridiagonal or per-DoF-chain Cholesky factorizations, and `waypoints_calculator.cpp` with
`plateau.hpp` realizes and synchronizes the exact 7-phase profiles. See
[Zuegig: exact-limits waypoint optimization](guide/zuegig-algorithm.md).

## Fast and strict mode

`PlanOptions()` and `plan()` use fast mode, and `strictPlanOptions()` uses strict mode. See
[Fast and strict options](guide/diagnostics.md#fast-and-strict-options) for how to choose.

| | Fast mode | Strict mode |
|---|---|---|
| Tool constraints | Interpolated with `ToolCurve` | Callback at every sample |
| Torque and torque-rate constraints | Interpolated with `TorqueCurve` | Callback at every sample |
| Intervals per path segment | 10, or 6 with interpolation | 15 |
| Endpoint refinement levels (halvings) | 6, or 5 with interpolation (8 where $q' = 0$) | 8 |
| Initial margin, second- and third-order constraints | 0.45% | none |
| Initial margin, velocity at gridpoints | 0.05% | none |
| Local re-solve radius [gridpoints] | 3 | 4, or 6 for $N \ge 200$ |
| Acceleration bulge and jerk-jump penalties | no | yes |
| Degree-4 Bernstein velocity hull | no | yes |

The margins apply to `TOPPRA3` with limit enforcement, so that the first solve usually passes
verification without a retry.

(interpolated-tool-motion)=

### Interpolated tool motion (`src/algorithm/tool_curve.cpp`)

Along a path, tool velocity, acceleration, and jerk depend only on the derivatives $p', p'', p'''$ of the
tool position. In fast mode, `ToolCurve` samples the tool callbacks and fits piecewise quintics to $p'$
(quartics if only the velocity is limited). All model and verification samples are evaluated from the
fit.

- **Scope.** The path is a `PiecewisePolyPath`, and the callbacks describe one point in a fixed frame.
  Otherwise, such as for an acceleration that includes gravity, a velocity in the tool frame, or a subclass
  of a built-in constraint, the callbacks are evaluated at every sample, as in strict mode.
- **Accuracy.** Each piece is validated against additional callback evaluations with a tolerance of
  `1e-4`, and bisected up to 8 times. If validation still fails, interpolation is disabled.
- **Cost.** The fit is made once per path, on the spans between path breakpoints and limit steps. Grid
  refinement makes no further callbacks. Constraints with the same `axes` share a fit.

(interpolated-joint-torques)=

### Interpolated joint torques (`src/algorithm/torque_curve.cpp`)

Along a path, the torque is $\tau = a(s)\,\ddot s + b(s)\,\dot s^2 + c(s)$ with $a = M q'$,
$b = M q'' + C(q, q') q'$, and $c = g(q)$. `TorqueCurve` evaluates $a$, $b$, and $c$ with three
inverse dynamics calls at each of five nodes per piece, and interpolates them with quartics. The
torque rate follows from the same curves:
$\dot\tau = a\,\dddot s + (a' + 2b)\,\dot s\,\ddot s + b'\,\dot s^3 + c'\,\dot s$.

- **Scope.** The path is a `PiecewisePolyPath`, with one `JointTorque` whose bounds are on both sides of zero
  and piecewise constant. One `JointTorqueRate` with such bounds can share the curve. If the rate has its own
  analytic derivative, a `JointTorque` is also required.
- **Accuracy.** Each piece is validated with a tolerance of `2e-4` of the torque bounds and `5e-4` of the rate
  bounds, and bisected up to 8 times. If validation still fails, such as for a model with friction, the
  callback is evaluated at every sample.

(gridpoint-selection)=

## Gridpoint selection

Without explicit `gridpoints` or `intervals`, `TOPPRA3` builds a unit-invariant grid from the path
geometry:

- Each `PiecewisePolyPath` segment gets a fixed number of intervals (see the table above), with at least 40
  in total.
- Short segments, such as corner blends, get fewer, in proportion to their length or to the turn angle of
  $q'$, whichever is larger.
- Adjacent intervals satisfy 2:1 grading.
- The first and last intervals are halved geometrically.
- Path breakpoints and limit steps are gridpoints. Nearby gridpoints are snapped to them, which avoids
  sliver intervals.
- Continuously varying limits raise the minimum to 100 intervals.
- For a custom `GeometricPath`, segments are estimated from the turns of $q'$.

`TOPPRA` seeds toppra's interpolation-error bisection with this grid, down to an error of `2.5e-4`, or `1e-4`
without limit enforcement. It then halves the intervals next to the path ends and limit steps 4 times
toward that point, where the acceleration changes most.

(limit-enforcement-settings)=

## Limit enforcement settings

[Limit enforcement](guide/limit-enforcement.md) describes the algorithm. Its densities and
thresholds are:

**Samples per interval:**

| Trajectory | Samples |
|---|---|
| `ConstAccel` on a cubic path | `samples_per_segment` (4, or 32 with `strictPlanOptions()`) |
| `QuinticSpline` on a cubic path, limits constant in each interval, tolerance of at least `5e-4` | at least 10 |
| Everything else | at least 16 |

One-sided samples at gridpoints, samples near path breakpoints, and the predicted parabolic peaks of
consecutive samples are added to these.

**Corrections:**

- **Tightening.** A violation by a factor $r$ tightens the bound by $1 / (r \cdot 1.003)$ at nearby
  gridpoints. The maximum distance is 1 gridpoint for velocity, 2 for second-order, and 3 for third-order
  constraints.
- **Collocation insertion.** On the first retry, a violation above $r = 1.002$ inside an interval inserts a
  collocation point there instead. Each interval can get up to 3.
- **Small slowdown.** After 4 solves, a uniform time scale of at most 1.001 is accepted if it removes the
  residual violation.
- **Grid refinement.** Otherwise, the affected intervals are bisected. Refinement is also triggered if
  static headroom was more than halved, if the velocity profile has an interior near-zero dip, or if a
  target duration is missed by at most 10%.

(static-headroom-scaling-gravity-torques)=

### Static headroom scaling

Time scaling shrinks only the dynamic terms of an affine constraint, not its static term $F_c$, such as the
gravity torque. Only the **headroom** $g - F_c$ is available for motion. Enforcement tightens the
headroom instead of the bound, $F_a u + F_b x \le \text{scale}\,(g - F_c)$, and measures violations in
headroom units by root-finding on $\lambda \mapsto \text{ratio}(\sqrt{\lambda}\,\dot q, \lambda\,\ddot q, \dots)$.

### Unit invariance

Stage tolerances scale with an arc-length-weighted median of $\dot s^2$. Durations agree to about 9
digits for path intervals from `1e-5` to `1e7` and motion scales from `1e-3` to `1e5`.

(tool-norm-constraints)=

## Tool norm constraints

With `ToolCurve`, `TOPPRA3` enforces tool acceleration and jerk norms as smooth Euclidean norm constraints
(`FlatNorm2`, `FlatNorm3`). In all other cases:

- **`ToolVelocityNorm`** is still exact: $x \le (\text{limit} / \|v'\|)^2$.
- **`ToolAccelerationNorm`** is linearized with an inscribed `directions`-gon in the plane of its $u$ and $x$
  coefficient vectors. The inradius gap is at most $1 - \cos(\pi / \text{directions})$: 1.9% for 16 sides and
  0.5% for 32. Polygon vertices are aligned so that rest and purely tangential starts and stops are exact.
- **`ToolJerkNorm`** uses an inscribed polygon if the jerk coefficients span a plane, and an inscribed
  polyhedron in 3D. The default has 32 faces (truncated icosahedron, inradius 0.9226), and is carried along the
  path in a parallel-transport frame
  ([Bishop, 1975](references.md#numerical-optimization-and-differential-geometry)).

(blended-paths-and-path-smoothing)=

## Blended paths and path smoothing

### Corner blends (`blendedWaypoints`, `BlendedPath`)

Each interior corner is replaced by a symmetric polynomial blend of degree 4 to 6 with continuous $q'$ and
$q''$. The path position is the Euclidean arc length of the polyline.

- **Bounded by `tolerance`:** a degree-6 profile concentrates curvature at the midpoint, which is
  faster than a flatter degree-4 blend. It extends $6.4 \cdot \text{tol} / |\Delta u|$ along each line, where
  $\Delta u$ is the change in the unit direction.
- **Bounded by segment length:** the blend approaches the flatter degree-4 shape, which is faster when
  acceleration binds.
- **Convex hull:** each blend stays in the convex hull of its corner and endpoints. If the waypoints are
  within box limits on joint position, so is the path.

(path-smoothing-smoothpath)=

### Curvature smoothing (`smoothPath`)

Adds a clamped cubic deviation spline that minimizes a discretization of $\int \|q''\|^2\,\mathrm{d}s$ subject to
per-joint deviation bounds. Endpoint positions and slopes are unchanged. Each joint decouples into a
pentadiagonal box-constrained QP, solved with a projected Newton method with Armijo line search
([Bertsekas, 1982](references.md#numerical-optimization-and-differential-geometry)).

- Cubic extrema are computed analytically, so the deviation bound also holds between samples.
- Joints with jumps in $q'$ or $q''$ are first replaced by a $C^2$ cubic baseline that uses at most 25% of the
  tolerance.
- Joint position bounds are verified along the whole path and tightened iteratively where the output violates
  them.

## Benchmarks

The [benchmarks](https://demos.vegam.fyi/benchmarks/) compare vegam with toppra. Their code is in
[`vegam_demos`](https://github.com/hashb/vegam_demos/tree/main/benchmarks).

The portable SSE2 build is close to peak speed on `x86_64`. `-DVEGAM_NATIVE_ARCH=ON` can be slower on some
workloads, so benchmark before enabling it.

## Robustness testing

The fuzz harness in `tests/fuzz` plans random problems from 22 families and verifies every result
independently. They range from 1-joint micro-motions to 6-joint tool motions through singularities. It runs
on every pull request with the strict and fast presets, and nightly with new seeds.

`--skip-narrow-drops` excludes one family: one slow zone that covers 0.1% to 5% of the path. Zones
narrower than 0.5% are below the
[verification resolution](guide/limit-enforcement.md#path-varying-limits). Wider zones should always be
enforced, but the harness currently does not cover this case.
