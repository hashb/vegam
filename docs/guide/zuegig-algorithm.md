# Zuegig: exact-limits waypoint optimization

`plan_waypoints()` solves a different problem from fixed-path TOPP (`TOPPRA` and
`TOPPRA3`). Given $S + 1$ waypoints $p_0, \dots, p_S \in \mathbb{R}^D$, boundary
states $(v_0, a_0)$ and $(v_S, a_S)$, and per-section box limits
$[v_{\min}, v_{\max}]$, $[a_{\min}, a_{\max}]$, $[-j_{\max}, j_{\max}]$ (plus
optional joint position bounds $[p_{\min}, p_{\max}]$ and a Euclidean polyline
deviation bound $d_{\max}$), it chooses the section durations $h_k > 0$ and
interior waypoint states $(v_k, a_k) \in \mathbb{R}^{2D}$ ($k = 1, \dots, S - 1$)
to minimize total duration:

$$
\min_{h,\, v,\, a} \sum_{k=0}^{S-1} h_k .
$$

The solver is in `src/algorithm/zuegig` (adapted from
[Ruckig](../references.md#jerk-limited-waypoint-trajectories)) and replaces
direct optimization over minimum section durations with a sequence of structured
linear programs built on closed-form fixed-time reachability.

## Why not optimize minimum durations directly?

For one DoF moving a fixed displacement $\Delta p$ between two states
$(v_0, a_0)$ and $(v_1, a_1)$, the set of feasible traversal times is not
always the ray $[t_{\min}, \infty)$. Depending on the boundary states, it
can contain **blocked intervals** (`Block`): durations longer than $t_{\min}$
that cannot be realized without exceeding a limit. As waypoint states move, the
shortest feasible duration jumps discontinuously across these gaps, which breaks
gradient-based optimization over $t_{\min}(v_0, a_0, v_1, a_1)$.

Fixing the section duration $h_k$ flips the geometry (`reach.hpp`). Because the
triple-integrator dynamics $\dot p = v$, $\dot v = a$, $\dot a = j$ are linear
and the velocity, acceleration, and jerk bounds are convex boxes, the set of
states and displacements connectable in a fixed duration $h$ is **convex**.
Feasible displacements fill one gap-free interval
$[\Delta p_{\min}, \Delta p_{\max}]$ whose boundaries are smooth (piecewise)
closed-form functions of $(h, v_0, a_0, v_1, a_1)$ with exact gradients.

## Section reachability and adjoint gradients

`WaypointsExact` (`src/algorithm/zuegig/waypoints_exact.cpp`) enforces six
scalar constraints $c_i(h_k, v_0, a_0, v_1, a_1) \le 0$ per section $k$ and
DoF $d$, using `reach.hpp`:

- **Acceleration change (2 rows):** $|a_1 - a_0| \le j_{\max} h$.
- **Velocity change (2 rows, `max_velocity_change`):** for the largest
  change, the acceleration ramps at jerk $+j_{\max}$ up to
  $a_{\text{peak}} \le a_{\max}$, optionally holds at $a_{\max}$, and ramps at
  jerk $-j_{\max}$ to $a_1$. Mirroring the DoF gives the lower bound.
- **Displacement (2 rows, `max_displacement`):** the largest displacement uses
  an up-to-7-phase jerk profile $(+, 0, -, 0, -, 0, +)$ with optional holds at
  $a_{\max}$ and $a_{\min}$ and a cruise phase at $v_{\max}$. Mirroring the DoF
  gives the lower bound.

The rows are normalized to units of time by `section_units` and tightened by
$10^{-9} h_k$ so floating-point rounding cannot push a realized section across
a blocked-interval jump.

### Exact adjoint gradients

Gradients with respect to $(h, v_0, a_0, v_1, a_1)$ come analytically from
Pontryagin's adjoint variables of the extremal profile, without finite
differences:

- position adjoint $\lambda_p = 1$,
- velocity adjoint $\lambda_v(t) = c - t$,
- acceleration adjoint $\dot\lambda_a = -\lambda_v$ with $\lambda_a = 0$ at jerk
  switches,
- duration derivative from the terminal Hamiltonian:

  $$
  \frac{\partial \Delta p_{\max}}{\partial h} = v_1 + \lambda_{v,1} a_1 + j_{\max} \lambda_{a,1}
  $$

  when the last phase has positive duration.

### Infeasible-point continuation

During optimization, an iterate is allowed to be infeasible. If $a_1$ lies
outside $[a_0 - j_{\max} h, a_0 + j_{\max} h]$, or $v_1$ lies outside the
reachable velocity interval, `section_constraints` clamps to the nearest
reachable value and continues the outer velocity or displacement constraint
linearly along its tangent. Every constraint value and gradient stays defined
across the whole space.

### Waypoint state bounds and position limits

At each interior waypoint, `acceleration_range` also bounds $a$ against both
adjacent sections using the velocity-overshoot parabolas (for example,
$v + a^2 / (2 j_{\max}) \le v_{\max}$ when $a > 0$, which lets the joint
decelerate to $a = 0$ without overshooting $v_{\max}$).

When finite joint position bounds $[p_{\min}, p_{\max}]$ are set, four extra
rows per section and DoF bound the turnaround overshoot leaving $p_k$ forward in
time and arriving at $p_{k+1}$ backward in time. The turning mode sets how
the joint turns around:

- **`Turning::AtRest` (`resting_distance`):** brings both $v$ and $a$ to zero
  at the position limit so the joint can pause indefinitely while slower axes
  finish.
- **`Turning::Fastest` (`stopping_distance`):** reverses velocity as quickly
  as possible, requiring less clearance. It is tried as a fallback when
  `Turning::AtRest` fails to realize within position limits.

## Trust-region SLP with cutting planes and curved steps

`WaypointsExact::solve()` solves the nonlinear problem via trust-region
sequential linear programming (SLP) with an exact $L_1$ merit function:

$$
\min_{h,\, v,\, a} \sum_{k=0}^{S-1} h_k + \rho \sum_{k=0}^{S-1} e_k
+ \frac{w_{\text{anchor}}}{2} \| y - y_{\text{start}} \|^2 ,
$$

where $e_k \ge 0$ bounds the largest linearized constraint violation in section
$k$, $\rho$ starts at `10` (or `300` from `Start::Solution`), and the small
anchor weight (`stay_close = 1e-5`, relative to duration) prevents slack DoFs
that do not limit duration from drifting. Because violations are penalized
rather than forbidden, the initial guess does not need to be feasible.

- **Trust region and cutting planes (`add_cuts`).** Constraints are linearized
  around the current iterate inside a scaled trust region (initial radius `0.3`,
  capped at `10.0`, or `1.0` for `Start::Near`). The reachable sets are curved
  and have corners where motion phases vanish. When a trial step captures less
  than `75%` of the predicted merit reduction, `add_cuts` appends tangent cuts
  (`Cut`) evaluated at the trial point with a second-order shift correction and
  re-solves (warm-started via `restart_program`, up to `3` trials per step).
  Inactive cuts with dual multiplier $\lambda < 10^{-3}$ are dropped on the next
  step.
- **Curved steps (`take_step`).** On short sections, a straight additive step
  changes $v$ faster than $h$ compensates, violating $v \cdot h$ unless the step
  is tiny. `take_step` applies a second-order speed-scaling correction with
  $f_k = -\Delta h_k / h_k$:

  $$
  h'_k = \frac{h_k}{1 + f_k}, \qquad
  a'_k = a_k + \Delta a_k + f (f a_k + f_t v_k),
  $$

  where $f$ and $f_t$ are the length-weighted average and time-derivative of
  $f_k$ across the two adjacent sections. This matches the LP to first order
  while staying closer to the curved kinematic manifold.
- **Endgame.** Between rest states without position or tube violations,
  `slow_down()` removes residual violations of up to `0.02%` by uniform time
  scaling. Otherwise $\rho$ is multiplied by `30` (up to `3` times) and the
  trust region is tightened to at most `0.04`.

### Structured primal-dual LP solver

Each trust-region LP is solved by `solve_program` using a feasible Mehrotra
predictor-corrector primal-dual interior-point method (up to `40` iterations, or
`9` on a cutting-plane warm restart). At every Newton step, it picks the faster
of two exact Cholesky factorizations:

| Factorization | When used | Complexity | Elimination order |
|---|---|---:|---|
| **Block-tridiagonal** (`factorize_blocks`) | Default, and always when the path-deviation tube couples DoFs | $O(S D^3)$ | Eliminates section variables $(h_k, e_k)$ first. The remaining system is block-tridiagonal in the $2D$-dimensional waypoint states (compile-time specialized for $D = 1 \dots 8$). |
| **Per-DoF chains** (`factorize_chains`) | No tube active and $S^2 < (3 + D)(2D)^2 / 4$ | $O(S^3 D)$ | Eliminates each DoF's independent chain of $2 \times 2$ state blocks first. The remaining system is a dense $2S \times 2S$ Schur complement in $(h_k, e_k)$. |

## Path-deviation tube optimization

When `max_path_deviation` is finite and positive, `evaluate_tube` adds two
convex Euclidean-distance rows per section (one per half-section, taking the
worst of 12 quadratically spaced samples clustered near the waypoint). Each
section is modeled by a smooth polynomial whose endpoint state influences fade
over each DoF's turnaround time ($3\times$ the minimum `Ramp` duration into the
section direction).

Because the realized Ruckig profile can differ slightly from the surrogate
curve, `adapt_tube` compares the surrogate distance against the actual profile's
polyline deviation and rescales the per-section tube limits across up to `4`
outer warm-started (`Start::Solution`) rounds of `optimize_within_tube` until
the realized motion stays within `max_path_deviation`.

## Starting points, coarse-to-fine, and multi-start

`WaypointsSolver` (`src/algorithm/zuegig/waypoints_calculator.cpp`) feeds
`WaypointsExact` from structured initial guesses (`waypoints_start.cpp`):

- **Path-following starts (`WaypointsStart`).** Section lengths are measured
  in full-speed duration units. `SpeedRamp` ramps speed from $(v_0, a_0)$ and
  $(v_1, a_1)$ to a common cruise speed to assign waypoint times, a banded solve
  computes minimum-jerk interior states at those times, and violating sections
  are slowed down. This yields the `Follow`, `FollowFast`, `FollowSlower`,
  `Monotone`, and `Stop` starts.
- **Coarse-to-fine (`find_coarse_start`).** For $S \ge 24$ sections,
  `coarse_waypoints` keeps sharp corners ($\cos \theta < 0.8$ in
  velocity-normalized space) plus every fourth waypoint when that retains at
  most `60%` of the waypoints. It solves the coarse problem to `1e-2`
  (`CoarseFast`) or `1e-3` (`Coarse`) relative tolerance and divides each coarse
  section using quintic Hermite arc-length interpolation (`divide_section`).
- **Multi-start and detour avoidance.** Between rest states, the first
  converged start is accepted. With moving ends, additional starts are tried
  until `2` solutions (`3` for 1-DoF) agree within `0.1%` or no section exceeds
  `1.3x` its path-following duration. Between rest states, `shorten_path` retries
  from `Monotone` with stronger anchor weights (`1e-3`, `1e-2`, `1e-1`) whenever
  the realized path is more than `22%` longer than the waypoint polyline,
  accepting the shorter path if its duration increases by at most `10%`.
- **Collinear waypoints (`solve_line`).** Waypoints on a straight line are
  solved as a 1-DoF problem along the line. Leaving the line is allowed only
  when `max_path_deviation > 0` and it is more than `0.3%` faster. With
  `max_path_deviation == 0`, the path splits and stops at every corner.

## Exact profile realization, plateaus, and unit scaling

1. **Synchronization (`realize_section`).** Each DoF's exact 1-DoF `Block` is
   computed with `PositionThirdOrderStep1`, and each section is synchronized to
   the earliest common non-blocked duration with `PositionThirdOrderStep2`.
2. **Plateau profiles (`plateau.hpp`).** When `max_path_deviation` is active or
   a Step-2 profile exceeds position limits, `realize_with_plateau` replaces a
   non-limiting DoF's profile with one cruise velocity between boundary
   ramps (`Ramp` + constant cruise + reversed `Ramp`). `find_plateau` finds the
   cruise velocity via safeguarded secant/bisection, explicitly branching around
   interior infeasible velocity gaps so slack DoFs follow straight lines rather
   than drifting.
3. **Fallback enforcement and cleanup.** After these steps, a section can still
   violate position or deviation limits. It can also contain a smooth velocity
   reversal or jump across a blocked interval. In these cases,
   `enforce_path_and_position_constraints` and
   `cleanup_reversals_and_blocked_jumps` try `realize_straight_section` or
   bisect a state scaling factor $\gamma \in [0, 1]$ ($v \leftarrow \gamma v$,
   $a \leftarrow \gamma^2 a$) at the offending section's interior waypoints
   (stopping there if required). When `smoothing_steps > 0`, slack axes are
   relaxed at zero duration cost.
4. **Unit invariance (`src/algorithm/zuegig.cpp`).** Before solving, positions
   are shifted to $p_0$, lengths are scaled by a power-of-two
   `characteristicLengthUnit`, and time is scaled by `characteristicTimeUnit`
   (a weighted geometric mean of per-joint move times) so internal thresholds
   stay independent of input units. The realized 7-phase profiles are unscaled
   into a `PiecewisePolyPath` wrapped in `parameterizer::CubicSpline`, with
   uniform time scaling for `duration` or `cycle_time` and post-solve
   verification in `src/planner.cpp`.
