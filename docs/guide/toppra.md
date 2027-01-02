# TOPP-RA: reachability analysis

Phase 1 computes the time-optimal second-order parameterization on a
discretized grid using reachability analysis. In vegam, `algorithm::TOPPRA`
runs standalone for second-order problems (including `TOPPRA3` when no
third-order constraints are present). Third-order [`TOPPRA3`](toppra3.md) uses
it as a starting point for moving-end problems and as a fallback when standing
still violates a limit and its own start does not work.

Its design combines the reachability algorithm of
[Pham & Pham (2018)](../references.md#foundations-of-topp-and-topp-ra)
(building on [Bobrow et al. 1985](../references.md#foundations-of-topp-and-topp-ra),
[Shin & McKay 1985](../references.md#foundations-of-topp-and-topp-ra),
[Pfeiffer & Johanni 1987](../references.md#foundations-of-topp-and-topp-ra), and
[Pham 2014](../references.md#foundations-of-topp-and-topp-ra)) with
high-throughput ideas inspired by
[`intrinsic-ai/intrinsic-core`](https://github.com/intrinsic-ai/intrinsic-core).

## Discretization into stages

Discretize the path at gridpoints $s_0 < s_1 < \dots < s_N$ with step sizes
$\Delta_i = s_{i+1} - s_i$. Holding path acceleration $u_i = \ddot s$ constant
on **stage** $i$ (interval $[s_i, s_{i+1}]$) gives the exact linear
transition in squared path velocity $x = \dot s^2$:

$$
x_{i+1} = x_i + 2 \Delta_i u_i .
$$

vegam uses toppra's **interpolation discretization**: each canonical linear
constraint is enforced at both stage endpoints, using $(u_i, x_i)$ at $s_i$ and
$(u_i, x_{i+1})$ at $s_{i+1}$. At an interior gridpoint $s_i$, this checks the
incoming acceleration $u_{i-1}$ and outgoing acceleration $u_i$ independently.
Direct bounds on $u_i$ apply per stage as described in
[Custom constraints](constraints.md#custom-constraints).

## Inter-gridpoint velocity caps

Enforcing velocity limits only at gridpoints can leave overshoot between them
because $x(s)$ is piecewise linear while $1 / w(s)^2$ is nonlinear. Whenever
limit enforcement or `TOPPRA3` is active, any gridpoint adjacent to a neighbor
with a smaller bound $b_n$ has its bound $b_i$ capped at

$$
b_i \leftarrow \min\!\Bigl(b_i,\; \bigl(3 - 2\sqrt{b_n / b_i}\bigr)\,b_n\Bigr)
$$

(equal to $3 b_n$ when $b_i = \infty$, e.g., at a joint reversal). This keeps
piecewise-linear $x(s)$ within the velocity limit whenever $w(s)$ varies
linearly across the interval.

## Feasible sets and controllable sets

- The **feasible set** $\mathcal{X}_i$ (`feasible_sets`) at gridpoint $s_i$
  is the set of squared path velocities $x_i$ for which at least one admissible
  acceleration $u_i$ satisfies the local stage constraints.
- The $i$-stage **controllable set** $\mathcal{K}_i$ (`controllable_sets`) is
  the set of squared path velocities from which the terminal state $x_N = 0$ is
  reachable via a sequence of admissible controls $(u_i, \dots, u_{N-1})$.

Initializing $\mathcal{K}_N = \{0\}$, the **backward pass** propagates

$$
\mathcal{K}_i = \{\, x \;:\; \exists u \text{ admissible at stage } i,\; x + 2 \Delta_i u \in \mathcal{K}_{i+1} \,\} .
$$

Because stage constraints and the transition are linear in $(u, x)$, each
$\mathcal{K}_i = [x_i^{\min}, x_i^{\max}]$ is a closed interval computed by
solving two 2D linear programs (minimizing and maximizing $x$). Lower
controllable bounds propagate whenever rest ($x = 0, u = 0$) is infeasible.

The **forward pass** starts at $x_0 = 0$ and greedily selects the maximum
admissible $u_i$ satisfying $x_{i+1} = x_i + 2\Delta_i u_i \in \mathcal{K}_{i+1}$,
yielding the time-optimal squared path velocity profile on the grid.

<div class="vviz" data-viz="phase"></div>

## Inside a single stage

Stage constraints define half-planes in the $(u, x)$ plane, intersected with
the transition strip $x_i + 2\Delta_i u_i \in \mathcal{K}_{i+1}$. Projecting
this feasible polygon onto the $x$-axis gives $\mathcal{K}_i$.

<div class="vviz" data-viz="stage"></div>

vegam compiles canonical coefficients once per gridpoint into preallocated
per-stage rows `[coef_u, coef_x, rhs]`, solves the backward 2D LPs with an
allocation-free warm-started incremental Seidel solver
([`solver::LP2D`](../design.md#solver-lp2d),
[Seidel 1991](../references.md#numerical-optimization-and-differential-geometry)),
and executes the forward pass analytically as a closed-form 1D bound
intersection.

## Using `TOPPRA` directly

Instantiate `TOPPRA` directly to inspect gridpoints, controllable sets,
feasible sets, or the raw forward-pass profile:

```python
import vegam.algorithm as algo

instance = algo.TOPPRA(path, constraints)  # proposes gridpoints automatically
traj = instance.compute_trajectory()  # returns parameterizer.ConstAccel, or None

data = instance.problem_data
data.gridpoints  # s_i, shape (N + 1,)
data.controllable_sets  # K_i, shape (N + 1, 2)
data.path_velocities_squared  # x_i = sd_i^2 from the forward pass
data.path_velocities  # sd_i = sqrt(max(x_i, 0))
```

```cpp
vegam::algorithm::TOPPRA algo(path, constraints);
if (algo.computePathParameterization() == vegam::ReturnCode::OK) {
  const vegam::ParameterizationData& data = algo.parameterizationData();
  vegam::ParameterizerPtr traj = algo.makeParameterizer();  // parameterizer::ConstAccel
}
```

The default `ConstAccel` parameterizer holds path acceleration $u_i$ constant
on each interval: acceleration can jump across gridpoints, and sampled jerk
omits the resulting Dirac impulses. For smooth continuous acceleration and
bounded jerk or torque rate, continue to Phase 2:
[TOPPRA3: jerk and torque-rate limits](toppra3.md).
