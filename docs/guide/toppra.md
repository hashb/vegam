# TOPP-RA: reachability analysis

`algorithm::TOPPRA` computes the time-optimal second-order parameterization on a grid with the
reachability analysis of [Pham & Pham (2018)](../references.md#foundations-of-topp-and-topp-ra). Its
performance techniques are inspired by
[`intrinsic-core`](https://github.com/intrinsic-ai/intrinsic-core). Third-order
[`TOPPRA3`](toppra3.md) uses it as a starting point for moving-end problems and as a fallback when
standing still violates a limit and its own start does not work. See
[Path parameterization](parameterization.md) for the notation.

## Discretization

The path is discretized at gridpoints $s_0 < s_1 < \dots < s_N$ with step sizes
$\Delta_i = s_{i+1} - s_i$. With constant path acceleration $u_i$ on stage $i$, the transition in
$x = \dot s^2$ is exactly linear:

$$
x_{i+1} = x_i + 2 \Delta_i u_i .
$$

vegam uses toppra's *interpolation* scheme: each constraint is enforced at both ends of the stage, with
$(u_i, x_i)$ at $s_i$ and $(u_i, x_{i+1})$ at $s_{i+1}$.

## Backward pass

The **feasible set** $\mathcal{X}_i$ contains the $x_i$ for which some $u_i$ satisfies the constraints of
stage $i$. The **controllable set** $\mathcal{K}_i$ contains the $x_i$ from which the terminal state
$x_N = 0$ is reachable with admissible controls. Starting from $\mathcal{K}_N = \{0\}$,

$$
\mathcal{K}_i = \{\, x \;:\; \exists u \text{ admissible at stage } i,\; x + 2 \Delta_i u \in \mathcal{K}_{i+1} \,\} .
$$

The constraints and the transition are linear in $(u, x)$, so $\mathcal{K}_i$ is a closed interval. Its
bounds are the solutions of two 2D linear programs, solved with a warm-started Seidel method in
[`solver::LP2D`](../design.md#solver-lp2d). Geometrically, the half-planes of the stage constraints are
intersected with the strip $x + 2\Delta_i u \in \mathcal{K}_{i+1}$, and the resulting polygon is projected
onto the $x$-axis:

<div class="vviz" data-viz="stage"></div>

The lower bound is positive only where rest ($x = 0$, $u = 0$) is infeasible or cannot be continued to the
end of the path.

## Forward pass

Starting at $x_0 = 0$, the forward pass greedily selects the maximum admissible $u_i$ with
$x_{i+1} \in \mathcal{K}_{i+1}$. This is a closed-form intersection of 1D bounds, and gives the
time-optimal profile on the grid.

<div class="vviz" data-viz="phase"></div>

## Inter-gridpoint velocity caps

$x(s)$ is linear between gridpoints, but the velocity bound on $x$ is not, so it can be violated in
between. With limit enforcement or `TOPPRA3`, the bound $b_i$ at a gridpoint next to a smaller bound $b_n$ is capped
at

$$
b_i \leftarrow \min\!\Bigl(b_i,\; \bigl(3 - 2\sqrt{b_n / b_i}\bigr)\,b_n\Bigr)
$$

If the weight $w(s)$ in the bound $x \le 1/w(s)^2$ varies linearly over the interval, this cap is
sufficient for the whole interval.

(inside-a-single-stage)=
(using-toppra-directly)=

## Using `TOPPRA` directly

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

`instance.compute_feasible_sets()` computes $\mathcal{X}_i$.

The output is a `ConstAccel` parameterizer with piecewise-constant $\ddot s$. Acceleration can jump at
gridpoints, and sampled jerk omits the resulting Dirac impulses. For bounded jerk or torque rate, see
[TOPPRA3](toppra3.md).
