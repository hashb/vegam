# TOPP-RA: reachability analysis

[TOPP-RA](https://arxiv.org/abs/1707.07239) (Pham & Pham, IEEE T-RO 2018)
computes the time-optimal path parameterization under second-order constraints
(velocity, acceleration, torque, and tool kinematics) on a discretized grid. In
vegam, `TOPPRA` runs standalone for second-order problems and provides the warm
start for `TOPPRA3`.

## Discretization into stages

Discretize the path at gridpoints $s_0 < s_1 < \dots < s_N$ with step sizes
$\Delta_i = s_{i+1} - s_i$. Holding path acceleration $u_i = \ddot s$ constant
on **stage** $i$ (interval $[s_i, s_{i+1}]$) gives the exact linear transition
in squared path velocity $x = \dot s^2$:

$$
x_{i+1} = x_i + 2 \Delta_i u_i .
$$

vegam uses toppra's **interpolation discretization**: each canonical linear
constraint is enforced at both stage endpoints, using $(u_i, x_i)$ at $s_i$ and
$(u_i, x_{i+1})$ at $s_{i+1}$. At an interior gridpoint $s_i$, this checks the
incoming acceleration $u_{i-1}$ and outgoing acceleration $u_i$ independently.
Direct bounds on $u_i$ apply per stage as described in
[Custom constraints](constraints.md#custom-constraints).

## Feasible sets and controllable sets

The **feasible set** $\mathcal{X}_i$ (`feasible_sets`) at gridpoint $s_i$ is
the set of squared path velocities $x_i$ for which at least one admissible
acceleration $u_i$ satisfies the local stage constraints.

The $i$-stage **controllable set** $\mathcal{K}_i$ (`controllable_sets`) is the
set of squared path velocities from which the terminal state $x_N = 0$ is
reachable via a sequence of admissible controls $(u_i, \dots, u_{N-1})$.
Initializing $\mathcal{K}_N = \{0\}$, the **backward pass** propagates

$$
\mathcal{K}_i = \{\, x \;:\; \exists u \text{ admissible at stage } i,\; x + 2 \Delta_i u \in \mathcal{K}_{i+1} \,\} .
$$

Because the stage constraints and transition are linear in $(u, x)$, each
$\mathcal{K}_i = [x_i^{\min}, x_i^{\max}]$ is a closed interval obtained by
solving two 2D linear programs (minimizing and maximizing $x$).

The **forward pass** starts at $x_0 = 0$ and greedily selects the maximum
admissible $u_i$ such that $x_{i+1} = x_i + 2\Delta_i u_i \in \mathcal{K}_{i+1}$,
yielding the time-optimal squared path velocity profile on the grid.

<div class="vviz" data-viz="phase"></div>

## Inside a single stage

Stage constraints define half-planes in the $(u, x)$ plane, intersected with
the transition strip $x_i + 2\Delta_i u_i \in \mathcal{K}_{i+1}$. Projecting
this feasible polygon onto the $x$-axis gives $\mathcal{K}_i$.

<div class="vviz" data-viz="stage"></div>

vegam compiles each stage's inequalities once into preallocated buffers and
solves the 2D LPs with an allocation-free Seidel solver (`solver::LP2D`)
warm-started from the active constraints of the adjacent stage. In the forward
pass, $x_i$ is fixed, so maximizing $u_i$ reduces to a closed-form 1D bound
intersection.

For the inter-gridpoint velocity caps, see
[Phase 1 in Design and internals](../design.md#phase-1-topp-ra-second-order).

## Using `TOPPRA` directly

Instantiate `TOPPRA` directly when you need access to the gridpoints,
controllable sets, feasible sets, or raw forward-pass profile:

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

The default `ConstAccel` parameterizer holds path acceleration $u_i$ constant on
each grid interval. Acceleration may jump across gridpoints, and sampled jerk
omits the resulting Dirac impulses. For joint jerk, tool jerk, or joint
torque-rate limits, use [TOPPRA3](toppra3.md) with its default `QuinticSpline`
parameterizer.
