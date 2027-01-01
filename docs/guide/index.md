# How vegam works

This section moves from practical usage into the mathematics, three-phase
solver architecture, implementation details, and research literature behind
vegam.

Given a geometric path $q(s)$ in joint space, vegam computes a time
parameterization $s(t)$, from rest to rest or between
[moving states](end-states.md), minimizing traversal duration subject to kinematic
and dynamic constraints. The diagram traces a single planning call from the
input path through optimization and sampled limit enforcement.

<div class="vviz" data-viz="pipeline"></div>

## Reading order

1. **[Path parameterization](parameterization.md)** — decoupling path geometry
   from timing, chain-rule derivatives up to third order, canonical linear
   constraints in $(u, x) = (\ddot s, \dot s^2)$, and why second-order TOPP is
   convex while third-order jerk planning is nonconvex.
2. **[TOPP-RA](toppra.md)** — Phase 1: interpolation discretization, backward
   reachability pass computing controllable sets $\mathcal{K}_i$ with
   `solver::LP2D`, and greedy analytic forward pass.
3. **[TOPPRA3](toppra3.md)** — Phase 2: smooth `QuinticSpline` Hermite
   parameterization, direct band-3 nonlinear interior-point optimization over
   $(x_k, a_k)$, exact smooth norm constraints, and connection to recent
   jerk-constrained TOPP papers.
4. **[Limit enforcement](limit-enforcement.md)** — Phase 3: dense continuous
   output sampling, targeted tightening and collocation insertion, local
   re-solves, adaptive 2:1-graded refinement, uniform slowdown, and path-varying
   limit caveats.
5. **[Design and internals](../design.md)** — `solver::QuinticIPM` (band-3
   $LDL^T$ factorization, dynamic working set, multigrid warm start),
   `solver::LP2D`, gridpoint selection, blending/smoothing algorithms, and
   static headroom scaling.
6. **[Research references](../references.md)** — annotated bibliography with
   DOIs and links covering TOPP/TOPP-RA, jerk-constrained speed planning,
   manipulation constraints, and numerical optimization.

## About the animated diagrams

During the documentation build, Sphinx runs `docs/viz/generate.py` against the
installed copy of vegam. It plans the trajectories shown in the diagrams and
simulates a UR5e arm following them, for example with a 5 kg payload under
actuator torque limits. The browser draws the arm in 3D with Three.js at half
speed, next to the exact solver outputs; drag to orbit. The three contact scenes
of the [MuJoCo UR5e gallery](../mujoco-examples.md) (spilling, suction, and
stacking) are simulated ahead of time in [MuJoCo](https://mujoco.org) and stored
with the documentation.

*(Robot model: the UR5e from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/universal_robots_ur5e),
BSD-3-Clause, copyright ROS-Industrial Consortium.)*
