# How vegam works

Mathematical formulation and solver architecture. You do not need this to use the library.

Given a geometric path $q(s)$, vegam computes a time parameterization $s(t)$, from rest to rest
or between [moving states](end-states.md), that minimizes the traversal time subject to kinematic
and dynamic constraints:

<div class="vviz" data-viz="pipeline"></div>

1. **Second-order solve.** [TOPP-RA](toppra.md) computes controllable sets in a backward pass over
   the grid, and the time-optimal profile in a greedy forward pass. Without third-order constraints,
   this is the solution.
2. **Third-order solve.** With jerk or torque-rate constraints, [TOPPRA3](toppra3.md) optimizes
   $(\dot s^2, \ddot s)$ at all gridpoints with a banded nonlinear interior-point method. It replaces the
   second-order solve and uses it only as a starting point for moving-end problems or as a fallback
   when rest is infeasible.
3. **Limit enforcement.** [Limit enforcement](limit-enforcement.md) samples the continuous output
   trajectory, tightens violated constraints, and re-solves.

For waypoints without a fixed geometric path (`plan_waypoints()`),
[Zuegig](zuegig-algorithm.md) optimizes interior waypoint states and section durations jointly
using closed-form section reachability and trust-region linear programs.

[Path parameterization](parameterization.md) defines the notation.
[Design and internals](../design.md) covers the implementation, and
[Research references](../references.md) is an annotated bibliography.

## About the animations

The trajectories in the diagrams are planned during each documentation build with the current
version of vegam, and rendered at half speed. Drag to orbit. The spilling, suction, and stacking scenes
are precomputed [MuJoCo](https://mujoco.org) simulations.

*The UR5e model is from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/universal_robots_ur5e),
BSD-3-Clause, copyright ROS-Industrial Consortium.*
