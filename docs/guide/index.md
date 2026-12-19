# How vegam works

Given a geometric path $q(s)$ in joint space, vegam computes a rest-to-rest
time parameterization $s(t)$ minimizing traversal duration subject to kinematic
and dynamic constraints. The computed trajectory depends on the discretization
gridpoints and, for third-order constraints, the local sequential linear
programming (SLP) optimization in `TOPPRA3`.

The diagram outlines a single planning call from the geometric path through
optimization and sampled limit enforcement.

<div class="vviz" data-viz="pipeline"></div>

## Reading order

1. [Path parameterization](parameterization.md) — expressing joint velocity,
   acceleration, torque, and tool limits as linear constraints in path
   acceleration $u = \ddot s$ and squared path velocity $x = \dot s^2$.
2. [TOPP-RA](toppra.md) — backward reachability pass computing controllable
   sets $\mathcal{K}_i$ over gridpoints, followed by a greedy forward pass.
3. [TOPPRA3](toppra3.md) — banded sequential linear programming (SLP) over
   $(x_k, a_k)$ to satisfy third-order jerk and torque-rate constraints.
4. [Limit enforcement](limit-enforcement.md) — sampling the continuous output
   trajectory between gridpoints and iteratively tightening or refining around
   detected violations.

For mathematical details, discretization edge cases, grid studies, and
benchmarks, see [Design and internals](../design.md).

## About the animated diagrams

During the documentation build, Sphinx runs `docs/viz/generate.py` against the
installed version of vegam, plans real trajectories for a UR5e arm carrying a
5 kg payload under actuator torque limits, and simulates them in
[MuJoCo](https://mujoco.org). The videos replay at half speed alongside the
exact solver outputs.

*(Robot model: the UR5e from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/universal_robots_ur5e),
BSD-3-Clause, copyright ROS-Industrial Consortium.)*
