# Research references

An annotated bibliography connecting vegam's formulation, algorithms, example
constraints, and numerical solvers to primary research papers.

## Citing vegam

If you use vegam in your research, please cite it:

```bibtex
@software{vegam,
  author  = {Chenna, Kautilya},
  title   = {vegam: Time-optimal path parameterization for robots},
  url     = {https://github.com/hashb/vegam},
  doi     = {10.5281/zenodo.25845258},
  year    = {2026},
}
```

## Foundations of TOPP and TOPP-RA

- **Bobrow, J. E., Dubowsky, S., & Gibson, J. S. (1985).** *Time-Optimal
  Control of Robotic Manipulators Along Specified Paths.* The International
  Journal of Robotics Research, 4(3), 3–17.
  [doi:10.1177/027836498500400301](https://doi.org/10.1177/027836498500400301)

  Introduced the phase-plane formulation reducing $n$-DOF minimum-time path
  tracking under torque limits to a scalar velocity profile along $s$.

- **Shin, K. G., & McKay, N. D. (1985).** *Minimum-Time Control of Robotic
  Manipulators with Geometric Path Constraints.* IEEE Transactions on Automatic
  Control, 30(6), 531–541.
  [doi:10.1109/TAC.1985.1104009](https://doi.org/10.1109/TAC.1985.1104009)

  Independently developed the parameterized phase-plane switching-point
  algorithm and characterization of admissible acceleration regions.

- **Pfeiffer, F., & Johanni, R. (1987).** *A Concept for Manipulator
  Trajectory Planning.* IEEE Journal on Robotics and Automation, 3(2), 115–123.
  [doi:10.1109/JRA.1987.1087090](https://doi.org/10.1109/JRA.1987.1087090)

  Refined dynamic singularity analysis and extremal curve construction in the
  $(s, \dot s)$ phase plane.

- **Verscheure, D., Demeulenaere, B., Swevers, J., De Schutter, J., & Diehl, M. (2009).**
  *Time-Optimal Path Tracking for Robots: A Convex Optimization Approach.* IEEE
  Transactions on Automatic Control, 54(10), 2318–2327.
  [doi:10.1109/TAC.2009.2028959](https://doi.org/10.1109/TAC.2009.2028959)

  Showed that substituting $x = \dot s^2$ and $u = \ddot s$ turns second-order
  TOPP with kinematic and rigid-body dynamic limits into a convex optimization
  problem.

- **Pham, Q.-C. (2014).** *A General, Fast, and Robust Implementation of the
  Time-Optimal Path Parameterization Algorithm.* IEEE Transactions on Robotics,
  30(6), 1533–1540.
  [doi:10.1109/TRO.2014.2351113](https://doi.org/10.1109/TRO.2014.2351113) ·
  [arXiv:1312.6533](https://arxiv.org/abs/1312.6533)

  Unified constraint representation and complete handling of dynamic
  singularities in the classical phase-plane integration solver (`TOPP`).

- **Pham, H., & Pham, Q.-C. (2018).** *A New Approach to Time-Optimal Path
  Parameterization Based on Reachability Analysis.* IEEE Transactions on
  Robotics, 34(3), 645–659.
  [doi:10.1109/TRO.2018.2819195](https://doi.org/10.1109/TRO.2018.2819195) ·
  [arXiv:1707.07239](https://arxiv.org/abs/1707.07239)

  The core algorithm behind vegam's Phase 1 ([TOPP-RA](guide/toppra.md)):
  replaces fragile numerical integration through switching points with backward
  reachability computing controllable intervals $\mathcal{K}_i$ via small 2D
  linear programs, followed by a greedy forward pass.

## Jerk-constrained TOPP and third-order speed planning

- **Consolini, L., Locatelli, M., & Minari, A. (2022).** *A Sequential
  Algorithm for Jerk Limited Speed Planning.* IEEE Transactions on Automation
  Science and Engineering, 19(4), 3192–3209.
  [doi:10.1109/TASE.2021.3111758](https://doi.org/10.1109/TASE.2021.3111758)

  Sequential optimization framework for minimum-time speed profiles subject to
  velocity, acceleration, and jerk bounds.

- **Huang, H., Liu, H., Xia, C., Mei, H., Gao, X., & Liang, B. (2023).**
  *Sampling-Based Time-Optimal Path Parameterization with Jerk Constraints for
  Robotic Manipulation.* Robotics and Autonomous Systems, 170, 104530.
  [doi:10.1016/j.robot.2023.104530](https://doi.org/10.1016/j.robot.2023.104530) ·
  [SSRN preprint (2022)](https://doi.org/10.2139/ssrn.4223213)

  Sampling-based jerk-constrained TOPP (`S-TOPP`); inspired the sloshing
  demonstration in [Don't spill the drink](mujoco-examples.md#dont-spill-the-drink).

- **Lee, J.-E., Bylard, A., Sun, R., & Sentis, L. (2024).** *On the Performance
  of Jerk-Constrained Time-Optimal Trajectory Planning for Industrial
  Manipulators.* 2024 IEEE International Conference on Robotics and Automation
  (ICRA), Yokohama, Japan, pp. 9772–9778.
  [doi:10.1109/ICRA57147.2024.10610437](https://doi.org/10.1109/ICRA57147.2024.10610437)

  Empirical comparison of jerk-constrained time-optimal trajectory planning
  methods on industrial manipulators.

- **Consolini, L., & Locatelli, M. (2024).** *Is time-optimal speed planning
  under jerk constraints a convex problem?* Automatica, 169, 111864.
  [doi:10.1016/j.automatica.2024.111864](https://doi.org/10.1016/j.automatica.2024.111864)

  Analyzes the fundamental nonconvexity introduced by third-order jerk
  constraints, motivating nonlinear optimization approaches such as
  [`TOPPRA3`](guide/toppra3.md).

- **Chen, Y., & Ding, Y. (2026).** *Fast Jerk-Limited Time-Optimal Path
  Parameterization with Global Optimality Certificates.* arXiv preprint.
  [arXiv:2612.21150](https://arxiv.org/abs/2612.21150)

  Introduces a direct pentadiagonal primal-dual interior-point formulation,
  lattice-based warm starting, and $O(Nm)$ dual global optimality certificates
  for third-order jerk-limited TOPP; inspired vegam's unified direct
  `QuinticSpline` band-3 nonlinear IPM inside [`TOPPRA3`](guide/toppra3.md).

## Jerk-limited waypoint trajectories

- **Berscheid, L., & Kröger, T. (2021).** *Jerk-limited Real-time Trajectory
  Generation with Arbitrary Target States.* Robotics: Science and Systems XVII.
  [doi:10.15607/RSS.2021.XVII.015](https://doi.org/10.15607/RSS.2021.XVII.015) ·
  [arXiv:2105.04830](https://arxiv.org/abs/2105.04830)

  Describes `ruckig`, the time-optimal point-to-point trajectory generator that
  `zuegig` extends to intermediate waypoints for
  [`planWaypoints()`](guide/zuegig.md).

## Task-specific and manipulation constraints

- **Lee, J.-E., Sun, R., Bylard, A., & Sentis, L. (2024).** *Grasp Failure
  Constraints for Fast and Reliable Pick-and-Place Using Multi-Suction-Cup
  Grippers.* arXiv preprint.
  [arXiv:2408.03498](https://arxiv.org/abs/2408.03498)

  Models multi-cup suction load distribution via a minimum-energy quadratic
  program and casts suction-loss and slip prevention as second-order TOPP
  constraints; inspired [Don't drop the box](mujoco-examples.md#dont-drop-the-box).

## Numerical optimization and differential geometry

- **Seidel, R. (1991).** *Small-Dimensional Linear Programming and Convex Hulls
  Made Easy.* Discrete & Computational Geometry, 6, 423–434.
  [doi:10.1007/BF02574699](https://doi.org/10.1007/BF02574699)

  Randomized expected-linear-time LP algorithm underlying
  [`solver::LP2D`](design.md#solver-lp2d).

- **Bertsekas, D. P. (1982).** *Projected Newton Methods for Optimization
  Problems with Simple Constraints.* SIAM Journal on Control and Optimization,
  20(2), 221–246.
  [doi:10.1137/0320018](https://doi.org/10.1137/0320018)

  Box-constrained projected Newton method with Armijo backtracking used by
  [`smoothPath`](design.md#path-smoothing-smoothpath).

- **Bishop, R. L. (1975).** *There is More than One Way to Frame a Curve.* The
  American Mathematical Monthly, 82(3), 246–251.
  [doi:10.1080/00029890.1975.11993807](https://doi.org/10.1080/00029890.1975.11993807)

  Twist-free parallel-transport curve framing used to orient the 3D inscribed
  polyhedron in [`ToolJerkNorm`](design.md#tool-norm-constraints).

## Open-source attribution

- **[toppra](https://github.com/hungpham2511/toppra)** (MIT License, Hung
  Pham): public API design (`GeometricPath`, `LinearConstraint` and its
  canonical form, `PathParameterizationAlgorithm`, `ParameterizationData`,
  `ReturnCode`, parameterizers, and the Python API), interpolation
  discretization, and gridpoint proposal.
- **[intrinsic-core](https://github.com/intrinsic-ai/intrinsic-core)**:
  inspired the TOPP-RA performance techniques (precomputed constraint steps,
  preallocated stage-wise LPs, analytic forward pass) and iterative limit
  enforcement. No code from `intrinsic-core` is included.
- **[ruckig](https://github.com/pantor/ruckig)** (MIT License, Lars Berscheid):
  point-to-point trajectory generation code in `src/algorithm/zuegig`, through
  the fork [`zuegig`](https://github.com/hashb/zuegig_int), which adds
  intermediate waypoints.

See the repository [`NOTICE`](https://github.com/hashb/vegam/blob/main/NOTICE)
file for full license texts and asset attributions.
