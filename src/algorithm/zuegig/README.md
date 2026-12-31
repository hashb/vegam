# zuegig

`zuegig` ([hashb/zuegig_int](https://github.com/hashb/zuegig_int), MIT License)
is a fork of [Ruckig](https://github.com/pantor/ruckig). It extends Ruckig's
point-to-point jerk-limited trajectory generation code to add support for
intermediate waypoints via coarse-to-fine finite-horizon Bellman dynamic
programming in waypoint kinematic state space.

This directory contains only the minimal third-order position and
multi-waypoint subset required by `vegam::planWaypoints()`:

- Third-order position profiles (`brake.*`, `position.*`, `position_third_step1.cpp`,
  `position_third_step2.cpp`, `block.hpp`, `profile.hpp`, `roots.hpp`)
- Multi-waypoint Bellman DP solver (`calculator_waypoints.hpp`,
  `waypoints_calculator.cpp`)
- Joint interior-point optimizer of all waypoint states and section durations
  (`waypoints_ipm.*`; not part of upstream `zuegig`), which `waypoints_calculator.cpp`
  tries first and backs up with the Bellman DP
- Minimal shared types (`result.hpp`, `utils.hpp`)

Velocity control, first-/second-order position solvers, unused profile/brake
query and scaling helpers, interrupt/resume checkpointing, solver cloning, and
the standalone `InputParameter` / `Trajectory` / `TargetCalculator` wrappers
are omitted. Includes are rewritten to local relative quotes, and
`waypoints_calculator.cpp` routes the `N == 0` (two-waypoint) case directly
through the single-section path.

See `LICENSE` in this directory and the repository root `NOTICE` file for full
license and attribution notices.
