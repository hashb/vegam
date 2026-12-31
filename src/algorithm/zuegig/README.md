# zuegig

`zuegig` ([hashb/zuegig_int](https://github.com/hashb/zuegig_int), MIT License)
is a fork of [Ruckig](https://github.com/pantor/ruckig). It extends Ruckig's
point-to-point jerk-limited trajectory generation code to add support for
intermediate waypoints via coarse-to-fine finite-horizon Bellman dynamic
programming in waypoint kinematic state space.

This directory contains only the minimal third-order position and
multi-waypoint subset required by `vegam::planWaypoints()`:

- Third-order position profiles (`position.*`, `position_third_step1.cpp`,
  `position_third_step2.cpp`, `block.hpp`, `profile.hpp`, `roots.hpp`)
- Multi-waypoint Bellman DP solver (`calculator_waypoints.hpp`,
  `waypoints_calculator.cpp`)
- Joint interior-point optimizer of all waypoint states and section durations
  (`waypoints_ipm.*`; not part of upstream `zuegig`), which `waypoints_calculator.cpp`
  tries first and backs up with the Bellman DP
- Minimal shared types (`result.hpp`, `utils.hpp`)

Everything that `vegam::planWaypoints()` cannot use is omitted: velocity control,
first- and second-order position solvers, initial and final states other than
rest and the braking they may need, disabled DoFs, minimum section durations,
phase synchronization as an option, limits per section for the path deviation,
interrupt/resume checkpointing, solver cloning, and the standalone
`InputParameter` / `Trajectory` / `TargetCalculator` wrappers. The only entry
point is `solve_waypoints()`. Includes are rewritten to local relative quotes.

See `LICENSE` in this directory and the repository root `NOTICE` file for full
license and attribution notices.
