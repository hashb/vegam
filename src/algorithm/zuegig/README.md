# zuegig

`zuegig` ([hashb/zuegig_int](https://github.com/hashb/zuegig_int), MIT License)
is a fork of [Ruckig](https://github.com/pantor/ruckig)
([Berscheid & Kröger, 2021](https://doi.org/10.15607/RSS.2021.XVII.015)). It extends Ruckig's
point-to-point jerk-limited trajectory generation code to add support for
intermediate waypoints. A structured primal-dual interior-point method
(`waypoints_ipm.cpp`) optimizes the waypoint states and section durations
together, between states at rest or, with the starting points of
`waypoints_start.cpp`, between moving ones. A sequence of linear programs
(`waypoints_exact.cpp`) then improves the result with the exact set of states that
a section can connect in a given time (`reach.hpp`). A coarse-to-fine finite-horizon
Bellman search in waypoint kinematic state space (`waypoints_calculator.cpp`) is the
fallback. See
[Zuegig waypoint planning](../../../docs/guide/zuegig.md).

See `LICENSE` in this directory and the repository root `NOTICE` file for full
license and attribution notices.
