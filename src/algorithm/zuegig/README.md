# zuegig

`zuegig` ([hashb/zuegig_int](https://github.com/hashb/zuegig_int), MIT License)
is a fork of [Ruckig](https://github.com/pantor/ruckig)
([Berscheid & Kröger, 2021](https://doi.org/10.15607/RSS.2021.XVII.015)). It extends Ruckig's
point-to-point jerk-limited trajectory generation code to add support for
intermediate waypoints. Starting from a fast guess (`waypoints_start.cpp`), a
sequence of linear programs (`waypoints_exact.cpp`) optimizes the states at all
waypoints and the durations of all sections together. It is based on the exact set of
states that a section can connect in a fixed duration (`reach.hpp`).
`waypoints_calculator.cpp` chooses the starting points, and computes the exact
profiles for the result. See
[Zuegig waypoint planning](../../../docs/guide/zuegig.md).

See `LICENSE` in this directory and the repository root `NOTICE` file for full
license and attribution notices.
