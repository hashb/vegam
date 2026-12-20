# Waypoint solver (experimental)

Jointly optimize inter-waypoint joint-space geometry and arrival times when you
do not need to follow a fixed geometric path.

:::{warning}
`vegam::algorithm::WaypointSolver` is experimental; its interface, defaults, and
results may change without notice. It is available in C++ and
[WebAssembly](../wasm.md#experimental-waypoint-solver) (no Python or Rust
bindings).
:::

Unlike `plan()`, which parameterizes a fixed geometric path, `WaypointSolver`
jointly optimizes both the joint-space curve between waypoints and the section
arrival times. Because the inter-waypoint geometry is free, it can achieve
shorter durations than parameterizing a fixed spline through the same waypoints.

Properties of the solution:

- interpolates every waypoint exactly and reports each arrival time;
- starts and ends at rest (zero velocity and acceleration);
- is a $C^2$ cubic polynomial in time with piecewise-constant joint jerk;
- satisfies all joint velocity, acceleration, and jerk limits across the full
  trajectory (every polynomial piece is verified to relative tolerance
  $10^{-8}$; throws on verification failure).

## C++ example

```cpp
#include <vegam/all.hpp>

using namespace vegam;

Vectors waypoints;  // joint positions, one Vector per waypoint
// ... fill waypoints ...
const Vector v = Vector::Constant(6, 3.14);   // rad/s
const Vector a = Vector::Constant(6, 20.0);   // rad/s^2
const Vector j = Vector::Constant(6, 150.0);  // rad/s^3

algorithm::WaypointResult result =
    algorithm::WaypointSolver().solve(waypoints, v, a, j);
const double duration = result.trajectory->duration();
const Vector& arrivals = result.waypoint_times;  // one time per input waypoint
Vector q = result.trajectory->evalSingle(0.5);   // position at t = 0.5 s
```

`result.trajectory` is a regular vegam trajectory, so sampling works just like
the output of `plan()`.

## How it works

Each joint moves along a cubic B-spline in time, with `spans_per_section`
pieces between consecutive waypoints. The control points next to each waypoint
are tied so that the spline passes through it exactly. For fixed section
durations, bounding the velocity, acceleration, and jerk control points of the
spline bounds the whole curve, giving one small banded linear program per
joint (solved with `solver::BandedLP` and per-joint primal-dual warm starts).

The solver then searches the section durations:

1. With four or more sections, it starts from the timing that `TOPPRA3` gives
   a clamped cubic spline through the waypoints. Shorter moves start from a
   quick per-section estimate, because the `TOPPRA3` run would take most of the
   solve time for the same result.
2. It scales all durations together to the shortest feasible scale, then
   shortens each section on its own, then shifts time between neighboring
   sections while the total keeps decreasing.
3. It stretches the result by `smoothing` and solves once more, minimizing the
   jumps in jerk. If that smoothing solve fails, it keeps any feasible point
   that passes the same checks.

The search is local, so the duration is not guaranteed to be the global
minimum.

## Options

| Option | Default | Meaning |
|---|---|---|
| `spans_per_section` | `12` | Cubic pieces between two waypoints (at least `4`). More pieces get closer to time-optimal bang-bang jerk but take longer. |
| `time_tolerance` | `0.005` | Relative stopping threshold of the duration searches. |
| `smoothing` | `0.005` | Fraction of extra time spent to reduce jerk changes. `0` keeps the fastest timing found. |

## Limitations

- Only positive, finite, symmetric joint limits on velocity, acceleration, and
  jerk. Custom, Cartesian, and torque constraints are not supported.
- Nothing constrains the joint positions between waypoints: no path deviation
  bound, joint position limits, or collision checks. Verify clearances if the
  space between waypoints matters.
- Rest-to-rest only.
- Solve time grows super-linearly with the number of waypoints (see
  [Intel Xeon Sapphire Rapids benchmarks](../design.md#x86-64-intel-xeon-sapphire-rapids)).

## Benchmarks

The [waypoint benchmark](https://github.com/hashb/vegam_demos/tree/main/benchmarks#cpp-benchmarks)
compares `WaypointSolver` and `TOPPRA3` on synthetic waypoint sets, checking
waypoint error and sampled limit violations. The optional Ruckig comparison
sends synthetic cases to Ruckig Cloud only when you pass `--cloud`.
