# Core concepts

The terms and design decisions behind vegam. If you already know TOPP, go to
[Getting started](getting-started.md). For the full formulation, see
[Path parameterization](guide/parameterization.md).

(path-vs-trajectory)=

## Path and trajectory

A **geometric path** $q(s)$ maps a scalar path position $s$ to a joint configuration. It
has no notion of time. A **time parameterization** $s(t)$ maps time to path position, and
is monotone. Their composition $q(s(t))$ is the **trajectory**, which has velocities,
accelerations, and jerks that a controller can track.

vegam computes $s(t)$ for a fixed $q(s)$. This splits motion planning into two problems. A
geometric planner handles collision avoidance, and TOPP handles the actuator and task
limits. Since $q(s)$ is fixed, the second problem has one scalar unknown, whatever the
number of joints.

(velocity-acceleration-and-jerk)=

## Second- and third-order constraints

The order of a constraint is the highest derivative of $s(t)$ that it depends on.

| Order | Constraints | Typical reason |
|---|---|---|
| 2 | Joint velocity, acceleration, and torque; tool velocity and acceleration | Actuator limits, payload slip, suction grip, motion blur |
| 3 | Joint jerk, tool jerk, joint torque rate | Vibration, sloshing, drive and gearbox load, controller tracking |

Torque constraints use the rigid-body dynamics of the robot, which include
configuration-dependent inertia, Coriolis terms, and gravity. Fixed acceleration limits ignore
these effects and have to be set for the worst case.

(two-solvers-one-function)=

## Two solvers

`vegam.plan(path, constraints)` selects the solver by the highest constraint order:

- **`TOPPRA`** solves second-order problems by reachability analysis. The problem is convex,
  and the solution is time-optimal on the grid. The path acceleration is piecewise constant,
  so joint acceleration is discontinuous (bang-bang).
- **`TOPPRA3`** solves third-order problems with a nonlinear interior-point method. The
  trajectory is $C^2$ with bounded jerk. The problem is nonconvex, so the solution is a local
  optimum. Solve times are typically a few milliseconds.

(exact-paths-vs-rounded-corners)=

## Paths from waypoints

The path must be $C^1$ for second-order constraints and $C^2$ for third-order ones. To
get such a path, use one of these:

- **`SplineInterpolator`** fits a $C^2$ cubic spline that interpolates every waypoint. It can
  overshoot between sharp or closely spaced waypoints.
- **`BlendedPath`** connects the waypoints with straight segments and replaces each corner with
  a $C^2$ polynomial blend within a per-joint tolerance. Each blend stays inside the convex hull
  of its corner and endpoints, so there is no overshoot.
- **`smooth_path`** minimizes the curvature of an existing path within a per-joint deviation
  tube.

Blend curvature limits the speed through a corner. A larger tolerance gives a shorter
duration:

<div class="vviz" data-viz="blend"></div>

(rest-to-rest-and-built-in-safety-checks)=

## Boundary conditions

By default, trajectories start and end at rest (zero velocity and path acceleration). To pass
through a configuration without stopping, make it an interior waypoint of one path. To start or
end while the robot is moving, pass a [start or end state](guide/end-states.md).

## Limit enforcement

TOPP solvers enforce constraints at a finite set of gridpoints, and the trajectory can violate
them in between. vegam samples the output trajectory between gridpoints. Where a
sample exceeds its limit, it tightens the constraints or refines the grid, and solves again.
`result.ok` is `True` only if all samples are within tolerance. See
[Limit enforcement](guide/limit-enforcement.md) for the resolution of this check.
