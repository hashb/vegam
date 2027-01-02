# Core concepts

A plain-English introduction to time-optimal path parameterization and the
ideas behind vegam—no equations required.

If you already know how TOPP works and just want to install the library, jump
straight to [Getting started](getting-started.md).

## Path vs. trajectory

Imagine driving along a winding mountain road.

- The **geometric path** is the road painted on the map. It describes a
  sequence of robot poses indexed by a progress number $s$ from `0` (start) to
  `1` (finish). At $s = 0.5$, the robot is halfway along the curve—regardless
  of how many seconds it took to get there.
- The **time parameterization** is your speed schedule along that road: when
  you start rolling, where you brake for a hairpin turn, and when you come to
  a stop at the finish. It maps clock time $t$ (in seconds) to progress $s(t)$.
- The **trajectory** is the combination of the two: a complete list of joint
  positions, velocities, accelerations, and jerks at every timestamp $t$ that
  you can stream directly to a robot controller.

Robotics separates *where to go* from *how fast to go* for a practical reason.
Geometric planners (like RRT, PRM, MoveIt, or hand-authored waypoints) are great
at finding routes around obstacles, while time parameterizers like **vegam**
are great at making those routes as fast and smooth as the hardware allows.

## Velocity, acceleration, and jerk

Every robot has physical limits on how quickly its motion can change. You can
think of them as three stacked layers:

| Limit | Plain-English meaning | What goes wrong when you ignore it |
|---|---|---|
| **Velocity** | How fast a joint (or the tool) moves | Motors overspeed, cameras blur, or collaborative safety limits trip |
| **Acceleration** | How hard you push the gas or brake pedal | Heavy payloads slip, suction cups peel off, or actuators hit torque limits |
| **Jerk** | How *suddenly* you slam the gas or brake pedal | Liquids slosh, slender probes wobble, frames vibrate, and gearboxes wear out |

Think about riding a bus. High steady acceleration presses you gently back in
your seat—you can brace for it. High **jerk** is the driver stomping on the
brake instantly—it throws passengers forward even if the peak deceleration is
modest. In robotics, capping jerk turns harsh, jumpy steps in acceleration
into smooth ramps.

You can also limit **joint torque** (the actual turning force each motor must
supply, accounting for gravity and moving arm weight), **torque rate** (how
fast motor torque changes), and **Cartesian tool limits** (speed, acceleration,
or jerk of the gripper tip in 3D space rather than individual joints).

## Two solvers, one function

You rarely need to pick a solver manually. Call `vegam.plan(path, limits)` and
vegam selects the right algorithm based on the limits you pass:

- **Second-order limits only** (velocity, acceleration, torque, tool velocity,
  tool acceleration) → vegam runs **`TOPPRA`**. It is extremely fast (sub-millisecond
  on typical paths) and finds the minimum-time schedule directly. The trade-off
  is that acceleration can jump instantaneously from full gas to full brake
  between grid segments.
- **Any third-order limit included** (joint jerk, tool jerk, or torque rate)
  → vegam runs **`TOPPRA3`**. It optimizes speed and acceleration together, so
  the acceleration is continuous and the jerk stays within bounds. It typically
  takes a few milliseconds, and produces motion that is dramatically gentler on
  hardware.

## Exact paths vs. rounded corners

When you give vegam a list of waypoints, you decide how strictly the robot must
follow straight lines between them:

- **`SplineInterpolator`** draws a single smooth curve that passes directly
  through every waypoint. It is ideal for graceful free-space motions, though
  tightly spaced or sharp waypoints can make a cubic spline bulge slightly past
  its corners.
- **`BlendedPath`** connects waypoints with straight lines and rounds each
  interior corner with a small smooth curve inside a deviation tolerance you
  choose. The arm never has to stop at corners, and every blend stays inside
  the safe triangle formed by its corner and neighboring lines—so there is no
  spline overshoot.
- **`smooth_path`** takes an *existing* path (even one with sharp kinks) and
  gently relaxes it inside a per-joint deviation tube before timing.

Try toggling between tolerances in the interactive UR5e comparison below.
Tighter tolerances force the arm to slow down sharply at corners; slightly
looser tolerances let it carry much more speed through the same waypoints.

<div class="vviz" data-viz="blend"></div>

## Rest-to-rest and built-in safety checks

Two design choices make vegam predictable out of the box:

1. **Rest-to-rest motion.** Unless you ask for something else, every planned
   trajectory starts and ends at a full stop (zero velocity and zero
   acceleration). If you want the robot to pass
   through intermediate poses without stopping, put them in one multi-waypoint
   path instead of planning separate point-to-point moves. To change a motion
   while the robot moves, give the new one a
   [start state](guide/end-states.md).
2. **Continuous verification between gridpoints.** Behind the scenes, any
   discretized solver checks limits at a finite set of points along the path.
   A naive solver can stay within limits *at* those points while briefly
   overshooting *between* them. vegam automatically samples the finished
   trajectory densely between gridpoints, tightens or refines where needed, and
   returns `result.ok == True` only when the checked samples pass within a
   small tolerance (`0.05%` by default in `vegam.plan()`, or `0.01%` with
   `PlanOptions()` struct defaults).

   And when something cannot be solved—say, gravity requires more torque than
   the shoulder motor can provide—`vegam.plan` never crashes with an unhandled
   exception. It returns a status code and a plain-English message telling you
   what went wrong and where along the path it happened.

## Next steps

Ready to install vegam and run your first trajectory in ten lines of code?
Continue to [Getting started](getting-started.md).
