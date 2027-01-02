# Which tool should I use?

vegam, [toppra](https://github.com/hungpham2511/toppra),
[Ruckig](https://github.com/pantor/ruckig), and MoveIt 2's built-in timing all
compute time-parameterized robot motion, but they solve different problems. They
differ mainly in whether the geometric path is fixed.

## Short answer

- **Fixed path with jerk, torque-rate, or tool limits:** use vegam.
- **Fixed path with velocity, acceleration, or torque limits:** vegam and toppra
  both fit.
- **React to sensors inside every control cycle:** use Ruckig. vegam supports
  [moving start and end states](guide/end-states.md) for replanning ahead of time,
  not hard real-time every-tick replanning.
- **Pass through waypoints, with the motion between them free:** use vegam's
  [zuegig](guide/zuegig.md), or Ruckig Pro.
- **Already using MoveIt 2:** start with its built-in timing. Add
  [`vegam_moveit`](https://moveit.vegam.fyi/) (experimental) for jerk limits with
  the timing computed in one step.
- **No collision-free path yet:** use a motion planner such as MoveIt 2 or OMPL
  first. The timing methods on this page do not avoid obstacles.

## Comparison

| | vegam | toppra | Ruckig (Community) | MoveIt 2 built-in |
|---|---|---|---|---|
| Input | Path, or waypoints with zuegig | Path | Current and target state | Planned joint path |
| Stays on the input path | Yes with `plan()`, no with zuegig | Yes | No path: it chooses the motion | Within a tolerance |
| Joint velocity and acceleration limits | Yes | Yes | Yes | Yes |
| Joint jerk limits | Yes | No | Yes | In a second step, with Ruckig smoothing |
| Joint torque limits | Yes | Yes | No | No |
| Joint torque-rate limits | Yes | No | No | No |
| Tool limits | Velocity, acceleration, jerk | Velocity, in C++ | No | No |
| Custom constraints | Yes | Yes | No | No |
| Starts or ends while moving | Yes | Yes | Yes | No |
| Recomputes in a control loop | No | No | Yes | No |
| Several waypoints | Yes | Yes | Through a cloud API; locally in Ruckig Pro | Yes |
| Languages | C++, Python, Rust, WebAssembly | C++, Python | C++, Python | C++ (ROS 2) |
| License | MIT or Apache-2.0 | MIT | MIT | BSD-3-Clause |

Tool, torque, and custom limits in vegam need `plan()`. zuegig supports joint
velocity, acceleration, and jerk limits.

## vegam or toppra

Both keep the robot on your path, and vegam's `TOPPRA` planner uses the TOPP-RA
algorithm that toppra introduced. Choose vegam for:

- jerk, torque-rate, and tool acceleration or jerk limits;
- limits checked between gridpoints, and not only at them;
- shorter planning times: on three UR5e moves with the same waypoints, the
  median was 0.119 ms for vegam, 0.282 ms for toppra's C++ library, and 3.365 ms
  for toppra in Python ([benchmarks](https://demos.vegam.fyi/benchmarks/),
  vegam v0.0.7).

Choose toppra when you want a library that has been in use for longer: vegam may
still make breaking changes before version 0.1.0. Most toppra scripts run on vegam
by changing the imports (`vegam.compat.toppra` supports moving ends except in
`TOPPRAsd`), as described in [Porting from toppra](porting.md).

## vegam or Ruckig

Ruckig answers "how do I get from this state to that one, starting now?" It is
fast enough to run in every control cycle and accepts any start velocity and
acceleration. It does not follow a predefined path, so it cannot keep a tool on a
weld line, and it does not limit torque or tool motion.

vegam answers "how fast can I follow this path?" It runs ahead of time, from rest
or from a [moving state](guide/end-states.md).

For several waypoints, Ruckig's open-source version sends them to a cloud API,
and Ruckig Pro computes them locally. vegam's [zuegig](guide/zuegig.md) solves
that problem locally, and builds on Ruckig's open-source code.

## vegam or MoveIt 2's built-in timing

MoveIt 2 times paths with Time-Optimal Trajectory Generation (TOTG), which
limits joint velocity and acceleration. Jerk limits need a second step that
smooths the result with Ruckig. See MoveIt's
[time parameterization guide](https://moveit.picknik.ai/main/doc/examples/time_parameterization/time_parameterization_tutorial.html).

[`vegam_moveit`](https://moveit.vegam.fyi/) is a planning response adapter that
uses vegam instead. It applies velocity, acceleration, and jerk limits in one
step, and the rest of your MoveIt setup stays the same.

*Checked in January 2027 against toppra 0.6, Ruckig's README, and the MoveIt 2
documentation. If something is out of date, please
[open an issue](https://github.com/hashb/vegam/issues).*
