# MuJoCo UR5e gallery

Six side-by-side MuJoCo UR5e simulations showing why task-level constraints
matter in practice—joint jerk, tool speed, tool jerk, suction wrenches, and
tray friction cones—each running on identical geometric paths under the same
computed-torque controller.

For shorter scripts that need only `vegam` and `numpy`, see
[Python examples](examples.md).

## Don't spill the drink

Sudden jumps in acceleration (high jerk) excite liquid sloshing far more than
steady acceleration does. Here, a UR5e carries a nearly full glass around an
S-bend while 480 water-density spheres approximate the liquid inside.

Watch the inset as the tray reverses direction. Adding
[`JointJerk`](guide/constraints.md#joint-kinematic-limits) smooths out the
acceleration transitions, and most of the liquid stays in the glass: about a
dozen spheres leave it instead of more than 80, for a move that takes 1.3 s
instead of 1.1 s. The
**Equal-duration replay** stretches the run without a jerk limit to the same
duration. On this path the two then spill about equally, so slowing the whole
move down helps as much here. The jerk limit finds that gentler motion from a
physical limit, without tuning the duration by hand for each path.

*(Inspired by the beverage experiment in
[Huang et al. (2023), S-TOPP, §4.2](references.md#jerk-constrained-topp-and-third-order-speed-planning).)*

<div class="vviz" data-viz="example" data-example="spill"></div>

```{literalinclude} ../examples/mujoco_ur5e/spill.py
:language: python
:dedent: 4
:start-at: baseline = joint_limits()
:end-at: matched = plan(
```

## Don't drop the box

A four-cup [OnRobot VGC10](https://onrobot.com/en/products/vgc10-vacuum-gripper)
vacuum gripper lifts a carton from a conveyor and places it on a shelf. Each cup
turns color as its load approaches the pull-off limit; once the demand ratio
passes `1.0`, the breakaway weld releases and the box drops.

A [custom `LinearConstraint`](guide/constraints.md#custom-constraints) converts
tool linear acceleration and gravity into the normal tension on each cup and the
shared shear force, keeping every cup within its seal margin throughout pickup,
transfer, and placement.

*(Body and cup meshes come from the MIT-licensed
[VGC10 ROS model](https://github.com/RoboticManipulation/onrobot_gripper/tree/4b99ffcf4672ae7510b1bd708e232ba6e8083d9d/onrobot_vgc10_visualization).
The level-tool, equal-stiffness cup model is inspired by
[Lee et al. (2024), Grasp Failure Constraints](references.md#task-specific-and-manipulation-constraints),
using illustrative seal thresholds.)*

<div class="vviz" data-viz="example" data-example="suction"></div>

```{literalinclude} ../examples/mujoco_ur5e/suction.py
:language: python
:dedent: 4
:pyobject: SuctionWrench.compute_constraint_params
```

## The inspection gate

An overhead camera snaps a photo of a part as it passes over the teal inspection
pad, using a 48 ms exposure (simulated by averaging frames in the inset).
Slowing the entire trajectory down to avoid motion blur wastes cycle time.

Instead, a [path-varying `ToolVelocityNorm`](guide/constraints.md#path-varying-limits)
slows the tool *only* while it crosses the camera zone, then accelerates back
to full speed immediately after. At an instantaneous step
the trajectory may use the looser limit for up to 0.25% of the path inside the
zone, so the cap ramps back to full speed over a short distance outside it.

<div class="vviz" data-viz="example" data-example="inspection_gate"></div>

```{literalinclude} ../examples/mujoco_ur5e/inspection_gate.py
:language: python
:dedent: 4
:start-at: gate_s =
:end-at: gate = constraint.ToolVelocityNorm
```

## The wobbling probe

When an end-effector is mounted on a compliant bracket or carries a slender
probe, moving the wrist as fast as possible can backfire: the arm arrives
early, then sits waiting for the tip to stop ringing.

Here, a spring-hinged probe swings at the wrist. Adding a
[`ToolJerkNorm`](guide/constraints.md#cartesian-tool-limits) cap keeps tool
acceleration changes gentle enough to avoid exciting the mount. The readout
tracks both arm arrival time and true *ready time*—the moment the tip enters
the target tolerance and stays there.

<div class="vviz" data-viz="example" data-example="wobbling_probe"></div>

```{literalinclude} ../examples/mujoco_ur5e/wobbling_probe.py
:language: python
:dedent: 4
:start-at: baseline = joint_limits()
:end-at: times = (plan(
```

## Stack on a tray

Three loose blocks ride on a level tray around a curved path. Under joint limits
alone, lateral acceleration pushes the blocks past static friction and sends
them sliding across the tray.

A [custom `LinearConstraint`](guide/constraints.md#custom-constraints)
approximates the circular friction cone with eight linear inequalities on tool
acceleration, automatically throttling corner speed just enough to keep the
stack intact under the same MuJoCo contact physics.

<div class="vviz" data-viz="example" data-example="stack"></div>

```{literalinclude} ../examples/mujoco_ur5e/stack.py
:language: python
:dedent: 4
:pyobject: TrayAcceleration.compute_constraint_params
```

## Paint with light

In dispensing, gluing, welding, spray painting, and laser cutting, moving *at a
uniform tool speed* matters more than raw peak speed. Here, a long-exposure
camera photographs a light mounted on the tool tip as the arm traces a rosette.

Under joint limits alone, the tool speeds up on straight stretches and slows
down around tight curves, leaving bright blotches wherever it lingers. Adding a
constant [`ToolVelocityNorm`](guide/constraints.md#cartesian-tool-limits) holds
the tip at a steady speed wherever the joints allow, producing an even stroke
from start to finish.

<div class="vviz" data-viz="example" data-example="light_painting"></div>

```{literalinclude} ../examples/mujoco_ur5e/light_painting.py
:language: python
:dedent: 4
:start-at: baseline = [
:end-at: even = constraint.ToolVelocityNorm(
```

## Running the simulations locally

From a repository checkout, install vegam along with MuJoCo and the video
export dependencies:

```bash
uv pip install . "mujoco>=4.1" imageio imageio-ffmpeg "pillow>=10.1"
```

Run any scene with `--output` to render an MP4, or omit `--output` to print the
numerical measurements without rendering video:

```bash
python -m examples.mujoco_ur5e.spill --output spill.mp4
python -m examples.mujoco_ur5e.suction --output suction.mp4
python -m examples.mujoco_ur5e.inspection_gate --output inspection_gate.mp4
python -m examples.mujoco_ur5e.wobbling_probe --output wobbling_probe.mp4
python -m examples.mujoco_ur5e.stack --output stack.mp4
python -m examples.mujoco_ur5e.light_painting --output light_painting.mp4
```

The `spill` script writes a second file with a `-2` suffix for the
equal-duration replay. On first run, the scripts download and cache a pinned
version of the
[MuJoCo Menagerie UR5e](https://github.com/google-deepmind/mujoco_menagerie/tree/main/universal_robots_ur5e)
model (override the cache location with `VEGAM_MENAGERIE_DIR`).
