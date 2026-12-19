# MuJoCo UR5e gallery

Six side-by-side MuJoCo UR5e simulations demonstrating task-level constraints—
joint jerk, tool speed, tool jerk, suction wrench, and tray friction cones—on
identical geometric paths under the same computed-torque controller.

## Don't spill the drink

Sudden jumps in acceleration (high jerk) excite liquid sloshing much more than
steady acceleration does. Here, a UR5e carries a nearly full glass around an
S-bend while 480 water-density spheres approximate the liquid inside.

Watch the inset as the tray reverses direction. Adding `JointJerk` smooths out
the acceleration transitions so the liquid stays in the glass. To prove this
is not simply because the jerk-limited run takes longer, the
**Equal-duration replay** stretches the unconstrained run to match the exact
same total duration—and it still spills more.

*(Inspired by the beverage experiment in
[Huang et al., S-TOPP, §4.2](https://ssrn.com/abstract=4223213).)*

<div class="vviz" data-viz="example" data-example="spill"></div>

```{literalinclude} ../examples/mujoco_ur5e/spill.py
:language: python
:dedent: 4
:start-at: baseline = joint_limits()
:end-at: matched = plan(
```

## Don't drop the box

A four-cup [OnRobot VGC10](https://onrobot.com/en/products/vgc10-vacuum-gripper)
vacuum gripper lifts a carton from a conveyor and places it on a shelf. In the
simulation, each cup turns color as its load approaches the pull-off limit; once
the demand ratio passes 1.0, the breakaway weld releases and the box drops.

A custom `LinearConstraint` converts tool linear acceleration and gravity into
the normal tension on each cup and the shared shear force, keeping every cup
within its seal margin throughout pickup, transfer, and placement.

*(Body and cup meshes come from the MIT-licensed
[VGC10 ROS model](https://github.com/RoboticManipulation/onrobot_gripper/tree/4b99ffcf4672ae7510b1bd708e232ba6e8083d9d/onrobot_vgc10_visualization).
The level-tool, equal-stiffness cup model is inspired by
[Lee et al., Grasp Failure Constraints](https://arxiv.org/abs/2408.03498), using
illustrative seal thresholds.)*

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

Instead, a path-varying `ToolVelocityNorm` slows the tool *only* while it
crosses the camera zone, then accelerates back to full speed immediately after.
The solver samples the speed cap along the path and can miss a violation where
the cap steps between samples. The cap therefore ramps back to full speed over
a short distance outside the zone instead of stepping at its edges.

<div class="vviz" data-viz="example" data-example="inspection_gate"></div>

```{literalinclude} ../examples/mujoco_ur5e/inspection_gate.py
:language: python
:dedent: 4
:start-at: def cap(s):
:end-at: gate = constraint.ToolVelocityNorm
```

## The wobbling probe

When an end-effector is mounted on a compliant bracket or carries a slender
probe, moving the wrist as fast as possible can backfire: the arm arrives
early, then sits waiting for the tip to stop ringing.

Here, a spring-hinged probe swings at the wrist. Adding a `ToolJerkNorm` cap
keeps tool acceleration changes gentle enough to avoid exciting the mount. The
readout tracks both arm arrival time and true *ready time*—the moment the tip
enters the target tolerance and stays there.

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

A custom `LinearConstraint` approximates the circular friction cone with eight
linear inequalities on tool acceleration, automatically throttling corner speed
just enough to keep the stack intact under the same MuJoCo contact physics.

<div class="vviz" data-viz="example" data-example="stack"></div>

```{literalinclude} ../examples/mujoco_ur5e/stack.py
:language: python
:dedent: 4
:pyobject: TrayAcceleration.compute_constraint_params
```

## Paint with light

In dispensing, gluing, welding, spray painting, and laser cutting, moving *at
a uniform tool speed* matters more than raw peak speed. Here, a long-exposure
camera photographs a light mounted on the tool tip as the arm traces a rosette.

Under joint limits alone, the tool speeds up on straight stretches and slows
down around tight curves, leaving bright blotches wherever it lingers. Adding a
constant `ToolVelocityNorm` holds the tip at a steady speed wherever the joints
allow, producing an even stroke from start to finish.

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
python -m pip install . "mujoco>=4.1" imageio imageio-ffmpeg "pillow>=10.1"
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
model (override the cache location with `VEGAM_MENAGERIE_DIR`). The
[Sphinx documentation build](getting-started.md#building-the-documentation) runs
these exact scripts to produce the videos embedded above.
