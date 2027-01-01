# MuJoCo UR5e gallery

Six MuJoCo simulations of task-level constraints. Each compares two trajectories on the same
geometric path, tracked by the same computed-torque controller: one with joint velocity and
acceleration limits only, and one with an additional constraint for the task. For scripts without a
simulator, see [Python examples](examples.md).

## Don't spill the drink

The UR5e carries a nearly full glass along an S-bend. 480 spheres with the density of water
approximate the liquid. Acceleration discontinuities excite sloshing.

With a [`JointJerk`](guide/constraints.md#joint-kinematic-limits) constraint, about a dozen spheres
leave the glass instead of more than 80, and the duration increases from 1.1 s to 1.3 s.
**Equal-duration replay** scales the trajectory without a jerk limit to the same duration. On this
path, both then spill about equally, so the jerk limit has no advantage over uniform time scaling
here. It does find the duration from a physical bound, without tuning it per path.

<div class="vviz" data-viz="example" data-example="spill"></div>

```{literalinclude} ../examples/mujoco_ur5e/spill.py
:language: python
:dedent: 4
:start-at: baseline = joint_limits()
:end-at: matched = plan(
```

*Inspired by the beverage experiment of
[Huang et al. (2023)](references.md#jerk-constrained-topp-and-third-order-speed-planning).*

## Don't drop the box

A vacuum gripper with four suction cups moves a carton from a conveyor to a shelf. The color of each
cup shows its load relative to the pull-off limit. Above a ratio of 1.0, the weld constraint in the
simulation releases and the box drops.

A [custom constraint](guide/constraints.md#custom-constraints) maps the linear tool acceleration and
gravity to the normal tension on each cup and the shared shear force, and bounds both.

<div class="vviz" data-viz="example" data-example="suction"></div>

```{literalinclude} ../examples/mujoco_ur5e/suction.py
:language: python
:dedent: 4
:pyobject: SuctionWrench.compute_constraint_params
```

*The cup model assumes a level tool and equal stiffness, with illustrative seal limits. It is inspired
by [Lee et al. (2024)](references.md#task-specific-and-manipulation-constraints). The meshes are from the MIT-licensed
[VGC10 ROS model](https://github.com/RoboticManipulation/onrobot_gripper/tree/4b99ffcf4672ae7510b1bd708e232ba6e8083d9d/onrobot_vgc10_visualization)
of the
[OnRobot VGC10](https://onrobot.com/en/products/vgc10-vacuum-gripper).*

## The inspection gate

An overhead camera images a part during its pass over the teal pad, with an exposure of 48 ms. The
inset averages frames to simulate motion blur.

A [path-varying `ToolVelocityNorm`](guide/constraints.md#path-varying-limits) reduces the tool speed
only inside the camera zone. Limit enforcement can apply the looser bound for up to 0.25% of the path
inside a step edge. To avoid this, the bound ramps back to full speed outside the zone.

<div class="vviz" data-viz="example" data-example="inspection_gate"></div>

```{literalinclude} ../examples/mujoco_ur5e/inspection_gate.py
:language: python
:dedent: 4
:start-at: gate_s =
:end-at: gate = constraint.ToolVelocityNorm
```

## The wobbling probe

A slender probe is mounted on the wrist with a spring hinge. The second-order trajectory arrives
earlier but excites the mount, and the tip keeps ringing after the arm has stopped.

A [`ToolJerkNorm`](guide/constraints.md#cartesian-tool-limits) bound reduces this excitation. The
readout shows the arrival time of the arm and the *ready time*, after which the tip stays within the
target tolerance.

<div class="vviz" data-viz="example" data-example="wobbling_probe"></div>

```{literalinclude} ../examples/mujoco_ur5e/wobbling_probe.py
:language: python
:dedent: 4
:start-at: baseline = joint_limits()
:end-at: times = (plan(
```

## Stack on a tray

A stack of three loose blocks rides on a level tray along a curved path. With joint limits only, the lateral
acceleration exceeds static friction and the blocks slide.

A [custom constraint](guide/constraints.md#custom-constraints) bounds the tool acceleration to the
friction cone, approximated with eight linear inequalities.

<div class="vviz" data-viz="example" data-example="stack"></div>

```{literalinclude} ../examples/mujoco_ur5e/stack.py
:language: python
:dedent: 4
:pyobject: TrayAcceleration.compute_constraint_params
```

## Paint with light

Dispensing, welding, and spray painting need a uniform tool speed. A long-exposure camera images a
light on the tool tip as it traces a rosette.

With joint limits only, the tool speed varies with curvature, and the stroke is brighter where the
tool is slower. A constant [`ToolVelocityNorm`](guide/constraints.md#cartesian-tool-limits) gives a
uniform speed wherever the joint limits allow it.

<div class="vviz" data-viz="example" data-example="light_painting"></div>

```{literalinclude} ../examples/mujoco_ur5e/light_painting.py
:language: python
:dedent: 4
:start-at: baseline = [
:end-at: even = constraint.ToolVelocityNorm(
```

## Running the simulations locally

```bash
uv pip install . "mujoco>=4.1" imageio imageio-ffmpeg "pillow>=10.1"
```

With `--output`, a script renders an MP4 video. Without it, it only prints the
measurements.

```bash
python -m examples.mujoco_ur5e.spill --output spill.mp4
python -m examples.mujoco_ur5e.suction --output suction.mp4
python -m examples.mujoco_ur5e.inspection_gate --output inspection_gate.mp4
python -m examples.mujoco_ur5e.wobbling_probe --output wobbling_probe.mp4
python -m examples.mujoco_ur5e.stack --output stack.mp4
python -m examples.mujoco_ur5e.light_painting --output light_painting.mp4
```

`spill` also writes the equal-duration replay, to a file ending in `-2`. The first
run downloads the
[UR5e model](https://github.com/google-deepmind/mujoco_menagerie/tree/main/universal_robots_ur5e)
from MuJoCo Menagerie. Set `VEGAM_MENAGERIE_DIR` to change where it is stored.
