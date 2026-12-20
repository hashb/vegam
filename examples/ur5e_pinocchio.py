"""Jerk-limited UR5e path parameterization with Pinocchio dynamics/kinematics callbacks.

uv pip install pin
python examples/ur5e_pinocchio.py [--plot] [--torque-scale 0.3]
"""

import argparse
import os
import time

import numpy as np
import pinocchio as pin

import vegam
import vegam.algorithm as algo
import vegam.constraint as constraint

URDF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ur5e", "ur5e.urdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--plot", action="store_true", help="plot the trajectories")
    parser.add_argument(
        "--payload",
        type=float,
        default=5.0,
        help="mass attached to the tool frame [kg] (default 5, the rated "
        "UR5e payload, which makes the torque limits bind)",
    )
    parser.add_argument(
        "--torque-scale",
        type=float,
        default=0.8,
        help="fraction of the rated joint torques allowed (default 0.8; "
        "below about 0.55 gravity alone exceeds the shoulder limit "
        "on this path with the payload and the problem is infeasible)",
    )
    parser.add_argument(
        "--tool-velocity", type=float, default=1.0, help="linear tool velocity limit along each axis [m/s]"
    )
    parser.add_argument(
        "--tool-acceleration", type=float, default=4.0, help="linear tool acceleration limit along each axis [m/s^2]"
    )
    parser.add_argument("-N", type=int, default=100, help="number of gridpoint intervals")
    args = parser.parse_args()

    model = pin.buildModelFromUrdf(URDF)
    tool = model.getFrameId("tool0")
    if args.payload > 0:  # point mass at the tool frame
        frame = model.frames[tool]
        model.inertias[frame.parentJoint] += frame.placement.act(
            pin.Inertia(args.payload, np.zeros(3), np.zeros((3, 3)))
        )
    data = model.createData()
    dof = model.nv

    waypoints = np.array(
        [
            [0.0, -1.57, 1.57, -1.57, -1.57, 0.0],
            [0.8, -1.2, 1.9, -2.2, -1.2, 0.5],
            [1.6, -0.9, 1.2, -1.9, -1.8, 1.0],
            [2.2, -1.5, 0.8, -0.9, -1.4, 1.5],
            [2.8, -2.0, 1.4, -1.0, -1.6, 2.0],
        ]
    )
    path = vegam.SplineInterpolator(waypoints, np.linspace(0, 1, len(waypoints)), bc_type="clamped")
    gridpoints = np.linspace(0, 1, args.N + 1)

    def inverse_dynamics(q, qd, qdd):
        return pin.rnea(model, data, q, qd, qdd)

    def tool_velocity(q, qd):
        pin.forwardKinematics(model, data, q, qd)
        return pin.getFrameVelocity(model, data, tool, pin.LOCAL_WORLD_ALIGNED).vector

    def tool_acceleration(q, qd, qdd):
        # Classical (not spatial) acceleration: second time derivative of tool position.
        pin.forwardKinematics(model, data, q, qd, qdd)
        return pin.getFrameClassicalAcceleration(model, data, tool, pin.LOCAL_WORLD_ALIGNED).vector

    vlim = model.velocityLimit  # rad/s, from the URDF
    alim = np.full(dof, 15.0)  # rad/s^2
    jlim = np.full(dof, 150.0)  # rad/s^3
    tau_lim = args.torque_scale * model.effortLimit  # N m
    tool_vlim = np.full(3, args.tool_velocity)  # m/s on x, y, z
    tool_alim = np.full(3, args.tool_acceleration)  # m/s^2 on x, y, z

    pc_vel = constraint.JointVelocity(vlim)
    pc_acc = constraint.JointAcceleration(alim)
    pc_jerk = constraint.JointJerk(jlim)
    pc_torque = constraint.JointTorque(inverse_dynamics, tau_lim)
    # Constrain linear tool axes only (angular axes remain free).
    pc_tool_vel = constraint.ToolVelocity(tool_velocity, tool_vlim, axes="x y z")
    pc_tool_acc = constraint.ToolAcceleration(tool_acceleration, tool_alim, axes=["x", "y", "z"])

    cases = [
        ("joint velocity, acceleration, jerk", [pc_vel, pc_acc, pc_jerk]),
        ("+ joint torque", [pc_vel, pc_acc, pc_jerk, pc_torque]),
        ("+ tool velocity and acceleration", [pc_vel, pc_acc, pc_jerk, pc_torque, pc_tool_vel, pc_tool_acc]),
    ]
    results = []
    for name, constraints in cases:
        t0 = time.perf_counter()
        instance = algo.TOPPRA3(path, constraints, vegam.PlanOptions(gridpoints=gridpoints))
        traj = instance.compute_trajectory()
        elapsed = time.perf_counter() - t0
        if traj is None:
            print(f"{name}: failed: {instance.problem_data.message}")
            continue
        ts = np.linspace(0, traj.duration, 2001)
        q, qd, qdd = (traj(ts, order) for order in range(3))
        tau = np.array([inverse_dynamics(*x) for x in zip(q, qd, qdd, strict=False)])
        v_tool = np.array([tool_velocity(a, b)[:3] for a, b in zip(q, qd, strict=False)])
        a_tool = np.array([tool_acceleration(a, b, c)[:3] for a, b, c in zip(q, qd, qdd, strict=False)])
        print(f"{name}:")
        print(
            f"  duration {traj.duration:.3f} s, computed in {1e3 * elapsed:.0f} ms, "
            f"limits satisfied: {instance.problem_data.limits_satisfied}"
        )
        print(
            f"  max |qd|/vlim {np.max(np.abs(qd) / vlim):.3f}, "
            f"|qdd|/alim {np.max(np.abs(qdd) / alim):.3f}, "
            f"|tau|/tau_lim {np.max(np.abs(tau) / tau_lim):.3f}"
        )
        print(
            f"  max linear tool speed {np.max(np.linalg.norm(v_tool, axis=1)):.3f} m/s "
            f"(per axis {np.max(np.abs(v_tool)):.3f}), "
            f"tool acceleration per axis {np.max(np.abs(a_tool)):.3f} m/s^2"
        )
        results.append((name, ts, qd, tau, v_tool, a_tool))

    if args.plot:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(4, 1, figsize=(8, 10), sharex=False)
        for name, ts, qd, tau, v_tool, a_tool in results:
            axes[0].plot(ts, np.max(np.abs(qd) / vlim, axis=1), label=name)
            axes[1].plot(ts, np.max(np.abs(tau) / tau_lim, axis=1), label=name)
            axes[2].plot(ts, np.max(np.abs(v_tool), axis=1) / args.tool_velocity, label=name)
            axes[3].plot(ts, np.max(np.abs(a_tool), axis=1) / args.tool_acceleration, label=name)
        for ax, title in zip(
            axes,
            ["joint velocity / limit", "joint torque / limit", "tool velocity / limit", "tool acceleration / limit"],
            strict=False,
        ):
            ax.axhline(1, color="k", linestyle=":")
            ax.set_ylabel(title)
        axes[0].legend(fontsize=8)
        axes[-1].set_xlabel("time [s]")
        fig.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
