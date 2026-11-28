"""Export a robot_dynamics Robot to MuJoCo MJCF.

mujoco is imported lazily, so the numerical library never depends on it.
"""
import numpy as np


def _fmt(v):
    return " ".join(f"{x:.17g}" for x in np.asarray(v, float).ravel())


def to_mjcf(robot, inertia_about="com", name="robot", timestep=1e-3):
    import mujoco

    g = np.asarray(robot.gravity, float)
    out = [
        f'<mujoco model="{name}">',
        '  <compiler angle="radian"/>',
        f'  <option timestep="{timestep}" integrator="RK4" gravity="{_fmt(g)}">',
        '    <flag contact="disable"/>',
        "  </option>",
        "  <worldbody>",
    ]
    depth = 2
    for i, (link, joint) in enumerate(zip(robot.links, robot.joints, strict=True)):
        T = np.eye(4) if joint.origin is None else np.asarray(joint.origin, float)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, T[:3, :3].reshape(9))
        pad = "  " * depth
        out.append(
            f'{pad}<body name="link{i}" pos="{_fmt(T[:3, 3])}" '
            f'quat="{_fmt(quat)}">'
        )

        m = float(link.mass)
        c = np.asarray(link.com, float)
        inertia = np.asarray(link.inertia, float)
        if inertia_about == "joint":
            # parallel axis: I_com = I_joint - m(|c|^2 E - c c^T)
            inertia = inertia - m * ((c @ c) * np.eye(3) - np.outer(c, c))
        full = [
            inertia[0, 0], inertia[1, 1], inertia[2, 2],
            inertia[0, 1], inertia[0, 2], inertia[1, 2],
        ]
        out.append(
            f'{pad}  <inertial pos="{_fmt(c)}" mass="{m:.17g}" '
            f'fullinertia="{_fmt(full)}"/>'
        )

        axis = np.asarray(joint.axis, float)
        axis = axis / np.linalg.norm(axis)
        jtype = {"revolute": "hinge", "prismatic": "slide"}[joint.joint_type]
        out.append(
            f'{pad}  <joint name="joint{i}" type="{jtype}" axis="{_fmt(axis)}" '
            f'damping="0" frictionloss="0" armature="0"/>'
        )
        depth += 1

    for _ in robot.links:
        depth -= 1
        out.append("  " * depth + "</body>")
    out += ["  </worldbody>", "</mujoco>"]
    return "\n".join(out)
