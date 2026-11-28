"""Parity checks between robot_dynamics and MuJoCo (requires mujoco)."""
import mujoco
import numpy as np

from robot_dynamics.interop.mjcf import to_mjcf


def mj_mass_matrix(m, d):
    """Dense mass matrix.

    MuJoCo 4.x uses mj_fullM(m, d, dst); older versions use mj_fullM(m, dst, qM).
    """
    n = m.nv
    M = np.zeros((n, n))
    try:
        mujoco.mj_fullM(m, d, M)
    except TypeError:
        packed = d.qM if hasattr(d, "qM") else d.M
        mujoco.mj_fullM(m, M, packed)
    return M


def parity(robot, n_samples=2000, seed=0, **kw):
    rng = np.random.default_rng(seed)
    m = mujoco.MjModel.from_xml_string(to_mjcf(robot, **kw))
    d = mujoco.MjData(m)
    n = m.nv
    assert n == len(robot.links), "DOF mismatch"
    err = {"M": 0.0, "gravity": 0.0, "tau": 0.0, "qdd": 0.0}

    for _ in range(n_samples):
        q = rng.uniform(-np.pi, np.pi, n)
        qd = rng.normal(0, 1.0, n)
        qdd = rng.normal(0, 2.0, n)

        # 1) inverse dynamics: tau from (q, qd, qdd)
        d.qpos[:] = q
        d.qvel[:] = qd
        d.qacc[:] = qdd
        d.qfrc_applied[:] = 0
        mujoco.mj_inverse(m, d)
        tau_mj = d.qfrc_inverse.copy()
        tau_me = np.asarray(robot.inverse_dynamics(q, qd, qdd))
        err["tau"] = max(err["tau"], np.max(np.abs(tau_mj - tau_me)))

        # 2) mass matrix
        mujoco.mj_forward(m, d)
        M_mj = mj_mass_matrix(m, d)
        M_me = np.asarray(robot.mass_matrix(q))
        err["M"] = max(err["M"], np.max(np.abs(M_mj - M_me)))

        # 3) gravity torque (qd = qdd = 0)
        d.qvel[:] = 0
        d.qacc[:] = 0
        d.qfrc_applied[:] = 0
        mujoco.mj_inverse(m, d)
        g_me = np.asarray(robot.gravity_torque(q))
        err["gravity"] = max(err["gravity"], np.max(np.abs(d.qfrc_inverse - g_me)))

        # 4) forward dynamics: qdd from (q, qd, tau)
        d.qvel[:] = qd
        d.qfrc_applied[:] = tau_me
        mujoco.mj_forward(m, d)
        err["qdd"] = max(err["qdd"], np.max(np.abs(d.qacc - qdd)))
        d.qfrc_applied[:] = 0
    return err
