import numpy as np
import robot_dynamics as rd
from robot_dynamics import Joint, Link, Robot
from robot_dynamics.utils import transform
import importlib.util, pathlib, sys

# reuse parity() from the previous script
spec = importlib.util.spec_from_file_location(
    "parity06", pathlib.Path(__file__).with_name("06_mujoco_parity.py"))
p06 = importlib.util.module_from_spec(spec)
sys.modules["parity06"] = p06
spec.loader.exec_module(p06)


def rand_rot(rng):
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return Q


def random_robot(n, rng, prismatic_prob=0.0):
    links, joints = [], []
    for i in range(n):
        m = rng.uniform(0.3, 3.0)
        a, b, c = rng.uniform(0.02, 0.2, 3)            # box dimensions
        D = np.diag([m/12*(b*b+c*c), m/12*(a*a+c*c), m/12*(a*a+b*b)])
        R = rand_rot(rng)
        I = R @ D @ R.T                                  # full tensor, off-diagonals nonzero
        links.append(Link(mass=m, com=rng.uniform(-0.2, 0.2, 3), inertia=I))
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        jt = "prismatic" if rng.random() < prismatic_prob else "revolute"
        origin = transform(rand_rot(rng), rng.uniform(-0.4, 0.4, 3))
        joints.append(Joint(jt, axis=axis, origin=origin))
    g = rng.normal(size=3)
    g = 9.81 * g / np.linalg.norm(g)
    return Robot(links=links, joints=joints, gravity=tuple(g))


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    cases = [("spatial-3", 3, 0.0), ("spatial-6", 6, 0.0),
             ("spatial-9", 9, 0.0), ("mixed-6", 6, 0.4)]
    for name, n, pp in cases:
        worst = dict(M=0.0, gravity=0.0, tau=0.0, qdd=0.0)
        for k in range(5):                               # 5 random robots per case
            robot = random_robot(n, rng, pp)
            e = p06.parity(robot, n_samples=1000, seed=k)
            for key in worst:
                worst[key] = max(worst[key], e[key])
        print(f"{name:10s} " + "  ".join(f"{k}={v:.2e}" for k, v in worst.items()))
