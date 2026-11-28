import numpy as np
import pytest

pytest.importorskip("mujoco")

import robot_dynamics as rd
from robot_dynamics import Joint, Link, Robot
from robot_dynamics.interop.parity import parity
from robot_dynamics.utils import transform

TOL = 1e-9


def rand_rot(rng):
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return Q


def random_chain(n, rng, prismatic_prob=0.0):
    links, joints = [], []
    for _ in range(n):
        m = rng.uniform(0.3, 3.0)
        a, b, c = rng.uniform(0.02, 0.2, 3)
        D = np.diag([m/12*(b*b+c*c), m/12*(a*a+c*c), m/12*(a*a+b*b)])
        R = rand_rot(rng)
        links.append(Link(mass=m, com=rng.uniform(-0.2, 0.2, 3), inertia=R @ D @ R.T))
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        jt = "prismatic" if rng.random() < prismatic_prob else "revolute"
        joints.append(Joint(jt, axis=axis,
                            origin=transform(rand_rot(rng), rng.uniform(-0.4, 0.4, 3))))
    g = rng.normal(size=3)
    return Robot(
        links=links,
        joints=joints,
        gravity=tuple(9.81 * g / np.linalg.norm(g)),
    )


def check(robot, seed=0):
    err = parity(robot, n_samples=200, seed=seed)
    for key, val in err.items():
        assert val < TOL, f"{key} error {val:.2e} exceeds {TOL:.0e}"


@pytest.mark.parametrize("n", [2, 3, 6])
def test_planar_matches_mujoco(n):
    check(rd.planar_chain(n))


@pytest.mark.parametrize("n,pp,seed", [(3, 0.0, 1), (6, 0.0, 2), (9, 0.0, 3),
                                       (6, 0.4, 4), (7, 0.4, 5)])
def test_random_matches_mujoco(n, pp, seed):
    check(random_chain(n, np.random.default_rng(seed), pp), seed=seed)

