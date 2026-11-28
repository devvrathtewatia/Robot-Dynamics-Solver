import inspect
import numpy as np
import robot_dynamics as rd
from robot_dynamics import Robot
import importlib.util, pathlib, sys

spec = importlib.util.spec_from_file_location(
    "parity06", pathlib.Path(__file__).with_name("06_mujoco_parity.py"))
p06 = importlib.util.module_from_spec(spec)
sys.modules["parity06"] = p06
spec.loader.exec_module(p06)


def as_robots(obj):
    """bimanual_arm might return a Robot, a tuple, or a dict; collect the Robots."""
    if isinstance(obj, Robot):
        return [("", obj)]
    if isinstance(obj, dict):
        return [(f"[{k}]", v) for k, v in obj.items() if isinstance(v, Robot)]
    if isinstance(obj, (list, tuple)):
        return [(f"[{i}]", v) for i, v in enumerate(obj) if isinstance(v, Robot)]
    return []


candidates = [
    ("spatial_chain(4)", lambda: rd.spatial_chain(4)),
    ("prismatic_chain(3)", lambda: rd.prismatic_chain(3)),
    ("bimanual_arm()", lambda: rd.bimanual_arm()),
]

for name, make in candidates:
    fn = getattr(rd, name.split("(")[0])
    print(f"-- {name.split('(')[0]}{inspect.signature(fn)}")
    try:
        robots = as_robots(make())
    except Exception as ex:
        print(f"   could not build with default args: {ex!r}")
        continue
    if not robots:
        print("   returned something that is not a Robot; tell me its type")
        continue
    for suffix, robot in robots:
        try:
            e = p06.parity(robot, n_samples=2000, seed=1)
            print(f"{name}{suffix:6s} n={len(robot.links)}  " +
                  "  ".join(f"{k}={v:.2e}" for k, v in e.items()))
        except Exception as ex:
            print(f"   {name}{suffix}: parity failed: {ex!r}")
