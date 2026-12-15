"""How far off may the robot be when it drives its forks into a crate? Success = crate lifted level and still carried after backing out.
    python tools/fork_tolerance.py"""
import math, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mbot_sim import skills as K
from mbot_sim.sim import Sim


def trial(a):
    lat, yaw, h, seed, level = a
    s = Sim(dict(name="tol", event=0, start=[5, 5, 0.0], walls=[[0, 0, 10, 0], [10, 0, 10, 10], [10, 10, 0, 10], [0, 10, 0, 0]], crates=[dict(id=1, color="green", pose=[5.65, 5, 0])]), seed=seed, level=level, forklift=True, lidar=False)
    d = K.Driver(s); c = K.crate(s, 0); d.lift(h); u = c["yaw"] + math.radians(yaw); U = np.array([math.cos(u), math.sin(u)]); N = np.array([-U[1], U[0]])
    tip = np.array([c["x"], c["y"]]) - .05 * np.array([math.cos(c["yaw"]), math.sin(c["yaw"])])           # middle of the slot face: the error is defined there
    goal = tip + 1e-3 * lat * N - .08 * U; d.go(goal - .16 * U, v=.2); d.turn(u); d.along(goal - .003 * U, u, v=.08, timeout=8); d.lift(.03, timeout=4); d.along(s.pose()[:2] - .12 * U, u, v=.12, back=True, timeout=6)
    k = K.crate(s, 0); q = s.pose(); r = k["z"] > .012 and k["tilt"] < .12 and math.hypot(k["x"] - q[0], k["y"] - q[1]) < .17; s.close(); return r


if __name__ == "__main__":
    L, Y, H = (0, 2, 4, 6, 8, 10, 13), (0, 2, 4, 6, 9, 12), (0, 2, 4, 6, 8, 10, 12); seeds = range(4)
    with ProcessPoolExecutor(6) as ex:
        A = [(l, y, .006, s, 0.3) for l in L for y in Y for s in seeds]; r = np.array(list(ex.map(trial, A))).reshape(len(L), len(Y), -1).mean(2)
        B = [(0, 0, h / 1e3, s, 0.3) for h in H for s in seeds]; q = np.array(list(ex.map(trial, B))).reshape(len(H), -1).mean(1)
    print("share of successful pick-ups; rows: sideways error (mm), columns: heading error (deg)\n      " + "".join(f"{y:5d}" for y in Y)); [print(f"{l:4d}  " + "".join(f"{x:5.2f}" for x in row)) for l, row in zip(L, r)]
    print("fork height (mm above lowest), no other error: " + ", ".join(f"{h}: {x:.2f}" for h, x in zip(H, q)))
