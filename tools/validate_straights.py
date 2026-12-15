"""The two taped 2 m straights of 2026-12-13, open loop in heading, over many plausible robots."""
import math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mbot_sim.sim import Sim


def straight(v, a, d, V, seed=0, level=0.0):
    s = Sim("open", lidar=False, seed=seed, level=level, overrides={"battery.idle": V}); u = 0.0
    for _ in range(20): s.cmd_vel(0, 0); s.advance(.05)
    s.reset_odometry(); p0 = s.pose()
    while s.t < 15:
        left = 2.0 - s.latest[1]["x"]
        if left < .004: break
        u = min(u + a * .02, v, math.sqrt(max(0, 2 * d * left))); s.cmd_vel(u, 0); s.advance(.02)
    for _ in range(40): s.cmd_vel(0, 0); s.advance(.02)
    q = s.pose() - p0; c, n = math.cos(p0[2]), math.sin(p0[2]); o = s.latest[1]
    return np.array([q[0] * c + q[1] * n, 100 * (-q[0] * n + q[1] * c), math.degrees(q[2]), math.hypot(o["x"], o["y"])])


if __name__ == "__main__":
    for v, a, d, V, real in ((.3, .5, .5, 9.93, (2.019, -5.3, -2.80, 2.005)), (.6, 1., 3., 9.73, (2.066, -3.4, -2.40, 2.054))):
        n = straight(v, a, d, V); r = np.array([straight(v, a, d, V, s, 1.0) for s in range(24)])
        for k, u in enumerate(("distance m", "sideways cm", "yaw deg", "odom distance m")):
            print(f"{v} m/s {u:16s} robot {real[k]:+7.3f} | sim nominal {n[k]:+7.3f} | randomised {r[:,k].mean():+7.3f} +- {r[:,k].std():.3f}")
