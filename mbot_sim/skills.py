"""Ground-truth driving skills: an ideal 'robot brain' that cheats by reading the true poses. It exists to prove that a task is
physically possible, and as the reference your own perception-driven code can be compared with. Nothing here runs on the robot."""
import math

import numpy as np

from .sim import wrap

STEP = 0.02


class Driver:
    def __init__(self, sim, on_step=None): self.s, self.cb, self.t0 = sim, on_step, sim.t; s = sim; s.advance(.3)

    def step(self, v, w):
        self.s.cmd_vel(v, w); ms = self.s.advance(STEP)
        if self.cb: self.cb(self.s, ms)

    def wait(self, t):
        for _ in range(int(t / STEP)): self.step(0, 0)

    def lift(self, h, tol=.0015, timeout=20):
        self.s.lift(h); t = self.s.t
        while abs(self.s.lift_height() - h) > tol and self.s.t - t < timeout: self.step(0, 0)
        self.wait(.2)

    def turn(self, yaw, tol=.006, wmax=2.0, timeout=8):
        t = self.s.t; ok = 0
        while self.s.t - t < timeout and ok < 6:
            e = wrap(yaw - self.s.pose()[2]); ok = ok + 1 if abs(e) < tol else 0; w = np.clip(5 * e, -wmax, wmax); self.step(0, w if abs(w) > .12 else math.copysign(.12, e) if abs(e) > tol else 0)
        self.wait(.1)

    def along(self, goal, yaw, v=.25, back=False, tol=.003, timeout=20):
        """Follow the line through `goal` with heading `yaw` until level with it. back: drive it in reverse."""
        t = self.s.t; c, n = math.cos(yaw), math.sin(yaw); sg = -1 if back else 1
        while self.s.t - t < timeout:
            x, y, a = self.s.pose(); dx, dy = goal[0] - x, goal[1] - y; left = sg * (c * dx + n * dy); lat = -(-n * dx + c * dy)        # + = robot is left of the line
            if left < tol: break
            u = sg * min(v, max(.04, math.sqrt(2 * .3 * max(0, left - .004)))); e = wrap(a - yaw); self.step(u, np.clip(-(9 * u * lat) - 3.5 * e, -1.5, 1.5))
        self.wait(.25)

    def go(self, xy, v=.35):
        p = self.s.pose(); a = math.atan2(xy[1] - p[1], xy[0] - p[0]); self.turn(a); self.along(xy, a, v)

    def route(self, pts, v=.35): [self.go(q, v) for q in pts]


def crate(s, i): return s.crates()[i]


def fork_faces(c): return [c["yaw"], c["yaw"] + math.pi]         # heading the robot needs to enter the slots


REACH = 0.130                  # crate centre ahead of the axle with the crate against the carriage (0.080 + half a crate)


def pick(d, i, yaw, standoff=.34, carry=.03, insert=.0060):
    """Robot is roughly in front of crate i. Line up, go in, lift, back out."""
    c = crate(d.s, i); p = np.array([c["x"], c["y"]]); u = np.array([math.cos(yaw), math.sin(yaw)]); d.lift(insert); d.go(p - standoff * u); d.turn(yaw)
    d.along(p - (REACH + .003) * u, yaw, v=.08); d.lift(carry); ok = crate(d.s, i)["z"] > .012; d.along(d.s.pose()[:2] - .16 * u, yaw, v=.12, back=True); return ok


def stack(d, i, j, yaw, standoff=.36, top=.147):
    """Put carried crate i on crate j, entering along heading yaw."""
    r = crate(d.s, j); p = np.array([r["x"], r["y"]]); u = np.array([math.cos(yaw), math.sin(yaw)]); d.go(p - standoff * u, v=.2); d.turn(yaw, wmax=1.2); d.lift(top); H = d.s.p["crate"]["size"][2]
    q = d.s.pose(); co, si = math.cos(q[2]), math.sin(q[2]); k = crate(d.s, i); ahead = co * (k["x"] - q[0]) + si * (k["y"] - q[1])                       # where the crate really sits on the forks
    d.along(p - ahead * u, yaw, v=.07); d.lift(H + .0045, timeout=6); d.along(d.s.pose()[:2] - .22 * u, yaw, v=.08, back=True); d.lift(.006)
