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
            u = sg * min(v, max(.04, math.sqrt(2 * .3 * max(0, left - .004)))); e = wrap(a - yaw); self.step(u, np.clip(-abs(u) * (60 * sg * np.clip(lat, -.1, .1) + 15.5 * e), -1.5, 1.5))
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


def stack(d, i, j, yaw, standoff=.36, top=.147, straight=False):
    """Put carried crate i on crate j, entering along heading yaw. straight: already facing it, merge onto the line without turning in place."""
    r = crate(d.s, j); p = np.array([r["x"], r["y"]]); u = np.array([math.cos(yaw), math.sin(yaw)])
    d.along(p - standoff * u, yaw, v=.2) if straight else d.go(p - standoff * u, v=.2)
    d.turn(yaw, wmax=1.2); d.lift(top); H = d.s.p["crate"]["size"][2]
    q = d.s.pose(); co, si = math.cos(q[2]), math.sin(q[2]); k = crate(d.s, i); ahead = co * (k["x"] - q[0]) + si * (k["y"] - q[1])                       # where the crate really sits on the forks
    d.along(p - ahead * u, yaw, v=.07); d.lift(H + .0045, timeout=6); d.along(d.s.pose()[:2] - .22 * u, yaw, v=.08, back=True); d.lift(.006)


def event3(s, on_step=None, log=print):
    """All four stacks on the course layout, with perfect knowledge. Returns the Referee."""
    from .score import Referee
    R = Referee(s); n = [0]
    def cb(sim, ms):
        n[0] += 1
        if n[0] % 5 == 0: R.update()
        if on_step: on_step(sim, ms)
    d = Driver(s, cb); C = s.p["arena"]["cell"]; s0 = s.spec["start"]; at = lambda x, y: np.array([x - s0[0], y - s0[1]]) * C; where = lambda c: np.array([c["x"], c["y"]]) / C + s0[:2]
    G = [c for c in s.crates() if c["color"] == "green"]; bay = {3: at(1.45, 3.6), 2: at(1.45, 2.5), 1: at(1.45, 1.45)}
    for g in sorted(G, key=lambda c: -where(c)[0] if where(c)[1] > 3 else 10 - where(c)[1]):                 # the crate nearer the corridor first, then down the bays
        r = next(c for c in s.crates() if c["color"] == "red" and c["id"] == g["id"]); gx, gy = where(g); rx, ry = where(r); b = bay[min(3, int(gy))]
        x, y = where(dict(x=s.pose()[0], y=s.pose()[1]))
        if x > 1.9: d.route([at(3, .6), at(1.5, .6)])
        elif x < 1.2: d.go(at(1.5, .6))                                                        # out of the start bay
        d.route([at(1.5, float(b[1] / C + s0[1]))]); yaw = max(fork_faces(g), key=lambda a: -math.cos(a))         # enter heading towards the outer wall
        ok = pick(d, g["i"], yaw, standoff=.33); d.go(b, v=.25); d.go(at(1.5, .6), v=.3); up = max(fork_faces(r), key=math.sin)
        if ry < 3:            # lower reds: the posts of the wall beside them leave 7 cm, half the robot is 8-10 cm. Come in 12 deg off square, from the corridor side
            tilt = math.radians(12 if rx < 3 else -12); up += tilt; d.go(at(rx + math.tan(tilt) * (ry - .6), .6), v=.3)
        else:                 # upper reds: turn between the posts, and above the lower reds. A few cm either way
            d.route([at(3, .6), at(3, 2.82), at(rx, 2.82)], v=.3)
        d.turn(up, wmax=1.2); stack(d, g["i"], r["i"], up, straight=True); log(f"  {s.t:5.0f} s  pair {g['id']}-{g['id'] + 1}: picked {ok}, {R.stacks()[g['id']]}")
        if ry < 3: d.along(np.array([r["x"], r["y"]]) - 1.1 * np.array([math.cos(up), math.sin(up)]), up, v=.2, back=True)
        else: d.along(at(rx, 2.82), up, v=.15, back=True); d.go(at(3, 2.82))
    d.wait(.5); return R


class Planner:
    """Shortest comfortable way through the true world: Dijkstra on a 2 cm grid that prefers distance from obstacles."""

    def __init__(self, world, res=.02, least=.115, comfy=.20):
        from scipy.ndimage import distance_transform_edt
        S = world.segments(all=True); self.S, self.res = S, res; self.lo = S.reshape(-1, 2).min(0) - .1; n = np.ceil((S.reshape(-1, 2).max(0) + .1 - self.lo) / res).astype(int); occ = np.zeros(n, bool)
        for a, b in zip(S[:, :2], S[:, 2:]): k = int(np.hypot(*(b - a)) / res * 3) + 2; q = ((a + np.linspace(0, 1, k)[:, None] * (b - a) - self.lo) / res).astype(int); occ[q[:, 0], q[:, 1]] = True
        self.room = distance_transform_edt(~occ) * res; self.least = least; self.cost = 1 + 8 * np.clip(comfy - self.room, 0, None) / comfy + 20 * (self.room < .145)

    def ij(self, q): return tuple(int(v) for v in (np.asarray(q) - self.lo) / self.res)
    def xy(self, c): return self.lo + (np.asarray(c, float) + .5) * self.res

    def flood(self, a):
        import heapq
        a = self.ij(a); D = np.full(self.room.shape, np.inf); D[a] = 0; prev, H = {}, [(0.0, a)]
        while H:
            d, c = heapq.heappop(H)
            if d > D[c]: continue
            for i, j in ((1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                m = (c[0] + i, c[1] + j)
                if self.room[m] >= self.least and (e := d + math.hypot(i, j) * self.cost[m]) < D[m] - 1e-9: D[m] = e; prev[m] = c; heapq.heappush(H, (e, m))
        return D, prev

    def way(self, a, b):
        D, prev = self.flood(a); c = self.ij(b)
        if not np.isfinite(D[c]): raise RuntimeError(f"no way from {np.round(a, 2)} to {np.round(b, 2)}")
        P = [c]
        while P[-1] in prev: P.append(prev[P[-1]])
        P = P[::-1]; out, i = [], 0
        while i < len(P) - 1:                       # straighten, without coming closer to anything than the path itself does
            for j in range(len(P) - 1, i, -1):
                k = np.linspace(0, 1, 2 * (j - i) + 2)[:, None]; L = np.round(np.array(P[i]) + k * (np.array(P[j]) - P[i])).astype(int)
                if self.room[L[:, 0], L[:, 1]].min() >= min(.16, min(self.room[q] for q in P[i:j + 1])) - 1e-9 or j == i + 1: break
            out.append(self.xy(P[j])); i = j
        return out[:-1] + [np.asarray(b, float)]

    def lookout(self, t, a, cam):
        """Where to stand for tag t, coming from a: tag well in view of the camera, and room to turn around."""
        from .score import clear
        D, _ = self.flood(a); c = np.argwhere((self.room > .135) & np.isfinite(D)); X = self.xy(c); d = np.array([t["x"], t["y"]]) - X; far = np.hypot(*d.T) - cam; off = np.abs(wrap(np.arctan2(-d[:, 1], -d[:, 0]) - t["yaw"]))
        score = np.minimum(self.room[c[:, 0], c[:, 1]], .25) - .5 * np.abs(far - .3) - .1 * off; score[(far < .15) | (far > .45) | (off > .7)] = -np.inf
        for i in np.argsort(-score):
            if not np.isfinite(score[i]): break
            if clear(self.S, X[i], X[i] + .97 * d[i]): return X[i], math.atan2(d[i, 1], d[i, 0])
        raise RuntimeError(f"tag {t['id']} cannot be seen from anywhere the robot fits")


def event2(s, on_step=None, v=.35):
    """Patrol the tags in ascending order with a 360 at each, then return to the start pose. Perfect knowledge; needs no exploration."""
    from .score import Referee
    R = Referee(s); n = [0]
    def cb(sim, ms):
        n[0] += 1
        if n[0] % 5 == 0: R.update()
        if on_step: on_step(sim, ms)
    d = Driver(s, cb); M = Planner(s.world); go = lambda q: d.route(M.way(s.pose()[:2], q), v)
    for t in sorted(s.world.tags, key=lambda t: t["id"]):
        q, a = M.lookout(t, s.pose()[:2], s.p["camera"]["pos"][0]); go(q); d.turn(a); d.wait(.5)
        g, last = 0.0, s.pose()[2]
        while g < 2 * math.pi + .05: d.step(0, 2.0); z = s.pose()[2]; g += wrap(z - last); last = z
        d.wait(.3)
    go(np.zeros(2)); d.go(np.zeros(2), .15) if np.hypot(*s.pose()[:2]) > .01 else None; d.turn(0.0); d.wait(.5); return R
