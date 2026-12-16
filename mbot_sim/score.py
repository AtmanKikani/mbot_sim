"""Referee: scores a run with the course's rules, from ground truth. Rules read 2026-12-16 from
https://rob550-docs.github.io/docs/botlab/checkpoints/competition.html
Map quality is judged by people; the precision/recall limits below are only our stand-in for that [A]."""
import math

import numpy as np

from .layout import truth_grid
from .sim import wrap

POSE = [(.03, 15), (.05, 15), (.10, 30), (.20, 45)]
SPEED = [(50, 100), (80, 75), (100, 50), (150, 25)]
MAP = [("Excellent", .95, .93, 100), ("Good", .88, .85, 50), ("OK", .75, .70, 25)]          # name, precision, recall, points


def pose_points(dx, dy, deg, pts):
    for (e, a), p in zip(POSE, pts):
        if abs(dx) < e and abs(dy) < e and abs(deg) < a: return p
    return 0


def map_quality(world, grid, res, origin, tol=0.05):
    """grid: int8 occupancy (row 0 = lowest y, -1 unknown, 0..100). Compared as drawn and after the best small shift/turn."""
    from scipy.ndimage import distance_transform_edt, map_coordinates
    from scipy.optimize import minimize
    occ, free, lo = truth_grid(world, 0.01); dt = distance_transform_edt(~occ) * 0.01
    r, c = np.nonzero(grid > 65); P = np.c_[origin[0] + (c + .5) * res, origin[1] + (r + .5) * res]
    if len(P) < 20: return dict(precision=0.0, recall=0.0, coverage=0.0, verdict="none", points=0)
    dist = lambda Q: map_coordinates(dt, ((Q - lo) / 0.01 - .5).T[::-1], order=1, mode="nearest")
    mv = lambda q, X: (X - X.mean(0)) @ np.array([[np.cos(q[2]), np.sin(q[2])], [-np.sin(q[2]), np.cos(q[2])]]) + X.mean(0) + q[:2]
    q = minimize(lambda q: np.minimum(dist(mv(q, P)), .1).mean(), np.zeros(3), method="Nelder-Mead", options=dict(initial_simplex=[[0, 0, 0], [.04, 0, 0], [0, .04, 0], [0, 0, .04]])).x
    # only wall faces that can be seen from the floor count for recall
    vis = occ & (distance_transform_edt(~free) * 0.01 < 0.025); rr, cc = np.nonzero(vis); T = lo + np.c_[cc + .5, rr + .5] * .01
    def pr(Q):
        from scipy.spatial import cKDTree
        return float((dist(Q) <= tol).mean()), float((cKDTree(Q).query(T)[0] <= tol).mean())
    p0, r0 = pr(P); p1, r1 = pr(mv(q, P))
    fr, fc = np.nonzero(free); X = lo + np.c_[fc + .5, fr + .5] * .01; gi = ((X - origin[:2]) / res).astype(int)
    ok = (gi >= 0).all(1) & (gi[:, 0] < grid.shape[1]) & (gi[:, 1] < grid.shape[0]); seen = np.zeros(len(X), bool); seen[ok] = (g := grid[gi[ok, 1], gi[ok, 0]]) >= 0
    seen[ok] &= g < 50; v = next(((n, k) for n, a, b, k in MAP if p1 >= a and r1 >= b), ("Poor", 0))
    return dict(precision=round(p1, 3), recall=round(r1, 3), precision_raw=round(p0, 3), recall_raw=round(r0, 3), coverage=round(float(seen.mean()), 3),
                shift_cm=[round(100 * float(x), 1) for x in q[:2]], turn_deg=round(math.degrees(q[2]), 2), verdict=v[0], points=v[1])


def clear(S, p, q):
    """True if the straight line p-q crosses none of the segments S."""
    u = lambda a, b, c: (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0]); A, B = S[:, :2], S[:, 2:]
    return not ((u(A, B, p) * u(A, B, q) < 0) & (u(p[None], q[None], A) * u(p[None], q[None], B) < 0)).any()


class Referee:
    """Call update() after every sim.advance(), result(map) at the end."""

    def __init__(self, sim):
        self.s = sim; self.t_go = None; self.t_rest = 0.0; self.t_end = None; self.order = [t["id"] for t in sorted(sim.world.tags, key=lambda t: t["id"])]
        self.visits, self.yaw, self.off = [], sim.pose()[2], 0.0; self.p0 = sim.pose(); self.where = self.p0[:2].copy(); self._fresh()

    def tag_in_view(self, t, reach=0.50, half_fov=math.radians(31)):
        x, y, a = self.s.pose(); c = self.s.p["camera"]["pos"][0]; cx, cy = x + c * math.cos(a), y + c * math.sin(a)
        dx, dy = t["x"] - cx, t["y"] - cy; d = math.hypot(dx, dy)
        facing = -(dx * math.cos(t["yaw"]) + dy * math.sin(t["yaw"])) / max(d, 1e-6) > 0.35
        if not (d < reach and facing and abs(wrap(math.atan2(dy, dx) - a)) < half_fov): return False
        return clear(self.s.world.segments(all=True), np.array([cx, cy]), np.array([cx + dx * .97, cy + dy * .97]))       # nothing in between?

    def update(self):
        s = self.s; v = s.twist(); moving = abs(v[0]) > .01 or abs(v[2]) > .05; p = s.pose()
        if moving:
            if self.t_go is None: self.t_go = s.t
            self.t_end = None
        elif self.t_go is not None and self.t_end is None: self.t_end = s.t
        if len(s.world.path) > 1: self.off = max(self.off, self._path_error(p[:2]))
        self.turned += wrap(p[2] - self.yaw); self.yaw = p[2]; self.sweep = [min(self.sweep[0], self.turned), max(self.sweep[1], self.turned)]       # range of headings swept, whichever way
        if abs(v[0]) > .06 or np.hypot(*(p[:2] - self.where)) > .15: self.where = p[:2].copy(); self._fresh()             # drove on: a 360 counts only on the spot
        new = [t["id"] for t in s.world.tags if t["id"] not in self.visits and t["id"] not in self.seen and self.tag_in_view(t)]
        if new and not self.seen: self._fresh()
        self.seen += new
        if self.seen and self.sweep[1] - self.sweep[0] > math.radians(350):            # one turn counts for one tag; with two in reach, for the one whose turn it is
            want = next((i for i in self.order if i not in self.visits), None); self.visits.append(want if want in self.seen else self.seen[0]); self._fresh()

    def _fresh(self): self.seen, self.turned, self.sweep = [], 0.0, [0.0, 0.0]

    def _path_error(self, p):
        a, b = self.s.world.path[:-1], self.s.world.path[1:]; d = b - a; t = np.clip(((p - a) * d).sum(1) / (d * d).sum(1), 0, 1)
        return float(np.hypot(*(a + t[:, None] * d - p).T).min())

    def stacks(self):
        s = self.s; C = s.crates(); H = s.p["crate"]["size"][2]; out = {}
        for g in (c for c in C if c["color"] == "green"):
            r = next((c for c in C if c["color"] == "red" and c["id"] == g["id"]), None)
            if r is None: continue
            d = math.hypot(g["x"] - r["x"], g["y"] - r["y"]); up = g["tilt"] < .15 and r["tilt"] < .15; held = self._held(g["i"])
            if up and abs(g["z"] - r["z"] - H) < .008 and d < .05 and not held: out[g["id"]] = "stacked"
            elif self._touch(g["i"], r["i"]): out[g["id"]] = "touching"
            else: out[g["id"]] = "apart"
        return out

    def _bodies(self):
        d = self.s.d; return self.s.m.geom_bodyid[d.contact.geom[:d.ncon]] if d.ncon else np.zeros((0, 2), int)

    def _touch(self, i, j):
        a, b = (self.s.m.body(f"crate{k}").id for k in (i, j)); B = self._bodies(); return bool((((B == [a, b]).all(1)) | ((B == [b, a]).all(1))).any())

    def _held(self, i):
        if not self.s.forklift: return False
        a, b = self.s.m.body(f"crate{i}").id, self.s.m.body("carriage").id; B = self._bodies(); return bool((((B == [a, b]).all(1)) | ((B == [b, a]).all(1))).any())

    def result(self, occ=None):
        """occ: (grid, resolution, origin) as from /map, or None."""
        s = self.s; p = s.pose(); e = p; deg = math.degrees(wrap(e[2])); ev = s.world.meta.get("event", 0)
        T = None if self.t_go is None else (self.t_end or s.t) - self.t_go
        r = dict(world=s.world.name, seed=s.seed, level=s.level, event=ev, sim_time=round(s.t, 2), drive_time=None if T is None else round(T, 2), stopped=self.t_end is not None,
                 end_error=dict(x_cm=round(100 * float(e[0]), 2), y_cm=round(100 * float(e[1]), 2), deg=round(deg, 2)), distance_m=round(s.path_len, 2),
                 end_odom=[round(100 * float(s.latest[1]["x"]), 2), round(100 * float(s.latest[1]["y"]), 2), round(math.degrees(wrap(float(s.latest[1]["th"]))), 2)],
                 odom_error_cm=round(100 * float(self._odom_err()), 2), hits={k: dict(first_s=round(v[0], 2), seconds=round(v[1], 2)) for k, v in s.hits.items()},
                 cones_moved=s.cones_moved(), max_tilt_deg=round(math.degrees(s.max_tilt), 1), battery_v=round(s.v_load, 2))
        if "maze" in s.world.meta: r["maze"] = s.world.meta["maze"]
        m = map_quality(s.world, *occ) if occ is not None else None; r["map"] = m; mp = m["points"] if m else 0
        went = s.path_len > 0.5
        if ev == 1:
            a = pose_points(e[0], e[1], deg, (100, 75, 50, 25)) if went else 0; ok = went and pose_points(e[0], e[1], deg, (1, 1, 1, 1))
            r.update(path_error_max_cm=round(100 * self.off, 1), points=dict(accuracy_pose=a, map=mp, speed=next((q for t, q in SPEED if T and T <= t), 0) if ok else 0))
        elif ev == 2:
            n = 0
            for want, got in zip(self.order, self.visits):
                if want != got: break
                n += 1
            r.update(tags_wanted=self.order, tags_visited=self.visits, points=dict(return_pose=pose_points(e[0], e[1], deg, (200, 150, 100, 50)) if went else 0, map=mp, patrol=25 * n))
        elif ev == 3:
            st = self.stacks(); r.update(crates=st, points=dict(crates=sum({"stacked": 100, "touching": 50}.get(v, 0) for v in st.values())))
        if "points" in r: r["points"]["total"] = sum(r["points"].values())
        lim = s.world.meta.get("time_limit"); r["over_time"] = bool(lim and T and T > lim)
        return r

    def _odom_err(self):
        """How far /odom has drifted from the truth (odometry starts at the nominal start pose)."""
        o = self.s.latest[1]; x, y, a = self.p0; c, n = math.cos(a), math.sin(a); q = self.s.pose()
        return math.hypot(x + c * o["x"] - n * o["y"] - q[0], y + n * o["x"] + c * o["y"] - q[1])
