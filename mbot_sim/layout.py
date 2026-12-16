"""Arenas. Layout files use cell units (1 = 2 ft) on the post lattice, x right, y up. World frame = start pose frame, in
metres, so ground truth, /odom after a reset, and the SLAM map all share one origin."""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

DIR = Path(__file__).resolve().parents[1] / "layouts"


def names(): return sorted(p.stem for p in DIR.glob("*.yaml"))


def rot(a): return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def unit_segments(walls):
    """Split walls into one-cell panels between lattice posts; drop duplicates."""
    out = set()
    for x0, y0, x1, y1 in walls:
        n = int(round(max(abs(x1 - x0), abs(y1 - y0)))) or 1
        P = [(round(x0 + (x1 - x0) * i / n, 4), round(y0 + (y1 - y0) * i / n, 4)) for i in range(n + 1)]
        out |= {tuple(sorted(s)) for s in zip(P[:-1], P[1:])}
    return sorted(out)


def snap(xy, yaw, panels, wall, reach=0.12):
    """Put a tag flat on the nearest (crooked) wall panel, on the side it faces; leave it free-standing if none is near."""
    d = panels[:, 2:] - panels[:, :2]; u = d / np.linalg.norm(d, axis=1)[:, None]; r = xy - panels[:, :2]
    along = np.einsum("ij,ij->i", r, u); nrm = np.c_[-u[:, 1], u[:, 0]]; f = np.array([np.cos(yaw), np.sin(yaw)])
    off = np.abs(np.einsum("ij,ij->i", r, nrm)) + 10 * ((along < 0) | (along > np.linalg.norm(d, axis=1)) | (np.abs(nrm @ f) < 0.7))
    i = int(np.argmin(off))
    if off[i] > reach: return xy, yaw
    m = nrm[i] * np.sign(nrm[i] @ f)
    return panels[i, :2] + along[i] * u[i] + m * (wall / 2 + 0.001), float(np.arctan2(m[1], m[0]))


@dataclass
class World:
    name: str
    posts: np.ndarray                   # (n, 3) x, y, yaw [m]
    panels: np.ndarray                  # (n, 4) x0 y0 x1 y1 [m]
    start: np.ndarray                   # where the robot really starts (map origin +- placement error, or Level 3 anywhere)
    cones: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    tags: list = field(default_factory=list)        # {id, x, y, z, yaw, size, stand}: yaw = outward normal; stand = None or (width, height, thickness) of its own board
    crates: list = field(default_factory=list)      # {id, color, x, y, yaw}: forks enter along +-yaw
    path: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    meta: dict = field(default_factory=dict)
    arena: dict = field(default_factory=dict)

    def segments(self, all=False):
        """Outline of everything tall enough for the lidar, as (n, 4) segments. all: tag boards below the lidar as well."""
        S, h = [], self.arena["post"] / 2
        for x, y, a in self.posts:
            c = (rot(a) @ (np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * h).T).T + (x, y)
            S += [np.r_[c[i], c[(i + 1) % 4]] for i in range(4)]
        for x0, y0, x1, y1 in self.panels:
            d = np.array([x1 - x0, y1 - y0]); n = np.array([-d[1], d[0]]) / np.linalg.norm(d) * self.arena["wall"] / 2
            S += [np.r_[x0 + s * n[0], y0 + s * n[1], x1 + s * n[0], y1 + s * n[1]] for s in (1, -1)]
        for t in self.tags:
            if t.get("stand") and (all or t["stand"][1] > self.arena.get("lidar_height", 0)):
                c = self.board(t); S += [np.r_[c[i], c[(i + 1) % 4]] for i in range(4)]
        return np.array(S)

    @staticmethod
    def board(t):
        """Corners of a standing tag's board; the tag is on its front."""
        w, _, d = t["stand"]; return (rot(t["yaw"]) @ np.array([[0, w / 2], [-d, w / 2], [-d, -w / 2], [0, -w / 2]]).T).T + (t["x"], t["y"])


def load_spec(name):
    if isinstance(name, dict): return name
    if str(name).startswith("maze:"): from .mazes import from_name; return from_name(str(name))
    p = Path(name)
    return yaml.safe_load((p if p.suffix == ".yaml" else DIR / f"{name}.yaml").read_text())


def build(spec, arena, rng=None, level=0.0, start=None):
    """Turn a layout into a world in metres. level > 0: crooked walls, misplaced cones, tags, crates and robot."""
    spec = load_spec(spec); rng = rng or np.random.default_rng(0); c = arena["maze_cell" if spec.get("event") == 2 else "cell"]
    s0 = np.array(spec["start"], float); R = rot(-s0[2])
    tf = lambda xy: (R @ ((np.asarray(xy, float).reshape(-1, 2) - s0[:2]) * c).T).T
    n = lambda sd, size=None: level * sd * np.clip(rng.standard_normal(size), -2.5, 2.5)
    seg = unit_segments(spec["walls"]); lat = sorted({p for s in seg for p in s})
    pos = {p: tf(p)[0] + n(arena["post_jitter"], 2) for p in lat}
    posts = np.array([[*pos[p], -s0[2] + n(np.radians(2.5))] for p in lat])
    panels = np.array([[*pos[a], *pos[b]] for a, b in seg])
    cones = tf(spec["cones"]) if spec.get("cones") else np.zeros((0, 2))
    if len(cones): cones = cones + n(0.008, cones.shape)
    crates = []
    for k in spec.get("crates", []):
        xy = tf(k["pose"][:2])[0] + n(0.01, 2)
        crates.append(dict(id=k["id"], color=k["color"], x=xy[0], y=xy[1], yaw=np.radians(k["pose"][2]) - s0[2] + n(np.radians(3))))
    if spec.get("shuffle_ids") and level > 0:           # which pair sits where is not announced
        for col in ("red", "green"):
            g = [k for k in crates if k["color"] == col]; ids = [k["id"] for k in g]; rng.shuffle(ids)
            for k, i in zip(g, ids): k["id"] = int(i)
    tags = []
    for t in spec.get("tags", []):
        a = np.radians(t["pose"][2]) - s0[2]; xy = tf(t["pose"][:2])[0]
        if t.get("stand"): xy, a = xy + n(0.01, 2), a + n(np.radians(3))        # put down by hand
        else: xy, a = snap(xy, a, panels, arena["wall"])
        tags.append(dict(id=t["id"], x=xy[0], y=xy[1], z=t.get("z", arena["tag_height"]) + (0 if t.get("stand") else n(0.005)), yaw=a, size=t.get("size", 0.054), stand=t.get("stand")))
    if start is None: st = np.r_[n(0.005, 2), n(np.radians(0.5))]      # hand placement error
    else: st = np.r_[tf(start[:2])[0], start[2] - s0[2]]
    return World(spec["name"], posts, panels, st, cones, tags, crates, tf(spec["path"]) if spec.get("path") else np.zeros((0, 2)),
                 {k: spec[k] for k in ("event", "time_limit", "notes", "cells", "maze") if k in spec}, dict(arena))


def truth_grid(world, res=0.02, pad=0.3):
    """(occupied, free-and-reachable, origin) at res; the map a perfect mapper would draw."""
    from scipy import ndimage
    S = world.segments(); lo = S.reshape(-1, 2).min(0) - pad; hi = S.reshape(-1, 2).max(0) + pad
    w, h = np.ceil((hi - lo) / res).astype(int); occ = np.zeros((h, w), bool)
    for x0, y0, x1, y1 in S:
        k = int(np.hypot(x1 - x0, y1 - y0) / res * 3) + 2; t = np.linspace(0, 1, k)
        occ[((y0 + t * (y1 - y0) - lo[1]) / res).astype(int), ((x0 + t * (x1 - x0) - lo[0]) / res).astype(int)] = True
    lab, _ = ndimage.label(~occ); i = ((np.zeros(2) - lo) / res).astype(int)
    return occ, lab == lab[i[1], i[0]], lo
