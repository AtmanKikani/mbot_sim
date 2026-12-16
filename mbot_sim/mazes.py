"""Random mazes in the style of the real ones (2 ft cells, posts, thin panels) for Event 2, whose map is secret.
All settings and presets: config/mazes.yaml.

    python -m mbot_sim.mazes maze:7                        print one
    python -m mbot_sim.mazes maze:hard:0-4 tags=6 loops=2  preset, several seeds, own settings
"""
import sys
import zlib

import numpy as np
import yaml

from .params import ROOT

N4 = [(1, 0), (0, 1), (-1, 0), (0, -1)]
WHOLE = {"width", "height", "loops", "tags"}
LIMITS = dict(width=(2, 15), height=(2, 15), fill=(.3, 1), walls=(0, 1), loops=(0, 100), cell_size=(.4, 1.5), wall_height=(.2, 1), crooked=(0, .05), tags=(0, 30), tag_height=(.03, .25), tag_size=(.02, .15),
              standing=(0, 1), stand_offset=(0, .25), stand_turn=(0, 60), stand_width=(.03, .2), stand_height=(.05, .6), stand_thickness=(.002, .05), gap=(0, .5))
ARENA = dict(cell_size="maze_cell", wall_height="height", crooked="post_jitter")       # these replace values of robot.yaml


# ---------------------------------------------------------------- settings
def _range(k, v):
    """7, "3-6", [3, 6] -> (low, high)"""
    if v is None or v in ("null", "None"): return None
    try: lo, hi = (v if isinstance(v, (list, tuple)) else [float(x) for x in str(v).split("-")] * (1 if "-" in str(v) else 2)); lo, hi = float(lo), float(hi)
    except ValueError: raise ValueError(f"{k}={v}: give a number or a range like 2-4") from None
    a, b = LIMITS[k]
    if not a <= lo <= hi <= b: raise ValueError(f"{k}={v}: must lie between {a} and {b}, low end first")
    if k in WHOLE and (lo % 1 or hi % 1): raise ValueError(f"{k}={v}: whole numbers only")
    return lo, hi


def _ids(v):
    if isinstance(v, (list, tuple)): out = [int(i) for i in v]
    else: out = [i for x in str(v).split(",") for a, _, b in [x.partition("-")] for i in range(int(a), int(b or a) + 1)]
    if not out or len(set(out)) < len(out) or min(out) < 0: raise ValueError(f"tag_ids={v}: give different IDs, like 1-9 or 2,4,7")
    return out


def settings(*words, **own):
    """Defaults, then presets and key=value words in the order given, then keyword arguments."""
    f = yaml.safe_load((ROOT / "config/mazes.yaml").read_text()); s = dict(f["default"])
    for w in words:
        k, eq, v = w.partition("=")
        if eq: s[_known(k, s)] = v
        elif k in f["presets"]: s.update({_known(a, s): b for a, b in f["presets"][k].items()})
        else: raise ValueError(f"no maze preset '{k}'. Presets: {', '.join(f['presets'])}. Settings are given as key=value: {', '.join(s)}")
    s.update({_known(k, s): v for k, v in own.items()})
    return {k: _ids(v) if k == "tag_ids" else _range(k, v) for k, v in s.items()}


def _known(k, s):
    if k not in s: raise ValueError(f"no maze setting '{k}'. Settings: {', '.join(s)}")
    return k


def is_maze(name): return isinstance(name, str) and name.startswith("maze:")


def from_name(name, words=()):
    """maze:SEED or maze:PRESET:SEED, plus presets and key=value words."""
    *pre, seed = name.split(":")[1:]
    if not seed.isdigit(): raise ValueError(f"{name}: write maze:SEED or maze:PRESET:SEED")
    return generate(int(seed), *pre, *words)


# ---------------------------------------------------------------- floor plan
def edge(c, d):
    """Lattice segment between cell c and its neighbour in direction d."""
    (x, y), (dx, dy) = c, d
    return {(1, 0): (x + 1, y, x + 1, y + 1), (-1, 0): (x, y, x, y + 1), (0, 1): (x, y + 1, x + 1, y + 1), (0, -1): (x, y, x + 1, y)}[(dx, dy)]


def _inner(C): return {edge(c, d) for c in C for d in N4 if (c[0] + d[0], c[1] + d[1]) in C}
def _loops(C, walls=()): return len(_inner(C) - set(walls)) - len(C) + 1


def generate(seed, *words, **own):
    """Connected floor plan with tags, as a layout spec. Deterministic in seed and settings."""
    s = settings(*words, **own); r = np.random.default_rng([seed, 550])
    def draw(k, size=None):             # every setting has its own stream, so that changing one leaves the others alone
        q = np.random.default_rng([seed, 551, zlib.crc32(k.encode())]); lo, hi = s[k]
        return int(q.integers(int(lo), int(hi) + 1)) if k in WHOLE else q.uniform(lo, hi, size)
    def plan(k, first): return first if s[k] == _DEFAULT[k] else draw(k)       # first: from the stream that made maze:N before there were settings
    n_tags = draw("tags"); want = None if s["loops"] is None else draw("loops")
    w, h = plan("width", int(r.integers(3, 7))), plan("height", int(r.integers(3, 5))); fits = lambda w, h: w * h > n_tags and (w - 1) * (h - 1) >= (want or 0)
    if not fits(w, h):
        ok = [(a, b) for a in range(int(s["width"][0]), int(s["width"][1]) + 1) for b in range(int(s["height"][0]), int(s["height"][1]) + 1) if fits(a, b)]
        if not ok: raise ValueError(f"maze:{seed}: {n_tags} tags and {want or 0} loops do not fit; allow a larger width or height (needs more cells than tags, and (width-1) x (height-1) >= loops)")
        w, h = ok[int(np.random.default_rng([seed, 552]).integers(len(ok)))]
    fill = plan("fill", r.uniform(.7, 1.0)); cells = {(x, y) for x in range(w) for y in range(h)}; linked = lambda C, blocked=(): _reach(C, blocked) == len(C)
    for c in r.permutation(sorted(cells)):             # carve cells off the rectangle, keeping one piece
        c = tuple(int(v) for v in c)
        if len(cells) <= max(fill * w * h, n_tags + 1): break
        if sum((c[0] + a, c[1] + b) in cells for a, b in N4) < 4 and linked(cells - {c}) and (not want or _loops(cells - {c}) >= want): cells.discard(c)
    outer = {edge(c, d) for c in cells for d in N4 if (c[0] + d[0], c[1] + d[1]) not in cells}; inner = sorted(_inner(cells))
    frac = plan("walls", r.uniform(.25, .5)); walls = set(); spare = len(inner) - len(cells) + 1         # spare: walls until the last loop is closed
    for e in [inner[i] for i in r.permutation(len(inner))]:
        if len(walls) >= (frac * len(inner) if want is None else spare - want): break
        if linked(cells, walls | {e}): walls.add(e)
    starts = sorted(cells); a = starts[int(r.integers(len(starts)))]
    heads = [90 * i for i, d in enumerate(N4) if (a[0] + d[0], a[1] + d[1]) in cells and edge(a, d) not in walls]
    spec = dict(name=f"maze_{'_'.join([x for x in words if '=' not in x] + [f's{seed}'])}", event=2, time_limit=600, start=[a[0] + .5, a[1] + .5, float(np.radians(heads[int(r.integers(len(heads)))]))],
                walls=[list(map(int, e)) for e in sorted(outer | walls)], cells=[list(c) for c in sorted(cells)], notes="random maze; regenerate with the same seed and settings",
                arena={v: float(draw(k)) for k, v in ARENA.items() if s[k] is not None})
    from .params import load
    cell = spec["arena"].get("maze_cell") or load()["arena"]["maze_cell"]
    for k in range(200):                # lay the tags out again until each can be seen from a spot where the robot can turn
        spec["tags"] = _tags(spec, s, n_tags, draw, np.random.default_rng([seed, 553, k]), cell)
        if _all_visible(spec, cell): break
    else: raise ValueError(f"maze:{seed}: found no way to place {n_tags} tags so that all can be seen; use fewer tags, a larger maze or a smaller stand_turn")
    spec["maze"] = dict(seed=seed, settings=" ".join([*words, *(f"{k}={v}" for k, v in own.items())]), width=w, height=h, cells=len(cells), loops=_loops(cells, walls), inside_walls=len(walls),
                        tags=n_tags, standing=sum("stand" in t for t in spec["tags"]))
    return spec


_DEFAULT = dict(width=(3., 6.), height=(3., 4.), fill=(.7, 1.), walls=(.25, .5))


# ---------------------------------------------------------------- tags
def _tags(spec, s, n, draw, r, cell):
    """Unique tags in different cells. On a wall: facing into the cell. Standing: facing an opening, where a robot arrives."""
    cells = {tuple(c) for c in spec["cells"]}; W = {tuple(w) for w in spec["walls"]}; start = tuple(int(v) for v in np.floor(spec["start"][:2]))
    if len(s["tag_ids"]) < n: raise ValueError(f"{n} tags need at least {n} tag_ids")
    order = [tuple(int(v) for v in c) for c in r.permutation(sorted(cells - {start}))]; ids = r.choice(s["tag_ids"], n, replace=False); up = round(float(draw("standing")) * n)
    z, size, tw, th, tt, gap = (draw(k, n) for k in ("tag_height", "tag_size", "stand_width", "stand_height", "stand_thickness", "gap")); tags = []
    hung = [c for c in order if any(edge(c, d) in W for d in N4)][:n - up]; stands = set([c for c in order if c not in hung][:n - len(hung)]); order = [c for c in order if c in hung or c in stands]      # too few walls: more stand
    for i, c in enumerate(order):
        side = r.permutation(4); dirs = [N4[k] for k in side]; t = dict(id=int(ids[i]), z=float(max(z[i], size[i] * 5 / 6 + .002)), size=float(size[i]))
        if c in stands:
            d = next(d for d in dirs if edge(c, d) not in W); printed = size[i] * 10 / 6
            wide = float(max(tw[i], printed + .004))
            for _ in range(500):            # leave room to pass on one side, both along x and along y
                off, way = r.uniform(*s["stand_offset"]), r.uniform(0, 2 * np.pi); yaw = np.arctan2(d[1], d[0]) + r.choice([-1, 1]) * np.radians(r.uniform(*s["stand_turn"])); p = off * cell * np.array([np.cos(way), np.sin(way)])
                if (cell / 2 - .01 + np.abs(p) - wide / 2 * np.abs([np.sin(yaw), np.cos(yaw)]) >= gap[i]).all(): break
            else: raise ValueError(f"stand_offset and stand_width leave less than gap={gap[i]:.2f} m to pass; raise stand_offset or lower gap")
            t.update(pose=[float(c[0] + .5 + p[0] / cell), float(c[1] + .5 + p[1] / cell), float(np.degrees(yaw))],
                     stand=[wide, float(max(th[i], t["z"] + printed / 2 + .002)), float(tt[i])])
        else: d = next(d for d in dirs if edge(c, d) in W); t["pose"] = [c[0] + .5 + .48 * d[0], c[1] + .5 + .48 * d[1], float(np.degrees(np.arctan2(-d[1], -d[0])))]
        tags.append(t)
    return sorted(tags, key=lambda t: t["id"])


def _all_visible(spec, cell, room=.16, least=8):
    """Is there, for every tag, a patch of floor 25 to 45 cm in front of it where a robot can turn and look at it freely?"""
    from .layout import World
    from .score import clear
    tags = [dict(id=t["id"], x=t["pose"][0] * cell, y=t["pose"][1] * cell, yaw=np.radians(t["pose"][2]), stand=t.get("stand")) for t in spec["tags"]]
    S = np.array([np.array(w, float) * cell for w in spec["walls"]] + [np.r_[q[i], q[(i + 1) % 4]] for t in tags if t["stand"] for q in [World.board(t)] for i in range(4)]); A, D = S[:, :2], S[:, 2:] - S[:, :2]
    far, off = (g.ravel() for g in np.meshgrid(np.linspace(.25, .45, 9), np.radians(np.linspace(-35, 35, 11))))
    for t in tags:
        T = np.array([t["x"], t["y"]]); X = T + far[:, None] * np.c_[np.cos(t["yaw"] + off), np.sin(t["yaw"] + off)]; k = np.clip(((X[:, None] - A) * D).sum(2) / (D * D).sum(1), 0, 1)
        X = X[np.linalg.norm(X[:, None] - A - k[..., None] * D, axis=2).min(1) > room]
        if sum(clear(S, x, x + .97 * (T - x)) for x in X) < least: return False
    return True


def cells_of(spec):
    """Cells reachable from the start of any layout (fixed layouts do not list them)."""
    if "cells" in spec: return [tuple(c) for c in spec["cells"]]
    from .layout import unit_segments
    W = {tuple(int(round(v)) for v in (*a, *b)) for a, b in unit_segments(spec["walls"])}
    todo = [tuple(int(v) for v in np.floor(spec["start"][:2]))]; seen = set(todo)
    while todo:
        c = todo.pop()
        for d in N4:
            n = (c[0] + d[0], c[1] + d[1])
            if n not in seen and edge(c, d) not in W:
                seen.add(n); todo.append(n)
                if len(seen) > 400: raise ValueError("layout is not closed")
    return sorted(seen)


def _reach(C, blocked):
    s = next(iter(C)); seen, todo = {s}, [s]
    while todo:
        c = todo.pop()
        for d in N4:
            n = (c[0] + d[0], c[1] + d[1])
            if n in C and n not in seen and edge(c, d) not in blocked: seen.add(n); todo.append(n)
    return len(seen)


def draw_text(spec):
    """The maze as text: > ^ < v start and heading, w3 = tag 3 on a wall, s3 = tag 3 standing, ### = not part of the maze."""
    C, W = {tuple(c) for c in spec["cells"]}, {tuple(w) for w in spec["walls"]}; X, Y = (max(c[i] for c in C) + 1 for i in (0, 1)); cell = lambda p: tuple(int(v) for v in np.floor(p[:2])); out = []
    T = {cell(t["pose"]): f"{'s' if 'stand' in t else 'w'}{t['id']}".center(3) for t in spec["tags"]}; T[cell(spec["start"])] = f" {'>^<v'[round(spec['start'][2] / (np.pi / 2)) % 4]} "
    for y in range(Y, -1, -1):
        out.append("".join("+" + ("---" if (x, y, x + 1, y) in W else "   ") for x in range(X)) + "+")
        if y: out.append("".join(("|" if (x, y - 1, x, y) in W else " ") + ("###" if (x, y - 1) not in C else T.get((x, y - 1), "   ")) for x in range(X)) + ("|" if (X, y - 1, X, y) in W else " "))
    return "\n".join(out)


def summary(spec): m = spec["maze"]; return f"{m['width']}x{m['height']}, {m['cells']} cells, {m['loops']} loops, {m['tags']} tags ({m['standing']} standing)"


def main(argv):
    if not argv or argv[0] in ("-h", "--help"): print(__doc__); print((ROOT / "config/mazes.yaml").read_text()); return
    names = [a for a in argv if is_maze(a)]; words = [a for a in argv if not is_maze(a)]
    for n in names:
        pre, _, sp = n.rpartition(":"); a, _, b = sp.partition("-")
        for i in range(int(a), int(b or a) + 1): q = from_name(f"{pre}:{i}", words); print(f"\n{pre}:{i}  {summary(q)}\n{draw_text(q)}")


if __name__ == "__main__":
    try: main(sys.argv[1:])
    except ValueError as e: sys.exit(f"error: {e}")
