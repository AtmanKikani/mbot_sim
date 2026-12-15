"""Random mazes in the style of the real ones (2 ft cells, posts, thin panels) for Event 2, whose map is secret."""
import numpy as np

N4 = [(1, 0), (0, 1), (-1, 0), (0, -1)]


def edge(c, d):
    """Lattice segment between cell c and its neighbour in direction d."""
    (x, y), (dx, dy) = c, d
    return {(1, 0): (x + 1, y, x + 1, y + 1), (-1, 0): (x, y, x, y + 1), (0, 1): (x, y + 1, x + 1, y + 1), (0, -1): (x, y, x + 1, y)}[(dx, dy)]


def generate(seed, w=None, h=None, fill=None, wall_frac=None, n_tags=4, tag_ids=None):
    """Connected floor plan with loops. Deterministic in seed. Returns a layout spec."""
    r = np.random.default_rng([seed, 550])
    w = w or int(r.integers(3, 7)); h = h or int(r.integers(3, 5)); fill = fill or r.uniform(.7, 1.0)
    cells = {(x, y) for x in range(w) for y in range(h)}
    linked = lambda C, blocked=(): _reach(C, blocked) == len(C)
    for c in r.permutation(sorted(cells)):             # carve cells off the rectangle, keeping one piece
        c = tuple(int(v) for v in c)
        if len(cells) <= fill * w * h: break
        if sum((c[0] + a, c[1] + b) in cells for a, b in N4) < 4 and linked(cells - {c}): cells.discard(c)
    outer = {edge(c, d) for c in cells for d in N4 if (c[0] + d[0], c[1] + d[1]) not in cells}
    inner = sorted({edge(c, d) for c in cells for d in N4 if (c[0] + d[0], c[1] + d[1]) in cells})
    frac = wall_frac if wall_frac is not None else r.uniform(.25, .5); walls = set()
    for e in [inner[i] for i in r.permutation(len(inner))]:
        if len(walls) >= frac * len(inner): break
        if linked(cells, walls | {e}): walls.add(e)
    starts = sorted(cells); s = starts[int(r.integers(len(starts)))]
    heads = [90 * i for i, d in enumerate(N4) if (s[0] + d[0], s[1] + d[1]) in cells and edge(s, d) not in walls]
    spec = dict(name=f"maze_s{seed}", event=2, time_limit=600, start=[s[0] + .5, s[1] + .5, float(np.radians(heads[int(r.integers(len(heads)))]))],
                walls=[list(map(int, e)) for e in sorted(outer | walls)], cells=[list(c) for c in sorted(cells)],
                notes="random maze; regenerate with the same seed")
    return add_tags(spec, r, n_tags, tag_ids)


def add_tags(spec, r, n_tags=4, ids=None):
    """Hang unique tags on walls in different cells, facing into the cell."""
    cells = {tuple(c) for c in spec["cells"]}; W = {tuple(w) for w in spec["walls"]}; s = tuple(int(v) for v in np.floor(spec["start"][:2]))
    spots = [(c, d) for c in sorted(cells - {s}) for d in N4 if edge(c, d) in W]
    ids = sorted(ids or (int(i) for i in r.choice(np.arange(1, 10), n_tags, replace=False))); used, tags = set(), []
    for k in r.permutation(len(spots)):
        c, d = spots[k]
        if c in used or len(tags) == n_tags: continue
        used.add(c); tags.append(dict(id=0, pose=[c[0] + .5 + .48 * d[0], c[1] + .5 + .48 * d[1], float(np.degrees(np.arctan2(-d[1], -d[0])))]))
    for t, i in zip(tags, r.permutation(ids)): t["id"] = int(i)
    return {**spec, "tags": tags}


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
