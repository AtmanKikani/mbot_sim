"""Robot parameters (config/robot.yaml) and domain randomisation (config/randomization.yaml)."""
import copy
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load(overrides=None):
    p = yaml.safe_load((ROOT / "config/robot.yaml").read_text())
    for k, v in (overrides or {}).items():
        set_(p, k, v)
    return p


def set_(p, dotted, v):
    *head, last = dotted.split(".")
    for h in head: p = p[h]
    if last not in p: raise KeyError(f"unknown parameter {dotted}")
    p[last] = v


def randomize(p, rng, level=1.0):
    """One plausible robot/world. level 0 = nominal, 1 = expected spread, 2 = stress test."""
    q = copy.deepcopy(p)
    if level <= 0: return q
    spec = yaml.safe_load((ROOT / "config/randomization.yaml").read_text())
    for key, s in spec.items():
        d = q; *head, last = key.split(".")
        for h in head: d = d[h]
        v = np.asarray(d[last], float)
        z = np.clip(rng.standard_normal(v.shape), -2.5, 2.5) * level
        if "rel" in s: v = v * np.maximum(1 + s["rel"] * z, 0.05)
        if "abs" in s: v = v + s["abs"] * z
        if "min" in s or "max" in s: v = np.clip(v, s.get("min", -np.inf), s.get("max", np.inf))
        d[last] = v.tolist() if v.ndim else float(v)
    return q
