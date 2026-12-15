"""Same statistics on the robot's stationary scans and on simulated ones.  python tools/validate_lidar.py <bag>=<world> ..."""
import sys, warnings
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from bag_io import read_bag
from fit_lidar import stationary_groups, stats
from mbot_sim.sim import Sim
warnings.filterwarnings("ignore")


def real(p):
    b = read_bag(p, ["/scan", "/odom"]); R = np.array([m.ranges for _, m in b["/scan"]]); R[~np.isfinite(R)] = np.nan
    G = stationary_groups(b); g = max(G, key=len); return stats(R[g]), len(g)


def sim(world, n, seed=0):
    s = Sim(world, seed=seed); X = []
    while len(X) < n + 2: X += [m.data["ranges"] for m in s.advance(.05) if m.topic == "scan"]
    X = np.array(X[2:], float); X[~np.isfinite(X)] = np.nan; s.close(); return stats(X)


R, S = [], []
for a in sys.argv[1:]:
    p, w = a.rsplit("=", 1); r, n = real(p); R.append(r); S.append(sim(w, max(n, 25))); print(f"{Path(p).name}: {n} stationary scans, against world {w}")
keys = list(dict.fromkeys(k for r in R for k in r)); print(f"{'':32s}" + "".join(f"{'robot':>9s}{'sim':>8s} |" for _ in R))
for k in keys: print(f"{k:32s}" + "".join(f"{r.get(k, np.nan):9.3f}{s.get(k, np.nan):8.3f} |" for r, s in zip(R, S)))
