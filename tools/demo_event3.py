"""Event 3 with perfect knowledge: shows the layout and the forklift physics allow 400 points.   python tools/demo_event3.py [--level 1] [--seeds 4]"""
import argparse, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mbot_sim import skills
from mbot_sim.sim import Sim


def one(a):
    s = Sim("event3", seed=a[0], level=a[1], forklift=True, lidar=False); L = []; r = skills.event3(s, log=L.append).result(); s.close(); return r, L


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--level", type=float, default=0.0); p.add_argument("--seeds", type=int, default=1); a = p.parse_args()
    with ProcessPoolExecutor(6) as ex:
        for r, L in ex.map(one, [(i, a.level) for i in range(a.seeds)]): print(f"seed {r['seed']} level {r['level']}: {r['points']['crates']} points in {r['drive_time']} s, {r['crates']}, hits {r['hits']}, tilt {r['max_tilt_deg']}"); (a.seeds < 3) and print("\n".join(L))
