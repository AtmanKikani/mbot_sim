"""Event 2 patrol with perfect knowledge on random mazes: checks that every generated maze is solvable and the referee counts right.
    python tools/demo_event2.py [--level 1] [--seeds 30]"""
import argparse, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mbot_sim import mazes, skills
from mbot_sim.sim import Sim


def one(a): s = Sim(mazes.generate(a[0]), seed=a[0], level=a[1], lidar=False); r = skills.event2(s).result(); s.close(); return r


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--level", type=float, default=0.0); p.add_argument("--seeds", type=int, default=30); a = p.parse_args(); n = 0
    with ProcessPoolExecutor(8) as ex:
        for r in ex.map(one, [(i, a.level) for i in range(a.seeds)]):
            good = r["tags_visited"] == r["tags_wanted"] and "wall" not in r["hits"] and r["points"]["return_pose"] == 200; n += good
            if not good: print(f"maze:{r['seed']} level {r['level']}: wanted {r['tags_wanted']} visited {r['tags_visited']}, end {r['end_error']}, hits {r['hits']}")
    print(f"level {a.level}: {n}/{a.seeds} mazes patrolled completely, no contact, back within 3 cm")
