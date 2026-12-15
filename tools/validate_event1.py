"""Replays the team's six real Event 1 runs with the same binaries, parameters and battery voltage, and compares.
    python tools/validate_event1.py [-n 5]
Voltage is the only thing set per run, from that run's own log. The motor model was FITTED on raceline_2 and raceline_3, so the
last two rows are a consistency check; the first four rows are the actual test. Level 0: repeats differ by noise and timing only."""
import argparse, re, sys, types
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from queue import Queue
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_scenarios import SIM, run_one

R = "{home}/mbot_ros_labs/Competition/racelines/"
PP = "mbot_nav/controller_node --ros-args -p controller:=pure_pursuit -p mode:="; RL = "mbot_nav/controller_node --ros-args -p controller:=raceline"; FAST = " -p race_margin:=0.95 -p race_accel:=2.5 -p race_decel:=2.0 -p race_end_heading_tolerance:=0.17"
# name, idle V, controller, publisher, real time s, real end by odometry (x cm, y cm, deg), used in the fit
RUNS = [("precise 13-12", 9.69, PP + "precise", "ev1", 44.5, (.1, -.5, 0.0), False),
        ("race 0.5 m/s 13-12", 9.67, PP + "race -p max_linear_vel:=0.5 -p goal_threshold:=0.03 -p heading_threshold:=0.05", "ev1", 15.9, (0.0, 3.1, -2.96), False),
        ("race full 13-12", 9.57, PP + "race", "ev1", 15.4, (.1, .3, -1.30), False),
        ("raceline 60 % 15-12", 10.85, RL + " -p race_speed_scale:=0.6", R + "old_finish_20261215/event1_8cm.csv", 16.98, (1.1, 11.1, None), False),
        ("raceline 8 cm 15-12", 10.75, RL, R + "old_10cm_cones/event1_8cm.csv", 11.01, (-.4, 4.5, -9.3), True),
        ("raceline fast 15-12", 10.64, RL + FAST, R + "event1_cone7_gap5.csv", 9.99, (.7, 4.2, -14.0), True)]


def stamp(log, pat): m = re.search(r"\[(\d+\.\d+)\][^\n]*" + pat, log); return float(m[1]) if m else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("-n", type=int, default=5); p.add_argument("-j", type=int, default=5); p.add_argument("--only", type=int, nargs="*")
    a = p.parse_args(); root = SIM / "results" / f"{datetime.now():%Y%m%d_%H%M%S}_validate_event1"; doms = Queue(); [doms.put(80 + i) for i in range(a.j)]
    def one(k, i):
        name, V, c, pub, *_ = RUNS[k]; pub = "mbot_nav/event1_publisher" if pub == "ev1" else f"mbot_nav/raceline_publisher --ros-args -p file:={pub}"
        st = dict(until_rest=2.5, duration=70, run=[dict(cmd=c), dict(cmd=pub, delay=3)]); A = types.SimpleNamespace(level=0.0, duration=None, forklift=False, set=[f"battery.idle={V}"]); d = doms.get(); out = root / f"{k}_{i}"
        try: s = run_one(st, "event1", i, A, out, d)
        finally: doms.put(d)
        log = (out / "0_controller_node.log").read_text(); m = re.search(r"Raceline done: ([\d.]+) s", log); t = float(m[1]) if m else None
        if t is None and (b := stamp(log, "Plan complete")): t = b - stamp(log, "Received")
        return t, s
    with ThreadPoolExecutor(a.j) as ex: F = {(k, i): ex.submit(one, k, i) for k in (a.only or range(len(RUNS))) for i in range(a.n)}
    print(f"{'run':21s} {'fit?':4s} | {'real s':>6s} | {'sim s (min-max)':>20s} | {'diff':>6s} | real end, odometry (cm, cm, deg) | sim end, odometry -> truth")
    for k in (a.only or range(len(RUNS))):
        name, V, c, pub, T, E, fit = RUNS[k]; got = [F[k, i].result() for i in range(a.n)]; ok = [(t, s) for t, s in got if t and "error" not in s]
        if not ok: print(f"{name:21s} no finished run: {got[0][1].get('error', 'see ' + str(root))}"); continue
        t = np.array([x[0] for x in ok]); e = np.median([[s["end_error"][q] for q in ("x_cm", "y_cm", "deg")] for _, s in ok], 0); o = np.median([s["end_odom"] for _, s in ok], 0)
        print(f"{name:21s} {'yes' if fit else 'no':4s} | {T:6.2f} | {t.mean():6.2f} ({t.min():.2f}-{t.max():.2f}) | {100*(t.mean()/T-1):+5.1f}% | {E[0]:+5.1f} {E[1]:+5.1f} {'  n/a' if E[2] is None else f'{E[2]:+5.1f}'} {'':15s} | {o[0]:+5.1f} {o[1]:+5.1f} {o[2]:+5.1f} -> {e[0]:+5.1f} {e[1]:+5.1f} {e[2]:+5.1f}  ({len(ok)}/{a.n} finished)")
    print(root)


if __name__ == "__main__": main()
