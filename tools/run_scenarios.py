"""Run a stack of ROS nodes against many simulated worlds and score every run by the course rules.

    python tools/run_scenarios.py event1_raceline --seeds 0-19 --level 1 -j 5
    python tools/run_scenarios.py event2_explore --worlds maze:0-9 maze1 --level 1 -j 4
    python tools/run_scenarios.py event2_explore --worlds maze:0-4 maze:hard:0-4 --maze tags=6 standing=1
Results: results/<time>_<stack>/{summary.csv, <run>/score.json, map.npz, *.log}. Runs are real time and isolated from each other
(own ROS_DOMAIN_ID, localhost). Keep -j at 5 or below on this laptop: SLAM needs its own core, or timing is no longer realistic.
"""
import argparse, csv, json, os, shlex, signal, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from queue import Queue
import yaml

SIM = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(SIM))
from mbot_sim import mazes  # noqa: E402


def spans(items):
    for x in items:
        pre, _, r = x.rpartition(":"); pre = pre + ":" if pre else ""; a, _, b = r.partition("-")
        if a.isdigit() and b.isdigit(): yield from (f"{pre}{i}" for i in range(int(a), int(b) + 1))
        else: yield x


def command(c):
    c = c.format(home=SIM.parent, sim=SIM)
    if c.startswith("sh:"): return ["bash", "-c", c[3:]]
    exe, *args = shlex.split(c); pkg, name = exe.split("/")
    for root in (SIM / "ws/install" / pkg, SIM / ".env"):
        if (root / "lib" / pkg / name).exists(): return [str(root / "lib" / pkg / name), *args]
    sys.exit(f"{exe} not found: run scripts/build_ws.sh")


def run_one(stack, world, seed, a, out, dom):
    out.mkdir(parents=True, exist_ok=True); env = {**os.environ, "ROS_DOMAIN_ID": str(dom), "OMP_NUM_THREADS": "1", "RMW_IMPLEMENTATION": "rmw_fastrtps_cpp" if stack.get("camera") else "rmw_cyclonedds_cpp"}; procs = []       # why: see env.sh
    sim = [sys.executable, "-m", "mbot_sim.ros_node", "--world", world, "--seed", str(seed), "--level", str(a.level), "--duration", str(a.duration or stack.get("duration", 120)),
           "--until-rest", str(stack.get("until_rest", 0)), "--out", str(out / "score.json"), "--save-map", str(out / "map.npz")]
    sim += (["--forklift"] if stack.get("forklift") or a.forklift else []) + (["--camera"] if stack.get("camera") else []) + (["--set", *a.set] if a.set else []) + (["--maze", *a.maze] if a.maze and mazes.is_maze(world) else [])
    start = lambda cmd, name: procs.append(subprocess.Popen(cmd, env=env, cwd=SIM, stdout=open(out / f"{name}.log", "w"), stderr=subprocess.STDOUT, start_new_session=True))
    try:
        start(sim, "sim"); t0 = time.time()
        while "mbot_sim]: world" not in (out / "sim.log").read_text():
            if procs[0].poll() is not None or time.time() - t0 > 60: raise RuntimeError("simulator did not start, see sim.log")
            time.sleep(.1)
        t0 = time.time()
        for i, r in enumerate(sorted(stack["run"], key=lambda r: r.get("delay", 0))):
            time.sleep(max(0, r.get("delay", 0) - (time.time() - t0))); start(command(r["cmd"]), f"{i}_{r['cmd'].split()[0].split('/')[-1]}")
        procs[0].wait(timeout=(a.duration or stack.get("duration", 120)) * 1.5 + 60)
        dead = [p.args[0].split("/")[-1] for p in procs[1:] if p.poll() not in (None, 0)]
        s = json.loads((out / "score.json").read_text()); s["crashed"] = dead; return s
    except Exception as e: return dict(world=world, seed=seed, error=str(e))
    finally:
        for p in procs:                               # only processes started here, by their own process group
            if p.poll() is None: os.killpg(p.pid, signal.SIGINT)
        t = time.time() + 4
        for p in procs:
            try: p.wait(max(.1, t - time.time()))
            except subprocess.TimeoutExpired: os.killpg(p.pid, signal.SIGKILL); p.wait()


def flat(d, pre=""):
    o = {}
    for k, v in d.items(): o.update(flat(v, f"{pre}{k}.") if isinstance(v, dict) and k != "hits" else {pre + k: " ".join(v) if k == "hits" else v})
    return o


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("stack"); p.add_argument("--worlds", nargs="*"); p.add_argument("--maze", nargs="*", default=[], metavar="PRESET|KEY=VALUE", help="settings for the maze: worlds, see config/mazes.yaml"); p.add_argument("--seeds", nargs="*", default=["0"])
    p.add_argument("--level", type=float, default=1.0); p.add_argument("-j", type=int, default=4); p.add_argument("--duration", type=float); p.add_argument("--forklift", action="store_true"); p.add_argument("--set", nargs="*", default=[]); p.add_argument("--name")
    a = p.parse_args(); st = yaml.safe_load((SIM / "config/stacks.yaml").read_text())
    if a.stack not in st: sys.exit(f"stacks: {', '.join(st)}")
    st = st[a.stack]; root = SIM / "results" / f"{datetime.now():%Y%m%d_%H%M%S}_{a.name or a.stack}"; jobs = [(w, int(s)) for w in spans(a.worlds or [st["world"]]) for s in spans(a.seeds)]
    try: [mazes.from_name(w, a.maze) for w, _ in jobs if mazes.is_maze(w)]             # a wrong setting should stop us here, not in every run
    except ValueError as e: sys.exit(f"error: {e}")
    doms = Queue(); [doms.put(80 + i) for i in range(a.j)]; rows = []
    def job(w, s):
        d = doms.get()
        try: r = run_one(st, w, s, a, root / f"{w.replace(':', '')}_s{s}", d)
        finally: doms.put(d)
        e = r.get("end_error", {}); print(r.get("error") or f"{w} s{s}: {r['drive_time']} s, end ({e['x_cm']:+.1f}, {e['y_cm']:+.1f}) cm {e['deg']:+.1f} deg, points {r.get('points')}, map {r['map'] and (r['map']['verdict'], r['map']['precision'], r['map']['recall'])}, hits {list(r['hits'])}"
              + (f" CRASHED {r['crashed']}" if r["crashed"] else "") + (f" BEHIND {r['behind_real_time_s']} s" if r["behind_real_time_s"] else "") + (f" STALLED {r['worst_stall_ms']} ms: do not trust this run's timing" if r.get("worst_stall_ms", 0) > 100 else ""), flush=True); return r
    with ThreadPoolExecutor(a.j) as ex: rows = list(ex.map(lambda j: job(*j), jobs))
    F = [flat(r) for r in rows]; keys = list(dict.fromkeys(k for f in F for k in f))
    with open(root / "summary.csv", "w", newline="") as f: w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(F)
    ok = [r for r in rows if "error" not in r and r["drive_time"]]
    if ok:
        import numpy as np
        T = np.array([r["drive_time"] for r in ok]); E = np.array([np.hypot(r["end_error"]["x_cm"], r["end_error"]["y_cm"]) for r in ok]); D = np.array([abs(r["end_error"]["deg"]) for r in ok]); P = [r.get("points", {}).get("total", 0) for r in ok]
        print(f"\n{len(ok)}/{len(rows)} drove | time {np.median(T):.2f} s ({T.min():.2f}-{T.max():.2f}) | end error median {np.median(E):.1f} cm, worst {E.max():.1f} | heading median {np.median(D):.1f} deg, worst {D.max():.1f} | points mean {np.mean(P):.0f} | runs with contact {sum(bool(set(r['hits']) - {'crate_fork'}) for r in ok)}")
    print(root)


if __name__ == "__main__": main()
