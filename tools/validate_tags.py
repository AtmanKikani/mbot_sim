"""AprilTag accuracy through the whole camera chain: render -> lens -> blur -> noise -> rectify -> apriltag -> PnP, against truth.
    python tools/validate_tags.py [--level 1]     prints the table; numbers are the simulator's, the real camera is not calibrated yet"""
import argparse, math, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mbot_sim import apriltags
from mbot_sim.sim import Sim, wrap

OPT = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0.0]])        # optical axes in base axes


def look(dist, ang=0.0, side=0.0, level=0.0, seed=0, fork=False, lift=None, w=0.0, frames=6):
    """[(id, forward, left, yaw of the tag face)] errors of every detection of a crate `dist` m ahead of the camera, turned `ang` deg."""
    s = Sim(dict(name="tagtest", event=0, start=[5, 5, 0.0], walls=[[0, 0, 10, 0], [10, 0, 10, 10], [10, 10, 0, 10], [0, 10, 0, 0]], crates=[dict(id=1, color="red", pose=[5 + (dist + .0575 + .05) / .6096, 5 + side / .6096, ang])]),
            seed=seed, level=level, forklift=fork, camera=True, lidar=False); s.lift(lift or 0.0); out, n = [], 0; s.advance(.5 if lift is None else 4.0)
    while n < frames:
        s.cmd_vel(0, w); x = s.advance(.02)
        for m in x:
            if m.topic != "image": continue
            n += 1; g = cv2.undistort(cv2.cvtColor(m.data, cv2.COLOR_RGB2GRAY), s.cam.K, s.cam.D)
            for i, R, t, c in apriltags.detect(g, s.cam.K, 0.054):
                p = OPT @ t + np.array(s.nominal["camera"]["pos"]); nrm = OPT @ R[:, 2]; k = s.crates()[0]; q = s.pose()
                dx, dy = k["x"] - q[0], k["y"] - q[1]; co, si = math.cos(q[2]), math.sin(q[2]); cx, cy, rel = co * dx + si * dy, -si * dx + co * dy, wrap(k["yaw"] - q[2])
                face = min((wrap(rel + j * math.pi / 2) for j in range(4)), key=lambda a: abs(wrap(a - math.atan2(nrm[1], nrm[0])))); out.append((i, p[0] - (cx - .05 * math.cos(face)), p[1] - (cy - .05 * math.sin(face)), math.degrees(wrap(math.atan2(nrm[1], nrm[0]) - face)), j_of(rel, face)))
    s.close(); return out, n


def j_of(rel, face): return round(wrap(face - rel) / (math.pi / 2)) % 4


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("--level", type=float, default=0.0); a = p.parse_args(); seeds = range(6) if a.level else [0]
    print(f"level {a.level}\n{'distance':>9s} {'angle':>6s} | tags per frame | (ID, face) | forward error mean +- sd (mm) | sideways (mm) | yaw (deg)")
    for d in (.10, .15, .25, .4, .6, .9, 1.2, 1.6):
        for ang in (0, 30, 55):
            E, n = [], 0
            for s in seeds: e, k = look(d, ang, level=a.level, seed=s); E += e; n += k
            if not E: print(f"{d:7.2f} m {ang:4d}   | none"); continue
            ids = sorted({(x[0], x[4]) for x in E}); e = np.array([x[1:4] for x in E]); print(f"{d:7.2f} m {ang:4d}   | {len(E)/n:4.2f} | {ids} | {1e3*e[:,0].mean():+6.1f} +- {1e3*e[:,0].std():4.1f} | {1e3*e[:,1].mean():+6.1f} +- {1e3*e[:,1].std():4.1f} | {e[:,2].mean():+5.1f} +- {e[:,2].std():4.1f}")
