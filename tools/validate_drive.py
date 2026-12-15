"""Sim against robot, drive side: feed the /cmd_vel logged in real runs to the full simulator and compare what the robot
reported (/motor_vel, /odom) with what the simulated robot reports. Nothing is fitted here."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bag_io import read_bag
from mbot_sim.firmware import HOME
from mbot_sim.sim import Sim

yaw = lambda q: 2 * np.arctan2(q.z, q.w)


def replay(bag, seeds=1, level=0.0):
    b = read_bag(bag, ["/cmd_vel", "/motor_vel", "/odom", "/battery_adc"])
    c = np.array([[t, m.linear.x, m.angular.z] for t, m in b["/cmd_vel"]]); mv = np.where(np.abs(c[:, 1:]).max(1) > .01)[0]
    t0, t1 = c[mv[0], 0] - 1.0, c[mv[-1], 0] + 0.8; c[:, 0] -= t0
    w = np.array([[t - t0, *m.velocity[:2]] for t, m in b["/motor_vel"]]); o = np.array([[t - t0, m.pose.pose.position.x, m.pose.pose.position.y, yaw(m.pose.pose.orientation)] for t, m in b["/odom"]])
    v = np.array([[t - t0, m.volts[3]] for t, m in b["/battery_adc"]]); T = t1 - t0; idle = np.median(v[(v[:, 0] < 1) & (v[:, 0] > -8), 1])
    res = []
    for s in range(seeds):
        sim = Sim(dict(name="open", start=[10, 10, 0], walls=[[0, 0, 20, 0], [20, 0, 20, 20], [20, 20, 0, 20], [0, 20, 0, 0]]), seed=s, level=level, lidar=False, overrides={"battery.idle": float(idle)})
        i = np.searchsorted(c[:, 0], 0); W, O = [], []
        while sim.t < T:
            while i < len(c) and c[i, 0] <= sim.t: sim.cmd_vel(*c[i, 1:]); i += 1
            for m in sim.advance(0.005):
                if m.topic == "motor_vel": W.append([m.t, *m.data["wheel"]])
                if m.topic == "odom": O.append([m.t, m.data["x"], m.data["y"], m.data["th"]])
        W, O = np.array(W), np.array(O); res.append((W, O))
    k = (w[:, 0] > .2) & (w[:, 0] < T - .2); r = .04172
    e = np.array([np.interp(w[k, 0], W[:, 0], W[:, j]) - w[k, j] for j in (1, 2)]) * r
    j0, j1 = np.searchsorted(o[:, 0], [0.2, T - .05]); o0 = o[j0]
    def rel(p, p0): d = p[..., 1:3] - p0[1:3]; q = -p0[3]; return np.c_[d[..., 0] * np.cos(q) - d[..., 1] * np.sin(q), d[..., 0] * np.sin(q) + d[..., 1] * np.cos(q), np.unwrap(p[..., 3]) - p0[3]]
    R, Sx = rel(o[j0:j1], o0), rel(O, O[0]); tR = o[j0:j1, 0]; S = np.c_[[np.interp(tR, O[:, 0], Sx[:, q]) for q in range(3)]].T
    up = lambda t, x: t[np.argmax(x > .5 / r)]; spd = lambda a: np.abs(a[:, 1:3]).max(1)
    print(f"{Path(bag).name}: battery {idle:.2f} V idle, {T-1.8:.1f} s of driving, path {np.hypot(*np.diff(R[:, :2], axis=0).T).sum():.2f} m (sim {np.hypot(*np.diff(S[:, :2], axis=0).T).sum():.2f})")
    print(f"  wheel speed error: rms {100*np.sqrt((e**2).mean()):.2f} cm/s (L {100*np.sqrt((e[0]**2).mean()):.2f}, R {100*np.sqrt((e[1]**2).mean()):.2f}), mean {100*e.mean(1)[0]:+.2f}, {100*(-e.mean(1)[1]):+.2f}")
    print(f"  fastest wheel reaches 0.5 m/s at: robot {up(w[k,0], spd(w[k]))-1:.2f} s, sim {up(W[:,0], spd(W))-1:.2f} s after the first command")
    print(f"  open-loop pose gap: at 2 s {100*np.hypot(*(R-S)[np.searchsorted(tR,3),:2]):.1f} cm; end {100*np.hypot(*(R-S)[-1,:2]):.1f} cm, heading robot {np.degrees(R[-1,2]):.1f} sim {np.degrees(S[-1,2]):.1f} deg")
    return dict(real=(w, o), sim=res, rel=(tR, R, S), rms=float(np.sqrt((e ** 2).mean())))


if __name__ == "__main__":
    L = HOME / "mbot_ros_labs/Competition/rpp_runs"; out = [replay(L / f"raceline_{i}") for i in (2, 3)]
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    f, ax = plt.subplots(2, 2, figsize=(15, 8), width_ratios=[2, 1])
    for a, d, n in zip(ax, out, ("raceline_2 (11.0 s)", "raceline_3 (9.99 s)")):
        w, W = d["real"][0], d["sim"][0][0]; k = (w[:, 0] > 0) & (w[:, 0] < W[-1, 0])
        for j, (c, s) in enumerate((("tab:blue", 1), ("tab:red", -1))):
            a[0].plot(w[k, 0], s * w[k, 1 + j] * .04172, c=c, lw=2.5, alpha=.4, label=f"robot {'LR'[j]}"); a[0].plot(W[:, 0], s * W[:, 1 + j] * .04172, c=c, lw=.9, label=f"sim {'LR'[j]}")
        a[0].set(title=f"{n}: same /cmd_vel, wheel speeds", xlabel="s", ylabel="m/s"); a[0].legend(ncol=4, fontsize=8)
        a[1].plot(*d["rel"][1][:, :2].T, "k", lw=2.5, alpha=.4, label="robot /odom"); a[1].plot(*d["rel"][2][:, :2].T, "g", lw=1, label="sim /odom, open loop"); a[1].set_aspect("equal"); a[1].legend(fontsize=8)
    f.tight_layout(); p = Path(__file__).resolve().parents[1] / "docs/validation_drive.png"; f.savefig(p, dpi=80); print("plot:", p)
