"""Is the lidar's scale right? Range change to the wall ahead/behind against wheel travel, between two scans of one straight
taken at equal speed (so every timing offset cancels).   python tools/fit_lidar_scale.py <bag> ..."""
import sys
import numpy as np
from bag_io import read_bag
from fit_lidar import yaw
WHEEL = 1.0066          # true / odometry distance, two taped 2 m straights of 2026-12-13
for p in sys.argv[1:]:
    b = read_bag(p, ["/scan", "/odom"]); st = lambda m: m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
    o = np.array([[st(m), m.pose.pose.position.x, m.pose.pose.position.y, yaw(m.pose.pose.orientation), m.twist.twist.linear.x] for _, m in b["/odom"]]); o[:, 3] = np.unwrap(o[:, 3])
    T = np.array([st(m) for _, m in b["/scan"]]); R = np.array([m.ranges for _, m in b["/scan"]]); R[~np.isfinite(R)] = np.nan
    P = np.array([np.interp(T, o[:, 0], o[:, k]) for k in (1, 2, 3, 4)]).T; n = R.shape[1]; bear = np.angle(np.exp(1j * (-np.pi + np.arange(n) * 2 * np.pi / (n - 1) + 3.14159))); out = []
    def dist(k, off, th):                                     # perpendicular distance to the wall along the direction of travel
        e = np.angle(np.exp(1j * (bear + P[k, 2] - th - off))); u = np.abs(e) < .12; x, y = R[k, u] * np.cos(e[u]), R[k, u] * np.sin(e[u]); g = np.isfinite(x)
        if g.sum() < 12: return np.nan, np.nan
        w = g & (np.abs(x - np.median(x[g])) < .025)
        if w.sum() < .8 * g.sum() or w.sum() < 12: return np.nan, np.nan
        s, c = np.polyfit(y[w], x[w], 1); return c, s
    i = 0
    while i < len(T) - 3:
        best = None
        for j in range(i + 2, min(i + 60, len(T))):
            w = (o[:, 0] >= T[i]) & (o[:, 0] <= T[j])
            if w.sum() < 2: continue
            if np.ptp(o[w, 3]) > .06 or o[w, 4].min() < .08: break
            if abs(P[j, 3] - P[i, 3]) < .015: best = j
        if best and (L := np.hypot(*(P[best, :2] - P[i, :2]))) > .2:
            d = P[best, :2] - P[i, :2]; th = np.arctan2(d[1], d[0])
            for side, off, sg in (("ahead", 0, 1), ("behind", np.pi, -1)):
                (x0, s0), (x1, s1) = dist(i, off, th), dist(best, off, th)
                if np.isfinite(x0 + x1) and abs(s0 - s1) < .08: out.append((sg * (x0 - x1) / (L * WHEEL), L, side, x0, x1))
            i = best
        else: i += 1
    r = np.array([x for x in out if abs(x[0] - 1) < .15], dtype=object); print(p, f"{len(out)} legs, {len(out)-len(r)} rejected (different wall)"); [print(f"   {s:6s} travel {L:.3f} m, lidar/true {q:.4f} (range {x:.2f} -> {y:.2f} m)") for q, L, s, x, y in r[:14]]
    if len(r): q = r[:, 0].astype(float); w = r[:, 1].astype(float); print(f"   lidar / true: travel-weighted {np.average(q, weights=w):.4f}, median {np.median(q):.4f}, standard error {q.std()/np.sqrt(len(q)):.4f}")
