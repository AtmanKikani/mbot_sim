"""Fit the lidar model (noise, dropouts, quantisation, timing) to stationary stretches of the recorded bags.
Usage: python tools/fit_lidar.py <bag> [<bag> ...]"""
import sys
import numpy as np
from bag_io import read_bag


def yaw(q): return 2 * np.arctan2(q.z, q.w)


def stationary_groups(b, min_n=12):
    """Indices of consecutive scans during which odometry did not move."""
    o = np.array([[t, m.pose.pose.position.x, m.pose.pose.position.y, yaw(m.pose.pose.orientation)] for t, m in b["/odom"]])
    ts = np.array([t for t, _ in b["/scan"]]); groups, cur = [], []
    for i, t in enumerate(ts):
        w = o[(o[:, 0] > t - 0.35) & (o[:, 0] < t + 0.05)]
        ok = len(w) > 2 and np.ptp(w[:, 1]) < 5e-4 and np.ptp(w[:, 2]) < 5e-4 and np.ptp(np.unwrap(w[:, 3])) < 1e-3
        if ok: cur.append(i)
        else:
            if len(cur) >= min_n: groups.append(cur)
            cur = []
    if len(cur) >= min_n: groups.append(cur)
    return groups


def stats(X):
    """Statistics of N scans [N x rays] taken standing still. Returns {name: value}, the same code for robot and simulator."""
    n = np.isfinite(X).sum(0); med = np.nanmedian(X, 0); sd = np.nanstd(X, 0); drop = 1 - n / len(X); a = np.linspace(-np.pi, np.pi, X.shape[1]); P = np.c_[med * np.cos(a), med * np.sin(a)]
    d = np.roll(P, -4, 0) - np.roll(P, 4, 0); u = P / np.linalg.norm(P, axis=1)[:, None]; c = np.abs(d[:, 0] * u[:, 1] - d[:, 1] * u[:, 0]) / np.linalg.norm(d, axis=1); inc = np.degrees(np.arccos(np.clip(c, 0, 1))); out = {}
    for lo, hi in [(.15, .3), (.3, .5), (.5, .75), (.75, 1), (1, 1.5), (1.5, 2)]:
        k = (med >= lo) & (med < hi) & (inc < 75) & (drop < .5)
        if k.sum() > 20: out[f"std {lo}-{hi} m [mm]"] = 1e3 * np.nanmedian(sd[k])
    for lo, hi in [(0, 40), (40, 70), (70, 90)]:
        k = (inc >= lo) & (inc < hi) & np.isfinite(med)
        if k.sum() > 20: out[f"std incidence {lo}-{hi} [mm]"] = 1e3 * np.nanmedian(sd[k]); out[f"dropout incidence {lo}-{hi}"] = drop[k].mean()
    e = X - med; e[np.abs(e) > .03] = np.nan; same = np.where(np.isfinite(X[:, 1:]) & np.isfinite(X[:, :-1]), X[:, 1:] == X[:, :-1], np.nan)
    edge = np.zeros(X.shape[1], bool)
    for k in range(1, 5): j = np.abs(med - np.roll(med, k)) > .03; edge |= j | np.roll(j, -k)
    O = np.nanmean(np.abs(X - med) > .03, 0); miss = np.isnan(X); out.update({"rays dropping > 30 %": np.mean(drop > .3), "median ray dropout": np.median(drop), "P(missing | neighbour missing)": (miss[:, 1:] & miss[:, :-1]).sum() / max(miss[:, :-1].sum(), 1),
                "dropout on edges": drop[edge].mean(), "outliers on edges": O[edge].mean(), "outliers elsewhere": O[~edge].mean()})
    out.update({"dropout overall": drop.mean(), "rays always missing": np.mean(drop == 1), "neighbour exactly equal": np.nanmean(same), "noise autocorr lag 1": np.nanmean(e[:, 1:] * e[:, :-1]) / np.nanmean(e * e),
                "noise autocorr lag 3": np.nanmean(e[:, 3:] * e[:, :-3]) / np.nanmean(e * e), "shared offset per scan [mm]": 1e3 * np.nanstd(np.nanmean(e, 1)), "outliers > 3 cm": np.nanmean(np.abs(X - med) > .03)})
    return out


def main(paths):
    for p in paths:
        b = read_bag(p, ["/scan", "/odom"]); S = [m for _, m in b["/scan"]]
        R = np.array([m.ranges for m in S]); R[~np.isfinite(R)] = np.nan
        G = stationary_groups(b)
        print(f"\n## {p}\nscans {len(S)}, stationary groups {[len(g) for g in G]}")
        if not G: continue
        sd, med, drop, inc = [], [], [], []
        for g in G:
            X = R[g]; n = np.isfinite(X).sum(0); m = np.nanmedian(X, 0)
            mad = 1.4826 * np.nanmedian(np.abs(X - m), 0); s = np.nanstd(X, 0)
            # local incidence angle from neighbouring medians
            a = np.linspace(-np.pi, np.pi, X.shape[1]); P = np.c_[m * np.cos(a), m * np.sin(a)]
            d = np.roll(P, -4, 0) - np.roll(P, 4, 0); u = P / np.linalg.norm(P, axis=1)[:, None]
            c = np.abs(d[:, 0] * u[:, 1] - d[:, 1] * u[:, 0]) / np.linalg.norm(d, axis=1)     # cos(incidence)
            sd.append(np.c_[s, mad]); med.append(m); drop.append(1 - n / len(g)); inc.append(np.degrees(np.arccos(np.clip(c, 0, 1))))
        sd, med, drop, inc = map(np.concatenate, (sd, med, drop, inc))
        smooth = inc < 75
        print("range bin | rays | std median | MAD-sigma median | std p90 | dropout mean")
        for lo, hi in [(.15, .3), (.3, .5), (.5, .75), (.75, 1), (1, 1.25), (1.25, 1.5), (1.5, 2), (2, 3)]:
            k = (med >= lo) & (med < hi) & smooth & (drop < .5)
            if k.sum() > 20:
                print(f"{lo:.2f}-{hi:.2f} | {k.sum():5d} | {1e3*np.nanmedian(sd[k,0]):5.2f} mm | {1e3*np.nanmedian(sd[k,1]):5.2f} mm | {1e3*np.nanpercentile(sd[k,0],90):5.2f} mm | {drop[k].mean():.3f}")
        for lo, hi in [(0, 20), (20, 40), (40, 60), (60, 70), (70, 80), (80, 90)]:
            k = (inc >= lo) & (inc < hi) & np.isfinite(med)
            if k.sum() > 20: print(f"incidence {lo}-{hi}: std {1e3*np.nanmedian(sd[k,0]):.2f} mm, dropout {drop[k].mean():.3f} (n={k.sum()})")
        print(f"always-missing rays {np.mean(drop == 1):.3f}, sometimes {np.mean((drop > 0) & (drop < 1)):.3f}, overall {drop.mean():.3f}")
        X = R[G[int(np.argmax([len(g) for g in G]))]]
        same = np.nanmean(np.where(np.isfinite(X[:, 1:]) & np.isfinite(X[:, :-1]), X[:, 1:] == X[:, :-1], np.nan))
        e = X - np.nanmedian(X, 0); e[np.abs(e) > .03] = np.nan
        ac = [np.nanmean(e[:, k:] * e[:, :e.shape[1] - k]) / np.nanmean(e * e) for k in range(1, 6)]
        print(f"neighbour exactly equal {same:.2f}; noise autocorrelation along the scan {np.round(ac, 2)}; common-mode per scan {1e3*np.nanstd(np.nanmean(e, 1)):.2f} mm; outliers >3 cm {np.nanmean(np.abs(X-np.nanmedian(X,0))>.03):.4f}")
        per = np.diff([m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec for m in S])
        print(f"period {per.mean()*1e3:.1f} +- {per.std()*1e3:.1f} ms, scan_time field / period {np.mean([m.scan_time for m in S[1:]])/per.mean():.3f}")


if __name__ == "__main__": main(sys.argv[1:])
