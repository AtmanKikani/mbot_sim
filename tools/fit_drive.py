"""Replay logged /cmd_vel through the firmware C loop + motor model and compare with the logged /motor_vel, /motor_pwm."""
import itertools, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bag_io import read_bag
from mbot_sim.firmware import Firmware, Motor, motor_curves, HOME, TICKS_PER_REV

P = json.loads((HOME / "mbot_wheel_model/plant_params.json").read_text())["wheels"]
W = ("left", "right")
FW = dict(wheel_radius=.04172, base_radius=.08695, kp=.6, ki=0., kd=.01, tf=.1, pwm_lpf_tau=.2, control_mode=2, fused_heading=1, desat=1,
          polarity=[-1, -1], ff_m_pos=[P[w]["fram_pos"]["m"] for w in W], ff_b_pos=[P[w]["fram_pos"]["b"] for w in W],
          ff_m_neg=[P[w]["fram_neg"]["m"] for w in W], ff_b_neg=[P[w]["fram_neg"]["b"] for w in W])


def load(path):
    b = read_bag(path, ["/cmd_vel", "/motor_vel", "/motor_pwm", "/battery_adc"])
    c = np.array([[t, m.linear.x, m.angular.z] for t, m in b["/cmd_vel"]])
    v = np.array([[t, m.velocity[0], m.velocity[1]] for t, m in b["/motor_vel"]])
    u = np.array([[t, m.pwm[0], m.pwm[1]] for t, m in b["/motor_pwm"]])
    a = np.array([[t, m.volts[3]] for t, m in b["/battery_adc"]])
    mv = np.where(np.abs(c[:, 1]) > .01)[0]; t0, t1 = c[mv[0], 0] - .5, c[mv[-1], 0] + 1.0
    f = lambda x: x[(x[:, 0] > t0 - 1) & (x[:, 0] < t1)] - np.r_[t0, np.zeros(x.shape[1] - 1)]
    return f(c), f(v), f(u), f(a), t1 - t0


def run(log, tau, delay, v_curve, pub=0.0, m_scale=1.0):
    c, v, u, a, T = log; fw = Firmware(FW); cur = motor_curves(); mot = [Motor(*cur[w], v_curve, 1.0) for w in W]
    w = np.zeros(2); th = np.zeros(2); last = np.zeros(2, int); pwm = np.zeros(2); out = []
    n = int(T * 100); k = [np.exp(-.001 / (x * m_scale)) for x in tau]
    for i in range(n):
        t = i * .01; tk = np.floor(th * TICKS_PER_REV / (2 * np.pi)).astype(int); d = tk - last; last = tk
        j = np.searchsorted(c[:, 0], t - delay) - 1; V = np.interp(t, a[:, 0], a[:, 1])
        cmd = c[j, 1:] if j >= 0 else (0, 0)
        o = fw.step(.01, d[0], d[1], 0., V, 2, cmd[0], cmd[1], t - delay - c[j, 0] if j >= 0 else 9.)
        pwm = np.array(o.pwm); out.append([t + pub, *o.wheel_vel, *pwm, o.desat_k])
        tgt = np.array([mot[q].free_speed(pwm[q], V) for q in (0, 1)])
        for _ in range(10):
            for q in (0, 1): w[q] = tgt[q] + (w[q] - tgt[q]) * k[q]
            th += w * .001
    o = np.array(out); k_ = (v[:, 0] > 0) & (v[:, 0] < T - .05); e = np.c_[[np.interp(v[k_, 0], o[:, 0], o[:, 1 + q]) - v[k_, 1 + q] for q in (0, 1)]]
    return o, e * .04172


if __name__ == "__main__":
    L = HOME / "mbot_ros_labs/Competition/rpp_runs"; logs = [load(L / f"raceline_{i}") for i in (2, 3)]
    best = []
    for tl, tr, dl, vc in itertools.product((.03, .046, .07, .1, .14), (.03, .046, .07, .1, .14), (.01, .02, .03, .04), (9.8, 10.05, 10.3)):
        if tl != tr and (tl, tr) != (.046, .03): continue
        r = [np.sqrt((run(g, (tl, tr), dl, vc)[1] ** 2).mean(1)) for g in logs]; best.append((np.mean(r), tl, tr, dl, vc, np.round(100 * np.array(r), 2).tolist()))
    for b in sorted(best)[:8]: print("rms %.4f m/s  tauL %.3f tauR %.3f delay %.3f Vcurve %.2f  per-run L,R cm/s %s" % b)
    print("worst:", sorted(best)[-1][:5])
