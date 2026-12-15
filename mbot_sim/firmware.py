"""The robot's own firmware control loop (compiled C), plus the DC motors it drives."""
import ctypes as C
import json
import os
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HOME = Path(os.environ.get("MBOT_HOME", ROOT.parent))
TICKS_PER_REV = 78 * 48
_F2 = C.c_float * 2


class Cfg(C.Structure):
    _fields_ = [("r", C.c_float), ("B", C.c_float), ("ff_m_pos", _F2), ("ff_b_pos", _F2), ("ff_m_neg", _F2),
                ("ff_b_neg", _F2), ("polarity", _F2), ("kp", C.c_float), ("ki", C.c_float), ("kd", C.c_float),
                ("tf", C.c_float), ("lpf_tau", C.c_float), ("control_mode", C.c_int), ("fused_heading", C.c_int),
                ("desat_on", C.c_int)]


class Out(C.Structure):
    _fields_ = [(n, C.c_float) for n in "x y theta vx wz_wheels rate bias gx gy gtheta".split()] + [
        ("wheel_vel", _F2), ("pwm", _F2), ("desat_k", C.c_float), ("vbatt_filt", C.c_float)]


def build(profile="mbot-AM-team5-aukikani.h", force=False):
    """Compile the firmware sources + csrc/fw_loop.c for this machine; rebuilt whenever a source changes."""
    fw = HOME / "mbot_firmware_ros"
    prof = fw / "include/config/robots" / profile
    src = [ROOT / "csrc/fw_loop.c"] + [fw / "src" / f for f in ("heading_filter.c", "wheel_desat.c", "wheel_pid.c")]
    out = ROOT / "build" / f"libfw_{prof.stem}.so"
    deps = src + [prof] + [s.with_suffix(".h") for s in src[1:]]
    if force or not out.exists() or out.stat().st_mtime < max(d.stat().st_mtime for d in deps):
        out.parent.mkdir(exist_ok=True)
        tmp = out.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run([os.environ.get("CC", "gcc"), "-O2", "-shared", "-fPIC", f"-I{fw/'src'}",
                        f'-DMBOT_ROBOT_PROFILE="{prof}"', *map(str, src), "-lm", "-o", str(tmp)], check=True)
        os.replace(tmp, out)      # atomic: parallel workers may build at once
    return out


class Firmware:
    """100 Hz control loop + odometry, exactly as flashed."""

    def __init__(self, p):
        self.lib = C.CDLL(str(build(p.get("profile", "mbot-AM-team5-aukikani.h"))))
        f = self.lib.fw_step
        f.argtypes = [C.c_void_p, C.c_float, C.c_int, C.c_int, C.c_float, C.c_float, C.c_int, C.c_float, C.c_float,
                      C.c_float, C.POINTER(Out)]
        f.restype = None
        c = Cfg(r=p["wheel_radius"], B=p["base_radius"], kp=p["kp"], ki=p["ki"], kd=p["kd"], tf=p["tf"],
                lpf_tau=p["pwm_lpf_tau"], control_mode=p["control_mode"], fused_heading=p["fused_heading"], desat_on=p["desat"])
        for k in ("ff_m_pos", "ff_b_pos", "ff_m_neg", "ff_b_neg", "polarity"):
            setattr(c, k, _F2(*p[k]))
        self.polarity = p["polarity"]
        self.cfg, self.out, self.mem = c, Out(), C.create_string_buffer(self.lib.fw_sizeof())
        self.lib.fw_init(C.byref(self.mem), C.byref(c))

    def step(self, dt, dtl, dtr, gyro, vbatt, mode, c0, c1, age):
        self.lib.fw_step(C.byref(self.mem), dt, int(dtl), int(dtr), gyro, vbatt, mode, c0, c1, age, C.byref(self.out))
        return self.out

    def reset_odometry(self):
        self.lib.fw_reset_odometry(C.byref(self.mem))


class Motor:
    """One gearmotor. Steady speed against duty is the measured curve; everything else is the DC motor equation
        torque = K * (w_free(duty, V) - w),   K = J_ref / tau
    so saturation, launch lag, load and added mass act as they do on the real thing.
    V scales the applied voltage: w_free = curve(duty * V / V_curve), extended along its end slope past 100 %."""

    def __init__(self, duty, speed, v_curve, K):
        self.d, self.w, self.v_curve, self.K = np.asarray(duty, float), np.asarray(speed, float), v_curve, K
        self.s_hi = (self.w[-1] - self.w[-5]) / (self.d[-1] - self.d[-5])
        self.s_lo = (self.w[4] - self.w[0]) / (self.d[4] - self.d[0])

    def free_speed(self, duty, v):
        x = min(max(duty, -1.0), 1.0) * v / self.v_curve
        if x > 1.0: return float(self.w[-1] + (x - 1.0) * self.s_hi)
        if x < -1.0: return float(self.w[0] + (x + 1.0) * self.s_lo)
        return float(np.interp(x, self.d, self.w))


def motor_curves():
    P = json.loads((HOME / "mbot_wheel_model/plant_params.json").read_text())["wheels"]
    return {k: (np.array(v["static_map"]["duty"]), np.array(v["static_map"]["speed"])) for k, v in P.items()}
