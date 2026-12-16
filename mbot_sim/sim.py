"""The simulator, without ROS.

    sim = Sim("event3", seed=1, level=1, forklift=True)
    sim.cmd_vel(0.2, 0.0)
    for msg in sim.advance(0.05): ...          # Msg(topic, t, stamp, data): t = when the Pi receives it, stamp = its header
    sim.pose()                                 # ground truth (x, y, yaw), in the map frame
"""
import heapq
import math
from collections import deque, namedtuple

import mujoco
import numpy as np

from . import layout as L, mjcf, params
from .camera import Camera
from .firmware import Firmware, Motor, motor_curves, HOME, TICKS_PER_REV

Msg = namedtuple("Msg", "topic t stamp data")
DT, SUB = 0.0025, 2                 # physics step; steps per lidar chunk (5 ms)
TAU = 2 * np.pi


def quat_yaw(q): return math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
def wrap(a): return (a + np.pi) % TAU - np.pi


class Sim:
    def __init__(self, world="event1", seed=0, level=0.0, forklift=False, camera=False, lidar=True, overrides=None, start=None):
        self.seed, self.level = seed, level
        ss = np.random.SeedSequence([int(seed), 2026]).spawn(5)       # independent streams: switching the camera on changes nothing else
        r_par, r_world, r_look, self.rng, r_cam = (np.random.default_rng(s) for s in ss)
        self.spec = L.load_spec(world)                               # a layout may bring its own arena values; --set beats both
        self.nominal = params.load({**{f"arena.{k}": v for k, v in self.spec.get("arena", {}).items()}, **(overrides or {})}); p = self.p = params.randomize(self.nominal, r_par, level)
        self.world = L.build(self.spec, {**p["arena"], "lidar_height": p["lidar"]["height"]}, r_world, level, start)
        self.m, self.xml = mjcf.build(self.world, p, forklift, r_look, level, DT); self.d = mujoco.MjData(self.m); m = self.m
        self.forklift = forklift
        self.qr = m.joint("root").qposadr[0]; self.vr = m.joint("root").dofadr[0]
        self.jw = np.array([m.joint(s).qposadr[0] for s in ("left", "right")]); self.aw = [m.actuator(s).id for s in ("left", "right")]
        x, y, th = self.world.start; self.d.qpos[self.qr:self.qr + 7] = (x, y, 0, math.cos(th / 2), 0, 0, math.sin(th / 2))
        self._init_firmware(p); self._init_contacts()
        self.cam = Camera(m, p["camera"], self.nominal["camera"], r_cam, level) if camera else None
        self.lidar_on = lidar; self._init_lidar()
        self.n = 0; self.q = []; self.k = 0
        self.v_load = p["battery"]["idle"]; self.gyro_bias = p["imu"]["bias"]; self.grv = 0.0
        c = p["comms"]; self.pub_dt = 1 / c["publish_hz"]; self.next_pub = self.rng.uniform(0, self.pub_dt); self.pub_n = 0; self.latest = None
        self.next_cam = self.rng.uniform(0, 1 / p["camera"]["fps"]); self.shots = deque()
        self.lift_goal = self.lift_set = 0.0
        self.cmd = (2, 0.0, 0.0); self.cmd_t = -10.0; self.cmd_q = deque()
        self.hits = {}; self.odom_dist = 0.0; self.path_len = 0.0; self.max_tilt = 0.0
        mujoco.mj_forward(m, self.d)
        for _ in range(int(0.3 / DT)): mujoco.mj_step(m, self.d)       # settle on the floor
        self.d.time = 0.0; self.hits.clear(); self.ticks = self._ticks(); self.last_xy = self.pose()[:2]; self.yaw0 = self.pose()[2]

    # ---------------------------------------------------------------- inputs
    @property
    def t(self): return self.n * DT

    def cmd_vel(self, v, w): self.cmd_q.append((self.t + self.p["drive"]["cmd_delay"], 2, float(v), float(w)))
    def motor_vel_cmd(self, l, r): self.cmd_q.append((self.t + self.p["drive"]["cmd_delay"], 1, float(l), float(r)))
    def motor_pwm_cmd(self, l, r):                                   # raw driver sign, like /motor_pwm_cmd
        s = self.fw.polarity; self.cmd_q.append((self.t + self.p["drive"]["cmd_delay"], 0, float(l) * s[0], float(r) * s[1]))
    def lift(self, h): self.lift_goal = float(np.clip(h, 0, self.p["forklift"]["stroke"]))
    def reset_odometry(self): self.fw.reset_odometry()

    # ---------------------------------------------------------------- truth
    def pose(self):
        q = self.d.qpos[self.qr:self.qr + 7]; return np.array([q[0], q[1], quat_yaw(q[3:])])

    def twist(self):
        v = self.d.qvel[self.vr:self.vr + 6]; a = self.pose()[2]
        return np.array([v[0] * math.cos(a) + v[1] * math.sin(a), -v[0] * math.sin(a) + v[1] * math.cos(a), v[5]])

    def tilt(self): return math.acos(np.clip(self.d.xmat[self.b_robot, 8], -1, 1))
    def lift_height(self): return float(self.d.qpos[self.m.joint("lift").qposadr[0]]) if self.forklift else 0.0

    def crates(self):
        """[{id, color, x, y, z, yaw, tilt}] as they are now; z = height of the underside."""
        out = []
        for i, k in enumerate(self.world.crates):
            b = self.m.body(f"crate{i}").id; q = self.d.xquat[b]; x = self.d.xpos[b]
            out.append(dict(i=i, id=k["id"], color=k["color"], x=float(x[0]), y=float(x[1]), z=float(x[2]), yaw=quat_yaw(q), tilt=math.acos(np.clip(self.d.xmat[b, 8], -1, 1))))
        return out

    def cones_moved(self, tol=0.01):
        return [i for i, c in enumerate(self.world.cones) if np.hypot(*(self.d.xpos[self.m.body(f"cone{i}").id][:2] - c)) > tol]

    # ---------------------------------------------------------------- stepping
    def advance(self, dt):
        """Run dt seconds; return the messages that reached the Pi in that time, in arrival order."""
        end = self.n + max(SUB, int(round(dt / DT / SUB)) * SUB); out = []
        while self.n < end:
            if self.n % 4 == 0: self._firmware_tick()               # 100 Hz
            if self.lidar_on: self._lidar_chunk()
            mujoco.mj_step(self.m, self.d, SUB); self.n += SUB
            t = self.t
            while t >= self.next_pub: self._publish_tick(); self.next_pub += self.pub_dt
            if self.cam: self._camera(t)
            while self.q and self.q[0][0] <= t: out.append(heapq.heappop(self.q)[2])
        return out

    def _send(self, topic, stamp, data, arrive):
        self.k += 1; heapq.heappush(self.q, (arrive, self.k, Msg(topic, arrive, stamp, data)))

    # ---------------------------------------------------------------- firmware, motors, IMU, battery
    def _init_firmware(self, p):
        f = dict(p["firmware"])
        if "ff_m_pos" not in f:
            import json
            W = json.loads((HOME / "mbot_wheel_model/plant_params.json").read_text())["wheels"]
            for a, b in (("pos", "fram_pos"), ("neg", "fram_neg")):
                f[f"ff_m_{a}"] = [W[w][b]["m"] for w in ("left", "right")]; f[f"ff_b_{a}"] = [W[w][b]["b"] for w in ("left", "right")]
        self.fw = Firmware(f); cv = motor_curves(); self.motors = [Motor(*cv[w], p["drive"]["v_curve"], 0) for w in ("left", "right")]

    def _ticks(self):                       # wheel frame: forward is + on the left, - on the right
        a = self.d.qpos[self.jw]; return np.floor(np.array([a[0], -a[1]]) * TICKS_PER_REV / TAU).astype(np.int64)

    def _firmware_tick(self):
        p, t, rng = self.p, self.t, self.rng
        while self.cmd_q and self.cmd_q[0][0] <= t: _, *c = self.cmd_q.popleft(); self.cmd = tuple(c); self.cmd_t = t
        tk = self._ticks(); d = tk - self.ticks; self.ticks = tk; i = p["imu"]
        self.gyro_bias += i["bias_walk"] * 0.1 * rng.standard_normal()
        y = self.pose()[2]; wz = wrap(y - self.yaw0) / 0.01; self.yaw0 = y      # a gyro averages over its interval; sampling it aliases with the motor ripple
        raw = wz / (i["scale_ccw"] if wz >= 0 else i["scale_cw"]) + self.gyro_bias + i["arw"] / 0.1 * rng.standard_normal()
        raw = float(np.clip(raw, -i["clip"], i["clip"])); self.grv = wrap(self.grv + raw * 0.01)
        b = p["battery"]; duty = np.abs(np.clip(self.fw.out.pwm, -1, 1)).mean()
        target = b["idle"] - b["discharge_per_min"] * t / 60 - b["sag"] * min(1.0, duty / 0.85); self.v_load += (target - self.v_load) * 0.03
        vm = self.v_load + b["noise"] * rng.standard_normal()
        o = self.fw.step(0.01, d[0], d[1], raw, vm, self.cmd[0], self.cmd[1], self.cmd[2], t - self.cmd_t); pwm = o.pwm
        w = [self.motors[j].free_speed(pwm[j], self.v_load) for j in (0, 1)]
        self.d.ctrl[self.aw[0]], self.d.ctrl[self.aw[1]] = w[0], -w[1]
        if self.forklift:
            f = p["forklift"]; self.lift_set += float(np.clip(self.lift_goal - self.lift_set, -f["speed"] * .01, f["speed"] * .01))
            self.d.ctrl[self.m.actuator("lift").id] = self.lift_set
        acc = self.d.sensordata[3:6] + i["accel_noise"] * rng.standard_normal(3); g = self.d.sensordata[6:9].copy(); g[2] = raw
        s = self.fw.polarity
        self.latest = (t, dict(x=o.x, y=o.y, th=o.theta, v=o.vx, w=o.rate, bias=o.bias, gx=o.gx, gy=o.gy, gth=o.gtheta, gyro=g, acc=acc, yaw_rv=self.grv,
                               wheel=(o.wheel_vel[0], o.wheel_vel[1]), k=o.desat_k, pwm=(pwm[0] * s[0], pwm[1] * s[1]), ticks=tk.copy(), dticks=d, v_batt=vm))
        self._bookkeeping()

    def _publish_tick(self):
        c = self.p["comms"]; n = self.pub_n; self.pub_n += 1
        if self.latest is None: return
        st, d = self.latest; at = self.t + c["latency"] + c["jitter"] * self.rng.random()
        for topic, div in (("imu", 1), ("motor_vel", 1), ("encoders", 2), ("tf", c["tf_div"]), ("motor_pwm", 2), ("odom", c["odom_div"]), ("gyrodom", c["odom_div"]), ("battery_adc", c["battery_div"])):
            if n % div == 0: self._send(topic, st, d, at)

    # ---------------------------------------------------------------- contacts and damage
    def _init_contacts(self):
        m = self.m; self.b_robot = m.body("robot").id; root = m.body_rootid[m.geom_bodyid]; names = [m.body(b).name for b in range(m.nbody)]
        kind = np.zeros(m.ngeom, int)                                # 1 robot, 2 arena, 3 cone, 4 crate, 5 fork, 6 standing tag
        for g in range(m.ngeom):
            nm = names[m.geom_bodyid[g]]
            if root[g] == self.b_robot: kind[g] = 5 if nm == "carriage" else 1
            elif nm.startswith("cone"): kind[g] = 3
            elif nm.startswith("crate"): kind[g] = 4
            elif nm.startswith("tag_stand"): kind[g] = 6
            elif m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE and m.geom_contype[g]: kind[g] = 2
        self.kind = kind

    def _bookkeeping(self):
        n = self.d.ncon
        if n:
            g = self.kind[self.d.contact.geom[:n]]; a, b = g.min(1), g.max(1); rob = (a == 1) | (b == 5)
            for lab, hit in (("wall", (a == 1) & (b == 2) | (a == 2) & (b == 5)), ("cone", (a == 1) & (b == 3) | (a == 3) & (b == 5)), ("crate_body", (a == 1) & (b == 4)), ("tag_stand", ((a == 1) | (a == 5)) & (b == 6)), ("crate_fork", (a == 4) & (b == 5))):
                if hit.any(): h = self.hits.setdefault(lab, [self.t, 0.0]); h[1] += 0.01    # first time, total seconds
        xy = self.d.qpos[self.qr:self.qr + 2].copy(); self.path_len += float(np.hypot(*(xy - self.last_xy))); self.last_xy = xy; self.max_tilt = max(self.max_tilt, self.tilt())

    # ---------------------------------------------------------------- lidar: rays leave one after another while the robot moves
    def _init_lidar(self):
        l = self.p["lidar"]; self.lz = l["height"]; self.lyaw = np.pi + np.radians(l["yaw_error_deg"]); self._new_scan(self.rng.uniform(0, .05))

    def _new_scan(self, t0):
        l = self.p["lidar"]; self.sT = max(.05, l["period"] + l["period_jitter"] * self.rng.standard_normal()); self.s0 = t0
        self.sN = int(round(l["sample_hz"] * self.sT)); self.sR = np.full(self.sN, np.inf); self.sC = np.ones(self.sN); self.sB = np.zeros(self.sN, bool); self.si = 0

    def _lidar_chunk(self):
        t = self.t; step = SUB * DT; hi = int(np.clip(math.ceil((t + step - self.s0) / self.sT * self.sN), 0, self.sN))
        if hi > self.si:
            k = np.arange(self.si, hi); tk = self.s0 + k * self.sT / self.sN
            a = np.pi - TAU * k / self.sN + self.lyaw + self.d.sensordata[2] * (tk - t)      # clockwise; yaw carried on within the chunk
            R = self.d.xmat[self.b_robot].reshape(3, 3); v = np.c_[np.cos(a), np.sin(a), np.zeros(len(a))] @ R.T
            o = self.d.xpos[self.b_robot] + R @ (0, 0, self.lz) + R @ (self.twist()[0] * step / 2, 0, 0)
            r = np.empty(len(a)); g = np.empty(len(a), np.int32); nr = np.empty(3 * len(a))
            mujoco.mj_multiRay(self.m, self.d, o, v.ravel(), mjcf.LIDAR_GROUPS, True, self.b_robot, g, r, nr, len(a), self.p["lidar"]["range_max"])
            self.sR[self.si:hi] = np.where(g >= 0, r, np.inf); self.sC[self.si:hi] = np.where(g >= 0, np.abs(np.einsum("ij,ij->i", v, nr.reshape(-1, 3))), 1); self.sB[self.si:hi] = self._bad_patch(o[:2] + v[:, :2] * np.where(g >= 0, r, 0)[:, None]); self.si = hi
        if self.si >= self.sN: self._finish_scan(); self._new_scan(self.s0 + self.sT)

    def _bad_patch(self, P):
        """Is this spot of wall one the lidar mostly fails on? Fixed per world spot and seed, as in the bags, where the same rays stay dark."""
        q = np.floor(P / self.p["lidar"]["patch"]).astype(np.int64); h = (q[:, 0] * 73856093 ^ q[:, 1] * 19349663 ^ (self.seed + 1) * 83492791) & 0xFFFFFFFF
        h = ((h ^ (h >> 15)) * 2246822519) & 0xFFFFFFFF; h = ((h ^ (h >> 13)) * 3266489917) & 0xFFFFFFFF; return (h ^ (h >> 16)) / 2 ** 32 < self.p["lidar"]["patch_share"]

    def _finish_scan(self):
        l, rng, n = self.p["lidar"], self.rng, self.sN; r, c = self.sR.copy(), np.clip(self.sC, .02, 1)
        nx = np.r_[r[1:], r[0]]; jump = np.isfinite(r) & np.isfinite(nx); jump[jump] = np.abs(nx[jump] - r[jump]) > .04
        near = jump | np.roll(jump, 1) | np.roll(jump, 2) | np.roll(jump, -1) | np.roll(jump, -2)
        mix = jump & (rng.random(n) < l["mixed_px"]); r[mix] += rng.random(mix.sum()) * (nx[mix] - r[mix])
        fin = np.isfinite(r); x = np.where(fin, r, 0)
        r = x * l["scale"] + np.hypot(l["noise0"], l["noise2"] * x * x) * np.minimum(c ** -l["incidence_pow"], l["incidence_cap"]) * rng.standard_normal(n)
        out = rng.random(n) < l["outlier"]; r[out] += rng.normal(0, .08, out.sum())
        q = np.select([r < s for s, _ in l["quantum"]], [np.round(r / v) * v for _, v in l["quantum"]], r)
        lost = ~fin | (x < l["blind"]) | (x > l["range_max"]) | (rng.random(n) < np.where(self.sB, l["patch_drop"], l["drop0"] + l["drop_grazing"] * (1 - c) ** 2 + l["drop_edge"] * near))
        q[lost] = np.inf; N = l["n"]
        # ranges[N-1-k] is the k-th ray measured; the driver spreads the samples over N fixed bearings
        bins = q[np.minimum(((N - 1 - np.arange(N)) * n) // N, n - 1)].astype(np.float32)
        stamp = self.s0 + self.sT / 2
        self._send("scan", stamp, dict(ranges=bins, scan_time=self.sT, true=(self.pose())), stamp + l["delivery"] * self.sT)

    # ---------------------------------------------------------------- camera
    def _camera(self, t):
        c = self.p["camera"]
        if not self.shots and t >= self.next_cam:
            k = int(c["blur_samples"]); self.shots.extend(t + c["exposure"] * i / max(k - 1, 1) for i in range(k)); self.cam_t = t; self.next_cam += 1 / c["fps"]
        while self.shots and t >= self.shots[0]:
            self.shots.popleft(); self.cam.expose(self.d)
            if not self.shots: self._send("image", self.cam_t + c["exposure"] / 2, self.cam.read(), self.cam_t + c["exposure"] + c["latency"])

    def close(self):
        if self.cam: self.cam.close()
