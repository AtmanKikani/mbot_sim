"""The robot, as ROS sees it. Replaces the firmware, the lidar driver and camera_node: same topics, types, frames, rates, QoS
and delays. Your own nodes run unchanged against it. See README for the topic list.

    python -m mbot_sim.ros_node --world event3 --forklift --camera --seed 4 --level 1 --viewer
"""
import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import rclpy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Pose, PoseArray, PoseStamped, TransformStamped, Twist
from mbot_interfaces.msg import BatteryADC, Encoders, MotorPWM, MotorVelocity
from nav_msgs.msg import OccupancyGrid, Odometry, Path as PathMsg
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, Imu, LaserScan
from std_msgs.msg import Float64
from std_srvs.srv import SetBool, Trigger
from tf2_msgs.msg import TFMessage

from . import mazes
from .layout import truth_grid
from .score import Referee
from .sim import Sim

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
BEST = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)


def dumps(r, **k): return json.dumps(r, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o), **k)
def q_yaw(q, a): q.z, q.w = math.sin(a / 2), math.cos(a / 2)


class SimNode(Node):
    def __init__(self, a, make):
        super().__init__("mbot_sim"); self.a, self.make = a, make; P = self.create_publisher; S = self.create_subscription
        # firmware topics: QoS as in mbot_ros_comms.c
        self.pub = dict(imu=P(Imu, "/imu", BEST), motor_vel=P(MotorVelocity, "/motor_vel", BEST), motor_pwm=P(MotorPWM, "/motor_pwm", BEST), encoders=P(Encoders, "/encoders", BEST),
                        battery_adc=P(BatteryADC, "/battery_adc", BEST), odom=P(Odometry, "/odom", 10), gyrodom=P(Odometry, "/gyrodom", 10), tf=P(TFMessage, "/tf", 100),
                        scan=P(LaserScan, "/scan", 10), image=P(Image, "/camera/image_raw", 2))
        self.p_info = P(CameraInfo, "/camera/camera_info", 2); self.p_static = P(TFMessage, "/tf_static", LATCHED); self.p_clock = P(Clock, "/clock", 10) if a.sim_time else None
        self.p_true = P(Odometry, "/ground_truth/odom", 10); self.p_tpath = P(PathMsg, "/ground_truth/path", 1); self.p_crates = P(PoseArray, "/ground_truth/crates", 1)
        self.p_map = P(OccupancyGrid, "/ground_truth/map", LATCHED); self.p_lift = P(Float64, "/forklift/height", 10)
        S(Twist, "/cmd_vel", lambda m: self.s.cmd_vel(m.linear.x, m.angular.z), 10)
        S(MotorVelocity, "/motor_vel_cmd", lambda m: self.s.motor_vel_cmd(m.velocity[0], m.velocity[1]), 10)
        S(MotorPWM, "/motor_pwm_cmd", lambda m: self.s.motor_pwm_cmd(m.pwm[0], m.pwm[1]), 10)
        S(Float64, "/forklift/height_cmd", lambda m: self.s.lift(m.data), 10); S(OccupancyGrid, "/map", self.on_map, LATCHED)
        self.create_service(Trigger, "/reset_odometry", self.on_reset_odom); self.create_service(SetBool, "/lidar_power", self.on_lidar)
        self.create_service(Trigger, "/sim/reset", self.on_reset); self.create_service(Trigger, "/sim/score", self.on_score)
        self.t_off = 0.0; self.start()

    def start(self):
        self.s = self.make(); self.ref = Referee(self.s); self.map = None; self.lidar = True; self.path = PathMsg(); self.path.header.frame_id = "map"; self.next_truth = 0.0
        self.wall0 = time.time() - self.t_off; self.sim0 = 0.0; self.send_static(); self.send_truth_map(); s = self.s
        self.get_logger().info(f"world {s.world.name} (seed {s.seed}, level {s.level}), forklift {'on' if s.forklift else 'off'}, start {np.round(s.pose(), 3).tolist()}, battery {s.p['battery']['idle']:.2f} V, lidar {1/s.p['lidar']['period']:.1f} Hz")

    # time: stamps are wall time (as on the robot) unless --sim-time, where /clock runs at --speed
    def stamp(self, t): x = self.base + t; return Time(sec=int(x), nanosec=int((x % 1) * 1e9))

    @property
    def base(self): return self.epoch if hasattr(self, "epoch") else 0.0

    def on_map(self, m): self.map = m
    def on_reset_odom(self, q, r): self.s.reset_odometry(); r.success, r.message = True, "Odometry reset"; return r
    def on_lidar(self, q, r): self.lidar = q.data; r.success, r.message = True, f"LiDAR {'on' if q.data else 'off'}"; return r
    def on_reset(self, q, r): self.restart = True; r.success, r.message = True, "restarting the same scenario"; return r
    def on_score(self, q, r): r.success, r.message = True, dumps(self.score()); return r

    def score(self):
        m = self.map; occ = None
        if m is not None: occ = (np.array(m.data, np.int8).reshape(m.info.height, m.info.width), m.info.resolution, np.array([m.info.origin.position.x, m.info.origin.position.y]))
        return self.ref.result(occ)

    def send_static(self):
        out = []; l = self.s.nominal["lidar"]["height"] - .042; c = self.s.nominal["camera"]["pos"]
        for parent, child, xyz, q in (("base_footprint", "base_link", (0, 0, .042), (0, 0, 0, 1)), ("base_link", "lidar_link", (0, 0, l), (0, 0, math.sin(1.57), math.cos(1.57))),
                                      ("base_link", "camera", (c[0], c[1], c[2] - .042), (-.5, .5, -.5, .5))):     # as mbot_classic.urdf.xacro
            t = TransformStamped(); t.header.frame_id, t.child_frame_id = parent, child; t.header.stamp = self.stamp(self.s.t)
            t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = map(float, xyz)
            t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = map(float, q); out.append(t)
        self.p_static.publish(TFMessage(transforms=out))

    def send_truth_map(self):
        occ, free, lo = truth_grid(self.s.world, .02); m = OccupancyGrid(); m.header.frame_id = "map"; m.header.stamp = self.stamp(self.s.t); m.info.resolution = .02
        m.info.height, m.info.width = occ.shape; m.info.origin.position.x, m.info.origin.position.y = map(float, lo); m.info.origin.orientation.w = 1.0
        m.data = np.where(occ, 100, np.where(free, 0, -1)).astype(np.int8).ravel().tolist(); self.p_map.publish(m)

    def odom(self, st, x, y, th, v, w, frame="odom", vz=0.0):
        o = Odometry(); o.header.stamp = st; o.header.frame_id, o.child_frame_id = frame, "base_footprint"; o.pose.pose.position.x, o.pose.pose.position.y = float(x), float(y)
        q_yaw(o.pose.pose.orientation, th); o.twist.twist.linear.x, o.twist.twist.angular.z, o.twist.twist.linear.z = float(v), float(w), float(vz); return o

    def send(self, m):
        k, d, st = m.topic, m.data, self.stamp(m.stamp)
        if k == "odom": x = self.odom(st, d["x"], d["y"], d["th"], d["v"], d["w"])
        elif k == "gyrodom": x = self.odom(st, d["gx"], d["gy"], d["gth"], d["v"], d["gyro"][2], vz=d["bias"])
        elif k == "tf":
            t = TransformStamped(); t.header.stamp = st; t.header.frame_id, t.child_frame_id = "odom", "base_footprint"; t.transform.translation.x, t.transform.translation.y = d["x"], d["y"]
            q_yaw(t.transform.rotation, d["th"]); x = TFMessage(transforms=[t])
        elif k == "imu":
            x = Imu(); x.header.stamp = st; x.header.frame_id = "base_link"; a, g = d["acc"], d["gyro"]
            x.linear_acceleration.x, x.linear_acceleration.y, x.linear_acceleration.z = map(float, a); x.angular_velocity.x, x.angular_velocity.y, x.angular_velocity.z = map(float, g); q_yaw(x.orientation, d["yaw_rv"])
        elif k == "motor_vel": x = MotorVelocity(velocity=[d["wheel"][0], d["wheel"][1], d["k"]])
        elif k == "motor_pwm": x = MotorPWM(pwm=[d["pwm"][0], d["pwm"][1], 0.0])
        elif k == "encoders": x = Encoders(stamp=st, ticks=[int(d["ticks"][0]), int(d["ticks"][1]), 0], delta_ticks=[int(d["dticks"][0]), int(d["dticks"][1]), 0], delta_time=10000)
        elif k == "battery_adc": x = BatteryADC(stamp=st, raw=[0, 0, 0, int(d["v_batt"] / 5 / 3.3 * 4095)], volts=[0.0, 0.0, 0.0, round(d["v_batt"] / 5 / 3.3 * 4095) * 3.3 / 4095 * 5])
        elif k == "scan":
            if not self.lidar: return
            x = LaserScan(); x.header.stamp = st; x.header.frame_id = "lidar_link"; n = len(d["ranges"]); x.angle_min, x.angle_max = -math.pi, math.pi; x.angle_increment = 2 * math.pi / (n - 1)
            x.scan_time = d["scan_time"]; x.time_increment = d["scan_time"] / (n - 1); x.range_min, x.range_max = .05, 12.0; x.ranges = d["ranges"].tolist(); x.intensities = np.where(np.isfinite(d["ranges"]), 47.0, 0.0).tolist()
        elif k == "image":
            x = Image(); x.header.stamp = st; x.header.frame_id = "camera"; x.height, x.width = d.shape[:2]; x.encoding, x.step = "bgr8", 3 * x.width; x.data = d[:, :, ::-1].tobytes()
            i = CameraInfo(); i.header = x.header; i.height, i.width = x.height, x.width; K = self.s.cam.K; i.distortion_model = "plumb_bob"; i.d = self.s.cam.D.tolist(); i.k = K.ravel().tolist()
            i.r = np.eye(3).ravel().tolist(); i.p = np.c_[K, np.zeros(3)].ravel().tolist(); self.p_info.publish(i)
        self.pub[k].publish(x)

    def truth(self):
        s = self.s; st = self.stamp(s.t); p, v = s.pose(), s.twist(); self.p_true.publish(self.odom(st, *p, v[0], v[2], "map"))
        if s.forklift: self.p_lift.publish(Float64(data=s.lift_height()))
        self.k = getattr(self, "k", 0) + 1
        if self.k % 10 == 0:
            q = PoseStamped(); q.header.frame_id = "map"; q.header.stamp = st; q.pose.position.x, q.pose.position.y = map(float, p[:2]); q_yaw(q.pose.orientation, p[2]); self.path.poses.append(q); self.path.header.stamp = st; self.p_tpath.publish(self.path)
            if s.world.crates:
                A = PoseArray(); A.header.frame_id = "map"; A.header.stamp = st
                for c in s.crates(): z = Pose(); z.position.x, z.position.y, z.position.z = c["x"], c["y"], c["z"]; q_yaw(z.orientation, c["yaw"]); A.poses.append(z)
                self.p_crates.publish(A)

    def run(self):
        a = self.a; view = None
        if a.viewer:
            import mujoco.viewer; view = mujoco.viewer.launch_passive(self.s.m, self.s.d, show_left_ui=False, show_right_ui=False); view.opt.geomgroup[:] = 1
        self.epoch = 1.0 if a.sim_time else time.time() - self.s.t; speed = a.speed if a.sim_time else 1.0
        gc.collect(); gc.freeze()          # a full collection over everything loaded at start-up stalls the loop for 0.3 s
        self.send_static(); w0, s0, late, next_view = time.perf_counter(), self.s.t, 0.0, 0.0; self.restart = False
        while rclpy.ok() and (a.duration <= 0 or self.s.t < a.duration) and (view is None or view.is_running()):
            if a.until_rest > 0 and self.ref.t_end and self.s.t - self.ref.t_end > a.until_rest: break
            for m in self.s.advance(.005): self.send(m)
            if self.s.t >= self.next_truth: self.ref.update(); self.truth(); self.next_truth += .05
            if self.p_clock: self.p_clock.publish(Clock(clock=self.stamp(self.s.t)))
            if view and time.perf_counter() > next_view: view.sync(); next_view = time.perf_counter() + 1 / 30
            for _ in range(6): rclpy.spin_once(self, timeout_sec=0)
            lag = (time.perf_counter() - w0) - (self.s.t - s0) / speed; self.worst = max(getattr(self, "worst", 0.0), lag)
            if lag < 0: rclpy.spin_once(self, timeout_sec=-lag); time.sleep(max(0, -((time.perf_counter() - w0) - (self.s.t - s0) / speed)))
            elif lag > .5:              # could not keep up: say so, because timing results are then not valid
                late += lag; self.get_logger().warn(f"simulation is behind real time ({late:.1f} s in total): machine overloaded"); w0 += lag
            if self.restart:
                if view: view.close(); view = None; self.get_logger().warn("viewer closed by the reset")
                self.s.close(); e = self.stamp(self.s.t); self.start(); self.epoch = e.sec + e.nanosec * 1e-9 + .01; w0, s0, self.restart = time.perf_counter(), self.s.t, False
        self.late = late
        if view: view.close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); A = p.add_argument
    A("--world", default="event1", help="a layout in layouts/, a .yaml file, or maze:SEED or maze:PRESET:SEED for a random Event 2 maze"); A("--maze", nargs="*", default=[], metavar="PRESET|KEY=VALUE", help="settings of a random maze, e.g. loopy width=6 tags=5 standing=1. All of them: config/mazes.yaml"); A("--seed", type=int, default=0); A("--level", type=float, default=0.0, help="domain randomisation: 0 none, 1 expected, 2 stress")
    A("--forklift", action="store_true"); A("--camera", action="store_true"); A("--viewer", action="store_true"); A("--start", type=float, nargs=3, metavar=("X", "Y", "DEG"), help="start pose in cells (Event 2 Level 3); odometry still starts at 0")
    A("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override robot.yaml, e.g. battery.idle=11.1"); A("--duration", type=float, default=0.0); A("--until-rest", type=float, default=0.0, help="stop once the robot has driven and then stood still this long"); A("--save-map", help="write the last /map and the true path here (.npz)"); A("--out", help="write the score here on exit")
    A("--sim-time", action="store_true", help="publish /clock (nodes need use_sim_time)"); A("--speed", type=float, default=1.0, help="with --sim-time")
    a, rest = p.parse_known_args(argv); import yaml; ov = {k: yaml.safe_load(v) for k, v in (x.split("=", 1) for x in a.set)}
    if a.maze and not mazes.is_maze(a.world): p.error("--maze only works with --world maze:SEED")
    try: world = mazes.from_name(a.world, a.maze) if mazes.is_maze(a.world) else a.world
    except ValueError as e: p.error(str(e))
    if isinstance(world, dict): print(f"{a.world}: {mazes.summary(world)}\n{mazes.draw_text(world)}", flush=True)
    start = (a.start[0], a.start[1], math.radians(a.start[2])) if a.start else None
    if a.camera and "cyclone" in rclpy.utilities.get_rmw_implementation_identifier(): print("WARNING: images get lost on CycloneDDS, use RMW_IMPLEMENTATION=rmw_fastrtps_cpp for all nodes", flush=True)
    rclpy.init(args=rest); n = SimNode(a, lambda: Sim(world, a.seed, a.level, a.forklift, a.camera, overrides=ov, start=start))
    try: n.run()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException): pass
    r = n.score(); r["behind_real_time_s"] = round(getattr(n, "late", 0.0), 2); r["worst_stall_ms"] = round(1000 * getattr(n, "worst", 0.0)); print(dumps(r, indent=1), flush=True)
    if a.out: Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(dumps(r, indent=1))
    if a.save_map:
        m = n.map; g = np.zeros((0, 0), np.int8) if m is None else np.array(m.data, np.int8).reshape(m.info.height, m.info.width)
        np.savez_compressed(a.save_map, grid=g, res=0 if m is None else m.info.resolution, origin=[0, 0] if m is None else [m.info.origin.position.x, m.info.origin.position.y], segments=n.s.world.segments(), path=[[q.pose.position.x, q.pose.position.y] for q in n.path.poses])
    if a.viewer:                       # MuJoCo's window thread crashes the interpreter's normal shutdown; everything is written by now
        import os, sys; sys.stdout.flush(); os._exit(0)
    n.s.close()
    if rclpy.ok(): rclpy.shutdown()


if __name__ == "__main__": main()
