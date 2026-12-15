"""Runs rectify + apriltag_ros with the team's config on the simulated camera, forklift mounted, and compares /tf tag poses with the truth."""
import math, os, signal, subprocess, sys, time
import numpy as np, rclpy
from rclpy.node import Node
from tf2_msgs.msg import TFMessage
from apriltag_msgs.msg import AprilTagDetectionArray
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_scenarios import SIM, command
import yaml
d = .30                                  # camera to crate face
spec = dict(name="v", event=0, start=[5, 5, 0.0], walls=[[0, 0, 10, 0], [10, 0, 10, 10], [10, 10, 0, 10], [0, 10, 0, 0]], crates=[dict(id=3, color="red", pose=[5 + (d + .0575 + .05) / .6096, 5, 0])])
w = SIM / ".cache/vision_check.yaml"; w.write_text(yaml.safe_dump(spec)); os.environ.update(ROS_DOMAIN_ID="96", RMW_IMPLEMENTATION="rmw_fastrtps_cpp"); env = dict(os.environ); P = []
try:
    for c in [[sys.executable, "-m", "mbot_sim.ros_node", "--world", str(w), "--camera", "--forklift", "--duration", "25"]] + [command(r["cmd"]) for r in yaml.safe_load((SIM / "config/stacks.yaml").read_text())["event3_vision"]["run"]]:
        P.append(subprocess.Popen(c, env=env, cwd=SIM, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True))
    rclpy.init(); n = Node("check"); T, D = [], []
    n.create_subscription(TFMessage, "/tf", lambda m: [T.append((t.child_frame_id, t.transform.translation.x, t.transform.translation.y, t.transform.translation.z, time.time() - t.header.stamp.sec - 1e-9 * t.header.stamp.nanosec)) for t in m.transforms if t.header.frame_id == "camera"], 50)
    n.create_subscription(AprilTagDetectionArray, "/detections", lambda m: D.append((time.time(), len(m.detections))), 10); t0 = time.time()
    while time.time() - t0 < 14: rclpy.spin_once(n, timeout_sec=.1)
finally:
    for p in P:
        if p.poll() is None: os.killpg(p.pid, signal.SIGINT)
X = np.array([t[1:] for t in T]); print(f"frames {len(D)} at {len(D)/max(D[-1][0]-D[0][0],1e-6) if D else 0:.1f} Hz, with a tag {sum(k > 0 for _, k in D)}, frames named {sorted({t[0] for t in T})}")
assert len(X), "no tag in /tf"; z = X[:, 2].mean(); print(f"distance {z:.4f} m, truth {d} m, sideways {X[:, 0].mean():+.4f} m, delay from exposure to pose {1e3*np.median(X[:, 3]):.0f} ms"); assert abs(z - d) < .01 and abs(X[:, 0].mean()) < .005; print("PASS")
