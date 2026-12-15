"""python -m pytest -q tests      (about a minute; the ROS checks are tools/validate_event1.py and tools/check_vision_ros.py)"""
import math, sys
from pathlib import Path
import numpy as np, pytest
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "tools")]
from mbot_sim import apriltags, mazes, score, skills
from mbot_sim.sim import Sim


def test_parked_robot_stays_put():
    s = Sim("open", lidar=False); s.advance(.5); p = s.pose(); s.advance(20); assert np.abs(s.pose() - p).max() < 1e-5; s.close()


def test_same_seed_same_run():
    def run(seed):
        s = Sim("event1", seed=seed, level=1.0); X = []
        for _ in range(100): s.cmd_vel(.3, .4); X += [m.data["ranges"] for m in s.advance(.02) if m.topic == "scan"]
        p = s.pose(); s.close(); return p, np.array(X)
    a, b, c = run(3), run(3), run(4); assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and not np.array_equal(a[0], c[0])


def test_taped_straight():
    from validate_straights import straight
    q = straight(.3, .5, .5, 9.93); assert abs(q[0] - 2.019) < .015 and abs(q[2]) < 5            # robot: 2.019 m, -2.8 deg


def test_rates():
    s = Sim("event1"); n = {}
    for m in s.advance(10): n[m.topic] = n.get(m.topic, 0) + 1
    s.close(); assert abs(n["odom"] / 10 - 18) < 1 and abs(n["imu"] / 10 - 72) < 3 and abs(n["scan"] / 10 - 7.6) < .4


def test_scan_shows_the_walls_where_they_are():
    s = Sim("event1"); s.advance(1); sc = [m.data["ranges"] for m in s.advance(.5) if m.topic == "scan"][-1]; a = -math.pi + np.arange(1080) * 2 * math.pi / 1079 + 3.14159     # lidar_link is turned by 180 deg
    g = np.isfinite(sc); P = np.c_[sc * np.cos(a), sc * np.sin(a)][g]; S = s.world.segments(); p, d = S[:, :2], S[:, 2:] - S[:, :2]
    t = np.clip(((P[:, None] - p) * d).sum(2) / (d * d).sum(1), 0, 1); e = np.linalg.norm(P[:, None] - p - t[..., None] * d, axis=2).min(1); s.close(); assert np.median(e) < .02 and (e < .05).mean() > .97


@pytest.mark.parametrize("seed", range(60))
def test_mazes(seed):
    a, b = mazes.generate(seed), mazes.generate(seed); assert a == b; ids = [t["id"] for t in a["tags"]]; assert len(set(ids)) == 4; spec = {k: v for k, v in a.items() if k != "cells"}; assert set(mazes.cells_of(spec)) == {tuple(c) for c in a["cells"]}


def test_tag_is_not_mirrored_and_pose_is_right():
    from validate_tags import look
    E, n = look(.30, 30); assert {e[0] for e in E} == {1, 2} and max(abs(e[1]) for e in E) < .003 and max(abs(e[3]) for e in E) < 1       # odd ID on the slot side, even on the closed side


def test_pose_tiers():
    f = lambda x, y, d: score.pose_points(x, y, d, (100, 75, 50, 25)); assert [f(.02, .02, 10), f(.02, .04, 10), f(.02, .02, 20), f(.15, .02, 5), f(.21, 0, 0)] == [100, 75, 50, 25, 0]


def test_map_quality_can_fail():
    s = Sim("event1", lidar=False); from mbot_sim.layout import truth_grid
    occ, free, lo = truth_grid(s.world, .02); g = np.where(occ, 100, np.where(free, 0, -1)).astype(np.int8); s.close()
    assert score.map_quality(s.world, g, .02, lo)["points"] == 100; h = g.copy(); h[:, h.shape[1] // 2:] = -1; assert score.map_quality(s.world, h, .02, lo)["points"] < 50
    assert score.map_quality(s.world, np.kron(g, np.ones((1, 1), np.int8)), .023, lo)["points"] < 100          # 15 % too large


def test_event2_patrol_scores_and_order_matters():
    s = Sim(mazes.generate(5), lidar=False); r = skills.event2(s); q = r.result(); s.close(); assert q["points"] == dict(return_pose=200, map=0, patrol=100, total=300) and not q["hits"]
    r.visits = r.visits[::-1]; assert r.result()["points"]["patrol"] == 0


def test_event3_is_solvable():
    s = Sim("event3", forklift=True, lidar=False); q = skills.event3(s, log=lambda *_: None).result(); s.close(); assert q["points"]["crates"] == 400 and "wall" not in q["hits"] and q["drive_time"] < 600


def test_forks_miss_when_too_far_off():
    from fork_tolerance import trial
    assert trial((0, 0, .006, 0, 0.0)) and not trial((13, 0, .006, 0, 0.0)) and not trial((0, 0, .010, 0, 0.0))
