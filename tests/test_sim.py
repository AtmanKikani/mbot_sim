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


def test_maze_settings():
    g = mazes.generate; a = g(7); b = g(7, "tags=6", "standing=1"); assert a["walls"] == b["walls"] and a["start"] == b["start"] and len(b["tags"]) == 6 and all("stand" in t for t in b["tags"])       # tags leave the walls alone
    assert not any("stand" in t for t in g(7, "standing=0")["tags"]) and sum("stand" in t for t in a["tags"]) == 2
    for s in range(8):
        q = g(s, "width=5-6", "height=4", "loops=2", "tag_ids=11,12,15,20"); assert q["maze"]["loops"] == 2 and q["maze"]["width"] in (5, 6) and {t["id"] for t in q["tags"]} == {11, 12, 15, 20} and len(mazes.cells_of({k: v for k, v in q.items() if k != "cells"})) == q["maze"]["cells"]
    assert g(3, "hard") == mazes.from_name("maze:hard:3") and g(3, "hard", "width=9")["maze"]["width"] == 9        # later words win
    s = Sim(g(2, "cell_size=0.8"), lidar=False); assert s.p["arena"]["maze_cell"] == .8; s.close()


@pytest.mark.parametrize("word", ["colour=3", "width=6-3", "loops=1.5", "nope", "tags=12", "gap=0.45", "fill=abc"])
def test_wrong_maze_settings_are_refused(word):
    with pytest.raises(ValueError): mazes.generate(1, word)


@pytest.mark.parametrize("high", [False, True])
def test_standing_tag_is_seen_and_solid(high):
    spec = dict(name="t", event=2, start=[1, 1, 0], walls=[[0, 0, 3, 0], [3, 0, 3, 2], [3, 2, 0, 2], [0, 2, 0, 0]], tags=[dict(id=5, pose=[1.6, 1, 180], stand=[.10, .25 if high else .15, .01])])
    s = Sim(spec, camera=True); ms = s.advance(1.0); sc = [m.data["ranges"] for m in ms if m.topic == "scan"][-1]; im = [m.data for m in ms if m.topic == "image"][-1]; a = -math.pi + np.arange(1080) * 2 * math.pi / 1079 + 3.14159
    ahead = np.median(sc[(np.abs(np.angle(np.exp(1j * a))) < .05) & np.isfinite(sc)]); assert abs(ahead - (.376 if high else 1.24)) < .03            # tall board: the lidar stops at it; low: sees the wall behind
    import cv2; im = im if isinstance(im, np.ndarray) else im["image"]; assert [d[0] for d in apriltags.detect(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) if im.ndim == 3 else im, s.cam.K)] == [5]
    for _ in range(150): s.cmd_vel(.2, 0); s.advance(.02)
    assert "tag_stand" in s.hits and s.pose()[0] < .376; s.close()


def test_one_turn_counts_for_the_tag_whose_turn_it_is():
    walls = [[0, 0, 3, 0], [3, 0, 3, 2], [3, 2, 0, 2], [0, 2, 0, 0]]; s = Sim(dict(name="t", event=2, start=[1, 1, 0], walls=walls, tags=[dict(id=8, pose=[1.55, 1, 180], stand=[.1, .15, .01]), dict(id=2, pose=[.45, 1, 0], stand=[.1, .15, .01])]), lidar=False)
    R = score.Referee(s)                                    # looks at 8 first, but 2 is next in the order
    def turn(n):
        for _ in range(int(n * 2 * math.pi / 2.0 / .02) + 10): s.cmd_vel(0, 2.0); s.advance(.02); R.update()
    turn(1); assert R.visits == [2]; turn(1.1); assert R.visits == [2, 8]; s.close()
