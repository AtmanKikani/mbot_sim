# Changelog

Each tag is a finished, tested state. "Comparable" says whether results from before it can be set against results from after it.

## sim-v2 (2026-12-16)
First tag; compared with commit `512e059`, the first version on GitHub.

**New**
- **Random Event 2 mazes are tunable:** size, outline, inside walls, loops, cell size, crookedness, and the AprilTags. Settings and presets
  (`easy large loopy open wall_tags standing_tags hard`) are in `config/mazes.yaml`.
- **AprilTags can stand on the floor** on their own solid board; half of them do by default. The default board (15 cm, assumed) is lower than the lidar, so only the
  camera sees it. Running into one is a new hit type, `tag_stand`.
- The generator leaves room to pass every standing tag and a spot from which each tag can be seen.
- `score.json` and `summary.csv` record the maze (`maze.loops`, `maze.cells`, `maze.settings`, ...).
- `CLAUDE.md`: one-page guide for agents.

**How to use it**
```bash
python -m mbot_sim.mazes maze:7 width=6 loops=2 tags=5                                   # print a maze
python -m mbot_sim.ros_node --world maze:7 --maze loopy tags=5 --level 1                 # launch it
python tools/run_scenarios.py event2_explore --worlds maze:0-9 maze:hard:0-4 --maze tags=6 -j 4
```
`maze:<seed>` still works as before.

**Fixed**
- Event 2 referee: with two tags within reach of one spot, a 360 could be credited to the wrong one. It now counts for the tag that is next in order.
- Event 2 referee: a 360 could be missed when the robot stopped about 15 cm from where the tag first came into view.

**Comparable with older results?**
| Results | Comparable |
|---|---|
| Event 1, Event 3, `maze1`, `maze2`, `cp1_maze`, `open` | **Yes.** Same seed gives identical motion and lidar scans (checked at levels 0 and 1, one seed) |
| `maze:<seed>`: walls and nominal start | **Same** (500 seeds checked) |
| `maze:<seed>`: tags | **No.** Different IDs and places, and half of them now stand on the floor |
| `maze:<seed>` at level 1 or 2: exact start | **No.** The small placement error is drawn differently; same size of spread |
| Event 2 patrol points and `tags_visited` | **No.** The referee changed |
| Map and pose-return points | Rules unchanged. Standing tags with `stand_height` above the lidar (0.184 m) count as walls in the true map |

`maze:<seed>` with `standing=0` puts all tags on walls again, but not in the old places. For the old behaviour, check out `512e059`.

**Tested:** 82 tests pass. A driver that knows the true map completed 958 of 960 patrols over 8 kinds of maze (`docs/event2_maze_sweep.txt`). Not tested: an explorer or planner, as ours are still stubs.
