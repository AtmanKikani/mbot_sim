# mbot_sim: guide for agents

Simulator of the team 5 AM MBot for the three botlab events. Read `README.md` for the interface, accuracy and what is only assumed. This page is how to work with it.

**Every session, in bash:** `cd /home/aechmon/mbot_home/mbot_sim && source env.sh`

| To do this | Run |
|---|---|
| Build after the robot code changed | `flock /tmp/mbot_sim.lock scripts/build_ws.sh` |
| Test and score code over many runs | `flock /tmp/mbot_sim.lock python tools/run_scenarios.py event1_raceline --seeds 0-9 --level 1 -j 5` |
| Event 2 on random mazes | `... run_scenarios.py event2_explore --worlds maze:0-9 maze:hard:0-4 maze1 maze2 --maze tags=6 -j 4` |
| See a maze without launching it | `python -m mbot_sim.mazes maze:7 width=6 loops=2 standing=1` |
| One world, live, to start nodes by hand | `python -m mbot_sim.ros_node --world maze:7 --level 1` (`--viewer` only with a screen, `--camera`, `--forklift`) |
| Check the simulator itself | `python -m pytest -q` (30 s) |

**Where to change things**
- Which nodes run: `config/stacks.yaml`. Add the Event 2 or 3 nodes there. A new ROS package also needs a `link` line in `scripts/build_ws.sh`.
- Maze size, loops, tags, presets: `config/mazes.yaml`. Robot, sensor and arena numbers: `config/robot.yaml` (`[A]` = assumed, not measured), or `--set key=value` for one run.

**Reading results:** the last line printed is the results folder: `summary.csv`, then per run `score.json` and `*.log`.
- ROS runs are real time: 10 minutes of exploring takes 10 minutes. Run long ones in the background. Keep `-j` at 5 or less, one batch at a time (`flock`).
- That holds across copies of this folder too: every `run_scenarios.py` uses ROS domains 80 and up, so two at once corrupt each other.
- Do not trust the timing of runs marked `STALLED` or `BEHIND`. `CRASHED` names the node that died.
- Vary `--seeds` at `--level 1` before calling something better. One run proves little.

**Working on the simulator itself**
- Before new work, read `~/mbot_home/SIM_REQUESTS.md` if it exists, and mark what is done.
- Finished and tests pass: add a `CHANGELOG.md` entry (what changed, how to use it, whether old results still compare), commit, tag `sim-v<n>`, push `main` and the tag. Never tag unfinished work.

**Rules**
- Do not edit `mbot_ros_labs`, `mbot_ws` or `mbot_firmware_ros` here: they are copies, the Pi has the originals.
- `/ground_truth/*` and `mbot_sim/skills.py` are for scoring and reference. Robot code must never use them.
- Standing tags are below the lidar by default: only the camera sees them (`stand_height=0.25` changes that).
- Do not tune a parameter to make a result look good. Change it when there is a measurement, and write the source next to it.
- Apart from such a release, commit or push only when Atman asks.
