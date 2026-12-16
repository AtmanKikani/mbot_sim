# mbot_sim: the team 5 AM MBot in MuJoCo

A stand-in for the robot: it replaces the **firmware, lidar driver and camera node** and nothing else. Your own nodes run unmodified against the
same topics, types, rates, QoS and delays. It covers the three 2026 botlab events and scores every run with the course's rules, from ground truth.

![Event 3](docs/event3.png)

## Quick start
```bash
cd /home/aechmon/mbot_home/mbot_sim && source env.sh        # bash; needed in every terminal. Private ROS domain 77, localhost only
python tools/run_scenarios.py event1_raceline --seeds 0-19 --level 1 -j 5     # 20 plausible robots, your real C++ controller
python tools/run_scenarios.py event1_accuracy --seeds 0-7  --level 1 -j 4     # with your SLAM building the map
python tools/run_scenarios.py event2_explore  --worlds maze:0-9 maze1 maze2 --level 1 -j 4
python -m mbot_sim.ros_node --world maze:7 --level 1 --viewer                 # one world, live, then start any of your nodes yourself
```
New machine: `bash scripts/setup_env.sh` (no root). After changing code in `mbot_ros_labs` or `mbot_ws`: `bash scripts/build_ws.sh` (it symlinks
the sources and never writes into them). Results go to `results/<time>_<stack>/`: `summary.csv`, and per run `score.json`, `map.npz` and all logs.

- **What to run** against the simulator is listed in `config/stacks.yaml`. Add your explorer or Event 3 node there.
- **Worlds:** `event1`, `event3`, `maze1`, `maze2`, `cp1_maze`, `open`, `maze:<seed>` or `maze:<preset>:<seed>` (random Event 2 mazes, see below), or your own `.yaml` like those in `layouts/`.
- **Randomisation `--level`:** 0 = the nominal robot, 1 = expected spread, 2 = stress. The seed fixes everything the simulator draws. ROS timing still varies a little.
- **Event 2 Level 3:** `--start X Y DEG` (in cells) puts the robot somewhere unknown; odometry still starts at 0.
- **One setting:** `--set battery.idle=10.9 lidar.period=0.1`. All of them are in `config/robot.yaml`, each with its source.
- Keep `-j` at 5 or less for real-time ROS runs. A run that fell behind or stalled says so; do not trust its timing.

## Random mazes for Event 2
Everything is tunable: size, outline, inside walls, number of loops, cell size, crookedness, and the AprilTags (how many, IDs, size, height, on walls or standing on
the floor). All settings with their defaults and presets are in `config/mazes.yaml`. The same seed and settings always give the same maze.
```bash
python -m mbot_sim.mazes maze:7 width=6 loops=2 tags=5 standing=1                        # only print it
python -m mbot_sim.ros_node --world maze:7 --maze width=6 loops=2 tags=5 --viewer         # launch it
python tools/run_scenarios.py event2_explore --worlds maze:easy:0-4 maze:hard:0-4 --maze tags=6 -j 4      # presets, plus own settings for all of them
```
- A value is a number or a range (`width=4-6`), from which each seed draws. Presets: `easy large loopy open wall_tags standing_tags hard`. Later words win.
- **Standing tags** sit on their own solid board. By default it is lower than the lidar, so **only the camera sees it**: `stand_height=0.25` makes it visible to the lidar.
  Their size and the 50/50 split with wall tags are assumptions. Bumping one is reported as a `tag_stand` hit.
- The generator leaves `gap` (0.30 m) to pass each standing tag, and a spot from which every tag can be seen. Checked by a perfect driver (`tools/demo_event2.py`, 2026-12-16, `docs/event2_maze_sweep.txt`):
  958 of 960 patrols complete without contact over 8 kinds of maze; both misses were `hard` at level 1, where the random post shifts close the viewing spot.
- `score.json` and `summary.csv` record what was generated (`maze.loops`, `maze.cells`, ...), so results can be sorted by difficulty.

## Interface
| Published as on the robot | |
|---|---|
| `/odom /gyrodom /tf` 18/18/36 Hz, `/imu /motor_vel` 72 Hz, `/encoders /motor_pwm` 36 Hz, `/battery_adc` 3 Hz | computed by **your firmware's own C code** (heading filter, desaturation, wheel PID) |
| `/scan` 7.6 Hz, `/camera/image_raw` + `/camera/camera_info` 10 Hz (`--camera`) | |
| Only in the simulator | `/ground_truth/{odom,path,crates,map}`, `/forklift/height` |

Subscribed: `/cmd_vel`, `/motor_vel_cmd`, `/motor_pwm_cmd`, `/forklift/height_cmd` (Float64, m, 0 to 0.147; **placeholder**: rename it when the real forklift topic exists).
Services: `/reset_odometry`, `/lidar_power`, `/sim/reset`, `/sim/score`.

**Without ROS**, 15 times faster than real time: `from mbot_sim.sim import Sim`; see `mbot_sim/skills.py` for complete Event 2 and 3 runs.

## How close is it to the robot? (2026-12-16)
The six real Event 1 runs, replayed with the same binaries and parameters at the logged battery voltage (`tools/validate_event1.py`):

| Run | Used to fit the motors? | Robot | Simulator (5 runs) |
|---|---|---|---|
| precise | no | 44.5 s | 44.3 s |
| race, 0.5 m/s | no | 15.9 s | 15.7 s |
| race, full speed | no | 15.4 s | 15.4 s |
| racing line, 60 % | no | 16.98 s | 17.08 s |
| racing line, 8 cm | yes | 11.01 s | 11.02 s |
| racing line, 5 cm, fast | yes | 9.99 s | 9.96 s |

| Check | Robot | Simulator | Tool |
|---|---|---|---|
| End pose by odometry, the last two runs | (-0.4, 4.5) cm -9.3 deg; (0.7, 4.2) cm -14.0 deg | (-0.9, 4.2) -9.4; (0.2, 3.9) -13.6 | `validate_event1.py` |
| Wheel speed through a race | | rms error 1.7 to 1.8 cm/s | `validate_drive.py` |
| Taped 2 m straight at 0.3 m/s | 2.019 m, -5.3 cm, -2.8 deg | 2.016 m, -1.1 cm, -1.0 deg | `validate_straights.py` |
| Lidar noise up to 0.5 m; at 0.75 to 1 m | 0.5 to 0.55; 0.85 to 1.0 mm | 0.5 to 0.7; 1.0 mm | `validate_lidar.py` |
| Lidar dropout | 4 to 7 %, in fixed patches | 4 to 7 %, in fixed patches | `validate_lidar.py` |

**Known differences:** the race at 0.5 m/s ended 3.1 cm off by odometry on the robot and 1.0 cm here. In a race open-loop heading ends 6 to 9 deg short of the robot's
(the robot turned 0.9 % more than its wheels say, probably tyre scrub). The pull to the right on straights varies more on the robot than the nominal model shows; level 1 covers it.

## What is assumed, most important first
Marked `[A]` in `config/robot.yaml`. Measure these, enter them, and Events 2 and 3 become as trustworthy as Event 1.

| Not measured | Why it matters |
|---|---|
| Camera calibration, tilt, latency | all tag distances; no real image has been compared with the simulator yet |
| Crate mass, friction, real slot height; forklift mass and lift speed | pick-up tolerance, tipping, Event 3 time |
| Lidar height, wall height, cone height | here the lidar sees walls but not cones |
| Event 3 crate positions | read off the course picture; the page says they may change |
| Robot mass and centre of mass | tipping and slip. Acceleration is already right, because it was fitted |
| The "Excellent/Good/OK" map limits | people judge the map; ours are stand-ins in `mbot_sim/score.py` |

## Files
`mbot_sim/`: `sim.py` physics loop and sensors, `firmware.py` + `csrc/` your firmware's C code, `mjcf.py` model, `camera.py`, `apriltags.py`, `layout.py`, `mazes.py`, `score.py` referee,
`skills.py` ground-truth drivers (cheats, for reference), `ros_node.py`. `tools/`: `fit_*` (parameters from your bags), `validate_*`, `check_vision_ros.py`, `fork_tolerance.py`, `demo_event{2,3}.py`.
Tests: `python -m pytest` (25 s).
