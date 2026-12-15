# source /path/to/mbot_sim/env.sh   -> ROS 2 Jazzy + MuJoCo + the built robot code. Nothing outside mbot_home is touched.
_SIM="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
# Drop any other ROS (e.g. /opt/ros/humble from ~/.bashrc): mixing distros breaks message loading.
unset ROS_LOCALHOST_ONLY AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH ROS_DISTRO ROS_VERSION ROS_PYTHON_VERSION PYTHONPATH LD_LIBRARY_PATH PYTHONHOME
export PATH="$(printf %s "$PATH" | tr ':' '\n' | grep -vE '/opt/ros|anaconda3|/mbot_sim/.env' | paste -sd:)"
export CONDA_PREFIX="$_SIM/.env" CONDA_DEFAULT_ENV="$_SIM/.env" PYTHONNOUSERSITE=1
export PATH="$_SIM/.env/bin:$PATH"
for _f in "$_SIM"/.env/etc/conda/activate.d/*.sh; do [ -r "$_f" ] && . "$_f"; done; unset _f
export PIP_CACHE_DIR="$_SIM/.cache/pip" ROS_LOG_DIR="$_SIM/.cache/ros_log" MPLCONFIGDIR="$_SIM/.cache/mpl"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
# Localhost only and a private domain, so the sim can never command the real robot or be driven by it.
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST ROS_DOMAIN_ID="${MBOT_SIM_DOMAIN:-77}"
export MBOT_HOME="$(dirname "$_SIM")" MBOT_SIM="$_SIM"
[ -r "$_SIM/ws/install/local_setup.bash" ] && [ -n "$BASH_VERSION" ] && . "$_SIM/ws/install/local_setup.bash"
export PYTHONPATH="$_SIM${PYTHONPATH:+:$PYTHONPATH}"
# CycloneDDS, not the default Fast DDS. 30 races each on 2026-12-16: on Fast DDS publish(/odom) froze for ~0.3 s in 18 and the
# controller got no data in 4; on Cyclone 0 and 0. Cause inside Fast DDS not identified (not the queue length, not shared memory).
# With the camera it is the other way round: Cyclone lost nearly all 0.9 MB images to best-effort subscribers such as apriltag_ros,
# Fast DDS none. run_scenarios.py chooses by itself; by hand: RMW_IMPLEMENTATION=rmw_fastrtps_cpp for every node of a camera run.
export RMW_IMPLEMENTATION=${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}
