#!/usr/bin/env bash
# Builds the UNMODIFIED robot packages against the sim env. Sources are symlinked; build products stay in mbot_sim/ws.
set -eo pipefail
cd "$(dirname "$0")/.."; . ./env.sh; mkdir -p ws/src
link() { [ -e "$MBOT_HOME/$1" ] && ln -sfn "$MBOT_HOME/$1" "ws/src/$(basename "$1")" || echo "missing: $1"; }
link mbot_ws/src/mbot_interfaces; link mbot_ws/src/mbot_description; link mbot_ws/src/mbot_navigation
link mbot_ros_labs/src/mbot_nav;  link mbot_ros_labs/src/mbot_slam
cd ws
# The env's Python must win over anything CMake finds on the system
colcon --log-base log build --cmake-args -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE="$CONDA_PREFIX/bin/python" \
  -DBUILD_TESTING=OFF "$@"
