#!/usr/bin/env bash
# One-time setup on a new machine: conda env in ./.env (about 5 GB), then the robot packages. No root. Needs conda and an NVIDIA/EGL driver.
set -eo pipefail
cd "$(dirname "$0")/.."
export CONDA_PKGS_DIRS="$PWD/.cache/pkgs" PIP_CACHE_DIR="$PWD/.cache/pip" CONDA_REGISTER_ENVS=false
[ -d .env ] || conda env create -p ./.env -f environment.yml --solver libmamba
. ./env.sh; python -m pip install "mujoco==4.1.0"
bash scripts/build_ws.sh
python -m pytest -q tests
