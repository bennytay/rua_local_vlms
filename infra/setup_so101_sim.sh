#!/usr/bin/env bash
# The SO-101's official model, for the simulated arm (`rua so101 play --sim`) and its test. The real arm
# doesn't need it. On Linux without a screen MuJoCo also needs OSMesa: apt install libosmesa6
set -euo pipefail
cd "$(dirname "$0")/.."
SO_ARM100_COMMIT=141aea7bcac2744d92998e30268c413202a56f96   # github.com/TheRobotStudio/SO-ARM100 main, 2026-12-23
DIR=third_party/SO-ARM100
if [ ! -d $DIR/.git ]; then
  git clone -q --filter=blob:none --sparse https://github.com/TheRobotStudio/SO-ARM100.git $DIR
  git -C $DIR sparse-checkout set Simulation/SO101
fi
[ "$(git -C $DIR rev-parse HEAD)" = $SO_ARM100_COMMIT ] || {
  git -C $DIR fetch -q origin $SO_ARM100_COMMIT && git -C $DIR checkout -q $SO_ARM100_COMMIT; }
[ -x "$(command -v uv)" ] && uv pip install -q "mujoco>=3.3" || python -m pip install -q "mujoco>=3.3"
