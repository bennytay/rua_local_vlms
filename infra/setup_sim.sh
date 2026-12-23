#!/usr/bin/env bash
# Fast-RUA's harness and its LIBERO simulator, both at pinned versions. The harness's own script does the
# simulator: a separate Python 3.11 with robosuite 1.5.2 and mujoco 3.3.0, and 617 MB of LIBERO assets.
# Linux with EGL, or OSMesa for CPU rendering. Safe to run again.
# HARNESS_ONLY=1 stops before LIBERO: all the real arm needs, on a Mac too.
set -euo pipefail
cd "$(dirname "$0")/.."
FAST_RUA_COMMIT=5fcb7f31287f9276d87aa2b83fcdd54bbccd96e1   # github.com/roboterax/Fast-RUA main, 2026-12-22
[ "${HARNESS_ONLY:-0}" = 1 ] || command -v uv >/dev/null || pip install -q uv
DIR=third_party/Fast-RUA
[ -d $DIR/.git ] || git clone -q --filter=blob:none https://github.com/roboterax/Fast-RUA.git $DIR
[ "$(git -C $DIR rev-parse HEAD)" = $FAST_RUA_COMMIT ] || {
  git -C $DIR fetch -q origin $FAST_RUA_COMMIT && git -C $DIR checkout -q $FAST_RUA_COMMIT; }
[ "${HARNESS_ONLY:-0}" = 1 ] && exit 0
uv python install -q 3.11
BASE_PY=$(uv python find 3.11) bash $DIR/harness/scripts/setup/setup_libero.sh
