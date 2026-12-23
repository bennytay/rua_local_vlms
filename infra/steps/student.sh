#!/usr/bin/env bash
# What is left once the teacher has played: SFT, then the tests, the most useful first, so that a run cut
# short loses the least. GRIPPER_ONLY=1 adds the test with only the gripper camera. Resumes if run again.
source "$(dirname "$0")/common.sh"
step() { echo "=== $1 $(date -u +%H:%M)"; bash "infra/steps/$1.sh"; }

step sft
until [ -f logs/installed ]; do   # infra/runpod/run.sh with TRAIN_FIRST=1 is still installing the players
  [ ! -f logs/install_failed ] || { echo "an install failed; see logs/install_*.log" >&2; exit 1; }
  sleep 5
done
EVALS="sft=$(setting sft.output)/final" step eval
[ "${GRIPPER_ONLY:-0}" = 0 ] || step gripper_only
EVALS="untrained=$STUDENT" step eval
