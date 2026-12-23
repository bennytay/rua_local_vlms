#!/usr/bin/env bash
# Everything up to the SFT result, on one A100 80GB: the pilot, then all teacher runs, SFT and the tests.
# Stops with code 3 after the pilot if the student learned nothing. Resumes if run again.
# PILOT_ONLY=1 ends after the pilot. GRIPPER_ONLY=1 adds the test with only the gripper camera.
source "$(dirname "$0")/common.sh"
step() { echo "=== $1 $(date -u +%H:%M)"; bash "infra/steps/$1.sh"; }

simulator
sam3 start 0
rua check --live   # a scripted episode with the real SAM 3, before anything slow
CONFIG=configs/pilot.yaml step pilot
[ "${PILOT_ONLY:-0}" = 0 ] || exit 0
step teacher
step sft
step eval
[ "${GRIPPER_ONLY:-0}" = 0 ] || step gripper_only
