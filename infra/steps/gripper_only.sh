#!/usr/bin/env bash
# Test the trained 2B with one camera on the gripper and no depth, as on the SO-101, on the tasks where the
# bowl and the plate stand on the table. Same starts as in eval.sh, so the two compare one to one.
# Resumes if run again; LABEL=<another name> starts afresh, after a change to the code or the model (MODEL).
source "$(dirname "$0")/common.sh"
start_playing "${MODEL:-$(setting sft.output)/final}" $STUDENT_PLAY_FRAC
rua -o play.gripper_only=true -o eval.held_out_colour_per_task=0 \
  eval --model $PLAYER --label "${LABEL:-sft_gripper_only}" --tasks ${TASKS:-0 1 2 6 8}
stop_playing
rua report
