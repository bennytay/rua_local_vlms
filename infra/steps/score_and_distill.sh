#!/usr/bin/env bash
# Semi-OPD, part 2: the teacher scores what the student wrote, then the student trains on the scores.
# One A100 80GB. Each part is skipped if it is done.
source "$(dirname "$0")/common.sh"
: "${INIT:=$(setting sft.output)/final}"
SCORED=$(setting distill.scored)
if [ ! -f "$SCORED/scoring_stats.json" ]; then
  rm -rf "$SCORED"
  serve $TEACHER $TEACHER_PORT $SCORE_FRAC
  rua score --url http://127.0.0.1:$TEACHER_PORT
  unserve $TEACHER_PORT
fi
[ -f "$(setting distill.output)/final/trainer_state.json" ] || rua train distill --init "$INIT"
