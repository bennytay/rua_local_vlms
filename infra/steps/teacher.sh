#!/usr/bin/env bash
# Everything the 27B plays: its training runs, then its own test. One A100 80GB, with SAM 3 beside it.
# Resumes if run again: finished episodes are kept. TEACHER_TEST=0 leaves out the test.
source "$(dirname "$0")/common.sh"
start_playing $TEACHER $TEACHER_PLAY_FRAC
rua collect --model $PLAYER $ONLY
[ "${TEACHER_TEST:-1}" = 0 ] || rua eval --model $PLAYER --label teacher $ONLY
rua lengths
