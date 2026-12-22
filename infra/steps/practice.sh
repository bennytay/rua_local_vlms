#!/usr/bin/env bash
# Semi-OPD, part 1 (only if SFT falls short): the SFT student plays training layouts. A 24 GB GPU is enough.
#   INIT=checkpoints/sft/final bash infra/steps/practice.sh
source "$(dirname "$0")/common.sh"
start_playing "${INIT:=$(setting sft.output)/final}" $STUDENT_PLAY_FRAC
rua practice --model $PLAYER $ONLY
