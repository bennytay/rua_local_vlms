#!/usr/bin/env bash
# Test 2B models on the same starts as the teacher, one after another. A 24 GB GPU is enough.
#   EVALS="untrained=Qwen/Qwen3.5-2B sft=checkpoints/sft/final" bash infra/steps/eval.sh
# Resumes if run again: finished episodes are kept.
source "$(dirname "$0")/common.sh"
: "${EVALS:=untrained=$STUDENT sft=$(setting sft.output)/final}"
for PAIR in $EVALS; do
  start_playing "${PAIR#*=}" $STUDENT_PLAY_FRAC
  rua eval --model $PLAYER --label "${PAIR%%=*}" $ONLY
  stop_playing
done
rua report
