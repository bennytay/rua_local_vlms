#!/usr/bin/env bash
# Is it worth paying for the whole study? Trains the 2B on the first 100 teacher runs and tests it 50 times.
# The runs count towards the study's ~500. Exits with code 3 if the 2B solves 5% or less.
export CONFIG=${CONFIG:-configs/pilot.yaml}
source "$(dirname "$0")/common.sh"
PASSED=$(setting eval.output)/passed
[ ! -f "$PASSED" ] || { echo "the pilot has already passed"; exit 0; }
TEACHER_TEST=0 bash infra/steps/teacher.sh
bash infra/steps/sft.sh
EVALS="sft=$(setting sft.output)/final" bash infra/steps/eval.sh
rua gate
mkdir -p "$(dirname "$PASSED")"; touch "$PASSED"
