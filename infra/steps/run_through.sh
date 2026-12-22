#!/usr/bin/env bash
# Every step of the study on one task with tiny counts (configs/smoke.yaml), on one A100 80GB. Proves the
# pipeline works on real models before the real run is paid for, and measures the speeds that its
# price is estimated from. Outputs go to *smoke* folders. Resumes if run again.
export CONFIG=configs/smoke.yaml TASKS=0
source "$(dirname "$0")/common.sh"
step() { echo "=== $1"; bash "infra/steps/$1.sh"; }

simulator
sam3 start 0
rua check --live
step teacher
step sft
step eval
step practice
step score_and_distill
rua cost measure
CONFIG=configs/study.yaml rua cost project | tee runs/projection.md
