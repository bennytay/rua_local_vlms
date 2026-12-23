#!/usr/bin/env bash
# One Semi-OPD round on top of SFT: practice, the teacher's scores, training, then the same tests. One A100
# 80GB, with both models downloaded. Resumes if run again.
source "$(dirname "$0")/common.sh"
step() { echo "=== $1 $(date -u +%H:%M)"; bash "infra/steps/$1.sh"; }

step practice
step score_and_distill
EVALS="semi_opd=$(setting distill.output)/final" step eval
rua report --student semi_opd
