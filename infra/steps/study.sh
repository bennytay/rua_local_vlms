#!/usr/bin/env bash
# Everything up to the SFT result, on one A100 80GB: the pilot, then all teacher runs, SFT and the tests.
# Stops with code 3 after the pilot if the student learned nothing. Resumes if run again.
source "$(dirname "$0")/common.sh"
step() { echo "=== $1 $(date -u +%H:%M)"; bash "infra/steps/$1.sh"; }

simulator
sam3 start 0
rua check --live   # a scripted episode with the real SAM 3, before anything slow
CONFIG=configs/pilot.yaml step pilot
step teacher
step sft
step eval
