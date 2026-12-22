#!/usr/bin/env bash
# Fine-tune the 2B on the clean turns of the teacher's successful runs. One A100 80GB.
# Resumes from last/ if run again.
source "$(dirname "$0")/common.sh"
SAMPLES=$(setting sft.samples)
compgen -G "$SAMPLES/*.parquet" >/dev/null || rua samples
rua lengths
rua train sft
