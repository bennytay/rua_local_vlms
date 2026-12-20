#!/usr/bin/env bash
# Step 1b: SFT warm start on all of Neso-18K (one A100 80GB). Needs prepare_data.sh first.
# Safe to re-run after a preemption or time limit: training resumes from checkpoints/sft/last/.
source "$(dirname "$0")/common.sh"
[ -f data/neso18k_samples/.done ] || { echo "run infra/steps/prepare_data.sh first" >&2; exit 1; }
$RUA train sft --samples data/neso18k_samples --output checkpoints/sft
