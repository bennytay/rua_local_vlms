#!/usr/bin/env bash
# Step 1: SFT warm start on all of Neso-18K. One A100 80GB pod (~15-25 h by the plan's estimate).
#   HF_REPO=... MAX_MINUTES=1600 bash infra/runpod/sft.sh
source "$(dirname "$0")/common.sh"
spend_guard checkpoints/sft
bash infra/setup_gpu.sh
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('molinx-ai/Neso-18K', repo_type='dataset', local_dir='data/neso18k_raw')"
.venv/bin/rua neso18k convert "data/neso18k_raw/data" data/neso18k
.venv/bin/rua samples build data/neso18k --output data/neso18k_samples
rm -rf data/neso18k_raw   # 45 GB; the converted copy is all later steps need
sync_up data/neso18k/teacher_prefix.json
.venv/bin/rua train sft --samples data/neso18k_samples --output checkpoints/sft
sync_up checkpoints/sft/final
pod_stop
