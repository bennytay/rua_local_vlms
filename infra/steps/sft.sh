#!/usr/bin/env bash
# Step 1: SFT warm start on all of Neso-18K (one A100 80GB). Safe to re-run after a preemption or
# time limit: conversion and sample building are skipped when done, training resumes from last/.
source "$(dirname "$0")/common.sh"
if [ ! -f data/neso18k_samples/.done ]; then
  .venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('molinx-ai/Neso-18K', repo_type='dataset', local_dir='data/neso18k_raw')"
  $RUA neso18k convert data/neso18k_raw/data data/neso18k
  rm -rf data/neso18k_samples
  $RUA samples build data/neso18k --output data/neso18k_samples
  touch data/neso18k_samples/.done
  rm -rf data/neso18k_raw   # 45 GB; the converted copy is all later steps need
fi
$RUA train sft --samples data/neso18k_samples --output checkpoints/sft
