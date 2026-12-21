#!/usr/bin/env bash
# Optional, after the cost test: the same SFT and teacher-scoring throughput runs on another GPU
# (e.g. H100), to see whether its higher hourly price buys more than proportionally faster work.
# Writes runs/cost_test/probe_<GPU_NAME>.json.
source "$(dirname "$0")/common.sh"
: "${GPU_NAME:?}"
OUT=runs/cost_test; P=$OUT/probe_$GPU_NAME; rm -rf $P; mkdir -p $P
serve molinx-ai/Neso-27B 30000 $SCORE_FRAC
$RUA teacher score --episodes $OUT/student_rollouts --output $P/scored \
  --prefix data/neso18k_test/teacher_prefix.json --url http://127.0.0.1:30000
unserve 30000
$RUA train sft --samples data/neso18k_test_samples --output $P/sft --max-steps 30
$RUA -o sft.gradient_checkpointing=false train sft --samples data/neso18k_test_samples --output $P/sft_nockpt \
  --max-steps 30 || true
$RUA cost measure --scoring $P/scored/scoring_stats.json --sft-log $P/sft/train_log.jsonl \
  $P/sft_nockpt/train_log.jsonl --output $P.json
rm -rf $P/sft/final $P/sft_nockpt/final
