#!/usr/bin/env bash
# Evaluate checkpoints on LIBERO-Spatial, LIBERO-PRO Spatial and LIBERO-plus Spatial, one after
# another on one machine (one start for all models). Resumes if re-run.
#   EVALS="sft=checkpoints/sft/final" bash infra/steps/eval.sh
#   EVALS="semi_opd_s0=checkpoints/semi_opd/s0/r3/final semi_opd_s1=checkpoints/semi_opd/s1/r3/final" bash infra/steps/eval.sh
source "$(dirname "$0")/common.sh"
: "${EVALS:?label=checkpoint pairs}"
for PAIR in $EVALS; do
  LABEL=${PAIR%%=*}; CKPT=${PAIR#*=}
  serve "$CKPT" 30001 0.85
  for B in libero_spatial libero_pro_spatial; do
    $SIM eval --policy sglang:http://127.0.0.1:30001 --template-model "$CKPT" --label "$LABEL" --benchmarks $B
  done
  $SIM_PLUS eval --policy sglang:http://127.0.0.1:30001 --template-model "$CKPT" --label "$LABEL" \
    --benchmarks libero_plus_spatial
  unserve 30001
done
