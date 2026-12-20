#!/usr/bin/env bash
# Evaluate one checkpoint on LIBERO-Spatial, LIBERO-PRO Spatial and LIBERO-plus Spatial. Resumes if re-run.
#   CKPT=checkpoints/sft/final LABEL=sft bash infra/steps/eval.sh
source "$(dirname "$0")/common.sh"
: "${CKPT:?}" "${LABEL:?}"
serve "$CKPT" 30001 0.85
for B in libero_spatial libero_pro_spatial; do
  $SIM eval --policy sglang:http://127.0.0.1:30001 --template-model "$CKPT" --label "$LABEL" --benchmarks $B
done
$SIM_PLUS eval --policy sglang:http://127.0.0.1:30001 --template-model "$CKPT" --label "$LABEL" \
  --benchmarks libero_plus_spatial
