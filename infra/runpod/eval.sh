#!/usr/bin/env bash
# Evaluate one checkpoint on LIBERO-Spatial, LIBERO-PRO Spatial and LIBERO-plus Spatial (RTX 4090 pod).
#   HF_REPO=... MAX_MINUTES=900 CKPT=checkpoints/sft/final LABEL=sft bash infra/runpod/eval.sh
source "$(dirname "$0")/common.sh"
: "${CKPT:?}" "${LABEL:?}"
spend_guard "runs/eval/$LABEL"
bash infra/setup_gpu.sh && SGLANG=1 bash infra/setup_gpu.sh && PLUS=1 bash infra/setup_sim.sh
[[ "$CKPT" == checkpoints/* ]] && sync_down "$CKPT"
serve "$CKPT" 30001 0.85
for B in libero_spatial libero_pro_spatial; do
  $RUA_PY_LIBERO -m rua_vlm.cli eval --policy sglang:http://127.0.0.1:30001 --template-model "$CKPT" --label "$LABEL" --benchmarks $B
done
$RUA_PY_LIBERO_PLUS -m rua_vlm.cli eval --policy sglang:http://127.0.0.1:30001 --template-model "$CKPT" --label "$LABEL" \
  --benchmarks libero_plus_spatial
unserve 30001
sync_up "runs/eval/$LABEL"
pod_stop
