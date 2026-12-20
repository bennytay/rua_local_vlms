#!/usr/bin/env bash
# Teacher scoring + one Semi-OPD training round (A100 80GB pod).
#   HF_REPO=... MAX_MINUTES=900 INIT=checkpoints/sft/final ROLLOUTS=runs/semi_opd/s0/r1/rollouts \
#     OUT=checkpoints/semi_opd/s0/r1 SEED=0 bash infra/runpod/score_and_distill.sh
source "$(dirname "$0")/common.sh"
: "${INIT:?}" "${ROLLOUTS:?}" "${OUT:?}" "${SEED:=0}"
spend_guard "$OUT"
bash infra/setup_gpu.sh && SGLANG=1 bash infra/setup_gpu.sh
sync_down "$ROLLOUTS" data/neso18k/teacher_prefix.json
[[ "$INIT" == checkpoints/* ]] && sync_down "$INIT"
serve molinx-ai/Neso-27B 30000 0.85
.venv/bin/rua -o seed="$SEED" teacher score --episodes "$ROLLOUTS" --output "$ROLLOUTS/../scored" \
  --url http://127.0.0.1:30000
unserve 30000
.venv/bin/rua -o distill.seed="$SEED" train distill --samples "$ROLLOUTS/../scored" --init "$INIT" --output "$OUT"
sync_up "$OUT/final" "$ROLLOUTS/../scored/scoring_stats.json"
pod_stop
