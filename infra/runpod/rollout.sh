#!/usr/bin/env bash
# Student rollouts for one Semi-OPD round (RTX 4090 pod). Pulls the checkpoint, pushes episodes.
#   HF_REPO=... MAX_MINUTES=600 CKPT=checkpoints/sft/final OUT=runs/semi_opd/s0/r1/rollouts SEED=0 ROUND=1 \
#     EPISODES=1000 bash infra/runpod/rollout.sh
source "$(dirname "$0")/common.sh"
: "${CKPT:?}" "${OUT:?}" "${SEED:=0}" "${EPISODES:=1000}"
spend_guard "$OUT"
bash infra/setup_gpu.sh && SGLANG=1 bash infra/setup_gpu.sh && bash infra/setup_sim.sh
sync_down "$CKPT"
serve "$CKPT" 30001 0.85
# Fresh layouts, never LIBERO's 50 evaluation starts; disjoint per seed and round (ROUND=1..3).
FIRST=$(( 1000000 + SEED * 100000 + ${ROUND:-1} * 10000 ))
$RUA_PY_LIBERO -m rua_vlm.cli rollout --policy sglang:http://127.0.0.1:30001 --template-model "$CKPT" \
  --benchmark libero_spatial --first-init $FIRST --per-task $(( EPISODES / 10 )) --seed "$SEED" \
  --output "$OUT" --stage semi_opd
unserve 30001
sync_up "$OUT"
pod_stop
