#!/usr/bin/env bash
# Student rollouts for one Semi-OPD round (small GPU + 8 CPU cores). Resumes if re-run.
#   CKPT=checkpoints/sft/final OUT=runs/semi_opd/s0/r1/rollouts SEED=0 ROUND=1 EPISODES=1000 bash infra/steps/rollout.sh
source "$(dirname "$0")/common.sh"
: "${CKPT:?}" "${OUT:?}" "${SEED:=0}" "${ROUND:=1}" "${EPISODES:=1000}"
serve "$CKPT" 30001 0.85
# Fresh layouts, never LIBERO's 50 evaluation starts; disjoint per seed and round (ROUND=1..9).
FIRST=$(( 1000000 + SEED * 100000 + ROUND * 10000 ))
$SIM rollout --policy sglang:http://127.0.0.1:30001 --template-model "$CKPT" \
  --benchmark libero_spatial --first-init $FIRST --per-task $(( EPISODES / 10 )) --seed "$SEED" \
  --output "$OUT" --stage semi_opd
