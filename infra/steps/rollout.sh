#!/usr/bin/env bash
# Semi-OPD round ROUND: student rollouts for every seed in SEEDS, one after another on one machine
# (one machine start and one environment setup per round instead of one per seed). Resumes if re-run.
#   SEEDS="0 1 2" ROUND=1 EPISODES=1000 bash infra/steps/rollout.sh
source "$(dirname "$0")/common.sh"
: "${SEEDS:=0}" "${ROUND:=1}" "${EPISODES:=1000}" "${INIT:=checkpoints/sft/final}"
for SEED in $SEEDS; do
  if [ "$ROUND" = 1 ]; then CKPT=$INIT; else CKPT=checkpoints/semi_opd/s$SEED/r$(( ROUND - 1 ))/final; fi
  OUT=runs/semi_opd/s$SEED/r$ROUND/rollouts
  serve "$CKPT" 30001 0.85
  # Fresh layouts, never LIBERO's 50 evaluation starts; disjoint per seed and round (ROUND=1..9).
  FIRST=$(( 1000000 + SEED * 100000 + ROUND * 10000 ))
  $SIM rollout --policy sglang:http://127.0.0.1:30001 --template-model "$CKPT" \
    --benchmark libero_spatial --first-init $FIRST --per-task $(( EPISODES / 10 )) --seed "$SEED" \
    --output "$OUT" --stage semi_opd
  unserve 30001
done
