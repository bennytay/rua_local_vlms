#!/usr/bin/env bash
# Teacher scoring + one Semi-OPD training round (A100 80GB).
#   INIT=checkpoints/sft/final ROLLOUTS=runs/semi_opd/s0/r1/rollouts OUT=checkpoints/semi_opd/s0/r1 SEED=0 \
#     bash infra/steps/score_and_distill.sh
source "$(dirname "$0")/common.sh"
: "${INIT:?}" "${ROLLOUTS:?}" "${OUT:?}" "${SEED:=0}"
SCORED="$(dirname "$ROLLOUTS")/scored"
if [ ! -f "$SCORED/scoring_stats.json" ]; then
  rm -rf "$SCORED"
  serve molinx-ai/Neso-27B 30000 0.85
  $RUA -o seed="$SEED" teacher score --episodes "$ROLLOUTS" --output "$SCORED" --url http://127.0.0.1:30000
  unserve 30000
fi
# Step 3's overlap check (minutes): how much of the student's top-k the teacher's top-k covers.
[ -f "$SCORED/overlap.txt" ] || $RUA overlap --scored "$SCORED" --model "$INIT" | tee "$SCORED/overlap.txt"
$RUA -o distill.seed="$SEED" train distill --samples "$SCORED" --init "$INIT" --output "$OUT"
