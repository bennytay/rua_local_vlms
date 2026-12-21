#!/usr/bin/env bash
# Semi-OPD round ROUND on one A100 80GB: load Neso-27B once and score every seed's rollouts, then
# train every seed's student for this round. Each part is skipped if already done.
#   SEEDS="0 1 2" ROUND=1 bash infra/steps/score_and_distill.sh
source "$(dirname "$0")/common.sh"
: "${SEEDS:=0}" "${ROUND:=1}" "${INIT:=checkpoints/sft/final}"
init_for() { if [ "$ROUND" = 1 ]; then echo "$INIT"; else echo "checkpoints/semi_opd/s$1/r$(( ROUND - 1 ))/final"; fi; }

TODO=""
for SEED in $SEEDS; do [ -f runs/semi_opd/s$SEED/r$ROUND/scored/scoring_stats.json ] || TODO="$TODO $SEED"; done
if [ -n "$TODO" ]; then
  serve molinx-ai/Neso-27B 30000 $SCORE_FRAC
  for SEED in $TODO; do
    SCORED=runs/semi_opd/s$SEED/r$ROUND/scored; rm -rf "$SCORED"
    $RUA -o seed="$SEED" teacher score --episodes runs/semi_opd/s$SEED/r$ROUND/rollouts --output "$SCORED" \
      --url http://127.0.0.1:30000
  done
  unserve 30000
fi

for SEED in $SEEDS; do
  SCORED=runs/semi_opd/s$SEED/r$ROUND/scored
  # Step 3's overlap check (minutes, once): how much of the student's top-k the teacher's top-k covers.
  if [ "$ROUND" = 1 ] && [ "$SEED" = "${SEEDS%% *}" ] && [ ! -f "$SCORED/overlap.txt" ]; then
    $RUA overlap --scored "$SCORED" --model "$(init_for "$SEED")" | tee "$SCORED/overlap.txt"
  fi
  [ -f checkpoints/semi_opd/s$SEED/r$ROUND/final/trainer_state.json ] && continue
  $RUA -o distill.seed="$SEED" train distill --samples "$SCORED" --init "$(init_for "$SEED")" \
    --output checkpoints/semi_opd/s$SEED/r$ROUND
done
