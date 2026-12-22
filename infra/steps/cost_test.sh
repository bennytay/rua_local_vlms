#!/usr/bin/env bash
# Step 0: measure everything the budget depends on (one A100 80GB, ~4 h), then project the cost, then
# check the teacher's success rate.
# Outputs runs/cost_test/{neso18k_inspect.txt, checks.txt, measurements.json, projection.md}.
# SMOKE=1: the same steps with tiny counts (~20-30 min on the A100), to prove the whole pipeline runs on
# the GPU before paying for the real measurement. Its numbers are not used for the budget.
source "$(dirname "$0")/common.sh"
SMOKE=${SMOKE:-0}
if [ "$SMOKE" = 1 ]; then OUT=runs/cost_test_smoke; N_TEACHER="--limit 2"; N_STUDENT="--limit 4"; N_SCORE=2; STEPS=3; TEACHER_MIN=8
else OUT=runs/cost_test; N_TEACHER="--per-task 2"; N_STUDENT="--per-task 4"; N_SCORE=20; STEPS=30; TEACHER_MIN=75; fi
# Each measurement that finished (with its own timing saved) is kept by a rerun, e.g. after a preemption
# or a failure in a later step; a step that didn't finish starts over, so timings aren't skewed by resumed
# work. FRESH=1 (and every smoke run) starts from nothing.
if [ "$SMOKE" = 1 ] || [ "${FRESH:-0}" = 1 ]; then rm -rf $OUT; fi
mkdir -p $OUT

# 1. One Neso-18K shard: inspect, convert, and check tokenizers / templates / tool format.
SHARD=$(.venv/bin/python - <<'PY'
from huggingface_hub import hf_hub_download, list_repo_files
files = sorted(f for f in list_repo_files("molinx-ai/Neso-18K", repo_type="dataset") if f.endswith(".parquet"))
print(hf_hub_download("molinx-ai/Neso-18K", files[0], repo_type="dataset", local_dir="data/neso18k_raw"))
PY
)
$RUA neso18k inspect "$SHARD" -n 2 | tee $OUT/neso18k_inspect.txt
$RUA neso18k convert "$SHARD" data/neso18k_test --limit 300
$SIM check --episodes data/neso18k_test --live | tee $OUT/checks.txt

# 2. The base student alone, served as the study's rollout step serves it (rollout.sh). The teacher
#    isn't needed for rollouts, and loading both left each too little memory.
if [ ! -f $OUT/rollout_wall_s.txt ]; then
serve Qwen/Qwen3.5-2B 30001 0.85

# 3. Student rollout throughput: 40 episodes with the untrained 2B (speed only, success ~0). Its episodes
#    are short, so `cost measure` turns this into a per-turn rate and scales it by Neso-18K's turns per
#    episode (--reference); still a rough figure, since untrained turns differ in length from real ones.
#    MuJoCo rendering backend matters a lot (EGL on the GPU vs OSMesa on the CPU): record which one ran.
.venv-libero/bin/python -c "import os, mujoco; print('MUJOCO_GL', os.environ.get('MUJOCO_GL'), 'mujoco', mujoco.__version__)" \
  | tee $OUT/render_backend.txt
rm -rf $OUT/student_rollouts
T0=$(date +%s)
$SIM rollout --policy sglang:http://127.0.0.1:30001 --benchmark libero_spatial $N_STUDENT \
  --first-init 1000000 --output $OUT/student_rollouts --workers 8 --stage cost_test
echo $(( $(date +%s) - T0 )) > $OUT/rollout_wall_s.txt

unserve 30001
fi
ROLL_S=$(cat $OUT/rollout_wall_s.txt)

# 4. Teacher scoring throughput, with Neso-27B alone on the GPU, served exactly as the study's scoring
#    step serves it (score_and_distill.sh, $SCORE_FRAC). With the student still loaded the teacher had
#    ~5 GB left for activations, and its full-vocabulary logprob pass ran out of memory under load.
# Scored on Neso-18K episodes, not on the untrained student's rollouts:
#    the base 2B mostly fails to act (short episodes, short turns), while the SFT student that the study
#    actually distils writes Neso-like turns. Neso-18K turns have realistic lengths and counts, so the
#    scoring and distillation rates (and turns per episode) measured here carry over to the study.
#    Two concurrencies (episodes in flight), half the episodes each: the teacher sees each episode's
#    full history, and the server's prefix cache (~100K tokens) can't hold 16 episodes' histories at
#    once, so 16 may thrash the cache (every turn re-prefilled from scratch) where 6 keeps hitting it.
#    `cost measure` takes the faster; its stats record the cache hit rate of each.
TODO=""; for C in 6 16; do [ -f $OUT/scored_c$C/scoring_stats.json ] || TODO="$TODO $C"; done
[ -n "$TODO" ] && serve molinx-ai/Neso-27B 30000 $SCORE_FRAC
for C in $TODO; do
  SKIP=$([ $C = 6 ] && echo 0 || echo $N_SCORE)
  rm -rf $OUT/scored_c$C
  $RUA teacher score --dataset --episodes data/neso18k_test --skip $SKIP --limit $N_SCORE --concurrency $C \
    --success-fraction 1.0 --output $OUT/scored_c$C --prefix data/neso18k_test/teacher_prefix.json \
    --url http://127.0.0.1:30000
done
unserve 30000

# 5. SFT and distillation throughput: 30 optimizer steps each, 4 passes over the data so the steps
#    don't run out of it (768 SFT samples, 320 scored turns; 32 samples a step). SFT without gradient
#    checkpointing runs out of memory on the A100 80GB (two cost tests, 2026-12-21), so it isn't tried.
#    A run that finished (final/ and a train log) is kept.
logged() { [ -f "$1/final/trainer_state.json" ] && [ "$(grep -c '"samples_seen"' "$1/train_log.jsonl" 2>/dev/null)" -ge 2 ]; }
rm -rf data/neso18k_test_samples
$RUA samples build data/neso18k_test --output data/neso18k_test_samples
logged $OUT/sft || { rm -rf $OUT/sft; $RUA -o sft.epochs=4 train sft --samples data/neso18k_test_samples --output $OUT/sft --max-steps $STEPS; }
logged $OUT/distill || rm -rf $OUT/distill
logged $OUT/distill || $RUA -o distill.epochs_per_round=4 train distill --samples $OUT/scored_c6 $OUT/scored_c16 --init Qwen/Qwen3.5-2B --output $OUT/distill --max-steps $STEPS

# 6. Project the study's cost from what was measured.
$RUA cost measure --rollouts $OUT/student_rollouts --rollout-wall-s $ROLL_S --reference data/neso18k_test \
  --scoring $OUT/scored_c6/scoring_stats.json $OUT/scored_c16/scoring_stats.json --strict --sft-log $OUT/sft/train_log.jsonl \
  --distill-log $OUT/distill/train_log.jsonl --output $OUT/measurements.json
for C in study lean modal; do   # RunPod (full and lean) and Modal prices
  echo "## $C" && $RUA --config configs/$C.yaml cost project --measurements $OUT/measurements.json
done | tee $OUT/projection.md

# 7. Teacher sanity, last: Neso-27B plays 20 LIBERO-Spatial episodes in its own context (published: 70.6%).
#    Its episodes are long (dozens of turns, some with thousands of tokens), so it runs after the measurements are
#    saved and under its own time limit; finished episodes are kept if the limit cuts it short (and
#    written every few minutes, so a preemption keeps them too). 6 workers: the server runs at most 7
#    requests at once (its Gated DeltaNet state cache), so an 8th would only queue.
serve molinx-ai/Neso-27B 30000 0.85
timeout -k 60 -s INT $((TEACHER_MIN * 60)) $SIM -o model.max_new_tokens=8192 rollout --policy sglang:http://127.0.0.1:30000 \
  --template-model molinx-ai/Neso-27B --prompt teacher --prefix data/neso18k_test/teacher_prefix.json \
  --benchmark libero_spatial $N_TEACHER --output $OUT/teacher_check/neso27b/libero_spatial --workers 6 \
  --stage teacher_check || echo "teacher check stopped at its ${TEACHER_MIN}-minute limit; finished episodes are kept"
unserve 30000
$RUA report --root $OUT/teacher_check | tee $OUT/teacher_check.md || true
rm -rf $OUT/sft/final $OUT/distill/final data/neso18k_raw   # throughput runs only (a rerun after this point redoes training)
