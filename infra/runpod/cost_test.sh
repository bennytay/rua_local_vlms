#!/usr/bin/env bash
# Step 0 (~$5-7): one A100 80GB pod, ~4 h. Measures everything the budget depends on, then stops.
#   HF_REPO=<you>/rua-local-vlms-runs MAX_MINUTES=270 bash infra/runpod/cost_test.sh
# Outputs runs/cost_test/{checks.txt, measurements.json, projection.md} (also uploaded to HF_REPO).
source "$(dirname "$0")/common.sh"
spend_guard runs/cost_test
bash infra/setup_gpu.sh && SGLANG=1 bash infra/setup_gpu.sh && bash infra/setup_sim.sh
OUT=runs/cost_test; mkdir -p $OUT
PY=$RUA_PY_LIBERO

# 1. One Neso-18K shard: inspect, convert, and check tokenizers / templates / tool format.
.venv/bin/python - <<'PY'
from huggingface_hub import list_repo_files, hf_hub_download
files = sorted(f for f in list_repo_files("molinx-ai/Neso-18K", repo_type="dataset") if f.endswith(".parquet"))
print(hf_hub_download("molinx-ai/Neso-18K", files[0], repo_type="dataset", local_dir="data/neso18k_raw"))
PY
SHARD=$(ls data/neso18k_raw/data/*.parquet | head -1)
.venv/bin/rua neso18k inspect "$SHARD" -n 2 | tee $OUT/neso18k_inspect.txt
.venv/bin/rua neso18k convert "$SHARD" data/neso18k_test --limit 300
$PY -m rua_vlm.cli check --episodes data/neso18k_test --live | tee $OUT/checks.txt

# 2. Neso-27B and the base student served side by side (bf16 teacher ~54 GB).
serve molinx-ai/Neso-27B 30000 0.72
serve Qwen/Qwen3.5-2B 30001 0.15

# 3. Teacher sanity: 20 LIBERO-Spatial episodes in Neso's own context (published: 70.6%).
$PY -m rua_vlm.cli -o model.max_new_tokens=8192 rollout --policy sglang:http://127.0.0.1:30000 \
  --template-model molinx-ai/Neso-27B --prompt teacher --prefix data/neso18k_test/teacher_prefix.json \
  --benchmark libero_spatial --per-task 2 --output $OUT/teacher_rollouts --workers 8 --stage teacher_check

# 4. Student rollout throughput: 40 episodes with the untrained 2B (speed only, success ~0).
T0=$(date +%s)
$PY -m rua_vlm.cli rollout --policy sglang:http://127.0.0.1:30001 --benchmark libero_spatial --per-task 4 \
  --first-init 1000000 --output $OUT/student_rollouts --workers 8 --stage cost_test
ROLL_S=$(( $(date +%s) - T0 ))

# 5. Teacher scoring throughput on those rollouts.
.venv/bin/rua teacher score --episodes $OUT/student_rollouts --output $OUT/scored \
  --prefix data/neso18k_test/teacher_prefix.json --url http://127.0.0.1:30000
unserve 30000; unserve 30001

# 6. SFT and distillation throughput: 30 optimizer steps each.
.venv/bin/rua samples build data/neso18k_test --output data/neso18k_test_samples
.venv/bin/rua train sft --samples data/neso18k_test_samples --output $OUT/sft --max-steps 30
.venv/bin/rua train distill --samples $OUT/scored --init Qwen/Qwen3.5-2B --output $OUT/distill --max-steps 30

# 7. Project the study's cost from what was measured.
.venv/bin/rua cost measure --rollouts $OUT/student_rollouts --rollout-wall-s $ROLL_S \
  --scoring $OUT/scored/scoring_stats.json --sft-log $OUT/sft/train_log.jsonl \
  --distill-log $OUT/distill/train_log.jsonl --output $OUT/measurements.json
.venv/bin/rua cost project --measurements $OUT/measurements.json | tee $OUT/projection.md
.venv/bin/rua report --root $OUT > $OUT/teacher_check.md || true
rm -rf $OUT/sft/final $OUT/distill/final   # throughput runs only; don't upload weights
sync_up $OUT
pod_stop
