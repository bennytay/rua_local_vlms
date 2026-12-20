#!/usr/bin/env bash
# Step 0 pilot, local and free (RTX 5070 laptop, Linux or WSL2). Needs infra/setup_sim.sh and
# infra/setup_gpu.sh SGLANG=1 first. Expert demos -> SFT -> DAgger rounds, evaluating each.
#   bash infra/pilot.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/third_party/neso:${PYTHONPATH:-}" MUJOCO_GL=${MUJOCO_GL:-egl} OMP_NUM_THREADS=1
SIM=.venv-libero/bin/python; RUA=".venv/bin/rua --config configs/pilot.yaml"
BASE=Qwen/Qwen3.5-0.8B; D=data/pilot; mkdir -p logs

serve() { .venv-sglang/bin/python -m sglang.launch_server --model-path "$1" --port 30001 --mem-fraction-static 0.8 \
            --context-length 8192 > logs/pilot_sglang.log 2>&1 & echo $! > logs/pilot_sglang.pid
          until curl -sf http://127.0.0.1:30001/health >/dev/null; do sleep 5; done; }
unserve() { kill "$(cat logs/pilot_sglang.pid)" 2>/dev/null || true; sleep 5; }
evaluate() {  # evaluate <ckpt> <label>
  serve "$1"
  $SIM -m rua_vlm.cli --config configs/pilot.yaml eval --policy sglang:http://127.0.0.1:30001 --template-model "$1" --label "$2"
  unserve
}

# 1. 1,000 expert demos on fresh layouts (CPU only), with small target noise for variety.
$SIM -m rua_vlm.cli --config configs/pilot.yaml rollout --policy scripted:0.003 --benchmark libero_spatial \
  --first-init 1000000 --per-task 100 --output $D/demos --stage pilot_demos
$RUA samples build $D/demos --output $D/samples_demos --successes-only

# 2. SFT on the demos (behaviour cloning), then evaluate.
$RUA train sft --samples $D/samples_demos --output checkpoints/pilot_sft
evaluate checkpoints/pilot_sft/final pilot_sft

# 3. DAgger: the student drives (expert mixed in with probability beta), the expert labels every
#    state, and the student is retrained on demos + all labels so far.
CKPT=checkpoints/pilot_sft/final
for R in 1 2 3; do
  BETA=$(.venv/bin/python -c "print([0.5, 0.25, 0.0][$R - 1])")
  serve "$CKPT"
  $SIM -m rua_vlm.cli --config configs/pilot.yaml rollout --policy sglang:http://127.0.0.1:30001 \
    --template-model "$CKPT" --labeler scripted --beta "$BETA" --benchmark libero_spatial \
    --first-init $(( 2000000 + R * 10000 )) --per-task 30 --output $D/dagger_r$R --stage dagger
  unserve
  $RUA samples build $D/dagger_r$R --kind labels --output $D/samples_dagger_r$R
  # Aggregate (standard DAgger): retrain from the base model on demos + every round's labels.
  $RUA train sft --samples $D/samples_demos $(ls -d $D/samples_dagger_r*) --output checkpoints/pilot_dagger_r$R
  CKPT=checkpoints/pilot_dagger_r$R/final
  evaluate "$CKPT" pilot_dagger_r$R
done
$RUA report --root runs/pilot_eval | tee runs/pilot_eval/results.md
