#!/usr/bin/env bash
# Run one study step on a RunPod pod, with a spend guard. Start the pod yourself (after agreeing
# the price), clone this repo on it, then:
#
#   STEP=sft MAX_MINUTES=1500 HF_REPO=<you>/rua-local-vlms-runs bash infra/runpod/run.sh
#   STEP=rollout SEEDS="0 1 2" ROUND=1 MAX_MINUTES=900 HF_REPO=... bash infra/runpod/run.sh
#
# STEP is a script in infra/steps/ (prepare_data, sft, rollout, score_and_distill, eval, cost_test).
# Extra variables (SEEDS, ROUND, EVALS, CONFIG, ...) pass straight through to it.
#
# Spend guard: after MAX_MINUTES the step is stopped, whatever it produced is saved, and the pod
# is stopped (not deleted). Without RUNPOD_API_KEY on the pod, stop it yourself; the guard still
# kills the step and saves results.
#
# Storage between pods:
#   STORAGE=hf      (default) inputs/outputs move through a private HF dataset repo (HF_REPO, HF_TOKEN).
#   STORAGE=volume  a RunPod network volume at /workspace holds data, checkpoints, runs, the Python
#                   environments and the HF cache, so later pods skip ~20 min of installs and the
#                   54 GB teacher download. Pods must then be in the volume's data centre.
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=$PWD
: "${STEP:?set STEP}" "${MAX_MINUTES:?set MAX_MINUTES}"
STORAGE=${STORAGE:-hf}
export SEEDS=${SEEDS:-0} ROUND=${ROUND:-1} INIT=${INIT:-checkpoints/sft/final}
mkdir -p logs

if [ "$STORAGE" = volume ]; then
  V=/workspace/rua; mkdir -p $V/{data,checkpoints,runs,env,hf,uv-python,third_party}
  export HF_HOME=$V/hf UV_PYTHON_INSTALL_DIR=$V/uv-python
  for d in data checkpoints runs third_party; do [ -e $d ] || ln -s $V/$d $d; done
  for venv in .venv .venv-sglang .venv-libero .venv-libero-plus; do
    mkdir -p $V/env/$venv; [ -e $venv ] || ln -s $V/env/$venv $venv; done
else
  : "${HF_REPO:?set HF_REPO=<you>/rua-local-vlms-runs (private HF dataset used to move files between pods)}"
fi

# --- environments (skipped when already on the network volume) -----------------------------------
need_sim=0; need_sglang=0; need_plus=0
case $STEP in
  cost_test) need_sim=1; need_sglang=1 ;;
  rollout) need_sim=1; need_sglang=1 ;;
  score_and_distill|throughput_probe) need_sglang=1 ;;
  eval) need_sim=1; need_sglang=1; need_plus=1 ;;
esac
[ -x .venv/bin/python ] || bash infra/setup_gpu.sh
[ $need_sglang = 0 ] || [ -x .venv-sglang/bin/python ] || SGLANG=1 bash infra/setup_gpu.sh
[ $need_sim = 0 ] || [ -x .venv-libero/bin/python ] || bash infra/setup_sim.sh
[ $need_plus = 0 ] || [ -x .venv-libero-plus/bin/python ] || PLUS=1 bash infra/setup_sim.sh

# --- what each step reads and writes (for STORAGE=hf) ---------------------------------------------
prev() { for s in $SEEDS; do if [ "$ROUND" = 1 ]; then echo "$INIT"; else echo "checkpoints/semi_opd/s$s/r$(( ROUND - 1 ))/final"; fi; done | sort -u; }
case $STEP in
  cost_test)        IN=""; OUT="runs/cost_test data/neso18k_test data/neso18k_test_samples" ;;
  throughput_probe) IN="runs/cost_test data/neso18k_test data/neso18k_test_samples"; OUT="runs/cost_test" ;;
  prepare_data)     IN=""; OUT="data/neso18k_samples data/neso18k/teacher_prefix.json" ;;
  sft)              IN="data/neso18k_samples checkpoints/sft/last"; OUT="checkpoints/sft/final checkpoints/sft/train_log.jsonl" ;;
  rollout)          IN="$(prev)"; OUT="$(for s in $SEEDS; do echo runs/semi_opd/s$s/r$ROUND/rollouts; done)" ;;
  score_and_distill) IN="$(prev) data/neso18k/teacher_prefix.json $(for s in $SEEDS; do echo runs/semi_opd/s$s/r$ROUND/rollouts; done)"
                    OUT="$(for s in $SEEDS; do echo checkpoints/semi_opd/s$s/r$ROUND/final runs/semi_opd/s$s/r$ROUND/scored/scoring_stats.json runs/semi_opd/s$s/r$ROUND/scored/overlap.txt; done)" ;;
  eval)             IN="$(for p in ${EVALS:?}; do echo "${p#*=}"; done)"; OUT="$(for p in $EVALS; do echo "runs/eval/${p%%=*}"; done)" ;;
  *) echo "unknown STEP $STEP" >&2; exit 1 ;;
esac
# A preempted/time-capped SFT also saves its resumable state.
[ "$STEP" = sft ] && OUT="$OUT checkpoints/sft/last"

sync_down() { [ "$STORAGE" = hf ] || return 0; for d in $IN; do
  [[ "$d" == checkpoints/* || "$d" == data/* || "$d" == runs/* ]] && .venv/bin/python infra/runpod/sync.py down "$HF_REPO" "$d" || true; done; }
sync_up() { [ "$STORAGE" = hf ] || return 0; for d in $OUT; do
  [ -e "$d" ] && .venv/bin/python infra/runpod/sync.py up "$HF_REPO" "$d"; done; true; }
pod_stop() {
  if [ -n "${RUNPOD_POD_ID:-}" ] && command -v runpodctl >/dev/null; then runpodctl stop pod "$RUNPOD_POD_ID" || true
  else echo ">>> Step finished: stop this pod now (RunPod console) to stop paying for it."; fi
}

sync_down
echo "running $STEP (cap ${MAX_MINUTES} min)"
set +e
timeout --signal=TERM --kill-after=60 "$(( MAX_MINUTES * 60 ))" bash "infra/steps/$STEP.sh"
CODE=$?
set -e
[ $CODE = 124 ] && echo "MAX_MINUTES reached: step stopped, saving what exists"
sync_up
pod_stop
exit $CODE
