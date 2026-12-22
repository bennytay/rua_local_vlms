#!/usr/bin/env bash
# Run one study step on a RunPod pod, with a spend guard. Start the pod yourself (after agreeing
# the price), clone this repo on it, then:
#
#   STEP=run_through MAX_MINUTES=180 HF_REPO=<you>/rua-local-vlms-runs bash infra/runpod/run.sh
#   STEP=teacher     MAX_MINUTES=900 HF_REPO=... bash infra/runpod/run.sh
#
# STEP is a script in infra/steps/: run_through, teacher, sft, eval, practice, score_and_distill.
# Extra variables (EVALS, INIT, CONFIG, TASKS) pass straight through to it. HF_TOKEN needs access to
# facebook/sam3 for every step that plays.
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
mkdir -p logs

if [ "$STORAGE" = volume ]; then
  V=/workspace/rua; mkdir -p $V/{data,checkpoints,runs,env,hf,uv-python,third_party}
  export HF_HOME=$V/hf UV_PYTHON_INSTALL_DIR=$V/uv-python
  for d in data checkpoints runs third_party; do [ -e $d ] || ln -s $V/$d $d; done
  for venv in .venv .venv-sglang .venv-sam3; do
    mkdir -p $V/env/$venv; [ -e $venv ] || ln -s $V/env/$venv $venv; done
else
  : "${HF_REPO:?set HF_REPO=<you>/rua-local-vlms-runs (private HF dataset used to move files between pods)}"
fi

# --- environments (skipped when already on the network volume) -----------------------------------
PLAYS=1
case $STEP in sft|score_and_distill) PLAYS=0 ;; esac
[ -x .venv/bin/python ] || ONLY=.venv bash infra/setup_gpu.sh
[ $STEP = sft ] || [ -x .venv-sglang/bin/python ] || ONLY=.venv-sglang bash infra/setup_gpu.sh
[ $PLAYS = 0 ] || [ -x .venv-sam3/bin/python ] || ONLY=.venv-sam3 bash infra/setup_gpu.sh
[ $PLAYS = 0 ] || [ -f third_party/Fast-RUA/harness/.bench-data/libero-pro/env.sh ] || bash infra/setup_sim.sh

# --- what each step reads and writes (for STORAGE=hf; the folders in configs/study.yaml) ------------
SFT=checkpoints/sft/final
checkpoints_in_evals() { for p in ${EVALS:-sft=$SFT}; do echo "${p#*=}"; done; }
case $STEP in
  run_through)       IN=""; OUT="runs data/smoke_teacher_runs data/smoke_practice_runs checkpoints/smoke_sft/train_log.jsonl" ;;
  teacher)           IN="data/teacher_runs runs/eval/teacher"; OUT="$IN" ;;
  sft)               IN="data/teacher_runs checkpoints/sft/last"; OUT="$SFT checkpoints/sft/train_log.jsonl checkpoints/sft/last" ;;
  eval)              IN="runs/eval $(checkpoints_in_evals)"; OUT="runs/eval" ;;
  practice)          IN="data/practice_runs ${INIT:-$SFT}"; OUT="data/practice_runs" ;;
  score_and_distill) IN="data/practice_runs data/scored_samples checkpoints/semi_opd/last ${INIT:-$SFT}"
                     OUT="data/scored_samples checkpoints/semi_opd/final checkpoints/semi_opd/last checkpoints/semi_opd/train_log.jsonl" ;;
  *) echo "unknown STEP $STEP" >&2; exit 1 ;;
esac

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
