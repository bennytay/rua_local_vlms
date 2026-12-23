#!/usr/bin/env bash
# Runs one step on a RunPod pod and saves the results. pod.json is the pod to create: it runs this as its
# only program and never restarts it, so the pod stops when this ends, however it ends. By hand, on any
# pod with this repo under /workspace (then stop the pod yourself):
#
#   STEP=study MAX_HOURS=14.5 bash infra/runpod/run.sh
#
# STEP is a script in infra/steps/. `study` is everything up to the SFT result. Other variables (EVALS,
# INIT, CONFIG, TASKS) pass straight through to it.
#
# TRAIN_FIRST=1 starts the step as soon as the trainer is installed, and installs the rest meanwhile: for
# STEP=student, which waits for logs/installed before it plays. WEIGHTS limits which models are downloaded.
#
# HF_TOKEN needs access to facebook/sam3 and write access: results are copied to a private dataset on that
# account (HF_REPO, default <you>/rua-local-vlms-runs) every 20 minutes and at the end. A new pod fetches
# them first, so it carries on where the last one stopped. Everything is also on the pod's own /workspace
# disk, which survives a stop but not a deletion.
#
# Spend guards: the token is checked before anything is installed; after MAX_HOURS, counted from the
# start of this script, the step is killed. pod.json also needs a `stopAt`, at which RunPod itself stops
# the pod: 30 minutes after MAX_HOURS, to leave time to save.
set -euo pipefail
cd "$(dirname "$0")/../.."
START=$(date +%s)
: "${STEP:?set STEP}" "${MAX_HOURS:?set MAX_HOURS}"
[ -f "infra/steps/$STEP.sh" ] || { echo "no step $STEP" >&2; exit 1; }
SAVE_EVERY=${SAVE_EVERY:-1200}
WORKSPACE=${WORKSPACE:-/workspace}
export HF_HOME=$WORKSPACE/hf UV_CACHE_DIR=$WORKSPACE/uv-cache UV_PYTHON_INSTALL_DIR=$WORKSPACE/uv-python
export HF_XET_CACHE=$HOME/.cache/xet
export PATH="$HOME/.local/bin:$PATH"
mkdir -p logs data checkpoints runs "$HF_HOME"

finish() {
  local code=$?
  trap - EXIT
  kill ${SAVER:-} ${INSTALLER:-} 2>/dev/null || true
  df -h "$WORKSPACE" >> logs/disk.log; du -sh "$WORKSPACE"/* checkpoints/* >> logs/disk.log 2>/dev/null || true
  [ "${CAN_SAVE:-0}" = 0 ] || timeout 1800 "${SYNC[@]}" up || echo "SAVING FAILED: results are only on this pod's disk" >&2
  echo "step $STEP ended with code $code after $(( ($(date +%s) - START) / 60 )) minutes"
  exit $code
}
trap finish EXIT
trap 'exit 143' TERM INT

command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; }
# Its own cache on the machine's disk, so that a full /workspace can't stop the results from being saved.
SYNC=(env UV_CACHE_DIR="$HOME/.cache/uv" uv run -q --no-project --python 3.12 --with huggingface_hub python infra/runpod/sync.py)
"${SYNC[@]}" check    # seconds; fails if the token can't read SAM 3 or write the results
CAN_SAVE=1
"${SYNC[@]}" down

echo "=== installs"
# All at once; the first to fail ends the pod. Their logs are saved with the results.
install() {
  for ENV in "$@"; do ONLY=$ENV bash infra/setup_gpu.sh > "logs/install_gpu$ENV.log" 2>&1 & done
  bash infra/setup_sim.sh > logs/install_sim.log 2>&1 &
  "${SYNC[@]}" weights > logs/download.log 2>&1 &   # 57 GB for both models
  for _ in "$@" sim weights; do
    wait -n || { tail -n 40 logs/install_*.log logs/download.log >&2; touch logs/install_failed; exit 1; }
  done
  rm -rf "$UV_CACHE_DIR"
  touch logs/installed
}
rm -f logs/install_failed
if [ -f logs/installed ]; then :
elif [ "${TRAIN_FIRST:-0}" = 1 ]; then
  ONLY=.venv bash infra/setup_gpu.sh > logs/install_gpu.venv.log 2>&1 || { tail -n 40 logs/install_gpu.venv.log >&2; exit 1; }
  (trap - EXIT; install .venv-sglang .venv-sam3) & INSTALLER=$!
else
  install .venv .venv-sglang .venv-sam3
fi

while sleep "$SAVE_EVERY" >/dev/null 2>&1; do "${SYNC[@]}" up || echo "saving failed; trying again later"; done & SAVER=$!
LEFT=$(( $(awk "BEGIN {printf \"%d\", $MAX_HOURS * 3600}") - ($(date +%s) - START) ))
[ $LEFT -gt 0 ] || { echo "MAX_HOURS reached before the step started" >&2; exit 124; }
echo "=== $STEP (at most $(( LEFT / 60 )) more minutes)"
timeout --signal=TERM --kill-after=60 $LEFT bash "infra/steps/$STEP.sh" 2>&1 | tee -a "logs/$STEP.log"
