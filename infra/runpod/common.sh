# Sourced by the pod scripts. Never creates or rents anything: pods are started separately, only
# after the study owner approves the price. This file guards spend once a pod is running.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$PWD
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # one BLAS thread per sim process
export HF_HOME=${HF_HOME:-/root/.cache/huggingface} UV_CACHE_DIR=${UV_CACHE_DIR:-/root/.cache/uv}
export PYTHONPATH="$ROOT/third_party/neso:${PYTHONPATH:-}" MUJOCO_GL=${MUJOCO_GL:-egl}
export RUA_PY_LIBERO=$ROOT/.venv-libero/bin/python RUA_PY_LIBERO_PLUS=$ROOT/.venv-libero-plus/bin/python
: "${HF_REPO:?set HF_REPO=<you>/rua-local-vlms-runs (private dataset used to move files between pods)}"
mkdir -p logs

pod_stop() {  # stop (not delete) this pod, so nothing is lost if a step overruns
  if [ -n "${RUNPOD_POD_ID:-}" ] && command -v runpodctl >/dev/null; then runpodctl stop pod "$RUNPOD_POD_ID" || true; fi
}

# Spend guard: after MAX_MINUTES, upload whatever exists and stop the pod.
spend_guard() {
  ( sleep $(( ${MAX_MINUTES:?set MAX_MINUTES} * 60 )); echo "MAX_MINUTES reached, stopping"; sync_up "$@"; pod_stop ) &
  GUARD_PID=$!
  trap 'kill $GUARD_PID 2>/dev/null || true' EXIT
}

sync_up() { for d in "$@"; do [ -e "$d" ] && .venv/bin/python infra/runpod/sync.py up "$HF_REPO" "$d"; done; true; }
sync_down() { for d in "$@"; do .venv/bin/python infra/runpod/sync.py down "$HF_REPO" "$d"; done; }

serve() {  # serve <model> <port> <mem fraction> [extra sglang args]; waits until healthy
  local model=$1 port=$2 frac=$3; shift 3
  .venv-sglang/bin/python -m sglang.launch_server --model-path "$model" --port "$port" --host 127.0.0.1 \
    --mem-fraction-static "$frac" --context-length 65536 --enable-multimodal "$@" > "logs/sglang_$port.log" 2>&1 &
  echo $! > "logs/sglang_$port.pid"
  for _ in $(seq 1 180); do curl -sf "http://127.0.0.1:$port/health" >/dev/null && return 0; sleep 10; done
  echo "SGLang on $port did not come up; see logs/sglang_$port.log" >&2; return 1
}
unserve() { [ -f "logs/sglang_$1.pid" ] && kill "$(cat "logs/sglang_$1.pid")" 2>/dev/null || true; sleep 5; }
