# Sourced by every step script. Provider-neutral: the scripts run from the repo root on any Linux
# GPU machine where infra/setup_gpu.sh (SGLANG=1) and infra/setup_sim.sh have run. On Modal,
# infra/modal_app.py runs them inside its image, with data/, checkpoints/ and runs/ on a Volume,
# and enforces the time and dollar caps. Nothing here creates or rents anything.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$PWD
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # one BLAS thread per sim process
export PYTHONPATH="$ROOT:$ROOT/third_party/neso:${PYTHONPATH:-}" MUJOCO_GL=${MUJOCO_GL:-egl}
CONFIG=${CONFIG:-configs/study.yaml}   # e.g. CONFIG=configs/lean.yaml for the cheaper evaluation
RUA="$ROOT/.venv/bin/python -m rua_vlm.cli --config $CONFIG"                   # training, scoring, reports
SIM="$ROOT/.venv-libero/bin/python -m rua_vlm.cli --config $CONFIG"            # rollouts / eval (LIBERO, LIBERO-PRO)
SIM_PLUS="$ROOT/.venv-libero-plus/bin/python -m rua_vlm.cli --config $CONFIG"  # eval on LIBERO-plus
mkdir -p logs data checkpoints runs

# MuJoCo renders with EGL on the GPU when the container exposes NVIDIA's EGL driver; if it doesn't,
# fall back to OSMesa (CPU, slower) instead of failing every rollout. The choice is logged.
if [ "$MUJOCO_GL" = egl ] && [ -x "$ROOT/.venv-libero/bin/python" ]; then
  if ! "$ROOT/.venv-libero/bin/python" -c "import mujoco; c = mujoco.GLContext(64, 64); c.make_current(); c.free()" \
      >/dev/null 2>&1; then
    echo "WARNING: EGL rendering unavailable here; using OSMesa (CPU) for MuJoCo" >&2
    export MUJOCO_GL=osmesa
  fi
fi
export PYOPENGL_PLATFORM=$MUJOCO_GL

serve() {  # serve <model> <port> <mem fraction> [extra sglang args]; waits until healthy
  # SGLang's --mem-fraction-static is a share of the GPU memory that is FREE when that server starts
  # (it leaves free*(1-fraction) for everything else), not a share of the whole GPU.
  # Triton attention and torch sampling: FlashInfer's kernels are compiled on first use with nvcc, and
  # the image's nvcc (CUDA 12.8) doesn't match the CUDA 13.2 torch that SGLang installs. Triton compiles
  # with its own bundled toolchain. (ninja is on PATH too, for anything else that compiles.)
  local model=$1 port=$2 frac=$3; shift 3
  PATH="$ROOT/.venv-sglang/bin:$PATH" "$ROOT/.venv-sglang/bin/python" -m sglang.launch_server \
    --attention-backend triton --sampling-backend pytorch --model-path "$model" --port "$port" --host 127.0.0.1 \
    --mem-fraction-static "$frac" --context-length 65536 --enable-multimodal "$@" > "logs/sglang_$port.log" 2>&1 &
  echo $! > "logs/sglang_$port.pid"
  local pid=$!
  for _ in $(seq 1 180); do
    curl -sf "http://127.0.0.1:$port/health" >/dev/null && return 0
    if ! kill -0 "$pid" 2>/dev/null; then   # crashed (e.g. out of memory): fail now, not after 30 min of GPU time
      echo "SGLang on $port exited during startup; last lines of logs/sglang_$port.log:" >&2
      tail -40 "logs/sglang_$port.log" >&2; return 1
    fi
    sleep 10
  done
  echo "SGLang on $port did not come up in 30 min; see logs/sglang_$port.log" >&2; tail -40 "logs/sglang_$port.log" >&2; return 1
}
# Neso-27B for teacher scoring: 0.80 of the free GPU leaves ~13 GB for activations. The full-vocabulary
# (248K) logprob pass needs several GB under load; with ~5 GB it ran out of memory (cost test, 2026-12-21).
SCORE_FRAC=0.80

unserve() {  # stop the server on port $1 and wait until it has exited and its GPU memory is free
  local f="logs/sglang_$1.pid" pid other
  [ -f "$f" ] || return 0
  pid=$(cat "$f"); rm -f "$f"
  kill "$pid" 2>/dev/null || true
  for _ in $(seq 1 60); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
  kill -9 "$pid" 2>/dev/null || true
  # The next server sizes itself from the memory free when it starts, so wait for this one's to be released
  # (only when no other server is still up, since then the GPU can't drain to empty).
  for other in logs/sglang_*.pid; do [ -f "$other" ] && kill -0 "$(cat "$other")" 2>/dev/null && return 0; done
  command -v nvidia-smi >/dev/null || return 0
  for _ in $(seq 1 60); do
    [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 2000 ] && return 0
    sleep 2
  done
  echo "WARNING: GPU memory still in use after stopping the server on $1:" >&2; nvidia-smi >&2 || true
}
trap 'unserve 30000; unserve 30001' EXIT
