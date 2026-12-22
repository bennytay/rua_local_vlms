# Sourced by every step script. The scripts run from the repo root on any Linux GPU machine where
# infra/setup_gpu.sh and infra/setup_sim.sh have run: a RunPod pod (infra/runpod/run.sh) or Modal
# (infra/modal_app.py), which also enforce the time and dollar caps. Nothing here rents anything.
#
#   CONFIG=configs/smoke.yaml   settings to use (default configs/study.yaml)
#   TASKS="0"                   play only these tasks (default: all ten)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ROOT=$PWD
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # one BLAS thread per episode process
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
CONFIG=${CONFIG:-configs/study.yaml}
ONLY=${TASKS:+--tasks $TASKS}
TEACHER=Haodong082399/Fast-RUA-27B-RL
STUDENT=Qwen/Qwen3.5-2B
HARNESS=$ROOT/third_party/Fast-RUA/harness
PLAYER_PORT=30001 TEACHER_PORT=30000 SAM3_PORT=18300
mkdir -p logs data checkpoints runs

rua() { "$ROOT/.venv/bin/python" -m rua_vlm.cli --config "$CONFIG" "$@"; }
setting() { "$ROOT/.venv/bin/python" -c "
import sys, functools
from rua_vlm.config import load_config
print(functools.reduce(getattr, sys.argv[2].split('.'), load_config(sys.argv[1])))" "$CONFIG" "$1"; }

# --- the simulator --------------------------------------------------------------------------------
# LIBERO renders with EGL on the GPU. Where the container has no working EGL driver, use OSMesa (CPU,
# slower) rather than lose every episode. The choice is logged.
simulator() {
  local env_sh=$HARNESS/.bench-data/libero-pro/env.sh py=$HARNESS/.venvs/bench-libero/bin/python
  if [ "${MUJOCO_GL:-egl}" = osmesa ] || ! MUJOCO_GL=egl "$py" -c \
      "import mujoco; c = mujoco.GLContext(64, 64); c.make_current(); c.free()" >/dev/null 2>&1; then
    echo "LIBERO renders on the CPU (OSMesa)" >&2
    # one export per line: the harness reads this file itself, it doesn't run it in a shell
    { cat "$env_sh"; printf 'export %s=osmesa\n' MUJOCO_GL PYOPENGL_PLATFORM; } > logs/libero_osmesa.sh
    export RUA_LIBERO_ENV=$ROOT/logs/libero_osmesa.sh
  fi
}

# --- SAM 3 ----------------------------------------------------------------------------------------
# Its weights are gated: whoever's HF_TOKEN is used needs access to huggingface.co/facebook/sam3.
export SAM3_PYTHON=$ROOT/.venv-sam3/bin/python SAM3_CHECKPOINT_PATH=$ROOT/checkpoints/sam3/sam3.pt
sam3_weights() {
  [ -f "$SAM3_CHECKPOINT_PATH" ] || "$ROOT/.venv/bin/python" -c "
from huggingface_hub import hf_hub_download
hf_hub_download('facebook/sam3', 'sam3.pt', local_dir='checkpoints/sam3')"
}
sam3() { sam3_weights; bash "$HARNESS/scripts/sam3_service.sh" "$1" ${2:+"$2"} "$SAM3_PORT"; }

# --- models ---------------------------------------------------------------------------------------
# SGLang's --mem-fraction-static is a share of the GPU memory that is FREE when the server starts, not
# of the whole GPU, so SAM 3 has to be up first.
TEACHER_PLAY_FRAC=0.85
STUDENT_PLAY_FRAC=0.70   # the 2B needs little; leaves room for SAM 3 and rendering on a 24 GB card
# Scoring needs several GB for logprobs over the whole 248K vocabulary; with ~5 GB free a 27B ran out
# of memory under load (cost test, 2026-12-21). So the teacher scores alone, with this much set aside.
SCORE_FRAC=0.80

serve() {  # serve <model> <port> <mem fraction>; waits until healthy
  # Triton attention and torch sampling: FlashInfer compiles its kernels on first use with nvcc, and the
  # image's nvcc doesn't match the CUDA that SGLang's torch was built for.
  local model=$1 port=$2 frac=$3 pid
  PATH="$ROOT/.venv-sglang/bin:$PATH" "$ROOT/.venv-sglang/bin/python" -m sglang.launch_server \
    --attention-backend triton --sampling-backend pytorch --model-path "$model" --port "$port" --host 127.0.0.1 \
    --mem-fraction-static "$frac" --context-length 65536 --enable-multimodal > "logs/sglang_$port.log" 2>&1 &
  pid=$!
  echo $pid > "logs/sglang_$port.pid"
  for _ in $(seq 1 1800); do
    curl -sf "http://127.0.0.1:$port/health" >/dev/null && return 0
    # Crashed (out of memory, say): fail now, not after half an hour of GPU time.
    kill -0 "$pid" 2>/dev/null || { echo "SGLang on $port exited during startup:" >&2; break; }
    sleep 1
  done
  echo "SGLang on $port is not up; last lines of logs/sglang_$port.log:" >&2
  tail -40 "logs/sglang_$port.log" >&2
  return 1
}

unserve() {  # stop the server on port $1 and wait until its GPU memory is free
  local f="logs/sglang_$1.pid" pid before
  [ -f "$f" ] || return 0
  pid=$(cat "$f"); rm -f "$f"
  kill -0 "$pid" 2>/dev/null || return 0
  before=$(gpu_mb)
  kill "$pid" 2>/dev/null || true
  for _ in $(seq 1 60); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
  kill -9 "$pid" 2>/dev/null || true
  # The next server sizes itself from the free memory, so wait until this one's has been released.
  for _ in $(seq 1 60); do
    [ "$(gpu_mb)" -lt $(( before / 2 + 1 )) ] && return 0
    sleep 2
  done
  echo "WARNING: GPU memory still in use after stopping the server on $1" >&2; nvidia-smi >&2 || true
}
gpu_mb() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 || echo 0; }

start_playing() {  # start_playing <model> <mem fraction>
  simulator
  sam3 start 0
  serve "$1" $PLAYER_PORT "$2"
}
stop_playing() { unserve $PLAYER_PORT; }
PLAYER=sglang:http://127.0.0.1:$PLAYER_PORT

cleanup() {
  unserve $PLAYER_PORT; unserve $TEACHER_PORT
  [ -d "$HARNESS" ] && bash "$HARNESS/scripts/sam3_service.sh" stop $SAM3_PORT >/dev/null 2>&1 || true
}
trap cleanup EXIT
