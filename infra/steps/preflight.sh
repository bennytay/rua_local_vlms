#!/usr/bin/env bash
# No GPU: everything that can break before one is needed, so it breaks for cents. Checks the installs,
# plays a scripted LIBERO episode with a stand-in for SAM 3, and downloads all weights, so that the
# GPU machine doesn't wait for them. Needs HF_TOKEN with access to facebook/sam3.
export MUJOCO_GL=osmesa
source "$(dirname "$0")/common.sh"
FAILED=()
try() { local name=$1; shift; echo "== $name"; "$@" || { echo "!! FAILED: $name"; FAILED+=("$name"); }; }
weights() { .venv/bin/python -c "
from huggingface_hub import snapshot_download
for m in ('$TEACHER', '$STUDENT'): print(snapshot_download(m))"; }

simulator
.venv/bin/python -m rua_vlm.robot.fake_sam3 --port $SAM3_PORT & FAKE=$!
trap 'kill $FAKE' EXIT

try "training packages" .venv/bin/python -c "import torch, torchvision, transformers, accelerate, rua_vlm.train.distill, rua_vlm.train.teacher"
try "fast kernels for the student's linear-attention layers" .venv/bin/python -c "import fla.ops.gated_delta_rule"
try "sglang" .venv-sglang/bin/python -c "import sglang; print(sglang.__version__)"
try "SAM 3 code" .venv-sam3/bin/python -c "import sam3.model_builder, torch; print(torch.__version__)"
try "SAM 3 weights (needs access)" sam3_weights
try "model weights" weights
try "vocabularies, picture sizes, template, a scripted episode" rua check --live
[ ${#FAILED[@]} -eq 0 ] || { printf 'PREFLIGHT FAILED: %s\n' "${FAILED[@]}"; exit 1; }
echo "PREFLIGHT OK"
