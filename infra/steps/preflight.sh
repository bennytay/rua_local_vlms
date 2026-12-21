#!/usr/bin/env bash
# CPU-only preflight before the GPU cost test: every part of step 0 that doesn't need a GPU, on real
# data (one Neso-18K shard), so a broken install or schema fails here for cents, not on an A100.
# Rendering uses OSMesa (CPU); the GPU run uses EGL. Outputs runs/preflight/.
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
source "$(dirname "$0")/common.sh"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa   # common.sh keeps an existing MUJOCO_GL; be explicit
OUT=runs/preflight; rm -rf $OUT; mkdir -p $OUT
FAILED=()
try() { local name=$1; shift; echo "== $name"; if ! "$@"; then echo "!! FAILED: $name"; FAILED+=("$name"); fi; }

try "train venv" .venv/bin/python -c "import torch, transformers, accelerate, peft; print('torch', torch.__version__, 'transformers', transformers.__version__)"
try "sglang venv" .venv-sglang/bin/python -c "import sglang; print('sglang', sglang.__version__)"
try "LIBERO-PRO venv" .venv-libero/bin/python -c "import libero.libero as l, mujoco, robosuite; print('LIBERO-PRO at', l.__file__, 'mujoco', mujoco.__version__)"
try "LIBERO-plus venv + assets" .venv-libero-plus/bin/python -c "import libero.libero as l, os; a=os.path.join(os.path.dirname(l.__file__), 'assets'); print('assets', a, sorted(os.listdir(a))); assert os.path.isfile(os.path.join(a, '.rua_plus_assets'))"
try "rua_vlm imports (train venv)" .venv/bin/python -c "import rua_vlm.cli, rua_vlm.train.sft, rua_vlm.train.distill, rua_vlm.train.teacher, rua_vlm.data.samples"
try "rua_vlm imports (sim venv)" .venv-libero/bin/python -c "import rua_vlm.cli, rua_vlm.sim.neso_libero"

SHARD=$(.venv/bin/python - <<'PY'
from huggingface_hub import hf_hub_download, list_repo_files
files = sorted(f for f in list_repo_files("molinx-ai/Neso-18K", repo_type="dataset") if f.endswith(".parquet"))
print(hf_hub_download("molinx-ai/Neso-18K", files[0], repo_type="dataset", local_dir="data/neso18k_raw"))
PY
)
echo "shard: $SHARD"
try "neso18k inspect" bash -c "set -o pipefail; $RUA neso18k inspect '$SHARD' -n 2 | tee $OUT/neso18k_inspect.txt"
try "neso18k convert" $RUA neso18k convert "$SHARD" data/neso18k_test --limit 300
try "samples build" bash -c "set -o pipefail; $RUA samples build data/neso18k_test --output data/neso18k_test_samples | tee $OUT/samples.txt"
try "step 0 checks (LIBERO-PRO venv, live)" bash -c "set -o pipefail; $SIM check --episodes data/neso18k_test --live | tee $OUT/checks.txt"
try "LIBERO-plus live session" bash -c "set -o pipefail; $SIM_PLUS check --live | tee $OUT/checks_plus.txt"
rm -rf data/neso18k_raw
if [ ${#FAILED[@]} -eq 0 ]; then echo "PREFLIGHT OK" | tee $OUT/result.txt
else printf 'PREFLIGHT FAILED: %s\n' "${FAILED[@]}" | tee $OUT/result.txt; exit 1; fi
