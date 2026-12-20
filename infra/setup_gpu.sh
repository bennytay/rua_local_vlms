#!/usr/bin/env bash
# GPU venv for training, teacher scoring and serving (one per pod; SGLang pins its own torch).
#   bash infra/setup_gpu.sh            # training + scoring client
#   SGLANG=1 bash infra/setup_gpu.sh   # also SGLang, to serve the student or Neso-27B
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null || pip install -q uv
uv venv -q -p 3.12 .venv
uv pip install -q --python .venv/bin/python -e ".[train,dev]"
if [ "${SGLANG:-0}" = 1 ]; then
  uv venv -q -p 3.12 .venv-sglang
  uv pip install -q --python .venv-sglang/bin/python "sglang[all]>=0.5"
fi
.venv/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
