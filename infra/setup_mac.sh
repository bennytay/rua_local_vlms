#!/usr/bin/env bash
# The M2 MacBook Air: MLX for the student, plus this package. No GPU rental involved.
#   bash infra/setup_mac.sh && source .venv-mac/bin/activate
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv-mac
.venv-mac/bin/pip install -q -U pip
.venv-mac/bin/pip install -q -e ".[mac,dev]" "transformers>=5.12"
.venv-mac/bin/python -c "import mlx.core as mx, mlx_vlm; print('mlx', mx.__version__, 'mlx-vlm', mlx_vlm.__version__)"
