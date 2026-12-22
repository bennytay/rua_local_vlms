#!/usr/bin/env bash
# Three Python environments for a GPU machine, because their torch versions clash:
#   .venv          this package: playing, training, scoring
#   .venv-sglang   SGLang, which serves the teacher or the student
#   .venv-sam3     Fast-RUA's SAM 3 service, on the versions its authors ran
# RUA_DEPS_ONLY=1 leaves this package out (the Modal image adds the code last, on PYTHONPATH, so a code
# change doesn't rebuild the image). ONLY=.venv installs just that one.
set -euo pipefail
cd "$(dirname "$0")/.."
SAM3_COMMIT=8a0d491a3db545df8ef4a72893a01dbb5de8a33d   # github.com/facebookresearch/sam3 main, 2026-12-18
command -v uv >/dev/null || pip install -q uv
wanted() { [ -z "${ONLY:-}" ] || [ "$ONLY" = "$1" ]; }
venv() { uv venv -q --allow-existing -p "$2" "$1"; }
install() { local env=$1; shift; uv pip install -q --python "$env/bin/python" "$@"; }
# Ignore anything published after the image that the 2026-12-22 trial ran on was built, so that every
# machine gets the versions that are known to work together.
export UV_EXCLUDE_NEWER=2026-12-22T15:00:00Z

if wanted .venv; then
  venv .venv 3.12
  if [ "${RUA_DEPS_ONLY:-0}" = 1 ]; then install .venv -r pyproject.toml --extra train --extra dev
  else install .venv -e ".[train,dev]"; fi
fi
if wanted .venv-sglang; then
  venv .venv-sglang 3.12
  install .venv-sglang "sglang[all]==1.0.1"
fi
if wanted .venv-sam3; then
  venv .venv-sam3 3.12
  # (PyTorch's own index has no publication dates; these are exact versions anyway)
  (unset UV_EXCLUDE_NEWER; install .venv-sam3 torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126)
  install .venv-sam3 "setuptools<81" pillow einops pycocotools psutil "sam3 @ git+https://github.com/facebookresearch/sam3.git@$SAM3_COMMIT"
fi
