#!/usr/bin/env bash
# Simulator venvs: LIBERO-PRO (covers LIBERO-Spatial + PRO perturbations) and LIBERO-plus.
# Both run Neso's environment layer in-process (rua_vlm.sim.neso_libero), from a pinned checkout.
#
#   bash infra/setup_sim.sh            # .venv-libero (LIBERO-Spatial, LIBERO-PRO)
#   PLUS=1 bash infra/setup_sim.sh     # also .venv-libero-plus (LIBERO-plus replaces `libero`)
#
# Linux + EGL (or OSMesa) for headless rendering. Prints the env vars the rollout commands need.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
NESO_COMMIT=535bc27f9dc69f42113b75ed0f08ce5e908193eb      # molinx-ai/Neso main, 2026-12
LIBERO_PRO_COMMIT=eafdb809426b13153aa1e4c42d6601844217dfec  # Zxy-MLlab/LIBERO-PRO, as in part 1
PY=${PY:-3.11}
command -v uv >/dev/null || pip install -q uv

clone() {  # url dir commit
  [ -d "$2/.git" ] || git clone -q "$1" "$2"
  git -C "$2" fetch -q --depth 1 origin "$3" 2>/dev/null || true
  git -C "$2" checkout -q "$3"
}
mkdir -p third_party
clone https://github.com/molinx-ai/Neso.git third_party/neso "$NESO_COMMIT"

sim_deps() {  # venv
  uv pip install -q --python "$1/bin/python" "robosuite==1.4.1" "mujoco==3.3.7" "numpy==1.26.4" "bddl==1.0.1" \
    easydict "gym==0.25.2" termcolor future scipy jsonschema "mcp==2.3.0" uvicorn starlette anyio \
    "pyarrow<21" pyyaml pillow httpx "transformers>=5.12" huggingface_hub jinja2 \
    cloudpickle h5py imageio imageio-ffmpeg matplotlib tqdm opencv-python-headless
  # LIBERO's benchmark module imports torch and reads init states with a bare torch.load(), which
  # torch >= 2.6 refuses (weights_only=True by default): pin a CPU-only torch 2.5 (simulation needs no GPU).
  uv pip install -q --python "$1/bin/python" --index-url https://download.pytorch.org/whl/cpu "torch==2.5.1"
  [ "${RUA_DEPS_ONLY:-0}" = 1 ] || uv pip install -q --python "$1/bin/python" --no-deps -e "$ROOT"
}

libero_config() {  # venv: give each venv its own LIBERO config (both packages are `libero`, and
  # LIBERO asks on stdin where datasets go the first time it is imported without one)
  local site; site=$("$1/bin/python" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
  echo "import os; os.environ.setdefault('LIBERO_CONFIG_PATH', '$ROOT/$1/libero_config')" > "$site/rua_libero_config.pth"
  echo n | "$1/bin/python" -c "import libero.libero" >/dev/null
}

# --- LIBERO-PRO ------------------------------------------------------------------------------
uv venv -q --allow-existing -p "$PY" .venv-libero
clone https://github.com/Zxy-MLlab/LIBERO-PRO.git third_party/LIBERO-PRO "$LIBERO_PRO_COMMIT"
sim_deps .venv-libero
uv pip install -q --python .venv-libero/bin/python --no-deps --config-settings editable_mode=compat -e third_party/LIBERO-PRO
libero_config .venv-libero  # LIBERO has no top-level __init__.py: needs the compat (.pth) editable mode
B=third_party/LIBERO-PRO/libero/libero
# LIBERO-PRO's perturbation files are on Hugging Face only (Position = libero_*_swap).
if [ ! -d "$B/bddl_files/libero_spatial_swap" ]; then
  TMP=$(mktemp -d)
  .venv-libero/bin/python - "$TMP" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download("zhouxueyang/LIBERO-Pro", repo_type="dataset", local_dir=sys.argv[1],
                  allow_patterns=["*libero_spatial_*"])
PY
  for kind in bddl_files init_files; do
    for src in $(find "$TMP" -type d -path "*$kind/libero_spatial_*" -not -path "*/.cache/*"); do
      mkdir -p "$B/$kind/$(basename "$src")" && cp -r "$src"/. "$B/$kind/$(basename "$src")/"
    done
  done
  rm -rf "$TMP"
fi
echo "LIBERO-PRO spatial suites installed:"; ls "$B/bddl_files" | grep '^libero_spatial' || true

# --- LIBERO-plus (own venv: it replaces the `libero` package) ---------------------------------
if [ "${PLUS:-0}" = 1 ]; then
  uv venv -q --allow-existing -p "$PY" .venv-libero-plus
  clone https://github.com/sylvestf/LIBERO-plus.git third_party/LIBERO-plus "${LIBERO_PLUS_COMMIT:-main}"
  sim_deps .venv-libero-plus
  uv pip install -q --python .venv-libero-plus/bin/python wand scikit-image
  uv pip install -q --python .venv-libero-plus/bin/python --no-deps --config-settings editable_mode=compat -e third_party/LIBERO-plus
  libero_config .venv-libero-plus
  # LIBERO has no top-level __init__.py, so locate the inner package (libero/libero) instead.
  PKG=$(.venv-libero-plus/bin/python -c "import libero.libero as l, os; print(os.path.dirname(l.__file__))")
  if [ ! -f "$PKG/assets/.rua_plus_assets" ]; then
    .venv-libero-plus/bin/python - "$PKG" <<'PY'
import os, sys, zipfile
from huggingface_hub import hf_hub_download
pkg = sys.argv[1]
zf = zipfile.ZipFile(hf_hub_download("Sylvest/LIBERO-plus", "assets.zip", repo_type="dataset"))
# The zip stores the files under a long build-machine prefix (inspire/hdd/.../LIBERO-plus-0/assets/...);
# LIBERO-plus wants them in libero/libero/assets/, so strip everything up to the first "assets/".
dest, n = os.path.join(pkg, "assets"), 0
for info in zf.infolist():
    parts = info.filename.split("/")
    if "__MACOSX" in parts or "assets" not in parts or info.is_dir():
        continue
    rel = parts[parts.index("assets") + 1:]
    if not rel or ".." in rel:
        continue
    out = os.path.join(dest, *rel)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with zf.open(info) as src, open(out, "wb") as dst:
        while chunk := src.read(1 << 20):
            dst.write(chunk)
    n += 1
assert os.path.isdir(os.path.join(dest, "scenes")), f"no scenes/ in {dest} after unzipping {n} files"
print(f"LIBERO-plus: {n} asset files in {dest}")
open(os.path.join(dest, ".rua_plus_assets"), "w").close()
PY
  fi
fi

cat <<MSG

Done. For rollouts and evals:
  export PYTHONPATH=$ROOT/third_party/neso MUJOCO_GL=egl
  export RUA_PY_LIBERO=$ROOT/.venv-libero/bin/python
  ${PLUS:+export RUA_PY_LIBERO_PLUS=$ROOT/.venv-libero-plus/bin/python}
  \$RUA_PY_LIBERO -m rua_vlm.cli check --live
MSG
