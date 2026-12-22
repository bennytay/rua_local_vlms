#!/usr/bin/env bash
# No GPU: prints the exact package versions in this machine's environments, for infra/versions/.
set -euo pipefail
cd "$(dirname "$0")/../.."
for env in .venv .venv-sglang .venv-sam3; do
  echo "##### $env"; uv pip freeze -q --python "$env/bin/python" | grep -v ' @ \|^-e'
done
echo "##### end"
