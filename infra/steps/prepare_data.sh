#!/usr/bin/env bash
# Step 1a (CPU only, no GPU): download Neso-18K (~45 GB), convert it and build SFT samples.
# Kept off the A100 so its hourly rate isn't paid for downloading and parsing. Safe to re-run.
source "$(dirname "$0")/common.sh"
if [ -f data/neso18k_samples/.done ]; then echo "Neso-18K samples already built"; exit 0; fi
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('molinx-ai/Neso-18K', repo_type='dataset', local_dir='data/neso18k_raw')"
$RUA neso18k convert data/neso18k_raw/data data/neso18k
rm -rf data/neso18k_samples
$RUA samples build data/neso18k --output data/neso18k_samples
touch data/neso18k_samples/.done
rm -rf data/neso18k_raw   # the converted copy is all later steps need
