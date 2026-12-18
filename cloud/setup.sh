#!/usr/bin/env bash
# One-time setup of the cloud tier on a fresh Vast.ai instance (run by `scripts/cloud.py up`).
# Idempotent: skips what is already done.
set -e
cd "$(dirname "$0")"

if [ ! -f .deps_ok ]; then
  echo "[setup] installing Python dependencies (first time only, a few minutes) ..."
  python3 -m pip install -q --upgrade pip
  python3 -m pip install -q -r requirements.txt
  command -v tmux >/dev/null || (apt-get update -qq && apt-get install -y -qq tmux)
  touch .deps_ok
else
  echo "[setup] dependencies already installed"
fi

if [ ! -f models/nllb-3.3B-ct2/model.bin ]; then
  echo "[setup] converting NLLB-3.3B to CTranslate2 FP16 (first time only, downloads ~13 GB) ..."
  ct2-transformers-converter --model facebook/nllb-200-3.3B --output_dir models/nllb-3.3B-ct2 \
    --quantization float16 --force
else
  echo "[setup] NLLB-3.3B already converted"
fi
echo "[setup] done"
