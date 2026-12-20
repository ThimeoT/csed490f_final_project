#!/usr/bin/env bash
# One-time setup of the cloud tier on a fresh Vast.ai instance (run by `scripts/cloud.py up`).
# Idempotent: skips what is already done.
set -e
cd "$(dirname "$0")"
# Vast.ai images keep their Python in /venv/main, activated by ~/.bashrc only in interactive shells:
# activate it here (the system Python is Debian-managed and refuses pip installs).
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f /venv/main/bin/activate ]; then . /venv/main/bin/activate; fi

if [ ! -f .deps_ok ]; then
  echo "[setup] installing Python dependencies (first time only, a few minutes) ..."
  # Vast.ai images use a uv virtual environment (Lab 8), which may have no pip module
  if python3 -m pip --version >/dev/null 2>&1; then
    python3 -m pip install -q --upgrade pip
    python3 -m pip install -q -r requirements.txt
  elif command -v uv >/dev/null; then
    uv pip install -q --python "$(command -v python3)" -r requirements.txt
  else
    echo "[setup] ERROR: neither pip nor uv is available for $(command -v python3)"; exit 1
  fi
  command -v tmux >/dev/null || (apt-get update -qq && apt-get install -y -qq tmux)
  touch .deps_ok
else
  echo "[setup] dependencies already installed"
fi

if [ ! -f models/nllb-3.3B-ct2/model.bin ]; then
  # NLLB-3.3B already converted to CTranslate2 by OpenNMT (INT8 weights, ~3.3 GB): converting the original
  # checkpoint ourselves needs torch and a ~18 GB download (about 1 h on a typical instance).
  # The weights are loaded on the GPU with the server's compute type (float16 by default).
  echo "[setup] downloading NLLB-3.3B for CTranslate2 (OpenNMT/nllb-200-3.3B-ct2-int8, ~3.3 GB) ..."
  python3 -c "from huggingface_hub import snapshot_download as d; d('OpenNMT/nllb-200-3.3B-ct2-int8', local_dir='models/nllb-3.3B-ct2')"
else
  echo "[setup] NLLB-3.3B already downloaded"
fi
echo "[setup] done"
