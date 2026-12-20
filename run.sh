#!/usr/bin/env bash
# Start the live translator on the Pi (same role as Lab 7's run.sh).
# Usage: ./run.sh [config]            default: configs/s1_int8.yaml
# The first run creates .venv with every extra needed on the Pi (S0 torch, S1 runtimes, Hailo, evaluation, tests);
# it is re-installed only if EXTRAS changes.
set -e
cd "$(dirname "$0")"
CONFIG="${1:-configs/s1_int8.yaml}"
EXTRAS="${EXTRAS:-s0,s1,hailo,eval,dev}"

if [ ! -d .venv ]; then
  # --system-site-packages: sees hailo_platform (python3-hailort 4.20, installed in Lab 6)
  python3 -m venv --system-site-packages .venv
fi
source .venv/bin/activate
if [ "$(cat .venv/.extras 2>/dev/null)" != "$EXTRAS" ]; then
  echo "[run.sh] installing the project with extras [$EXTRAS] (first time: several minutes) ..."
  # As in Lab 6: skip piwheels (Raspberry Pi OS's default extra index, slow / unstable); PyPI already has
  # aarch64 wheels for every dependency on a 64-bit Pi 5
  export PIP_CONFIG_FILE=/dev/null
  pip install -q --upgrade pip
  if [[ ",$EXTRAS," == *",s0,"* ]]; then
    # CPU build of torch, as in Lab 6: the PyPI build for Linux ARM pulls ~4.5 GB of NVIDIA CUDA libraries
    # (nvidia-*, triton) that are useless on the Pi. Installed first, so the extras below find it satisfied.
    pip install -q torch --index-url https://download.pytorch.org/whl/cpu
  fi
  pip install -q -e ".[${EXTRAS}]"
  echo "$EXTRAS" > .venv/.extras
fi
[ -f models/silero/silero_vad.onnx ] || python scripts/setup_models.py piper silero

export TRANSLATOR_CONFIG="$CONFIG"
# A single worker: one set of models in RAM, one user at a time
exec uvicorn translator.edge_server:app --host 0.0.0.0 --port "${PORT:-8000}"
