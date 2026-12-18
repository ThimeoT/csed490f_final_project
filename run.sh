#!/usr/bin/env bash
# Start the live translator on the Pi (same role as Lab 7's run.sh).
# Usage: ./run.sh [config]            default: configs/s1_int8.yaml
#        EXTRAS=s0,s1 ./run.sh configs/s0_baseline.yaml   (the baseline needs torch)
set -e
cd "$(dirname "$0")"
CONFIG="${1:-configs/s1_int8.yaml}"
EXTRAS="${EXTRAS:-s1,hailo}"

if [ ! -d .venv ]; then
  # --system-site-packages: sees hailo_platform installed by `sudo apt install hailo-all`
  python3 -m venv --system-site-packages .venv
  .venv/bin/pip install -q -e ".[${EXTRAS}]"
fi
source .venv/bin/activate
[ -f models/silero/silero_vad.onnx ] || python scripts/setup_models.py piper silero

export TRANSLATOR_CONFIG="$CONFIG"
# A single worker: one set of models in RAM, one user at a time
exec uvicorn translator.edge_server:app --host 0.0.0.0 --port "${PORT:-8000}"
