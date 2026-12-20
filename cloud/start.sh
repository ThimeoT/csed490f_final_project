#!/usr/bin/env bash
# Start the cloud server in a tmux session named cloud_server (run by `scripts/cloud.py up`).
# Logs: ~/cloud/server.log   Attach: tmux attach -t cloud_server
set -e
cd "$(dirname "$0")"
# same Python as setup.sh (/venv/main on Vast.ai images)
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f /venv/main/bin/activate ]; then . /venv/main/bin/activate; fi

if tmux has-session -t cloud_server 2>/dev/null; then
  echo "[start] cloud_server is already running"
  exit 0
fi

# Vast.ai sets CONTAINER_ID / CONTAINER_API_KEY in the container; an SSH session may not have them,
# so read them from the environment of the container's main process if needed (idle auto-stop).
for v in CONTAINER_ID CONTAINER_API_KEY; do
  if [ -z "${!v}" ] && [ -r /proc/1/environ ]; then
    export "$v=$(tr '\0' '\n' < /proc/1/environ | grep "^$v=" | cut -d= -f2-)"
  fi
done
[ -n "$CONTAINER_ID" ] && echo "[start] instance id $CONTAINER_ID (idle auto-stop available)" \
  || echo "[start] WARNING: CONTAINER_ID not found, idle auto-stop will only log a warning"

# make the pip-installed cuBLAS / cuDNN visible to CTranslate2
# (__path__, not __file__: recent nvidia-* wheels are namespace packages without __init__.py)
LIBS=$(python3 -c 'import nvidia.cublas.lib as b, nvidia.cudnn.lib as d; print(list(b.__path__)[0] + ":" + list(d.__path__)[0])')
PY=$(command -v python3)   # absolute path: an already running tmux server may not have the venv in its PATH
# CONTAINER_ID / CONTAINER_API_KEY are passed explicitly: tmux does not always inherit the container env
tmux new-session -d -s cloud_server \
  "export LD_LIBRARY_PATH=$LIBS:\$LD_LIBRARY_PATH CONTAINER_ID=${CONTAINER_ID:-} CONTAINER_API_KEY=${CONTAINER_API_KEY:-} IDLE_STOP_MIN=${IDLE_STOP_MIN:-30}; \
   $PY -m uvicorn cloud_server:app --host 127.0.0.1 --port 8001 2>&1 | tee server.log"
echo "[start] cloud_server started (tmux session cloud_server), loading models ..."
