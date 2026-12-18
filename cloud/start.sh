#!/usr/bin/env bash
# Start the cloud server in a tmux session named cloud_server (run by `scripts/cloud.py up`).
# Logs: ~/cloud/server.log   Attach: tmux attach -t cloud_server
set -e
cd "$(dirname "$0")"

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
LIBS=$(python3 -c 'import os, nvidia.cublas.lib, nvidia.cudnn.lib; print(os.path.dirname(nvidia.cublas.lib.__file__) + ":" + os.path.dirname(nvidia.cudnn.lib.__file__))')
# CONTAINER_ID / CONTAINER_API_KEY are passed explicitly: tmux does not always inherit the container env
tmux new-session -d -s cloud_server \
  "export LD_LIBRARY_PATH=$LIBS:\$LD_LIBRARY_PATH CONTAINER_ID=${CONTAINER_ID:-} CONTAINER_API_KEY=${CONTAINER_API_KEY:-} IDLE_STOP_MIN=${IDLE_STOP_MIN:-30}; \
   uvicorn cloud_server:app --host 127.0.0.1 --port 8001 2>&1 | tee server.log"
echo "[start] cloud_server started (tmux session cloud_server), loading models ..."
