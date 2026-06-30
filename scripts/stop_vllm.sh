#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PID_FILE="$ROOT_DIR/logs/vllm/vllm.pid"
STATE_FILE="$ROOT_DIR/logs/vllm/vllm_state.json"
mkdir -p "$ROOT_DIR/logs/vllm"

if [ ! -f "$PID_FILE" ]; then
  echo "No vLLM PID file found."
  nvidia-smi > "$ROOT_DIR/logs/vllm/nvidia_after_stop.txt" 2>&1 || true
  exit 0
fi

PID="$(cat "$PID_FILE" || true)"
if [ -z "$PID" ]; then
  rm -f "$PID_FILE" "$STATE_FILE"
  exit 0
fi

if kill -0 "$PID" >/dev/null 2>&1; then
  echo "Stopping vLLM PID $PID"
  kill "$PID" || true
  for _ in $(seq 1 60); do
    if ! kill -0 "$PID" >/dev/null 2>&1; then
      break
    fi
    sleep 2
  done
  if kill -0 "$PID" >/dev/null 2>&1; then
    echo "vLLM PID $PID did not stop after SIGTERM; sending SIGKILL"
    kill -9 "$PID" || true
  fi
else
  echo "vLLM PID $PID is not running"
fi
rm -f "$PID_FILE" "$STATE_FILE"
sleep 3
nvidia-smi > "$ROOT_DIR/logs/vllm/nvidia_after_stop.txt" 2>&1 || true
echo "vLLM stopped."
