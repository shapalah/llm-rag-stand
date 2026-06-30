#!/usr/bin/env bash
set -euo pipefail

MODEL_KEY="${1:-}"
if [ -z "$MODEL_KEY" ]; then
  echo "Usage: $0 <model_config_key>" >&2
  exit 2
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON:-$ROOT_DIR/.venv/bin/python}"
if [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN="${PYTHON:-python3}"
fi
if [ -d "$ROOT_DIR/.venv/bin" ]; then
  export PATH="$ROOT_DIR/.venv/bin:$PATH"
fi
# vLLM 0.24/flashinfer may need nvcc during warmup. The pip CUDA package
# installs it under site-packages rather than /usr/local/cuda.
if [ -z "${CUDA_HOME:-}" ]; then
  CUDA_CANDIDATE="$($PYTHON_BIN - <<'PYCUDA'
from pathlib import Path
import site
candidates = []
for base in site.getsitepackages():
    candidates.append(Path(base) / 'nvidia' / 'cu13')
    candidates.append(Path(base) / 'nvidia' / 'cuda_nvcc')
for candidate in candidates:
    if (candidate / 'bin' / 'nvcc').exists():
        print(candidate)
        break
PYCUDA
)"
  if [ -n "$CUDA_CANDIDATE" ]; then
    export CUDA_HOME="$CUDA_CANDIDATE"
    export CUDA_PATH="$CUDA_CANDIDATE"
    export PATH="$CUDA_CANDIDATE/bin:$PATH"
    export LD_LIBRARY_PATH="$CUDA_CANDIDATE/lib:$CUDA_CANDIDATE/lib64:${LD_LIBRARY_PATH:-}"
  fi
fi
VLLM_BIN="${VLLM_BIN:-}"
# Avoid flashinfer sampler JIT failures on hosts where CUDA compiler and bundled headers do not match.
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"

if [ -z "$VLLM_BIN" ]; then
  if [ -x "$ROOT_DIR/.venv/bin/vllm" ]; then
    VLLM_BIN="$ROOT_DIR/.venv/bin/vllm"
  else
    VLLM_BIN="$(command -v vllm || true)"
  fi
fi
if [ -z "$VLLM_BIN" ]; then
  echo "ERROR: vllm executable not found. Install requirements first." >&2
  exit 1
fi

read_config() {
  "$PYTHON_BIN" - "$ROOT_DIR" "$MODEL_KEY" <<'PY'
import json
import sys
from pathlib import Path
import yaml
root = Path(sys.argv[1])
key = sys.argv[2]
models = yaml.safe_load((root / 'configs/models.yaml').read_text(encoding='utf-8'))['models']
gen = yaml.safe_load((root / 'configs/generation.yaml').read_text(encoding='utf-8'))
if key not in models:
    raise SystemExit(f'Unknown model key: {key}')
model = models[key]
vllm = gen['vllm']
out = {
    'local_path': str(root / model['local_path']),
    'served_model_name': model['served_model_name'],
    'gpu': str(model['gpu']),
    'vllm_log': str(root / model['vllm_log']),
    'host': vllm['host'],
    'port': int(vllm['port']),
    'max_model_len': int(vllm['max_model_len']),
    'gpu_memory_utilization': float(vllm['gpu_memory_utilization']),
    'max_num_seqs': int(vllm['max_num_seqs']),
    'tensor_parallel_size': int(vllm['tensor_parallel_size']),
}
print(json.dumps(out))
PY
}

CONFIG_JSON="$(read_config)"
LOCAL_PATH="$($PYTHON_BIN -c 'import json,sys; print(json.loads(sys.argv[1])["local_path"])' "$CONFIG_JSON")"
SERVED_NAME="$($PYTHON_BIN -c 'import json,sys; print(json.loads(sys.argv[1])["served_model_name"])' "$CONFIG_JSON")"
GPU="$($PYTHON_BIN -c 'import json,sys; print(json.loads(sys.argv[1])["gpu"])' "$CONFIG_JSON")"
VLLM_LOG="$($PYTHON_BIN -c 'import json,sys; print(json.loads(sys.argv[1])["vllm_log"])' "$CONFIG_JSON")"
HOST="$($PYTHON_BIN -c 'import json,sys; print(json.loads(sys.argv[1])["host"])' "$CONFIG_JSON")"
PORT="$($PYTHON_BIN -c 'import json,sys; print(json.loads(sys.argv[1])["port"])' "$CONFIG_JSON")"
MAX_MODEL_LEN="$($PYTHON_BIN -c 'import json,sys; print(json.loads(sys.argv[1])["max_model_len"])' "$CONFIG_JSON")"
GPU_UTIL="$($PYTHON_BIN -c 'import json,sys; print(json.loads(sys.argv[1])["gpu_memory_utilization"])' "$CONFIG_JSON")"
MAX_NUM_SEQS="$($PYTHON_BIN -c 'import json,sys; print(json.loads(sys.argv[1])["max_num_seqs"])' "$CONFIG_JSON")"
TP_SIZE="$($PYTHON_BIN -c 'import json,sys; print(json.loads(sys.argv[1])["tensor_parallel_size"])' "$CONFIG_JSON")"

mkdir -p "$ROOT_DIR/logs/vllm" "$(dirname "$VLLM_LOG")"
PID_FILE="$ROOT_DIR/logs/vllm/vllm.pid"
STATE_FILE="$ROOT_DIR/logs/vllm/vllm_state.json"

if [ ! -d "$LOCAL_PATH" ]; then
  echo "ERROR: model path does not exist: $LOCAL_PATH" >&2
  exit 1
fi
if [ ! -f "$LOCAL_PATH/config.json" ]; then
  echo "ERROR: model path is missing config.json: $LOCAL_PATH" >&2
  exit 1
fi

if [ -f "$PID_FILE" ]; then
  OLD_PID="$(cat "$PID_FILE" || true)"
  if [ -n "$OLD_PID" ] && kill -0 "$OLD_PID" >/dev/null 2>&1; then
    echo "ERROR: previous vLLM process is still running with PID $OLD_PID. Run ./scripts/stop_vllm.sh first." >&2
    exit 1
  fi
  rm -f "$PID_FILE"
fi

"$PYTHON_BIN" - "$HOST" "$PORT" <<'PY'
import socket
import sys
host = sys.argv[1]
port = int(sys.argv[2])
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.settimeout(1)
try:
    code = s.connect_ex((host, port))
finally:
    s.close()
if code == 0:
    raise SystemExit(f'ERROR: port {host}:{port} is already in use')
PY

nvidia-smi > "$ROOT_DIR/logs/vllm/${MODEL_KEY}_nvidia_before_start.txt" 2>&1 || true
CMD=("$VLLM_BIN" serve "$LOCAL_PATH"
  --served-model-name "$SERVED_NAME"
  --host "$HOST"
  --port "$PORT"
  --quantization awq
  --max-model-len "$MAX_MODEL_LEN"
  --gpu-memory-utilization "$GPU_UTIL"
  --max-num-seqs "$MAX_NUM_SEQS"
  --tensor-parallel-size "$TP_SIZE"
  --generation-config vllm
)
printf '%q ' "CUDA_VISIBLE_DEVICES=$GPU" "${CMD[@]}" > "$ROOT_DIR/logs/vllm/${MODEL_KEY}_command.txt"
echo >> "$ROOT_DIR/logs/vllm/${MODEL_KEY}_command.txt"

: > "$VLLM_LOG"
echo "[$(date --iso-8601=seconds)] starting vLLM for $MODEL_KEY" >> "$VLLM_LOG"
echo "Command saved to logs/vllm/${MODEL_KEY}_command.txt" >> "$VLLM_LOG"
(
  cd "$ROOT_DIR"
  export CUDA_VISIBLE_DEVICES="$GPU"
  exec "${CMD[@]}"
) >> "$VLLM_LOG" 2>&1 &
PID=$!
echo "$PID" > "$PID_FILE"
"$PYTHON_BIN" - "$STATE_FILE" "$MODEL_KEY" "$SERVED_NAME" "$GPU" "$HOST" "$PORT" "$PID" <<'PY'
import json
import sys
from datetime import datetime, timezone
path, key, served, gpu, host, port, pid = sys.argv[1:]
data = {
    'model_key': key,
    'served_model_name': served,
    'gpu': gpu,
    'host': host,
    'port': int(port),
    'pid': int(pid),
    'started_at': datetime.now(timezone.utc).isoformat(),
}
with open(path, 'w', encoding='utf-8') as f:
    json.dump(data, f, ensure_ascii=False, indent=2)
    f.write('\n')
PY
sleep 5
if ! kill -0 "$PID" >/dev/null 2>&1; then
  echo "ERROR: vLLM process exited early. Last log lines:" >&2
  tail -200 "$VLLM_LOG" >&2 || true
  exit 1
fi

echo "vLLM started for $MODEL_KEY with PID $PID. Log: $VLLM_LOG"
