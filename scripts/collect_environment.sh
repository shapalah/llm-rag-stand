#!/usr/bin/env bash
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="$ROOT_DIR/logs/environment"
OUT_TXT="$LOG_DIR/environment.txt"
OUT_JSON="$LOG_DIR/environment.json"
mkdir -p "$LOG_DIR"
: > "$OUT_TXT"

run_cmd() {
  {
    echo "================================================================================"
    echo "COMMAND: $*"
    echo "--------------------------------------------------------------------------------"
  } >> "$OUT_TXT"
  "$@" >> "$OUT_TXT" 2>&1
  local status=$?
  echo "[exit_code=$status]" >> "$OUT_TXT"
  echo >> "$OUT_TXT"
  return 0
}

run_cmd date --iso-8601=seconds
run_cmd hostname
run_cmd lsb_release -a
run_cmd uname -a
run_cmd lscpu
run_cmd free -h
run_cmd df -h
run_cmd lsblk
run_cmd nvidia-smi
run_cmd nvidia-smi --query-gpu=index,name,uuid,memory.total,memory.free,driver_version --format=csv
run_cmd python3 --version
run_cmd vllm --version
run_cmd docker --version
run_cmd git --version

PYTHON_BIN="${PYTHON:-python3}"
"$PYTHON_BIN" - "$OUT_JSON" <<'PY'
import json
import re
import subprocess
import sys

out_path = sys.argv[1]
errors = {}

def run(args):
    try:
        proc = subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    except FileNotFoundError as exc:
        errors[' '.join(args)] = str(exc)
        return None, str(exc), 127
    stdout = proc.stdout.strip()
    stderr = proc.stderr.strip()
    if proc.returncode != 0:
        errors[' '.join(args)] = stderr or stdout or f'exit code {proc.returncode}'
    return stdout, stderr, proc.returncode

def first_value(cmd):
    stdout, stderr, code = run(cmd)
    if code == 0 and stdout:
        return stdout.splitlines()[0].strip()
    return None

def parse_lscpu(text):
    data = {}
    if not text:
        return data
    for line in text.splitlines():
        if ':' in line:
            key, value = line.split(':', 1)
            data[key.strip()] = value.strip()
    return data

def parse_free(text):
    if not text:
        return None
    for line in text.splitlines():
        if line.startswith('Mem:'):
            parts = line.split()
            if len(parts) >= 2:
                return parts[1]
    return None

def parse_df(text):
    if not text:
        return None, None
    lines = [line.split() for line in text.splitlines() if line.strip()]
    if len(lines) >= 2 and len(lines[1]) >= 4:
        return lines[1][1], lines[1][3]
    return None, None

def parse_gpus(text):
    gpus = []
    if not text:
        return gpus
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) >= 6:
            gpus.append({
                'index': parts[0],
                'name': parts[1],
                'uuid': parts[2],
                'memory_total': parts[3],
                'memory_free': parts[4],
                'driver_version': parts[5],
            })
    return gpus

ubuntu_version = first_value(['lsb_release', '-ds'])
kernel_version = first_value(['uname', '-a'])
lscpu_out, _, _ = run(['lscpu'])
lscpu = parse_lscpu(lscpu_out)
free_out, _, _ = run(['free', '-h'])
df_out, _, _ = run(['df', '-h', '/'])
disk_total, disk_free = parse_df(df_out)
gpu_query, _, _ = run(['nvidia-smi', '--query-gpu=index,name,uuid,memory.total,memory.free,driver_version', '--format=csv,noheader'])
gpus = parse_gpus(gpu_query)
nvidia_out, _, _ = run(['nvidia-smi'])
cuda_match = re.search(r'CUDA Version:\s*([^|\n]+)', nvidia_out or '')
try:
    cpu_cores = int(lscpu.get('CPU(s)', ''))
except Exception:
    cpu_cores = None

result = {
    'timestamp': first_value(['date', '--iso-8601=seconds']),
    'hostname': first_value(['hostname']),
    'ubuntu_version': ubuntu_version,
    'kernel_version': kernel_version,
    'cpu_model': lscpu.get('Model name'),
    'cpu_cores': cpu_cores,
    'ram_total': parse_free(free_out),
    'disk_total': disk_total,
    'disk_free': disk_free,
    'gpus': gpus,
    'nvidia_driver': gpus[0]['driver_version'] if gpus else None,
    'cuda_version': cuda_match.group(1).strip() if cuda_match else None,
    'python_version': first_value(['python3', '--version']),
    'vllm_version': first_value(['vllm', '--version']),
    'docker_version': first_value(['docker', '--version']),
    'git_version': first_value(['git', '--version']),
    'command_errors': errors,
}
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
    f.write('\n')
PY

echo "Environment logs written to:"
echo "  $OUT_TXT"
echo "  $OUT_JSON"
