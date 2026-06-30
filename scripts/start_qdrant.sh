#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
mkdir -p data/qdrant_storage logs/qdrant
if ! command -v docker >/dev/null 2>&1; then
  echo "ERROR: docker is not installed" >&2
  exit 1
fi
docker compose up -d qdrant | tee logs/qdrant/start_qdrant.log
PYTHON_BIN="${PYTHON:-$ROOT_DIR/.venv/bin/python}"
"$PYTHON_BIN" - <<'PY'
import time
import requests
url = 'http://127.0.0.1:6333/collections'
last = None
for _ in range(120):
    try:
        r = requests.get(url, timeout=2)
        if r.status_code == 200:
            print('Qdrant is ready:', url)
            raise SystemExit(0)
        last = f'HTTP {r.status_code}: {r.text[:200]}'
    except Exception as exc:
        last = str(exc)
    time.sleep(1)
raise SystemExit(f'Qdrant did not become ready: {last}')
PY
