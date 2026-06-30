#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FORCE=0
for arg in "$@"; do
  case "$arg" in
    --force) FORCE=1 ;;
    *) echo "Unknown argument: $arg" >&2; exit 2 ;;
  esac
done

PYTHON_BIN="${PYTHON:-$ROOT_DIR/.venv/bin/python}"
if [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN="${PYTHON:-python3}"
fi
if [ -d "$ROOT_DIR/.venv/bin" ]; then
  export PATH="$ROOT_DIR/.venv/bin:$PATH"
fi
mkdir -p "$ROOT_DIR/results/combined" "$ROOT_DIR/logs/vllm"

FAILED_REPORT="$ROOT_DIR/results/combined/FAILED_RUN_REPORT.md"
CURRENT_STAGE="initialization"
CURRENT_COMMAND=""

write_failed_report() {
  local exit_code="$1"
  {
    echo "# FAILED RUN REPORT"
    echo
    echo "- Этап сбоя: $CURRENT_STAGE"
    echo "- Код выхода: $exit_code"
    echo "- Выполненная команда: \`$CURRENT_COMMAND\`"
    echo "- Время: $(date --iso-8601=seconds || true)"
    echo
    echo "## Состояние сервера"
    echo '```text'
    hostname || true
    uname -a || true
    free -h || true
    df -h / || true
    echo '```'
    echo
    echo "## Состояние GPU"
    echo '```text'
    nvidia-smi || true
    echo '```'
    echo
    echo "## Уже выполненные действия"
    echo '```text'
    find "$ROOT_DIR" -maxdepth 3 -type f \( -name 'manifest.json' -o -name 'answers_without_rag.jsonl' -o -name 'environment.json' -o -name 'openbao_manifest.json' \) -print 2>/dev/null || true
    echo '```'
    echo
    echo "## Предлагаемый способ исправления"
    echo
    echo "Проверьте полный журнал соответствующего этапа в \`logs/\`, устраните причину сбоя, затем повторите \`./scripts/run_all_without_rag.sh\`. Успешные ответы будут сохранены и без \`--force\` не перезапишутся."
  } > "$FAILED_REPORT"
  echo "Failure report written: $FAILED_REPORT" >&2
}

on_error() {
  local exit_code="$?"
  ./scripts/stop_vllm.sh || true
  write_failed_report "$exit_code"
  exit "$exit_code"
}
trap on_error ERR
trap './scripts/stop_vllm.sh || true' EXIT

run_stage() {
  CURRENT_STAGE="$1"
  shift
  CURRENT_COMMAND="$*"
  echo "================================================================================"
  echo "Stage: $CURRENT_STAGE"
  echo "Command: $CURRENT_COMMAND"
  echo "================================================================================"
  "$@"
}

cd "$ROOT_DIR"

run_stage "фиксация конфигурации сервера" ./scripts/collect_environment.sh
run_stage "загрузка и проверка моделей" "$PYTHON_BIN" scripts/download_models.py --all
run_stage "остановка возможного старого vLLM" ./scripts/stop_vllm.sh

run_stage "запуск Qwen3-14B-AWQ" ./scripts/start_vllm.sh qwen3_14b
run_stage "ожидание Qwen3-14B-AWQ" "$PYTHON_BIN" scripts/wait_for_vllm.py --model Qwen3-14B-AWQ
if [ "$FORCE" -eq 1 ]; then
  run_stage "тестирование Qwen3-14B-AWQ" "$PYTHON_BIN" scripts/run_tests_without_rag.py qwen3_14b --force
else
  run_stage "тестирование Qwen3-14B-AWQ" "$PYTHON_BIN" scripts/run_tests_without_rag.py qwen3_14b
fi
run_stage "остановка Qwen3-14B-AWQ" ./scripts/stop_vllm.sh
run_stage "проверка освобождения GPU после Qwen3" nvidia-smi

run_stage "запуск Qwen2.5-Coder-14B-Instruct-AWQ" ./scripts/start_vllm.sh qwen25_coder_14b
run_stage "ожидание Qwen2.5-Coder-14B-Instruct-AWQ" "$PYTHON_BIN" scripts/wait_for_vllm.py --model Qwen2.5-Coder-14B-Instruct-AWQ
if [ "$FORCE" -eq 1 ]; then
  run_stage "тестирование Qwen2.5-Coder-14B-Instruct-AWQ" "$PYTHON_BIN" scripts/run_tests_without_rag.py qwen25_coder_14b --force
else
  run_stage "тестирование Qwen2.5-Coder-14B-Instruct-AWQ" "$PYTHON_BIN" scripts/run_tests_without_rag.py qwen25_coder_14b
fi
run_stage "остановка Qwen2.5-Coder-14B-Instruct-AWQ" ./scripts/stop_vllm.sh

run_stage "формирование общего журнала" "$PYTHON_BIN" scripts/build_combined_results.py

"$PYTHON_BIN" - <<'PY'
import json
from datetime import datetime, timezone
from pathlib import Path
root = Path.cwd()
summary = {
    'finished_at': datetime.now(timezone.utc).isoformat(),
    'mode': 'without_rag',
    'rag_enabled': False,
    'combined_txt': 'results/combined/all_answers_without_rag.txt',
    'combined_metrics_csv': 'results/combined/metrics_without_rag.csv',
    'comparison_template_csv': 'results/combined/comparison_template.csv',
}
(root / 'results/combined/run_status.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
PY

echo "Run completed successfully."
