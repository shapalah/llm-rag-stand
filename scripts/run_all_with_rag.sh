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
if [ ! -x "$PYTHON_BIN" ]; then PYTHON_BIN="${PYTHON:-python3}"; fi
if [ -d "$ROOT_DIR/.venv/bin" ]; then export PATH="$ROOT_DIR/.venv/bin:$PATH"; fi
mkdir -p "$ROOT_DIR/results/combined" "$ROOT_DIR/logs/vllm" "$ROOT_DIR/logs/qdrant" "$ROOT_DIR/logs/rag"
FAILED_REPORT="$ROOT_DIR/results/combined/FAILED_RAG_RUN_REPORT.md"
CURRENT_STAGE="initialization"
CURRENT_COMMAND=""
write_failed_report() {
  local exit_code="$1"
  {
    echo "# FAILED RAG RUN REPORT"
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
    echo "## Состояние Qdrant"
    echo '```text'
    docker compose ps qdrant || true
    echo '```'
    echo
    echo "## Уже выполненные действия"
    echo '```text'
    find "$ROOT_DIR" -maxdepth 4 -type f \( -name 'answers_with_rag.jsonl' -o -name 'retrieved_contexts_with_rag.jsonl' -o -name 'index_manifest.json' -o -name 'run_manifest_with_rag.json' -o -name 'manifest.json' \) -print 2>/dev/null || true
    echo '```'
    echo
    echo "## Предлагаемый способ исправления"
    echo
    echo "Проверьте журнал этапа в \`logs/\`, устраните причину сбоя и повторите \`./scripts/run_all_with_rag.sh\`. Успешные ответы без \`--force\` не перезаписываются."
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
  CURRENT_STAGE="$1"; shift; CURRENT_COMMAND="$*"
  echo "================================================================================"
  echo "Stage: $CURRENT_STAGE"
  echo "Command: $CURRENT_COMMAND"
  echo "================================================================================"
  "$@"
}
cd "$ROOT_DIR"
run_stage "фиксация конфигурации сервера" ./scripts/collect_environment.sh
run_stage "проверка документов RAG" "$PYTHON_BIN" scripts/check_rag_documents.py
run_stage "загрузка RAG-моделей" "$PYTHON_BIN" scripts/download_rag_models.py --all
run_stage "запуск Qdrant" ./scripts/start_qdrant.sh
if [ "$FORCE" -eq 1 ]; then
  run_stage "индексация документов" "$PYTHON_BIN" scripts/index_documents.py --force
  run_stage "retrieval cache" "$PYTHON_BIN" scripts/test_retrieval.py --force
else
  run_stage "индексация документов" "$PYTHON_BIN" scripts/index_documents.py
  run_stage "retrieval cache" "$PYTHON_BIN" scripts/test_retrieval.py
fi
run_stage "оценка retrieval" "$PYTHON_BIN" scripts/evaluate_retrieval.py
run_stage "остановка возможного старого vLLM" ./scripts/stop_vllm.sh
run_stage "запуск Qwen3-14B-AWQ" ./scripts/start_vllm.sh qwen3_14b
run_stage "ожидание Qwen3-14B-AWQ" "$PYTHON_BIN" scripts/wait_for_vllm.py --model Qwen3-14B-AWQ
if [ "$FORCE" -eq 1 ]; then run_stage "RAG-тестирование Qwen3-14B-AWQ" "$PYTHON_BIN" scripts/run_tests_with_rag.py qwen3_14b --force; else run_stage "RAG-тестирование Qwen3-14B-AWQ" "$PYTHON_BIN" scripts/run_tests_with_rag.py qwen3_14b; fi
run_stage "остановка Qwen3-14B-AWQ" ./scripts/stop_vllm.sh
run_stage "проверка освобождения GPU после Qwen3" nvidia-smi
run_stage "запуск Qwen2.5-Coder-14B-Instruct-AWQ" ./scripts/start_vllm.sh qwen25_coder_14b
run_stage "ожидание Qwen2.5-Coder-14B-Instruct-AWQ" "$PYTHON_BIN" scripts/wait_for_vllm.py --model Qwen2.5-Coder-14B-Instruct-AWQ
if [ "$FORCE" -eq 1 ]; then run_stage "RAG-тестирование Qwen2.5-Coder-14B-Instruct-AWQ" "$PYTHON_BIN" scripts/run_tests_with_rag.py qwen25_coder_14b --force; else run_stage "RAG-тестирование Qwen2.5-Coder-14B-Instruct-AWQ" "$PYTHON_BIN" scripts/run_tests_with_rag.py qwen25_coder_14b; fi
run_stage "остановка Qwen2.5-Coder-14B-Instruct-AWQ" ./scripts/stop_vllm.sh
run_stage "формирование общего журнала RAG" "$PYTHON_BIN" scripts/build_combined_rag_results.py
echo "RAG run completed successfully."
