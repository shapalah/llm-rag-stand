# llm-rag-stand

Локальный исследовательский стенд для воспроизводимого тестирования больших языковых моделей в двух режимах:

- без RAG: модель отвечает только на основе собственных знаний;
- с RAG: модель получает найденные фрагменты локального корпуса нормативных и технических документов.

Проект подготовлен для экспериментов с вопросами по сертификации средств защиты информации ФСТЭК России, безопасной разработке программного обеспечения и проверке влияния RAG на качество ответов.

## Возможности

- фиксация конфигурации сервера и программного окружения;
- загрузка OpenBao `v2.5.4` и выделение документации в отдельный корпус;
- загрузка локальных моделей Qwen через Hugging Face Hub;
- запуск моделей через vLLM на `127.0.0.1`;
- запуск Qdrant в Docker Compose только на локальном интерфейсе;
- индексация документов, retrieval, rerank и сохранение использованных контекстов;
- последовательное тестирование двух LLM на одинаковом наборе из 10 вопросов;
- сохранение полных ответов, метрик генерации, manifest-файлов и CSV для ручной оценки.

## Требования

Рекомендуемая конфигурация:

- Ubuntu Server;
- NVIDIA GPU с поддержкой CUDA, для 14B AWQ моделей желательно не менее 24 ГБ VRAM;
- CPU 16+ ядер;
- RAM 64+ ГБ;
- SSD/NVMe с запасом от 100 ГБ;
- Docker и Docker Compose;
- Python 3.10+;
- vLLM.

Проверенный стенд:

- `2 x NVIDIA RTX A5000 24 GB`;
- `128 GB RAM`;
- `vLLM 0.24.0`;
- Qdrant `v1.12.5`.

## Структура проекта

```text
llm-rag-stand/
├── models/
├── documents/
│   ├── fstec/
│   └── software_project/
│       └── openbao/
├── source_code/
│   └── openbao/
├── scripts/
├── configs/
├── prompts/
├── tests/
├── results/
│   ├── qwen3-14b/
│   ├── qwen2.5-coder-14b/
│   └── combined/
└── logs/
```

Назначение основных директорий:

- `models/` — локальные снапшоты моделей и manifest-файлы загрузки;
- `documents/fstec/` — нормативные документы ФСТЭК России и ГОСТ;
- `documents/software_project/openbao/` — выделенная документация OpenBao;
- `source_code/openbao/` — локальный клон OpenBao для подготовки корпуса;
- `scripts/` — сценарии подготовки, загрузки, индексации и тестирования;
- `configs/` — параметры моделей, генерации, RAG и Qdrant;
- `prompts/` — системные инструкции и шаблоны запросов;
- `tests/` — вопросы, ожидаемые источники и шаблоны ручной оценки;
- `results/` — ответы моделей, метрики и сравнительные таблицы;
- `logs/` — журналы окружения, загрузок и запусков.

Крупные и автоматически создаваемые файлы исключены из Git через `.gitignore`: веса моделей, клон OpenBao, Qdrant storage, результаты, журналы и локальные документы.

## Быстрый старт

```bash
cp .env.example .env
make setup
make env
```

Если Hugging Face требует авторизацию, укажите токен в `.env` или экспортируйте переменную:

```bash
export HF_TOKEN=hf_xxx
```

Токен не должен попадать в Git или журналы.

## Подготовка данных

Загрузить OpenBao и подготовить документацию:

```bash
make openbao
```

Проверить наличие нормативного корпуса для RAG:

```bash
make documents-check
```

Файлы ФСТЭК и ГОСТ можно положить вручную в `documents/fstec/`; manifest корпуса хранится в `documents/fstec/download_manifest.json`.

## Загрузка моделей

Основные модели для генерации:

```bash
make download-models
```

RAG-модели для embedding и rerank:

```bash
make download-rag-models
```

Используемые репозитории:

- `Qwen/Qwen3-14B-AWQ`;
- `Qwen/Qwen2.5-Coder-14B-Instruct-AWQ`;
- `Qwen/Qwen3-Embedding-0.6B`;
- `Qwen/Qwen3-Reranker-0.6B`.

Для каждой модели сохраняется `manifest.json` с resolved revision.

## Тестирование Без RAG

Полный последовательный запуск двух моделей:

```bash
make run-without-rag
```

Результаты:

- `results/qwen3-14b/answers_without_rag.txt`;
- `results/qwen2.5-coder-14b/answers_without_rag.txt`;
- `results/combined/all_answers_without_rag.txt`;
- `results/combined/metrics_without_rag.csv`.

## Тестирование С RAG

Запустить Qdrant:

```bash
make qdrant-up
```

Построить индекс:

```bash
make index
```

Сформировать retrieval-cache для вопросов:

```bash
make retrieve
make retrieval-report
```

Запустить обе модели с одинаковыми RAG-контекстами:

```bash
make run-with-rag
```

Результаты:

- `results/qwen3-14b/answers_with_rag.txt`;
- `results/qwen2.5-coder-14b/answers_with_rag.txt`;
- `results/combined/all_answers_with_rag.txt`;
- `results/combined/metrics_with_rag.csv`;
- `results/combined/retrieved_contexts_with_rag.jsonl`;
- `results/combined/comparison_with_without_rag.csv`.

## Ручная Оценка

Автоматическая оценка ответов другой LLM не используется. CSV-файлы содержат пустые поля `score` и `comment` для ручной проверки:

- `results/qwen3-14b/metrics_with_rag.csv`;
- `results/qwen2.5-coder-14b/metrics_with_rag.csv`;
- `results/combined/comparison_with_without_rag.csv`;
- `results/combined/table_4_scores_with_rag.md`.

## Восстановление После Ошибки

Сценарии поддерживают повторный запуск. Успешные ответы не перезаписываются без параметра `--force`.

```bash
./scripts/run_all_without_rag.sh
./scripts/run_all_with_rag.sh
```

Принудительный повтор:

```bash
./scripts/run_all_without_rag.sh --force
./scripts/run_all_with_rag.sh --force
```

При сбое создаются отчёты:

- `results/combined/FAILED_RUN_REPORT.md`;
- `results/combined/FAILED_RAG_RUN_REPORT.md`.

## Очистка

Остановить сервисы:

```bash
make stop
```

Удалить автоматически созданные данные:

```bash
make clean-generated
```

Команда очистки удаляет локальные модели, индексы, результаты, логи и подготовленные корпуса. Используйте её только после сохранения нужных артефактов.

## Безопасность

- vLLM и Qdrant запускаются только на `127.0.0.1`;
- `HF_TOKEN` не сохраняется в репозиторий;
- код, сгенерированный моделями, не исполняется;
- ответы моделей сохраняются без ручного исправления;
- результаты RAG фиксируют использованные источники и хэши контекста.

