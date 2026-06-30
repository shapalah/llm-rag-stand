#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
COMBINED = ROOT / 'results' / 'combined'
ORDER = ['qwen3_14b', 'qwen25_coder_14b']


def load_yaml(path):
    return yaml.safe_load(path.read_text(encoding='utf-8'))


def read_scores() -> dict[tuple[str, int], str]:
    path = ROOT / 'tests' / 'manual_scores_without_rag.csv'
    scores = {}
    if not path.exists():
        return scores
    with path.open('r', encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            scores[(row['model'], int(row['question_id']))] = row.get('score', '')
    return scores


def main() -> int:
    COMBINED.mkdir(parents=True, exist_ok=True)
    models = load_yaml(ROOT / 'configs' / 'models.yaml')['models']
    questions = json.loads((ROOT / 'tests' / 'normative_questions.json').read_text(encoding='utf-8'))
    scores = read_scores()

    all_txt = COMBINED / 'all_answers_with_rag.txt'
    with all_txt.open('w', encoding='utf-8') as out:
        for key in ORDER:
            cfg = models[key]
            path = ROOT / cfg['result_dir'] / 'answers_with_rag.txt'
            if path.exists():
                text = path.read_text(encoding='utf-8')
                out.write(text)
                if text and not text.endswith('\n'):
                    out.write('\n')
            else:
                out.write('=' * 80 + '\n')
                out.write(f"Название модели: {cfg['display_name']}\n")
                out.write('Режим: с технологией RAG\n')
                out.write(f'Журнал отсутствует: {path.relative_to(ROOT)}\n')
                out.write('=' * 80 + '\n')

    metrics_out = COMBINED / 'metrics_with_rag.csv'
    header_written = False
    with metrics_out.open('w', encoding='utf-8', newline='') as out:
        writer = None
        for key in ORDER:
            cfg = models[key]
            path = ROOT / cfg['result_dir'] / 'metrics_with_rag.csv'
            if not path.exists():
                continue
            with path.open('r', encoding='utf-8', newline='') as f:
                reader = csv.DictReader(f)
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=reader.fieldnames)
                    writer.writeheader()
                    header_written = True
                for row in reader:
                    writer.writerow(row)
        if not header_written:
            out.write('model,question_id,level,status,prompt_tokens,completion_tokens,total_tokens,duration_seconds,tokens_per_second,finish_reason,context_hash,retrieved_count,score,comment\n')

    comparison = COMBINED / 'comparison_with_without_rag.csv'
    with comparison.open('w', encoding='utf-8', newline='') as f:
        fieldnames = ['model', 'question_id', 'level', 'question', 'score_without_rag', 'score_with_rag', 'delta', 'comment']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for key in ORDER:
            cfg = models[key]
            for q in questions:
                writer.writerow({
                    'model': cfg['display_name'],
                    'question_id': q['id'],
                    'level': q['level'],
                    'question': q['text'],
                    'score_without_rag': scores.get((cfg['display_name'], int(q['id'])), ''),
                    'score_with_rag': '',
                    'delta': '',
                    'comment': '',
                })

    table = COMBINED / 'table_4_scores_with_rag.md'
    lines = [
        '# Таблица 4. Оценка ответов с RAG',
        '',
        '| Модель | Балл без RAG | Балл с RAG | Изменение | Комментарий |',
        '|---|---:|---:|---:|---|',
    ]
    for key in ORDER:
        cfg = models[key]
        total = sum(int(scores.get((cfg['display_name'], int(q['id'])), 0) or 0) for q in questions)
        lines.append(f"| {cfg['display_name']} | {total}/30 |  |  |  |")
    table.write_text('\n'.join(lines) + '\n', encoding='utf-8')

    status = {
        'mode': 'with_rag',
        'rag_enabled': True,
        'combined_txt': str(all_txt.relative_to(ROOT)),
        'combined_metrics_csv': str(metrics_out.relative_to(ROOT)),
        'comparison_csv': str(comparison.relative_to(ROOT)),
        'table_4': str(table.relative_to(ROOT)),
    }
    (COMBINED / 'run_status_with_rag.json').write_text(json.dumps(status, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Combined RAG TXT: {all_txt}')
    print(f'Combined RAG CSV: {metrics_out}')
    print(f'Comparison: {comparison}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
