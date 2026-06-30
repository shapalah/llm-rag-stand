#!/usr/bin/env python3
import csv
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
COMBINED = ROOT / 'results' / 'combined'
ORDER = ['qwen3_14b', 'qwen25_coder_14b']


def load_yaml(path):
    with path.open('r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def main():
    COMBINED.mkdir(parents=True, exist_ok=True)
    models = load_yaml(ROOT / 'configs' / 'models.yaml')['models']
    questions = json.loads((ROOT / 'tests' / 'normative_questions.json').read_text(encoding='utf-8'))

    all_txt = COMBINED / 'all_answers_without_rag.txt'
    with all_txt.open('w', encoding='utf-8') as out:
        for key in ORDER:
            cfg = models[key]
            path = ROOT / cfg['result_dir'] / 'answers_without_rag.txt'
            if path.exists():
                text = path.read_text(encoding='utf-8')
                out.write(text)
                if text and not text.endswith('\n'):
                    out.write('\n')
            else:
                out.write('=' * 80 + '\n')
                out.write(f"Название модели: {cfg['display_name']}\n")
                out.write('Режим: без технологии RAG\n')
                out.write(f'Журнал отсутствует: {path.relative_to(ROOT)}\n')
                out.write('=' * 80 + '\n')

    metrics_out = COMBINED / 'metrics_without_rag.csv'
    header_written = False
    with metrics_out.open('w', encoding='utf-8', newline='') as out:
        writer = None
        for key in ORDER:
            cfg = models[key]
            path = ROOT / cfg['result_dir'] / 'metrics_without_rag.csv'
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
            out.write('model,question_id,level,status,prompt_tokens,completion_tokens,total_tokens,duration_seconds,tokens_per_second,finish_reason,score,comment\n')

    comparison = COMBINED / 'comparison_template.csv'
    with comparison.open('w', encoding='utf-8', newline='') as f:
        fieldnames = ['question_id', 'level', 'question', 'qwen3_score', 'qwen3_comment', 'qwen25_coder_score', 'qwen25_coder_comment', 'comparison_comment']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for q in questions:
            writer.writerow({
                'question_id': q['id'],
                'level': q['level'],
                'question': q['text'],
                'qwen3_score': '',
                'qwen3_comment': '',
                'qwen25_coder_score': '',
                'qwen25_coder_comment': '',
                'comparison_comment': '',
            })

    print(f'Combined TXT: {all_txt}')
    print(f'Combined CSV: {metrics_out}')
    print(f'Comparison template: {comparison}')


if __name__ == '__main__':
    raise SystemExit(main())
