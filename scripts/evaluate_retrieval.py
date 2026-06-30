#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import csv

from lib.rag_utils import ROOT, load_json, load_yaml, read_jsonl


def main() -> int:
    rag_cfg = load_yaml(ROOT / 'configs' / 'rag.yaml')
    rows = read_jsonl(ROOT / rag_cfg['rag']['context_cache'])
    expected = {int(x['question_id']): set(x['expected_document_ids']) for x in load_json(ROOT / 'tests' / 'expected_sources.json')}
    out_csv = ROOT / 'results' / 'combined' / 'retrieval_expected_sources.csv'
    out_md = ROOT / 'results' / 'combined' / 'retrieval_expected_sources.md'
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary = []
    with out_csv.open('w', encoding='utf-8', newline='') as f:
        fieldnames = ['question_id', 'expected_document_ids', 'retrieved_document_ids', 'hit', 'selected_count', 'context_hash']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            qid = int(row['question_id'])
            retrieved = {str((item.get('payload') or {}).get('document_id')) for item in row.get('context_items', [])}
            exp = expected.get(qid, set())
            hit = bool(exp & retrieved) if exp else False
            rec = {
                'question_id': qid,
                'expected_document_ids': ';'.join(sorted(exp)),
                'retrieved_document_ids': ';'.join(sorted(retrieved)),
                'hit': int(hit),
                'selected_count': row.get('retrieval', {}).get('selected_count'),
                'context_hash': row.get('retrieval', {}).get('context_hash'),
            }
            writer.writerow(rec)
            summary.append(rec)
    lines = ['# Retrieval Expected Sources', '', '| Вопрос | Hit | Ожидаемые источники | Найденные источники |', '|---:|---:|---|---|']
    for rec in summary:
        lines.append(f"| {rec['question_id']} | {rec['hit']} | {rec['expected_document_ids']} | {rec['retrieved_document_ids']} |")
    out_md.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'Retrieval evaluation written: {out_csv}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
