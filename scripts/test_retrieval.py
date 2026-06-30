#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from lib.rag_utils import (
    ROOT,
    LocalEmbedder,
    QwenReranker,
    context_hash,
    format_context,
    load_json,
    load_yaml,
    qdrant_client_from_config,
    read_jsonl,
    search_collection,
    write_json,
)

STOPWORDS = {
    'какой', 'какие', 'каким', 'какая', 'который', 'которая', 'которые', 'если', 'чем', 'для', 'при',
    'или', 'его', 'как', 'что', 'это', 'данной', 'данного', 'данные', 'ответ', 'кратко', 'назовите',
    'объясните', 'основные', 'основных', 'средств', 'средства', 'защиты', 'информации', 'россии',
}


def query_terms(text: str) -> list[str]:
    terms = []
    for term in re.findall(r'[A-Za-zА-Яа-яЁё0-9-]{4,}', text.lower()):
        if term not in STOPWORDS and term not in terms:
            terms.append(term)
    return terms


def scroll_payloads(client, collection_name: str, limit: int = 2000) -> list[dict]:
    rows = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            limit=min(256, limit - len(rows)),
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in points:
            rows.append({'id': str(point.id), 'score': 0.0, 'payload': dict(point.payload or {})})
        if offset is None or len(rows) >= limit:
            break
    return rows


def lexical_candidates(client, collection_name: str, query: str, limit: int = 12) -> list[dict]:
    terms = query_terms(query)
    if not terms:
        return []
    rows = []
    query_lower = query.lower()
    for item in scroll_payloads(client, collection_name):
        payload = item.get('payload') or {}
        body = ((payload.get('text') or '') + ' ' + (payload.get('document_id') or '') + ' ' + (payload.get('source_path') or '')).lower()
        score = 0.0
        for term in terms:
            if term in body:
                score += 1.0
        for phrase in ['правовые и организационные', 'сертификации средств защиты информации', 'уровни доверия', 'безопасной разработки', 'недекларированных возможностей']:
            if phrase in query_lower and phrase in body:
                score += 4.0
        if score > 0:
            item['lexical_score'] = score
            rows.append(item)
    return sorted(rows, key=lambda x: x.get('lexical_score', 0), reverse=True)[:limit]


def select_diverse(candidates: list[dict], final_top_k: int, max_per_document: int = 2) -> list[dict]:
    selected = []
    counts = defaultdict(int)
    leftovers = []
    for item in candidates:
        doc_id = (item.get('payload') or {}).get('document_id') or 'unknown'
        if counts[doc_id] < max_per_document:
            selected.append(item)
            counts[doc_id] += 1
        else:
            leftovers.append(item)
        if len(selected) >= final_top_k:
            return selected
    for item in leftovers:
        selected.append(item)
        if len(selected) >= final_top_k:
            break
    return selected


def parse_args():
    parser = argparse.ArgumentParser(description='Retrieve and cache RAG contexts for the normative questions.')
    parser.add_argument('--force', action='store_true', help='Overwrite existing retrieval cache.')
    parser.add_argument('--no-rerank', action='store_true', help='Disable reranker even if configured.')
    return parser.parse_args()


def load_existing(path: Path) -> dict[int, dict]:
    return {int(row['question_id']): row for row in read_jsonl(path)}


def main() -> int:
    args = parse_args()
    rag_cfg = load_yaml(ROOT / 'configs' / 'rag.yaml')
    qdrant_cfg = load_yaml(ROOT / 'configs' / 'qdrant.yaml')
    questions = load_json(ROOT / 'tests' / 'normative_questions.json')
    cache_path = ROOT / rag_cfg['rag']['context_cache']
    cache_copy = ROOT / rag_cfg['rag']['context_cache_copy']
    existing = {} if args.force else load_existing(cache_path)

    embed_cfg = rag_cfg['embedding_model']
    embedder = LocalEmbedder(
        ROOT / embed_cfg['local_path'],
        device=embed_cfg.get('device', 'cuda:0'),
        batch_size=int(embed_cfg.get('batch_size', 8)),
        max_length=int(embed_cfg.get('max_length', 8192)),
        query_instruction=embed_cfg.get('query_instruction'),
    )
    client = qdrant_client_from_config(qdrant_cfg)

    reranker = None
    reranker_status = 'disabled'
    if rag_cfg['rag'].get('rerank', True) and not args.no_rerank:
        try:
            rr_cfg = rag_cfg['reranker_model']
            reranker = QwenReranker(
                ROOT / rr_cfg['local_path'],
                device=rr_cfg.get('device', 'cuda:0'),
                batch_size=int(rr_cfg.get('batch_size', 4)),
                max_length=int(rr_cfg.get('max_length', 4096)),
            )
            reranker_status = 'enabled'
        except Exception as exc:
            reranker_status = f'error: {type(exc).__name__}: {exc}'
            reranker = None

    rows = []
    for q in questions:
        qid = int(q['id'])
        if qid in existing and existing[qid].get('status') == 'success':
            print(f'Question {qid}: existing retrieval, skipping')
            rows.append(existing[qid])
            continue
        print(f'Question {qid}: retrieving')
        qvec = embedder.encode([q['text']], is_query=True)[0].tolist()
        candidates = []
        for name, cfg in rag_cfg['collections'].items():
            if not cfg.get('retrieval_enabled', False):
                continue
            hits = search_collection(client, name, qvec, int(cfg.get('initial_top_k', 10)))
            candidates.extend(hits)
            candidates.extend(lexical_candidates(client, name, q['text'], limit=12))
        by_id = {}
        for item in candidates:
            old = by_id.get(item['id'])
            if old is None:
                by_id[item['id']] = item
            else:
                old['score'] = max(float(old.get('score') or 0), float(item.get('score') or 0))
                old['lexical_score'] = max(float(old.get('lexical_score') or 0), float(item.get('lexical_score') or 0))
        candidates = sorted(by_id.values(), key=lambda x: x.get('score', 0), reverse=True)
        if reranker and candidates:
            docs = [(c.get('payload') or {}).get('text', '') for c in candidates]
            try:
                scores = reranker.score(q['text'], docs)
                for item, score in zip(candidates, scores):
                    item['rerank_score'] = score
                candidates = sorted(candidates, key=lambda x: x.get('rerank_score', 0), reverse=True)
            except Exception as exc:
                reranker_status = f'error_during_scoring: {type(exc).__name__}: {exc}'
                for item in candidates:
                    item['rerank_score'] = None
        else:
            for item in candidates:
                item['rerank_score'] = None
        selected = select_diverse(candidates, int(rag_cfg['rag']['final_top_k']), max_per_document=2)
        context_text = format_context(selected, int(rag_cfg['rag']['max_context_chars']))
        row = {
            'question_id': qid,
            'level': q['level'],
            'question': q['text'],
            'status': 'success' if selected else 'empty',
            'retrieval': {
                'collections': [name for name, cfg in rag_cfg['collections'].items() if cfg.get('retrieval_enabled', False)],
                'candidates_count': len(candidates),
                'selected_count': len(selected),
                'reranker_status': reranker_status,
                'context_hash': context_hash(selected),
            },
            'context_items': selected,
            'context': context_text,
        }
        rows.append(row)

    rows = sorted(rows, key=lambda x: int(x['question_id']))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    cache_copy.parent.mkdir(parents=True, exist_ok=True)
    with cache_copy.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    write_json(ROOT / 'data' / 'retrieval' / 'retrieval_manifest.json', {
        'cache': str(cache_path.relative_to(ROOT)),
        'cache_copy': str(cache_copy.relative_to(ROOT)),
        'questions': len(rows),
        'success': sum(1 for r in rows if r.get('status') == 'success'),
        'reranker_status': reranker_status,
    })
    print(f'Retrieval cache written: {cache_path}')
    return 0 if all(r.get('status') == 'success' for r in rows) else 1


if __name__ == '__main__':
    raise SystemExit(main())
