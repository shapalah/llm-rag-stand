#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
from lib.rag_utils import ROOT, extract_text

REQUIRED = {
    'pp_rf_608',
    'fstec_order_55',
    'fstec_order_76',
    'fstec_order_240',
    'fstec_methodology_vulnerabilities_ndv_2026',
    'gost_r_56939_2024',
}


def main() -> int:
    manifest_path = ROOT / 'documents' / 'fstec' / 'download_manifest.json'
    if not manifest_path.exists():
        raise SystemExit(f'Missing FSTEC manifest: {manifest_path}')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    docs = {d.get('id'): d for d in manifest.get('documents', [])}
    missing = sorted(REQUIRED - set(docs))
    reported_missing = manifest.get('missing_documents') or []
    errors = []
    if missing:
        errors.append(f'Missing required document ids: {missing}')
    if reported_missing:
        errors.append(f'Manifest still reports missing documents: {reported_missing}')
    for doc_id in sorted(REQUIRED & set(docs)):
        files = docs[doc_id].get('saved_files', [])
        if not files:
            errors.append(f'{doc_id}: no saved files')
            continue
        readable = False
        for item in files:
            rel = item.get('path')
            if not rel:
                continue
            path = ROOT / rel
            if not path.exists() or path.stat().st_size == 0:
                errors.append(f'{doc_id}: file missing or empty: {rel}')
                continue
            if path.suffix.lower() in {'.pdf', '.odt', '.md', '.txt'}:
                text = extract_text(path)
                if len(text) > 100:
                    readable = True
                if doc_id == 'gost_r_56939_2024' and '56939' not in text:
                    errors.append('gost_r_56939_2024: extracted text does not contain 56939')
        if not readable:
            errors.append(f'{doc_id}: no readable text file found')
    if errors:
        for error in errors:
            print('ERROR:', error)
        return 1
    print(f'RAG documents are ready: {len(REQUIRED)} required documents found')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
