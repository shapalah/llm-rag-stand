#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import time

from lib.rag_utils import (
    ROOT,
    LocalEmbedder,
    build_chunks_for_collection,
    create_collection,
    load_yaml,
    qdrant_client_from_config,
    upsert_chunks,
    write_json,
)


def parse_args():
    parser = argparse.ArgumentParser(description='Index local corpora into Qdrant.')
    parser.add_argument('--force', action='store_true', help='Recreate collections before indexing.')
    parser.add_argument('--collections', nargs='*', help='Collection names to index. Defaults to all configured collections.')
    return parser.parse_args()


def collection_points(client, name: str) -> int:
    try:
        info = client.get_collection(name)
        return int(info.points_count or 0)
    except Exception:
        return 0


def main() -> int:
    args = parse_args()
    rag_cfg = load_yaml(ROOT / 'configs' / 'rag.yaml')
    qdrant_cfg = load_yaml(ROOT / 'configs' / 'qdrant.yaml')
    client = qdrant_client_from_config(qdrant_cfg)
    embed_cfg = rag_cfg['embedding_model']
    embedder = LocalEmbedder(
        ROOT / embed_cfg['local_path'],
        device=embed_cfg.get('device', 'cuda:0'),
        batch_size=int(embed_cfg.get('batch_size', 8)),
        max_length=int(embed_cfg.get('max_length', 8192)),
        query_instruction=embed_cfg.get('query_instruction'),
    )
    selected = args.collections or list(rag_cfg['collections'].keys())
    manifest = {
        'started_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'embedding_model': embed_cfg,
        'collections': [],
    }
    for name in selected:
        if name not in rag_cfg['collections']:
            raise SystemExit(f'Unknown collection: {name}')
        cfg = rag_cfg['collections'][name]
        existing = collection_points(client, name)
        if existing and not args.force:
            print(f'{name}: existing {existing} points, skipping (use --force to recreate)')
            manifest['collections'].append({'name': name, 'status': 'skipped_existing', 'points': existing})
            continue
        print(f'{name}: extracting chunks')
        chunks, errors = build_chunks_for_collection(name, cfg)
        if not chunks:
            manifest['collections'].append({'name': name, 'status': 'empty', 'errors': errors})
            print(f'{name}: no chunks')
            continue
        print(f'{name}: embedding {len(chunks)} chunks')
        vectors = embedder.encode([c.text for c in chunks], is_query=False)
        vector_size = int(vectors.shape[1])
        create_collection(client, name, vector_size, recreate=args.force)
        upsert_chunks(client, name, chunks, vectors, batch_size=64)
        points = collection_points(client, name)
        manifest['collections'].append({
            'name': name,
            'status': 'success',
            'chunks': len(chunks),
            'points': points,
            'vector_size': vector_size,
            'source_errors': errors,
        })
        print(f'{name}: indexed {points} points')
    manifest['ended_at'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    write_json(ROOT / 'data' / 'index' / 'index_manifest.json', manifest)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
