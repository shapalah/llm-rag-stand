#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import yaml
from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs' / 'rag.yaml'


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding='utf-8'))


def dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob('*') if p.is_file()) if path.exists() else 0


def file_count(path: Path) -> int:
    return sum(1 for p in path.rglob('*') if p.is_file()) if path.exists() else 0


def check_free_space(min_free_gb: float = 20.0) -> None:
    usage = shutil.disk_usage(ROOT)
    free_gb = usage.free / (1024 ** 3)
    if free_gb < min_free_gb:
        raise SystemExit(f'Not enough free disk space: {free_gb:.1f} GiB < {min_free_gb:.1f} GiB')


def model_entries(cfg: dict) -> dict[str, dict]:
    return {'embedding': cfg['embedding_model'], 'reranker': cfg['reranker_model']}


def download_one(name: str, cfg: dict) -> dict:
    token = os.environ.get('HF_TOKEN') or None
    repo_id = cfg['repo_id']
    requested_revision = cfg.get('requested_revision', 'main')
    local_path = ROOT / cfg['local_path']
    local_path.mkdir(parents=True, exist_ok=True)
    api = HfApi(token=token)
    info = api.model_info(repo_id=repo_id, revision=requested_revision)
    resolved = info.sha
    check_free_space()
    kwargs = {'repo_id': repo_id, 'revision': resolved, 'local_dir': str(local_path), 'token': token}
    try:
        snapshot_download(**kwargs, resume_download=True)
    except TypeError:
        snapshot_download(**kwargs)
    required = ['config.json', 'tokenizer_config.json']
    missing = [item for item in required if not (local_path / item).exists()]
    weight_files = list(local_path.glob('*.safetensors')) + list(local_path.glob('*.bin'))
    if missing or not weight_files:
        raise SystemExit(f'Model {repo_id} incomplete: missing={missing}, weights={len(weight_files)}')
    manifest = {
        'role': name,
        'repo_id': repo_id,
        'requested_revision': requested_revision,
        'resolved_revision': resolved,
        'local_path': str(local_path.relative_to(ROOT)),
        'downloaded_at': now_iso(),
        'files_count': file_count(local_path),
        'total_size_bytes': dir_size(local_path),
        'status': 'success',
    }
    (local_path / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return manifest


def parse_args():
    parser = argparse.ArgumentParser(description='Download RAG embedding and reranker models.')
    parser.add_argument('--all', action='store_true', help='Download all RAG models')
    parser.add_argument('--model', choices=['embedding', 'reranker'], help='Download one RAG model')
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.all and not args.model:
        raise SystemExit('Use --all or --model <embedding|reranker>')
    cfg = load_config()
    entries = model_entries(cfg)
    selected = entries.keys() if args.all else [args.model]
    manifests = []
    for name in selected:
        print(f'Downloading {name}: {entries[name]["repo_id"]}')
        manifests.append(download_one(name, entries[name]))
        print(f'Done {name}: {manifests[-1]["resolved_revision"]}')
    out = ROOT / 'logs' / 'downloads' / 'rag_models_manifest.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'downloaded_at': now_iso(), 'models': manifests}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
