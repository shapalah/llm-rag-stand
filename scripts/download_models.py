#!/usr/bin/env python3
import argparse
import inspect
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml
from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
MODELS_CONFIG = ROOT / 'configs' / 'models.yaml'
MODEL_ALIASES = {
    'qwen3_14b': 'qwen3_14b',
    'qwen3': 'qwen3_14b',
    'Qwen/Qwen3-14B-AWQ': 'qwen3_14b',
    'qwen25_coder_14b': 'qwen25_coder_14b',
    'qwen2.5-coder': 'qwen25_coder_14b',
    'Qwen/Qwen2.5-Coder-14B-Instruct-AWQ': 'qwen25_coder_14b',
}


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def load_models():
    with MODELS_CONFIG.open('r', encoding='utf-8') as f:
        return yaml.safe_load(f)['models']


def manifest_path(local_path: Path) -> Path:
    return local_path / 'manifest.json'


def find_weight_files(local_path: Path):
    patterns = ('*.safetensors', '*.bin', '*.pt', '*.gguf')
    files = []
    for pattern in patterns:
        files.extend(local_path.rglob(pattern))
    return [p for p in files if p.is_file()]


def count_size(local_path: Path):
    files = [p for p in local_path.rglob('*') if p.is_file()]
    total = sum(p.stat().st_size for p in files)
    return len(files), total


def has_required_files(local_path: Path) -> tuple[bool, list[str]]:
    missing = []
    for rel in ('config.json', 'tokenizer_config.json'):
        if not (local_path / rel).exists():
            missing.append(rel)
    if not find_weight_files(local_path):
        missing.append('model weights (*.safetensors/*.bin/*.pt/*.gguf)')
    return not missing, missing


def existing_success(local_path: Path) -> bool:
    mpath = manifest_path(local_path)
    if not mpath.exists():
        return False
    try:
        data = json.loads(mpath.read_text(encoding='utf-8'))
    except Exception:
        return False
    ok, _ = has_required_files(local_path)
    return data.get('status') == 'success' and bool(data.get('resolved_revision')) and ok


def get_license(model_info):
    card_data = getattr(model_info, 'card_data', None)
    if isinstance(card_data, dict):
        return card_data.get('license')
    license_value = getattr(card_data, 'license', None)
    if license_value:
        return license_value
    tags = getattr(model_info, 'tags', None) or []
    for tag in tags:
        if isinstance(tag, str) and tag.startswith('license:'):
            return tag.split(':', 1)[1]
    return None


def write_manifest(local_path: Path, data: dict):
    local_path.mkdir(parents=True, exist_ok=True)
    tmp = manifest_path(local_path).with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(manifest_path(local_path))


def ensure_disk(local_path: Path, min_free_gb: float):
    local_path.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(local_path)
    min_free = int(min_free_gb * 1024 ** 3)
    if usage.free < min_free:
        raise RuntimeError(f'Not enough free disk space at {local_path}: free={usage.free} bytes, required_at_least={min_free} bytes')


def download_one(key: str, cfg: dict, force: bool, min_free_gb: float) -> dict:
    repo_id = cfg['repo_id']
    local_path = ROOT / cfg['local_path']
    token = os.environ.get('HF_TOKEN') or None
    local_path.mkdir(parents=True, exist_ok=True)

    if existing_success(local_path) and not force:
        data = json.loads(manifest_path(local_path).read_text(encoding='utf-8'))
        print(f'{repo_id}: existing successful download found at {local_path}')
        return data

    ensure_disk(local_path, min_free_gb)
    api = HfApi(token=token)
    started_at = now_iso()
    manifest = {
        'repo_id': repo_id,
        'requested_revision': 'main',
        'resolved_revision': None,
        'local_path': str(local_path.relative_to(ROOT)),
        'downloaded_at': None,
        'quantization': 'AWQ',
        'files_count': 0,
        'total_size_bytes': 0,
        'license': None,
        'status': 'running',
        'started_at': started_at,
        'error': None,
    }
    write_manifest(local_path, manifest)

    try:
        info = api.model_info(repo_id=repo_id, revision='main')
        resolved_revision = info.sha
        manifest['resolved_revision'] = resolved_revision
        manifest['license'] = get_license(info)
        write_manifest(local_path, manifest)

        kwargs = {
            'repo_id': repo_id,
            'revision': resolved_revision,
            'local_dir': str(local_path),
            'token': token,
        }
        sig = inspect.signature(snapshot_download)
        if 'resume_download' in sig.parameters:
            kwargs['resume_download'] = True
        snapshot_download(**kwargs)

        ok, missing = has_required_files(local_path)
        files_count, total_size = count_size(local_path)
        if not ok:
            raise RuntimeError('Downloaded snapshot is missing required files: ' + ', '.join(missing))
        manifest.update({
            'downloaded_at': now_iso(),
            'files_count': files_count,
            'total_size_bytes': total_size,
            'status': 'success',
            'error': None,
        })
        write_manifest(local_path, manifest)
        print(f'{repo_id}: downloaded revision {resolved_revision} to {local_path} ({total_size} bytes)')
        return manifest
    except Exception as exc:
        files_count, total_size = count_size(local_path) if local_path.exists() else (0, 0)
        manifest.update({
            'downloaded_at': now_iso(),
            'files_count': files_count,
            'total_size_bytes': total_size,
            'status': 'failed',
            'error': str(exc),
        })
        write_manifest(local_path, manifest)
        raise


def parse_args():
    parser = argparse.ArgumentParser(description='Download pinned Hugging Face model snapshots for the no-RAG tests.')
    parser.add_argument('model', nargs='?', help='Model key or repo id. Use --all for both models.')
    parser.add_argument('--all', action='store_true', help='Download all configured models.')
    parser.add_argument('--force', action='store_true', help='Re-resolve and redownload even if a successful manifest exists.')
    parser.add_argument('--min-free-gb', type=float, default=20.0, help='Minimum free disk space required before each download.')
    return parser.parse_args()


def main():
    args = parse_args()
    models = load_models()
    if args.all:
        keys = list(models.keys())
    else:
        if not args.model:
            raise SystemExit('Specify a model key/repo id or --all')
        key = MODEL_ALIASES.get(args.model, args.model)
        if key not in models:
            raise SystemExit(f'Unknown model: {args.model}')
        keys = [key]

    failed = False
    for key in keys:
        try:
            download_one(key, models[key], args.force, args.min_free_gb)
        except Exception as exc:
            failed = True
            print(f'ERROR: failed to download {key}: {exc}', file=sys.stderr)
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
