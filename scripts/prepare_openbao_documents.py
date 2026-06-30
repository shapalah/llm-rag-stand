#!/usr/bin/env python3
import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'source_code' / 'openbao'
DST = ROOT / 'documents' / 'software_project' / 'openbao'
MANIFEST = DST / 'manifest.json'

ROOT_DOC_FILES = {
    'README.md', 'SECURITY.md', 'CHANGELOG.md', 'CONTRIBUTING.md', 'LICENSE',
    'LICENSE.md', 'NOTICE', 'NOTICE.md', 'CODE_OF_CONDUCT.md', 'MAINTAINERS.md',
    'GOVERNANCE.md', 'ROADMAP.md',
}
DOC_DIR_NAMES = {
    'doc', 'docs', 'documentation', 'website', 'examples', 'example', 'samples',
    'sample', 'api-docs', 'guides', 'guide', 'tutorials', 'tutorial',
}
TEXT_EXTENSIONS = {'.md', '.markdown', '.mdx', '.rst', '.txt', '.adoc', '.asciidoc'}
CONFIG_EXTENSIONS = {'.hcl', '.yaml', '.yml', '.json', '.toml', '.conf', '.config', '.ini', '.env', '.example', '.sample'}
EXCLUDE_PARTS = {
    '.git', '.github', 'vendor', 'node_modules', '.cache', 'dist', 'build',
    'bin', 'target', '.terraform', '.venv', '__pycache__',
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str | None:
    try:
        proc = subprocess.run(['git', '-C', str(SRC), 'rev-parse', 'HEAD'], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    except FileNotFoundError:
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def under_doc_dir(rel: Path) -> bool:
    return any(part.lower() in DOC_DIR_NAMES for part in rel.parts[:-1])


def config_like(rel: Path) -> bool:
    name = rel.name.lower()
    if rel.suffix.lower() in CONFIG_EXTENSIONS and under_doc_dir(rel):
        return True
    markers = ('example', 'sample', 'config', 'policy')
    return rel.suffix.lower() in CONFIG_EXTENSIONS and any(m in name for m in markers)


def should_copy(path: Path) -> bool:
    rel = path.relative_to(SRC)
    if any(part in EXCLUDE_PARTS for part in rel.parts):
        return False
    if path.is_dir():
        return False
    if rel.parent == Path('.') and rel.name in ROOT_DOC_FILES:
        return True
    suffix = path.suffix.lower()
    if suffix in TEXT_EXTENSIONS:
        return True
    if config_like(rel):
        return True
    return False


def main() -> int:
    if not SRC.exists():
        raise SystemExit(f'OpenBao source directory not found: {SRC}')
    if not (SRC / '.git').exists():
        raise SystemExit(f'OpenBao source directory is not a Git checkout: {SRC}')

    DST.mkdir(parents=True, exist_ok=True)
    copied = []
    for path in sorted(SRC.rglob('*')):
        if not should_copy(path):
            continue
        rel = path.relative_to(SRC)
        target = DST / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        copied.append({
            'source_path': str(rel),
            'destination_path': str(target.relative_to(ROOT)),
            'size_bytes': target.stat().st_size,
            'sha256': sha256(target),
        })

    manifest = {
        'repository': 'openbao/openbao',
        'tag': 'v2.5.4',
        'commit': git_commit(),
        'prepared_at': datetime.now(timezone.utc).isoformat(),
        'source_dir': str(SRC.relative_to(ROOT)),
        'documents_dir': str(DST.relative_to(ROOT)),
        'files_count': len(copied),
        'files': copied,
    }
    with MANIFEST.open('w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(f'Copied {len(copied)} documentation files to {DST}')
    print(f'Manifest: {MANIFEST}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
