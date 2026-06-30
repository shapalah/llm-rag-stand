#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT_DIR/source_code/openbao"
TMP_DEST="$ROOT_DIR/source_code/openbao.tmp"
MANIFEST="$ROOT_DIR/source_code/openbao_manifest.json"
LOG_DIR="$ROOT_DIR/logs/downloads"
LOG_FILE="$LOG_DIR/openbao_clone.log"
URL="https://github.com/openbao/openbao.git"
TAG="v2.5.4"
mkdir -p "$LOG_DIR" "$ROOT_DIR/source_code"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "[$(date --iso-8601=seconds)] clone_openbao started"
if ! command -v git >/dev/null 2>&1; then
  echo "ERROR: git is not installed or not in PATH" >&2
  exit 1
fi

if [ -d "$TMP_DEST" ]; then
  echo "Removing unfinished temporary clone: $TMP_DEST"
  rm -rf "$TMP_DEST"
fi

if [ -e "$DEST" ]; then
  if git -C "$DEST" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    origin="$(git -C "$DEST" config --get remote.origin.url || true)"
    if [ "$origin" != "$URL" ] && [ "$origin" != "https://github.com/openbao/openbao" ] && [ "$origin" != "git@github.com:openbao/openbao.git" ]; then
      echo "ERROR: $DEST is a Git repository with unexpected origin: $origin" >&2
      exit 1
    fi
    echo "Existing OpenBao repository found. Fetching tag $TAG if needed."
    git -C "$DEST" fetch --depth 1 origin "refs/tags/$TAG:refs/tags/$TAG" || true
    git -C "$DEST" checkout -f "$TAG"
  else
    echo "Removing incomplete or corrupted non-Git copy: $DEST"
    rm -rf "$DEST"
  fi
fi

if [ ! -d "$DEST/.git" ]; then
  git clone --depth 1 --branch "$TAG" "$URL" "$TMP_DEST"
  mv "$TMP_DEST" "$DEST"
fi

git -C "$DEST" checkout -f "$TAG"
COMMIT="$(git -C "$DEST" rev-parse HEAD)"
DOWNLOADED_AT="$(date --iso-8601=seconds)"
python3 - "$MANIFEST" "$COMMIT" "$DOWNLOADED_AT" <<'PY'
import json
import sys
manifest_path, commit, downloaded_at = sys.argv[1:]
data = {
    'repository': 'openbao/openbao',
    'tag': 'v2.5.4',
    'commit': commit,
    'downloaded_at': downloaded_at,
    'license': 'MPL-2.0',
}
with open(manifest_path, 'w', encoding='utf-8') as f:
    json.dump(data, f, ensure_ascii=False, indent=2)
    f.write('\n')
PY

echo "OpenBao checked out at commit: $COMMIT"
echo "Manifest: $MANIFEST"
