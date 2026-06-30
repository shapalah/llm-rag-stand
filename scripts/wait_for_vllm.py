#!/usr/bin/env python3
import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_defaults():
    data = yaml.safe_load((ROOT / 'configs/generation.yaml').read_text(encoding='utf-8'))
    return data['vllm']


def fetch_models(url: str):
    with urllib.request.urlopen(url, timeout=5) as resp:
        payload = resp.read().decode('utf-8')
    return json.loads(payload)


def read_pid():
    pid_file = ROOT / 'logs' / 'vllm' / 'vllm.pid'
    if not pid_file.exists():
        return None
    try:
        return int(pid_file.read_text(encoding='utf-8').strip())
    except Exception:
        return None


def pid_alive(pid: int | None) -> bool | None:
    if pid is None:
        return None
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def main():
    defaults = load_defaults()
    parser = argparse.ArgumentParser(description='Wait until the vLLM OpenAI-compatible API is ready.')
    parser.add_argument('--host', default=defaults['host'])
    parser.add_argument('--port', type=int, default=int(defaults['port']))
    parser.add_argument('--timeout', type=int, default=int(defaults['startup_timeout_seconds']))
    parser.add_argument('--interval', type=float, default=5.0)
    parser.add_argument('--model', help='Expected served model id')
    args = parser.parse_args()

    url = f'http://{args.host}:{args.port}/v1/models'
    deadline = time.time() + args.timeout
    last_error = None
    while time.time() < deadline:
        pid = read_pid()
        alive = pid_alive(pid)
        if alive is False:
            print(json.dumps({'ready': False, 'url': url, 'pid': pid, 'error': 'vLLM process exited before API became ready'}, ensure_ascii=False), file=sys.stderr)
            return 1
        try:
            data = fetch_models(url)
            model_ids = [item.get('id') for item in data.get('data', [])]
            if model_ids and (args.model is None or args.model in model_ids):
                print(json.dumps({'ready': True, 'url': url, 'models': model_ids, 'pid': pid}, ensure_ascii=False))
                return 0
            last_error = f'model list did not contain expected model {args.model!r}: {model_ids}'
        except Exception as exc:
            last_error = str(exc)
        time.sleep(args.interval)
    print(json.dumps({'ready': False, 'url': url, 'error': last_error}, ensure_ascii=False), file=sys.stderr)
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
