#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import yaml
from openai import OpenAI

from lib.rag_utils import ROOT, read_jsonl, write_json

QUESTIONS_PATH = ROOT / 'tests' / 'normative_questions.json'
PROMPT_PATH = ROOT / 'prompts' / 'system_prompt.txt'
RAG_APPENDIX_PATH = ROOT / 'prompts' / 'rag_system_appendix.txt'
RAG_USER_TEMPLATE_PATH = ROOT / 'prompts' / 'rag_user_template.txt'
MODELS_CONFIG = ROOT / 'configs' / 'models.yaml'
GEN_CONFIG = ROOT / 'configs' / 'generation.yaml'
RAG_CONFIG = ROOT / 'configs' / 'rag.yaml'


def now_iso():
    return datetime.now(timezone.utc).isoformat()


def load_yaml(path: Path):
    return yaml.safe_load(path.read_text(encoding='utf-8'))


def load_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def atomic_write_json(path: Path, data: dict):
    write_json(path, data)


def run_cmd(args):
    try:
        proc = subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    except FileNotFoundError as exc:
        return None, str(exc), 127
    return proc.stdout.strip(), proc.stderr.strip(), proc.returncode


def vllm_version():
    candidates = []
    exe_dir = Path(sys.executable).resolve().parent
    candidates.append(exe_dir / 'vllm')
    found = shutil.which('vllm')
    if found:
        candidates.append(Path(found))
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            out, err, code = run_cmd([str(candidate), '--version'])
            if code == 0 and (out or err):
                return (out or err).splitlines()[0]
    return None


def save_nvidia(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    out, err, code = run_cmd(['nvidia-smi'])
    text = out if code == 0 else (err or out or 'nvidia-smi failed')
    path.write_text(text + '\n', encoding='utf-8')


def query_gpu_name(index: str):
    out, err, code = run_cmd(['nvidia-smi', f'--id={index}', '--query-gpu=name,index', '--format=csv,noheader'])
    if code == 0 and out:
        return out.splitlines()[0].strip()
    return f'GPU index {index}'


def fetch_models(host: str, port: int, timeout: int):
    url = f'http://{host}:{port}/v1/models'
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        data = json.loads(resp.read().decode('utf-8'))
    return [item.get('id') for item in data.get('data', []) if item.get('id')]


def load_model_revision(model_cfg: dict):
    manifest_path = ROOT / model_cfg['local_path'] / 'manifest.json'
    if not manifest_path.exists():
        return None
    try:
        return json.loads(manifest_path.read_text(encoding='utf-8')).get('resolved_revision')
    except Exception:
        return None


def build_generation_kwargs(gen_cfg: dict, model_cfg: dict, actual_model: str, messages: list):
    generation = gen_cfg['generation']
    kwargs = {
        'model': actual_model,
        'messages': messages,
        'temperature': float(generation['temperature']),
        'top_p': float(generation['top_p']),
        'max_tokens': int(generation['max_tokens']),
        'seed': int(generation['seed']),
        'frequency_penalty': float(generation['frequency_penalty']),
        'presence_penalty': float(generation['presence_penalty']),
        'stream': bool(generation['stream']),
    }
    if model_cfg.get('enable_thinking') is False:
        kwargs['extra_body'] = {'chat_template_kwargs': {'enable_thinking': False}}
    return kwargs


def existing_record(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except Exception:
        return None


def public_generation_params(gen_cfg, model_cfg, rag_cfg):
    data = dict(gen_cfg['generation'])
    data['enable_thinking'] = model_cfg.get('enable_thinking')
    data['rag'] = {
        'enabled': True,
        'final_top_k': rag_cfg['rag']['final_top_k'],
        'max_context_chars': rag_cfg['rag']['max_context_chars'],
        'context_cache': rag_cfg['rag']['context_cache'],
    }
    return data


def load_contexts(rag_cfg: dict) -> dict[int, dict]:
    path = ROOT / rag_cfg['rag']['context_cache']
    rows = read_jsonl(path)
    if not rows:
        raise SystemExit(f'RAG context cache is empty or missing: {path}')
    return {int(row['question_id']): row for row in rows}


def run_question(client, model_key, model_cfg, gen_cfg, rag_cfg, revision, actual_model, system_prompt, user_template, question, context_row, timeout_seconds):
    started_monotonic = time.time()
    started_at = now_iso()
    user_content = user_template.format(question=question['text'], context=context_row.get('context', ''))
    messages = [
        {'role': 'system', 'content': system_prompt},
        {'role': 'user', 'content': user_content},
    ]
    try:
        kwargs = build_generation_kwargs(gen_cfg, model_cfg, actual_model, messages)
        completion = client.chat.completions.create(**kwargs, timeout=timeout_seconds)
        ended_at = now_iso()
        duration = max(0.0, time.time() - started_monotonic)
        choice = completion.choices[0]
        answer = choice.message.content or ''
        usage_obj = completion.usage
        prompt_tokens = getattr(usage_obj, 'prompt_tokens', None) if usage_obj else None
        completion_tokens = getattr(usage_obj, 'completion_tokens', None) if usage_obj else None
        total_tokens = getattr(usage_obj, 'total_tokens', None) if usage_obj else None
        tps = (completion_tokens / duration) if completion_tokens is not None and duration > 0 else None
        response_dump = completion.model_dump() if hasattr(completion, 'model_dump') else None
        return {
            'model': model_cfg['display_name'],
            'model_key': model_key,
            'served_model_name': model_cfg['served_model_name'],
            'actual_model': actual_model,
            'model_repo': model_cfg['repo_id'],
            'model_revision': revision,
            'question_id': question['id'],
            'level': question['level'],
            'question': question['text'],
            'answer': answer,
            'generation_parameters': public_generation_params(gen_cfg, model_cfg, rag_cfg),
            'rag': {
                'context_hash': context_row.get('retrieval', {}).get('context_hash'),
                'retrieval': context_row.get('retrieval'),
                'context_items': context_row.get('context_items', []),
                'context': context_row.get('context', ''),
            },
            'usage': {
                'prompt_tokens': prompt_tokens,
                'completion_tokens': completion_tokens,
                'total_tokens': total_tokens,
            },
            'timing': {
                'started_at': started_at,
                'ended_at': ended_at,
                'duration_seconds': duration,
                'tokens_per_second': tps,
            },
            'finish_reason': choice.finish_reason,
            'status': 'success',
            'error': None,
            'raw_response': response_dump,
        }
    except Exception as exc:
        ended_at = now_iso()
        duration = max(0.0, time.time() - started_monotonic)
        return {
            'model': model_cfg['display_name'],
            'model_key': model_key,
            'served_model_name': model_cfg['served_model_name'],
            'actual_model': actual_model,
            'model_repo': model_cfg['repo_id'],
            'model_revision': revision,
            'question_id': question['id'],
            'level': question['level'],
            'question': question['text'],
            'answer': '',
            'generation_parameters': public_generation_params(gen_cfg, model_cfg, rag_cfg),
            'rag': {
                'context_hash': context_row.get('retrieval', {}).get('context_hash'),
                'retrieval': context_row.get('retrieval'),
                'context_items': context_row.get('context_items', []),
                'context': context_row.get('context', ''),
            },
            'usage': {'prompt_tokens': None, 'completion_tokens': None, 'total_tokens': None},
            'timing': {
                'started_at': started_at,
                'ended_at': ended_at,
                'duration_seconds': duration,
                'tokens_per_second': None,
            },
            'finish_reason': None,
            'status': 'error',
            'error': str(exc),
        }


def format_value(value):
    if value is None:
        return 'null'
    if isinstance(value, float):
        return f'{value:.6f}'
    return str(value)


def write_outputs(result_dir: Path, model_cfg: dict, gen_cfg: dict, rag_cfg: dict, revision: str | None, records: list, gpu_label: str, vllm_ver: str | None, started_at: str, ended_at: str):
    result_dir.mkdir(parents=True, exist_ok=True)
    txt_path = result_dir / 'answers_with_rag.txt'
    jsonl_path = result_dir / 'answers_with_rag.jsonl'
    csv_path = result_dir / 'metrics_with_rag.csv'
    manifest_path = result_dir / 'run_manifest_with_rag.json'

    with txt_path.open('w', encoding='utf-8') as f:
        for record in sorted(records, key=lambda r: int(r['question_id'])):
            usage = record.get('usage') or {}
            timing = record.get('timing') or {}
            rag = record.get('rag') or {}
            f.write('=' * 80 + '\n')
            f.write(f"Название модели: {model_cfg['display_name']}\n")
            f.write('Режим: с технологией RAG\n')
            f.write(f"Вопрос {record['question_id']}\n")
            f.write(f"Уровень сложности: {record['level']}\n\n")
            f.write('Текст вопроса:\n')
            f.write(record['question'] + '\n\n')
            f.write('Использованные фрагменты RAG:\n')
            for idx, item in enumerate(rag.get('context_items') or [], start=1):
                payload = item.get('payload') or {}
                f.write(f"- [RAG-{idx}] {payload.get('document_id')} | {payload.get('source_path')} | chunk {payload.get('chunk_index')} | score={format_value(item.get('score'))} | rerank={format_value(item.get('rerank_score'))}\n")
            f.write(f"- context_hash: {format_value(rag.get('context_hash'))}\n\n")
            f.write(f"Ответ {record['question_id']}:\n")
            f.write((record.get('answer') or '') + '\n')
            if record.get('status') != 'success' and record.get('error'):
                f.write(f"\nОшибка запроса: {record['error']}\n")
            f.write('\nОсновные параметры генерации:\n')
            f.write(f"- репозиторий модели: {model_cfg['repo_id']}\n")
            f.write(f"- локальный путь: {model_cfg['local_path']}\n")
            f.write(f"- revision: {format_value(revision)}\n")
            f.write(f"- версия vLLM: {format_value(vllm_ver)}\n")
            f.write(f"- GPU: {gpu_label}\n")
            f.write(f"- tensor_parallel_size: {gen_cfg['vllm']['tensor_parallel_size']}\n")
            f.write(f"- temperature: {gen_cfg['generation']['temperature']}\n")
            f.write(f"- top_p: {gen_cfg['generation']['top_p']}\n")
            f.write(f"- max_tokens: {gen_cfg['generation']['max_tokens']}\n")
            f.write(f"- seed: {gen_cfg['generation']['seed']}\n")
            f.write(f"- enable_thinking: {format_value(model_cfg.get('enable_thinking'))}\n")
            f.write(f"- RAG context_cache: {rag_cfg['rag']['context_cache']}\n")
            f.write(f"- RAG final_top_k: {rag_cfg['rag']['final_top_k']}\n")
            f.write(f"- RAG context_hash: {format_value(rag.get('context_hash'))}\n")
            f.write(f"- входных токенов: {format_value(usage.get('prompt_tokens'))}\n")
            f.write(f"- выходных токенов: {format_value(usage.get('completion_tokens'))}\n")
            f.write(f"- всего токенов: {format_value(usage.get('total_tokens'))}\n")
            f.write(f"- полное время ответа, с: {format_value(timing.get('duration_seconds'))}\n")
            f.write(f"- скорость генерации, токенов/с: {format_value(timing.get('tokens_per_second'))}\n")
            f.write(f"- finish_reason: {format_value(record.get('finish_reason'))}\n")
            f.write(f"- время начала: {format_value(timing.get('started_at'))}\n")
            f.write(f"- время окончания: {format_value(timing.get('ended_at'))}\n")
            f.write(f"- статус: {record.get('status')}\n")
            f.write('=' * 80 + '\n')

    with jsonl_path.open('w', encoding='utf-8') as f:
        for record in sorted(records, key=lambda r: int(r['question_id'])):
            public_record = {k: v for k, v in record.items() if k != 'raw_response'}
            f.write(json.dumps(public_record, ensure_ascii=False) + '\n')

    with csv_path.open('w', encoding='utf-8', newline='') as f:
        fieldnames = ['model', 'question_id', 'level', 'status', 'prompt_tokens', 'completion_tokens', 'total_tokens', 'duration_seconds', 'tokens_per_second', 'finish_reason', 'context_hash', 'retrieved_count', 'score', 'comment']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in sorted(records, key=lambda r: int(r['question_id'])):
            usage = record.get('usage') or {}
            timing = record.get('timing') or {}
            rag = record.get('rag') or {}
            writer.writerow({
                'model': model_cfg['display_name'],
                'question_id': record['question_id'],
                'level': record['level'],
                'status': record.get('status'),
                'prompt_tokens': usage.get('prompt_tokens'),
                'completion_tokens': usage.get('completion_tokens'),
                'total_tokens': usage.get('total_tokens'),
                'duration_seconds': timing.get('duration_seconds'),
                'tokens_per_second': timing.get('tokens_per_second'),
                'finish_reason': record.get('finish_reason'),
                'context_hash': rag.get('context_hash'),
                'retrieved_count': len(rag.get('context_items') or []),
                'score': '',
                'comment': '',
            })

    success_count = sum(1 for r in records if r.get('status') == 'success')
    manifest = {
        'model': model_cfg['display_name'],
        'model_repo': model_cfg['repo_id'],
        'model_revision': revision,
        'local_path': model_cfg['local_path'],
        'served_model_name': model_cfg['served_model_name'],
        'mode': 'with_rag',
        'rag_enabled': True,
        'documents_provided_to_model': True,
        'generation': gen_cfg['generation'],
        'rag': rag_cfg['rag'],
        'vllm': gen_cfg['vllm'],
        'vllm_version': vllm_ver,
        'gpu': gpu_label,
        'started_at': started_at,
        'ended_at': ended_at,
        'questions_total': len(records),
        'answers_success': success_count,
        'answers_error': len(records) - success_count,
        'outputs': {'txt': str(txt_path.relative_to(ROOT)), 'jsonl': str(jsonl_path.relative_to(ROOT)), 'csv': str(csv_path.relative_to(ROOT))},
    }
    atomic_write_json(manifest_path, manifest)


def parse_args():
    parser = argparse.ArgumentParser(description='Run RAG normative questions against a running vLLM model.')
    parser.add_argument('model_key', help='Model key from configs/models.yaml')
    parser.add_argument('--force', action='store_true', help='Overwrite successful per-question records.')
    return parser.parse_args()


def main():
    args = parse_args()
    models = load_yaml(MODELS_CONFIG)['models']
    gen_cfg = load_yaml(GEN_CONFIG)
    rag_cfg = load_yaml(RAG_CONFIG)
    if args.model_key not in models:
        raise SystemExit(f'Unknown model key: {args.model_key}')
    model_cfg = models[args.model_key]
    base_prompt = PROMPT_PATH.read_text(encoding='utf-8')
    appendix = RAG_APPENDIX_PATH.read_text(encoding='utf-8')
    system_prompt = base_prompt.rstrip() + '\n\n' + appendix.strip() + '\n'
    user_template = RAG_USER_TEMPLATE_PATH.read_text(encoding='utf-8')
    questions = load_json(QUESTIONS_PATH)
    contexts = load_contexts(rag_cfg)
    result_dir = ROOT / model_cfg['result_dir']
    records_dir = result_dir / 'rag_records'
    records_dir.mkdir(parents=True, exist_ok=True)

    host = gen_cfg['vllm']['host']
    port = int(gen_cfg['vllm']['port'])
    request_timeout = int(gen_cfg['vllm']['request_timeout_seconds'])
    model_ids = fetch_models(host, port, request_timeout)
    if not model_ids:
        raise SystemExit('vLLM /v1/models returned no models')
    actual_model = model_ids[0]

    started_at = now_iso()
    save_nvidia(result_dir / 'nvidia_smi_before_rag_tests.txt')
    revision = load_model_revision(model_cfg)
    gpu_label = query_gpu_name(str(model_cfg['gpu']))
    vllm_ver = vllm_version()
    client = OpenAI(base_url=f'http://{host}:{port}/v1', api_key='local', timeout=request_timeout)

    records = []
    for question in questions:
        qid = int(question['id'])
        record_path = records_dir / f"question_{qid:03d}.json"
        old = existing_record(record_path)
        if old and old.get('status') == 'success' and not args.force:
            print(f"Question {qid}: existing success, skipping")
            records.append(old)
            continue
        if qid not in contexts:
            record = {
                'model': model_cfg['display_name'], 'question_id': qid, 'level': question['level'], 'question': question['text'], 'answer': '',
                'generation_parameters': public_generation_params(gen_cfg, model_cfg, rag_cfg), 'rag': None,
                'usage': {'prompt_tokens': None, 'completion_tokens': None, 'total_tokens': None},
                'timing': {'started_at': now_iso(), 'ended_at': now_iso(), 'duration_seconds': 0, 'tokens_per_second': None},
                'finish_reason': None, 'status': 'error', 'error': 'Missing RAG context for question',
            }
        else:
            print(f"Question {qid}: sending RAG request")
            record = run_question(client, args.model_key, model_cfg, gen_cfg, rag_cfg, revision, actual_model, system_prompt, user_template, question, contexts[qid], request_timeout)
        atomic_write_json(record_path, record)
        records.append(record)
        print(f"Question {qid}: {record['status']}")

    ended_at = now_iso()
    save_nvidia(result_dir / 'nvidia_smi_after_rag_tests.txt')
    write_outputs(result_dir, model_cfg, gen_cfg, rag_cfg, revision, records, gpu_label, vllm_ver, started_at, ended_at)
    success = sum(1 for r in records if r.get('status') == 'success')
    print(f"Completed RAG {model_cfg['display_name']}: {success}/{len(questions)} successful answers")
    return 0 if success == len(questions) else 1


if __name__ == '__main__':
    raise SystemExit(main())
