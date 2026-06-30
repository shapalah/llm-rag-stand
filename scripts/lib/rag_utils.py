from __future__ import annotations

import hashlib
import html
import json
import re
import uuid
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml
from qdrant_client import QdrantClient, models
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

try:
    from bs4 import BeautifulSoup
except Exception:  # pragma: no cover
    BeautifulSoup = None

try:
    from pypdf import PdfReader
except Exception:  # pragma: no cover
    PdfReader = None

ROOT = Path(__file__).resolve().parents[2]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_text(text: str) -> str:
    text = html.unescape(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\t\x0b\x0c]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


def extract_odt(path: Path) -> str:
    with zipfile.ZipFile(path) as zf:
        raw = zf.read("content.xml").decode("utf-8", errors="ignore")
    raw = re.sub(r"</text:p>|</text:h>", "\n", raw)
    raw = re.sub(r"<[^>]+>", " ", raw)
    return normalize_text(raw)


def extract_pdf(path: Path) -> str:
    if PdfReader is None:
        raise RuntimeError("pypdf is not installed")
    reader = PdfReader(str(path))
    parts = []
    for i, page in enumerate(reader.pages):
        try:
            text = page.extract_text() or ""
        except Exception as exc:
            text = f"\n[page {i + 1} extraction error: {exc}]\n"
        if text.strip():
            parts.append(f"\n[Страница {i + 1}]\n{text}")
    return normalize_text("\n".join(parts))


def extract_html(path: Path) -> str:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    if BeautifulSoup is not None:
        soup = BeautifulSoup(raw, "html.parser")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        return normalize_text(soup.get_text("\n"))
    return normalize_text(re.sub(r"<[^>]+>", " ", raw))


def extract_plain(path: Path) -> str:
    data = path.read_bytes()
    if b"\x00" in data[:4096]:
        return ""
    return normalize_text(data.decode("utf-8", errors="ignore"))


def extract_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".odt":
        return extract_odt(path)
    if suffix == ".pdf":
        return extract_pdf(path)
    if suffix in {".html", ".htm"}:
        return extract_html(path)
    return extract_plain(path)


def stable_id(*parts: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "|".join(parts)))


def document_id_from_path(path: Path, root: Path) -> str:
    try:
        rel_parts = path.relative_to(root).parts
        if len(rel_parts) >= 2:
            return rel_parts[-2]
        return Path(rel_parts[0]).stem
    except Exception:
        return path.stem


def iter_source_files(collection_cfg: dict) -> list[Path]:
    root_path = ROOT / collection_cfg["root"]
    include = {ext.lower() for ext in collection_cfg.get("include_extensions", [])}
    exclude_names = set(collection_cfg.get("exclude_names", []))
    exclude_dirs = set(collection_cfg.get("exclude_dirs", []))
    max_files = collection_cfg.get("max_files")
    files: list[Path] = []
    if not root_path.exists():
        return files
    for path in sorted(root_path.rglob("*")):
        if not path.is_file():
            continue
        if path.name in exclude_names:
            continue
        if any(part in exclude_dirs for part in path.relative_to(root_path).parts[:-1]):
            continue
        if include and path.suffix.lower() not in include:
            continue
        files.append(path)
        if max_files and len(files) >= int(max_files):
            break
    return files


def chunk_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    text = normalize_text(text)
    if not text:
        return []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        if len(para) > max_chars:
            if current:
                chunks.append(current.strip())
                current = ""
            start = 0
            while start < len(para):
                end = min(len(para), start + max_chars)
                chunks.append(para[start:end].strip())
                if end == len(para):
                    break
                start = max(0, end - overlap_chars)
            continue
        candidate = (current + "\n\n" + para).strip() if current else para
        if len(candidate) <= max_chars:
            current = candidate
        else:
            chunks.append(current.strip())
            prefix = current[-overlap_chars:].strip() if overlap_chars and current else ""
            current = (prefix + "\n\n" + para).strip() if prefix else para
    if current:
        chunks.append(current.strip())
    return [c for c in chunks if c]


@dataclass
class Chunk:
    collection: str
    point_id: str
    document_id: str
    source_path: str
    chunk_index: int
    text: str
    sha256: str

    def payload(self) -> dict:
        return {
            "collection": self.collection,
            "document_id": self.document_id,
            "source_path": self.source_path,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "sha256": self.sha256,
        }


def build_chunks_for_collection(collection_name: str, cfg: dict) -> tuple[list[Chunk], list[dict]]:
    root_path = ROOT / cfg["root"]
    chunks: list[Chunk] = []
    errors: list[dict] = []
    for path in iter_source_files(cfg):
        try:
            text = extract_text(path)
            if not text:
                continue
            rel = path.relative_to(ROOT).as_posix()
            doc_id = document_id_from_path(path, root_path)
            checksum = sha256_file(path)
            parts = chunk_text(text, int(cfg.get("chunk_max_chars", 2000)), int(cfg.get("chunk_overlap_chars", 250)))
            for idx, chunk in enumerate(parts):
                point_id = stable_id(collection_name, rel, str(idx), checksum)
                chunks.append(Chunk(collection_name, point_id, doc_id, rel, idx, chunk, checksum))
        except Exception as exc:
            errors.append({"path": str(path.relative_to(ROOT)), "error": f"{type(exc).__name__}: {exc}"})
    return chunks, errors


class LocalEmbedder:
    def __init__(self, model_path: Path, device: str = "cuda:0", batch_size: int = 8, max_length: int = 8192, query_instruction: str | None = None):
        self.model_path = model_path
        self.device = device if torch.cuda.is_available() and device.startswith("cuda") else "cpu"
        self.batch_size = int(batch_size)
        self.max_length = int(max_length)
        self.query_instruction = query_instruction or ""
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
        self.model = AutoModel.from_pretrained(str(model_path), torch_dtype="auto", trust_remote_code=True)
        self.model.to(self.device)
        self.model.eval()

    def _prepare(self, text: str, is_query: bool) -> str:
        if is_query and self.query_instruction:
            return f"Instruct: {self.query_instruction}\nQuery: {text}"
        return text

    @torch.inference_mode()
    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        vectors = []
        prepared = [self._prepare(t, is_query) for t in texts]
        for start in range(0, len(prepared), self.batch_size):
            batch = prepared[start:start + self.batch_size]
            inputs = self.tokenizer(batch, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            outputs = self.model(**inputs)
            hidden = outputs.last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            vectors.append(pooled.detach().cpu().float().numpy())
        return np.vstack(vectors) if vectors else np.zeros((0, 0), dtype=np.float32)


class QwenReranker:
    def __init__(self, model_path: Path, device: str = "cuda:0", batch_size: int = 4, max_length: int = 4096):
        self.model_path = model_path
        self.device = device if torch.cuda.is_available() and device.startswith("cuda") else "cpu"
        self.batch_size = int(batch_size)
        self.max_length = int(max_length)
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path), padding_side="left", trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(str(model_path), torch_dtype="auto", trust_remote_code=True)
        self.model.to(self.device)
        self.model.eval()
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.yes_id = self._first_token_id("yes")
        self.no_id = self._first_token_id("no")

    def _first_token_id(self, word: str) -> int:
        ids = self.tokenizer.encode(word, add_special_tokens=False)
        if not ids:
            raise ValueError(f"Cannot tokenize reranker label: {word}")
        return ids[0]

    def _make_prompt(self, query: str, document: str) -> str:
        system = 'Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
        user = (
            "<Instruct>: Given a question about FSTEC certification, Russian information security standards, "
            "or secure software development, retrieve passages that directly help answer it.\n"
            f"<Query>: {query}\n"
            f"<Document>: {document}"
        )
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try:
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            text = f"System: {system}\nUser: {user}\nAssistant:"
        return text + "<think>\n\n</think>\n\n"

    @torch.inference_mode()
    def score(self, query: str, documents: list[str]) -> list[float]:
        scores: list[float] = []
        prompts = [self._make_prompt(query, d) for d in documents]
        for start in range(0, len(prompts), self.batch_size):
            batch = prompts[start:start + self.batch_size]
            inputs = self.tokenizer(batch, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            logits = self.model(**inputs).logits[:, -1, :]
            pair = logits[:, [self.no_id, self.yes_id]]
            probs = torch.softmax(pair, dim=-1)[:, 1]
            scores.extend([float(x) for x in probs.detach().cpu().tolist()])
        return scores


def qdrant_client_from_config(qdrant_cfg: dict) -> QdrantClient:
    cfg = qdrant_cfg["qdrant"]
    return QdrantClient(host=cfg["host"], port=int(cfg["port"]), prefer_grpc=bool(cfg.get("prefer_grpc", False)), timeout=int(cfg.get("timeout_seconds", 60)))


def collection_exists(client: QdrantClient, name: str) -> bool:
    try:
        client.get_collection(name)
        return True
    except Exception:
        return False


def create_collection(client: QdrantClient, name: str, vector_size: int, recreate: bool = False) -> None:
    if recreate and collection_exists(client, name):
        client.delete_collection(name)
    if not collection_exists(client, name):
        client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(size=int(vector_size), distance=models.Distance.COSINE),
        )


def upsert_chunks(client: QdrantClient, collection_name: str, chunks: list[Chunk], vectors: np.ndarray, batch_size: int = 64) -> None:
    for start in range(0, len(chunks), batch_size):
        batch_chunks = chunks[start:start + batch_size]
        batch_vectors = vectors[start:start + batch_size]
        points = [
            models.PointStruct(id=chunk.point_id, vector=batch_vectors[i].tolist(), payload=chunk.payload())
            for i, chunk in enumerate(batch_chunks)
        ]
        client.upsert(collection_name=collection_name, points=points, wait=True)


def search_collection(client: QdrantClient, collection_name: str, vector: list[float], limit: int) -> list[dict]:
    try:
        hits = client.search(collection_name=collection_name, query_vector=vector, limit=limit, with_payload=True)
    except AttributeError:
        result = client.query_points(collection_name=collection_name, query=vector, limit=limit, with_payload=True)
        hits = result.points
    rows = []
    for hit in hits:
        rows.append({
            "id": str(hit.id),
            "score": float(hit.score),
            "payload": dict(hit.payload or {}),
        })
    return rows


def context_hash(context_items: list[dict]) -> str:
    data = json.dumps(context_items, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def format_context(context_items: list[dict], max_chars: int) -> str:
    parts = []
    used = 0
    for idx, item in enumerate(context_items, start=1):
        payload = item.get("payload", {})
        text = payload.get("text", "")
        header = (
            f"[RAG-{idx}]\n"
            f"collection: {payload.get('collection')}\n"
            f"document_id: {payload.get('document_id')}\n"
            f"source_path: {payload.get('source_path')}\n"
            f"chunk_index: {payload.get('chunk_index')}\n"
            f"retrieval_score: {item.get('score')}\n"
            f"rerank_score: {item.get('rerank_score')}\n"
            "text:\n"
        )
        available = max_chars - used - len(header) - 2
        if available <= 0:
            break
        clipped = text[:available]
        parts.append(header + clipped)
        used += len(header) + len(clipped) + 2
    return "\n\n".join(parts)
