#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import os
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, urljoin

import faiss
import numpy as np
import pandas as pd
import requests
from docx import Document as DocxDocument
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

ROOT = Path("/opt/nextcloud-rag")
ENV_PATH = ROOT / ".env"


@dataclass
class Config:
    nextcloud_webdav_url: str
    nextcloud_username: str
    nextcloud_app_password: str
    nextcloud_remote_path: str
    local_sync_dir: Path
    state_dir: Path
    index_dir: Path
    embedding_model: str
    llm_base_url: str
    llm_api_key: str
    model_name: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    allowed_suffixes: tuple[str, ...]
    rag_system_prompt: str
    gateway_host: str
    gateway_port: int
    gateway_api_key: str
    append_sources: bool

    @property
    def remote_state_path(self) -> Path:
        return self.state_dir / "remote_state.json"

    @property
    def documents_path(self) -> Path:
        return self.state_dir / "documents.json"

    @property
    def cache_dir(self) -> Path:
        return self.state_dir / "cache"

    @property
    def text_cache_dir(self) -> Path:
        return self.cache_dir / "texts"

    @property
    def vector_cache_dir(self) -> Path:
        return self.cache_dir / "vectors"

    @property
    def sync_manifest_path(self) -> Path:
        return self.state_dir / "last_sync.json"

    @property
    def faiss_index_path(self) -> Path:
        return self.index_dir / "index.faiss"

    @property
    def metadata_path(self) -> Path:
        return self.index_dir / "metadata.json"


def load_config(env_path: Path | None = None) -> Config:
    if env_path is None:
        env_path = ENV_PATH
    load_dotenv(env_path, override=True)

    def env(name: str, default: str | None = None) -> str:
        value = os.getenv(name, default)
        if value is None or value == "":
            raise RuntimeError(f"Missing required environment variable: {name}")
        return value

    suffixes = tuple(
        s.strip().lower()
        for s in env("ALLOWED_SUFFIXES", ".pdf,.txt,.md,.docx,.csv,.xlsx").split(",")
        if s.strip()
    )
    cfg = Config(
        nextcloud_webdav_url=env("NEXTCLOUD_WEBDAV_URL"),
        nextcloud_username=env("NEXTCLOUD_USERNAME"),
        nextcloud_app_password=env("NEXTCLOUD_APP_PASSWORD"),
        nextcloud_remote_path=env("NEXTCLOUD_REMOTE_PATH", "/model_data"),
        local_sync_dir=Path(env("LOCAL_SYNC_DIR", str(ROOT / "data/model_data"))),
        state_dir=Path(env("STATE_DIR", str(ROOT / "state"))),
        index_dir=Path(env("INDEX_DIR", str(ROOT / "index"))),
        embedding_model=env("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        llm_base_url=env("LLM_BASE_URL", "http://127.0.0.1:8080/v1"),
        llm_api_key=env("LLM_API_KEY", "dummy"),
        model_name=env("MODEL_NAME", "local-rag"),
        chunk_size=int(env("CHUNK_SIZE", "1000")),
        chunk_overlap=int(env("CHUNK_OVERLAP", "150")),
        top_k=int(env("TOP_K", "4")),
        allowed_suffixes=suffixes,
        rag_system_prompt=env(
            "RAG_SYSTEM_PROMPT",
            "Use retrieved document context when it is relevant to the user's question. If retrieved context is insufficient, you may answer from general model knowledge, but clearly prefer retrieved facts when available. When you rely on retrieved context, cite source filenames briefly in the answer. Do not add moralizing or safety disclaimers unless strictly necessary.",
        ),
        gateway_host=env("GATEWAY_HOST", "0.0.0.0"),
        gateway_port=int(env("GATEWAY_PORT", "8090")),
        gateway_api_key=env("GATEWAY_API_KEY", "dummy"),
        append_sources=env("APPEND_SOURCES", "true").strip().lower() in {"1", "true", "yes", "on"},
    )
    cfg.local_sync_dir.mkdir(parents=True, exist_ok=True)
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    cfg.index_dir.mkdir(parents=True, exist_ok=True)
    cfg.text_cache_dir.mkdir(parents=True, exist_ok=True)
    cfg.vector_cache_dir.mkdir(parents=True, exist_ok=True)
    return cfg


class Embeddings:
    _model: SentenceTransformer | None = None
    _model_name: str | None = None

    @classmethod
    def model(cls, model_name: str) -> SentenceTransformer:
        if cls._model is None or cls._model_name != model_name:
            cls._model = SentenceTransformer(model_name)
            cls._model_name = model_name
        return cls._model

    @classmethod
    def encode(cls, model_name: str, texts: list[str]) -> np.ndarray:
        model = cls.model(model_name)
        vectors = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)


class NextcloudSync:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.session = requests.Session()
        self.session.auth = (cfg.nextcloud_username, cfg.nextcloud_app_password)

    def _normalize_base(self) -> str:
        return self.cfg.nextcloud_webdav_url.rstrip("/") + "/"

    def _remote_root(self) -> str:
        base = self._normalize_base()
        remote = self.cfg.nextcloud_remote_path.strip("/")
        if not remote:
            return base
        return urljoin(base, quote(remote) + "/")

    def _propfind(self, url: str, depth: int = 1) -> requests.Response:
        headers = {"Depth": str(depth), "Content-Type": "application/xml"}
        body = """<?xml version='1.0'?>
<d:propfind xmlns:d='DAV:'>
  <d:prop>
    <d:getcontentlength />
    <d:getlastmodified />
    <d:getetag />
    <d:resourcetype />
  </d:prop>
</d:propfind>
"""
        resp = self.session.request("PROPFIND", url, headers=headers, data=body.encode("utf-8"), timeout=120)
        resp.raise_for_status()
        return resp

    def list_remote_files(self) -> list[dict[str, Any]]:
        files: list[dict[str, Any]] = []
        queue = [self._remote_root()]
        ns = {"d": "DAV:"}
        seen: set[str] = set()
        root = self._remote_root()
        while queue:
            current = queue.pop(0)
            if current in seen:
                continue
            seen.add(current)
            resp = self._propfind(current, depth=1)
            tree = ET.fromstring(resp.content)
            responses = tree.findall("d:response", ns)
            for i, item in enumerate(responses):
                href = item.findtext("d:href", default="", namespaces=ns)
                if not href:
                    continue
                full_url = requests.compat.urljoin(current, href)
                prop = item.find("d:propstat/d:prop", ns)
                if prop is None:
                    continue
                is_dir = prop.find("d:resourcetype/d:collection", ns) is not None
                if i == 0 and full_url.rstrip("/") == current.rstrip("/"):
                    continue
                if is_dir:
                    queue.append(full_url.rstrip("/") + "/")
                    continue
                rel_path = full_url.split(root, 1)[-1]
                rel_path = requests.utils.unquote(rel_path)
                suffix = Path(rel_path).suffix.lower()
                if suffix not in self.cfg.allowed_suffixes:
                    continue
                size_text = prop.findtext("d:getcontentlength", default="0", namespaces=ns)
                modified_text = prop.findtext("d:getlastmodified", default="", namespaces=ns)
                etag = prop.findtext("d:getetag", default="", namespaces=ns)
                try:
                    modified_iso = parsedate_to_datetime(modified_text).astimezone().isoformat() if modified_text else ""
                except Exception:
                    modified_iso = modified_text
                files.append(
                    {
                        "path": rel_path,
                        "url": full_url,
                        "size": int(size_text or 0),
                        "modified": modified_iso,
                        "etag": etag or "",
                    }
                )
        files.sort(key=lambda x: x["path"])
        return files

    def load_remote_state(self) -> list[dict[str, Any]]:
        if not self.cfg.remote_state_path.exists():
            return []
        return json.loads(self.cfg.remote_state_path.read_text(encoding="utf-8"))

    def save_remote_state(self, state: list[dict[str, Any]]) -> None:
        self.cfg.remote_state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")

    def check_remote_changed(self) -> tuple[bool, list[dict[str, Any]], str]:
        current = self.list_remote_files()
        previous = self.load_remote_state()
        changed = current != previous
        reason = "Remote metadata changed." if changed else "No remote metadata changes detected."
        return changed, current, reason

    def sync(self, remote_files: list[dict[str, Any]]) -> dict[str, Any]:
        previous = {item["path"]: item for item in self.load_remote_state()}
        current = {item["path"]: item for item in remote_files}

        downloaded = 0
        unchanged = 0
        removed = 0
        changed_paths: list[str] = []
        removed_paths: list[str] = []

        self.cfg.local_sync_dir.mkdir(parents=True, exist_ok=True)

        for path, info in current.items():
            local_path = self.cfg.local_sync_dir / path
            prev = previous.get(path)
            needs_download = (
                not local_path.exists()
                or prev is None
                or prev.get("etag") != info.get("etag")
                or prev.get("size") != info.get("size")
                or prev.get("modified") != info.get("modified")
            )
            if needs_download:
                local_path.parent.mkdir(parents=True, exist_ok=True)
                with self.session.get(info["url"], stream=True, timeout=300) as resp:
                    resp.raise_for_status()
                    with open(local_path, "wb") as handle:
                        shutil.copyfileobj(resp.raw, handle)
                downloaded += 1
                changed_paths.append(path)
            else:
                unchanged += 1

        for stale_path in sorted(set(previous) - set(current)):
            local_path = self.cfg.local_sync_dir / stale_path
            if local_path.exists():
                local_path.unlink()
                parent = local_path.parent
                while parent != self.cfg.local_sync_dir and parent.exists() and not any(parent.iterdir()):
                    parent.rmdir()
                    parent = parent.parent
            removed += 1
            removed_paths.append(stale_path)

        self.save_remote_state(remote_files)
        result = {
            "downloaded": downloaded,
            "unchanged": unchanged,
            "removed": removed,
            "changed_paths": changed_paths,
            "removed_paths": removed_paths,
            "active_supported_files": len(current),
        }
        self.cfg.sync_manifest_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        return result


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_documents(cfg: Config) -> dict[str, Any]:
    if not cfg.documents_path.exists():
        return {"version": 1, "documents": {}}
    return json.loads(cfg.documents_path.read_text(encoding="utf-8"))


def save_documents(cfg: Config, data: dict[str, Any]) -> None:
    cfg.documents_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def extract_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        return "
".join((page.extract_text() or "") for page in reader.pages)
    if suffix == ".docx":
        doc = DocxDocument(str(path))
        return "
".join(p.text for p in doc.paragraphs)
    if suffix == ".csv":
        df = pd.read_csv(path)
        return df.to_csv(index=False)
    if suffix == ".xlsx":
        sheets = pd.read_excel(path, sheet_name=None)
        parts: list[str] = []
        for sheet_name, df in sheets.items():
            parts.append(f"# Sheet: {sheet_name}")
            parts.append(df.to_csv(index=False))
        return "

".join(parts)
    return ""


def chunk_text(cfg: Config, text: str) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap)
    return [chunk for chunk in splitter.split_text(text) if chunk.strip()]


def write_cached_text(cfg: Config, chunk_hash: str, text: str) -> Path:
    path = cfg.text_cache_dir / f"{chunk_hash}.txt"
    if not path.exists():
        path.write_text(text, encoding="utf-8")
    return path


def write_cached_vector(cfg: Config, chunk_hash: str, vector: np.ndarray) -> Path:
    path = cfg.vector_cache_dir / f"{chunk_hash}.npy"
    if not path.exists():
        np.save(path, vector.astype(np.float32))
    return path


def vector_exists(cfg: Config, chunk_hash: str) -> bool:
    return (cfg.vector_cache_dir / f"{chunk_hash}.npy").exists()


def incremental_index(cfg: Config) -> dict[str, Any]:
    data = load_documents(cfg)
    documents: dict[str, Any] = data.setdefault("documents", {})

    active_files = {
        str(path.relative_to(cfg.local_sync_dir)): path
        for path in cfg.local_sync_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in cfg.allowed_suffixes
    }

    changed_docs = 0
    removed_docs = 0
    new_chunks_embedded = 0
    reused_chunks = 0

    for stale_source in sorted(set(documents) - set(active_files)):
        documents.pop(stale_source, None)
        removed_docs += 1

    texts_to_embed: list[str] = []
    chunk_hashes_to_embed: list[str] = []

    for source, path in sorted(active_files.items()):
        file_hash = sha256_bytes(path.read_bytes())
        existing = documents.get(source)
        if existing and existing.get("file_hash") == file_hash:
            continue

        text = extract_text(path)
        chunks = chunk_text(cfg, text)
        chunk_records: list[dict[str, Any]] = []
        for idx, chunk in enumerate(chunks):
            chunk_hash = sha256_text(chunk)
            chunk_id = sha256_text(f"{source}:{idx}:{chunk_hash}")
            write_cached_text(cfg, chunk_hash, chunk)
            if vector_exists(cfg, chunk_hash):
                reused_chunks += 1
            else:
                texts_to_embed.append(chunk)
                chunk_hashes_to_embed.append(chunk_hash)
            chunk_records.append(
                {
                    "chunk_id": chunk_id,
                    "chunk_hash": chunk_hash,
                    "chunk_index": idx,
                    "source": source,
                }
            )

        documents[source] = {
            "file_hash": file_hash,
            "chunks": chunk_records,
        }
        changed_docs += 1

    if texts_to_embed:
        vectors = Embeddings.encode(cfg.embedding_model, texts_to_embed)
        for chunk_hash, vector in zip(chunk_hashes_to_embed, vectors):
            write_cached_vector(cfg, chunk_hash, vector)
        new_chunks_embedded = len(texts_to_embed)

    metadata: list[dict[str, Any]] = []
    vectors_for_index: list[np.ndarray] = []
    for source in sorted(documents):
        for chunk in documents[source]["chunks"]:
            vector_path = cfg.vector_cache_dir / f"{chunk['chunk_hash']}.npy"
            text_path = cfg.text_cache_dir / f"{chunk['chunk_hash']}.txt"
            if not vector_path.exists() or not text_path.exists():
                continue
            vector = np.load(vector_path).astype(np.float32)
            if vector.ndim != 1:
                vector = vector.reshape(-1)
            metadata.append(
                {
                    "source": chunk["source"],
                    "chunk_index": chunk["chunk_index"],
                    "chunk_hash": chunk["chunk_hash"],
                    "chunk_id": chunk["chunk_id"],
                }
            )
            vectors_for_index.append(vector)

    if vectors_for_index:
        matrix = np.vstack(vectors_for_index).astype(np.float32)
        faiss.normalize_L2(matrix)
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        faiss.write_index(index, str(cfg.faiss_index_path))
        cfg.metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        if cfg.faiss_index_path.exists():
            cfg.faiss_index_path.unlink()
        cfg.metadata_path.write_text("[]", encoding="utf-8")

    save_documents(cfg, data)
    result = {
        "documents_total": len(documents),
        "changed_docs": changed_docs,
        "removed_docs": removed_docs,
        "new_chunks_embedded": new_chunks_embedded,
        "reused_chunks": reused_chunks,
        "active_chunks": len(metadata),
    }
    return result


def load_search_state(cfg: Config) -> tuple[faiss.Index, list[dict[str, Any]]]:
    if not cfg.faiss_index_path.exists() or not cfg.metadata_path.exists():
        raise RuntimeError("Search index is missing. Run sync-index or index first.")
    index = faiss.read_index(str(cfg.faiss_index_path))
    metadata = json.loads(cfg.metadata_path.read_text(encoding="utf-8"))
    return index, metadata


def search_chunks(cfg: Config, question: str) -> list[dict[str, Any]]:
    index, metadata = load_search_state(cfg)
    query_vec = Embeddings.encode(cfg.embedding_model, [question]).astype(np.float32)
    faiss.normalize_L2(query_vec)
    k = min(cfg.top_k, len(metadata))
    if k <= 0:
        return []
    scores, indices = index.search(query_vec, k)
    results: list[dict[str, Any]] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        item = metadata[idx]
        text_path = cfg.text_cache_dir / f"{item['chunk_hash']}.txt"
        text = text_path.read_text(encoding="utf-8", errors="ignore") if text_path.exists() else ""
        results.append(
            {
                "score": float(score),
                "source": item["source"],
                "chunk_index": item["chunk_index"],
                "text": text,
            }
        )
    return results


def run_sync_index(cfg: Config, force: bool = False) -> dict[str, Any]:
    syncer = NextcloudSync(cfg)
    changed, remote_files, reason = syncer.check_remote_changed()
    if not changed and not force:
        return {
            "remote_changed": False,
            "reason": reason,
            "sync": None,
            "index": None,
        }
    sync_result = syncer.sync(remote_files)
    effective_changes = bool(sync_result["changed_paths"] or sync_result["removed_paths"])
    if not effective_changes and not force:
        return {
            "remote_changed": True,
            "reason": reason,
            "sync": sync_result,
            "index": None,
        }
    index_result = incremental_index(cfg)
    return {
        "remote_changed": True,
        "reason": reason,
        "sync": sync_result,
        "index": index_result,
    }


def format_sync_result(result: dict[str, Any]) -> str:
    lines = [result["reason"]]
    if result.get("sync"):
        sync = result["sync"]
        lines.append(
            f"Sync complete. Downloaded {sync['downloaded']} changed files, kept {sync['unchanged']} unchanged files, removed {sync['removed']} deleted files."
        )
    else:
        lines.append("Sync skipped.")
    if result.get("index"):
        index = result["index"]
        lines.append(
            "Index updated. "
            f"Documents: {index['documents_total']}, active chunks: {index['active_chunks']}, "
            f"changed docs: {index['changed_docs']}, removed docs: {index['removed_docs']}, "
            f"new embeddings: {index['new_chunks_embedded']}, reused cached chunks: {index['reused_chunks']}."
        )
    else:
        lines.append("Index update skipped.")
    return "
".join(lines)


def extract_user_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
        return "
".join(parts).strip()
    return str(content)


def build_augmented_messages(cfg: Config, messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    last_user = ""
    for msg in reversed(messages):
        if msg.get("role") == "user":
            last_user = extract_user_text(msg.get("content"))
            if last_user:
                break
    contexts = search_chunks(cfg, last_user) if last_user else []
    context_blocks = []
    source_names = []
    for item in contexts:
        source_names.append(item["source"])
        context_blocks.append(f"[Source: {item['source']} | Chunk: {item['chunk_index']}]\n{item['text']}")
    context_text = "\n\n".join(context_blocks) if context_blocks else "No relevant retrieved context."
    injected_system = {
        "role": "system",
        "content": f"{cfg.rag_system_prompt}\n\nRetrieved context:\n{context_text}",
    }
    return [injected_system] + messages, contexts
