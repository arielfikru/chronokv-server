from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from chronokv import ChronoKVConfig, PageRecord

from chronokv_server.contracts import (
    CollectionNotFoundError,
    DocumentNotFoundError,
    ModelMismatchError,
    PageMeta,
    compute_config_hash,
)
from chronokv_server.store.ckv_format import read_ckv, write_ckv
from chronokv_server.store.lru import LRUByteCache
from chronokv_server.store.metadata_db import CollectionRow, DocumentRow, MetadataDB, PageRow

SCHEMA_VERSION = "1"
_LOCK_KEYS = ("model_id", "config_hash", "schema_version", "prompt_family")
_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]")
_BGE_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}
_BGE_DTYPE_NAMES: dict[torch.dtype, str] = {v: k for k, v in _BGE_DTYPES.items()}


def _serialize_bge_keys(tensor: torch.Tensor) -> tuple[torch.Tensor, str, str, bytes]:
    cpu = tensor.detach().cpu().contiguous()
    dtype_name = _BGE_DTYPE_NAMES.get(cpu.dtype)
    if dtype_name is None:
        raise ValueError(f"unsupported bge_keys dtype {cpu.dtype}")
    shape_json = json.dumps(list(cpu.shape), separators=(",", ":"))
    data = cpu.view(torch.uint8).reshape(-1).numpy().tobytes()
    return cpu, dtype_name, shape_json, data


def _deserialize_bge_keys(dtype_name: str, shape_json: str, blob: bytes) -> torch.Tensor:
    dtype = _BGE_DTYPES.get(dtype_name)
    if dtype is None:
        raise ValueError(f"unsupported bge_keys dtype {dtype_name!r}")
    shape = tuple(int(x) for x in json.loads(shape_json))
    return torch.frombuffer(bytearray(blob), dtype=dtype).view(shape)


def _safe_component(value: str) -> str:
    safe = _UNSAFE_CHARS.sub("_", value)
    if value and value not in (".", "..") and safe == value:
        return value
    # The hash keeps ids that sanitize to the same string (e.g. "a:b" and "a_b") on different files.
    return f"{safe or 'x'}-{hashlib.sha256(value.encode('utf-8')).hexdigest()[:8]}"


def ckv_relpath_for(collection_id: str, doc_id: str, page_idx: int) -> str:
    """Path relative to data_dir for a page's .ckv file. Only generated names are sanitized."""
    col = _safe_component(collection_id)
    return f"blobs/{col}/{col}_{_safe_component(doc_id)}_{page_idx}.ckv"


def _record_nbytes(record: PageRecord) -> int:
    packed = record.packed_kv
    layer = packed.layer_blobs
    kv_bytes = layer.nbytes if layer is not None else packed.nbytes_kv_packed
    return kv_bytes + record.bge_keys.nbytes


def _pinned_copy(record: PageRecord) -> PageRecord:
    # clone_distinct_host_buffer keeps the zero-copy views into the pinned layer_blobs.
    packed = record.packed_kv.clone_distinct_host_buffer(pin_memory=True)
    return PageRecord(
        page_id=record.page_id,
        packed_kv=packed,
        bge_keys=record.bge_keys.detach().cpu().contiguous().pin_memory(),
        version_id=record.version_id,
        arrival_ts=record.arrival_ts,
        mutated_span_ranges=list(record.mutated_span_ranges),
    )


def _document_dict(row: DocumentRow) -> dict[str, Any]:
    out: dict[str, Any] = asdict(row)
    out["metadata"] = json.loads(out.pop("metadata_json") or "{}")
    return out


def _page_meta(row: PageRow) -> PageMeta:
    return PageMeta(**asdict(row))


class PersistentPageStore:
    """Disk-backed 4K2V page store locked to one model_id and quantization config.

    Every public method runs under one lock, so FastAPI threadpool calls are serialized.
    """

    def __init__(
        self,
        data_dir: str | Path,
        model_id: str,
        cfg: ChronoKVConfig,
        *,
        max_ram_bytes: int = 4 * 1024 * 1024 * 1024,
        pin_host_memory: bool = True,
    ) -> None:
        self._data_dir = Path(data_dir)
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._root = self._data_dir.resolve()
        self._db = MetadataDB(self._data_dir / "metadata.sqlite3")
        self._lock = threading.RLock()
        self._pin = pin_host_memory
        self._ram: LRUByteCache[PageRecord] = LRUByteCache(max_ram_bytes)
        self._bge_cache: dict[str, torch.Tensor] = {}
        try:
            self._enforce_model_lock(model_id, cfg)
        except BaseException:
            self._db.close()
            raise

    def _enforce_model_lock(self, model_id: str, cfg: ChronoKVConfig) -> None:
        expected = {
            "model_id": model_id,
            "config_hash": compute_config_hash(cfg),
            "schema_version": SCHEMA_VERSION,
            "prompt_family": str(cfg.prompt_family),
        }
        stored = {key: self._db.get_meta(key) for key in _LOCK_KEYS}
        if all(value is None for value in stored.values()):
            with self._db.transaction():
                for key in _LOCK_KEYS:
                    self._db.set_meta(key, expected[key])
            return
        differing = [key for key in _LOCK_KEYS if stored[key] != expected[key]]
        if differing:
            details = "; ".join(
                f"{key}: stored={stored[key]!r} requested={expected[key]!r}" for key in differing
            )
            raise ModelMismatchError(f"store at {self._data_dir} is locked to another model or layout ({details})")

    def close(self) -> None:
        with self._lock:
            self._ram.clear()
            self._bge_cache.clear()
            self._db.close()

    def ensure_collection(self, collection_id: str, name: str = "") -> None:
        with self._lock:
            existing = next((r for r in self._db.list_collections() if r.collection_id == collection_id), None)
            if existing is None:
                self._db.upsert_collection(CollectionRow(collection_id, name, time.time()))
            elif name and name != existing.name:
                self._db.upsert_collection(CollectionRow(collection_id, name, existing.created_at))

    def list_collections(self) -> list[dict[str, Any]]:
        with self._lock:
            return [asdict(r) for r in self._db.list_collections()]

    def upsert_document(
        self,
        collection_id: str,
        doc_id: str,
        title: str,
        source_uri: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        with self._lock, self._db.transaction():
            self._require_collection(collection_id)
            existing = self._db.get_document(doc_id)
            if existing is not None and existing.collection_id != collection_id:
                raise ValueError(f"document {doc_id!r} already belongs to collection {existing.collection_id!r}")
            self._db.upsert_document(
                DocumentRow(
                    doc_id=doc_id,
                    collection_id=collection_id,
                    title=title,
                    source_uri=source_uri,
                    metadata_json=json.dumps(metadata or {}, sort_keys=True),
                    updated_at=time.time(),
                )
            )

    def get_document(self, collection_id: str, doc_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.get_document(doc_id)
            if row is None or row.collection_id != collection_id:
                return None
            return _document_dict(row)

    def list_documents(self, collection_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return [_document_dict(r) for r in self._db.list_documents(collection_id)]

    def save_page(self, meta: PageMeta, record: PageRecord) -> None:
        if meta.version_id != record.version_id:
            raise ValueError(f"meta.version_id {meta.version_id} != record.version_id {record.version_id}")
        bge_cpu, bge_dtype, bge_shape_json, bge_blob = _serialize_bge_keys(record.bge_keys)
        path = self._resolve_ckv(meta.ckv_relpath)
        with self._lock:
            previous = self._db.get_page(meta.page_key)
            write_ckv(path, record)
            with self._db.transaction():
                self._db.upsert_page(PageRow(**asdict(meta)))
                self._db.upsert_page_bge_keys(
                    meta.page_key,
                    meta.collection_id,
                    meta.doc_id,
                    bge_dtype,
                    bge_shape_json,
                    bge_blob,
                )
            if previous is not None and previous.ckv_relpath != meta.ckv_relpath:
                self._unlink_ckv(previous.ckv_relpath)
            self._ram.put(meta.page_key, record, _record_nbytes(record))
            self._bge_cache[meta.page_key] = bge_cpu

    def load_page_record(self, page_key: str) -> PageRecord:
        with self._lock:
            cached = self._ram.get(page_key)
            if cached is not None:
                return cached
            row = self._db.get_page(page_key)
            if row is None:
                raise KeyError(page_key)
            record = read_ckv(self._resolve_ckv(row.ckv_relpath))
            if record.version_id != row.version_id:
                raise ValueError(
                    f"{page_key}: .ckv version_id {record.version_id} != metadata version_id {row.version_id}"
                )
            if self._pin and torch.cuda.is_available():
                record = _pinned_copy(record)
            self._ram.put(page_key, record, _record_nbytes(record))
            return record

    def list_document_pages(self, collection_id: str, doc_id: str) -> list[PageMeta]:
        with self._lock:
            return [
                _page_meta(r)
                for r in self._db.list_pages_by_doc(doc_id)
                if r.collection_id == collection_id
            ]

    def list_collection_pages(self, collection_id: str) -> list[PageMeta]:
        with self._lock:
            return [_page_meta(r) for r in self._db.list_pages_by_collection(collection_id)]

    def load_collection_bge_keys(self, collection_id: str) -> tuple[list[PageMeta], list[torch.Tensor]]:
        """Load page metadata and lightweight bge_keys without reading .ckv blobs.

        Legacy pages missing from page_bge_keys fall back to read_ckv once and are backfilled.
        """
        with self._lock:
            metas = [_page_meta(r) for r in self._db.list_pages_by_collection(collection_id)]
            if not metas:
                return [], []
            db_rows: dict[str, tuple[str, str, bytes]] = {}
            if any(m.page_key not in self._bge_cache for m in metas):
                db_rows = self._db.list_bge_keys_by_collection(collection_id)
            out: list[torch.Tensor] = []
            for meta in metas:
                tensor = self._bge_cache.get(meta.page_key)
                if tensor is not None:
                    out.append(tensor)
                    continue
                entry = db_rows.get(meta.page_key)
                if entry is not None:
                    dtype_name, shape_json, blob = entry
                    tensor = _deserialize_bge_keys(dtype_name, shape_json, blob)
                else:
                    record = read_ckv(self._resolve_ckv(meta.ckv_relpath))
                    if record.version_id != meta.version_id:
                        raise ValueError(
                            f"{meta.page_key}: .ckv version_id {record.version_id} != metadata version_id {meta.version_id}"
                        )
                    tensor, dtype_name, shape_json, blob = _serialize_bge_keys(record.bge_keys)
                    self._db.upsert_page_bge_keys(
                        meta.page_key,
                        meta.collection_id,
                        meta.doc_id,
                        dtype_name,
                        shape_json,
                        blob,
                    )
                self._bge_cache[meta.page_key] = tensor
                out.append(tensor)
            return metas, out

    def delete_page(self, page_key: str) -> None:
        with self._lock:
            self._ram.pop(page_key)
            self._bge_cache.pop(page_key, None)
            row = self._db.get_page(page_key)
            if row is None:
                return
            with self._db.transaction():
                self._db.delete_page(page_key)
                self._db.delete_page_bge_keys(page_key)
            self._unlink_ckv(row.ckv_relpath)

    def delete_document(self, collection_id: str, doc_id: str) -> int:
        with self._lock:
            doc = self._db.get_document(doc_id)
            if doc is None or doc.collection_id != collection_id:
                raise DocumentNotFoundError(f"document {doc_id!r} not found in collection {collection_id!r}")
            with self._db.transaction():
                pages = self._db.list_pages_by_doc(doc_id)
                self._db.delete_doc_pages(doc_id)
                self._db.delete_doc_bge_keys(doc_id)
                self._db.delete_document_row(doc_id)
            for page in pages:
                self._ram.pop(page.page_key)
                self._bge_cache.pop(page.page_key, None)
                self._unlink_ckv(page.ckv_relpath)
            return len(pages)

    def ram_cache_bytes(self) -> int:
        with self._lock:
            return self._ram.total_bytes

    def evict_ram_cache(self) -> None:
        with self._lock:
            self._ram.clear()

    def _require_collection(self, collection_id: str) -> None:
        if not any(r.collection_id == collection_id for r in self._db.list_collections()):
            raise CollectionNotFoundError(f"collection {collection_id!r} does not exist")

    def _resolve_ckv(self, relpath: str) -> Path:
        path = (self._root / relpath).resolve()
        if path == self._root or not path.is_relative_to(self._root):
            raise ValueError(f"ckv_relpath {relpath!r} escapes data_dir")
        return path

    def _unlink_ckv(self, relpath: str) -> None:
        self._resolve_ckv(relpath).unlink(missing_ok=True)
