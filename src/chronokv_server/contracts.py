"""Immutable API contracts, data types, errors, and protocols for chronokv-server.

READ-ONLY: Do not modify this file. `tests/test_ml_invariants.py` imports these exact symbols.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
from typing import Any, Iterator, Protocol, runtime_checkable

from chronokv import ChronoKVConfig, PageRecord


class ChronoKVServerError(Exception):
    """Base error for chronokv-server."""


class ModelMismatchError(ChronoKVServerError):
    """Raised when opening a persistent store with a different model_id or quantization config_hash."""


class CollectionNotFoundError(ChronoKVServerError):
    """Raised when a requested collection does not exist."""


class DocumentNotFoundError(ChronoKVServerError):
    """Raised when a requested document does not exist."""


class ChronoKVMode(str, Enum):
    FAST = "fast"          # bridge_ratio=0.05
    BALANCED = "balanced"  # bridge_ratio=0.15 (default)
    EXACT = "exact"        # raw full prefill (audit / heavy multi-hop)


def compute_config_hash(cfg: ChronoKVConfig) -> str:
    """Deterministic SHA-256 hash of KV-layout-defining fields in ChronoKVConfig."""
    payload = {
        "page_size": int(cfg.page_size),
        "k_bits": int(cfg.k_bits),
        "v_bits": int(cfg.v_bits),
        "g_k": int(cfg.g_k),
        "g_v": int(cfg.g_v),
        "prompt_family": str(cfg.prompt_family),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class EngineConfig:
    """Server-level runtime configuration."""

    model_id: str
    data_dir: str
    short_context_threshold: int = 4
    default_top_k: int = 8
    max_ram_bytes: int = 4 * 1024 * 1024 * 1024  # 4 GiB hot pool
    pin_host_memory: bool = True
    mock_mode: bool = False


@dataclass(frozen=True)
class PageMeta:
    """SQLite-persisted metadata for one 256-token Pre-RoPE 4K2V page."""

    page_key: str
    collection_id: str
    doc_id: str
    page_idx: int
    internal_page_id: int
    content_hash: str
    text_preview: str
    valid_len: int
    version_id: int
    ckv_relpath: str
    nbytes_kv_packed: int
    updated_at: float


@dataclass(frozen=True)
class DocumentPatchResult:
    """Result returned by ingest_document and update_document."""

    doc_id: str
    collection_id: str
    pages_total: int
    pages_encoded: int
    pages_updated: int
    pages_reused: int
    pages_deleted: int
    elapsed_ms: float


@dataclass(frozen=True)
class Citation:
    """Page-level source citation returned alongside generated answers."""

    doc_id: str
    title: str
    page_idx: int
    score: float
    text_preview: str


@dataclass(frozen=True)
class QueryTelemetry:
    """Honest runtime telemetry for a single query execution."""

    execution_path: str  # "chronokv_bridge" | "raw_short_bypass" | "raw_exact_mode"
    mode: str
    bridge_ratio: float
    pages_selected: int
    pages_available: int
    ttft_ms: float
    decode_ms: float
    total_ms: float
    tokens_generated: int
    kv_bytes_loaded: int


@dataclass(frozen=True)
class StreamChunk:
    """Single emitted token delta (or final summary chunk) from LiveRAGEngine.stream_query."""

    token_id: int | None
    text_delta: str
    is_final: bool = False
    citations: list[Citation] = field(default_factory=list)
    telemetry: QueryTelemetry | None = None


@dataclass(frozen=True)
class QueryResult:
    """Non-streaming query result."""

    text: str
    token_ids: list[int]
    citations: list[Citation]
    telemetry: QueryTelemetry


@runtime_checkable
class PersistentPageStoreProtocol(Protocol):
    """Contract for Task T1: Persistent .ckv 4K2V store + SQLite metadata + LRU RAM pool."""

    def ensure_collection(self, collection_id: str, name: str = "") -> None: ...
    def list_collections(self) -> list[dict[str, Any]]: ...
    def upsert_document(
        self,
        collection_id: str,
        doc_id: str,
        title: str,
        source_uri: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> None: ...
    def get_document(self, collection_id: str, doc_id: str) -> dict[str, Any] | None: ...
    def list_documents(self, collection_id: str) -> list[dict[str, Any]]: ...
    def save_page(self, meta: PageMeta, record: PageRecord) -> None: ...
    def load_page_record(self, page_key: str) -> PageRecord: ...
    def list_document_pages(self, collection_id: str, doc_id: str) -> list[PageMeta]: ...
    def list_collection_pages(self, collection_id: str) -> list[PageMeta]: ...
    def delete_page(self, page_key: str) -> None: ...
    def delete_document(self, collection_id: str, doc_id: str) -> int: ...
    def ram_cache_bytes(self) -> int: ...
    def evict_ram_cache(self) -> None: ...
    def close(self) -> None: ...


@runtime_checkable
class DocumentManagerProtocol(Protocol):
    """Contract for Task T2: Document chunking, sanitization, and O(1) page-diffing."""

    def ingest_document(
        self,
        collection_id: str,
        doc_id: str,
        title: str,
        content: str,
        *,
        source_uri: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> DocumentPatchResult: ...

    def update_document(
        self,
        collection_id: str,
        doc_id: str,
        content: str,
        *,
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> DocumentPatchResult: ...

    def delete_document(self, collection_id: str, doc_id: str) -> int: ...


@runtime_checkable
class LiveRAGEngineProtocol(Protocol):
    """Contract for Task T3: Streaming ChronoKV runtime with guardrails and citations."""

    def build_query_prompt(
        self,
        user_query: str,
        *,
        system_instruction: str = "",
        include_bos: bool = False,
    ) -> str: ...

    def stream_query(
        self,
        collection_id: str,
        user_query: str,
        *,
        top_k: int = 8,
        mode: ChronoKVMode | str = ChronoKVMode.BALANCED,
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        system_instruction: str = "",
    ) -> Iterator[StreamChunk]: ...

    def query(
        self,
        collection_id: str,
        user_query: str,
        *,
        top_k: int = 8,
        mode: ChronoKVMode | str = ChronoKVMode.BALANCED,
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        system_instruction: str = "",
    ) -> QueryResult: ...
