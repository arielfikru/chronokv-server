from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CollectionRow:
    collection_id: str
    name: str | None
    created_at: float | None


@dataclass(frozen=True)
class DocumentRow:
    doc_id: str
    collection_id: str | None
    title: str | None
    source_uri: str | None
    metadata_json: str | None
    updated_at: float | None


@dataclass(frozen=True)
class PageRow:
    page_key: str
    collection_id: str | None
    doc_id: str | None
    page_idx: int | None
    internal_page_id: int | None
    content_hash: str | None
    text_preview: str | None
    valid_len: int | None
    version_id: int | None
    ckv_relpath: str | None
    nbytes_kv_packed: int | None
    updated_at: float | None


_SCHEMA = """
CREATE TABLE IF NOT EXISTS store_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS collections (
    collection_id TEXT PRIMARY KEY,
    name TEXT,
    created_at REAL
);
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    collection_id TEXT,
    title TEXT,
    source_uri TEXT,
    metadata_json TEXT,
    updated_at REAL
);
CREATE TABLE IF NOT EXISTS pages (
    page_key TEXT PRIMARY KEY,
    collection_id TEXT,
    doc_id TEXT,
    page_idx INTEGER,
    internal_page_id INTEGER,
    content_hash TEXT,
    text_preview TEXT,
    valid_len INTEGER,
    version_id INTEGER,
    ckv_relpath TEXT,
    nbytes_kv_packed INTEGER,
    updated_at REAL
);
CREATE INDEX IF NOT EXISTS pages_doc_page_idx ON pages (doc_id, page_idx);
CREATE INDEX IF NOT EXISTS pages_collection_idx ON pages (collection_id);
CREATE TABLE IF NOT EXISTS page_bge_keys (
    page_key TEXT PRIMARY KEY,
    collection_id TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    dtype TEXT NOT NULL,
    shape_json TEXT NOT NULL,
    data BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS page_bge_keys_collection_idx ON page_bge_keys (collection_id);
CREATE INDEX IF NOT EXISTS page_bge_keys_doc_idx ON page_bge_keys (doc_id);
"""


class MetadataDB:
    """SQLite metadata for collections, documents and pages.

    Writes run in BEGIN IMMEDIATE transactions. The lock is reentrant so that
    CRUD calls made inside transaction() join that transaction instead of
    deadlocking on the lock the batch already holds.
    """

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._in_tx = False
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            if self._in_tx:
                yield self._conn
                return
            self._conn.execute("BEGIN IMMEDIATE")
            self._in_tx = True
            try:
                yield self._conn
                self._conn.execute("COMMIT")
            except BaseException:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise
            finally:
                self._in_tx = False

    def _query(self, sql: str, params: tuple[object, ...] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def _upsert(self, table: str, pk: str, row: CollectionRow | DocumentRow | PageRow) -> None:
        data: dict[str, Any] = asdict(row)
        cols = ", ".join(data)
        placeholders = ", ".join("?" for _ in data)
        updates = ", ".join(f"{c} = excluded.{c}" for c in data if c != pk)
        sql = (
            f"INSERT INTO {table} ({cols}) VALUES ({placeholders}) "
            f"ON CONFLICT({pk}) DO UPDATE SET {updates}"
        )
        with self.transaction() as conn:
            conn.execute(sql, tuple(data.values()))

    def get_meta(self, key: str) -> str | None:
        rows = self._query("SELECT value FROM store_meta WHERE key = ?", (key,))
        return str(rows[0]["value"]) if rows else None

    def set_meta(self, key: str, value: str) -> None:
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO store_meta (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    def upsert_collection(self, row: CollectionRow) -> None:
        self._upsert("collections", "collection_id", row)

    def list_collections(self) -> list[CollectionRow]:
        return [CollectionRow(**dict(r)) for r in self._query(
            "SELECT * FROM collections ORDER BY collection_id"
        )]

    def upsert_document(self, row: DocumentRow) -> None:
        self._upsert("documents", "doc_id", row)

    def get_document(self, doc_id: str) -> DocumentRow | None:
        rows = self._query("SELECT * FROM documents WHERE doc_id = ?", (doc_id,))
        return DocumentRow(**dict(rows[0])) if rows else None

    def list_documents(self, collection_id: str) -> list[DocumentRow]:
        return [DocumentRow(**dict(r)) for r in self._query(
            "SELECT * FROM documents WHERE collection_id = ? ORDER BY doc_id",
            (collection_id,),
        )]

    def upsert_page(self, row: PageRow) -> None:
        self._upsert("pages", "page_key", row)

    def list_pages_by_doc(self, doc_id: str) -> list[PageRow]:
        return [PageRow(**dict(r)) for r in self._query(
            "SELECT * FROM pages WHERE doc_id = ? ORDER BY page_idx",
            (doc_id,),
        )]

    def list_pages_by_collection(self, collection_id: str) -> list[PageRow]:
        return [PageRow(**dict(r)) for r in self._query(
            "SELECT * FROM pages WHERE collection_id = ? ORDER BY doc_id, page_idx",
            (collection_id,),
        )]

    def get_page(self, page_key: str) -> PageRow | None:
        rows = self._query("SELECT * FROM pages WHERE page_key = ?", (page_key,))
        return PageRow(**dict(rows[0])) if rows else None

    def delete_page(self, page_key: str) -> int:
        with self.transaction() as conn:
            return conn.execute("DELETE FROM pages WHERE page_key = ?", (page_key,)).rowcount

    def delete_document_row(self, doc_id: str) -> int:
        with self.transaction() as conn:
            return conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,)).rowcount

    def delete_doc_pages(self, doc_id: str) -> int:
        with self.transaction() as conn:
            return conn.execute("DELETE FROM pages WHERE doc_id = ?", (doc_id,)).rowcount

    def upsert_page_bge_keys(
        self,
        page_key: str,
        collection_id: str,
        doc_id: str,
        dtype: str,
        shape_json: str,
        data: bytes,
    ) -> None:
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO page_bge_keys (page_key, collection_id, doc_id, dtype, shape_json, data) "
                "VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(page_key) DO UPDATE SET "
                "collection_id = excluded.collection_id, "
                "doc_id = excluded.doc_id, "
                "dtype = excluded.dtype, "
                "shape_json = excluded.shape_json, "
                "data = excluded.data",
                (page_key, collection_id, doc_id, dtype, shape_json, data),
            )

    def list_bge_keys_by_collection(self, collection_id: str) -> dict[str, tuple[str, str, bytes]]:
        rows = self._query(
            "SELECT page_key, dtype, shape_json, data FROM page_bge_keys WHERE collection_id = ?",
            (collection_id,),
        )
        return {
            str(r["page_key"]): (str(r["dtype"]), str(r["shape_json"]), bytes(r["data"]))
            for r in rows
        }

    def delete_page_bge_keys(self, page_key: str) -> int:
        with self.transaction() as conn:
            return conn.execute("DELETE FROM page_bge_keys WHERE page_key = ?", (page_key,)).rowcount

    def delete_doc_bge_keys(self, doc_id: str) -> int:
        with self.transaction() as conn:
            return conn.execute("DELETE FROM page_bge_keys WHERE doc_id = ?", (doc_id,)).rowcount
