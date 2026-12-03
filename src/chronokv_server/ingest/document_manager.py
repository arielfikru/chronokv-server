"""Document ingest, O(1) page-diffing update, and delete over the 4K2V page store."""

from __future__ import annotations

import time
from typing import Any

from chronokv import ChronoBook, ChronoKVConfig, ChronoKVSystem, PageRecord, encode_text

from chronokv_server.contracts import DocumentNotFoundError, DocumentPatchResult, PageMeta, PersistentPageStoreProtocol
from chronokv_server.ingest.chunking import chunk_token_ids, content_hash
from chronokv_server.store.page_store import ckv_relpath_for

_PREVIEW_CHARS = 200


class DocumentManager:
    """Chunks documents into 256-token pages and keeps each page's encoding in sync with its content.

    A page is re-encoded only when its content hash changes. Unchanged pages keep their
    version_id and layer_blobs. Deleting a document removes its pages from RAM, SQLite and disk.
    """

    def __init__(self, system: ChronoKVSystem, store: PersistentPageStoreProtocol, cfg: ChronoKVConfig) -> None:
        self._system = system
        self._store = store
        self._cfg = cfg

    def ingest_document(
        self,
        collection_id: str,
        doc_id: str,
        title: str,
        content: str,
        *,
        source_uri: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> DocumentPatchResult:
        return self._sync(
            collection_id,
            doc_id,
            content,
            title=title,
            source_uri=source_uri,
            metadata=metadata,
        )

    def update_document(
        self,
        collection_id: str,
        doc_id: str,
        content: str,
        *,
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> DocumentPatchResult:
        existing = self._store.get_document(collection_id, doc_id)
        if existing is None:
            raise DocumentNotFoundError(f"document {doc_id!r} not found in collection {collection_id!r}")
        return self._sync(
            collection_id,
            doc_id,
            content,
            title=existing["title"] if title is None else title,
            source_uri=existing["source_uri"],
            metadata=existing["metadata"] if metadata is None else metadata,
        )

    def delete_document(self, collection_id: str, doc_id: str) -> int:
        """Return the number of pages removed. Raises DocumentNotFoundError when the document is absent."""
        return self._store.delete_document(collection_id, doc_id)

    def _sync(
        self,
        collection_id: str,
        doc_id: str,
        content: str,
        *,
        title: str,
        source_uri: str,
        metadata: dict[str, Any] | None,
    ) -> DocumentPatchResult:
        started = time.perf_counter()
        tokenizer = self._system.tokenizer
        new_ids = chunk_token_ids(encode_text(content, tokenizer), tokenizer, self._cfg.page_size)

        self._store.upsert_document(collection_id, doc_id, title, source_uri=source_uri, metadata=metadata)
        old_pages = sorted(self._store.list_document_pages(collection_id, doc_id), key=lambda p: p.page_idx)

        encoded = updated = reused = deleted = 0
        for page_idx, ids in enumerate(new_ids):
            digest = content_hash(ids)
            if page_idx < len(old_pages):
                old = old_pages[page_idx]
                if old.content_hash == digest:
                    reused += 1
                    continue
                self._replace_page(collection_id, doc_id, page_idx, digest, ids, old.page_key)
                updated += 1
            else:
                self._append_page(collection_id, doc_id, page_idx, digest, ids)
            encoded += 1

        for stale in old_pages[len(new_ids) :]:
            self._store.delete_page(stale.page_key)
            deleted += 1

        return DocumentPatchResult(
            doc_id=doc_id,
            collection_id=collection_id,
            pages_total=len(new_ids),
            pages_encoded=encoded,
            pages_updated=updated,
            pages_reused=reused,
            pages_deleted=deleted,
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )

    def _append_page(
        self,
        collection_id: str,
        doc_id: str,
        page_idx: int,
        digest: str,
        ids: list[int],
    ) -> None:
        record, _ = self._system.encode_page_record(ids, page_id=page_idx, version_id=0)
        self._save(collection_id, doc_id, page_idx, digest, ids, record)

    def _replace_page(
        self,
        collection_id: str,
        doc_id: str,
        page_idx: int,
        digest: str,
        ids: list[int],
        old_page_key: str,
    ) -> None:
        # update_page is the core's single-page diff: it encodes once, bumps version_id,
        # and sets mutated_span_ranges. Calling encode_page_record directly would skip both.
        book = ChronoBook(pages=[self._store.load_page_record(old_page_key)])
        self._system.update_page(book, 0, ids)
        record: PageRecord = book.pages[0]
        self._save(collection_id, doc_id, page_idx, digest, ids, record)

    def _save(
        self,
        collection_id: str,
        doc_id: str,
        page_idx: int,
        digest: str,
        ids: list[int],
        record: PageRecord,
    ) -> None:
        meta = PageMeta(
            page_key=f"{doc_id}:{page_idx}",
            collection_id=collection_id,
            doc_id=doc_id,
            page_idx=page_idx,
            internal_page_id=page_idx,
            content_hash=digest,
            text_preview=self._system.tokenizer.decode(ids, skip_special_tokens=True)[:_PREVIEW_CHARS],
            valid_len=record.valid_len,
            version_id=record.version_id,
            ckv_relpath=ckv_relpath_for(collection_id, doc_id, page_idx),
            nbytes_kv_packed=int(record.packed_kv.nbytes_kv_packed),
            updated_at=time.time(),
        )
        self._store.save_page(meta, record)
