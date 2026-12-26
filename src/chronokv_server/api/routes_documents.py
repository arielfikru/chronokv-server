"""Collection and document routes: CRUD, JSON ingest, and multipart upload for .txt, .md and .pdf."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
import os
import threading
from typing import Any
import uuid

from fastapi import APIRouter, HTTPException, Request
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from chronokv_server.api.errors import DuplicateError
from chronokv_server.api.schemas import CollectionCreate, DocumentIn, DocumentUpdate
from chronokv_server.contracts import (
    CollectionNotFoundError,
    DocumentManagerProtocol,
    PageMeta,
    PersistentPageStoreProtocol,
)
from chronokv_server.ingest.chunking import load_pdf, load_text

_TEXT_SUFFIXES = frozenset({".txt", ".md"})


def build_documents_router(
    store: PersistentPageStoreProtocol,
    doc_manager: DocumentManagerProtocol,
) -> APIRouter:
    router = APIRouter()
    # Serializes writes: the duplicate check and the ingest must not interleave, and two
    # diff-patches on one document must not race on its page rows.
    write_lock = threading.Lock()

    @router.post("/v1/collections", status_code=201)
    def create_collection(body: CollectionCreate) -> dict[str, str]:
        _check_id(body.collection_id, "collection_id")
        with write_lock:
            if _find_collection(store, body.collection_id) is not None:
                raise DuplicateError(f"collection {body.collection_id!r} already exists")
            store.ensure_collection(body.collection_id, body.name)
        return {"collection_id": body.collection_id, "name": body.name}

    @router.get("/v1/collections")
    def list_collections() -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for collection in store.list_collections():
            col_id = collection["collection_id"]
            out.append(
                {
                    **collection,
                    "doc_count": len(store.list_documents(col_id)),
                    "page_count": len(store.list_collection_pages(col_id)),
                }
            )
        return out

    @router.get("/v1/collections/{col}/documents")
    def list_documents(col: str) -> list[dict[str, Any]]:
        _require_collection(store, col)
        pages_by_doc: dict[str, list[PageMeta]] = defaultdict(list)
        for page in store.list_collection_pages(col):
            pages_by_doc[page.doc_id].append(page)
        out: list[dict[str, Any]] = []
        for doc in store.list_documents(col):
            pages = pages_by_doc[doc["doc_id"]]
            out.append(
                {
                    "doc_id": doc["doc_id"],
                    "title": doc["title"],
                    "source_uri": doc["source_uri"],
                    "metadata": doc["metadata"],
                    "updated_at": doc["updated_at"],
                    "page_count": len(pages),
                    "kv_bytes": sum(p.nbytes_kv_packed for p in pages),
                }
            )
        return out

    @router.post("/v1/collections/{col}/documents", status_code=201)
    async def ingest_document(col: str, request: Request) -> dict[str, Any]:
        content_type = request.headers.get("content-type", "")
        if content_type.startswith("multipart/form-data"):
            form = await request.form()
            upload = form.get("file")
            if not isinstance(upload, UploadFile):
                raise HTTPException(status_code=422, detail="multipart field 'file' is required")
            filename = upload.filename or ""
            text = _extract_text(filename, await upload.read())
            doc_id = _form_str(form.get("doc_id")) or os.path.basename(filename)
            title = _form_str(form.get("title")) or filename
            args = (col, doc_id, title, text, filename, None)
        elif content_type.startswith("application/json"):
            try:
                body = DocumentIn.model_validate_json(await request.body())
            except ValidationError as exc:
                raise HTTPException(
                    status_code=422,
                    detail=exc.errors(include_url=False, include_context=False, include_input=False),
                )
            args = (col, body.doc_id or uuid.uuid4().hex, body.title, body.content, "", body.metadata)
        else:
            raise HTTPException(
                status_code=415,
                detail="Content-Type must be application/json or multipart/form-data",
            )
        return await run_in_threadpool(_ingest, *args)

    def _ingest(
        col: str,
        doc_id: str,
        title: str,
        text: str,
        source_uri: str,
        metadata: dict[str, Any] | None,
    ) -> dict[str, Any]:
        _check_id(doc_id, "doc_id")
        with write_lock:
            _require_collection(store, col)
            _require_free_doc_id(store, doc_id)
            result = doc_manager.ingest_document(
                col,
                doc_id,
                title,
                text,
                source_uri=source_uri,
                metadata=metadata,
            )
        return asdict(result)

    @router.put("/v1/collections/{col}/documents/{doc_id}")
    def update_document(col: str, doc_id: str, body: DocumentUpdate) -> dict[str, Any]:
        with write_lock:
            _require_collection(store, col)
            result = doc_manager.update_document(
                col,
                doc_id,
                body.content,
                title=body.title,
                metadata=body.metadata,
            )
        return asdict(result)

    @router.delete("/v1/collections/{col}/documents/{doc_id}")
    def delete_document(col: str, doc_id: str) -> dict[str, Any]:
        with write_lock:
            _require_collection(store, col)
            pages_deleted = doc_manager.delete_document(col, doc_id)
        return {"doc_id": doc_id, "pages_deleted": pages_deleted}

    return router


def _pdf_read_error_types() -> tuple[type[Exception], ...]:
    try:
        from pypdf.errors import PdfReadError
    except ModuleNotFoundError:
        return ()
    return (PdfReadError,)


def _extract_text(filename: str, data: bytes) -> str:
    suffix = os.path.splitext(filename)[1].lower()
    try:
        if suffix == ".pdf":
            return load_pdf(data)
        if suffix in _TEXT_SUFFIXES:
            return load_text(data, filename)
    except RuntimeError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except (ValueError, *_pdf_read_error_types()) as exc:
        raise HTTPException(status_code=422, detail=f"could not read {filename!r}: {exc}") from exc
    raise HTTPException(
        status_code=415,
        detail=f"unsupported file type {suffix!r}; expected .txt, .md or .pdf",
    )


def _form_str(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _check_id(value: str, field: str) -> None:
    # A "/" would make the id unreachable through the {col} and {doc_id} path parameters.
    if not value or "/" in value:
        raise HTTPException(status_code=422, detail=f"{field} must be non-empty and must not contain '/'")


def _find_collection(store: PersistentPageStoreProtocol, collection_id: str) -> dict[str, Any] | None:
    return next((c for c in store.list_collections() if c["collection_id"] == collection_id), None)


def _require_collection(store: PersistentPageStoreProtocol, collection_id: str) -> None:
    if _find_collection(store, collection_id) is None:
        raise CollectionNotFoundError(f"collection {collection_id!r} does not exist")


def _require_free_doc_id(store: PersistentPageStoreProtocol, doc_id: str) -> None:
    # doc_id is a global primary key, but get_document only looks inside one collection.
    # Checking every collection turns a cross-collection clash into 409 instead of a 500.
    for collection in store.list_collections():
        col_id = collection["collection_id"]
        if store.get_document(col_id, doc_id) is not None:
            raise DuplicateError(f"document {doc_id!r} already exists in collection {col_id!r}")
