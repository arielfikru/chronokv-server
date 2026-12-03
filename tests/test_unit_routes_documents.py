from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from chronokv_server.api.errors import register_error_handlers
from chronokv_server.api.routes_documents import build_documents_router
from chronokv_server.ingest import DocumentManager
from chronokv_server.store import PersistentPageStore
from helpers_mock import make_mock_system


def _long_text(words: int = 400) -> str:
    return " ".join(f"clause{i}" for i in range(words))


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    sys_ckv, cfg, _tok = make_mock_system(page_size=64)
    store = PersistentPageStore(data_dir=tmp_path, model_id="mock-qwen3", cfg=cfg, pin_host_memory=False)
    app = FastAPI()
    register_error_handlers(app)
    app.include_router(build_documents_router(store, DocumentManager(system=sys_ckv, store=store, cfg=cfg)))
    with TestClient(app) as test_client:
        yield test_client
    store.close()


@pytest.fixture
def kb(client: TestClient) -> TestClient:
    assert client.post("/v1/collections", json={"collection_id": "kb", "name": "KB"}).status_code == 201
    return client


def _json_ingest(client: TestClient, doc_id: str = "a", content: str | None = None) -> dict[str, Any]:
    r = client.post(
        "/v1/collections/kb/documents",
        json={"doc_id": doc_id, "title": doc_id.upper(), "content": content or _long_text()},
    )
    assert r.status_code == 201, r.text
    return r.json()


def test_json_ingest_returns_patch_result(kb: TestClient) -> None:
    body = _json_ingest(kb)
    assert set(body) == {
        "doc_id",
        "collection_id",
        "pages_total",
        "pages_encoded",
        "pages_updated",
        "pages_reused",
        "pages_deleted",
        "elapsed_ms",
    }
    assert body["doc_id"] == "a"
    assert body["collection_id"] == "kb"
    assert body["pages_total"] >= 2
    assert body["pages_encoded"] == body["pages_total"]
    assert body["pages_deleted"] == 0


def test_json_ingest_without_doc_id_generates_one(kb: TestClient) -> None:
    r = kb.post("/v1/collections/kb/documents", json={"title": "T", "content": _long_text(50)})
    assert r.status_code == 201
    doc_id = r.json()["doc_id"]
    assert len(doc_id) == 32
    assert [d["doc_id"] for d in kb.get("/v1/collections/kb/documents").json()] == [doc_id]


def test_multipart_md_upload_uses_filename_and_title(kb: TestClient) -> None:
    r = kb.post(
        "/v1/collections/kb/documents",
        files={"file": ("notes.md", _long_text(120).encode(), "text/markdown")},
        data={"title": "Meeting notes"},
    )
    assert r.status_code == 201, r.text
    assert r.json()["doc_id"] == "notes.md"
    (doc,) = kb.get("/v1/collections/kb/documents").json()
    assert doc["title"] == "Meeting notes"


def test_multipart_extension_match_is_case_insensitive(kb: TestClient) -> None:
    r = kb.post("/v1/collections/kb/documents", files={"file": ("README.MD", b"hello world", "text/plain")})
    assert r.status_code == 201, r.text
    assert r.json()["doc_id"] == "README.MD"


def test_multipart_title_defaults_to_filename(kb: TestClient) -> None:
    kb.post("/v1/collections/kb/documents", files={"file": ("guide.txt", b"some text", "text/plain")})
    (doc,) = kb.get("/v1/collections/kb/documents").json()
    assert doc["title"] == "guide.txt"


def test_multipart_exe_is_415_and_stores_nothing(kb: TestClient) -> None:
    r = kb.post(
        "/v1/collections/kb/documents", files={"file": ("setup.exe", b"MZ\x90\x00", "application/octet-stream")}
    )
    assert r.status_code == 415
    assert ".exe" in r.json()["detail"]
    assert kb.get("/v1/collections/kb/documents").json() == []


def test_multipart_invalid_utf8_is_422(kb: TestClient) -> None:
    r = kb.post("/v1/collections/kb/documents", files={"file": ("bad.txt", b"\xff\xfe\xfd", "text/plain")})
    assert r.status_code == 422
    assert "bad.txt" in r.json()["detail"]


def test_multipart_malformed_pdf_is_422(kb: TestClient) -> None:
    r = kb.post("/v1/collections/kb/documents", files={"file": ("bad.pdf", b"not a pdf", "application/pdf")})
    assert r.status_code == 422
    assert "bad.pdf" in r.json()["detail"]


def test_multipart_without_file_field_is_422(kb: TestClient) -> None:
    r = kb.post("/v1/collections/kb/documents", data={"title": "no file"}, files={"other": ("x.md", b"x")})
    assert r.status_code == 422


def test_unsupported_content_type_is_415(kb: TestClient) -> None:
    r = kb.post("/v1/collections/kb/documents", content=b"plain", headers={"content-type": "text/plain"})
    assert r.status_code == 415


def test_invalid_json_body_is_422(kb: TestClient) -> None:
    r = kb.post("/v1/collections/kb/documents", content=b"{", headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_json_missing_title_is_422(kb: TestClient) -> None:
    r = kb.post("/v1/collections/kb/documents", json={"content": "x"})
    assert r.status_code == 422


def test_duplicate_collection_is_409(client: TestClient) -> None:
    assert client.post("/v1/collections", json={"collection_id": "kb"}).status_code == 201
    r = client.post("/v1/collections", json={"collection_id": "kb"})
    assert r.status_code == 409
    assert r.json() == {"detail": "collection 'kb' already exists"}


def test_collection_id_with_slash_is_422(client: TestClient) -> None:
    assert client.post("/v1/collections", json={"collection_id": "a/b"}).status_code == 422


def test_duplicate_doc_in_same_collection_is_409(kb: TestClient) -> None:
    _json_ingest(kb, "a")
    r = kb.post("/v1/collections/kb/documents", json={"doc_id": "a", "title": "A", "content": "other"})
    assert r.status_code == 409
    assert r.json() == {"detail": "document 'a' already exists in collection 'kb'"}


def test_duplicate_doc_id_in_other_collection_is_409(kb: TestClient) -> None:
    assert kb.post("/v1/collections", json={"collection_id": "other"}).status_code == 201
    _json_ingest(kb, "shared")
    r = kb.post("/v1/collections/other/documents", json={"doc_id": "shared", "title": "S", "content": "x"})
    assert r.status_code == 409
    assert r.json() == {"detail": "document 'shared' already exists in collection 'kb'"}


def test_post_document_to_unknown_collection_is_404(client: TestClient) -> None:
    r = client.post("/v1/collections/missing/documents", json={"doc_id": "a", "title": "A", "content": "x"})
    assert r.status_code == 404
    assert r.json() == {"detail": "collection 'missing' does not exist"}


def test_list_documents_reports_page_counts_and_updated_at(kb: TestClient) -> None:
    ingest = _json_ingest(kb, "a")
    _json_ingest(kb, "b", content="short")
    docs = {d["doc_id"]: d for d in kb.get("/v1/collections/kb/documents").json()}
    assert docs["a"]["page_count"] == ingest["pages_total"]
    assert docs["a"]["kv_bytes"] > 0
    assert isinstance(docs["a"]["updated_at"], float)
    assert docs["a"]["title"] == "A"
    assert docs["b"]["page_count"] == 1


def test_list_documents_unknown_collection_is_404(client: TestClient) -> None:
    r = client.get("/v1/collections/missing/documents")
    assert r.status_code == 404
    assert r.json() == {"detail": "collection 'missing' does not exist"}


def test_list_collections_reports_counts(kb: TestClient) -> None:
    _json_ingest(kb, "a")
    (col,) = [c for c in kb.get("/v1/collections").json() if c["collection_id"] == "kb"]
    assert col["name"] == "KB"
    assert col["doc_count"] == 1
    assert col["page_count"] >= 2


def test_put_unchanged_content_reuses_every_page(kb: TestClient) -> None:
    content = _long_text()
    total = _json_ingest(kb, "a", content=content)["pages_total"]
    r = kb.put("/v1/collections/kb/documents/a", json={"content": content})
    assert r.status_code == 200, r.text
    patch = r.json()
    assert patch["pages_encoded"] == 0
    assert patch["pages_reused"] == total


def test_put_changed_tail_updates_one_page(kb: TestClient) -> None:
    content = _long_text()
    total = _json_ingest(kb, "a", content=content)["pages_total"]
    patch = kb.put("/v1/collections/kb/documents/a", json={"content": content + " extra"}).json()
    assert patch["pages_updated"] == 1
    assert patch["pages_reused"] == total - 1


def test_put_unknown_collection_and_document_are_404(kb: TestClient) -> None:
    r = kb.put("/v1/collections/missing/documents/a", json={"content": "x"})
    assert r.status_code == 404
    assert r.json() == {"detail": "collection 'missing' does not exist"}
    r = kb.put("/v1/collections/kb/documents/nope", json={"content": "x"})
    assert r.status_code == 404
    assert r.json() == {"detail": "document 'nope' not found in collection 'kb'"}


def test_delete_returns_pages_deleted_and_removes_ckv_files(kb: TestClient, tmp_path: Path) -> None:
    total = _json_ingest(kb, "a")["pages_total"]
    assert len(list(tmp_path.rglob("*.ckv"))) == total
    r = kb.delete("/v1/collections/kb/documents/a")
    assert r.status_code == 200
    assert r.json() == {"doc_id": "a", "pages_deleted": total}
    assert kb.get("/v1/collections/kb/documents").json() == []
    assert list(tmp_path.rglob("*.ckv")) == []


def test_delete_unknown_collection_and_document_are_404(kb: TestClient) -> None:
    r = kb.delete("/v1/collections/missing/documents/a")
    assert r.status_code == 404
    assert r.json() == {"detail": "collection 'missing' does not exist"}
    r = kb.delete("/v1/collections/kb/documents/nope")
    assert r.status_code == 404
    assert r.json() == {"detail": "document 'nope' not found in collection 'kb'"}
