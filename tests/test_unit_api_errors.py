from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from helpers_mock import make_error_test_app


@pytest.fixture
def client() -> TestClient:
    return TestClient(make_error_test_app({"docs": {"a.md"}}))


def test_get_documents_unknown_collection_is_404(client: TestClient) -> None:
    r = client.get("/v1/collections/missing/documents")
    assert r.status_code == 404
    assert r.json() == {"detail": "collection 'missing' does not exist"}


def test_put_document_unknown_collection_is_404(client: TestClient) -> None:
    r = client.put("/v1/collections/missing/documents/a.md", json={"content": "x"})
    assert r.status_code == 404
    assert "missing" in r.json()["detail"]


def test_delete_document_unknown_collection_is_404(client: TestClient) -> None:
    r = client.delete("/v1/collections/missing/documents/a.md")
    assert r.status_code == 404
    assert r.json()["detail"].startswith("collection 'missing'")


def test_put_unknown_document_is_404(client: TestClient) -> None:
    r = client.put("/v1/collections/docs/documents/nope.md", json={"content": "x"})
    assert r.status_code == 404
    assert r.json() == {"detail": "document 'nope.md' not found in collection 'docs'"}


def test_delete_unknown_document_is_404(client: TestClient) -> None:
    r = client.delete("/v1/collections/docs/documents/nope.md")
    assert r.status_code == 404
    assert r.json() == {"detail": "document 'nope.md' not found in collection 'docs'"}


def test_existing_resources_are_not_404(client: TestClient) -> None:
    assert client.get("/v1/collections/docs/documents").status_code == 200
    assert client.put("/v1/collections/docs/documents/a.md", json={"content": "x"}).status_code == 200
    assert client.delete("/v1/collections/docs/documents/a.md").status_code == 200


def test_duplicate_collection_is_409() -> None:
    client = TestClient(make_error_test_app())
    assert client.post("/v1/collections", json={"collection_id": "docs"}).status_code == 201
    r = client.post("/v1/collections", json={"collection_id": "docs"})
    assert r.status_code == 409
    assert r.json() == {"detail": "collection 'docs' already exists"}


def test_duplicate_doc_id_is_409() -> None:
    client = TestClient(make_error_test_app({"docs": set()}))
    body = {"doc_id": "a.md", "title": "A", "content": "x"}
    assert client.post("/v1/collections/docs/documents", json=body).status_code == 201
    r = client.post("/v1/collections/docs/documents", json=body)
    assert r.status_code == 409
    assert r.json() == {"detail": "document 'a.md' already exists in collection 'docs'"}


def test_duplicate_doc_id_without_doc_id_field_uses_title() -> None:
    client = TestClient(make_error_test_app({"docs": set()}))
    body = {"title": "notes", "content": "x"}
    assert client.post("/v1/collections/docs/documents", json=body).status_code == 201
    assert client.post("/v1/collections/docs/documents", json=body).status_code == 409


def test_post_document_unknown_collection_is_404() -> None:
    client = TestClient(make_error_test_app())
    r = client.post("/v1/collections/nope/documents", json={"title": "t", "content": "x"})
    assert r.status_code == 404


def test_rejected_duplicate_does_not_remove_original() -> None:
    client = TestClient(make_error_test_app({"docs": set()}))
    body = {"doc_id": "a.md", "title": "A", "content": "x"}
    client.post("/v1/collections/docs/documents", json=body)
    client.post("/v1/collections/docs/documents", json=body)
    assert client.get("/v1/collections/docs/documents").json() == {"doc_ids": ["a.md"]}
