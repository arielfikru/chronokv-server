from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, cast

import pytest

from chronokv_server.store.metadata_db import CollectionRow, DocumentRow, MetadataDB, PageRow


def _page(doc_id: str, page_idx: int, collection_id: str = "c1", **overrides: Any) -> PageRow:
    fields: dict[str, Any] = {
        "page_key": f"{doc_id}:{page_idx}",
        "collection_id": collection_id,
        "doc_id": doc_id,
        "page_idx": page_idx,
        "internal_page_id": page_idx,
        "content_hash": "hash",
        "text_preview": None,
        "valid_len": 256,
        "version_id": 1,
        "ckv_relpath": f"blobs/{collection_id}/{doc_id}_{page_idx}.ckv",
        "nbytes_kv_packed": 1024,
        "updated_at": 1.0,
    }
    fields.update(overrides)
    return PageRow(**fields)


def _doc(doc_id: str, collection_id: str = "c1", title: str = "t") -> DocumentRow:
    return DocumentRow(
        doc_id=doc_id,
        collection_id=collection_id,
        title=title,
        source_uri=None,
        metadata_json="{}",
        updated_at=1.0,
    )


@pytest.fixture
def db(tmp_path: Path) -> MetadataDB:
    handle = MetadataDB(tmp_path / "metadata.sqlite3")
    yield handle
    handle.close()


def test_schema_is_created_idempotently_and_meta_survives_reopen(tmp_path: Path) -> None:
    path = tmp_path / "metadata.sqlite3"
    first = MetadataDB(path)
    first.set_meta("model_id", "model-a")
    first.close()

    second = MetadataDB(path)
    assert second.get_meta("model_id") == "model-a"
    second.close()

    conn = sqlite3.connect(path)
    try:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    finally:
        conn.close()
    assert {"store_meta", "collections", "documents", "pages"} <= tables


def test_meta_missing_key_is_none_and_set_overwrites(db: MetadataDB) -> None:
    assert db.get_meta("config_hash") is None
    db.set_meta("config_hash", "aaa")
    db.set_meta("config_hash", "bbb")
    assert db.get_meta("config_hash") == "bbb"


def test_pages_are_listed_in_page_idx_order_for_one_document(db: MetadataDB) -> None:
    for idx in (2, 0, 1):
        db.upsert_page(_page("doc-a", idx))
    db.upsert_page(_page("doc-b", 0))

    listed = db.list_pages_by_doc("doc-a")
    assert [p.page_idx for p in listed] == [0, 1, 2]
    assert {p.doc_id for p in listed} == {"doc-a"}


def test_list_pages_by_collection_groups_by_doc_then_page_idx(db: MetadataDB) -> None:
    db.upsert_page(_page("doc-b", 0))
    db.upsert_page(_page("doc-a", 1))
    db.upsert_page(_page("doc-a", 0))
    db.upsert_page(_page("doc-x", 0, collection_id="other"))

    listed = db.list_pages_by_collection("c1")
    assert [(p.doc_id, p.page_idx) for p in listed] == [("doc-a", 0), ("doc-a", 1), ("doc-b", 0)]


def test_upsert_page_replaces_existing_row(db: MetadataDB) -> None:
    db.upsert_page(_page("doc-a", 0, version_id=1))
    db.upsert_page(_page("doc-a", 0, version_id=2))

    listed = db.list_pages_by_doc("doc-a")
    assert len(listed) == 1
    assert listed[0].version_id == 2


def test_delete_page_returns_row_count(db: MetadataDB) -> None:
    db.upsert_page(_page("doc-a", 0))
    assert db.delete_page("doc-a:0") == 1
    assert db.delete_page("doc-a:0") == 0
    assert db.list_pages_by_doc("doc-a") == []


def test_delete_doc_pages_removes_only_that_document(db: MetadataDB) -> None:
    for idx in range(3):
        db.upsert_page(_page("doc-a", idx))
    db.upsert_page(_page("doc-b", 0))

    assert db.delete_doc_pages("doc-a") == 3
    assert db.list_pages_by_doc("doc-a") == []
    assert len(db.list_pages_by_doc("doc-b")) == 1
    assert db.delete_doc_pages("doc-a") == 0


def test_document_upsert_updates_in_place_and_filters_by_collection(db: MetadataDB) -> None:
    db.upsert_document(_doc("doc-a", title="first"))
    db.upsert_document(_doc("doc-a", title="second"))
    db.upsert_document(_doc("doc-b", collection_id="other"))

    doc = db.get_document("doc-a")
    assert doc is not None and doc.title == "second"
    assert db.get_document("missing") is None
    assert [d.doc_id for d in db.list_documents("c1")] == ["doc-a"]


def test_collection_upsert_and_list_are_sorted(db: MetadataDB) -> None:
    db.upsert_collection(CollectionRow("b", "Beta", 2.0))
    db.upsert_collection(CollectionRow("a", "Alpha", 1.0))
    db.upsert_collection(CollectionRow("b", "Beta renamed", 2.0))

    assert [(c.collection_id, c.name) for c in db.list_collections()] == [
        ("a", "Alpha"),
        ("b", "Beta renamed"),
    ]


def test_db_error_inside_batch_rolls_back_every_write(db: MetadataDB) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        with db.transaction():
            db.set_meta("first", "1")
            db.upsert_document(_doc("doc-a"))
            db.upsert_page(_page("doc-a", 0))
            db.set_meta("second", cast(str, None))

    assert db.get_meta("first") is None
    assert db.get_document("doc-a") is None
    assert db.list_pages_by_doc("doc-a") == []


def test_python_error_inside_batch_rolls_back_every_write(db: MetadataDB) -> None:
    with pytest.raises(RuntimeError, match="stop"):
        with db.transaction():
            db.upsert_collection(CollectionRow("c1", "name", 1.0))
            raise RuntimeError("stop")

    assert db.list_collections() == []


def test_nested_transaction_joins_outer_and_rolls_back_together(db: MetadataDB) -> None:
    with pytest.raises(RuntimeError):
        with db.transaction():
            with db.transaction():
                db.upsert_page(_page("doc-a", 0))
            raise RuntimeError("outer failed")

    assert db.list_pages_by_doc("doc-a") == []


def test_successful_batch_commits_all_writes(db: MetadataDB) -> None:
    with db.transaction():
        db.upsert_document(_doc("doc-a"))
        db.upsert_page(_page("doc-a", 0))
        db.upsert_page(_page("doc-a", 1))

    assert db.get_document("doc-a") is not None
    assert len(db.list_pages_by_doc("doc-a")) == 2


def test_concurrent_writers_on_shared_connection_persist_every_row(db: MetadataDB) -> None:
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda idx: db.upsert_page(_page("doc-a", idx)), range(64)))

    assert [p.page_idx for p in db.list_pages_by_doc("doc-a")] == list(range(64))
