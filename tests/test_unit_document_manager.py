from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from chronokv_server.contracts import DocumentNotFoundError
from chronokv_server.ingest import DocumentManager
from chronokv_server.store import PersistentPageStore
from helpers_mock import make_mock_system


def _doc(sections: int, words: int = 40) -> str:
    return "\n\n".join(
        f"Section {i}: Entity_{i} quota is {100 + i}. " + " ".join(f"clause_{i}_{j}" for j in range(words))
        for i in range(sections)
    )


@pytest.fixture
def env(tmp_path: Path) -> Iterator[tuple[DocumentManager, PersistentPageStore, Any]]:
    sys_ckv, cfg, _tok = make_mock_system(page_size=64)
    store = PersistentPageStore(data_dir=tmp_path, model_id="mock-qwen3", cfg=cfg, pin_host_memory=False)
    store.ensure_collection("kb")
    yield DocumentManager(system=sys_ckv, store=store, cfg=cfg), store, sys_ckv
    store.close()


def _ckv_files(tmp_path: Path) -> list[Path]:
    return sorted(tmp_path.rglob("*.ckv"))


def test_append_encodes_only_new_and_boundary_pages(env: Any, tmp_path: Path) -> None:
    mgr, store, _sys = env
    first = mgr.ingest_document("kb", "d", "Doc", _doc(2))
    grown = mgr.update_document("kb", "d", _doc(6))

    assert grown.pages_total > first.pages_total
    assert grown.pages_deleted == 0
    assert grown.pages_encoded == grown.pages_total - grown.pages_reused
    assert grown.pages_reused >= first.pages_total - 1
    assert len(store.list_document_pages("kb", "d")) == grown.pages_total
    assert len(_ckv_files(tmp_path)) == grown.pages_total


def test_truncate_removes_pages_from_store_and_disk(env: Any, tmp_path: Path) -> None:
    mgr, store, _sys = env
    first = mgr.ingest_document("kb", "d", "Doc", _doc(6))
    shorter = mgr.update_document("kb", "d", _doc(2))

    assert shorter.pages_deleted == first.pages_total - shorter.pages_total
    remaining = store.list_document_pages("kb", "d")
    assert sorted(p.page_idx for p in remaining) == list(range(shorter.pages_total))
    assert len(_ckv_files(tmp_path)) == shorter.pages_total


def test_title_only_update_encodes_zero_pages(env: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    mgr, store, sys_ckv = env
    first = mgr.ingest_document("kb", "d", "Old title", _doc(3))
    versions_before = {p.page_idx: p.version_id for p in store.list_document_pages("kb", "d")}

    encode_calls = 0
    orig_encode = sys_ckv.encode_page_record

    def _spy(*args: Any, **kwargs: Any) -> Any:
        nonlocal encode_calls
        encode_calls += 1
        return orig_encode(*args, **kwargs)

    monkeypatch.setattr(sys_ckv, "encode_page_record", _spy)
    res = mgr.update_document("kb", "d", _doc(3), title="New title")

    assert encode_calls == 0
    assert res.pages_encoded == 0
    assert res.pages_updated == 0
    assert res.pages_reused == first.pages_total
    assert res.pages_deleted == 0
    assert {p.page_idx: p.version_id for p in store.list_document_pages("kb", "d")} == versions_before
    doc = store.get_document("kb", "d")
    assert doc is not None and doc["title"] == "New title"


def test_update_missing_document_raises(env: Any) -> None:
    mgr, _store, _sys = env
    with pytest.raises(DocumentNotFoundError):
        mgr.update_document("kb", "ghost", "text")


def test_delete_returns_page_count_then_document_is_gone(env: Any, tmp_path: Path) -> None:
    mgr, store, _sys = env
    res = mgr.ingest_document("kb", "d", "Doc", _doc(4))

    assert mgr.delete_document("kb", "d") == res.pages_total
    assert store.list_document_pages("kb", "d") == []
    assert _ckv_files(tmp_path) == []
    with pytest.raises(DocumentNotFoundError):
        mgr.delete_document("kb", "d")


def test_empty_content_creates_document_with_zero_pages(env: Any) -> None:
    mgr, store, _sys = env
    res = mgr.ingest_document("kb", "empty", "Empty", "   ")

    assert res.pages_total == 0
    assert res.pages_encoded == 0
    assert store.get_document("kb", "empty") is not None
