from __future__ import annotations

import dataclasses
import sqlite3
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from chronokv import ChronoKVConfig, PageRecord

from chronokv_server.contracts import (
    CollectionNotFoundError,
    DocumentNotFoundError,
    ModelMismatchError,
    PageMeta,
    compute_config_hash,
)
from chronokv_server.store import PersistentPageStore, ckv_relpath_for
from chronokv_server.store import page_store as page_store_module
from chronokv_server.store.metadata_db import MetadataDB
from helpers_mock import make_mock_system, make_page_record

TEXT = "Travel reimbursement cap is 2500 USD per quarter for senior staff. " * 3
MODEL = "mock-qwen3-1.7b"
MockSystem = tuple[Any, ChronoKVConfig, Any]


@pytest.fixture(scope="module")
def mock() -> MockSystem:
    return make_mock_system(page_size=64)


@pytest.fixture(scope="module")
def record(mock: MockSystem) -> PageRecord:
    sys_ckv, _cfg, tok = mock
    return make_page_record(sys_ckv, tok, TEXT, page_id=0, version_id=5)


def _meta(record: PageRecord, *, doc_id: str = "doc-1", page_idx: int = 0, relpath: str | None = None) -> PageMeta:
    return PageMeta(
        page_key=f"sop:{doc_id}:{page_idx}",
        collection_id="sop",
        doc_id=doc_id,
        page_idx=page_idx,
        internal_page_id=page_idx,
        content_hash="abc123",
        text_preview="Travel reimbursement cap",
        valid_len=record.packed_kv.valid_len,
        version_id=record.version_id,
        ckv_relpath=relpath or ckv_relpath_for("sop", doc_id, page_idx),
        nbytes_kv_packed=record.packed_kv.nbytes_kv_packed,
        updated_at=time.time(),
    )


def _open(
    tmp_path: Path, cfg: ChronoKVConfig, *, model_id: str = MODEL, max_ram_bytes: int | None = None
) -> PersistentPageStore:
    kwargs: dict[str, Any] = {"pin_host_memory": False}
    if max_ram_bytes is not None:
        kwargs["max_ram_bytes"] = max_ram_bytes
    return PersistentPageStore(data_dir=tmp_path, model_id=model_id, cfg=cfg, **kwargs)


@pytest.fixture
def store(tmp_path: Path, mock: MockSystem) -> Iterator[PersistentPageStore]:
    _sys, cfg, _tok = mock
    s = _open(tmp_path, cfg)
    s.ensure_collection("sop", "SOP Docs")
    s.upsert_document("sop", "doc-1", "Travel Policy", metadata={"lang": "en"})
    yield s
    s.close()


def _stored_meta(data_dir: Path) -> dict[str, str]:
    with sqlite3.connect(data_dir / "metadata.sqlite3") as conn:
        return dict(conn.execute("SELECT key, value FROM store_meta").fetchall())


def test_first_open_writes_lock_fields(tmp_path: Path, mock: MockSystem) -> None:
    _sys, cfg, _tok = mock
    _open(tmp_path, cfg).close()
    stored = _stored_meta(tmp_path)
    assert stored == {
        "model_id": MODEL,
        "config_hash": compute_config_hash(cfg),
        "schema_version": page_store_module.SCHEMA_VERSION,
        "prompt_family": cfg.prompt_family,
    }


def test_reopen_same_model_succeeds(tmp_path: Path, mock: MockSystem) -> None:
    _sys, cfg, _tok = mock
    _open(tmp_path, cfg).close()
    _open(tmp_path, cfg).close()


def test_reopen_with_different_model_id_raises_and_closes_db(
    tmp_path: Path, mock: MockSystem, monkeypatch: pytest.MonkeyPatch
) -> None:
    _sys, cfg, _tok = mock
    _open(tmp_path, cfg).close()
    closed: list[bool] = []
    original_close = MetadataDB.close

    def tracking_close(self: MetadataDB) -> None:
        closed.append(True)
        original_close(self)

    monkeypatch.setattr(MetadataDB, "close", tracking_close)
    with pytest.raises(ModelMismatchError, match="model_id"):
        _open(tmp_path, cfg, model_id="meta-llama/Llama-3.1-8B-Instruct")
    assert closed == [True]


def test_reopen_with_different_page_size_raises(tmp_path: Path, mock: MockSystem) -> None:
    _sys, cfg, _tok = mock
    _open(tmp_path, cfg).close()
    other = ChronoKVConfig(page_size=128, k_bits=4, v_bits=2, g_k=128, g_v=16, prompt_family=cfg.prompt_family)
    with pytest.raises(ModelMismatchError, match="config_hash"):
        _open(tmp_path, other)


def test_reopen_with_different_prompt_family_raises(tmp_path: Path, mock: MockSystem) -> None:
    _sys, cfg, _tok = mock
    _open(tmp_path, cfg).close()
    _sys2, llama_cfg, _tok2 = make_mock_system(page_size=64, prompt_family="llama-3.1-instruct")
    with pytest.raises(ModelMismatchError, match="prompt_family"):
        _open(tmp_path, llama_cfg)


def test_save_load_roundtrip_after_evict(store: PersistentPageStore, record: PageRecord, tmp_path: Path) -> None:
    meta = _meta(record)
    store.save_page(meta, record)
    assert store.ram_cache_bytes() > 0

    store.evict_ram_cache()
    assert store.ram_cache_bytes() == 0

    loaded = store.load_page_record(meta.page_key)
    assert loaded.packed_kv.layer_blobs is not None
    assert torch.equal(loaded.packed_kv.layer_blobs, record.packed_kv.layer_blobs)
    assert torch.equal(loaded.bge_keys, record.bge_keys)
    assert loaded.packed_kv.token_ids == record.packed_kv.token_ids
    assert loaded.version_id == record.version_id
    assert loaded.packed_kv.k_scale.data_ptr() == loaded.packed_kv.layer_blobs.data_ptr()

    ckv_files = list(tmp_path.rglob("*.ckv"))
    assert len(ckv_files) == 1
    assert ckv_files[0].stat().st_size <= record.packed_kv.layer_blobs.nbytes + record.bge_keys.nbytes + 16384
    assert store.ram_cache_bytes() > 0


def test_load_survives_reopen(tmp_path: Path, mock: MockSystem, record: PageRecord) -> None:
    _sys, cfg, _tok = mock
    s1 = _open(tmp_path, cfg)
    s1.ensure_collection("sop")
    s1.upsert_document("sop", "doc-1", "Travel Policy")
    s1.save_page(_meta(record), record)
    s1.close()

    s2 = _open(tmp_path, cfg)
    try:
        loaded = s2.load_page_record("sop:doc-1:0")
        assert torch.equal(loaded.bge_keys, record.bge_keys)
    finally:
        s2.close()


def test_load_unknown_page_raises_key_error(store: PersistentPageStore) -> None:
    with pytest.raises(KeyError):
        store.load_page_record("sop:missing:0")


def test_tiny_ram_budget_still_returns_record(tmp_path: Path, mock: MockSystem, record: PageRecord) -> None:
    _sys, cfg, _tok = mock
    s = _open(tmp_path, cfg, max_ram_bytes=1)
    try:
        s.ensure_collection("sop")
        s.upsert_document("sop", "doc-1", "Travel Policy")
        meta = _meta(record)
        s.save_page(meta, record)
        assert s.ram_cache_bytes() == 0
        loaded = s.load_page_record(meta.page_key)
        assert torch.equal(loaded.bge_keys, record.bge_keys)
        assert s.ram_cache_bytes() == 0
    finally:
        s.close()


def test_delete_page_removes_row_and_ckv(store: PersistentPageStore, record: PageRecord, tmp_path: Path) -> None:
    meta = _meta(record)
    store.save_page(meta, record)
    store.delete_page(meta.page_key)

    assert list(tmp_path.rglob("*.ckv")) == []
    assert store.list_document_pages("sop", "doc-1") == []
    assert store.ram_cache_bytes() == 0
    with pytest.raises(KeyError):
        store.load_page_record(meta.page_key)


def test_delete_page_is_idempotent(store: PersistentPageStore) -> None:
    store.delete_page("sop:never-saved:0")


def test_delete_document_removes_all_pages_and_document_row(
    store: PersistentPageStore, record: PageRecord, tmp_path: Path
) -> None:
    for idx in range(2):
        store.save_page(_meta(record, page_idx=idx), record)
    assert len(list(tmp_path.rglob("*.ckv"))) == 2

    assert store.delete_document("sop", "doc-1") == 2

    assert list(tmp_path.rglob("*.ckv")) == []
    assert store.list_document_pages("sop", "doc-1") == []
    assert store.get_document("sop", "doc-1") is None
    assert store.ram_cache_bytes() == 0
    with pytest.raises(DocumentNotFoundError):
        store.delete_document("sop", "doc-1")


def test_delete_document_in_wrong_collection_raises(store: PersistentPageStore) -> None:
    with pytest.raises(DocumentNotFoundError):
        store.delete_document("other", "doc-1")
    assert store.get_document("sop", "doc-1") is not None


def test_overwrite_with_changed_relpath_removes_old_file(
    store: PersistentPageStore, record: PageRecord, tmp_path: Path
) -> None:
    store.save_page(_meta(record, relpath="blobs/sop/old.ckv"), record)
    store.save_page(_meta(record), record)
    names = [p.name for p in tmp_path.rglob("*.ckv")]
    assert names == ["sop_doc-1_0.ckv"]


def test_save_page_rejects_version_mismatch(store: PersistentPageStore, record: PageRecord) -> None:
    meta = dataclasses.replace(_meta(record), version_id=record.version_id + 1)
    with pytest.raises(ValueError, match="version_id"):
        store.save_page(meta, record)


def test_save_page_rejects_relpath_outside_data_dir(
    store: PersistentPageStore, record: PageRecord, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="escapes data_dir"):
        store.save_page(_meta(record, relpath="../outside.ckv"), record)
    assert not (tmp_path.parent / "outside.ckv").exists()


def test_ckv_relpath_sanitizes_and_keeps_distinct_ids_apart() -> None:
    assert ckv_relpath_for("sop", "doc-1", 0) == "blobs/sop/sop_doc-1_0.ckv"
    colon = ckv_relpath_for("a:b", "doc", 0)
    underscore = ckv_relpath_for("a_b", "doc", 0)
    assert ":" not in colon
    assert colon != underscore
    assert ".." not in ckv_relpath_for("..", "..", 0).split("/")


def test_ensure_collection_keeps_existing_name(store: PersistentPageStore) -> None:
    store.ensure_collection("sop")
    names = {c["collection_id"]: c["name"] for c in store.list_collections()}
    assert names["sop"] == "SOP Docs"


def test_upsert_document_requires_collection(store: PersistentPageStore) -> None:
    with pytest.raises(CollectionNotFoundError):
        store.upsert_document("missing", "doc-9", "Title")


def test_get_document_filters_by_collection(store: PersistentPageStore) -> None:
    assert store.get_document("other", "doc-1") is None
    doc = store.get_document("sop", "doc-1")
    assert doc is not None
    assert doc["metadata"] == {"lang": "en"}


def test_list_pages_ordered_by_page_idx(store: PersistentPageStore, record: PageRecord) -> None:
    for idx in (2, 0, 1):
        store.save_page(_meta(record, page_idx=idx), record)
    assert [p.page_idx for p in store.list_document_pages("sop", "doc-1")] == [0, 1, 2]
    assert len(store.list_collection_pages("sop")) == 3


def test_load_collection_bge_keys_matches_exact_after_evict_and_reopen(
    tmp_path: Path,
    mock: MockSystem,
    record: PageRecord,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _sys, cfg, _tok = mock
    s1 = _open(tmp_path, cfg)
    s1.ensure_collection("sop")
    s1.upsert_document("sop", "doc-1", "Travel Policy")
    for idx in range(3):
        bge = torch.randn_like(record.bge_keys) if record.bge_keys.is_floating_point() else record.bge_keys.clone()
        rec = PageRecord(
            page_id=idx,
            packed_kv=record.packed_kv,
            bge_keys=bge,
            version_id=record.version_id,
            arrival_ts=record.arrival_ts,
            mutated_span_ranges=list(record.mutated_span_ranges),
        )
        s1.save_page(_meta(rec, page_idx=idx), rec)
        if idx == 0:
            expected_0 = bge.clone()
        elif idx == 1:
            expected_1 = bge.clone()
        else:
            expected_2 = bge.clone()

    def _forbid_read_ckv(path: Path) -> PageRecord:
        raise AssertionError(f"unexpected read_ckv call for {path}")

    monkeypatch.setattr(page_store_module, "read_ckv", _forbid_read_ckv)
    s1.evict_ram_cache()
    assert s1.ram_cache_bytes() == 0
    metas, bge_list = s1.load_collection_bge_keys("sop")
    assert [m.page_idx for m in metas] == [0, 1, 2]
    for got, exp in zip(bge_list, (expected_0, expected_1, expected_2), strict=True):
        assert torch.equal(got, exp)
    assert s1.ram_cache_bytes() == 0
    s1.close()

    # Reopening from disk starts with an empty _bge_cache and must still read from SQLite, not .ckv.
    s2 = _open(tmp_path, cfg)
    try:
        metas2, bge_list2 = s2.load_collection_bge_keys("sop")
        assert [m.page_idx for m in metas2] == [0, 1, 2]
        for got, exp in zip(bge_list2, (expected_0, expected_1, expected_2), strict=True):
            assert torch.equal(got, exp)
        assert s2.ram_cache_bytes() == 0
    finally:
        s2.close()


def test_load_collection_bge_keys_backfills_legacy_rows(
    tmp_path: Path,
    mock: MockSystem,
    record: PageRecord,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _sys, cfg, _tok = mock
    s1 = _open(tmp_path, cfg)
    s1.ensure_collection("sop")
    s1.upsert_document("sop", "doc-1", "Travel Policy")
    meta = _meta(record, page_idx=0)
    s1.save_page(meta, record)
    s1.close()

    # Simulate a legacy database created before page_bge_keys existed.
    with sqlite3.connect(tmp_path / "metadata.sqlite3") as conn:
        conn.execute("DELETE FROM page_bge_keys")
        conn.commit()

    calls = {"read_ckv": 0}
    orig_read = page_store_module.read_ckv

    def _counting_read(path: Path) -> PageRecord:
        calls["read_ckv"] += 1
        return orig_read(path)

    monkeypatch.setattr(page_store_module, "read_ckv", _counting_read)
    s2 = _open(tmp_path, cfg)
    try:
        metas, bge_list = s2.load_collection_bge_keys("sop")
        assert len(metas) == 1
        assert torch.equal(bge_list[0], record.bge_keys)
        assert calls["read_ckv"] == 1
        assert s2.ram_cache_bytes() == 0
    finally:
        s2.close()

    # Subsequent reopen should hit the backfilled SQLite row without touching .ckv.
    s3 = _open(tmp_path, cfg)
    try:
        metas3, bge_list3 = s3.load_collection_bge_keys("sop")
        assert len(metas3) == 1
        assert torch.equal(bge_list3[0], record.bge_keys)
        assert calls["read_ckv"] == 1
    finally:
        s3.close()


def test_delete_clears_page_bge_keys_rows(
    tmp_path: Path, mock: MockSystem, record: PageRecord
) -> None:
    _sys, cfg, _tok = mock
    s = _open(tmp_path, cfg)
    try:
        s.ensure_collection("sop")
        s.upsert_document("sop", "doc-1", "Travel Policy")
        for idx in range(2):
            s.save_page(_meta(record, page_idx=idx), record)
        s.delete_page("sop:doc-1:0")
        with sqlite3.connect(tmp_path / "metadata.sqlite3") as conn:
            remaining = [r[0] for r in conn.execute("SELECT page_key FROM page_bge_keys").fetchall()]
        assert remaining == ["sop:doc-1:1"]

        s.delete_document("sop", "doc-1")
        with sqlite3.connect(tmp_path / "metadata.sqlite3") as conn:
            remaining_after = conn.execute("SELECT page_key FROM page_bge_keys").fetchall()
        assert remaining_after == []
        assert s.load_collection_bge_keys("sop") == ([], [])
    finally:
        s.close()
