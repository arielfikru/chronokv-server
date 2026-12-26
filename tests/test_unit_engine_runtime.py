from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from chronokv_server.contracts import ChronoKVMode, CollectionNotFoundError, EngineConfig
from chronokv_server.engine import LiveRAGEngine
from chronokv_server.ingest import DocumentManager
from chronokv_server.store import PersistentPageStore
from helpers_mock import make_mock_system


def _doc(sections: int, words: int = 40) -> str:
    return "\n\n".join(
        f"Section {i}: Entity_{i} quota is {100 + i}. " + " ".join(f"clause_{i}_{j}" for j in range(words))
        for i in range(sections)
    )


@pytest.fixture
def env(tmp_path: Path) -> Iterator[tuple[LiveRAGEngine, PersistentPageStore, Any]]:
    sys_ckv, cfg, _tok = make_mock_system(page_size=64)
    store = PersistentPageStore(data_dir=tmp_path, model_id="mock-qwen3", cfg=cfg, pin_host_memory=False)
    store.ensure_collection("kb", "KB")
    DocumentManager(system=sys_ckv, store=store, cfg=cfg).ingest_document("kb", "doc-1", "Policies", _doc(8))
    engine_cfg = EngineConfig(model_id="mock-qwen3", data_dir=str(tmp_path), pin_host_memory=False, mock_mode=True)
    engine = LiveRAGEngine(system=sys_ckv, store=store, engine_cfg=engine_cfg, cfg=cfg, sampling_seed=7)
    yield engine, store, sys_ckv
    store.close()


def test_query_equals_concatenated_stream(env: Any) -> None:
    engine, _store, _sys = env
    kwargs = {"top_k": 6, "mode": ChronoKVMode.BALANCED, "max_tokens": 10, "temperature": 0.0}
    chunks = list(engine.stream_query("kb", "What is Entity_3 quota?", **kwargs))
    res = engine.query("kb", "What is Entity_3 quota?", **kwargs)

    streamed = [c.token_id for c in chunks if c.token_id is not None]
    assert res.token_ids == streamed
    assert res.text == "".join(c.text_delta for c in chunks if not c.is_final)
    assert res.token_ids


def test_telemetry_and_citations_populated(env: Any) -> None:
    engine, _store, _sys = env
    res = engine.query("kb", "What is Entity_3 quota?", top_k=6, max_tokens=8)
    tel = res.telemetry

    assert tel.execution_path == "chronokv_bridge"
    assert tel.mode == "balanced"
    assert tel.bridge_ratio == pytest.approx(0.15)
    assert tel.pages_selected == 6
    assert tel.pages_available >= 6
    assert tel.kv_bytes_loaded > 0
    assert tel.ttft_ms > 0.0
    assert tel.total_ms >= tel.decode_ms >= 0.0
    assert tel.tokens_generated == len(res.token_ids)
    assert len(res.citations) == tel.pages_selected
    assert all(c.doc_id == "doc-1" and c.title == "Policies" for c in res.citations)
    assert all(c.text_preview for c in res.citations)


def test_citations_follow_selected_pages_on_short_path(env: Any) -> None:
    engine, _store, _sys = env
    res = engine.query("kb", "What is Entity_3 quota?", top_k=3, max_tokens=4)
    assert res.telemetry.execution_path == "raw_short_bypass"
    assert res.telemetry.bridge_ratio == 0.0
    assert len(res.citations) == 3


def test_exact_mode_routes_raw_and_reports_no_bridge(env: Any) -> None:
    engine, _store, _sys = env
    res = engine.query("kb", "What is Entity_3 quota?", top_k=6, mode=ChronoKVMode.EXACT, max_tokens=4)
    assert res.telemetry.execution_path == "raw_exact_mode"
    assert res.telemetry.bridge_ratio == 0.0


def test_empty_collection_returns_no_citations(env: Any) -> None:
    engine, store, _sys = env
    store.ensure_collection("empty", "Empty")
    res = engine.query("empty", "Anything?", top_k=6, max_tokens=4)
    assert res.citations == []
    assert res.telemetry.pages_available == 0
    assert res.telemetry.execution_path == "raw_short_bypass"


def test_unknown_collection_raises(env: Any) -> None:
    engine, _store, _sys = env
    with pytest.raises(CollectionNotFoundError):
        engine.query("missing", "Anything?")
    with pytest.raises(CollectionNotFoundError):
        list(engine.stream_query("missing", "Anything?"))


def test_seeded_sampling_is_repeatable(env: Any) -> None:
    engine, _store, _sys = env
    kwargs = {"top_k": 6, "max_tokens": 12, "temperature": 0.9, "top_p": 0.95}
    first = engine.query("kb", "What is Entity_5 quota?", **kwargs)
    second = engine.query("kb", "What is Entity_5 quota?", **kwargs)
    assert first.token_ids == second.token_ids
    assert first.token_ids


@pytest.mark.parametrize("top_p", [0.0, 1.5])
def test_invalid_top_p_raises(env: Any, top_p: float) -> None:
    engine, _store, _sys = env
    with pytest.raises(ValueError):
        engine.query("kb", "What is Entity_3 quota?", top_k=6, top_p=top_p, max_tokens=4)


def test_bridge_path_uses_fused_apply_and_never_raw_text(env: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import chronokv.bridge_kv as bkv_mod

    engine, _store, sys_ckv = env
    calls = {"fused": 0, "raw": 0}
    orig_fused = bkv_mod.apply_query_fused_bridge_and_prefill
    orig_raw = sys_ckv.generate_raw_text

    def _fused(*args: Any, **kwargs: Any) -> Any:
        calls["fused"] += 1
        return orig_fused(*args, **kwargs)

    def _raw(*args: Any, **kwargs: Any) -> Any:
        calls["raw"] += 1
        return orig_raw(*args, **kwargs)

    monkeypatch.setattr(bkv_mod, "apply_query_fused_bridge_and_prefill", _fused)
    monkeypatch.setattr(sys_ckv, "generate_raw_text", _raw)
    engine.query("kb", "What is Entity_3 quota?", top_k=6, max_tokens=4)
    assert calls == {"fused": 1, "raw": 0}


def test_retrieval_loads_only_top_k_ckv_records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from chronokv_server.store import page_store as page_store_module

    sys_ckv, cfg, _tok = make_mock_system(page_size=64)
    store1 = PersistentPageStore(data_dir=tmp_path, model_id="mock-qwen3", cfg=cfg, pin_host_memory=False)
    store1.ensure_collection("kb", "KB")
    DocumentManager(system=sys_ckv, store=store1, cfg=cfg).ingest_document("kb", "doc-big", "Big", _doc(16, words=60))
    assert len(store1.list_collection_pages("kb")) >= 10
    store1.close()

    # Reopen from disk so both _ram and _bge_cache are completely cold.
    store2 = PersistentPageStore(data_dir=tmp_path, model_id="mock-qwen3", cfg=cfg, pin_host_memory=False)
    try:
        store2.evict_ram_cache()
        counts = {"load_page_record": 0, "read_ckv": 0}
        orig_load = store2.load_page_record
        orig_read = page_store_module.read_ckv

        def _counting_load(page_key: str) -> Any:
            counts["load_page_record"] += 1
            return orig_load(page_key)

        def _counting_read(path: Path) -> Any:
            counts["read_ckv"] += 1
            return orig_read(path)

        monkeypatch.setattr(store2, "load_page_record", _counting_load)
        monkeypatch.setattr(page_store_module, "read_ckv", _counting_read)

        engine_cfg = EngineConfig(model_id="mock-qwen3", data_dir=str(tmp_path), pin_host_memory=False, mock_mode=True)
        engine = LiveRAGEngine(system=sys_ckv, store=store2, engine_cfg=engine_cfg, cfg=cfg, sampling_seed=7)
        res = engine.query("kb", "What is Entity_3 quota?", top_k=5, max_tokens=4)

        assert res.telemetry.pages_available >= 10
        assert res.telemetry.pages_selected == 5
        assert counts == {"load_page_record": 5, "read_ckv": 5}
    finally:
        store2.close()
