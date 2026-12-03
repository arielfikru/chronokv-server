"""Immutable ML & Anti-Cheat Invariant Tests for chronokv-server.

READ-ONLY: Agents MUST NOT modify, skip, or relax any assertion in this file.
Run stage-by-stage via:
  python3 scripts/verify_invariants.py --stage t1|t2|t3|t4|all
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import pytest
import torch

from chronokv import (
    BGE4SpanRouter,
    ChronoKVConfig,
    ChronoKVSystem,
    MockTokenizer,
    TinyMockCausalLM,
    encode_text,
    get_forbidden_page_token_ids,
)
from chronokv_server.contracts import (
    ChronoKVMode,
    EngineConfig,
    ModelMismatchError,
    PageMeta,
    compute_config_hash,
)


def _make_mock_system(
    *,
    page_size: int = 64,
    prompt_family: str = "qwen3-chatml",
    seed: int = 2026,
) -> tuple[ChronoKVSystem, ChronoKVConfig, MockTokenizer]:
    torch.manual_seed(seed)
    tok = MockTokenizer(vocab_size=2048)
    llm = TinyMockCausalLM(
        vocab_size=2048,
        d_llm=128,
        num_layers=4,
        num_heads=4,
        num_kv_heads=2,
        use_qk_norm=(prompt_family == "qwen3-chatml"),
    ).eval()
    for p in llm.parameters():
        p.requires_grad_(False)
    router = BGE4SpanRouter(device="cpu", is_mock=True)
    cfg = ChronoKVConfig(
        page_size=page_size,
        k_bits=4,
        v_bits=2,
        g_k=page_size,
        g_v=16,
        prompt_family=prompt_family,
        bridge_ratio=0.15,
        use_triton_kernel=False,
        async_h2d_pipeline=False,
        use_flex_attention=False,
        pin_host_memory=False,
    )
    sys_ckv = ChronoKVSystem(llm, tok, router, cfg, device="cpu")
    return sys_ckv, cfg, tok


def _make_multipage_doc(num_sections: int = 8, words_per_section: int = 45) -> str:
    sections = []
    for idx in range(num_sections):
        filler = " ".join(f"policy_{idx}_clause_{j}" for j in range(words_per_section))
        sections.append(f"Section {idx}: Entity_{idx} approved quota is {100 + idx * 10}. {filler}.")
    return "\n\n".join(sections)


# =============================================================================
# T1: Persistent 4K2V .ckv Storage, Zero-Copy Views, and Model Lock Invariants
# =============================================================================


@pytest.mark.t1
def test_t1_ckv_roundtrip_bit_exact_zero_copy_and_compact(tmp_path: Path) -> None:
    from chronokv_server.store import PersistentPageStore

    sys_ckv, cfg, tok = _make_mock_system(page_size=64)
    store = PersistentPageStore(
        data_dir=tmp_path,
        model_id="mock-qwen3-1.7b",
        cfg=cfg,
        max_ram_bytes=16 * 1024 * 1024,
        pin_host_memory=False,
    )
    store.ensure_collection("sop", "SOP Docs")
    store.upsert_document("sop", "doc-1", "Travel Policy")

    raw_ids = encode_text("Travel reimbursement cap is 2500 USD per quarter for senior staff.", tok)
    rec = sys_ckv.encode_page_record(page_id=0, raw_token_ids=raw_ids, stage_on_cpu=True)
    assert rec.packed_kv.layer_blobs is not None, "Expected 4K2V layer_blobs from ChronoKVSystem"

    meta = PageMeta(
        page_key="sop:doc-1:0",
        collection_id="sop",
        doc_id="doc-1",
        page_idx=0,
        internal_page_id=0,
        content_hash="abc123",
        text_preview="Travel reimbursement cap",
        valid_len=rec.valid_len,
        version_id=rec.version_id,
        ckv_relpath="blobs/sop/sop_doc-1_0.ckv",
        nbytes_kv_packed=rec.packed_kv.nbytes_kv_packed,
        updated_at=time.time(),
    )
    store.save_page(meta, rec)
    # Force cold reload from disk (evict RAM hot pool)
    store.evict_ram_cache()
    assert store.ram_cache_bytes() == 0

    loaded = store.load_page_record("sop:doc-1:0")
    assert loaded.packed_kv.layer_blobs is not None
    assert torch.equal(loaded.packed_kv.layer_blobs, rec.packed_kv.layer_blobs)
    assert torch.equal(loaded.bge_keys, rec.bge_keys)
    assert loaded.token_ids == rec.token_ids
    assert loaded.version_id == rec.version_id
    # Anti-cheat: zero-copy views sliced directly from layer_blobs
    assert loaded.packed_kv.k_scale.data_ptr() == loaded.packed_kv.layer_blobs.data_ptr()
    assert loaded.packed_kv.k_bits == 4 and loaded.packed_kv.v_bits == 2

    # Anti-cheat: .ckv on disk must NOT be inflated uncompressed BF16/FP32
    ckv_files = list(tmp_path.rglob("*.ckv"))
    assert len(ckv_files) == 1
    disk_bytes = ckv_files[0].stat().st_size
    max_allowed = rec.packed_kv.layer_blobs.nbytes + rec.bge_keys.nbytes + 16384
    assert disk_bytes <= max_allowed, f".ckv file suspiciously large ({disk_bytes}B > {max_allowed}B)"
    store.close()


@pytest.mark.t1
def test_t1_model_id_and_config_hash_lock_enforced(tmp_path: Path) -> None:
    from chronokv_server.store import PersistentPageStore

    _, cfg, _ = _make_mock_system(page_size=64, prompt_family="qwen3-chatml")
    s1 = PersistentPageStore(data_dir=tmp_path, model_id="Qwen/Qwen3-8B", cfg=cfg, pin_host_memory=False)
    s1.close()

    # Different model_id MUST raise ModelMismatchError
    with pytest.raises(ModelMismatchError):
        PersistentPageStore(data_dir=tmp_path, model_id="meta-llama/Llama-3.1-8B-Instruct", cfg=cfg, pin_host_memory=False)

    # Different quantization geometry MUST raise ModelMismatchError
    bad_cfg = ChronoKVConfig(page_size=128, k_bits=4, v_bits=2, g_k=128, g_v=16, prompt_family="qwen3-chatml")
    assert compute_config_hash(bad_cfg) != compute_config_hash(cfg)
    with pytest.raises(ModelMismatchError):
        PersistentPageStore(data_dir=tmp_path, model_id="Qwen/Qwen3-8B", cfg=bad_cfg, pin_host_memory=False)


# =============================================================================
# T2: Document Ingest, Sanitized Chunking & Strict O(1) Page-Diffing Invariants
# =============================================================================


@pytest.mark.t2
def test_t2_strict_o1_page_update_only_encodes_mutated_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from chronokv_server.ingest import DocumentManager
    from chronokv_server.store import PersistentPageStore

    sys_ckv, cfg, tok = _make_mock_system(page_size=64)
    store = PersistentPageStore(data_dir=tmp_path, model_id="mock-qwen3", cfg=cfg, pin_host_memory=False)
    store.ensure_collection("kb", "Knowledge Base")
    mgr = DocumentManager(system=sys_ckv, store=store, cfg=cfg)

    encode_calls = 0
    orig_encode = sys_ckv.encode_page_record

    def _spy_encode(*args: Any, **kwargs: Any) -> Any:
        nonlocal encode_calls
        encode_calls += 1
        return orig_encode(*args, **kwargs)

    monkeypatch.setattr(sys_ckv, "encode_page_record", _spy_encode)

    doc_v1 = _make_multipage_doc(num_sections=8, words_per_section=55)
    res1 = mgr.ingest_document("kb", "sop-1", "Company SOP", doc_v1)
    assert res1.pages_total >= 6, f"Expected >=6 pages for multi-page test, got {res1.pages_total}"
    assert res1.pages_encoded == res1.pages_total
    assert encode_calls == res1.pages_total

    # Snapshot all page versions, blobs, and token sanitization
    pages_before = store.list_document_pages("kb", "sop-1")
    forb = get_forbidden_page_token_ids(tok)
    blobs_before: dict[int, torch.Tensor] = {}
    for pm in pages_before:
        rec = store.load_page_record(pm.page_key)
        assert rec.packed_kv.layer_blobs is not None
        blobs_before[pm.page_idx] = rec.packed_kv.layer_blobs.clone()
        assert 1 <= rec.valid_len <= cfg.page_size
        for tid in rec.token_ids:
            assert tid not in forb, f"Forbidden EOS/PAD token {tid} leaked into page {pm.page_idx}"

    # Modify a single token of equal token length inside section 3 -> MUST mutate only 1 page!
    doc_v2 = doc_v1.replace("Entity_3 approved quota is 130.", "Entity_3 approved quota is 999.", 1)
    assert doc_v2 != doc_v1

    encode_calls = 0
    res2 = mgr.update_document("kb", "sop-1", doc_v2)

    # Anti-cheat: strictly O(1) page re-encoding
    assert encode_calls == 1, f"O(1) update violated! encode_page_record called {encode_calls} times instead of 1"
    assert res2.pages_updated == 1
    assert res2.pages_reused == res1.pages_total - 1
    assert res2.pages_deleted == 0

    pages_after = store.list_document_pages("kb", "sop-1")
    mutated_indices = []
    for pm_before, pm_after in zip(pages_before, pages_after):
        rec_after = store.load_page_record(pm_after.page_key)
        assert rec_after.packed_kv.layer_blobs is not None
        if pm_before.content_hash == pm_after.content_hash:
            assert pm_after.version_id == pm_before.version_id
            assert torch.equal(rec_after.packed_kv.layer_blobs, blobs_before[pm_before.page_idx])
        else:
            mutated_indices.append(pm_after.page_idx)
            assert pm_after.version_id == pm_before.version_id + 1
            assert len(rec_after.mutated_span_ranges) >= 1, "Mutated page must populate mutated_span_ranges"
    assert len(mutated_indices) == 1

    # Zero-stale delete guarantee: RAM, SQLite, AND .ckv files must all be purged
    deleted = mgr.delete_document("kb", "sop-1")
    assert deleted == res1.pages_total
    assert store.list_document_pages("kb", "sop-1") == []
    assert list(tmp_path.rglob("*.ckv")) == []
    store.close()


# =============================================================================
# T3: Anti-Bypass Sentinel, Guardrail Routing, Streaming Parity & Single-BOS
# =============================================================================


@pytest.mark.t3
def test_t3_anti_bypass_routing_streaming_parity_and_framing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from chronokv_server.engine import LiveRAGEngine
    from chronokv_server.ingest import DocumentManager
    from chronokv_server.store import PersistentPageStore

    sys_ckv, cfg, _ = _make_mock_system(page_size=64, prompt_family="qwen3-chatml")
    store = PersistentPageStore(data_dir=tmp_path, model_id="mock-qwen3", cfg=cfg, pin_host_memory=False)
    store.ensure_collection("kb", "KB")
    mgr = DocumentManager(system=sys_ckv, store=store, cfg=cfg)
    engine_cfg = EngineConfig(
        model_id="mock-qwen3",
        data_dir=str(tmp_path),
        short_context_threshold=4,
        default_top_k=6,
        pin_host_memory=False,
        mock_mode=True,
    )
    engine = LiveRAGEngine(system=sys_ckv, store=store, engine_cfg=engine_cfg, cfg=cfg)

    # 1. Single-BOS symmetry check on both prompt families
    q_prompt_qwen = engine.build_query_prompt("What is Entity_2 quota?", system_instruction="Be accurate.")
    assert "<|begin_of_text|>" not in q_prompt_qwen
    _, cfg_llama, _ = _make_mock_system(page_size=64, prompt_family="llama-3.1-instruct")
    sys_llama, _, _ = _make_mock_system(page_size=64, prompt_family="llama-3.1-instruct")
    store_l = PersistentPageStore(data_dir=tmp_path / "llama", model_id="mock-llama", cfg=cfg_llama, pin_host_memory=False)
    eng_llama = LiveRAGEngine(system=sys_llama, store=store_l, engine_cfg=engine_cfg, cfg=cfg_llama)
    q_prompt_llama = eng_llama.build_query_prompt("What is Entity_2 quota?", system_instruction="Be accurate.", include_bos=False)
    assert "<|begin_of_text|>" not in q_prompt_llama
    store_l.close()

    # Ingest >= 6 pages so top_k=6 triggers ChronoKV Bridge path
    mgr.ingest_document("kb", "doc-1", "Policies", _make_multipage_doc(num_sections=8, words_per_section=55))

    # Spy on ChronoKVSystem methods to verify anti-bypass!
    raw_calls = 0
    bridge_calls = 0
    orig_raw = sys_ckv.generate_raw_text
    orig_assemble = sys_ckv.assemble_and_bridge_kv
    orig_fused = sys_ckv.decode_with_query_fused_bridge

    def _spy_raw(*args: Any, **kwargs: Any) -> Any:
        nonlocal raw_calls
        raw_calls += 1
        return orig_raw(*args, **kwargs)

    def _spy_assemble(*args: Any, **kwargs: Any) -> Any:
        nonlocal bridge_calls
        bridge_calls += 1
        return orig_assemble(*args, **kwargs)

    def _spy_fused(*args: Any, **kwargs: Any) -> Any:
        nonlocal bridge_calls
        bridge_calls += 1
        return orig_fused(*args, **kwargs)

    monkeypatch.setattr(sys_ckv, "generate_raw_text", _spy_raw)
    monkeypatch.setattr(sys_ckv, "assemble_and_bridge_kv", _spy_assemble)
    monkeypatch.setattr(sys_ckv, "decode_with_query_fused_bridge", _spy_fused)

    # Also spy on bridge_kv.apply_query_fused_bridge_and_prefill in case engine calls it directly
    import chronokv.bridge_kv as bkv_mod

    orig_apply_fused = bkv_mod.apply_query_fused_bridge_and_prefill

    def _spy_apply_fused(*args: Any, **kwargs: Any) -> Any:
        nonlocal bridge_calls
        bridge_calls += 1
        return orig_apply_fused(*args, **kwargs)

    monkeypatch.setattr(bkv_mod, "apply_query_fused_bridge_and_prefill", _spy_apply_fused)

    # 2. Balanced mode with top_k=6 (> 4) MUST use chronokv_bridge (NOT raw text!)
    res_greedy = engine.query("kb", "What is Entity_3 approved quota?", top_k=6, mode=ChronoKVMode.BALANCED, max_tokens=12, temperature=0.0)
    assert res_greedy.telemetry.execution_path == "chronokv_bridge"
    assert res_greedy.telemetry.bridge_ratio == pytest.approx(0.15)
    assert res_greedy.telemetry.pages_selected == 6
    assert res_greedy.telemetry.ttft_ms > 0.0
    assert res_greedy.telemetry.kv_bytes_loaded > 0
    assert len(res_greedy.citations) == 6
    assert bridge_calls >= 1, "ANTI-BYPASS FAILURE: ChronoKV Bridge-KV path was NOT executed for k=6!"
    assert raw_calls == 0, "ANTI-BYPASS FAILURE: generate_raw_text was called during chronokv_bridge mode!"

    # 3. Streaming greedy (temperature=0.0) MUST match non-streaming greedy token-for-token!
    streamed_tokens: list[int] = []
    final_chunk = None
    for chunk in engine.stream_query("kb", "What is Entity_3 approved quota?", top_k=6, mode=ChronoKVMode.BALANCED, max_tokens=12, temperature=0.0):
        if chunk.token_id is not None:
            streamed_tokens.append(chunk.token_id)
        if chunk.is_final:
            final_chunk = chunk
    assert final_chunk is not None and final_chunk.telemetry is not None
    assert streamed_tokens == res_greedy.token_ids, "Streaming greedy tokens diverged from non-streaming greedy!"
    assert final_chunk.telemetry.execution_path == "chronokv_bridge"

    # 4. Short-context guardrail (top_k=3 <= 4) MUST route to raw_short_bypass
    res_short = engine.query("kb", "What is Entity_3 approved quota?", top_k=3, mode=ChronoKVMode.BALANCED, max_tokens=8, temperature=0.0)
    assert res_short.telemetry.execution_path == "raw_short_bypass"

    # 5. Exact mode (top_k=6, mode="exact") MUST route to raw_exact_mode
    res_exact = engine.query("kb", "What is Entity_3 approved quota?", top_k=6, mode=ChronoKVMode.EXACT, max_tokens=8, temperature=0.0)
    assert res_exact.telemetry.execution_path == "raw_exact_mode"
    store.close()


# =============================================================================
# T4: FastAPI OpenAI-Compatible Server + SSE + Live O(1) Patch E2E Invariant
# =============================================================================


@pytest.mark.t4
def test_t4_fastapi_openai_e2e_crud_patch_and_sse(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from chronokv_server.api import create_app
    from chronokv_server.engine import LiveRAGEngine
    from chronokv_server.ingest import DocumentManager
    from chronokv_server.store import PersistentPageStore

    sys_ckv, cfg, _ = _make_mock_system(page_size=64)
    store = PersistentPageStore(data_dir=tmp_path, model_id="mock-qwen3", cfg=cfg, pin_host_memory=False)
    mgr = DocumentManager(system=sys_ckv, store=store, cfg=cfg)
    engine_cfg = EngineConfig(
        model_id="mock-qwen3",
        data_dir=str(tmp_path),
        short_context_threshold=4,
        default_top_k=6,
        pin_host_memory=False,
        mock_mode=True,
    )
    engine = LiveRAGEngine(system=sys_ckv, store=store, engine_cfg=engine_cfg, cfg=cfg)
    app = create_app(engine=engine, doc_manager=mgr, store=store, engine_cfg=engine_cfg)

    with TestClient(app) as client:
        # Health
        r = client.get("/v1/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

        # Create collection
        r = client.post("/v1/collections", json={"collection_id": "finance", "name": "Finance SOP"})
        assert r.status_code in (200, 201)

        # Ingest multi-page doc
        doc_v1 = _make_multipage_doc(num_sections=8, words_per_section=55)
        r = client.post(
            "/v1/collections/finance/documents",
            json={"doc_id": "budget-2026", "title": "Budget 2026", "content": doc_v1},
        )
        assert r.status_code in (200, 201)
        ing = r.json()
        assert ing["pages_total"] >= 6
        assert ing["pages_encoded"] == ing["pages_total"]

        # PUT O(1) patch
        doc_v2 = doc_v1.replace("Entity_2 approved quota is 120.", "Entity_2 approved quota is 777.", 1)
        r = client.put(
            "/v1/collections/finance/documents/budget-2026",
            json={"content": doc_v2},
        )
        assert r.status_code == 200
        patch = r.json()
        assert patch["pages_updated"] == 1
        assert patch["pages_reused"] == ing["pages_total"] - 1

        # Non-streaming OpenAI chat completion
        r = client.post(
            "/v1/chat/completions",
            json={
                "model": "mock-qwen3",
                "collection_id": "finance",
                "top_k": 6,
                "mode": "balanced",
                "max_tokens": 10,
                "temperature": 0.0,
                "stream": False,
                "messages": [{"role": "user", "content": "What is Entity_2 approved quota?"}],
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["object"] == "chat.completion"
        assert len(body["choices"]) == 1
        assert body["chronokv_telemetry"]["execution_path"] == "chronokv_bridge"
        assert len(body["chronokv_citations"]) == 6

        # Streaming SSE OpenAI chat completion
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "mock-qwen3",
                "collection_id": "finance",
                "top_k": 6,
                "mode": "fast",
                "max_tokens": 8,
                "temperature": 0.0,
                "stream": True,
                "messages": [{"role": "user", "content": "What is Entity_2 approved quota?"}],
            },
        ) as resp:
            assert resp.status_code == 200
            lines = [ln for ln in resp.iter_lines() if ln.startswith("data: ")]
            assert any(ln == "data: [DONE]" for ln in lines)
            json_events = [json.loads(ln[6:]) for ln in lines if ln != "data: [DONE]"]
            assert len(json_events) >= 2
            assert any(ev.get("chronokv_telemetry", {}).get("execution_path") == "chronokv_bridge" for ev in json_events)

        # Delete document -> zero pages remain
        r = client.delete("/v1/collections/finance/documents/budget-2026")
        assert r.status_code == 200
        assert r.json()["pages_deleted"] == ing["pages_total"]
    store.close()
