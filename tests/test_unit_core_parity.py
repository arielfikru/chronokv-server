"""Token parity between the server decode path and the ChronoKV core at temperature 0.

The core returns text, so the generated ids are captured from the core's own final
tokenizer.decode(gen_ids) call inside its greedy loop. Each test feeds the core the same
selected records, in the same order, as the server used.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import torch

from chronokv import ChronoKVSystem, PageRecord, encode_text
from chronokv_server.contracts import ChronoKVMode, EngineConfig, PageMeta, QueryResult
from chronokv_server.engine import LiveRAGEngine
from chronokv_server.ingest import DocumentManager
from chronokv_server.store import PersistentPageStore
from helpers_mock import make_mock_system

QUESTION = "What is Entity_3 quota?"
MAX_TOKENS = 12
BALANCED_BRIDGE_RATIO = 0.15


def _doc(sections: int, words: int = 40) -> str:
    return "\n\n".join(
        f"Section {i}: Entity_{i} quota is {100 + i}. " + " ".join(f"clause_{i}_{j}" for j in range(words))
        for i in range(sections)
    )


@pytest.fixture
def parity_env(tmp_path: Path) -> Iterator[tuple[LiveRAGEngine, PersistentPageStore, ChronoKVSystem]]:
    sys_ckv, cfg, _tok = make_mock_system(page_size=64)
    store = PersistentPageStore(data_dir=tmp_path, model_id="mock-qwen3", cfg=cfg, pin_host_memory=False)
    store.ensure_collection("kb", "KB")
    DocumentManager(system=sys_ckv, store=store, cfg=cfg).ingest_document("kb", "doc-1", "Policies", _doc(8))
    assert len(store.list_collection_pages("kb")) >= 6
    engine_cfg = EngineConfig(model_id="mock-qwen3", data_dir=str(tmp_path), pin_host_memory=False, mock_mode=True)
    engine = LiveRAGEngine(system=sys_ckv, store=store, engine_cfg=engine_cfg, cfg=cfg, sampling_seed=7)
    yield engine, store, sys_ckv
    store.close()


def _records_for(store: PersistentPageStore, result: QueryResult) -> list[PageRecord]:
    """Map the server's citations back to store records, keeping the server's order."""
    by_key = {(m.doc_id, m.page_idx): m for m in store.list_collection_pages("kb")}
    records: list[PageRecord] = []
    for cit in result.citations:
        meta: PageMeta = by_key[(cit.doc_id, cit.page_idx)]
        records.append(store.load_page_record(meta.page_key))
    return records


@contextmanager
def _capture_core_generated_ids(tok: Any) -> Iterator[list[list[int]]]:
    """Record every id list the core passes to tokenizer.decode; the last one is its gen_ids."""
    captured: list[list[int]] = []
    original = tok.decode

    def recording_decode(ids: Any, skip_special_tokens: bool = True) -> str:
        if isinstance(ids, list):
            captured.append(list(ids))
        return original(ids, skip_special_tokens=skip_special_tokens)

    tok.decode = recording_decode
    try:
        yield captured
    finally:
        del tok.decode


def _core_bridge_ids(system: ChronoKVSystem, records: list[PageRecord], question: str) -> list[int]:
    q_ids = torch.tensor(
        [encode_text(system.build_closed_query_prompt(question), system.tokenizer)],
        dtype=torch.long,
        device=system.device,
    )
    q_bge = system.router.encode_texts([question.strip()], is_query=True)
    k_mem, v_mem, _ = system.assemble_and_bridge_kv(records, q_ids, enable_bridge=False)
    with _capture_core_generated_ids(system.tokenizer) as captured:
        system.decode_with_query_fused_bridge(
            records,
            k_mem,
            v_mem,
            q_ids,
            question_text=question,
            query_bge_emb=q_bge,
            bridge_ratio=BALANCED_BRIDGE_RATIO,
            selection_mode="dual",
            max_new_tokens=MAX_TOKENS,
            ignore_eos=False,
            inplace=True,
        )
    assert captured, "core did not report generated ids"
    return captured[-1]


def _core_raw_ids(system: ChronoKVSystem, records: list[PageRecord], question: str) -> list[int]:
    with _capture_core_generated_ids(system.tokenizer) as captured:
        system.generate_raw_text(
            [r.token_ids for r in records],
            question,
            max_new_tokens=MAX_TOKENS,
            ignore_eos=False,
        )
    assert captured, "core did not report generated ids"
    return captured[-1]


def _first_divergence(a: list[int], b: list[int]) -> str:
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return f"first diverging index {i}: server={a} core={b}"
    return f"length differs: server={len(a)} core={len(b)}"


def _assert_same_ids(server: list[int], core: list[int]) -> None:
    assert server == core, _first_divergence(server, core)


def test_bridge_path_matches_core_fused_bridge(parity_env: Any) -> None:
    engine, store, system = parity_env
    res = engine.query("kb", QUESTION, top_k=6, mode=ChronoKVMode.BALANCED, max_tokens=MAX_TOKENS, temperature=0.0)
    assert res.telemetry.execution_path == "chronokv_bridge"
    assert res.telemetry.pages_selected == 6
    assert res.token_ids, "server produced no tokens, parity would be vacuous"

    records = _records_for(store, res)
    assert len(records) == 6
    core_ids = _core_bridge_ids(system, records, QUESTION)
    assert core_ids, "core produced no tokens, parity would be vacuous"
    _assert_same_ids(res.token_ids, core_ids)


def test_raw_short_bypass_matches_core_generate_raw_text(parity_env: Any) -> None:
    engine, store, system = parity_env
    res = engine.query("kb", QUESTION, top_k=3, mode=ChronoKVMode.BALANCED, max_tokens=MAX_TOKENS, temperature=0.0)
    assert res.telemetry.execution_path == "raw_short_bypass"
    assert res.token_ids, "server produced no tokens, parity would be vacuous"

    core_ids = _core_raw_ids(system, _records_for(store, res), QUESTION)
    assert core_ids, "core produced no tokens, parity would be vacuous"
    _assert_same_ids(res.token_ids, core_ids)


def test_raw_exact_mode_matches_core_generate_raw_text(parity_env: Any) -> None:
    engine, store, system = parity_env
    res = engine.query("kb", QUESTION, top_k=6, mode=ChronoKVMode.EXACT, max_tokens=MAX_TOKENS, temperature=0.0)
    assert res.telemetry.execution_path == "raw_exact_mode"
    assert res.token_ids, "server produced no tokens, parity would be vacuous"

    core_ids = _core_raw_ids(system, _records_for(store, res), QUESTION)
    assert core_ids, "core produced no tokens, parity would be vacuous"
    _assert_same_ids(res.token_ids, core_ids)


@pytest.mark.parametrize(
    ("mode", "top_k", "path"),
    [
        (ChronoKVMode.BALANCED, 6, "chronokv_bridge"),
        (ChronoKVMode.BALANCED, 3, "raw_short_bypass"),
        (ChronoKVMode.EXACT, 6, "raw_exact_mode"),
    ],
)
def test_stream_tokens_equal_query_tokens(parity_env: Any, mode: ChronoKVMode, top_k: int, path: str) -> None:
    engine, _store, _system = parity_env
    kwargs = {"top_k": top_k, "mode": mode, "max_tokens": MAX_TOKENS, "temperature": 0.0}
    streamed = [c.token_id for c in engine.stream_query("kb", QUESTION, **kwargs) if c.token_id is not None]
    res = engine.query("kb", QUESTION, **kwargs)
    assert res.telemetry.execution_path == path
    assert streamed == res.token_ids
    assert streamed, "stream produced no tokens, parity would be vacuous"


def test_first_divergence_reports_index_and_both_lists() -> None:
    assert _first_divergence([1, 2, 3], [1, 9, 3]) == "first diverging index 1: server=[1, 2, 3] core=[1, 9, 3]"
    assert _first_divergence([1, 2], [1, 2, 3]) == "length differs: server=2 core=3"
