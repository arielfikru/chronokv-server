from __future__ import annotations

from collections.abc import Iterator
import socket
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI
import httpx
import pytest
import uvicorn

from chronokv_server.api.routes_chat import build_chat_router
from chronokv_server.contracts import EngineConfig, QueryResult
from chronokv_server.engine import LiveRAGEngine
from chronokv_server.ingest import DocumentManager
from chronokv_server.store import PersistentPageStore
from helpers_mock import make_mock_system

QUERY_TIMEOUT_S = 10.0


def _doc(sections: int, words: int = 40) -> str:
    return "\n\n".join(
        f"Section {i}: Entity_{i} quota is {100 + i}. " + " ".join(f"clause_{i}_{j}" for j in range(words))
        for i in range(sections)
    )


@pytest.fixture
def engine_env(tmp_path: Path) -> Iterator[LiveRAGEngine]:
    sys_ckv, cfg, _tok = make_mock_system(page_size=64)
    store = PersistentPageStore(data_dir=tmp_path, model_id="mock-qwen3", cfg=cfg, pin_host_memory=False)
    store.ensure_collection("kb", "KB")
    DocumentManager(system=sys_ckv, store=store, cfg=cfg).ingest_document("kb", "doc-1", "Policies", _doc(8))
    engine_cfg = EngineConfig(model_id="mock-qwen3", data_dir=str(tmp_path), pin_host_memory=False, mock_mode=True)
    engine = LiveRAGEngine(system=sys_ckv, store=store, engine_cfg=engine_cfg, cfg=cfg, sampling_seed=7)
    yield engine
    store.close()


def _query_with_timeout(engine: LiveRAGEngine, question: str) -> QueryResult:
    box: dict[str, Any] = {}

    def run() -> None:
        try:
            box["result"] = engine.query("kb", question, top_k=6, max_tokens=6, temperature=0.0)
        except BaseException as exc:  # surfaced to the test below, not swallowed
            box["error"] = exc

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(QUERY_TIMEOUT_S)
    assert not worker.is_alive(), "engine.query hung: the engine lock was not released after stream close"
    if "error" in box:
        raise box["error"]
    return box["result"]


def test_close_mid_stream_releases_lock_for_next_query(engine_env: LiveRAGEngine) -> None:
    chunks = engine_env.stream_query("kb", "What is Entity_3 quota?", top_k=6, max_tokens=6)
    taken = [next(chunks), next(chunks)]
    assert all(c.token_id is not None for c in taken)

    chunks.close()

    res = _query_with_timeout(engine_env, "What is Entity_3 quota?")
    assert res.token_ids


def test_close_before_first_chunk_releases_lock(engine_env: LiveRAGEngine) -> None:
    chunks = engine_env.stream_query("kb", "What is Entity_3 quota?", top_k=6, max_tokens=6)
    chunks.close()

    res = _query_with_timeout(engine_env, "What is Entity_3 quota?")
    assert res.token_ids


def test_dropped_stream_releases_lock_for_next_query(engine_env: LiveRAGEngine) -> None:
    chunks = engine_env.stream_query("kb", "What is Entity_3 quota?", top_k=6, max_tokens=6)
    next(chunks)
    del chunks

    res = _query_with_timeout(engine_env, "What is Entity_3 quota?")
    assert res.token_ids


@pytest.fixture
def live_server(engine_env: LiveRAGEngine) -> Iterator[str]:
    # TestClient buffers the whole body, so a client that drops mid-stream needs a real socket.
    socket_ = socket.socket()
    socket_.bind(("127.0.0.1", 0))
    port = socket_.getsockname()[1]
    socket_.close()
    app = FastAPI()
    app.include_router(build_chat_router(engine_env))
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10.0
    while not server.started:
        assert time.monotonic() < deadline, "uvicorn did not start"
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10.0)


def test_http_stream_abort_then_next_request_succeeds(live_server: str) -> None:
    body = {
        "model": "mock-qwen3",
        "collection_id": "kb",
        "messages": [{"role": "user", "content": "What is Entity_3 quota?"}],
        "stream": True,
        "max_tokens": 128,
        "top_k": 6,
        "mode": "balanced",
    }
    with httpx.stream("POST", f"{live_server}/v1/chat/completions", json=body, timeout=10.0) as resp:
        assert resp.status_code == 200
        received = 0
        for piece in resp.iter_bytes():
            received += len(piece)
            if received > 200:
                break
    assert received > 200

    follow_up = {**body, "stream": False}
    outcome: dict[str, Any] = {}

    def send_follow_up() -> None:
        outcome["resp"] = httpx.post(f"{live_server}/v1/chat/completions", json=follow_up, timeout=30.0)

    worker = threading.Thread(target=send_follow_up, daemon=True)
    worker.start()
    worker.join(QUERY_TIMEOUT_S)
    assert not worker.is_alive(), "follow-up request hung: engine lock leaked after the aborted stream"
    assert outcome["resp"].status_code == 200
    assert outcome["resp"].json()["choices"][0]["message"]["content"] is not None
