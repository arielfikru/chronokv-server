from __future__ import annotations

from collections.abc import Iterator
import json
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from chronokv_server.api.errors import register_error_handlers
from chronokv_server.api.routes_chat import build_chat_router
from chronokv_server.contracts import (
    Citation,
    CollectionNotFoundError,
    QueryResult,
    QueryTelemetry,
    StreamChunk,
)


def _telemetry(tokens: int = 2) -> QueryTelemetry:
    return QueryTelemetry(
        execution_path="chronokv_bridge",
        mode="balanced",
        bridge_ratio=0.15,
        pages_selected=6,
        pages_available=12,
        ttft_ms=1.0,
        decode_ms=2.0,
        total_ms=3.0,
        tokens_generated=tokens,
        kv_bytes_loaded=64,
    )


_CITATION = Citation(doc_id="budget", title="Budget", page_idx=0, score=0.9, text_preview="quota")


class FakeEngine:
    """Implements the query and stream_query surface the route uses, with canned output."""

    def __init__(self, pieces: list[str], *, missing_collection: bool = False) -> None:
        self._pieces = pieces
        self._missing = missing_collection
        self.calls: list[dict[str, Any]] = []

    def query(self, collection_id: str, user_query: str, **kwargs: Any) -> QueryResult:
        self.calls.append({"collection_id": collection_id, "user_query": user_query, **kwargs})
        if self._missing:
            raise CollectionNotFoundError(collection_id)
        return QueryResult(
            text="".join(self._pieces),
            token_ids=list(range(len(self._pieces))),
            citations=[_CITATION],
            telemetry=_telemetry(tokens=len(self._pieces)),
        )

    def stream_query(self, collection_id: str, user_query: str, **kwargs: Any) -> Iterator[StreamChunk]:
        self.calls.append({"collection_id": collection_id, "user_query": user_query, **kwargs})
        if self._missing:
            raise CollectionNotFoundError(collection_id)
        for i, piece in enumerate(self._pieces):
            yield StreamChunk(token_id=i, text_delta=piece)
        yield StreamChunk(
            token_id=None,
            text_delta="",
            is_final=True,
            citations=[_CITATION],
            telemetry=_telemetry(tokens=len(self._pieces)),
        )

    def build_query_prompt(self, user_query: str, **kwargs: Any) -> str:
        return user_query


@pytest.fixture
def make_client():
    def _make(engine: FakeEngine) -> TestClient:
        app = FastAPI()
        register_error_handlers(app)
        app.include_router(build_chat_router(engine))
        return TestClient(app)

    return _make


def _body(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": "mock-qwen3",
        "collection_id": "finance",
        "messages": [{"role": "user", "content": "What is the quota?"}],
    }
    body.update(overrides)
    return body


def _sse_events(text: str) -> list[str]:
    return [ln for ln in text.split("\n") if ln.strip()]


def test_missing_user_message_returns_400(make_client) -> None:
    client = make_client(FakeEngine(["a"]))
    r = client.post("/v1/chat/completions", json=_body(messages=[{"role": "system", "content": "be brief"}]))
    assert r.status_code == 400


def test_blank_user_message_returns_400_for_stream_too(make_client) -> None:
    client = make_client(FakeEngine(["a"]))
    r = client.post("/v1/chat/completions", json=_body(messages=[{"role": "user", "content": "   "}], stream=True))
    assert r.status_code == 400


def test_last_user_message_is_query_and_system_messages_become_instruction(make_client) -> None:
    engine = FakeEngine(["ok"])
    client = make_client(engine)
    messages = [
        {"role": "system", "content": "Answer in one line."},
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "first answer"},
        {"role": "system", "content": "Cite pages."},
        {"role": "user", "content": "second question"},
    ]
    r = client.post("/v1/chat/completions", json=_body(messages=messages, top_k=3, mode="fast"))
    assert r.status_code == 200
    call = engine.calls[0]
    assert call["user_query"] == "second question"
    assert call["system_instruction"] == "Answer in one line.\nCite pages."
    assert call["top_k"] == 3
    assert call["mode"] == "fast"


def test_non_stream_returns_chat_completion_with_citations_and_telemetry(make_client) -> None:
    client = make_client(FakeEngine(["Quota ", "is 5."]))
    r = client.post("/v1/chat/completions", json=_body())
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "mock-qwen3"
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "Quota is 5."}
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["chronokv_telemetry"]["execution_path"] == "chronokv_bridge"
    assert body["chronokv_citations"][0]["doc_id"] == "budget"


def test_non_stream_finish_reason_is_length_at_max_tokens(make_client) -> None:
    client = make_client(FakeEngine(["a", "b"]))
    r = client.post("/v1/chat/completions", json=_body(max_tokens=2))
    assert r.json()["choices"][0]["finish_reason"] == "length"


def test_include_citations_false_omits_citations_non_stream(make_client) -> None:
    client = make_client(FakeEngine(["x"]))
    body = client.post("/v1/chat/completions", json=_body(include_citations=False)).json()
    assert "chronokv_citations" not in body
    assert "chronokv_telemetry" in body


def test_unknown_collection_returns_404_non_stream(make_client) -> None:
    client = make_client(FakeEngine(["x"], missing_collection=True))
    r = client.post("/v1/chat/completions", json=_body())
    assert r.status_code == 404


def test_unknown_collection_returns_404_before_stream_starts(make_client) -> None:
    client = make_client(FakeEngine(["x"], missing_collection=True))
    r = client.post("/v1/chat/completions", json=_body(stream=True))
    assert r.status_code == 404
    assert "text/event-stream" not in r.headers.get("content-type", "")


def test_stream_emits_data_framed_events_ending_with_done(make_client) -> None:
    client = make_client(FakeEngine(["Quota ", "is ", "5."]))
    with client.stream("POST", "/v1/chat/completions", json=_body(stream=True)) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        lines = _sse_events(r.read().decode())

    assert lines, "stream produced no events"
    assert all(ln.startswith("data: ") for ln in lines)
    assert lines[-1] == "data: [DONE]"
    assert lines.count("data: [DONE]") == 1

    payloads = [json.loads(ln[len("data: ") :]) for ln in lines[:-1]]
    assert all(p["object"] == "chat.completion.chunk" for p in payloads)
    deltas = [p["choices"][0]["delta"]["content"] for p in payloads if "content" in p["choices"][0]["delta"]]
    assert "".join(deltas) == "Quota is 5."


def test_stream_final_chunk_carries_citations_and_telemetry(make_client) -> None:
    client = make_client(FakeEngine(["a", "b"]))
    with client.stream("POST", "/v1/chat/completions", json=_body(stream=True)) as r:
        lines = _sse_events(r.read().decode())
    payloads = [json.loads(ln[len("data: ") :]) for ln in lines if ln != "data: [DONE]"]
    final = payloads[-1]
    assert final["choices"][0]["finish_reason"] == "stop"
    assert final["chronokv_telemetry"]["tokens_generated"] == 2
    assert final["chronokv_citations"][0]["doc_id"] == "budget"
    assert all("chronokv_telemetry" not in p for p in payloads[:-1])


def test_stream_include_citations_false_omits_citations(make_client) -> None:
    client = make_client(FakeEngine(["a"]))
    with client.stream("POST", "/v1/chat/completions", json=_body(stream=True, include_citations=False)) as r:
        lines = _sse_events(r.read().decode())
    final = json.loads(lines[-2][len("data: ") :])
    assert "chronokv_citations" not in final
    assert "chronokv_telemetry" in final
