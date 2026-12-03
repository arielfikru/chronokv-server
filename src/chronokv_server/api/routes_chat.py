"""OpenAI-compatible POST /v1/chat/completions backed by LiveRAGEngine, non-streaming and SSE."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from dataclasses import asdict
import json
import threading
import time
from typing import Any
import uuid

import anyio
from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool
from starlette.types import Receive, Scope, Send

from chronokv_server.api.schemas import ChatCompletionRequest
from chronokv_server.contracts import LiveRAGEngineProtocol, QueryResult, QueryTelemetry, StreamChunk


def build_chat_router(engine: LiveRAGEngineProtocol) -> APIRouter:
    router = APIRouter()

    @router.post("/v1/chat/completions")
    async def chat_completions(body: ChatCompletionRequest) -> Any:
        query = _last_user_message(body)
        if query is None:
            raise HTTPException(status_code=400, detail="messages must contain a non-empty user message")
        kwargs = _engine_kwargs(body)
        completion_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())

        if not body.stream:
            result = await run_in_threadpool(
                engine.query, body.collection_id, query, **kwargs
            )
            return JSONResponse(_completion_payload(completion_id, created, body, result))

        # The first chunk is pulled before the response starts, so a missing collection
        # still surfaces as a 404 instead of a 200 stream that breaks halfway.
        stream = _EngineStream(engine.stream_query(body.collection_id, query, **kwargs))
        try:
            first = await stream.next()
        except BaseException:
            await stream.aclose()
            raise
        return _SSEResponse(stream, _sse_events(first, stream, completion_id, created, body))

    return router


def _last_user_message(body: ChatCompletionRequest) -> str | None:
    for message in reversed(body.messages):
        if message.role == "user":
            return message.content if message.content.strip() else None
    return None


def _engine_kwargs(body: ChatCompletionRequest) -> dict[str, Any]:
    system_instruction = "\n".join(m.content for m in body.messages if m.role == "system")
    return {
        "top_k": body.top_k,
        "mode": body.mode,
        "max_tokens": body.max_tokens,
        "temperature": body.temperature,
        "top_p": body.top_p,
        "system_instruction": system_instruction,
    }


def _finish_reason(telemetry: QueryTelemetry, max_tokens: int) -> str:
    return "length" if telemetry.tokens_generated >= max_tokens else "stop"


def _telemetry_fields(
    body: ChatCompletionRequest, telemetry: QueryTelemetry, citations: list[Any]
) -> dict[str, Any]:
    fields: dict[str, Any] = {"chronokv_telemetry": asdict(telemetry)}
    if body.include_citations:
        fields["chronokv_citations"] = [asdict(c) for c in citations]
    return fields


def _completion_payload(
    completion_id: str, created: int, body: ChatCompletionRequest, result: QueryResult
) -> dict[str, Any]:
    telemetry = result.telemetry
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": body.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": result.text},
                "finish_reason": _finish_reason(telemetry, body.max_tokens),
            }
        ],
        # Prompt token count is not reported by the engine, so usage carries completion tokens only.
        "usage": {"completion_tokens": telemetry.tokens_generated},
        **_telemetry_fields(body, telemetry, result.citations),
    }


class _EngineStream:
    """Owns one engine stream_query generator and guarantees that it gets closed.

    Starlette does not close the body when the client disconnects, so the engine generator
    and the engine lock it holds would survive until a GC cycle. next() and close() share
    one lock, so a close waits for a token step still running on a worker thread.
    """

    def __init__(self, chunks: Iterator[StreamChunk]) -> None:
        self._chunks = chunks
        self._lock = threading.Lock()

    async def next(self) -> StreamChunk | None:
        return await run_in_threadpool(self._next)

    async def aclose(self) -> None:
        # Shielded so a cancelled request still releases the engine lock.
        with anyio.CancelScope(shield=True):
            await run_in_threadpool(self._close)

    def _next(self) -> StreamChunk | None:
        with self._lock:
            return next(self._chunks, None)

    def _close(self) -> None:
        with self._lock:
            self._chunks.close()


class _SSEResponse(StreamingResponse):
    def __init__(self, stream: _EngineStream, content: AsyncIterator[str]) -> None:
        super().__init__(content, media_type="text/event-stream")
        self._stream = stream

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._stream.aclose()


async def _sse_events(
    first: StreamChunk | None,
    stream: _EngineStream,
    completion_id: str,
    created: int,
    body: ChatCompletionRequest,
) -> AsyncIterator[str]:
    chunk = first
    while chunk is not None:
        if chunk.is_final:
            if chunk.telemetry is None:
                raise RuntimeError("final StreamChunk has no telemetry")
            finish = _finish_reason(chunk.telemetry, body.max_tokens)
            final = _chunk_payload(completion_id, created, body.model, {}, finish)
            final.update(_telemetry_fields(body, chunk.telemetry, chunk.citations))
            yield _sse_line(final)
        elif chunk.text_delta:
            yield _sse_line(_chunk_payload(completion_id, created, body.model, {"content": chunk.text_delta}, None))
        chunk = await stream.next()
    yield "data: [DONE]\n\n"


def _chunk_payload(
    completion_id: str,
    created: int,
    model: str,
    delta: dict[str, str],
    finish_reason: str | None,
) -> dict[str, Any]:
    return {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


def _sse_line(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload)}\n\n"
