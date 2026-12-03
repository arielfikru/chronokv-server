"""Mock ChronoKV system and page records shared by unit tests."""

from __future__ import annotations

import torch
from chronokv import (
    BGE4SpanRouter,
    ChronoKVConfig,
    ChronoKVSystem,
    MockTokenizer,
    PageRecord,
    TinyMockCausalLM,
    encode_text,
)
from fastapi import FastAPI

from chronokv_server.api.errors import DuplicateError, register_error_handlers
from chronokv_server.api.schemas import CollectionCreate, DocumentIn, DocumentUpdate
from chronokv_server.contracts import CollectionNotFoundError, DocumentNotFoundError


def make_mock_system(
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


def make_page_record(
    sys_ckv: ChronoKVSystem,
    tok: MockTokenizer,
    text: str,
    *,
    page_id: int = 0,
    version_id: int = 0,
    arrival_ts: tuple[int, int] = (0, 0),
) -> PageRecord:
    token_ids = encode_text(text, tok)
    record, _timings = sys_ckv.encode_page_record(
        token_ids,
        page_id=page_id,
        version_id=version_id,
        arrival_ts=arrival_ts,
    )
    return record


def make_error_test_app(collections: dict[str, set[str]] | None = None) -> FastAPI:
    """Stub routes that raise the real errors, for error-mapping tests only.

    `collections` maps collection_id to its doc_ids and is mutated by the POST
    and DELETE routes. A document POST body without doc_id uses its title as the id.
    """
    state: dict[str, set[str]] = collections if collections is not None else {}
    app = FastAPI()
    register_error_handlers(app)

    @app.post("/v1/collections", status_code=201)
    def create_collection(body: CollectionCreate) -> dict[str, str]:
        if body.collection_id in state:
            raise DuplicateError(f"collection {body.collection_id!r} already exists")
        state[body.collection_id] = set()
        return {"collection_id": body.collection_id}

    @app.get("/v1/collections/{col}/documents")
    def list_documents(col: str) -> dict[str, list[str]]:
        return {"doc_ids": sorted(_collection_docs(state, col))}

    @app.post("/v1/collections/{col}/documents", status_code=201)
    def ingest_document(col: str, body: DocumentIn) -> dict[str, str]:
        docs = _collection_docs(state, col)
        doc_id = body.doc_id or body.title
        if doc_id in docs:
            raise DuplicateError(f"document {doc_id!r} already exists in collection {col!r}")
        docs.add(doc_id)
        return {"doc_id": doc_id}

    @app.put("/v1/collections/{col}/documents/{doc_id}")
    def update_document(col: str, doc_id: str, body: DocumentUpdate) -> dict[str, str]:
        _require_document(state, col, doc_id)
        return {"doc_id": doc_id}

    @app.delete("/v1/collections/{col}/documents/{doc_id}")
    def delete_document(col: str, doc_id: str) -> dict[str, str]:
        _require_document(state, col, doc_id)
        state[col].discard(doc_id)
        return {"doc_id": doc_id}

    return app


def _collection_docs(state: dict[str, set[str]], col: str) -> set[str]:
    if col not in state:
        raise CollectionNotFoundError(f"collection {col!r} does not exist")
    return state[col]


def _require_document(state: dict[str, set[str]], col: str, doc_id: str) -> None:
    if doc_id not in _collection_docs(state, col):
        raise DocumentNotFoundError(f"document {doc_id!r} not found in collection {col!r}")
