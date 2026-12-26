from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from typing import Any

import torch

import chronokv.bridge_kv as bkv_mod
from chronokv import ChronoKVConfig, ChronoKVSystem, PageRecord, encode_text
from chronokv.system import get_stop_token_ids
from chronokv_server.contracts import (
    Citation,
    ChronoKVMode,
    CollectionNotFoundError,
    DocumentNotFoundError,
    EngineConfig,
    PageMeta,
    PersistentPageStoreProtocol,
    QueryResult,
    QueryTelemetry,
    StreamChunk,
)
from chronokv_server.engine import decode as decode_mod
from chronokv_server.engine import guardrail
from chronokv_server.engine import prompt as prompt_mod


class LiveRAGEngine:
    """Retrieval, routing, and streaming decode over one ChronoKVSystem.

    A single lock serializes queries because the ChronoKV system holds one LLM and one
    set of KV scratch state. stream_query holds it until the generator finishes or closes.
    """

    def __init__(
        self,
        system: ChronoKVSystem,
        store: PersistentPageStoreProtocol,
        engine_cfg: EngineConfig,
        cfg: ChronoKVConfig,
        *,
        sampling_seed: int | None = None,
    ) -> None:
        if engine_cfg.short_context_threshold < 0:
            raise ValueError("short_context_threshold must be >= 0")
        if cfg.prompt_family != system.cfg.prompt_family:
            raise ValueError(
                f"prompt_family mismatch: cfg={cfg.prompt_family!r} system={system.cfg.prompt_family!r}"
            )
        self._system = system
        self._store = store
        self._engine_cfg = engine_cfg
        self._sampling_seed = sampling_seed
        self._lock = threading.Lock()

    @property
    def system(self) -> ChronoKVSystem:
        return self._system

    def build_query_prompt(
        self,
        user_query: str,
        *,
        system_instruction: str = "",
        include_bos: bool = False,
    ) -> str:
        return prompt_mod.build_query_prompt(
            self._system.framing,
            user_query,
            system_instruction=system_instruction,
            include_bos=include_bos,
        )

    def stream_query(
        self,
        collection_id: str,
        user_query: str,
        *,
        top_k: int = 8,
        mode: ChronoKVMode | str = ChronoKVMode.BALANCED,
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        system_instruction: str = "",
    ) -> Iterator[StreamChunk]:
        resolved_mode = ChronoKVMode(mode)
        with self._lock:
            yield from self._run(
                collection_id,
                user_query,
                top_k=top_k,
                mode=resolved_mode,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                system_instruction=system_instruction,
            )

    def query(
        self,
        collection_id: str,
        user_query: str,
        *,
        top_k: int = 8,
        mode: ChronoKVMode | str = ChronoKVMode.BALANCED,
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        system_instruction: str = "",
    ) -> QueryResult:
        # Consuming the stream keeps non-streaming and streaming greedy output identical by construction.
        token_ids: list[int] = []
        pieces: list[str] = []
        final: StreamChunk | None = None
        for chunk in self.stream_query(
            collection_id,
            user_query,
            top_k=top_k,
            mode=mode,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            system_instruction=system_instruction,
        ):
            if chunk.is_final:
                final = chunk
            elif chunk.token_id is not None:
                token_ids.append(chunk.token_id)
                pieces.append(chunk.text_delta)
        if final is None or final.telemetry is None:
            raise RuntimeError("stream_query ended without a final telemetry chunk")
        return QueryResult(
            text="".join(pieces),
            token_ids=token_ids,
            citations=list(final.citations),
            telemetry=final.telemetry,
        )

    def _run(
        self,
        collection_id: str,
        user_query: str,
        *,
        top_k: int,
        mode: ChronoKVMode,
        max_tokens: int,
        temperature: float,
        top_p: float,
        system_instruction: str,
    ) -> Iterator[StreamChunk]:
        device = self._system.device
        t_start = time.perf_counter()

        if not any(c["collection_id"] == collection_id for c in self._store.list_collections()):
            raise CollectionNotFoundError(f"collection {collection_id!r} does not exist")

        q_vec = self._system.router.encode_texts([user_query], is_query=True)
        scores: list[float] = []
        if hasattr(self._store, "load_collection_bge_keys"):
            metas, bge_tensors = self._store.load_collection_bge_keys(collection_id)
            if bge_tensors:
                page_vecs = torch.cat(bge_tensors, dim=1)  # [1, P, 4, D]
                scores = self._system.router.score_book(q_vec, page_vecs)[0].tolist()
            chosen = guardrail.top_k_pages(scores, top_k)
            sel_metas = [metas[i] for i in chosen]
            sel_records = [self._store.load_page_record(m.page_key) for m in sel_metas]
        else:
            metas = self._store.list_collection_pages(collection_id)
            records = [self._store.load_page_record(m.page_key) for m in metas]
            if records:
                page_vecs = torch.cat([r.bge_keys for r in records], dim=1)  # [1, P, 4, D]
                scores = self._system.router.score_book(q_vec, page_vecs)[0].tolist()
            chosen = guardrail.top_k_pages(scores, top_k)
            sel_metas = [metas[i] for i in chosen]
            sel_records = [records[i] for i in chosen]
        sel_scores = [scores[i] for i in chosen]

        threshold = self._engine_cfg.short_context_threshold
        path = guardrail.route_execution(mode, len(chosen), threshold)
        # Ratio actually applied: a single page gets no bridge even on the bridge path.
        applied_ratio = 0.0
        if path == "chronokv_bridge" and len(chosen) > 1:
            applied_ratio = guardrail.bridge_ratio_for(mode)

        tokenizer = self._system.tokenizer
        prompt_text = prompt_mod.build_query_prompt(
            self._system.framing, user_query, system_instruction=system_instruction
        )
        prompt_ids = encode_text(prompt_text, tokenizer)
        generator = torch.Generator(device=device)
        if self._sampling_seed is not None:
            generator.manual_seed(self._sampling_seed)
        else:
            generator.seed()

        if path == "chronokv_bridge":
            q_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            cache, first_logits, start_pos = self._prefill_bridge(
                sel_records, q_ids, user_query, q_vec, applied_ratio
            )
        else:
            cache, first_logits, start_pos = decode_mod.prefill_raw(
                self._system, [r.token_ids for r in sel_records], prompt_ids
            )

        stop_ids = get_stop_token_ids(tokenizer)
        tokens = decode_mod.decode_tokens(
            self._system,
            cache,
            first_logits,
            start_pos,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop_ids=stop_ids,
            generator=generator,
        )
        produced: list[int] = []
        text_so_far = ""
        ttft_ms = 0.0
        t_first = t_start
        for tok in tokens:
            if not produced:
                _sync_cuda(device)
                t_first = time.perf_counter()
                ttft_ms = (t_first - t_start) * 1000.0
            produced.append(tok)
            full_text = tokenizer.decode(produced, skip_special_tokens=True)
            delta = full_text[len(text_so_far):]
            text_so_far = full_text
            yield StreamChunk(token_id=tok, text_delta=delta)

        _sync_cuda(device)
        t_end = time.perf_counter()
        if not produced:
            ttft_ms = (t_end - t_start) * 1000.0

        telemetry = QueryTelemetry(
            execution_path=path,
            mode=mode.value,
            bridge_ratio=applied_ratio,
            pages_selected=len(chosen),
            pages_available=len(metas),
            ttft_ms=ttft_ms,
            decode_ms=(t_end - t_first) * 1000.0,
            total_ms=(t_end - t_start) * 1000.0,
            tokens_generated=len(produced),
            kv_bytes_loaded=sum(m.nbytes_kv_packed for m in sel_metas),
        )
        citations = self._citations(collection_id, sel_metas, sel_scores)
        yield StreamChunk(
            token_id=None,
            text_delta="",
            is_final=True,
            citations=citations,
            telemetry=telemetry,
        )

    def _prefill_bridge(
        self,
        records: list[PageRecord],
        q_ids: torch.Tensor,
        user_query: str,
        q_vec: torch.Tensor,
        bridge_ratio: float,
    ) -> tuple[Any, torch.Tensor, int]:
        # Mirrors ChronoKVSystem.decode_with_query_fused_bridge up to the first token. The
        # decode loop is shared through decode_tokens so sampling and streaming use one path.
        system = self._system
        cfg = system.cfg
        k_mem, v_mem, _ = system.assemble_and_bridge_kv(records, q_ids, enable_bridge=False)
        page_spans, full_mem_t, full_mem_cpu = system._build_page_spans_and_mem_ids(records)

        q_content_t: torch.Tensor | None = None
        if bridge_ratio > 0.0 and user_query.strip():
            qc_ids = encode_text(user_query.strip(), system.tokenizer)
            if qc_ids:
                q_content_t = torch.tensor([qc_ids], dtype=torch.long, device=system.device)

        _sync_cuda(system.device)
        _, first_logits, cache, _ = bkv_mod.apply_query_fused_bridge_and_prefill(
            system.llm,
            full_mem_t,
            q_ids,
            k_mem,
            v_mem,
            page_spans,
            cache_factory=system._new_empty_cache,
            bridge_ratio=bridge_ratio,
            min_tokens=cfg.bridge_min_tokens,
            max_tokens=(cfg.bridge_max_tokens if cfg.bridge_max_tokens > 0 else None),
            anchor_bonus=cfg.bridge_anchor_bonus,
            bge_span_weight=cfg.bridge_bge_span_weight,
            full_mem_ids_cpu=full_mem_cpu,
            query_content_token_ids=q_content_t,
            delimiter_token_ids=system._clause_delim_ids,
            page_bge_keys=system._collect_page_bge_keys(records) if bridge_ratio > 0.0 else None,
            query_bge_emb=q_vec if bridge_ratio > 0.0 else None,
            selection_mode="dual",
            use_flex_attention=cfg.use_flex_attention,
            inplace=True,
        )
        return cache, first_logits, int(k_mem.shape[2]) + int(q_ids.shape[1])

    def _citations(
        self,
        collection_id: str,
        metas: list[PageMeta],
        scores: list[float],
    ) -> list[Citation]:
        titles: dict[str, str] = {}
        out: list[Citation] = []
        for meta, score in zip(metas, scores, strict=True):
            if meta.doc_id not in titles:
                doc = self._store.get_document(collection_id, meta.doc_id)
                if doc is None:
                    raise DocumentNotFoundError(f"page {meta.page_key!r} references missing doc {meta.doc_id!r}")
                titles[meta.doc_id] = str(doc.get("title") or meta.doc_id)
            out.append(
                Citation(
                    doc_id=meta.doc_id,
                    title=titles[meta.doc_id],
                    page_idx=meta.page_idx,
                    score=float(score),
                    text_preview=meta.text_preview,
                )
            )
        return out


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
