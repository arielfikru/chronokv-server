# SPEC.md — ChronoKV Server (`v0.1`) Technical Specification

## 1. System Overview

`chronokv-server` is a self-hosted, KV-native Live Enterprise RAG server wrapping the frozen-LLM `ChronoKVSystem` engine from `../chronokv-research`.

```text
Client / UI
   │  REST CRUD (ingest/patch/delete) + OpenAI /v1/chat/completions (SSE)
   ▼
FastAPI Layer (src/chronokv_server/api/)
   │
   ├── DocumentManager (src/chronokv_server/ingest/)
   │     • Parse TXT / MD / PDF -> tokenize -> 256-token sanitized pages
   │     • SHA-256 content_hash per page -> O(1) page diff on PUT
   │
   ├── PersistentPageStore (src/chronokv_server/store/)
   │     • SQLite metadata (collections, documents, pages, model_lock)
   │     • Disk .ckv binary files (layer_blobs + bge_keys + header)
   │     • In-memory LRU hot cache (pinned host RAM when CUDA available)
   │
   └── LiveRAGEngine (src/chronokv_server/engine/)
         • Wraps chronokv.ChronoKVSystem (READ-ONLY ML core)
         • BGE 4-span retrieval across active collection pages
         • Guardrail router: chronokv_bridge | raw_short_bypass | raw_exact_mode
         • Token-by-token streaming decode with DynamicCache & stop-token handling
         • Real wall-clock/CUDA telemetry + page-level citations
```

All shared dataclasses, enums, errors, and Protocols are defined in **`src/chronokv_server/contracts.py`** (READ-ONLY). Every module MUST conform to those exact types and method signatures.

---

## 2. Module Specifications

### 2.1 `store/page_store.py` (`PersistentPageStore`) — Milestone T1

**Responsibilities:**
- Persist `PageRecord` objects (`BitPackedKVPage` + `bge_keys` + `version_id` + `mutated_span_ranges`) to disk and manage an in-memory LRU cache.
- Maintain a SQLite database at `<data_dir>/metadata.sqlite3` with tables:
  - `store_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL)` — stores `schema_version`, `model_id`, `prompt_family`, `config_hash` (SHA-256 of `(page_size, k_bits, v_bits, g_k, g_v, prompt_family)`).
  - `collections(collection_id TEXT PRIMARY KEY, name TEXT, created_at REAL)`
  - `documents(doc_id TEXT PRIMARY KEY, collection_id TEXT, title TEXT, source_uri TEXT, metadata_json TEXT, updated_at REAL)`
  - `pages(page_key TEXT PRIMARY KEY, collection_id TEXT, doc_id TEXT, page_idx INTEGER, internal_page_id INTEGER, content_hash TEXT, text_preview TEXT, valid_len INTEGER, version_id INTEGER, ckv_relpath TEXT, nbytes_kv_packed INTEGER, updated_at REAL)`
- **Model Lock Invariant:**
  - On first initialization of an empty `data_dir`, write `model_id` and `config_hash` into `store_meta`.
  - On subsequent opens, compare requested `(model_id, config_hash)` against `store_meta`. If either differs, **MUST raise `ModelMismatchError`** (defined in `contracts.py`). Never silently overwrite or load mismatched KV pages!
- **Binary `.ckv` Serialization Format:**
  - Store each page atomically (write to `.tmp` then `os.replace`) at `<data_dir>/blobs/<collection_id>/<page_key>.ckv`.
  - Binary layout MUST preserve `BitPackedKVPage.layer_blobs` verbatim (compact `uint8` `[L, layer_stride]` buffer, NOT dequantized BF16/FP32!), plus `layer_offsets`, tensor shapes, `k_bits`/`v_bits`/`g_k`/`g_v`, `token_ids`, `valid_len`, `bge_keys`, `version_id`, `mutated_span_ranges`, and a magic header (`b"CKV1"`) + JSON metadata header.
  - On load (`load_page_record`), reconstruct `BitPackedKVPage` with **zero-copy views** sliced directly from `layer_blobs` (matching `BitPackedKVPage.clone_distinct_host_buffer` in `chronokv/quant_store.py`):
    - `k_scale = lb[:, 0:o1].view(torch.float16).unflatten(1, k_scale_shape[1:])`
    - `k_min   = lb[:, o1:o2].view(torch.float16).unflatten(1, k_min_shape[1:])`
    - `v_scale = lb[:, o2:o3].view(torch.float16).unflatten(1, v_scale_shape[1:])`
    - `v_min   = lb[:, o3:o4].view(torch.float16).unflatten(1, v_min_shape[1:])`
    - `k_packed = lb[:, o4:o5]`
    - `v_packed = lb[:, o5:o6]`
    - Verify `k_scale.data_ptr() == lb.data_ptr()`!
    - Pin `layer_blobs` when `pin_host_memory=True and torch.cuda.is_available()`.
- **LRU Hot Pool:**
  - Configurable `max_ram_bytes` (default e.g. `4 GiB` or passed in `EngineConfig`). Evict least-recently-used `PageRecord` from RAM when over budget; reload transparently from `.ckv` on cache miss.

---

### 2.2 `ingest/document_manager.py` (`DocumentManager`) — Milestone T2

**Responsibilities:**
- Parse plain text / Markdown (and PDF via optional `pypdf` when installed).
- Tokenize text using `chronokv.encode_text(text, tokenizer)` and split into fixed-size pages of at most `cfg.page_size` tokens (reserving space for the `"\n\n"` separator added by `chronokv.sanitize_page_tokens`).
  - Every page MUST pass through `chronokv.sanitize_page_tokens(chunk_ids, tokenizer, max_len=cfg.page_size, ensure_sep=True)` so NO EOS/PAD token ever enters a KV page.
  - Compute deterministic `content_hash = sha256(json.dumps(sanitized_ids).encode()).hexdigest()` per page.
- **`ingest_document(collection_id, doc_id, title, content, metadata)`**:
  - Encode each page once via `system.encode_page_record(page_id=..., raw_token_ids=sanitized_ids)`.
  - Save both SQLite metadata and `.ckv` blob via `PersistentPageStore`.
  - Return `DocumentPatchResult(doc_id=..., pages_total=N, pages_encoded=N, pages_updated=0, pages_reused=0, pages_deleted=0, elapsed_ms=...)`.
- **`update_document(collection_id, doc_id, title, content, metadata)` ($O(1)$ Page-Diffing)**:
  - Chunk and sanitize the new `content` into `new_pages: list[list[int]]` with hashes `[h_0, h_1, ..., h_{M-1}]`.
  - Fetch existing ordered pages `[old_0, ..., old_{K-1}]` for `doc_id`.
  - For each index `i` in `0 .. max(M, K) - 1`:
    - **Unchanged (`i < M and i < K and new_hash == old.content_hash`):** DO NOT call `encode_page_record`! Keep existing `PageRecord`, `version_id`, and `.ckv` untouched. Increment `pages_reused`.
    - **Modified (`i < M and i < K and new_hash != old.content_hash`):**
      - Compute local token diff range `(start_tok, end_tok)` between `old.token_ids` and `new_ids` (matching `ChronoKVSystem.update_page` semantics).
      - Call `system.encode_page_record(page_id=old.internal_page_id, raw_token_ids=new_ids, version_id=old.version_id + 1, mutated_span_ranges=diff_ranges)` (or call `system.update_page` on an in-memory `ChronoBook` wrapper).
      - Persist updated `.ckv` + SQLite row. Increment `pages_updated`.
    - **Appended (`i >= K and i < M`):** Encode new page, persist, increment `pages_encoded`.
    - **Truncated (`i >= M and i < K`):** Delete excess page from RAM, SQLite, and `.ckv` file on disk. Increment `pages_deleted`.
  - Return accurate `DocumentPatchResult` with real wall-clock `elapsed_ms`.
- **`delete_document(collection_id, doc_id)`**:
  - Delete all pages of `doc_id` from RAM cache, SQLite, and disk `.ckv` files. Return count of deleted pages.

---

### 2.3 `engine/runtime.py` (`LiveRAGEngine`) — Milestone T3

**Responsibilities:**
- Own a single `ChronoKVSystem` instance (frozen LLM + tokenizer + `BGE4SpanRouter`) and a `PersistentPageStore`, guarded by an `asyncio.Lock` / `threading.Lock` so concurrent GPU calls never race.
- **Prompt Framing (Single-BOS Symmetry):**
  - Use `chronokv.build_prompt_framing(cfg.prompt_family)` so cached pages always follow `[SINK | P_0 | ... | P_{k-1}]` and the query suffix starts with `framing.close_system_prefix` + formatted user turn (with optional custom `system_instruction` placed cleanly without adding a second `<|begin_of_text|>` / BOS token!).
- **Mode & Guardrail Routing:**
  - Supported `ChronoKVMode`:
    - `"fast"` → `bridge_ratio = 0.05`
    - `"balanced"` (default) → `bridge_ratio = 0.15`
    - `"exact"` → force raw-text prefill (`execution_path = "raw_exact_mode"`)
  - Retrieval:
    - Score all pages in `collection_id` via `BGE4SpanRouter` (reusing stored 4-span `bge_keys` from `PageRecord`s, computing `q_bge` once per query).
    - Select top-`top_k` pages (preserving document/page metadata for citations).
  - Execution decision:
    1. If `mode == ChronoKVMode.EXACT` → `execution_path = "raw_exact_mode"`.
    2. Else if `len(selected_pages) <= engine_cfg.short_context_threshold` (default `4`) → `execution_path = "raw_short_bypass"`.
    3. Else → `execution_path = "chronokv_bridge"` (MUST execute `ChronoKVSystem`'s `assemble_and_bridge_kv` / `apply_query_fused_bridge_and_prefill` / `decode_with_query_fused_bridge` path — NEVER raw text!).
- **Streaming & Sampling Decode (`stream_query` + `query`)**:
  - `stream_query(...)` yields `StreamChunk(token_id, text_delta, is_final, citations, telemetry)`.
  - For `chronokv_bridge`:
    1. Assemble Pre-RoPE `4K2V` pages (`assemble_and_bridge_kv` or `decode_with_query_fused_bridge` prefill stage) + single-pass `apply_query_fused_bridge_and_prefill(..., populate_cache=True)` to obtain `first_logits` and populated `DynamicCache`.
    2. Record real `ttft_ms` right after first token is selected (with CUDA sync on GPU).
    3. Loop up to `max_tokens - 1` decode steps using the populated `DynamicCache`, selecting next token via greedy (`temperature == 0.0`) or top-p/temperature sampling (`temperature > 0.0`), stopping immediately on any ID in `chronokv.system.get_stop_token_ids(tokenizer)`.
    4. Yield incremental decoded text deltas cleanly.
    5. Final chunk carries `citations: list[Citation]` (each with `doc_id`, `title`, `page_idx`, `score`, `text_preview`) and `telemetry: QueryTelemetry`.
  - **Strict Parity Requirement:** At `temperature=0.0`, the concatenated token IDs emitted by `stream_query` MUST be **100% identical** to non-streaming greedy `query` and to `ChronoKVSystem.decode_with_query_fused_bridge` on the identical prompt and pages!

---

### 2.4 `api/app.py` & `cli.py` — Milestone T4

**HTTP Endpoints (FastAPI):**
- `GET /v1/health` → `{status, model_id, device, mock_mode, collections_count, pages_count, ram_cache_bytes}`
- `POST /v1/collections` → create collection `{collection_id, name}`
- `GET /v1/collections` → list collections + page/doc counts
- `POST /v1/collections/{collection_id}/documents` → ingest `{doc_id?, title, content, metadata?}` (also support multipart file upload for `.txt`, `.md`, `.pdf`) → returns `DocumentPatchResult`
- `PUT /v1/collections/{collection_id}/documents/{doc_id}` → $O(1)$ diff-patch `{title?, content, metadata?}` → returns `DocumentPatchResult`
- `GET /v1/collections/{collection_id}/documents` → list docs + page counts + updated_at
- `DELETE /v1/collections/{collection_id}/documents/{doc_id}` → delete doc & `.ckv` blobs → `{doc_id, pages_deleted}`
- `POST /v1/chat/completions` → OpenAI-compatible request:
  - Standard fields: `model`, `messages`, `temperature`, `top_p`, `max_tokens`, `stream`
  - ChronoKV extension fields: `collection_id`, `top_k` (default `8`), `mode` (`"fast" | "balanced" | "exact"`, default `"balanced"`), `include_citations` (default `true`)
  - Non-streaming response: standard OpenAI `chat.completion` JSON + top-level `chronokv_citations` and `chronokv_telemetry`.
  - Streaming (`stream: true`): `text/event-stream` OpenAI `chat.completion.chunk` SSE events, with final chunk before `[DONE]` carrying `chronokv_citations` and `chronokv_telemetry`.

**CLI (`chronokv_server/cli.py`):**
- `chronokv-server serve --model qwen3_8b --data-dir ./data --host 0.0.0.0 --port 8000`
- Supports `--mock` flag (CPU-only `TinyMockCausalLM` + `MockTokenizer` + `BGE4SpanRouter(is_mock=True)`) for zero-GPU local development and testing.

---

### 2.5 `web/` Live Playground UI & `Dockerfile.cuda` — Milestone T5

- Lightweight single-page static HTML/JS/CSS served at `/` by FastAPI (no heavy Node build step required):
  - Collection & Document sidebar (upload/paste doc, view page count & `4K2V` size).
  - **Live Page Editor**: edit any paragraph of a doc → click **Live Patch ($O(1)$)** → shows `Updated X / N pages in Y ms (Reused Z pages)`.
  - **Live Query & Telemetry Panel**: streaming answer, citations, mode selector (`fast` / `balanced` / `exact`), and telemetry badges (`execution_path`, `ttft_ms`, `decode_ms`, `pages_reused`, `4K2V bytes`).
- `Dockerfile.cuda`: clean CUDA 12.x + Python 3.12 container ready for NVIDIA L4 / RTX 4090 / A100.
