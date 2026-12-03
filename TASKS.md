# TASKS.md — Ordered Milestones for Claude Code

Complete ONE task at a time. Run the verification command at the end of each task and confirm exit code `0` before moving to the next task.

---

## Task T1: Persistent `4K2V` `.ckv` Store & Model Lock

**Goal:** Implement `src/chronokv_server/store/page_store.py` (`PersistentPageStore`) matching `PersistentPageStoreProtocol` in `src/chronokv_server/contracts.py`.

**Deliverables:**
- SQLite metadata tables (`store_meta`, `collections`, `documents`, `pages`) with atomic transactions.
- `model_id + config_hash` lock verification raising `ModelMismatchError` on mismatch.
- Compact binary `.ckv` serialization (`CKV1` header) saving `BitPackedKVPage.layer_blobs` + `bge_keys` + metadata atomically (`.tmp` → `os.replace`) and restoring **zero-copy views** (`k_scale.data_ptr() == layer_blobs.data_ptr()`).
- In-memory LRU hot cache bounded by `max_ram_bytes` with automatic reload from `.ckv`.
- Export `PersistentPageStore` from `src/chronokv_server/store/__init__.py`.

**Verify:**
```bash
python3 scripts/verify_invariants.py --stage t1
```

---

## Task T2: Document Ingest, Sanitized Chunking & $O(1)$ Page Differ

**Goal:** Implement `src/chronokv_server/ingest/document_manager.py` (`DocumentManager`) matching `DocumentManagerProtocol` in `src/chronokv_server/contracts.py`.

**Deliverables:**
- Text / Markdown (and optional PDF via `pypdf`) loader.
- Tokenization via `chronokv.encode_text` + 256-token chunking + mandatory `chronokv.sanitize_page_tokens(..., max_len=cfg.page_size, ensure_sep=True)` + per-page SHA-256 `content_hash`.
- `ingest_document`: encodes all pages via `system.encode_page_record(...)` and saves to `PersistentPageStore`.
- `update_document`: diffs page hashes; ONLY re-encodes changed/new pages (calling `encode_page_record` with `version_id + 1` and computed `mutated_span_ranges`); keeps unchanged pages untouched; deletes truncated pages from RAM, SQLite, and `.ckv` disk files.
- `delete_document`: deletes all pages from RAM, SQLite, and `.ckv` disk files.
- Export `DocumentManager` from `src/chronokv_server/ingest/__init__.py`.

**Verify:**
```bash
python3 scripts/verify_invariants.py --stage t2
```

---

## Task T3: Streaming ChronoKV Runtime, Guardrails & Citations

**Goal:** Implement `src/chronokv_server/engine/runtime.py` (`LiveRAGEngine`) matching `LiveRAGEngineProtocol` in `src/chronokv_server/contracts.py`.

**Deliverables:**
- Wraps `chronokv.ChronoKVSystem` + `PersistentPageStore` with single-writer/GPU concurrency lock.
- Single-BOS prompt builder using `chronokv.build_prompt_framing(prompt_family)`.
- BGE 4-span top-`k` retrieval over active pages in a collection (reusing cached `PageRecord.bge_keys`).
- Strict execution router:
  - `mode == "exact"` → `"raw_exact_mode"`
  - `len(selected_pages) <= short_context_threshold` → `"raw_short_bypass"`
  - otherwise → `"chronokv_bridge"` (real `4K2V` + single-pass `Bridge-KV` via `ChronoKVSystem`, NEVER raw text!).
- `stream_query` & `query`: real token-by-token streaming from `DynamicCache`, greedy (`temperature=0.0`) + top-p/temperature sampling, stop tokens via `get_stop_token_ids`, exact greedy token parity with `ChronoKVSystem.decode_with_query_fused_bridge`, real wall-clock/CUDA `ttft_ms` and `decode_ms`, and page-level citations.
- Export `LiveRAGEngine` from `src/chronokv_server/engine/__init__.py`.

**Verify:**
```bash
python3 scripts/verify_invariants.py --stage t3
```

---

## Task T4: FastAPI OpenAI-Compatible Server & CLI

**Goal:** Implement `src/chronokv_server/api/app.py` (`create_app`) and `src/chronokv_server/cli.py`.

**Deliverables:**
- `create_app(engine, doc_manager, store)` FastAPI factory supporting both real GPU mode and `--mock` CPU mode.
- All endpoints from `SPEC.md` §2.4 (`/v1/health`, `/v1/collections`, `/v1/collections/{col}/documents` POST/PUT/GET/DELETE, `/v1/chat/completions` non-streaming + SSE streaming with `chronokv_citations` & `chronokv_telemetry`).
- CLI `chronokv-server serve --model ... --data-dir ... --mock`.
- Export `create_app` from `src/chronokv_server/api/__init__.py`.

**Verify:**
```bash
python3 scripts/verify_invariants.py --stage t4
```

---

## Task T5: Live Demo Playground UI & `Dockerfile.cuda`

**Goal:** Build the single-page Live Demo Playground UI (`web/index.html`, mounted at `/` by FastAPI) and production `Dockerfile.cuda`.

**Deliverables:**
- Clean dark-mode single-page playground in `web/` (vanilla HTML/CSS/JS, zero build tools):
  - Upload/paste document, view pages & `4K2V` footprint.
  - Edit any text & click **Live Patch ($O(1)$)** with live `pages_updated / pages_reused / elapsed_ms` readout.
  - Streaming chat panel with mode switcher (`fast`, `balanced`, `exact`), clickable citations, and real-time telemetry bar.
- `Dockerfile.cuda` targeting NVIDIA L4 / RTX 4090 / A100 with Python 3.12 + CUDA PyTorch.
- Run final full audit:

**Verify:**
```bash
python3 scripts/verify_invariants.py --stage all
pytest -q
ruff check src tests
```
