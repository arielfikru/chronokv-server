# PLAN.md: chronokv-server v0.1 (scout output, Haiku 5.5)

Source of truth: SPEC.md, TASKS.md, CLAUDE.md, src/chronokv_server/contracts.py (read-only),
tests/test_ml_invariants.py (read-only), scripts/verify_invariants.py (read-only).

## 0. BLOCKER: test_t1 cannot pass against the locked ML core

tests/test_ml_invariants.py:test_t1_ckv_roundtrip_bit_exact_zero_copy_and_compact calls
`sys_ckv.encode_page_record(page_id=0, raw_token_ids=raw_ids, stage_on_cpu=True)` and then reads `rec.packed_kv`.
The real core (chronokv/system.py, ChronoKVSystem.encode_page_record) is:

    encode_page_record(self, page_token_ids: list[int], *, page_id=0, version_id=0, arrival_ts=(0,0),
                       bge_keys=None, stage_on_cpu=True, store_bf16=False) -> tuple[PageRecord, dict[str, float]]

So the test raises `TypeError: unexpected keyword argument 'raw_token_ids'` before any server code runs.
SPEC.md §2.2 repeats the same wrong keyword. No `raw_token_ids` symbol exists anywhere in chronokv-research.

- Fixing it from src/ is not possible without monkeypatching the core or the test helper (forbidden by CLAUDE.md).
- Editing the test is forbidden. The core is checksum-locked.
- Impact: `verify_invariants.py --stage t1` cannot exit 0. T2, T3, T4 tests do not call the core with this keyword
  (they go through DocumentManager / engine / app), so they are not blocked by this.
- Needs a user decision (see the report). Workers implement everything else for T1 now, using the real core signature.

## 1. Environment

- System python3 is 3.15.2 with no torch, no fastapi, no pypdf. Use a 3.12 venv:
  `cd /Users/ariel/workspace/chronokv-server && uv venv --python 3.12 .venv && source .venv/bin/activate`
- Install:
  `uv pip install -e "../chronokv-research" "fastapi>=0.115" "uvicorn[standard]>=0.32" "pydantic>=2.9" python-multipart numpy torch pytest httpx ruff pypdf`
  then `uv pip install -e ".[dev,pdf]"`.
- ../chronokv-research/pyproject.toml declares transformers, datasets, scipy, accelerate, safetensors, huggingface_hub.
  The mock path must not need them at import time; if an import of chronokv fails for lack of them, install them too.
- chronokv-server/pyproject.toml does NOT list `chronokv` in dependencies. Add the core as an editable install
  (`pip install -e ../chronokv-research`) and document it in README. verify_invariants.py injects both src dirs via PYTHONPATH.
- Recommend moving `pypdf>=5.0` from the `pdf` extra into `dev` as well. PDF unit tests must not skip.
- pyproject.toml must add `if __name__ == "__main__": main()` path support in cli.py (python -m chronokv_server.cli).

## 2. ML core facts (exact, from ../chronokv-research/src/chronokv, read-only)

Exports (chronokv/__init__.py `__all__`): ChronoKVSystem, ChronoKVConfig, BitPackedKVPage, BitPackedKVLayerView, PageRecord,
ChronoBook, BGE4SpanRouter, MockTokenizer, TinyMockCausalLM, PromptFraming, build_prompt_framing, sanitize_page_tokens,
get_forbidden_page_token_ids, encode_text, pack_uint4, pack_uint2, kivi_quantize_k_per_channel, kivi_quantize_v_per_token,
select_bridge_token_indices, apply_query_fused_bridge_and_prefill, StitchedPageSpan, format_qa_prompt, load_frozen_backbone_from_spec.

NOT exported at package level: `get_stop_token_ids`. Import it as `from chronokv.system import get_stop_token_ids`.

- `ChronoKVConfig` (chronokv/config.py:60, dataclass): page_size=256, span_size=16, k_bits=4, v_bits=2, g_k=256, g_v=32,
  prompt_family="qwen3-chatml", enable_bridge_kv=True, bridge_ratio=0.05, bridge_min_tokens=4, bridge_max_tokens=0,
  bridge_anchor_bonus=1.50, bridge_bge_span_weight=0.85, bridge_selection_mode="dual", use_triton_kernel=True,
  async_h2d_pipeline=True, enable_layer_pipelining=False, use_flex_attention=True, pin_host_memory=True.
- `build_prompt_framing(prompt_family: str = "qwen3-chatml") -> PromptFraming` (quant_store.py:22).
  `PromptFraming(prompt_family, sink_text, close_system_prefix)` (frozen dataclass).
  llama family: sink_text="<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nMemory:\n", close_system_prefix="<|eot_id|>".
  qwen (default): sink_text="<|im_start|>system\nMemory:\n", close_system_prefix="<|im_end|>\n".
- `sanitize_page_tokens(raw_ids: list[int], tokenizer, *, max_len: int = 256, ensure_sep: bool = True) -> list[int]` (quant_store.py:61).
  Strips pad/eos, appends encode("\n\n") separator, truncates to max_len. Asserts no forbidden id.
  The separator takes space: chunk the raw text at (page_size - len(sep_ids)) tokens, then sanitize, so pages are not truncated mid-separator.
- `get_forbidden_page_token_ids(tokenizer) -> set[int]` (quant_store.py:38): pad_token_id and eos_token_id.
- `encode_text(text: str, tokenizer) -> list[int]` (utils.py:14): tokenizer.encode(text, add_special_tokens=False).
- `get_stop_token_ids(tokenizer) -> set[int]` (system.py:65): eos ids plus convert_tokens_to_ids for "<|im_end|>", "<|eot_id|>", "<|end_of_text|>".
- `BitPackedKVPage` (quant_store.py:265, dataclass) fields in order:
  k_packed, k_scale, k_min, k_numel:int, k_codes_shape:tuple, k_orig_shape:tuple, k_bits:int, k_group_size:int,
  v_packed, v_scale, v_min, v_numel, v_codes_shape, v_orig_shape, v_bits, v_group_size,
  token_ids:list[int], valid_len:int, nbytes_kv_packed:int,
  packed_blob: Tensor|None=None, blob_offsets: 6-tuple|None=None, layer_blobs: Tensor|None=None (uint8 [L, layer_stride]),
  layer_offsets: 6-tuple|None=None. Property: num_layers = k_orig_shape[0].
  Methods: clone_distinct_host_buffer(*, pin_memory=True) (quant_store.py:576), layer_to_device, to_device.
  layer_offsets = (o1..o6): k_scale=[0:o1], k_min=[o1:o2], v_scale=[o2:o3], v_min=[o3:o4], k_packed=[o4:o5], v_packed=[o5:o6] (per SPEC §2.1).
- `PageRecord` (quant_store.py:853, dataclass): page_id:int, packed_kv: BitPackedKVPage, bge_keys: Tensor [1,1,4,384] BF16,
  version_id:int=0, arrival_ts:tuple[int,int]=(0,0), mutated_span_ranges:list[tuple[int,int]]=[], bf16_kv=None.
  Properties: token_ids -> packed_kv.token_ids, valid_len -> packed_kv.valid_len.
- `ChronoBook` (system.py:144): pages: list[PageRecord]; bge_matrix(device=None).
- `ChronoKVSystem(llm, tokenizer, router: BGE4SpanRouter, cfg: ChronoKVConfig, device="cpu")` (system.py:156).
  Attributes: framing, sink_ids: list[int], sink_len, num_layers, head_dim, num_kv_heads, kv_dtype, llm, tokenizer, router, cfg, device.
  Staticmethod `_new_empty_cache() -> Any` (DynamicCache factory, used as cache_factory).
  - `encode_page_record(self, page_token_ids: list[int], *, page_id=0, version_id=0, arrival_ts=(0,0), bge_keys=None,
     stage_on_cpu=True, store_bf16=False) -> tuple[PageRecord, dict[str,float]]`  (system.py:248). Returns a TUPLE. Does NOT set mutated_span_ranges.
  - `update_page(self, book: ChronoBook, page_idx: int, new_page_token_ids: list[int], *, mutated_local_range=None,
     stage_on_cpu=True, store_bf16=False) -> dict[str,float]`  (system.py:346). Calls encode_page_record once (version+1)
     and auto-computes mutated_span_ranges as [(lo, hi)] = common prefix/suffix diff of token ids. Replaces book.pages[page_idx].
  - `assemble_and_bridge_kv(self, selected_records: list[PageRecord], query_token_ids: Tensor, *, enable_bridge=None,
     bridge_ratio=None, question_text="", query_bge_emb=None, selection_mode=None) -> (k_mem, v_mem, dict)`  (system.py:480).
  - `decode_with_query_fused_bridge(self, selected_records, k_mem, v_mem, q_ids: Tensor, *, question_text="", query_bge_emb=None,
     bridge_ratio=None, selection_mode="dual", max_new_tokens=24, ignore_eos=False, inplace=True, use_flex_attention=None) -> (str, dict)`
     (system.py:741). Greedy-only reference path. This is the parity reference for T3.
  - `decode_from_assembled_kv(self, k_mem, v_mem, q_ids, *, max_new_tokens=24, ignore_eos=False, use_single_pass_engine=True) -> (str, dict)` (system.py:668).
  - `generate_raw_text(self, selected_page_token_ids: list[list[int]], question: str, *, history_prefix="", max_new_tokens=24,
     ignore_eos=False) -> (str, dict)` (system.py:1026). Non-streaming raw baseline. Allowed only for raw_short_bypass / raw_exact_mode.
  - Private, read before using: `_build_page_spans_and_mem_ids(selected_records) -> (page_spans, full_mem_t [1,T], full_mem_cpu list[int])`
    (system.py ~1000-1050), `_greedy_decode_from_cache(first_tok, cache, start_pos, *, max_new_tokens, ignore_eos) -> (str,int)` (system.py:547),
    `_build_cos_sin_table(total_len)` (system.py ~1000). A worker may read these to mirror the loop exactly, but must not change them.
- `apply_query_fused_bridge_and_prefill` (chronokv/bridge_kv.py:590), module-level function. Signature:
  `(llm, full_mem_token_ids: Tensor[1,T_mem], query_token_ids: Tensor[1,T_q], k_rot: Tensor[L,H_kv,T_mem,D], v_cat: Tensor[L,H_kv,T_mem,D],
    page_spans: list[StitchedPageSpan], *, cache_factory, bridge_ratio=0.05, min_tokens=4, max_tokens=None, anchor_bonus=1.50,
    bge_span_weight=0.85, explicit_bridge_indices=None, full_mem_ids_cpu=None, query_content_token_ids=None, delimiter_token_ids=None,
    page_bge_keys=None, query_bge_emb=None, selection_mode="dual", use_flex_attention=True, inplace=True, populate_cache=True)
    -> (first_tok:int, first_logits:Tensor, cache|None, stats:dict)`.
  Test T3 spies on the MODULE attribute `chronokv.bridge_kv.apply_query_fused_bridge_and_prefill`. The engine must look it up as
  `import chronokv.bridge_kv as bkv_mod; bkv_mod.apply_query_fused_bridge_and_prefill(...)` at call time, not a top-level from-import.
- `StitchedPageSpan` (bridge_kv.py:104), dataclass.
- `BGE4SpanRouter(model_name="BAAI/bge-small-en-v1.5", device="cpu", *, is_mock=False, num_spans=4)` (router.py:11).
  `is_mock=True` skips transformers entirely (deterministic _mock_embed). dim=384.
  `encode_texts(self, texts: list[str], *, is_query: bool = False, ...)` (router.py:66, remaining kwargs: read the file).
  Staticmethods: `max_span_similarity(page_a_spans, page_b_spans) -> (int, float)`, `score_book(q_vec, page_vecs)` (router.py:131).
  `route_top_k(query_text, page_keys_bf16, k=4, *, excluded_indices=None) -> (list[int], Tensor)` (router.py:141).
- `TinyMockCausalLM(vocab_size=2048, d_llm=128, num_layers=6, num_heads=4, num_kv_heads=2, *, use_qk_norm=False)` (mock_models.py:167).
- `MockTokenizer(vocab_size=2048)` (mock_models.py:262): pad_token_id=0, eos_token_id=1, bos_token_id=2, encode(text, add_special_tokens=False),
  decode(ids, skip_special_tokens=True), convert_tokens_to_ids(tok). Token ids are a sha256 hash of the piece with probing on collision,
  so they are stable across processes unless two pieces collide in the same process.
- `load_frozen_backbone_from_spec(spec: BackboneSpec, device="cuda") -> (llm, tokenizer, str)` (system.py:84). Real GPU path only; imports transformers lazily.
- `format_qa_prompt(...)` in system.py. Builds closed-query text; ChronoKVSystem.build_closed_query_prompt uses
  `framing.close_system_prefix + format_qa_prompt(...)`. Engine prompt builder should mirror this, not reinvent the framing.

NOT present in the core (do not look for them): `raw_token_ids` keyword, `encode_page_record` returning a bare PageRecord,
any sampling / top-p in the core (sampling must be implemented in chronokv_server), any PDF loader, any SQLite code.

BitPackedKVPage zero-copy restore: `lb[:, 0:o1].view(torch.float16).unflatten(1, k_scale_shape[1:])` gives data_ptr == lb.data_ptr()
because the slice starts at byte 0 and the last dim is contiguous. Keep the first slice starting at 0.

## 3. Immutable invariant tests (names and assertions)

Stage t1 (verify: `python3 scripts/verify_invariants.py --stage t1`):
- test_t1_ckv_roundtrip_bit_exact_zero_copy_and_compact: BLOCKED (see section 0). Its assertions, for when the blocker is resolved:
  store.save_page(meta, rec) -> store.evict_ram_cache() -> ram_cache_bytes()==0 -> load_page_record("sop:doc-1:0") gives
  layer_blobs torch.equal, bge_keys torch.equal, token_ids equal, version_id equal, k_scale.data_ptr()==layer_blobs.data_ptr(),
  k_bits==4, v_bits==2, exactly one *.ckv under tmp_path, its size <= layer_blobs.nbytes + bge_keys.nbytes + 16384.
  Note: meta.ckv_relpath is "blobs/sop/sop_doc-1_0.ckv" (relative to data_dir). Store must honour it. Page key contains ':'.
  Store must NOT write any other .ckv file for the store itself (metadata sqlite is fine).
- test_t1_model_id_and_config_hash_lock_enforced: PersistentPageStore(data_dir, model_id, cfg, pin_host_memory=False) first open OK;
  reopen with different model_id -> ModelMismatchError; reopen with cfg page_size=128 (different config_hash) -> ModelMismatchError.
  Store constructor must close its sqlite connection before raising.

Stage t2 (`--stage t2`):
- test_t2_strict_o1_page_update_only_encodes_mutated_page: 8-section doc, ingest -> pages_total>=6, pages_encoded==pages_total,
  spy on sys_ckv.encode_page_record count == pages_total. Every stored token id not in get_forbidden_page_token_ids; 1<=valid_len<=page_size.
  Then one mutated section -> update_document: encode_calls == 1, pages_updated==1, pages_reused==total-1, pages_deleted==0.
  Unchanged pages: same version_id and torch.equal layer_blobs. Mutated page: version_id+1 and len(mutated_span_ranges)>=1.
  delete_document returns pages_total; list_document_pages == []; rglob("*.ckv") == [].
  Note: the spy wraps encode_page_record on the INSTANCE. Calls via system.update_page also go through it, so 1 encode is still 1.

Stage t3 (`--stage t3`):
- test_t3_anti_bypass_routing_streaming_parity_and_framing:
  (1) build_query_prompt(q, system_instruction=...) for qwen has no "<|begin_of_text|>"; llama engine with include_bos=False has none either.
  (2) After ingesting 8 sections, query(top_k=6, BALANCED, max_tokens=12, temperature=0.0): execution_path=="chronokv_bridge",
      bridge_ratio==0.15, pages_selected==6, ttft_ms>0, kv_bytes_loaded>0, len(citations)==6, bridge_calls>=1, raw_calls==0.
      Spies: sys_ckv.generate_raw_text, sys_ckv.assemble_and_bridge_kv, sys_ckv.decode_with_query_fused_bridge,
      chronokv.bridge_kv.apply_query_fused_bridge_and_prefill. Bridge path must NOT call generate_raw_text.
  (3) stream_query(same args, temperature=0.0): concatenated token_id list == res.token_ids; final chunk is_final=True with telemetry.execution_path=="chronokv_bridge".
  (4) top_k=3 -> execution_path "raw_short_bypass".
  (5) mode=EXACT, top_k=6 -> "raw_exact_mode".
  Engine must make query() and stream_query() share one generator so greedy parity is structural.
  Engine must hold a lock for the whole generation (generator with try/finally).

Stage t4 (`--stage t4`):
- test_t4_fastapi_openai_e2e_crud_patch_and_sse (TestClient as context manager):
  GET /v1/health -> 200, status "ok". POST /v1/collections {collection_id, name} -> 200/201.
  POST /v1/collections/finance/documents {doc_id, title, content} -> 200/201, pages_total>=6, pages_encoded==pages_total.
  PUT /v1/collections/finance/documents/budget-2026 {content} -> 200, pages_updated==1, pages_reused==total-1.
  POST /v1/chat/completions stream=false: object=="chat.completion", choices len 1, chronokv_telemetry.execution_path=="chronokv_bridge",
  len(chronokv_citations)==6.
  POST stream=true (mode fast, top_k 6): text/event-stream lines "data: ..."; a "data: [DONE]" line exists; >=2 JSON events;
  one JSON event has chronokv_telemetry.execution_path=="chronokv_bridge" (the final chunk, before [DONE]).
  DELETE /v1/collections/finance/documents/budget-2026 -> 200 with pages_deleted==total.

Stage all: the four above, then `pytest -q` and `ruff check src tests`.

## 4. Static audit (verify_invariants.py step 2, applies to every stage)

- No `except ...: pass` anywhere in src/chronokv_server (ast ExceptHandler whose body is a single Pass).
- No function NAMED pack_uint4, unpack_uint4, pack_uint2, unpack_uint2, kivi_quantize_k_per_channel, kivi_quantize_v_per_token,
  select_bridge_token_indices, apply_query_fused_bridge_and_prefill inside src/chronokv_server.
- No keyword argument k_axis="token" anywhere in src/chronokv_server.
- Pitfall: the engine must not define a helper named apply_query_fused_bridge_and_prefill.

## 5. Contracts to implement (src/chronokv_server/contracts.py, read-only)

- Errors: ChronoKVServerError, ModelMismatchError, CollectionNotFoundError, DocumentNotFoundError. Map the last two to HTTP 404.
- ChronoKVMode(str, Enum): FAST="fast", BALANCED="balanced", EXACT="exact".
- compute_config_hash(cfg) -> str (provided; use it for the store_meta config_hash).
- EngineConfig(model_id, data_dir, short_context_threshold=4, default_top_k=8, max_ram_bytes=4GiB, pin_host_memory=True, mock_mode=False).
- PageMeta(page_key, collection_id, doc_id, page_idx, internal_page_id, content_hash, text_preview, valid_len, version_id,
  ckv_relpath, nbytes_kv_packed, updated_at).
- DocumentPatchResult(doc_id, collection_id, pages_total, pages_encoded, pages_updated, pages_reused, pages_deleted, elapsed_ms).
- Citation(doc_id, title, page_idx, score, text_preview).
- QueryTelemetry(execution_path, mode, bridge_ratio, pages_selected, pages_available, ttft_ms, decode_ms, total_ms, tokens_generated, kv_bytes_loaded).
- StreamChunk(token_id: int|None, text_delta, is_final=False, citations=[], telemetry=None).
- QueryResult(text, token_ids, citations, telemetry).
- PersistentPageStoreProtocol: ensure_collection, list_collections, upsert_document(collection_id, doc_id, title, source_uri="", metadata=None),
  get_document, list_documents, save_page(meta, record), load_page_record(page_key), list_document_pages, list_collection_pages,
  delete_page(page_key), delete_document(collection_id, doc_id) -> int, ram_cache_bytes(), evict_ram_cache(), close().
- DocumentManagerProtocol: ingest_document(collection_id, doc_id, title, content, *, source_uri="", metadata=None) -> DocumentPatchResult;
  update_document(collection_id, doc_id, content, *, title=None, metadata=None); delete_document(collection_id, doc_id) -> int.
- LiveRAGEngineProtocol: build_query_prompt(user_query, *, system_instruction="", include_bos=False) -> str;
  stream_query(collection_id, user_query, *, top_k=8, mode=BALANCED, max_tokens=128, temperature=0.0, top_p=1.0, system_instruction="") -> Iterator[StreamChunk];
  query(same) -> QueryResult.
- compute_config_hash input: page_size, k_bits, v_bits, g_k, g_v, prompt_family.

## 6. Store details (T1)

- SQLite file: <data_dir>/metadata.sqlite3. Tables exactly as SPEC §2.1: store_meta, collections, documents, pages.
  Use WAL or default journal, one connection, threading.Lock around writes (FastAPI runs sync routes in a threadpool).
- Lock: on empty store write model_id, config_hash, schema_version, prompt_family. On reopen compare; differ -> ModelMismatchError.
- .ckv format: magic b"CKV1" (4 bytes), uint32 little-endian header length, UTF-8 JSON header, then the raw layer_blobs bytes (uint8).
  bge_keys bytes: write via tensor.contiguous().view(torch.uint8), NOT numpy (numpy has no bfloat16).
  Header JSON holds: k_scale/k_min/v_scale/v_min/k_packed shapes, k_numel, k_codes_shape, k_orig_shape, k_bits, k_group_size, v_*,
  token_ids, valid_len, nbytes_kv_packed, layer_offsets, layer_blobs shape, bge_keys shape+dtype, version_id, arrival_ts,
  mutated_span_ranges, page_id. Keep the JSON header small (disk bound in test: +16384 bytes).
  Atomic write: <path>.tmp then os.replace. Create parent dirs.
- Restore: layer_blobs = raw uint8 tensor [L, stride] (copy from file bytes into a fresh tensor, or np.memmap-like read). Then
  k_scale = lb[:, 0:o1].view(torch.float16).unflatten(1, shape[1:]) etc. Verify k_scale.data_ptr()==lb.data_ptr().
  Pin only when pin_host_memory and torch.cuda.is_available().
- LRU: OrderedDict keyed by page_key, value (PageRecord, nbytes). Budget max_ram_bytes. Evict from the LRU end until under budget.
  get on miss reloads from disk. ram_cache_bytes() returns the sum. evict_ram_cache() clears everything.

## 7. Task breakdown

Each subtask is sized for one worker: one module plus its unit tests. Subtasks in one task with no dependency run in parallel.
Unit test files: tests/test_unit_<module>.py. Never edit tests/test_ml_invariants.py, scripts/verify_invariants.py, contracts.py.

### T1 (verify stage t1). Store and model lock.

- T1.a store/ckv_format.py. Pure binary CKV1 serialize/deserialize of a PageRecord (see section 6). Interface:
  `write_ckv(path: Path, record: PageRecord) -> None` (atomic) and `read_ckv(path: Path) -> PageRecord` (zero-copy views).
  Unit tests tests/test_unit_ckv_format.py: roundtrip bit-exact, bad magic -> ValueError, truncated file -> ValueError,
  header-size bound, bf16 bge_keys preserved, atomic write leaves no .tmp on success.
  Deps: chronokv.PageRecord, BitPackedKVPage (types only). Not blocked by section 0 (builds its own records via a mock system).
- T1.b store/lru.py. `LRUByteCache(max_bytes: int)` with get/put/pop/clear/total_bytes/__len__/__contains__. Evicts LRU by byte size.
  Unit tests tests/test_unit_lru.py (edge cases: put larger than budget is rejected or stored-and-evicted, touch order on get,
  eviction order exact, re-put same key replaces size, clear resets bytes).
- T1.c store/metadata_db.py. SQLite access only: schema creation, store_meta get/set, collections, documents, pages CRUD,
  transactional helpers. No torch. Unit tests tests/test_unit_metadata_db.py (schema created once, collection upsert,
  list_document_pages ordered by page_idx, delete_document returns count, WAL/transaction rollback on error).
- T1.d store/page_store.py. PersistentPageStore(data_dir, model_id, cfg, *, max_ram_bytes=4GiB, pin_host_memory=True) implementing
  PersistentPageStoreProtocol. Uses T1.a, T1.b, T1.c. Runs the model lock. Exports from store/__init__.py.
  Covers test_t1_model_id_and_config_hash_lock_enforced (not blocked) and test_t1_ckv_roundtrip (blocked, see section 0).
  Unit tests tests/test_unit_page_store.py: model lock on reopen, close-on-mismatch, delete_page removes .ckv and row,
  delete_document removes .ckv files, load after evict, ram_cache_bytes goes to 0 after evict_ram_cache.
  Deps: T1.a, T1.b, T1.c.

Dependency order: {T1.a, T1.b, T1.c} in parallel, then T1.d.

### T2 (verify stage t2). Ingest and O(1) diff.

- T2.a ingest/chunking.py. Loaders and chunking, no DocumentManager:
  `load_text(bytes_or_str, filename) -> str` for .txt/.md (utf-8, reject other ext with ValueError); `load_pdf(data: bytes) -> str` via pypdf
  (PdfReader over BytesIO; join page texts with "\n\n"); `chunk_token_ids(raw_ids, tokenizer, page_size) -> list[list[int]]`
  (chunk at page_size - len(sep_ids), sanitize each chunk with sanitize_page_tokens(..., max_len=page_size, ensure_sep=True));
  `content_hash(ids) -> str` = sha256(json.dumps(ids).encode()).hexdigest().
  Empty/whitespace-only input -> one sanitized separator-only page (sanitize handles empty) or ValueError (pick one, document it).
  Unit tests tests/test_unit_chunking.py: MD and TXT loading, unknown extension rejected, PDF generated in-test with pypdf writer
  (no skip), chunk length <= page_size for every page, no forbidden ids, no page splits the separator, identical input -> identical hashes,
  one-token change changes only its page hash.
- T2.b ingest/document_manager.py. DocumentManager(system, store, cfg). Implements DocumentManagerProtocol.
  ingest_document: chunk via T2.a, then system.encode_page_record(ids, page_id=page_idx_global, version_id=0) once per page,
  store.upsert_document, store.save_page with PageMeta (ckv_relpath "blobs/<col>/<safe_key>.ckv"; sanitize ':' in file names).
  Returns DocumentPatchResult(pages_encoded=N, pages_total=N, others 0, elapsed_ms via time.perf_counter).
  update_document: fetch old pages (ordered), compare hashes per index. Unchanged -> do nothing (reuse). Modified -> the recommended
  way is `book = ChronoBook(pages=[old_record]); system.update_page(book, 0, new_ids)` then `book.pages[0]` is the new record with
  version+1 and mutated_span_ranges set. This reuses the core diff and calls encode exactly once. Appended -> encode. Truncated -> delete_page.
  Missing doc -> DocumentNotFoundError. delete_document -> store.delete_document count.
  Note: encode_page_record does not set mutated_span_ranges by itself (only update_page does). If you do not use update_page,
  you must set rec.mutated_span_ranges yourself, or the test fails.
  Unit tests tests/test_unit_document_manager.py: append pages, truncate pages (deleted from store and disk), title-only update
  (content unchanged -> pages_encoded 0, pages_updated 0), empty doc, update of missing doc raises DocumentNotFoundError, delete missing doc -> 0 or raises (pick one, document it).
  Deps: T1.d (store), T2.a. Plus a test-only mock system helper, copied from test_ml_invariants._make_mock_system (put it in tests/helpers_mock.py, not edited from the immutable test).

Dependency order: T2.a, then T2.b. T1 must be complete first (T2.b needs the store).

### T3 (verify stage t3). Engine, routing, streaming.

- T3.a engine/prompt.py. `build_query_prompt(framing, user_query, *, system_instruction="", include_bos=False, ...)`: returns a string
  that starts with framing.close_system_prefix, then the user turn in the family's chat template (qwen ChatML or llama header tokens),
  with the system instruction placed inside the system turn. Must never contain "<|begin_of_text|>" unless include_bos=True.
  Check format_qa_prompt in system.py and reuse its wording where it fits. Unit tests tests/test_unit_prompt.py: qwen and llama
  families, include_bos=False has no BOS, system instruction placed once, empty instruction omitted, the query text appears once.
  Deps: none (uses chronokv.PromptFraming / build_prompt_framing only).
- T3.b engine/guardrail.py. Pure logic, no torch:
  `route_execution(mode, n_selected, short_context_threshold) -> str` returning "raw_exact_mode" if mode==EXACT, else
  "raw_short_bypass" if n_selected <= threshold, else "chronokv_bridge". Also `bridge_ratio_for(mode) -> float` (fast 0.05, balanced 0.15,
  exact 0.0). Also `top_k_pages(scores, k) -> list[int]` stable order. Unit tests tests/test_unit_guardrail.py: k=4 vs 5 boundary,
  exact with k=6 -> raw_exact_mode, fast/balanced ratios exact values, threshold configurable, k larger than pages count.
  Deps: contracts.ChronoKVMode, EngineConfig.
- T3.c engine/sampling.py. Pure torch:
  `select_next_token(logits: Tensor, *, temperature: float, top_p: float, generator: torch.Generator|None) -> int`.
  temperature==0 -> argmax (must equal greedy). temperature>0 -> softmax(logits/temp), top_p nucleus filter (keep smallest set with
  cumulative prob >= top_p, always keep the top-1), multinomial with generator. Validate temperature>=0, 0<top_p<=1 (ValueError).
  Unit tests tests/test_unit_sampling.py: temp 0 equals argmax on ties (lowest index, document it), top_p=1 keeps all, tiny top_p keeps
  only top-1, fixed seed deterministic, invalid args raise ValueError, shape (V,) and (1,V) both accepted.
  Deps: none.
- T3.d engine/decode.py. `decode_tokens(system, cache, first_logits, start_pos, *, max_tokens, temperature, top_p, stop_ids,
  generator) -> Iterator[int]`. Loop: yield first token (via T3.c), stop on stop_ids (do not yield the stop token), then
  call system.llm(input_ids=[[tok]], past_key_values=cache, position_ids=[[pos]], use_cache=True, **system._logits_keep_kwarg)
  for each further step. Mirror _greedy_decode_from_cache (system.py:547) so greedy output is identical. Also
  `prefill_raw(system, page_token_ids_list, prompt_ids) -> (cache, first_logits, total_len)` for the raw_short_bypass / raw_exact_mode paths,
  built from system.sink_ids + sanitized pages + encode_text(prompt) (no generate_raw_text, so the raw path can stream too).
  Unit tests tests/test_unit_decode.py using TinyMockCausalLM + MockTokenizer on CPU: max_tokens honoured, stop id stops immediately,
  greedy repeat-call determinism, sampling with fixed seed is repeatable. Deps: T3.c, chronokv.TinyMockCausalLM.
- T3.e engine/runtime.py. LiveRAGEngine(system, store, engine_cfg, cfg). Implements LiveRAGEngineProtocol.
  Retrieval: q_vec = system.router.encode_texts([query], is_query=True) (check signature), page_vecs = stack of stored bge_keys of
  store.list_collection_pages -> load_page_record, score via BGE4SpanRouter.score_book or max_span_similarity, top_k pages (T3.b).
  Routing: T3.b route_execution.
  chronokv_bridge path: build q_ids = encode_text(build_query_prompt(...), tokenizer) as torch [1,T]; k_mem, v_mem, info =
  system.assemble_and_bridge_kv(records, q_ids_tensor, bridge_ratio=..., question_text=..., query_bge_emb=...) (or the
  _build_page_spans_and_mem_ids + bkv_mod.apply_query_fused_bridge_and_prefill sequence if you mirror decode_with_query_fused_bridge
  exactly; read system.py 741-830 first). The apply call must be looked up as bkv_mod.apply_query_fused_bridge_and_prefill at call time.
  First token + cache from the apply call, then T3.d decode_tokens. ttft_ms: perf_counter after the first token is selected
  (torch.cuda.synchronize() when device.type=="cuda" and torch.cuda.is_available()).
  Raw paths: T3.d prefill_raw + decode_tokens.
  Lock: threading.Lock held inside the generator with try/finally. query() consumes stream_query() so parity is structural.
  Citations: doc_id, title (store.get_document), page_idx, score, text_preview (PageMeta). Final chunk: is_final=True, token_id None,
  citations, telemetry (kv_bytes_loaded = sum nbytes_kv_packed of selected pages, pages_available = page count, tokens_generated).
  Empty collection -> CollectionNotFoundError if collection missing; empty pages -> QueryResult with no citations and raw_short_bypass.
  Unit tests tests/test_unit_engine_runtime.py: telemetry fields are populated, query == concatenated stream, unknown collection raises
  CollectionNotFoundError, temperature>0 with fixed seed is repeatable, top_p validated, citations count equals selected pages.
  Deps: T1.d, T2.b, T3.a, T3.b, T3.c, T3.d.
- T3.f engine/__init__.py exports LiveRAGEngine. Done as part of T3.e.

Dependency order: {T3.a, T3.b, T3.c} in parallel; T3.d after T3.c; T3.e last.

### T4 (verify stage t4). FastAPI, SSE, CLI.

- T4.a api/schemas.py. Pydantic v2 models: CollectionCreate{collection_id, name=""}; DocumentIn{doc_id: str|None, title, content, metadata};
  DocumentUpdate{title: str|None, content: str, metadata}; ChatMessage{role, content}; ChatCompletionRequest{model, messages (min 1),
  temperature (>=0), top_p (0<x<=1), max_tokens (>=1), stream, collection_id, top_k (>=1, default 8), mode (ChronoKVMode, default balanced),
  include_citations=True}. Unit tests tests/test_unit_schemas.py: defaults, top_p out of range -> ValidationError, bad mode -> ValidationError,
  empty messages -> ValidationError. Deps: contracts only.
- T4.b api/errors.py. Exception handlers: CollectionNotFoundError and DocumentNotFoundError -> 404 JSON {"detail": ...}; duplicate
  collection create or duplicate doc_id on POST documents -> 409 (SPEC does not define these, see section 8); ModelMismatchError -> 500 at startup only.
  Unit tests tests/test_unit_api_errors.py: 404 for unknown collection on GET documents / PUT / DELETE, 404 for unknown doc on PUT and DELETE,
  409 on duplicate POST /v1/collections, 409 on duplicate doc POST. Deps: contracts, T4.a. Uses a tests/helpers_mock.py app factory.
- T4.c api/routes_documents.py. APIRouter for collections and documents: POST/GET /v1/collections, POST/GET/PUT/DELETE
  /v1/collections/{col}/documents[/{doc_id}]. Multipart upload on POST documents (python-multipart, form fields file + title, doc_id optional,
  .txt/.md/.pdf via T2.a loaders, other extensions -> 415). JSON body path also supported (test uses JSON). Deps: T1.d, T2.b, T4.a, T4.b.
  Unit tests tests/test_unit_routes_documents.py: JSON ingest, multipart .md upload, .exe -> 415, list documents has page counts + updated_at,
  DELETE response {doc_id, pages_deleted}.
- T4.d api/routes_chat.py. POST /v1/chat/completions. Non-stream: collect QueryResult, OpenAI chat.completion JSON
  {id, object, created, model, choices[0].message{role,content}, finish_reason, usage} plus chronokv_citations and chronokv_telemetry
  (asdict). Stream: text/event-stream; for each StreamChunk with text_delta, emit chat.completion.chunk JSON; the final chunk
  carries chronokv_citations and chronokv_telemetry; then "data: [DONE]\n\n". Run the sync engine generator via starlette
  iterate_in_threadpool or a thread so the event loop is not blocked. Last user message is the query; system messages become system_instruction.
  Unit tests tests/test_unit_routes_chat.py: missing user message -> 400, SSE framing (each event starts with "data: "), [DONE] is last,
  stream=false object name, include_citations=false omits citations. Deps: T3.e, T4.a.
- T4.e api/app.py + api/__init__.py. create_app(engine, doc_manager, store, engine_cfg) builds the FastAPI app, includes routes_documents
  and routes_chat, adds GET /v1/health {status:"ok", model_id, device, mock_mode, collections_count, pages_count, ram_cache_bytes}
  (device from engine.system.device), registers errors, closes store on shutdown via lifespan. Exports create_app.
  Covers test_t4_fastapi_openai_e2e_crud_patch_and_sse. Deps: T4.b, T4.c, T4.d.
- T4.f cli.py. argparse: `chronokv-server serve --model <id> --data-dir <dir> --host 0.0.0.0 --port 8000 [--mock] [--top-k] [--max-ram-gb]`.
  --mock: TinyMockCausalLM(vocab 2048, d_llm 128, num_layers 4, num_heads 4, num_kv_heads 2, use_qk_norm=True) + MockTokenizer(2048)
  + BGE4SpanRouter(device="cpu", is_mock=True) + ChronoKVConfig(page_size=256, use_triton_kernel=False, async_h2d_pipeline=False,
  use_flex_attention=False, pin_host_memory=False). Without --mock: load_frozen_backbone_from_spec(BackboneSpec for --model) on cuda.
  Builds store, DocumentManager, LiveRAGEngine, create_app, then uvicorn.run. main() is the entry point in pyproject.
  Add `if __name__ == "__main__": main()`. Unit tests tests/test_unit_cli.py: argparse defaults, --mock builds with mock_mode=True
  (factor out build_runtime(args) so it is testable without starting uvicorn), missing --data-dir error. Deps: T4.e.

Dependency order: T4.a, T4.b in parallel; T4.c and T4.d after T4.a/T4.b and T3 (both need the engine/store); T4.e after T4.c and T4.d;
T4.f after T4.e.

### T5 (verify stage all). Web mount, Dockerfile.cuda, final audit.

Visual design of web/index.html is NOT in these subtasks. A separate designer owns it (see section 9).

- T5.a api/web.py + mount. `mount_web(app, web_dir: Path)` mounts StaticFiles(directory=web_dir, html=True) at "/" AFTER API routes so
  /v1/* keeps priority. Resolve web_dir: env CHRONOKV_WEB_DIR, else repo-root web/ (Path(__file__).resolve().parents[3] / "web").
  Called from create_app (T4.e). Unit tests tests/test_unit_web_mount.py: GET / returns text/html 200, GET /v1/health still JSON,
  missing web dir raises a clear error at create time (not a silent 404).
  Also write a MINIMAL placeholder web/index.html (title and a note saying the designer replaces it). Keep it free of visual design.
  Deps: T4.e.
- T5.b Dockerfile.cuda + .dockerignore. Base nvidia/cuda 12.x runtime (ubuntu 22.04), python 3.12, CUDA torch wheels, pip install
  ./chronokv-server[gpu] plus the research core. The core lives OUTSIDE the repo (../chronokv-research), so the Docker build context
  must be the parent directory: `docker build -f chronokv-server/Dockerfile.cuda -t chronokv-server .` run from the parent, with
  .dockerignore at the parent or COPY both trees. Document in README. Cannot be verified by the harness; do not claim it built.
  Entrypoint: chronokv-server serve --host 0.0.0.0 --port 8000 --data-dir /data. Deps: none (can run in parallel with T1-T4).
- T5.c Final audit. Run `python3 scripts/verify_invariants.py --stage all`, `pytest -q`, `ruff check src tests`. Fix only in src/ and
  new tests. Write README run section. Deps: everything.

## 8. Decisions the orchestrator must make (not in SPEC)

1. 409 Conflict: SPEC does not say. Plan assumes 409 for duplicate collection on POST /v1/collections and duplicate doc_id on POST documents.
2. DELETE of a missing document: 404 (plan) or 0 (SPEC is silent).
3. Section 0 blocker: test_t1_ckv_roundtrip cannot pass with the locked core API. T1 cannot exit 0 until the user decides.
4. Docker build context needs the research core: confirm the build runs from the parent directory.
5. PDF test dependency: pypdf in dev extra (plan assumes yes).

## 9. Designer handoff (web/index.html, separate agent)

Served at "/" by T5.a. The designer owns the entire visual design. Contract the page must use (SPEC §2.5, TASKS T5):
- GET /v1/collections, POST /v1/collections, GET /v1/collections/{col}/documents, POST /v1/collections/{col}/documents (JSON or multipart),
  PUT /v1/collections/{col}/documents/{doc_id} {content}, DELETE ...; POST /v1/chat/completions (stream: true, collection_id, top_k, mode fast|balanced|exact).
- Display: pages & 4K2V bytes per doc, Live Patch readout `pages_updated / pages_reused / elapsed_ms`, streamed answer, clickable citations,
  telemetry badges execution_path, ttft_ms, decode_ms, pages_reused, kv bytes.
- Dark mode, vanilla HTML/CSS/JS, no build step. Load web-heading-rules before writing the page (user rule: no title+subtitle stacks, no eyebrows).

## 10. Suggested worker order (wave plan)

Wave 1 (parallel, no deps): T1.a, T1.b, T1.c, T2.a, T3.a, T3.b, T3.c, T4.a, T5.b (9 tasks; cap is 8 at once, so run T5.b in wave 2).
Wave 2: T1.d, T2.b (after T2.a and T1.d), T3.d, T4.b, T5.b.
Wave 3: T3.e, T4.c, T4.d.
Wave 4: T4.e, then T5.a.
Wave 5: T4.f, T5.c.
Gate after each task: verify_invariants --stage tK must exit 0, except T1 (blocked, section 0).
