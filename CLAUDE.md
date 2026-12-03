# CLAUDE.md — Strict Engineering & ML Invariant Constitution

You are building **`chronokv-server` (`v0.1`)**, a Self-Hosted KV-Native Live Enterprise RAG Server wrapped around the verified Paper 3 ML core in `../chronokv-research`.

Read **`SPEC.md`** and **`TASKS.md`** completely before writing any code.

---

## 1. NON-NEGOTIABLE ML & ANTI-CHEAT RULES (DO NOT VIOLATE)

1. **NEVER modify `../chronokv-research/`**.
   - Every file in `../chronokv-research/src/chronokv/*.py` is checksum-locked by `CORE_CHECKSUMS.sha256`.
   - You MUST import the ML core (`ChronoKVSystem`, `ChronoKVConfig`, `BitPackedKVPage`, `PageRecord`, `BGE4SpanRouter`, `build_prompt_framing`, `sanitize_page_tokens`, `encode_text`, `get_stop_token_ids`, etc.) directly from `chronokv`.
   - **NEVER** re-implement `pack_uint4`, `pack_uint2`, `kivi_quantize_k_per_channel`, `kivi_quantize_v_per_token`, `select_bridge_token_indices`, or RoPE math inside `chronokv_server`.

2. **NEVER weaken, skip, or edit the immutable verification harness**.
   - These files are **READ-ONLY** for you:
     - `CORE_CHECKSUMS.sha256`
     - `src/chronokv_server/contracts.py`
     - `tests/test_ml_invariants.py`
     - `scripts/verify_invariants.py`
   - If an invariant test fails, **fix your implementation** — NEVER edit the test, relax tolerances, or add `@pytest.mark.skip`. You may add *new* unit tests in separate files (`tests/test_store_unit.py`, `tests/test_ingest_unit.py`, etc.).

3. **NEVER bypass ChronoKV `4K2V` + `Bridge-KV` to raw text RAG**.
   - In `mode="fast"` (`bridge_ratio=0.05`) and `mode="balanced"` (`bridge_ratio=0.15`), whenever `len(selected_pages) > short_context_threshold` (default `4`), execution MUST go through `ChronoKVSystem`'s Pre-RoPE `4K2V` + `Bridge-KV` single-pass path (NOT `generate_raw_text` or naive text concatenation!).
   - Raw-text prefill is ONLY permitted when:
     - `mode == "exact"`, OR
     - `len(selected_pages) <= short_context_threshold` (documented Paper 3 guardrail: at `k <= 4`, ChronoKV is `0.81x-0.96x` due to BGE encoding overhead).
   - Every query response MUST honestly report `execution_path` as one of: `"chronokv_bridge"`, `"raw_short_bypass"`, or `"raw_exact_mode"`.

4. **NEVER break KIVI `4K2V` geometry or QK-Norm safety**.
   - Keys MUST stay per-channel INT4 (`k_bits=4, g_k=256`); Values MUST stay per-token INT2 (`v_bits=2, g_v=32`).
   - Switching Keys to per-token INT4 causes a `+10.62 PPL` catastrophic collapse on QK-Norm models (`Qwen3`). Do NOT alter quantization config defaults.
   - Disk serialization (`.ckv`) MUST persist the compact `layer_blobs` (2-byte-aligned layer-major sub-byte buffer) and restore **zero-copy views** (`k_scale.data_ptr() == layer_blobs.data_ptr()`, bit-for-bit `torch.equal`). NEVER serialize unpacked BF16/FP32 tensors to disk for `4K2V` pages!

5. **NEVER break $O(1)$ document updates**.
   - On `PUT /v1/collections/{col}/documents/{doc_id}`, compute per-page SHA-256 content hashes over sanitized 256-token chunks.
   - ONLY call `encode_page_record()` / `update_page()` for pages whose hash changed (or newly appended pages).
   - Unchanged pages MUST keep their exact existing `version_id` and `layer_blobs` without re-encoding!
   - On `DELETE`, remove pages from RAM, SQLite, AND `.ckv` files on disk so zero stale recall is structurally guaranteed.

6. **NEVER fake telemetry, swallow exceptions silently, or hardcode mock answers**.
   - No `except Exception: pass` or bare `except: pass` anywhere in `src/chronokv_server/`.
   - All timings (`ttft_ms`, `decode_ms`, `update_ms`) MUST come from real `time.perf_counter()` (with `torch.cuda.synchronize()` when on CUDA).
   - Streaming decode MUST yield real tokens from the forward pass of `ChronoKVSystem`'s LLM (whether `TinyMockCausalLM` in `--mock` mode or a real HuggingFace model on GPU), with **100% token parity** at `temperature=0.0` against non-streaming greedy decode.

7. **NEVER break single-BOS prompt framing symmetry**.
   - Always build system/user prompts using `chronokv.build_prompt_framing(prompt_family)` so `[SINK | Pages | close_system_prefix + user_turn]` never injects duplicate BOS tokens on `qwen3-chatml` or `llama-3.1-instruct`.

---

## 2. EXECUTION PROTOCOL (ONE TASK AT A TIME)

Work strictly in order through **`TASKS.md`**: `T1` → `T2` → `T3` → `T4` → `T5`.

After finishing each task `Tk`:
1. Run the verification gate:
   ```bash
   python3 scripts/verify_invariants.py --stage t1   # replace t1 with t2, t3, t4, or all
   ```
2. Run your own unit tests + linter:
   ```bash
   pytest -q
   ruff check src tests
   ```
3. Do NOT proceed to `T(k+1)` until `verify_invariants.py --stage tk` exits with code `0`.
4. If stuck on an invariant failure for >2 attempts, STOP and report the exact failure to the user instead of hacking around it.

---

## 3. ENVIRONMENT NOTES

- Recommended Python: **3.12** (create/use `.venv` with `uv venv --python 3.12` or reuse `/Users/ariel/workspace/lslc-modeb-research/.venv` as reference; install `fastapi`, `uvicorn[standard]`, `pydantic`, `httpx`, `pytest`, `ruff`, plus editable `../chronokv-research`).
- All tests in `tests/test_ml_invariants.py` run deterministically on **CPU in <10 seconds** using `TinyMockCausalLM` + `MockTokenizer` + `BGE4SpanRouter(is_mock=True)`.
- CUDA-specific code paths (`pin_memory`, `torch.cuda.synchronize`, `use_triton_kernel`, `use_flex_attention`) MUST gracefully guard on `device.type == "cuda" and torch.cuda.is_available()` so the same code runs cleanly on CPU/Mac (`--mock`) AND NVIDIA L4/4090/A100 GPUs.
