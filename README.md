# ChronoKV Server (`v0.1` Live Enterprise RAG Engine)

Self-hosted KV-native Live RAG server built directly atop the verified Paper 3 core ([`../chronokv-research`](../chronokv-research)).

- **Pre-RoPE `4K2V` Persistent Store:** Stores document pages as 2-byte-aligned layer-major `4K2V` blobs (~4.49x smaller than BF16) with SQLite metadata and strict `model_id + config_hash` locking.
- **$O(1)$ Live Document Updates:** Editing a document hashes pages at 256-token granularity and calls `ChronoKVSystem.update_page()` strictly on mutated pages — zero suffix invalidation and zero stale recall on delete/update.
- **Single-Pass Query-Fused `Bridge-KV` Serving:** OpenAI-compatible `/v1/chat/completions` with SSE streaming, citations, real latency telemetry, and automatic short-context ($k \le 4$) / `exact`-mode guardrails.

## Engineering & Verification Workflow

This repository is set up with an **immutable ML invariant harness** so AI agents (including Claude Code) cannot silently corrupt quantization geometry, bypass KV caching, or fake telemetry:

```bash
# Audit core checksums, static anti-cheat checks, and invariant tests per milestone:
python3 scripts/verify_invariants.py --stage t1   # after T1
python3 scripts/verify_invariants.py --stage t2   # after T2
python3 scripts/verify_invariants.py --stage t3   # after T3
python3 scripts/verify_invariants.py --stage t4   # after T4
python3 scripts/verify_invariants.py --stage all  # full verification

# Human audit check before accepting any agent changes:
git diff tests/test_ml_invariants.py scripts/verify_invariants.py CORE_CHECKSUMS.sha256 src/chronokv_server/contracts.py
```

Read [`CLAUDE.md`](CLAUDE.md), [`SPEC.md`](SPEC.md), and [`TASKS.md`](TASKS.md) before making any changes.
