# ChronoKV Server (`v0.1` Live Enterprise RAG Engine)

Self-hosted KV-native Live RAG server built directly atop the verified Paper 3 core ([`../chronokv-research`](../chronokv-research)).

- **Pre-RoPE `4K2V` Persistent Store:** Stores document pages as 2-byte-aligned layer-major `4K2V` blobs (~4.49x smaller than BF16) with SQLite metadata and strict `model_id + config_hash` locking.
- **$O(1)$ Live Document Updates:** Editing a document hashes pages at 256-token granularity and calls `ChronoKVSystem.update_page()` strictly on mutated pages — zero suffix invalidation and zero stale recall on delete/update.
- **Single-Pass Query-Fused `Bridge-KV` Serving:** OpenAI-compatible `/v1/chat/completions` with SSE streaming, citations, real latency telemetry, and automatic short-context ($k \le 4$) / `exact`-mode guardrails.

## Install

The ML core is a sibling checkout, `../chronokv-research`, and is installed editable next to this repo. Python 3.12 is recommended.

```bash
cd chronokv-server
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ../chronokv-research
pip install -e '.[dev,pdf]'
```

## Run (CPU, mock backbone)

`--mock` runs the CPU `TinyMockCausalLM` and needs no GPU or model download. `--model` is required without `--mock` and takes one of `qwen3_1.7b`, `qwen3_8b`, `llama32_3b`, `llama31_8b`.

```bash
chronokv-server serve --mock --data-dir ./data --host 127.0.0.1 --port 8000
curl http://127.0.0.1:8000/v1/health
open http://127.0.0.1:8000/        # serves web/index.html
```

## Docker (CUDA)

`Dockerfile.cuda` needs the research core, so the build context is the **parent** of this repo, not the repo itself:

```bash
cd <parent-of-chronokv-server>   # the directory that contains both chronokv-server/ and chronokv-research/
docker build -f chronokv-server/Dockerfile.cuda -t chronokv-server .
docker run --gpus all -p 8000:8000 -v "$PWD/data:/data" -e HF_TOKEN chronokv-server
```

The image runs `chronokv-server serve --host 0.0.0.0 --port 8000 --data-dir /data --model qwen3_8b` by default. Override the model with a different `CMD`, or pass `--mock` to run without a GPU. The context exclusions are in `chronokv-server/Dockerfile.cuda.dockerignore`, which BuildKit reads for this layout. The repo-root `.dockerignore` applies only when the repo itself is the context.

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
