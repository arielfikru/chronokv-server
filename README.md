# ChronoKV Server

**Self-hosted mutable Pre-RoPE `4K2V` KV-cache Live RAG server with $O(1)$ document patching.**

Built directly on top of the verified [ChronoKV research core](https://github.com/arielfikru/chronokv-research), ChronoKV Server persists document pages as compressed Pre-RoPE `4K2V` KV caches, patches only edited pages in place, and serves OpenAI-compatible `/v1/chat/completions` streaming queries with citations and real latency telemetry.

![ChronoKV Server Playground Overview](assets/playground-overview.png)

![Live O(1) Page Patch Readout](assets/live-patch-o1.png)

## Quickstart

### 1. Install (one command)

```bash
pip install \
  "chronokv @ git+https://github.com/arielfikru/chronokv-research.git" \
  "chronokv-server @ git+https://github.com/arielfikru/chronokv-server.git"
```

For local development with a sibling checkout of `chronokv-research`:

```bash
git clone https://github.com/arielfikru/chronokv-research.git
git clone https://github.com/arielfikru/chronokv-server.git
cd chronokv-server
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ../chronokv-research
pip install -e ".[dev,pdf]"
```

### 2. Run instantly on CPU (`--mock`)

No GPU or model download required. `--mock` starts a CPU `TinyMockCausalLM` with the full HTTP/SSE API and built-in playground UI:

```bash
chronokv-server serve --mock --data-dir ./data --host 127.0.0.1 --port 8000
curl http://127.0.0.1:8000/v1/health
open http://127.0.0.1:8000/
```

### 3. Run on GPU

Use a preset backbone from `TWO_BY_TWO_QKNORM_GRID` (`qwen3_1.7b`, `qwen3_8b`, `llama32_3b`, `llama31_8b`):

```bash
chronokv-server serve --model qwen3_8b --data-dir ./data --host 0.0.0.0 --port 8000
```

Or load any dense Llama/Qwen HuggingFace repo ID or local path with `--hf-model` (plus optional `--prompt-family auto|qwen3-chatml|llama3`):

```bash
chronokv-server serve --hf-model Qwen/Qwen3-4B --data-dir ./data --host 0.0.0.0 --port 8000
```

## Docker (CUDA)

`Dockerfile.cuda` installs both `chronokv-research` and `chronokv-server`, so run the build from the **parent** directory containing both checkouts:

```bash
cd <parent-of-chronokv-server>
docker build -f chronokv-server/Dockerfile.cuda -t chronokv-server .
docker run --gpus all -p 8000:8000 -v "$PWD/data:/data" -e HF_TOKEN chronokv-server
```

The default container command runs `chronokv-server serve --host 0.0.0.0 --port 8000 --data-dir /data --model qwen3_8b`. Override the trailing arguments to switch models (e.g., `--hf-model Qwen/Qwen3-4B`) or pass `--mock` for CPU-only smoke tests. Build context exclusions live in `chronokv-server/Dockerfile.cuda.dockerignore`.

## Key Properties

- **$O(1)$ page diffing:** Editing a document hashes pages at 256-token granularity and calls `ChronoKVSystem.update_page()` strictly on mutated pages — no suffix invalidation and no stale recall after updates or deletes.
- **Separate SQLite BGE routing index:** Lightweight `bge_keys` (~3 KiB/page) live in a dedicated `page_bge_keys` SQLite table and in-memory map, so retrieval scores the full collection without full-scanning `.ckv` blobs (6–8 MiB/page). Only the selected `top_k` `.ckv` pages are loaded from disk.
- **Pre-RoPE `4K2V` persistence with model + config lock:** Pages persist as layer-major 2-byte-aligned `4K2V` blobs locked to `(model_id, config_hash, schema_version, prompt_family)` so mismatched checkpoints fail fast instead of silently corrupting KV geometry.
- **Single-BOS guardrails and honest telemetry:** OpenAI-compatible `/v1/chat/completions` streams token deltas with page citations, latency telemetry, and automatic short-context ($k \le 4$) / `exact`-mode raw prefill routing.

## Honest Scope & Tradeoffs

- **Dense GQA causal LMs only:** Targets Qwen3 and Llama 3/3.1/3.2-style dense GQA backbones supported by the [ChronoKV research core](https://github.com/arielfikru/chronokv-research).
- **Single-GPU serialized engine:** Requests acquire a single runtime lock around the frozen backbone and KV scratch state — this is **not** a drop-in replacement for continuous-batching engines like vLLM for high-concurrency multi-tenant serving.
- **Research-backed core:** Quantization geometry, bridging rules, and benchmarks are maintained in [`arielfikru/chronokv-research`](https://github.com/arielfikru/chronokv-research).

## Verification

With `chronokv-research` checked out as a sibling directory:

```bash
python scripts/verify_invariants.py --stage all
pytest -q
ruff check src tests
```

See [`SPEC.md`](SPEC.md) for the API and storage specification, and [`LICENSE`](LICENSE) (MIT) for licensing.
