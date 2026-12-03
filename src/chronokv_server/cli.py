"""`chronokv-server serve` entry point."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from chronokv import (
    TWO_BY_TWO_QKNORM_GRID,
    BGE4SpanRouter,
    ChronoKVConfig,
    ChronoKVSystem,
    MockTokenizer,
    TinyMockCausalLM,
    load_frozen_backbone_from_spec,
)
from fastapi import FastAPI

from chronokv_server.api import create_app
from chronokv_server.contracts import EngineConfig
from chronokv_server.engine import LiveRAGEngine
from chronokv_server.ingest import DocumentManager
from chronokv_server.store import PersistentPageStore

MOCK_MODEL_ID = "mock-qwen3"
GIB = 1024**3


@dataclass(frozen=True)
class _Backbone:
    llm: Any
    tokenizer: Any
    router: BGE4SpanRouter
    cfg: ChronoKVConfig
    device: torch.device


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="chronokv-server")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="Run the HTTP server.")
    serve.add_argument(
        "--model",
        default=None,
        help=f"Backbone key from TWO_BY_TWO_QKNORM_GRID ({', '.join(TWO_BY_TWO_QKNORM_GRID)}). Required without --mock.",
    )
    serve.add_argument("--data-dir", required=True, help="Directory for .ckv blobs and metadata.sqlite3.")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--top-k", type=int, default=8)
    serve.add_argument("--max-ram-gb", type=float, default=4.0)
    serve.add_argument("--mock", action="store_true", help="Run the CPU TinyMockCausalLM instead of a real backbone.")
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.mock:
        if args.model is None:
            parser.error("--model is required without --mock")
        if args.model not in TWO_BY_TWO_QKNORM_GRID:
            parser.error(f"unknown --model {args.model!r}; expected one of {', '.join(TWO_BY_TWO_QKNORM_GRID)}")
    if args.top_k < 1:
        parser.error("--top-k must be >= 1")
    if args.max_ram_gb <= 0:
        parser.error("--max-ram-gb must be > 0")
    return args


def _mock_backbone() -> _Backbone:
    llm = TinyMockCausalLM(
        vocab_size=2048,
        d_llm=128,
        num_layers=4,
        num_heads=4,
        num_kv_heads=2,
        use_qk_norm=True,
    ).eval()
    for param in llm.parameters():
        param.requires_grad_(False)
    cfg = ChronoKVConfig(
        page_size=256,
        prompt_family="qwen3-chatml",
        use_triton_kernel=False,
        async_h2d_pipeline=False,
        use_flex_attention=False,
        pin_host_memory=False,
    )
    return _Backbone(
        llm=llm,
        tokenizer=MockTokenizer(2048),
        router=BGE4SpanRouter(device="cpu", is_mock=True),
        cfg=cfg,
        device=torch.device("cpu"),
    )


def _cuda_backbone(model_key: str) -> _Backbone:
    if not torch.cuda.is_available():
        raise RuntimeError(f"--model {model_key!r} needs a CUDA device; use --mock for CPU-only runs")
    spec = TWO_BY_TWO_QKNORM_GRID[model_key]
    device = torch.device("cuda")
    llm, tokenizer, _resolved_model_id = load_frozen_backbone_from_spec(spec, device=device)
    return _Backbone(
        llm=llm,
        tokenizer=tokenizer,
        router=BGE4SpanRouter(device=device),
        cfg=ChronoKVConfig(prompt_family=spec.prompt_family, pin_host_memory=True),
        device=device,
    )


def build_runtime(args: argparse.Namespace) -> FastAPI:
    """Wire the ML core, store, ingest and engine into a FastAPI app without starting uvicorn."""
    backbone = _mock_backbone() if args.mock else _cuda_backbone(args.model)
    model_id = args.model or MOCK_MODEL_ID
    system = ChronoKVSystem(backbone.llm, backbone.tokenizer, backbone.router, backbone.cfg, device=backbone.device)
    max_ram_bytes = int(args.max_ram_gb * GIB)
    engine_cfg = EngineConfig(
        model_id=model_id,
        data_dir=str(args.data_dir),
        default_top_k=args.top_k,
        max_ram_bytes=max_ram_bytes,
        pin_host_memory=backbone.cfg.pin_host_memory,
        mock_mode=args.mock,
    )
    store = PersistentPageStore(
        args.data_dir,
        model_id,
        backbone.cfg,
        max_ram_bytes=max_ram_bytes,
        pin_host_memory=backbone.cfg.pin_host_memory,
    )
    doc_manager = DocumentManager(system=system, store=store, cfg=backbone.cfg)
    engine = LiveRAGEngine(system, store, engine_cfg, backbone.cfg)
    return create_app(engine, doc_manager, store, engine_cfg)


def main(argv: Sequence[str] | None = None) -> None:
    import uvicorn

    args = parse_args(argv)
    app = build_runtime(args)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
