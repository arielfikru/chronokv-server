from __future__ import annotations

from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from chronokv_server.cli import build_runtime, parse_args


def test_serve_defaults_with_mock(tmp_path: Path) -> None:
    args = parse_args(["serve", "--data-dir", str(tmp_path), "--mock"])
    assert args.model is None
    assert args.host == "0.0.0.0"
    assert args.port == 8000
    assert args.top_k == 8
    assert args.max_ram_gb == 4.0
    assert args.mock is True


def test_data_dir_is_required(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        parse_args(["serve", "--mock"])
    assert exc.value.code == 2
    assert "--data-dir" in capsys.readouterr().err


def test_model_is_required_without_mock(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        parse_args(["serve", "--data-dir", str(tmp_path)])


def test_unknown_model_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        parse_args(["serve", "--data-dir", str(tmp_path), "--model", "no_such_model"])


def test_known_model_is_accepted_without_mock(tmp_path: Path) -> None:
    args = parse_args(["serve", "--data-dir", str(tmp_path), "--model", "qwen3_8b"])
    assert args.model == "qwen3_8b"
    assert args.mock is False


@pytest.mark.parametrize("flag", [["--top-k", "0"], ["--max-ram-gb", "0"]])
def test_non_positive_limits_are_rejected(tmp_path: Path, flag: list[str]) -> None:
    with pytest.raises(SystemExit):
        parse_args(["serve", "--data-dir", str(tmp_path), "--mock", *flag])


def test_mock_runtime_reports_mock_mode(tmp_path: Path) -> None:
    args = parse_args(["serve", "--data-dir", str(tmp_path), "--mock"])
    app = build_runtime(args)
    with TestClient(app) as client:
        body = client.get("/v1/health").json()
    assert body["mock_mode"] is True
    assert body["model_id"] == "mock-qwen3"
    assert body["collections_count"] == 0


def test_real_backbone_requires_cuda(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    args = parse_args(["serve", "--data-dir", str(tmp_path), "--model", "qwen3_8b"])
    with pytest.raises(RuntimeError, match="CUDA"):
        build_runtime(args)


def test_hf_model_accepted_with_default_auto_prompt_family(tmp_path: Path) -> None:
    args = parse_args(["serve", "--data-dir", str(tmp_path), "--hf-model", "Qwen/Qwen3-4B"])
    assert args.model is None
    assert args.hf_model == "Qwen/Qwen3-4B"
    assert args.prompt_family == "auto"
    assert args.mock is False


def test_hf_model_rejects_model_conflict_and_mock_combination(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        parse_args(["serve", "--data-dir", str(tmp_path), "--model", "qwen3_8b", "--hf-model", "Qwen/Qwen3-4B"])
    with pytest.raises(SystemExit):
        parse_args(["serve", "--data-dir", str(tmp_path), "--mock", "--hf-model", "Qwen/Qwen3-4B"])


def test_hf_model_prompt_family_resolution_and_validation(tmp_path: Path) -> None:
    from chronokv_server.cli import _resolve_prompt_family

    assert _resolve_prompt_family("Qwen/Qwen3-4B", "auto") == "qwen3-chatml"
    assert _resolve_prompt_family("meta-llama/Llama-3.1-8B-Instruct", "auto") == "llama3"
    assert _resolve_prompt_family("Qwen/Qwen3-4B", "llama3") == "llama3"
    assert _resolve_prompt_family("meta-llama/Llama-3.1-8B-Instruct", "qwen3-chatml") == "qwen3-chatml"

    args = parse_args([
        "serve", "--data-dir", str(tmp_path), "--hf-model", "Qwen/Qwen3-4B", "--prompt-family", "llama3"
    ])
    assert args.prompt_family == "llama3"
    with pytest.raises(SystemExit):
        parse_args([
            "serve", "--data-dir", str(tmp_path), "--hf-model", "Qwen/Qwen3-4B", "--prompt-family", "invalid"
        ])


def test_hf_model_requires_cuda(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    args = parse_args(["serve", "--data-dir", str(tmp_path), "--hf-model", "Qwen/Qwen3-4B"])
    with pytest.raises(RuntimeError, match="CUDA"):
        build_runtime(args)


def test_hf_model_builds_custom_backbone_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    from chronokv_server import cli as cli_module

    captured: dict[str, object] = {}

    def _fake_load(spec: object, *, device: torch.device) -> tuple[object, object, str]:
        captured["spec"] = spec
        captured["device"] = device
        return object(), object(), "Qwen/Qwen3-4B"

    class _FakeRouter:
        def __init__(self, *, device: torch.device) -> None:
            captured["router_device"] = device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cli_module, "load_frozen_backbone_from_spec", _fake_load)
    monkeypatch.setattr(cli_module, "BGE4SpanRouter", _FakeRouter)

    bb = cli_module._cuda_backbone(hf_model="meta-llama/Llama-3.1-8B-Instruct", prompt_family="auto")
    spec = captured["spec"]
    assert spec.key == "meta-llama/Llama-3.1-8B-Instruct"  # type: ignore[attr-defined]
    assert spec.model_id == "meta-llama/Llama-3.1-8B-Instruct"  # type: ignore[attr-defined]
    assert spec.fallback_mirrors == ()  # type: ignore[attr-defined]
    assert spec.prompt_family == "llama3"  # type: ignore[attr-defined]
    assert spec.has_qk_norm is False  # type: ignore[attr-defined]
    assert spec.scale_tier == "custom"  # type: ignore[attr-defined]
    assert bb.cfg.prompt_family == "llama3"
