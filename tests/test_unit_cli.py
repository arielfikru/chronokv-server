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
