from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
from fastapi.testclient import TestClient

from chronokv_server.api import create_app
from chronokv_server.api.web import WEB_DIR_ENV, default_web_dir
from chronokv_server.contracts import EngineConfig


class _Store:
    def list_collections(self) -> list[dict[str, Any]]:
        return []

    def ram_cache_bytes(self) -> int:
        return 0

    def close(self) -> None:
        pass


def _app(monkeypatch: pytest.MonkeyPatch, web_dir: Path):
    monkeypatch.setenv(WEB_DIR_ENV, str(web_dir))
    engine = MagicMock()
    engine.system.device = torch.device("cpu")
    cfg = EngineConfig(model_id="m", data_dir="unused", mock_mode=True, pin_host_memory=False)
    return create_app(engine=engine, doc_manager=MagicMock(), store=_Store(), engine_cfg=cfg)


def test_root_serves_index_and_api_keeps_priority(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "index.html").write_text("<!doctype html><title>t</title>")
    with TestClient(_app(monkeypatch, tmp_path)) as client:
        root = client.get("/")
        health = client.get("/v1/health")
    assert root.status_code == 200
    assert root.headers["content-type"].startswith("text/html")
    assert health.json()["status"] == "ok"


def test_missing_web_dir_fails_at_create_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(FileNotFoundError, match="index.html"):
        _app(monkeypatch, tmp_path / "absent")


def test_default_web_dir_prefers_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(WEB_DIR_ENV, str(tmp_path))
    assert default_web_dir() == tmp_path
    monkeypatch.delenv(WEB_DIR_ENV)
    assert default_web_dir().name == "web"


def test_repo_playground_is_present() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    repo_index = repo_root / "web" / "index.html"
    bundled_index = repo_root / "src" / "chronokv_server" / "web" / "index.html"
    assert repo_index.is_file()
    assert bundled_index.is_file()
    assert bundled_index.read_bytes() == repo_index.read_bytes()
