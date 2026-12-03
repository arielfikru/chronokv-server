from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import torch
from fastapi.testclient import TestClient

from chronokv_server.api import create_app
from chronokv_server.contracts import EngineConfig


class _FakeStore:
    def __init__(self, pages: dict[str, int], ram_bytes: int = 0) -> None:
        self._pages = pages
        self._ram_bytes = ram_bytes
        self.closed = 0

    def list_collections(self) -> list[dict[str, Any]]:
        return [{"collection_id": cid} for cid in self._pages]

    def list_collection_pages(self, collection_id: str) -> list[object]:
        return [object()] * self._pages[collection_id]

    def ram_cache_bytes(self) -> int:
        return self._ram_bytes

    def close(self) -> None:
        self.closed += 1


def _engine(device: str = "cpu") -> MagicMock:
    engine = MagicMock()
    engine.system.device = torch.device(device)
    return engine


def _cfg(mock_mode: bool = True) -> EngineConfig:
    return EngineConfig(model_id="mock-qwen3", data_dir="unused", mock_mode=mock_mode, pin_host_memory=False)


def test_health_reports_counts_and_config_on_empty_store() -> None:
    store = _FakeStore({})
    app = create_app(engine=_engine(), doc_manager=MagicMock(), store=store, engine_cfg=_cfg(mock_mode=False))
    with TestClient(app) as client:
        body = client.get("/v1/health").json()
    assert body == {
        "status": "ok",
        "model_id": "mock-qwen3",
        "device": "cpu",
        "mock_mode": False,
        "collections_count": 0,
        "pages_count": 0,
        "ram_cache_bytes": 0,
    }


def test_health_sums_pages_across_collections_and_reports_ram_cache() -> None:
    store = _FakeStore({"finance": 3, "legal": 5}, ram_bytes=4096)
    app = create_app(engine=_engine("cpu"), doc_manager=MagicMock(), store=store, engine_cfg=_cfg())
    with TestClient(app) as client:
        body = client.get("/v1/health").json()
    assert body["collections_count"] == 2
    assert body["pages_count"] == 8
    assert body["ram_cache_bytes"] == 4096
    assert body["mock_mode"] is True


def test_store_is_closed_once_on_app_shutdown() -> None:
    store = _FakeStore({})
    app = create_app(engine=_engine(), doc_manager=MagicMock(), store=store, engine_cfg=_cfg())
    with TestClient(app):
        assert store.closed == 0
    assert store.closed == 1

