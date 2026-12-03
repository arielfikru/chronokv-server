from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI

from chronokv_server.api.errors import register_error_handlers
from chronokv_server.api.routes_chat import build_chat_router
from chronokv_server.api.routes_documents import build_documents_router
from chronokv_server.api.web import default_web_dir, mount_web
from chronokv_server.contracts import (
    DocumentManagerProtocol,
    EngineConfig,
    PersistentPageStoreProtocol,
)
from chronokv_server.engine.runtime import LiveRAGEngine


def create_app(
    engine: LiveRAGEngine,
    doc_manager: DocumentManagerProtocol,
    store: PersistentPageStoreProtocol,
    engine_cfg: EngineConfig,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        store.close()

    app = FastAPI(title="chronokv-server", version="0.1.0", lifespan=lifespan)
    register_error_handlers(app)
    app.include_router(build_documents_router(store, doc_manager))
    app.include_router(build_chat_router(engine))

    @app.get("/v1/health")
    def health() -> dict[str, Any]:
        collections = store.list_collections()
        pages_count = sum(len(store.list_collection_pages(c["collection_id"])) for c in collections)
        return {
            "status": "ok",
            "model_id": engine_cfg.model_id,
            "device": str(engine.system.device),
            "mock_mode": engine_cfg.mock_mode,
            "collections_count": len(collections),
            "pages_count": pages_count,
            "ram_cache_bytes": store.ram_cache_bytes(),
        }

    mount_web(app, default_web_dir())
    return app
