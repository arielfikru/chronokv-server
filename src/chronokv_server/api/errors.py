from __future__ import annotations

from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from chronokv_server.contracts import (
    ChronoKVServerError,
    CollectionNotFoundError,
    DocumentNotFoundError,
)


class DuplicateError(ChronoKVServerError):
    """A collection or document id already exists. Routes raise it; it maps to 409."""


def _json_error(
    status_code: int,
) -> Callable[[Request, Exception], Awaitable[JSONResponse]]:
    async def handler(_request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=status_code, content={"detail": str(exc)})

    return handler


def register_error_handlers(app: FastAPI) -> None:
    """ModelMismatchError is not mapped: it is raised at startup, before any request is served."""
    app.add_exception_handler(CollectionNotFoundError, _json_error(404))
    app.add_exception_handler(DocumentNotFoundError, _json_error(404))
    app.add_exception_handler(DuplicateError, _json_error(409))
