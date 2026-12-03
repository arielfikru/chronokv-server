from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from chronokv_server.contracts import ChronoKVMode


class CollectionCreate(BaseModel):
    collection_id: str
    name: str = ""


class DocumentIn(BaseModel):
    doc_id: str | None = None
    title: str
    content: str
    metadata: dict[str, Any] | None = None


class DocumentUpdate(BaseModel):
    title: str | None = None
    content: str
    metadata: dict[str, Any] | None = None


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float = Field(default=0.0, ge=0.0)
    # 0 is excluded: a zero nucleus would leave no token to sample.
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    max_tokens: int = Field(default=128, ge=1)
    stream: bool = False
    collection_id: str
    top_k: int = Field(default=8, ge=1)
    mode: ChronoKVMode = ChronoKVMode.BALANCED
    include_citations: bool = True
