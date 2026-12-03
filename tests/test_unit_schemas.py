from __future__ import annotations

from pydantic import ValidationError
import pytest

from chronokv_server.api.schemas import (
    ChatCompletionRequest,
    CollectionCreate,
    DocumentIn,
    DocumentUpdate,
)
from chronokv_server.contracts import ChronoKVMode


def _chat(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "collection_id": "finance",
    }
    base.update(overrides)
    return base


def test_chat_defaults_match_spec() -> None:
    req = ChatCompletionRequest.model_validate(_chat())

    assert req.temperature == 0.0
    assert req.top_p == 1.0
    assert req.max_tokens == 128
    assert req.stream is False
    assert req.top_k == 8
    assert req.mode is ChronoKVMode.BALANCED
    assert req.include_citations is True


def test_chat_mode_string_is_coerced_to_enum() -> None:
    req = ChatCompletionRequest.model_validate(_chat(mode="fast"))

    assert req.mode is ChronoKVMode.FAST


@pytest.mark.parametrize("top_p", [0.0, -0.1, 1.01])
def test_chat_top_p_out_of_range_raises(top_p: float) -> None:
    with pytest.raises(ValidationError):
        ChatCompletionRequest.model_validate(_chat(top_p=top_p))


def test_chat_top_p_upper_bound_is_inclusive() -> None:
    assert ChatCompletionRequest.model_validate(_chat(top_p=1.0)).top_p == 1.0


def test_chat_bad_mode_raises() -> None:
    with pytest.raises(ValidationError):
        ChatCompletionRequest.model_validate(_chat(mode="turbo"))


def test_chat_empty_messages_raises() -> None:
    with pytest.raises(ValidationError):
        ChatCompletionRequest.model_validate(_chat(messages=[]))


def test_chat_negative_temperature_raises() -> None:
    with pytest.raises(ValidationError):
        ChatCompletionRequest.model_validate(_chat(temperature=-0.5))


@pytest.mark.parametrize("field", ["max_tokens", "top_k"])
def test_chat_non_positive_integer_fields_raise(field: str) -> None:
    with pytest.raises(ValidationError):
        ChatCompletionRequest.model_validate(_chat(**{field: 0}))


def test_chat_missing_collection_id_raises() -> None:
    payload = _chat()
    del payload["collection_id"]
    with pytest.raises(ValidationError):
        ChatCompletionRequest.model_validate(payload)


def test_collection_create_name_defaults_to_empty() -> None:
    assert CollectionCreate(collection_id="finance").name == ""


def test_document_in_optional_fields_default_to_none() -> None:
    doc = DocumentIn(title="t", content="c")

    assert doc.doc_id is None
    assert doc.metadata is None


def test_document_update_title_is_optional_and_content_required() -> None:
    assert DocumentUpdate(content="c").title is None
    with pytest.raises(ValidationError):
        DocumentUpdate.model_validate({"title": "t"})
