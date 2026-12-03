from __future__ import annotations

import pytest
import torch
from chronokv import encode_text, sanitize_page_tokens
from chronokv.system import get_stop_token_ids
from helpers_mock import make_mock_system

from chronokv_server.engine.decode import decode_tokens, prefill_raw


@pytest.fixture(scope="module")
def mock_system():
    system, _cfg, tok = make_mock_system()
    return system, tok


def _inputs(tok):
    filler = " ".join(f"policy_0_clause_{j}" for j in range(30))
    pages = [encode_text(f"Section 0: Entity_0 approved quota is 100. {filler}.", tok)]
    prompt = encode_text("Question: what is the approved quota? Answer:", tok)
    return pages, prompt


def _decode(system, tok, *, max_tokens, temperature=0.0, top_p=1.0, stop_ids=(), seed=None):
    pages, prompt = _inputs(tok)
    cache, first_logits, start_pos = prefill_raw(system, pages, prompt)
    generator = None
    if seed is not None:
        generator = torch.Generator().manual_seed(seed)
    return list(
        decode_tokens(
            system,
            cache,
            first_logits,
            start_pos,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop_ids=stop_ids,
            generator=generator,
        )
    )


def test_max_tokens_is_honoured(mock_system) -> None:
    system, tok = mock_system
    assert len(_decode(system, tok, max_tokens=1)) == 1
    assert len(_decode(system, tok, max_tokens=5)) == 5
    assert _decode(system, tok, max_tokens=0) == []


def test_negative_max_tokens_raises(mock_system) -> None:
    system, tok = mock_system
    with pytest.raises(ValueError, match="max_tokens"):
        _decode(system, tok, max_tokens=-1)


def test_stop_on_first_token_yields_nothing(mock_system) -> None:
    system, tok = mock_system
    greedy = _decode(system, tok, max_tokens=4)
    assert _decode(system, tok, max_tokens=4, stop_ids={greedy[0]}) == []


def test_stop_id_ends_stream_without_yielding_it(mock_system) -> None:
    system, tok = mock_system
    greedy = _decode(system, tok, max_tokens=8)
    stop = greedy[3]
    idx = greedy.index(stop)
    stopped = _decode(system, tok, max_tokens=8, stop_ids={stop})
    assert stopped == greedy[:idx]
    assert stop not in stopped


def test_greedy_is_repeatable(mock_system) -> None:
    system, tok = mock_system
    first = _decode(system, tok, max_tokens=10)
    second = _decode(system, tok, max_tokens=10)
    assert first == second


def test_greedy_matches_reference_loop(mock_system) -> None:
    system, tok = mock_system
    stops = get_stop_token_ids(tok)
    pages, prompt = _inputs(tok)
    cache, first_logits, start_pos = prefill_raw(system, pages, prompt)
    streamed = list(
        decode_tokens(
            system,
            cache,
            first_logits,
            start_pos,
            max_tokens=12,
            temperature=0.0,
            top_p=1.0,
            stop_ids=stops,
            generator=None,
        )
    )
    cache, first_logits, start_pos = prefill_raw(system, pages, prompt)
    first_tok = int(torch.argmax(first_logits).item())
    reference_text, _ = system._greedy_decode_from_cache(
        first_tok, cache, start_pos, max_new_tokens=12, ignore_eos=False
    )
    streamed_text = tok.decode(streamed, skip_special_tokens=True).strip()
    assert streamed_text == reference_text


def test_seeded_sampling_is_repeatable(mock_system) -> None:
    system, tok = mock_system
    kwargs = {"max_tokens": 8, "temperature": 0.9, "top_p": 0.95, "seed": 7}
    assert _decode(system, tok, **kwargs) == _decode(system, tok, **kwargs)


def test_sampling_rejects_invalid_top_p(mock_system) -> None:
    system, tok = mock_system
    with pytest.raises(ValueError, match="top_p"):
        _decode(system, tok, max_tokens=3, temperature=0.5, top_p=0.0)


def test_grad_mode_restored_between_yields(mock_system) -> None:
    system, tok = mock_system
    pages, prompt = _inputs(tok)
    cache, first_logits, start_pos = prefill_raw(system, pages, prompt)
    stream = decode_tokens(
        system,
        cache,
        first_logits,
        start_pos,
        max_tokens=3,
        temperature=0.0,
        top_p=1.0,
        stop_ids=(),
        generator=None,
    )
    next(stream)
    assert torch.is_grad_enabled()
    assert len(list(stream)) == 2


def test_prefill_raw_length_is_sink_plus_sanitized_pages_plus_prompt(mock_system) -> None:
    system, tok = mock_system
    pages, prompt = _inputs(tok)
    expected = len(system.sink_ids)
    for page in pages:
        expected += len(sanitize_page_tokens(page, tok, max_len=system.cfg.page_size, ensure_sep=True))
    expected += len(prompt)
    cache, first_logits, total_len = prefill_raw(system, pages, prompt)
    assert total_len == expected
    assert first_logits.shape == (tok.vocab_size,)
    assert cache is not None
